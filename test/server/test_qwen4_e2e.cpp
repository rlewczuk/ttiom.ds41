// SPDX-License-Identifier: Apache-2.0

// Qwen's chat protocol end to end (007-QWEN4-35B/QWEN-CHAT-FORMAT/SERVE): ttiom-server on build/ttiom --fake-backend
// with fake.model qwen4, so the server picks Qwen's ChatFormat by the engine's ready.model. Each case checks its
// generate line (check_generate: the prompt's end, the effort line, the sampling the server filled in from Qwen's
// defaults; no Request sends a sampling field) and what the client gets back.
//
// The fake Qwen's logits (docs/engine.md § fake keys): bytes −8..8 hashed from (salt, position, previous token);
// `fake.markup_logit` on `<`, `/`, `"`, <tool_call> and </tool_call>; `fake.special_logit` on <|im_start|>, <think>
// and </think> (the grammar allows only </think>, in thinking mode); <|im_end|> +30 from `fake.eos_after` tokens on,
// allowed only where the grammar accepts. Each case's keys and seeds, with their reasons, sit at the case.

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "constrained_helpers.hpp"
#include "e2e_helpers.hpp"
#include "json_schema_check.hpp"
#include "run_fixture.hpp"

using nlohmann::json;
using ttiom::test::server::InProcess;
using ttiom::test::server::request;
using ttiom::test::server::roundtrip;
using ttiom::test::server::schema_violation;
using ttiom::test::server::wait_healthy;
using ttiom::test::server::e2e::check_calls;
using ttiom::test::server::e2e::Keys;
using ttiom::test::server::e2e::Out;
using ttiom::test::server::e2e::Req;
using ttiom::test::server::e2e::run;

namespace {

const std::string model_id = "qwen4-35b-a3b";

// ---- Tools T: every value kind of a parameter, and a string-only tool ----

// Every property is required, so each call carries every value kind. `mode` is an integer enum (SERVE's Q1 b);
// `code` and `query` are string enums, which Qwen's grammar limits to their literals: a required free string could
// never be closed by the fake (only the bytes of "\n</parameter>" end it). `code`'s literals read as JSON numbers:
// the proof of the schema hand-off (code_strings).
const std::vector<std::pair<std::string, json>> tools_t = {
    {"set_level", json::parse(R"({"type": "object", "properties": {
        "count": {"type": "integer"}, "ratio": {"type": "number"}, "on": {"type": "boolean"},
        "mode": {"type": "integer", "enum": [1, 2, 3]},
        "code": {"type": "string", "enum": ["42", "7"]},
        "tags": {"type": "array", "items": {"type": "string"}},
        "step": {"type": "object", "properties": {"name": {"type": "string"}, "n": {"type": "integer"}},
                 "required": ["name"], "additionalProperties": false}},
        "required": ["count", "ratio", "on", "mode", "code", "tags", "step"]})")},
    {"find_text", json::parse(R"({"type": "object", "properties": {
        "query": {"type": "string", "enum": ["ttiom", "qwen"]}}, "required": ["query"]})")},
};

json cc_tools() {
    json t = json::array();
    for (const auto& [name, params] : tools_t) {
        t.push_back({{"type", "function"}, {"function", {{"name", name}, {"parameters", params}}}});
    }
    return t;
}
json r_tools() {
    json t = json::array();
    for (const auto& [name, params] : tools_t) {
        t.push_back({{"type", "function"}, {"name", name}, {"parameters", params}});
    }
    return t;
}

// The schema of Q4: a required string, integer, boolean and enum.
const json schema_q = json::parse(R"({"type": "object", "properties": {
    "name": {"type": "string"}, "count": {"type": "integer"}, "on": {"type": "boolean"},
    "status": {"type": "string", "enum": ["open", "closed"]}},
    "required": ["name", "count", "on", "status"], "additionalProperties": false})");

// ---- Requests: no sampling field, so the server fills Qwen's defaults ----

// A Chat Completions Request with seed `seed`; `thinking` nullopt: neither mode nor effort (defaults.thinking).
Req cc(int seed, std::optional<bool> thinking, int max_tokens, const json& extra = json::object()) {
    json b{
        {"model", model_id},
        {"messages", {{{"role", "user"}, {"content", "Answer."}}}},
        {"seed", seed},
        {"max_tokens", max_tokens}};
    if (thinking) {
        b["thinking"] = {{"type", *thinking ? "enabled" : "disabled"}};
    }
    b.merge_patch(extra);
    return {"/v1/chat/completions", b, max_tokens};
}
const json streamed = {{"stream", true}, {"stream_options", {{"include_usage", true}}}};

// A Responses Request; no seed (Responses has none: the engine draws it).
Req r(int max_tokens, const json& extra) {
    json b{{"model", model_id}, {"input", "Answer."}, {"max_output_tokens", max_tokens}};
    b.merge_patch(extra);
    return {"/v1/responses", b, max_tokens};
}

// ---- Checks ----

// The prompt's end (the generation opener), the effort line and the sampling fields of a generate line.
void check_generate(const json& g, bool thinking, const std::string& effort_line) {
    CAPTURE(g.dump());
    const json& parts = g["parts"];
    json end = json::array({{{"special", "<|im_start|>"}}, "assistant\n", {{"special", "<think>"}}});
    if (!thinking) {
        end.push_back({{"special", "</think>"}});
    }
    REQUIRE(parts.size() >= end.size());
    CHECK(json(std::vector<json>(parts.end() - static_cast<std::ptrdiff_t>(end.size()), parts.end())) == end);
    std::string text;
    for (const json& p : parts) {
        text += p.is_string() ? p.get<std::string>() : p["special"].get<std::string>();
    }
    CHECK(text.find("Reasoning effort is set to " + effort_line + ".") != std::string::npos);
    CHECK(g["temperature"] == (thinking ? 1.0 : 0.7));
    CHECK(g["top_p"] == (thinking ? 0.95 : 0.8));
    CHECK(g["top_k"] == 20);
    if (thinking) {
        CHECK(!g.contains("presence_penalty"));
    } else {
        CHECK(g["presence_penalty"] == 1.5);
    }
}

// The values that read back as a JSON number or boolean: at least one non-string value went through the parser and
// came back as JSON. This holds with or without the tools' schemas (the parser JSON-loads a value it has no schema
// for); code_strings is what shows the schemas reach the parser.
int typed_values(const Out& o) {
    int n = 0;
    for (const auto& c : o.calls) {
        const json args = json::parse(c.arguments, nullptr, false);
        if (args.is_object()) {
            for (const auto& [k, v] : args.items()) {
                n += v.is_number() || v.is_boolean() ? 1 : 0;
            }
        }
    }
    return n;
}

// Every call holds every required property of its tool (check_calls checks the values).
void check_required(const Out& o) {
    for (const auto& c : o.calls) {
        CAPTURE(c.name);
        CAPTURE(c.arguments);
        const auto t = std::find_if(tools_t.begin(), tools_t.end(), [&](const auto& p) { return p.first == c.name; });
        REQUIRE(t != tools_t.end());
        const json args = json::parse(c.arguments, nullptr, false);
        REQUIRE(args.is_object());
        for (const json& name : t->second["required"]) {
            CHECK_MESSAGE(args.contains(name.get<std::string>()), "missing " << name);
        }
    }
}

// The proof of the schema hand-off (ParserOptions::tools, src/server/generation.cpp): set_level's `code` ("42" or
// "7", a string by its schema) comes back as a JSON string in every call. Without the schemas the parser would
// JSON-load the text and give a number. Returns the number of set_level calls.
int code_strings(const Out& o) {
    int n = 0;
    for (const auto& c : o.calls) {
        if (c.name != "set_level") {
            continue;
        }
        CAPTURE(c.arguments);
        const json args = json::parse(c.arguments, nullptr, false);
        REQUIRE(args.is_object());
        REQUIRE(args.contains("code"));
        CHECK(args["code"].is_string());
        ++n;
    }
    return n;
}

std::int64_t largest(const std::vector<Out>& outs) {
    std::int64_t m = 0;
    for (const Out& o : outs) {
        m = std::max(m, o.completion_tokens);
    }
    return m;
}

std::int64_t reasoning_tokens(const Out& o) {
    return o.body["usage"]["completion_tokens_details"]["reasoning_tokens"].get<std::int64_t>();
}

}  // namespace

TEST_SUITE("qwen4_e2e") {
    TEST_CASE("Q1: thinking by default, effort xhigh; streamed with usage gives the same reasoning and content") {
        // special 8: </think> comes after some reasoning (with 5 and 7 the reasoning runs past eos_after and the
        // reply ends with no content). eos_after 200: <|im_end|> is wanted once the reasoning is over, after some
        // content. seed 3.
        const Keys k{.special = 8, .eos_after = 200, .model = "qwen4"};
        const auto outs = run(k, {cc(3, std::nullopt, 4096), cc(3, std::nullopt, 4096, streamed)});
        for (const Out& o : outs) {
            CAPTURE(o.body.dump());
            REQUIRE(o.status == 200);
            check_generate(o.generate, true, "xhigh");
            CHECK(o.finish == "stop");
            REQUIRE(o.reasoning);
            CHECK(!o.reasoning->empty());  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
            CHECK(!o.content.empty());
            CHECK(reasoning_tokens(o) > 0);
        }
        CHECK(outs[1].reasoning == outs[0].reasoning);
        CHECK(outs[1].content == outs[0].content);
        CHECK(reasoning_tokens(outs[1]) == reasoning_tokens(outs[0]));
        MESSAGE("Q1 completion_tokens " << largest(outs));
    }

    TEST_CASE("Q2: chat mode, effort off: content only, streamed and not") {
        // eos_after 16: a short reply. seed 3.
        const Keys k{.eos_after = 16, .model = "qwen4"};
        const auto outs = run(k, {cc(3, false, 1024), cc(3, false, 1024, streamed)});
        for (const Out& o : outs) {
            CAPTURE(o.body.dump());
            REQUIRE(o.status == 200);
            check_generate(o.generate, false, "off");
            CHECK(o.finish == "stop");
            CHECK(!o.content.empty());
            CHECK((!o.reasoning || o.reasoning->empty()));
        }
        CHECK(outs[1].content == outs[0].content);
        MESSAGE("Q2 completion_tokens " << largest(outs));
    }

    TEST_CASE("Q3: tool_choice required: valid calls in every seed, typed values") {
        // Every parameter is required and every string an enum, so the grammar forces each call's keys and its
        // string values. markup 11.5 (as Q5): <tool_call> comes first, and `"` closes the JSON strings of `tags` and
        // `step` at once (with SERVE's markup 3, calls ran to max_tokens). salt 13
        // (measured over salts 0-15): both tools are chosen, set_level in 7 of the 20 seeds; most salts give one
        // tool in every seed. eos_after 1: <|im_end|> as soon as the block may close. Largest completion_tokens
        // 329 (of 8,192).
        const Keys k{.markup = 11.5, .eos_after = 1, .salt = 13, .model = "qwen4"};
        std::vector<Req> reqs;
        for (int seed = 1; seed <= 20; ++seed) {
            reqs.push_back(cc(seed, false, 8192, {{"tools", cc_tools()}, {"tool_choice", "required"}}));
        }
        const auto outs = run(k, reqs);
        int typed = 0, set_level = 0;
        for (const Out& o : outs) {
            CAPTURE(o.body.dump());
            REQUIRE(o.status == 200);
            check_generate(o.generate, false, "off");
            CHECK(o.generate["grammar"].get<std::string>().find("<tool_call>") != std::string::npos);
            CHECK(o.finish == "tool_calls");
            CHECK(!o.calls.empty());
            CHECK(o.completion_tokens <= o.max_tokens / 2);
            check_calls(o, tools_t);
            check_required(o);
            typed += typed_values(o);
            set_level += code_strings(o);
        }
        CHECK(typed >= 1);
        CHECK(set_level >= 1);  // the hand-off check is not vacuous
        MESSAGE(
            "Q3 typed values " << typed << "; set_level calls " << set_level << "; largest completion_tokens "
                               << largest(outs));
    }

    TEST_CASE("Q4: json_schema content validates") {
        // markup 10: `"` ends strings and keys, so the object closes. eos_after 1.
        const Keys k{.markup = 10, .eos_after = 1, .model = "qwen4"};
        const json rf = {
            {"response_format", {{"type", "json_schema"}, {"json_schema", {{"name", "q"}, {"schema", schema_q}}}}}};
        std::vector<Req> reqs;
        for (int seed = 1; seed <= 5; ++seed) {
            reqs.push_back(cc(seed, false, 4096, rf));
        }
        const auto outs = run(k, reqs);
        for (const Out& o : outs) {
            CAPTURE(o.body.dump());
            REQUIRE(o.status == 200);
            check_generate(o.generate, false, "off");
            CHECK(o.finish == "stop");
            const json v = json::parse(o.content, nullptr, false);
            REQUIRE(!v.is_discarded());
            const auto why = schema_violation(schema_q, v);
            CHECK_MESSAGE(!why, *why);  // NOLINT(bugprone-unchecked-optional-access): only read when set
        }
        MESSAGE("Q4 largest completion_tokens " << largest(outs));
    }

    TEST_CASE("Q5: Responses, effort medium, required: reasoning, then a valid call") {
        // Measured over 600 engine-drawn Requests (no failure; largest completion_tokens 6,987 of 16,384), again
        // with every parameter required and every string an enum (unchanged keys):
        // - markup 11.5: over 8 + ln 19, so top_p 0.95 always picks <tool_call> and `"`: the block opens at once, the
        //   grammar forces every call's keys, and the JSON strings of `tags` and `step` close at once.
        // - special 7.5: </think> ends the reasoning after some hundred tokens, and never as its first token (with
        //   8 and some salts, ~1 in 200 had empty reasoning; with 5, top_p cuts </think> and the reasoning never ends).
        // - eos_after 1: <|im_end|> as soon as the block may close.
        const Keys k{.markup = 11.5, .special = 7.5, .eos_after = 1, .model = "qwen4"};
        std::vector<Req> reqs;
        for (int i = 0; i < 5; ++i) {
            reqs.push_back(
                r(16384, {{"reasoning", {{"effort", "medium"}}}, {"tools", r_tools()}, {"tool_choice", "required"}}));
        }
        const auto outs = run(k, reqs);
        for (const Out& o : outs) {
            CAPTURE(o.body.dump());
            REQUIRE(o.status == 200);
            check_generate(o.generate, true, "high");
            CHECK(o.finish == "completed");
            const json& items = o.body["output"];
            REQUIRE(items.size() >= 2);
            CHECK(items[0]["type"] == "reasoning");
            REQUIRE(o.reasoning);
            CHECK(!o.reasoning->empty());  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
            // Between them at most whitespace content: the grammar allows it before the first <tool_call>, and the
            // parser keeps text before the first call as content (qwen4_detector.py's detect_and_parse).
            for (std::size_t i = 1; i + 1 < items.size(); ++i) {
                CHECK(items[i]["type"] == "message");
            }
            CHECK(o.content.find_first_not_of(" \t\n\r") == std::string::npos);
            CHECK(items.back()["type"] == "function_call");
            CHECK(!o.calls.empty());
            check_calls(o, tools_t);
            check_required(o);
            code_strings(o);
        }
        MESSAGE("Q5 largest completion_tokens " << largest(outs));
    }

    TEST_CASE("Q6: a bound second turn reads the first from the Prompt Cache") {
        // The Prompt Cache keys of test_cache_api_e2e.cpp; eos_after 8: short replies. seed 7.
        InProcess s(
            {"engine.command=" + json::array({TTIOM_BIN, "--fake-backend"}).dump(), "log.traffic=all"},
            {"fake.model=qwen4", "prompt_cache.min_tokens=256", "prompt_cache.host.mib=64", "fake.eos_after=8"},
            false);
        wait_healthy(s.port());
        json messages = {
            {{"role", "system"}, {"content", std::string(2000, 's')}}, {{"role", "user"}, {"content", "Answer."}}};
        const auto turn = [&] {
            const json b{
                {"model", model_id},
                {"messages", messages},
                {"seed", 7},
                {"max_tokens", 256},
                {"thinking", {{"type", "disabled"}}}};
            const auto resp = roundtrip(
                s.port(),
                request("POST", "/v1/chat/completions", b.dump(), "X-Session-Id: q6\r\n"),
                std::chrono::seconds(30));
            CAPTURE(resp.raw);
            REQUIRE(resp.status == 200);
            return json::parse(resp.body);
        };
        const json first = turn();
        messages.push_back({{"role", "assistant"}, {"content", first["choices"][0]["message"]["content"]}});
        messages.push_back({{"role", "user"}, {"content", "And then?"}});
        const json second = turn();
        CHECK(first["usage"]["prompt_tokens_details"]["cached_tokens"] == 0);
        CHECK(second["usage"]["prompt_tokens_details"]["cached_tokens"].get<std::int64_t>() > 0);
        int generates = 0;
        for (const json& line : s.logs("engine_traffic")) {
            const json q = json::parse(line["line"].get<std::string>(), nullptr, false);
            if (line["dir"] == "in" && q.is_object() && q.value("type", "") == "generate") {
                check_generate(q, false, "off");
                ++generates;
            }
        }
        CHECK(generates == 2);
    }
}
