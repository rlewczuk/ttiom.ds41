// SPDX-License-Identifier: Apache-2.0

#pragma once

// The constrained-output end-to-end helpers (test_constrained_e2e.cpp, test_qwen4_e2e.cpp): Requests sent one after
// another to one ttiom-server on build/ttiom --fake-backend, each output as the client and the engine saw it, and the
// tool-call check.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <map>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <doctest/doctest.h>

#include "e2e_helpers.hpp"
#include "json_schema_check.hpp"
#include "run_fixture.hpp"
#include "sse.hpp"

namespace ttiom::test::server::e2e {

using nlohmann::json;

struct Req {
    std::string path;
    json body;
    int max_tokens = 0;
    std::string headers;  // extra header lines, each ending in \r\n
};

// ---- One output, as the client and the engine saw it ----

// A streamed Chat Completions response (SSE) as the non-streamed body read_response reads: id, finish_reason,
// content, reasoning_content and the usage chunk (include_usage); no tool calls. A malformed stream fails here.
inline json cc_stream_body(const std::string& sse_text) {
    const Sse sse = parse_sse(sse_text);
    CHECK_MESSAGE(sse.problem.empty(), sse.problem);
    const auto data = sse.data();
    REQUIRE(!data.empty());
    CHECK(data.back() == "[DONE]");
    json message{{"role", "assistant"}, {"content", ""}};
    json b{{"choices", {{{"message", nullptr}}}}};
    std::string reasoning;
    bool has_reasoning = false;
    for (std::size_t i = 0; i + 1 < data.size(); ++i) {
        const json c = json::parse(data[i]);
        b["id"] = c["id"];
        if (c.contains("usage") && c["usage"].is_object()) {
            b["usage"] = c["usage"];
        }
        if (c["choices"].empty()) {
            continue;
        }
        const json& choice = c["choices"][0];
        if (!choice["finish_reason"].is_null()) {
            b["choices"][0]["finish_reason"] = choice["finish_reason"];
        }
        const json& d = choice["delta"];
        message["content"] = message["content"].get<std::string>() + d.value("content", "");
        if (d.contains("reasoning_content")) {
            has_reasoning = true;
            reasoning += d["reasoning_content"].get<std::string>();
        }
    }
    if (has_reasoning) {
        message["reasoning_content"] = reasoning;
    }
    b["choices"][0]["message"] = message;
    return b;
}

struct Call {
    std::string name;
    std::string arguments;
};

struct Out {
    bool r = false;  // Responses
    int max_tokens = 0;
    int status = 0;
    json body;  // the response
    std::string finish;
    std::string content;
    std::optional<std::string> reasoning;
    std::vector<Call> calls;
    std::int64_t completion_tokens = -1;
    json generate;                   // the sent generate line
    std::vector<int> ids;            // its token lines
    json final;                      // its final line
    std::set<std::string> warnings;  // the codes carrying the response id
};

inline void read_response(Out& o) {
    if (o.status != 200) {
        return;
    }
    if (!o.r) {
        const json& c = o.body["choices"][0];
        o.finish = c.value("finish_reason", "");
        const json& m = c["message"];
        o.content = m["content"].is_string() ? m["content"].get<std::string>() : "";
        if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) {
            o.reasoning = m["reasoning_content"].get<std::string>();
        }
        for (const json& t : m.value("tool_calls", json::array())) {
            o.calls.push_back({t["function"]["name"], t["function"]["arguments"]});
        }
        o.completion_tokens = o.body["usage"]["completion_tokens"];
        return;
    }
    o.finish = o.body.value("status", "");
    for (const json& item : o.body["output"]) {
        if (item["type"] == "message") {
            for (const json& p : item["content"]) {
                if (p["type"] == "output_text") {
                    o.content += p["text"].get<std::string>();
                }
            }
        } else if (item["type"] == "function_call") {
            o.calls.push_back({item["name"], item["arguments"]});
        } else if (item["type"] == "reasoning") {
            o.reasoning = std::string();
            for (const json& p : item["content"]) {
                *o.reasoning += p.value("text", "");
            }
        }
    }
    o.completion_tokens = o.body["usage"]["output_tokens"];
}

// The case's keys as engine.set entries, one fixed set for all its seeds; the defaults are the shared values (header).
struct Keys {
    double markup = 10;
    double special = -30;
    int eos_after = 1;
    int salt = 0;
    std::string model;  // fake.model; "": the fake's default, DeepSeek
    std::vector<std::string> sets() const {
        std::vector<std::string> s{
            "fake.markup_logit=" + json(markup).dump(),
            "fake.special_logit=" + json(special).dump(),
            "fake.eos_after=" + std::to_string(eos_after),
            "fake.salt=" + std::to_string(salt)};
        if (!model.empty()) {
            s.push_back("fake.model=" + model);
        }
        return s;
    }
};

// Sends the Requests one after another to one ttiom-server on build/ttiom --fake-backend, then pairs each with its
// generate, token and final lines (the i-th generate is the i-th Request's: they are sequential) and its warnings.
inline std::vector<Out> run(const Keys& keys, const std::vector<Req>& reqs) {
    InProcess s(
        {"engine.command=" + json::array({TTIOM_BIN, "--fake-backend"}).dump(), "log.traffic=all"}, keys.sets(), false);
    wait_healthy(s.port());
    std::vector<Out> outs;
    for (const Req& q : reqs) {
        Out o;
        o.r = q.path == "/v1/responses";
        o.max_tokens = q.max_tokens;
        const auto resp =
            roundtrip(s.port(), request("POST", q.path, q.body.dump(), q.headers), std::chrono::seconds(60));
        o.status = resp.status;
        o.body = q.body.value("stream", false) ? cc_stream_body(resp.body) : json::parse(resp.body, nullptr, false);
        read_response(o);
        outs.push_back(std::move(o));
    }
    // The log once (InProcess::logs parses the whole buffer at each call).
    std::vector<json> generates;
    std::map<std::string, std::vector<int>> tokens;
    std::map<std::string, json> finals;
    std::multimap<std::string, std::string> warnings;  // response id → code
    int fallbacks = 0;
    std::istringstream in(s.log_text());
    for (std::string line; std::getline(in, line);) {
        const json j = json::parse(line);
        if (j["type"] == "warning") {
            if (j["code"] == "grammar_fallback") {
                ++fallbacks;
            }
            if (j.contains("id") && j["id"].is_string()) {
                warnings.emplace(j["id"], j["code"]);
            }
            continue;
        }
        if (j["type"] != "engine_traffic") {
            continue;
        }
        const json q = json::parse(j["line"].get<std::string>(), nullptr, false);
        if (!q.is_object()) {
            continue;
        }
        const std::string t = q.value("type", "");
        if (j["dir"] == "in" && t == "generate") {
            generates.push_back(q);
        } else if (j["dir"] == "out" && t == "token") {
            tokens[q["id"]].push_back(q["token"]);
        } else if (j["dir"] == "out" && t == "final") {
            finals[q["id"]] = q;
        }
    }
    CHECK(fallbacks == 0);
    REQUIRE(generates.size() == outs.size());
    for (std::size_t i = 0; i < outs.size(); ++i) {
        Out& o = outs[i];
        o.generate = generates[i];
        const std::string id = o.generate["id"];
        o.ids = tokens[id];
        o.final = finals[id];
        const std::string rid = o.body.is_object() ? o.body.value("id", "") : "";
        for (auto [a, b] = warnings.equal_range(rid); a != b; ++a) {
            o.warnings.insert(a->second);
        }
    }
    return outs;
}

// Every tool call: a known name of `tools` (name → parameters), its arguments a JSON object of that tool's
// properties, each value valid.
inline void check_calls(const Out& o, const std::vector<std::pair<std::string, json>>& tools) {
    for (const Call& c : o.calls) {
        CAPTURE(c.name);
        CAPTURE(c.arguments);
        const auto t = std::find_if(tools.begin(), tools.end(), [&](const auto& p) { return p.first == c.name; });
        REQUIRE(t != tools.end());
        const json* params = &t->second;
        const json args = json::parse(c.arguments, nullptr, false);
        REQUIRE(args.is_object());
        for (const auto& [k, v] : args.items()) {
            CAPTURE(k);
            REQUIRE((*params)["properties"].contains(k));
            json prop = (*params)["properties"][k];
            if (params->contains("$defs") && prop.is_object()) {
                prop["$defs"] = (*params)["$defs"];  // the property's $ref points into its tool's root
            }
            const auto why = schema_violation(prop, v);
            CHECK_MESSAGE(!why, *why);  // NOLINT(bugprone-unchecked-optional-access): only read when set
        }
    }
}

}  // namespace ttiom::test::server::e2e
