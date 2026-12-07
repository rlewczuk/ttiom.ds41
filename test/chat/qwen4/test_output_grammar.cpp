// SPDX-License-Identifier: Apache-2.0

// qwen4::output_grammar's shapes: the <tool_call> block's exact bytes, the Calls modes around it, names, keys, the
// value text and typed values, determinism, the constraint checks and the loose fallback. Accepted texts follow
// encoding_qwen4.py's _tool_call_segments; refused ones are one-byte or one-line edits of them.

#include <doctest/doctest.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "chat/qwen4/format.hpp"
#include "grammar_check.hpp"
#include "time_bound.hpp"
#include "ttiom/chat/output_constraint.hpp"

namespace {

using namespace ttiom::chat;
using ttiom::test::chat::json_content;
using ttiom::test::chat::with_calls;
using ttiom::test::chat::with_reasoning;
using ttiom::test::chat::qwen4::accepts;
using ttiom::test::chat::qwen4::matcher_for;
using ttiom::test::chat::qwen4::refusal;

using Calls = OutputConstraint::Calls;

// _tool_call_segments' layout: a parameter, a call (its parameters joined by nothing), calls adjacent.
std::string param(const std::string& key, const std::string& value) {
    return "<parameter=" + key + ">\n" + value + "\n</parameter>\n";
}
std::string call(const std::string& name, const std::vector<std::string>& params = {}) {
    std::string out = "<tool_call>\n<function=" + name + ">\n";
    for (const std::string& p : params) {
        out += p;
    }
    return out + "</function>\n</tool_call>";
}
std::string calls(const std::vector<std::string>& v) {
    std::string out;
    for (const std::string& c : v) {
        out += c;
    }
    return out;
}
std::string replaced(std::string s, const std::string& from, const std::string& to) {
    const std::size_t at = s.find(from);
    REQUIRE(at != std::string::npos);
    return s.replace(at, from.size(), to);
}

ordered_json schema(const char* text) { return ordered_json::parse(text); }

const ConstraintTool weather{"get_weather", schema(R"({"type":"object","properties":{"city":{"type":"string"},
    "days":{"type":"integer"},"units":{"enum":["C","F"]}},"required":["city"]})")};
const ConstraintTool search{"search", schema(R"({"type":"object","properties":{"q":{"type":"string"}}})")};
const ConstraintTool noop{"noop", schema(R"({"type":"object","properties":{}})")};
const ConstraintTool record{"record", schema(R"({"type":"object","properties":{"i":{"type":"integer"},
    "f":{"type":"number"},"b":{"type":"boolean"},"n":{"type":"null"},"a":{"type":"array","items":{"type":"integer"}},
    "o":{"type":"object","properties":{"z":{"type":"integer"}}},"any":{"description":"no type"}}})")};

const std::string paris = call("get_weather", {param("city", "Paris")});
const std::string ttiom_search = call("search", {param("q", "ttiom")});

// One call of get_weather with this city value.
bool city_accepted(const std::string& value) {
    return accepts(with_calls(Calls::optional, {weather}), call("get_weather", {param("city", value)}));
}

}  // namespace

// The suites stand outside the anonymous namespace: cppcheck 2.13 fails to parse a TEST_SUITE inside one.
TEST_SUITE("qwen4_output_grammar") {
    TEST_CASE("the block's exact bytes: \\r\\n markup, a missing \\n, text between calls, whitespace inside") {
        const OutputConstraint c = with_calls(Calls::required, {weather, search});
        CHECK(refusal(matcher_for(c), paris) == "");
        CHECK(accepts(c, calls({paris, ttiom_search, paris})));
        // \r\n markup (the detector reads it, the encoder never writes it).
        CHECK_FALSE(accepts(c, replaced(paris, "<tool_call>\n", "<tool_call>\r\n")));
        CHECK_FALSE(accepts(c, replaced(paris, "<parameter=city>\n", "<parameter=city>\r\n")));
        CHECK_FALSE(accepts(c, replaced(paris, "get_weather>\n", "get_weather>\r\n")));
        CHECK_FALSE(accepts(c, replaced(paris, "Paris\n</parameter>", "Paris\r\n</parameter>")));
        CHECK_FALSE(accepts(c, replaced(paris, "</function>\n", "</function>\r\n")));
        // A missing \n.
        CHECK_FALSE(accepts(c, replaced(paris, "<tool_call>\n", "<tool_call>")));
        CHECK_FALSE(accepts(c, replaced(paris, "get_weather>\n", "get_weather>")));
        CHECK_FALSE(accepts(c, replaced(paris, "<parameter=city>\n", "<parameter=city>")));
        CHECK_FALSE(accepts(c, replaced(paris, "</parameter>\n", "</parameter>")));
        CHECK_FALSE(accepts(c, replaced(paris, "</function>\n", "</function>")));
        // Text or whitespace between calls, after the block, and inside it.
        for (const std::string between : {"\n", " ", "\n\n", "and "}) {
            CAPTURE(between);
            CHECK_FALSE(accepts(c, paris + between + paris));
            CHECK_FALSE(accepts(c, paris + between));
        }
        CHECK_FALSE(accepts(c, replaced(paris, "<tool_call>\n", "<tool_call> \n")));
        CHECK_FALSE(accepts(c, replaced(paris, "get_weather>\n", "get_weather >\n")));
        CHECK_FALSE(accepts(c, replaced(paris, "<function=", "<function= ")));
        CHECK_FALSE(accepts(c, replaced(paris, "<parameter=", " <parameter=")));
        CHECK_FALSE(accepts(c, replaced(paris, "</function>", "\n</function>")));
        CHECK_FALSE(accepts(c, replaced(paris, "</function>\n", "</function>\n ")));
        CHECK_FALSE(accepts(c, "<tool_call>\n</tool_call>"));  // no function
    }

    TEST_CASE("Calls::none, optional and required, with and without reasoning and JSON content") {
        const OutputConstraint opt = with_calls(Calls::optional, {weather});
        CHECK(accepts(opt, "Checking." + paris));
        CHECK(accepts(opt, "Checking.\n\n" + paris));
        CHECK(accepts(opt, paris));
        CHECK(accepts(opt, "Just text."));
        CHECK(accepts(opt, ""));
        CHECK_FALSE(accepts(opt, "Checking." + paris + "Done."));
        CHECK_FALSE(accepts(opt, "a<tool_call>"));
        const OutputConstraint req = with_calls(Calls::required, {weather});
        CHECK(accepts(req, paris));
        CHECK(accepts(req, "\n" + paris));
        CHECK_FALSE(accepts(req, "Sure." + paris));
        CHECK(refusal(matcher_for(req), "") == "not accepting");
        const OutputConstraint none = with_calls(Calls::none, {weather});
        CHECK(accepts(none, "No call."));
        CHECK_FALSE(accepts(none, "Calling." + paris));
        // Reasoning: free text up to </think>, no other special in it.
        const OutputConstraint think = with_reasoning(opt);
        CHECK(accepts(think, "Need the weather.</think>Let me check." + paris));
        CHECK(accepts(think, "a < b\n中文\r\n</think>"));
        CHECK_FALSE(accepts(think, "Need" + paris + "</think>"));
        CHECK_FALSE(accepts(think, "a<think>b</think>"));
        CHECK_FALSE(accepts(think, "a</think>b</think>"));
        CHECK(refusal(matcher_for(think), "no end") == "not accepting");
        const OutputConstraint think_req = with_reasoning(req);
        CHECK(accepts(think_req, "Call it.</think>" + paris));
        CHECK_FALSE(accepts(think_req, "Call it.</think>Ok." + paris));
        // JSON content, then the block.
        OutputConstraint json = with_reasoning(opt);
        json.json = schema(R"({"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]})");
        CHECK(accepts(json, R"(Answer.</think>{"answer": "checking"})" + paris));
        CHECK(accepts(json, R"(Answer.</think>{"answer": "x"})"));
        CHECK(accepts(json, "Answer.</think>{\"answer\": \"x\"}\n" + paris));
        CHECK(accepts(json, "Answer.</think>" + paris));  // the content may be left out before a block
        CHECK_FALSE(accepts(json, "Answer.</think>"));
        CHECK_FALSE(accepts(json, R"(Answer.</think>{"answer": 1})" + paris));
        CHECK_FALSE(accepts(json, "Answer.</think>Text." + paris));
        const OutputConstraint plain_json = json_content(schema(R"({"type":"integer"})"));
        CHECK(accepts(plain_json, "42"));
        CHECK_FALSE(accepts(plain_json, "42" + paris));
    }

    TEST_CASE("names, first_tool, single_invoke and a repeated tool name") {
        const OutputConstraint c = with_calls(Calls::optional, {weather, search, noop});
        CHECK(accepts(c, call("noop")));  // no parameters: ">\n</function>"
        CHECK_FALSE(accepts(c, call("noop", {param("x", "y")})));
        CHECK_FALSE(accepts(c, call("get_time")));
        CHECK_FALSE(accepts(c, call("Search", {param("q", "x")})));
        CHECK_FALSE(accepts(c, call("search ", {param("q", "x")})));
        OutputConstraint first = c;
        first.calls = Calls::required;
        first.first_tool = "search";
        CHECK(accepts(first, ttiom_search));
        CHECK(accepts(first, calls({ttiom_search, paris, ttiom_search})));
        CHECK_FALSE(accepts(first, calls({paris, ttiom_search})));
        OutputConstraint single = c;
        single.single_invoke = true;
        CHECK(accepts(single, paris));
        CHECK_FALSE(accepts(single, calls({paris, paris})));
        // A repeated tool name: the first one's parameters.
        const OutputConstraint dup = with_calls(Calls::optional, {weather, {"get_weather", nullptr}});
        CHECK(accepts(dup, paris));
        CHECK_FALSE(accepts(dup, call("get_weather", {param("other", "x")})));
    }

    TEST_CASE(
        "keys: schema order, each at most once, the required ones present; free keys; additionalProperties false") {
        const OutputConstraint c = with_calls(Calls::optional, {weather});
        const std::string city = param("city", "Oslo"), days = param("days", "3"), units = param("units", "C");
        CHECK(accepts(c, call("get_weather", {city, days, units})));
        CHECK(accepts(c, call("get_weather", {city, units})));  // optional ones skipped
        CHECK(accepts(c, call("get_weather", {city, days})));
        CHECK(accepts(c, call("get_weather", {city})));  // the required one alone
        CHECK_FALSE(accepts(c, call("get_weather")));    // the required one missing
        CHECK_FALSE(accepts(c, call("get_weather", {days, units})));
        CHECK_FALSE(accepts(c, call("get_weather", {days, city})));  // out of order
        CHECK_FALSE(accepts(c, call("get_weather", {city, units, days})));
        CHECK_FALSE(accepts(c, call("get_weather", {city, city})));  // repeated
        CHECK_FALSE(accepts(c, call("get_weather", {city, days, days})));
        CHECK_FALSE(accepts(c, call("get_weather", {city, param("town", "Oslo")})));  // undeclared
        CHECK_FALSE(accepts(c, call("get_weather", {param("town", "Oslo")})));
        CHECK_FALSE(accepts(c, call("get_weather", {param("cit", "Oslo")})));
        // Nothing required: the empty list too.
        const OutputConstraint opt = with_calls(Calls::optional, {search, record});
        CHECK(accepts(opt, call("search")));
        CHECK(accepts(opt, call("record")));
        CHECK(accepts(opt, call("record", {param("i", "1"), param("b", "true"), param("any", "null")})));
        CHECK_FALSE(accepts(opt, call("record", {param("b", "true"), param("i", "1")})));
        // A required name outside properties is ignored.
        const OutputConstraint ghost = with_calls(
            Calls::optional, {{"get_weather", schema(R"({"type":"object","properties":{"city":{"type":"string"},
                "days":{"type":"integer"}},"required":["city","ghost"]})")}});
        CHECK(accepts(ghost, call("get_weather", {city})));
        CHECK(accepts(ghost, call("get_weather", {city, days})));
        CHECK_FALSE(accepts(ghost, call("get_weather", {days})));
        CHECK_FALSE(accepts(ghost, call("get_weather", {city, param("ghost", "x")})));
        // No properties object: free keys in any order, repeatable, each value the value text.
        const OutputConstraint any = with_calls(Calls::optional, {{"f", nullptr}, {"g", schema("{}")}});
        for (const char* tool : {"f", "g"}) {
            CAPTURE(tool);
            CHECK(accepts(any, call(tool, {param("x y", "free"), param("n", "[1, {}]"), param("n", "")})));
            CHECK(accepts(any, call(tool, {param("b", "1"), param("a", "2")})));
            CHECK_FALSE(accepts(any, call(tool, {param("", "v")})));
            CHECK_FALSE(accepts(any, call(tool, {param("a>b", "v")})));
            CHECK_FALSE(accepts(any, call(tool, {param("a\nb", "v")})));
        }
        const OutputConstraint closed =
            with_calls(Calls::optional, {{"f", schema(R"({"type":"object","additionalProperties":false})")}});
        CHECK(accepts(closed, call("f")));
        CHECK_FALSE(accepts(closed, call("f", {param("x", "v")})));
    }

    TEST_CASE("string values: markup, partial terminators, newlines, \\r, empty and non-ASCII text") {
        for (const std::string value :
             {"a <b>x</b> < c",
              "</parameter>",
              "x</parameter>\n",
              "\n</param",
              "a\n</parameter",
              "a\n</parameter >",
              "<parameter=city>\nRome",
              "line one\nline two\n\n",
              "a\rb",
              "a\r\nb",
              "\r\n",
              "\n",
              "",
              "中文 😀 é",
              "</function>\n"}) {
            CAPTURE(value);
            CHECK(city_accepted(value));
        }
    }

    TEST_CASE("refused values: one holding \\n</parameter>, one ending in \\r") {
        CHECK_FALSE(city_accepted("a\n</parameter>b"));
        CHECK_FALSE(city_accepted("\n</parameter>x"));
        CHECK_FALSE(city_accepted("Paris\r"));
        CHECK_FALSE(city_accepted("\r"));
        CHECK_FALSE(city_accepted("a\r\r"));
        // As written by a model: the first \n</parameter> ends the value, so what follows must be the layout.
        CHECK_FALSE(
            accepts(with_calls(Calls::optional, {weather}), replaced(paris, "Paris\n", "Paris\n\n</parameter>")));
    }

    TEST_CASE("string enum: only its literals, as written; a null member, unwritable literals") {
        const auto units = [](const OutputConstraint& c, const std::string& value) {
            return accepts(c, call("get_weather", {param("city", "Oslo"), param("units", value)}));
        };
        const OutputConstraint c = with_calls(Calls::optional, {weather});
        const auto with_units = [](const char* units_schema) {
            return with_calls(
                Calls::optional,
                {{"get_weather",
                  schema((R"({"type":"object","properties":{"city":{"type":"string"},
                                  "units":)" +
                          std::string(units_schema) + R"(},"required":["city"]})")
                             .c_str())}});
        };
        const OutputConstraint typed = with_units(R"({"type":"string","enum":["C","F"]})");
        for (const OutputConstraint& k : {c, typed}) {
            CHECK(units(k, "C"));
            CHECK(units(k, "F"));
            for (const std::string value : {" C\t", "K", "", "C\r", "CF", "C and more", "C\nx"}) {
                CAPTURE(value);
                CHECK_FALSE(units(k, value));
            }
        }
        // A null member adds no alternative: the detector would read `null` back as the text.
        const OutputConstraint with_null = with_units(R"({"enum":["C","F",null]})");
        CHECK(units(with_null, "C"));
        CHECK_FALSE(units(with_null, "null"));
        // Literals the value text cannot carry are left out, the others stay.
        const OutputConstraint unwritable = with_units(R"({"enum":["a\n</parameter>b","C\r","x\r\ny","F"]})");
        CHECK(units(unwritable, "F"));
        CHECK_FALSE(units(unwritable, "x\r\ny"));
        CHECK_FALSE(units(unwritable, "x\ny"));
        // No writable literal: an optional key is left out; a required one makes the constraint inconsistent.
        const OutputConstraint none_left = with_units(R"({"enum":["C\r"]})");
        CHECK(accepts(none_left, call("get_weather", {param("city", "Oslo")})));
        CHECK_FALSE(units(none_left, "C"));
        CHECK_FALSE(units(none_left, "C\r"));
        const ConstraintTool required_none{
            "get_weather", schema(R"({"type":"object","properties":{"units":{"enum":["C\r"]}},"required":["units"]})")};
        CHECK_THROWS_AS(
            ttiom::chat::qwen4::output_grammar(with_calls(Calls::optional, {required_none})), std::invalid_argument);
    }

    TEST_CASE("integer, number, boolean, null, object and array values: their JSON, nothing else") {
        const OutputConstraint c = with_calls(Calls::optional, {record});
        const auto ok = [&](const std::string& key, const std::string& value) {
            return accepts(c, call("record", {param(key, value)}));
        };
        CHECK(ok("i", "42"));
        CHECK(ok("i", "-7"));
        CHECK(ok("f", "2.5"));
        CHECK(ok("f", "1e3"));
        CHECK(ok("b", "true"));
        CHECK(ok("b", "false"));
        CHECK(ok("n", "null"));
        CHECK(ok("a", "[1, 2]"));
        CHECK(ok("a", "[]"));
        CHECK(ok("o", R"({"z": 1})"));
        CHECK(ok("o", "{}"));
        // A quoted number, outer whitespace, non-JSON and mistyped JSON.
        CHECK_FALSE(ok("i", "\"42\""));
        CHECK_FALSE(ok("f", "\"2.5\""));
        CHECK_FALSE(ok("i", " 42"));
        CHECK_FALSE(ok("i", "42 "));
        CHECK_FALSE(ok("i", "42\n"));
        CHECK_FALSE(ok("i", "\n42"));
        CHECK_FALSE(ok("i", "forty"));
        CHECK_FALSE(ok("i", "2.5"));
        CHECK_FALSE(ok("i", ""));
        CHECK_FALSE(ok("b", "True"));
        CHECK_FALSE(ok("n", "None"));
        CHECK_FALSE(ok("a", "[1, \"x\"]"));
        CHECK_FALSE(ok("a", "[1,"));
        CHECK_FALSE(ok("o", R"({"z": "1"})"));
        CHECK_FALSE(ok("o", "{z: 1}"));
    }

    TEST_CASE("a schema with no type: its JSON value (the detector's None kind)") {
        const OutputConstraint c = with_calls(Calls::optional, {record});
        for (const std::string value : {"1", "\"text\"", "null", R"({"a": [true]})", "[]"}) {
            CAPTURE(value);
            CHECK(accepts(c, call("record", {param("any", value)})));
        }
        CHECK_FALSE(accepts(c, call("record", {param("any", "text")})));
        CHECK_FALSE(accepts(c, call("record", {param("any", " 1")})));
    }

    TEST_CASE("the same constraint gives the same text; no end token is named") {
        OutputConstraint c = with_reasoning(with_calls(Calls::optional, {weather, search, record}));
        c.json = schema(R"({"type":"object","properties":{"a":{"type":"integer"}}})");
        const std::string text = ttiom::chat::qwen4::output_grammar(c);
        CHECK(text == ttiom::chat::qwen4::output_grammar(c));
        const OutputConstraint copy = c;
        CHECK(ttiom::chat::qwen4::output_grammar(copy) == text);
        // The engine ends the turn at an end token (refusal 6 forbids naming one); the grammar names only Qwen's
        // tool-call and reasoning specials.
        for (const OutputConstraint& k : {c, with_calls(Calls::required, {weather}), OutputConstraint{}}) {
            const std::string t = ttiom::chat::qwen4::output_grammar(k);
            CHECK(t.find("<|im_end|>") == std::string::npos);
            CHECK(t.find("<|endoftext|>") == std::string::npos);
            CHECK(t.find("<|im_start|>") == std::string::npos);
        }
        CHECK(text.find(R"(<"<tool_call>">)") != std::string::npos);
        CHECK(text.find(R"(<"</tool_call>">)") != std::string::npos);
    }

    TEST_CASE("inconsistent constraints throw") {
        using ttiom::chat::qwen4::output_grammar;
        CHECK_THROWS_AS(output_grammar(with_calls(Calls::optional)), std::invalid_argument);
        CHECK_THROWS_AS(output_grammar(with_calls(Calls::required)), std::invalid_argument);
        OutputConstraint unknown_first = with_calls(Calls::required, {weather});
        unknown_first.first_tool = "search";
        CHECK_THROWS_AS(output_grammar(unknown_first), std::invalid_argument);
        CHECK_THROWS_AS(output_grammar(with_calls(Calls::optional, {{"bad\xFF", nullptr}})), std::invalid_argument);
        ConstraintTool bad_key{"f", schema(R"({"properties":{}})")};
        bad_key.parameters["properties"]["bad\xFF"] = ordered_json::object();
        CHECK_THROWS_AS(output_grammar(with_calls(Calls::optional, {bad_key})), std::invalid_argument);
        // Calls::none ignores tools and first_tool.
        OutputConstraint none_first;
        none_first.first_tool = "g";
        CHECK_NOTHROW(matcher_for(none_first));
    }

    TEST_CASE(
        "a grammar over a limit is loosened: every schema any JSON value, names, the key rule and value text kept") {
        ordered_json values = ordered_json::array();
        for (int i = 0; i < 100'000; ++i) {
            values.push_back(10'000'000 + i);  // 8 digits each: the exact grammar is over 1 MiB
        }
        const ConstraintTool big{
            "pick",
            {{"type", "object"},
             {"properties",
              {{"v", {{"enum", values}}},
               {"n", {{"type", "integer"}}},
               {"s", {{"type", "string"}}},
               {"e", {{"enum", {"C", "F"}}}}}},
             {"required", {"v"}}}};
        OutputConstraint c = with_calls(Calls::optional, {big});
        c.json = schema(R"({"type":"integer"})");
        const ttiom::test::CpuTimer cpu;
        const std::string text = ttiom::chat::qwen4::output_grammar(c);
        const auto m = ttiom::test::chat::matcher_for_text(text, ttiom::test::chat::qwen4::vocabulary());
        const double s = cpu.seconds();
        MESSAGE("build and compile: " << s * 1000 << " ms CPU, " << text.size() << " bytes");
        CHECK(s < 1.0 * ttiom::test::time_scale());
        CHECK(text.size() < 1'048'576);  // the exact grammar is over 1 MiB
        const auto ok = [&](const std::string& out) { return refusal(m, out).empty(); };
        const auto one = [](const std::vector<std::string>& params) { return "\n" + call("pick", params); };
        const std::string v = param("v", "1");
        CHECK(refusal(m, one({param("v", R"({"any": [1, "x"]})")})) == "");
        CHECK(ok(one({v, param("n", R"("text")")})));
        CHECK(ok(one({v, param("s", "free\ntext")})));
        CHECK(ok(one({v, param("e", "K")})));          // a string enum takes the value text again
        CHECK(ok(R"({"a": null})"));                   // the content schema too
        CHECK_FALSE(ok(one({v, param("s", "a\r")})));  // the value text stays
        CHECK_FALSE(ok(one({v, param("n", "x")})));    // still JSON
        CHECK_FALSE(ok(one({v, param("w", "1")})));    // the keys stay: undeclared,
        CHECK_FALSE(ok(one({param("n", "1")})));       // required,
        CHECK_FALSE(ok(one({param("n", "1"), v})));    // in order,
        CHECK_FALSE(ok(one({v, v})));                  // once
        CHECK_FALSE(ok("\n" + call("other")));         // and the names
    }
}
