// SPDX-License-Identifier: Apache-2.0

// Qwen's OutputParser over hand-written token streams (007-QWEN4-35B/QWEN-CHAT-FORMAT/PARSER spec § Tests): the rows
// of § Tokens and blocks, § Events and § Values the oracle cases cannot reach, each checking the exact event
// sequence, shown one event per line by show().

#include <doctest/doctest.h>

#include <initializer_list>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "chat/parser_stream.hpp"
#include "chat/qwen4/format.hpp"

namespace {

using namespace ttiom::test::chat;
using ttiom::chat::ConstraintTool;
using ttiom::chat::ordered_json;
using ttiom::chat::ParserOptions;
using ttiom::chat::Start;
using Tok = ttiom::protocol::TokenEvent;
using Toks = std::vector<Tok>;

const std::string OPEN = "<tool_call>";
const std::string CLOSE = "</tool_call>";
const std::string THINK_END = "</think>";
const std::string IM_END = "<|im_end|>";
const std::string EOT = "<|endoftext|>";

// f(s: string, i: integer, n: number, b: boolean, o: object, a: array, z: null); g(): no parameters.
std::vector<ConstraintTool> tools() {
    return {
        {"f",
         ordered_json::parse(R"({"type": "object", "properties": {"s": {"type": "string"}, "i": {"type": "integer"},
             "n": {"type": "number"}, "b": {"type": "boolean"}, "o": {"type": "object"}, "a": {"type": "array"},
             "z": {"type": "null"}}})")},
        {"g", ordered_json()},
    };
}

ParserOptions options(Start::Kind kind = Start::Kind::content, std::string tool = {}) {
    return {Start{kind, std::move(tool)}, std::nullopt, false, tools()};
}

Run parse(const ParserOptions& o, const Toks& tokens, bool length = false) {
    const auto parser = ttiom::chat::qwen4::make_parser(o);
    return run(*parser, tokens, length);
}
std::string shown(const ParserOptions& o, const Toks& tokens, bool length = false) {
    return show(parse(o, tokens, length).events);
}

Toks cat(std::initializer_list<Toks> parts) {
    Toks out;
    for (const auto& p : parts) {
        out.insert(out.end(), p.begin(), p.end());
    }
    return out;
}

// A block: <tool_call>, the plain text, </tool_call>.
Toks block(const std::string& text) { return {flag(OPEN), tok(text), flag(CLOSE)}; }
std::string call_text(const std::string& name, const std::string& params = {}) {
    return "\n<function=" + name + ">\n" + params + "</function>\n";
}
std::string param(const std::string& key, const std::string& value) {
    return "<parameter=" + key + ">\n" + value + "\n</parameter>\n";
}

std::string lines(std::initializer_list<std::string> ls) {
    std::string s;
    for (const auto& l : ls) {
        s += l + "\n";
    }
    return s;
}

const std::string MALFORMED = "W:tool_call_malformed:";

}  // namespace

TEST_SUITE("qwen4_output_parser") {
    TEST_CASE("</think> ends reasoning, not counted; elsewhere it is text") {
        const Run r =
            parse(options(Start::Kind::reasoning), {tok("a"), tok("b"), flag(THINK_END), tok("c"), flag(THINK_END)});
        // Deltas merge within one push only.
        CHECK(show(r.events) == lines({R"(R"a")", R"(R"b")", R"(C"c")", R"(C"</think>")"}));
        CHECK(r.summary.reasoning_tokens == 2);
        CHECK(r.after == std::vector<std::size_t>{1, 2, 2, 3, 4, 4});
    }

    TEST_CASE("a fused prefix on each special is text of the state before it") {
        CHECK(
            shown(
                options(Start::Kind::reasoning),
                {flag("x</think>"),
                 flag("y<tool_call>"),
                 tok(call_text("g")),
                 flag("</function>\n</tool_call>"),
                 flag("z<|im_end|>")}) == lines({R"(R"x")", R"(C"y")", "S0:g:", R"(A0"{}")", R"(D0+"{}")"}));
        // The prefix of </tool_call> closes the block's text: `</function>\n` fused into it.
        CHECK(
            shown(options(), {flag(OPEN), tok("\n<function=g>\n"), flag("</function>\n</tool_call>")}) ==
            lines({"S0:g:", R"(A0"{}")", R"(D0+"{}")"}));
        CHECK(shown(options(), {tok("a"), flag("b<|endoftext|>"), tok("c")}) == lines({R"(C"a")", R"(C"b")"}));
    }

    TEST_CASE("an end id mid-output: later tokens are ignored") {
        const Run r = parse(options(Start::Kind::reasoning), {tok("a"), flag(IM_END), tok("b"), flag(THINK_END)});
        CHECK(show(r.events) == lines({R"(R"a")"}));
        CHECK(r.summary.reasoning_tokens == 2);
        CHECK(shown(options(), {tok("a"), flag(EOT), flag(OPEN)}) == lines({R"(C"a")"}));
    }

    TEST_CASE("other specials, <tool_call> in reasoning, </tool_call> outside a block are text") {
        CHECK(
            shown(
                options(Start::Kind::reasoning),
                {flag("<|im_start|>"), flag(OPEN), flag(CLOSE), flag(THINK_END), flag("<think>"), flag(CLOSE)}) ==
            lines(
                {R"(R"<|im_start|>")",
                 R"(R"<tool_call>")",
                 R"(R"</tool_call>")",
                 R"(C"<think>")",
                 R"(C"</tool_call>")"}));
        // In a value: value text; in the blocks state outside a block: dropped.
        CHECK(
            shown(
                options(),
                cat(
                    {{flag(OPEN),
                      tok("\n<function=f>\n<parameter=s>\na"),
                      flag("<think>"),
                      tok("\n</parameter>\n</function>\n"),
                      flag(CLOSE),
                      flag("<think>"),
                      tok("x"),
                      flag(CLOSE)}})) ==
            lines({"S0:f:", R"(A0"{"s": "a")", R"(A0"<think>")", R"(A0""")", R"(A0"}")", R"(D0+"{"s": "a<think>"}")"}));
    }

    TEST_CASE("a plain-text <tool_call> stays content") {
        CHECK(
            shown(options(), {tok("see <tool_call>\n<function=g>\n</function>\n</tool_call>")}) ==
            lines({R"(C"see <tool_call>↵<function=g>↵</function>↵</tool_call>")"}));
    }

    TEST_CASE("text between and after calls is dropped") {
        const Run r = parse(
            options(),
            cat(
                {{tok("Hi.")},
                 block(call_text("g")),
                 {tok("between")},
                 block(call_text("g")),
                 {tok("after"), flag("<think>")}}));
        CHECK(
            show(r.events) ==
            lines({R"(C"Hi.")", "S0:g:", R"(A0"{}")", R"(D0+"{}")", "S1:g:", R"(A1"{}")", R"(D1+"{}")"}));
        CHECK(r.summary.complete_calls == 2);
        CHECK_FALSE(r.summary.malformed);
    }

    TEST_CASE("\\r\\n in markup and in values") {
        CHECK(
            shown(
                options(),
                block("\r\n<function= f >\r\n<parameter=s>\r\na\r\nb\r\n</parameter>\r\n"
                      "<parameter=i>\r\n3\r\n</parameter>\r\n</function>\r\n")) ==
            lines({"S0:f:", R"(A0"{"s": "a\nb", "i": 3")", R"(A0"}")", R"(D0+"{"s": "a\nb", "i": 3}")"}));
        // A `\r` split from its `\n` by the cut, and a lone `\r` kept.
        CHECK(
            shown(
                options(),
                {flag(OPEN),
                 tok("\n<function=f>\n<parameter=s>\na\r"),
                 tok("\nb\r"),
                 tok("c\r"),
                 tok("\n</parameter>\n</function>\n"),
                 flag(CLOSE)}) ==
            lines(
                {"S0:f:",
                 R"(A0"{"s": "a")",
                 R"(A0"\nb")",
                 R"(A0"\rc")",
                 R"(A0""")",
                 R"(A0"}")",
                 R"(D0+"{"s": "a\nb\rc"}")"}));
    }

    TEST_CASE("a NAME is stripped as str.strip()") {
        CHECK(
            shown(options(), block("\n<function=\xc2\xa0 g\t\xe3\x80\x80>\n</function>\n")) ==
            lines({"S0:g:", R"(A0"{}")", R"(D0+"{}")"}));
    }

    TEST_CASE("each malformed reason: a warning, malformed, the block's text dropped, later blocks parsed") {
        const auto check_malformed = [](const std::string& text, const std::string& reason) {
            CAPTURE(text);
            const Run r = parse(options(), cat({block(text), block(call_text("g"))}));
            CHECK(show(r.events) == lines({MALFORMED + reason, "S0:g:", R"(A0"{}")", R"(D0+"{}")"}));
            CHECK(r.summary.malformed);
            CHECK(r.summary.complete_calls == 1);
        };
        check_malformed("\n<func=g>\n</function>\n", "not <function=NAME>");
        check_malformed("<function=g>\n</function>\n", "not <function=NAME>");
        check_malformed("\n<function", "not <function=NAME>");
        check_malformed("\n<function=g", "not <function=NAME>");
        check_malformed("\n<function= \t>\n</function>\n", "an empty function name");
        check_malformed(
            "\n<function=" + std::string(1025, 'x') + ">\n</function>\n",
            "a function name without >\\n within 1024 bytes");
        // A started call ends incomplete.
        const auto check_started = [](const std::string& text, const std::string& reason, const std::string& args) {
            CAPTURE(text);
            const Run r = parse(options(), block(text));
            CHECK(show(r.events) == lines({"S0:f:", args, "D0-" + args.substr(2), MALFORMED + reason}));
            CHECK(r.summary.malformed);
            CHECK(r.summary.complete_calls == 0);
        };
        check_started(
            "\n<function=f>\n<parameter=s>\nab</function>\n",
            "</tool_call> inside a parameter value",
            R"(A0"{"s": "ab</function>")");  // the held `\n` is not sent
        check_started(
            "\n<function=f>\n<parameter=i>\n1\n</parameter>\n</func>\n",
            "a body that does not end in </function>",
            R"(A0"{"i": 1")");
        check_started(
            "\n<function=f>\n<parameter=i>\n1\n</parameter>\n</function>\nx",
            "a body that does not end in </function>",
            R"(A0"{"i": 1")");
        // <tool_call> inside a block, a value included, ends it as malformed.
        CHECK(
            shown(options(), cat({{flag(OPEN), tok("\n<function=f>\n<parameter=s>\nab")}, block(call_text("g"))})) ==
            lines(
                {"S0:f:",
                 R"(A0"{"s": "ab")",
                 R"(D0-"{"s": "ab")",
                 MALFORMED + "<tool_call> inside a block",
                 "S1:g:",
                 R"(A1"{}")",
                 R"(D1+"{}")"}));
    }

    TEST_CASE("a NAME exactly 1024 bytes long is one") {
        const std::string name(1024, 'n');
        CHECK(
            shown(options(), block("\n<function=" + name + ">\r\n</function>\n")) ==
            lines({"S0:" + name + ":", R"(A0"{}")", R"(D0+"{}")"}));
    }

    TEST_CASE("finish inside a block: with and without length") {
        const Toks cut_call{flag(OPEN), tok("\n<function=f>\n<parameter=s>\nab\n</para")};
        const Run r = parse(options(), cut_call);
        CHECK(
            show(r.events) == lines(
                                  {"S0:f:",
                                   R"(A0"{"s": "ab")",
                                   R"(A0"\n</para")",
                                   R"(D0-"{"s": "ab\n</para")",
                                   MALFORMED + "the output ended inside a block"}));
        CHECK(r.summary.malformed);
        const Run l = parse(options(), cut_call, /*length=*/true);
        CHECK(show(l.events) == lines({"S0:f:", R"(A0"{"s": "ab")", R"(A0"\n</para")", R"(D0-"{"s": "ab\n</para")"}));
        CHECK(l.summary.malformed);
        // Before the head: no call.
        CHECK(shown(options(), {flag(OPEN), tok("\n<funct")}, true) == "");
        CHECK(
            shown(options(), {flag(OPEN), tok("\n<funct")}) == lines({MALFORMED + "the output ended inside a block"}));
    }

    TEST_CASE("the calls start: in a block after <tool_call>\\n") {
        CHECK(
            shown(
                options(Start::Kind::calls),
                {tok("<function=f>\n<parameter=i>\n7\n</parameter>\n</function>\n"), flag(CLOSE), flag(IM_END)}) ==
            lines({"S0:f:", R"(A0"{"i": 7")", R"(A0"}")", R"(D0+"{"i": 7}")"}));
    }

    TEST_CASE("the invoke start: CallStart forced at the first push or finish, no allowed check") {
        ParserOptions o = options(Start::Kind::invoke, "f");
        o.allowed_tools = std::set<std::string>{"g"};
        const Run r = parse(o, {tok("<parameter=i>\n7\n</parameter>\n</function>\n"), flag(CLOSE)});
        CHECK(show(r.events) == lines({"S0:f:", R"(A0"{"i": 7")", R"(A0"}")", R"(D0+"{"i": 7}")"}));
        CHECK(r.after.front() == 2);
        CHECK(shown(o, {}, true) == lines({"S0:f:", R"(D0-"")"}));
    }

    TEST_CASE("allowed_tools: a refused call is content, with tool_not_allowed") {
        ParserOptions o = options();
        o.allowed_tools = std::set<std::string>{"g"};
        const std::string f = call_text("f", param("i", "1"));
        CHECK(
            shown(o, cat({block(f), block(call_text("g"))})) ==
            lines(
                {R"(C"<tool_call>)" +
                     std::string("↵<function=f>↵<parameter=i>↵1↵</parameter>↵</function>↵</tool_call>\""),
                 "W:tool_not_allowed:f",
                 "S0:g:",
                 R"(A0"{}")",
                 R"(D0+"{}")"}));
        // Malformed, it is dropped like any malformed block.
        CHECK(shown(o, block("\n<function=f>\nx")) == lines({MALFORMED + "a body that does not end in </function>"}));
    }

    TEST_CASE("single_call: a call after the returned one is dropped") {
        ParserOptions o = options();
        o.single_call = true;
        const Run r = parse(o, cat({block(call_text("g")), block(call_text("f", param("i", "1")))}));
        CHECK(show(r.events) == lines({"S0:g:", R"(A0"{}")", R"(D0+"{}")", "W:extra_tool_call_dropped:f"}));
        CHECK(r.summary.complete_calls == 1);
    }

    TEST_CASE("allowed_tools and single_call together") {
        ParserOptions o = options();
        o.single_call = true;
        o.allowed_tools = std::set<std::string>{"g"};
        CHECK(
            shown(o, cat({block(call_text("f")), block(call_text("g")), block(call_text("g"))})) ==
            lines(
                {R"(C"<tool_call>↵<function=f>↵</function>↵</tool_call>")",
                 "W:tool_not_allowed:f",
                 "S0:g:",
                 R"(A0"{}")",
                 R"(D0+"{}")",
                 "W:extra_tool_call_dropped:g"}));
    }

    TEST_CASE("a repeated KEY: both pairs kept, in order") {
        CHECK(
            shown(options(), block(call_text("f", param("i", "1") + param("s", "x") + param("i", "2")))) ==
            lines({"S0:f:", R"(A0"{"i": 1, "s": "x", "i": 2")", R"(A0"}")", R"(D0+"{"i": 1, "s": "x", "i": 2}")"}));
    }

    TEST_CASE("a string value streams per token, holding back a tail that could begin \\n</parameter>") {
        const Run r = parse(
            options(),
            {flag(OPEN),
             tok("\n<function=f>\n<parameter=s>\n"),
             tok("a\n</par"),
             tok("t"),
             tok("x\n"),
             tok("</parameter>"),
             tok("\n</function>\n"),
             flag(CLOSE)});
        CHECK(
            show(r.events) == lines(
                                  {"S0:f:",
                                   R"(A0"{"s": "a")",
                                   R"(A0"\n</part")",
                                   R"(A0"x")",
                                   R"(A0""")",
                                   R"(A0"}")",
                                   R"(D0+"{"s": "a\n</partx"}")"}));
        CHECK(r.after == std::vector<std::size_t>{0, 1, 2, 3, 4, 5, 5, 7, 7});
        // An empty value.
        CHECK(
            shown(options(), block(call_text("f", param("s", "")))) ==
            lines({"S0:f:", R"(A0"{"s": """)", R"(A0"}")", R"(D0+"{"s": ""}")"}));
    }

    TEST_CASE("markup in values and keys") {
        // `<parameter=` not at a line start is ignored text; a KEY may hold `>` not followed by `\n`.
        CHECK(
            shown(options(), block(call_text("f", "x<parameter=s>\n1\n</parameter>\n" + param("a>b", "2")))) ==
            lines({"S0:f:", R"(A0"{"a>b": 2")", R"(A0"}")", R"(D0+"{"a>b": 2}")"}));
        // An opener without `>\n` within 1024 bytes is ignored text; a parameter after it inside is read.
        CHECK(
            shown(options(), block(call_text("f", "<parameter=" + std::string(1100, 'k') + "\n" + param("i", "4")))) ==
            lines({"S0:f:", R"(A0"{"i": 4")", R"(A0"}")", R"(D0+"{"i": 4}")"}));
    }

    TEST_CASE("each kind: a value it types and one it keeps raw") {
        const auto args = [](const std::string& key, const std::string& value) {
            const Run r = parse(options(), block(call_text("f", param(key, value))));
            return std::get<ttiom::chat::CallDone>(r.events.back()).arguments;
        };
        CHECK(args("s", "42") == R"({"s": "42"})");
        CHECK(args("i", "3.0") == R"({"i": 3})");
        CHECK(args("i", "2.5") == R"({"i": "2.5"})");
        CHECK(args("n", "1e400") == R"({"n": Infinity})");
        CHECK(args("n", "x") == R"({"n": "x"})");
        CHECK(args("b", "false") == R"({"b": false})");
        CHECK(args("b", "0") == R"({"b": "0"})");
        CHECK(args("o", R"({"k": [1]})") == R"({"o": {"k": [1]}})");
        CHECK(args("o", "[]") == R"({"o": "[]"})");
        CHECK(args("a", "[1, 2]") == R"({"a": [1, 2]})");
        CHECK(args("a", "{}") == R"({"a": "{}"})");
        CHECK(args("z", "null") == R"({"z": null})");
        CHECK(args("z", "nil") == R"({"z": "nil"})");
        CHECK(args("other", "[1.50]") == R"({"other": [1.5]})");  // no schema: as loaded
        CHECK(args("other", "two words") == R"({"other": "two words"})");
    }

    TEST_CASE("a tool missing from tools, or without properties: values as loaded") {
        CHECK(
            shown(options(), block(call_text("h", param("s", "5")))) ==
            lines({"S0:h:", R"(A0"{"s": 5")", R"(A0"}")", R"(D0+"{"s": 5}")"}));
        CHECK(
            shown(options(), block(call_text("g", param("s", "true")))) ==
            lines({"S0:g:", R"(A0"{"s": true")", R"(A0"}")", R"(D0+"{"s": true}")"}));
    }
}
