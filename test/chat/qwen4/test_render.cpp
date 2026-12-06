// SPDX-License-Identifier: Apache-2.0

// qwen4::render (007-QWEN4-35B/QWEN-CHAT-FORMAT/RENDER): every encoding case of encoding_oracle.py renders to the
// vendored encoder's parts and to the segments its tags give (the Spec's table); hand-written cases for the marks, the
// effort mapping, the server additions and each RenderError, expected from encoding_qwen4.py's texts.

#include <doctest/doctest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "cases.hpp"
#include "chat/qwen4/format.hpp"
#include "ttiom/chat/chat.hpp"

namespace {

using namespace ttiom::chat;
using ttiom::protocol::Part;
using ttiom::protocol::Parts;
using ttiom::protocol::Special;
using K = Segment::Kind;
namespace cases = ttiom::test::chat::qwen4;

std::string describe(const Part& p) {
    if (const auto* s = std::get_if<Special>(&p)) {
        return "{special " + s->name + "}";
    }
    return "\"" + std::get<std::string>(p) + "\"";
}

std::string describe(const Segment& s) {
    return std::string(name(s.kind)) + " end=" + std::to_string(s.end) + " message=" + std::to_string(s.message) +
           " tool=" + s.tool;
}

// The parts must match item for item; the first difference is reported.
void check_parts(const Parts& got, const Parts& expected) {
    const std::size_t n = std::min(got.parts.size(), expected.parts.size());
    for (std::size_t i = 0; i < n; ++i) {
        if (got.parts[i] != expected.parts[i]) {
            CAPTURE(i);
            CHECK(describe(got.parts[i]) == describe(expected.parts[i]));
            return;
        }
    }
    CHECK(got.parts.size() == expected.parts.size());
}

void check_segments(const std::vector<Segment>& got, const std::vector<Segment>& expected) {
    const std::size_t n = std::min(got.size(), expected.size());
    for (std::size_t i = 0; i < n; ++i) {
        if (!(got[i] == expected[i])) {
            CAPTURE(i);
            CHECK(describe(got[i]) == describe(expected[i]));
            return;
        }
    }
    CHECK(got.size() == expected.size());
}

// The name of the call a tool result answers: the first call with its id in the nearest assistant message before it.
std::string answered_call(const Chat& chat, int message) {
    const Message& m = chat.messages.at(static_cast<std::size_t>(message));
    for (int i = message - 1; i >= 0; --i) {
        const Message& a = chat.messages[static_cast<std::size_t>(i)];
        if (a.role != Role::assistant) {
            continue;
        }
        for (const ToolCall& c : a.tool_calls) {
            if (!m.tool_call_id.empty() && c.id == m.tool_call_id) {
                return c.name;
            }
        }
        return "";
    }
    return "";
}

// The segments the Spec's table gives for the encoder's tagged segments of a case (empty ones skipped).
std::vector<Segment> expected_segments(const cases::EncodingCase& c) {
    std::vector<Segment> out;
    std::vector<int> opened_calls(c.chat.messages.size() + 1, 0);
    for (const cases::EncoderSegment& s : c.segments) {
        if (s.begin == s.end) {
            continue;
        }
        const std::string_view tag = s.tag;
        const std::string_view group = tag.substr(0, tag.find('/'));
        const Part& first = c.parts.parts.at(static_cast<std::size_t>(s.begin));
        K kind = K::system;
        std::string tool;
        bool fresh = false;
        if (tag.ends_with("/role")) {
            if (first == Part{Special{"<|im_start|>"}}) {
                kind = group == "sys"    ? K::system
                       : group == "user" ? K::user
                       : group == "tool" ? K::tool_result
                                         : K::reasoning;
                if (kind == K::tool_result) {
                    tool = answered_call(c.chat, s.message);
                }
            } else if (group == "asst") {
                kind = K::eos;
            } else {
                REQUIRE(!out.empty());
                kind = out.back().kind;
                tool = out.back().tool;
            }
        } else if (group == "sys") {
            kind = K::system;
        } else if (tag == "tools/schema") {
            kind = K::tool_schema;
            tool = ordered_json::parse(std::get<std::string>(first)).at("function").at("name").get<std::string>();
            fresh = true;
        } else if (group == "tools") {
            kind = K::tools;
        } else if (group == "user") {
            kind = K::user;
        } else if (group == "tool") {
            kind = K::tool_result;
            tool = answered_call(c.chat, s.message);
        } else if (tag == "asst/think") {
            kind = K::reasoning;
        } else if (tag == "asst/content") {
            kind = K::content;
        } else if (group == "tc") {
            kind = K::tool_call;
            const auto m = static_cast<std::size_t>(s.message);
            fresh = tag == "tc/open";
            opened_calls.at(m) += fresh ? 1 : 0;
            tool = c.chat.messages.at(m).tool_calls.at(static_cast<std::size_t>(opened_calls[m] - 1)).name;
        } else if (tag == "gen" || tag == "forced") {
            kind = K::generation_prompt;
        } else {
            FAIL("unknown encoder tag " << tag);
        }
        if (!fresh && !out.empty() && out.back().kind == kind && out.back().message == s.message &&
            out.back().tool == tool) {
            out.back().end = s.end;
        } else {
            out.push_back(Segment{kind, s.end, s.message, tool});
        }
    }
    return out;
}

Message msg(Role role, std::string text) { return Message{role, {Block{Block::Kind::text, std::move(text)}}}; }

Message tool_result(std::string id, std::string text) {
    Message m = msg(Role::tool, std::move(text));
    m.tool_call_id = std::move(id);
    return m;
}

Message assistant(std::string content, std::optional<std::string> reasoning, std::vector<ToolCall> calls = {}) {
    Message m = msg(Role::assistant, std::move(content));
    m.reasoning = std::move(reasoning);
    m.tool_calls = std::move(calls);
    return m;
}

ordered_json weather() {
    return ordered_json::parse(
        R"({"type": "function", "function": {"name": "get_weather", "description": "Get the weather",)"
        R"( "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}})");
}
ordered_json time_tool() { return ordered_json::parse(R"({"type": "function", "function": {"name": "get_time"}})"); }

Chat chat_of(std::vector<Message> messages, Mode mode = Mode::thinking, Effort effort = Effort::high) {
    Chat c;
    c.messages = std::move(messages);
    c.mode = mode;
    c.effort = effort;
    return c;
}

const Parts& parts_of(const Rendered& r) { return std::get<Parts>(r.prompt); }

Part sp(std::string name) { return Special{std::move(name)}; }

const std::string TOOLS_PROSE =
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const std::string TOOLS_PROSE2 = "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
const std::string TOOLS_EXAMPLE =
    "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n";

std::string effort_text(const std::string& e) { return "Reasoning effort is set to " + e + "."; }

// The parts of the inserted effort turn without tools.
std::vector<Part> effort_turn(const std::string& e) {
    return {sp("<|im_start|>"), std::string("system\n"), effort_text(e), sp("<|im_end|>"), std::string("\n")};
}

std::string param_of(const Chat& chat) {
    try {
        qwen4::render(chat);
    } catch (const RenderError& e) {
        return e.param;
    }
    return "(rendered)";
}

}  // namespace

// The suites stand outside the anonymous namespace: cppcheck 2.13 fails to parse a TEST_SUITE inside one.
TEST_SUITE("qwen4_render") {
    TEST_CASE("every encoding case renders to the encoder's parts and segments") {
        int rendered = 0, refused = 0;
        for (const cases::EncodingCase& c : cases::encoding_cases()) {
            CAPTURE(c.name);
            if (c.error) {
                ++refused;
                CHECK_THROWS_AS(qwen4::render(c.chat), RenderError);
                continue;
            }
            ++rendered;
            const Rendered r = qwen4::render(c.chat);
            check_parts(std::get<Parts>(r.prompt), c.parts);
            check_segments(r.segments, expected_segments(c));
        }
        CHECK(rendered > 0);
        CHECK(refused > 0);
    }
    TEST_CASE("marks: the effort turn with tools, continued by a client system message") {
        Chat c = chat_of({msg(Role::system, "S"), msg(Role::user, "Hi")});
        c.tools = ordered_json::array({weather()});
        const Rendered r = qwen4::render(c);
        const std::string schema =
            R"({"type": "function", "function": {"name": "get_weather", "description": "Get the weather", )"
            R"("parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}})";
        check_parts(parts_of(r), Parts{{sp("<|im_start|>"),    std::string("system\n"),
                                        effort_text("xhigh"),  std::string("\n\n"),
                                        TOOLS_PROSE,           schema,
                                        std::string("\n"),     TOOLS_PROSE2,
                                        sp("<tool_call>"),     std::string("\n"),
                                        TOOLS_EXAMPLE,         sp("</tool_call>"),
                                        sp("<|im_end|>"),      std::string("\n"),
                                        sp("<|im_start|>"),    std::string("system\n"),
                                        std::string("S"),      sp("<|im_end|>"),
                                        std::string("\n"),     sp("<|im_start|>"),
                                        std::string("user\n"), std::string("Hi"),
                                        sp("<|im_end|>"),      std::string("\n"),
                                        sp("<|im_start|>"),    std::string("assistant\n"),
                                        sp("<think>")}});
        check_segments(
            r.segments,
            {{K::system, 4, -1, ""},
             {K::tools, 5, -1, ""},
             {K::tool_schema, 6, -1, "get_weather"},
             {K::tools, 14, -1, ""},
             {K::system, 19, 0, ""},
             {K::user, 24, 1, ""},
             {K::generation_prompt, 27, -1, ""}});
        CHECK(r.anchor == 19);
        CHECK(r.history_end == 24);
        CHECK(r.message_ends == std::vector<std::int64_t>{19, 24});
        REQUIRE(r.tools.size() == 1);
        CHECK(r.tools[0].name == "get_weather");
        CHECK(r.tools[0].parameters == weather()["function"]["parameters"]);
        CHECK(r.start.kind == Start::Kind::reasoning);
    }

    TEST_CASE("marks: a developer message is a system turn") {
        const Rendered r =
            qwen4::render(chat_of({msg(Role::developer, "D"), msg(Role::user, "Hi")}, Mode::thinking, Effort::low));
        std::vector<Part> expected = effort_turn("low");
        for (const Part& p :
             {sp("<|im_start|>"),
              Part{std::string("system\n")},
              Part{std::string("D")},
              sp("<|im_end|>"),
              Part{std::string("\n")}}) {
            expected.push_back(p);
        }
        const auto& p = parts_of(r).parts;
        REQUIRE(p.size() >= expected.size());
        CHECK(std::vector<Part>(p.begin(), p.begin() + static_cast<std::ptrdiff_t>(expected.size())) == expected);
        check_segments(
            r.segments,
            {{K::system, 5, -1, ""}, {K::system, 10, 0, ""}, {K::user, 15, 1, ""}, {K::generation_prompt, 18, -1, ""}});
        CHECK(r.anchor == 10);
        CHECK(r.history_end == 15);
        CHECK(r.message_ends == std::vector<std::int64_t>{10, 15});
    }

    TEST_CASE("marks: reasoning, content and two calls, then the generation prompt after the closed turn") {
        const Rendered r = qwen4::render(chat_of(
            {msg(Role::user, "Q"),
             assistant("A", "R", {{"c1", "get_weather", "", R"({"city": "Paris"})"}, {"c2", "get_time", "", "{}"}})}));
        const auto& p = parts_of(r).parts;
        REQUIRE(p.size() == 29);
        CHECK(p[13] == Part{std::string("R")});
        CHECK(p[15] == Part{std::string("A")});
        CHECK(
            p[18] == Part{std::string("<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n")});
        CHECK(p[22] == Part{std::string("<function=get_time>\n</function>\n")});
        check_segments(
            r.segments,
            {{K::system, 5, -1, ""},
             {K::user, 10, 0, ""},
             {K::reasoning, 15, 1, ""},
             {K::content, 16, 1, ""},
             {K::tool_call, 20, 1, "get_weather"},
             {K::tool_call, 24, 1, "get_time"},
             {K::eos, 26, 1, ""},
             {K::generation_prompt, 29, -1, ""}});
        CHECK(r.anchor == 5);
        CHECK(r.history_end == 26);
        CHECK(r.message_ends == std::vector<std::int64_t>{10, 26});
    }

    TEST_CASE("marks: tool results answered out of call order render in call order") {
        const Rendered r = qwen4::render(chat_of(
            {msg(Role::user, "Q"),
             assistant("", std::nullopt, {{"a", "get_weather", "", "{}"}, {"b", "get_time", "", "{}"}}),
             tool_result("b", "B"),
             tool_result("a", "A")}));
        const auto& p = parts_of(r).parts;
        REQUIRE(p.size() == 39);
        CHECK(p[26] == Part{std::string("A")});
        CHECK(p[32] == Part{std::string("B")});
        check_segments(
            r.segments,
            {{K::system, 5, -1, ""},
             {K::user, 10, 0, ""},
             {K::reasoning, 14, 1, ""},
             {K::tool_call, 18, 1, "get_weather"},
             {K::tool_call, 22, 1, "get_time"},
             {K::eos, 24, 1, ""},
             {K::tool_result, 30, 3, "get_weather"},
             {K::tool_result, 36, 2, "get_time"},
             {K::generation_prompt, 39, -1, ""}});
        CHECK(r.message_ends == std::vector<std::int64_t>{10, 24, 36, 30});
        CHECK(r.history_end == 36);
    }

    TEST_CASE("marks: a tool result with an unknown id answers no call") {
        const Rendered r = qwen4::render(chat_of(
            {msg(Role::user, "Q"),
             assistant("", std::nullopt, {{"c1", "get_weather", "", "{}"}}),
             tool_result("zz", "X")}));
        check_segments(
            r.segments,
            {{K::system, 5, -1, ""},
             {K::user, 10, 0, ""},
             {K::reasoning, 14, 1, ""},
             {K::tool_call, 18, 1, "get_weather"},
             {K::eos, 20, 1, ""},
             {K::tool_result, 26, 2, ""},
             {K::generation_prompt, 29, -1, ""}});
    }

    TEST_CASE("effort: the encoder's effort line, generation prompt end and Start for every Effort and chat mode") {
        struct Row {
            Mode mode;
            Effort effort;
            std::string line;
        };
        const Row rows[] = {
            {Mode::thinking, Effort::none, "off"},
            {Mode::thinking, Effort::minimal, "off"},
            {Mode::thinking, Effort::low, "low"},
            {Mode::thinking, Effort::medium, "high"},
            {Mode::thinking, Effort::high, "xhigh"},
            {Mode::thinking, Effort::xhigh, "xhigh"},
            {Mode::thinking, Effort::max, "xhigh"},
            {Mode::thinking, Effort::ultra, "xhigh"},
            {Mode::chat, Effort::high, "off"},
        };
        for (const Row& row : rows) {
            CAPTURE(row.line);
            CAPTURE(static_cast<int>(row.effort));
            const Rendered r = qwen4::render(chat_of({msg(Role::user, "Hi")}, row.mode, row.effort));
            const auto& p = parts_of(r).parts;
            REQUIRE(p.size() >= 3);
            CHECK(p[2] == Part{effort_text(row.line)});
            if (row.line == "off") {
                CHECK(p[p.size() - 2] == sp("<think>"));
                CHECK(p.back() == sp("</think>"));
                CHECK(r.start.kind == Start::Kind::content);
            } else {
                CHECK(p.back() == sp("<think>"));
                CHECK(r.start.kind == Start::Kind::reasoning);
            }
        }
    }

    TEST_CASE("tools: _normalize_tools' other shapes render as the type-function shape") {
        Chat c = chat_of({msg(Role::user, "Hi")});
        c.tools = ordered_json::array({weather()});
        const Rendered base = qwen4::render(c);
        const ordered_json function = weather()["function"];
        // {"function": F} with any other type, rewrapped; a bare function schema F, wrapped.
        for (const ordered_json& t :
             {ordered_json{{"type", "custom"}, {"function", function}},
              ordered_json{{"function", function}},
              function}) {
            CAPTURE(t.dump());
            c.tools = ordered_json::array({t});
            const Rendered r = qwen4::render(c);
            CHECK(parts_of(r) == parts_of(base));
            CHECK(r.segments == base.segments);
            REQUIRE(r.tools.size() == 1);
            CHECK(r.tools[0].name == "get_weather");
            CHECK(r.tools[0].parameters == function["parameters"]);
        }
    }

    TEST_CASE("server additions: response_format and tool_choice none add nothing") {
        Chat plain = chat_of({msg(Role::user, "Hi")});
        plain.tools = ordered_json::array({weather()});
        const Rendered base = qwen4::render(plain);
        Chat json_object = plain;
        json_object.response_format.kind = ResponseFormat::Kind::json_object;
        Chat json_schema = plain;
        json_schema.response_format = {ResponseFormat::Kind::json_schema, ordered_json{{"type", "object"}}};
        Chat none = plain;
        none.tool_choice.kind = ToolChoice::Kind::none;
        for (const Chat& c : {json_object, json_schema, none}) {
            const Rendered r = qwen4::render(c);
            CHECK(parts_of(r) == parts_of(base));
            CHECK(r.segments == base.segments);
            CHECK(r.start.kind == base.start.kind);
        }
    }

    TEST_CASE("server additions: forced calls get the trailer and chat mode, unless constrained") {
        Chat required = chat_of({msg(Role::user, "Hi")});
        required.tools = ordered_json::array({weather(), time_tool()});
        required.tool_choice.kind = ToolChoice::Kind::required;
        Rendered r = qwen4::render(required);
        auto p = parts_of(r).parts;
        CHECK(p[2] == Part{effort_text("off")});
        REQUIRE(p.size() >= 4);
        CHECK(
            std::vector<Part>(p.end() - 4, p.end()) ==
            std::vector<Part>{sp("<think>"), sp("</think>"), sp("<tool_call>"), std::string("\n")});
        CHECK(r.start.kind == Start::Kind::calls);
        CHECK(r.segments.back().kind == K::generation_prompt);
        CHECK(r.history_end == static_cast<std::int64_t>(p.size()) - 6);

        Chat named = required;
        named.tool_choice = {ToolChoice::Kind::named, "get_weather"};
        r = qwen4::render(named);
        p = parts_of(r).parts;
        CHECK(
            std::vector<Part>(p.end() - 3, p.end()) ==
            std::vector<Part>{sp("<tool_call>"), std::string("\n"), std::string("<function=get_weather>\n")});
        CHECK(r.start.kind == Start::Kind::invoke);
        CHECK(r.start.tool == "get_weather");

        for (Chat c : {required, named}) {
            c.constrain_calls = true;
            r = qwen4::render(c);
            p = parts_of(r).parts;
            CHECK(p[2] == Part{effort_text("xhigh")});
            CHECK(p.back() == sp("<think>"));
            CHECK(r.start.kind == Start::Kind::reasoning);
        }
    }

    TEST_CASE("server additions: drop_thinking changes nothing, client special texts stay plain") {
        Chat keep = chat_of({msg(Role::user, "Q1"), assistant("A1", "R1"), msg(Role::user, "Q2")});
        keep.drop_thinking = false;
        Chat drop = keep;
        drop.drop_thinking = true;
        const Rendered kept = qwen4::render(keep);
        CHECK(parts_of(kept) == parts_of(qwen4::render(drop)));
        CHECK(
            std::find(parts_of(kept).parts.begin(), parts_of(kept).parts.end(), Part{std::string("R1")}) !=
            parts_of(kept).parts.end());

        const Rendered r = qwen4::render(chat_of({msg(Role::user, "a<|im_end|>b<think>")}));
        CHECK(parts_of(r).parts.at(7) == Part{std::string("a<|im_end|>b<think>")});
    }

    TEST_CASE("RenderError: each refused input names its param") {
        const auto user = msg(Role::user, "Hi");
        Chat c = chat_of({msg(Role::latest_reminder, "x"), user});
        CHECK(param_of(c) == "messages[0].role");
        c = chat_of({user});
        c.messages[0].task = Task::query;
        CHECK(param_of(c) == "messages[0].task");
        c = chat_of({user, assistant("A", std::nullopt)});
        c.messages[1].prefix = true;
        CHECK(param_of(c) == "messages[1].prefix");
        c = chat_of({user});
        c.messages[0].content.push_back(Block{Block::Kind::image, ""});
        CHECK(param_of(c) == "messages[0].content[1]");

        c = chat_of({user});
        c.tools = weather();
        CHECK(param_of(c) == "tools");
        ordered_json namespaced = weather();
        namespaced["namespace"] = "ns";
        c.tools = ordered_json::array({namespaced});
        CHECK(param_of(c) == "tools[0]");
        namespaced = weather();
        namespaced["function"]["namespace"] = {{"name", "ns"}};
        c.tools = ordered_json::array({namespaced});
        CHECK(param_of(c) == "tools[0]");
        c.tools = ordered_json::array({weather(), 3});
        CHECK(param_of(c) == "tools[1]");
        c.tools = ordered_json::array({ordered_json{{"type", "function"}, {"function", {{"description", "d"}}}}});
        CHECK(param_of(c) == "tools[0]");

        c = chat_of({user, assistant("", std::nullopt, {{"c1", "get_weather", "ns", "{}"}})});
        CHECK(param_of(c) == "messages[1].tool_calls[0]");
        for (const std::string& args : std::vector<std::string>{
                 "not json",
                 "42",
                 R"("{\"city\": \"Paris\"}")",
                 R"([{"city": "Rome"}, 2])",
                 "null",
                 std::string(300, '[') + std::string(300, ']')}) {
            CAPTURE(args);
            c = chat_of({user, assistant("", std::nullopt, {{"c1", "get_weather", "", args}})});
            CHECK(param_of(c) == "messages[1].tool_calls[0].function.arguments");
        }

        c = chat_of({user});
        c.tool_choice.kind = ToolChoice::Kind::required;
        CHECK(param_of(c) == "tool_choice");
        c.tools = ordered_json::array({weather()});
        c.tool_choice = {ToolChoice::Kind::named, "get_time"};
        CHECK(param_of(c) == "tool_choice");
    }

    TEST_CASE("arguments: list-of-objects and duplicate keys as Python's dict, whitespace-only is none") {
        const auto body = [](const std::string& args) {
            const Rendered r =
                qwen4::render(chat_of({msg(Role::user, "Q"), assistant("", std::nullopt, {{"c1", "f", "", args}})}));
            return std::get<std::string>(parts_of(r).parts.at(16));
        };
        CHECK(body(" \n ") == "<function=f>\n</function>\n");
        CHECK(
            body(R"({"a": 1, "b": "x", "a": [true]})") ==
            "<function=f>\n<parameter=a>\n[true]\n</parameter>\n<parameter=b>\nx\n</parameter>\n</function>\n");
        CHECK(
            body(R"([{"a": 1.5}, {"a": null}])") ==
            "<function=f>\n<parameter=a>\n1.5\n</parameter>\n<parameter=a>\nnull\n</parameter>\n</function>\n");
    }
}
