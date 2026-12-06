// SPDX-License-Identifier: Apache-2.0

// classify_render with qwen4::cause_rules() (007-QWEN4-35B/QWEN-CHAT-FORMAT/CAUSE-RULES): the answers are built by
// chat/render_check.hpp, as the engine does on ByteCodec, from a real qwen4::render prompt, a completion and a real
// next-shaped render, so segment kinds and D are Qwen's template's own. Each completion is the sent turn's text with
// one edit, so no Qwen text is hand-written but the edit.

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "chat/qwen4/format.hpp"
#include "chat/render_check.hpp"
#include "ttiom/chat/cache_cause.hpp"
#include "ttiom/chat/chat.hpp"

namespace {

using namespace ttiom::chat;
using R = RenderCheck::Result;
using ttiom::test::chat::CheckCase;
using ttiom::test::chat::render_check;

const std::vector<std::string_view>& specials = qwen4::detail::special_tokens();

Message msg(Role role, std::string text) { return Message{role, {Block{Block::Kind::text, std::move(text)}}}; }

Message assistant(std::string content, std::optional<std::string> reasoning = std::nullopt) {
    Message m = msg(Role::assistant, std::move(content));
    m.reasoning = std::move(reasoning);
    return m;
}

Message calling(std::string arguments, std::optional<std::string> reasoning = std::nullopt) {
    Message m{Role::assistant};
    m.reasoning = std::move(reasoning);
    m.tool_calls.push_back(ToolCall{"c1", "get_weather", "", std::move(arguments)});
    return m;
}

ordered_json weather() {
    return ordered_json{
        {"type", "function"},
        {"function",
         {{"name", "get_weather"}, {"description", "Get the weather"}, {"parameters", {{"type", "object"}}}}}};
}

// A generate's prompt (user Hi; with tools, a system message first) and its next-shaped render: the produced turn
// appended, then a placeholder user message.
struct Turn {
    Rendered prompt, next;
    Message turn;
};
Turn turn_of(Mode mode, Message turn, bool tools = false) {
    Chat c;
    c.mode = mode;
    c.messages = {msg(Role::user, "Hi")};
    if (tools) {
        c.messages.insert(c.messages.begin(), msg(Role::system, "You are helpful."));
        c.tools = ordered_json::array({weather()});
    }
    Turn t{qwen4::render(c), {}, turn};
    c.messages.push_back(std::move(turn));
    c.messages.push_back(msg(Role::user, "Next"));
    t.next = qwen4::render(c);
    return t;
}

std::string joined(const Rendered& r, std::int64_t from, std::int64_t to) {
    const auto& parts = std::get<ttiom::protocol::Parts>(r.prompt).parts;
    std::string text;
    for (auto i = from; i < to; ++i) {
        const auto& p = parts.at(static_cast<std::size_t>(i));
        text += std::holds_alternative<std::string>(p) ? std::get<std::string>(p)
                                                       : std::get<ttiom::protocol::Special>(p).name;
    }
    return text;
}

// The completion that reproduces next's sent turn exactly: its sent text minus the prompt's trailer.
std::string completion_of(const Turn& t) {
    const std::string trailer =
        joined(t.prompt, t.prompt.history_end, std::ssize(std::get<ttiom::protocol::Parts>(t.prompt.prompt).parts));
    const std::string sent =
        joined(t.next, t.prompt.history_end, t.next.message_ends.at(t.next.message_ends.size() - 2));
    REQUIRE(sent.starts_with(trailer));
    return sent.substr(trailer.size());
}

// s with its first `from` replaced by `to`.
std::string edited(std::string s, const std::string& from, const std::string& to) {
    const auto at = s.find(from);
    REQUIRE(at != std::string::npos);
    return s.replace(at, from.size(), to);
}

RenderCause classified(const Turn& t, const std::string& completion) {
    const CheckCase c = render_check(t.prompt, completion, t.next, specials);
    const RenderCheck r = read_render_check(c.result);
    REQUIRE(r.result == R::mismatch);
    return classify_render(r, t.next, c.sent_from, c.P, t.turn, qwen4::cause_rules());
}

}  // namespace

// The suites stand outside the anonymous namespace: cppcheck 2.13 fails to parse a TEST_SUITE inside one.
TEST_SUITE("qwen4_render_cause") {
    TEST_CASE("a completion ending <|endoftext|> where the render has <|im_end|> is eos") {
        const Turn t = turn_of(Mode::chat, assistant("Hello there"));
        const std::string exact = completion_of(t);
        REQUIRE(exact.ends_with("Hello there<|im_end|>\n"));
        const RenderCause c = classified(t, edited(exact, "<|im_end|>\n", "<|endoftext|>"));
        CHECK(c.segment.kind == "eos");
        CHECK(c.segment.message == 1);
        CHECK(c.cause == RenderCauseKind::eos);
    }

    TEST_CASE("a generated [1,2] is args_reserialized, segment tool_call, tool and argument set") {
        const Turn t = turn_of(Mode::thinking, calling(R"({"x": [1, 2]})", "Call it."), true);
        const std::string exact = completion_of(t);
        REQUIRE(exact.find("<parameter=x>\n[1, 2]\n</parameter>") != std::string::npos);
        const RenderCause c = classified(t, edited(exact, "[1, 2]", "[1,2]"));
        CHECK(c.segment.kind == "tool_call");
        CHECK(c.segment.message == 2);
        CHECK(c.segment.tool == "get_weather");
        CHECK(c.segment.argument == "x");
        CHECK(c.cause == RenderCauseKind::args_reserialized);
    }

    // The Spec's row content "Hello \n" trimmed to "Hello": B lands on the render's <|im_end|>, in the eos segment,
    // which the generic rules classify eos before whitespace (render_segment). Trimmed outer whitespace is whitespace
    // where the content goes on after B: its leading end.
    TEST_CASE("content \"\\n\\nHello there\" trimmed to \"Hello there\" is whitespace, segment content") {
        const Turn t = turn_of(Mode::thinking, assistant("\n\nHello there, friend.", "Let me think."));
        const std::string exact = completion_of(t);
        REQUIRE(exact.find("</think>Hello there") != std::string::npos);
        const RenderCause c = classified(t, edited(exact, "</think>Hello", "</think>\n\nHello"));
        CHECK(c.segment.kind == "content");
        CHECK(c.segment.message == 1);
        CHECK(c.cause == RenderCauseKind::whitespace);
    }

    TEST_CASE("content \"Hello \\n\" trimmed to \"Hello\" lands in the eos segment: eos") {
        const Turn t = turn_of(Mode::chat, assistant("Hello \n"));
        const std::string exact = completion_of(t);
        REQUIRE(exact.ends_with("Hello<|im_end|>\n"));
        const RenderCause c = classified(t, edited(exact, "Hello<|im_end|>\n", "Hello \n<|im_end|>"));
        CHECK(c.segment.kind == "eos");
        CHECK(c.segment.message == 1);
        CHECK(c.cause == RenderCauseKind::eos);
    }

    TEST_CASE("reasoning \"\\nLet me think.\\n\" trimmed to \"Let me think.\" is whitespace") {
        const Turn t = turn_of(Mode::thinking, assistant("Hello there", "\nLet me think.\n"));
        const std::string exact = completion_of(t);
        REQUIRE(exact.starts_with("Let me think.</think>"));
        const RenderCause c = classified(t, edited(exact, "Let me think.</think>", "\nLet me think.\n</think>"));
        CHECK(c.segment.kind == "reasoning");
        CHECK(c.segment.message == 1);
        CHECK(c.cause == RenderCauseKind::whitespace);
    }

    TEST_CASE("an edit of a word is other") {
        const Turn t = turn_of(Mode::chat, assistant("Hello there, how are you?"));
        const RenderCause c = classified(t, edited(completion_of(t), "there", "world"));
        CHECK(c.segment.kind == "content");
        CHECK(c.segment.message == 1);
        CHECK(c.segment.tool.empty());
        CHECK(c.segment.argument.empty());
        CHECK(c.cause == RenderCauseKind::other);
    }

    TEST_CASE("an equal completion is match") {
        const Turn t = turn_of(Mode::thinking, assistant("Hello there", "Let me think."));
        const CheckCase c = render_check(t.prompt, completion_of(t), t.next, specials);
        const RenderCheck r = read_render_check(c.result);
        CHECK(r.result == R::match);
        CHECK(r.old_side.tokens == r.new_side.tokens);
    }
}
