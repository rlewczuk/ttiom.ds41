// SPDX-License-Identifier: Apache-2.0

// classify_break with qwen4::cause_rules() (007-QWEN4-35B/QWEN-CHAT-FORMAT/CAUSE-RULES): each case renders two chats
// with qwen4::render and builds the cache_break event from them as the engine does on ByteCodec (chat/break_event.hpp),
// so segment kinds and where the break lands are Qwen's template's.

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "chat/break_event.hpp"
#include "chat/qwen4/format.hpp"
#include "ttiom/chat/cache_cause.hpp"
#include "ttiom/chat/chat.hpp"

namespace {

using namespace ttiom::chat;
using ttiom::protocol::CacheBreakEvent;
using ttiom::test::chat::break_event;
using ttiom::test::chat::break_event_generated;

const std::vector<std::string_view>& specials = qwen4::detail::special_tokens();

Message msg(Role role, std::string text) { return Message{role, {Block{Block::Kind::text, std::move(text)}}}; }

Chat chat_of(std::vector<Message> messages) {
    Chat c;
    c.mode = Mode::thinking;
    c.messages = std::move(messages);
    return c;
}

Message assistant(std::string content, std::optional<std::string> reasoning = std::nullopt) {
    Message m = msg(Role::assistant, std::move(content));
    m.reasoning = std::move(reasoning);
    return m;
}

Message tool(std::string id, std::string text) {
    Message m = msg(Role::tool, std::move(text));
    m.tool_call_id = std::move(id);
    return m;
}

Message calling(std::string arguments, std::optional<std::string> reasoning = std::nullopt, std::string name = "") {
    Message m{Role::assistant};
    m.reasoning = std::move(reasoning);
    m.tool_calls.push_back(ToolCall{"c1", name.empty() ? "get_weather" : std::move(name), "", std::move(arguments)});
    return m;
}

ordered_json function_tool(const std::string& name, const std::string& description) {
    return ordered_json{
        {"type", "function"},
        {"function", {{"name", name}, {"description", description}, {"parameters", {{"type", "object"}}}}}};
}

Chat tool_chat(std::vector<Message> messages) {
    Chat c = chat_of(std::move(messages));
    c.tools = ordered_json::array(
        {function_tool("get_weather", "Get the weather"), function_tool("get_time", "Get the time")});
    return c;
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

// The completion that reproduces message m of next exactly: its text minus prompt's trailer, without the newline
// after <|im_end|>.
std::string completion_of(const Rendered& prompt, const Rendered& next, std::size_t m) {
    const std::string trailer =
        joined(prompt, prompt.history_end, std::ssize(std::get<ttiom::protocol::Parts>(prompt.prompt).parts));
    std::string sent = joined(next, prompt.history_end, next.message_ends.at(m));
    REQUIRE(sent.starts_with(trailer));
    REQUIRE(sent.ends_with("<|im_end|>\n"));
    sent.pop_back();
    return sent.substr(trailer.size());
}

// s with its first `from` replaced by `to`.
std::string edited(std::string s, const std::string& from, const std::string& to) {
    const auto at = s.find(from);
    REQUIRE(at != std::string::npos);
    return s.replace(at, from.size(), to);
}

std::string cause(const CacheBreakEvent& e, const Rendered& new_render) {
    const BreakCause c = classify_break(e, new_render, qwen4::cause_rules());
    return std::string(name(c.kind)) + (c.detail.empty() ? "" : "/" + c.detail);
}

// A tool call in history, its result after it.
Rendered history(const std::string& args, const std::string& name = "") {
    return qwen4::render(
        tool_chat({msg(Role::system, "S"), msg(Role::user, "Q1"), calling(args, "R", name), tool("c1", "ok")}));
}

}  // namespace

// The suites stand outside the anonymous namespace: cppcheck 2.13 fails to parse a TEST_SUITE inside one.
TEST_SUITE("qwen4_cache_cause") {
    TEST_CASE("history: a turn's reasoning sent back empty is reasoning_dropped") {
        const Rendered before =
            qwen4::render(chat_of({msg(Role::user, "Q1"), assistant("A1", "Let me think about it.")}));
        const Rendered after = qwen4::render(chat_of({msg(Role::user, "Q1"), assistant("A1"), msg(Role::user, "Q2")}));
        const CacheBreakEvent e = break_event(before, after);
        REQUIRE(e.old_side.segment);
        CHECK(e.old_side.segment->kind == "reasoning");
        CHECK(cause(e, after) == "reasoning_dropped");
    }

    TEST_CASE("generated: the client drops the reasoning, reasoning_dropped") {
        const Rendered prompt = qwen4::render(chat_of({msg(Role::user, "Q1")}));
        const Rendered next = qwen4::render(chat_of({msg(Role::user, "Q1"), assistant("A1"), msg(Role::user, "Q2")}));
        const CacheBreakEvent e =
            break_event_generated(prompt, "Let me think about it.</think>A1<|im_end|>", next, specials);
        REQUIRE(e.old_side.segment);
        CHECK(e.old_side.segment->kind == "generated");
        CHECK(cause(e, next) == "reasoning_dropped");
    }

    TEST_CASE("history and generated: reasoning edited is reasoning_changed") {
        const Rendered before =
            qwen4::render(chat_of({msg(Role::user, "Q1"), assistant("A1", "Let me think about A.")}));
        const Rendered after = qwen4::render(
            chat_of({msg(Role::user, "Q1"), assistant("A1", "Let me think about B."), msg(Role::user, "Q2")}));
        CHECK(cause(break_event(before, after), after) == "reasoning_changed");
        const Rendered prompt = qwen4::render(chat_of({msg(Role::user, "Q1")}));
        const CacheBreakEvent e =
            break_event_generated(prompt, "Let me think about A.</think>A1<|im_end|>", after, specials);
        REQUIRE(e.old_side.segment);
        CHECK(e.old_side.segment->kind == "generated");
        CHECK(cause(e, after) == "reasoning_changed");
    }

    TEST_CASE("history: {\"n\": 1.0} re-sent as {\"n\": 1} is tool_args_reserialized") {
        const Rendered one = history(R"({"n": 1})");
        const CacheBreakEvent e = break_event(history(R"({"n": 1.0})"), one);
        REQUIRE(e.new_side.segment);
        CHECK(e.new_side.segment->kind == "tool_call");
        CHECK(cause(e, one) == "tool_args_reserialized");
    }

    TEST_CASE("generated: [1,2] written, [1, 2] rendered is tool_args_reserialized") {
        const Rendered prompt = qwen4::render(tool_chat({msg(Role::system, "S"), msg(Role::user, "Q1")}));
        const Rendered next = history(R"({"days": [1,2]})");
        const std::string exact = completion_of(prompt, next, 2);
        REQUIRE(exact.find("<parameter=days>\n[1, 2]\n</parameter>") != std::string::npos);
        const CacheBreakEvent e = break_event_generated(prompt, edited(exact, "[1, 2]", "[1,2]"), next, specials);
        REQUIRE(e.old_side.segment);
        CHECK(e.old_side.segment->kind == "generated");
        REQUIRE(e.new_side.segment);
        CHECK(e.new_side.segment->kind == "tool_call");
        CHECK(cause(e, next) == "tool_args_reserialized");
    }

    TEST_CASE("keys re-sent in another order are tool_args_reserialized") {
        const Rendered reordered = history(R"({"days": [1, 2], "city": "Oslo"})");
        CHECK(
            cause(break_event(history(R"({"city": "Oslo", "days": [1,2]})"), reordered), reordered) ==
            "tool_args_reserialized");
        // Another value is not a re-serialization.
        const Rendered other = history(R"({"days": [1, 2], "city": "Rome"})");
        CHECK(
            cause(break_event(history(R"({"city": "Oslo", "days": [1,2]})"), other), other) !=
            "tool_args_reserialized");
    }

    TEST_CASE("the same arguments to another tool are not tool_args_reserialized") {
        const Rendered time = history(R"({"city": "Rome", "days": 2})", "get_time");
        const CacheBreakEvent e = break_event(history(R"({"city": "Rome", "days": 2})"), time);
        REQUIRE(e.new_side.segment);
        CHECK(e.new_side.segment->kind == "tool_call");
        CHECK(cause(e, time) != "tool_args_reserialized");
    }

    TEST_CASE("effort high to low (line xhigh to low) is system_edited/effort") {
        Chat c = chat_of({msg(Role::user, "Hi")});
        c.effort = Effort::high;
        const Rendered high = qwen4::render(c);
        c.effort = Effort::low;
        const Rendered low = qwen4::render(c);
        const CacheBreakEvent e = break_event(high, low);
        CHECK(e.before.ends_with("Reasoning effort is set to "));
        CHECK(cause(e, low) == "system_edited/effort");
    }

    TEST_CASE("a client system text edited is system_edited, no detail") {
        const auto sys = [](const std::string& text) {
            return qwen4::render(chat_of({msg(Role::system, text), msg(Role::user, "Hi")}));
        };
        const Rendered terse = sys("You are terse.");
        CHECK(cause(break_event(sys("You are helpful."), terse), terse) == "system_edited");
    }

    TEST_CASE("specials() is the render's special texts") {
        CHECK(qwen4::cause_rules().specials() == qwen4::detail::special_tokens());
    }

    TEST_CASE("open_argument: the open parameter's key, \"\" when closed or cut") {
        const CauseRules& r = qwen4::cause_rules();
        CHECK(r.open_argument("<function=f>\n<parameter=city>\nOs") == "city");
        CHECK(r.open_argument("<function=f>\n<parameter=city>\nOslo\n</parameter>\n") == "");
        CHECK(r.open_argument("<function=f>\n<parameter=ci") == "");
        CHECK(r.open_argument("no call") == "");
    }
}
