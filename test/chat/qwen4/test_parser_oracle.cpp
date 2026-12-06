// SPDX-License-Identifier: Apache-2.0

// The cases of test/chat/qwen4/parser_oracle.py (test/data/chat/qwen4/parser_cases.jsonl, expected from the vendored
// qwen4_detector.py) through Qwen's OutputParser, each completion cut into token streams as the engine could send it
// (007-QWEN4-35B/QWEN-CHAT-FORMAT/PARSER spec § Tests).

#include <doctest/doctest.h>

#include <map>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "cases.hpp"
#include "chat/case_json.hpp"
#include "chat/parser_stream.hpp"
#include "chat/python_json.hpp"
#include "chat/qwen4/format.hpp"
#include "chat/qwen4/schema_type.hpp"

namespace {

using namespace ttiom::test::chat;
using namespace ttiom::chat;
namespace qcases = ttiom::test::chat::qwen4;

std::size_t count(const std::string& text, const std::string& what) {
    std::size_t n = 0;
    for (std::size_t p = text.find(what); p != std::string::npos; p = text.find(what, p + 1)) {
        ++n;
    }
    return n;
}

// A string-typed value in the completion: [begin, end), its call (the number of the block it is in) and key.
struct Span {
    std::size_t begin, end;
    int call;
    std::string key;
};

std::vector<Span> spans(const qcases::ParserCase& c) {
    const std::string& text = c.completion;
    const bool starts_in_block = c.start.kind == Start::Kind::calls || c.start.kind == Start::Kind::invoke;
    std::vector<Span> out;
    const std::string opener = "<parameter=";
    for (std::size_t p = text.find(opener); p != std::string::npos; p = text.find(opener, p + 1)) {
        if (p > 0 && text[p - 1] != '\n') {
            continue;
        }
        const std::size_t k = p + opener.size();
        const std::size_t m = text.find(">\n", k);
        if (m == std::string::npos) {
            break;
        }
        const std::string key = text.substr(k, m - k);
        // The call's name: the last <function=NAME> before, or the invoke start's tool.
        const std::size_t f = text.rfind("<function=", p);
        const std::string name =
            f == std::string::npos ? c.start.tool : text.substr(f + 10, text.find(">\n", f) - f - 10);
        std::optional<std::string> kind;
        for (const auto& t : c.tools) {
            if (t.name == name) {
                const auto& props = t.parameters.value("properties", ordered_json::object());
                if (props.contains(key)) {
                    kind = ttiom::chat::qwen4::schema_type(props.at(key));
                }
                break;
            }
        }
        if (kind != "string") {
            continue;
        }
        const int call = static_cast<int>(count(text.substr(0, p), "<tool_call>")) + (starts_in_block ? 0 : -1);
        const std::size_t end = text.find("\n</parameter>", m + 2);
        if (end == std::string::npos) {
            break;  // a value cut by the end: no call checks it
        }
        out.push_back({m + 2, end, call, key});
        p = end;
    }
    return out;
}

std::string escaped(const std::string& s) {
    const std::string q = detail::to_json(ordered_json(s));
    return q.substr(1, q.size() - 2);
}

struct Collected {
    std::string content, reasoning;
    struct Call {
        std::string name, args, done;
        bool complete = false, started = false, ended = false;
    };
    std::map<int, Call> calls;
    int malformed_warnings = 0;
};

void collect(Collected& c, const std::vector<OutputEvent>& events, std::size_t from) {
    for (std::size_t i = from; i < events.size(); ++i) {
        const auto& e = events[i];
        if (const auto* d = std::get_if<ContentDelta>(&e)) {
            CHECK_FALSE(d->text.empty());
            c.content += d->text;
        } else if (const auto* r = std::get_if<ReasoningDelta>(&e)) {
            CHECK_FALSE(r->text.empty());
            c.reasoning += r->text;
        } else if (const auto* s = std::get_if<CallStart>(&e)) {
            CHECK(s->index == static_cast<int>(c.calls.size()));
            CHECK(s->ns.empty());
            auto& call = c.calls[s->index];
            call.started = true;
            call.name = s->name;
        } else if (const auto* a = std::get_if<ArgsDelta>(&e)) {
            CHECK_FALSE(a->text.empty());
            auto& call = c.calls[a->index];
            CHECK((call.started && !call.ended));
            call.args += a->text;
        } else if (const auto* d2 = std::get_if<CallDone>(&e)) {
            auto& call = c.calls[d2->index];
            CHECK((call.started && !call.ended));
            call.ended = true;
            call.done = d2->arguments;
            call.complete = d2->complete;
        } else {
            const auto& w = std::get<Warning>(e);
            CHECK(w.code == "tool_call_malformed");
            ++c.malformed_warnings;
        }
    }
}

void check_stream(const qcases::ParserCase& c, const Stream& st) {
    const auto parser = ttiom::chat::qwen4::make_parser({c.start, std::nullopt, false, c.tools});
    std::vector<OutputEvent> events;
    Collected got;
    const auto value_spans = spans(c);
    for (std::size_t t = 0; t < st.tokens.size(); ++t) {
        const std::size_t from = events.size();
        parser->push(st.tokens[t], events);
        collect(got, events, from);
        // After each token ending inside a string-typed value: its deltas so far are its escaped text, less at most
        // the held tail (a prefix of `\r\n</parameter>`).
        const std::size_t p = st.ends[t];
        for (const auto& s : value_spans) {
            if (p < s.begin || p > s.end || s.call >= static_cast<int>(c.calls.size())) {
                continue;
            }
            CAPTURE(s.key);
            CAPTURE(p - s.begin);
            const std::string& full = c.calls[static_cast<std::size_t>(s.call)].second;
            const std::string head = detail::to_json(ordered_json(s.key)) + ": \"";
            const std::size_t at = full.find(head);
            REQUIRE(at != std::string::npos);
            const std::size_t before = at == 1 ? 0 : at - 2;  // without the "{" or ", "
            const std::string sep = full.substr(before, at - before);
            const std::string sent = got.calls.count(s.call) ? got.calls[s.call].args : "";
            REQUIRE(sent.size() >= before);
            CHECK(sent.substr(0, before) == full.substr(0, before));
            const std::string mine = sent.substr(before);
            const std::string so_far = c.completion.substr(s.begin, p - s.begin);
            bool ok = false;
            for (std::size_t held = 0; held <= 13 && held <= so_far.size() && !ok; ++held) {
                const std::string want = escaped(so_far.substr(0, so_far.size() - held));
                ok = want.empty() ? mine.empty() : mine == sep + head + want;
            }
            CHECK_MESSAGE(ok, "sent: " << mine);
        }
    }
    const std::size_t from = events.size();
    parser->finish(false, events);
    collect(got, events, from);
    CHECK(got.content == c.content);
    CHECK(got.reasoning == c.reasoning);
    int complete = 0;
    for (const auto& [i, call] : got.calls) {
        CHECK(call.ended);
        CHECK(call.done == call.args);
        if (call.complete) {
            CHECK(i == complete);  // the complete calls come first: only the last block can be cut or malformed
            ++complete;
        }
    }
    REQUIRE(complete == static_cast<int>(c.calls.size()));
    for (std::size_t i = 0; i < c.calls.size(); ++i) {
        CAPTURE(i);
        const auto& call = got.calls[static_cast<int>(i)];
        CHECK(call.name == c.calls[i].first);
        CHECK(call.args == c.calls[i].second);
    }
    CHECK(parser->summary().complete_calls == complete);
    // The blocks: the <tool_call> specials, plus the one a calls or invoke start is in.
    const std::size_t blocks = count(c.completion, "<tool_call>") +
                               (c.start.kind == Start::Kind::calls || c.start.kind == Start::Kind::invoke ? 1 : 0);
    if (blocks > c.calls.size()) {
        CHECK(parser->summary().malformed);
        CHECK(got.malformed_warnings == 1);
    } else {
        CHECK_FALSE(parser->summary().malformed);
        CHECK(got.malformed_warnings == 0);
    }
}

}  // namespace

// The suites stand outside the anonymous namespace: cppcheck 2.13 fails to parse a TEST_SUITE inside one.
TEST_SUITE("qwen4_parser_oracle") {
    TEST_CASE("qwen4_detector.py's detect_and_parse cases, whole and every cut") {
        std::size_t n = 0;
        const auto cases = qcases::parser_cases();
        for (const auto& c : cases) {
            ++n;
            CAPTURE(c.name);
            const auto segs = segments(c.completion, qcases::specials());
            Stream whole;  // one token per plain run and per special
            for (const auto& s : segs) {
                whole.tokens.push_back(s.flagged ? flag(s.text) : tok(s.text));
                whole.ends.push_back((whole.ends.empty() ? 0 : whole.ends.back()) + s.text.size());
            }
            check_stream(c, whole);
            for (const Fuse fuse : {Fuse::none, Fuse::into_flag}) {
                for (std::size_t cut_every = 1; cut_every <= 3; ++cut_every) {
                    CAPTURE(static_cast<int>(fuse));
                    CAPTURE(cut_every);
                    const Stream st = cut(segs, cut_every, fuse);
                    std::string joined;
                    for (const auto& t : st.tokens) {
                        joined += t.text;
                    }
                    REQUIRE(joined == c.completion);
                    check_stream(c, st);
                }
            }
        }
        CHECK(n == ttiom::test::chat::read_lines(TTIOM_SOURCE_DIR "/test/data/chat/qwen4/parser_cases.jsonl").size());
    }
}
