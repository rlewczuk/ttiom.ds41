// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "ttiom/chat/output_parser.hpp"
#include "ttiom/protocol/event.hpp"

// The output parser tests' streams: tokens as the engine writes them, a parser run over them, the events shown.
namespace ttiom::test::chat {

ttiom::protocol::TokenEvent tok(std::string text);   // plain
ttiom::protocol::TokenEvent flag(std::string text);  // special

struct Run {
    std::vector<ttiom::chat::OutputEvent> events;
    std::vector<std::size_t> after;  // events.size() after each push (the last entry: after finish)
    ttiom::chat::ParseSummary summary;
};
// push per token, then finish(length).
Run run(ttiom::chat::OutputParser& parser, const std::vector<ttiom::protocol::TokenEvent>& tokens, bool length = false);

// One line per event, a newline in a text shown as ↵: R"…" C"…" S<i>:<name>:<ns> A<i>"…" D<i>+"…" (complete) or
// D<i>-"…", W:<code>:<detail>.
std::string show(const std::vector<ttiom::chat::OutputEvent>& events);

ttiom::chat::ParserOptions chat_mode();
ttiom::chat::ParserOptions thinking_mode();

// A completion as the engine could send it: plain runs and the special texts in it as flagged tokens.
struct Segment {
    std::string text;
    bool flagged;
};
// The completion split on the given special texts (the first that matches at each position).
std::vector<Segment> segments(const std::string& text, const std::vector<std::string>& specials);

std::vector<std::string> utf8_chars(const std::string& s);  // one string per UTF-8 code point

enum class Fuse : std::uint8_t {
    none,       // plain runs cut every n characters
    lt,         // and a `<` or `</` fused to the character before it (the `.</` tokens)
    into_flag,  // and also the last unit before a flagged token fused into its text (the engine's held-text release)
};

struct Stream {
    std::vector<ttiom::protocol::TokenEvent> tokens;
    std::vector<std::size_t> ends;  // each token's end offset in the completion
};
// The segments as tokens: each plain run cut every n units (code points, or fused ones), each flagged one whole.
Stream cut(const std::vector<Segment>& segs, std::size_t n, Fuse fuse);

}  // namespace ttiom::test::chat
