// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ttiom/chat/chat.hpp"
#include "ttiom/chat/output_constraint.hpp"
#include "ttiom/chat/start.hpp"
#include "ttiom/protocol/request.hpp"

// The cases of test/chat/qwen4/*_oracle.py (test/data/chat/qwen4/*.jsonl), loaded as the neutral chat's types.
namespace ttiom::test::chat::qwen4 {

// Qwen's special texts (the oracles' ttiom.qwen4.SPECIALS): <|endoftext|> and encoding_qwen4.py's control texts.
const std::vector<std::string>& specials();
// The text split at specials(), longest first, into {"special"} items and the strings between.
ttiom::protocol::Parts split(const std::string& text);
bool holds_special(std::string_view text);

struct EncoderSegment {
    std::string tag;
    bool special = false;             // the encoder's allow_special
    std::int64_t begin = 0, end = 0;  // its range of parts items
    int message = -1;                 // its case.messages index; -1: inserted turns, gen, forced
};
struct EncodingCase {
    std::string name;
    ttiom::chat::Chat chat;
    ttiom::protocol::Parts parts;  // rendered cases only
    std::vector<EncoderSegment> segments;
    std::optional<std::vector<std::int32_t>> ids;
    std::optional<std::string> error;  // refused cases: the encoder's ValueError
    ttiom::chat::ordered_json json;    // the whole line
};
struct ParserCase {
    std::string name;
    ttiom::chat::Start start;
    std::vector<ttiom::chat::ConstraintTool> tools;  // {function.name, function.parameters}
    std::string completion, reasoning, content;
    std::vector<std::pair<std::string, std::string>> calls;  // name, arguments JSON text
};
struct GrammarCase {
    std::string name;
    ttiom::chat::OutputConstraint constraint;
    std::string output;
    bool accept = false;
};

std::vector<EncodingCase> encoding_cases();
std::vector<ParserCase> parser_cases();
std::vector<GrammarCase> grammar_cases();

}  // namespace ttiom::test::chat::qwen4
