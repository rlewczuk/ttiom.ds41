// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>

#include "chat/grammar_check.hpp"
#include "ttiom/chat/output_constraint.hpp"
#include "ttiom/grammar/grammar.hpp"

// Qwen's output grammars on the neutral test side (chat/grammar_check.hpp), compiled on the vocabulary with Qwen's
// specials.
namespace ttiom::test::chat::qwen4 {

// test/grammar/vocab.hpp's qwen_byte_tokens, end ids qwen_end_ids.
const ttiom::grammar::Vocabulary& vocabulary();

// The compiled Qwen grammar of the constraint. A GrammarError fails the test case, naming the offset and the text.
ttiom::grammar::Matcher matcher_for(const ttiom::chat::OutputConstraint& constraint);

// "" when the output (split on Qwen's specials, cases.hpp `split`) is accepted item by item and ends accepting; else
// which item was refused, or "not accepting".
std::string refusal(ttiom::grammar::Matcher m, const std::string& output);
inline bool accepts(const ttiom::chat::OutputConstraint& c, const std::string& output) {
    return refusal(matcher_for(c), output).empty();
}

}  // namespace ttiom::test::chat::qwen4
