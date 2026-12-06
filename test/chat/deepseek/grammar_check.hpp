// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>

#include "chat/grammar_check.hpp"
#include "ttiom/chat/output_constraint.hpp"
#include "ttiom/grammar/grammar.hpp"

// DeepSeek's output grammars on the neutral test side (chat/grammar_check.hpp).
namespace ttiom::test::chat {

// The compiled DeepSeek grammar of the constraint. A GrammarError fails the test case, naming the offset and the text.
ttiom::grammar::Matcher matcher_for(const ttiom::chat::OutputConstraint& constraint);

// "" when the output (split on encoding.py's specials, cases.hpp `split`) is accepted item by item and ends
// accepting; else which item was refused, or "not accepting".
std::string refusal(ttiom::grammar::Matcher m, const std::string& output);
inline bool accepts(const ttiom::chat::OutputConstraint& c, const std::string& output) {
    return refusal(matcher_for(c), output).empty();
}

}  // namespace ttiom::test::chat
