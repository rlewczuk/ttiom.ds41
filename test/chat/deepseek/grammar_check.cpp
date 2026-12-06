// SPDX-License-Identifier: Apache-2.0

#include "grammar_check.hpp"

#include "cases.hpp"
#include "chat/deepseek/format.hpp"

namespace ttiom::test::chat {

ttiom::grammar::Matcher matcher_for(const ttiom::chat::OutputConstraint& constraint) {
    return matcher_for(&ttiom::chat::deepseek::output_grammar, constraint);
}

std::string refusal(ttiom::grammar::Matcher m, const std::string& output) {
    return refusal(std::move(m), split(output));
}

}  // namespace ttiom::test::chat
