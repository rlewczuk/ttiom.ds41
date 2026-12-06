// SPDX-License-Identifier: Apache-2.0

#include "grammar_check.hpp"

#include <utility>

#include "cases.hpp"
#include "chat/qwen4/format.hpp"
#include "grammar/vocab.hpp"

namespace ttiom::test::chat::qwen4 {

const ttiom::grammar::Vocabulary& vocabulary() {
    static const ttiom::grammar::Vocabulary v(
        ttiom::test::grammar::qwen_byte_tokens(), ttiom::test::grammar::qwen_end_ids);
    return v;
}

ttiom::grammar::Matcher matcher_for(const ttiom::chat::OutputConstraint& constraint) {
    return ttiom::test::chat::matcher_for(&ttiom::chat::qwen4::output_grammar, constraint, vocabulary());
}

std::string refusal(ttiom::grammar::Matcher m, const std::string& output) {
    return ttiom::test::chat::refusal(std::move(m), split(output));
}

}  // namespace ttiom::test::chat::qwen4
