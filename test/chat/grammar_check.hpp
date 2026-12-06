// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>
#include <utility>
#include <vector>

#include "ttiom/chat/output_constraint.hpp"
#include "ttiom/grammar/grammar.hpp"
#include "ttiom/protocol/request.hpp"

// The output grammars' test side: a format's output grammar text compiled by ttiom_grammar on a ByteCodec-shaped
// test vocabulary (test/grammar/vocab.hpp), and outputs fed to it item by item.
namespace ttiom::test::chat {

// OutputConstraint shapes: clang's -Wmissing-designated-field-initializers (in -Wextra) refuses designated
// initializers that leave fields out, so the tests build constraints with these and set further members.
inline ttiom::chat::OutputConstraint json_content(ttiom::chat::ordered_json schema) {
    ttiom::chat::OutputConstraint c;
    c.json = std::move(schema);
    return c;
}
inline ttiom::chat::OutputConstraint with_calls(
    ttiom::chat::OutputConstraint::Calls calls, std::vector<ttiom::chat::ConstraintTool> tools = {}) {
    ttiom::chat::OutputConstraint c;
    c.calls = calls;
    c.tools = std::move(tools);
    return c;
}
inline ttiom::chat::OutputConstraint with_reasoning(ttiom::chat::OutputConstraint c) {
    c.reasoning = true;
    return c;
}

// The oracles' constraint JSON: reasoning, json, calls none|optional|required, tools [{name, parameters}],
// first_tool, single_invoke.
ttiom::chat::OutputConstraint constraint_of(const ttiom::chat::ordered_json& j);

// DeepSeek's ByteCodec-shaped test vocabulary (test/grammar/vocab.hpp byte_tokens, EOS byte_eos), the default below.
const ttiom::grammar::Vocabulary& byte_vocabulary();

// The compiled grammar on the vocabulary. A GrammarError fails the test case, naming the offset and the text.
ttiom::grammar::Matcher matcher_for_text(
    const std::string& grammar, const ttiom::grammar::Vocabulary& vocabulary = byte_vocabulary());
ttiom::grammar::Matcher matcher_for(
    std::string (*output_grammar)(const ttiom::chat::OutputConstraint&),
    const ttiom::chat::OutputConstraint& constraint,
    const ttiom::grammar::Vocabulary& vocabulary = byte_vocabulary());

// "" when the parts are accepted item by item and the matcher ends accepting; else which item was refused, or
// "not accepting".
std::string refusal(ttiom::grammar::Matcher m, const ttiom::protocol::Parts& output);

}  // namespace ttiom::test::chat
