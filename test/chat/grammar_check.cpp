// SPDX-License-Identifier: Apache-2.0

#include "grammar_check.hpp"

#include <doctest/doctest.h>

#include <string>
#include <variant>

#include "grammar/vocab.hpp"

namespace ttiom::test::chat {

const ttiom::grammar::Vocabulary& byte_vocabulary() {
    static const ttiom::grammar::Vocabulary v(ttiom::test::grammar::byte_tokens(), {ttiom::test::grammar::byte_eos});
    return v;
}

ttiom::chat::OutputConstraint constraint_of(const ttiom::chat::ordered_json& j) {
    using ttiom::chat::OutputConstraint;
    OutputConstraint c;
    c.reasoning = j.at("reasoning").get<bool>();
    if (!j.at("json").is_null()) {
        c.json = j["json"];
    }
    const std::string calls = j.at("calls").get<std::string>();
    c.calls = calls == "required"   ? OutputConstraint::Calls::required
              : calls == "optional" ? OutputConstraint::Calls::optional
                                    : OutputConstraint::Calls::none;
    for (const auto& t : j.at("tools")) {
        c.tools.push_back({t.at("name").get<std::string>(), t.at("parameters")});
    }
    if (!j.at("first_tool").is_null()) {
        c.first_tool = j["first_tool"].get<std::string>();
    }
    c.single_invoke = j.at("single_invoke").get<bool>();
    return c;
}

ttiom::grammar::Matcher matcher_for_text(const std::string& grammar, const ttiom::grammar::Vocabulary& vocabulary) {
    try {
        return ttiom::grammar::Matcher(ttiom::grammar::compile(grammar, vocabulary));
    } catch (const ttiom::grammar::GrammarError& e) {
        FAIL("grammar refused at offset " << e.offset() << ": " << e.what() << "\n" << grammar);
        throw;
    }
}

ttiom::grammar::Matcher matcher_for(
    std::string (*output_grammar)(const ttiom::chat::OutputConstraint&),
    const ttiom::chat::OutputConstraint& constraint,
    const ttiom::grammar::Vocabulary& vocabulary) {
    return matcher_for_text(output_grammar(constraint), vocabulary);
}

std::string refusal(ttiom::grammar::Matcher m, const protocol::Parts& output) {
    const auto& parts = output.parts;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        const auto* bytes = std::get_if<std::string>(&parts[i]);
        if (bytes) {
            // Byte by byte, so the refusal names the first refused byte.
            for (std::size_t k = 0; k < bytes->size(); ++k) {
                if (!m.accept_bytes(bytes->substr(k, 1))) {
                    return "item " + std::to_string(i) + " refused at byte " + std::to_string(k) + " of \"" + *bytes +
                           "\"";
                }
            }
        } else if (!m.accept_special(std::get<protocol::Special>(parts[i]).name)) {
            return "item " + std::to_string(i) + " refused: special " + std::get<protocol::Special>(parts[i]).name;
        }
    }
    CHECK(!m.pruned());  // the output grammars stay under the parse-stack cap
    return m.accepting() ? "" : "not accepting";
}

}  // namespace ttiom::test::chat
