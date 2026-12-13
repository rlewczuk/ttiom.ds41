// SPDX-License-Identifier: Apache-2.0

#include "chat/output_grammar.hpp"

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "chat/json_schema_grammar.hpp"
#include "ttiom/chat/format.hpp"

namespace ttiom::chat {

namespace {

using detail::Alt;
using detail::GrammarWriter;
using detail::jws;
using detail::max_grammar_bytes;
using detail::max_grammar_rules;
using detail::SchemaConverter;

constexpr const char* free_text = ".*";  // the engine's any-text fast path; never a special

class Builder {
public:
    Builder(const OutputConstraint& c, bool loose) : c_(c), loose_(loose) {}

    std::string text() {
        std::string root;
        if (c_.reasoning) {
            root = std::string(free_text) + R"( <"</think>"> )";
        }
        using Calls = OutputConstraint::Calls;
        if (c_.calls == Calls::required) {
            root += wblock();
        } else if (!c_.json) {
            root += free_text;
            if (c_.calls == Calls::optional) {
                root += " " + block() + "?";  // .* already takes the whitespace before the opener
            }
        } else {
            const std::string ws = jws(w_);
            SchemaConverter conv(w_, *c_.json, loose_);
            const std::string v = conv.root_value();
            if (c_.calls == Calls::none) {
                root += ws + " " + v + " " + ws;
            } else {
                // Bounded whitespace and EOS after the value, or any opener whitespace and the block; or no
                // content and the block.
                const std::string wb = wblock();
                const std::string after = w_.rule(ws + " | " + wb, {Alt{{ws}}, Alt{{wb}}});
                const std::string content = w_.rule(ws + " " + v + " " + after, {Alt{{v, after}}});
                root += w_.rule(content + " | " + wb, {Alt{{content}}, Alt{{wb}}});
            }
        }
        return w_.text(root);
    }

    const GrammarWriter& writer() const { return w_; }

private:
    // The output parser's whitespace (output_parser.cpp is_space), any amount, then the calls block.
    std::string wblock() {
        const std::string b = block();
        const std::string name = w_.reserve();
        w_.define(name, "[ \\t\\n\\r] " + name + " | " + b, {Alt{{name}}, Alt{{b}}});
        return name;
    }

    std::string block() {
        if (block_.empty()) {
            block_ = detail::define_calls_block(w_, c_, loose_);
        }
        return block_;
    }

    const OutputConstraint& c_;
    bool loose_;
    GrammarWriter w_;
    std::string block_;
};

}  // namespace

std::string output_grammar(const OutputConstraint& c) {
    if (c.calls != OutputConstraint::Calls::none) {
        if (c.tools.empty()) {
            throw std::invalid_argument("output constraint: calls without tools");
        }
        if (c.first_tool) {
            bool found = false;
            for (const ConstraintTool& t : c.tools) {
                found = found || t.name == *c.first_tool;
            }
            if (!found) {
                throw std::invalid_argument("output constraint: first_tool is not one of tools");
            }
        }
    }
    Builder exact(c, false);
    std::string text = exact.text();
    const GrammarWriter& w = exact.writer();
    if (text.size() <= max_grammar_bytes && w.rules() <= max_grammar_rules && !w.unproductive()) {
        return text;
    }
    // Too large, or a schema with no finite instance: every schema becomes any JSON value. Still too large, the
    // text goes as built and the engine refuses it.
    Builder loose(c, true);
    return loose.text();
}

}  // namespace ttiom::chat
