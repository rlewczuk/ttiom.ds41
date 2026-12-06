// SPDX-License-Identifier: Apache-2.0

// Qwen's calls block of the output grammar: encoding_qwen4.py's <tool_call> blocks (_tool_call_segments) with the
// declared tools and their typed arguments, each reading back through qwen4_detector.py's _CALL_RE and _ARG_RE.

#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "chat/json_schema_grammar.hpp"
#include "chat/output_grammar.hpp"
#include "chat/qwen4/format.hpp"
#include "chat/qwen4/schema_type.hpp"

namespace ttiom::chat::qwen4 {

namespace {

using chat::detail::Alt;
using chat::detail::GrammarWriter;
using chat::detail::literal;
using chat::detail::member;
using chat::detail::SchemaConverter;

// A value's terminator. The detector's lazy _ARG_RE ends a value at the first `\r?\n</parameter>`, and
// _decode_call turns `\r\n` into `\n` first, so a value text holds no `\n</parameter>` and does not end in `\r`.
constexpr std::string_view end_text = "\n</parameter>";
constexpr const char* value_end = R"("\n</parameter>\n")";

class Writer {
public:
    Writer(GrammarWriter& w, const OutputConstraint& c, bool loose) : w_(w), c_(c), loose_(loose) {}

    std::string block() {
        // Calls: the tools' alternatives after one shared opening; the first one fixed with first_tool.
        std::set<std::string> names;
        std::vector<std::string> tools;
        std::string first;
        for (const ConstraintTool& t : c_.tools) {
            if (!names.insert(t.name).second) {
                continue;  // the first one's parameters win
            }
            const std::string params = parameters(t.parameters);
            tools.push_back(w_.rule(
                literal(t.name + ">\n") + " " + params + R"( "</function>\n" <"</tool_call>">)", {Alt{{params}}}));
            if (c_.first_tool && *c_.first_tool == t.name) {
                first = tools.back();
            }
        }
        const std::string open = R"(<"<tool_call>"> "\n<function=" )";
        std::string body;
        std::vector<Alt> alts;
        for (const std::string& t : tools) {
            body += (body.empty() ? "" : " | ") + t;
            alts.push_back(Alt{{t}});
        }
        const std::string any_tool = tools.size() == 1 ? tools[0] : w_.rule(body, std::move(alts));
        const std::string call = w_.rule(open + any_tool, {Alt{{any_tool}}});
        const std::string first_call = first.empty() ? call : w_.rule(open + first, {Alt{{first}}});
        return c_.single_invoke ? first_call : w_.rule(first_call + " " + call + "*", {Alt{{first_call}}});
    }

private:
    // A tool's parameters: any sequence of its declared keys, each with its value and terminator.
    std::string parameters(const ordered_json& schema) {
        SchemaConverter conv(w_, schema, loose_);
        const ordered_json* props = member(schema, "properties");
        const ordered_json* add = member(schema, "additionalProperties");
        std::string keys;
        std::vector<Alt> alts;
        if (props && props->is_object()) {
            for (const auto& [key, sub] : props->items()) {
                const std::string v = value(conv, sub);
                keys += (keys.empty() ? "" : " | ") + literal(key + ">\n") + " " + v;
                alts.push_back(Alt{{v}});
            }
        } else if (!(add && add->is_boolean() && !add->get<bool>())) {
            const std::string v = text_value();
            keys = R"([^>\n]+ ">\n" )" + v;
            alts.push_back(Alt{{v}});
        }
        if (keys.empty()) {
            return w_.rule("\"\"");
        }
        const std::string key_rule = w_.rule(keys, std::move(alts));
        const std::string param = w_.rule(R"("<parameter=" )" + key_rule, {Alt{{key_rule}}});
        return w_.rule(param + "*");
    }

    // A property's value with its terminator, by the detector's _schema_type: a string kind (string enums too) the
    // value text, which the detector reads back raw; any other kind its JSON value.
    std::string value(SchemaConverter& conv, const ordered_json& schema) {
        if (schema_type(schema) == "string") {
            return text_value();
        }
        const std::string v = conv.value(schema);
        return w_.rule(v + " " + value_end, {Alt{{v}}});
    }
    std::string text_value() { return w_.rule(text() + " " + value_end, {Alt{{text()}}}); }

    // The value text: no `\n</parameter>`, not ending in `\r`. A right-recursive automaton over the prefixes of
    // end_text (it has no border, so on a mismatch only `\n` restarts a match), plus a state after `\r`. Every
    // alternative starts with a terminal (no left recursion, no `*` over a nullable item), and every state but the
    // one after `\r` may end.
    std::string text() {
        if (!text_.empty()) {
            return text_[0];
        }
        const std::size_t n = end_text.size();  // states 0 .. n-1: that many bytes of end_text matched
        for (std::size_t i = 0; i <= n; ++i) {
            text_.push_back(w_.reserve());  // text_[n]: after `\r`
        }
        const std::string& after_cr = text_[n];
        const std::string restart = R"("\n" )" + text_[1] + R"( | "\r" )" + after_cr;
        w_.define(text_[0], R"([^\n\r] )" + text_[0] + " | " + restart + R"( | "")", {Alt{}});
        for (std::size_t i = 1; i < n; ++i) {
            const std::string c(1, end_text[i]);  // `<`, `/`, letters, `>`: no escape needed
            // The last byte would complete end_text: no transition on it.
            const std::string on_next = i + 1 < n ? "\"" + c + "\" " + text_[i + 1] + " | " : "";
            w_.define(text_[i], on_next + restart + " | [^" + c + "\\n\\r] " + text_[0] + R"( | "")", {Alt{}});
        }
        w_.define(
            after_cr, R"([^\n\r] )" + text_[0] + " | " + restart, {Alt{{text_[0]}}, Alt{{text_[1]}}, Alt{{after_cr}}});
        return text_[0];
    }

    GrammarWriter& w_;
    const OutputConstraint& c_;
    bool loose_;
    std::vector<std::string> text_;
};

struct ToolCallBlock final : chat::detail::CallsBlock {
    std::string define(GrammarWriter& w, const OutputConstraint& c, bool loose) const override {
        return Writer(w, c, loose).block();
    }
};

}  // namespace

std::string output_grammar(const OutputConstraint& c) {
    static const ToolCallBlock block;
    return chat::detail::output_grammar(c, block);
}

}  // namespace ttiom::chat::qwen4
