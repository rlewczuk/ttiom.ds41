// SPDX-License-Identifier: Apache-2.0

// DeepSeek's calls block of the output grammar: encoding.py's DSML calls with the declared tools and their typed
// arguments.

#include <set>
#include <string>
#include <vector>

#include "chat/deepseek/format.hpp"
#include "chat/json_schema_grammar.hpp"
#include "chat/output_grammar.hpp"

namespace ttiom::chat::deepseek {

namespace {

using chat::detail::Alt;
using chat::detail::GrammarWriter;
using chat::detail::literal;
using chat::detail::member;
using chat::detail::SchemaConverter;

// encoding.py's DSML layout: `<` then the special ｜DSML｜ then the tag name.
constexpr const char* dsml = R"(<"｜DSML｜">)";
constexpr const char* free_text = ".*";  // the engine's any-text fast path; never a special

std::string close_tag(const char* tag) { return std::string(R"("</" )") + dsml + " \" " + tag + ">\""; }

class Writer {
public:
    Writer(GrammarWriter& w, const OutputConstraint& c, bool loose) : w_(w), c_(c), loose_(loose) {}

    std::string block() {
        // Invokes: the tools' alternatives after one shared opening; the first one fixed with first_tool.
        std::set<std::string> names;
        std::vector<std::string> tools;
        std::string first;
        for (const ConstraintTool& t : c_.tools) {
            if (!names.insert(t.name).second) {
                continue;  // the first one's parameters win
            }
            const std::string params = parameters(t.parameters);
            tools.push_back(
                w_.rule(literal(t.name + "\">\n") + " " + params + " \"\\n\" " + close_tag("invoke"), {Alt{{params}}}));
            if (c_.first_tool && *c_.first_tool == t.name) {
                first = tools.back();
            }
        }
        const std::string open = std::string("\"<\" ") + dsml + R"( " invoke name=\"" )";
        std::string body;
        std::vector<Alt> alts;
        for (const std::string& t : tools) {
            body += (body.empty() ? "" : " | ") + t;
            alts.push_back(Alt{{t}});
        }
        const std::string any_tool = tools.size() == 1 ? tools[0] : w_.rule(body, std::move(alts));
        const std::string invoke = w_.rule(open + any_tool, {Alt{{any_tool}}});
        const std::string first_invoke = first.empty() ? invoke : w_.rule(open + first, {Alt{{first}}});
        const std::string invokes = c_.single_invoke
                                        ? first_invoke
                                        : w_.rule(first_invoke + " ( \"\\n\" " + invoke + " )*", {Alt{{first_invoke}}});
        return w_.rule(
            std::string("\"<\" ") + dsml + R"( " calls>\n" )" + invokes + " \"\\n\" " + close_tag("calls"),
            {Alt{{invokes}}});
    }

    // A tool's parameters: any sequence of its declared names joined by \n, each with its value forms.
    std::string parameters(const ordered_json& schema) {
        SchemaConverter conv(w_, schema, loose_);
        const ordered_json* props = member(schema, "properties");
        const ordered_json* add = member(schema, "additionalProperties");
        std::string names;
        std::vector<Alt> alts;
        if (props && props->is_object()) {
            for (const auto& [key, sub] : props->items()) {
                const std::string forms = value_forms(conv, sub);
                names += names.empty() ? "" : " | ";
                names += literal(key + "\" string=\"");
                names += " ";
                names += forms;
                alts.push_back(Alt{{forms}});
            }
        } else if (!(add && add->is_boolean() && !add->get<bool>())) {
            const std::string forms = value_forms(conv, nullptr);
            names = R"([^"\n]+ "\" string=\"" )" + forms;
            alts.push_back(Alt{{forms}});
        }
        if (names.empty()) {
            return w_.rule("\"\"");
        }
        const std::string name_rule = w_.rule(names, std::move(alts));
        const std::string param =
            w_.rule(std::string("\"<\" ") + dsml + R"( " parameter name=\"" )" + name_rule, {Alt{{name_rule}}});
        return w_.rule("( " + param + " ( \"\\n\" " + param + " )* )?");
    }

    // From `string="`: `true">` with the raw text, and/or `false">` with the JSON value, then the close tag.
    std::string value_forms(SchemaConverter& conv, const ordered_json& schema) {
        const SchemaConverter::Forms f = conv.forms(schema);
        std::string body;
        std::vector<std::string> needs;  // the JSON value's rule, when it is the only form
        int forms = 0;
        if (f.strings) {
            std::string text = free_text;
            if (f.string_literals && !loose_) {
                std::string lits;
                for (const std::string& s : *f.string_literals) {
                    lits += (lits.empty() ? "" : " | ") + literal(s);
                }
                text = w_.rule(lits);
            }
            body = R"("true\">" )" + text;
            ++forms;
        }
        if (f.others) {
            const std::string v = conv.value(schema);
            body += (body.empty() ? "" : " | ") + std::string(R"("false\">" )") + v;
            if (forms++ == 0) {
                needs.push_back(v);
            }
        }
        return w_.rule(
            (forms == 1 ? body : "( " + body + " )") + " " + close_tag("parameter"),
            {Alt{forms == 1 ? needs : std::vector<std::string>{}}});
    }

    GrammarWriter& w_;
    const OutputConstraint& c_;
    bool loose_;
};

struct DsmlBlock final : chat::detail::CallsBlock {
    std::string define(GrammarWriter& w, const OutputConstraint& c, bool loose) const override {
        return Writer(w, c, loose).block();
    }
};

}  // namespace

std::string output_grammar(const OutputConstraint& c) {
    static const DsmlBlock block;
    return chat::detail::output_grammar(c, block);
}

}  // namespace ttiom::chat::deepseek
