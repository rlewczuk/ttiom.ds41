// SPDX-License-Identifier: Apache-2.0

#include "chat/qwen4/format.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

namespace ttiom::chat::qwen4 {

// The model card's sampling (README.md: thinking 1.0/0.95/20, presence 0; non-thinking 0.7/0.8/20, presence 1.5),
// thinking also generation_config.json's.
const FormatDefaults& defaults() {
    static const FormatDefaults d{{1.0, 0.95, 20, 0.0}, {0.7, 0.8, 20, 1.5}};
    return d;
}

ordered_json tool(ordered_json function, bool /*custom*/) { return function; }

namespace {

// Each member delegates to the free function of the same name; qualified, since the member hides it.
class Format final : public ChatFormat {
public:
    Rendered render(const Chat& c) const override { return qwen4::render(c); }
    std::string output_grammar(const OutputConstraint& c) const override { return qwen4::output_grammar(c); }
    std::unique_ptr<OutputParser> parser(ParserOptions o) const override { return make_parser(std::move(o)); }
    BreakCause classify_break(const protocol::CacheBreakEvent& e, const Rendered& new_render) const override {
        return chat::classify_break(e, new_render, cause_rules());
    }
    RenderCause classify_render(
        const RenderCheck& check,
        const Rendered& next,
        std::int64_t sent_from,
        std::int64_t P,
        const Message& turn) const override {
        return chat::classify_render(check, next, sent_from, P, turn, cause_rules());
    }
    const FormatDefaults& defaults() const override { return qwen4::defaults(); }
    ordered_json tool(ordered_json function, bool custom) const override {
        return qwen4::tool(std::move(function), custom);
    }
};

}  // namespace

const ChatFormat& format() {
    static const Format f;
    return f;
}

}  // namespace ttiom::chat::qwen4
