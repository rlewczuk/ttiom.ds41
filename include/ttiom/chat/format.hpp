// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

#include "ttiom/chat/cache_cause.hpp"
#include "ttiom/chat/chat.hpp"
#include "ttiom/chat/output_constraint.hpp"
#include "ttiom/chat/output_parser.hpp"
#include "ttiom/protocol/event.hpp"

// A Model's chat format (docs/MODELS.md § 6.8): everything of the chat side that names its prompt texts, chosen by the
// engine's ready.model through format_for. The rest of ttiom_chat and the server are Model-free.
namespace ttiom::chat {

// A mode's sampling defaults, for the server keys a config leaves unset.
struct Sampling {
    double temperature = 1.0;
    double top_p = 1.0;  // thinking: the floor (sampling.thinking.min_top_p); chat: the default (defaults.top_p)
    std::optional<std::int32_t> top_k;  // sent as generate.top_k by mode; nullopt: none sent
    double presence_penalty = 0;
};
struct FormatDefaults {
    Sampling thinking, chat;
};

class ChatFormat {  // one per Model, stateless, thread-safe
public:
    virtual ~ChatFormat() = default;
    virtual Rendered render(const Chat&) const = 0;                         // throws RenderError
    virtual std::string output_grammar(const OutputConstraint&) const = 0;  // throws std::invalid_argument
    virtual std::unique_ptr<OutputParser> parser(ParserOptions) const = 0;
    virtual BreakCause classify_break(const protocol::CacheBreakEvent&, const Rendered& new_render) const = 0;
    virtual RenderCause classify_render(
        const RenderCheck&,
        const Rendered& next,
        std::int64_t sent_from,
        std::int64_t P,
        const Message& turn) const = 0;
    virtual const FormatDefaults& defaults() const = 0;
    // The function object the server built from a client tool ({name, description?, parameters?}); custom: a
    // Responses custom tool. Returns the object the template renders.
    virtual ordered_json tool(ordered_json function, bool custom) const = 0;
};

// The format of a served Model name; nullptr: none. The only chat code naming a Model.
const ChatFormat* format_for(std::string_view served_model);

}  // namespace ttiom::chat
