// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "ttiom/chat/chat.hpp"
#include "ttiom/chat/output_constraint.hpp"

// DeepSeek-V4.1-Flash's chat format: rendering chats into parts prompts, constrained output grammars, sampling
// defaults, and client tool normalization.
namespace ttiom::chat {

inline constexpr std::string_view served_model = "deepseek-v4.1-flash";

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

Rendered render(const Chat&);                         // throws RenderError
std::string output_grammar(const OutputConstraint&);  // throws std::invalid_argument
const FormatDefaults& defaults();
// The function object the server built from a client tool ({name, description?, parameters?}); custom: a
// Responses custom tool. Returns the object the template renders.
ordered_json tool(ordered_json function, bool custom);

}  // namespace ttiom::chat
