// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <string>

#include "ttiom/chat/format.hpp"

// DeepSeek-V4.1's chat format (docs/MODELS.md § 6.8): its template, DSML output parser, calls block and cause rules.
namespace ttiom::chat::deepseek {

const ChatFormat& format();

// The template with a numeric reasoning effort (1..100, rendered in thinking mode only; else RenderError
// reasoning_effort); format().render maps Chat::effort onto it.
Rendered render(const Chat& chat, int effort);  // throws RenderError
std::unique_ptr<OutputParser> make_parser(ParserOptions options);
std::string output_grammar(const OutputConstraint& constraint);  // throws std::invalid_argument
const CauseRules& cause_rules();

}  // namespace ttiom::chat::deepseek
