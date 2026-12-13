// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttiom/chat/chat.hpp"

// DeepSeek-V4.1's chat template entry point with explicit numeric reasoning effort.
namespace ttiom::chat::deepseek {

// The template with a numeric reasoning effort (1..100, rendered in thinking mode only; else RenderError
// reasoning_effort); ttiom::chat::render maps Chat::effort onto it.
Rendered render(const Chat& chat, int effort);  // throws RenderError

}  // namespace ttiom::chat::deepseek
