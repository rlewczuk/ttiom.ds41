// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <string_view>
#include <vector>

#include "chat/parts.hpp"
#include "ttiom/chat/chat.hpp"
#include "ttiom/protocol/request.hpp"

// The port of encoding.py's encode_messages (no server additions), under deepseek::render(). The golden and oracle
// tests call encode_messages directly: it reproduces encoding.py's output, EOS on a final assistant message included.
namespace ttiom::chat::deepseek::detail {

using chat::detail::PartsBuilder;
using chat::detail::Recorder;

// encoding.py's special-token strings: template text is split on them (PartsBuilder), client text never is.
const std::vector<std::string_view>& special_tokens();

// A message with the flags only render() sets.
struct Item {
    Message msg;
    bool open = false;            // no EOS after an assistant message (encoding.py's wo_eos)
    int index = -1;               // the position in Chat::messages, for RenderError::param; -1 for inserted messages
    int request_tools_from = -1;  // msg.tools[j] for j >= this are Chat::tools[j - this]
    bool instruction = false;     // the inserted turn-instruction message
};

// encoding.py's encode_messages(messages, thinking_mode, drop_thinking=drop_thinking, reasoning_effort=effort),
// appended to out, recording segments into rec when given (out must be rec's). Throws RenderError.
void encode(
    PartsBuilder& out, std::vector<Item> items, Mode mode, int effort, bool drop_thinking, Recorder* rec = nullptr);
protocol::Parts encode_messages(const std::vector<Message>& messages, Mode mode, int effort, bool drop_thinking);

// The item's tools as tools_from_openai_format gives them: qualified name (ns::name) and parameters (null when
// absent). Throws RenderError.
std::vector<ConstraintTool> constraint_tools(const Item& item);

}  // namespace ttiom::chat::deepseek::detail
