// SPDX-License-Identifier: Apache-2.0

#include "ttiom/chat/format.hpp"

#include <string_view>

#include "chat/deepseek/format.hpp"
#include "chat/qwen4/format.hpp"

namespace ttiom::chat {

const ChatFormat* format_for(std::string_view served_model) {
    if (served_model == "deepseek-v4.1-flash") {
        return &deepseek::format();
    }
    if (served_model == "qwen4-35b-a3b") {
        return &qwen4::format();
    }
    return nullptr;
}

}  // namespace ttiom::chat
