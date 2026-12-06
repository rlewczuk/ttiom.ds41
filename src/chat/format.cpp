// SPDX-License-Identifier: Apache-2.0

#include "ttiom/chat/format.hpp"

#include <string_view>

#include "chat/deepseek/format.hpp"

namespace ttiom::chat {

const ChatFormat* format_for(std::string_view served_model) {
    if (served_model == "deepseek-v4.1-flash") {
        return &deepseek::format();
    }
    return nullptr;
}

}  // namespace ttiom::chat
