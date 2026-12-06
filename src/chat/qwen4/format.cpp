// SPDX-License-Identifier: Apache-2.0

#include "chat/qwen4/format.hpp"

#include <utility>

namespace ttiom::chat::qwen4 {

// The model card's sampling (README.md: thinking 1.0/0.95/20, presence 0; non-thinking 0.7/0.8/20, presence 1.5),
// thinking also generation_config.json's.
const FormatDefaults& defaults() {
    static const FormatDefaults d{{1.0, 0.95, 20, 0.0}, {0.7, 0.8, 20, 1.5}};
    return d;
}

ordered_json tool(ordered_json function, bool /*custom*/) { return function; }

}  // namespace ttiom::chat::qwen4
