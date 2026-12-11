// SPDX-License-Identifier: Apache-2.0

#include "layer_kind.hpp"

#include <algorithm>

namespace ttiom::test::qwen4 {

std::string layer_kind(int layer, std::span<const int> qsa_layers, std::span<const int> engram_layers) {
    std::string kind = std::ranges::find(qsa_layers, layer) != qsa_layers.end() ? "qsa" : "gdn";
    if (std::ranges::find(engram_layers, layer) != engram_layers.end()) {
        kind += "+engram";
    }
    return kind;
}

}  // namespace ttiom::test::qwen4
