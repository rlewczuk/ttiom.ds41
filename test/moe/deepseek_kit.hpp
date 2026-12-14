// SPDX-License-Identifier: Apache-2.0

// DeepSeek's MoeShape for the MoE test kit (support/moe_stack.hpp): kDeepSeekShape at the GgufSet's layers and
// experts.

#pragma once

#include "deepseek_shape.hpp"
#include "moe_stack.hpp"

namespace ttiom::test::moe {

inline ttiom::moe::MoeShape deepseek_shape(const GgufSet& model) {
    ttiom::moe::MoeShape s = ttiom::test::kDeepSeekShape;
    s.layers = model.layers();
    s.experts = model.experts();
    return s;
}

}  // namespace ttiom::test::moe
