// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttiom/moe/moe_shape.hpp"

namespace ttiom::test {

// DeepSeek's MoeShape (docs/MODELS.md § 6.11), for fixtures with DeepSeek's dims whatever their layers and experts.
inline constexpr ttiom::moe::MoeShape kDeepSeekShape{
    .layers = 40, .experts = 384, .k = 6, .dim = 5120, .inter = 2304, .swiglu_limit = 10.0F, .round_fp8 = true};

}  // namespace ttiom::test
