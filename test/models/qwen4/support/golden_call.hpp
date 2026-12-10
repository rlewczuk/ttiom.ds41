// SPDX-License-Identifier: Apache-2.0

// One layer's MoE call read from a Qwen golden set (MOE/MODEL's qwen4_moe_direct and qwen4_moe_all_hot): golden
// ffn.x, router.picks and router.weights of rows [first, first + rows), as the MoE kit's direct calls take them.

#pragma once

#include <string>

#include "direct_call.hpp"
#include "qwen4/golden.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/moe/moe_shape.hpp"

namespace ttiom::test::qwen4 {

// The call `what` at `layer` in a step of R rows: g's tokens, ffn.x rounded to bf16 (x_bf16, the bf16 the driver
// writes into ffn_x, and x, its float value), router.picks and router.weights. REQUIREs rows × shape.dim values of x
// and rows × shape.k picks and weights.
test::moe::DirectCall golden_call(
    const Golden& g,
    const ttiom::moe::MoeShape& shape,
    int layer,
    ttiom::dense::Mode mode,
    int R,
    int first,
    int rows,
    std::string what);

}  // namespace ttiom::test::qwen4
