// SPDX-License-Identifier: Apache-2.0

// The Model's MoE shape (docs/MODELS.md § 6.11): what the shared expert machinery (MoeStep, HotExpertFfn,
// ColdExpertFfn, the Host Forms) takes from the Model.

#pragma once

namespace ttiom::moe {

struct MoeShape {
    int layers, experts, k;  // DeepSeek 40, 384, 6
    int dim, inter;          // 5,120, 2,304
    float swiglu_limit;      // 10 (DeepSeek's clamp; > 0)
};

}  // namespace ttiom::moe
