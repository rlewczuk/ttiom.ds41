// SPDX-License-Identifier: Apache-2.0

// The Model's MoE shape (docs/MODELS.md § 6.11): what the shared expert machinery (MoeStep, HotExpertFfn,
// ColdExpertFfn, the Host Forms) takes from the Model.

#pragma once

namespace ttiom::moe {

struct MoeShape {
    int layers, experts, k;  // DeepSeek 40, 384, 6; Qwen 40, 256, 8
    int dim, inter;          // 5,120, 2,304; 2,048, 512
    float swiglu_limit;      // 10 (DeepSeek's clamp); 0: none
    bool round_fp8;          // DeepSeek's FP8 E4M3 rounding of h (its QAT); false for Qwen
};

}  // namespace ttiom::moe
