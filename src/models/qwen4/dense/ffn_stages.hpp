// SPDX-License-Identifier: Apache-2.0

// Qwen's FFN stages around MoeStep (HF's Qwen4MoeTextSparseMoeBlock; docs/architecture.md § 11.1 rows 27, 28, 32):
// the router, the sigmoid-gated Shared Expert and the combine into ffn_y. Composites on ttnn ops into preallocated
// tensors; each layer's weights are looked up per run (StageEnv::weight), so a recipe of some layers runs them.

#pragma once

#include <cstdint>
#include <memory>
#include <span>

#include "models/qwen4/dense/stage.hpp"
#include "ttiom/dense/layer_recipe.hpp"

namespace ttiom::models::qwen4 {

// Slot `router`, end of segment A_L after the FFN GR read: logits = ffn_x · mlp.gate.weight (point router.logits),
// probabilities = an fp32 softmax over the experts (point router.probs), staging = ffn_x (bf16 pairs) ‖ the
// probabilities. Precision::router: fp32 logits at HiFi4, else bf16 at HiFi2. pick: pick_rows. At R 32 under
// Precision::router it also computes the Shared Expert's g in the same matmul and sets buffers.shared_gate
// (router.cpp).
std::unique_ptr<dense::RouterStage> make_router(StageEnv&);
// Slot `shared_expert`, segment B_L before hooks.moe_hot(L): out = down(silu(gate(x)) · up(x)) bf16 (point
// shared.out), g = x · shared_expert_gate fp32 (point shared.gate), shared_y = sigmoid(g) ⊙ out fp32. With
// buffers.shared_gate set (made after the router), g is the router's: the router runs first in each layer (A_L
// before B_L).
std::unique_ptr<Stage> make_shared_expert(StageEnv&);
// Slot `ffn_combine`, the FFN tail of layer L, after hooks.moe_combine(L, routed): ffn_y = bf16(routed + shared_y),
// one fp32 add rounded once, held in the fp32 ffn_y.
std::unique_ptr<Stage> make_ffn_combine(StageEnv&);

// Host: the router's pick (HF's Qwen4MoeTextTopKRouter with norm_topk_prob): dense::route_rows on staging rows
// (rows × (dim/2 + experts) fp32, the probabilities last) with zero bias, k picks by probability in descending
// order (ties to the lower id), weights p / (Σ picks' p + 1e-20), and alternates.size() / rows alternates, ranks
// k+1 … weighted as picks. Empty alternate spans: none. Allocates nothing; experts over 256: std::invalid_argument.
void pick_rows(
    int experts,
    int k,
    std::span<const float> staging_rows,
    int rows,
    std::span<std::int32_t> picks,
    std::span<float> weights,
    std::span<std::int32_t> alternates,
    std::span<float> alternate_weights);

}  // namespace ttiom::models::qwen4
