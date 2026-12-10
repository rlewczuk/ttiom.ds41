// SPDX-License-Identifier: Apache-2.0

// Qwen's Gated Residual (HF's Qwen4MoeTextGatedResidual; GR's spec § GR stages, docs/architecture.md § 11.1 rows 6–8,
// 26): the read of the 4 streams into one sublayer input and its post, and the write of a sublayer output back into
// the streams. Composites on ops::block_norm, ttnn::matmul and eltwise, ops::hc_pre and ops::hc_post, each into
// preallocated tensors.

#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include <ttnn/tensor/tensor.hpp>

#include "dense/points.hpp"
#include "models/qwen4/dense/stage.hpp"

namespace ttiom::models::qwen4 {

enum class Sublayer : std::uint8_t { attn, ffn };

// A GR read: xn = block_norm(in, hc_norm, eps) per stream (group hidden_size, zero-centred); [down ‖ inject] =
// xn · down_inject (the Pack's input_mix_weight_down ‖ block_inject_weight at pitch 32; input_mix_weight_down
// without an inject); g = sigmoid(silu(down / 4) · input_mix_weight_up); x32 = Σ_s 0.25 · (g ⊙ xn)_s
// (ops::hc_pre), x = bf16(x32); with an inject, post = 2 · sigmoid(inject / 4) at dense::kColumnPitch.
// Points, p the prefix: p.gr.norm, p.gr.down (before / 4), p.gr.up (before sigmoid), p.gr.inject (before / 4) and
// p.post at pitch 32, p.x on x32 before the cast. Precision::hc: xn and silu's output fp32 and HiFi4, else bf16 and
// HiFi2; the matmul outputs are fp32 at both.
struct GrReadSpec {
    std::string points;   // "attn", "ffn"; the final mix's for GR/HEAD
    std::string weights;  // the weight names' prefix, e.g. "attn_hyper_connection." or "hyper_connection_mixer."
    bool top = false;     // the weights are top ones (StageEnv::top), not the layer's
    ttnn::Tensor& in;     // [1,1,R,4·hidden] fp32
    ttnn::Tensor* x;      // [1,1,R,hidden] bf16, or null: x32 only
    ttnn::Tensor& x32;    // [1,1,R,hidden] fp32
    ttnn::Tensor* post;   // [1,1,R,128], or null: no inject
    // Another GR read of the same program whose scratch this one shares (the reads never overlap on CQ0); null: own.
    const Stage* share = nullptr;
};
std::unique_ptr<Stage> make_gr_read(StageEnv&, GrReadSpec);
// The sublayer's read: attn from streams into attn_x, attn_x32, attn_post; ffn from mid into ffn_x, ffn_x32,
// ffn_post. `share`: as GrReadSpec's.
std::unique_ptr<Stage> make_gr_read(StageEnv&, Sublayer, const Stage* share = nullptr);

// A GR write: ops::hc_post(y, residual, post, comb = the identity, out), out_s = residual_s + post_s · y; attn:
// streams, attn_y, attn_post into mid; ffn: mid, ffn_y, ffn_post into streams. No point (mid and out are the
// program's).
std::unique_ptr<Stage> make_gr_write(StageEnv&, Sublayer);

// The PointMap of the posts and injects at dense::kColumnPitch: [R, 128] on the device ↔ [T, 4] golden.
const dense::PointMap* post_map();

}  // namespace ttiom::models::qwen4
