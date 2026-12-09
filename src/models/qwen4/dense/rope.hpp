// SPDX-License-Identifier: Apache-2.0

// Qwen's RoPE (docs/MODELS.md § 6.4): the first 64 of a head's 256 dims (head_dim · partial_rotary_factor) at θ
// rope_theta, no YaRN, no inverse rotation; after the converter's per-head permutation they are the last 64 dims in
// adjacent pairs, which the shared dense::rope rotates.

#pragma once

#include <cstdint>

#include <ttnn/distributed/types.hpp>

#include "dense/rope.hpp"

namespace ttiom::models::qwen4 {

struct Qwen4Args;

// HF's inv_freq, 1 / θ^(2i/64) for i = 0 … 31, in torch's fp32 steps (the exponent and the power rounded to fp32,
// then 1.0f / it). std::invalid_argument for rope_theta <= 0 or a rotary width head_dim · partial_rotary_factor
// other than 64, naming the value.
dense::RopeFreqs rope_freqs(const Qwen4Args&);

// The cos and sin tables of positions 0 … n − 1 on `device`, [n, 64] bf16 ROW_MAJOR (dense::upload_rope_table at
// rope_freqs). std::invalid_argument for n outside [1, 2^24] (fp32 positions are exact there). The caller holds them:
// one copy serves every R (16 MiB each at n = 131,072).
dense::RopeTables rope_tables(ttnn::MeshDevice& device, const Qwen4Args&, std::int64_t n);

}  // namespace ttiom::models::qwen4
