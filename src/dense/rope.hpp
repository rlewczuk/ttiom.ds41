// SPDX-License-Identifier: Apache-2.0

// RoPE on the device, Model-free: the cos/sin tables from a Model's 32 frequencies, the pair-swap matrix and the
// in-place rotation of a head's last 64 dims (rotary_embedding_llama). Each Model forms its own frequencies and caches
// the uploads where its stage keeps them.

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <ttnn/distributed/types.hpp>
#include <ttnn/tensor/tensor.hpp>

namespace ttiom::dense {

inline constexpr int kRopeDim = 64;  // the last 64 dims of a head rotate, as adjacent pairs

// A Model's 32 rotation frequencies in fp32, pair i rotating by pos · f[i].
using RopeFreqs = std::array<float, kRopeDim / 2>;

// cos (or sin) of positions first_pos .. first_pos + count - 1, [count, 64] row-major: angles pos · f in fp32 (as
// torch.outer forms them), cos/sin in double, rounded to fp32; each pair's value twice. Positions are exact below 2^24.
std::vector<float> rope_values(const RopeFreqs&, bool sine, std::int64_t first_pos, std::int64_t count);
// rope_values rounded to bf16 (nearest even).
std::vector<bfloat16> rope_table(const RopeFreqs&, bool sine, std::int64_t first_pos, std::int64_t count);

// A pair of tables on the device, [n, 64] bf16 ROW_MAJOR.
struct RopeTables {
    ttnn::Tensor cos, sin;
};

// rope_table(freqs, sine, 0, n) on `device`: [n, 64] bf16 ROW_MAJOR, DRAM-interleaved. The caller caches it.
ttnn::Tensor upload_rope_table(ttnn::MeshDevice& device, const RopeFreqs& freqs, bool sine, std::int64_t n);

// rotary_embedding_llama's [32,32] pair-swap matrix, row-major: T[2i,2i+1] = 1, T[2i+1,2i] = -1, so x·cos + (x·T)·sin
// rotates adjacent pairs; its transpose (`inverse`) rotates back with the same cos and sin.
std::vector<bfloat16> trans_matrix(bool inverse);

// trans_matrix on `device`, [1,1,32,32] bf16 TILE, DRAM-interleaved. The caller caches it.
ttnn::Tensor upload_trans_mat(ttnn::MeshDevice& device, bool inverse);

// cos and sin at the step's positions, [1,1,R,64] bf16 TILE, preallocated; pos [1,R] u32 ROW_MAJOR.
void gather_cos_sin(const RopeTables&, const ttnn::Tensor& pos, ttnn::Tensor& cos, ttnn::Tensor& sin);

// rope's preallocated slice output for an x of [1,H,R,D]: rot [1,H,R,64] bf16 TILE, or none at R = 32, where the
// slice is a transient instead: ttnn::slice into a preallocated output runs a slice and a copy. The transient is
// 256 KiB at H = 64; at R = 2,048 it would be 16 MiB, so that shape keeps the buffer.
struct RopeScratch {
    std::optional<ttnn::Tensor> rot;
};
RopeScratch rope_scratch(ttnn::MeshDevice&, std::uint32_t heads, std::uint32_t R);

// Rotates the last 64 dims of every head of x [1,H,R,D] (bf16 TILE, DRAM- or L1-interleaved, D a multiple of 32
// above 64) in place by cos/sin [1,1,R,64] TILE, the inverse rotation with the inverse trans_mat; HiFi4, fp32
// accumulation. Those dims are tile columns D/32 − 2 and D/32 − 1 of each head's tile rows, so on x's ROW_MAJOR page
// view [1, H·R/32, D/32, 1024] (page_view) they are two rows: a slice of them (into scratch.rot's view: a slice and a
// copy; without scratch.rot a transient viewed as TILE), rotary_embedding_llama (its result a transient: it takes no
// output) and a slice_write of that back; 4 programs with scratch.rot, 3 without.
void rope(
    const ttnn::Tensor& x,
    const ttnn::Tensor& cos,
    const ttnn::Tensor& sin,
    const ttnn::Tensor& trans_mat,
    const RopeScratch& scratch);

}  // namespace ttiom::dense
