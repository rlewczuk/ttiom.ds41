// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <ttnn/tensor/tensor.hpp>

namespace ttiom::ops {

// An RMSNorm over groups of G columns of each row, in multi-core programs:
//   out[r, c] = cast(w'(c) · (in[r, c] · rsqrt(Σ_{k ∈ group(c)} in[r, k]² · fp32(1/G) + eps))),
//   group(c) = [⌊c/G⌋·G, ⌊c/G⌋·G + G); w'(c) = fp32(weight[c]), or fp32(1.0f + fp32(weight[c])) rounded to nearest
//   even when `zero_centred`; cast = bf16 to nearest even for a BFLOAT16 out, none for a FLOAT32 out.
// group = 0 is G = W (one statistic per row, deepseek::block_norm's, model.py 281-293). Everything before the cast in
// fp32 on the SFPU, in torch's order: the statistic, x · s, then · w'. A group is split into chunks over the cores;
// the chunks' row sums are added on one reducer core per (32-row tile, group) pair in a fixed order that depends on
// (G, the core grid) alone (Reproducible Mode), so a group's result equals a W = G call on its columns, and is the
// same at every R and at every row index of its tile (one row-sum tree for every row). Enqueued on CQ0; allocates
// nothing (partials and scales travel between the cores' L1); `eps` is compiled into the program, the buffer addresses
// are runtime arguments, so a program-cache hit and a trace replay work.
//
// | Tensor | Shape                                      | Dtype               | Layout | Memory                  |
// |--------|--------------------------------------------|---------------------|--------|-------------------------|
// | in     | [1, 1, R, W]                               | FLOAT32             | TILE   | interleaved, DRAM or L1 |
// | weight | [1, W] (only row 0 of each tile is read)   | BFLOAT16            | TILE   | interleaved, DRAM or L1 |
// | out    | [1, 1, R, W], preallocated                 | BFLOAT16 or FLOAT32 | TILE   | interleaved, DRAM or L1 |
//
// weight has one value per column (a per-head weight is replicated to [1, W] by the caller). R >= 32 and W >= 32 are
// multiples of 32; G is a multiple of 32 that divides W. One program (launch) per run of up to the device's compute
// cores (110 on the p150a) pairs, with one reducer core per pair, enqueued in order; R / 32 · W / G <= the cores is
// one launch. The three tensors are distinct buffers on one device. std::invalid_argument, naming the tensor or the
// group, for any other shape, dtype, layout, memory or group, or aliased tensors. NaN and Inf inputs are outside the
// contract.
void block_norm(
    const ttnn::Tensor& in,
    const ttnn::Tensor& weight,
    float eps,
    const ttnn::Tensor& out,
    std::uint32_t group = 0,
    bool zero_centred = false);

}  // namespace ttiom::ops
