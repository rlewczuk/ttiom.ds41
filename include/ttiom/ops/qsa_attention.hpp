// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ttnn/tensor/tensor.hpp>

namespace ttiom::ops {

// GQA sparse attention over listed KV rows: 16 q heads over 2 KV heads, head dim 256, no sink. For row r with n = the
// entries of list[r, ·] before the first skip_row, q head h, g = ⌊h / 8⌋ (HF's repeat_kv), entry e_j (u_j = e_j / S,
// s_j = e_j mod S):
//   z_j = scale · Σ_d q[0, h, r, d] · k[u_j, g, s_j, d]
//   out[0, 0, r, 256h + d] = Σ_{j<n} softmax(z)_j · v[u_j, g, s_j, d]      (n = 0: +0)
//
// clang-format off
// | Tensor | Shape                                       | Dtype                | Layout    | Memory                  |
// |--------|---------------------------------------------|----------------------|-----------|-------------------------|
// | q      | [1, 16, R, 256] (head-major)                | BFLOAT16 or FLOAT32  | TILE      | interleaved, DRAM or L1 |
// | k, v   | [U, 2, S, 256] each, the same dtype         | BFLOAT8_B or BFLOAT16| TILE      | interleaved, DRAM       |
// | list   | [1, 1, R, L]                                | UINT32               | ROW_MAJOR | interleaved, DRAM or L1 |
// | out    | [1, 1, R, 4,096] (head h at columns 256h …) | q's dtype            | TILE      | interleaved, DRAM or L1 |
// clang-format on
//
// - R a positive multiple of 32, U >= 1, S a positive multiple of 32, U · S < 2³² − 1, L >= 1. The tensors are on one
//   device and out is none of the inputs' buffers.
// - list: each row's valid entries first, then skip_row (0xFFFF'FFFF) to its end; every valid entry < U · S. Not
//   checked on the device: an entry >= U · S reads outside k and v. A row with n = 0 reads no KV and gives +0 in all
//   its 4,096 values.
// - Numerics: q · k and p · v on the FPU at HiFi4 into an fp32 Dest; the softmax (running max, exp, sum, rescale)
//   in fp32 on the SFPU with an exact exp. Precision follows q: bf16 q gives p as bf16 into p · v and a bf16 out
//   rounded to nearest even; fp32 q keeps q and p fp32 in their CBs (TF32 at the FPU) and gives an fp32 out.
// - Bits: a row's output bits are a function of its q row, its list's valid entries in order and the K/V values
//   they name, never of R, its index in a tile, the other rows, L, U or where in k and v the rows sit. Its list is
//   cut into pieces of a fixed entry count, and their partial results are combined by a tree of fixed fan-in in
//   ascending order, whose shape depends on n alone; which core runs which piece or fold, and whether a K/V row is
//   read from DRAM or from the call's L1 stage of the rows its lists name (prefill sizes), never changes the bits.
// - Enqueued on CQ0; allocates nothing (its scratch is in L1 CBs). scale is compile-time; the buffer addresses are
//   runtime arguments and each row's n is read on the device, so one program per (shapes, dtypes, memory kinds,
//   scale, stage slots) serves any lists, and a trace replays them.
// - The CBs and the per-core pool of partials fit below the lowest L1 buffer allocated at the call (the caller's,
//   and q, list and out when in L1); the pool grows with L (at the default piece size L may reach several 10⁵
//   entries). At R >= the grid's cores the K/V stage takes up to 768 KiB a core of what L1 has left there: other
//   L1 buffers leave fewer slots, which stage fewer rows (never other bits) in another program.
// - std::invalid_argument, naming the tensor (list for an L whose pool does not fit that L1), for any other shape,
//   dtype, layout, memory, device or aliasing, thrown before anything is enqueued.
void qsa_attention(
    const ttnn::Tensor& q,
    const ttnn::Tensor& k,
    const ttnn::Tensor& v,
    const ttnn::Tensor& list,
    float scale,
    const ttnn::Tensor& out);

}  // namespace ttiom::ops
