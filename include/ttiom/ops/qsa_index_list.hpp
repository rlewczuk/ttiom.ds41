// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <ttnn/tensor/tensor.hpp>

#include "ttiom/ops/row_write.hpp"

namespace ttiom::ops {

// The largest picks width K: a unit's L1 scratch (two slots of a list chunk, the picks prefix and the tails row)
// grows with K.
inline constexpr std::uint32_t qsa_index_list_max_picks = 4'096;

// A sparse attention's KV row list from its chosen blocks, in one dataflow-only program. Block b covers KV rows
// 4b .. 4b + 3. For every row r, with n = the number of picks[r, ·] lanes before the first skip_row (0xFFFF'FFFF;
// the lanes after it are not used) and (tb, tc) = tails[r, 0..1]:
//   list[r, 4i + j]     = 4 · picks[r, i] + j      (i < n, j < 4)
//   list[r, 4n + j]     = 4 · tb + j               (j < tc)
//   list[r, 4n + tc ..] = skip_row                 (to L - 1)
// L = 4 · K + 4, so every row ends in at least one skip_row; a row with n = 0 and tc = 0 is all skip_row. Entries
// keep the picks' lane order. Block ids must be below 2^30 - 1 and tc in 0 .. 3 (a larger tc is read as 3); neither
// is checked, since n, tb and tc are read on the device. Enqueued on CQ0; allocates nothing. The buffer addresses are
// runtime arguments: calls on other buffers of the same specs share one program, so a program-cache hit and a trace
// replay work.
//
// | Tensor | Shape                        | Dtype  | Layout    | Memory                  |
// |--------|------------------------------|--------|-----------|-------------------------|
// | picks  | [1, 1, R, K]                 | UINT32 | ROW_MAJOR | interleaved, DRAM or L1 |
// | tails  | [1, 1, R, 2]                 | UINT32 | ROW_MAJOR | interleaved, DRAM or L1 |
// | list   | [1, 1, R, 4K + 4], prealloc  | UINT32 | ROW_MAJOR | interleaved, DRAM or L1 |
//
// R >= 1, 1 <= K <= qsa_index_list_max_picks; the tensors are on one device and list is neither input's buffer.
// std::invalid_argument, naming the tensor, for any other shape, dtype, layout, memory or aliasing.
void qsa_index_list(const ttnn::Tensor& picks, const ttnn::Tensor& tails, const ttnn::Tensor& list);

}  // namespace ttiom::ops
