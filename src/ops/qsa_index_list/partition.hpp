// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

namespace ttiom::ops::detail {

// A list row's L entries as granules of 16 u32 (64 B, the largest NoC alignment), so that every chunk's DRAM and L1
// offsets stay aligned; the last granule is partial when L % 16 != 0.
inline constexpr std::uint32_t kQsaIndexListGranule = 16;
// The default C's cap: more chunks multiply the per-unit reads and scans of the picks prefix. 3 is the best C of the
// R = 32 sweep (docs/PERF.md § qsa_index_list); no larger C was measured with one unit per core.
inline constexpr std::uint32_t kQsaIndexListMaxChunks = 3;

// The work of one qsa_index_list call on a core grid. A unit is (row r, chunk c), u = r·C + c: list columns
// [16·bounds[c], min(16·bounds[c + 1], width)). Core i (logical (i / grid_y, i % grid_y), i < cores) runs units
// [first[i], first[i] + count[i]) in that order.
struct QsaIndexListPartition {
    std::uint32_t rows;    // R
    std::uint32_t width;   // L
    std::uint32_t chunks;  // C
    // C + 1 granule bounds, 0 .. ⌈L / 16⌉: the first G % C chunks get one more of the G granules. The kernel's
    // unit() (kernels/qsa_index_list.cpp) computes the same split on the device: change both together.
    std::vector<std::uint32_t> bounds;
    std::uint32_t cores;  // min(grid cores, R·C)
    std::vector<std::uint32_t> first, count;
};

// chunks = 0: the default C, the largest C <= kQsaIndexListMaxChunks with R·C <= grid cores and C <= ⌈L / 16⌉,
// else 1. Throws std::invalid_argument when R or L is 0 or an override is outside 1 .. ⌈L / 16⌉.
QsaIndexListPartition qsa_index_list_partition(
    std::uint32_t rows, std::uint32_t width, std::uint32_t grid_x, std::uint32_t grid_y, std::uint32_t chunks = 0);

}  // namespace ttiom::ops::detail
