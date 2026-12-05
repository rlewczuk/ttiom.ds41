// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ttiom::ops::detail {

// The fallback default C, for a group width or grid kBlockNormChunksByWidth does not cover, keeps at least this many
// group tiles per chunk. A call takes ~14 us fixed + ~0.8 us per tile of a unit + ~0.27 us per reducer slot: at R = 32,
// W = 5120 on the p150a C = 10 / 16 / 20 / 32 / 40 took 32.9 / 25.0 / 26.3 / 24.3 / 28.4 us per call (opbench).
inline constexpr std::uint32_t kBlockNormMinChunkTiles = 5;

// The default C tuned per group width G (opbench block_norm/*, p150a, R = 32, us per call): G = 128 C = 1 / 2 / 4:
// 11.6 / 8.9 / 7.6; G = 512 C = 2 / 4 / 8 / 16: 17.5 / 13.5 / 11.4 / 12.4; G = 1280 C = 5 / 8 / 10 / 20: 19.3 / 15.0 /
// 16.9 / 16.0; G = 5120 as above; zero-centred groups (opbench block_norm/g*): G = 256 of W = 4096 C = 1 / 2 / 4 / 8:
// 19.8 / 15.4 / 12.4 / 14.3; G = 2048 of W = 8192 C = 1 / 2 / 4 / 8 / 16 / 32 / 64: 97.7 / 54.0 / 33.0 / 25.1 / 23.7 /
// 27.6 / 40.9. An entry applies to a group of that width and to a W = G call alike, when its C fits
// the grid and the L1 budget, else the fallback rule.
struct BlockNormChunks {
    std::uint32_t width_tiles;  // G / 32
    std::uint32_t chunks;
};
inline constexpr BlockNormChunks kBlockNormChunksByWidth[] = {{4, 4}, {8, 4}, {16, 8}, {40, 8}, {64, 16}, {160, 32}};
inline constexpr std::size_t kBlockNormL1Budget = std::size_t{1024} * 1024;  // CB bytes per core

// The work of one block_norm call on a core grid. Wt = W / 32, Gt = G / 32, NG = W / G groups per row; a pair
// P = t · NG + g is (row tile t, group g), and its statistic is one norm of width G. The T · NG pairs (T = R / 32) run
// in launches (programs, in order on one CQ) of at most `grid` pairs each, all full but the last. A unit of a launch
// is (pair p, chunk c), p local to the launch: group tiles [c·Kc, (c + 1)·Kc) of pair pair0 + p, i.e. W tiles
// g·Gt + c·Kc on, unit index u = p·C + c. Core i (logical (i / grid_y, i % grid_y), i < cores) runs units
// [first[i], first[i] + count[i]) in that order; local pair p's reducer is core p. At G = W (NG = 1) a pair is a row
// tile.
//
// The order (Reproducible Mode): a unit adds x² of its tiles in ascending k in one fp32 Dest tile, row-reduces it and
// sends the column to slot c of its reducer, which adds slots c = 0, 1, …, C − 1 in that order whatever their arrival
// order. So every group's statistic depends on (G, C) alone, never on the launch, the deal, W / G or R, and C on
// (G, grid) alone: a group's bits are those of a W = G call on its columns.
struct BlockNormLaunch {
    std::uint32_t pair0;  // its first pair
    std::uint32_t pairs;  // <= grid cores
    std::uint32_t cores;  // min(grid cores, pairs · C)
    std::vector<std::uint32_t> first, count;
};

struct BlockNormPartition {
    std::uint32_t width_tiles;              // Wt
    std::uint32_t group_tiles;              // Gt
    std::uint32_t groups;                   // NG = Wt / Gt
    std::uint32_t chunks;                   // C, a divisor of Gt
    std::uint32_t chunk_tiles;              // Kc = Gt / C
    std::uint32_t row_tiles;                // T = R / 32
    std::vector<BlockNormLaunch> launches;  // one for T · NG <= grid cores
    std::size_t l1_bytes;                   // CB bytes per core, block_norm_l1_bytes(Gt, C, out_fp32)
};

// x tiles per read barrier, weight tiles per group and out tiles per write group: a divisor of Kc up to 4.
std::uint32_t block_norm_group(std::uint32_t chunk_tiles);

// CB bytes per core at Gt group tiles and C chunks: a unit's Kc x tiles, the weight's raw and widened tiles and the out
// tiles (bf16, or fp32 for an fp32 out) by group, the partials, C receive slots, the scale, and C scale slots (the most
// units a core gets in a launch: its pairs <= its cores).
std::size_t block_norm_l1_bytes(std::uint32_t group_tiles, std::uint32_t chunks, bool out_fp32 = false);

// group = 0: G = W. chunks = 0: the default C, Gt's entry in kBlockNormChunksByWidth when it fits, else the largest
// divisor of Gt with C <= grid cores, Kc >= kBlockNormMinChunkTiles and the CBs (bf16 out) within kBlockNormL1Budget,
// else 1; so C never depends on the out dtype. Throws std::invalid_argument when rows or width is not a positive
// multiple of 32, the group is not a multiple of 32 dividing W, an override does not divide Gt or exceeds the grid's
// cores, or the CBs (at the out dtype) exceed the budget.
BlockNormPartition block_norm_partition(
    std::uint32_t rows,
    std::uint32_t width,
    std::uint32_t grid_x,
    std::uint32_t grid_y,
    std::uint32_t chunks = 0,
    std::uint32_t group = 0,
    bool out_fp32 = false);

}  // namespace ttiom::ops::detail
