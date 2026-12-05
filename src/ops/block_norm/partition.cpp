// SPDX-License-Identifier: Apache-2.0

#include "ops/block_norm/partition.hpp"

#include <algorithm>
#include <iterator>
#include <stdexcept>
#include <string>

namespace ttiom::ops::detail {

namespace {

constexpr std::size_t kFp32Tile = 4096;
constexpr std::size_t kBf16Tile = 2048;

[[noreturn]] void fail(const std::string& what) { throw std::invalid_argument("block_norm: " + what); }

}  // namespace

std::uint32_t block_norm_group(std::uint32_t chunk_tiles) {
    return chunk_tiles % 4 == 0 ? 4 : (chunk_tiles % 2 == 0 ? 2 : 1);
}

std::size_t block_norm_l1_bytes(std::uint32_t group_tiles, std::uint32_t chunks, bool out_fp32) {
    const std::size_t kc = group_tiles / chunks;
    const std::size_t g = block_norm_group(static_cast<std::uint32_t>(kc));
    return (kc * kFp32Tile)                                // x
           + (g * kBf16Tile)                               // the weight's raw tiles
           + (2 * g * kFp32Tile)                           // the widened weight
           + (2 * g * (out_fp32 ? kFp32Tile : kBf16Tile))  // out
           + (2 * kFp32Tile)                               // the partials
           + (std::size_t{chunks} * kFp32Tile)             // the reducer's receive slots
           + kFp32Tile                                     // the reducer's scale
           + (std::size_t{chunks} * kFp32Tile);            // the scale slots
}

BlockNormPartition block_norm_partition(
    std::uint32_t rows,
    std::uint32_t width,
    std::uint32_t grid_x,
    std::uint32_t grid_y,
    std::uint32_t chunks,
    std::uint32_t group,
    bool out_fp32) {
    const std::uint32_t grid = grid_x * grid_y;
    if (rows == 0 || rows % 32 != 0) {
        fail("R = " + std::to_string(rows) + " is not a positive multiple of 32");
    }
    if (width == 0 || width % 32 != 0) {
        fail("W = " + std::to_string(width) + " is not a positive multiple of 32");
    }
    if (group == 0) {
        group = width;
    }
    if (group % 32 != 0 || width % group != 0) {
        fail("group = " + std::to_string(group) + " is not a multiple of 32 dividing W = " + std::to_string(width));
    }
    const std::uint32_t gt = group / 32;
    const std::uint32_t row_tiles = rows / 32;
    if (chunks == 0) {
        chunks = 1;
        const auto* entry = std::find_if(
            std::begin(kBlockNormChunksByWidth), std::end(kBlockNormChunksByWidth), [&](const BlockNormChunks& e) {
                return e.width_tiles == gt;
            });
        if (entry != std::end(kBlockNormChunksByWidth) && entry->chunks <= grid &&
            block_norm_l1_bytes(gt, entry->chunks) <= kBlockNormL1Budget) {
            chunks = entry->chunks;
        } else {
            for (std::uint32_t c = std::min(grid, gt); c > 1; --c) {
                if (gt % c == 0 && gt / c >= kBlockNormMinChunkTiles &&
                    block_norm_l1_bytes(gt, c) <= kBlockNormL1Budget) {
                    chunks = c;
                    break;
                }
            }
        }
    } else if (gt % chunks != 0 || chunks > grid) {
        fail(
            std::to_string(chunks) + " chunks do not divide " + std::to_string(gt) + " group tiles over " +
            std::to_string(grid) + " cores");
    }
    const std::size_t l1 = block_norm_l1_bytes(gt, chunks, out_fp32);
    if (l1 > kBlockNormL1Budget) {
        fail(
            std::to_string(chunks) + " chunks of G = " + std::to_string(group) + " need " + std::to_string(l1) +
            " bytes of L1 per core, over " + std::to_string(kBlockNormL1Budget));
    }

    BlockNormPartition p{
        .width_tiles = width / 32,
        .group_tiles = gt,
        .groups = width / group,
        .chunks = chunks,
        .chunk_tiles = gt / chunks,
        .row_tiles = row_tiles,
        .launches = {},
        .l1_bytes = l1};
    const std::uint32_t pairs = row_tiles * p.groups;
    for (std::uint32_t p0 = 0; p0 < pairs; p0 += grid) {
        BlockNormLaunch& l = p.launches.emplace_back(
            BlockNormLaunch{.pair0 = p0, .pairs = std::min(grid, pairs - p0), .cores = 0, .first = {}, .count = {}});
        const std::uint32_t units = l.pairs * chunks;
        l.cores = std::min(grid, units);
        const std::uint32_t base = units / l.cores;
        const std::uint32_t extra = units % l.cores;
        for (std::uint32_t i = 0; i < l.cores; ++i) {
            l.first.push_back((i * base) + std::min(i, extra));
            l.count.push_back(base + (i < extra ? 1 : 0));
        }
    }
    return p;
}

}  // namespace ttiom::ops::detail
