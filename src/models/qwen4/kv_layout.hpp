// SPDX-License-Identifier: Apache-2.0

// Qwen's Prompt Cache byte layout (docs/MODELS.md § 6.6): the one owner of every Qwen KV byte size, used by the
// policy (kv_policy.cpp) and the device copies (dense/kv_io.cpp). Host only. Keyed by the Prompt Cache format:
// 2 (qwen4.kv_format bfp8_b), 3 (bf16).

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ttiom::models::qwen4::kv_layout {

inline constexpr std::uint32_t kBfp8 = 2, kBf16 = 3;  // the formats

inline constexpr int kLayers = 40;
inline constexpr int kQsaLayers = 10, kGdnLayers = 30;
inline constexpr bool is_qsa(int layer) { return layer % 4 == 3; }  // 3, 7, …, 39; the rest are Gated DeltaNet

// Rows: a group is 32 positions, one tile row. K and V [N, 2, S, 256] TILE: a group of one head is 8 tiles. Pooled
// keys [1, 1, N·S/4 + pad, 128] TILE: a key per 4 positions, 8 a group, a tile row of 32 keys is 4 tiles.
inline constexpr std::int64_t kGroup = 32;
inline constexpr int kKvHeads = 2;
inline constexpr std::int64_t kGroupTiles = 8;   // 256 / 32
inline constexpr std::int64_t kPool = 4;         // positions per pooled key
inline constexpr std::int64_t kPooledTiles = 4;  // 128 / 32: a pooled tile row's tiles
inline constexpr std::int64_t kPooledPerGroup = kGroup / kPool;

inline void check_format(std::uint32_t format) {
    if (format != kBfp8 && format != kBf16) {
        throw std::invalid_argument(
            "qwen4 kv_layout: format " + std::to_string(format) + " is not 2 (bfp8_b) or 3 (bf16)");
    }
}

// A tile page: bfp8_b 64 B of exponents (16 per face) then 4 faces of 256 mantissa bytes; bf16 4 faces of 512 B.
inline std::size_t tile_bytes(std::uint32_t format) {
    check_format(format);
    return format == kBfp8 ? 1'088 : 2'048;
}
inline std::size_t kv_group_bytes(std::uint32_t format) {  // one head's group: 8,704 / 16,384 B
    return static_cast<std::size_t>(kGroupTiles) * tile_bytes(format);
}
// A pooled key row's slice in one of its 4 tiles: bfp8_b its 2 face-row exponent bytes then its 32 mantissa bytes,
// bf16 its 64 B.
inline std::size_t slice_bytes(std::uint32_t format) {
    check_format(format);
    return format == kBfp8 ? 34 : 64;
}
inline std::size_t pooled_row_bytes(std::uint32_t format) {
    return static_cast<std::size_t>(kPooledTiles) * slice_bytes(format);
}
// One QSA layer's group: K and V of both heads, then its 8 pooled rows.
inline std::size_t layer_group_bytes(std::uint32_t format) {
    return (std::size_t{2} * kKvHeads * kv_group_bytes(format)) +
           (static_cast<std::size_t>(kPooledPerGroup) * pooled_row_bytes(format));
}
inline std::size_t group_bytes(std::uint32_t format) {  // G: 359,040 / 675,840 B
    return static_cast<std::size_t>(kQsaLayers) * layer_group_bytes(format);
}
// The rows payload of [first, end), first a multiple of 32: G per group, end rounded up to a whole group.
inline std::size_t rows_bytes(std::uint32_t format, std::int64_t first, std::int64_t end) {
    return group_bytes(format) * static_cast<std::size_t>(((end + kGroup - 1) / kGroup) - (first / kGroup));
}

// Where row j (0 … 31) of a tile keeps its bytes: the runs of a slice, in slice order (left face, then right face).
struct Run {
    std::size_t at, bytes;
};
inline std::array<Run, 4> slice_runs(std::uint32_t format, std::int64_t j) {
    const auto face = static_cast<std::size_t>(2 * (j / 16));  // the left face of the row's pair
    const auto i = static_cast<std::size_t>(j % 16);
    check_format(format);
    if (format == kBfp8) {
        return {
            {{(16 * face) + i, 1},
             {(16 * (face + 1)) + i, 1},
             {64 + (256 * face) + (16 * i), 16},
             {64 + (256 * (face + 1)) + (16 * i), 16}}};
    }
    return {{{(512 * face) + (32 * i), 32}, {(512 * (face + 1)) + (32 * i), 32}, {0, 0}, {0, 0}}};
}

// The point, per set, raw device bytes in this order: per GDN layer its Recurrent State block ([32, 128, 128] fp32
// TILE: 512 pages of 4,096 B); per GDN layer its 3 conv rows ([3, 8192] fp32); the Engram conv history's 9 rows
// ([9, 8192] fp32, slot order); per QSA layer its 3 index-key tail rows ([3, 128] fp32).
inline constexpr std::size_t kRecurrentPages = 512, kRecurrentPageBytes = 4'096;
inline constexpr std::size_t kRecurrentBytes = kRecurrentPages * kRecurrentPageBytes;  // 2,097,152
inline constexpr std::size_t kConvRows = 3, kConvRowBytes = 8'192 * 4;
inline constexpr std::size_t kConvBytes = kConvRows * kConvRowBytes;  // 98,304
inline constexpr std::size_t kEngramRows = 9, kEngramRowBytes = 8'192 * 4;
inline constexpr std::size_t kEngramBytes = kEngramRows * kEngramRowBytes;  // 294,912
inline constexpr std::size_t kTailRows = 3, kTailRowBytes = 128 * 4;
inline constexpr std::size_t kTailBytes = kTailRows * kTailRowBytes;  // 1,536
inline constexpr std::size_t kPointBytes =
    (kGdnLayers * (kRecurrentBytes + kConvBytes)) + kEngramBytes + (kQsaLayers * kTailBytes);
static_assert(kPointBytes == 66'173'952);

}  // namespace ttiom::models::qwen4::kv_layout
