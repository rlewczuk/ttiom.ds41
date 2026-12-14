// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ttiom::dense {

inline constexpr std::uint32_t kTileDim = 32;
inline constexpr std::uint32_t kFaceDim = 16;
inline constexpr std::size_t kBf16TileBytes = std::size_t{kTileDim} * kTileDim * sizeof(std::uint16_t);
inline constexpr std::size_t kFp32TileBytes = std::size_t{kTileDim} * kTileDim * sizeof(float);

// Host-only row-major → TILED_NFACES transforms (docs/formats.md § Dense TILED_NFACES tile layout).
// All functions validate input byte size and non-zero dimensions (throwing std::invalid_argument on mismatch),
// zero-pad to whole 32×32 tiles, and parallelize across tile rows for large matrices (≥ 4 MiB output).

// Row-major BF16 [R, C] (1-D [C] as R = 1) → BF16 TILED_NFACES.
void tilize_nk_bf16(std::span<const std::byte> src, std::uint32_t R, std::uint32_t C, std::vector<std::byte>& out);

// Row-major F32 [R, C] → F32 TILED_NFACES.
void tilize_nk_f32(std::span<const std::byte> src, std::uint32_t R, std::uint32_t C, std::vector<std::byte>& out);

// Row-major F32 [R, C] narrowed via to_bf16 → BF16 TILED_NFACES (GGUF F32 norms uploaded as bf16).
void tilize_nk_f32_to_bf16(
    std::span<const std::byte> src, std::uint32_t R, std::uint32_t C, std::vector<std::byte>& out);

// Row-major BF16 [valid_n, K] transposed to [K, padded_n] → BF16 TILED_NFACES.
// Columns [valid_n, padded_n) and any tail to whole 32×32 tiles are zero-padded.
// Handles unpadded kn (padded_n == valid_n), width-sharded padded, and per-chunk row slices.
void tilize_kn_bf16(
    std::span<const std::byte> src,
    std::uint32_t K,
    std::uint32_t valid_n,
    std::uint32_t padded_n,
    std::vector<std::byte>& out);

// Row-major F32 [N, K] transposed to [K, N] → F32 TILED_NFACES.
void tilize_kn_f32(std::span<const std::byte> src, std::uint32_t K, std::uint32_t N, std::vector<std::byte>& out);

// Row-major F32 [N, K] transposed to [K, N], tilized, and split via split_bf16 into hi / lo BF16 tiles.
void tilize_kn_f32_split_bf16(
    std::span<const std::byte> src,
    std::uint32_t K,
    std::uint32_t N,
    std::vector<std::byte>& hi_out,
    std::vector<std::byte>& lo_out);

// Row-major BF16 [N, K] split into o_groups groups of [N / o_groups, K] and transposed per group to
// [o_groups, K, N / o_groups] → BF16 TILED_NFACES. Throws std::invalid_argument if o_groups == 0 or N % o_groups != 0.
void tilize_wo_a_bf16(
    std::span<const std::byte> src,
    std::uint32_t K,
    std::uint32_t N,
    std::uint32_t o_groups,
    std::vector<std::byte>& out);

}  // namespace ttiom::dense
