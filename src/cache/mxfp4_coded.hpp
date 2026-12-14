// SPDX-License-Identifier: Apache-2.0

#pragma once

// On-the-fly conversion of raw GGML_TYPE_MXFP4 (block_mxfp4) tile-row strips to Coded Form
// 1,088 B pages (docs/formats.md § Coded Form 1,088 B page layout).
//
// Each 32-row strip of W [N, K] (K > 0, K % 64 == 0) is 17 * K bytes in both block_mxfp4
// and Coded Form (K / 64 pages of 1,088 B), so conversion maps 1:1 in byte size and offset.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace ttiom::cache::detail {

constexpr std::size_t kMxfp4BlockBytes = 17;
constexpr std::size_t kMxfp4BlockElems = 32;
constexpr std::size_t kCodedPageBytes = 1088;
constexpr std::size_t kStripRows = 32;
constexpr std::uint8_t kMinValidScale = 3;
constexpr std::uint8_t kMaxValidScale = 252;

struct Mxfp4ScaleError {
    std::size_t row = 0;    // 0-based row within the converted strip span
    std::size_t block = 0;  // 0-based 32-weight block along K
    std::uint8_t scale = 0;
};

// Bytes of one 32-row strip of W [N, K] (17 * K).
constexpr std::size_t mxfp4_strip_bytes(std::size_t cols) noexcept { return kMxfp4BlockBytes * cols; }

// Scalar reference converter. Preconditions: cols > 0, cols % 64 == 0, src.size() == dst.size(),
// src.size() % mxfp4_strip_bytes(cols) == 0. Returns the first out-of-range scale (s < 3 or s > 252),
// or std::nullopt on success.
std::optional<Mxfp4ScaleError> mxfp4_strips_to_coded_scalar(
    std::span<const std::byte> src, std::span<std::byte> dst, std::size_t cols);

// AVX-512 (F + BW + VL) converter with identical semantics and preconditions. Caller must check
// host::detail::cpu_features() before calling directly.
std::optional<Mxfp4ScaleError> mxfp4_strips_to_coded_avx512(
    std::span<const std::byte> src, std::span<std::byte> dst, std::size_t cols);

// Runtime-dispatching entry point: validates preconditions (throws std::invalid_argument on mismatch)
// and dispatches to AVX-512 when host::detail::cpu_features() supports AVX512F + AVX512BW + AVX512VL,
// falling back to scalar otherwise.
std::optional<Mxfp4ScaleError> mxfp4_strips_to_coded(
    std::span<const std::byte> src, std::span<std::byte> dst, std::size_t cols);

}  // namespace ttiom::cache::detail
