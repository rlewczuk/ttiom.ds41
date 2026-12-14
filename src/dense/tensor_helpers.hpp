// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include <ttnn/tensor/tensor.hpp>
#include <ttnn/types.hpp>

// Host and device tensor helpers shared by the dense Runtime and the Models' stages: the mix column pitch and its
// host maps, the bf16 split, and page views.
namespace ttiom::dense {

// The mixes' column pitch on the device: column c is column 0 of tile c of its tile row, the other elements 0, so
// each column is a tile-aligned slice. pre and post are [1,1,R,128], comb [1,1,R,512].
inline constexpr int kColumnPitch = 32;

// Host: [rows × n] → [rows × 32n] at the column pitch, zeros elsewhere; throws std::invalid_argument unless n > 0
// and v's size is a multiple of n.
std::vector<float> to_columns(std::span<const float> v, int n);

// Host: [rows × 32n] → [rows × n], element column 32c of each row; throws std::invalid_argument unless n > 0 and
// v's size is a multiple of 32n.
std::vector<float> from_columns(std::span<const float> v, int n);

// Host: fp32 → bf16 bits, round to nearest even; NaN stays a quiet NaN.
std::uint16_t to_bf16(float v);

// Host: hi = bf16(v) and lo = bf16(v − hi), each rounded to nearest even, as bf16 bit patterns; v − hi is exact in
// fp32, so hi + lo carries 16 of v's 24 significand bits and lo's rounding the rest.
void split_bf16(std::span<const float> v, std::span<std::uint16_t> hi, std::span<std::uint16_t> lo);

// A non-owning view of a DRAM- or L1-interleaved tensor's pages [first_page, first_page + n), in order, in t's memory
// config, with another 4-D shape of t's page size in `layout` and `dtype` (t's when absent) whose n pages fit;
// first_page a multiple of that buffer type's bank count (the view's page 0 must sit in bank 0). std::invalid_argument
// otherwise. `t` must outlive it. A bf16 TILE page and a ROW_MAJOR row of 1,024 bf16 are both 2,048 B, so a bf16 TILE
// [1,H,R,D] is the ROW_MAJOR [1, H·R/32, D/32, 1024] whose row (g, c) is tile column c of tile row g (the
// view dense::rope rotates through).
ttnn::Tensor page_view(
    const ttnn::Tensor& t,
    const ttnn::Shape& shape,
    std::uint64_t first_page = 0,
    ttnn::Layout layout = ttnn::Layout::TILE,
    std::optional<ttnn::DataType> dtype = std::nullopt);

}  // namespace ttiom::dense
