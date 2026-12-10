// SPDX-License-Identifier: Apache-2.0

// Qwen's device Prompt Cache layout (docs/MODELS.md § 6.6): pure arithmetic over kv_layout.hpp, no TTNN.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "ttiom/engine/kv_policy.hpp"

namespace ttiom::models::qwen4 {

// Rows in whole 32-position groups of G bytes (kv_layout::group_bytes): per QSA layer K head 0, K head 1, V head 0,
// V head 1 (each its groups' raw tile pages), then its pooled-key rows [first/4, ⌈end/32⌉·8), each row its 4 tile
// slices. The point is kv_layout::kPointBytes at every R; R is readable only at the position.
class Qwen4KvPolicy final : public engine::KvPolicy {
public:
    explicit Qwen4KvPolicy(std::uint32_t format);  // 2 or 3, else std::invalid_argument

    std::uint32_t format() const override { return format_; }
    std::int64_t row_align() const override;
    std::size_t rows_bytes(std::int64_t first, std::int64_t end) const override;
    std::vector<std::byte> slice_rows(
        std::int64_t begin, std::int64_t end, std::int64_t first, std::span<const std::byte> rows) const override;
    std::size_t point_bytes(std::int64_t R) const override;
    bool readable(std::int64_t R, std::int64_t position) const override { return R >= 0 && R == position; }

private:
    std::uint32_t format_;
};

}  // namespace ttiom::models::qwen4
