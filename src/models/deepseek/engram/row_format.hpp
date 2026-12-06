// SPDX-License-Identifier: Apache-2.0

// DeepSeek's stored Engram row (docs/MODELS.md § 6.12): 256 E4M3fn values and 8 E8M0 scales, one per 32.

#pragma once

#include <cstddef>
#include <span>
#include <string_view>

#include "ttiom/engram/policy.hpp"

namespace ttiom::models::deepseek::engram {

inline constexpr int kRowValues = 256;
inline constexpr std::size_t kRowBytes = 264;  // kRowValues + kRowValues / 32

class RowFormat final : public ttiom::engram::RowFormat {
public:
    std::string_view name() const override { return "e4m3"; }
    int values() const override { return kRowValues; }
    std::size_t bytes() const override { return kRowBytes; }
    void dequantize(std::span<const std::byte> row, std::span<bfloat16> out) const override;
};

}  // namespace ttiom::models::deepseek::engram
