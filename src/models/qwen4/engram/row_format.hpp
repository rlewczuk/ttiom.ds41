// SPDX-License-Identifier: Apache-2.0

// Qwen's stored Engram row (docs/MODELS.md § 6.12; QUANT-FORMATS findings.md § Engram rows): 128 values as 4 GGUF
// Q8_0 blocks, each an fp16 scale and 32 int8.

#pragma once

#include <cstddef>
#include <span>
#include <string_view>

#include "ttiom/engram/policy.hpp"

namespace ttiom::models::qwen4::engram {

inline constexpr int kRowValues = 128;
inline constexpr std::size_t kRowBytes = 136;  // kRowValues / 32 · 34

class RowFormat final : public ttiom::engram::RowFormat {
public:
    std::string_view name() const override { return "q8_0"; }
    int values() const override { return kRowValues; }
    std::size_t bytes() const override { return kRowBytes; }
    void dequantize(std::span<const std::byte> row, std::span<bfloat16> out) const override;
};

}  // namespace ttiom::models::qwen4::engram
