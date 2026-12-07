// SPDX-License-Identifier: Apache-2.0

#include "models/qwen4/engram/row_format.hpp"

#include <stdexcept>

namespace ttiom::models::qwen4::engram {

void RowFormat::dequantize(std::span<const std::byte> row, std::span<bfloat16> out) const {
    if (row.size() != kRowBytes || out.size() != static_cast<std::size_t>(kRowValues)) {
        throw std::invalid_argument("qwen4 RowFormat::dequantize: a row of 136 B into 128 values");
    }
    ttiom::engram::dequantize_q8_0(row, out);
}

}  // namespace ttiom::models::qwen4::engram
