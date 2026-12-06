// SPDX-License-Identifier: Apache-2.0

#include "models/deepseek/engram/row_format.hpp"

#include <stdexcept>

namespace ttiom::models::deepseek::engram {

void RowFormat::dequantize(std::span<const std::byte> row, std::span<bfloat16> out) const {
    if (row.size() != kRowBytes || out.size() != static_cast<std::size_t>(kRowValues)) {
        throw std::invalid_argument("deepseek RowFormat::dequantize: a row of 264 B into 256 values");
    }
    ttiom::engram::dequantize_e4m3(row, out);
}

}  // namespace ttiom::models::deepseek::engram
