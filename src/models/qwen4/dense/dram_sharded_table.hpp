// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>

#include "dense/dram_sharded.hpp"

namespace ttiom::models::qwen4 {

// lm_head [2,048, 248,320] at 2 readers and an fp32 out is cut into chunks whose circular buffers (ds::plan, in1 at the
// weight's own tile size) fit kCbBudget. At bfp8_b (the Pack's default) 5 of 1,552 tiles (1,038,720 B), inside the
// range where opbench saw every config run; 4 would fit (1,304,320 B) but lies between opbench's measured fit and
// refuse points, unmeasured. At bf16 (the Pack's --dense-bf16) 7 of 1,120 tiles (1,155,072 B), the fewest that fit.
constexpr std::uint32_t head_chunks(ttnn::DataType head) { return head == ttnn::DataType::BFLOAT8_B ? 5 : 7; }

// Qwen's DRAM-sharded weights (src/dense/dram_sharded.hpp), by name without "layers.L.", for an lm_head of dtype
// `head` (the Pack's); siblings add their rows. The head's logits are a padded output at bank counts that do not
// divide it.
constexpr auto dram_sharded_table(ttnn::DataType head) {
    using dense::ds::Entry;
    constexpr ttnn::DataType kFp32 = ttnn::DataType::FLOAT32;
    return std::array{
        Entry{.name = "lm_head.weight", .readers = 2, .chunks = head_chunks(head), .out = kFp32, .pads = true},
    };
}

}  // namespace ttiom::models::qwen4
