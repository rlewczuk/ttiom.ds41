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
// `head` (the Pack's). Readers per bank from opbench's qwen_* families at the Pack's dtypes (docs/PERF.md § Qwen
// dense): 1 for the GR reads' down projections (2 is slower), else 2. `pads`: the head's logits, GR's [down ‖ inject]
// (N 12 → 16 tiles: its slices read the first 384 columns) and the indexer's qk (20 → 32 tiles: a page view or a
// slice of its first 640); every other stage writes into a buffer of the model's N. A weight left out stays
// interleaved (qwen4's WeightMatmul).
constexpr auto dram_sharded_table(ttnn::DataType head) {
    using dense::ds::Entry;
    constexpr ttnn::DataType kFp32 = ttnn::DataType::FLOAT32;
    constexpr ttnn::DataType kBf16 = ttnn::DataType::BFLOAT16;
    return std::array{
        Entry{.name = "lm_head.weight", .readers = 2, .chunks = head_chunks(head), .out = kFp32, .pads = true},
        Entry{
            .name = "attn_hyper_connection.down_inject.weight", .readers = 1, .chunks = 1, .out = kFp32, .pads = true},
        Entry{.name = "mlp_hyper_connection.down_inject.weight", .readers = 1, .chunks = 1, .out = kFp32, .pads = true},
        Entry{
            .name = "hyper_connection_mixer.input_mix_weight_down.weight",
            .readers = 1,
            .chunks = 1,
            .out = kFp32,
            .pads = false},
        Entry{.name = "linear_attn.out_proj.weight", .readers = 2, .chunks = 1, .out = kFp32, .pads = false},
        Entry{.name = "linear_attn.in_proj_z.weight", .readers = 2, .chunks = 1, .out = kBf16, .pads = false},
        Entry{.name = "self_attn.o_proj.weight", .readers = 2, .chunks = 1, .out = kFp32, .pads = false},
        Entry{.name = "self_attn.k_proj.weight", .readers = 2, .chunks = 1, .out = kFp32, .pads = false},
        Entry{.name = "self_attn.v_proj.weight", .readers = 2, .chunks = 1, .out = kBf16, .pads = false},
        Entry{.name = "self_attn.indexer.index_qk_proj.weight", .readers = 2, .chunks = 1, .out = kFp32, .pads = true},
        Entry{.name = "mlp.shared_expert.gate_proj.weight", .readers = 2, .chunks = 1, .out = kBf16, .pads = false},
        Entry{.name = "mlp.shared_expert.up_proj.weight", .readers = 2, .chunks = 1, .out = kBf16, .pads = false},
        Entry{.name = "mlp.shared_expert.down_proj.weight", .readers = 2, .chunks = 1, .out = kBf16, .pads = false},
    };
}

}  // namespace ttiom::models::qwen4
