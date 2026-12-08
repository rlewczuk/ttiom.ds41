// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>

#include "dense/dram_sharded.hpp"

namespace ttiom::models::deepseek {

// DeepSeek's DRAM-sharded weights (src/dense/dram_sharded.hpp), by name without "layers.L.".
// Readers per bank from opbench (docs/PERF.md § Op microbenchmarks): 2 where 1 overflows a circular buffer (wq_b,
// the head) or 2 is faster. `pads`: the router's scores, the head's logits and the indexer's weights (N 1 → 16 tiles)
// are page views of a padded output; every other stage writes into a buffer of the model's N. The compressor's wkv is
// fp32 for its ratio-2 calls; its ratio-1 call asks Linear::of for bf16. Engram's wkv in 2 chunks (1 overflows the
// circular buffers, 4 is slower), uploaded by its hook (Context::upload_sharded), not by Weights.
inline constexpr auto kDramShardedTable = [] {
    using dense::ds::Entry;
    constexpr ttnn::DataType kBf16 = ttnn::DataType::BFLOAT16, kFp32 = ttnn::DataType::FLOAT32;
    return std::array{
        Entry{.name = "attn.wq_a.weight", .readers = 1, .chunks = 1, .out = kBf16, .pads = false},
        Entry{.name = "attn.wkv.weight", .readers = 2, .chunks = 1, .out = kBf16, .pads = false},
        Entry{.name = "attn.wq_b.weight", .readers = 2, .chunks = 1, .out = kBf16, .pads = false},
        Entry{.name = "attn.wo_b.weight", .readers = 1, .chunks = 1, .out = kBf16, .pads = false},
        Entry{.name = "attn.wo_a.weight", .readers = 0, .chunks = 1, .out = kBf16, .pads = false},
        Entry{.name = "ffn.gate.weight", .readers = 2, .chunks = 1, .out = kFp32, .pads = true},
        Entry{.name = "ffn.shared_experts.w1.weight", .readers = 1, .chunks = 1, .out = kBf16, .pads = false},
        Entry{.name = "ffn.shared_experts.w3.weight", .readers = 1, .chunks = 1, .out = kBf16, .pads = false},
        Entry{.name = "ffn.shared_experts.w2.weight", .readers = 2, .chunks = 1, .out = kBf16, .pads = false},
        Entry{.name = "head.weight", .readers = 2, .chunks = 8, .out = kFp32, .pads = true},
        Entry{.name = "attn.compressor.wkv.weight", .readers = 2, .chunks = 1, .out = kFp32, .pads = false},
        Entry{.name = "attn.compressor.wgate.weight", .readers = 2, .chunks = 1, .out = kFp32, .pads = false},
        Entry{.name = "attn.indexer.weights_proj.weight", .readers = 2, .chunks = 1, .out = kBf16, .pads = true},
        Entry{.name = "engram.wkv.weight", .readers = 2, .chunks = 2, .out = kBf16, .pads = false},
    };
}();

}  // namespace ttiom::models::deepseek
