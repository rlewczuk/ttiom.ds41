// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <filesystem>

#include "ttiom/engram/policy.hpp"
#include "ttiom/loader/gguf_set.hpp"

namespace ttiom::engram::detail {

struct GgufEmbedTable {
    int layer = 0;
    std::uint64_t rows = 0;
    std::uint32_t shard = 0;
    std::filesystem::path path;
    std::uint64_t offset = 0;
};

// Validates deepseek41.engram.present, deepseek41.engram.layer_ids, deepseek41.engram.num_embeddings, and each
// blk.<L>.engram_embed.weight tensor (I8, [kRowBytes, rows]) in `set`.
std::array<GgufEmbedTable, kEngramLayers> gguf_engram_tables(const GgufSet& set);

}  // namespace ttiom::engram::detail
