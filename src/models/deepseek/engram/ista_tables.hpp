// SPDX-License-Identifier: Apache-2.0

// DeepSeek's Engram hash tables from ISTA shard 1 (deepseek41.engram* keys and engram_* tensors).

#pragma once

#include "ttiom/engram/policy.hpp"
#include "ttiom/loader/gguf.hpp"

namespace ttiom::models::deepseek::engram {

// ISTA shard 1 (IstaGguf::shard_name(0)): its deepseek41.engram* keys and engram_* tensors.
ttiom::engram::HashTables ista_hash_tables(const gguf::Reader&);

}  // namespace ttiom::models::deepseek::engram
