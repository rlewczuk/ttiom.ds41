// SPDX-License-Identifier: Apache-2.0

// DeepSeek's Engram hashing (docs/MODELS.md § 6.12; engram.py 160-184, ds4_engram.c 45-85): token ids through the
// token map to compressed ids, then per n-gram size 2-4 and table (t0·m0 ⊕ … ⊕ tn·mn) mod prime + offset, 8 heads
// each.

#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "models/deepseek/engram/row_format.hpp"
#include "ttiom/engram/policy.hpp"
#include "ttiom/loader/engram_file.hpp"
#include "ttiom/loader/gguf.hpp"

namespace ttiom::models::deepseek::engram {

inline constexpr int kHistory = 3;       // lookbacks: n-grams of up to 4 ids
inline constexpr int kEngramLayers = 2;  // Engram layers (tables), in the order of EngramFile::layers()
inline constexpr int kColumns = 24;      // row ids per token and layer: 3 n-gram sizes × 8 heads
inline constexpr int kMultipliers = 4;   // one per n-gram position

// The hash tables of both Engram layers (engram.py's NgramHash buffers), as the Engram File or ISTA shard 1 holds them.
struct HashTables {
    struct Table {
        int layer;           // model layer id
        std::uint64_t rows;  // the table's row count
        std::array<std::int64_t, kColumns> primes, offsets;
        std::array<std::int64_t, kMultipliers> multipliers;
    };
    std::array<Table, kEngramLayers> tables;
    std::vector<std::int32_t> token_map;  // token id → compressed id
    std::int64_t pad_id;                  // compressed

    // Both check every table: primes >= 2, 0 <= offset, offset + prime <= rows < 2^32, compressed ids >= 0, so
    // every row id the policy gives is in its table. Errors throw std::runtime_error naming the file and the item.
    static HashTables from(const EngramFile&);
    // ISTA shard 1 (IstaGguf::shard_name(0)): its deepseek41.engram* keys and engram_* tensors.
    static HashTables from(const gguf::Reader&);
};

class HashPolicy final : public ttiom::engram::HashPolicy {
public:
    explicit HashPolicy(HashTables);
    // The policy of an Engram File: version 1 with 264-B rows, else std::runtime_error naming the file, its version
    // and deepseek; then HashTables::from(file).
    static std::unique_ptr<HashPolicy> open(const EngramFile&);

    int history() const override { return kHistory; }
    int layers() const override { return kEngramLayers; }
    int columns() const override { return kColumns; }
    std::int32_t vocab() const override { return static_cast<std::int32_t>(tables_.token_map.size()); }
    void rows(int layer, std::span<const std::int32_t> previous, std::int32_t id, std::span<std::uint32_t> out)
        const override;
    const ttiom::engram::RowFormat& row_format() const override { return format_; }
    const HashTables& tables() const { return tables_; }

private:
    HashTables tables_;
    RowFormat format_;
};

}  // namespace ttiom::models::deepseek::engram
