// SPDX-License-Identifier: Apache-2.0

// DeepSeek's Engram hashing and stored row (engram.py 160-184, ds4_engram.c 45-85): token ids
// through the token map to compressed ids, then per n-gram size 2-4 and table (t0·m0 ⊕ … ⊕ tn·mn) mod prime + offset,
// 8 heads each; stored rows are 256 E4M3fn values and 8 E8M0 scales (264 B).

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

#include <tt-metalium/bfloat16.hpp>

#include "ttiom/loader/engram_file.hpp"
#include "ttiom/loader/gguf_set.hpp"

namespace ttiom::engram {

inline constexpr int kHistory = 3;             // lookbacks: n-grams of up to 4 ids
inline constexpr int kEngramLayers = 2;        // Engram layers (tables), in EngramFile::layers()' order
inline constexpr int kColumns = 24;            // row ids per token and layer: 3 n-gram sizes × 8 heads
inline constexpr int kMultipliers = 4;         // one per n-gram position
inline constexpr int kRowValues = 256;         // bf16 values per stored row
inline constexpr std::size_t kRowBytes = 264;  // stored bytes per row: kRowValues + kRowValues / 32
// bf16 values per token and layer (6144).
inline constexpr int kTokenValues = kColumns * kRowValues;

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

    // Checks every table: primes >= 2, 0 <= offset, offset + prime <= rows < 2^32, compressed ids >= 0, so every row
    // id the policy gives is in its table. Errors throw std::runtime_error naming `path` and the item.
    void validate(const std::filesystem::path& path) const;

    static HashTables from(const EngramFile&);
    static HashTables from(const GgufSet&);
};

// DeepSeek's n-gram hashing; const, thread-safe, allocates nothing after construction.
class HashPolicy {
public:
    explicit HashPolicy(HashTables);
    // The policy of an Engram File: version 1 with 264-B rows, else std::runtime_error naming the file and its
    // version; then HashTables::from(file).
    static std::unique_ptr<HashPolicy> open(const EngramFile&);
    static std::unique_ptr<HashPolicy> open(const GgufSet&);

    int history() const { return kHistory; }
    int layers() const { return kEngramLayers; }
    int columns() const { return kColumns; }
    std::int32_t vocab() const { return static_cast<std::int32_t>(tables_.token_map.size()); }
    // The row ids of `id` at Engram layer `layer` (0 .. layers() − 1) after `previous`: the Session's last ids,
    // oldest first, at most history() of them (fewer near the sequence start; the policy pads).
    void rows(int layer, std::span<const std::int32_t> previous, std::int32_t id, std::span<std::uint32_t> out) const;
    const HashTables& tables() const { return tables_; }

private:
    HashTables tables_;
};

// E4M3fn values then one E8M0 scale per 32 → bf16 (value × scale in fp32, RNE; NaN codes and scale give NaN);
// out.size() a multiple of 32, row.size() = out.size() · 33 / 32, else std::invalid_argument.
void dequantize_e4m3(std::span<const std::byte> row, std::span<bfloat16> out);

}  // namespace ttiom::engram
