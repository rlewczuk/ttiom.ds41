// SPDX-License-Identifier: Apache-2.0

// Qwen's Engram hashing (docs/MODELS.md § 6.12 item 2; HF's Qwen4MoeTextNGramEmbedding): raw token ids, heads 0–7
// the bigram (t0·m0 ⊕ t1·m1), 8–15 the trigram (⊕ t2·m2), each mod prime + offset; an EOS among a token's
// predecessors replaces it and every older one by the EOS, the token's own EOS never cuts.

#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "models/qwen4/dense/args.hpp"
#include "models/qwen4/engram/row_format.hpp"
#include "ttiom/engram/policy.hpp"
#include "ttiom/loader/engram_file.hpp"

namespace ttiom::models::qwen4::engram {

inline constexpr int kHistory = 2;      // lookbacks: n-grams of up to 3 ids
inline constexpr int kColumns = 16;     // row ids per token: 2 n-gram sizes × 8 heads
inline constexpr int kMultipliers = 3;  // one per n-gram position
inline constexpr std::int32_t kVocab = 248'320;
inline constexpr std::int32_t kEos = 248'044;  // config.hf's eos_token_id: the context before the start, the cut
// The largest multiplier: no product with an id < kVocab exceeds 2^63 − 1 (HF builds its multipliers so).
inline constexpr std::int64_t kMaxMultiplier = INT64_MAX / kVocab;

// The Engram File's identity and its (only) table's hash constants as stored, unchecked: HashPolicy checks them.
struct HashConstants {
    std::filesystem::path file;  // named in every file-side refusal
    std::uint32_t version = 0;
    std::string hash_family, row_format;
    std::vector<int> layer_ids;                              // every table's (EngramFile::layers())
    std::vector<std::int64_t> multipliers, primes, offsets;  // layer_ids[0]'s, at their stored lengths

    // Copies only (version 1 files too); never throws on content.
    static HashConstants from(const EngramFile& file);
};

class HashPolicy final : public ttiom::engram::HashPolicy {
public:
    // Every check, the file's first (version 2, hash_family qwen4, row_format q8_0, one table, layer_ids [1], 3
    // multipliers, 16 primes and offsets, each multiplier odd in (0, kMaxMultiplier], each prime in [1, 2^32) and
    // offset in [0, 2^32 − prime]), then config.hf's (eos_token_id, vocab_size, ngram_size, heads_per_ngram,
    // ple_layer_ids, ple_embed_dim, ple_conv_kernel_size). The first failing one throws std::runtime_error naming the
    // file or config.hf key, the value found, the value expected and qwen4.
    HashPolicy(const HashConstants& constants, const Qwen4Args& args);

    int history() const override { return kHistory; }
    int layers() const override { return 1; }
    int columns() const override { return kColumns; }
    std::int32_t vocab() const override { return kVocab; }
    void rows(int layer, std::span<const std::int32_t> previous, std::int32_t id, std::span<std::uint32_t> out)
        const override;
    const ttiom::engram::RowFormat& row_format() const override { return format_; }

private:
    std::array<std::uint64_t, kMultipliers> multipliers_{};
    std::array<std::uint64_t, kColumns> primes_{}, offsets_{};
    RowFormat format_;
};

}  // namespace ttiom::models::qwen4::engram
