// SPDX-License-Identifier: Apache-2.0

#include "models/qwen4/engram/hash_policy.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace ttiom::models::qwen4::engram {

namespace {

constexpr std::string_view kHashFamily = "qwen4";
constexpr std::string_view kRowFormat = "q8_0";
constexpr int kLayer = 1;              // the Engram File's table: model layer id
constexpr int kPleLayer = kLayer + 1;  // config.hf's ple_layer_ids are 1-based
constexpr int kNgram = 3, kHeads = 8;  // config.hf's ngram_size and heads_per_ngram
constexpr int kConvKernel = 4;
constexpr std::uint64_t kIdRange = std::uint64_t{1} << 32;  // row ids are uint32

std::string list(const std::vector<int>& v) {
    std::string s = "[";
    for (std::size_t i = 0; i < v.size(); ++i) {
        s += (i > 0 ? ", " : "") + std::to_string(v[i]);
    }
    return s + "]";
}

std::string in_quotes(std::string_view s) { return "\"" + std::string(s) + "\""; }

// "<file>: <item> is <found>; qwen4 expects <expected>"
void check_file(
    bool ok, const HashConstants& c, const std::string& item, const std::string& found, const std::string& expected) {
    if (!ok) {
        throw std::runtime_error(c.file.string() + ": " + item + " is " + found + "; qwen4 expects " + expected);
    }
}

// "qwen4: config.hf <key> is <found>; the Engram expects <expected>"
template <class T>
void check_config(const char* key, const T& found, const T& expected) {
    if (found != expected) {
        std::string f, e;
        if constexpr (std::is_same_v<T, std::vector<int>>) {
            f = list(found), e = list(expected);
        } else {
            f = std::to_string(found), e = std::to_string(expected);
        }
        throw std::runtime_error("qwen4: config.hf " + std::string(key) + " is " + f + "; the Engram expects " + e);
    }
}

void check_count(const HashConstants& c, const char* name, const std::vector<std::int64_t>& v, int expected) {
    check_file(
        v.size() == static_cast<std::size_t>(expected),
        c,
        std::string("the count of ") + name,
        std::to_string(v.size()),
        std::to_string(expected));
}

}  // namespace

HashConstants HashConstants::from(const EngramFile& file) {
    HashConstants c{
        .file = file.path(),
        .version = file.version(),
        .hash_family = std::string(file.hash_family()),
        .row_format = std::string(file.row_format()),
        .layer_ids = {file.layers().begin(), file.layers().end()}};
    if (!c.layer_ids.empty()) {
        const int layer = c.layer_ids.front();
        c.multipliers.assign(file.multipliers(layer).begin(), file.multipliers(layer).end());
        c.primes.assign(file.primes(layer).begin(), file.primes(layer).end());
        c.offsets.assign(file.offsets(layer).begin(), file.offsets(layer).end());
    }
    return c;
}

HashPolicy::HashPolicy(const HashConstants& c, const Qwen4Args& args) {
    check_file(c.version == 2, c, "the Engram File version", std::to_string(c.version), "2");
    check_file(c.hash_family == kHashFamily, c, "hash_family", in_quotes(c.hash_family), in_quotes(kHashFamily));
    check_file(c.row_format == kRowFormat, c, "row_format", in_quotes(c.row_format), in_quotes(kRowFormat));
    check_file(c.layer_ids.size() == 1, c, "the table count", std::to_string(c.layer_ids.size()), "1");
    check_file(c.layer_ids == std::vector<int>{kLayer}, c, "layer_ids", list(c.layer_ids), list({kLayer}));
    check_count(c, "multipliers", c.multipliers, kMultipliers);
    check_count(c, "primes", c.primes, kColumns);
    check_count(c, "offsets", c.offsets, kColumns);
    for (int i = 0; i < kMultipliers; ++i) {
        const std::int64_t m = c.multipliers[i];
        check_file(
            m > 0 && m <= kMaxMultiplier && m % 2 == 1,
            c,
            "multiplier " + std::to_string(i),
            std::to_string(m),
            "an odd value in [1, " + std::to_string(kMaxMultiplier) + "]");
        multipliers_[i] = static_cast<std::uint64_t>(m);
    }
    for (int h = 0; h < kColumns; ++h) {
        const std::int64_t prime = c.primes[h], offset = c.offsets[h];
        check_file(
            prime >= 1 && static_cast<std::uint64_t>(prime) < kIdRange,
            c,
            "head " + std::to_string(h) + "'s prime",
            std::to_string(prime),
            "a value in [1, 2^32)");
        check_file(
            offset >= 0 && static_cast<std::uint64_t>(offset) <= kIdRange - static_cast<std::uint64_t>(prime),
            c,
            "head " + std::to_string(h) + "'s offset",
            std::to_string(offset),
            "a value in [0, 2^32 - " + std::to_string(prime) + "]");
        primes_[h] = static_cast<std::uint64_t>(prime);
        offsets_[h] = static_cast<std::uint64_t>(offset);
    }
    check_config("eos_token_id", args.eos_token_id, int{kEos});
    check_config("vocab_size", args.vocab_size, int{kVocab});
    check_config("ngram_size", args.ngram_size, kNgram);
    check_config("heads_per_ngram", args.heads_per_ngram, kHeads);
    check_config("ple_layer_ids", args.ple_layer_ids, std::vector<int>{kPleLayer});
    check_config("ple_embed_dim", args.ple_embed_dim, kColumns * kRowValues);
    check_config("ple_conv_kernel_size", args.ple_conv_kernel_size, kConvKernel);
}

void HashPolicy::rows(
    int, std::span<const std::int32_t> previous, std::int32_t id, std::span<std::uint32_t> out) const {
    // HF's _shift_right_ignore_eos: the EOS stands for the context before the start and replaces every id older
    // than an EOS predecessor; t0 never cuts.
    constexpr auto eos = static_cast<std::uint64_t>(kEos);
    const std::size_t n = previous.size();
    const auto t0 = static_cast<std::uint64_t>(id);
    const std::uint64_t t1 = n >= 1 ? static_cast<std::uint64_t>(previous[n - 1]) : eos;
    const std::uint64_t t2 = t1 == eos || n < 2 ? eos : static_cast<std::uint64_t>(previous[n - 2]);
    // No product wraps (every multiplier <= kMaxMultiplier, ids < kVocab): equal to HF's int64.
    const std::uint64_t bigram = (t0 * multipliers_[0]) ^ (t1 * multipliers_[1]);
    const std::uint64_t trigram = bigram ^ (t2 * multipliers_[2]);
    for (int h = 0; h < kColumns; ++h) {
        out[h] = static_cast<std::uint32_t>((h < kHeads ? bigram : trigram) % primes_[h] + offsets_[h]);
    }
}

}  // namespace ttiom::models::qwen4::engram
