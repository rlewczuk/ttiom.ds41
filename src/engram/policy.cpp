// SPDX-License-Identifier: Apache-2.0

#include "ttiom/engram/policy.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace ttiom::engram {

namespace {

[[noreturn]] void fail(const std::filesystem::path& path, const std::string& reason) {
    throw std::runtime_error(path.string() + ": " + reason);
}

}  // namespace

void HashTables::validate(const std::filesystem::path& path) const {
    for (const auto& t : tables) {
        const std::string table = "the hash table of layer " + std::to_string(t.layer);
        if (t.rows > (std::uint64_t{1} << 32)) {
            fail(path, table + " has " + std::to_string(t.rows) + " rows, over 2^32");
        }
        for (int c = 0; c < kColumns; ++c) {
            const std::int64_t prime = t.primes[c], offset = t.offsets[c];
            if (prime < 2 || offset < 0 || static_cast<std::uint64_t>(prime) > t.rows ||
                static_cast<std::uint64_t>(offset) > t.rows - static_cast<std::uint64_t>(prime)) {
                fail(
                    path,
                    table + ": column " + std::to_string(c) + " (prime " + std::to_string(prime) + ", offset " +
                        std::to_string(offset) + ") does not fit its " + std::to_string(t.rows) + " rows");
            }
        }
    }
    const auto negative = std::find_if(token_map.begin(), token_map.end(), [](std::int32_t id) { return id < 0; });
    if (negative != token_map.end()) {
        fail(path, "engram_token_map[" + std::to_string(negative - token_map.begin()) + "] is negative");
    }
    if (pad_id < 0) {
        fail(path, "the pad id is negative");
    }
}

HashTables HashTables::from(const EngramFile& file) {
    HashTables h;
    for (int t = 0; t < kEngramLayers; ++t) {
        auto& table = h.tables[t];
        table.layer = file.layers()[t];
        table.rows = file.rows(table.layer);
        std::ranges::copy(file.primes(table.layer), table.primes.begin());
        std::ranges::copy(file.offsets(table.layer), table.offsets.begin());
        std::ranges::copy(file.multipliers(table.layer), table.multipliers.begin());
    }
    h.token_map.assign(file.token_map().begin(), file.token_map().end());
    h.pad_id = file.pad_id();
    h.validate(file.path());
    return h;
}

HashPolicy::HashPolicy(HashTables tables) : tables_(std::move(tables)) {}

std::unique_ptr<HashPolicy> HashPolicy::open(const EngramFile& file) {
    const auto version = file.version();
    if (version != 1) {
        fail(file.path(), "Engram File version " + std::to_string(version) + "; deepseek reads version 1");
    }
    const auto row_bytes = file.metadata().get<std::uint32_t>("ttiom-engram.row_bytes");
    if (row_bytes != kRowBytes) {
        fail(
            file.path(),
            "Engram File version " + std::to_string(version) + " has rows of " + std::to_string(row_bytes) +
                " B; deepseek reads rows of " + std::to_string(kRowBytes) + " B");
    }
    return std::make_unique<HashPolicy>(HashTables::from(file));
}

void HashPolicy::rows(
    int layer, std::span<const std::int32_t> previous, std::int32_t id, std::span<std::uint32_t> out) const {
    constexpr int kNgram = kHistory + 1;  // the token and its lookbacks
    constexpr int kHeads = kColumns / kHistory;
    const auto& map = tables_.token_map;
    const auto pad = static_cast<std::uint64_t>(tables_.pad_id);
    // grams[j]: the compressed id j tokens back; past the sequence start it and every longer one take the pad id
    // (engram.py 175-178).
    std::uint64_t grams[kNgram];
    const auto known = static_cast<int>(previous.size());
    grams[0] = static_cast<std::uint64_t>(map[static_cast<std::size_t>(id)]);
    for (int j = 1; j < kNgram; ++j) {
        grams[j] = j <= known ? static_cast<std::uint64_t>(map[static_cast<std::size_t>(previous[known - j])]) : pad;
    }
    const auto& t = tables_.tables[static_cast<std::size_t>(layer)];
    std::uint32_t* o = out.data();
    // Unsigned wraparound equals engram.py's int64 products: its multipliers keep them below 2^63.
    std::uint64_t h = grams[0] * static_cast<std::uint64_t>(t.multipliers[0]);
    for (int j = 1; j < kNgram; ++j) {
        h ^= grams[j] * static_cast<std::uint64_t>(t.multipliers[j]);
        for (int head = 0; head < kHeads; ++head) {
            const int c = (j - 1) * kHeads + head;
            *o++ = static_cast<std::uint32_t>(
                h % static_cast<std::uint64_t>(t.primes[c]) + static_cast<std::uint64_t>(t.offsets[c]));
        }
    }
}

}  // namespace ttiom::engram
