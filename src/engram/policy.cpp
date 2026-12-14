// SPDX-License-Identifier: Apache-2.0

#include "engram/gguf_tables.hpp"
#include "ttiom/engram/policy.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ttiom::engram {

namespace {

static_assert(std::endian::native == std::endian::little, "the hash tables are read as stored, little-endian");

[[noreturn]] void fail(const std::filesystem::path& path, const std::string& reason) {
    throw std::runtime_error(path.string() + ": " + reason);
}

std::string ne_str(const std::vector<std::uint64_t>& ne) {
    std::string s = "[";
    for (std::size_t i = 0; i < ne.size(); ++i) {
        s += (i ? ", " : "") + std::to_string(ne[i]);
    }
    return s + "]";
}

void require_u32(const gguf::Reader& meta, std::string_view key, std::uint32_t expected) {
    const auto got = meta.get<std::uint32_t>(key);
    if (got != expected) {
        fail(meta.path(), std::string(key) + " is " + std::to_string(got) + ", expected " + std::to_string(expected));
    }
}

ShardTensor require_tensor(
    const GgufSet& set, std::string_view name, gguf::Type type, const std::vector<std::uint64_t>& expected_ne) {
    const auto found = set.find(name);
    if (!found) {
        fail(set.metadata().path(), "missing tensor '" + std::string(name) + "'");
    }
    const auto& shard_path = set.shard_paths()[found->shard];
    const gguf::TensorInfo& info = *found->info;
    if (info.type != type) {
        fail(
            shard_path,
            "tensor '" + std::string(name) + "' has type " + std::string(gguf::type_name(info.type)) + ", expected " +
                std::string(gguf::type_name(type)));
    }
    if (info.ne != expected_ne) {
        fail(
            shard_path,
            "tensor '" + std::string(name) + "' has ne " + ne_str(info.ne) + ", expected " + ne_str(expected_ne));
    }
    return *found;
}

template <std::size_t N>
void read_hash_tensor(
    const GgufSet& set,
    const ShardTensor& st,
    std::array<HashTables::Table, kEngramLayers>& tables,
    std::array<std::int64_t, N> HashTables::Table::* field) {
    std::array<std::int64_t, kEngramLayers * N> values{};
    set.reader(st.shard).read(st.info->offset, std::as_writable_bytes(std::span(values)));
    for (std::size_t t = 0; t < kEngramLayers; ++t) {
        std::copy_n(values.begin() + static_cast<std::ptrdiff_t>(t * N), N, (tables[t].*field).begin());
    }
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

namespace detail {

std::array<GgufEmbedTable, kEngramLayers> gguf_engram_tables(const GgufSet& set) {
    const gguf::Reader& meta = set.metadata();
    const auto& path = meta.path();

    if (!meta.get<bool>("deepseek41.engram.present")) {
        fail(path, "deepseek41.engram.present is false");
    }

    const auto layer_ids = meta.get_array<std::int32_t>("deepseek41.engram.layer_ids");
    if (layer_ids.size() != kEngramLayers) {
        fail(
            path,
            "deepseek41.engram.layer_ids length is " + std::to_string(layer_ids.size()) + ", expected " +
                std::to_string(kEngramLayers));
    }
    for (std::size_t i = 0; i < layer_ids.size(); ++i) {
        for (std::size_t j = i + 1; j < layer_ids.size(); ++j) {
            if (layer_ids[i] == layer_ids[j]) {
                fail(path, "deepseek41.engram.layer_ids has duplicate layer " + std::to_string(layer_ids[i]));
            }
        }
    }

    const auto num_embeddings = meta.get_array<std::int32_t>("deepseek41.engram.num_embeddings");
    if (num_embeddings.size() != kEngramLayers) {
        fail(
            path,
            "deepseek41.engram.num_embeddings length is " + std::to_string(num_embeddings.size()) + ", expected " +
                std::to_string(kEngramLayers));
    }
    for (std::size_t i = 0; i < num_embeddings.size(); ++i) {
        if (num_embeddings[i] < 1) {
            fail(
                path,
                "deepseek41.engram.num_embeddings[" + std::to_string(i) + "] is " + std::to_string(num_embeddings[i]) +
                    ", expected >= 1");
        }
    }

    std::array<GgufEmbedTable, kEngramLayers> tables{};
    for (std::size_t t = 0; t < kEngramLayers; ++t) {
        const int layer = layer_ids[t];
        const auto rows = static_cast<std::uint64_t>(num_embeddings[t]);
        const std::string name = "blk." + std::to_string(layer) + ".engram_embed.weight";
        const ShardTensor st = require_tensor(set, name, gguf::Type::I8, {kRowBytes, rows});
        tables[t] = GgufEmbedTable{
            .layer = layer,
            .rows = rows,
            .shard = st.shard,
            .path = set.shard_paths()[st.shard],
            .offset = st.info->offset,
        };
    }
    return tables;
}

}  // namespace detail

HashTables HashTables::from(const GgufSet& set) {
    const auto embed_tables = detail::gguf_engram_tables(set);
    const gguf::Reader& meta = set.metadata();
    const auto& path = meta.path();

    require_u32(meta, "deepseek41.engram_head_dim", static_cast<std::uint32_t>(kRowValues));
    require_u32(meta, "deepseek41.engram_n_heads", static_cast<std::uint32_t>(kColumns / kHistory));
    require_u32(meta, "deepseek41.engram_max_ngram_size", static_cast<std::uint32_t>(kHistory + 1));
    const auto pad_token_id = meta.get<std::uint32_t>("deepseek41.engram_pad_token_id");

    const auto token_map_st = set.find("engram_token_map.weight");
    if (!token_map_st) {
        fail(path, "missing tensor 'engram_token_map.weight'");
    }
    const auto& tm_path = set.shard_paths()[token_map_st->shard];
    const gguf::TensorInfo& tm_info = *token_map_st->info;
    if (tm_info.type != gguf::Type::I32) {
        fail(
            tm_path,
            "tensor 'engram_token_map.weight' has type " + std::string(gguf::type_name(tm_info.type)) +
                ", expected I32");
    }
    if (tm_info.ne.size() != 1 || tm_info.ne[0] == 0) {
        fail(tm_path, "tensor 'engram_token_map.weight' has ne " + ne_str(tm_info.ne) + ", expected [vocab > 0]");
    }
    const std::uint64_t vocab = tm_info.ne[0];
    if (pad_token_id >= vocab) {
        fail(
            path,
            "deepseek41.engram_pad_token_id is " + std::to_string(pad_token_id) + ", not below token_map vocab " +
                std::to_string(vocab));
    }

    const ShardTensor primes_st =
        require_tensor(set, "engram_primes.weight", gguf::Type::I64, {kColumns, kEngramLayers});
    const ShardTensor offsets_st =
        require_tensor(set, "engram_offsets.weight", gguf::Type::I64, {kColumns, kEngramLayers});
    const ShardTensor multipliers_st =
        require_tensor(set, "engram_multipliers.weight", gguf::Type::I64, {kMultipliers, kEngramLayers});

    HashTables h;
    for (std::size_t t = 0; t < kEngramLayers; ++t) {
        h.tables[t].layer = embed_tables[t].layer;
        h.tables[t].rows = embed_tables[t].rows;
    }
    h.token_map.resize(static_cast<std::size_t>(vocab));
    set.reader(token_map_st->shard).read(tm_info.offset, std::as_writable_bytes(std::span(h.token_map)));
    h.pad_id = h.token_map[pad_token_id];
    read_hash_tensor(set, primes_st, h.tables, &HashTables::Table::primes);
    read_hash_tensor(set, offsets_st, h.tables, &HashTables::Table::offsets);
    read_hash_tensor(set, multipliers_st, h.tables, &HashTables::Table::multipliers);
    h.validate(path);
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

std::unique_ptr<HashPolicy> HashPolicy::open(const GgufSet& set) {
    return std::make_unique<HashPolicy>(HashTables::from(set));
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
