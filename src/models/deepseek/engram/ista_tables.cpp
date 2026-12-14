// SPDX-License-Identifier: Apache-2.0

#include "models/deepseek/engram/ista_tables.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "ttiom/loader/io.hpp"

namespace ttiom::models::deepseek::engram {

namespace {

[[noreturn]] void fail(const std::filesystem::path& path, const std::string& reason) {
    throw std::runtime_error(path.string() + ": " + reason);
}

}  // namespace

ttiom::engram::HashTables ista_hash_tables(const gguf::Reader& reader) {
    using ttiom::engram::HashTables;
    using ttiom::engram::kColumns;
    using ttiom::engram::kEngramLayers;
    using ttiom::engram::kMultipliers;

    const auto& path = reader.path();
    const auto layer_ids = reader.get_array<std::int32_t>("deepseek41.engram.layer_ids");
    const auto num_embeddings = reader.get_array<std::int32_t>("deepseek41.engram.num_embeddings");
    if (layer_ids.size() != kEngramLayers || num_embeddings.size() != kEngramLayers) {
        fail(
            path,
            "deepseek41.engram.layer_ids and num_embeddings must hold " + std::to_string(kEngramLayers) + " values");
    }
    const io::DirectReader io(path, false);
    // The tensor `name` of `type` and ne, read whole.
    const auto tensor = [&]<class T>(const std::string& name, gguf::Type type, const std::vector<std::uint64_t>& ne) {
        const gguf::TensorInfo* t = reader.find(name);
        if (t == nullptr) {
            fail(path, "no tensor " + name);
        }
        if (t->type != type || t->ne != ne) {
            fail(path, "tensor " + name + " is not " + std::string(gguf::type_name(type)) + " of the expected shape");
        }
        std::vector<T> values(t->size / sizeof(T));
        io.read(t->offset, std::as_writable_bytes(std::span(values)));
        return values;
    };
    const gguf::TensorInfo* map_info = reader.find("engram_token_map.weight");
    const std::uint64_t vocab = map_info != nullptr && map_info->ne.size() == 1 ? map_info->ne[0] : 0;
    const auto token_map = tensor.operator()<std::int32_t>("engram_token_map.weight", gguf::Type::I32, {vocab});
    // (2, N) in numpy order: layer index major.
    const auto primes =
        tensor.operator()<std::int64_t>("engram_primes.weight", gguf::Type::I64, {kColumns, kEngramLayers});
    const auto offsets =
        tensor.operator()<std::int64_t>("engram_offsets.weight", gguf::Type::I64, {kColumns, kEngramLayers});
    const auto multipliers =
        tensor.operator()<std::int64_t>("engram_multipliers.weight", gguf::Type::I64, {kMultipliers, kEngramLayers});

    HashTables h;
    for (int t = 0; t < kEngramLayers; ++t) {
        auto& table = h.tables[t];
        table.layer = layer_ids[t];
        if (num_embeddings[t] < 1) {
            fail(path, "deepseek41.engram.num_embeddings[" + std::to_string(t) + "] is not positive");
        }
        table.rows = static_cast<std::uint64_t>(num_embeddings[t]);
        const auto at = std::ptrdiff_t{t} * kColumns;
        std::copy_n(primes.begin() + at, kColumns, table.primes.begin());
        std::copy_n(offsets.begin() + at, kColumns, table.offsets.begin());
        std::copy_n(multipliers.begin() + (std::ptrdiff_t{t} * kMultipliers), kMultipliers, table.multipliers.begin());
    }
    h.token_map = token_map;
    const auto pad_token = reader.get<std::uint32_t>("deepseek41.engram_pad_token_id");
    if (pad_token >= h.token_map.size()) {
        fail(path, "deepseek41.engram_pad_token_id is outside engram_token_map.weight");
    }
    h.pad_id = h.token_map[pad_token];
    h.validate(path);
    return h;
}

}  // namespace ttiom::models::deepseek::engram
