// SPDX-License-Identifier: Apache-2.0

#include "cache/expert_table.hpp"

#include <limits>
#include <stdexcept>
#include <utility>

#include "ttiom/loader/gguf_set.hpp"

namespace ttiom::cache::detail {

namespace {

const char* const matrix_names[3] = {"gate", "up", "down"};

void differs(int layer, int matrix, const std::string& name, const std::string& first) {
    throw std::runtime_error(
        "Expert Cache: layer " + std::to_string(layer) + " " + matrix_names[matrix] + ": " + name +
        " differs in page count or size from " + first);
}

}  // namespace

ExpertTable make_table(const CodedPack& pack) {
    ExpertTable table{
        .path = pack.reader(0).path(), .layers = pack.layers(), .experts = pack.experts(), .kinds = {}, .sources = {}};
    table.sources.reserve(static_cast<std::size_t>(table.layers) * table.experts);
    for (int l = 0; l < table.layers; ++l) {
        std::array<MatrixKind, 3> layer;
        for (int m = 0; m < 3; ++m) {
            const CodedMatrix& first = pack.expert(l, 0).matrices[m];
            layer[m] = {.pages = static_cast<std::uint32_t>(first.pages)};
            for (int e = 0; e < table.experts; ++e) {
                const CodedMatrix& t = pack.expert(l, e).matrices[m];
                if (t.pages != first.pages || t.bytes.size != layer[m].bytes()) {
                    differs(l, m, t.name, first.name);
                }
            }
        }
        table.kinds.push_back(layer);
        for (int e = 0; e < table.experts; ++e) {
            ExpertSource source;
            source.region = pack.expert(l, e).bytes;
            source.copy_bytes = source.region.size;
            for (int m = 0; m < 3; ++m) {
                const CodedMatrix& t = pack.expert(l, e).matrices[m];
                source.matrices[m] = {t.name, t.bytes, t.checksum, t.bytes.offset - source.region.offset, 0};
            }
            table.sources.push_back(std::move(source));
        }
    }
    return table;
}

ExpertTable make_table(const GgufSet& set) {
    static constexpr std::array<Matrix, 3> kMatrices = {Matrix::gate, Matrix::up, Matrix::down};

    const int layers = set.layers();
    const int experts = set.experts();
    const std::uint64_t hidden = set.hidden_size();
    const std::uint64_t inter = set.intermediate_size();

    ExpertTable table{
        .path = set.shard_paths().empty() ? std::filesystem::path{} : set.shard_paths()[0],
        .layers = layers,
        .experts = experts,
        .raw_mxfp4 = true,
        .kinds = {},
        .sources = {},
    };
    table.kinds.reserve(static_cast<std::size_t>(layers));
    table.sources.reserve(static_cast<std::size_t>(layers) * static_cast<std::size_t>(experts));

    for (int l = 0; l < layers; ++l) {
        std::array<MatrixKind, 3> layer_kinds{};
        for (int m = 0; m < 3; ++m) {
            const Matrix mat = kMatrices[m];
            const gguf::Type type = set.expert_type(l, mat);
            if (type != gguf::Type::MXFP4) {
                throw std::runtime_error(
                    "Expert Cache: layer " + std::to_string(l) + " " + matrix_names[m] + ": expected MXFP4, got type " +
                    std::to_string(static_cast<std::uint32_t>(type)));
            }
            const std::uint64_t rows = (m == 2 ? hidden : inter);
            const std::uint64_t cols = (m == 2 ? inter : hidden);
            if (rows == 0 || rows % 32 != 0 || cols == 0 || cols % 64 != 0) {
                throw std::runtime_error(
                    "Expert Cache: layer " + std::to_string(l) + " " + matrix_names[m] + ": shape [" +
                    std::to_string(rows) + ", " + std::to_string(cols) +
                    "] requires rows % 32 == 0 and cols % 64 == 0");
            }
            const std::uint64_t pages = (rows / 32) * (cols / 64);
            if (rows > std::numeric_limits<std::uint32_t>::max() || cols > std::numeric_limits<std::uint32_t>::max() ||
                pages > std::numeric_limits<std::uint32_t>::max()) {
                throw std::runtime_error(
                    "Expert Cache: layer " + std::to_string(l) + " " + matrix_names[m] +
                    ": matrix dimensions overflow uint32_t");
            }
            layer_kinds[m] = MatrixKind{
                .pages = static_cast<std::uint32_t>(pages),
                .rows = static_cast<std::uint32_t>(rows),
                .cols = static_cast<std::uint32_t>(cols),
            };
            const std::uint64_t expected_bytes = layer_kinds[m].bytes();
            for (int e = 0; e < experts; ++e) {
                const FileRange slice = set.expert_slice(l, mat, e);
                if (slice.size != expected_bytes) {
                    throw std::runtime_error(
                        "Expert Cache: layer " + std::to_string(l) + " " + matrix_names[m] + " expert " +
                        std::to_string(e) + ": slice size " + std::to_string(slice.size) + " != expected " +
                        std::to_string(expected_bytes));
                }
            }
        }
        table.kinds.push_back(layer_kinds);

        for (int e = 0; e < experts; ++e) {
            ExpertSource source;
            std::uint64_t copy_offset = 0;
            for (int m = 0; m < 3; ++m) {
                const FileRange slice = set.expert_slice(l, kMatrices[m], e);
                const std::string name =
                    "blk." + std::to_string(l) + ".ffn_" + matrix_names[m] + "_exps.weight[" + std::to_string(e) + "]";
                source.matrices[m] = MatrixSource{
                    .name = name,
                    .bytes = slice,
                    .checksum = {},
                    .copy_offset = copy_offset,
                    .cols = layer_kinds[m].cols,
                };
                copy_offset += slice.size;
            }
            source.copy_bytes = copy_offset;
            table.sources.push_back(std::move(source));
        }
    }
    return table;
}

}  // namespace ttiom::cache::detail
