// SPDX-License-Identifier: Apache-2.0

#include "ttiom/loader/engram_file.hpp"

#include <algorithm>
#include <bit>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "ttiom/loader/error.hpp"

namespace ttiom {

static_assert(std::endian::native == std::endian::little, "the hash tables are read as stored, little-endian");

namespace {

constexpr std::string_view arch = "ttiom-engram";
constexpr std::uint32_t alignment = 4096;
constexpr std::size_t v1_tables = 2, v1_columns = 24, v1_multipliers = 4, v1_tensors = 6;

std::string key(std::string_view name) { return std::string(arch) + "." + std::string(name); }

std::string str(std::uint64_t n) { return std::to_string(n); }

std::string ne_str(const std::vector<std::uint64_t>& ne) {
    std::string s = "[";
    for (std::size_t i = 0; i < ne.size(); ++i) {
        s += (i ? ", " : "") + str(ne[i]);
    }
    return s + "]";
}

// Checks of docs/formats.md § Quick check step 3 that read only metadata, in the
// order of plan decision 5; each failure names the key or tensor it is about.
class Checker {
public:
    explicit Checker(const gguf::Reader& reader) : r_(reader) {}

    [[noreturn]] void fail(const std::string& reason) const { throw LoadError(r_.path(), reason); }

    void equal(const std::string& name, std::uint64_t got, std::uint64_t expected) const {
        if (got != expected) {
            fail(name + " is " + str(got) + ", not " + str(expected));
        }
    }

    // The u32 key of name equals expected.
    void key_equal(std::string_view name, std::uint32_t expected) const {
        equal(key(name), r_.get<std::uint32_t>(key(name)), expected);
    }

    // Tensor i has name, type and ne.
    void tensor(std::size_t i, const std::string& name, gguf::Type type, const std::vector<std::uint64_t>& ne) const {
        const gguf::TensorInfo& t = r_.tensors()[i];
        if (t.name != name) {
            fail("tensor " + str(i) + " is '" + t.name + "', not '" + name + "'");
        }
        if (t.type != type) {
            fail(
                "tensor '" + name + "' has type " + std::string(gguf::type_name(t.type)) + ", not " +
                std::string(gguf::type_name(type)));
        }
        if (t.ne != ne) {
            fail("tensor '" + name + "' has ne " + ne_str(t.ne) + ", not " + ne_str(ne));
        }
    }

    // The per-tensor source and checksum arrays hold n entries, each source file index in source.files.
    void sources(std::size_t n) const {
        equal(key("tensor.source") + " length", r_.get_array<std::string>(key("tensor.source")).size(), n);
        const auto source_files = r_.get_array<std::string>(key("source.files")).size();
        const auto source_file = r_.get_array<std::uint16_t>(key("tensor.source_file"));
        equal(key("tensor.source_file") + " length", source_file.size(), n);
        for (std::size_t i = 0; i < n; ++i) {
            if (source_file[i] >= source_files) {
                fail(
                    key("tensor.source_file") + "[" + str(i) + "] is " + str(source_file[i]) + ", but " +
                    key("source.files") + " has " + str(source_files));
            }
        }
        equal(key("tensor.checksum") + " length", r_.get_array<std::uint64_t>(key("tensor.checksum")).size(), 2 * n);
    }

private:
    const gguf::Reader& r_;
};

}  // namespace

EngramFile::EngramFile(gguf::Reader metadata, io::DirectReader reader) :
    metadata_(std::move(metadata)), reader_(std::move(reader)) {}

EngramFile EngramFile::open(const std::filesystem::path& path) {
    gguf::Reader metadata(path);
    const Checker check(metadata);

    const auto architecture = metadata.get<std::string>("general.architecture");
    if (architecture != arch) {
        check.fail("general.architecture is '" + architecture + "', not '" + std::string(arch) + "'");
    }
    check.key_equal("version_major", 1);
    check.equal("general.alignment", metadata.alignment(), alignment);
    check.equal(
        "the data section (at the end of " + key("header_pad") + ")", metadata.data_offset(), engram_data_offset);

    check.key_equal("row_bytes", engram_row_bytes);
    check.key_equal("rows_per_block", engram_rows_per_block);
    check.key_equal("block_bytes", engram_block_bytes);

    const auto layer_ids = metadata.get_array<std::int32_t>(key("layer_ids"));
    const auto num_embeddings = metadata.get_array<std::int32_t>(key("num_embeddings"));
    check.equal(key("layer_ids") + " length", layer_ids.size(), v1_tables);
    check.equal(key("num_embeddings") + " length", num_embeddings.size(), v1_tables);
    for (std::size_t i = 0; i < v1_tables; ++i) {
        if (num_embeddings[i] < 1) {
            check.fail(
                key("num_embeddings") + "[" + str(i) + "] is " + std::to_string(num_embeddings[i]) + ", not >= 1");
        }
    }
    check.equal("the tensor count", metadata.tensors().size(), v1_tensors);

    const auto tensors = metadata.tensors();
    for (std::size_t i = 0; i < v1_tables; ++i) {
        const std::uint64_t rows = static_cast<std::uint64_t>(num_embeddings[i]);
        const std::uint64_t blocks = (rows + engram_rows_per_block - 1) / engram_rows_per_block;
        check.tensor(
            i, "layers." + std::to_string(layer_ids[i]) + ".engram.rows", gguf::Type::I8, {engram_block_bytes, blocks});
    }

    const std::uint64_t vocab = tensors[2].ne.empty() ? 0 : tensors[2].ne[0];
    check.tensor(2, "engram_token_map.weight", gguf::Type::I32, {vocab});
    check.tensor(3, "engram_primes.weight", gguf::Type::I64, {v1_columns, v1_tables});
    check.tensor(4, "engram_offsets.weight", gguf::Type::I64, {v1_columns, v1_tables});
    check.tensor(5, "engram_multipliers.weight", gguf::Type::I64, {v1_multipliers, v1_tables});

    check.sources(v1_tensors);
    const auto pad_token_id = metadata.get<std::uint32_t>(key("pad_token_id"));
    if (pad_token_id >= vocab) {
        check.fail(key("pad_token_id") + " is " + str(pad_token_id) + ", not below the token map's " + str(vocab));
    }

    io::DirectReader reader(path);
    EngramFile file(std::move(metadata), std::move(reader));
    file.version_ = 1;
    const auto file_tensors = file.metadata_.tensors();
    for (std::size_t i = 0; i < v1_tables; ++i) {
        file.layer_ids_.push_back(layer_ids[i]);
        file.tables_.push_back({static_cast<std::uint64_t>(num_embeddings[i]), file_tensors[i].offset, {}, {}, {}});
    }

    file.token_map_.resize(vocab);
    file.reader_.read(file_tensors[2].offset, std::as_writable_bytes(std::span(file.token_map_)));
    file.pad_id_ = file.token_map_[pad_token_id];
    file.read_hash(file_tensors[3], &Table::primes);
    file.read_hash(file_tensors[4], &Table::offsets);
    file.read_hash(file_tensors[5], &Table::multipliers);
    return file;
}

void EngramFile::read_hash(const gguf::TensorInfo& t, std::vector<std::int64_t> Table::* field) {
    // An (n tables, N) hash tensor in numpy order: row i to field of table i.
    std::vector<std::int64_t> values(t.size / sizeof(std::int64_t));
    reader_.read(t.offset, std::as_writable_bytes(std::span(values)));
    const std::size_t per_table = values.size() / tables_.size();
    for (std::size_t i = 0; i < tables_.size(); ++i) {
        const auto first = values.begin() + static_cast<std::ptrdiff_t>(i * per_table);
        (tables_[i].*field).assign(first, first + static_cast<std::ptrdiff_t>(per_table));
    }
}

const EngramFile::Table& EngramFile::table(int layer) const {
    for (std::size_t i = 0; i < tables_.size(); ++i) {
        if (layer_ids_[i] == layer) {
            return tables_[i];
        }
    }
    throw std::out_of_range("EngramFile: layer " + std::to_string(layer) + " has no Engram table");
}

const EngramFile::Table& EngramFile::table(int layer, std::uint64_t row) const {
    const Table& t = table(layer);
    if (row >= t.rows) {
        throw std::out_of_range(
            "EngramFile: row " + str(row) + " of layer " + std::to_string(layer) + ", which has " + str(t.rows));
    }
    return t;
}

std::uint64_t EngramFile::rows(int layer) const { return table(layer).rows; }

std::uint64_t EngramFile::row_offset(int layer, std::uint64_t row) const {
    return table(layer, row).offset + row / engram_rows_per_block * engram_block_bytes +
           row % engram_rows_per_block * engram_row_bytes;
}

void EngramFile::read_row(int layer, std::uint64_t row, std::span<std::byte> dst) const {
    if (dst.size() != engram_row_bytes) {
        throw std::invalid_argument(
            "EngramFile::read_row: " + str(dst.size()) + " B for a row of " + str(engram_row_bytes) + " B");
    }
    const Table& t = table(layer, row);
    // Scratch only, so one buffer per thread serves every EngramFile.
    thread_local io::AlignedBuffer buf;
    const auto block =
        reader_.read_into(t.offset + row / engram_rows_per_block * engram_block_bytes, engram_block_bytes, buf);
    std::copy_n(
        block.begin() + static_cast<std::ptrdiff_t>(row % engram_rows_per_block * engram_row_bytes),
        engram_row_bytes,
        dst.begin());
}

std::span<const std::int64_t> EngramFile::primes(int layer) const { return table(layer).primes; }

std::span<const std::int64_t> EngramFile::offsets(int layer) const { return table(layer).offsets; }

std::span<const std::int64_t> EngramFile::multipliers(int layer) const { return table(layer).multipliers; }

}  // namespace ttiom
