// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/io.hpp"

namespace ttiom {

// docs/formats.md § Engram File: the data offset D, the block size and version 1's row layout (a version-2 file's is
// in its keys: row_bytes(), rows_per_block()).
inline constexpr std::uint64_t engram_data_offset = 65536;
inline constexpr std::size_t engram_row_bytes = 264, engram_rows_per_block = 15, engram_block_bytes = 4096;

// engram.gguf, version 1 or 2: its Engram rows, read one 4 KiB block per row, and the hash
// tables, loaded at open. A layer argument is a model layer id, one of layers();
// a layer not in layers() or a row >= rows(layer) throws std::out_of_range.
// Immutable after open; every const member may run concurrently. Move-only.
class EngramFile {
public:
    // The Engram File's part of docs/formats.md § Quick check step 3; throws
    // LoadError (gguf::Error included) naming the file and the failed check.
    static EngramFile open(const std::filesystem::path& path);

    EngramFile(EngramFile&&) noexcept = default;
    EngramFile& operator=(EngramFile&&) noexcept = default;
    EngramFile(const EngramFile&) = delete;
    EngramFile& operator=(const EngramFile&) = delete;
    ~EngramFile() = default;

    const gguf::Reader& metadata() const { return metadata_; }
    const std::filesystem::path& path() const { return metadata_.path(); }
    // ttiom-engram.version_major (a Model's HashPolicy names the versions it reads).
    std::uint32_t version() const { return version_; }
    // The row layout: version 2's keys; version 1's are "e4m3", 256 values, 264 B, 15 rows a block. LOADER checks
    // their sizes, never interprets the format (a Model's engram::RowFormat does).
    std::string_view row_format() const { return row_format_; }
    std::uint32_t row_values() const { return row_values_; }
    std::size_t row_bytes() const { return row_bytes_; }
    std::size_t rows_per_block() const { return rows_per_block_; }
    // Version 2's ttiom-engram.hash_family (the policy its constants are for); "" in version 1.
    std::string_view hash_family() const { return hash_family_; }
    std::span<const int> layers() const { return layer_ids_; }  // DeepSeek {1, 14}, Qwen {1}
    std::uint64_t rows(int layer) const;
    std::uint64_t row_offset(int layer, std::uint64_t row) const;  // absolute file offset
    // One read of the row's 4 KiB block into a thread_local buffer, then its row_bytes() to dst; a dst of another
    // size throws std::invalid_argument.
    void read_row(int layer, std::uint64_t row, std::span<std::byte> dst) const;

    // Version 1's token map and compressed pad id (token_map()[pad_token_id]); empty and 0 in version 2.
    std::span<const std::int32_t> token_map() const { return token_map_; }
    std::int64_t pad_id() const { return pad_id_; }
    // The layer's hash tensor rows at their stored lengths: version 1 24, 24, 4; version 2 16, 16, 3.
    std::span<const std::int64_t> primes(int layer) const;
    std::span<const std::int64_t> offsets(int layer) const;
    std::span<const std::int64_t> multipliers(int layer) const;

private:
    struct Table {
        std::uint64_t rows;
        std::uint64_t offset;  // absolute: D + the tensor's offset
        std::vector<std::int64_t> primes, offsets, multipliers;
    };

    static void open_v1(EngramFile& file);
    static void open_v2(EngramFile& file);
    // Both versions' row tables: layer_ids and num_embeddings checked (`tables` of them, or any number >= 1 when 0),
    // the tensor count (the tables, then `others`) and each row table's tensor; fills layer_ids_ and tables_.
    // rows_per_block_ must be set. Returns the table count.
    static std::size_t open_tables(EngramFile& file, std::size_t tables, std::size_t others);
    void read_hash(const gguf::TensorInfo& t, std::vector<std::int64_t> Table::* field);

    EngramFile(gguf::Reader metadata, io::DirectReader reader);
    const Table& table(int layer) const;
    const Table& table(int layer, std::uint64_t row) const;  // also checks row < rows

    gguf::Reader metadata_;
    io::DirectReader reader_;
    std::vector<int> layer_ids_;
    std::vector<Table> tables_;
    std::vector<std::int32_t> token_map_;
    std::int64_t pad_id_ = 0;
    std::uint32_t version_ = 0;
    std::string row_format_, hash_family_;
    std::uint32_t row_values_ = 0;
    std::size_t row_bytes_ = 0, rows_per_block_ = 0;
};

}  // namespace ttiom
