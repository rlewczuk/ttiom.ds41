// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/io.hpp"

namespace ttiom {

enum class Matrix : std::uint8_t { gate, up, down };

struct ShardTensor {
    std::uint32_t shard;
    const gguf::TensorInfo* info;
};

// A single-file or split.* multi-shard GGUF v3 model set (docs/formats.md § Sharding and discovery).
// Opens from a single-file path or any shard path of a split.* set, validates all shard headers and
// stacked expert tensors, indexes all tensors across shards, and exposes O_DIRECT shard readers.
// Every const member may run concurrently. Move-only; a moved-from GgufSet may only be destroyed or
// assigned to. Out-of-range shard, layer, matrix, or expert indices throw std::out_of_range.
class GgufSet {
public:
    // Throws LoadError (or gguf::Error) naming the file and reason.
    explicit GgufSet(const std::filesystem::path& path);
    GgufSet(GgufSet&&) noexcept;
    GgufSet& operator=(GgufSet&&) noexcept;
    GgufSet(const GgufSet&) = delete;
    GgufSet& operator=(const GgufSet&) = delete;
    ~GgufSet();

    const gguf::Reader& metadata() const;  // shard 0
    std::uint32_t shard_count() const;
    std::span<const std::filesystem::path> shard_paths() const;
    const gguf::Reader& shard_header(std::uint32_t shard) const;

    std::optional<ShardTensor> find(std::string_view name) const;
    FileRange expert_slice(int layer, Matrix matrix, int expert) const;
    gguf::Type expert_type(int layer, Matrix matrix) const;

    int layers() const { return layers_; }
    int experts() const { return experts_; }
    std::uint64_t hidden_size() const { return hidden_size_; }
    std::uint64_t intermediate_size() const { return intermediate_size_; }

    // Verifies that *this is a compatible host_model overlay for `main`, throwing LoadError on mismatch.
    void validate_overlay(const GgufSet& main) const;

    const io::DirectReader& reader(std::uint32_t shard) const;
    // reader(range.file).read_into(range.offset, range.size, buf).
    std::span<const std::byte> read(const FileRange& range, io::AlignedBuffer& buf) const;

private:
    struct TensorLoc {
        std::uint32_t shard;
        std::size_t index;
    };
    struct ExpertTensor {
        gguf::Type type;
        std::array<std::uint64_t, 3> ne;  // GGUF order {K, N, experts}
        FileRange bytes;                  // the whole stacked tensor
        std::uint64_t slice_size;
    };
    struct Hash {
        using is_transparent = void;
        std::size_t operator()(std::string_view s) const { return std::hash<std::string_view>{}(s); }
    };
    using TensorIndex = std::unordered_map<std::string, TensorLoc, Hash, std::equal_to<>>;

    const ExpertTensor& expert_tensor(int layer, Matrix matrix) const;

    int layers_ = 0;
    int experts_ = 0;
    std::uint64_t hidden_size_ = 0;
    std::uint64_t intermediate_size_ = 0;
    std::vector<std::filesystem::path> paths_;
    std::vector<gguf::Reader> headers_;
    std::vector<io::DirectReader> readers_;
    TensorIndex index_;
    std::vector<ExpertTensor> expert_tensors_;  // index 3 * layer + Matrix
};

}  // namespace ttiom
