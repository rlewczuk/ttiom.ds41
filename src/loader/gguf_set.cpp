// SPDX-License-Identifier: Apache-2.0

#include "ttiom/loader/gguf_set.hpp"

#include <array>
#include <charconv>
#include <cstdint>
#include <format>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ttiom/loader/error.hpp"

namespace ttiom {

namespace {

constexpr std::string_view architecture = "deepseek41";
constexpr std::array<std::string_view, 3> matrix_names{"gate", "up", "down"};  // Matrix order

std::string str(std::uint64_t value) { return std::to_string(value); }

std::string ne_string(const std::vector<std::uint64_t>& ne) {
    std::string s = "[";
    for (std::size_t i = 0; i < ne.size(); ++i) {
        s += (i ? ", " : "") + str(ne[i]);
    }
    return s + "]";
}

std::string ne_string(const std::array<std::uint64_t, 3>& ne) {
    return "[" + str(ne[0]) + ", " + str(ne[1]) + ", " + str(ne[2]) + "]";
}

std::uint32_t dimension(const gguf::Reader& shard0, std::string_view key) {
    const auto value = shard0.get<std::uint32_t>(key);
    if (value == 0) {
        throw LoadError(shard0.path(), std::string(key) + " is 0");
    }
    return value;
}

std::string expert_name(std::uint32_t layer, std::size_t matrix) {
    return "blk." + str(layer) + ".ffn_" + std::string(matrix_names[matrix]) + "_exps.weight";
}

std::size_t matrix_index(Matrix matrix) {
    const auto m = static_cast<std::size_t>(matrix);
    if (m >= matrix_names.size()) {
        throw std::out_of_range("GgufSet: matrix " + str(m) + " out of range");
    }
    return m;
}

bool parse_5_digits(std::string_view s, std::uint32_t& out) {
    if (s.size() != 5) {
        return false;
    }
    for (char c : s) {
        if (c < '0' || c > '9') {
            return false;
        }
    }
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), out);
    return ec == std::errc{} && end == s.data() + s.size();
}

struct ParsedShardName {
    std::string prefix;
    std::uint32_t index;  // 0-based
    std::uint32_t count;
};

// Parses "<prefix>-<NNNNN>-of-<MMMMM>.gguf" (1-based 5-digit indices).
ParsedShardName parse_shard_filename(const std::filesystem::path& path, std::uint16_t expected_count) {
    const std::string fname = path.filename().string();
    constexpr std::string_view ext = ".gguf";
    constexpr std::string_view of_sep = "-of-";
    // Minimum suffix: "-" + 5 digits + "-of-" + 5 digits + ".gguf" = 20 chars, plus >= 1 char prefix.
    if (fname.size() <= 20 || !fname.ends_with(ext)) {
        throw LoadError(path, "multi-shard filename must match <prefix>-<NNNNN>-of-<MMMMM>.gguf");
    }
    const std::string_view stem(fname.data(), fname.size() - ext.size());
    const std::size_t tail_len = 1 + 5 + of_sep.size() + 5;  // "-NNNNN-of-MMMMM"
    const std::string_view tail = stem.substr(stem.size() - tail_len);
    std::uint32_t one_based = 0;
    std::uint32_t total = 0;
    if (tail[0] != '-' || tail.substr(6, of_sep.size()) != of_sep || !parse_5_digits(tail.substr(1, 5), one_based) ||
        !parse_5_digits(tail.substr(10, 5), total)) {
        throw LoadError(path, "multi-shard filename must match <prefix>-<NNNNN>-of-<MMMMM>.gguf");
    }
    if (total != expected_count) {
        throw LoadError(
            path, "filename shard count " + str(total) + " does not match split.count " + str(expected_count));
    }
    if (one_based < 1 || one_based > total) {
        throw LoadError(path, "filename shard index " + str(one_based) + " out of range 1.." + str(total));
    }
    return {std::string(stem.substr(0, stem.size() - tail_len)), one_based - 1, total};
}

}  // namespace

GgufSet::GgufSet(const std::filesystem::path& path) {
    gguf::Reader initial(path);
    std::uint16_t count = 1;
    if (initial.has("split.count")) {
        count = initial.get<std::uint16_t>("split.count");
    }

    if (count <= 1) {
        paths_.push_back(path);
        headers_.push_back(std::move(initial));
    } else {
        const ParsedShardName parsed = parse_shard_filename(path, count);
        const std::filesystem::path dir = path.parent_path();
        paths_.reserve(count);
        headers_.reserve(count);
        for (std::uint32_t s = 0; s < count; ++s) {
            const std::string name = std::format("{}-{:05d}-of-{:05d}.gguf", parsed.prefix, s + 1, count);
            paths_.push_back(dir / name);
        }
        for (std::uint32_t s = 0; s < count; ++s) {
            if (s == parsed.index) {
                headers_.push_back(std::move(initial));
            } else {
                headers_.emplace_back(paths_[s]);
            }
        }
    }

    const std::uint32_t n_shards = static_cast<std::uint32_t>(headers_.size());
    const gguf::Reader& shard0 = headers_[0];

    // Check 1 & 2: split.* keys and total tensor count for multi-shard sets.
    std::uint64_t total_tensors = 0;
    std::int32_t declared_total = 0;
    if (n_shards > 1) {
        declared_total = shard0.get<std::int32_t>("split.tensors.count");
    }
    for (std::uint32_t s = 0; s < n_shards; ++s) {
        const gguf::Reader& shard = headers_[s];
        if (n_shards > 1) {
            if (const auto sc = shard.get<std::uint16_t>("split.count"); sc != n_shards) {
                throw LoadError(shard.path(), "split.count is " + str(sc) + ", expected " + str(n_shards));
            }
            if (const auto no = shard.get<std::uint16_t>("split.no"); no != s) {
                throw LoadError(shard.path(), "split.no is " + str(no) + ", expected " + str(s) + " by its name");
            }
            if (const auto tc = shard.get<std::int32_t>("split.tensors.count"); tc != declared_total) {
                throw LoadError(
                    shard.path(),
                    "split.tensors.count is " + std::to_string(tc) + ", shard 0 has " + std::to_string(declared_total));
            }
        }
        // Check 4 (shards > 0): no general.architecture or deepseek41.* keys.
        if (s > 0) {
            for (const auto& key : shard.keys()) {
                if (key == "general.architecture" || key.starts_with("deepseek41.")) {
                    throw LoadError(shard.path(), "key " + key + " is only allowed in shard 0");
                }
            }
        }
        total_tensors += shard.tensors().size();
    }
    if (n_shards > 1 && (declared_total < 0 || total_tensors != static_cast<std::uint64_t>(declared_total))) {
        throw LoadError(
            paths_[0],
            "the shards hold " + str(total_tensors) + " tensors, split.tensors.count is " +
                std::to_string(declared_total));
    }

    // Check 4 (shard 0): general.architecture == "deepseek41".
    if (const auto arch = shard0.get<std::string>("general.architecture"); arch != architecture) {
        throw LoadError(shard0.path(), "general.architecture is '" + arch + "', expected 'deepseek41'");
    }

    // Check 3: global tensor index and no duplicates across shards.
    index_.reserve(total_tensors);
    for (std::uint32_t s = 0; s < n_shards; ++s) {
        const auto tensors = headers_[s].tensors();
        for (std::size_t i = 0; i < tensors.size(); ++i) {
            const auto [it, inserted] = index_.emplace(tensors[i].name, TensorLoc{s, i});
            if (!inserted) {
                throw LoadError(
                    paths_[s],
                    "duplicate tensor '" + tensors[i].name + "' in shards " + str(it->second.shard) + " and " + str(s));
            }
        }
    }

    // Check 5: positive dimensions on shard 0.
    const std::uint32_t n_layers = dimension(shard0, "deepseek41.block_count");
    const std::uint32_t n_experts = dimension(shard0, "deepseek41.expert_count");
    const std::uint64_t hidden = dimension(shard0, "deepseek41.embedding_length");
    const std::uint64_t intermediate = dimension(shard0, "deepseek41.expert_feed_forward_length");
    if (3 * std::uint64_t{n_layers} > total_tensors) {
        throw LoadError(
            shard0.path(),
            "deepseek41.block_count is " + str(n_layers) + ", but the shards hold only " + str(total_tensors) +
                " tensors (3 expert tensors per layer)");
    }
    layers_ = static_cast<int>(n_layers);
    experts_ = static_cast<int>(n_experts);
    hidden_size_ = hidden;
    intermediate_size_ = intermediate;

    // Check 6: all stacked expert tensors present with expected ne = [K, N, experts].
    expert_tensors_.reserve(3 * static_cast<std::size_t>(n_layers));
    for (std::uint32_t layer = 0; layer < n_layers; ++layer) {
        for (std::size_t m = 0; m < matrix_names.size(); ++m) {
            const std::string name = expert_name(layer, m);
            const auto found = find(name);
            if (!found) {
                throw LoadError(paths_[0], name + " is in no shard");
            }
            const auto& shard_path = paths_[found->shard];
            const gguf::TensorInfo& info = *found->info;
            const bool down = matrix_names[m] == "down";
            const std::vector<std::uint64_t> expected_ne{
                down ? intermediate : hidden, down ? hidden : intermediate, n_experts};
            if (info.ne != expected_ne) {
                throw LoadError(
                    shard_path, name + ": ne " + ne_string(info.ne) + ", expected " + ne_string(expected_ne));
            }
            const auto traits = gguf::traits(info.type);
            const std::uint64_t slice = expected_ne[1] * (expected_ne[0] / traits.block_elems * traits.block_bytes);
            expert_tensors_.push_back(
                {info.type,
                 {expected_ne[0], expected_ne[1], expected_ne[2]},
                 FileRange{found->shard, info.offset, info.size},
                 slice});
        }
    }

    readers_.reserve(n_shards);
    for (const auto& p : paths_) {
        readers_.emplace_back(p);
    }
}

GgufSet::GgufSet(GgufSet&&) noexcept = default;
GgufSet& GgufSet::operator=(GgufSet&&) noexcept = default;
GgufSet::~GgufSet() = default;

const gguf::Reader& GgufSet::metadata() const { return headers_.at(0); }

std::uint32_t GgufSet::shard_count() const { return static_cast<std::uint32_t>(headers_.size()); }

std::span<const std::filesystem::path> GgufSet::shard_paths() const { return paths_; }

const gguf::Reader& GgufSet::shard_header(std::uint32_t shard) const {
    if (shard >= headers_.size()) {
        throw std::out_of_range("GgufSet: shard index " + str(shard) + " out of range");
    }
    return headers_[shard];
}

std::optional<ShardTensor> GgufSet::find(std::string_view name) const {
    const auto it = index_.find(name);
    if (it == index_.end()) {
        return std::nullopt;
    }
    return ShardTensor{it->second.shard, &headers_[it->second.shard].tensors()[it->second.index]};
}

const GgufSet::ExpertTensor& GgufSet::expert_tensor(int layer, Matrix matrix) const {
    const std::size_t m = matrix_index(matrix);
    if (layer < 0 || layer >= layers_) {
        throw std::out_of_range("GgufSet: layer " + std::to_string(layer) + " out of range");
    }
    return expert_tensors_[3 * static_cast<std::size_t>(layer) + m];
}

FileRange GgufSet::expert_slice(int layer, Matrix matrix, int expert) const {
    const ExpertTensor& t = expert_tensor(layer, matrix);
    if (expert < 0 || expert >= experts_) {
        throw std::out_of_range("GgufSet: expert " + std::to_string(expert) + " out of range");
    }
    return {t.bytes.file, t.bytes.offset + static_cast<std::uint64_t>(expert) * t.slice_size, t.slice_size};
}

gguf::Type GgufSet::expert_type(int layer, Matrix matrix) const { return expert_tensor(layer, matrix).type; }

void GgufSet::validate_overlay(const GgufSet& main) const {
    const auto& p = paths_[0];
    if (const auto arch = metadata().get<std::string>("general.architecture");
        arch != main.metadata().get<std::string>("general.architecture")) {
        throw LoadError(
            p,
            "overlay general.architecture is '" + arch + "', main has '" +
                main.metadata().get<std::string>("general.architecture") + "'");
    }
    if (layers_ != main.layers_) {
        throw LoadError(
            p,
            "overlay deepseek41.block_count is " + std::to_string(layers_) + ", main has " +
                std::to_string(main.layers_));
    }
    if (experts_ != main.experts_) {
        throw LoadError(
            p,
            "overlay deepseek41.expert_count is " + std::to_string(experts_) + ", main has " +
                std::to_string(main.experts_));
    }
    if (hidden_size_ != main.hidden_size_) {
        throw LoadError(
            p, "overlay deepseek41.embedding_length is " + str(hidden_size_) + ", main has " + str(main.hidden_size_));
    }
    if (intermediate_size_ != main.intermediate_size_) {
        throw LoadError(
            p,
            "overlay deepseek41.expert_feed_forward_length is " + str(intermediate_size_) + ", main has " +
                str(main.intermediate_size_));
    }
    for (int layer = 0; layer < layers_; ++layer) {
        for (std::size_t m = 0; m < matrix_names.size(); ++m) {
            const std::size_t idx = 3 * static_cast<std::size_t>(layer) + m;
            if (expert_tensors_[idx].ne != main.expert_tensors_[idx].ne) {
                const std::string name = expert_name(static_cast<std::uint32_t>(layer), m);
                throw LoadError(
                    paths_[expert_tensors_[idx].bytes.file],
                    "overlay " + name + ": ne " + ne_string(expert_tensors_[idx].ne) + ", main has " +
                        ne_string(main.expert_tensors_[idx].ne));
            }
        }
    }
}

const io::DirectReader& GgufSet::reader(std::uint32_t shard) const {
    if (shard >= readers_.size()) {
        throw std::out_of_range("GgufSet: shard index " + str(shard) + " out of range");
    }
    return readers_[shard];
}

std::span<const std::byte> GgufSet::read(const FileRange& range, io::AlignedBuffer& buf) const {
    return reader(range.file).read_into(range.offset, range.size, buf);
}

}  // namespace ttiom
