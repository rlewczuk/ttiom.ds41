// SPDX-License-Identifier: Apache-2.0

#include "dense/weights.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <future>
#include <limits>
#include <stdexcept>

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

#include "dense/dram_sharded.hpp"
#include "dense/tensor_helpers.hpp"
#include "dense/tilize.hpp"
#include "ttiom/loader/io.hpp"

namespace ttiom::dense {

namespace {

constexpr std::uint64_t kPieceBytes = std::uint64_t{64} << 20;

ttnn::Shape logical_shape(const PackTensor& t) {
    return t.shape[0] == 1 ? ttnn::Shape({t.shape[1], t.shape[2]}) : ttnn::Shape({t.shape[0], t.shape[1], t.shape[2]});
}

tt::tt_metal::TensorSpec tile_spec(
    const ttnn::Shape& shape, ttnn::DataType dtype, const tt::tt_metal::MemoryConfig& memory = {}) {
    return tt::tt_metal::TensorSpec(
        shape, tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(ttnn::Layout::TILE), memory));
}

void check_tiled(const PackTensor& t) {
    if (t.layout.row_major() || t.shape.size() != 3) {
        throw std::invalid_argument("upload: " + t.name + " is not a tiled [B, R, C] tensor");
    }
}

tt::tt_metal::TensorSpec upload_spec(const PackTensor& t, const tt::tt_metal::MemoryConfig& memory = {}) {
    check_tiled(t);
    const tt::tt_metal::TensorSpec spec = tile_spec(logical_shape(t), to_data_type(t.format), memory);
    if (spec.compute_packed_buffer_size_bytes() != t.bytes.size) {
        throw std::invalid_argument(
            "upload: " + t.name + ": the device buffer of " + std::to_string(spec.compute_packed_buffer_size_bytes()) +
            " B differs from the payload of " + std::to_string(t.bytes.size) + " B");
    }
    return spec;
}

struct Piece {
    std::size_t tensor;
    std::uint64_t offset, size;  // in the tensor's payload
};

}  // namespace

// upload_pack_tensors with each tensor's memory config (a sharded buffer takes the pages in logical order and places
// them through its page mapping, region by region).
static std::vector<ttnn::Tensor> upload_in(
    ttnn::MeshDevice& device,
    const DevicePack& pack,
    std::span<const PackTensor* const> tensors,
    std::span<const tt::tt_metal::MemoryConfig> memory) {
    std::vector<tt::tt_metal::TensorSpec> specs;
    specs.reserve(tensors.size());
    std::vector<Piece> pieces;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const PackTensor& t = *tensors[i];
        specs.push_back(upload_spec(t, memory[i]));
        // Whole pages per piece, so no region splits a tile.
        const std::uint64_t page = specs.back().compute_page_size_bytes();
        const std::uint64_t piece = std::max<std::uint64_t>(1, kPieceBytes / page) * page;
        for (std::uint64_t done = 0; done < t.bytes.size; done += piece) {
            pieces.push_back({.tensor = i, .offset = done, .size = std::min(piece, t.bytes.size - done)});
        }
    }
    std::vector<ttnn::Tensor> out;
    out.reserve(tensors.size());
    const auto create_through = [&](std::size_t i) {  // in order, each before its first piece, as one by one would
        while (out.size() <= i) {
            out.push_back(ttnn::create_device_tensor(specs[out.size()], &device));
        }
    };
    // The read of piece k + 1 (only DevicePack::read, thread-safe; no ttnn off this thread) overlaps the copy of
    // piece k. A write may keep reading the host buffer after it returns (the pinned path), so piece k + 1 goes
    // into the buffer of piece k - 1, whose queue finished before step k began.
    std::array<io::AlignedBuffer, 2> bufs;  // outlive `next`, whose destructor waits for the read
    const auto read = [&](std::size_t k) {
        const PackTensor& t = *tensors[pieces[k].tensor];
        return std::async(std::launch::async, [&pack, &t, p = pieces[k], &buf = bufs[k % 2]] {
            return pack.read({.file = t.bytes.file, .offset = t.bytes.offset + p.offset, .size = p.size}, buf);
        });
    };
    auto& queue = device.mesh_command_queue(0);
    std::future<std::span<const std::byte>> next;
    if (!pieces.empty()) {
        next = read(0);
    }
    for (std::size_t k = 0; k < pieces.size(); ++k) {
        const std::span<const std::byte> bytes = next.get();
        if (k + 1 < pieces.size()) {
            next = read(k + 1);
        }
        const Piece& p = pieces[k];
        create_through(p.tensor);
        ttnn::copy_to_device(queue, bytes.data(), out[p.tensor], tt::tt_metal::BufferRegion(p.offset, p.size));
        tt::tt_metal::distributed::Finish(queue);
    }
    if (!tensors.empty()) {
        create_through(tensors.size() - 1);
    }
    return out;
}

std::vector<ttnn::Tensor> upload_pack_tensors(
    ttnn::MeshDevice& device, const DevicePack& pack, std::span<const PackTensor* const> tensors) {
    const std::vector<tt::tt_metal::MemoryConfig> interleaved(tensors.size());
    return upload_in(device, pack, tensors, interleaved);
}

ttnn::Tensor upload_pack_tensor(ttnn::MeshDevice& device, const DevicePack& pack, const PackTensor& t) {
    const PackTensor* one = &t;
    return std::move(upload_pack_tensors(device, pack, std::span(&one, 1)).front());
}

std::pair<ttnn::Tensor, ttnn::Tensor> upload_pack_tensor_split(
    ttnn::MeshDevice& device, const DevicePack& pack, const PackTensor& t) {
    if (t.layout.row_major() || t.shape.size() != 3 || to_data_type(t.format) != ttnn::DataType::FLOAT32) {
        throw std::invalid_argument("upload: " + t.name + " is not a tiled fp32 [B, R, C] tensor");
    }
    const tt::tt_metal::TensorSpec spec = tile_spec(logical_shape(t), ttnn::DataType::BFLOAT16);
    const std::uint64_t half = spec.compute_packed_buffer_size_bytes();
    if (2 * half != t.bytes.size) {
        throw std::invalid_argument(
            "upload: " + t.name + ": two bf16 halves of " + std::to_string(half) + " B differ from the payload of " +
            std::to_string(t.bytes.size) + " B");
    }
    io::AlignedBuffer buf;
    const auto bytes = pack.read(t.bytes, buf);
    const std::size_t n = bytes.size() / sizeof(float);
    std::vector<float> values(n);
    std::memcpy(values.data(), bytes.data(), bytes.size());
    std::vector<std::uint16_t> hi(n), lo(n);
    split_bf16(values, hi, lo);
    std::pair<ttnn::Tensor, ttnn::Tensor> out{
        ttnn::create_device_tensor(spec, &device), ttnn::create_device_tensor(spec, &device)};
    auto& queue = device.mesh_command_queue(0);
    ttnn::copy_to_device(queue, reinterpret_cast<const std::byte*>(hi.data()), out.first, std::nullopt);
    ttnn::copy_to_device(queue, reinterpret_cast<const std::byte*>(lo.data()), out.second, std::nullopt);
    tt::tt_metal::distributed::Finish(queue);  // before hi and lo go
    return out;
}

std::optional<std::pair<int, std::string_view>> pack_layer(std::string_view name) {
    constexpr std::string_view prefix = "layers.";
    if (!name.starts_with(prefix)) {
        return std::nullopt;
    }
    int layer = -1;
    const char* first = name.data() + prefix.size();
    const auto [end, ec] = std::from_chars(first, name.data() + name.size(), layer);
    if (ec != std::errc{} || end == first || end == name.data() + name.size() || *end != '.') {
        return std::nullopt;
    }
    return std::pair{layer, std::string_view(end + 1, name.data() + name.size() - (end + 1))};
}

namespace {

// The Pack name's table key: without "layers.L.".
std::string_view table_name(std::string_view name) {
    const auto layer = pack_layer(name);
    return layer ? layer->second : name;
}

}  // namespace

// A padded or chunked entry: the payload read whole, each chunk's tile columns (zero past N) written whole.
static std::vector<ttnn::Tensor> upload_chunks(
    ttnn::MeshDevice& device, const DevicePack& pack, const PackTensor& t, const ds::Plan& p) {
    check_tiled(t);
    const ttnn::DataType dtype = to_data_type(t.format);
    const tt::tt_metal::TensorSpec spec =
        tile_spec(ttnn::Shape({t.shape[1], p.chunk_tiles * 32}), dtype, ds::weight_memory_config(p, device));
    const std::uint64_t page = tile_spec(ttnn::Shape({32, 32}), dtype).compute_page_size_bytes();
    if (t.shape[0] != 1 || std::uint64_t{p.k_tiles} * p.n_tiles * page != t.bytes.size) {
        throw std::invalid_argument(
            "upload: " + t.name + ": the payload is not [K, N] in tiles of " + std::to_string(page) + " B");
    }
    io::AlignedBuffer buf;
    const auto bytes = pack.read(t.bytes, buf);
    std::vector<ttnn::Tensor> out;
    auto& queue = device.mesh_command_queue(0);
    for (std::uint32_t c = 0; c < p.chunks; ++c) {
        const std::vector<std::byte> pages =
            ds::column_pages(bytes, page, p.k_tiles, p.n_tiles, c * p.chunk_tiles, p.chunk_tiles);
        out.push_back(ttnn::create_device_tensor(spec, &device));
        ttnn::copy_to_device(queue, pages.data(), out.back(), std::nullopt);
        tt::tt_metal::distributed::Finish(queue);  // before pages go
    }
    return out;
}

std::vector<ttnn::Tensor> upload_sharded(
    ttnn::MeshDevice& device, const DevicePack& pack, std::span<const ds::Entry> table, const PackTensor& t) {
    const ds::Entry* e = ds::entry(table, table_name(t.name));
    if (e == nullptr || e->readers == 0) {
        throw std::invalid_argument("upload_sharded: " + t.name + " is not a width-sharded weight of the table");
    }
    if (t.format != TensixFormat::bf16) {
        throw std::invalid_argument("upload_sharded: " + t.name + " must be bf16");
    }
    return upload_chunks(device, pack, t, ds::plan(*e, t.shape[1], t.shape[2], ds::device_facts(device)));
}

Weights::Weights(
    ttnn::MeshDevice& device,
    const DevicePack& pack,
    std::span<const ds::Entry> table,
    const UploadRule& rule,
    const std::optional<std::vector<int>>& layers,
    bool top) :
    top_names_(rule.top) {
    const ds::Device facts = ds::device_facts(device);
    std::vector<const PackTensor*> picked;
    std::vector<tt::tt_metal::MemoryConfig> memory;
    std::vector<std::pair<const PackTensor*, ds::Plan>> padded;
    for (const PackTensor& t : pack.tensors()) {
        const std::optional<int> layer = rule.layer(t.name);
        if (layer && *layer >= 0) {
            ++layer_counts_[*layer].first;
        }
        if (!layer || (*layer < 0 && !top) ||
            (*layer >= 0 && layers && std::find(layers->begin(), layers->end(), *layer) == layers->end())) {
            continue;
        }
        if (*layer >= 0) {
            ++layer_counts_[*layer].second;
        }
        if (rule.split && rule.split(t.name)) {
            auto [hi, lo] = upload_pack_tensor_split(device, pack, t);
            tensors_.emplace(t.name + ".hi", std::move(hi));
            tensors_.emplace(t.name + ".lo", std::move(lo));
            continue;
        }
        tt::tt_metal::MemoryConfig mc;
        if (const ds::Entry* e = ds::entry(table, table_name(t.name)); e != nullptr && e->readers == 0) {
            // Batched: one group per bank where the groups divide over the banks, else interleaved.
            if (t.shape[0] % facts.banks == 0) {
                if (t.format != TensixFormat::bf16) {
                    throw std::invalid_argument("weights: sharded weight " + t.name + " must be bf16");
                }
                mc = ds::batched_weight_memory_config(
                    ds::plan_batched(t.shape[0], t.shape[1], t.shape[2], facts), device);
            }
        } else if (e != nullptr) {
            if (t.format != TensixFormat::bf16) {
                throw std::invalid_argument("weights: sharded weight " + t.name + " must be bf16");
            }
            // Throws where only a pads entry may pad.
            const ds::Plan p = ds::plan(*e, t.shape[1], t.shape[2], facts);
            if (p.chunks > 1 || p.chunk_tiles != p.n_tiles) {
                padded.emplace_back(&t, p);
                continue;
            }
            mc = ds::weight_memory_config(p, device);
        }
        picked.push_back(&t);
        memory.push_back(mc);
    }
    std::vector<ttnn::Tensor> uploaded = upload_in(device, pack, picked, memory);
    for (std::size_t i = 0; i < picked.size(); ++i) {
        tensors_.emplace(picked[i]->name, std::move(uploaded[i]));
    }
    for (const auto& [t, p] : padded) {
        std::vector<ttnn::Tensor> parts = upload_chunks(device, pack, *t, p);
        if (p.chunks > 1) {
            chunks_.emplace(t->name, std::move(parts));
        } else {
            tensors_.emplace(t->name, std::move(parts.front()));
        }
    }
}

namespace {

struct GgufStaging {
    io::AlignedBuffer io_buf;
    std::vector<std::byte> primary;
    std::vector<std::byte> secondary;  // .lo half when rule.split_bf16 is true
};

struct GgufJob {
    std::uint32_t shard = 0;
    std::uint64_t offset = 0;
    std::uint64_t read_size = 0;
    GgufTensorRule rule;
    gguf::Type src_type = gguf::Type::BF16;
    std::uint32_t dim0 = 0;      // R (nk) or K (kn)
    std::uint32_t dim1 = 0;      // C (nk) or valid_n (kn)
    std::uint32_t padded_n = 0;  // kn: chunk_tiles * 32, or N when unpadded
    tt::tt_metal::TensorSpec spec;
    std::uint32_t chunk_index = 0;
    std::uint32_t total_chunks = 1;
};

std::uint32_t checked_u32_dim(std::uint64_t d, const std::string& name) {
    if (d == 0U || d > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("gguf upload: " + name + " has invalid dimension " + std::to_string(d));
    }
    return static_cast<std::uint32_t>(d);
}

std::size_t gguf_dense_elem_bytes(gguf::Type type, const std::string& name) {
    if (type == gguf::Type::BF16) {
        return sizeof(std::uint16_t);
    }
    if (type == gguf::Type::F32) {
        return sizeof(float);
    }
    throw std::invalid_argument(
        "gguf upload: " + name + " has unsupported dense type " + std::string(gguf::type_name(type)));
}

void validate_gguf_rule_and_shape(
    const gguf::TensorInfo& info, const GgufTensorRule& rule, std::uint32_t& dim0, std::uint32_t& dim1) {
    const std::size_t elem_bytes = gguf_dense_elem_bytes(info.type, info.name);
    if (rule.groups < 1) {
        throw std::invalid_argument("gguf upload: " + info.name + ": groups must be >= 1");
    }
    if (rule.split_bf16) {
        if (rule.orientation != Orientation::kn || info.type != gguf::Type::F32 ||
            rule.dtype != ttnn::DataType::BFLOAT16 || rule.groups != 1) {
            throw std::invalid_argument("gguf upload: " + info.name + ": split_bf16 requires ungrouped F32 kn tensor");
        }
    } else if (info.type == gguf::Type::BF16) {
        if (rule.dtype != ttnn::DataType::BFLOAT16) {
            throw std::invalid_argument("gguf upload: " + info.name + ": BF16 source requires BFLOAT16 target dtype");
        }
    } else {  // F32
        if (rule.dtype != ttnn::DataType::FLOAT32 &&
            !(rule.dtype == ttnn::DataType::BFLOAT16 && rule.orientation == Orientation::nk)) {
            throw std::invalid_argument("gguf upload: " + info.name + ": unsupported F32 target dtype/orientation");
        }
        if (rule.groups != 1) {
            throw std::invalid_argument("gguf upload: " + info.name + ": grouped upload requires BF16");
        }
    }

    if (rule.orientation == Orientation::nk) {
        if (rule.groups != 1) {
            throw std::invalid_argument("gguf upload: " + info.name + ": nk tensor cannot be grouped");
        }
        if (info.ne.size() == 1) {
            dim0 = 1U;
            dim1 = checked_u32_dim(info.ne[0], info.name);
        } else if (info.ne.size() == 2) {
            dim1 = checked_u32_dim(info.ne[0], info.name);
            dim0 = checked_u32_dim(info.ne[1], info.name);
        } else {
            throw std::invalid_argument("gguf upload: " + info.name + ": nk tensor must be 1-D or 2-D");
        }
    } else {
        if (info.ne.size() != 2) {
            throw std::invalid_argument("gguf upload: " + info.name + ": kn tensor must be 2-D");
        }
        dim0 = checked_u32_dim(info.ne[0], info.name);  // K
        dim1 = checked_u32_dim(info.ne[1], info.name);  // N
        if (rule.groups > 1 && dim1 % static_cast<std::uint32_t>(rule.groups) != 0U) {
            throw std::invalid_argument(
                "gguf upload: " + info.name + ": N=" + std::to_string(dim1) +
                " is not divisible by groups=" + std::to_string(rule.groups));
        }
    }

    const std::uint64_t expected_bytes = std::uint64_t{dim0} * dim1 * elem_bytes;
    if (info.size != expected_bytes) {
        throw std::invalid_argument(
            "gguf upload: " + info.name + ": payload size " + std::to_string(info.size) + " B differs from expected " +
            std::to_string(expected_bytes) + " B");
    }
}

void append_chunked_kn_jobs(
    std::vector<GgufJob>& jobs,
    ttnn::MeshDevice& device,
    std::uint32_t shard,
    const gguf::TensorInfo& info,
    const GgufTensorRule& rule,
    std::uint32_t K,
    std::uint32_t N,
    const ds::Plan& p) {
    const std::uint32_t chunk_cols = p.chunk_tiles * kTileDim;
    const tt::tt_metal::TensorSpec spec =
        tile_spec(ttnn::Shape({K, chunk_cols}), ttnn::DataType::BFLOAT16, ds::weight_memory_config(p, device));
    for (std::uint32_t c = 0U; c < p.chunks; ++c) {
        const std::uint32_t first_col = c * chunk_cols;
        const std::uint32_t valid_n = first_col >= N ? 0U : std::min(chunk_cols, N - first_col);
        const std::uint64_t slice_offset = info.offset + (std::uint64_t{first_col} * K * sizeof(std::uint16_t));
        const std::uint64_t slice_bytes = std::uint64_t{valid_n} * K * sizeof(std::uint16_t);
        jobs.push_back(GgufJob{
            .shard = shard,
            .offset = slice_offset,
            .read_size = slice_bytes,
            .rule = rule,
            .src_type = info.type,
            .dim0 = K,
            .dim1 = valid_n,
            .padded_n = chunk_cols,
            .spec = spec,
            .chunk_index = c,
            .total_chunks = p.chunks,
        });
    }
}

void prepare_gguf_job(const GgufSet& gguf, const GgufJob& job, GgufStaging& staging) {
    std::span<const std::byte> src;
    if (job.read_size > 0U) {
        src = gguf.read({.file = job.shard, .offset = job.offset, .size = job.read_size}, staging.io_buf);
    }
    if (job.rule.split_bf16) {
        tilize_kn_f32_split_bf16(src, job.dim0, job.dim1, staging.primary, staging.secondary);
        return;
    }
    if (job.rule.orientation == Orientation::nk) {
        if (job.src_type == gguf::Type::BF16) {
            tilize_nk_bf16(src, job.dim0, job.dim1, staging.primary);
        } else if (job.rule.dtype == ttnn::DataType::BFLOAT16) {
            tilize_nk_f32_to_bf16(src, job.dim0, job.dim1, staging.primary);
        } else {
            tilize_nk_f32(src, job.dim0, job.dim1, staging.primary);
        }
        return;
    }
    // kn orientation
    if (job.rule.groups > 1) {
        tilize_wo_a_bf16(src, job.dim0, job.dim1, static_cast<std::uint32_t>(job.rule.groups), staging.primary);
    } else if (job.src_type == gguf::Type::BF16) {
        tilize_kn_bf16(src, job.dim0, job.dim1, job.padded_n, staging.primary);
    } else {
        tilize_kn_f32(src, job.dim0, job.dim1, staging.primary);
    }
}

template <typename OnTensor, typename OnSplit>
void execute_gguf_jobs(
    ttnn::MeshDevice& device,
    const GgufSet& gguf,
    std::span<const GgufJob> jobs,
    OnTensor&& on_tensor,
    OnSplit&& on_split) {
    // Declare staging BEFORE next so exception unwinding destroys next (waiting for in-flight async prep)
    // before destroying the staging buffers it writes into.
    std::array<GgufStaging, 2> staging;
    std::future<void> next;
    const auto launch = [&](std::size_t idx) {
        return std::async(std::launch::async, [&gguf, &job = jobs[idx], &buf = staging[idx % 2]] {
            prepare_gguf_job(gguf, job, buf);
        });
    };
    auto& queue = device.mesh_command_queue(0);
    if (!jobs.empty()) {
        next = launch(0);
    }
    for (std::size_t k = 0; k < jobs.size(); ++k) {
        next.get();
        if (k + 1 < jobs.size()) {
            next = launch(k + 1);
        }
        const GgufJob& job = jobs[k];
        const GgufStaging& buf = staging[k % 2];
        if (job.rule.split_bf16) {
            ttnn::Tensor hi = ttnn::create_device_tensor(job.spec, &device);
            ttnn::Tensor lo = ttnn::create_device_tensor(job.spec, &device);
            ttnn::copy_to_device(queue, buf.primary.data(), hi, std::nullopt);
            ttnn::copy_to_device(queue, buf.secondary.data(), lo, std::nullopt);
            tt::tt_metal::distributed::Finish(queue);
            on_split(job, std::move(hi), std::move(lo));
        } else {
            ttnn::Tensor t = ttnn::create_device_tensor(job.spec, &device);
            ttnn::copy_to_device(queue, buf.primary.data(), t, std::nullopt);
            tt::tt_metal::distributed::Finish(queue);
            on_tensor(job, std::move(t));
        }
    }
}

}  // namespace

ttnn::Tensor upload_gguf_tensor(
    ttnn::MeshDevice& device, const GgufSet& gguf, std::string_view gguf_name, const GgufTensorRule& rule) {
    const auto loc = gguf.find(gguf_name);
    if (!loc) {
        throw std::out_of_range("upload_gguf_tensor: missing tensor " + std::string(gguf_name));
    }
    if (rule.split_bf16) {
        throw std::invalid_argument("upload_gguf_tensor: split_bf16 tensor " + std::string(gguf_name) + " not allowed");
    }
    const gguf::TensorInfo& info = *loc->info;
    std::uint32_t dim0 = 0U, dim1 = 0U;
    validate_gguf_rule_and_shape(info, rule, dim0, dim1);
    const ttnn::Shape shape = rule.groups > 1
                                  ? ttnn::Shape({static_cast<std::uint32_t>(rule.groups), dim0, dim1 / rule.groups})
                                  : ttnn::Shape({dim0, dim1});
    const GgufJob job{
        .shard = loc->shard,
        .offset = info.offset,
        .read_size = info.size,
        .rule = rule,
        .src_type = info.type,
        .dim0 = dim0,
        .dim1 = dim1,
        .padded_n = dim1,
        .spec = tile_spec(shape, rule.dtype),
    };
    ttnn::Tensor result;
    execute_gguf_jobs(
        device,
        gguf,
        std::span(&job, 1),
        [&](const GgufJob&, ttnn::Tensor&& t) { result = std::move(t); },
        [](const GgufJob&, ttnn::Tensor&&, ttnn::Tensor&&) {});
    return result;
}

std::vector<ttnn::Tensor> upload_sharded(
    ttnn::MeshDevice& device,
    const GgufSet& gguf,
    std::span<const ds::Entry> table,
    std::string_view gguf_name,
    const GgufTensorRule& rule) {
    const auto loc = gguf.find(gguf_name);
    if (!loc) {
        throw std::out_of_range("upload_sharded: missing tensor " + std::string(gguf_name));
    }
    const ds::Entry* e = ds::entry(table, table_name(rule.internal_name));
    if (e == nullptr || e->readers == 0) {
        throw std::invalid_argument(
            "upload_sharded: " + rule.internal_name + " is not a width-sharded weight of the table");
    }
    const gguf::TensorInfo& info = *loc->info;
    if (info.type != gguf::Type::BF16 || rule.dtype != ttnn::DataType::BFLOAT16 || rule.split_bf16 ||
        rule.orientation != Orientation::kn || rule.groups != 1) {
        throw std::invalid_argument("upload_sharded: " + rule.internal_name + " must be an ungrouped BF16 kn tensor");
    }
    std::uint32_t K = 0U, N = 0U;
    validate_gguf_rule_and_shape(info, rule, K, N);
    const ds::Plan p = ds::plan(*e, K, N, ds::device_facts(device));

    std::vector<GgufJob> jobs;
    jobs.reserve(p.chunks);
    append_chunked_kn_jobs(jobs, device, loc->shard, info, rule, K, N, p);

    std::vector<ttnn::Tensor> out;
    out.reserve(p.chunks);
    execute_gguf_jobs(
        device,
        gguf,
        jobs,
        [&](const GgufJob&, ttnn::Tensor&& t) { out.push_back(std::move(t)); },
        [](const GgufJob&, ttnn::Tensor&&, ttnn::Tensor&&) {});
    return out;
}

Weights::Weights(
    ttnn::MeshDevice& device,
    const GgufSet& gguf,
    std::span<const ds::Entry> table,
    const GgufUploadRule& rule,
    const std::optional<std::vector<int>>& layers,
    bool top) :
    top_names_(rule.top) {
    const ds::Device facts = ds::device_facts(device);
    std::vector<GgufJob> jobs;
    for (std::uint32_t shard = 0U; shard < gguf.shard_count(); ++shard) {
        for (const gguf::TensorInfo& info : gguf.shard_header(shard).tensors()) {
            const std::optional<GgufTensorRule> tr = rule.resolve(info.name);
            if (!tr) {
                continue;
            }
            if (tr->layer >= 0) {
                ++layer_counts_[tr->layer].first;
            }
            if ((tr->layer < 0 && !top) ||
                (tr->layer >= 0 && layers && std::find(layers->begin(), layers->end(), tr->layer) == layers->end())) {
                continue;
            }
            if (tr->layer >= 0) {
                ++layer_counts_[tr->layer].second;
            }
            std::uint32_t dim0 = 0U, dim1 = 0U;
            validate_gguf_rule_and_shape(info, *tr, dim0, dim1);

            if (tr->split_bf16) {
                jobs.push_back(GgufJob{
                    .shard = shard,
                    .offset = info.offset,
                    .read_size = info.size,
                    .rule = *tr,
                    .src_type = info.type,
                    .dim0 = dim0,
                    .dim1 = dim1,
                    .padded_n = dim1,
                    .spec = tile_spec(ttnn::Shape({dim0, dim1}), ttnn::DataType::BFLOAT16),
                });
                continue;
            }

            tt::tt_metal::MemoryConfig mc;
            if (const ds::Entry* e = ds::entry(table, table_name(tr->internal_name)); e != nullptr && e->readers == 0) {
                if (tr->groups > 1 && static_cast<std::uint32_t>(tr->groups) % facts.banks == 0U) {
                    if (info.type != gguf::Type::BF16 || tr->dtype != ttnn::DataType::BFLOAT16) {
                        throw std::invalid_argument("weights: sharded weight " + tr->internal_name + " must be bf16");
                    }
                    mc = ds::batched_weight_memory_config(
                        ds::plan_batched(
                            static_cast<std::uint32_t>(tr->groups),
                            dim0,
                            dim1 / static_cast<std::uint32_t>(tr->groups),
                            facts),
                        device);
                }
            } else if (e != nullptr) {
                if (info.type != gguf::Type::BF16 || tr->dtype != ttnn::DataType::BFLOAT16 ||
                    tr->orientation != Orientation::kn || tr->groups != 1) {
                    throw std::invalid_argument("weights: sharded weight " + tr->internal_name + " must be bf16");
                }
                const ds::Plan p = ds::plan(*e, dim0, dim1, facts);
                append_chunked_kn_jobs(jobs, device, shard, info, *tr, dim0, dim1, p);
                continue;
            }

            const ttnn::Shape shape =
                tr->groups > 1
                    ? ttnn::Shape(
                          {static_cast<std::uint32_t>(tr->groups), dim0, dim1 / static_cast<std::uint32_t>(tr->groups)})
                    : ttnn::Shape({dim0, dim1});
            jobs.push_back(GgufJob{
                .shard = shard,
                .offset = info.offset,
                .read_size = info.size,
                .rule = *tr,
                .src_type = info.type,
                .dim0 = dim0,
                .dim1 = dim1,
                .padded_n = dim1,
                .spec = tile_spec(shape, tr->dtype, mc),
            });
        }
    }

    execute_gguf_jobs(
        device,
        gguf,
        jobs,
        [&](const GgufJob& job, ttnn::Tensor&& t) {
            if (job.total_chunks > 1U) {
                auto& vec = chunks_[job.rule.internal_name];
                if (vec.empty()) {
                    vec.reserve(job.total_chunks);
                }
                vec.push_back(std::move(t));
            } else {
                tensors_.emplace(job.rule.internal_name, std::move(t));
            }
        },
        [&](const GgufJob& job, ttnn::Tensor&& hi, ttnn::Tensor&& lo) {
            tensors_.emplace(job.rule.internal_name + ".hi", std::move(hi));
            tensors_.emplace(job.rule.internal_name + ".lo", std::move(lo));
        });
}

bool Weights::has_layer(int layer) const {
    const auto it = layer_counts_.find(layer);
    return it != layer_counts_.end() && it->second.first > 0 && it->second.second == it->second.first;
}

bool Weights::has_top() const {
    return std::all_of(top_names_.begin(), top_names_.end(), [&](const std::string& name) {
        return tensors_.contains(name) || chunks_.contains(name);
    });
}

const ttnn::Tensor& Weights::find(const std::string& name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::out_of_range(
            "weights: no tensor " + name + (chunks_.contains(name) ? " (uploaded in chunks: top_chunks)" : ""));
    }
    return it->second;
}

const ttnn::Tensor& Weights::at(int layer, std::string_view name) const {
    return find("layers." + std::to_string(layer) + "." + std::string(name));
}

const ttnn::Tensor& Weights::top(std::string_view name) const { return find(std::string(name)); }

std::span<const ttnn::Tensor> Weights::top_chunks(std::string_view name) const {
    const auto it = chunks_.find(name);
    if (it == chunks_.end()) {
        throw std::out_of_range("weights: no chunked tensor " + std::string(name));
    }
    return it->second;
}

}  // namespace ttiom::dense
