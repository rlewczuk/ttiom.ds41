// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor_utils.hpp>

#include "ops/gdn_step/gdn_step_kernel_sources.hpp"
#include "ops/gdn_step/partition.hpp"
#include "ops/mxfp4_matmul/partition.hpp"
#include "ttiom/ops/gdn_step.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::Tensor;

constexpr std::uint32_t kTile = 4096;  // an fp32 tile

// Core i of the program: logical (i / grid.y, i % grid.y).
CoreCoord core_at(std::uint32_t i, const CoreCoord& grid) { return {i / grid.y, i % grid.y}; }

// CB indices and pages (fp32 tiles unless raw); the counts are the largest any table needs (S = 1: 4 V tiles a row,
// 16 state tiles a unit). Inputs are double-buffered: cb_s0 holds two units' state, cb_wqk two key heads' weights.
enum Cb : std::uint32_t {
    cb_tqk = 0,
    cb_tv,
    cb_wqk,
    cb_wv,
    cb_s0,
    cb_ring,
    cb_qk,
    cb_vrep,
    cb_out = 16,
    cb_state_out,
    cb_units_c,
    cb_units_w,
    cb_scratch,
    cb_wscratch,
};
struct CbPages {
    Cb cb;
    std::uint32_t pages;
};
constexpr CbPages kTileCbs[] = {
    {cb_tqk, 4},
    {cb_tv, 2},
    {cb_wqk, 4},
    {cb_wv, 2},
    {cb_s0, 32},
    {cb_ring, 16},
    {cb_qk, 2},
    {cb_vrep, 1},
    {cb_out, 2},
    {cb_state_out, 8},
};
constexpr std::uint32_t kComputeInputs = cb_vrep + 1;  // cb_tqk … cb_vrep: read by compute, unpacked to Dest fp32

// The reader's scratch (kernels/reader.cpp: table, g and β, 12 qkv tiles, 4 conv_w rows, a 35-row window of 384 fp32
// channels, then one 3-row history slot a unit), with 64 B for the alignment.
std::uint32_t scratch_bytes(std::uint32_t max_units) {
    constexpr std::uint32_t row = 384 * 4;
    return 512 + (14 * kTile) + (4 * row) + (35 * row) + (max_units * 3 * row) + 64;
}
std::uint32_t units_bytes(std::uint32_t max_units) { return ((16 + (32 * max_units) + 63) / 64) * 64; }

// The writer's scratch: its bf16 row (64 B), 4 KiB of q, k conv_w slices, a tile of zeros, 64 B for the alignment.
constexpr std::uint32_t kWscratchBytes = 64 + 4096 + 4096 + 64;

std::uint32_t l1_bytes(std::uint32_t max_units) {
    std::uint32_t tiles = 0;
    for (const CbPages& c : kTileCbs) {
        tiles += c.pages;
    }
    return (tiles * kTile) + scratch_bytes(max_units) + (2 * units_bytes(max_units)) + kWscratchBytes;
}

std::uint32_t cores_of(const Tensor& t) {
    const CoreCoord grid = t.device()->compute_with_storage_grid_size();
    return static_cast<std::uint32_t>(grid.x * grid.y);
}

struct GdnStepDeviceOperation {
    struct operation_attributes_t {
        int key_heads = 1;
    };
    struct tensor_args_t {
        const Tensor& qkv;
        const Tensor& g;
        const Tensor& beta;
        const Tensor& conv_w;
        const Tensor& parts;
        const Tensor& state;
        const Tensor& conv_state;
        std::optional<Tensor> out;  // preallocated, written in place
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& out) {
            auto* dev = args.qkv.device();
            const CoreCoord grid = dev->compute_with_storage_grid_size();
            const std::uint32_t cores = cores_of(args.qkv);
            const auto hk = static_cast<std::uint32_t>(attrs.key_heads);
            const std::uint32_t hv = out.logical_shape()[3] / 128;
            const std::uint32_t channels = args.qkv.logical_shape()[3];
            const std::uint32_t max_units = detail::gdn_max_units(hv, cores);
            std::vector<std::pair<std::uint32_t, std::uint32_t>> coords;
            for (std::uint32_t i = 0; i < cores; ++i) {
                const CoreCoord v = dev->worker_core_from_logical_core(core_at(i, grid));
                coords.emplace_back(static_cast<std::uint32_t>(v.x), static_cast<std::uint32_t>(v.y));
            }
            const detail::Mxfp4Rect rect = detail::mxfp4_mcast_rect(coords, static_cast<std::uint32_t>(grid.y));
            const CoreRangeSet all(CoreRange({0, 0}, {grid.x - 1, grid.y - 1}));  // every core: one range, multicast

            ProgramDescriptor desc;
            auto add_cb = [&](std::uint32_t index, tt::DataFormat fmt, std::uint32_t size, std::uint32_t page) {
                desc.cbs.push_back(CBDescriptor{
                    .total_size = size,
                    .core_ranges = all,
                    .format_descriptors = {{CBFormatDescriptor{
                        .buffer_index = static_cast<std::uint8_t>(index),
                        .data_format = fmt,
                        .page_size = page,
                        .tile = std::nullopt,
                        .face_geometry = std::nullopt}}},
                    .remote_format_descriptors = {},
                });
            };
            for (const CbPages& c : kTileCbs) {
                add_cb(c.cb, tt::DataFormat::Float32, c.pages * kTile, kTile);
            }
            // Raw bytes, never touched by an unpacker or packer: the format only sizes the page.
            add_cb(cb_units_c, tt::DataFormat::UInt32, units_bytes(max_units), units_bytes(max_units));
            add_cb(cb_units_w, tt::DataFormat::UInt32, units_bytes(max_units), units_bytes(max_units));
            add_cb(cb_scratch, tt::DataFormat::UInt32, scratch_bytes(max_units), scratch_bytes(max_units));
            add_cb(cb_wscratch, tt::DataFormat::UInt32, kWscratchBytes, kWscratchBytes);
            constexpr std::uint32_t sem_count = 0, sem_go = 1, sem_one = 2, sem_fed = 3;
            for (const std::uint32_t id : {sem_count, sem_go, sem_one, sem_fed}) {
                desc.semaphores.push_back(SemaphoreDescriptor{.id = id, .core_ranges = all, .initial_value = 0});
            }

            const auto kernel = [&](const char* source) {
                KernelDescriptor k;
                k.kernel_source = source;
                k.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
                k.core_ranges = all;
                return k;
            };
            const auto page = [](const Tensor& t) {
                return static_cast<std::uint32_t>(t.buffer()->aligned_page_size());
            };
            KernelDescriptor reader = kernel(gdn_step_kernels::reader);
            reader.compile_time_args = {
                hk,
                hv,
                channels,
                cores,
                max_units,
                args.qkv.dtype() == DataType::BFLOAT16 ? 1U : 0U,
                args.conv_w.dtype() == DataType::BFLOAT16 ? 1U : 0U,
                cb_tqk,
                cb_tv,
                cb_wqk,
                cb_wv,
                cb_s0,
                cb_units_c,
                cb_units_w,
                cb_scratch,
                sem_count,
                sem_go,
                sem_one,
                sem_fed,
                page(args.conv_w),
                page(args.parts),
                page(args.conv_state)};
            for (const Tensor* t :
                 {&args.qkv, &args.g, &args.beta, &args.conv_w, &args.parts, &args.state, &args.conv_state}) {
                TensorAccessorArgs(*t->buffer()).append_to(reader.compile_time_args);
            }
            reader.config = ReaderConfigDescriptor{};

            KernelDescriptor writer = kernel(gdn_step_kernels::writer);
            writer.compile_time_args = {
                hv,
                cores,
                out.dtype() == DataType::BFLOAT16 ? 1U : 0U,
                cb_out,
                cb_state_out,
                cb_units_w,
                cb_wscratch,
                hk,
                args.conv_w.dtype() == DataType::BFLOAT16 ? 1U : 0U,
                cb_wqk,
                page(args.conv_w),
                cb_s0,
                sem_fed};
            TensorAccessorArgs(*out.buffer()).append_to(writer.compile_time_args);
            TensorAccessorArgs(*args.state.buffer()).append_to(writer.compile_time_args);
            TensorAccessorArgs(*args.conv_w.buffer()).append_to(writer.compile_time_args);
            writer.config = WriterConfigDescriptor{};

            KernelDescriptor compute = kernel(gdn_step_kernels::compute);
            compute.compile_time_args = {
                cb_tqk, cb_tv, cb_wqk, cb_wv, cb_s0, cb_ring, cb_qk, cb_vrep, cb_out, cb_state_out, cb_units_c};
            ComputeConfigDescriptor cc{
                .math_fidelity = MathFidelity::HiFi4,
                .fp32_dest_acc_en = true,
                .dst_full_sync_en = true,
                .unpack_to_dest_mode = {},
                .math_approx_mode = false};
            cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
            for (std::uint32_t c = 0; c < kComputeInputs; ++c) {
                cc.unpack_to_dest_mode[c] = UnpackToDestMode::UnpackToDestFp32;
            }
            compute.config = cc;

            const CoreCoord sender = dev->worker_core_from_logical_core(core_at(0, grid));
            for (std::uint32_t i = 0; i < cores; ++i) {
                const CoreCoord c = core_at(i, grid);
                reader.emplace_runtime_args(
                    c,
                    {args.qkv.buffer(),
                     args.g.buffer(),
                     args.beta.buffer(),
                     args.conv_w.buffer(),
                     args.parts.buffer(),
                     args.state.buffer(),
                     args.conv_state.buffer(),
                     i,
                     i == 0 ? 1U : 0U,
                     static_cast<std::uint32_t>(sender.x),
                     static_cast<std::uint32_t>(sender.y),
                     rect.x0,
                     rect.y0,
                     rect.x1,
                     rect.y1});
                writer.emplace_runtime_args(c, {out.buffer(), args.state.buffer(), args.conv_w.buffer(), i});
            }
            desc.kernels.push_back(std::move(reader));
            desc.kernels.push_back(std::move(writer));
            desc.kernels.push_back(std::move(compute));
            return desc;
        }
    };
    using program_factory_t = std::variant<MultiCore>;

    static const Tensor& out_of(const tensor_args_t& args) {
        TT_FATAL(args.out.has_value(), "gdn_step: the out tensor is missing");
        return *args.out;
    }

    // key_heads and the tensors' specs; never the table values or the buffer addresses.
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        return ttsl::hash::hash_objects_with_default_seed(
            attrs.key_heads,
            args.qkv.tensor_spec(),
            args.g.tensor_spec(),
            args.beta.tensor_spec(),
            args.conv_w.tensor_spec(),
            args.parts.tensor_spec(),
            args.state.tensor_spec(),
            args.conv_state.tensor_spec(),
            out_of(args).tensor_spec());
    }

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    // gdn_step() validates before the launch, with std::invalid_argument.
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&) {}

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return out_of(args).tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return out_of(args);
    }
};

void require(bool ok, const std::string& what) {
    if (!ok) {
        throw std::invalid_argument("gdn_step: " + what);
    }
}

std::string shape_str(const ttnn::Shape& s) {
    std::string r = "[";
    for (std::int32_t i = 0; std::cmp_less(i, s.rank()); ++i) {
        r += (i != 0 ? ", " : "") + std::to_string(s[i]);
    }
    return r + "]";
}

std::string dtype_str(DataType d) {
    switch (d) {
        case DataType::BFLOAT16: return "BFLOAT16";
        case DataType::FLOAT32: return "FLOAT32";
        case DataType::UINT32: return "UINT32";
        default: return "another dtype";
    }
}

void validate(
    const Tensor& qkv,
    const Tensor& g,
    const Tensor& beta,
    const Tensor& conv_w,
    const Tensor& parts,
    const Tensor& state,
    const Tensor& conv_state,
    const Tensor& out,
    int key_heads) {
    struct Named {
        const char* name;
        const Tensor* t;
        std::vector<DataType> dtypes;
        Layout layout;
        bool dram_only;
    };
    const std::vector<Named> tensors = {
        {"qkv", &qkv, {DataType::BFLOAT16, DataType::FLOAT32}, Layout::TILE, false},
        {"g", &g, {DataType::FLOAT32}, Layout::TILE, false},
        {"beta", &beta, {DataType::FLOAT32}, Layout::TILE, false},
        {"conv_w", &conv_w, {DataType::BFLOAT16, DataType::FLOAT32}, Layout::ROW_MAJOR, false},
        {"parts", &parts, {DataType::UINT32}, Layout::ROW_MAJOR, false},
        {"state", &state, {DataType::FLOAT32}, Layout::TILE, true},
        {"conv_state", &conv_state, {DataType::FLOAT32}, Layout::ROW_MAJOR, true},
        {"out", &out, {DataType::BFLOAT16, DataType::FLOAT32}, Layout::TILE, false},
    };
    for (const Named& n : tensors) {
        require(n.t->storage_type() == ttnn::StorageType::DEVICE, std::string(n.name) + " is not on the device");
    }
    for (const Named& n : tensors) {
        const std::string name = n.name;
        require(n.t->device() == qkv.device(), name + " is on another device");
        require(n.t->logical_shape().rank() == 4, name + " " + shape_str(n.t->logical_shape()) + " is not of rank 4");
        bool dtype_ok = false;
        std::string allowed;
        for (const DataType d : n.dtypes) {
            dtype_ok = dtype_ok || n.t->dtype() == d;
            allowed += (allowed.empty() ? "" : " or ") + dtype_str(d);
        }
        require(dtype_ok, name + " is not " + allowed);
        require(
            n.t->layout() == n.layout,
            name + (n.layout == Layout::TILE ? " is not in TILE layout" : " is not in ROW_MAJOR layout"));
        const auto& mc = n.t->memory_config();
        require(mc.memory_layout() == TensorMemoryLayout::INTERLEAVED, name + " is not interleaved");
        require(
            mc.buffer_type() == BufferType::DRAM || (!n.dram_only && mc.buffer_type() == BufferType::L1),
            name + (n.dram_only ? " is not in DRAM" : " is not in DRAM or L1"));
    }
    for (const Named& n : tensors) {
        for (const Named& w : tensors) {
            const std::string a = n.name, b = w.name;
            if (&n != &w && (a == "out" || a == "state" || a == "conv_state")) {
                require(n.t->buffer() != w.t->buffer(), a + " and " + b + " are the same buffer");
            }
        }
    }
    const auto& os = out.logical_shape();
    require(key_heads >= 1, "key_heads " + std::to_string(key_heads) + " is not >= 1");
    require(
        os[0] == 1 && os[1] == 1 && os[2] == 32 && os[3] >= 128 && os[3] % 128 == 0,
        "out " + shape_str(os) + " is not [1, 1, 32, H_v · 128]");
    const std::uint32_t hv = os[3] / 128;
    const auto hk = static_cast<std::uint32_t>(key_heads);
    require(hv % hk == 0, "out's H_v " + std::to_string(hv) + " is not a multiple of key_heads " + std::to_string(hk));
    const std::uint32_t c = ((2 * hk) + hv) * 128;
    const auto check = [](const char* name, const Tensor& t, std::vector<std::uint32_t> want) {
        const auto& s = t.logical_shape();
        bool ok = true;
        std::string w = "[";
        for (std::size_t i = 0; i < 4; ++i) {
            ok = ok && s[static_cast<int>(i)] == want[i];
            w += (i != 0 ? ", " : "") + std::to_string(want[i]);
        }
        require(ok, std::string(name) + " " + shape_str(s) + " is not " + w + "]");
    };
    check("qkv", qkv, {1, 1, 32, c});
    check("g", g, {1, 1, 32, hv});
    check("beta", beta, {1, 1, 32, hv});
    check("conv_w", conv_w, {1, 1, 4, c});
    check("parts", parts, {1, 1, 1, 128});
    const std::uint32_t sets = state.logical_shape()[0];
    require(sets >= 1, "state " + shape_str(state.logical_shape()) + " has no set");
    check("state", state, {sets, hv, 128, 128});
    check("conv_state", conv_state, {1, 1, 3 * sets, c});
    const std::uint64_t l1 =
        qkv.device()->l1_size_per_core() - qkv.device()->allocator()->get_base_allocator_addr(HalMemType::L1);
    const std::uint32_t need = l1_bytes(detail::gdn_max_units(hv, cores_of(qkv)));
    require(
        need <= l1,
        "H_v " + std::to_string(hv) + " needs " + std::to_string(need) + " B of L1 a core, over " + std::to_string(l1));
}

}  // namespace

void gdn_step(
    const Tensor& qkv,
    const Tensor& g,
    const Tensor& beta,
    const Tensor& conv_w,
    const Tensor& parts,
    const Tensor& state,
    const Tensor& conv_state,
    const Tensor& out,
    int key_heads) {
    validate(qkv, g, beta, conv_w, parts, state, conv_state, out, key_heads);
    ttnn::device_operation::launch<GdnStepDeviceOperation>(
        GdnStepDeviceOperation::operation_attributes_t{key_heads},
        GdnStepDeviceOperation::tensor_args_t{qkv, g, beta, conv_w, parts, state, conv_state, out});
}

}  // namespace ttiom::ops
