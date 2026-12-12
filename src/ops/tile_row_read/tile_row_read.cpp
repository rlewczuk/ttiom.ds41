// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/tile_row_read.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor_utils.hpp>

#include "ops/tile_row_read/tile_row_read_kernel_sources.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::Tensor;

constexpr std::uint32_t tile_side = 32;
constexpr std::uint32_t fp32_tile_bytes = 4096;
constexpr std::uint32_t column_bytes = 128;  // one row of a tile: two 64-byte face-row pieces
// Rows in flight per core (kernels/tile_row_read.cpp).
constexpr std::uint32_t slots = 4;
// The dense path's most tiles per chunk (kernels/tile_row_read.cpp).
constexpr std::uint32_t max_chunk_tiles = 32;
// The CB bytes per core the op allows itself, leaving most of L1 to L1 tensors.
constexpr std::size_t l1_scratch_budget = std::size_t{512} * 1024;

// The NoC alignment the kernel aligns its L1 scratch to: the larger of DRAM's and L1's.
std::uint32_t noc_alignment() { return std::max(hal::get_dram_alignment(), hal::get_l1_alignment()); }

std::size_t round_up(std::size_t n, std::size_t a) { return (n + a - 1) / a * a; }

// Core i of the program, in the order tile columns are dealt to cores (as row_write).
CoreCoord core_at(std::uint32_t i, const CoreCoord& grid) { return {i / grid.y, i % grid.y}; }

std::uint32_t row_tiles(const Tensor& src) { return src.logical_shape()[-1] / tile_side; }

// The cores split_work_to_cores uses for the W / 32 tile columns, and the most columns one of them gets.
std::uint32_t cores_used(const Tensor& src) {
    const CoreCoord grid = src.device()->compute_with_storage_grid_size();
    return std::min<std::uint32_t>(row_tiles(src), grid.x * grid.y);
}
std::uint32_t max_columns_per_core(const Tensor& src) {
    const std::uint32_t n = cores_used(src);
    return (row_tiles(src) + n - 1) / n;
}

// The one scratch CB of a core: all row ids, rounded up to the alignment of `rows`; `slots` row slots of the core's
// columns. Each part starts aligned, so the CB gets `align` more bytes.
struct Scratch {
    std::size_t ids, slot, chunk_tiles, total;
};
Scratch scratch(const Tensor& src, const Tensor& rows) {
    const std::size_t align = noc_alignment();
    Scratch s{
        .ids = round_up(round_up(std::size_t{rows.logical_shape()[-1]} * 4, rows.buffer()->alignment()), align),
        .slot = round_up(std::size_t{max_columns_per_core(src)} * column_bytes, align),
        .chunk_tiles = 0,
        .total = 0};
    // The dense path: two buffers of chunk_tiles tiles and 32 row slices of chunk_tiles columns, in the room the
    // ids and the row slots leave (at least one tile).
    const std::size_t per_tile = 2 * fp32_tile_bytes + tile_side * column_bytes;
    const std::size_t room = l1_scratch_budget - std::min(l1_scratch_budget, s.ids + align);
    s.chunk_tiles = std::min<std::size_t>({std::size_t{max_chunk_tiles}, max_columns_per_core(src), room / per_tile});
    s.total = s.ids + std::max(slots * s.slot, std::max<std::size_t>(s.chunk_tiles, 1) * per_tile) + align;
    return s;
}

// The tile columns [start, start + count) of each core, in the order the program uses.
struct CoreWork {
    CoreCoord core;
    std::uint32_t start = 0;
    std::uint32_t count = 0;
};
struct WorkSplit {
    CoreRangeSet cores;
    std::vector<CoreWork> work;
};
WorkSplit split(const Tensor& src) {
    const CoreCoord grid = src.device()->compute_with_storage_grid_size();
    const auto [num_cores, cores, group1, group2, per_core1, per_core2] = split_work_to_cores(grid, row_tiles(src));
    WorkSplit s{.cores = cores, .work = {}};
    for (std::uint32_t i = 0, done = 0; i < num_cores; ++i) {
        const CoreCoord core = core_at(i, grid);
        const std::uint32_t n = group1.contains(core) ? per_core1 : per_core2;
        s.work.push_back({core, done, n});
        done += n;
    }
    return s;
}

struct TileRowReadDeviceOperation {
    struct operation_attributes_t {
        std::uint32_t row_offset = 0;
    };
    struct tensor_args_t {
        const Tensor& src;
        const Tensor& rows;
        std::optional<Tensor> dst;  // preallocated by the caller, written in place
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& out) {
            Buffer* src = args.src.buffer();
            Buffer* rows = args.rows.buffer();
            Buffer* dst = out.buffer();
            const WorkSplit w = split(args.src);
            const Scratch s = scratch(args.src, args.rows);  // fits L1: validated

            constexpr std::uint32_t cb_scratch = tt::CBIndex::c_0;
            ProgramDescriptor desc;
            // Raw bytes, never touched by an unpacker or packer: the CB format only sizes the page.
            desc.cbs.push_back(CBDescriptor{
                .total_size = static_cast<std::uint32_t>(s.total),
                .core_ranges = w.cores,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = static_cast<std::uint8_t>(cb_scratch),
                    .data_format = tt::DataFormat::UInt32,
                    .page_size = static_cast<std::uint32_t>(s.total),
                    .tile = std::nullopt,
                    .face_geometry = std::nullopt}}},
                .remote_format_descriptors = {},
            });

            KernelDescriptor k;
            k.kernel_source = tile_row_read_kernels::tile_row_read;
            k.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            k.core_ranges = w.cores;
            k.compile_time_args = {
                cb_scratch,
                noc_alignment(),
                static_cast<std::uint32_t>(s.ids),
                rows->alignment(),
                args.src.logical_shape()[-2],
                out.logical_shape()[-2],
                row_tiles(args.src),
                slots,
                static_cast<std::uint32_t>(s.slot),
                tile_row_read_dense_rows,
                static_cast<std::uint32_t>(s.chunk_tiles),
                fp32_tile_bytes};
            TensorAccessorArgs(*rows).append_to(k.compile_time_args);
            TensorAccessorArgs(*src).append_to(k.compile_time_args);
            TensorAccessorArgs(*dst).append_to(k.compile_time_args);
            k.config = ReaderConfigDescriptor{};
            for (const CoreWork& c : w.work) {
                k.emplace_runtime_args(c.core, {src, rows, dst, c.start, c.count, attrs.row_offset});
            }
            desc.kernels.push_back(std::move(k));
            return desc;
        }

        // On a cache hit: the addresses and row_offset of every core, since row_offset is out of the hash and the
        // descriptor fast path would patch only the addresses. start and count depend only on W, which is in the
        // hash.
        static void override_runtime_arguments(
            Program& program,
            const operation_attributes_t& attrs,
            const tensor_args_t& args,
            tensor_return_value_t& out,
            const std::optional<ttnn::MeshCoordinate>&) {
            const std::uint32_t src = args.src.buffer()->address();
            const std::uint32_t rows = args.rows.buffer()->address();
            const std::uint32_t dst = out.buffer()->address();
            const CoreCoord grid = args.src.device()->compute_with_storage_grid_size();
            for (std::uint32_t i = 0, n = cores_used(args.src); i < n; ++i) {
                auto& a = GetRuntimeArgs(program, 0, core_at(i, grid));  // the one kernel
                a[0] = src;
                a[1] = rows;
                a[2] = dst;
                a[5] = attrs.row_offset;
            }
        }
    };
    using program_factory_t = std::variant<MultiCore>;

    static const Tensor& dst_of(const tensor_args_t& args) {
        TT_FATAL(args.dst.has_value(), "read_tile_rows: the dst tensor is missing");
        return *args.dst;
    }

    // row_offset stays out, so that calls at every offset share one program.
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t& args) {
        return ttsl::hash::hash_objects_with_default_seed(
            args.src.tensor_spec(), args.rows.tensor_spec(), dst_of(args).tensor_spec());
    }

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    // Runs on every call: there is no validate_on_program_cache_hit. Host tensors are refused by the framework
    // before this.
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t& args) {
        const Tensor& src = args.src;
        const Tensor& rows = args.rows;
        const Tensor& dst = dst_of(args);
        for (const auto& [name, t] : {std::pair{"src", &src}, std::pair{"rows", &rows}, std::pair{"dst", &dst}}) {
            TT_FATAL(
                t->memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
                "read_tile_rows: {} is not interleaved",
                name);
        }
        TT_FATAL(src.layout() == Layout::TILE, "read_tile_rows: src is not in TILE layout");
        TT_FATAL(dst.layout() == Layout::ROW_MAJOR, "read_tile_rows: dst is not in ROW_MAJOR layout");
        TT_FATAL(rows.layout() == Layout::ROW_MAJOR, "read_tile_rows: rows is not in ROW_MAJOR layout");
        TT_FATAL(src.dtype() == DataType::FLOAT32, "read_tile_rows: src is {}, not FLOAT32", src.dtype());
        TT_FATAL(dst.dtype() == src.dtype(), "read_tile_rows: dst is {}, src is {}", dst.dtype(), src.dtype());
        TT_FATAL(rows.dtype() == DataType::UINT32, "read_tile_rows: rows is {}, not UINT32", rows.dtype());
        const Tile tile = src.tensor_spec().tile();
        TT_FATAL(
            tile.get_height() == tile_side && tile.get_width() == tile_side && tile.get_face_shape()[0] == 16 &&
                tile.get_face_shape()[1] == 16 && src.buffer()->page_size() == fp32_tile_bytes,
            "read_tile_rows: src's tiles are not 32 x 32 fp32 tiles of 16 x 16 faces");
        const auto& s = src.logical_shape();
        const auto& d = dst.logical_shape();
        TT_FATAL(
            s.rank() == 4 && s[0] == 1 && s[1] == 1 && s[2] >= tile_side && s[2] % tile_side == 0 &&
                s[3] >= tile_side && s[3] % tile_side == 0,
            "read_tile_rows: src has shape {}, not [1, 1, R, W] with R and W positive multiples of 32",
            s);
        TT_FATAL(
            d.rank() == 4 && d[0] == 1 && d[1] == 1 && d[2] >= 1 && d[3] == s[3],
            "read_tile_rows: dst has shape {}, not [1, 1, T, {}] with T >= 1",
            d,
            s[3]);
        TT_FATAL(
            rows.logical_shape().rank() == 1 && rows.logical_shape()[0] == s[2],
            "read_tile_rows: rows has shape {}, not [{}]",
            rows.logical_shape(),
            s[2]);
        TT_FATAL(src.memory_config().buffer_type() == BufferType::DRAM, "read_tile_rows: src is not in DRAM");
        TT_FATAL(dst.memory_config().buffer_type() == BufferType::DRAM, "read_tile_rows: dst is not in DRAM");
        TT_FATAL(
            src.device() == rows.device() && src.device() == dst.device(),
            "read_tile_rows: the tensors are on two devices");
        const Scratch need = scratch(src, rows);
        TT_FATAL(
            need.total <= l1_scratch_budget && need.chunk_tiles >= 1,
            "read_tile_rows: L1 scratch of {} bytes per core ({} row ids, {} row slots of {} bytes, the dense path's "
            "{} tiles) is over {} bytes",
            need.total,
            s[2],
            slots,
            need.slot,
            need.chunk_tiles,
            l1_scratch_budget);
    }

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return dst_of(args).tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return dst_of(args);
    }
};

}  // namespace

void read_tile_rows(
    const ttnn::Tensor& src, const ttnn::Tensor& rows, const ttnn::Tensor& dst, std::uint32_t row_offset) {
    ttnn::device_operation::launch<TileRowReadDeviceOperation>(
        TileRowReadDeviceOperation::operation_attributes_t{row_offset},
        TileRowReadDeviceOperation::tensor_args_t{src, rows, dst});
}

}  // namespace ttiom::ops
