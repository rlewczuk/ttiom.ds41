// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/qsa_index_list.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>

#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor_utils.hpp>

#include "ops/qsa_index_list/partition.hpp"
#include "ops/qsa_index_list/qsa_index_list_detail.hpp"
#include "ops/qsa_index_list/qsa_index_list_kernel_sources.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::Tensor;

// The NoC alignment the kernel aligns its L1 scratch to: the larger of DRAM's and L1's. Every offset it reads or
// writes at is a multiple of 64 B, which this must divide.
std::uint32_t noc_alignment() { return std::max(hal::get_dram_alignment(), hal::get_l1_alignment()); }

// Core i of the program, in the order the units are dealt (partition.hpp).
CoreCoord core_at(std::uint32_t i, const CoreCoord& grid) { return {i / grid.y, i % grid.y}; }

std::uint32_t picks_width(const Tensor& picks) { return picks.logical_shape()[-1]; }

detail::QsaIndexListPartition partition_of(const Tensor& picks, std::uint32_t chunks) {
    const CoreCoord grid = picks.device()->compute_with_storage_grid_size();
    return detail::qsa_index_list_partition(
        picks.logical_shape()[-2],
        (4 * picks_width(picks)) + 4,
        static_cast<std::uint32_t>(grid.x),
        static_cast<std::uint32_t>(grid.y),
        chunks);
}

// Two slots of kernels/qsa_index_list.cpp: the largest list chunk, the picks prefix and the tails row, each a
// multiple of 64 B.
std::uint32_t scratch_bytes(const detail::QsaIndexListPartition& p, std::uint32_t k) {
    const std::uint32_t chunk_granules = p.bounds[1] - p.bounds[0];  // the first chunk is the largest
    const std::uint32_t slot = (chunk_granules * detail::kQsaIndexListGranule * 4) + (((k * 4) + 63) / 64 * 64) + 64;
    return (2 * slot) + noc_alignment();
}

struct QsaIndexListDeviceOperation {
    struct operation_attributes_t {
        std::uint32_t chunks = 0;  // 0: the default
    };
    struct tensor_args_t {
        const Tensor& picks;
        const Tensor& tails;
        std::optional<Tensor> list;  // preallocated by the caller, written in place
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    // No override_runtime_arguments: the runtime arguments are the buffer addresses, which the descriptor path
    // patches on a cache hit, and first and count, which depend only on R, the grid and C, all in the hash.
    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& out) {
            const detail::QsaIndexListPartition p = partition_of(args.picks, attrs.chunks);
            const CoreCoord grid = args.picks.device()->compute_with_storage_grid_size();
            const CoreRangeSet cores = num_cores_to_corerangeset(p.cores, grid, false);
            Buffer* picks = args.picks.buffer();
            Buffer* tails = args.tails.buffer();
            Buffer* list = out.buffer();

            constexpr std::uint32_t cb_scratch = tt::CBIndex::c_0;
            const std::uint32_t bytes = scratch_bytes(p, picks_width(args.picks));
            ProgramDescriptor desc;
            // Raw bytes, never touched by an unpacker or packer: the CB format only sizes the page.
            desc.cbs.push_back(CBDescriptor{
                .total_size = bytes,
                .core_ranges = cores,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = static_cast<std::uint8_t>(cb_scratch),
                    .data_format = tt::DataFormat::UInt32,
                    .page_size = bytes,
                    .tile = std::nullopt,
                    .face_geometry = std::nullopt}}},
                .remote_format_descriptors = {},
            });

            KernelDescriptor k;
            k.kernel_source = qsa_index_list_kernels::qsa_index_list;
            k.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            k.core_ranges = cores;
            k.compile_time_args = {cb_scratch, noc_alignment(), p.chunks, picks_width(args.picks)};
            TensorAccessorArgs(*picks).append_to(k.compile_time_args);
            TensorAccessorArgs(*tails).append_to(k.compile_time_args);
            TensorAccessorArgs(*list).append_to(k.compile_time_args);
            k.config = ReaderConfigDescriptor{};
            for (std::uint32_t i = 0; i < p.cores; ++i) {
                k.emplace_runtime_args(core_at(i, grid), {picks, tails, list, p.first[i], p.count[i]});
            }
            desc.kernels.push_back(std::move(k));
            return desc;
        }
    };
    using program_factory_t = std::variant<MultiCore>;

    static const Tensor& list_of(const tensor_args_t& args) {
        TT_FATAL(args.list.has_value(), "qsa_index_list: the list tensor is missing");
        return *args.list;
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        return ttsl::hash::hash_objects_with_default_seed(
            attrs.chunks, args.picks.tensor_spec(), args.tails.tensor_spec(), list_of(args).tensor_spec());
    }

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    // qsa_index_list() validates before the launch, with std::invalid_argument.
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&) {}

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return list_of(args).tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return list_of(args);
    }
};

void require(bool ok, const std::string& what) {
    if (!ok) {
        throw std::invalid_argument("qsa_index_list: " + what);
    }
}

void validate(const Tensor& picks, const Tensor& tails, const Tensor& list, std::uint32_t chunks) {
    struct Named {
        const char* name;
        const Tensor* t;
    };
    const Named inputs[] = {{"picks", &picks}, {"tails", &tails}};
    for (const Named& n : inputs) {
        require(n.t->storage_type() == ttnn::StorageType::DEVICE, std::string(n.name) + " is not on the device");
    }
    require(list.storage_type() == ttnn::StorageType::DEVICE, "list is not on the device");
    // Before the shapes, so that an aliased list is reported as such.
    for (const Named& n : inputs) {
        require(n.t->buffer() != list.buffer(), std::string("list and ") + n.name + " are the same buffer");
    }
    const auto& ps = picks.logical_shape();
    require(ps.rank() == 4 && ps[0] == 1 && ps[1] == 1, "picks is not [1, 1, R, K]");
    const std::uint32_t rows = ps[2], k = ps[3];
    require(rows >= 1, "picks has 0 rows");
    require(
        k >= 1 && k <= qsa_index_list_max_picks,
        "picks has K = " + std::to_string(k) + ", outside 1 .. " + std::to_string(qsa_index_list_max_picks));
    const Named all[] = {{"picks", &picks}, {"tails", &tails}, {"list", &list}};
    const std::uint32_t widths[] = {k, 2, (4 * k) + 4};
    for (std::size_t i = 0; i < std::size(all); ++i) {
        const std::string n = all[i].name;
        const Tensor& t = *all[i].t;
        const auto& s = t.logical_shape();
        require(
            s.rank() == 4 && s[0] == 1 && s[1] == 1 && s[3] == widths[i],
            n + " is not [1, 1, R, " + std::to_string(widths[i]) + "]");
        require(s[2] == rows, n + " has " + std::to_string(s[2]) + " rows, picks " + std::to_string(rows));
        require(t.dtype() == DataType::UINT32, n + " is not UINT32");
        require(t.layout() == Layout::ROW_MAJOR, n + " is not in ROW_MAJOR layout");
        require(t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED, n + " is not interleaved");
        const BufferType type = t.memory_config().buffer_type();
        require(type == BufferType::DRAM || type == BufferType::L1, n + " is not in DRAM or L1");
        require(t.device() == picks.device(), n + " is on another device");
    }
    require(64 % noc_alignment() == 0, "the NoC alignment is over 64 B");
    partition_of(picks, chunks);  // the chunk override
}

}  // namespace

void detail::qsa_index_list(
    const ttnn::Tensor& picks, const ttnn::Tensor& tails, const ttnn::Tensor& list, std::uint32_t chunks) {
    validate(picks, tails, list, chunks);
    ttnn::device_operation::launch<QsaIndexListDeviceOperation>(
        QsaIndexListDeviceOperation::operation_attributes_t{chunks},
        QsaIndexListDeviceOperation::tensor_args_t{picks, tails, list});
}

void qsa_index_list(const ttnn::Tensor& picks, const ttnn::Tensor& tails, const ttnn::Tensor& list) {
    detail::qsa_index_list(picks, tails, list, 0);
}

}  // namespace ttiom::ops
