// SPDX-License-Identifier: Apache-2.0

// qsa_attention's program: the deal and combine of partition.hpp; kernels/dataflow.cpp (both data-movement RISCs, by
// role) and kernels/compute.cpp. Every core runs all three kernels over its own task list; a record waits in its
// core's pool of Q slots until the core of its parent node pulls it.

#include "ttiom/ops/qsa_attention.hpp"

#include <algorithm>
#include <bit>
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
#include <tt-metalium/work_split.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor_utils.hpp>

#include "ops/qsa_attention/partition.hpp"
#include "ops/qsa_attention/qsa_attention_detail.hpp"
#include "ops/qsa_attention/qsa_attention_kernel_sources.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::Tensor;

constexpr std::uint32_t kTile = 32;
constexpr std::uint32_t kQHeads = 16;
constexpr std::uint32_t kKvHeads = 2;
constexpr std::uint32_t kHeadDim = 256;
constexpr std::uint32_t kDt = kHeadDim / kTile;
constexpr std::uint32_t kF32Tile = 4096;
constexpr std::uint32_t kPartTiles = 10;  // m, l, o 0 .. 7
constexpr std::uint32_t kRecordBytes = 4 * kF32Tile;
// dataflow.cpp's scratch layout, passed to it as compile-time args (it checks them against its uses).
constexpr std::uint32_t kWindow = 16;          // slots whose lists are read at once
constexpr std::uint32_t kBounceBytes = 73728;  // one chunk of runs' BFP8_b source tiles (8 runs x 8 d tiles x 1,088 B)
constexpr std::uint32_t kStageBytes = 16384;
constexpr std::uint32_t kExpBounce = 32 * 64;       // a chunk's staged exponent blocks, per role
constexpr std::uint64_t kStageBudget = 768 * 1024;  // the most L1 a core gives the K/V stage
constexpr std::uint32_t kDramBanks = 8;             // the kernels address d tile t of K, V and out in bank t

std::uint32_t ceil64(std::uint32_t x) { return (x + 63) & ~63U; }

// The CB ids, shared by the three kernels through their compile-time args.
enum Cb : std::uint32_t {
    cb_ctrl = 0,
    cb_task,
    cb_q,
    cb_mask,
    cb_k,
    cb_v,
    cb_scaler,
    cb_s,
    cb_sr,
    cb_m,
    cb_p,
    cb_part,
    cb_min,
    cb_acc,
    cb_node,
    cb_out,
    cb_scratch0,
    cb_scratch1,
    cb_pool,
    cb_stack,
    cb_first,
    cb_kvstage,
    cb_vjob,
    cb_lfirst,
    cb_lmin,
};

// One call's shapes and sizes.
struct Plan {
    std::uint32_t rows = 0, list_len = 0, seq = 0;
    bool q_fp32 = false, kv_bfp8 = false;
    std::uint32_t list_page = 0;
    detail::QsaPartition part{};
    std::uint32_t top_level = 0;  // D(J)
    std::uint32_t task_bytes = 0;
    detail::QsaStage stage{};
};

// The stage CB: dataflow.cpp's mailbox (16 B a RISC), the window, then the stage (+64: the kernels align the base).
std::uint32_t stage_cb_bytes(const Plan& p) {
    return p.stage.enabled() ? ceil64(32 * p.part.cores) + 64 + p.stage.bytes() + 64 : 64;
}

struct CbSize {
    Cb id;
    tt::DataFormat format;
    std::uint32_t page, pages;
};

std::vector<CbSize> cb_sizes(const Plan& p) {
    using F = tt::DataFormat;
    const F qf = p.q_fp32 ? F::Float32 : F::Float16_b;
    const F kvf = p.kv_bfp8 ? F::Bfp8_b : F::Float16_b;
    const std::uint32_t qt = tt::tile_size(qf), kt = tt::tile_size(kvf);
    const std::uint32_t chunks = p.part.piece_entries / kTile;
    const std::uint32_t list_bytes = ceil64(((p.part.piece_entries + 1) * 4) + 63);
    const std::uint32_t q = p.part.pool_depth;
    return {
        {cb_ctrl, F::UInt32, 64, 32},  // deep, so the reader runs ahead of the compute
        {cb_task, F::UInt32, 64, 32},
        {cb_q, qf, qt, kDt},
        {cb_mask, F::Float32, kF32Tile, 2},
        {cb_k, kvf, kt, std::max<std::uint32_t>(chunks, 2) * kDt},
        {cb_v, kvf, kt, 2 * std::max<std::uint32_t>(chunks, 2) * kDt},  // the next piece's V beside this one's
        {cb_scaler, F::Float16_b, tt::tile_size(F::Float16_b), 1},
        {cb_s, F::Float32, kF32Tile, chunks},
        {cb_sr, F::Float32, kF32Tile, chunks},
        {cb_m, F::Float32, kF32Tile, 1},
        {cb_p, qf, qt, chunks},
        {cb_part, F::Float32, kF32Tile, kPartTiles},
        {cb_min, F::Float32, kF32Tile, 8},  // two records, so the next pull overlaps a fold
        {cb_acc, F::Float32, kF32Tile, 8},
        {cb_node, F::Float32, kF32Tile, 4},
        {cb_out, qf, qt, 2},
        // Raw L1, laid out by dataflow.cpp (+64: the kernels align the base).
        {cb_scratch0, F::UInt32, ((kWindow + 1) * list_bytes) + kBounceBytes + kExpBounce + 64, 1},
        {cb_scratch1, F::UInt32, kBounceBytes + kStageBytes + 64 + kExpBounce + 64, 1},
        {cb_pool, F::UInt32, ceil64(16 * q) + (q * kRecordBytes) + 64, 1},
        {cb_stack, F::UInt32, (std::max<std::uint32_t>(p.part.unit_level, 1) * kRecordBytes) + 64, 1},
        {cb_first, F::Float32, kF32Tile, 8},
        {cb_kvstage, F::UInt32, stage_cb_bytes(p), 1},
        {cb_vjob, F::UInt32, p.task_bytes, 3},
        {cb_lfirst, F::Float32, kF32Tile, 8},
        {cb_lmin, F::Float32, kF32Tile, 8},
    };
}

std::uint64_t l1_bytes(const Plan& p) {
    std::uint64_t total = 0;
    for (const CbSize& c : cb_sizes(p)) {
        total += std::uint64_t{c.page} * c.pages;
    }
    return total;
}

// L1 a core has for the CBs now: from the allocator's base (where the CBs start) to the lowest L1 buffer allocated
// on the compute cores (any caller's, and this call's q, list and out when in L1), or to the top of the L1 banks when
// there is none. tt-metal refuses at enqueue a program whose CBs end above that address.
std::uint64_t l1_free(const Tensor& q) {
    auto* dev = q.device();
    const std::uint64_t base = dev->allocator()->get_base_allocator_addr(HalMemType::L1);
    const std::uint64_t top =
        dev->lowest_occupied_compute_l1_address().value_or(base + dev->allocator()->get_bank_size(BufferType::L1));
    return top > base ? top - base : 0;
}

// plan_of's l1 for a program whose stage slots were resolved before the launch (validate): no L1 bound beyond them.
constexpr std::uint64_t kSlotsResolved = ~std::uint64_t{0};

// The stage gets at most stage_slots slots and what l1 (l1_free's bytes) has left after the other CBs.
Plan plan_of(
    const Tensor& q,
    const Tensor& k,
    const Tensor& list,
    std::uint32_t piece,
    std::uint32_t fan_in,
    std::uint32_t stage_slots,
    std::uint64_t l1) {
    Plan p;
    p.rows = q.logical_shape()[2];
    p.list_len = list.logical_shape()[3];
    p.seq = k.logical_shape()[2];
    p.q_fp32 = q.dtype() == DataType::FLOAT32;
    p.kv_bfp8 = k.dtype() == DataType::BFLOAT8_B;
    p.list_page = static_cast<std::uint32_t>(list.buffer()->aligned_page_size());
    const CoreCoord grid = q.device()->compute_with_storage_grid_size();
    p.part = detail::qsa_partition(
        p.rows, p.list_len, piece, fan_in, static_cast<std::uint32_t>(grid.x), static_cast<std::uint32_t>(grid.y));
    p.top_level = detail::qsa_tree_depth(p.part.pieces_per_row, fan_in);
    p.task_bytes = 64 + ceil64(piece * 4);
    // The stage takes what l1 has left after the other CBs (and its mailbox), at most kStageBudget.
    const std::uint64_t used = l1_bytes(p) + ceil64(32 * p.part.cores) + 64 + 64;
    const std::uint64_t budget = std::min(kStageBudget, l1 > used ? l1 - used : 0);
    p.stage = detail::qsa_stage(p.part, std::uint64_t{k.logical_shape()[0]} * p.seq, p.kv_bfp8, budget, stage_slots);
    return p;
}

struct QsaAttentionDeviceOperation {
    struct operation_attributes_t {
        float scale = 0.0F;
        std::uint32_t piece = 0;
        std::uint32_t fan_in = 0;
        std::uint32_t stage_slots = 0;  // resolved by validate from the L1 free at the call: the program's stage
    };
    struct tensor_args_t {
        const Tensor& q;
        const Tensor& k;
        const Tensor& v;
        const Tensor& list;
        std::optional<Tensor> out;  // preallocated by the caller, written in place
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& out) {
            const Plan p =
                plan_of(args.q, args.k, args.list, attrs.piece, attrs.fan_in, attrs.stage_slots, kSlotsResolved);
            auto* dev = args.q.device();
            const std::uint32_t cores = p.part.cores;
            std::vector<std::uint32_t> xy;
            for (std::uint32_t i = 0; i < cores; ++i) {
                const CoreCoord v = dev->worker_core_from_logical_core({p.part.core_x(i), p.part.core_y(i)});
                xy.push_back(static_cast<std::uint32_t>(v.x) | (static_cast<std::uint32_t>(v.y) << 16));
            }
            // Cores 0 .. cores-1 column-major (QsaPartition::core_x/core_y: x = i / grid_y, y = i % grid_y) as merged
            // ranges: the full columns plus one partial column, one CoreRange on the whole grid. CB, semaphore and
            // kernel configs then go out as multicasts, not one unicast a core (OP-LAUNCH-CORE-RANGES). Runtime args
            // and xy stay per core.
            const CoreRangeSet all =
                num_cores_to_corerangeset(cores, dev->compute_with_storage_grid_size(), /*row_wise=*/false);

            ProgramDescriptor desc;
            for (const CbSize& c : cb_sizes(p)) {
                desc.cbs.push_back(CBDescriptor{
                    .total_size = c.page * c.pages,
                    .core_ranges = all,
                    .format_descriptors = {{CBFormatDescriptor{
                        .buffer_index = static_cast<std::uint8_t>(c.id),
                        .data_format = c.format,
                        .page_size = c.page,
                        .tile = std::nullopt,
                        .face_geometry = std::nullopt}}},
                    .remote_format_descriptors = {},
                });
            }
            constexpr std::uint32_t sem_published = 0, sem_written = 1, sem_count = 2, sem_window = 3, sem_staged = 4,
                                    sem_go = 5;
            for (const std::uint32_t id : {sem_published, sem_written, sem_count, sem_window, sem_staged, sem_go}) {
                desc.semaphores.push_back(SemaphoreDescriptor{.id = id, .core_ranges = all, .initial_value = 0});
            }

            const auto kernel = [&](const char* source) {
                KernelDescriptor k;
                k.kernel_source = source;
                k.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
                k.core_ranges = all;
                return k;
            };
            const auto dataflow = [&](std::uint32_t role) {
                KernelDescriptor k = kernel(qsa_attention_kernels::dataflow);
                k.compile_time_args = {
                    role,
                    p.rows,
                    p.list_len,
                    p.part.piece_entries,
                    p.part.fan_in,
                    p.part.unit_level,
                    p.part.unit_pieces,
                    p.part.slots_per_row,
                    cores,
                    p.part.pool_depth,
                    p.top_level,
                    p.seq,
                    p.kv_bfp8 ? 1U : 0U,
                    p.q_fp32 ? 1U : 0U,
                    cb_ctrl,
                    cb_task,
                    cb_q,
                    cb_mask,
                    cb_k,
                    cb_v,
                    cb_scaler,
                    cb_part,
                    cb_min,
                    cb_node,
                    cb_out,
                    role == 0 ? cb_scratch0 : cb_scratch1,
                    cb_pool,
                    cb_stack,
                    sem_published,
                    sem_written,
                    p.list_page,
                    cb_first,
                    kWindow,
                    kBounceBytes,
                    kStageBytes,
                    p.stage.enabled() ? 1U : 0U,
                    p.stage.slots,
                    cb_kvstage,
                    sem_count,
                    sem_window,
                    sem_staged,
                    sem_go,
                    cb_vjob,
                    cb_lfirst,
                    cb_lmin};
                TensorAccessorArgs(*args.q.buffer()).append_to(k.compile_time_args);
                TensorAccessorArgs(*args.k.buffer()).append_to(k.compile_time_args);
                TensorAccessorArgs(*args.v.buffer()).append_to(k.compile_time_args);
                TensorAccessorArgs(*args.list.buffer()).append_to(k.compile_time_args);
                TensorAccessorArgs(*out.buffer()).append_to(k.compile_time_args);
                k.common_runtime_args = xy;
                if (role == 0) {
                    k.config = ReaderConfigDescriptor{};
                } else {
                    k.config = WriterConfigDescriptor{};
                }
                for (std::uint32_t i = 0; i < cores; ++i) {
                    k.emplace_runtime_args(
                        CoreCoord{p.part.core_x(i), p.part.core_y(i)},
                        {args.q.buffer(), args.k.buffer(), args.v.buffer(), args.list.buffer(), out.buffer(), i});
                }
                return k;
            };

            KernelDescriptor compute = kernel(qsa_attention_kernels::compute);
            compute.compile_time_args = {
                cb_ctrl,
                cb_q,
                cb_mask,
                cb_k,
                cb_v,
                cb_scaler,
                cb_s,
                cb_sr,
                cb_m,
                cb_p,
                cb_part,
                cb_min,
                cb_acc,
                cb_node,
                cb_out,
                std::bit_cast<std::uint32_t>(attrs.scale),
                p.q_fp32 ? 1U : 0U,
                cb_first,
                p.part.piece_entries / kTile,
                cb_lfirst,
                cb_lmin};
            ComputeConfigDescriptor cc{
                .math_fidelity = MathFidelity::HiFi4,
                .fp32_dest_acc_en = true,
                .dst_full_sync_en = true,  // 8 fp32 tiles: a piece's chunks, its o, a fold's operands
                .unpack_to_dest_mode = {},
                .math_approx_mode = false};
            cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
            // Exact copies to Dest; cb_sr and cb_p feed the FPU (row max, row sum, p · v) and stay Default, and so does
            // cb_mask (0 and -inf, exact through srcA): unpacked straight to Dest tile 4, 5 or 7 before the q · Kᵀ
            // matmuls, its chunk's scores came out wrong (P = 256, n = 129).
            for (const Cb c : {cb_s, cb_m, cb_min, cb_first, cb_acc, cb_lfirst, cb_lmin}) {
                cc.unpack_to_dest_mode[c] = UnpackToDestMode::UnpackToDestFp32;
            }
            compute.config = cc;

            desc.kernels.push_back(dataflow(0));
            desc.kernels.push_back(dataflow(1));
            desc.kernels.push_back(std::move(compute));
            return desc;
        }
    };
    using program_factory_t = std::variant<MultiCore>;

    static const Tensor& out_of(const tensor_args_t& args) {
        TT_FATAL(args.out.has_value(), "qsa_attention: the out tensor is missing");
        return *args.out;
    }

    // The key: scale, P, F, the stage's slots and the tensors' specs (shapes, dtypes, layouts, memory); never the
    // lists or addresses. The slots come from the L1 free at the call, so a call under other L1 buffers that leave
    // fewer slots gets its own program, and a cache hit has the CBs validate checked.
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        return ttsl::hash::hash_objects_with_default_seed(
            std::bit_cast<std::uint32_t>(attrs.scale),
            attrs.piece,
            attrs.fan_in,
            attrs.stage_slots,
            args.q.tensor_spec(),
            args.k.tensor_spec(),
            args.v.tensor_spec(),
            args.list.tensor_spec(),
            out_of(args).tensor_spec());
    }

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    // qsa_attention() validates before the launch, with std::invalid_argument.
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
        throw std::invalid_argument("qsa_attention: " + what);
    }
}

std::string shape_str(const ttnn::Shape& s) {
    std::string r = "[";
    for (std::int32_t i = 0; std::cmp_less(i, s.rank()); ++i) {
        r += (i != 0 ? ", " : "") + std::to_string(s[i]);
    }
    return r + "]";
}

// Throws std::invalid_argument for an invalid call; else the stage's slots, as the L1 free now allows.
std::uint32_t validate(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& list,
    const Tensor& out,
    std::uint32_t piece,
    std::uint32_t fan_in,
    std::uint32_t stage_slots) {
    require(
        piece > 0 && piece % kTile == 0 && piece <= detail::kQsaMaxPieceEntries,
        "piece entries P = " + std::to_string(piece) + " is not a multiple of 32 in [32, 256]");
    require(fan_in >= 2 && fan_in <= 16, "combine fan-in F = " + std::to_string(fan_in) + " is not in [2, 16]");
    struct Named {
        const char* name;
        const Tensor* t;
    };
    const Named tensors[] = {{"q", &q}, {"k", &k}, {"v", &v}, {"list", &list}, {"out", &out}};
    for (const Named& n : tensors) {
        require(n.t->storage_type() == ttnn::StorageType::DEVICE, std::string(n.name) + " is not on the device");
    }
    for (const Named& n : tensors) {
        const std::string name = n.name;
        require(n.t->device() == q.device(), name + " is on another device");
        if (name != "out") {
            require(n.t->buffer() != out.buffer(), "out and " + name + " are the same buffer");
        }
        require(n.t->logical_shape().rank() == 4, name + " is not of rank 4");
        require(n.t->memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED, name + " is not interleaved");
        const BufferType mem = n.t->memory_config().buffer_type();
        if (name == "k" || name == "v") {
            require(mem == BufferType::DRAM, name + " is not in DRAM");
        } else {
            require(mem == BufferType::DRAM || mem == BufferType::L1, name + " is not in DRAM or L1");
        }
    }
    const auto& qs = q.logical_shape();
    const auto& ks = k.logical_shape();
    const auto& ls = list.logical_shape();
    const auto& os = out.logical_shape();
    require(q.dtype() == DataType::BFLOAT16 || q.dtype() == DataType::FLOAT32, "q is not BFLOAT16 or FLOAT32");
    require(q.layout() == Layout::TILE, "q is not in TILE layout");
    const std::uint32_t rows = qs[2];
    require(
        qs[0] == 1 && qs[1] == kQHeads && qs[3] == kHeadDim && rows > 0 && rows % kTile == 0,
        "q " + shape_str(qs) + " is not [1, 16, R, 256] with R a positive multiple of 32");
    for (const Named& n : {Named{"k", &k}, Named{"v", &v}}) {
        const std::string name = n.name;
        require(
            n.t->dtype() == DataType::BFLOAT8_B || n.t->dtype() == DataType::BFLOAT16,
            name + " is not BFLOAT8_B or BFLOAT16");
        require(n.t->layout() == Layout::TILE, name + " is not in TILE layout");
    }
    require(
        ks[0] >= 1 && ks[1] == kKvHeads && ks[2] > 0 && ks[2] % kTile == 0 && ks[3] == kHeadDim,
        "k " + shape_str(ks) + " is not [U, 2, S, 256] with S a positive multiple of 32");
    require(std::uint64_t{ks[0]} * ks[2] < 0xFFFF'FFFFULL, "k " + shape_str(ks) + ": U · S is not below 2^32 - 1");
    require(v.logical_shape() == ks, "v " + shape_str(v.logical_shape()) + " is not k's " + shape_str(ks));
    require(v.dtype() == k.dtype(), "v's dtype is not k's");
    require(list.dtype() == DataType::UINT32, "list is not UINT32");
    require(list.layout() == Layout::ROW_MAJOR, "list is not in ROW_MAJOR layout");
    require(
        ls[0] == 1 && ls[1] == 1 && ls[2] == rows && ls[3] >= 1,
        "list " + shape_str(ls) + " is not [1, 1, R, L] for q " + shape_str(qs));
    require(out.dtype() == q.dtype(), "out's dtype is not q's");
    require(out.layout() == Layout::TILE, "out is not in TILE layout");
    require(
        os[0] == 1 && os[1] == 1 && os[2] == rows && os[3] == kQHeads * kHeadDim,
        "out " + shape_str(os) + " is not [1, 1, R, 4096] for q " + shape_str(qs));
    require(
        q.device()->allocator()->get_num_banks(BufferType::DRAM) == kDramBanks,
        "the device has " + std::to_string(q.device()->allocator()->get_num_banks(BufferType::DRAM)) +
            " DRAM banks, not 8");
    const std::uint64_t l1 = l1_free(q);
    const Plan p = plan_of(q, k, list, piece, fan_in, stage_slots, l1);
    require(
        l1_bytes(p) <= l1,
        "list " + shape_str(ls) + ": L needs a pool of " + std::to_string(p.part.pool_depth) + " partials, " +
            std::to_string(l1_bytes(p)) + " B of L1 a core in all, over the " + std::to_string(l1) +
            " B free below the lowest L1 buffer");
    return p.stage.slots;
}

}  // namespace

namespace detail {

void qsa_attention(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& list,
    float scale,
    const Tensor& out,
    std::uint32_t piece_entries,
    std::uint32_t fan_in,
    std::uint32_t stage_slots) {
    const std::uint32_t slots = validate(q, k, v, list, out, piece_entries, fan_in, stage_slots);
    ttnn::device_operation::launch<QsaAttentionDeviceOperation>(
        QsaAttentionDeviceOperation::operation_attributes_t{scale, piece_entries, fan_in, slots},
        QsaAttentionDeviceOperation::tensor_args_t{q, k, v, list, out});
}

}  // namespace detail

void qsa_attention(
    const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& list, float scale, const Tensor& out) {
    detail::qsa_attention(q, k, v, list, scale, out, detail::kQsaPieceEntries);
}

}  // namespace ttiom::ops
