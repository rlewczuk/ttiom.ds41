// SPDX-License-Identifier: Apache-2.0

#include "ttiom/devexp/hot_expert_ffn.hpp"

#include <algorithm>
#include <cstddef>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/experimental/distributed_tensor/distributed_tensor_apis.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/embedding/embedding.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "devexp/tables.hpp"
#include "ttiom/ops/mxfp4_matmul.hpp"
#include "ttiom/ops/rounding.hpp"
#include "ttiom/ops/row_write.hpp"

namespace ttiom {

namespace {

namespace mt = tt::tt_metal;
using ttnn::DataType;
using ttnn::operations::unary::EltwiseUnaryWithParam;
using ttnn::operations::unary::UnaryOpType;

constexpr std::uint32_t kTile = 32;
constexpr const char* kWho = "HotExpertFfn";

mt::TensorSpec tile_spec(DataType dtype, std::vector<std::uint32_t> shape) {
    return mt::TensorSpec(
        ttnn::Shape(std::move(shape)), mt::TensorLayout(dtype, mt::PageConfig(ttnn::Layout::TILE), mt::MemoryConfig{}));
}

mt::TensorSpec row_major_spec(DataType dtype, std::vector<std::uint32_t> shape) {
    return mt::TensorSpec(
        ttnn::Shape(std::move(shape)),
        mt::TensorLayout(dtype, mt::PageConfig(ttnn::Layout::ROW_MAJOR), mt::MemoryConfig{}));
}

// A tensor of `spec` over base's memory, sharing it, its buffer at base's address + offset bytes in every bank: TTNN
// has no public view of a part of a buffer; this is what ttnn::narrow and the view reshape do for DRAM-interleaved
// tensors. The caller checks that the view stays inside base's footprint in every bank.
ttnn::Tensor at_address(const ttnn::Tensor& base, const mt::TensorSpec& spec, std::uint64_t offset) {
    const auto& buffer = base.device_storage().get_mesh_buffer();
    auto config = std::get<mt::distributed::ReplicatedBufferConfig>(buffer.global_config());
    config.size = spec.compute_packed_buffer_size_bytes();
    auto local = buffer.device_local_config();
    local.page_size = spec.compute_page_size_bytes();
    auto part = mt::distributed::MeshBuffer::create(config, local, buffer.device(), buffer.address() + offset);
    return ttnn::Tensor(ttnn::DeviceStorage(
        base.device_storage(),
        mt::mesh_tensor_from_buffer_with_topology(std::move(*part), spec, base.tensor_topology())));
}

std::uint32_t dram_banks(const ttnn::Tensor& t) {
    return t.device_storage().get_mesh_buffer().device()->allocator()->get_num_banks(mt::BufferType::DRAM);
}

// Bytes of an interleaved buffer in its fullest bank.
std::uint64_t bank_bytes(std::uint64_t size, std::uint64_t page_size, std::uint32_t banks) {
    const std::uint64_t pages = (size + page_size - 1) / page_size;
    return (pages + banks - 1) / banks * page_size;
}

// The pages of base from first_page on, with base's page size; first_page a multiple of the DRAM banks (State's
// layout puts every view there; a slot of y is one where dim / 32 is, else enqueue_scan copies it out).
ttnn::Tensor view(const ttnn::Tensor& base, const mt::TensorSpec& spec, std::uint64_t first_page) {
    const auto& buffer = base.device_storage().get_mesh_buffer();
    const std::uint64_t page = buffer.device_local_config().page_size;
    const std::uint32_t banks = dram_banks(base);
    if (page != spec.compute_page_size_bytes() || first_page % banks != 0 ||
        first_page * page + spec.compute_packed_buffer_size_bytes() >
            std::get<mt::distributed::ReplicatedBufferConfig>(buffer.global_config()).size) {
        throw std::logic_error(std::string(kWho) + ": a view outside its buffer or misaligned");
    }
    return at_address(base, spec, first_page / banks * page);
}

// base's memory seen as another tensor with other pages, from its start: a scratch alias of a buffer that is idle
// meanwhile. It must fit base's footprint in every bank.
ttnn::Tensor alias(const ttnn::Tensor& base, const mt::TensorSpec& spec) {
    const auto& buffer = base.device_storage().get_mesh_buffer();
    const std::uint32_t banks = dram_banks(base);
    const auto base_size = std::get<mt::distributed::ReplicatedBufferConfig>(buffer.global_config()).size;
    if (bank_bytes(spec.compute_packed_buffer_size_bytes(), spec.compute_page_size_bytes(), banks) >
        bank_bytes(base_size, buffer.device_local_config().page_size, banks)) {
        throw std::logic_error(std::string(kWho) + ": an alias larger than its buffer");
    }
    return at_address(base, spec, 0);
}

// A one-page row-major tensor of `spec` inside base's single page, at a byte offset (DRAM-aligned): the per-pass
// pieces of the flat prefill tables.
ttnn::Tensor in_page(const ttnn::Tensor& base, const mt::TensorSpec& spec, std::uint64_t offset) {
    const auto& buffer = base.device_storage().get_mesh_buffer();
    const auto base_size = std::get<mt::distributed::ReplicatedBufferConfig>(buffer.global_config()).size;
    const std::uint32_t alignment = buffer.device()->allocator()->get_alignment(mt::BufferType::DRAM);
    if (buffer.device_local_config().page_size != base_size || offset % alignment != 0 ||
        offset + spec.compute_page_size_bytes() > base_size ||
        spec.compute_page_size_bytes() != spec.compute_packed_buffer_size_bytes()) {
        throw std::logic_error(std::string(kWho) + ": a table piece outside its page or misaligned");
    }
    return at_address(base, spec, offset);
}

void check_tensor(const ttnn::Tensor& t, DataType dtype, const ttnn::Shape& shape, const char* what) {
    if (t.storage_type() != ttnn::StorageType::DEVICE || t.dtype() != dtype || t.layout() != ttnn::Layout::TILE ||
        t.logical_shape() != shape) {
        throw std::invalid_argument(std::string(kWho) + ": " + what + " is not a device tensor of the shape");
    }
}

// x's row count R for write_picks in run(): its dim 2, or 0 for a tensor not of rank 4 (enqueue then refuses it).
int rows_of(const ttnn::Tensor& x) {
    return x.logical_shape().rank() == 4 ? static_cast<int>(x.logical_shape()[2]) : 0;
}

// The FFN's buffers seen at one pass's shape [1, n, M, ...] (the 32-row shape: n = S, M = 32): gate and up as the
// gate and up GEMMs write them and the elementwise ops read them; gate32 and up32, their fp32 copies, over y's first
// pages, which the down GEMM writes only after they are consumed; h; y.
struct FfnViews {
    ttnn::Tensor gate, up, gate32, up32, h, y;
};

// State::sum_cores: an 8 x 4 rectangle from (0, 0), clamped to the device's compute grid.
ttnn::CoreRangeSet slot_sum_cores(ttnn::MeshDevice& device) {
    const auto grid = device.compute_with_storage_grid_size();
    const std::size_t cols = std::min<std::size_t>(8, grid.x), rows = std::min<std::size_t>(4, grid.y);
    return ttnn::CoreRangeSet(ttnn::CoreRange({0, 0}, {cols - 1, rows - 1}));
}

struct LayerTables {
    int slots = 0;
    ttnn::Tensor mask;           // [1, 1, 1, S] bf16 ROW_MAJOR
    ttnn::Tensor weights;        // [1, S, 32, 1] fp32 TILE
    devexp::ScanStage stage{0};  // what mask and weights hold; write_scan() is their only writer
    // The compact variant's (devexp::kCompactGroups groups), where the layer has it: variants 2, else 1.
    int variants = 1;
    int variant = 0;                  // the last 32-row write's choice: 0 the scan, 1 the compact variant
    ttnn::Tensor idx;                 // [1, 1, 1, G] u16 ROW_MAJOR
    ttnn::Tensor group_weights;       // [1, G, 32, 1] fp32 TILE
    devexp::CompactStage compact{0};  // what idx and group_weights hold; write_compact() is their only writer
};

// The prefill buffers seen at one pass shape [n', Mg]: they depend on the shape only (each view starts at a fixed
// page), so they are built once per shape and shared by every pass of that shape.
struct ShapeViews {
    ttnn::Tensor x_rows, x, y_rows;
    FfnViews ffn;
};

// One prefill pass's tables and buffers (devexp::PrefillPass), seen at its n' x Mg rows.
struct PassViews {
    int rows = 0;
    std::uint32_t group_rows = 0;
    ttnn::Tensor gather, indices, weights;  // pieces of the flat tables
    ttnn::Tensor targets;                   // per grouped row, its row of the combine buffer
    const ShapeViews* buffers = nullptr;    // State::shape_views' entry
};

// The Hot kernel's grouped mode takes one shared x [1, 1, 32, K] for every group and a padding index (mxfp4_matmul),
// so the compact variant needs no copies of x and its padding groups read no W; bfp8_slot_matmul's grouped mode reads
// x's row block g for group g and a slot for every group.
bool mxfp4_hot(moe::HotKernel hot) { return hot == &ops::mxfp4_matmul; }
static_assert(devexp::kCompactPad == ops::kMxfp4Pad);

}  // namespace

struct HotExpertFfn::State {
    ttnn::MeshDevice& device;
    moe::MoeShape shape;
    moe::HotKernel hot;        // the DeviceForm's kernel over the slot tensors' pages
    std::uint32_t dim, inter;  // shape's: K of gate and up, N of down; N of gate and up, K of down
    int max_rows;
    std::uint32_t banks;  // DRAM banks: a view starts at a multiple of them in pages

    bool scan_allocated = false;
    ttnn::Tensor gate_buf, up_buf, h_buf, y_buf;
    std::map<int, FfnViews> views;     // per distinct slot count
    std::vector<ttnn::Tensor> y_slot;  // [1, 1, 32, dim] views of y, per slot, when dim / 32 pages are whole bank rows
    ttnn::Tensor y_one;                // else: [1, 1, 32, dim], each slot's y copied there in turn
    // The compact variant's x, copied into each of its G groups ([1, G, 32, dim] bf16), and its per-group views, under
    // a Hot kernel without a shared-x grouped mode (bfp8_slot_matmul); mxfp4_matmul's gate and up read the layer's x
    // [1, 1, 32, dim] itself (mxfp4_hot). The variant's other buffers are make_views(G) of the scan's. Allocated where
    // a layer has the variant.
    ttnn::Tensor group_x_buf;
    std::vector<ttnn::Tensor> group_x;
    std::vector<LayerTables> layers;
    // The cores of the 32-row scan's slot-sum adds (S + 1 a layer, in every traced MoE segment): binary_ng puts its
    // kernels and runtime args on every core of its grid, so a traced add's bytes grow with the grid (18.9 KB on the
    // p150a's 110 cores, 6.1 KB on 8 x 4), and Qwen's all-Hot layers (S = 256) outgrew the trace region. 8 x 4 is the
    // smallest grid no slower than the full one at Qwen's and DeepSeek's dim (4.1 / 5.4 us at 2,048, 6.2 / 7.1 us at
    // 5,120; docs/architecture.md § 5.2). The same SFPU add per element, so the same bits.
    ttnn::CoreRangeSet sum_cores;

    // The prefill shape (R = max_rows > 32): buffers for ARCH's 2R grouped rows (x, gate, up and h bf16; y fp32, which
    // also holds gate's and up's fp32 copies); the combine buffer yall, [1, 1, k·R, dim] fp32 ROW_MAJOR: plane q
    // (rows q·R ...) holds each row's rank-q pick (devexp::PrefillPass::targets), one per HotExpertFfn, shared by the
    // table sets (each enqueue_prefill consumes it into out on the in-order CQ0 before the next one writes it).
    ttnn::Tensor pre_x, pre_gate, pre_up, pre_h, pre_y, yall;
    // The flat prefill tables' geometry (allocate_scan, sized by devexp::max_prefill_rows for the largest layer) and
    // their host copies, shared by every set: a non-blocking write copies its payload at the call.
    struct Geometry {
        std::size_t table_rows, pass_cap, index_stride;
        std::size_t weight_align;  // rows: each pass's weights start at a tile in DRAM bank 0, as view() needs
        std::size_t weight_rows;
    };
    Geometry geo{};
    std::vector<std::uint32_t> gather_host, target_host;
    std::vector<std::uint16_t> index_host;
    std::vector<float> weight_host;
    devexp::PrefillPlanner planner;  // write_prefill's passes, its storage kept across layers
    std::map<std::pair<std::uint32_t, std::uint32_t>, ShapeViews> shape_views;  // views_at's, by [n', Mg]
    // One set of device tables per Prefill Sweep chunk (docs/architecture.md § 4.4), each holding one layer's picks
    // and its kept passes.
    struct PrefillSet {
        ttnn::Tensor gather_table, target_table, index_table, weight_table;
        int prefill_layer = -1;
        std::vector<PassViews> prefill;
        bool every_plane = false;  // every row has k picks: the passes write every row of yall
    };
    std::vector<PrefillSet> sets;

    State(ttnn::MeshDevice& d, const moe::MoeShape& s, moe::HotKernel k, int rows) :
        device(d),
        shape(s),
        hot(k),
        dim(static_cast<std::uint32_t>(s.dim)),
        inter(static_cast<std::uint32_t>(s.inter)),
        max_rows(rows),
        banks(d.allocator()->get_num_banks(mt::BufferType::DRAM)),
        sum_cores(slot_sum_cores(d)) {
        if (max_rows > static_cast<int>(kTile)) {
            const auto T = static_cast<std::uint32_t>(2 * max_rows);
            pre_x = zeros(tile_spec(DataType::BFLOAT16, {1, 1, T, dim}));
            pre_gate = zeros(tile_spec(DataType::BFLOAT16, {1, 1, T, inter}));
            pre_up = zeros(tile_spec(DataType::BFLOAT16, {1, 1, T, inter}));
            pre_h = zeros(tile_spec(DataType::BFLOAT16, {1, 1, T, inter}));
            pre_y = zeros(y_spec(1, T));
            yall = ttnn::create_device_tensor(row_major_spec(DataType::FLOAT32, yall_shape()), &device);
            zero_yall();
        }
    }

    std::vector<std::uint32_t> yall_shape() const {
        return {1, 1, static_cast<std::uint32_t>(shape.k) * static_cast<std::uint32_t>(max_rows), dim};
    }

    // A ROW_MAJOR zeros_like is ttnn's host path (the zeros built on the host and written over PCIe): zero a TILE
    // alias of the same pages instead, ttnn's device fill (zero bits are zero in either layout).
    void zero_yall() {
        ttnn::Tensor z = alias(yall, tile_spec(DataType::FLOAT32, yall_shape()));
        ttnn::zeros_like(z, std::nullopt, std::nullopt, std::nullopt, std::nullopt, z);
    }

    // A y buffer of rows rows also holds gate's fp32 copy from page 0 and up's from up32_page(rows), the first page a
    // view can start at after gate's (DeepSeek's and Qwen's: right after it).
    std::uint64_t up32_page(std::uint64_t rows) const {
        const std::uint64_t gate = rows / kTile * (inter / kTile);
        return (gate + banks - 1) / banks * banks;
    }

    // The fp32 y buffer of n × m rows ([1, n, m, dim]), made larger (flat, the same pages) when the two fp32 copies
    // need more pages than y (2 · inter > dim, or up's start rounded up).
    mt::TensorSpec y_spec(std::uint32_t n, std::uint32_t m) const {
        const std::uint64_t rows = std::uint64_t{n} * m;
        const std::uint64_t need = up32_page(rows) + (rows / kTile * (inter / kTile));
        if (need <= rows / kTile * (dim / kTile)) {
            return tile_spec(DataType::FLOAT32, {1, n, m, dim});
        }
        return tile_spec(DataType::FLOAT32, {1, 1, kTile, static_cast<std::uint32_t>(need * kTile)});
    }

    template <class T>
    ttnn::Tensor table(DataType dtype, std::size_t n) {
        return ttnn::Tensor::from_vector(
            std::vector<T>(n, T{0}), row_major_spec(dtype, {1, static_cast<std::uint32_t>(n)}), &device);
    }

    Geometry geometry(int largest) const {
        Geometry g{};
        g.table_rows = devexp::max_prefill_rows(largest, max_rows, shape.k);
        g.pass_cap = devexp::max_prefill_passes(largest, max_rows, shape.k);
        const std::uint32_t alignment = device.allocator()->get_alignment(mt::BufferType::DRAM);
        g.index_stride = (static_cast<std::size_t>(largest) * 2 + alignment - 1) / alignment * alignment / 2;
        g.weight_align = std::size_t{device.allocator()->get_num_banks(mt::BufferType::DRAM)} * kTile;
        g.weight_rows = g.table_rows + g.pass_cap * g.weight_align;
        return g;
    }

    // The DRAM one set of tables takes, in the budget's unit (free bytes per bank × banks): an interleaved buffer
    // takes its fullest bank's share, aligned, in every bank, so a one-page table takes its size in each.
    std::uint64_t set_bytes(int largest) const {
        if (max_rows <= static_cast<int>(kTile) || largest <= 0) {
            return 0;
        }
        const Geometry g = geometry(largest);
        const std::uint32_t banks = device.allocator()->get_num_banks(mt::BufferType::DRAM);
        const std::uint64_t alignment = device.allocator()->get_alignment(mt::BufferType::DRAM);
        const auto taken = [&](std::uint64_t size, std::uint64_t page) {
            return (bank_bytes(size, page, banks) + alignment - 1) / alignment * alignment * banks;
        };
        const std::uint64_t one_page[] = {g.table_rows * 4, g.table_rows * 4, g.pass_cap * g.index_stride * 2};
        std::uint64_t bytes = taken(g.weight_rows / kTile * kTile * kTile * 4, std::uint64_t{kTile} * kTile * 4);
        for (const std::uint64_t b : one_page) {
            bytes += taken(b, b);
        }
        return bytes;
    }

    void allocate_prefill_tables(int largest, int count) {
        geo = geometry(largest);
        gather_host.assign(geo.table_rows, 0);
        target_host.assign(geo.table_rows, ops::skip_row);
        index_host.assign(geo.pass_cap * geo.index_stride, 0);
        weight_host.assign(geo.weight_rows / kTile * kTile * kTile, 0.0F);
        for (int i = 0; i < count; ++i) {
            PrefillSet& t = sets.emplace_back();
            t.gather_table = table<std::uint32_t>(DataType::UINT32, gather_host.size());
            t.target_table = table<std::uint32_t>(DataType::UINT32, target_host.size());
            t.index_table = table<std::uint16_t>(DataType::UINT16, index_host.size());
            t.weight_table =
                zeros(tile_spec(DataType::FLOAT32, {1, 1, static_cast<std::uint32_t>(geo.weight_rows), 1}));
        }
    }

    PrefillSet& prefill_set(int set) {
        if (set < 0 || static_cast<std::size_t>(set) >= sets.size()) {
            throw std::out_of_range(
                std::string(kWho) + ": table set " + std::to_string(set) + " outside the " +
                std::to_string(sets.size()) + " allocated");
        }
        return sets[static_cast<std::size_t>(set)];
    }

    // The pass buffers' views at [n, m], built on a shape's first use (at most 3 · (log2(cap) + 2) shapes, tables.hpp).
    const ShapeViews& views_at(std::uint32_t n, std::uint32_t m) {
        const auto [at, added] = shape_views.try_emplace({n, m});
        if (added) {
            const std::uint32_t r = n * m;
            ShapeViews& v = at->second;
            v.x_rows = view(pre_x, tile_spec(DataType::BFLOAT16, {1, 1, r, dim}), 0);
            v.x = view(pre_x, tile_spec(DataType::BFLOAT16, {1, n, m, dim}), 0);
            v.ffn.gate = view(pre_gate, tile_spec(DataType::BFLOAT16, {1, n, m, inter}), 0);
            v.ffn.up = view(pre_up, tile_spec(DataType::BFLOAT16, {1, n, m, inter}), 0);
            v.ffn.h = view(pre_h, tile_spec(DataType::BFLOAT16, {1, n, m, inter}), 0);
            v.ffn.gate32 = view(pre_y, tile_spec(DataType::FLOAT32, {1, n, m, inter}), 0);
            v.ffn.up32 = view(pre_y, tile_spec(DataType::FLOAT32, {1, n, m, inter}), up32_page(r));
            v.ffn.y = view(pre_y, tile_spec(DataType::FLOAT32, {1, n, m, dim}), 0);
            v.y_rows = view(pre_y, tile_spec(DataType::FLOAT32, {1, 1, r, dim}), 0);
        }
        return at->second;
    }

    // The host part of the prefill shape: the layer's passes into the flat tables, and their views. The kept passes
    // change only at the end, so a refused call leaves the previous ones (and the device tables) as they were.
    int write_prefill(int layer, std::span<const HotPick> picks, int set) {
        const LayerTables& t = tables(layer);
        PrefillSet& tables_of_set = prefill_set(set);
        const std::span<const devexp::PrefillPass> passes = planner.plan(t.slots, max_rows, shape.k, picks);
        std::size_t all_rows = 0, all_weights = 0;
        for (const devexp::PrefillPass& p : passes) {
            const auto rows = static_cast<std::size_t>(p.rows());
            all_rows += rows;
            all_weights += (rows + geo.weight_align - 1) / geo.weight_align * geo.weight_align;
        }
        if (passes.size() > geo.pass_cap || all_rows > geo.table_rows || all_weights > geo.weight_rows) {
            throw std::logic_error(std::string(kWho) + ": the prefill passes exceed their tables");
        }
        std::vector<PassViews> built;
        std::size_t gather_at = 0, weight_at = 0;
        for (std::size_t i = 0; i < passes.size(); ++i) {
            const devexp::PrefillPass& p = passes[i];
            const auto rows = static_cast<std::size_t>(p.rows());
            PassViews v;
            v.rows = p.rows();
            v.group_rows = static_cast<std::uint32_t>(p.group_rows);
            const auto n = static_cast<std::uint32_t>(p.groups);
            const auto m = v.group_rows;
            const auto r = static_cast<std::uint32_t>(rows);
            std::copy(p.gather.begin(), p.gather.end(), gather_host.begin() + static_cast<std::ptrdiff_t>(gather_at));
            v.gather = in_page(tables_of_set.gather_table, row_major_spec(DataType::UINT32, {1, r}), gather_at * 4);
            std::copy(p.targets.begin(), p.targets.end(), target_host.begin() + static_cast<std::ptrdiff_t>(gather_at));
            v.targets = in_page(tables_of_set.target_table, row_major_spec(DataType::UINT32, {r}), gather_at * 4);
            std::copy(
                p.slots.begin(), p.slots.end(), index_host.begin() + static_cast<std::ptrdiff_t>(i * geo.index_stride));
            v.indices = in_page(
                tables_of_set.index_table, row_major_spec(DataType::UINT16, {1, 1, 1, n}), i * geo.index_stride * 2);
            // Column 0 of each 32 x 32 fp32 tile, in its faces: rows 0-15 in face 0, rows 16-31 in face 2.
            for (std::size_t j = 0; j < rows; ++j) {
                const std::size_t row = weight_at + j;
                const std::size_t in_tile = row % kTile;
                weight_host[row / kTile * kTile * kTile + (in_tile < 16 ? in_tile * 16 : 512 + (in_tile - 16) * 16)] =
                    p.weights[j];
            }
            v.weights = view(tables_of_set.weight_table, tile_spec(DataType::FLOAT32, {1, n, m, 1}), weight_at / kTile);
            v.buffers = &views_at(n, m);
            built.push_back(std::move(v));
            gather_at += rows;
            weight_at += (rows + geo.weight_align - 1) / geo.weight_align * geo.weight_align;
        }
        if (!built.empty()) {
            auto& queue = device.mesh_command_queue(0);
            // Only the bytes the passes read, through a one-page alias of the used prefix (a buffer region must be
            // whole pages, and these tables are one page): each pass's views lie in its own region (in_page), so the
            // tails keep an earlier layer's bytes, which no pass reads.
            const auto prefix = [&](const ttnn::Tensor& table, DataType dtype, std::size_t n) {
                return in_page(table, row_major_spec(dtype, {1, static_cast<std::uint32_t>(n)}), 0);
            };
            ttnn::Tensor gather_used = prefix(tables_of_set.gather_table, DataType::UINT32, gather_at);
            ttnn::Tensor target_used = prefix(tables_of_set.target_table, DataType::UINT32, gather_at);
            ttnn::Tensor index_used =
                prefix(tables_of_set.index_table, DataType::UINT16, passes.size() * geo.index_stride);
            ttnn::copy_to_device(queue, reinterpret_cast<const std::byte*>(gather_host.data()), gather_used);
            ttnn::copy_to_device(queue, reinterpret_cast<const std::byte*>(target_host.data()), target_used);
            ttnn::copy_to_device(queue, reinterpret_cast<const std::byte*>(index_host.data()), index_used);
            ttnn::copy_to_device(
                queue,
                reinterpret_cast<const std::byte*>(weight_host.data()),
                tables_of_set.weight_table,
                mt::BufferRegion(0, weight_at * kTile * sizeof(float)));
        }
        const int writes = built.empty() ? 0 : 4;
        tables_of_set.prefill = std::move(built);
        tables_of_set.prefill_layer = layer;
        // check_picks and prefill_passes allow at most k distinct picks a row, so k·R picks are k in every row.
        tables_of_set.every_plane =
            picks.size() == static_cast<std::size_t>(shape.k) * static_cast<std::size_t>(max_rows);
        return writes;
    }

    // The Numerics (Spec § Numerics) over one pass's buffers, into v.y: the gate and up GEMMs, the SiLU-GLU and the
    // routing weight in fp32, bf16 and FP8 rounding (shape.round_fp8), the down GEMM. Scan mode (no indices) reads all
    // of x against every slot, the mask selecting the active ones (inactive places +0 on every call); grouped mode
    // reads x as the pass's groups, group g against slot indices[g], padding groups included (their zero rows and
    // weights make their rows 0). Both shapes run this one chain, so prefill adds each row's picks with the bits of the
    // 32-row path.
    void ffn(
        const FfnViews& v,
        const SlotTensors& slots,
        const ttnn::Tensor& mask,
        const ttnn::Tensor& x,
        const ttnn::Tensor& weights,
        const std::optional<ttnn::Tensor>& indices) const {
        const ops::SlotMode mode = indices ? ops::SlotMode::grouped : ops::SlotMode::scan;
        const ttnn::Tensor& select = indices ? *indices : mask;
        hot(mode, x, slots.gate, select, v.gate);
        hot(mode, x, slots.up, select, v.up);
        ttnn::typecast(v.gate, DataType::FLOAT32, std::nullopt, v.gate32);
        ttnn::typecast(v.up, DataType::FLOAT32, std::nullopt, v.up32);
        // ttnn::clamped_silu_glu's multiply, here with an output: silu(min(gate, L)) * clamp(up, -L, L), fp32; L 0
        // (no clamp): silu(gate) * up.
        const float limit = shape.swiglu_limit;
        if (limit > 0.0F) {
            const EltwiseUnaryWithParam gate_acts[] = {{UnaryOpType::MINIMUM, limit}, {UnaryOpType::SILU}};
            const EltwiseUnaryWithParam up_acts[] = {{UnaryOpType::CLAMP_TSS, -limit, limit}};
            ttnn::multiply(v.gate32, v.up32, DataType::FLOAT32, std::nullopt, v.gate32, {}, gate_acts, up_acts);
        } else {
            const EltwiseUnaryWithParam gate_acts[] = {{UnaryOpType::SILU}};
            ttnn::multiply(v.gate32, v.up32, DataType::FLOAT32, std::nullopt, v.gate32, {}, gate_acts, {});
        }
        // The routing weight before w2, as REF: a row without a pick in the slot gets exactly 0 there.
        ttnn::multiply(v.gate32, weights, DataType::FLOAT32, std::nullopt, v.gate32);
        ttnn::typecast(v.gate32, DataType::BFLOAT16, std::nullopt, v.h);
        if (shape.round_fp8) {
            ops::round_fp8_e4m3(v.h, v.h);
        }
        hot(mode, v.h, slots.down, select, v.y);
    }

    // ARCH § 5.2's grouped rows, pass by pass, each pass's y rows written to their planes of yall; then the planes
    // added in rank order, out = ((Y_0 + 0) + Y_1) + ... + Y_{k-1} in fp32: per row its picks in ascending slot order
    // from +0, the 32-row path's adds (a plane without the row's pick adds +0 exactly; out never holds -0). Eager, so
    // it follows the passes write_prefill kept.
    void enqueue_prefill(
        int layer, const LayerTables& t, const SlotTensors& slots, const ttnn::Tensor& x, ttnn::Tensor& out, int set) {
        const PrefillSet& tables_of_set = prefill_set(set);
        if (tables_of_set.prefill_layer != layer) {
            throw std::logic_error(
                std::string(kWho) + ": the prefill tables hold another layer's picks: write_picks() first");
        }
        if (tables_of_set.prefill.empty()) {
            ttnn::zeros_like(out, std::nullopt, std::nullopt, std::nullopt, std::nullopt, out);
            return;
        }
        const ttnn::Tensor x_rm = ttnn::untilize(x);
        if (!tables_of_set.every_plane) {  // else every plane row is written below before it is read
            zero_yall();
        }
        for (const PassViews& v : tables_of_set.prefill) {
            (void)ttnn::embedding(
                v.gather,
                x_rm,
                std::nullopt,
                ttnn::Layout::TILE,
                ttnn::prim::EmbeddingsType::GENERIC,
                std::nullopt,
                std::nullopt,
                v.buffers->x_rows);
            ffn(v.buffers->ffn, slots, t.mask, v.buffers->x, v.weights, v.indices);
            ops::write_rows(ttnn::untilize(v.buffers->y_rows), v.targets, yall, 0);
        }
        // Plane by plane, each tilized right before its add: the transient stays [R, dim] fp32.
        const auto R = static_cast<std::uint32_t>(max_rows);
        const mt::TensorSpec plane = row_major_spec(DataType::FLOAT32, {1, 1, R, dim});
        const auto plane_at = [&](int q) {
            return ttnn::tilize_with_zero_padding(view(yall, plane, std::uint64_t{R} * static_cast<std::uint64_t>(q)));
        };
        ttnn::add(plane_at(0), 0.0F, std::nullopt, std::nullopt, out);
        for (int q = 1; q < shape.k; ++q) {
            ttnn::add(out, plane_at(q), std::nullopt, std::nullopt, out);
        }
    }

    ttnn::Tensor zeros(const mt::TensorSpec& spec) {
        ttnn::Tensor t = ttnn::create_device_tensor(spec, &device);
        return ttnn::zeros_like(t, std::nullopt, std::nullopt, std::nullopt, std::nullopt, t);
    }

    FfnViews make_views(int s) {
        const auto S = static_cast<std::uint32_t>(s);
        return {
            .gate = view(gate_buf, tile_spec(DataType::BFLOAT16, {1, S, kTile, inter}), 0),
            .up = view(up_buf, tile_spec(DataType::BFLOAT16, {1, S, kTile, inter}), 0),
            .gate32 = view(y_buf, tile_spec(DataType::FLOAT32, {1, S, kTile, inter}), 0),
            .up32 =
                view(y_buf, tile_spec(DataType::FLOAT32, {1, S, kTile, inter}), up32_page(std::uint64_t{S} * kTile)),
            .h = view(h_buf, tile_spec(DataType::BFLOAT16, {1, S, kTile, inter}), 0),
            .y = view(y_buf, tile_spec(DataType::FLOAT32, {1, S, kTile, dim}), 0)};
    }

    const LayerTables& tables(int layer) const {
        if (!scan_allocated) {
            throw std::logic_error(std::string(kWho) + ": allocate_scan() has not run");
        }
        if (layer < 0 || static_cast<std::size_t>(layer) >= layers.size()) {
            throw std::out_of_range(
                std::string(kWho) + ": layer " + std::to_string(layer) + " outside the allocated layers");
        }
        return layers[layer];
    }

    // The layer's tables for an enqueue() with its slot tensors.
    const LayerTables& tables(int layer, const SlotTensors& slots) const {
        const LayerTables& t = tables(layer);
        if (slots.count != t.slots) {
            throw std::invalid_argument(
                std::string(kWho) + ": layer " + std::to_string(layer) + " has " + std::to_string(slots.count) +
                " slots, allocate_scan() was given " + std::to_string(t.slots));
        }
        return t;
    }

    // The 32-row write: the compact variant where devexp::compact_groups() takes it, else the scan. Only the chosen
    // variant's tables are written; the other's keep what the device holds, so their stage still compares right.
    int write_32(int layer, std::span<const HotPick> picks) {
        tables(layer);  // the checks
        LayerTables& t = layers[layer];
        const bool compact = t.variants > 1 && devexp::compact_groups(devexp::distinct_slots(picks), t.slots, true) > 0;
        const int writes = compact ? write_compact(t, picks) : write_scan(t, picks);
        t.variant = compact ? 1 : 0;
        return writes;
    }

    // Writes only the tables whose bytes changed; a non-blocking write copies its payload at the call.
    int write_compact(LayerTables& t, std::span<const HotPick> picks) {
        const devexp::CompactStage::Changed changed = t.compact.update(picks);
        auto& queue = device.mesh_command_queue(0);
        int writes = 0;
        if (changed.idx) {
            ttnn::copy_to_device(queue, reinterpret_cast<const std::byte*>(t.compact.idx().data()), t.idx);
            ++writes;
        }
        if (changed.weights) {
            ttnn::copy_to_device(
                queue, reinterpret_cast<const std::byte*>(t.compact.weight_tiles().data()), t.group_weights);
            ++writes;
        }
        return writes;
    }

    int write_scan(LayerTables& t, std::span<const HotPick> picks) {
        const devexp::ScanStage::Changed changed = t.stage.update(picks);
        auto& queue = device.mesh_command_queue(0);
        int writes = 0;
        if (changed.mask) {
            ttnn::copy_to_device(queue, reinterpret_cast<const std::byte*>(t.stage.mask_bits().data()), t.mask);
            ++writes;
        }
        if (changed.weights) {
            ttnn::copy_to_device(queue, reinterpret_cast<const std::byte*>(t.stage.weight_tiles().data()), t.weights);
            ++writes;
        }
        return writes;
    }

    // Place s's y of v (a slot's, or a group's): its view, or (dim / 32 pages not whole bank rows) a copy into y_one;
    // the same bits.
    const ttnn::Tensor& slot_y(const FfnViews& v, int s) {
        if (!y_slot.empty()) {
            return y_slot[static_cast<std::size_t>(s)];
        }
        const auto at = static_cast<std::uint32_t>(s);
        ttnn::slice(
            v.y,
            ttsl::SmallVector<std::uint32_t>{0, at, 0, 0},
            ttsl::SmallVector<std::uint32_t>{1, at + 1, kTile, dim},
            ttsl::SmallVector<std::uint32_t>{1, 1, 1, 1},
            std::nullopt,
            y_one);
        return y_one;
    }

    // The fp32 sum of v's first n places in order from +0, as the prefill path adds (place 0 plus +0, then the others,
    // one path for every n): out is never -0 after the first add, so a term of ±0 leaves it unchanged.
    void slot_sum(const FfnViews& v, int n, ttnn::Tensor& out) {
        ttnn::add(slot_y(v, 0), 0.0F, std::nullopt, std::nullopt, out, {}, {}, {}, std::nullopt, sum_cores);
        for (int s = 1; s < n; ++s) {
            ttnn::add(out, slot_y(v, s), std::nullopt, std::nullopt, out, {}, {}, {}, std::nullopt, sum_cores);
        }
    }

    // The 32-row shape, both variants: every op on the same buffers whatever the picks. Variant 0, ARCH § 5.2's scan
    // mode over all S slots (inactive slots add exactly 0); variant 1, the compact one over its G groups (ARCH § 5.4):
    // the scan's non-zero terms in the scan's order, so the same bits.
    void enqueue_32(const LayerTables& t, const SlotTensors& slots, const ttnn::Tensor& x, ttnn::Tensor& out, int v) {
        if (v < 0 || v >= t.variants) {
            throw std::out_of_range(
                std::string(kWho) + ": variant " + std::to_string(v) + " outside the layer's " +
                std::to_string(t.variants));
        }
        if (t.slots == 0) {
            ttnn::zeros_like(out, std::nullopt, std::nullopt, std::nullopt, std::nullopt, out);
            return;
        }
        if (v == 0) {
            const FfnViews& f = views.at(t.slots);
            ffn(f, slots, t.mask, x, t.weights, std::nullopt);
            slot_sum(f, t.slots, out);
            return;
        }
        const FfnViews& f = views.at(devexp::kCompactGroups);
        if (mxfp4_hot(hot)) {
            ffn(f, slots, t.mask, x, t.group_weights, t.idx);
        } else {
            for (const ttnn::Tensor& g : group_x) {
                ttnn::copy(x, g);
            }
            ffn(f, slots, t.mask, group_x_buf, t.group_weights, t.idx);
        }
        slot_sum(f, devexp::kCompactGroups, out);
    }
};

HotExpertFfn::HotExpertFfn(ttnn::MeshDevice& device, const moe::MoeShape& shape, moe::HotKernel hot, int max_rows) {
    if (hot == nullptr) {
        throw std::invalid_argument(std::string(kWho) + ": no Hot kernel");
    }
    if (max_rows < static_cast<int>(kTile) || max_rows % kTile != 0) {
        throw std::invalid_argument(std::string(kWho) + ": max_rows must be a positive multiple of 32");
    }
    // The Hot kernels' K and N for gate and up (K dim, N inter) and down (K inter, N dim): the MXFP4 kernel's K % 64
    // and N % 32 (the BFP8_b kernel's 32 and 32); both Models' dims are multiples of 64.
    if (shape.dim < 64 || shape.dim % 64 != 0 || shape.inter < 64 || shape.inter % 64 != 0 || shape.k < 1) {
        throw std::invalid_argument(
            std::string(kWho) + ": dim " + std::to_string(shape.dim) + " and inter " + std::to_string(shape.inter) +
            " must be multiples of 64, k at least 1");
    }
    state_ = std::make_unique<State>(device, shape, hot, max_rows);
}

HotExpertFfn::~HotExpertFfn() = default;

std::uint64_t HotExpertFfn::scan_bytes(const moe::MoeShape& shape, int slots, moe::HotKernel hot) {
    if (slots < 0) {
        throw std::invalid_argument(std::string(kWho) + "::scan_bytes: negative slots");
    }
    if (slots == 0) {
        return 0;
    }
    // allocate_scan()'s buffers as State lays them out, at the p150a's 8 DRAM banks (docs/architecture.md § 4.3;
    // static: no device here), each in the budget's unit: its pages rounded up to whole bank rows, as bank_bytes counts
    // them. gate, up, h bf16 of S × inter / 32 pages; y fp32 of S × dim / 32 pages, or more where gate's and up's fp32
    // copies need it (y_spec); y_one when dim / 32 is not whole bank rows; the compact variant's G copies of x, bf16 of
    // G × dim / 32 pages, where a layer of `slots` has the variant and the Hot kernel has no shared-x grouped mode.
    constexpr std::uint64_t kBanks = 8, kBf16Page = std::uint64_t{kTile} * kTile * 2, kFp32Page = 2 * kBf16Page;
    const auto whole_rows = [](std::uint64_t pages) { return (pages + kBanks - 1) / kBanks * kBanks; };
    const auto S = static_cast<std::uint64_t>(slots);
    const std::uint64_t inter_pages = S * (static_cast<std::uint64_t>(shape.inter) / kTile);
    const std::uint64_t dim_pages = static_cast<std::uint64_t>(shape.dim) / kTile;
    const std::uint64_t y_pages = std::max(S * dim_pages, whole_rows(inter_pages) + inter_pages);
    std::uint64_t bytes = (3 * whole_rows(inter_pages) * kBf16Page) + (whole_rows(y_pages) * kFp32Page);
    if (dim_pages % kBanks != 0) {
        bytes += whole_rows(dim_pages) * kFp32Page;
    }
    constexpr int G = devexp::kCompactGroups;
    if (!mxfp4_hot(hot) && devexp::compact_groups(G, slots, dim_pages % kBanks == 0) > 0) {
        bytes += std::uint64_t{G} * dim_pages * kBf16Page;
    }
    return bytes;
}

std::uint64_t HotExpertFfn::prefill_table_bytes(int slots) const {
    if (slots < 0) {
        throw std::invalid_argument(std::string(kWho) + "::prefill_table_bytes: negative slots");
    }
    return state_->set_bytes(slots);
}

void HotExpertFfn::allocate_scan(std::span<const std::uint16_t> slots, int prefill_sets) {
    State& s = *state_;
    if (s.scan_allocated) {
        throw std::logic_error(std::string(kWho) + ": allocate_scan() runs once");
    }
    if (prefill_sets < 1) {
        throw std::invalid_argument(std::string(kWho) + ": allocate_scan() needs at least one prefill table set");
    }
    const int largest = slots.empty() ? 0 : *std::max_element(slots.begin(), slots.end());
    if (largest > 0) {
        const auto S = static_cast<std::uint32_t>(largest);
        s.gate_buf = s.zeros(tile_spec(DataType::BFLOAT16, {1, S, kTile, s.inter}));
        s.up_buf = s.zeros(tile_spec(DataType::BFLOAT16, {1, S, kTile, s.inter}));
        s.h_buf = s.zeros(tile_spec(DataType::BFLOAT16, {1, S, kTile, s.inter}));
        s.y_buf = s.zeros(s.y_spec(S, kTile));
        if ((s.dim / kTile) % s.banks == 0) {
            for (std::uint32_t slot = 0; slot < S; ++slot) {
                s.y_slot.push_back(view(
                    s.y_buf,
                    tile_spec(DataType::FLOAT32, {1, 1, kTile, s.dim}),
                    std::uint64_t{slot} * (s.dim / kTile)));
            }
        } else {
            s.y_one = s.zeros(tile_spec(DataType::FLOAT32, {1, 1, kTile, s.dim}));
        }
    }
    constexpr int G = devexp::kCompactGroups;
    const bool aligned = (s.dim / kTile) % s.banks == 0;
    const auto has_compact = [&](int count) { return devexp::compact_groups(G, count, aligned) > 0; };
    if (has_compact(largest)) {
        if (!mxfp4_hot(s.hot)) {
            s.group_x_buf = s.zeros(tile_spec(DataType::BFLOAT16, {1, G, kTile, s.dim}));
            for (std::uint32_t g = 0; g < G; ++g) {
                s.group_x.push_back(view(
                    s.group_x_buf,
                    tile_spec(DataType::BFLOAT16, {1, 1, kTile, s.dim}),
                    std::uint64_t{g} * (s.dim / kTile)));
            }
        }
        if (!s.views.contains(G)) {
            s.views.emplace(G, s.make_views(G));
        }
    }
    for (const std::uint16_t count : slots) {
        LayerTables t;
        t.slots = count;
        t.stage = devexp::ScanStage(count);
        if (count > 0) {
            const std::uint32_t S = count;
            t.mask = s.zeros(row_major_spec(DataType::BFLOAT16, {1, 1, 1, S}));
            t.weights = s.zeros(tile_spec(DataType::FLOAT32, {1, S, kTile, 1}));
            if (!s.views.contains(count)) {
                s.views.emplace(count, s.make_views(count));
            }
        }
        if (has_compact(count)) {
            t.variants = 2;
            t.compact = devexp::CompactStage(count, mxfp4_hot(s.hot));
            t.idx =
                ttnn::Tensor::from_vector(t.compact.idx(), row_major_spec(DataType::UINT16, {1, 1, 1, G}), &s.device);
            t.group_weights = s.zeros(tile_spec(DataType::FLOAT32, {1, G, kTile, 1}));
        }
        s.layers.push_back(std::move(t));
    }
    if (s.max_rows > static_cast<int>(kTile) && largest > 0) {
        s.allocate_prefill_tables(largest, prefill_sets);
    } else {
        s.sets.resize(static_cast<std::size_t>(prefill_sets));  // no tables: a prefill call writes nothing
    }
    s.scan_allocated = true;
}

int HotExpertFfn::write_picks(int layer, int R, std::span<const HotPick> picks, int set) {
    if (R == static_cast<int>(kTile)) {
        if (set != 0) {
            throw std::out_of_range(std::string(kWho) + ": the 32-row shape has table set 0 only");
        }
        return state_->write_32(layer, picks);
    }
    if (R == state_->max_rows) {
        return state_->write_prefill(layer, picks, set);
    }
    throw std::invalid_argument(std::string(kWho) + ": R must be 32 or max_rows");
}

int HotExpertFfn::variants(int layer) const { return state_->tables(layer).variants; }

int HotExpertFfn::variant(int layer) const { return state_->tables(layer).variant; }

void HotExpertFfn::enqueue(
    int layer, const SlotTensors& slots, const ttnn::Tensor& x, ttnn::Tensor& out, int set, int variant) {
    const State& s = *state_;
    const auto R = static_cast<std::uint32_t>(rows_of(x));
    check_tensor(x, DataType::BFLOAT16, ttnn::Shape({1, 1, R, s.dim}), "x");
    check_tensor(out, DataType::FLOAT32, ttnn::Shape({1, 1, R, s.dim}), "out");
    if (R != kTile && static_cast<int>(R) != s.max_rows) {
        throw std::invalid_argument(std::string(kWho) + ": x must have 32 or max_rows rows");
    }
    const LayerTables& t = state_->tables(layer, slots);
    if (R == kTile) {
        if (set != 0) {
            throw std::out_of_range(std::string(kWho) + ": the 32-row shape has table set 0 only");
        }
        state_->enqueue_32(t, slots, x, out, variant);
    } else {
        if (variant != 0) {
            throw std::out_of_range(std::string(kWho) + ": the prefill shape has variant 0 only");
        }
        state_->enqueue_prefill(layer, t, slots, x, out, set);
    }
}

void HotExpertFfn::run(
    int layer, const SlotTensors& slots, const ttnn::Tensor& x, std::span<const HotPick> picks, ttnn::Tensor& out) {
    const int R = rows_of(x);
    write_picks(layer, R, picks);
    enqueue(layer, slots, x, out, 0, R == static_cast<int>(kTile) ? variant(layer) : 0);
}

}  // namespace ttiom
