// SPDX-License-Identifier: Apache-2.0

#include "host/gguf_host_form.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "host/mxfp4_kernels.hpp"
#include "host/sweep.hpp"
#include "ttiom/host/quant_registry.hpp"
#include "ttiom/reader/reader.hpp"

namespace ttiom::host::detail {

namespace {

constexpr int kQuantizeRows = 4;
constexpr int kChunk = 16;
constexpr std::size_t kFixedBytes = std::size_t{64} * 1024;
const char* const kWho = "HostKernel (gguf)";

[[noreturn]] void invalid(const std::string& what) { throw std::invalid_argument(std::string(kWho) + ": " + what); }

std::size_t format_index(ActFormat fmt) { return static_cast<std::size_t>(fmt); }

struct LayerMeta {
    std::array<const QuantKernel*, 3> kernels{};
    std::array<std::size_t, 3> row_bytes{};
    std::array<std::size_t, 3> slice_bytes{};
    std::size_t up_offset = 0;
    std::size_t down_offset = 0;
    std::uint64_t slot_bytes = 0;
};

struct GgufLayout {
    moe::MoeShape shape{};
    int gate_up_cols = 0;
    int down_cols = 0;
    std::array<bool, kActFormats> used_x_formats{};
    std::array<std::size_t, kActFormats> x_row_bytes{};
    std::size_t max_h_row_bytes = 0;
    std::size_t max_workspace_bytes = 0;
    std::vector<LayerMeta> layers;
};

std::uint64_t gguf_scratch_bytes(const GgufLayout& layout, int max_rows) {
    constexpr std::size_t kBudgetWorkers = 16;
    const int rows = std::max(max_rows, 1);
    const int picks = PickTable::max_picks_for(kWho, rows, layout.shape.k);
    std::size_t x_total = 0;
    for (std::size_t f = 0; f < kActFormats; ++f) {
        if (layout.used_x_formats[f]) {
            x_total += static_cast<std::size_t>(rows) * layout.x_row_bytes[f];
        }
    }
    const std::size_t h_total = static_cast<std::size_t>(picks) * layout.max_h_row_bytes;
    const std::size_t worker_bytes =
        layout.max_workspace_bytes +
        (2 * static_cast<std::size_t>(kChunk) * static_cast<std::size_t>(layout.gate_up_cols) +
         static_cast<std::size_t>(layout.gate_up_cols) +
         static_cast<std::size_t>(kChunk) * static_cast<std::size_t>(layout.down_cols)) *
            sizeof(float);
    return x_total + h_total + PickTable::bytes_for(rows, picks, std::max(layout.shape.experts, 1)) +
           kBudgetWorkers * worker_bytes + kFixedBytes;
}

GgufLayout build_gguf_layout(
    const moe::MoeShape& shape,
    std::span<const std::array<gguf::Type, 3>> layer_types,
    const GgufSet* source,
    bool& all_mxfp4) {
    if (shape.layers < 1 || shape.experts < 1 || shape.k < 1 || shape.dim < 1 || shape.inter < 1 ||
        !(shape.swiglu_limit > 0.0F)) {
        invalid("invalid MoeShape");
    }
    if (static_cast<int>(layer_types.size()) != shape.layers) {
        invalid(
            "layer_types has " + std::to_string(layer_types.size()) + " entries, expected " +
            std::to_string(shape.layers));
    }

    GgufLayout layout;
    layout.shape = shape;
    layout.layers.resize(static_cast<std::size_t>(shape.layers));
    int gu_lcm = 1;
    int down_lcm = 1;
    all_mxfp4 = true;
    const auto& reg = QuantRegistry::instance();
    constexpr std::array<Matrix, 3> kMats = {Matrix::gate, Matrix::up, Matrix::down};

    for (int l = 0; l < shape.layers; ++l) {
        LayerMeta& lm = layout.layers[static_cast<std::size_t>(l)];
        for (std::size_t m = 0; m < 3; ++m) {
            const gguf::Type type = layer_types[static_cast<std::size_t>(l)][m];
            all_mxfp4 = all_mxfp4 && (type == gguf::Type::MXFP4);
            const QuantKernel& kern = reg.require(type);
            lm.kernels[m] = &kern;

            const int in_k = (m == 2) ? shape.inter : shape.dim;
            const int out_n = (m == 2) ? shape.dim : shape.inter;
            const auto tr = gguf::traits(type);
            if (in_k % kern.min_k_multiple != 0 || in_k % act_block_elems(kern.act_format) != 0 ||
                in_k % static_cast<int>(tr.block_elems) != 0) {
                invalid(
                    "layer " + std::to_string(l) + " K=" + std::to_string(in_k) + " is not divisible by " +
                    std::string(gguf::type_name(type)) + " block requirements");
            }
            if (out_n % kern.col_block != 0) {
                invalid(
                    "layer " + std::to_string(l) + " N=" + std::to_string(out_n) +
                    " is not divisible by col_block=" + std::to_string(kern.col_block));
            }
            lm.row_bytes[m] = static_cast<std::size_t>(in_k / static_cast<int>(tr.block_elems)) * tr.block_bytes;
            lm.slice_bytes[m] = static_cast<std::size_t>(out_n) * lm.row_bytes[m];
            if (source != nullptr) {
                const FileRange sample = source->expert_slice(l, kMats[m], 0);
                if (sample.size != lm.slice_bytes[m]) {
                    invalid(
                        "layer " + std::to_string(l) + " slice size " + std::to_string(sample.size) + " != expected " +
                        std::to_string(lm.slice_bytes[m]));
                }
            }

            layout.max_workspace_bytes = std::max(layout.max_workspace_bytes, kern.workspace_bytes);
            if (m < 2) {
                const std::size_t fi = format_index(kern.act_format);
                layout.used_x_formats[fi] = true;
                layout.x_row_bytes[fi] = act_bytes(kern.act_format, shape.dim);
                gu_lcm = std::lcm(gu_lcm, kern.col_block);
            } else {
                const std::size_t hb = act_bytes(kern.act_format, shape.inter);
                layout.max_h_row_bytes = std::max(layout.max_h_row_bytes, hb);
                gu_lcm = std::lcm(gu_lcm, act_block_elems(kern.act_format));
                down_lcm = std::lcm(down_lcm, kern.col_block);
            }
        }
        lm.up_offset = lm.slice_bytes[0];
        lm.down_offset = lm.slice_bytes[0] + lm.slice_bytes[1];
        const std::uint64_t payload = lm.slice_bytes[0] + lm.slice_bytes[1] + lm.slice_bytes[2];
        lm.slot_bytes = (payload + 4095) / 4096 * 4096;
    }

    if (shape.inter % gu_lcm != 0 || shape.dim % down_lcm != 0) {
        invalid("MoeShape dims are not divisible by unified sweep block sizes");
    }
    layout.gate_up_cols = gu_lcm;
    layout.down_cols = down_lcm;
    return layout;
}

class GgufHostKernel final : public HostKernel {
public:
    GgufHostKernel(const GgufLayout& layout, ThreadPool& pool, int max_rows) :
        layout_(layout),
        table_(make_table(layout, max_rows)),
        hidden_(layout.shape.dim),
        inter_(layout.shape.inter),
        ha_(static_cast<std::size_t>(table_.max_picks()) * layout.max_h_row_bytes),
        workers_(pool.size()),
        sweep_(pool, units(), layout.shape.experts) {
        for (std::size_t f = 0; f < kActFormats; ++f) {
            if (layout_.used_x_formats[f]) {
                xa_[f] = Scratch(static_cast<std::size_t>(max_rows) * layout_.x_row_bytes[f]);
            }
        }
        const std::size_t gu_floats = static_cast<std::size_t>(kChunk) * static_cast<std::size_t>(layout_.gate_up_cols);
        const std::size_t down_floats = static_cast<std::size_t>(kChunk) * static_cast<std::size_t>(layout_.down_cols);
        for (Worker& w : workers_) {
            if (layout_.max_workspace_bytes > 0) {
                w.workspace = Scratch(layout_.max_workspace_bytes);
            }
            w.g = Scratch(gu_floats * sizeof(float));
            w.u = Scratch(gu_floats * sizeof(float));
            w.h = Scratch(static_cast<std::size_t>(layout_.gate_up_cols) * sizeof(float));
            w.o = Scratch(down_floats * sizeof(float));
        }
    }

    ~GgufHostKernel() override { sweep_.wait(); }
    GgufHostKernel(const GgufHostKernel&) = delete;
    GgufHostKernel& operator=(const GgufHostKernel&) = delete;

    void start(
        int layer,
        std::span<const float> x,
        int rows,
        std::span<const ColdPick> picks,
        std::span<float> y,
        int spin_us,
        const WaveReads& waves) override {
        if (sweep_.in_flight()) {
            throw std::logic_error(std::string(kWho) + "::start: a run is in flight");
        }
        const auto t0 = std::chrono::steady_clock::now();
        times_ = {t0, t0, t0, t0};
        const int n_picks = table_.prepare(layer, layout_.shape.layers, x, rows, picks, y, hidden_);
        const int n_waves = table_.prepare_waves(waves);
        if (n_picks == 0) {
            std::fill(y.begin(), y.begin() + static_cast<std::ptrdiff_t>(rows) * hidden_, 0.0F);
            return;
        }
        layer_ = layer;
        x_data_ = x.data();
        y_data_ = y.data();
        n_rows_ = rows;
        SweepJob job;
        job.prologue_tasks = static_cast<std::size_t>((rows + kQuantizeRows - 1) / kQuantizeRows);
        job.n_active = table_.n_active();
        job.landed = table_.active_landed();
        job.waves = table_.waves(n_waves);
        job.hook = waves;
        job.spin_us = spin_us;
        sweep_.start(job);
        started_ = t0;
    }

    JobTimes wait() override {
        if (sweep_.in_flight()) {
            times_ = sweep_.wait();
            times_.start = started_;
        }
        return times_;
    }

private:
    struct Worker {
        Scratch workspace;
        Scratch g;
        Scratch u;
        Scratch h;
        Scratch o;
    };

    static PickTable make_table(const GgufLayout& layout, int max_rows) {
        if (max_rows < 1) {
            invalid("max_rows must be at least 1");
        }
        return PickTable(
            kWho, max_rows, PickTable::max_picks_for(kWho, max_rows, layout.shape.k), layout.shape.experts);
    }

    SweepUnits units() {
        SweepUnits u;
        u.gate_up_units = inter_ / layout_.gate_up_cols;
        u.down_blocks = hidden_ / layout_.down_cols;
        u.prologue = &GgufHostKernel::quantize_task;
        u.gate_up = &GgufHostKernel::gate_up_unit;
        u.down = &GgufHostKernel::down_unit;
        u.ctx = this;
        return u;
    }

    std::byte* x_row(ActFormat fmt, int r) const {
        const std::size_t fi = format_index(fmt);
        return xa_[fi].as<std::byte>() + static_cast<std::size_t>(r) * layout_.x_row_bytes[fi];
    }

    std::byte* h_slot(int s) const {
        return ha_.as<std::byte>() + static_cast<std::size_t>(s) * layout_.max_h_row_bytes;
    }

    static void quantize_task(void* ctx, std::size_t task, int /*worker*/) {
        const auto& m = *static_cast<const GgufHostKernel*>(ctx);
        const LayerMeta& lm = m.layout_.layers[static_cast<std::size_t>(m.layer_)];
        const ActFormat fmt_g = lm.kernels[0]->act_format;
        const ActFormat fmt_u = lm.kernels[1]->act_format;
        const int r0 = static_cast<int>(task) * kQuantizeRows;
        const int r1 = std::min(m.n_rows_, r0 + kQuantizeRows);
        for (int r = r0; r < r1; ++r) {
            const float* xr = m.x_data_ + static_cast<std::size_t>(r) * m.hidden_;
            quantize_act_row(fmt_g, xr, m.hidden_, m.x_row(fmt_g, r));
            if (fmt_u != fmt_g) {
                quantize_act_row(fmt_u, xr, m.hidden_, m.x_row(fmt_u, r));
            }
        }
    }

    static void gate_up_unit(void* ctx, int a, int unit, int worker) {
        const auto& m = *static_cast<const GgufHostKernel*>(ctx);
        const LayerMeta& lm = m.layout_.layers[static_cast<std::size_t>(m.layer_)];
        const Worker& w = m.workers_[static_cast<std::size_t>(worker)];
        const PickTable& t = m.table_;
        const int e = t.active()[a];
        const int* es = t.exp_start();
        const std::byte* gate = t.record(e);
        const std::byte* up = gate + lm.up_offset;
        const int cols = m.layout_.gate_up_cols;
        const int c0 = unit * cols;
        const int c1 = c0 + cols;
        const float limit = m.layout_.shape.swiglu_limit;
        const ActFormat fmt_g = lm.kernels[0]->act_format;
        const ActFormat fmt_u = lm.kernels[1]->act_format;
        const ActFormat fmt_h = lm.kernels[2]->act_format;
        const std::size_t h_off = act_bytes(fmt_h, c0);
        void* ws = m.layout_.max_workspace_bytes > 0 ? w.workspace.as<void>() : nullptr;

        float* g_buf = w.g.as<float>();
        float* u_buf = w.u.as<float>();
        float* h_buf = w.h.as<float>();
        const void* acts_g[kChunk];
        const void* acts_u[kChunk];
        float* gp[kChunk];
        float* up_p[kChunk];
        for (int i = 0; i < kChunk; ++i) {
            gp[i] = g_buf + static_cast<std::ptrdiff_t>(i) * cols;
            up_p[i] = u_buf + static_cast<std::ptrdiff_t>(i) * cols;
        }

        for (int s0 = es[e]; s0 < es[e + 1]; s0 += kChunk) {
            const int n = std::min(kChunk, es[e + 1] - s0);
            for (int i = 0; i < n; ++i) {
                const int row = t.slot_row()[s0 + i];
                acts_g[i] = m.x_row(fmt_g, row);
                acts_u[i] = m.x_row(fmt_u, row);
            }
            lm.kernels[0]->matmul_rows({gate, lm.row_bytes[0], m.hidden_, c0, c1, n, acts_g, gp, false, ws});
            lm.kernels[1]->matmul_rows({up, lm.row_bytes[1], m.hidden_, c0, c1, n, acts_u, up_p, false, ws});
            for (int i = 0; i < n; ++i) {
                const float weight = t.slot_weight()[s0 + i];
                if (fmt_h == ActFormat::bf16_act_quant) {
                    for (int off = 0; off < cols; off += 32) {
                        mxfp4::h_block(gp[i] + off, up_p[i] + off, weight, limit, h_buf + off);
                    }
                } else {
                    for (int j = 0; j < cols; ++j) {
                        const float gv = std::min(gp[i][j], limit);
                        const float uv = std::clamp(up_p[i][j], -limit, limit);
                        const float silu = gv / (1.0F + std::exp(-gv));
                        h_buf[j] = weight * (silu * uv);
                    }
                }
                quantize_act_row(fmt_h, h_buf, cols, m.h_slot(s0 + i) + h_off);
            }
        }
    }

    static void down_unit(void* ctx, int a, int block, int worker) {
        const auto& m = *static_cast<const GgufHostKernel*>(ctx);
        const LayerMeta& lm = m.layout_.layers[static_cast<std::size_t>(m.layer_)];
        const Worker& w = m.workers_[static_cast<std::size_t>(worker)];
        const PickTable& t = m.table_;
        const int cols = m.layout_.down_cols;
        const int c0 = block * cols;
        const int c1 = c0 + cols;
        const int hidden = m.hidden_;
        if (a == 0) {
            for (int r = 0; r < m.n_rows_; ++r) {
                std::fill_n(m.y_data_ + static_cast<std::size_t>(r) * hidden + c0, cols, 0.0F);
            }
        }
        const int e = t.active()[a];
        const int* es = t.exp_start();
        const std::byte* down = t.record(e) + lm.down_offset;
        void* ws = m.layout_.max_workspace_bytes > 0 ? w.workspace.as<void>() : nullptr;

        float* o_buf = w.o.as<float>();
        const void* acts[kChunk];
        float* op[kChunk];
        for (int i = 0; i < kChunk; ++i) {
            op[i] = o_buf + static_cast<std::ptrdiff_t>(i) * cols;
        }
        for (int s0 = es[e]; s0 < es[e + 1]; s0 += kChunk) {
            const int n = std::min(kChunk, es[e + 1] - s0);
            for (int i = 0; i < n; ++i) {
                acts[i] = m.h_slot(s0 + i);
            }
            lm.kernels[2]->matmul_rows({down, lm.row_bytes[2], m.inter_, c0, c1, n, acts, op, false, ws});
            for (int i = 0; i < n; ++i) {
                float* yr = m.y_data_ + static_cast<std::size_t>(t.slot_row()[s0 + i]) * hidden + c0;
                for (int j = 0; j < cols; ++j) {
                    yr[j] += op[i][j];
                }
            }
        }
    }

    GgufLayout layout_;
    PickTable table_;
    int hidden_;
    int inter_;
    std::array<Scratch, kActFormats> xa_{};
    Scratch ha_;
    std::vector<Worker> workers_;
    JobTimes times_;
    std::chrono::steady_clock::time_point started_;

    int layer_ = 0;
    const float* x_data_ = nullptr;
    float* y_data_ = nullptr;
    int n_rows_ = 0;

    Sweep sweep_;
};

class GgufHostForm final : public HostForm {
public:
    GgufHostForm(const GgufSet& source, const moe::MoeShape& shape, bool is_lossless_main) :
        source_(source), pack_(is_lossless_main ? reader::Pack::coded : reader::Pack::host) {
        if (shape.layers < 1 || shape.experts < 1 || shape.k < 1 || shape.dim < 1 || shape.inter < 1 ||
            !(shape.swiglu_limit > 0.0F)) {
            invalid("invalid MoeShape");
        }
        if (source.layers() != shape.layers || source.experts() != shape.experts) {
            invalid(
                "GgufSet has " + std::to_string(source.layers()) + " layers and " + std::to_string(source.experts()) +
                " experts, expected " + std::to_string(shape.layers) + " and " + std::to_string(shape.experts));
        }
        if (source.hidden_size() != static_cast<std::uint64_t>(shape.dim) ||
            source.intermediate_size() != static_cast<std::uint64_t>(shape.inter)) {
            invalid(
                "GgufSet dims [" + std::to_string(source.hidden_size()) + ", " +
                std::to_string(source.intermediate_size()) + "] do not match MoeShape [" + std::to_string(shape.dim) +
                ", " + std::to_string(shape.inter) + "]");
        }

        std::vector<std::array<gguf::Type, 3>> layer_types(static_cast<std::size_t>(shape.layers));
        for (int l = 0; l < shape.layers; ++l) {
            layer_types[static_cast<std::size_t>(l)] = {
                source.expert_type(l, Matrix::gate),
                source.expert_type(l, Matrix::up),
                source.expert_type(l, Matrix::down),
            };
        }
        bool all_mxfp4 = false;
        layout_ = build_gguf_layout(shape, layer_types, &source, all_mxfp4);
        copies_feed_promotions_ = is_lossless_main && all_mxfp4;
    }

    FormKind kind() const override { return copies_feed_promotions_ ? FormKind::mxfp4 : FormKind::iq2_xs; }

    FileRange locate(int layer, int expert) const override {
        const auto slices = locate_slices(layer, expert);
        return slices[0];
    }

    std::array<FileRange, 3> locate_slices(int layer, int expert) const override {
        std::array<FileRange, 3> out{};
        constexpr std::array<Matrix, 3> kMats = {Matrix::gate, Matrix::up, Matrix::down};
        for (std::size_t m = 0; m < 3; ++m) {
            FileRange r = source_.expert_slice(layer, kMats[m], expert);
            r.file = reader::file_id(pack_, r.file);
            out[m] = r;
        }
        return out;
    }

    std::uint64_t slot_bytes(int layer, int /*expert*/) const override {
        if (layer < 0 || layer >= layout_.shape.layers) {
            throw std::out_of_range("GgufHostForm::slot_bytes: layer out of range");
        }
        return layout_.layers[static_cast<std::size_t>(layer)].slot_bytes;
    }

    bool copies_feed_promotions() const override { return copies_feed_promotions_; }

    std::uint64_t sweep_row_scratch() const override {
        std::uint64_t x_row = 0;
        for (std::size_t f = 0; f < kActFormats; ++f) {
            if (layout_.used_x_formats[f]) {
                x_row += layout_.x_row_bytes[f];
            }
        }
        return x_row + static_cast<std::uint64_t>(layout_.shape.k) * layout_.max_h_row_bytes;
    }

    std::uint64_t scratch_bytes(int max_rows) const override { return gguf_scratch_bytes(layout_, max_rows); }

    std::unique_ptr<HostKernel> make_kernel(ThreadPool& pool, int max_rows) const override {
        return std::make_unique<GgufHostKernel>(layout_, pool, max_rows);
    }

private:
    const GgufSet& source_;
    reader::Pack pack_;
    GgufLayout layout_;
    bool copies_feed_promotions_ = false;
};

}  // namespace

std::unique_ptr<HostForm> make_gguf_host_form(
    const GgufSet& source, const moe::MoeShape& shape, bool is_lossless_main) {
    return std::make_unique<GgufHostForm>(source, shape, is_lossless_main);
}

std::unique_ptr<HostKernel> make_gguf_kernel(
    std::span<const std::array<gguf::Type, 3>> layer_types,
    const moe::MoeShape& shape,
    ThreadPool& pool,
    int max_rows) {
    bool all_mxfp4 = false;
    const GgufLayout layout = build_gguf_layout(shape, layer_types, nullptr, all_mxfp4);
    return std::make_unique<GgufHostKernel>(layout, pool, max_rows);
}

std::unique_ptr<HostKernel> make_uniform_gguf_kernel(
    gguf::Type type, const moe::MoeShape& shape, ThreadPool& pool, int max_rows) {
    const std::vector<std::array<gguf::Type, 3>> layer_types(
        static_cast<std::size_t>(std::max(shape.layers, 0)), {type, type, type});
    return make_gguf_kernel(layer_types, shape, pool, max_rows);
}

std::uint64_t gguf_uniform_scratch_bytes(gguf::Type type, const moe::MoeShape& shape, int max_rows) {
    const std::vector<std::array<gguf::Type, 3>> layer_types(
        static_cast<std::size_t>(std::max(shape.layers, 0)), {type, type, type});
    bool all_mxfp4 = false;
    const GgufLayout layout = build_gguf_layout(shape, layer_types, nullptr, all_mxfp4);
    return gguf_scratch_bytes(layout, max_rows);
}

}  // namespace ttiom::host::detail
