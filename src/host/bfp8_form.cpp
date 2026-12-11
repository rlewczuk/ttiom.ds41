// SPDX-License-Identifier: Apache-2.0

#include "host/bfp8_form.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "host/bfp8_kernels.hpp"
#include "host/coded_pack_form.hpp"
#include "host/cpu_features.hpp"
#include "host/mxfp4_kernels.hpp"
#include "host/sweep.hpp"

namespace ttiom::host::detail {

namespace {

// The MXFP4 kernel's units (mxfp4_form.cpp) at one tile row of gate + up: h needs no act_quant grouping.
constexpr int tile = 32;          // gate + up unit: one tile row of h; down unit: one tile row of y
constexpr int prologue_rows = 4;  // x rows per prologue task
constexpr int chunk = 16;         // slots per rows_dot call
constexpr std::size_t fixed_bytes = std::size_t{64} * 1024;  // the kernel object, its Sweep and small vectors
const char* const who = "HostKernel (bfp8_b)";

[[noreturn]] void invalid(const std::string& what) { throw std::invalid_argument(std::string(who) + ": " + what); }

int max_picks_of(const moe::MoeShape& shape, int max_rows) { return PickTable::max_picks_for(who, max_rows, shape.k); }

// The checks before any allocation, then the pick table.
PickTable table_of(const moe::MoeShape& shape, int max_rows) {
    require_mxfp4_cpu_features(who);
    if (shape.round_fp8) {
        invalid("round_fp8 is not supported: the BFP8_b form runs bf16 activations only");
    }
    if (max_rows < 1) {
        invalid("max_rows must be at least 1");
    }
    if (shape.experts < 1) {
        invalid("no experts");
    }
    if (shape.dim < tile || shape.dim % tile != 0 || shape.inter < tile || shape.inter % tile != 0) {
        invalid(
            "dim " + std::to_string(shape.dim) + " and inter " + std::to_string(shape.inter) +
            ": both must be multiples of 32");
    }
    return PickTable(who, max_rows, max_picks_of(shape, max_rows), shape.experts);
}

class Bfp8Kernel final : public HostKernel {
public:
    Bfp8Kernel(const moe::MoeShape& shape, ThreadPool& pool, int max_rows) :
        shape_(shape),
        table_(table_of(shape, max_rows)),
        hidden_(shape.dim),
        inter_(shape.inter),
        x_bytes_(mxfp4::act_bytes(shape.dim)),
        h_bytes_(mxfp4::act_bytes(shape.inter)),
        matrix_stride_(bfp8_matrix_stride(shape.inter, shape.dim)),
        xa_(static_cast<std::size_t>(max_rows) * x_bytes_),
        ha_(static_cast<std::size_t>(table_.max_picks()) * h_bytes_),
        sweep_(pool, units(), shape.experts) {}

    ~Bfp8Kernel() override { sweep_.wait(); }
    Bfp8Kernel(const Bfp8Kernel&) = delete;
    Bfp8Kernel& operator=(const Bfp8Kernel&) = delete;

    void start(
        int layer,
        std::span<const float> x,
        int rows,
        std::span<const ColdPick> picks,
        std::span<float> y,
        int spin_us,
        const WaveReads& waves) override {
        if (sweep_.in_flight()) {
            throw std::logic_error(std::string(who) + "::start: a run is in flight");
        }
        const auto t0 = std::chrono::steady_clock::now();
        times_ = {t0, t0, t0, t0};
        const int n_picks = table_.prepare(layer, shape_.layers, x, rows, picks, y, hidden_);
        const int n_waves = table_.prepare_waves(waves);
        if (n_picks == 0) {
            std::fill(y.begin(), y.begin() + static_cast<std::ptrdiff_t>(rows) * hidden_, 0.0F);
            return;
        }
        x_data_ = x.data();
        y_data_ = y.data();
        n_rows_ = rows;
        SweepJob job;
        job.prologue_tasks = static_cast<std::size_t>((rows + prologue_rows - 1) / prologue_rows);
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
    SweepUnits units() {
        SweepUnits u;
        u.gate_up_units = inter_ / tile;
        u.down_blocks = hidden_ / tile;
        u.prologue = &Bfp8Kernel::round_task;
        u.gate_up = &Bfp8Kernel::gate_up_unit;
        u.down = &Bfp8Kernel::down_unit;
        u.ctx = this;
        return u;
    }

    const std::byte* x_row(int r) const { return xa_.as<std::byte>() + static_cast<std::size_t>(r) * x_bytes_; }
    std::byte* h_slot(int s) const { return ha_.as<std::byte>() + static_cast<std::size_t>(s) * h_bytes_; }

    // 1. x to bf16, once per row.
    static void round_task(void* ctx, std::size_t task, int /*worker*/) {
        const Bfp8Kernel& m = *static_cast<const Bfp8Kernel*>(ctx);
        const int r1 = std::min(m.n_rows_, static_cast<int>(task + 1) * prologue_rows);
        for (int r = static_cast<int>(task) * prologue_rows; r < r1; ++r) {
            mxfp4::round_row(
                m.x_data_ + static_cast<std::size_t>(r) * m.hidden_, m.hidden_, const_cast<std::byte*>(m.x_row(r)));
        }
    }

    // 2. g, u and h per (expert, tile row of N).
    static void gate_up_unit(void* ctx, int a, int tr, int /*worker*/) {
        const Bfp8Kernel& m = *static_cast<const Bfp8Kernel*>(ctx);
        const PickTable& t = m.table_;
        const int e = t.active()[a];
        const int* es = t.exp_start();
        const std::byte* gate = t.record(e);
        const std::byte* up = gate + m.matrix_stride_;
        const int k_tiles = m.hidden_ / tile;
        const float limit = m.shape_.swiglu_limit;
        alignas(64) float g[chunk][tile];
        alignas(64) float u[chunk][tile];
        alignas(64) float h[tile];
        const std::byte* acts[chunk];
        float* gp[chunk];
        float* up_[chunk];
        for (int i = 0; i < chunk; ++i) {
            gp[i] = g[i];
            up_[i] = u[i];
        }
        for (int s0 = es[e]; s0 < es[e + 1]; s0 += chunk) {
            const int n = std::min(chunk, es[e + 1] - s0);
            for (int i = 0; i < n; ++i) {
                acts[i] = m.x_row(t.slot_row()[s0 + i]);
            }
            bfp8::rows_dot(gate, k_tiles, tr, n, acts, gp);
            bfp8::rows_dot(up, k_tiles, tr, n, acts, up_);
            for (int i = 0; i < n; ++i) {
                mxfp4::h_block(g[i], u[i], t.slot_weight()[s0 + i], limit, h);
                mxfp4::round_row(h, tile, m.h_slot(s0 + i) + mxfp4::act_bytes(tile * tr));
            }
        }
    }

    // 3. y per 32 output columns: active expert a's W_down·h added into block c; the first zeroes it.
    static void down_unit(void* ctx, int a, int c, int /*worker*/) {
        const Bfp8Kernel& m = *static_cast<const Bfp8Kernel*>(ctx);
        const PickTable& t = m.table_;
        const int c0 = c * tile;
        const int hidden = m.hidden_;
        if (a == 0) {
            for (int r = 0; r < m.n_rows_; ++r) {
                std::fill_n(m.y_data_ + static_cast<std::size_t>(r) * hidden + c0, tile, 0.0F);
            }
        }
        const int e = t.active()[a];
        const int* es = t.exp_start();
        const std::byte* down = t.record(e) + 2 * m.matrix_stride_;
        alignas(64) float o[chunk][tile];
        const std::byte* acts[chunk];
        float* op[chunk];
        for (int i = 0; i < chunk; ++i) {
            op[i] = o[i];
        }
        for (int s0 = es[e]; s0 < es[e + 1]; s0 += chunk) {
            const int n = std::min(chunk, es[e + 1] - s0);
            for (int i = 0; i < n; ++i) {
                acts[i] = m.h_slot(s0 + i);
            }
            bfp8::rows_dot(down, m.inter_ / tile, c, n, acts, op);
            for (int i = 0; i < n; ++i) {
                float* yr = m.y_data_ + static_cast<std::size_t>(t.slot_row()[s0 + i]) * hidden + c0;
                for (int j = 0; j < tile; ++j) {
                    yr[j] += o[i][j];
                }
            }
        }
    }

    moe::MoeShape shape_;
    PickTable table_;
    int hidden_;  // K of gate and up, N of down
    int inter_;   // N of gate and up, K of down
    std::size_t x_bytes_, h_bytes_, matrix_stride_;
    Scratch xa_;  // max_rows × x_bytes_: x in bf16
    Scratch ha_;  // max_picks × h_bytes_: h per slot in bf16
    JobTimes times_;
    std::chrono::steady_clock::time_point started_;

    // The job in flight: its inputs, read by the units.
    const float* x_data_ = nullptr;
    float* y_data_ = nullptr;
    int n_rows_ = 0;

    Sweep sweep_;  // last: its destructor waits for a job before the scratch goes
};

class Bfp8Form final : public CodedPackForm {
public:
    Bfp8Form(const CodedPack& pack, const moe::MoeShape& shape) :
        CodedPackForm(pack, "HostForm (bfp8_b)"), shape_(shape) {
        shape_.layers = pack.layers();
        shape_.experts = pack.experts();
    }

    FormKind kind() const override { return FormKind::bfp8_b; }
    std::uint64_t scratch_bytes(int max_rows) const override { return bfp8_scratch_bytes(shape_, max_rows); }
    std::unique_ptr<HostKernel> make_kernel(ThreadPool& pool, int max_rows) const override {
        require_mxfp4_cpu_features(who);
        if (pack_.form() != CodedForm::bfp8_b) {
            invalid("the Coded Pack's form is not bfp8_b");
        }
        check_regions(
            shape_.dim, shape_.inter, bfp8_matrix_stride(shape_.inter, shape_.dim), bfp8_record_bytes(shape_), who);
        return make_bfp8_kernel(shape_, pool, max_rows);
    }

private:
    moe::MoeShape shape_;  // the Model's, with the pack's layers and experts
};

}  // namespace

std::unique_ptr<HostForm> make_bfp8_form(const CodedPack& pack, const moe::MoeShape& shape) {
    return std::make_unique<Bfp8Form>(pack, shape);
}

std::unique_ptr<HostKernel> make_bfp8_kernel(const moe::MoeShape& shape, ThreadPool& pool, int max_rows) {
    return std::make_unique<Bfp8Kernel>(shape, pool, max_rows);
}

std::size_t bfp8_scratch_bytes(const moe::MoeShape& shape, int max_rows) {
    const int picks = max_picks_of(shape, max_rows);
    const auto rows = static_cast<std::size_t>(std::max(max_rows, 1));
    return rows * mxfp4::act_bytes(shape.dim) + static_cast<std::size_t>(picks) * mxfp4::act_bytes(shape.inter) +
           PickTable::bytes_for(std::max(max_rows, 1), picks, std::max(shape.experts, 1)) + fixed_bytes;
}

}  // namespace ttiom::host::detail
