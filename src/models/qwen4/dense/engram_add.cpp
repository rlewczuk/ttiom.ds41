// SPDX-License-Identifier: Apache-2.0

#include "models/qwen4/dense/engram_add.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp>
#include <ttnn/operations/data_movement/transpose/transpose.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/reduction/generic/generic_reductions.hpp>

#include "dense/compute_config.hpp"
#include "dense/tensor_helpers.hpp"
#include "models/qwen4/dense/engram_history.hpp"
#include "ttiom/ops/block_norm.hpp"
#include "ttiom/ops/row_write.hpp"

namespace ttiom::models::qwen4 {

namespace {

constexpr std::uint32_t kGroup = kWidth;            // a stream's columns: the norms' group, the gate's sum
constexpr std::uint32_t kWide = kStreams * kWidth;  // 8,192
constexpr int kTaps = 4;                            // ple_conv_kernel_size
constexpr int kDilation = 3;                        // HF's conv dilation: tap k reads n[p − 9 + 3k]
constexpr float kClamp = 1e-6f;                     // HF's max(|gate|, 1e-6)
constexpr std::uint32_t kRowsWidth = kWidth;        // the staged rows: 16 rows of 128 values

std::string tap_name(int j) { return "engram.tap" + std::to_string(j); }
std::string tap_history_name(int j) { return tap_name(j) + ".history"; }
constexpr const char* kHistoryWrite = "engram.history";

ttnn::Tensor zeros(StageEnv& env, const ttnn::Shape& shape, ttnn::Layout layout = ttnn::Layout::TILE) {
    return ttnn::zeros(shape, ttnn::DataType::FLOAT32, layout, std::ref(env.device), tt::tt_metal::MemoryConfig{});
}

ttnn::Tensor rows_of(StageEnv& env, std::uint32_t width, ttnn::Layout layout = ttnn::Layout::TILE) {
    return zeros(env, ttnn::Shape({1, 1, static_cast<std::uint32_t>(env.R), width}), layout);
}

// fp32 operands on binary_ng's SFPU kernels, every operand unpacked to fp32 (the FPU kernel reads an fp32 operand at
// TF32): multiply with fast_and_approximate_mode = false; add takes the SFPU for two fp32 operands by default (and
// refuses the flag for an fp32 output).
void mul(const ttnn::Tensor& a, const ttnn::Tensor& b, const ttnn::Tensor& out) {
    ttnn::multiply(a, b, std::nullopt, std::nullopt, out, {}, {}, {}, /*fast_and_approximate_mode=*/false);
}
void add(const ttnn::Tensor& a, const ttnn::Tensor& b, const ttnn::Tensor& out) {
    ttnn::add(a, b, std::nullopt, std::nullopt, out);
}

class UnloadedEngram final : public EngramStage {
public:
    void run(int layer, const ttnn::Tensor&) override {
        throw std::logic_error(
            "qwen4 engram: rows for layer " + std::to_string(layer) +
            " but the recipe loaded no Engram (Context::engram_layers empty)");
    }
};

class EngramAdd final : public EngramStage {
public:
    EngramAdd(StageEnv& env, EngramHistory& history) :
        env_(env),
        history_(history),
        eps_(static_cast<float>(env.args.rms_norm_eps)),
        // One fidelity for either Device Pack dtype of key_proj and value_proj (bfp8_b, or bf16 under --dense-bf16):
        // the stage names neither.
        compute_(dense::matmul_config(tt::tt_metal::MathFidelity::HiFi4)) {
        const auto R = static_cast<std::uint32_t>(env.R);
        if (env.args.hc_count != kStreams || env.args.ple_embed_dim != kWidth ||
            env.args.ple_conv_kernel_size != kTaps || R % 32 != 0) {
            throw std::invalid_argument("qwen4 engram: a model other than 4 streams of 2,048, kernel 4, or R % 32");
        }
        X_ = rows_of(env, kWide);
        A_ = rows_of(env, kWide);
        C_ = rows_of(env, kWide);
        value_ = rows_of(env, kWidth);
        tap_ = rows_of(env, kWide, ttnn::Layout::ROW_MAJOR);
        gate_ = zeros(env, ttnn::Shape({R / 32, kStreams, 32, 1}));
        for (const int L : env.args.engram_layers) {
            if (env.options.layers &&
                std::find(env.options.layers->begin(), env.options.layers->end(), L) == env.options.layers->end()) {
                continue;  // not loaded: run's weight lookup names the layer
            }
            conv_.emplace(L, conv_rows(env, L));
        }
        for (int j = 1; j < kTaps; ++j) {
            env.tables.add(tap_name(j), {R});
            env.tables.add(tap_history_name(j), {static_cast<std::uint32_t>(EngramHistory::kSlots * history.sets())});
        }
        env.tables.add(kHistoryWrite, {R});
    }

    void run(int layer, const ttnn::Tensor& rows) override {
        const auto R = static_cast<std::uint32_t>(env_.R);
        if (rows.logical_shape() != ttnn::Shape({1, 1, R, kRowsWidth}) || rows.dtype() != ttnn::DataType::BFLOAT16 ||
            rows.layout() != ttnn::Layout::ROW_MAJOR) {
            throw std::logic_error(
                "qwen4 engram: layer " + std::to_string(layer) + "'s rows are not [1,1," + std::to_string(R) + "," +
                std::to_string(kRowsWidth) + "] bf16 ROW_MAJOR");
        }
        const std::string w = "ple.";
        const auto conv = conv_.find(layer);
        if (conv == conv_.end()) {
            (void)env_.weight(layer, w + "conv1d.weight");  // throws, naming the layer
            throw std::logic_error("qwen4 engram: no conv weights of layer " + std::to_string(layer));
        }
        ttnn::Tensor& streams = env_.buffers.streams;
        StepTables& tables = env_.tables;

        // key, value: bf16 rows times the Pack's weights, fp32 accumulation and output.
        {
            const ttnn::Tensor x = ttnn::tilize_with_zero_padding(rows);
            matmul(x, env_.weight(layer, w + "key_proj.weight"), X_);
            matmul(x, env_.weight(layer, w + "value_proj.weight"), value_);
        }
        env_.point("engram.value", layer, value_);
        ops::block_norm(X_, env_.weight(layer, w + "norm_key.weight"), eps_, A_, kGroup, true);
        env_.point("engram.key", layer, A_);
        ops::block_norm(streams, env_.weight(layer, w + "norm_query.weight"), eps_, X_, kGroup, true);
        env_.point("engram.query", layer, X_);

        // The gate per (row, stream): d = Σ_2048 key·query / √2048, sigmoid(sign(d) · √max(|d|, 1e-6)). Viewed as
        // [R/32, 4, 32, 2048] (tile row, stream), the streams are dim 1. The sums are the column sums of the
        // transpose: tt-metal's fp32 SFPU row SUM adds a tile's row groups in different trees, so a row's bits would
        // depend on its row in the tile; the column SUM runs one sequence in every lane (DeepSeek's EngramAdd).
        mul(A_, X_, A_);
        const ttnn::Shape four({R / 32, kStreams, 32, kGroup});
        {
            const ttnn::Tensor d =
                ttnn::transpose(ttnn::sum(ttnn::transpose(dense::page_view(A_, four), -2, -1), -2, true), -2, -1);
            ttnn::multiply(d, 1.0f / std::sqrt(static_cast<float>(kGroup)), std::nullopt, std::nullopt, gate_);
            ttnn::abs(gate_, std::nullopt, d);
            ttnn::relu_min(d, kClamp, std::nullopt, d);
            ttnn::sqrt(d, false, std::nullopt, d);
            ttnn::sign(gate_, std::nullopt, gate_);  // sign(0) = 0: sigmoid(0) at d = 0, as HF
            mul(gate_, d, gate_);
            ttnn::sigmoid(
                gate_,
                static_cast<int>(ttnn::operations::unary::VecMode::RC),
                ttnn::operations::unary::SigmoidMode::ACCURATE,
                std::nullopt,
                gate_);
        }
        // gated = value (broadcast over the streams) · gate (broadcast over the columns).
        mul(dense::page_view(value_, ttnn::Shape({R / 32, 1, 32, kGroup})), gate_, dense::page_view(X_, four));
        env_.point("engram.gated", layer, X_);
        ops::block_norm(X_, env_.weight(layer, w + "norm_conv.weight"), eps_, A_, kGroup, true);
        env_.point("engram.conv_in", layer, A_);

        // conv = Σ_k w_k ⊙ n[p − 9 + 3k]: k = 3 is the row itself; tap j = 3 − k is the row 3j positions back, from
        // this step's rows or the Session's history (write_rows scatters both into tap_, per the step tables). The
        // history is read before this step's rows are written into it.
        const std::array<ttnn::Tensor, kTaps>& cw = conv->second;
        const ttnn::Tensor n = ttnn::untilize(A_);
        mul(A_, cw[kTaps - 1], C_);
        for (int j = 1; j < kTaps; ++j) {
            ops::write_rows(n, tables.tensor(tap_name(j)), tap_, 0);
            ops::write_rows(history_.tensor(), tables.tensor(tap_history_name(j)), tap_, 0);
            const ttnn::Tensor t = ttnn::tilize_with_zero_padding(tap_);
            mul(t, cw[static_cast<std::size_t>(kTaps - 1 - j)], t);
            add(C_, t, C_);
        }
        ops::write_rows(n, tables.tensor(kHistoryWrite), history_.tensor(), 0);
        ttnn::silu(C_, std::nullopt, C_);
        add(X_, C_, C_);
        env_.point("engram.out", layer, C_);
        add(streams, C_, streams);
    }

    // Per row i: Session s, position p; f_s and r_s the Session's first position and row in the step. Tap j of row r'
    // at p': p' − 3j >= f_s reads row r' − 3j (tap<j>[r' − 3j] = r'), else history row 9s + ((p' − 3j) mod 9)
    // (tap<j>.history[that] = r'). The history takes each Session's last ≤ 9 rows (engram.history[r] = 9s + p mod 9).
    // Every other entry skip_row.
    void tables(const dense::Step& step, int chunk, StepTables& t) override {
        const int rows = static_cast<int>(step.tokens.size());
        const int sets = history_.sets();
        std::array<std::vector<std::uint32_t>*, kTaps> tap{}, hist{};
        for (int j = 1; j < kTaps; ++j) {
            tap[j] = &t.host(tap_name(j), chunk);
            hist[j] = &t.host(tap_history_name(j), chunk);
            std::fill(tap[j]->begin(), tap[j]->end(), ops::skip_row);
            std::fill(hist[j]->begin(), hist[j]->end(), ops::skip_row);
        }
        std::vector<std::uint32_t>& write = t.host(kHistoryWrite, chunk);
        std::fill(write.begin(), write.end(), ops::skip_row);

        struct Run {
            int first_row = -1, last_row = -1;
            std::int64_t first_pos = 0;
        };
        std::vector<Run> runs(static_cast<std::size_t>(sets));
        std::vector<int> session(static_cast<std::size_t>(rows));
        std::vector<std::int64_t> pos(static_cast<std::size_t>(rows));
        for (int i = 0; i < rows; ++i) {
            const auto u = static_cast<std::size_t>(i);
            const int s = step.sessions.empty() ? 0 : step.sessions[u];
            const std::int64_t p = step.positions.empty() ? step.start_pos + i : step.positions[u];
            if (s < 0 || s >= sets) {
                throw std::invalid_argument(
                    "qwen4 engram: row " + std::to_string(i) + "'s Session " + std::to_string(s) + " outside [0, " +
                    std::to_string(sets) + ")");
            }
            Run& run = runs[static_cast<std::size_t>(s)];
            if (run.first_row < 0) {
                run = {.first_row = i, .last_row = i, .first_pos = p};
            } else if (run.last_row != i - 1 || pos[u - 1] != p - 1) {
                throw std::invalid_argument(
                    "qwen4 engram: Session " + std::to_string(s) + "'s rows are not contiguous at consecutive " +
                    "positions (row " + std::to_string(i) + ", position " + std::to_string(p) + ")");
            } else {
                run.last_row = i;
            }
            session[u] = s;
            pos[u] = p;
        }
        const auto slot = [](int s, std::int64_t p) {
            return static_cast<std::uint32_t>(
                (std::int64_t{EngramHistory::kSlots} * s) +
                (((p % EngramHistory::kSlots) + EngramHistory::kSlots) % EngramHistory::kSlots));
        };
        for (int i = 0; i < rows; ++i) {
            const auto u = static_cast<std::size_t>(i);
            const Run& run = runs[static_cast<std::size_t>(session[u])];
            for (int j = 1; j < kTaps; ++j) {
                const std::int64_t q = pos[u] - (std::int64_t{kDilation} * j);
                if (q >= run.first_pos) {
                    (*tap[j])[u - static_cast<std::size_t>(kDilation * j)] = static_cast<std::uint32_t>(i);
                } else {
                    (*hist[j])[slot(session[u], q)] = static_cast<std::uint32_t>(i);
                }
            }
            if (i > run.last_row - EngramHistory::kSlots) {
                write[u] = slot(session[u], pos[u]);
            }
        }
    }

private:
    // conv1d [4, 8192] bf16 (row k = tap k) as four [1,1,1,8192] fp32 rows, read once here (bf16 widens exactly).
    static std::array<ttnn::Tensor, kTaps> conv_rows(StageEnv& env, int layer) {
        const ttnn::Tensor& w = env.weight(layer, "ple.conv1d.weight");
        const std::vector<bfloat16> v = w.to_vector<bfloat16>();
        if (v.size() != std::size_t{kTaps} * kWide) {
            throw std::invalid_argument(
                "qwen4 engram: layers." + std::to_string(layer) + ".ple.conv1d.weight has " + std::to_string(v.size()) +
                " values, not 4 × 8,192");
        }
        const tt::tt_metal::TensorSpec spec(
            ttnn::Shape({1, 1, 1, kWide}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::FLOAT32, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
        std::array<ttnn::Tensor, kTaps> out;
        for (std::size_t k = 0; k < kTaps; ++k) {
            std::vector<float> row(kWide);
            for (std::size_t c = 0; c < kWide; ++c) {
                row[c] = static_cast<float>(v[(k * kWide) + c]);
            }
            out[k] = ttnn::Tensor::from_vector(std::move(row), spec, &env.device);
        }
        return out;
    }

    void matmul(const ttnn::Tensor& a, const ttnn::Tensor& w, ttnn::Tensor& out) const {
        ttnn::matmul(
            a,
            w,
            false,
            false,
            std::nullopt,
            ttnn::DataType::FLOAT32,
            std::nullopt,
            std::nullopt,
            compute_,
            std::nullopt,
            std::nullopt,
            out);
    }

    StageEnv& env_;
    EngramHistory& history_;
    float eps_;
    ttnn::ComputeKernelConfig compute_;
    // fp32 TILE [1,1,R,8192] unless said: X key, then query, then gated; A key's norm, then key·query, then n; C the
    // conv, then the output; value [R, 2048]; tap_ [R, 8192] ROW_MAJOR, a tap's rows; gate_ [R/32, 4, 32, 1].
    ttnn::Tensor X_, A_, C_, value_, tap_, gate_;
    std::map<int, std::array<ttnn::Tensor, kTaps>> conv_;  // by Engram layer
};

}  // namespace

std::unique_ptr<EngramStage> make_engram_add(StageEnv& env) {
    auto* history = dynamic_cast<EngramHistory*>(env.state.engram.get());
    if (history == nullptr) {
        return std::make_unique<UnloadedEngram>();
    }
    return std::make_unique<EngramAdd>(env, *history);
}

}  // namespace ttiom::models::qwen4
