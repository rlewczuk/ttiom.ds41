// SPDX-License-Identifier: Apache-2.0

#include "models/qwen4/dense/gr.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/matmul/matmul.hpp>

#include "dense/compute_config.hpp"
#include "dense/eager_mode.hpp"
#include "dense/tensor_helpers.hpp"
#include "ttiom/ops/block_norm.hpp"
#include "ttiom/ops/hc_post.hpp"
#include "ttiom/ops/hc_pre.hpp"

namespace ttiom::models::qwen4 {

namespace {

constexpr int kInjectWidth = kStreams * dense::kColumnPitch;  // the inject columns of input_mix_weight_down: 128
constexpr float kInvStreams = 1.0f / kStreams;

ttnn::Tensor zeros(StageEnv& env, int width, ttnn::DataType dtype) {
    return ttnn::zeros(
        ttnn::Shape({1, 1, static_cast<std::uint32_t>(env.R), static_cast<std::uint32_t>(width)}),
        dtype,
        ttnn::Layout::TILE,
        std::ref(env.device),
        tt::tt_metal::MemoryConfig{});
}

// [1,1,R,width] fp32 holding `value` at the given columns of every row, 0 elsewhere.
ttnn::Tensor constant_columns(StageEnv& env, int width, const std::vector<int>& columns, float value) {
    const auto w = static_cast<std::size_t>(width);
    std::vector<float> v(static_cast<std::size_t>(env.R) * w, 0.0f);
    for (std::size_t r = 0; r < static_cast<std::size_t>(env.R); ++r) {
        for (const int c : columns) {
            v[(r * w) + static_cast<std::size_t>(c)] = value;
        }
    }
    const tt::tt_metal::TensorSpec spec(
        ttnn::Shape({1, 1, static_cast<std::uint32_t>(env.R), static_cast<std::uint32_t>(width)}),
        tt::tt_metal::TensorLayout(
            ttnn::DataType::FLOAT32, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
    return ttnn::Tensor::from_vector(v, spec, &env.device);
}

// A read's scratch, shared by the reads of one program: at R 2,048 under hc, xn and g are 64 MB each.
struct GrScratch {
    ttnn::Tensor xn;       // [R, 4·hidden]: the normalized streams, fp32 under hc, else bf16
    ttnn::Tensor di;       // [R, lowrank + 128] fp32: [down ‖ inject]
    ttnn::Tensor down;     // [R, lowrank] fp32
    ttnn::Tensor act;      // [R, lowrank]: silu(down / 4), fp32 under hc, else bf16
    ttnn::Tensor g;        // [R, 4·hidden] fp32: the gate, then g ⊙ xn
    ttnn::Tensor quarter;  // [R, 128] fp32: the pre-mix, 1 / 4 at columns 32s
};

class GrRead final : public Stage {
public:
    GrRead(StageEnv& env, GrReadSpec spec) :
        env_(env),
        spec_(std::move(spec)),
        eps_(static_cast<float>(env.args.rms_norm_eps)),
        group_(static_cast<std::uint32_t>(env.args.hidden_size)),
        act_dtype_(env.precision.hc ? ttnn::DataType::FLOAT32 : ttnn::DataType::BFLOAT16),
        compute_(dense::matmul_config(
            env.precision.hc ? tt::tt_metal::MathFidelity::HiFi4 : tt::tt_metal::MathFidelity::HiFi2)) {
        if (spec_.share != nullptr) {
            const auto* other = dynamic_cast<const GrRead*>(spec_.share);
            if (other == nullptr) {
                throw std::invalid_argument("qwen4 gr: a read shares the scratch of a stage that is no GR read");
            }
            s_ = other->s_;
        } else {
            const int streams = env.args.hc_count * env.args.hidden_size, lowrank = env.args.hc_lowrank;
            std::vector<int> columns;
            for (int s = 0; s < env.args.hc_count; ++s) {
                columns.push_back(s * dense::kColumnPitch);
            }
            s_ = std::make_shared<GrScratch>(GrScratch{
                .xn = zeros(env, streams, act_dtype_),
                .di = zeros(env, lowrank + kInjectWidth, ttnn::DataType::FLOAT32),
                .down = zeros(env, lowrank, ttnn::DataType::FLOAT32),
                .act = zeros(env, lowrank, act_dtype_),
                .g = zeros(env, streams, ttnn::DataType::FLOAT32),
                .quarter = constant_columns(env, kInjectWidth, columns, kInvStreams)});
        }
    }

    void run(int layer) override {
        GrScratch& s = *s_;
        const std::string& p = spec_.points;
        const ttnn::Tensor& norm = weight(layer, "hc_norm.weight");
        // The Pack's down_inject is input_mix_weight_down with block_inject_weight at columns lowrank + 32s.
        const char* down_name = spec_.post != nullptr ? "down_inject.weight" : "input_mix_weight_down.weight";
        const ttnn::Tensor& down_w = weight(layer, down_name);
        const ttnn::Tensor& up_w = weight(layer, "input_mix_weight_up.weight");
        const std::uint32_t lowrank = s.down.logical_shape()[-1];
        const std::uint32_t want = lowrank + (spec_.post != nullptr ? kInjectWidth : 0);
        if (down_w.logical_shape()[-1] != want) {
            throw std::logic_error(
                "qwen4 gr: " + spec_.weights + down_name + " has " + std::to_string(down_w.logical_shape()[-1]) +
                " columns, the read takes " + std::to_string(want));
        }

        ops::block_norm(spec_.in, norm, eps_, s.xn, group_, true);
        env_.point(p + ".gr.norm", layer, s.xn);
        ttnn::Tensor& di = spec_.post != nullptr ? s.di : s.down;
        matmul(s.xn, down_w, di);
        if (spec_.post != nullptr) {
            const std::uint32_t R = env_.R;
            ttnn::slice(
                s.di,
                ttsl::SmallVector<std::uint32_t>{0, 0, 0, 0},
                ttsl::SmallVector<std::uint32_t>{1, 1, R, lowrank},
                ttsl::SmallVector<std::uint32_t>{1, 1, 1, 1},
                std::nullopt,
                s.down);
        }
        env_.point(p + ".gr.down", layer, s.down);
        ttnn::multiply(s.down, kInvStreams, act_dtype_, std::nullopt, s.act);
        ttnn::silu(s.act, std::nullopt, s.act);
        matmul(s.act, up_w, s.g);
        env_.point(p + ".gr.up", layer, s.g);
        sigmoid(s.g);
        // An fp32 output: with a bf16 output and a bf16 operand, binary_ng reads the fp32 operand at TF32.
        ttnn::multiply(s.g, s.xn, ttnn::DataType::FLOAT32, std::nullopt, s.g);
        ops::hc_pre(s.g, s.quarter, spec_.x32);
        env_.point(p + ".x", layer, spec_.x32);  // before the cast, so an override reaches x too
        if (spec_.x != nullptr) {
            ttnn::typecast(spec_.x32, ttnn::DataType::BFLOAT16, std::nullopt, *spec_.x);
        }
        if (spec_.post != nullptr) {
            ttnn::Tensor& post = *spec_.post;
            const std::uint32_t R = env_.R;
            ttnn::slice(
                s.di,
                ttsl::SmallVector<std::uint32_t>{0, 0, 0, lowrank},
                ttsl::SmallVector<std::uint32_t>{1, 1, R, lowrank + kInjectWidth},
                ttsl::SmallVector<std::uint32_t>{1, 1, 1, 1},
                std::nullopt,
                post);
            env_.point(p + ".gr.inject", layer, post, post_map());
            ttnn::multiply(post, kInvStreams, std::nullopt, std::nullopt, post);
            sigmoid(post);
            ttnn::multiply(post, 2.0f, std::nullopt, std::nullopt, post);
            env_.point(p + ".post", layer, post, post_map());
        }
    }

private:
    const ttnn::Tensor& weight(int layer, const char* name) const {
        const std::string full = spec_.weights + name;
        return spec_.top ? env_.top(full) : env_.weight(layer, full);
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

    static void sigmoid(ttnn::Tensor& t) {
        ttnn::sigmoid(
            t,
            static_cast<int>(ttnn::operations::unary::VecMode::RC),
            ttnn::operations::unary::SigmoidMode::ACCURATE,
            std::nullopt,
            t);
    }

    StageEnv& env_;
    GrReadSpec spec_;
    float eps_;
    std::uint32_t group_;
    ttnn::DataType act_dtype_;
    ttnn::ComputeKernelConfig compute_;
    std::shared_ptr<GrScratch> s_;
};

// Precision::hc changes nothing here: hc_post is fp32 throughout and y (attn_y, ffn_y) is fp32 at both.
class GrWrite final : public Stage {
public:
    GrWrite(StageEnv& env, ttnn::Tensor& y, ttnn::Tensor& residual, ttnn::Tensor& post, ttnn::Tensor& out) :
        y_(y), residual_(residual), post_(post), out_(out), comb_(identity(env)) {}

    void run(int /*layer*/) override { ops::hc_post(y_, residual_, post_, comb_, out_); }

private:
    // comb[4i + j] = (i == j): stream j's residual is stream j's.
    static ttnn::Tensor identity(StageEnv& env) {
        const int n = env.args.hc_count;
        std::vector<int> columns;
        for (int i = 0; i < n; ++i) {
            columns.push_back(((n * i) + i) * dense::kColumnPitch);
        }
        return constant_columns(env, n * n * dense::kColumnPitch, columns, 1.0f);
    }

    // References to the program's buffers, so bind_chunk redirects them.
    ttnn::Tensor &y_, &residual_, &post_, &out_;
    ttnn::Tensor comb_;
};

}  // namespace

const dense::PointMap* post_map() {
    static const dense::PointMap map{
        .golden_width = kStreams, .to_golden = {}, .from_golden = {}, .column_pitch = dense::kColumnPitch};
    return &map;
}

std::unique_ptr<Stage> make_gr_read(StageEnv& env, GrReadSpec spec) {
    return std::make_unique<GrRead>(env, std::move(spec));
}

std::unique_ptr<Stage> make_gr_read(StageEnv& env, Sublayer sublayer, const Stage* share) {
    Buffers& b = env.buffers;
    const bool attn = sublayer == Sublayer::attn;
    return make_gr_read(
        env,
        GrReadSpec{
            .points = attn ? "attn" : "ffn",
            .weights = attn ? "attn_hyper_connection." : "mlp_hyper_connection.",
            .top = false,
            .in = attn ? b.streams : b.mid,
            .x = attn ? &b.attn_x : &b.ffn_x,
            .x32 = attn ? b.attn_x32 : b.ffn_x32,
            .post = attn ? &b.attn_post : &b.ffn_post,
            .share = share});
}

std::unique_ptr<Stage> make_gr_write(StageEnv& env, Sublayer sublayer) {
    Buffers& b = env.buffers;
    if (sublayer == Sublayer::attn) {
        return std::make_unique<GrWrite>(env, b.attn_y, b.streams, b.attn_post, b.mid);
    }
    return std::make_unique<GrWrite>(env, b.ffn_y, b.mid, b.ffn_post, b.streams);
}

}  // namespace ttiom::models::qwen4
