// SPDX-License-Identifier: Apache-2.0

#include "models/qwen4/dense/gdn.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <ttnn/operations/experimental/reshape/view.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/experimental/kda/sigmoid_gated_rms_norm/sigmoid_gated_rms_norm.hpp>
#include <ttnn/operations/matmul/matmul.hpp>

#include "dense/compute_config.hpp"
#include "dense/tensor_helpers.hpp"
#include "models/qwen4/dense/gdn_state.hpp"
#include "models/qwen4/dense/gdn_tables.hpp"
#include "ttiom/ops/gdn_step.hpp"

namespace ttiom::models::qwen4 {

namespace {

constexpr std::uint32_t kKeyHeads = 16, kHeads = 32, kDim = 128, kTaps = 4;
constexpr std::uint32_t kChannels = (2 * kKeyHeads + kHeads) * kDim;  // qkv: q ‖ k ‖ v, 8,192
constexpr std::uint32_t kValue = kHeads * kDim;                       // z, the core output: 4,096
constexpr const char* kParts = "gdn.parts";
constexpr float kSoftplusBeta = 1.0f, kSoftplusThreshold = 20.0f;  // torch's F.softplus defaults

tt::tt_metal::TensorSpec spec(ttnn::Shape shape, ttnn::DataType dtype, ttnn::Layout layout = ttnn::Layout::TILE) {
    return {
        std::move(shape),
        tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout), tt::tt_metal::MemoryConfig{})};
}

// A bf16 Pack weight's values, widened exactly; std::invalid_argument unless it holds n.
std::vector<float> values(StageEnv& env, int layer, const std::string& name, std::size_t n) {
    const ttnn::Tensor& w = env.weight(layer, "linear_attn." + name);
    if (w.dtype() != ttnn::DataType::BFLOAT16) {
        throw std::invalid_argument(
            "qwen4 gdn: layers." + std::to_string(layer) + ".linear_attn." + name + " is not bf16");
    }
    const std::vector<bfloat16> v = w.to_vector<bfloat16>();
    if (v.size() != n) {
        throw std::invalid_argument(
            "qwen4 gdn: layers." + std::to_string(layer) + ".linear_attn." + name + " has " + std::to_string(v.size()) +
            " values, not " + std::to_string(n));
    }
    return {v.begin(), v.end()};
}

// fp32 operands on binary_ng's SFPU kernels (engram_add.cpp's note): multiply with fast_and_approximate_mode = false.
void mul(const ttnn::Tensor& a, const ttnn::Tensor& b, const ttnn::Tensor& out) {
    ttnn::multiply(a, b, std::nullopt, std::nullopt, out, {}, {}, {}, /*fast_and_approximate_mode=*/false);
}

// A layer's load-time constants.
struct LayerConsts {
    ttnn::Tensor neg_a, dt_bias;  // −exp(A_log) and dt_bias: [1,1,1,32] fp32 TILE
    ttnn::Tensor conv_w;          // [1,1,4,8192] ROW_MAJOR in qkv's dtype, row j = tap j
    ttnn::Tensor norm_w;          // [128] bf16 TILE
};

// The stage's shape-free part: constants, in-projections, gates, gated norm and out_proj (CHUNK reuses it).
class GdnCommon {
public:
    GdnCommon(StageEnv& env, GdnVariant variant) :
        env_(env),
        variant_(variant),
        qkv_dtype_(variant == GdnVariant::A ? ttnn::DataType::BFLOAT16 : ttnn::DataType::FLOAT32),
        eps_(static_cast<float>(env.args.rms_norm_eps)),
        // One fidelity for either Pack dtype of in_proj_z/a/b (bfp8_b, or bf16 under --dense-bf16): the stage names
        // neither.
        matmul_(dense::matmul_config(tt::tt_metal::MathFidelity::HiFi4)),
        norm_{
            .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
            .math_approx_mode = false,
            .fp32_dest_acc_en = true,
            .packer_l1_acc = false},  // the gated norm refuses packer_l1_acc
        qkv_(scratch(env, kChannels, qkv_dtype_)),
        z_(scratch(env, kValue, ttnn::DataType::BFLOAT16)),
        a_(scratch(env, kHeads, ttnn::DataType::FLOAT32)),
        b_(scratch(env, kHeads, ttnn::DataType::FLOAT32)),
        g_(scratch(env, kHeads, ttnn::DataType::FLOAT32)),
        beta_(scratch(env, kHeads, ttnn::DataType::FLOAT32)),
        z3_(ttnn::experimental::view(z_, ttnn::Shape({1, static_cast<std::uint32_t>(env.R), kValue}))) {
        const Qwen4Args& a = env.args;
        if (a.linear_num_key_heads != static_cast<int>(kKeyHeads) ||
            a.linear_num_value_heads != static_cast<int>(kHeads) || a.linear_key_head_dim != static_cast<int>(kDim) ||
            a.linear_value_head_dim != static_cast<int>(kDim) || a.linear_conv_kernel_dim != static_cast<int>(kTaps) ||
            a.output_gate_type != "sigmoid" || env.R % 32 != 0) {
            throw std::invalid_argument(
                "qwen4 gdn: a model other than 16 key and 32 value heads of 128, conv kernel 4 and a sigmoid output "
                "gate, or R % 32");
        }
        for (std::size_t L = 0; L < a.layer_types.size(); ++L) {
            const int layer = static_cast<int>(L);
            if (a.layer_types[L] != "linear_attention" ||
                (env.options.layers && std::find(env.options.layers->begin(), env.options.layers->end(), layer) ==
                                           env.options.layers->end())) {
                continue;  // not loaded: run's weight lookup names the layer
            }
            consts_.emplace(layer, load(layer));
        }
    }

    StageEnv& env() { return env_; }
    ttnn::Tensor& qkv() { return qkv_; }
    ttnn::Tensor& g() { return g_; }
    ttnn::Tensor& beta() { return beta_; }

    // The layer's constants; an unloaded layer throws std::logic_error naming it.
    const LayerConsts& consts(int layer) const {
        const auto it = consts_.find(layer);
        if (it == consts_.end()) {
            (void)env_.weight(layer, "linear_attn.A_log");  // throws, naming the layer
            throw std::logic_error("qwen4 gdn: layer " + std::to_string(layer) + " is not a GDN layer");
        }
        return it->second;
    }

    // In-projections and gates: qkv, z, a, b, then g = −exp(A_log) · softplus(a + dt_bias), β = sigmoid(b).
    void project(int layer, const LayerConsts& k) {
        const std::string w = "linear_attn.";
        ttnn::Tensor& x = env_.buffers.attn_x;
        matmul(
            variant_ == GdnVariant::A ? x : env_.buffers.attn_x32, env_.weight(layer, w + "in_proj_qkv.weight"), qkv_);
        env_.point("gdn.qkv", layer, qkv_);
        matmul(x, env_.weight(layer, w + "in_proj_z.weight"), z_);
        env_.point("gdn.z", layer, z_);
        matmul(x, env_.weight(layer, w + "in_proj_a.weight"), a_);
        env_.point("gdn.a", layer, a_);
        matmul(x, env_.weight(layer, w + "in_proj_b.weight"), b_);
        env_.point("gdn.b", layer, b_);
        ttnn::add(a_, k.dt_bias, std::nullopt, std::nullopt, g_);
        ttnn::softplus(g_, kSoftplusBeta, kSoftplusThreshold, std::nullopt, g_);
        mul(g_, k.neg_a, g_);
        env_.point("gdn.g", layer, g_);
        ttnn::sigmoid(
            b_,
            static_cast<int>(ttnn::operations::unary::VecMode::RC),
            ttnn::operations::unary::SigmoidMode::ACCURATE,
            std::nullopt,
            beta_);
        env_.point("gdn.beta", layer, beta_);
    }

    // o ([32, R, 128] head-major, fp32) → the gated norm (bf16, the stage's one transient) → out_proj into attn_y.
    void output(int layer, const LayerConsts& k, const ttnn::Tensor& o) {
        const ttnn::Tensor normed = ttnn::experimental::kda::sigmoid_gated_rms_norm(
            o, z3_, k.norm_w, kHeads, eps_, std::nullopt, norm_, ttnn::DataType::BFLOAT16);
        ttnn::Tensor flat =
            ttnn::experimental::view(normed, ttnn::Shape({1, 1, static_cast<std::uint32_t>(env_.R), kValue}));
        env_.point("gdn.normed", layer, flat);
        matmul(flat, env_.weight(layer, "linear_attn.out_proj.weight"), env_.buffers.attn_y);
    }

private:
    LayerConsts load(int layer) {
        LayerConsts k;
        std::vector<float> a_log = values(env_, layer, "A_log", kHeads);
        for (float& v : a_log) {
            v = -std::exp(v);
        }
        const ttnn::Shape row({1, 1, 1, kHeads});
        k.neg_a = ttnn::Tensor::from_vector(std::move(a_log), spec(row, ttnn::DataType::FLOAT32), &env_.device);
        k.dt_bias = ttnn::Tensor::from_vector(
            values(env_, layer, "dt_bias", kHeads), spec(row, ttnn::DataType::FLOAT32), &env_.device);
        const ttnn::Shape conv({1, 1, kTaps, kChannels});
        std::vector<float> taps = values(env_, layer, "conv1d.weight", std::size_t{kTaps} * kChannels);
        if (qkv_dtype_ == ttnn::DataType::FLOAT32) {
            k.conv_w = ttnn::Tensor::from_vector(
                std::move(taps), spec(conv, ttnn::DataType::FLOAT32, ttnn::Layout::ROW_MAJOR), &env_.device);
        } else {
            const std::vector<bfloat16> bf(taps.begin(), taps.end());  // exact: the values were bf16
            k.conv_w = ttnn::Tensor::from_vector(
                bf, spec(conv, ttnn::DataType::BFLOAT16, ttnn::Layout::ROW_MAJOR), &env_.device);
        }
        const std::vector<float> norm = values(env_, layer, "norm.weight", kDim);
        k.norm_w = ttnn::Tensor::from_vector(
            std::vector<bfloat16>(norm.begin(), norm.end()),
            spec(ttnn::Shape({kDim}), ttnn::DataType::BFLOAT16),
            &env_.device);
        return k;
    }

    // Fp32 accumulation; the output's dtype is out's.
    void matmul(const ttnn::Tensor& a, const ttnn::Tensor& w, ttnn::Tensor& out) const {
        ttnn::matmul(
            a,
            w,
            false,
            false,
            std::nullopt,
            out.dtype(),
            std::nullopt,
            std::nullopt,
            matmul_,
            std::nullopt,
            std::nullopt,
            out);
    }

    StageEnv& env_;
    GdnVariant variant_;
    ttnn::DataType qkv_dtype_;
    float eps_;
    ttnn::ComputeKernelConfig matmul_, norm_;
    // [1,1,R,·] TILE: qkv [R, 8192] in qkv's dtype; z [R, 4096] bf16; a, b, g, beta [R, 32] fp32.
    ttnn::Tensor qkv_, z_, a_, b_, g_, beta_;
    ttnn::Tensor z3_;                    // z_ as [1, R, 4096], the gated norm's gate
    std::map<int, LayerConsts> consts_;  // by loaded GDN layer
};

class UnloadedGdn final : public Stage {
public:
    void run(int layer) override {
        throw std::logic_error(
            "qwen4 gdn: layer " + std::to_string(layer) + " but the recipe holds no GdnState (no GDN layer loaded)");
    }
};

// The 32-row shape: the recurrence on ops::gdn_step over the step's parts.
class GdnRows32 final : public Stage {
public:
    GdnRows32(StageEnv& env, GdnState& state, GdnVariant variant) :
        common_(env, variant),
        state_(state),
        core_(scratch(env, kValue, ttnn::DataType::FLOAT32)),
        // At R 32 the TILE [1,1,32,4096] has the pages of the head-major [32, 32, 128] in order (one tile row: tile j
        // is head j / 4's tile column j % 4 in both), so the gated norm reads gdn_step's out as it lies.
        heads_(ttnn::experimental::view(
            dense::page_view(core_, ttnn::Shape({1, kHeads, 32, kDim})), ttnn::Shape({kHeads, 32, kDim}))) {
        if (!env.tables.contains(kParts)) {
            env.tables.add(kParts, {1, 1, 1, 4 * ops::kGdnMaxParts});
        }
    }

    void run(int layer) override {
        const LayerConsts& k = common_.consts(layer);
        StageEnv& env = common_.env();
        common_.project(layer, k);
        ops::gdn_step(
            common_.qkv(),
            common_.g(),
            common_.beta(),
            k.conv_w,
            env.tables.tensor(kParts),
            state_.recurrent(layer),
            state_.conv(layer),
            core_,
            static_cast<int>(kKeyHeads));
        env.point("gdn.core", layer, core_);
        common_.output(layer, k, heads_);
    }

    void tables(const dense::Step& step, int chunk, StepTables& t) override {
        const std::vector<ops::GdnPart> parts = gdn_parts(step, state_.sets());
        const auto table = ops::gdn_step_table(parts, state_.sets());
        std::vector<std::uint32_t>& host = t.host(kParts, chunk);
        std::copy(table.begin(), table.end(), host.begin());
    }

private:
    GdnCommon common_;
    GdnState& state_;
    ttnn::Tensor core_;   // gdn_step's out: [1,1,32,4096] fp32 TILE
    ttnn::Tensor heads_;  // core_ as [32, 32, 128]
};

}  // namespace

std::unique_ptr<Stage> make_gdn(StageEnv& env, GdnVariant variant) {
    if (env.R != ops::kGdnRows) {
        return missing_stage("gdn", "GDN/CHUNK");
    }
    auto* state = dynamic_cast<GdnState*>(env.state.gdn.get());
    if (state == nullptr) {
        return std::make_unique<UnloadedGdn>();
    }
    return std::make_unique<GdnRows32>(env, *state, variant);
}

}  // namespace ttiom::models::qwen4
