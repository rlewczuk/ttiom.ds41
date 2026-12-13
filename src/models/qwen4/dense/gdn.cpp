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
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/bfloat16.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/permute/permute.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/experimental/kda/qkv_causal_conv1d_silu/qkv_causal_conv1d_silu.hpp>
#include <ttnn/operations/experimental/kda/sigmoid_gated_rms_norm/sigmoid_gated_rms_norm.hpp>
#include <ttnn/operations/experimental/reshape/view.hpp>
#include <ttnn/operations/matmul/matmul.hpp>

#include "dense/compute_config.hpp"
#include "dense/tensor_helpers.hpp"
#include "models/qwen4/dense/gdn_state.hpp"
#include "models/qwen4/dense/gdn_tables.hpp"
#include "ttiom/ops/gdn_step.hpp"
#include "ttiom/ops/row_write.hpp"

namespace ttiom::models::qwen4 {

namespace {

constexpr std::uint32_t kKeyHeads = 16, kHeads = 32, kDim = 128, kTaps = 4;
constexpr std::uint32_t kChannels = (2 * kKeyHeads + kHeads) * kDim;  // qkv: q ‖ k ‖ v, 8,192
constexpr std::uint32_t kValue = kHeads * kDim;                       // z, the core output: 4,096
constexpr std::uint32_t kQK = kKeyHeads * kDim;                       // q's and k's width: 2,048
constexpr std::uint32_t kHistory = ops::kGdnHistory;                  // the conv's 3 history rows
constexpr const char* kParts = "gdn.parts";
constexpr const char* kMask = "gdn.mask";
constexpr const char* kHistoryIn = "gdn.history_in";
constexpr const char* kHistoryOut = "gdn.history_out";
constexpr float kSoftplusBeta = 1.0f, kSoftplusThreshold = 20.0f;  // torch's F.softplus defaults

// A bf16 Pack weight's values (bf16_values), widened exactly.
std::vector<float> values(StageEnv& env, int layer, const std::string& name, std::size_t n) {
    const std::vector<bfloat16> v = bf16_values(env, layer, "linear_attn." + name, n, "gdn");
    return {v.begin(), v.end()};
}

// The model's GDN layers.
std::vector<int> gdn_layers(const Qwen4Args& a) {
    std::vector<int> out;
    for (std::size_t L = 0; L < a.layer_types.size(); ++L) {
        if (a.layer_types[L] == "linear_attention") {
            out.push_back(static_cast<int>(L));
        }
    }
    return out;
}

// A layer's load-time constants.
struct LayerConsts {
    ttnn::Tensor neg_a, dt_bias;  // −exp(A_log) and dt_bias: [1,1,1,32] fp32 TILE
    ttnn::Tensor conv_w;          // [1,1,4,8192] ROW_MAJOR in qkv's dtype, row j = tap j
    ttnn::Tensor norm_w;          // [128] bf16 TILE
    ttnn::Tensor ab_w;            // the 32-row shape's merged in_proj_a ‖ in_proj_b (merged_ab_columns); else empty
};

// The DRAM banks of env's device: an interleaved buffer's page i lies in bank i mod banks.
std::uint32_t dram_banks(const StageEnv& env) {
    return env.device.allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
}

// The 32-row shape's merged a ‖ b weight (NARROW-OPS): [2,048, 32 (banks + 1)] bf16, in_proj_a in tile column 0,
// in_proj_b in tile column `banks`, zeros between. One matmul replaces two (opbench qwen_gdn_ab: 34.5 → 26.8 µs). At
// R 32 the output's tile columns are its pages, so a is the page view at page 0 and b at page `banks` (a view must
// start in bank 0). On ttnn's own config each output tile is the dot product the separate calls make, bit for bit
// (test_gdn_stage); a 1-D config with K in blocks of 32 tiles (9.6 µs) changes K's association, and the user kept the
// bit-exact merge (2026-12-12). The chunk shape keeps the two calls (a page view cannot cut columns at R > 32).
std::uint32_t merged_ab_columns(std::uint32_t banks) { return (banks + 1) * kHeads; }

// The stage's shape-free part: constants, in-projections, gates, gated norm and out_proj.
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
        banks_(env.R == static_cast<int>(ops::kGdnRows) ? dram_banks(env) : 0),
        qkv_(scratch(env, kChannels, qkv_dtype_)),
        z_(scratch(env, kValue, ttnn::DataType::BFLOAT16)),
        ab_(banks_ != 0 ? scratch(env, static_cast<int>(merged_ab_columns(banks_)), ttnn::DataType::FLOAT32)
                        : ttnn::Tensor()),
        a_(banks_ != 0 ? head_view(0) : scratch(env, kHeads, ttnn::DataType::FLOAT32)),
        b_(banks_ != 0 ? head_view(banks_) : scratch(env, kHeads, ttnn::DataType::FLOAT32)),
        g_(scratch(env, kHeads, ttnn::DataType::FLOAT32)),
        beta_(scratch(env, kHeads, ttnn::DataType::FLOAT32)),
        z3_(ttnn::experimental::view(z_, ttnn::Shape({1, static_cast<std::uint32_t>(env.R), kValue}))),
        z_mm_(weight_matmul(env, "linear_attn.in_proj_z.weight", ttnn::DataType::BFLOAT16)),
        out_mm_(weight_matmul(env, "linear_attn.out_proj.weight", ttnn::DataType::FLOAT32)) {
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
    const ttnn::ComputeKernelConfig& norm_config() const { return norm_; }
    ttnn::Tensor& qkv() { return qkv_; }
    ttnn::Tensor& g() { return g_; }
    ttnn::Tensor& beta() { return beta_; }

    std::vector<int> layers() const {
        std::vector<int> out;
        for (const auto& [layer, k] : consts_) {
            out.push_back(layer);
        }
        return out;
    }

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
        z_mm_.run(x, env_.weight(layer, w + "in_proj_z.weight"), z_);
        env_.point("gdn.z", layer, z_);
        if (banks_ != 0) {
            matmul(x, k.ab_w, ab_);
        } else {
            matmul(x, env_.weight(layer, w + "in_proj_a.weight"), a_);
            matmul(x, env_.weight(layer, w + "in_proj_b.weight"), b_);
        }
        env_.point("gdn.a", layer, a_);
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

    // o ([32, R, 128] head-major, fp32) → the gated norm (bf16; the 32-row shape's one transient, one of the chunk
    // shape's, which arch § 11.1 rows 10 and 12 list) → out_proj into attn_y.
    void output(int layer, const LayerConsts& k, const ttnn::Tensor& o) {
        const ttnn::Tensor normed = ttnn::experimental::kda::sigmoid_gated_rms_norm(
            o, z3_, k.norm_w, kHeads, eps_, std::nullopt, norm_, ttnn::DataType::BFLOAT16);
        ttnn::Tensor flat =
            ttnn::experimental::view(normed, ttnn::Shape({1, 1, static_cast<std::uint32_t>(env_.R), kValue}));
        env_.point("gdn.normed", layer, flat);
        out_mm_.run(flat, env_.weight(layer, "linear_attn.out_proj.weight"), env_.buffers.attn_y);
    }

private:
    // A bf16-x HiFi4 weight matmul (z, out_proj) planned on the first loaded GDN layer's weight.
    static WeightMatmul weight_matmul(StageEnv& env, std::string_view name, ttnn::DataType out) {
        return {
            env,
            name,
            env.first_loaded(name, gdn_layers(env.args)),
            tt::tt_metal::MathFidelity::HiFi4,
            out,
            ttnn::DataType::BFLOAT16};
    }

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
        if (banks_ != 0) {
            const std::uint32_t width = merged_ab_columns(banks_);
            std::vector<bfloat16> ab(std::size_t{kWidth} * width, bfloat16(0.0f));
            for (const auto& [name, column] :
                 {std::pair<const char*, std::uint32_t>{"in_proj_a.weight", 0},
                  {"in_proj_b.weight", banks_ * kHeads}}) {
                const std::vector<bfloat16> w =
                    bf16_values(env_, layer, std::string("linear_attn.") + name, std::size_t{kWidth} * kHeads, "gdn");
                for (std::size_t r = 0; r < kWidth; ++r) {
                    std::copy_n(w.begin() + (r * kHeads), kHeads, ab.begin() + (r * width) + column);
                }
            }
            k.ab_w = ttnn::Tensor::from_vector(
                std::move(ab), spec(ttnn::Shape({kWidth, width}), ttnn::DataType::BFLOAT16), &env_.device);
        }
        return k;
    }

    // At R 32: the [1,1,32,32] page `page` of ab_.
    ttnn::Tensor head_view(std::uint32_t page) const {
        return dense::page_view(ab_, ttnn::Shape({1, 1, static_cast<std::uint32_t>(env_.R), kHeads}), page);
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
    std::uint32_t banks_;  // R 32: the DRAM banks (a ‖ b merged); 0 at the chunk shape
    // [1,1,R,·] TILE: qkv [R, 8192] in qkv's dtype; z [R, 4096] bf16; ab [32, merged_ab_columns] fp32 at R 32, a and b
    // its page views there; a, b, g, beta [R, 32] fp32.
    ttnn::Tensor qkv_, z_, ab_, a_, b_, g_, beta_;
    ttnn::Tensor z3_;                    // z_ as [1, R, 4096], the gated norm's gate
    WeightMatmul z_mm_, out_mm_;         // in_proj_z, out_proj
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

// One tile of an fp32 TILE [1, 1, rows, cols] from row-major values.
ttnn::Tensor fp32_tile(StageEnv& env, std::vector<float> v, std::uint32_t rows, std::uint32_t cols) {
    return ttnn::Tensor::from_vector(
        std::move(v), spec(ttnn::Shape({1, 1, rows, cols}), ttnn::DataType::FLOAT32), &env.device);
}

// The chunk shape: one Session's chunk of n valid rows (padded to R) on chunk_gated_delta_rule, the set's history
// and Recurrent State read and written in place (arch § 11.1 rows 10 and 12). Eager only (chunks are never traced).
class GdnChunk final : public Stage {
public:
    GdnChunk(StageEnv& env, GdnState& state, GdnVariant variant, GdnChunkOptions options) :
        common_(env, variant),
        state_(state),
        variant_(variant),
        options_(options),
        R_(static_cast<std::uint32_t>(env.R)),
        // [history ‖ qkv]: rows 0 … 2 the set's history, row 3 + r the chunk's row r, fp32 (STATE's layout).
        hq_(ttnn::zeros(
            ttnn::Shape({1, 1, R_ + kHistory, kChannels}),
            ttnn::DataType::FLOAT32,
            ttnn::Layout::ROW_MAJOR,
            std::ref(env.device),
            tt::tt_metal::MemoryConfig{})),
        g3_(ttnn::experimental::view(common_.g(), ttnn::Shape({1, R_, kHeads}))),
        beta3_(ttnn::experimental::view(common_.beta(), ttnn::Shape({1, R_, kHeads}))) {
        std::vector<std::uint32_t> iota(R_);
        for (std::uint32_t r = 0; r < R_; ++r) {
            iota[r] = r;
        }
        iota_ = ttnn::Tensor::from_vector(
            std::move(iota), spec(ttnn::Shape({R_}), ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR), &env.device);
        const auto sets = static_cast<std::uint32_t>(state.sets());
        for (const auto& [name, shape] :
             {std::pair<const char*, std::vector<std::uint32_t>>{kMask, {1, 1, R_ / 32, 1024}},
              {kHistoryIn, {kHistory * sets}},
              {kHistoryOut, {R_ + kHistory}}}) {
            if (!env.tables.contains(name)) {
                env.tables.add(name, shape);
            }
        }
        // The mask's u32 pages seen as the fp32 TILE [R, 32] that g and β are.
        mask_ = dense::page_view(
            env.tables.tensor(kMask), ttnn::Shape({1, 1, R_, kHeads}), 0, ttnn::Layout::TILE, ttnn::DataType::FLOAT32);
        // chunk_gated_delta_rule's constant tiles (its file-local builders' values), made once so no call uploads.
        std::vector<float> eye(32 * 32, 0.0f), tril(32 * 32, 0.0f), masks(32 * 96, 0.0f);
        for (std::uint32_t i = 0; i < 32; ++i) {
            eye[(i * 32) + i] = 1.0f;
            for (std::uint32_t j = 0; j < 32; ++j) {
                tril[(i * 32) + j] = j <= i ? 1.0f : 0.0f;
                const bool lo_i = i < 16, lo_j = j < 16;
                masks[(i * 96) + j] = lo_i && lo_j ? 1.0f : 0.0f;         // top-left
                masks[(i * 96) + 32 + j] = !lo_i && !lo_j ? 1.0f : 0.0f;  // bottom-right
                masks[(i * 96) + 64 + j] = !lo_i && lo_j ? 1.0f : 0.0f;   // bottom-left
            }
        }
        eye_ = fp32_tile(env, std::move(eye), 32, 32);
        tril_ = fp32_tile(env, std::move(tril), 32, 32);
        ones_ = fp32_tile(env, std::vector<float>(32 * 32, 1.0f), 32, 32);
        masks_ = fp32_tile(env, std::move(masks), 32, 96);
        for (const int layer : common_.layers()) {
            taps_.emplace(layer, load_taps(env, layer));
        }
        if (variant == GdnVariant::A) {
            hist16_ = ttnn::zeros(
                ttnn::Shape({1, 1, kHistory, kChannels}),
                ttnn::DataType::BFLOAT16,
                ttnn::Layout::ROW_MAJOR,
                std::ref(env.device),
                tt::tt_metal::MemoryConfig{});
            actual_start_ = ttnn::Tensor::from_vector(
                std::vector<std::uint32_t>{0},
                spec(ttnn::Shape({1}), ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR),
                &env.device);
        } else {
            conv_ = scratch(env, kChannels, ttnn::DataType::FLOAT32);
            prod_ = scratch(env, kChannels, ttnn::DataType::FLOAT32);
        }
    }

    void run(int layer) override {
        const LayerConsts& k = common_.consts(layer);
        StageEnv& env = common_.env();
        const auto set = static_cast<std::uint64_t>(sets_.at(static_cast<std::size_t>(env.shape.chunk)));
        common_.project(layer, k);
        // Rows past n: g = 0 (no decay) and β = 0 (no write), so the Recurrent State sees only the valid rows.
        mul(common_.g(), mask_, common_.g());
        mul(common_.beta(), mask_, common_.beta());
        // [history ‖ qkv]: the set's history, then the chunk's qkv in fp32 (exact: A's bf16 widens). A's fp32 copy
        // and the untilized rows are temporaries of this one expression, freed before the conv (CHUNK review R1-1).
        ops::write_rows(state_.conv(layer), env.tables.tensor(kHistoryIn), hq_, 0);
        ops::write_rows(
            ttnn::untilize(
                variant_ == GdnVariant::A ? ttnn::typecast(common_.qkv(), ttnn::DataType::FLOAT32) : common_.qkv()),
            iota_,
            hq_,
            kHistory);

        auto [q, kk, v] = conv(layer);
        point("gdn.q", layer, q, kQK);
        point("gdn.k", layer, kk, kQK);
        point("gdn.v", layer, v, kValue);

        const ttnn::Tensor init =
            dense::page_view(state_.recurrent(layer), ttnn::Shape({1, kHeads, kDim, kDim}), 512 * set);
        auto [o, final_state] = ttnn::transformer::chunk_gated_delta_rule(
            q,
            kk,
            v,
            g3_,
            beta3_,
            std::nullopt,  // 1/√128
            init,
            /*output_final_state=*/true,
            /*chunk_size=*/32,
            /*use_qk_l2norm=*/false,  // flat q/k: L2 norm and scale in the kernel
            /*output_head_major=*/true,
            options_.config,
            options_.wy_inverse,
            std::nullopt,
            std::nullopt,
            eye_,
            tril_,
            ones_,
            masks_,
            kKeyHeads);
        ttnn::copy(*final_state, init);
        if (env.shape.points != nullptr) {
            // o is [32, R, 128] head-major; the point is token-major [R, 4096].
            ttnn::Tensor core = ttnn::reshape(
                ttnn::permute(o, ttsl::SmallVector<std::int64_t>{1, 0, 2}), ttnn::Shape({1, 1, R_, kValue}));
            env.point("gdn.core", layer, core);
        }
        common_.output(layer, k, o);
        // The history handover: rows n … n + 2 of [history ‖ qkv] to the set's rows.
        ops::write_rows(
            hq_, env.tables.tensor(kHistoryOut), state_.conv(layer), kHistory * static_cast<std::uint32_t>(set));
    }

    void tables(const dense::Step& step, int chunk, StepTables& t) override {
        const int n = static_cast<int>(step.tokens.size());
        const int set = step.sessions.empty() ? 0 : step.sessions.front();
        if (std::any_of(step.sessions.begin(), step.sessions.end(), [&](int s) { return s != set; })) {
            throw std::invalid_argument("qwen4 gdn: a chunk step holds rows of more than one Session");
        }
        history_read_rows(set, t.host(kHistoryIn, chunk));
        chunk_mask(n, t.host(kMask, chunk));
        history_handover_rows(n, t.host(kHistoryOut, chunk));
        if (sets_.size() <= static_cast<std::size_t>(chunk)) {
            sets_.resize(static_cast<std::size_t>(chunk) + 1, 0);
        }
        sets_[static_cast<std::size_t>(chunk)] = set;
    }

private:
    // A: four [1, 1, 8192] bf16 TILE (the kda conv's tap0 … tap3); B: four [1, 1, 1, 8192] fp32 TILE rows. Tap j
    // multiplies the input at t − 3 + j.
    std::array<ttnn::Tensor, kTaps> load_taps(StageEnv& env, int layer) const {
        const std::vector<float> w = values(env, layer, "conv1d.weight", std::size_t{kTaps} * kChannels);
        std::array<ttnn::Tensor, kTaps> taps;
        for (std::uint32_t j = 0; j < kTaps; ++j) {
            const auto row = w.begin() + static_cast<std::ptrdiff_t>(j * kChannels);
            if (variant_ == GdnVariant::A) {
                taps[j] = ttnn::Tensor::from_vector(
                    std::vector<bfloat16>(row, row + kChannels),  // exact: the values were bf16
                    spec(ttnn::Shape({1, 1, kChannels}), ttnn::DataType::BFLOAT16),
                    &env.device);
            } else {
                taps[j] = ttnn::Tensor::from_vector(
                    std::vector<float>(row, row + kChannels),
                    spec(ttnn::Shape({1, 1, 1, kChannels}), ttnn::DataType::FLOAT32),
                    &env.device);
            }
        }
        return taps;
    }

    // The conv and SiLU over [history ‖ qkv]: q, k, v as flat [1, R, width] TILE.
    std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor> conv(int layer) {
        const std::array<ttnn::Tensor, kTaps>& w = taps_.at(layer);
        if (variant_ == GdnVariant::A) {
            ttnn::typecast(
                dense::page_view(hq_, ttnn::Shape({1, 1, kHistory, kChannels}), 0, ttnn::Layout::ROW_MAJOR),
                ttnn::DataType::BFLOAT16,
                std::nullopt,
                hist16_);
            const ttnn::Tensor history = ttnn::experimental::view(hist16_, ttnn::Shape({1, kHistory, kChannels}));
            // One rank: the op reads the history before row 0 and never predecessor_carry, which only has to match
            // the history's spec; its own carry output is unused (the handover is write_rows').
            return ttnn::experimental::kda::qkv_causal_conv1d_silu(
                ttnn::experimental::view(common_.qkv(), ttnn::Shape({1, R_, kChannels})),
                history,
                w[0],
                w[1],
                w[2],
                w[3],
                kQK,
                kQK,
                kValue,
                {.channel_chunk_size = 512},
                actual_start_,
                history,
                std::nullopt,
                common_.norm_config());
        }
        // B: Σ_j X_j · w_j in tap order, X_j = rows j … j + R − 1 of [history ‖ qkv] (X_3 = qkv), then SiLU.
        for (std::uint32_t j = 0; j < kTaps; ++j) {
            ttnn::Tensor x = j == kHistory ? common_.qkv()
                                           : ttnn::to_layout(
                                                 ttnn::slice(
                                                     hq_,
                                                     ttsl::SmallVector<std::uint32_t>{0, 0, j, 0},
                                                     ttsl::SmallVector<std::uint32_t>{1, 1, j + R_, kChannels},
                                                     ttsl::SmallVector<std::uint32_t>{1, 1, 1, 1}),
                                                 ttnn::Layout::TILE);
            if (j == 0) {
                mul(x, w[j], conv_);
            } else {
                mul(x, w[j], prod_);
                ttnn::add(conv_, prod_, std::nullopt, std::nullopt, conv_);
            }
        }
        ttnn::silu(conv_, std::nullopt, conv_);
        const auto columns = [&](std::uint32_t from, std::uint32_t width) {
            return ttnn::experimental::view(
                ttnn::slice(
                    conv_,
                    ttsl::SmallVector<std::uint32_t>{0, 0, 0, from},
                    ttsl::SmallVector<std::uint32_t>{1, 1, R_, from + width},
                    ttsl::SmallVector<std::uint32_t>{1, 1, 1, 1}),
                ttnn::Shape({1, R_, width}));
        };
        return {columns(0, kQK), columns(kQK, kQK), columns(2 * kQK, kValue)};
    }

    // A flat [1, R, width] as the [1, 1, R, width] point.
    void point(const char* name, int layer, const ttnn::Tensor& t, std::uint32_t width) {
        StageEnv& env = common_.env();
        if (env.shape.points != nullptr) {
            ttnn::Tensor flat = ttnn::experimental::view(t, ttnn::Shape({1, 1, R_, width}));
            env.point(name, layer, flat);
        }
    }

    GdnCommon common_;
    GdnState& state_;
    GdnVariant variant_;
    GdnChunkOptions options_;
    std::uint32_t R_;
    ttnn::Tensor hq_;          // [1,1,R+3,8192] fp32 ROW_MAJOR: [history ‖ qkv]
    ttnn::Tensor iota_;        // [R] u32: 0 … R − 1, qkv's rows into hq_ at row_offset 3
    ttnn::Tensor mask_;        // gdn.mask as [1,1,R,32] fp32 TILE
    ttnn::Tensor g3_, beta3_;  // g and β as [1, R, 32]
    ttnn::Tensor eye_, tril_, ones_, masks_;
    std::map<int, std::array<ttnn::Tensor, kTaps>> taps_;  // by loaded GDN layer
    ttnn::Tensor hist16_;          // A: [1,1,3,8192] bf16 ROW_MAJOR, the history as the kda conv reads it
    ttnn::Tensor actual_start_;    // A: [1] u32 = 0
    ttnn::Tensor conv_, prod_;     // B: [1,1,R,8192] fp32 TILE
    std::vector<int> sets_ = {0};  // by chunk: the step's Session
};

}  // namespace

std::unique_ptr<Stage> make_gdn(StageEnv& env, GdnVariant variant, GdnChunkOptions options) {
    if (options.wy_inverse == ttnn::transformer::ChunkGdnWyInverse::AUTO ||
        std::holds_alternative<ttnn::transformer::ChunkGdnMonoProgramConfig>(options.config)) {
        throw std::invalid_argument("qwen4 gdn: wy_inverse AUTO or the mono program config (arch § 11.4)");
    }
    auto* state = dynamic_cast<GdnState*>(env.state.gdn.get());
    if (state == nullptr) {
        return std::make_unique<UnloadedGdn>();
    }
    if (env.R == ops::kGdnRows) {
        return std::make_unique<GdnRows32>(env, *state, variant);
    }
    return std::make_unique<GdnChunk>(env, *state, variant, options);
}

}  // namespace ttiom::models::qwen4
