// SPDX-License-Identifier: Apache-2.0

#include "models/qwen4/dense/qsa.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/concat/concat.hpp>
#include <ttnn/operations/data_movement/permute/permute.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/experimental/reshape/view.hpp>
#include <ttnn/operations/experimental/slice_write/slice_write.hpp>
#include <ttnn/operations/experimental/transformer/nlp_create_qkv_heads/nlp_create_qkv_heads.hpp>
#include <ttnn/operations/matmul/matmul.hpp>

#include "dense/compute_config.hpp"
#include "dense/rope.hpp"
#include "dense/tensor_helpers.hpp"
#include "models/qwen4/dense/args.hpp"
#include "models/qwen4/dense/qsa_state.hpp"
#include "models/qwen4/dense/qsa_tables.hpp"
#include "models/qwen4/dense/rope.hpp"
#include "ttiom/ops/block_norm.hpp"
#include "ttiom/ops/qsa_attention.hpp"
#include "ttiom/ops/qsa_index_list.hpp"
#include "ttiom/ops/row_write.hpp"
#include "ttiom/ops/tile_row_write.hpp"
#include "ttnn_compat/indexer_ops.hpp"

namespace ttiom::models::qwen4 {

namespace {

constexpr std::uint32_t kHeads = 16, kKvHeads = 2, kDim = 256;                // QSA's q heads, KV heads, head dim
constexpr std::uint32_t kIxHeads = 4, kIxDim = 128;                           // the indexer's q heads and head dim
constexpr std::uint32_t kRatio = 4, kBudget = 2048, kTop = kBudget / kRatio;  // 512 blocks of 4 positions
constexpr std::uint32_t kRot = dense::kRopeDim;                               // 64 rotated dims a head
constexpr std::uint32_t kQ = kHeads * kDim;                                   // q's (and the gate's) width: 4,096
constexpr std::uint32_t kKv = kKvHeads * kDim;                                // k's and v's width: 512
constexpr std::uint32_t kIxQ = kIxHeads * kIxDim;                             // the indexer's q width: 512
constexpr std::uint32_t kIxQK = kIxQ + kIxDim;                                // index_qk_proj's width: 640
constexpr std::uint32_t kList = 4 * kTop + 4;                                 // qsa_index_list's L: 2,052
constexpr std::uint32_t kKeyPad = 32;                                         // QsaState's pooled pad rows
constexpr float kScale = 1.0f / 16;                                           // 1/√256
constexpr std::uint64_t kScoreBytes = std::uint64_t{64} << 20;                // a score block's transient bound
constexpr std::uint32_t kTileValues = 1024;                                   // a tile's values: one page row
using Index = ttsl::SmallVector<std::uint32_t>;
const Index kStep{1, 1, 1, 1};

// The step tables (qsa_tables' fields, packed as the ops read them).
constexpr const char* kPositions = "qsa.positions";            // [1, R]: p (gather_cos_sin)
constexpr const char* kPoolPositions = "qsa.pool_positions";   // [1, R]: 4b at a row closing block b, else 0
constexpr const char* kKvRows = "qsa.kv_rows";                 // [2R]: K/V rows, g·R + r → (2u + g)·S + p
constexpr const char* kPoolFromKeys = "qsa.pool_from_keys";    // [R]: raw key r → slot j·R + c of pool, else skip
constexpr const char* kPoolFromTails = "qsa.pool_from_tails";  // [3N]: tail row 3u + j → slot j·R + c, else skip
constexpr const char* kPooledRows = "qsa.pooled_rows";         // [R]: u·S/4 + b, else skip_row
constexpr const char* kTailRows = "qsa.tail_rows";             // [R]: 3u + p mod 4, else skip_row
constexpr const char* kRowKvLen = "qsa.row_kv_len";            // [R]: u·S/4 + ⌊(p + 1)/4⌋
constexpr const char* kKvLen = "qsa.kv_len";                   // [1, 1]: max row_kv_len (≥ 1)
constexpr const char* kKvStart = "qsa.kv_start";               // [1, 1]: lowest valid set's u·S/4
constexpr const char* kWindows = "qsa.windows";                // [R, 2]: (u·S/4, ⌊(p + 1)/4⌋)
constexpr const char* kListTails = "qsa.list_tails";           // [1, 1, R, 2]: (u·S/4 + ⌊(p + 1)/4⌋, (p + 1) mod 4)

std::string str(double v) {
    std::ostringstream s;
    s << v;
    return s.str();
}

ttnn::Tensor zeros(ttnn::MeshDevice& d, ttnn::Shape shape, ttnn::DataType dtype, ttnn::Layout layout) {
    return ttnn::zeros(std::move(shape), dtype, layout, std::ref(d), tt::tt_metal::MemoryConfig{});
}

// [1, H, R, D] TILE zeros.
ttnn::Tensor heads(ttnn::MeshDevice& d, std::uint32_t h, std::uint32_t R, std::uint32_t D, ttnn::DataType dtype) {
    return zeros(d, ttnn::Shape({1, h, R, D}), dtype, ttnn::Layout::TILE);
}

// ---- RoPE: one copy of Qwen's tables per (device, S, θ), shared by both Programs' stages

// The pair-swap of two 32-dim halves: [64, 64] block-diagonal of dense::trans_matrix(false), so that x·T over a
// head's last 64 dims is rotary_embedding_llama's x·T.
std::vector<bfloat16> trans_matrix64() {
    const std::vector<bfloat16> t = dense::trans_matrix(false);
    std::vector<bfloat16> m(std::size_t{kRot} * kRot, bfloat16(0.0f));
    for (std::size_t b = 0; b < 2; ++b) {
        for (std::size_t i = 0; i < 32; ++i) {
            for (std::size_t j = 0; j < 32; ++j) {
                m[((b * 32 + i) * kRot) + (b * 32) + j] = t[(i * 32) + j];
            }
        }
    }
    return m;
}

// lo = bf16(v − bf16(v)) of dense::rope_values v at positions 0 … n − 1, whose bf16(v) is dense::rope_table's hi:
// hi + lo carries the fp32 value to 2⁻¹⁷ of it.
std::vector<bfloat16> lo_table(const dense::RopeFreqs& freqs, bool sine, std::int64_t n) {
    const std::vector<float> v = dense::rope_values(freqs, sine, 0, n);
    std::vector<bfloat16> table(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
        table[i] = bfloat16(v[i] - static_cast<float>(bfloat16(v[i])));
    }
    return table;
}

struct RopeHolder {
    dense::RopeTables hi;                 // ROPE's [S, 64] bf16 tables (16 MiB each at S 131,072)
    std::optional<dense::RopeTables> lo;  // their fp32 remainders, made when a part runs fp32
    ttnn::Tensor trans;                   // [1, 1, 32, 32] bf16: dense::rope's
    ttnn::Tensor trans64;                 // [1, 1, 64, 64] bf16: the fp32 rotation's
};

// The holder of (device, S, θ): made on first use, alive while a stage holds it.
std::shared_ptr<RopeHolder> rope_holder(ttnn::MeshDevice& device, const Qwen4Args& args, std::int64_t S, bool fp32) {
    using Key = std::tuple<const ttnn::MeshDevice*, std::int64_t, double>;
    static std::mutex mutex;
    static std::map<Key, std::weak_ptr<RopeHolder>> holders;
    const std::lock_guard lock(mutex);
    const Key key{&device, S, args.rope_theta};
    std::shared_ptr<RopeHolder> h = holders[key].lock();
    if (!h) {
        h = std::make_shared<RopeHolder>();
        h->hi = rope_tables(device, args, S);
        h->trans = dense::upload_trans_mat(device, false);
        h->trans64 = ttnn::Tensor::from_vector(
            trans_matrix64(), spec(ttnn::Shape({1, 1, kRot, kRot}), ttnn::DataType::BFLOAT16), &device);
        holders[key] = h;
    }
    if (fp32 && !h->lo) {
        const dense::RopeFreqs freqs = rope_freqs(args);
        const ttnn::Shape shape({static_cast<std::uint32_t>(S), kRot});
        const auto upload = [&](bool sine) {
            return ttnn::Tensor::from_vector(
                lo_table(freqs, sine, S), spec(shape, ttnn::DataType::BFLOAT16, ttnn::Layout::ROW_MAJOR), &device);
        };
        h->lo = dense::RopeTables{.cos = upload(false), .sin = upload(true)};
    }
    return h;
}

// cos and sin at a positions table: bf16 [1,1,R,64] TILE, and in fp32 (hi + lo) when a part runs fp32.
struct Angles {
    Angles(ttnn::MeshDevice& d, std::uint32_t R, bool fp32) :
        fp32_(fp32),
        cos(heads(d, 1, R, kRot, ttnn::DataType::BFLOAT16)),
        sin(heads(d, 1, R, kRot, ttnn::DataType::BFLOAT16)) {
        if (fp32) {
            lo_cos = heads(d, 1, R, kRot, ttnn::DataType::BFLOAT16);
            lo_sin = heads(d, 1, R, kRot, ttnn::DataType::BFLOAT16);
            cos32 = heads(d, 1, R, kRot, ttnn::DataType::FLOAT32);
            sin32 = heads(d, 1, R, kRot, ttnn::DataType::FLOAT32);
            lo32 = heads(d, 1, R, kRot, ttnn::DataType::FLOAT32);
        }
    }

    void gather(const RopeHolder& h, const ttnn::Tensor& pos) {
        dense::gather_cos_sin(h.hi, pos, cos, sin);
        if (fp32_) {
            dense::gather_cos_sin(*h.lo, pos, lo_cos, lo_sin);
            for (auto [hi, lo, out] : {std::tuple{&cos, &lo_cos, &cos32}, std::tuple{&sin, &lo_sin, &sin32}}) {
                ttnn::typecast(*hi, ttnn::DataType::FLOAT32, std::nullopt, *out);
                ttnn::typecast(*lo, ttnn::DataType::FLOAT32, std::nullopt, lo32);
                add(*out, lo32, *out);
            }
        }
    }

    bool fp32_;                                 // the fp32 forms made and gathered
    ttnn::Tensor cos, sin;                      // bf16
    ttnn::Tensor lo_cos, lo_sin, cos32, sin32;  // fp32 parts only
    ttnn::Tensor lo32;
};

// The fp32 rotation's scratch for up to kHeads heads of R rows: [1, 16, R, 64] each, viewed per H.
struct Rope32Scratch {
    ttnn::Tensor rot, lo, xt, tmp;  // fp32
    ttnn::Tensor hi;                // bf16
};

ttnn::Tensor first_heads(const ttnn::Tensor& t, std::uint32_t h) {
    const auto& s = t.logical_shape();
    return dense::page_view(t, ttnn::Shape({1, h, s[2], s[3]}));
}

// x [1,H,R,D] fp32 TILE, its last 64 dims of every head rotated in place in fp32: x·cos + (x·T)·sin (cos, sin
// [1,1,R,64] fp32, broadcast over the heads). x·T on the FPU reads an fp32 x as TF32, so it is x_hi·T + x_lo·T with
// x_hi = fp32(bf16(x)) and x_lo = x − x_hi (both exact; x_lo read as TF32 is within 2⁻¹⁹ of x). The dims are tile
// columns D/32 − 2 and D/32 − 1: on x's ROW_MAJOR page view [1, H·R/32, D/32, 1024] two rows, as dense::rope.
void rope32(
    const ttnn::Tensor& x,
    const ttnn::Tensor& cos,
    const ttnn::Tensor& sin,
    const ttnn::Tensor& trans64,
    const Rope32Scratch& s,
    const ttnn::ComputeKernelConfig& config) {
    const auto& shape = x.logical_shape();
    const std::uint32_t H = shape[1], groups = shape[1] * shape[2] / 32, tiles = shape[3] / 32;
    constexpr std::uint32_t rope_tiles = kRot / 32;
    const auto rows = [&](const ttnn::Tensor& t, std::uint32_t n) {
        return dense::page_view(t, ttnn::Shape({1, groups, n, kTileValues}), 0, ttnn::Layout::ROW_MAJOR);
    };
    const ttnn::Tensor rot = first_heads(s.rot, H), lo = first_heads(s.lo, H), xt = first_heads(s.xt, H);
    const ttnn::Tensor tmp = first_heads(s.tmp, H), hi = first_heads(s.hi, H);
    const ttsl::SmallVector<std::uint32_t> begin{0, 0, tiles - rope_tiles, 0}, end{1, groups, tiles, kTileValues};
    ttnn::slice(rows(x, tiles), begin, end, kStep, std::nullopt, rows(rot, rope_tiles));
    ttnn::typecast(rot, ttnn::DataType::BFLOAT16, std::nullopt, hi);
    ttnn::typecast(hi, ttnn::DataType::FLOAT32, std::nullopt, lo);
    ttnn::subtract(rot, lo, std::nullopt, std::nullopt, lo);
    const auto matmul = [&](const ttnn::Tensor& a, const ttnn::Tensor& out) {
        ttnn::matmul(
            a,
            trans64,
            false,
            false,
            std::nullopt,
            ttnn::DataType::FLOAT32,
            std::nullopt,
            std::nullopt,
            config,
            std::nullopt,
            std::nullopt,
            out);
    };
    // At R 32 over 2 heads, the matmuls on [1,1,H·R,64] views of the same pages: ttnn spreads M = H·R over H·R/32
    // cores where the batched [1,H,R,64] ran on 2 (opbench qwen_rope32, docs/PERF.md: 39.8 → 10.8 µs at 16 heads,
    // 12.5 → 9.9 at 4; 8.0 → 8.5 at 2, so k stays batched). Each output tile is the same K = 2 tile dot product:
    // bit-exact. The chunk shape stays batched: its prefill chunk's A device time rose 1,624 → 1,716 ms with the view
    // (one profiler-off chunk each, NARROW-OPS), and prefill is not this change's.
    const auto flat = [&](const ttnn::Tensor& t, const ttnn::Tensor& batched) {
        return H > 2 && shape[2] == 32 ? dense::page_view(t, ttnn::Shape({1, 1, H * shape[2], kRot})) : batched;
    };
    matmul(flat(s.lo, lo), flat(s.tmp, tmp));
    matmul(flat(s.hi, hi), flat(s.xt, xt));
    add(xt, tmp, xt);
    mul(rot, cos, rot);
    mul(xt, sin, xt);
    add(rot, xt, rot);
    ttnn::Tensor out = rows(x, tiles);
    ttnn::experimental::slice_write(rows(rot, rope_tiles), out, begin, end, kStep);
}

// [1,1,R,H·D] TILE → `out` [1,H,R,D] TILE, heads in column order (q only: the op still takes three outputs, and
// writes none but the first).
void split_heads(const ttnn::Tensor& x, std::uint32_t h, const ttnn::Tensor& out) {
    ttnn::experimental::nlp_create_qkv_heads(
        x,
        std::nullopt,
        static_cast<int>(h),
        0,
        false,
        false,
        std::nullopt,
        std::vector<std::optional<ttnn::Tensor>>{out, out, out});
}

// A head-major [1,H,R,D] tensor as the golden [1,1,R,H·D] ROW_MAJOR, for a probe only.
ttnn::Tensor probe_copy(const ttnn::Tensor& x) {
    const auto& s = x.logical_shape();
    return ttnn::reshape(
        ttnn::permute(ttnn::untilize(x), ttsl::SmallVector<std::int64_t>{0, 2, 1, 3}),
        ttnn::Shape({1, 1, s[2], s[1] * s[3]}));
}

bool qsa_layer(const Qwen4Args& a, int layer) {
    return layer >= 0 && static_cast<std::size_t>(layer) < a.layer_types.size() &&
           a.layer_types[static_cast<std::size_t>(layer)] == "full_attention";
}

// A loaded QSA layer's norm weights, each per-head weight replicated to [1, W] bf16 TILE (block_norm's form).
struct LayerConsts {
    ttnn::Tensor q_norm;  // [1, 4096]
    ttnn::Tensor k_norm;  // [1, 512]
    ttnn::Tensor ix_q;    // [1, 512]: indexer.q_layernorm
    ttnn::Tensor ix_k;    // [1, 128]: indexer.k_layernorm
};

class UnloadedQsa final : public Stage {
public:
    void run(int layer) override {
        throw std::logic_error(
            "qwen4 qsa: layer " + std::to_string(layer) + " but the recipe holds no QsaState (no QSA layer loaded)");
    }
};

class Qsa final : public Stage {
public:
    Qsa(StageEnv& env, QsaState& state) :
        env_(env),
        state_(state),
        R_(static_cast<std::uint32_t>(env.R)),
        qsa32_(env.precision.qsa),
        ix32_(env.precision.indexer),
        att_dt_(qsa32_ ? ttnn::DataType::FLOAT32 : ttnn::DataType::BFLOAT16),
        ix_dt_(ix32_ ? ttnn::DataType::FLOAT32 : ttnn::DataType::BFLOAT16),
        eps_(static_cast<float>(env.args.rms_norm_eps)),
        hifi4_(dense::matmul_config(tt::tt_metal::MathFidelity::HiFi4)),
        // The scorer at DeepSeek's score_block config (bf16 Dest).
        score_{
            .math_fidelity = tt::tt_metal::MathFidelity::HiFi2,
            .math_approx_mode = false,
            .fp32_dest_acc_en = false,
            .packer_l1_acc = false,
            .dst_full_sync_en = false},
        rope_(rope_holder(env.device, env.args, state.S(), qsa32_ || ix32_)),
        angles_(env.device, R_, qsa32_ || ix32_),
        pool_angles_(env.device, R_, ix32_),
        k_mm_(weight_matmul(env, "self_attn.k_proj.weight", ttnn::DataType::FLOAT32, att_in())),
        v_mm_(weight_matmul(env, "self_attn.v_proj.weight", ttnn::DataType::BFLOAT16, att_in())),
        o_mm_(weight_matmul(env, "self_attn.o_proj.weight", ttnn::DataType::FLOAT32, att_dt_)),
        qk_mm_(weight_matmul(env, "self_attn.indexer.index_qk_proj.weight", ix_dt_, ix_dt_)) {
        if (env.R % 32 != 0 || env.R < 32) {
            throw std::invalid_argument("qwen4 qsa: R " + std::to_string(env.R) + " is not a multiple of 32");
        }
        ttnn::MeshDevice& d = env.device;
        const auto f32 = ttnn::DataType::FLOAT32, bf16 = ttnn::DataType::BFLOAT16;
        const auto T = static_cast<std::uint64_t>(state.pooled(0).logical_shape()[2]);
        B_ = qsa_score_rows(R_, T);
        qp_ = scratch(env, 2 * kQ, f32);
        q_ = scratch(env, kQ, f32);
        gate_ = scratch(env, kQ, f32);
        q_normed_ = scratch(env, kQ, att_dt_);
        k_ = scratch(env, kKv, f32);
        k_normed_ = scratch(env, kKv, att_dt_);
        v_ = scratch(env, kKv, bf16);
        attn_ = scratch(env, kQ, att_dt_);
        gated_ = scratch(env, kQ, att_dt_);
        // At R 32 a TILE [1,1,32,H·D] has the pages of the head-major [1,H,32,D] in order (one tile row).
        if (R_ == 32) {
            qh_ = dense::page_view(q_normed_, ttnn::Shape({1, kHeads, R_, kDim}));
            kh_ = dense::page_view(k_normed_, ttnn::Shape({1, kKvHeads, R_, kDim}));
            vh_ = dense::page_view(v_, ttnn::Shape({1, kKvHeads, R_, kDim}));
        } else {
            qh_ = heads(d, kHeads, R_, kDim, att_dt_);
            kh_ = heads(d, kKvHeads, R_, kDim, att_dt_);
            vh_ = heads(d, kKvHeads, R_, kDim, bf16);
        }
        if (qsa32_) {
            k16_ = heads(d, kKvHeads, R_, kDim, bf16);
        }
        // index_qk_proj's output padded when its weight is (WeightMatmul::width): qk_ is its first 640 columns, a page
        // view at R 32 (one tile row), else a slice after the matmul.
        if (const std::uint32_t w = qk_mm_.width(kIxQK); w == kIxQK) {
            qk_ = scratch(env, kIxQK, ix_dt_);
        } else {
            qk_padded_ = true;
            qk_pad_ = scratch(env, static_cast<int>(w), ix_dt_);
            qk_ = R_ == 32 ? dense::page_view(qk_pad_, ttnn::Shape({1, 1, R_, kIxQK})) : scratch(env, kIxQK, ix_dt_);
        }
        if (!ix32_) {
            qk32_ = scratch(env, kIxQK, f32);
        }
        ix_q_ = scratch(env, kIxQ, f32);
        ix_q_normed_ = scratch(env, kIxQ, ix_dt_);
        ix_qh_ = R_ == 32 ? dense::page_view(ix_q_normed_, ttnn::Shape({1, kIxHeads, R_, kIxDim}))
                          : heads(d, kIxHeads, R_, kIxDim, ix_dt_);
        if (ix32_) {
            ix_q16_ = heads(d, kIxHeads, R_, kIxDim, bf16);
        }
        raw_ = scratch(env, kIxDim, f32);
        pool_ = zeros(d, ttnn::Shape({1, 1, 4 * R_, kIxDim}), f32, ttnn::Layout::ROW_MAJOR);
        pool_sum_ = scratch(env, kIxDim, f32);
        if (!ix32_) {
            pool16_ = scratch(env, kIxDim, bf16);
        }
        pooled_ = scratch(env, kIxDim, ix_dt_);
        if (ix32_) {
            pooled16_ = scratch(env, kIxDim, bf16);
        }
        weights_ = ttnn::Tensor::from_vector(
            std::vector<bfloat16>(std::size_t{B_} * kIxHeads, bfloat16(1.0f / std::sqrt(static_cast<float>(kIxDim)))),
            spec(ttnn::Shape({1, 1, B_, kIxHeads}), bf16),
            &d);
        picks_ = zeros(d, ttnn::Shape({1, 1, R_, kTop}), ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR);
        list_ = zeros(d, ttnn::Shape({1, 1, R_, kList}), ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR);
        if (R_ != 32) {
            q_rope_ = dense::rope_scratch(d, kHeads, R_);
            k_rope_ = dense::rope_scratch(d, kKvHeads, R_);
            ix_rope_ = dense::rope_scratch(d, kIxHeads, R_);
            pool_rope_ = dense::rope_scratch(d, 1, R_);
        }
        if (qsa32_ || ix32_) {
            const std::uint32_t h = qsa32_ ? kHeads : kIxHeads;
            rope32_ = Rope32Scratch{
                .rot = heads(d, h, R_, kRot, f32),
                .lo = heads(d, h, R_, kRot, f32),
                .xt = heads(d, h, R_, kRot, f32),
                .tmp = heads(d, h, R_, kRot, f32),
                .hi = heads(d, h, R_, kRot, bf16)};
        }
        const auto N = static_cast<std::uint32_t>(state.sets());
        for (const auto& [name, shape] : std::vector<std::pair<const char*, std::vector<std::uint32_t>>>{
                 {kPositions, {1, R_}},
                 {kPoolPositions, {1, R_}},
                 {kKvRows, {2 * R_}},
                 {kPoolFromKeys, {R_}},
                 {kPoolFromTails, {3 * N}},
                 {kPooledRows, {R_}},
                 {kTailRows, {R_}},
                 {kRowKvLen, {R_}},
                 {kKvLen, {1, 1}},
                 {kKvStart, {1, 1}},
                 {kWindows, {R_, 2}},
                 {kListTails, {1, 1, R_, 2}}}) {
            if (!env.tables.contains(name)) {
                env.tables.add(name, shape);
            }
        }
        const Qwen4Args& a = env.args;
        for (const int layer : a.qsa_layers) {
            if (env.options.layers &&
                std::find(env.options.layers->begin(), env.options.layers->end(), layer) == env.options.layers->end()) {
                continue;  // not loaded: run's weight lookup names the layer
            }
            consts_.emplace(layer, load(layer));
        }
    }

    void run(int layer) override {
        if (!qsa_layer(env_.args, layer)) {
            throw std::logic_error("qwen4 qsa: layer " + std::to_string(layer) + " is not a QSA layer");
        }
        const auto it = consts_.find(layer);
        if (it == consts_.end()) {
            (void)env_.weight(layer, "self_attn.q_norm.weight");  // throws, naming the layer
            throw std::logic_error("qwen4 qsa: layer " + std::to_string(layer) + " is not loaded");
        }
        const LayerConsts& c = it->second;
        const int i = qsa_index(env_.args, layer);
        const StepTables& t = env_.tables;
        const std::string w = "self_attn.";
        Buffers& b = env_.buffers;
        const ttnn::Tensor& x = qsa32_ ? b.attn_x32 : b.attn_x;
        const ttnn::Tensor& xi = ix32_ ? b.attn_x32 : b.attn_x;
        angles_.gather(*rope_, t.tensor(kPositions));

        // q ‖ gate per head, k, v; the q/k norms (fp32 in, out in the attention's dtype).
        matmul(x, env_.weight(layer, w + "q_proj.weight"), qp_);
        split_q_gate();
        env_.point("qsa.gate", layer, gate_);
        ops::block_norm(q_, c.q_norm, eps_, q_normed_, kDim, true);
        env_.point("qsa.q_normed", layer, q_normed_);
        k_mm_.run(x, env_.weight(layer, w + "k_proj.weight"), k_);
        ops::block_norm(k_, c.k_norm, eps_, k_normed_, kDim, true);
        env_.point("qsa.k_normed", layer, k_normed_);
        v_mm_.run(x, env_.weight(layer, w + "v_proj.weight"), v_);
        if (R_ != 32) {
            split_heads(q_normed_, kHeads, qh_);
            split_heads(k_normed_, kKvHeads, kh_);
            split_heads(v_, kKvHeads, vh_);
        }
        rotate(qh_, qsa32_, angles_, q_rope_);
        rotate(kh_, qsa32_, angles_, k_rope_);
        if (R_ == 32) {
            env_.point("qsa.q", layer, q_normed_);
        } else if (env_.shape.points != nullptr) {
            ttnn::Tensor flat = probe_copy(qh_);
            env_.point("qsa.q", layer, flat);
        }

        // K/V rows into the set (bf16 rows, packed to the state's dtype), before scoring and attention.
        write_kv(kh_, state_.k(i));
        write_kv(vh_, state_.v(i));

        // The indexer: q (norm, RoPE), the raw key, pooling and the tails.
        const ttnn::Tensor& qk_w = env_.weight(layer, w + "indexer.index_qk_proj.weight");
        if (qk_padded_) {
            qk_mm_.run(xi, qk_w, qk_pad_);
            if (R_ != 32) {
                columns(qk_pad_, 0, kIxQK, qk_);
            }
        } else {
            qk_mm_.run(xi, qk_w, qk_);
        }
        env_.point("indexer.qk", layer, qk_);
        const ttnn::Tensor& qk = ix32_ ? qk_ : qk32_;
        if (!ix32_) {
            ttnn::typecast(qk_, ttnn::DataType::FLOAT32, std::nullopt, qk32_);
        }
        columns(qk, 0, kIxQ, ix_q_);
        columns(qk, kIxQ, kIxDim, raw_);
        ops::block_norm(ix_q_, c.ix_q, eps_, ix_q_normed_, kIxDim, true);
        env_.point("indexer.q_normed", layer, ix_q_normed_);
        if (R_ != 32) {
            split_heads(ix_q_normed_, kIxHeads, ix_qh_);
        }
        rotate(ix_qh_, ix32_, angles_, ix_rope_);
        if (ix32_) {
            ttnn::typecast(ix_qh_, ttnn::DataType::BFLOAT16, std::nullopt, ix_q16_);
        }
        const ttnn::Tensor raw = ttnn::untilize(raw_);
        pool(c, i, raw);
        ops::write_rows(raw, t.tensor(kTailRows), state_.tail(i), 0);  // after the pooling read the tails

        // Scores and top blocks, per block of rows; the own points; the list and attention.
        score(layer, i);
        env_.point(kQsaOwnPicks, layer, picks_);
        ops::qsa_index_list(picks_, t.tensor(kListTails), list_);
        ops::qsa_attention(qh_, state_.k(i), state_.v(i), list_, kScale, attn_);
        env_.point("qsa.attn", layer, attn_);
        ttnn::sigmoid(
            gate_,
            static_cast<int>(ttnn::operations::unary::VecMode::RC),
            ttnn::operations::unary::SigmoidMode::ACCURATE,
            std::nullopt,
            gate_);
        mul(attn_, gate_, gated_);
        env_.point("qsa.gated", layer, gated_);
        o_mm_.run(gated_, env_.weight(layer, w + "o_proj.weight"), b.attn_y);
    }

    void tables(const dense::Step& step, int chunk, StepTables& t) override {
        const QsaTables q = qsa_tables(step, static_cast<int>(R_), state_.sets(), state_.S());
        const auto put = [&](const char* name, const std::vector<std::uint32_t>& v) {
            std::vector<std::uint32_t>& host = t.host(name, chunk);
            std::copy(v.begin(), v.end(), host.begin());
        };
        put(kPositions, q.positions);
        put(kPoolPositions, q.pool_positions);
        put(kKvRows, q.kv_rows);
        put(kPooledRows, q.pooled_rows);
        put(kTailRows, q.tail_rows);
        put(kRowKvLen, q.row_kv_len);
        put(kWindows, q.windows);
        put(kListTails, q.list_tails);
        t.host(kKvLen, chunk)[0] = q.kv_len;
        t.host(kKvStart, chunk)[0] = q.kv_start;
        // pool_sources inverted: each source (a step row, or a set's tail slot) to its slot j·R + c of pool_, c the
        // row closing its block and j its place in it. A source serves at most one block.
        std::vector<std::uint32_t>& keys = t.host(kPoolFromKeys, chunk);
        std::vector<std::uint32_t>& tails = t.host(kPoolFromTails, chunk);
        std::fill(keys.begin(), keys.end(), ops::skip_row);
        std::fill(tails.begin(), tails.end(), ops::skip_row);
        for (std::uint32_t c = 0; c < R_; ++c) {
            for (std::uint32_t j = 0; j < kRatio; ++j) {
                const std::uint32_t src = q.pool_sources[(std::size_t{c} * kRatio) + j];
                if (src == ops::skip_row) {
                    continue;
                }
                std::uint32_t& at = src < R_ ? keys.at(src) : tails.at(src - R_);
                if (at != ops::skip_row) {
                    throw std::logic_error("qwen4 qsa: a pooling source serves two blocks");
                }
                at = (j * R_) + c;
            }
        }
        if (spans_.size() <= static_cast<std::size_t>(chunk)) {
            spans_.resize(static_cast<std::size_t>(chunk) + 1);
        }
        spans_[static_cast<std::size_t>(chunk)] = {q.kv_start, q.kv_len};
    }

private:
    LayerConsts load(int layer) {
        const auto replicated = [&](const std::string& name, std::uint32_t d, std::uint32_t h) {
            const std::vector<bfloat16> v = bf16_values(env_, layer, "self_attn." + name, d, "qsa");
            std::vector<bfloat16> row;
            row.reserve(std::size_t{d} * h);
            for (std::uint32_t k = 0; k < h; ++k) {
                row.insert(row.end(), v.begin(), v.end());
            }
            return ttnn::Tensor::from_vector(
                std::move(row), spec(ttnn::Shape({1, d * h}), ttnn::DataType::BFLOAT16), &env_.device);
        };
        return {
            .q_norm = replicated("q_norm.weight", kDim, kHeads),
            .k_norm = replicated("k_norm.weight", kDim, kKvHeads),
            .ix_q = replicated("indexer.q_layernorm.weight", kIxDim, kIxHeads),
            .ix_k = replicated("indexer.k_layernorm.weight", kIxDim, 1)};
    }

    // x's dtype for q, k and v.
    ttnn::DataType att_in() const { return qsa32_ ? ttnn::DataType::FLOAT32 : ttnn::DataType::BFLOAT16; }

    // A HiFi4 weight matmul planned on the first loaded QSA layer's weight.
    static WeightMatmul weight_matmul(StageEnv& env, std::string_view name, ttnn::DataType out, ttnn::DataType in0) {
        return {env, name, env.first_loaded(name, env.args.qsa_layers), tt::tt_metal::MathFidelity::HiFi4, out, in0};
    }

    // HiFi4, fp32 accumulation, for either Pack dtype of the weight; the output's dtype is out's.
    void matmul(const ttnn::Tensor& a, const ttnn::Tensor& w, const ttnn::Tensor& out) const {
        ttnn::matmul(
            a,
            w,
            false,
            false,
            std::nullopt,
            out.dtype(),
            std::nullopt,
            std::nullopt,
            hifi4_,
            std::nullopt,
            std::nullopt,
            out);
    }

    // q_proj's [R, 8192]: head h's q is tile columns 16h … 16h + 7, its gate 16h + 8 … 16h + 15. On the ROW_MAJOR
    // page view [1, R/32 · 16, 16, 1024] each is one slice of 8 rows, the token-major [R, 4096] TILE pages in order.
    void split_q_gate() {
        const std::uint32_t groups = R_ / 32 * kHeads;
        const auto rows = [&](const ttnn::Tensor& t, std::uint32_t n) {
            return dense::page_view(t, ttnn::Shape({1, groups, n, kTileValues}), 0, ttnn::Layout::ROW_MAJOR);
        };
        constexpr std::uint32_t half = kDim / 32;
        const ttnn::Tensor all = rows(qp_, 2 * half);
        ttnn::slice(all, Index{0, 0, 0, 0}, Index{1, groups, half, kTileValues}, kStep, std::nullopt, rows(q_, half));
        ttnn::slice(
            all, Index{0, 0, half, 0}, Index{1, groups, 2 * half, kTileValues}, kStep, std::nullopt, rows(gate_, half));
    }

    // Columns [from, from + width) of a [1,1,R,W] TILE into out [1,1,R,width] TILE (tile-aligned).
    void columns(const ttnn::Tensor& t, std::uint32_t from, std::uint32_t width, const ttnn::Tensor& out) const {
        ttnn::slice(t, Index{0, 0, 0, from}, Index{1, 1, R_, from + width}, kStep, std::nullopt, out);
    }

    // RoPE of every head of x [1,H,R,D] in place, bf16 (dense::rope) or fp32 (rope32).
    void rotate(const ttnn::Tensor& x, bool fp32, const Angles& a, const dense::RopeScratch& scratch) const {
        if (fp32) {
            rope32(x, a.cos32, a.sin32, rope_->trans64, *rope32_, hifi4_);
        } else {
            dense::rope(x, a.cos, a.sin, rope_->trans, scratch);
        }
    }

    // Head-major [1,2,R,256] K or V rows (bf16, or fp32 typecast to k16_ first) into the set's [N,2,S,256] state.
    void write_kv(const ttnn::Tensor& h, const ttnn::Tensor& state) {
        const bool fp32 = h.dtype() != ttnn::DataType::BFLOAT16;
        if (fp32) {
            ttnn::typecast(h, ttnn::DataType::BFLOAT16, std::nullopt, k16_);
        }
        const ttnn::Tensor src =
            ttnn::experimental::view(ttnn::untilize(fp32 ? k16_ : h), ttnn::Shape({1, 1, kKvHeads * R_, kDim}));
        const auto& s = state.logical_shape();
        ops::write_tile_rows(
            src, env_.tables.tensor(kKvRows), dense::page_view(state, ttnn::Shape({1, 1, s[0] * s[1] * s[2], kDim})));
    }

    // The pooled keys of the rows closing a block: the raw keys of its 4 positions (the set's tail slots before the
    // step, the step's own rows) scattered into pool_'s 4 slabs (slab j at rows j·R …, row c for the row closing the
    // block), summed in fp32 and · 0.25 (rounded to bf16 unless indexer), k_layernorm, RoPE at 4b, written to the
    // set's pooled rows.
    void pool(const LayerConsts& c, int i, const ttnn::Tensor& raw) {
        const StepTables& t = env_.tables;
        ops::write_rows(state_.tail(i), t.tensor(kPoolFromTails), pool_, 0);
        ops::write_rows(raw, t.tensor(kPoolFromKeys), pool_, 0);
        const auto slab = [&](std::uint32_t j) {
            return ttnn::to_layout(
                dense::page_view(
                    pool_, ttnn::Shape({1, 1, R_, kIxDim}), std::uint64_t{j} * R_, ttnn::Layout::ROW_MAJOR),
                ttnn::Layout::TILE);
        };
        add(slab(0), slab(1), pool_sum_);
        add(pool_sum_, slab(2), pool_sum_);
        add(pool_sum_, slab(3), pool_sum_);
        ttnn::multiply(pool_sum_, 1.0f / kRatio, std::nullopt, std::nullopt, pool_sum_);
        if (!ix32_) {
            ttnn::typecast(pool_sum_, ttnn::DataType::BFLOAT16, std::nullopt, pool16_);
            ttnn::typecast(pool16_, ttnn::DataType::FLOAT32, std::nullopt, pool_sum_);
        }
        ops::block_norm(pool_sum_, c.ix_k, eps_, pooled_, kIxDim, true);
        pool_angles_.gather(*rope_, t.tensor(kPoolPositions));
        rotate(pooled_, ix32_, pool_angles_, pool_rope_);
        if (ix32_) {
            ttnn::typecast(pooled_, ttnn::DataType::BFLOAT16, std::nullopt, pooled16_);
        }
        ops::write_tile_rows(ttnn::untilize(ix32_ ? pooled16_ : pooled_), t.tensor(kPooledRows), state_.pooled(i));
    }

    // indexer_score_dsa per block of B rows (bf16 q, the set's pooled keys, weights 1/√128; its causal mask inert at
    // ratio 1 and chunk_start_idx T − 32; rows masked by row_kv_len, columns from kv_start's floor32 to kv_len's
    // ceil32), then topk_large_indices in each row's window, slice-written into picks_. Eager: the scores of those
    // columns as the own-scores point.
    void score(int layer, int i) {
        const StepTables& t = env_.tables;
        const ttnn::Tensor& keys = state_.pooled(i);
        const std::uint32_t T = keys.logical_shape()[2];
        const ttnn::Tensor& q = ix32_ ? ix_q16_ : ix_qh_;
        const bool probing = env_.shape.points != nullptr;
        std::uint32_t lo = 0, hi = 0;
        if (probing) {
            const auto [start, len] = spans_.at(static_cast<std::size_t>(env_.shape.chunk));
            lo = start / 32 * 32;
            hi = std::min((len + 31) / 32 * 32, T);
        }
        std::vector<ttnn::Tensor> parts;
        for (std::uint32_t first = 0; first < R_; first += B_) {
            const bool whole = B_ == R_;
            const auto rows = [&](const ttnn::Tensor& x) {
                const auto& s = x.logical_shape();
                return ttnn::slice(x, Index{0, 0, first, 0}, Index{s[0], s[1], first + B_, s[3]}, kStep);
            };
            const ttnn::Tensor row_kv_len = whole ? t.tensor(kRowKvLen)
                                                  : ttnn::slice(
                                                        t.tensor(kRowKvLen),
                                                        ttsl::SmallVector<std::uint32_t>{first},
                                                        ttsl::SmallVector<std::uint32_t>{first + B_},
                                                        ttsl::SmallVector<std::uint32_t>{1});
            const ttnn::Tensor windows = whole ? t.tensor(kWindows)
                                               : ttnn::slice(
                                                     t.tensor(kWindows),
                                                     ttsl::SmallVector<std::uint32_t>{first, 0},
                                                     ttsl::SmallVector<std::uint32_t>{first + B_, 2},
                                                     ttsl::SmallVector<std::uint32_t>{1, 1});
            ttnn::Tensor scores = ttnn::experimental::indexer_score_dsa(
                whole ? q : rows(q),
                keys,
                weights_,
                T - kKeyPad,
                1,
                {},
                score_,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                false,
                t.tensor(kKvLen),
                row_kv_len,
                t.tensor(kKvStart));
            const ttnn::Tensor top = ttnn::experimental::topk_large_indices(
                scores,
                kTop,
                std::nullopt,
                std::nullopt,
                0,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                windows);
            ttnn::experimental::slice_write(top, picks_, {0, 0, first, 0}, {1, 1, first + B_, kTop}, kStep);
            if (probing) {
                parts.push_back(ttnn::slice(scores, Index{0, 0, 0, lo}, Index{1, 1, B_, std::max(hi, lo + 32)}, kStep));
            }
            scores.deallocate();
        }
        if (probing) {
            ttnn::Tensor probe = parts.size() == 1 ? parts.front() : ttnn::concat(parts, 2);
            env_.point(kQsaOwnScores, layer, probe);
        }
    }

    StageEnv& env_;
    QsaState& state_;
    std::uint32_t R_;
    bool qsa32_, ix32_;
    ttnn::DataType att_dt_, ix_dt_;
    float eps_;
    ttnn::ComputeKernelConfig hifi4_, score_;
    std::shared_ptr<RopeHolder> rope_;
    Angles angles_, pool_angles_;  // at qsa.positions, at qsa.pool_positions
    std::uint32_t B_ = 32;         // score block rows
    // [1,1,R,·] TILE unless said: q_proj's out [R, 8192] fp32; q and gate token-major [R, 4096] fp32; the normed q
    // and k and the attention's out and gated input in the attention's dtype; k [R, 512] fp32, v [R, 512] bf16.
    ttnn::Tensor qp_, q_, gate_, q_normed_, k_, k_normed_, v_, attn_, gated_;
    ttnn::Tensor qh_, kh_, vh_;  // head-major [1,16|2|2,R,256]: page views of the token-major ones at R 32
    ttnn::Tensor k16_;           // fp32 attention: kh_ in bf16, the K write's source
    // The indexer: index_qk_proj's out [R, 640] (its dtype; qk32_ its fp32 copy otherwise), q [R, 512] fp32, normed
    // q, head-major [1,4,R,128] (a page view at R 32; ix_q16_ its bf16 copy, the scorer's), the raw key [R, 128] fp32.
    ttnn::Tensor qk_, qk32_, ix_q_, ix_q_normed_, ix_qh_, ix_q16_, raw_;
    ttnn::Tensor qk_pad_;  // index_qk_proj's padded output when its weight is padded
    bool qk_padded_ = false;
    ttnn::Tensor pool_;               // [1,1,4R,128] fp32 ROW_MAJOR: the 4 slabs of the raw keys pooled
    ttnn::Tensor pool_sum_, pool16_;  // [R, 128] fp32, bf16
    ttnn::Tensor pooled_, pooled16_;  // the pooled keys normed and rotated (the indexer's dtype), bf16
    ttnn::Tensor weights_;            // [1,1,B,4] bf16: 1/√128
    ttnn::Tensor picks_;              // [1,1,R,512] u32 ROW_MAJOR
    ttnn::Tensor list_;               // [1,1,R,2052] u32 ROW_MAJOR
    dense::RopeScratch q_rope_, k_rope_, ix_rope_, pool_rope_;
    std::optional<Rope32Scratch> rope32_;
    std::map<int, LayerConsts> consts_;                           // by loaded QSA layer
    std::vector<std::pair<std::uint32_t, std::uint32_t>> spans_;  // by chunk: (kv_start, kv_len), the probe's
    WeightMatmul k_mm_, v_mm_, o_mm_, qk_mm_;
};

}  // namespace

void check_qsa_args(const Qwen4Args& a) {
    const auto need = [](const char* field, auto value, auto want) {
        if (value != want) {
            std::ostringstream s;
            s << "qwen4 qsa: " << field << " " << value << ", not " << want;
            throw std::invalid_argument(s.str());
        }
    };
    need("num_attention_heads", a.num_attention_heads, static_cast<int>(kHeads));
    need("num_key_value_heads", a.num_key_value_heads, static_cast<int>(kKvHeads));
    need("head_dim", a.head_dim, static_cast<int>(kDim));
    need("indexer_n_heads", a.indexer_n_heads, static_cast<int>(kIxHeads));
    need("indexer_kv_heads", a.indexer_kv_heads, 1);
    need("indexer_head_dim", a.indexer_head_dim, static_cast<int>(kIxDim));
    need("indexer_compress_ratio", a.indexer_compress_ratio, static_cast<int>(kRatio));
    need("indexer_budget", a.indexer_budget, static_cast<int>(kBudget));
    const double rotary = a.head_dim * a.partial_rotary_factor;
    if (rotary != kRot) {
        throw std::invalid_argument(
            "qwen4 qsa: head_dim · partial_rotary_factor " + std::to_string(a.head_dim) + "·" +
            str(a.partial_rotary_factor) + " = " + str(rotary) + ", not 64");
    }
    need("output_gate_type", a.output_gate_type, std::string("sigmoid"));
}

std::uint32_t qsa_score_rows(std::uint32_t R, std::uint64_t T) {
    if (R < 32 || R % 32 != 0 || T == 0) {
        throw std::invalid_argument(
            "qwen4 qsa: score rows of R " + std::to_string(R) + " over T " + std::to_string(T) +
            " (R a positive multiple of 32, T positive)");
    }
    for (std::uint32_t b = R; b > 32; b -= 32) {
        if (R % b == 0 && std::uint64_t{b} * T * 2 <= kScoreBytes) {
            return b;
        }
    }
    return 32;
}

std::unique_ptr<Stage> make_qsa(StageEnv& env) {
    check_qsa_args(env.args);
    auto* state = dynamic_cast<QsaState*>(env.state.qsa.get());
    if (state == nullptr) {
        return std::make_unique<UnloadedQsa>();
    }
    return std::make_unique<Qsa>(env, *state);
}

}  // namespace ttiom::models::qwen4
