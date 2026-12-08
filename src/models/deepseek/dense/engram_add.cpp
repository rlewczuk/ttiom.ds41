// SPDX-License-Identifier: Apache-2.0

#include "models/deepseek/dense/engram_add.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp>
#include <ttnn/operations/data_movement/transpose/transpose.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/ternary/ternary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/reduction/generic/generic_reductions.hpp>

#include "models/deepseek/dense/hc.hpp"
#include "dense/tensor_helpers.hpp"
#include "models/deepseek/engram/hash_policy.hpp"
#include "ttiom/ops/rounding.hpp"
#include "models/deepseek/dense/dram_sharded_table.hpp"

namespace ttiom::models::deepseek {

namespace {

constexpr std::uint32_t kStreams = 4;  // hc_mult
constexpr std::uint32_t kDim = 5120;
constexpr std::uint32_t kKvWidth = (kStreams + 1) * kDim;
// The staged rows' width, wkv's K: every row id's values of a token and layer.
constexpr auto kRowsWidth = static_cast<std::uint32_t>(engram::kColumns * engram::kRowValues);
constexpr float kClamp = 1e-6f;  // model.py's clamp_value
// Pages (tiles) of one 32-row tile row: a stream's 5120 columns, the streams' 4 · 5120, kv's 5 · 5120.
constexpr std::uint64_t kStreamPages = kDim / 32;
constexpr std::uint64_t kStreamsPages = kStreams * kStreamPages;
constexpr std::uint64_t kKvPages = kKvWidth / 32;

ttnn::Tensor zeros(ttnn::MeshDevice& device, const ttnn::Shape& shape, ttnn::DataType dtype, ttnn::Layout layout) {
    return ttnn::zeros(shape, dtype, layout, std::ref(device), tt::tt_metal::MemoryConfig{});
}

std::vector<float> to_floats(const ttnn::Tensor& t) {
    const std::vector<bfloat16> v = t.to_vector<bfloat16>();
    std::vector<float> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
        out[i] = static_cast<float>(v[i]);
    }
    return out;
}

}  // namespace

EngramAdd::EngramAdd(const dense::Context& ctx, const dense::ModelArgs& args, std::span<const int> layers) :
    device_(ctx.device), eps_(static_cast<float>(args.norm_eps)) {
    if (args.dim != static_cast<int>(kDim) || args.hc_mult != static_cast<int>(kStreams)) {
        throw std::invalid_argument("EngramAdd: a model other than dim 5120 with 4 streams");
    }
    for (const int L : layers) {
        const std::string prefix = "layers." + std::to_string(L) + ".engram.";
        Weights w{.wkv = ctx.upload_sharded(dense::kDramShardedTable, prefix + "wkv.weight"), .qk = ttnn::Tensor()};
        // bf16 × bf16 is exact in fp32, so the product does not depend on the device's multiply fidelity.
        const std::vector<float> q = to_floats(ctx.upload(prefix + "q_weight"));
        const std::vector<float> k = to_floats(ctx.upload(prefix + "k_weight"));
        if (q.size() != std::size_t{kStreams} * kDim || k.size() != q.size()) {
            throw std::invalid_argument("EngramAdd: " + prefix + "q_weight or k_weight is not [4, 5120]");
        }
        std::vector<float> qk(q.size());
        for (std::size_t i = 0; i < q.size(); ++i) {
            qk[i] = q[i] * k[i];
        }
        const tt::tt_metal::TensorSpec spec(
            ttnn::Shape({1, kStreams, 1, kDim}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::FLOAT32, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
        w.qk = ttnn::Tensor::from_vector(std::move(qk), spec, &ctx.device);
        layers_.emplace(L, std::move(w));
    }
    if (layers_.empty()) {
        throw std::invalid_argument("EngramAdd: no Engram layers");
    }
}

EngramAdd::Shape& EngramAdd::shape(int R) { return const_cast<Shape&>(std::as_const(*this).shape(R)); }

const EngramAdd::Shape& EngramAdd::shape(int R) const {
    for (const auto& s : shapes_) {
        if (s->R == R) {
            return *s;
        }
    }
    throw std::out_of_range("EngramAdd: no buffers for a shape of " + std::to_string(R) + " rows");
}

void EngramAdd::allocate(int R) {
    namespace hc = ttiom::dense::hc;
    for (const auto& s : shapes_) {
        if (s->R == R) {
            return;
        }
    }
    auto s = std::make_unique<Shape>();
    s->R = R;
    const auto r = static_cast<std::uint32_t>(R);
    const Weights& w0 = layers_.begin()->second;
    s->wkv.emplace(dense::ds::Linear::of(
        device_, dense::kDramShardedTable, "engram.wkv.weight", w0.wkv.front(), r, tt::tt_metal::MathFidelity::LoFi));
    const std::uint32_t chunk = s->wkv->plan().chunk_tiles * 32;
    const auto chunks = static_cast<std::uint32_t>(w0.wkv.size());
    if (chunk * chunks != kKvWidth) {
        throw std::invalid_argument("EngramAdd: wkv's chunks do not cover kv's 25600 columns unpadded");
    }
    for (std::uint32_t c = 0; c < (r == 32 ? 1 : chunks); ++c) {
        s->kv.push_back(zeros(
            device_, ttnn::Shape({1, 1, r, r == 32 ? kKvWidth : chunk}), ttnn::DataType::BFLOAT16, ttnn::Layout::TILE));
    }
    for (std::uint32_t c = 0; c < chunks; ++c) {
        s->wkv_out.push_back(
            r == 32 ? dense::page_view(s->kv.front(), ttnn::Shape({1, 1, r, chunk}), std::uint64_t{c} * (chunk / 32))
                    : s->kv[c]);
    }
    for (std::uint32_t b = 0; b < r / 32; ++b) {
        s->gate.push_back(
            zeros(device_, ttnn::Shape({1, kStreams, 32, 1}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE));
    }
    shapes_.push_back(std::move(s));
    if (shapes_.size() == 1) {
        kv32_ = zeros(device_, ttnn::Shape({1, 1, 32, kKvWidth}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE);
        P_ = zeros(device_, ttnn::Shape({1, 3 * kStreams, 32, kDim}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE);
    }
}

void EngramAdd::add(int layer, const ttnn::Tensor& rows, ttnn::Tensor& streams) {
    namespace hc = ttiom::dense::hc;
    const auto R = static_cast<int>(streams.logical_shape()[-2]);
    if (R % 32 != 0) {
        throw std::invalid_argument("EngramAdd::add: " + std::to_string(R) + " rows, not a multiple of 32");
    }
    const auto r = static_cast<std::uint32_t>(R);
    if (rows.logical_shape() != ttnn::Shape({1, 1, r, kRowsWidth}) || rows.dtype() != ttnn::DataType::BFLOAT16 ||
        rows.layout() != ttnn::Layout::ROW_MAJOR) {
        throw std::logic_error(
            "EngramAdd::add: layer " + std::to_string(layer) + "'s rows are not [1,1," + std::to_string(R) + "," +
            std::to_string(kRowsWidth) + "] bf16 ROW_MAJOR (a test Engram hook opened with the wkv choice?)");
    }
    Shape& s = shape(R);
    const Weights& w = layers_.at(layer);

    // Every op that takes an output tensor gets a preallocated one (ARCH § 4.3); the transients are the outputs of
    // the ops that take none: the tilize, and per block the sum and its slice sk.
    {
        const ttnn::Tensor x = ttnn::tilize_with_zero_padding(rows);
        ttiom::ops::round_fp8_e4m3(x, x);
        s.wkv->run(x, w.wkv, s.wkv_out);
    }

    // model.py 355-360, per (row, stream), in fp32. multiply takes binary_ng's SFPU kernel for any float dtype pair:
    // a bf16 operand unpacks to fp32 DST (it widens exactly), so the products of bf16 key are those of key cast to
    // fp32 (the TF32 read of ffn_add.cpp's note is ADD's FPU default). addcmul needs one dtype for all its inputs
    // (ternary.cpp, TT_FATAL), so value is cast to fp32. At R = 32 key is read from kv as is; at R > 32 key stream 2
    // straddles kv's two parts, so key and value are gathered into kv32 by the cast. One 32-row block at a time:
    // within a tile row, stream j of the streams and key block j of kv are contiguous page ranges, so the 4 streams
    // are dim 1 of page views and need no slices.
    const ttnn::Shape four({1, kStreams, 32, kDim});
    const ttnn::Shape one({1, 1, 32, kDim});
    const auto parts = static_cast<std::uint32_t>(s.kv.size());
    const ttnn::Tensor k = dense::page_view(parts == 1 ? s.kv.front() : kv32_, four);
    const ttnn::Tensor v = dense::page_view(kv32_, one, kStreamsPages);
    const ttnn::Tensor ph = dense::page_view(P_, four, 0);
    const ttnn::Tensor pk = dense::page_view(P_, four, kStreamsPages);
    const ttnn::Tensor pd = dense::page_view(P_, four, 2 * kStreamsPages);
    const ttnn::Shape gates({1, kStreams, 32, 1});
    const float inv_sqrt_dim = 1.0f / std::sqrt(static_cast<float>(kDim));
    const std::uint64_t part_pages = kKvPages / parts;
    const ttnn::Shape part({1, 1, 32, kKvWidth / parts});
    for (std::uint32_t b = 0; b < static_cast<std::uint32_t>(R) / 32; ++b) {
        const ttnn::Tensor h = dense::page_view(streams, four, kStreamsPages * b);  // the output, in place
        if (parts == 1) {
            // R = 32, so b = 0: value only.
            ttnn::typecast(
                dense::page_view(s.kv.front(), one, kStreamsPages), ttnn::DataType::FLOAT32, std::nullopt, v);
        } else {
            // Block b of each kv part into its columns of kv32.
            for (std::uint32_t c = 0; c < parts; ++c) {
                ttnn::typecast(
                    dense::page_view(s.kv[c], part, part_pages * b),
                    ttnn::DataType::FLOAT32,
                    std::nullopt,
                    dense::page_view(kv32_, part, part_pages * c));
            }
        }
        // fast_and_approximate_mode = false keeps the two multiplies of bf16 key on the SFPU, should MUL's default
        // change (the FPU reads the fp32 operand at TF32).
        ttnn::multiply(h, h, std::nullopt, std::nullopt, ph);
        ttnn::multiply(k, k, std::nullopt, std::nullopt, pk, {}, {}, {}, /*fast_and_approximate_mode=*/false);
        ttnn::multiply(h, k, std::nullopt, std::nullopt, pd, {}, {}, {}, /*fast_and_approximate_mode=*/false);
        ttnn::multiply(pd, w.qk, std::nullopt, std::nullopt, pd);
        // [1,12,32,1]: tile rows 0-3 Σ h², 4-7 Σ k², 8-11 Σ h·k·qk, one reduce over the 12 tile rows. Taken as the
        // column sums of P's transpose: tt-metal's fp32 SFPU row SUM adds a tile's 4-row groups in different trees,
        // so a row's bits would depend on its row in the tile (§ 8.2.7 row 4); the column SUM runs the same
        // sequence in every column lane. The fp32 transposes unpack to Dest, exact.
        const ttnn::Tensor sums = ttnn::transpose(ttnn::sum(ttnn::transpose(P_, -2, -1), -2, true), -2, -1);
        // rsqrt(sum / 5120 + eps) of sh and sk in place, as hc::rms_scale computes it.
        const ttnn::Tensor norms = dense::page_view(sums, ttnn::Shape({1, 2 * kStreams, 32, 1}));
        ttnn::multiply(norms, 1.0f / static_cast<float>(kDim), std::nullopt, std::nullopt, norms);
        ttnn::add(norms, eps_, std::nullopt, std::nullopt, norms);
        ttnn::rsqrt(norms, false, std::nullopt, norms);
        const ttnn::Tensor sh = dense::page_view(sums, gates);
        const ttnn::Tensor d = dense::page_view(sums, gates, std::uint64_t{2} * kStreams);
        // Page 4 is not bank-aligned, so sk is a copy.
        const ttnn::Tensor sk = ttnn::slice(
            sums,
            ttsl::SmallVector<std::uint32_t>{0, kStreams, 0, 0},
            ttsl::SmallVector<std::uint32_t>{1, 2 * kStreams, 32, 1},
            ttsl::SmallVector<std::uint32_t>{1, 1, 1, 1});
        const ttnn::Tensor& g = s.gate[b];
        ttnn::multiply(d, sh, std::nullopt, std::nullopt, g);
        ttnn::multiply(g, sk, std::nullopt, std::nullopt, g);
        ttnn::multiply(g, inv_sqrt_dim, std::nullopt, std::nullopt, g);
        // sigmoid(copysign(sqrt(max(|g|, 1e-6)), g)); sign(0) = 0 gives sigmoid(0) at g = 0 exactly.
        ttnn::abs(g, std::nullopt, sh);
        ttnn::relu_min(sh, kClamp, std::nullopt, sh);
        ttnn::sqrt(sh, false, std::nullopt, sh);
        ttnn::sign(g, std::nullopt, g);
        ttnn::multiply(g, sh, std::nullopt, std::nullopt, g);
        ttnn::sigmoid(
            g,
            static_cast<int>(ttnn::operations::unary::VecMode::RC),
            ttnn::operations::unary::SigmoidMode::ACCURATE,
            std::nullopt,
            g);
        // h + v · g: v broadcast over the streams, g over the columns.
        ttnn::addcmul(h, v, g, 1.0f, std::nullopt, h);
    }

    if (on_add_) {
        if (device_.mesh_command_queue(0).trace_id().has_value()) {
            throw std::logic_error("EngramAdd::add: testing::on_add is set while a trace is being captured");
        }
        on_add_(layer, R);
    }
}

}  // namespace ttiom::models::deepseek
