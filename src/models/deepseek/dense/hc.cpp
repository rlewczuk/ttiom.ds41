// SPDX-License-Identifier: Apache-2.0

#include "models/deepseek/dense/hc.hpp"

#include <cstdint>

#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>
#include <ttnn/operations/reduction/generic/generic_reductions.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

#include "dense/tensor_helpers.hpp"
#include "ttiom/ops/hc_mixes.hpp"
#include "ttiom/ops/hc_post.hpp"
#include "ttiom/ops/hc_pre.hpp"

namespace ttiom::models::deepseek::hc {

ttnn::Tensor row_sum(const ttnn::Tensor& x) {
    constexpr std::uint32_t kChunk = 1024;  // the view's chunk width: 32 tiles of a tile row
    const auto& shape = x.logical_shape();
    const std::uint32_t R = shape[-2];
    const std::uint32_t W = shape[-1];
    if (W % kChunk != 0 || W <= kChunk || R % 32 != 0 || x.layout() != ttnn::Layout::TILE ||
        x.memory_config() != tt::tt_metal::MemoryConfig{}) {
        return ttnn::sum(x, -1, true);
    }
    // A [1,1,R,W] TILE tensor's pages are tile-row-major, so chunk k of tile row r is element [r, k] of the view:
    // W/1024 row sums of 1024 in parallel, then their sum in chunk order.
    const ttnn::Tensor view = dense::page_view(x, ttnn::Shape({R / 32, W / kChunk, 32, kChunk}));
    const ttnn::Tensor chunks = ttnn::sum(view, -1, true);  // [R/32, W/1024, 32, 1]
    // [R/32, 1, 32, 1] → [1, 1, R, 1]: the same pages, so ttnn::reshape returns a view that owns them.
    return ttnn::reshape(ttnn::sum(chunks, 1, true), ttnn::Shape({1, 1, R, 1}));
}

ttnn::Tensor rms_scale(const ttnn::Tensor& x, float eps) {
    const auto width = static_cast<float>(x.logical_shape()[-1]);
    const ttnn::Tensor ss = row_sum(ttnn::multiply(x, x));
    ttnn::multiply(ss, 1.0f / width, std::nullopt, std::nullopt, ss);
    ttnn::add(ss, eps, std::nullopt, std::nullopt, ss);
    ttnn::rsqrt(ss, false, std::nullopt, ss);
    return ss;
}

void pre(const ttnn::Tensor& streams, const ttnn::Tensor& mix, const ttnn::Tensor& out) {
    ops::hc_pre(streams, mix, out);
}

void post(
    const ttnn::Tensor& x,
    const ttnn::Tensor& residual,
    const ttnn::Tensor& post,
    const ttnn::Tensor& comb,
    const ttnn::Tensor& out) {
    ops::hc_post(x, residual, post, comb, out);
}

void mixes(
    const ttnn::Tensor& streams,
    const MixWeights& w,
    float norm_eps,
    const ttnn::Tensor& projection,
    const ttnn::Tensor& pre,
    const ttnn::Tensor& post,
    const ttnn::Tensor& comb) {
    ops::hc_mixes(streams, w.fn_hi, w.fn_lo, norm_eps, projection);
    ops::split_sinkhorn(projection, w.sinkhorn, pre, post, comb);
}

}  // namespace ttiom::models::deepseek::hc
