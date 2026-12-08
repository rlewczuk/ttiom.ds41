// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/ops/sinkhorn.hpp"

// DeepSeek-V4.1's hyper-connections (model.py 950-968, kernel.py 406-474; HC spec § Interfaces): the four fp32
// streams packed as [1,1,R,4·5120], stream s in columns s·5120 ..; mixes per row pre [4], post [4] and comb [16],
// comb column 4i+j = comb[i][j], i the input stream and j the output stream, each mix column c on the device at
// element column kColumnPitch·c (split_sinkhorn's layout). Outputs are preallocated; pre, post and mixes run on
// ttiom's device ops, enqueue work on CQ0 only and allocate nothing; row_sum and rms_scale return new tensors.
namespace ttiom::models::deepseek::hc {

inline constexpr int kMixes = 24;  // (2 + 4) · 4

// out [1,1,R,5120] fp32 = Σ_s mix[:, s] · stream s, for s = 0..3 in that order; mix [1,1,R,128] fp32
// (ttiom::ops::hc_pre).
void pre(const ttnn::Tensor& streams, const ttnn::Tensor& mix, const ttnn::Tensor& out);

// out stream j = post[:, j] · x + Σ_i comb[:, 4i+j] · residual stream i, in fp32; x [1,1,R,5120] bf16 or fp32,
// residual and out [1,1,R,4·5120] fp32, distinct; post [1,1,R,128] and comb [1,1,R,512] fp32 (ttiom::ops::hc_post).
void post(
    const ttnn::Tensor& x,
    const ttnn::Tensor& residual,
    const ttnn::Tensor& post,
    const ttnn::Tensor& comb,
    const ttnn::Tensor& out);

// Σ over the last dimension, [1,1,R,1] fp32: x [1,1,R,W] fp32 TILE. For W a multiple of 1024 above 1024, R a
// multiple of 32 and x in DRAM (interleaved), the sums of the 1024-wide chunks of page_view [R/32, W/1024, 32, 1024],
// then their sum in chunk order; otherwise ttnn::sum(x, -1). A fixed order either way.
ttnn::Tensor row_sum(const ttnn::Tensor& x);

// rsqrt(mean(x²) + eps) per row, [1,1,R,1] fp32: x [1,1,R,W] fp32 TILE, x² and row_sum on the SFPU in fp32
// (ttnn::sum's default for fp32). The statistic of mixes and of the block norms.
ttnn::Tensor rms_scale(const ttnn::Tensor& x, float eps);

// One sublayer's mix weights: hc_*_fn split into bf16 halves, [20480, 24] TILE (kn), and its Sinkhorn split's
// parameters (hc_*_scale, hc_*_base, hc_sinkhorn_iters, hc_eps).
struct MixWeights {
    const ttnn::Tensor& fn_hi;
    const ttnn::Tensor& fn_lo;
    const ops::SinkhornParams& sinkhorn;
};

// Block.hc_mixes: projection [1,1,R,24] fp32 = (x · fn) · rsqrt(mean(x²) + norm_eps) over the row's 20,480 fp32
// values, the projection as x_hi·fn_hi + x_hi·fn_lo + x_lo·fn_hi (ttiom::ops::hc_mixes, docs/architecture.md § 3.9);
// then ttiom::ops::split_sinkhorn of it into pre, post, comb.
void mixes(
    const ttnn::Tensor& streams,
    const MixWeights&,
    float norm_eps,
    const ttnn::Tensor& projection,
    const ttnn::Tensor& pre,
    const ttnn::Tensor& post,
    const ttnn::Tensor& comb);

}  // namespace ttiom::models::deepseek::hc
