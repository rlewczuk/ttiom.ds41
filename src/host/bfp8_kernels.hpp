// SPDX-License-Identifier: Apache-2.0

#pragma once

// The BFP8_b Host Form's CPU kernel over BFP8_b Coded Form pages (docs/formats.md § Coded Pack, BFP8_b page layout).
// Only bfp8_kernels.cpp is compiled with AVX-512 BF16: callers check require_mxfp4_cpu_features first. Activations are
// mxfp4::round_row's bf16 rows (act_bytes(K)).
//
// A tile row tr of W [N, K] (32 outputs) is computed for n activation rows by 8-row W-groups with vdpbf16ps over the
// decoded weights, which are exact in bf16; each row takes the same instruction sequence whatever the other rows of
// the call, so its bits do not depend on them.

#include <cstddef>

namespace ttiom::host::detail::bfp8 {

constexpr int page_bytes = 1088;  // one tile: 64 exponent bytes, 1,024 sign-magnitude bytes

// The 32 outputs of tile row tr of the matrix at mat (ct = K / 32) for n_rows ≥ 1 rows: out[r] gets 32 floats from
// acts[r] (K bf16 values).
void rows_dot(const std::byte* mat, int ct, int tr, int n_rows, const std::byte* const* acts, float* const* out);

// All N outputs (N a multiple of 32) for n_rows rows through rows_dot: the matrix entry of the matrix check.
void matmul_rows(const std::byte* mat, int N, int K, int n_rows, const std::byte* const* acts, float* const* out);

}  // namespace ttiom::host::detail::bfp8
