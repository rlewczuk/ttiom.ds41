// SPDX-License-Identifier: Apache-2.0

#pragma once

// The MXFP4 Host Form's kernel over Coded Form records (docs/architecture.md § 10.5), from plain layout data: the
// Coded Pack fills it in make_host_form, tests from synthetic records.

#include <cstddef>
#include <memory>

#include "ttiom/host/host_form.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/moe/moe_shape.hpp"

namespace ttiom {
class CodedPack;
}

namespace ttiom::host::detail {

// Every record is an expert's Coded Pack region: gate and up W [inter, dim], then down W [dim, inter], each
// mxfp4_matrix_bytes of pages padded to the pack's 4 KiB tensor alignment (mxfp4_matrix_stride), back to back.
struct Mxfp4Layout {
    int layers = 0;
    int experts = 0;            // per layer
    int expert_used_count = 0;  // picks per row, at most (MoeShape::k)
    float limit = 0;            // swiglu_limit; 0: no clamp
    int dim;                    // K of gate and up, N of down: a multiple of 32
    int inter;                  // N of gate and up, K of down: a multiple of 64
    bool round_fp8;             // act_quant of x and h (DeepSeek's QAT); false: bf16 only
};

// The pages of an MXFP4 W [n, k]: 17 bytes per 32 values (6,266,880 at 2,304 × 5,120).
constexpr std::size_t mxfp4_matrix_bytes(int n, int k) {
    return static_cast<std::size_t>(n) * static_cast<std::size_t>(k) * 17 / 32;
}
// A matrix's span in a record: its pages padded to the Coded Pack's 4 KiB alignment (the same bytes at DeepSeek's and
// Qwen's dims; 4,096 for the mini Qwen's 2,176 B of 64 × 64).
constexpr std::size_t mxfp4_matrix_stride(int n, int k) { return (mxfp4_matrix_bytes(n, k) + 4095) / 4096 * 4096; }
// A record: gate and up at their stride, then down's pages (the region ends there).
constexpr std::size_t mxfp4_record_bytes(int dim, int inter) {
    return (2 * mxfp4_matrix_stride(inter, dim)) + mxfp4_matrix_bytes(inter, dim);
}

// The Expert FFN per pick (mxfp4_ffn as devexp::pick_outputs emulates it): x to bf16, then act_quant (round_fp8); gate
// and up to bf16; h = bf16(weight · silu(min(g, limit)) · clamp(u, ±limit)) (limit 0: silu(g) · u), then act_quant
// (round_fp8); down in fp32. Each row sums its experts in ascending id from +0 on the ordered sweep (host/sweep.hpp):
// quantize per 4 rows, gate + up per (expert, 64 columns), down per (expert, 32 outputs). Each row takes the same
// instruction sequence in every call, so y depends neither on the pool nor on the other rows. Throws
// std::runtime_error for the CPU (require_mxfp4_cpu_features) and std::invalid_argument for max_rows < 1, no experts,
// dim not a multiple of 32, inter not a multiple of 64, or max_rows × expert_used_count overflowing int.
std::unique_ptr<HostKernel> make_mxfp4_kernel(const Mxfp4Layout& layout, ThreadPool& pool, int max_rows);

// What make_mxfp4_kernel(layout, pool, max_rows) allocates at most, whatever the pool: x and h in the kernel's
// activation form, the pick table, and 64 KiB for the kernel object, its sweep and small vectors.
std::size_t mxfp4_scratch_bytes(const Mxfp4Layout& layout, int max_rows);

// The MXFP4 form over the Coded Pack's expert regions (make_host_form's choice) at the Model's MoeShape (k, the clamp,
// dims, round_fp8); layers and experts from the pack. It refers into pack. Throws std::runtime_error naming the first
// missing feature of require_mxfp4_cpu_features. Its make_kernel throws std::invalid_argument unless every expert's
// gate and up are [inter, dim] and its down [dim, inter], each mxfp4_matrix_stride apart from the region's start.
std::unique_ptr<HostForm> make_mxfp4_form(const CodedPack& pack, const moe::MoeShape& shape);

}  // namespace ttiom::host::detail
