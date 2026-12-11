// SPDX-License-Identifier: Apache-2.0

#pragma once

// The BFP8_b Host Form's kernel (docs/architecture.md § 10.5) over records of BFP8_b Coded Form pages (docs/formats.md
// § Coded Pack, BFP8_b page layout), sized by the Model's MoeShape: the Cold half of Qwen's 8-bit run.

#include <cstddef>
#include <memory>

#include "ttiom/host/host_form.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/loader/coded_pack.hpp"
#include "ttiom/moe/moe_shape.hpp"

namespace ttiom::host::detail {

// One matrix's BFP8_b pages: n·k/1024 pages of 1,088 B (n, k multiples of 32). Qwen's gate: 1,114,112.
constexpr std::size_t bfp8_matrix_bytes(int n, int k) {
    return static_cast<std::size_t>(n) * static_cast<std::size_t>(k) / 1024 * 1088;
}

// bfp8_matrix_bytes padded to the pack's 4 KiB tensor alignment: where the next matrix of a record starts. Qwen's
// gate: 1,114,112 (no padding); a 64 x 64 matrix: 8,192.
constexpr std::size_t bfp8_matrix_stride(int n, int k) { return (bfp8_matrix_bytes(n, k) + 4095) / 4096 * 4096; }

// One record: gate and up W [inter, dim] at their stride, then down W [dim, inter]'s pages (the region ends there).
// Qwen: 3,342,336.
constexpr std::size_t bfp8_record_bytes(const moe::MoeShape& shape) {
    return (2 * bfp8_matrix_stride(shape.inter, shape.dim)) + bfp8_matrix_bytes(shape.dim, shape.inter);
}

// The Cold FFN over records in Host Cache slots (ColdPick::record), as HostKernel's contract: x to bf16; gate and up
// in fp32 to bf16; h = bf16(weight · silu(min(g, limit)) · clamp(u, ±limit)) (limit 0: silu(g) · u); down in fp32.
// Each row sums its experts in ascending id from +0 on the ordered sweep (host/sweep.hpp): x per 4 rows, gate + up per
// (expert, tile row), down per (expert, 32 outputs). Each row takes the same instruction sequence in every call, so y
// depends neither on the pool nor on the other rows. Throws std::runtime_error naming the first missing CPU feature
// (require_mxfp4_cpu_features), std::invalid_argument for round_fp8 true, dim or inter not a multiple of 32,
// max_rows < 1, no experts, or max_rows × k overflowing int.
std::unique_ptr<HostKernel> make_bfp8_kernel(const moe::MoeShape& shape, ThreadPool& pool, int max_rows);

// What make_bfp8_kernel allocates at most, whatever the pool (HostForm::scratch_bytes): x and h in bf16, the pick
// table, and 64 KiB for the kernel object, its sweep and small vectors.
std::size_t bfp8_scratch_bytes(const moe::MoeShape& shape, int max_rows);

// The BFP8_b form over a BFP8_b Coded Pack's expert regions (make_host_form's choice for bfp8_b) at the Model's
// MoeShape (k, the clamp, dims); layers and experts from the pack. Its slots hold the Coded Pack's regions as they are.
// It refers into pack. Throws std::runtime_error naming the first missing feature of require_mxfp4_cpu_features. Its
// make_kernel throws std::invalid_argument unless the pack's form is bfp8_b and every expert's gate and up are [inter,
// dim] and its down [dim, inter], each bfp8_matrix_stride apart from the region's start.
std::unique_ptr<HostForm> make_bfp8_form(const CodedPack& pack, const moe::MoeShape& shape);

}  // namespace ttiom::host::detail
