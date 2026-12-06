// SPDX-License-Identifier: Apache-2.0

#pragma once

// The BFP8_b Host Form's kernel (docs/architecture.md § 10.5) over records of BFP8_b Coded Form pages (docs/formats.md
// § Coded Pack, BFP8_b page layout), sized by the Model's MoeShape: the Cold half of Qwen's 8-bit run.

#include <cstddef>
#include <memory>

#include "ttiom/host/host_form.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/moe/moe_shape.hpp"

namespace ttiom::host::detail {

// One matrix's BFP8_b pages: n·k/1024 pages of 1,088 B (n, k multiples of 32). Qwen's gate: 1,114,112.
constexpr std::size_t bfp8_matrix_bytes(int n, int k) {
    return static_cast<std::size_t>(n) * static_cast<std::size_t>(k) / 1024 * 1088;
}

// One record: gate and up W [inter, dim], then down W [dim, inter], back to back. Qwen: 3,342,336.
constexpr std::size_t bfp8_record_bytes(const moe::MoeShape& shape) {
    return 3 * bfp8_matrix_bytes(shape.inter, shape.dim);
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

}  // namespace ttiom::host::detail
