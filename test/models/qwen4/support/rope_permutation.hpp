// SPDX-License-Identifier: Apache-2.0

// A C++ copy of QWEN-PACKS' q/k RoPE permutation (python/src/ttiom/qwen4/convert/stored.py's rope_permutation): the
// stored q_proj, k_proj, q/k norms and indexer projections put HF's first r rotate-half dims of each head last, in
// adjacent pairs. Golden q/k points are in HF's order; tests permute them before comparing. Host only.

#pragma once

#include <span>
#include <vector>

namespace ttiom::test::qwen4 {

// perm [d]: new[j] = old[perm[j]]; new[j] = old[r + j] for j < d − r, new[d − r + 2i] = old[i],
// new[d − r + 2i + 1] = old[i + r/2] for i < r/2. std::invalid_argument for an odd r, r ≤ 0 or r > d.
std::vector<int> rope_permutation(int d, int r);

// In place on every d-wide row (head) of v; std::invalid_argument as rope_permutation, or for a span that is not a
// whole number of rows. Q/K use d 256, the indexer's q, pooled and raw keys d 128; r 64 for both.
void permute_rows(std::span<float> v, int d, int r);
void unpermute_rows(std::span<float> v, int d, int r);

}  // namespace ttiom::test::qwen4
