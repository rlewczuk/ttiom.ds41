// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace ttiom::test {

// ttiom::ops::qsa_index_list's formula on host vectors (spec of 007-QWEN4-35B/OP-QSA-INDEX-LIST): for every row r,
// with n = the picks[r, ·] lanes before the first 0xFFFF'FFFF and (tb, tc) = tails[r, 0..1], the [R, 4K + 4] list
// 4·picks[r, i] + j (i < n, j < 4), then 4·tb + j (j < tc), then 0xFFFF'FFFF.
std::vector<std::uint32_t> qsa_index_list_reference(
    std::span<const std::uint32_t> picks, std::span<const std::uint32_t> tails, std::uint32_t rows, std::uint32_t k);

struct QsaIndexListInputs {
    std::vector<std::uint32_t> picks;  // [R, K]
    std::vector<std::uint32_t> tails;  // [R, 2]
};

// Row r gets valid[r] distinct random block ids below `bound` (< 2^30), then skip_row lanes, or with `junk` a
// skip_row lane and random values after it (any value, skip_row included); tails tb random below `bound`, tc random
// in 0..3.
QsaIndexListInputs qsa_index_list_inputs(
    std::span<const std::uint32_t> valid, std::uint32_t k, std::uint32_t bound, bool junk, std::uint32_t seed);

}  // namespace ttiom::test
