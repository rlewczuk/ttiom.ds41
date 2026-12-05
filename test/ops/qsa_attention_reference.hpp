// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <span>
#include <vector>

// The host side of qsa_attention's tests: its formula in fp64, lists shaped as qsa_index_list writes them, and
// seeded fills. Arrays are logical (untiled) and row-major.
namespace ttiom::test::qsa {

inline constexpr std::uint32_t kSkipRow = 0xFFFF'FFFF;
inline constexpr int kQHeads = 16;
inline constexpr int kKvHeads = 2;
inline constexpr int kHeadDim = 256;
inline constexpr int kOutWidth = kQHeads * kHeadDim;  // 4,096

// qsa_attention's formula: q [16, R, 256], k and v [U, 2, S, 256] (the values as stored), list [R, L], out
// [R, 4,096]; q head h reads KV head h / 8; a row with n = 0 gives +0. The softmax subtracts the row's max.
// Throws std::invalid_argument on a size mismatch or a valid entry >= U·S.
void qsa_reference(
    int rows,
    int units,
    int seq,
    int list_len,
    std::span<const double> q,
    std::span<const double> k,
    std::span<const double> v,
    std::span<const std::uint32_t> list,
    double scale,
    std::span<double> out);

// qsa_reference over float inputs (the values as uploaded or read back), out [R, 4,096] returned: the rows split
// into blocks over the hardware threads, each block's call on a compact copy of only the K/V rows its lists name
// (U = 1, the list remapped). Per row the same terms in the same order as qsa_reference on the whole arrays, so the
// result is bitwise equal, at a fraction of the memory and time for a large S or R.
std::vector<double> reference_rows(
    int rows,
    int units,
    int seq,
    int list_len,
    std::span<const float> q,
    std::span<const float> k,
    std::span<const float> v,
    std::span<const std::uint32_t> list,
    double scale);

// The valid entries of a list row: those before its first skip_row.
std::uint32_t valid_entries(std::span<const std::uint32_t> list_row);

// One row's input to qsa_index_list: picks (block ids, block b = KV rows 4b .. 4b + 3) and the tail block tb with
// its tc rows.
struct RowPicks {
    std::vector<std::uint32_t> picks;
    std::uint32_t tb = 0, tc = 0;
};

// list [R, L] by qsa_index_list's formula: 4·picks[i] + j (j < 4), then 4·tb + j (j < tc), then skip_row. L = 0
// means 4K + 4, K the longest picks row. Throws std::invalid_argument when tc > 3 or a row does not fit L.
std::vector<std::uint32_t> qsa_list(std::span<const RowPicks> rows, std::uint32_t list_len = 0);

// A row of n entries inside the KV rows [base, base + span): ⌊n / 4⌋ distinct picks and a tail of n mod 4 rows in
// another block, in seeded random order. Throws std::invalid_argument unless base and span are multiples of 4 and
// the region has the blocks.
RowPicks region_picks(std::uint32_t seed, std::uint32_t base, std::uint32_t span, std::uint32_t n);

// The causal rows of a prefill chunk at positions first_pos .. first_pos + rows − 1, the Session's KV from row base
// (a multiple of 4, else std::invalid_argument): the row at position p has tb = ⌊(p + 1) / 4⌋, tc = (p + 1) mod 4
// and min(k_max, tb) distinct picks among blocks < tb, all offset by base / 4.
std::vector<RowPicks> causal_lists(
    std::uint32_t seed, std::uint32_t rows, std::uint32_t first_pos, std::uint32_t base, std::uint32_t k_max);

// Uniform values in [lo, hi), rounded to bf16 (to nearest even) when bf16_exact.
void fill(std::uint32_t seed, std::span<float> values, float lo, float hi, bool bf16_exact);

// ‖got − want‖₂ / ‖want‖₂ over row `row`'s 4,096 values of out [R, 4,096]; ‖got‖₂ when want's row is all 0.
double row_rel_l2(std::span<const double> want, std::span<const float> got, int row);

}  // namespace ttiom::test::qsa
