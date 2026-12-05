// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <span>
#include <vector>

// The split of qsa_attention's rows over the cores. A unit is (row r, KV head g, piece j of the row's list); a
// row with n valid entries has ⌈n / P⌉ pieces of P entries, the last shorter (qsa_row_pieces), a function of n
// alone, and (r, g)'s merge core adds the pieces' partials in ascending j (the Fixed order rule).
//
// The deal is static: a row has J = ⌈L / P⌉ piece slots per KV head, numbered k = 2j + g, so its valid slots are
// the prefix k < 2⌈n / P⌉; slot s = r·2J + k of the call is run by core s mod C, C = min(grid cores, R·2J), each
// core its slots in ascending order, and (r, g)'s merge core is core (2r + g) mod C, so a prefill chunk's merges
// spread over the cores (the core of piece 0 takes only C / gcd(2J, C) values of r·2J mod C). A kernel finds a slot
// valid by reading list[r, jP] (valid entries come first) and the piece's end within the P entries it gathers
// anyway, so no core reads another row's n. Chosen over kernels deriving a balanced deal from every row's n
// (each core would first scan all R list rows, and the host would model a prefix-sum deal): this one is a
// function of (R, L, P, grid) alone, so one program serves any lists, and it puts a lone decode row's units on
// consecutive, hence distinct, cores. Its cost is idle slots at prefill (one list read each).
namespace ttiom::ops::detail {

// P, the entries of a piece: a multiple of 32 (one K chunk is one tile row of 32 entries). Chosen by decode-1 (R = 32,
// one row n = 2,051, BFP8_b K/V, bf16 q; op_qsa_attention_long's case "piece size": 200 eager calls after 10 warm-up
// ones), mean per call on the p150a, 2026-12-05, 1-minute load 29 (other builds ran): P = 32 1,002 µs, 64 638 µs,
// 128 493 µs, 256 496 µs, 512 672 µs. The merge core folds ⌈n / P⌉ partials one after another, so fewer, longer
// pieces win until a piece's own chunks dominate.
inline constexpr std::uint32_t kQsaPieceEntries = 128;

// List entries [first, first + count).
struct QsaPiece {
    std::uint32_t first, count;
    bool operator==(const QsaPiece&) const = default;
};

// The pieces of a row with n valid entries, in merge order: ⌈n / P⌉ pieces of P entries, the last shorter; none
// for n = 0. Throws std::invalid_argument on P = 0.
std::vector<QsaPiece> qsa_row_pieces(std::uint32_t n, std::uint32_t piece_entries);

// The deal of one call (see the top of this file). Core i is logical (i / grid_y, i % grid_y), i < cores.
struct QsaPartition {
    std::uint32_t rows;           // R
    std::uint32_t list_len;       // L
    std::uint32_t piece_entries;  // P
    std::uint32_t slots_per_row;  // 2J, J = ⌈L / P⌉
    std::uint32_t cores;          // C = min(grid cores, R·2J)
    std::uint32_t grid_y;

    std::uint32_t slots() const { return rows * slots_per_row; }
    std::uint32_t slot_core(std::uint32_t slot) const { return slot % cores; }
    std::uint32_t merge_core(std::uint32_t row, std::uint32_t head) const { return ((2 * row) + head) % cores; }
    // A core's slot s is its ordinal s / C; a partial waits in pool slot ordinal mod Q until its merge core took it.
    // Q = ⌈2J / C⌉ + 1 puts a pool slot's previous partial in an earlier row, so every wait of the kernels is on an
    // earlier task in row order and none can deadlock.
    std::uint32_t pool_depth() const { return ((slots_per_row + cores - 1) / cores) + 1; }
    std::uint32_t core_x(std::uint32_t core) const { return core / grid_y; }
    std::uint32_t core_y(std::uint32_t core) const { return core % grid_y; }
};

// Throws std::invalid_argument naming the bad value: R not a positive multiple of 32, L = 0, P = 0, an empty
// grid, or R·2J over the u32 slot index.
QsaPartition qsa_partition(
    std::uint32_t rows,
    std::uint32_t list_len,
    std::uint32_t piece_entries,
    std::uint32_t grid_x,
    std::uint32_t grid_y);

struct QsaUnit {
    std::uint32_t row, head, piece;
    QsaPiece entries;
    bool operator==(const QsaUnit&) const = default;
};

// The host model of core `core`'s loop: its valid units in the order it runs them, with n_per_row[r] the valid
// entries of row r (the kernels read them from the list). Throws std::invalid_argument when n_per_row's size is
// not R, an n is over L, or core >= C.
std::vector<QsaUnit> qsa_core_units(
    const QsaPartition& partition, std::uint32_t core, std::span<const std::uint32_t> n_per_row);

}  // namespace ttiom::ops::detail
