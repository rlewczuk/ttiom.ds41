// SPDX-License-Identifier: Apache-2.0

#include "ops/qsa_attention/partition.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace ttiom::ops::detail {

namespace {

constexpr std::uint32_t kHeads = 2;  // KV heads per row

std::uint32_t pieces_of(std::uint32_t n, std::uint32_t p) { return (n / p) + (n % p != 0 ? 1 : 0); }

}  // namespace

std::vector<QsaPiece> qsa_row_pieces(std::uint32_t n, std::uint32_t piece_entries) {
    if (piece_entries == 0) {
        throw std::invalid_argument("qsa_attention: piece entries P = 0");
    }
    std::vector<QsaPiece> pieces;
    for (std::uint32_t first = 0; first < n; first += std::min(piece_entries, n - first)) {
        pieces.push_back({.first = first, .count = std::min(piece_entries, n - first)});
    }
    return pieces;
}

QsaPartition qsa_partition(
    std::uint32_t rows,
    std::uint32_t list_len,
    std::uint32_t piece_entries,
    std::uint32_t grid_x,
    std::uint32_t grid_y) {
    if (rows == 0 || rows % 32 != 0) {
        throw std::invalid_argument("qsa_attention: R = " + std::to_string(rows) + " is not a positive multiple of 32");
    }
    if (list_len == 0) {
        throw std::invalid_argument("qsa_attention: list length L = 0");
    }
    if (piece_entries == 0) {
        throw std::invalid_argument("qsa_attention: piece entries P = 0");
    }
    if (grid_x == 0 || grid_y == 0) {
        throw std::invalid_argument(
            "qsa_attention: empty grid " + std::to_string(grid_x) + " x " + std::to_string(grid_y));
    }
    const std::uint64_t per_row = std::uint64_t{kHeads} * pieces_of(list_len, piece_entries);
    const std::uint64_t slots = per_row * rows;
    if (slots > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument(
            "qsa_attention: R = " + std::to_string(rows) + " rows of " + std::to_string(per_row) +
            " slots are over the u32 slot index");
    }
    const std::uint64_t grid = std::uint64_t{grid_x} * grid_y;
    return {
        .rows = rows,
        .list_len = list_len,
        .piece_entries = piece_entries,
        .slots_per_row = static_cast<std::uint32_t>(per_row),
        .cores = static_cast<std::uint32_t>(std::min(grid, slots)),
        .grid_y = grid_y,
    };
}

std::vector<QsaUnit> qsa_core_units(
    const QsaPartition& partition, std::uint32_t core, std::span<const std::uint32_t> n_per_row) {
    if (n_per_row.size() != partition.rows) {
        throw std::invalid_argument(
            "qsa_attention: " + std::to_string(n_per_row.size()) +
            " n values for R = " + std::to_string(partition.rows));
    }
    if (core >= partition.cores) {
        throw std::invalid_argument(
            "qsa_attention: core " + std::to_string(core) + " of " + std::to_string(partition.cores));
    }
    for (const std::uint32_t n : n_per_row) {
        if (n > partition.list_len) {
            throw std::invalid_argument(
                "qsa_attention: n = " + std::to_string(n) + " over L = " + std::to_string(partition.list_len));
        }
    }
    const std::uint32_t p = partition.piece_entries;
    std::vector<QsaUnit> units;
    // 64-bit so that the last step past slots() cannot wrap.
    for (std::uint64_t s = core; s < partition.slots(); s += partition.cores) {
        const auto row = static_cast<std::uint32_t>(s / partition.slots_per_row);
        const auto k = static_cast<std::uint32_t>(s % partition.slots_per_row);
        const std::uint32_t piece = k / kHeads;
        const std::uint32_t n = n_per_row[row];
        if (piece < pieces_of(n, p)) {
            const std::uint32_t first = piece * p;
            units.push_back(
                {.row = row,
                 .head = k % kHeads,
                 .piece = piece,
                 .entries = {.first = first, .count = std::min(p, n - first)}});
        }
    }
    return units;
}

}  // namespace ttiom::ops::detail
