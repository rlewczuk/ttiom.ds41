// SPDX-License-Identifier: Apache-2.0

#include "ops/qsa_attention/partition.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace ttiom::ops::detail {

namespace {

constexpr std::uint32_t kHeads = 2;  // KV heads per row

std::uint32_t ceil_div(std::uint32_t n, std::uint32_t p) { return (n / p) + (n % p != 0 ? 1 : 0); }

std::uint64_t power(std::uint32_t f, std::uint32_t e) {
    std::uint64_t x = 1;
    for (std::uint32_t i = 0; i < e; ++i) {
        x *= f;
    }
    return x;
}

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

std::uint32_t qsa_tree_depth(std::uint32_t pieces, std::uint32_t fan_in) {
    if (fan_in < 2) {
        throw std::invalid_argument("qsa_attention: combine fan-in F = " + std::to_string(fan_in));
    }
    std::uint32_t d = 0;
    for (std::uint64_t span = 1; span < pieces; span *= fan_in) {
        ++d;
    }
    return d;
}

std::uint32_t QsaPartition::chain_end(std::uint32_t unit_index) const {
    std::uint32_t e = unit_level;
    for (std::uint32_t i = unit_index; i != 0 && i % fan_in == 0; i /= fan_in) {
        ++e;
    }
    return e;
}

QsaPartition qsa_partition(
    std::uint32_t rows,
    std::uint32_t list_len,
    std::uint32_t piece_entries,
    std::uint32_t fan_in,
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
    if (fan_in < 2) {
        throw std::invalid_argument("qsa_attention: combine fan-in F = " + std::to_string(fan_in));
    }
    if (grid_x == 0 || grid_y == 0) {
        throw std::invalid_argument(
            "qsa_attention: empty grid " + std::to_string(grid_x) + " x " + std::to_string(grid_y));
    }
    const std::uint64_t grid = std::uint64_t{grid_x} * grid_y;
    const std::uint32_t j = ceil_div(list_len, piece_entries);
    // Whole (row, KV head) pairs per core once there are at least as many pairs as cores (2R >= 2·grid keeps every
    // core busy with whole pairs); a decode row's pieces on distinct cores below that.
    const std::uint32_t u = rows >= grid ? qsa_tree_depth(j, fan_in) : 0;
    const std::uint64_t unit_pieces = power(fan_in, u);
    const std::uint64_t per_row = kHeads * ((j + unit_pieces - 1) / unit_pieces);
    const std::uint64_t slots = per_row * rows;
    if (slots > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument(
            "qsa_attention: R = " + std::to_string(rows) + " rows of " + std::to_string(per_row) +
            " slots are over the u32 slot index");
    }
    const auto cores = static_cast<std::uint32_t>(std::min(grid, slots));
    return {
        .rows = rows,
        .list_len = list_len,
        .piece_entries = piece_entries,
        .fan_in = fan_in,
        .pieces_per_row = j,
        .unit_level = u,
        .unit_pieces = static_cast<std::uint32_t>(unit_pieces),
        .slots_per_row = static_cast<std::uint32_t>(per_row),
        .cores = cores,
        .grid_y = grid_y,
        .pool_depth = ceil_div(static_cast<std::uint32_t>(per_row), cores) + 1,
    };
}

std::uint32_t qsa_publication(const QsaPartition& p, std::uint32_t slot) {
    // The kernels compute the same (dataflow.cpp, publication()).
    const std::uint32_t c = p.cores, two_u = p.slots_per_row, x = slot % c, r = slot / two_u;
    const std::uint32_t base = r * two_u;
    // Slots ≡ x (mod C) in [0, N).
    const auto upto = [&](std::uint32_t n) { return n > x ? ((n - x - 1) / c) + 1 : 0; };
    // Earlier rows: all their slots on x but those with unit index 0 (k = 0, 1).
    std::uint32_t k = upto(base);
    std::uint32_t at = 0;  // r'·2U mod C
    for (std::uint32_t rr = 0; rr < r; ++rr) {
        k -= (at == x ? 1 : 0) + ((at + 1) % c == x ? 1 : 0);
        at = (at + two_u) % c;
    }
    // This row: slots on x with unit index >= 1 before (e(s), s) in (level, slot) order.
    const std::uint32_t e = p.chain_end((slot - base) / kHeads);
    for (std::uint32_t s = base + ((x + c - (base % c)) % c); s < base + two_u; s += c) {
        if (s - base >= kHeads && s != slot) {
            const std::uint32_t es = p.chain_end((s - base) / kHeads);
            k += (es < e || (es == e && s < slot)) ? 1 : 0;
        }
    }
    return k + 1;
}

QsaStage qsa_stage(
    const QsaPartition& p, std::uint64_t entries, bool kv_bfp8, std::uint64_t budget_bytes, std::uint32_t max_slots) {
    QsaStage st{.cores = p.cores, .slots = 0, .tile_bytes = kv_bfp8 ? 1088U : 2048U, .exp_plane = kv_bfp8};
    if (p.unit_level == 0) {
        return st;
    }
    const std::uint64_t tile_rows = (entries + 31) / 32;
    const std::uint64_t need = (tile_rows + p.cores - 1) / p.cores;
    st.slots = static_cast<std::uint32_t>(std::min({need, budget_bytes / st.slot_bytes(), std::uint64_t{max_slots}}));
    return st;
}

QsaStageRange QsaStage::range(std::uint32_t lo, std::uint32_t end) const {
    const std::uint64_t cap = capacity();
    return {.first = end - lo > cap ? static_cast<std::uint32_t>(end - cap) : lo, .end = end};
}

bool QsaStage::place(const QsaStageRange& range, std::uint32_t e, QsaStagePlace& at) const {
    if (slots == 0 || e < range.first || e >= range.end) {
        return false;
    }
    const std::uint32_t w = (e - range.first) / 32;
    at = {.core = w % cores, .slot = w / cores};
    return true;
}

std::vector<QsaTask> qsa_core_tasks(
    const QsaPartition& p, std::uint32_t core, std::span<const std::uint32_t> n_per_row) {
    if (n_per_row.size() != p.rows) {
        throw std::invalid_argument(
            "qsa_attention: " + std::to_string(n_per_row.size()) + " n values for R = " + std::to_string(p.rows));
    }
    if (core >= p.cores) {
        throw std::invalid_argument("qsa_attention: core " + std::to_string(core) + " of " + std::to_string(p.cores));
    }
    for (const std::uint32_t n : n_per_row) {
        if (n > p.list_len) {
            throw std::invalid_argument(
                "qsa_attention: n = " + std::to_string(n) + " over L = " + std::to_string(p.list_len));
        }
    }
    const std::uint32_t f = p.fan_in, u = p.unit_level, two_u = p.slots_per_row;
    const std::uint32_t top = qsa_tree_depth(p.pieces_per_row, f);
    std::vector<QsaTask> tasks;
    for (std::uint32_t r = 0; r < p.rows; ++r) {
        const std::uint32_t base = r * two_u;
        const std::uint32_t m = (n_per_row[r] + p.piece_entries - 1) / p.piece_entries;
        std::vector<std::uint32_t> mine;
        for (std::uint32_t s = base + ((core + p.cores - (base % p.cores)) % p.cores); s < base + two_u; s += p.cores) {
            mine.push_back(s);
        }
        // Units.
        for (const std::uint32_t s : mine) {
            const std::uint32_t i = (s - base) / kHeads, g = (s - base) % kHeads;
            const std::uint32_t j0 = i * p.unit_pieces;
            if (j0 >= m) {
                continue;
            }
            const QsaRecord pool{.stack = false, .index = p.pool_slot(s)};
            const std::uint32_t j1 = std::min(j0 + p.unit_pieces, m) - 1;
            for (std::uint32_t j = j0; j <= j1; ++j) {
                const QsaRecord dst0 = u == 0 ? pool : QsaRecord{.stack = true, .index = 0};
                tasks.push_back(
                    {.kind = QsaTask::Kind::piece,
                     .row = r,
                     .head = g,
                     .piece = j,
                     .dst = dst0,
                     .fresh = u == 0,
                     .slot = s});
                QsaRecord x = dst0;
                std::uint32_t idx = j;  // x's index at level ℓ − 1
                for (std::uint32_t l = 1; l <= u; ++l, idx /= f) {
                    const QsaRecord dl = l == u ? pool : QsaRecord{.stack = true, .index = l};
                    if (idx % f == 0) {
                        tasks.push_back(
                            {.kind = QsaTask::Kind::copy,
                             .row = r,
                             .head = g,
                             .src = x,
                             .dst = dl,
                             .fresh = l == u,
                             .slot = s});
                    } else {
                        tasks.push_back(
                            {.kind = QsaTask::Kind::node,
                             .row = r,
                             .head = g,
                             .dst = dl,
                             .inputs =
                                 {{.core = core, .record = dl, .publication = 0},
                                  {.core = core, .record = x, .publication = 0}},
                             .index = idx / f,
                             .slot = s});
                    }
                    if (idx % f != f - 1 && j != j1) {
                        break;
                    }
                    x = dl;
                }
            }
        }
        // The combine levels.
        for (std::uint32_t l = u; l <= std::max(u, top); ++l) {
            for (const std::uint32_t s : mine) {
                const std::uint32_t i = (s - base) / kHeads, g = (s - base) % kHeads;
                const bool valid = i * p.unit_pieces < m;
                const QsaRecord own{.stack = false, .index = p.pool_slot(s)};
                const std::uint64_t span = power(f, l);  // pieces under a level-l node
                if (i == 0) {
                    if (!valid) {
                        if (l == u) {
                            tasks.push_back({.kind = QsaTask::Kind::zero, .row = r, .head = g, .slot = s});
                        }
                        continue;
                    }
                    if (l > u && power(f, l - 1) >= m) {
                        continue;  // the root was below l
                    }
                }
                const bool chained = i == 0 || l <= p.chain_end(i);
                if (!chained || !valid) {
                    if (i != 0 && l == p.chain_end(i)) {
                        tasks.push_back(
                            {.kind = QsaTask::Kind::publish, .row = r, .head = g, .slot = s, .real = false});
                    }
                    continue;
                }
                QsaTask node{
                    .kind = QsaTask::Kind::node,
                    .row = r,
                    .head = g,
                    .dst = own,
                    .inputs = {{.core = core, .record = own, .publication = 0}},
                    .finish = i == 0 && span >= m,
                    .index = static_cast<std::uint32_t>((std::uint64_t{i} * p.unit_pieces) / span),
                    .slot = s};
                if (l > u) {
                    const std::uint64_t child_span = span / f;
                    for (std::uint32_t t = 1; t < f; ++t) {
                        const std::uint64_t c = (std::uint64_t{node.index} * f) + t;
                        if (c * child_span >= m) {
                            break;
                        }
                        const auto sc = static_cast<std::uint32_t>(base + (2 * c * (child_span / p.unit_pieces)) + g);
                        node.inputs.push_back(
                            {.core = p.slot_core(sc),
                             .record = {.stack = false, .index = p.pool_slot(sc)},
                             .publication = qsa_publication(p, sc)});
                    }
                }
                if (node.inputs.size() > 1 || node.finish) {
                    tasks.push_back(node);
                }
                if (i != 0 && l == p.chain_end(i)) {
                    tasks.push_back({.kind = QsaTask::Kind::publish, .row = r, .head = g, .slot = s, .real = true});
                }
            }
        }
    }
    return tasks;
}

}  // namespace ttiom::ops::detail
