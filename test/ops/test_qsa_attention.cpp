// SPDX-License-Identifier: Apache-2.0

// qsa_attention's tests. host: the partition (src/ops/qsa_attention/partition.hpp): every unit once, a row's plan
// independent of R, its index and the other rows, the decode spread, the merge cores and the pool depth, the
// prefill load printed, the staging plan (QsaStage: slots from the shapes, every window tile row placed once, the
// fallback range); the fp64 reference, its compact threaded form and the list builder
// (qsa_attention_reference.hpp) against hand values. device: ttiom::ops::qsa_attention through its header (and
// detail:: for P) against qsa_reference on q as uploaded and K/V as read back, with R = 128's per-core fold (u > 0)
// bitwise R = 32's cross-core combine. long: the accuracy grid (q × K/V dtype
// pairs, piece boundaries from P), peaked softmax, layouts (Session regions at S = 131,072, U = 4), the prefill shape
// (R = 2,048), the bits rule, the K/V stage (staged, fallback and unstaged bitwise equal at R = 2,048, its rows bitwise
// R = 32's, and under a caller's L1 buffer), fixed order (repeats, cache hit, trace replay on new inputs, L1), no
// allocation, every invalid call (CBs over a caller's L1 buffer included), and P's decode-1 timing.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/program_cache.hpp>
#include <ttnn/device.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "device_fixture.hpp"
#include "ops/qsa_attention/partition.hpp"
#include "ops/qsa_attention/qsa_attention_detail.hpp"
#include "qsa_attention_reference.hpp"
#include "ttiom/ops/qsa_attention.hpp"

using namespace ttiom::ops::detail;
using namespace ttiom::test::qsa;

namespace {

using Ids = std::vector<std::uint32_t>;

constexpr std::uint32_t kGridX = 11;
constexpr std::uint32_t kGridY = 10;      // the p150a's 110 Tensix cores
constexpr std::uint32_t kListLen = 2052;  // the list builder's L at K = 512
constexpr std::uint32_t kFullRow = 2051;

std::uint32_t ceil_div(std::uint32_t a, std::uint32_t b) { return (a + b - 1) / b; }

// The message of the std::invalid_argument fn throws, or "" when it throws none.
std::string thrown(const std::function<void()>& fn) {
    try {
        fn();
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return "";
}

// The combine of a (row, KV head) with m pieces as a term over the piece ids, from m and F alone: "p<j>" a piece,
// "f(a,b)" one fold. Node (level, index) folds its existing children in ascending order; one child is that child.
std::string tree_term(std::uint32_t m, std::uint32_t fan_in, std::uint32_t level, std::uint32_t index) {
    if (level == 0) {
        return "p" + std::to_string(index);
    }
    std::uint64_t span = 1;  // pieces under one child
    for (std::uint32_t l = 1; l < level; ++l) {
        span *= fan_in;
    }
    std::string acc;
    for (std::uint32_t c = index * fan_in; c < (index + 1) * fan_in && c * span < m; ++c) {
        const std::string child = tree_term(m, fan_in, level - 1, c);
        acc = acc.empty() ? child : "f(" + acc + "," + child + ")";
    }
    return acc;
}

std::string root_term(std::uint32_t m, std::uint32_t fan_in) {
    return m == 0 ? "0" : tree_term(m, fan_in, qsa_tree_depth(m, fan_in), 0);
}

// Runs every core's task list (qsa_core_tasks) on symbolic records, a core advancing while its next task's inputs
// are there (a remote input once its core published that many records, a fresh pool write once the slot's last
// record was taken): the out terms per (row, head), each piece's runs, and the deepest stack level used. FAILs when
// no core can advance (a deadlock) or a task reads a record never written.
struct Run {
    std::vector<std::string> out;                      // [2r + g]
    std::map<std::array<std::uint32_t, 3>, int> runs;  // (r, g, piece) → count
    std::uint32_t stack_levels = 0;
    bool done = false;
};

Run run_tasks(const QsaPartition& p, const Ids& n) {
    Run run;
    run.out.assign(std::size_t{p.rows} * 2, "");
    std::vector<std::vector<QsaTask>> tasks;
    for (std::uint32_t c = 0; c < p.cores; ++c) {
        tasks.push_back(qsa_core_tasks(p, c, n));
    }
    using Key = std::pair<bool, std::uint32_t>;
    std::vector<std::map<Key, std::string>> rec(p.cores);
    std::vector<std::uint32_t> at(p.cores, 0), published(p.cores, 0);
    std::vector<std::vector<std::uint32_t>> freed(p.cores, Ids(p.pool_depth, 0)), need(freed);
    const auto key = [](const QsaRecord& r) { return Key{r.stack, r.index}; };
    const auto read = [&](std::uint32_t c, const QsaRecord& r) -> std::string {
        const auto it = rec[c].find(key(r));
        if (it == rec[c].end()) {
            FAIL_CHECK("a task reads a record never written");
            return "?";
        }
        return it->second;
    };
    const auto ready = [&](std::uint32_t c, const QsaTask& t) {
        if (t.fresh && freed[c][t.dst.index] < need[c][t.dst.index]) {
            return false;
        }
        for (const QsaInput& in : t.inputs) {
            if (in.publication != 0 && published[in.core] < in.publication) {
                return false;
            }
        }
        return true;
    };
    for (bool progress = true; progress;) {
        progress = false;
        for (std::uint32_t c = 0; c < p.cores; ++c) {
            while (at[c] < tasks[c].size() && ready(c, tasks[c][at[c]])) {
                const QsaTask& t = tasks[c][at[c]++];
                progress = true;
                const auto note = [&](const QsaRecord& r) {
                    if (r.stack) {
                        run.stack_levels = std::max(run.stack_levels, r.index + 1);
                    }
                };
                switch (t.kind) {
                    case QsaTask::Kind::piece:
                        ++run.runs[{t.row, t.head, t.piece}];
                        rec[c][key(t.dst)] = "p" + std::to_string(t.piece);
                        note(t.dst);
                        break;
                    case QsaTask::Kind::copy:
                        rec[c][key(t.dst)] = read(c, t.src);
                        note(t.dst);
                        break;
                    case QsaTask::Kind::node: {
                        std::string acc;
                        for (const QsaInput& in : t.inputs) {
                            const std::string term = read(in.core, in.record);
                            acc = acc.empty() ? term : "f(" + acc + "," + term + ")";
                            if (in.publication != 0) {
                                ++freed[in.core][in.record.index];
                            }
                        }
                        if (t.finish) {
                            run.out[(std::size_t{t.row} * 2) + t.head] = acc;
                        } else {
                            rec[c][key(t.dst)] = acc;
                            note(t.dst);
                        }
                        break;
                    }
                    case QsaTask::Kind::publish:
                        ++published[c];
                        need[c][p.pool_slot(t.slot)] += t.real ? 1 : 0;
                        break;
                    case QsaTask::Kind::zero: run.out[(std::size_t{t.row} * 2) + t.head] = "0"; break;
                }
            }
        }
    }
    run.done = true;
    for (std::uint32_t c = 0; c < p.cores; ++c) {
        run.done = run.done && at[c] == tasks[c].size();
    }
    return run;
}

// Every (row, head)'s out is root_term(⌈n / P⌉, F), every piece ran once, the stack within u levels.
void check_run(const QsaPartition& p, const Ids& n) {
    const Run run = run_tasks(p, n);
    REQUIRE(run.done);  // else a deadlock
    CHECK(run.stack_levels <= p.unit_level);
    for (std::uint32_t r = 0; r < p.rows; ++r) {
        const std::uint32_t m = ceil_div(n[r], p.piece_entries);
        for (std::uint32_t g = 0; g < 2; ++g) {
            CAPTURE(r);
            CAPTURE(g);
            CAPTURE(n[r]);
            CHECK(run.out[(std::size_t{r} * 2) + g] == root_term(m, p.fan_in));
            for (std::uint32_t j = 0; j < m; ++j) {
                const auto it = run.runs.find({r, g, j});
                CHECK((it != run.runs.end() && it->second == 1));
            }
        }
    }
    std::size_t pieces = 0;
    for (std::uint32_t r = 0; r < p.rows; ++r) {
        pieces += 2 * std::size_t{ceil_div(n[r], p.piece_entries)};
    }
    CHECK(run.runs.size() == pieces);
}

// Valid entries per row of qsa_list's output.
Ids n_of(const Ids& list, std::uint32_t list_len) {
    Ids n;
    for (std::size_t at = 0; at < list.size(); at += list_len) {
        n.push_back(valid_entries(std::span(list).subspan(at, list_len)));
    }
    return n;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("qsa_row_pieces: ⌈n / P⌉ pieces of P, the last shorter, none for n = 0") {
        CHECK(qsa_row_pieces(0, 32).empty());
        CHECK(qsa_row_pieces(70, 32) == std::vector<QsaPiece>{{0, 32}, {32, 32}, {64, 6}});
        CHECK(qsa_row_pieces(64, 64) == std::vector<QsaPiece>{{0, 64}});
        CHECK(qsa_row_pieces(3, 1) == std::vector<QsaPiece>{{0, 1}, {1, 1}, {2, 1}});
        for (const std::uint32_t p : {1U, 32U, 64U}) {
            for (const std::uint32_t n : {0U, 1U, p - 1, p, p + 1, kFullRow}) {
                CAPTURE(p);
                CAPTURE(n);
                const std::vector<QsaPiece> pieces = qsa_row_pieces(n, p);
                REQUIRE(pieces.size() == ceil_div(n, p));
                for (std::size_t j = 0; j < pieces.size(); ++j) {
                    CHECK(pieces[j].first == j * p);
                    CHECK(pieces[j].count == (j + 1 < pieces.size() ? p : n - (j * p)));
                    CHECK(pieces[j].count >= 1);
                }
            }
        }
        CHECK(thrown([] { qsa_row_pieces(5, 0); }).find("P = 0") != std::string::npos);
    }

    TEST_CASE("qsa_tree_depth: the least D with F^D >= m") {
        CHECK(qsa_tree_depth(0, 4) == 0);
        CHECK(qsa_tree_depth(1, 4) == 0);
        CHECK(qsa_tree_depth(2, 4) == 1);
        CHECK(qsa_tree_depth(4, 4) == 1);
        CHECK(qsa_tree_depth(5, 4) == 2);
        CHECK(qsa_tree_depth(17, 4) == 3);
        CHECK(qsa_tree_depth(65, 4) == 4);
        CHECK(qsa_tree_depth(33, 2) == 6);
        CHECK(thrown([] { qsa_tree_depth(3, 1); }).find("F = 1") != std::string::npos);
        // The term's shape: 5 pieces at F = 2 is f(f(f(p0,p1),f(p2,p3)),p4).
        CHECK(root_term(5, 2) == "f(f(f(p0,p1),f(p2,p3)),p4)");
        CHECK(root_term(1, 4) == "p0");
        CHECK(root_term(6, 4) == "f(f(f(f(p0,p1),p2),p3),f(p4,p5))");
    }

    TEST_CASE("partition: every row's combine is the tree of its n alone, for any R, row, neighbours and deal") {
        std::mt19937 rng(7);
        std::uniform_int_distribution<std::uint32_t> any_n(0, kFullRow);
        for (const auto [p, f] :
             {std::pair{32U, 4U}, {64U, 2U}, {128U, 4U}, {64U, 3U}, {kQsaPieceEntries, kQsaCombineFanIn}}) {
            for (const std::uint32_t rows : {32U, 64U, 2048U}) {
                const QsaPartition part = qsa_partition(rows, kListLen, p, f, kGridX, kGridY);
                CHECK(part.cores == 110);
                CHECK(part.pieces_per_row == ceil_div(kListLen, p));
                CHECK(part.unit_level == (rows == 2048 ? qsa_tree_depth(part.pieces_per_row, f) : 0));
                for (const int mix : rows == 2048 ? std::vector<int>{2} : std::vector<int>{0, 1, 2}) {
                    CAPTURE(p);
                    CAPTURE(f);
                    CAPTURE(rows);
                    CAPTURE(mix);
                    Ids n(rows);
                    for (std::uint32_t& x : n) {
                        x = mix == 0 ? 0 : mix == 1 ? kFullRow : any_n(rng);
                    }
                    n[0] = kFullRow;
                    n[17] = 33;
                    n[rows - 1] = p + 1;
                    check_run(part, n);
                }
            }
        }
        // Many slots per row and core (2U = 1,250 on 110 cores, Q = 13): the pool wraps within a row.
        const QsaPartition wide = qsa_partition(32, 20000, 32, 4, kGridX, kGridY);
        CHECK(wide.pool_depth == 13);
        Ids n(32, 20000);
        n[3] = 0;
        n[4] = 19999;
        n[5] = 7777;
        check_run(wide, n);
    }

    TEST_CASE("partition: a lone decode row's units on distinct cores, its combine nodes spread") {
        for (const std::uint32_t p : {64U, 128U}) {
            const QsaPartition part = qsa_partition(32, kListLen, p, 4, kGridX, kGridY);
            Ids n(32, 0);
            n[0] = kFullRow;
            std::set<std::uint32_t> unit_cores;
            std::map<std::uint32_t, int> nodes;
            for (std::uint32_t c = 0; c < part.cores; ++c) {
                for (const QsaTask& t : qsa_core_tasks(part, c, n)) {
                    if (t.kind == QsaTask::Kind::piece) {
                        CHECK(unit_cores.insert(c).second);
                    }
                    if (t.kind == QsaTask::Kind::node) {
                        ++nodes[c];
                    }
                }
            }
            CAPTURE(p);
            CHECK(unit_cores.size() == 2 * std::size_t{ceil_div(kFullRow, p)});
            // P = 128: 17 pieces, nodes 5 + 2 + 1 per head on the cores of units 0, 4, 8, 12, 16 (and 0, 16).
            if (p == 128) {
                CHECK(nodes.size() == 8);
                CHECK(nodes[0] == 3);
            }
        }
    }

    TEST_CASE("partition: publications follow each core's static order") {
        // Every slot with unit index >= 1 publishes once; qsa_publication is its rank on its core.
        for (const std::uint32_t rows : {32U, 64U}) {
            const QsaPartition part = qsa_partition(rows, kListLen, 32, 4, kGridX, kGridY);
            Ids n(rows, 0);
            n[1] = kFullRow;
            for (std::uint32_t c = 0; c < part.cores; ++c) {
                std::uint32_t k = 0;
                for (const QsaTask& t : qsa_core_tasks(part, c, n)) {
                    if (t.kind == QsaTask::Kind::publish) {
                        ++k;
                        CHECK(part.slot_core(t.slot) == c);
                        CHECK(qsa_publication(part, t.slot) == k);
                        CHECK(t.real == (t.row == 1));
                    }
                }
            }
        }
        const QsaPartition part = qsa_partition(32, kListLen, 32, 4, kGridX, kGridY);
        CHECK(part.chain_end(1) == 0);
        CHECK(part.chain_end(4) == 1);
        CHECK(part.chain_end(48) == 2);
        CHECK(part.chain_end(64) == 3);
        CHECK(part.pool_depth == 3);  // 2U = 130 on 110 cores
    }

    TEST_CASE("partition: prefill tasks per core (printed for the PERF record)") {
        // A 2,048-row chunk at positions 6,144 .. 8,191 (the last chunk of an 8k prompt), K = 512.
        const Ids list = qsa_list(causal_lists(6145, 2048, 6144, 0, 512), kListLen);
        const Ids n = n_of(list, kListLen);
        const QsaPartition part = qsa_partition(2048, kListLen, kQsaPieceEntries, kQsaCombineFanIn, kGridX, kGridY);
        std::size_t max = 0;
        std::size_t total = 0;
        for (std::uint32_t c = 0; c < part.cores; ++c) {
            std::size_t here = 0;
            for (const QsaTask& t : qsa_core_tasks(part, c, n)) {
                here += t.kind == QsaTask::Kind::piece ? 1 : 0;
                CHECK((t.kind != QsaTask::Kind::node || t.inputs.size() == 1 || t.inputs[1].publication == 0));
            }
            max = std::max(max, here);
            total += here;
        }
        MESSAGE(
            "prefill R = 2048, P = ",
            kQsaPieceEntries,
            ", F = ",
            kQsaCombineFanIn,
            ", u = ",
            part.unit_level,
            ": pieces per core max ",
            max,
            ", mean ",
            static_cast<double>(total) / part.cores);
    }

    TEST_CASE("partition: invalid inputs throw, naming the value") {
        auto part =
            [](std::uint32_t r, std::uint32_t l, std::uint32_t p, std::uint32_t f, std::uint32_t gx, std::uint32_t gy) {
                return thrown([&] { qsa_partition(r, l, p, f, gx, gy); });
            };
        CHECK(part(0, kListLen, 32, 4, kGridX, kGridY).find("R = 0") != std::string::npos);
        CHECK(part(16, kListLen, 32, 4, kGridX, kGridY).find("R = 16") != std::string::npos);
        CHECK(part(33, kListLen, 32, 4, kGridX, kGridY).find("R = 33") != std::string::npos);
        CHECK(part(32, 0, 32, 4, kGridX, kGridY).find("L = 0") != std::string::npos);
        CHECK(part(32, kListLen, 0, 4, kGridX, kGridY).find("P = 0") != std::string::npos);
        CHECK(part(32, kListLen, 32, 1, kGridX, kGridY).find("F = 1") != std::string::npos);
        CHECK(part(32, kListLen, 32, 4, 0, kGridY).find("grid 0 x 10") != std::string::npos);
        CHECK(part(32, kListLen, 32, 4, kGridX, 0).find("grid 11 x 0") != std::string::npos);
        // R·2U = 32 · 2²⁸ = 2³³ slots (u = 0 below 110 rows).
        CHECK(part(32, 1U << 27, 1, 4, kGridX, kGridY).find("u32 slot index") != std::string::npos);
        CHECK_NOTHROW(qsa_partition(32, 1, 1, 2, 1, 1));
        CHECK(qsa_partition(32, 1, 1, 2, 1, 1).cores == 1);

        const QsaPartition p = qsa_partition(32, kListLen, 32, 4, kGridX, kGridY);
        const Ids n(32, 0);
        CHECK(thrown([&] { qsa_core_tasks(p, 0, Ids(31, 0)); }).find("31 n values") != std::string::npos);
        CHECK(thrown([&] { qsa_core_tasks(p, 110, n); }).find("core 110") != std::string::npos);
        Ids over(32, 0);
        over[3] = kListLen + 1;
        CHECK(thrown([&] { qsa_core_tasks(p, 0, over); }).find("n = 2053") != std::string::npos);
    }

    TEST_CASE("stage: enabled at u > 0, slots from the shapes and the budget, never the lists") {
        constexpr std::uint64_t kBudget = 768 * 1024;
        const auto part = [](std::uint32_t rows) {
            return qsa_partition(rows, kListLen, kQsaPieceEntries, kQsaCombineFanIn, kGridX, kGridY);
        };
        CHECK_FALSE(qsa_stage(part(32), 131072, true, kBudget).enabled());
        CHECK_FALSE(qsa_stage(part(64), 131072, true, kBudget).enabled());
        const QsaStage bfp8 = qsa_stage(part(2048), 131072, true, kBudget);
        CHECK(bfp8.enabled());
        CHECK(bfp8.cores == 110);
        CHECK(bfp8.slot_bytes() == 36864);  // 4 planes x 8 pages x (1,088 + 64 B of exponents)
        CHECK(bfp8.slots == 21);            // 786,432 / 36,864; the whole K would need 38
        CHECK(bfp8.capacity() == 21 * 110 * 32);
        CHECK(qsa_stage(part(128), 131072, true, kBudget).slots == 21);
        CHECK(qsa_stage(part(2048), 8192, true, kBudget).slots == 3);  // ⌈256 tile rows / 110⌉
        CHECK(qsa_stage(part(2048), 32, true, kBudget).slots == 1);
        const QsaStage bf16 = qsa_stage(part(2048), 131072, false, kBudget);
        CHECK(bf16.slot_bytes() == 65536);
        CHECK(bf16.slots == 12);
        CHECK(bf16.page_offset(1, 2, 3) == ((1 * 12 + 2) * 8 + 3) * 2048);
        CHECK(bfp8.exp_offset(2, 1, 5) == (4 * 21 * 8 * 1088) + (((2 * 21 + 1) * 8 + 5) * 64));
        CHECK(qsa_stage(part(2048), 131072, true, 36863).slots == 0);
        CHECK(qsa_stage(part(2048), 131072, true, kBudget, 1).slots == 1);
        CHECK(qsa_stage(part(2048), 131072, true, kBudget, 0).slots == 0);
    }

    TEST_CASE("stage: every window tile row placed once, the fallback range, entries staged or DRAM") {
        const QsaPartition part = qsa_partition(2048, kListLen, kQsaPieceEntries, kQsaCombineFanIn, kGridX, kGridY);
        for (const auto [bfp8, max_slots] : {std::pair{true, 3U}, {false, 3U}, {true, 1U}, {false, 21U}}) {
            CAPTURE(bfp8);
            CAPTURE(max_slots);
            // U = 4 Sessions of S = 4,096: windows inside one Session and across Session boundaries.
            const QsaStage st = qsa_stage(part, 4 * 4096, bfp8, 768 * 1024, max_slots);
            REQUIRE(st.enabled());
            for (const auto [lo, end] : {std::pair{0U, 8192U}, {4096U - 64, 4096U + 64}, {32U, 16384U}, {96U, 128U}}) {
                CAPTURE(lo);
                CAPTURE(end);
                const QsaStageRange r = st.range(lo, end);
                CHECK(r.end == end);
                CHECK(r.first == (end - lo > st.capacity() ? end - st.capacity() : lo));
                std::set<std::pair<std::uint32_t, std::uint32_t>> seen;
                for (std::uint32_t e = 0; e < 4 * 4096; e += 32) {
                    QsaStagePlace at{};
                    const bool staged = st.place(r, e, at);
                    CHECK(staged == (e >= r.first && e < r.end));
                    if (staged) {
                        CHECK(at.core == ((e - r.first) / 32) % 110);
                        CHECK(at.slot == ((e - r.first) / 32) / 110);
                        CHECK(at.slot < st.slots);
                        CHECK(seen.insert({at.core, at.slot}).second);
                        for (std::uint32_t d = 1; d < 32; ++d) {  // the tile row's other entries: the same place
                            QsaStagePlace same{};
                            CHECK(st.place(r, e + d, same));
                            CHECK(same == at);
                        }
                    }
                }
                CHECK(seen.size() == (r.end - r.first) / 32);
            }
        }
    }

    TEST_CASE("qsa_reference: a hand-computed 2-entry row and an n = 0 row") {
        // U = 2, S = 32; row 0 lists rows 37 (unit 1, row 5) and 3 (unit 0, row 3); row 1 is padded.
        // q·k: every q head has d0 = 1, scale 1. KV head 0: k d0 = (0, ln 3) → weights (1/4, 3/4); v d5 = (4, 8)
        // → 7. KV head 1: k d0 = (0, 0) → (1/2, 1/2); v d5 = (4, 8) → 6. Every other column 0.
        constexpr int kRows = 2;
        constexpr int kUnits = 2;
        constexpr int kSeq = 32;
        constexpr int kL = 3;
        std::vector<double> q(std::size_t{kQHeads} * kRows * kHeadDim, 0.0);
        std::vector<double> k(std::size_t{kUnits} * kKvHeads * kSeq * kHeadDim, 0.0);
        std::vector<double> v(k.size(), 0.0);
        for (int h = 0; h < kQHeads; ++h) {
            for (int r = 0; r < kRows; ++r) {
                q[static_cast<std::size_t>((h * kRows) + r) * kHeadDim] = 1.0;
            }
        }
        auto at = [](int u, int g, int s, int d) {
            return static_cast<std::size_t>((((u * kKvHeads) + g) * kSeq + s) * kHeadDim + d);
        };
        for (int g = 0; g < kKvHeads; ++g) {
            v[at(1, g, 5, 5)] = 4.0;
            v[at(0, g, 3, 5)] = 8.0;
            // Values on rows that are not listed must not count.
            k[at(0, g, 4, 0)] = 100.0;
            v[at(0, g, 4, 5)] = 1000.0;
        }
        k[at(0, 0, 3, 0)] = std::log(3.0);
        const Ids list = {37, 3, kSkipRow, kSkipRow, kSkipRow, kSkipRow};
        std::vector<double> out(std::size_t{kRows} * kOutWidth, -1.0);
        qsa_reference(kRows, kUnits, kSeq, kL, q, k, v, list, 1.0, out);
        for (int h = 0; h < kQHeads; ++h) {
            for (int d = 0; d < kHeadDim; ++d) {
                CAPTURE(h);
                CAPTURE(d);
                const double want = d != 5 ? 0.0 : h < 8 ? 7.0 : 6.0;
                const double got = out[static_cast<std::size_t>(h * kHeadDim) + d];
                CHECK(std::abs(got - want) <= 1e-15 * want);
                const double pad = out[kOutWidth + static_cast<std::size_t>(h * kHeadDim) + d];
                CHECK(pad == 0.0);
                CHECK_FALSE(std::signbit(pad));
            }
        }

        std::vector<float> got(out.begin(), out.end());
        CHECK(row_rel_l2(out, got, 0) == 0.0);
        got[5] = 8.0F;  // one value off by 1 in a row of norm √(8·49 + 8·36)
        CHECK(row_rel_l2(out, got, 0) == doctest::Approx(1.0 / std::sqrt(680.0)));
        CHECK(row_rel_l2(out, got, 1) == 0.0);

        const Ids bad = {64, kSkipRow, kSkipRow, kSkipRow, kSkipRow, kSkipRow};
        CHECK(thrown([&] {
                  qsa_reference(kRows, kUnits, kSeq, kL, q, k, v, bad, 1.0, out);
              }).find(">= U·S = 64") != std::string::npos);
        CHECK(thrown([&] {
                  qsa_reference(kRows, kUnits, kSeq, kL + 1, q, k, v, list, 1.0, out);
              }).find("list") != std::string::npos);
    }

    TEST_CASE("qsa_list: the formula's rows for tc = 0 .. 3 and n = 0") {
        constexpr std::uint32_t S = kSkipRow;
        const std::vector<RowPicks> rows = {
            {.picks = {5, 2}, .tb = 9, .tc = 0},
            {.picks = {5, 2}, .tb = 9, .tc = 1},
            {.picks = {5, 2}, .tb = 9, .tc = 2},
            {.picks = {5}, .tb = 0, .tc = 3},
            {.picks = {}, .tb = 0, .tc = 0},
        };
        const Ids want = {
            20, 21, 22, 23, 8, 9, 10, 11, S,  S,  S, S,  //
            20, 21, 22, 23, 8, 9, 10, 11, 36, S,  S, S,  //
            20, 21, 22, 23, 8, 9, 10, 11, 36, 37, S, S,  //
            20, 21, 22, 23, 0, 1, 2,  S,  S,  S,  S, S,  //
            S,  S,  S,  S,  S, S, S,  S,  S,  S,  S, S,  //
        };
        CHECK(qsa_list(rows) == want);  // L = 4·2 + 4
        CHECK(n_of(want, 12) == Ids{8, 9, 10, 7, 0});
        CHECK(qsa_list(rows, 14).size() == 5 * 14);
        CHECK(thrown([&] { qsa_list(rows, 9); }).find("do not fit L = 9") != std::string::npos);
        const std::vector<RowPicks> bad_tc = {{.picks = {}, .tb = 0, .tc = 4}};
        CHECK(thrown([&] { qsa_list(bad_tc); }).find("tc = 4") != std::string::npos);
    }

    TEST_CASE("region_picks and causal_lists: entries inside their region, distinct, causal") {
        for (const std::uint32_t n : {0U, 1U, 4U, 7U, 2051U}) {
            CAPTURE(n);
            const RowPicks row = region_picks(n + 3, 4096, 8192, n);
            CHECK(row.tc == n % 4);
            const Ids list = qsa_list(std::span(&row, 1));
            const std::uint32_t got_n = valid_entries(list);
            CHECK(got_n == n);
            const std::set<std::uint32_t> unique(list.begin(), list.begin() + got_n);
            CHECK(unique.size() == n);
            CHECK(std::all_of(unique.begin(), unique.end(), [](std::uint32_t e) { return e >= 4096 && e < 12288; }));
        }
        CHECK(region_picks(1, 0, 8, 8).picks.size() == 2);
        CHECK(thrown([] { region_picks(1, 0, 8, 9); }).find("do not fit") != std::string::npos);
        CHECK(thrown([] { region_picks(1, 2, 8, 1); }).find("multiples of 4") != std::string::npos);

        const std::vector<RowPicks> rows = causal_lists(3, 64, 2040, 400, 512);
        const Ids list = qsa_list(rows);
        const std::uint32_t l = 4 * 512 + 4;
        for (std::uint32_t i = 0; i < 64; ++i) {
            const std::uint32_t pos = 2040 + i;
            CAPTURE(pos);
            const auto row = std::span(list).subspan(std::size_t{i} * l, l);
            const std::uint32_t n = valid_entries(row);
            CHECK(n == (4 * std::min(512U, (pos + 1) / 4)) + ((pos + 1) % 4));
            const std::set<std::uint32_t> unique(row.begin(), row.begin() + n);
            CHECK(unique.size() == n);
            CHECK(*unique.begin() >= 400);
            CHECK(*unique.rbegin() <= 400 + pos);  // causal: nothing after the row's own position
            if ((pos + 1) % 4 != 0) {
                CHECK(unique.count(400 + pos) == 1);  // the tail ends at the row itself
            }
        }
        CHECK(thrown([] { causal_lists(1, 1, 0, 2, 512); }).find("base 2") != std::string::npos);
    }

    TEST_CASE("fill: seeded, inside [lo, hi), bf16-exact when asked") {
        std::vector<float> a(1000);
        std::vector<float> b(1000);
        fill(5, a, -2.0F, 3.0F, false);
        fill(5, b, -2.0F, 3.0F, false);
        CHECK(a == b);
        CHECK(std::all_of(a.begin(), a.end(), [](float x) { return x >= -2.0F && x < 3.0F; }));
        fill(5, b, -2.0F, 3.0F, true);
        CHECK(std::all_of(b.begin(), b.end(), [](float x) {
            std::uint32_t bits = 0;
            std::memcpy(&bits, &x, 4);
            return (bits & 0xFFFFU) == 0;
        }));
        CHECK(a != b);
    }

    TEST_CASE("reference_rows: bitwise qsa_reference on the whole arrays") {
        // U = 2, S = 64, R = 32: region lists in both units, a row with repeated entries, n = 0 rows.
        constexpr int kRows = 32, kUnits = 2, kSeq = 64, kLen = 40;
        std::vector<RowPicks> picks;
        for (std::uint32_t r = 0; r < kRows; ++r) {
            const std::uint32_t n = (r % 5 == 0) ? 0 : (r * 7) % (kLen - 1);
            picks.push_back(region_picks(r, (r % 2) * kSeq, kSeq, std::min(n, 32U)));
        }
        Ids list = qsa_list(picks, kLen);
        for (std::uint32_t j = 0; j < 9; ++j) {
            list[(3 * kLen) + j] = (j * 37) % (kUnits * kSeq);  // repeated entries, units mixed
        }
        list[(3 * kLen) + 9] = list[3 * kLen];
        std::vector<float> q(std::size_t{kQHeads} * kRows * kHeadDim);
        std::vector<float> k(std::size_t{kUnits} * kKvHeads * kSeq * kHeadDim), v(k.size());
        fill(1, q, -1.0F, 1.0F, false);
        fill(2, k, -1.0F, 1.0F, false);
        fill(3, v, -1.0F, 1.0F, false);
        const std::vector<double> qd(q.begin(), q.end()), kd(k.begin(), k.end()), vd(v.begin(), v.end());
        std::vector<double> want(std::size_t{kRows} * kOutWidth);
        qsa_reference(kRows, kUnits, kSeq, kLen, qd, kd, vd, list, 0.0625, want);
        const std::vector<double> got = reference_rows(kRows, kUnits, kSeq, kLen, q, k, v, list, 0.0625);
        REQUIRE(got.size() == want.size());
        CHECK(std::memcmp(got.data(), want.data(), want.size() * sizeof(double)) == 0);
        CHECK(std::any_of(want.begin(), want.end(), [](double x) { return x != 0.0; }));
        list[kLen] = kUnits * kSeq;  // row 1's first entry
        CHECK(thrown([&] {
                  reference_rows(kRows, kUnits, kSeq, kLen, q, k, v, list, 0.0625);
              }).find(">= U·S") != std::string::npos);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// device: ttiom::ops::qsa_attention on the device.

namespace {

using tt::tt_metal::DataType;
using ttiom::test::dense::device;
using Layout = ttnn::Layout;

constexpr float kScale = 1.0F / 16.0F;  // Qwen's 1 / sqrt(256)

tt::tt_metal::TensorSpec spec(DataType dtype, Layout layout, std::vector<std::uint32_t> shape, bool l1 = false) {
    const tt::tt_metal::MemoryConfig mem =
        l1 ? tt::tt_metal::MemoryConfig(tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::L1)
           : tt::tt_metal::MemoryConfig{};
    return tt::tt_metal::TensorSpec(
        ttnn::Shape(shape), tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout), mem));
}

std::uint32_t bits_of(float f) {
    std::uint32_t b = 0;
    std::memcpy(&b, &f, 4);
    return b;
}

// One call's inputs on the device, with the values as the device holds them.
struct Case {
    std::uint32_t rows, units, seq, list_len;
    DataType q_dtype, kv_dtype;
    Ids list;
    ttnn::Tensor q, k, v, list_t;
    std::vector<float> qv, kv, vv;  // read back
    bool l1 = false;
};

// Uploads q [16, R, 256] and k, v [U, 2, S, 256] (host values, logical) and the list; q, list (and filled_out's out)
// in L1 when l1. The case keeps the values as the device holds them.
Case upload_case(
    std::uint32_t rows,
    std::uint32_t units,
    std::uint32_t seq,
    const Ids& list,
    std::uint32_t list_len,
    DataType q_dtype,
    DataType kv_dtype,
    const std::vector<float>& q,
    const std::vector<float>& k,
    const std::vector<float>& v,
    bool l1 = false) {
    Case c;
    c.rows = rows;
    c.units = units;
    c.seq = seq;
    c.list_len = list_len;
    c.q_dtype = q_dtype;
    c.kv_dtype = kv_dtype;
    c.list = list;
    c.l1 = l1;
    c.q = ttnn::Tensor::from_vector(
        q, spec(q_dtype, Layout::TILE, {1, static_cast<std::uint32_t>(kQHeads), rows, kHeadDim}, l1), &device());
    const auto kv_spec = spec(kv_dtype, Layout::TILE, {units, static_cast<std::uint32_t>(kKvHeads), seq, kHeadDim});
    c.k = ttnn::Tensor::from_vector(k, kv_spec, &device());
    c.v = ttnn::Tensor::from_vector(v, kv_spec, &device());
    c.list_t = ttnn::Tensor::from_vector(
        list, spec(DataType::UINT32, Layout::ROW_MAJOR, {1, 1, rows, list_len}, l1), &device());
    c.qv = c.q.to_vector<float>();
    c.kv = c.k.to_vector<float>();
    c.vv = c.v.to_vector<float>();
    return c;
}

// q, k and v seeded uniform in [-1, 1) (k and v bf16-exact, q when bf16).
struct HostQkv {
    std::vector<float> q, k, v;
};

HostQkv host_qkv(std::uint32_t rows, std::uint32_t units, std::uint32_t seq, DataType q_dtype, std::uint32_t seed) {
    HostQkv h;
    h.q.resize(std::size_t{kQHeads} * rows * kHeadDim);
    h.k.resize(std::size_t{units} * kKvHeads * seq * kHeadDim);
    h.v.resize(h.k.size());
    fill(seed, h.q, -1.0F, 1.0F, q_dtype == DataType::BFLOAT16);
    fill(seed + 1, h.k, -1.0F, 1.0F, true);
    fill(seed + 2, h.v, -1.0F, 1.0F, true);
    return h;
}

Case make_case(
    std::uint32_t rows,
    std::uint32_t seq,
    const Ids& list,
    std::uint32_t list_len,
    DataType q_dtype,
    DataType kv_dtype,
    std::uint32_t seed,
    std::uint32_t units = 1,
    bool l1 = false) {
    const HostQkv h = host_qkv(rows, units, seq, q_dtype, seed);
    return upload_case(rows, units, seq, list, list_len, q_dtype, kv_dtype, h.q, h.k, h.v, l1);
}

// Index of KV row e's value d, head g, in k or v [U, 2, S, 256].
std::size_t kv_index(std::uint32_t e, std::uint32_t g, std::uint32_t seq) {
    return ((((std::size_t{e} / seq) * kKvHeads) + g) * seq + (e % seq)) * kHeadDim;
}

ttnn::Tensor filled_out(const Case& c, float value = 7.0F) {
    return ttnn::Tensor::from_vector(
        std::vector<float>(std::size_t{c.rows} * kOutWidth, value),
        spec(c.q_dtype, Layout::TILE, {1, 1, c.rows, static_cast<std::uint32_t>(kOutWidth)}, c.l1),
        &device());
}

// A caller's L1 buffer of about per_core bytes on every L1 bank (interleaved 1-KiB pages, the same count a bank),
// allocated below whatever L1 already holds; the op's CBs must stay under it.
ttnn::Tensor hold_l1(std::uint64_t per_core) {
    const std::uint32_t banks = device().allocator()->get_num_banks(tt::tt_metal::BufferType::L1);
    const auto pages = static_cast<std::uint32_t>(per_core / 1024);
    return ttnn::create_device_tensor(
        spec(DataType::UINT32, Layout::ROW_MAJOR, {1, 1, banks * pages, 256}, true), &device());
}

std::vector<double> reference(const Case& c) {
    return reference_rows(
        static_cast<int>(c.rows),
        static_cast<int>(c.units),
        static_cast<int>(c.seq),
        static_cast<int>(c.list_len),
        c.qv,
        c.kv,
        c.vv,
        c.list,
        kScale);
}

// Checks out against the reference: every valid row within bound, n = 1 rows bitwise their V row (bits_n1), n = 0
// rows +0, no Inf or NaN; returns the worst valid row's rel L2.
double check_out(const Case& c, std::span<const float> got, double bound, bool bits_n1) {
    const std::vector<double> want = reference(c);
    CHECK(std::count_if(got.begin(), got.end(), [](float x) { return !std::isfinite(x); }) == 0);
    double worst = 0.0;
    for (std::uint32_t r = 0; r < c.rows; ++r) {
        const std::uint32_t n = valid_entries(std::span(c.list).subspan(std::size_t{r} * c.list_len, c.list_len));
        CAPTURE(r);
        CAPTURE(n);
        if (n == 0) {
            std::size_t nonzero = 0;
            for (int i = 0; i < kOutWidth; ++i) {
                nonzero += static_cast<std::size_t>(bits_of(got[(std::size_t{r} * kOutWidth) + i]) != 0);
            }
            CHECK(nonzero == 0);
            continue;
        }
        const double rel = row_rel_l2(want, got, static_cast<int>(r));
        worst = std::max(worst, rel);
        CHECK(rel <= bound);
        if (bits_n1 && n == 1) {
            const std::uint32_t e = c.list[std::size_t{r} * c.list_len];
            std::size_t diff = 0;
            for (int h = 0; h < kQHeads; ++h) {
                for (int d = 0; d < kHeadDim; ++d) {
                    const float vv = c.vv[kv_index(e, static_cast<std::uint32_t>(h / 8), c.seq) + d];
                    diff += static_cast<std::size_t>(
                        bits_of(got[(std::size_t{r} * kOutWidth) + (h * kHeadDim) + d]) != bits_of(vv));
                }
            }
            CHECK(diff == 0);
        }
    }
    return worst;
}

// list rows by qsa_list(region_picks(...)) over [0, seq), n_of_row[r] entries each.
Ids region_list(const Ids& n_of_row, std::uint32_t seq, std::uint32_t list_len, std::uint32_t seed) {
    std::vector<RowPicks> picks;
    for (std::size_t r = 0; r < n_of_row.size(); ++r) {
        picks.push_back(region_picks(seed + static_cast<std::uint32_t>(r), 0, seq, n_of_row[r]));
    }
    return qsa_list(picks, list_len);
}

// The default case's rows: each n of {0, 1, 3, 4, 129, 2,051} on >= 2 rows, odd rows and rows >= 16 among them.
Ids default_n() {
    const Ids ns = {0, 1, 3, 4, 129, 2051};
    Ids n(32, 0);
    for (std::uint32_t r = 0; r < 32; ++r) {
        n[r] = ns[(r * 7) % ns.size()];
    }
    return n;
}

std::size_t differing_bits(std::span<const float> a, std::span<const float> b) {
    REQUIRE(a.size() == b.size());
    std::size_t diff = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        diff += static_cast<std::size_t>(bits_of(a[i]) != bits_of(b[i]));
    }
    return diff;
}

std::span<const float> out_row(std::span<const float> out, std::uint32_t r) {
    return out.subspan(std::size_t{r} * kOutWidth, kOutWidth);
}

std::string pair_name(DataType q_dtype, DataType kv_dtype) {
    return std::string("q ") + (q_dtype == DataType::FLOAT32 ? "fp32" : "bf16") + ", K/V " +
           (kv_dtype == DataType::BFLOAT16 ? "bf16" : "bfp8_b");
}

double bound_of(DataType q_dtype) { return q_dtype == DataType::FLOAT32 ? 1e-3 : 4e-3; }

// Row r of list [R, list_len] := n distinct entries of [0, seq) in shuffled order, not in runs of 4 (the bounce
// path), then skip_row.
void shuffled_row(
    Ids& list, std::uint32_t list_len, std::uint32_t r, std::uint32_t n, std::uint32_t seq, std::uint32_t seed) {
    std::mt19937 rng(seed);
    Ids all(seq);
    std::iota(all.begin(), all.end(), 0U);
    std::shuffle(all.begin(), all.end(), rng);
    const auto row = list.begin() + static_cast<std::ptrdiff_t>(std::size_t{r} * list_len);
    std::fill(row, row + list_len, kSkipRow);
    std::copy_n(all.begin(), n, row);
}

// Row r of list [R, list_len] := `row` (its first list_len entries, skip_row past its end).
void set_row(Ids& list, std::uint32_t list_len, std::uint32_t r, std::span<const std::uint32_t> row) {
    const auto at = list.begin() + static_cast<std::ptrdiff_t>(std::size_t{r} * list_len);
    std::fill(at, at + list_len, kSkipRow);
    std::copy_n(row.begin(), std::min<std::size_t>(row.size(), list_len), at);
}

// Puts block b among a row's picks (replacing its first pick) unless the row already names it.
void include_block(RowPicks& row, std::uint32_t b) {
    if (row.tb != b && std::find(row.picks.begin(), row.picks.end(), b) == row.picks.end()) {
        REQUIRE(!row.picks.empty());
        row.picks.front() = b;
    }
}

// The bits rule's K/V rows: region i (i < 32) starts at b_i = 4,096 i + 4 (i mod 8), a multiple of 4 but not of 32,
// so its copy of the source rows sits at another tile-row offset; at U = 4, S = 32,768 the regions 8u .. 8u + 7 are
// in unit u. kBitsSrcRows rows per region.
constexpr std::uint32_t kBitsRegions = 32;
constexpr std::uint32_t kBitsSrcRows = 4064;

std::uint32_t bits_base(std::uint32_t i) { return (4096 * i) + (4 * (i % 8)); }

// k or v [U, 2, S, 256], seeded, with every region's rows the source rows src [2, kBitsSrcRows, 256].
std::vector<float> bits_kv(std::uint32_t units, std::uint32_t seq, std::uint32_t seed, const std::vector<float>& src) {
    std::vector<float> kv(std::size_t{units} * kKvHeads * seq * kHeadDim);
    fill(seed, kv, -1.0F, 1.0F, true);
    for (std::uint32_t i = 0; i < kBitsRegions; ++i) {
        for (std::uint32_t g = 0; g < kKvHeads; ++g) {
            for (std::uint32_t s = 0; s < kBitsSrcRows; ++s) {
                std::copy_n(
                    src.begin() + static_cast<std::ptrdiff_t>(((std::size_t{g} * kBitsSrcRows) + s) * kHeadDim),
                    kHeadDim,
                    kv.begin() + static_cast<std::ptrdiff_t>(kv_index(bits_base(i) + s, g, seq)));
            }
        }
    }
    return kv;
}

// Values of the read-back k or v whose region copies differ in bits from region 0's.
std::size_t bits_copy_mismatches(const std::vector<float>& kv, std::uint32_t seq) {
    std::size_t diff = 0;
    for (std::uint32_t i = 1; i < kBitsRegions; ++i) {
        for (std::uint32_t g = 0; g < kKvHeads; ++g) {
            for (std::uint32_t s = 0; s < kBitsSrcRows; ++s) {
                diff += differing_bits(
                    std::span(kv).subspan(kv_index(s, g, seq), kHeadDim),
                    std::span(kv).subspan(kv_index(bits_base(i) + s, g, seq), kHeadDim));
            }
        }
    }
    return diff;
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("qsa_attention: invalid calls throw std::invalid_argument naming the tensor") {
        using Has = doctest::Contains;
        const Ids list = region_list(Ids(32, 1), 64, 4, 3);
        Case c = make_case(32, 64, list, 4, DataType::BFLOAT16, DataType::BFLOAT8_B, 1);
        const ttnn::Tensor out = filled_out(c);
        const ttnn::Tensor q32 = ttnn::Tensor::from_vector(
            std::vector<float>(std::size_t{32} * 32 * kHeadDim, 0.0F),
            spec(DataType::BFLOAT16, Layout::TILE, {1, 32, 32, kHeadDim}),
            &device());
        CHECK_THROWS_WITH_AS(
            ttiom::ops::qsa_attention(q32, c.k, c.v, c.list_t, kScale, out),
            Has("qsa_attention: q [1, 32, 32, 256] is not [1, 16, R, 256]"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            ttiom::ops::qsa_attention(c.q, c.k, c.v, c.list_t, kScale, c.q),
            Has("qsa_attention: out and q are the same buffer"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            ttiom::ops::detail::qsa_attention(c.q, c.k, c.v, c.list_t, kScale, out, 48),
            Has("piece entries P = 48"),
            std::invalid_argument);
    }

    TEST_CASE("qsa_attention: one chunk, n <= 32, rows 0, 1, 16, 31") {
        Ids n(32, 0);
        n[0] = 1;
        n[1] = 3;
        n[16] = 4;
        n[31] = 32;
        n[5] = 1;
        constexpr std::uint32_t kSeq = 256, kLen = 32;
        const Ids list = region_list(n, kSeq, kLen, 11);
        Case c = make_case(32, kSeq, list, kLen, DataType::BFLOAT16, DataType::BFLOAT8_B, 5);
        const ttnn::Tensor out = filled_out(c);
        ttiom::ops::qsa_attention(c.q, c.k, c.v, c.list_t, kScale, out);
        const auto got = out.to_vector<float>();
        MESSAGE("worst rel L2 ", check_out(c, got, 4e-3, true));
    }

    TEST_CASE("qsa_attention: several chunks in one piece, entries off the runs of 4 (P = 256)") {
        constexpr std::uint32_t kSeq = 4096, kLen = 2052;
        Ids n(32, 0);
        n[0] = 33;
        n[3] = 129;
        n[17] = 2051;
        n[30] = 200;  // random entries, not in runs of 4: the bounce path
        Ids list = region_list(n, kSeq, kLen, 21);
        std::mt19937 rng(9);
        std::vector<std::uint32_t> all(kSeq);
        std::iota(all.begin(), all.end(), 0U);
        std::shuffle(all.begin(), all.end(), rng);
        std::copy_n(all.begin(), 200, list.begin() + (std::size_t{30} * kLen));
        Case c = make_case(32, kSeq, list, kLen, DataType::BFLOAT16, DataType::BFLOAT8_B, 7);
        const ttnn::Tensor out = filled_out(c);
        ttiom::ops::detail::qsa_attention(c.q, c.k, c.v, c.list_t, kScale, out, 256);
        MESSAGE("worst rel L2 ", check_out(c, out.to_vector<float>(), 4e-3, true));
    }

    TEST_CASE("qsa_attention: R = 32, bf16 q, BFP8_b K/V") {
        // K/V [1, 2, 8,192, 256], L = 2,052 (the list builder's at K = 512); each n of {0, 1, 3, 4, 129, 2,051} on
        // >= 2 rows, odd ones and ones >= 16 among them; out filled with 7.0; a second call bitwise equal.
        constexpr std::uint32_t kSeq = 8192, kLen = 2052;
        const Ids list = region_list(default_n(), kSeq, kLen, 31);
        Case c = make_case(32, kSeq, list, kLen, DataType::BFLOAT16, DataType::BFLOAT8_B, 13);
        const ttnn::Tensor out = filled_out(c);
        ttiom::ops::qsa_attention(c.q, c.k, c.v, c.list_t, kScale, out);
        const auto got = out.to_vector<float>();
        MESSAGE("worst rel L2 ", check_out(c, got, 4e-3, true));
        const ttnn::Tensor again = filled_out(c, -3.0F);
        ttiom::ops::qsa_attention(c.q, c.k, c.v, c.list_t, kScale, again);
        const auto got2 = again.to_vector<float>();
        std::size_t diff = 0;
        for (std::size_t i = 0; i < got.size(); ++i) {
            diff += static_cast<std::size_t>(bits_of(got[i]) != bits_of(got2[i]));
        }
        CHECK(diff == 0);
    }
    TEST_CASE("qsa_attention: R = 128, a row's pieces folded on one core (u > 0), bitwise the cross-core tree") {
        // L = 388: J = 4 pieces at the shipped P and F (128, 3), so R = 128 >= 110 cores gives u = 2, the root's
        // level (units of whole rows: the per-core stack fold); rows of n in {0, 1, 129, 257, 387}, bf16 q, BFP8_b
        // K/V against qsa_reference. Then row kAt (n = 387, 4 pieces) with its q row at row 5 of R = 32 (u = 0, the
        // cross-core combine) on the same K/V and list row: bitwise equal (the bits rule).
        constexpr std::uint32_t kRows = 128, kSeq = 1024, kLen = 388, kAt = 77;
        const QsaPartition part = qsa_partition(kRows, kLen, kQsaPieceEntries, kQsaCombineFanIn, kGridX, kGridY);
        REQUIRE(part.unit_level > 0);
        REQUIRE(qsa_partition(32, kLen, kQsaPieceEntries, kQsaCombineFanIn, kGridX, kGridY).unit_level == 0);
        const Ids ns = {0, 1, 129, 257, 387};
        Ids n_of_row(kRows);
        for (std::uint32_t r = 0; r < kRows; ++r) {
            n_of_row[r] = ns[(r * 3) % ns.size()];
        }
        n_of_row[kAt] = kLen - 1;
        REQUIRE(ceil_div(kLen - 1, kQsaPieceEntries) == 4);
        const Ids list = region_list(n_of_row, kSeq, kLen, 61);
        const Case c = make_case(kRows, kSeq, list, kLen, DataType::BFLOAT16, DataType::BFLOAT8_B, 63);
        const ttnn::Tensor out = filled_out(c);
        ttiom::ops::qsa_attention(c.q, c.k, c.v, c.list_t, kScale, out);
        const auto got = out.to_vector<float>();
        MESSAGE("worst rel L2 ", check_out(c, got, 4e-3, true));

        Ids small_n(32, 129);
        small_n[0] = 0;
        Ids small_list = region_list(small_n, kSeq, kLen, 65);
        set_row(small_list, kLen, 5, std::span(list).subspan(std::size_t{kAt} * kLen, kLen));
        std::vector<float> q(std::size_t{kQHeads} * 32 * kHeadDim);
        fill(66, q, -1.0F, 1.0F, true);
        for (std::size_t h = 0; h < kQHeads; ++h) {
            std::copy_n(
                c.qv.begin() + static_cast<std::ptrdiff_t>(((h * kRows) + kAt) * kHeadDim),
                kHeadDim,
                q.begin() + static_cast<std::ptrdiff_t>(((h * 32) + 5) * kHeadDim));
        }
        const ttnn::Tensor q_t = ttnn::Tensor::from_vector(
            q,
            spec(DataType::BFLOAT16, Layout::TILE, {1, static_cast<std::uint32_t>(kQHeads), 32, kHeadDim}),
            &device());
        const ttnn::Tensor list_t = ttnn::Tensor::from_vector(
            small_list, spec(DataType::UINT32, Layout::ROW_MAJOR, {1, 1, 32, kLen}), &device());
        const ttnn::Tensor small_out = ttnn::Tensor::from_vector(
            std::vector<float>(std::size_t{32} * kOutWidth, 7.0F),
            spec(DataType::BFLOAT16, Layout::TILE, {1, 1, 32, static_cast<std::uint32_t>(kOutWidth)}),
            &device());
        ttiom::ops::qsa_attention(q_t, c.k, c.v, list_t, kScale, small_out);
        CHECK(differing_bits(out_row(small_out.to_vector<float>(), 5), out_row(got, kAt)) == 0);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// long: opt-in device cases.

TEST_SUITE("long") {
    TEST_CASE("qsa_attention: accuracy grid") {
        // q {bf16, fp32} x K/V {BFP8_b, bf16}, R = 32, S = 8,192, L = 2,052: each n of the AC's list and of every
        // piece boundary +- 1 (k·P - 1, k·P, k·P + 1 for k = 1, 2 and the last piece start B of n = 2,051, from
        // kQsaPieceEntries) on one row in region lists, 6 rows of shuffled single entries (the bounce path), the
        // rest n = 0. Bounds: bf16 q 4e-3, fp32 q 1e-3; bf16 q x BFP8_b's n = 1 rows bitwise their V row.
        constexpr std::uint32_t kSeq = 8192;
        constexpr std::uint32_t kP = kQsaPieceEntries;
        const std::uint32_t last_start = (ceil_div(kFullRow, kP) - 1) * kP;
        std::set<std::uint32_t> ns = {1, 2, 3, 4, 5, 31, 32, 33, 127, 128, 129, 1024, 2048, 2051};
        for (const std::uint32_t b : {kP, 2 * kP, last_start}) {
            for (const std::uint32_t n : {b - 1, b, b + 1}) {
                if (n <= kFullRow) {  // L = 2,052 bounds n
                    ns.insert(n);
                }
            }
        }
        CHECK(ns.count(kP - 1) + ns.count(kP) + ns.count(kP + 1) == 3);
        const Ids shuffled_n = {5, 33, 129, 2051, 2, 1024};
        REQUIRE(ns.size() + shuffled_n.size() <= 32);
        Ids order(32);
        std::iota(order.begin(), order.end(), 0U);
        std::shuffle(order.begin(), order.end(), std::mt19937(3));
        Ids n_of_row(32, 0);
        auto next = order.begin();
        for (const std::uint32_t n : ns) {
            n_of_row[*next++] = n;
        }
        Ids list = region_list(n_of_row, kSeq, kListLen, 51);
        for (std::size_t i = 0; i < shuffled_n.size(); ++i) {
            shuffled_row(list, kListLen, *next++, shuffled_n[i], kSeq, 60 + static_cast<std::uint32_t>(i));
        }
        for (const DataType qd : {DataType::BFLOAT16, DataType::FLOAT32}) {
            for (const DataType kvd : {DataType::BFLOAT8_B, DataType::BFLOAT16}) {
                const std::string pair = pair_name(qd, kvd);
                CAPTURE(pair);
                const Case c = make_case(32, kSeq, list, kListLen, qd, kvd, 13);
                const ttnn::Tensor out = filled_out(c);
                ttiom::ops::qsa_attention(c.q, c.k, c.v, c.list_t, kScale, out);
                const bool bits_n1 = qd == DataType::BFLOAT16 && kvd == DataType::BFLOAT8_B;
                MESSAGE(pair, ": worst row rel L2 ", check_out(c, out.to_vector<float>(), bound_of(qd), bits_n1));
            }
        }
    }

    TEST_CASE("qsa_attention: peaked softmax") {
        // Rows 2, 19 and 30 (n = 2,051, each in its own third of the KV rows, so no other peaked row lists their
        // planted K rows): every q value 2.5, and the K row (both KV heads) at list position 3 (the first piece),
        // 1,000 (a middle one) and 2,050 (the last piece) all 2.5, exact in bf16 and BFP8_b: that logit is
        // 256 · 2.5² / 16 = 100 after scale, the others ~N(0, 1.4²) against K in [-1, 1). Other rows: the default
        // n. Both q dtypes, BFP8_b K/V.
        constexpr std::uint32_t kSeq = 8192, kRegion = 2720;
        constexpr float kPeak = 2.5F;
        const std::array<std::array<std::uint32_t, 2>, 3> peaked = {{{2, 3}, {19, 1000}, {30, kFullRow - 1}}};
        CHECK(3 / kQsaPieceEntries == 0);
        CHECK((kFullRow - 1) / kQsaPieceEntries == ceil_div(kFullRow, kQsaPieceEntries) - 1);
        Ids list = region_list(default_n(), kSeq, kListLen, 71);
        for (std::uint32_t i = 0; i < peaked.size(); ++i) {
            const RowPicks picks = region_picks(80 + i, i * kRegion, kRegion, kFullRow);
            set_row(list, kListLen, peaked[i][0], qsa_list(std::span(&picks, 1), kListLen));
        }
        for (const DataType qd : {DataType::BFLOAT16, DataType::FLOAT32}) {
            const std::string pair = pair_name(qd, DataType::BFLOAT8_B);
            CAPTURE(pair);
            HostQkv h = host_qkv(32, 1, kSeq, qd, 23);
            for (const auto& [row, pos] : peaked) {
                for (int head = 0; head < kQHeads; ++head) {
                    std::fill_n(h.q.begin() + ((((std::ptrdiff_t{head} * 32) + row)) * kHeadDim), kHeadDim, kPeak);
                }
                const std::uint32_t e = list[(std::size_t{row} * kListLen) + pos];
                for (std::uint32_t g = 0; g < kKvHeads; ++g) {
                    std::fill_n(h.k.begin() + static_cast<std::ptrdiff_t>(kv_index(e, g, kSeq)), kHeadDim, kPeak);
                }
            }
            const Case c = upload_case(32, 1, kSeq, list, kListLen, qd, DataType::BFLOAT8_B, h.q, h.k, h.v);
            // Preconditions in fp64 on the values as the device holds them: lead >= 80, weight >= 0.99.
            for (const auto& [row, pos] : peaked) {
                CAPTURE(row);
                for (int head = 0; head < kQHeads; ++head) {
                    const float* qr = &c.qv[((std::size_t(head) * 32) + row) * kHeadDim];
                    std::vector<double> z(kFullRow);
                    for (std::uint32_t j = 0; j < kFullRow; ++j) {
                        const std::uint32_t e = c.list[(std::size_t{row} * kListLen) + j];
                        const float* kr = &c.kv[kv_index(e, static_cast<std::uint32_t>(head / 8), kSeq)];
                        double dot = 0.0;
                        for (int d = 0; d < kHeadDim; ++d) {
                            dot += double{qr[d]} * kr[d];
                        }
                        z[j] = kScale * dot;
                    }
                    double others = -std::numeric_limits<double>::infinity();
                    double sum = 0.0;
                    for (std::uint32_t j = 0; j < kFullRow; ++j) {
                        if (j != pos) {
                            others = std::max(others, z[j]);
                        }
                        sum += std::exp(z[j] - z[pos]);
                    }
                    CHECK(z[pos] - others >= 80.0);
                    CHECK(1.0 / sum >= 0.99);
                }
            }
            const ttnn::Tensor out = filled_out(c);
            ttiom::ops::qsa_attention(c.q, c.k, c.v, c.list_t, kScale, out);
            MESSAGE(pair, ": worst row rel L2 ", check_out(c, out.to_vector<float>(), bound_of(qd), false));
        }
    }

    TEST_CASE("qsa_attention: layouts") {
        // (a) U = 1, S = 131,072, bf16 q, BFP8_b: row r's list in its Session region [4,096 r, 4,096 (r + 1)), n
        // varying; row 31 (n = 2,051) names the last block, entries up to U·S - 1 = 131,071.
        // (b) U = 4, S = 8,192, bf16 q, both K/V dtypes: row r's list in unit r mod 4, in a region of 2,048 rows at
        // ⌊r / 4⌋ mod 4; row 31 names the last row of unit 3 (entry 32,767), row 12 mixes all units.
        const Ids ns = {1, 3, 5, 33, 129, 1024, 2051, 0};
        {
            constexpr std::uint32_t kSeq = 131072, kRegion = 4096;
            std::vector<RowPicks> picks;
            for (std::uint32_t r = 0; r < 32; ++r) {
                picks.push_back(region_picks(100 + r, r * kRegion, kRegion, r == 31 ? kFullRow : ns[r % ns.size()]));
            }
            include_block(picks[31], (kSeq / 4) - 1);
            const Ids list = qsa_list(picks, kListLen);
            std::uint32_t top = 0;
            for (const std::uint32_t e : list) {
                top = e == kSkipRow ? top : std::max(top, e);
            }
            CHECK(top == kSeq - 1);
            const Case c = make_case(32, kSeq, list, kListLen, DataType::BFLOAT16, DataType::BFLOAT8_B, 29);
            const ttnn::Tensor out = filled_out(c);
            ttiom::ops::qsa_attention(c.q, c.k, c.v, c.list_t, kScale, out);
            MESSAGE("U = 1, S = 131,072: worst row rel L2 ", check_out(c, out.to_vector<float>(), 4e-3, true));
        }
        {
            constexpr std::uint32_t kUnits = 4, kSeq = 8192, kRegion = 2048;
            std::vector<RowPicks> picks;
            for (std::uint32_t r = 0; r < 32; ++r) {
                const std::uint32_t base = ((r % kUnits) * kSeq) + (((r / kUnits) % 4) * kRegion);
                const std::uint32_t n = r == 31 ? kRegion : std::min(ns[r % ns.size()], kRegion);
                picks.push_back(
                    r == 12 ? region_picks(200 + r, 0, kUnits * kSeq, kFullRow)
                            : region_picks(200 + r, base, kRegion, n));
            }
            include_block(picks[31], ((kUnits * kSeq) / 4) - 1);
            const Ids list = qsa_list(picks, kListLen);
            std::set<std::uint32_t> units_12;
            for (std::uint32_t j = 0; j < kFullRow; ++j) {
                units_12.insert(list[(std::size_t{12} * kListLen) + j] / kSeq);
            }
            CHECK(units_12.size() == kUnits);
            CHECK(std::count(list.begin(), list.end(), (kUnits * kSeq) - 1) == 1);
            for (const DataType kvd : {DataType::BFLOAT8_B, DataType::BFLOAT16}) {
                const std::string pair = pair_name(DataType::BFLOAT16, kvd);
                CAPTURE(pair);
                const Case c = make_case(32, kSeq, list, kListLen, DataType::BFLOAT16, kvd, 31, kUnits);
                const ttnn::Tensor out = filled_out(c);
                ttiom::ops::qsa_attention(c.q, c.k, c.v, c.list_t, kScale, out);
                MESSAGE("U = 4, ", pair, ": worst row rel L2 ", check_out(c, out.to_vector<float>(), 4e-3, true));
            }
        }
    }

    TEST_CASE("qsa_attention: prefill R = 2,048") {
        // An 8k prompt's last chunk: positions 6,144 .. 8,191 of one Session (S = 8,192, U = 1), causal lists at
        // K = 512 (n 2,048 .. 2,051), L = 2,052; bf16 and fp32 q, BFP8_b K/V. Every row within its bound. Over 10 s
        // under load: the two fp64 references are ~34 G multiply-adds each (~6 s on the host threads when quiet).
        constexpr std::uint32_t kRows = 2048, kSeq = 8192;
        const Ids list = qsa_list(causal_lists(91, kRows, kSeq - kRows, 0, 512), kListLen);
        for (const DataType qd : {DataType::BFLOAT16, DataType::FLOAT32}) {
            const std::string pair = pair_name(qd, DataType::BFLOAT8_B);
            CAPTURE(pair);
            const Case c = make_case(kRows, kSeq, list, kListLen, qd, DataType::BFLOAT8_B, 37);
            const ttnn::Tensor out = filled_out(c);
            ttiom::ops::qsa_attention(c.q, c.k, c.v, c.list_t, kScale, out);
            const auto t0 = std::chrono::steady_clock::now();
            const double worst = check_out(c, out.to_vector<float>(), bound_of(qd), false);
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            MESSAGE(pair, ": worst row rel L2 ", worst, " (reference and check ", s, " s)");
        }
    }

    TEST_CASE("qsa_attention: bits rule") {
        // The source row: one q row, n = 2,051 entries in [0, 4,064), and K/V whose 32 regions (bits_base) hold
        // copies of the same source rows (checked bitwise on read-back). (a) U = 1, S = 131,072: every row that q
        // row, row i's list the source list + b_i: all 32 outputs bitwise equal. (b) U = 4, S = 32,768 (8 regions
        // a unit, the same b_i): bitwise (a)'s. (c) on (a)'s K/V, the source row (list at region 0) at row 5 of
        // R = 32 among rows of random n, at L = 2,052 and 2,080, and at row 1,001 of R = 2,048 among causal rows:
        // bitwise (a)'s. Pairs: bf16 q x BFP8_b, fp32 q x bf16.
        const RowPicks src_picks = region_picks(43, 0, kBitsSrcRows, kFullRow);
        const Ids src_list = qsa_list(std::span(&src_picks, 1), kListLen);
        const std::span<const std::uint32_t> src_entries(src_list.data(), kFullRow);
        for (const auto& [qd, kvd] :
             {std::pair{DataType::BFLOAT16, DataType::BFLOAT8_B}, std::pair{DataType::FLOAT32, DataType::BFLOAT16}}) {
            const std::string pair = pair_name(qd, kvd);
            CAPTURE(pair);
            std::vector<float> q_row(std::size_t{kQHeads} * kHeadDim);
            fill(44, q_row, -1.0F, 1.0F, qd == DataType::BFLOAT16);
            // q [16, rows, 256]: seeded, with the source q row at the rows `at`.
            auto q_with = [&](std::uint32_t rows, const Ids& at, std::uint32_t seed) {
                std::vector<float> q(std::size_t{kQHeads} * rows * kHeadDim);
                fill(seed, q, -1.0F, 1.0F, qd == DataType::BFLOAT16);
                for (const std::uint32_t r : at) {
                    for (std::size_t h = 0; h < kQHeads; ++h) {
                        std::copy_n(
                            q_row.begin() + static_cast<std::ptrdiff_t>(h * kHeadDim),
                            kHeadDim,
                            q.begin() + static_cast<std::ptrdiff_t>(((h * rows) + r) * kHeadDim));
                    }
                }
                return q;
            };
            std::vector<float> k_src(std::size_t{kKvHeads} * kBitsSrcRows * kHeadDim), v_src(k_src.size());
            fill(45, k_src, -1.0F, 1.0F, true);
            fill(46, v_src, -1.0F, 1.0F, true);
            Ids all_rows(32);
            std::iota(all_rows.begin(), all_rows.end(), 0U);
            auto shifted = [&](std::uint32_t units, std::uint32_t seq) {
                Ids list(std::size_t{32} * kListLen, kSkipRow);
                for (std::uint32_t i = 0; i < 32; ++i) {
                    Ids row(src_entries.begin(), src_entries.end());
                    for (std::uint32_t& e : row) {
                        e += bits_base(i);
                    }
                    REQUIRE(row.back() < units * seq);
                    set_row(list, kListLen, i, row);
                }
                return list;
            };

            // (a)
            constexpr std::uint32_t kSeqA = 131072;
            const Case a = upload_case(
                32,
                1,
                kSeqA,
                shifted(1, kSeqA),
                kListLen,
                qd,
                kvd,
                q_with(32, all_rows, 47),
                bits_kv(1, kSeqA, 48, k_src),
                bits_kv(1, kSeqA, 49, v_src));
            CHECK(bits_copy_mismatches(a.kv, kSeqA) == 0);
            CHECK(bits_copy_mismatches(a.vv, kSeqA) == 0);
            const ttnn::Tensor out_a = filled_out(a);
            ttiom::ops::qsa_attention(a.q, a.k, a.v, a.list_t, kScale, out_a);
            const std::vector<float> got_a = out_a.to_vector<float>();
            const std::vector<float> want(got_a.begin(), got_a.begin() + kOutWidth);
            for (std::uint32_t r = 0; r < 32; ++r) {
                CAPTURE(r);
                CHECK(differing_bits(out_row(got_a, r), want) == 0);
            }
            MESSAGE("(a) ", pair, ": worst row rel L2 ", check_out(a, got_a, bound_of(qd), false));

            // (c) on (a)'s K/V.
            for (const std::uint32_t len : {kListLen, 2080U}) {
                CAPTURE(len);
                std::mt19937 rng(50 + len);
                Ids n_of_row(32);
                for (std::uint32_t& n : n_of_row) {
                    n = std::uniform_int_distribution<std::uint32_t>(0, kFullRow)(rng);
                }
                Ids list = region_list(n_of_row, kSeqA, len, 51);
                set_row(list, len, 5, src_entries);
                const std::vector<float> q = q_with(32, {5}, 52);
                const ttnn::Tensor q_t = ttnn::Tensor::from_vector(
                    q, spec(qd, Layout::TILE, {1, static_cast<std::uint32_t>(kQHeads), 32, kHeadDim}), &device());
                const ttnn::Tensor list_t = ttnn::Tensor::from_vector(
                    list, spec(DataType::UINT32, Layout::ROW_MAJOR, {1, 1, 32, len}), &device());
                const ttnn::Tensor out = filled_out(a);
                ttiom::ops::qsa_attention(q_t, a.k, a.v, list_t, kScale, out);
                CHECK(differing_bits(out_row(out.to_vector<float>(), 5), want) == 0);
            }
            {
                constexpr std::uint32_t kRows = 2048, kAt = 1001;
                Ids list = qsa_list(causal_lists(53, kRows, 8192 - kRows, 0, 512), kListLen);
                set_row(list, kListLen, kAt, src_entries);
                const ttnn::Tensor q_t = ttnn::Tensor::from_vector(
                    q_with(kRows, {kAt}, 54),
                    spec(qd, Layout::TILE, {1, static_cast<std::uint32_t>(kQHeads), kRows, kHeadDim}),
                    &device());
                const ttnn::Tensor list_t = ttnn::Tensor::from_vector(
                    list, spec(DataType::UINT32, Layout::ROW_MAJOR, {1, 1, kRows, kListLen}), &device());
                const ttnn::Tensor out = ttnn::Tensor::from_vector(
                    std::vector<float>(std::size_t{kRows} * kOutWidth, 7.0F),
                    spec(qd, Layout::TILE, {1, 1, kRows, static_cast<std::uint32_t>(kOutWidth)}),
                    &device());
                ttiom::ops::qsa_attention(q_t, a.k, a.v, list_t, kScale, out);
                CHECK(differing_bits(out_row(out.to_vector<float>(), kAt), want) == 0);
            }

            // (b)
            constexpr std::uint32_t kUnitsB = 4, kSeqB = 32768;
            const Case b = upload_case(
                32,
                kUnitsB,
                kSeqB,
                shifted(kUnitsB, kSeqB),
                kListLen,
                qd,
                kvd,
                q_with(32, all_rows, 55),
                bits_kv(kUnitsB, kSeqB, 56, k_src),
                bits_kv(kUnitsB, kSeqB, 57, v_src));
            CHECK(bits_copy_mismatches(b.kv, kSeqB) == 0);
            CHECK(bits_copy_mismatches(b.vv, kSeqB) == 0);
            const ttnn::Tensor out_b = filled_out(b);
            ttiom::ops::qsa_attention(b.q, b.k, b.v, b.list_t, kScale, out_b);
            const std::vector<float> got_b = out_b.to_vector<float>();
            for (std::uint32_t r = 0; r < 32; ++r) {
                CAPTURE(r);
                CHECK(differing_bits(out_row(got_b, r), want) == 0);
            }
        }
    }

    TEST_CASE("qsa_attention: staged, fallback and unstaged give the same bits") {
        // R = 2,048 causal rows (an 8k prompt's last chunk, S = 8,192) with row kAt a source row of 2,051 distinct
        // entries in shuffled order (singles, off the runs of 4): the default call (the window [0, 8,192) staged),
        // stage slots 1 (capacity 3,520 rows: entries below 4,672 from DRAM) and stage slots 0 (all DRAM) give
        // bitwise equal outputs, and the source row is bitwise its copy at row 5 of R = 32 (u = 0, unstaged); every
        // 64th row within its bound of qsa_reference. Pairs: bf16 q x BFP8_b, fp32 q x bf16.
        constexpr std::uint32_t kRows = 2048, kSeq = 8192, kAt = 1001, kEvery = 64;
        const QsaPartition part = qsa_partition(kRows, kListLen, kQsaPieceEntries, kQsaCombineFanIn, kGridX, kGridY);
        REQUIRE(qsa_stage(part, kSeq, true, 768 * 1024, 1).capacity() < kSeq);
        Ids list = qsa_list(causal_lists(71, kRows, kSeq - kRows, 0, 512), kListLen);
        shuffled_row(list, kListLen, kAt, kFullRow, kSeq, 72);
        const std::span<const std::uint32_t> src(list.data() + (std::size_t{kAt} * kListLen), kFullRow);
        for (const auto& [qd, kvd] :
             {std::pair{DataType::BFLOAT16, DataType::BFLOAT8_B}, std::pair{DataType::FLOAT32, DataType::BFLOAT16}}) {
            const std::string pair = pair_name(qd, kvd);
            CAPTURE(pair);
            const Case c = make_case(kRows, kSeq, list, kListLen, qd, kvd, 73);
            std::vector<std::vector<float>> outs;
            for (const std::uint32_t slots : {kQsaStageAuto, 1U, 0U}) {
                const ttnn::Tensor out = filled_out(c);
                ttiom::ops::detail::qsa_attention(
                    c.q, c.k, c.v, c.list_t, kScale, out, kQsaPieceEntries, kQsaCombineFanIn, slots);
                outs.push_back(out.to_vector<float>());
            }
            CHECK(differing_bits(outs[0], outs[1]) == 0);
            CHECK(differing_bits(outs[0], outs[2]) == 0);

            // The source row at row 5 of R = 32 (the other rows padded) on the same K/V: u = 0, never staged.
            Ids small(std::size_t{32} * kListLen, kSkipRow);
            set_row(small, kListLen, 5, src);
            std::vector<float> q(std::size_t{kQHeads} * 32 * kHeadDim, 0.0F);
            for (std::size_t h = 0; h < kQHeads; ++h) {
                std::copy_n(
                    c.qv.begin() + static_cast<std::ptrdiff_t>(((h * kRows) + kAt) * kHeadDim),
                    kHeadDim,
                    q.begin() + static_cast<std::ptrdiff_t>(((h * 32) + 5) * kHeadDim));
            }
            const ttnn::Tensor q_t = ttnn::Tensor::from_vector(
                q, spec(qd, Layout::TILE, {1, static_cast<std::uint32_t>(kQHeads), 32, kHeadDim}), &device());
            const ttnn::Tensor list_t = ttnn::Tensor::from_vector(
                small, spec(DataType::UINT32, Layout::ROW_MAJOR, {1, 1, 32, kListLen}), &device());
            const ttnn::Tensor out32 = ttnn::Tensor::from_vector(
                std::vector<float>(std::size_t{32} * kOutWidth, 7.0F),
                spec(qd, Layout::TILE, {1, 1, 32, static_cast<std::uint32_t>(kOutWidth)}),
                &device());
            ttiom::ops::qsa_attention(q_t, c.k, c.v, list_t, kScale, out32);
            CHECK(differing_bits(out_row(out32.to_vector<float>(), 5), out_row(outs[0], kAt)) == 0);

            // Every 64th row (and kAt) against the reference, as a case of their 32 rows.
            Case s = c;
            s.rows = kRows / kEvery;
            s.list.assign(std::size_t{s.rows} * kListLen, kSkipRow);
            s.qv.assign(std::size_t{kQHeads} * s.rows * kHeadDim, 0.0F);
            std::vector<float> got(std::size_t{s.rows} * kOutWidth);
            for (std::uint32_t i = 0; i < s.rows; ++i) {
                const std::uint32_t r = i == 1 ? kAt : i * kEvery;
                std::copy_n(
                    list.begin() + static_cast<std::ptrdiff_t>(std::size_t{r} * kListLen),
                    kListLen,
                    s.list.begin() + static_cast<std::ptrdiff_t>(std::size_t{i} * kListLen));
                for (std::size_t h = 0; h < kQHeads; ++h) {
                    std::copy_n(
                        c.qv.begin() + static_cast<std::ptrdiff_t>(((h * kRows) + r) * kHeadDim),
                        kHeadDim,
                        s.qv.begin() + static_cast<std::ptrdiff_t>(((h * s.rows) + i) * kHeadDim));
                }
                std::copy_n(
                    out_row(outs[0], r).begin(),
                    kOutWidth,
                    got.begin() + static_cast<std::ptrdiff_t>(std::size_t{i} * kOutWidth));
            }
            MESSAGE(pair, ": worst sampled row rel L2 ", check_out(s, got, bound_of(qd), false));
        }
    }

    TEST_CASE("qsa_attention: a staged program repeated and replayed on new lists and K/V") {
        // Regression (PREFILL R1-3): the staging prefix's window, stage and semaphores are per launch. R = 2,048
        // causal rows, S = 16,384, bf16 q, BFP8_b: lists A name the window [0, 8,192), lists B (other K/V, q and
        // list contents written into the same buffers) [4,096, 12,288). After a call on A, the default (staged)
        // program called again on B and a trace captured on A and replayed on B are both bitwise the unstaged
        // (stage slots 0) call on B, which differs from A's output.
        constexpr std::uint32_t kRows = 2048, kSeq = 16384;
        const Ids list_a = qsa_list(causal_lists(91, kRows, 8192 - kRows, 0, 512), kListLen);
        const Ids list_b = qsa_list(causal_lists(92, kRows, 8192 - kRows, 4096, 512), kListLen);
        Case c = make_case(kRows, kSeq, list_a, kListLen, DataType::BFLOAT16, DataType::BFLOAT8_B, 93);
        const ttnn::Tensor out = filled_out(c);
        ttiom::ops::qsa_attention(c.q, c.k, c.v, c.list_t, kScale, out);
        const std::vector<float> first = out.to_vector<float>();

        ttnn::MeshDevice* mesh = &device();
        const ttnn::Tensor traced = filled_out(c);
        const auto id = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
        ttiom::ops::qsa_attention(c.q, c.k, c.v, c.list_t, kScale, traced);
        ttnn::operations::trace::end_trace_capture(mesh, id, ttnn::QueueId(0));
        const HostQkv h = host_qkv(kRows, 1, kSeq, DataType::BFLOAT16, 94);
        ttnn::copy_to_device(ttnn::Tensor::from_vector(h.q, c.q.tensor_spec()), c.q, ttnn::QueueId(0));
        ttnn::copy_to_device(ttnn::Tensor::from_vector(h.k, c.k.tensor_spec()), c.k, ttnn::QueueId(0));
        ttnn::copy_to_device(ttnn::Tensor::from_vector(h.v, c.v.tensor_spec()), c.v, ttnn::QueueId(0));
        ttnn::copy_to_device(ttnn::Tensor::from_vector(list_b, c.list_t.tensor_spec()), c.list_t, ttnn::QueueId(0));
        ttnn::operations::trace::execute_trace(mesh, id, ttnn::QueueId(0), true);
        const std::vector<float> replayed = traced.to_vector<float>();
        ttnn::operations::trace::release_trace(mesh, id);

        ttiom::ops::qsa_attention(c.q, c.k, c.v, c.list_t, kScale, out);
        const std::vector<float> again = out.to_vector<float>();
        const ttnn::Tensor unstaged = filled_out(c, -3.0F);
        ttiom::ops::detail::qsa_attention(
            c.q, c.k, c.v, c.list_t, kScale, unstaged, kQsaPieceEntries, kQsaCombineFanIn, 0);
        const std::vector<float> want = unstaged.to_vector<float>();
        CHECK(differing_bits(want, first) != 0);
        CHECK(differing_bits(again, want) == 0);
        CHECK(differing_bits(replayed, want) == 0);
    }

    TEST_CASE("qsa_attention: prefill R = 2,048 with q, list and out in L1, staged") {
        // Regression (PREFILL R1-2): the stage's L1 budget leaves room for the L1-resident q, list and out (about
        // 0.4 MB a core here), which tt-metal allocates from the top of L1 above the CBs. S = 65,536 (a stage of
        // 19 slots, 0.7 MB, were L1 free of them), bf16 q, BFP8_b K/V, lists over [0, 8,192): bitwise the call
        // with q, list and out in DRAM.
        constexpr std::uint32_t kRows = 2048, kSeq = 65536;
        const Ids list = qsa_list(causal_lists(95, kRows, 8192 - kRows, 0, 512), kListLen);
        std::vector<float> want;
        {  // before any L1 tensor exists: the DRAM call's stage takes the L1 they would
            const Case dram = make_case(kRows, kSeq, list, kListLen, DataType::BFLOAT16, DataType::BFLOAT8_B, 96);
            const ttnn::Tensor out_dram = filled_out(dram);
            ttiom::ops::qsa_attention(dram.q, dram.k, dram.v, dram.list_t, kScale, out_dram);
            want = out_dram.to_vector<float>();
        }
        const Case l1 = make_case(kRows, kSeq, list, kListLen, DataType::BFLOAT16, DataType::BFLOAT8_B, 96, 1, true);
        const ttnn::Tensor out_l1 = filled_out(l1);
        REQUIRE(out_l1.memory_config().buffer_type() == tt::tt_metal::BufferType::L1);
        ttiom::ops::qsa_attention(l1.q, l1.k, l1.v, l1.list_t, kScale, out_l1);
        CHECK(differing_bits(out_l1.to_vector<float>(), want) == 0);
    }

    TEST_CASE("qsa_attention: prefill R = 2,048 staged while the caller holds L1") {
        // Regression (PREFILL R2-1): the stage takes only the L1 below the lowest L1 buffer at the call. S = 65,536
        // (19 slots with L1 free), bf16 q, BFP8_b K/V in DRAM, lists over [0, 8,192); a caller's 320 KiB a core in
        // L1 (fewer slots: a new program) used to clash with the CBs at enqueue. Under it an eager call and a traced
        // replay are bitwise the call without it, and once it is gone the call hits the first program again.
        constexpr std::uint32_t kRows = 2048, kSeq = 65536;
        const Ids list = qsa_list(causal_lists(97, kRows, 8192 - kRows, 0, 512), kListLen);
        const Case c = make_case(kRows, kSeq, list, kListLen, DataType::BFLOAT16, DataType::BFLOAT8_B, 98);
        const ttnn::Tensor out = filled_out(c);
        ttiom::ops::qsa_attention(c.q, c.k, c.v, c.list_t, kScale, out);
        const std::vector<float> want = out.to_vector<float>();
        auto& cache = device().get_program_cache();
        const std::size_t entries = cache.num_entries();
        {
            const ttnn::Tensor held = hold_l1(320 * 1024);
            const ttnn::Tensor eager = filled_out(c, -3.0F);
            ttiom::ops::qsa_attention(c.q, c.k, c.v, c.list_t, kScale, eager);
            CHECK(differing_bits(eager.to_vector<float>(), want) == 0);
            CHECK(cache.num_entries() == entries + 1);
            ttnn::MeshDevice* mesh = &device();
            const ttnn::Tensor traced = filled_out(c);
            const auto id = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
            ttiom::ops::qsa_attention(c.q, c.k, c.v, c.list_t, kScale, traced);
            ttnn::operations::trace::end_trace_capture(mesh, id, ttnn::QueueId(0));
            ttnn::operations::trace::execute_trace(mesh, id, ttnn::QueueId(0), true);
            CHECK(differing_bits(traced.to_vector<float>(), want) == 0);
            ttnn::operations::trace::release_trace(mesh, id);
        }
        const ttnn::Tensor again = filled_out(c, -3.0F);
        ttiom::ops::qsa_attention(c.q, c.k, c.v, c.list_t, kScale, again);
        CHECK(differing_bits(again.to_vector<float>(), want) == 0);
        CHECK(cache.num_entries() == entries + 1);
    }

    TEST_CASE("qsa_attention: staged, half a list over the window scan's buffer (R = 128, L = 45,000)") {
        // Regression (PREFILL R1-1): a half list of 22,500 entries (90 KB) is over both RISCs' scan buffers (72 and
        // ~84 KB), so the scan reads it in parts; it used to read none and never end. Rows of n in {0, 1, 129} and
        // 4 rows of n = L - 1 over S = 49,152 (valid entries across the parts), bf16 q, BFP8_b K/V: the staged call
        // is bitwise the unstaged one and within its bound of qsa_reference.
        constexpr std::uint32_t kRows = 128, kSeq = 49152, kLen = 45000;
        const QsaPartition part = qsa_partition(kRows, kLen, kQsaPieceEntries, kQsaCombineFanIn, kGridX, kGridY);
        REQUIRE(qsa_stage(part, kSeq, true, 768 * 1024).enabled());
        const Ids ns = {0, 1, 129};
        Ids n_of_row(kRows);
        for (std::uint32_t r = 0; r < kRows; ++r) {
            n_of_row[r] = r % 37 == 3 ? kLen - 1 : ns[r % ns.size()];
        }
        const Ids list = region_list(n_of_row, kSeq, kLen, 81);
        const Case c = make_case(kRows, kSeq, list, kLen, DataType::BFLOAT16, DataType::BFLOAT8_B, 83);
        std::vector<std::vector<float>> outs;
        for (const std::uint32_t slots : {kQsaStageAuto, 0U}) {
            const ttnn::Tensor out = filled_out(c);
            ttiom::ops::detail::qsa_attention(
                c.q, c.k, c.v, c.list_t, kScale, out, kQsaPieceEntries, kQsaCombineFanIn, slots);
            outs.push_back(out.to_vector<float>());
        }
        CHECK(differing_bits(outs[0], outs[1]) == 0);
        MESSAGE("worst rel L2 ", check_out(c, outs[0], 4e-3, true));
    }

    TEST_CASE("qsa_attention: fixed order") {
        // R = 32, S = 8,192, the default case's lists, bf16 q, BFP8_b: 3 repeated calls; a call on new tensors of
        // the same contents (a program-cache hit on other buffers); a captured call replayed after new q, list and
        // K/V contents are written into its buffers, against an eager call on them: all bitwise equal, no program
        // added. Then q, list and out in L1 bitwise equal DRAM, bf16 and fp32 q.
        constexpr std::uint32_t kSeq = 8192;
        const Ids list = region_list(default_n(), kSeq, kListLen, 31);
        Case c = make_case(32, kSeq, list, kListLen, DataType::BFLOAT16, DataType::BFLOAT8_B, 13);
        const ttnn::Tensor out = filled_out(c);
        ttiom::ops::qsa_attention(c.q, c.k, c.v, c.list_t, kScale, out);
        const std::vector<float> first = out.to_vector<float>();
        auto& cache = device().get_program_cache();
        const std::size_t entries = cache.num_entries();
        for (int i = 0; i < 3; ++i) {
            const ttnn::Tensor again = filled_out(c, -3.0F);
            ttiom::ops::qsa_attention(c.q, c.k, c.v, c.list_t, kScale, again);
            CHECK(differing_bits(again.to_vector<float>(), first) == 0);
        }
        {
            const Case d = make_case(32, kSeq, list, kListLen, DataType::BFLOAT16, DataType::BFLOAT8_B, 13);
            const ttnn::Tensor out_d = filled_out(d);
            ttiom::ops::qsa_attention(d.q, d.k, d.v, d.list_t, kScale, out_d);
            CHECK(differing_bits(out_d.to_vector<float>(), first) == 0);
            CHECK(cache.num_entries() == entries);
        }
        {
            ttnn::MeshDevice* mesh = &device();
            const ttnn::Tensor traced = filled_out(c);
            const auto id = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
            ttiom::ops::qsa_attention(c.q, c.k, c.v, c.list_t, kScale, traced);
            ttnn::operations::trace::end_trace_capture(mesh, id, ttnn::QueueId(0));
            const HostQkv h = host_qkv(32, 1, kSeq, DataType::BFLOAT16, 61);
            Ids n_new = default_n();
            std::rotate(n_new.begin(), n_new.begin() + 5, n_new.end());
            c.list = region_list(n_new, kSeq, kListLen, 62);
            ttnn::copy_to_device(ttnn::Tensor::from_vector(h.q, c.q.tensor_spec()), c.q, ttnn::QueueId(0));
            ttnn::copy_to_device(ttnn::Tensor::from_vector(h.k, c.k.tensor_spec()), c.k, ttnn::QueueId(0));
            ttnn::copy_to_device(ttnn::Tensor::from_vector(h.v, c.v.tensor_spec()), c.v, ttnn::QueueId(0));
            ttnn::copy_to_device(ttnn::Tensor::from_vector(c.list, c.list_t.tensor_spec()), c.list_t, ttnn::QueueId(0));
            ttnn::operations::trace::execute_trace(mesh, id, ttnn::QueueId(0), true);
            const std::vector<float> replayed = traced.to_vector<float>();
            const ttnn::Tensor eager = filled_out(c, -3.0F);
            ttiom::ops::qsa_attention(c.q, c.k, c.v, c.list_t, kScale, eager);
            CHECK(differing_bits(replayed, eager.to_vector<float>()) == 0);
            CHECK(differing_bits(replayed, first) != 0);
            CHECK(cache.num_entries() == entries);
            ttnn::operations::trace::release_trace(mesh, id);
            c.qv = c.q.to_vector<float>();
            c.kv = c.k.to_vector<float>();
            c.vv = c.v.to_vector<float>();
            MESSAGE("trace replay on new inputs: worst row rel L2 ", check_out(c, replayed, 4e-3, true));
        }
        for (const DataType qd : {DataType::BFLOAT16, DataType::FLOAT32}) {
            const std::string pair = pair_name(qd, DataType::BFLOAT8_B);
            CAPTURE(pair);
            const Case dram = make_case(32, kSeq, list, kListLen, qd, DataType::BFLOAT8_B, 13);
            const Case l1 = make_case(32, kSeq, list, kListLen, qd, DataType::BFLOAT8_B, 13, 1, true);
            const ttnn::Tensor out_dram = filled_out(dram);
            const ttnn::Tensor out_l1 = filled_out(l1);
            REQUIRE(out_l1.memory_config().buffer_type() == tt::tt_metal::BufferType::L1);
            ttiom::ops::qsa_attention(dram.q, dram.k, dram.v, dram.list_t, kScale, out_dram);
            ttiom::ops::qsa_attention(l1.q, l1.k, l1.v, l1.list_t, kScale, out_l1);
            CHECK(differing_bits(out_l1.to_vector<float>(), out_dram.to_vector<float>()) == 0);
        }
    }

    TEST_CASE("qsa_attention: calls allocate no device memory") {
        constexpr std::uint32_t kSeq = 8192;
        const Ids list = region_list(default_n(), kSeq, kListLen, 31);
        const Case c = make_case(32, kSeq, list, kListLen, DataType::BFLOAT16, DataType::BFLOAT8_B, 13);
        const ttnn::Tensor out = filled_out(c);
        ttiom::ops::qsa_attention(c.q, c.k, c.v, c.list_t, kScale, out);  // compiled
        tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
        const auto& allocator = device().allocator();
        const std::size_t dram = allocator->get_statistics(tt::tt_metal::BufferType::DRAM).total_allocated_bytes;
        const std::size_t l1 = allocator->get_statistics(tt::tt_metal::BufferType::L1).total_allocated_bytes;
        for (int i = 0; i < 3; ++i) {
            ttiom::ops::qsa_attention(c.q, c.k, c.v, c.list_t, kScale, out);
        }
        tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
        CHECK(allocator->get_statistics(tt::tt_metal::BufferType::DRAM).total_allocated_bytes == dram);
        CHECK(allocator->get_statistics(tt::tt_metal::BufferType::L1).total_allocated_bytes == l1);
    }

    TEST_CASE("qsa_attention: invalid calls throw, every kind") {
        using Has = doctest::Contains;
        const Ids list = region_list(Ids(32, 1), 64, 4, 3);
        const Case c = make_case(32, 64, list, 4, DataType::BFLOAT16, DataType::BFLOAT8_B, 1);
        const ttnn::Tensor out = filled_out(c);
        auto zeros = [](DataType dtype, Layout layout, std::vector<std::uint32_t> shape, bool l1 = false) {
            std::size_t size = 1;
            for (const std::uint32_t d : shape) {
                size *= d;
            }
            return ttnn::Tensor::from_vector(std::vector<float>(size, 0.0F), spec(dtype, layout, shape, l1), &device());
        };
        auto ids = [](Layout layout, std::vector<std::uint32_t> shape) {
            std::size_t size = 1;
            for (const std::uint32_t d : shape) {
                size *= d;
            }
            return ttnn::Tensor::from_vector(Ids(size, kSkipRow), spec(DataType::UINT32, layout, shape), &device());
        };
        auto call = [](const ttnn::Tensor& q,
                       const ttnn::Tensor& k,
                       const ttnn::Tensor& v,
                       const ttnn::Tensor& l,
                       const ttnn::Tensor& o) { ttiom::ops::qsa_attention(q, k, v, l, kScale, o); };
        const auto bf16 = DataType::BFLOAT16, bfp8 = DataType::BFLOAT8_B, fp32 = DataType::FLOAT32;
        CHECK_THROWS_WITH_AS(
            call(zeros(bf16, Layout::TILE, {1, 16, 32, 128}), c.k, c.v, c.list_t, out),
            Has("q [1, 16, 32, 128] is not [1, 16, R, 256]"),
            std::invalid_argument);
        const ttnn::Tensor k4 = zeros(bfp8, Layout::TILE, {1, 4, 64, 256});
        CHECK_THROWS_WITH_AS(
            call(c.q, k4, k4, c.list_t, out), Has("k [1, 4, 64, 256] is not [U, 2, S, 256]"), std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            call(c.q, c.k, zeros(bf16, Layout::TILE, {1, 2, 64, 256}), c.list_t, out),
            Has("v's dtype is not k's"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            call(c.q, c.k, zeros(bfp8, Layout::TILE, {1, 2, 128, 256}), c.list_t, out),
            Has("v [1, 2, 128, 256] is not k's [1, 2, 64, 256]"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            call(zeros(fp32, Layout::TILE, {1, 16, 32, 256}), c.k, c.v, c.list_t, out),
            Has("out's dtype is not q's"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            call(c.q, c.k, c.v, c.list_t, zeros(fp32, Layout::TILE, {1, 1, 32, 4096})),
            Has("out's dtype is not q's"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            call(c.q, zeros(bf16, Layout::ROW_MAJOR, {1, 2, 64, 256}), c.v, c.list_t, out),
            Has("k is not in TILE layout"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            call(c.q, zeros(bfp8, Layout::TILE, {1, 2, 64, 256}, true), c.v, c.list_t, out),
            Has("k is not in DRAM"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            call(c.q, c.k, c.v, ids(Layout::TILE, {1, 1, 32, 32}), out),
            Has("list is not in ROW_MAJOR layout"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            call(c.q, c.k, c.v, ids(Layout::ROW_MAJOR, {1, 1, 64, 4}), out),
            Has("list [1, 1, 64, 4] is not [1, 1, R, L]"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            call(c.q, c.k, c.v, c.list_t, zeros(bf16, Layout::TILE, {1, 1, 64, 4096})),
            Has("out [1, 1, 64, 4096] is not [1, 1, R, 4096]"),
            std::invalid_argument);
        const ttnn::Tensor k48 = zeros(bfp8, Layout::TILE, {1, 2, 48, 256});
        CHECK_THROWS_WITH_AS(
            call(c.q, k48, k48, c.list_t, out),
            Has("k [1, 2, 48, 256] is not [U, 2, S, 256] with S a positive multiple of 32"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            call(c.q, c.k, c.v, c.list_t, c.q), Has("out and q are the same buffer"), std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            call(c.q, c.k, c.v, c.list_t, c.k), Has("out and k are the same buffer"), std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            call(c.q, c.k, c.v, c.list_t, c.v), Has("out and v are the same buffer"), std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            call(c.q, c.k, c.v, c.list_t, c.list_t), Has("out and list are the same buffer"), std::invalid_argument);
        {  // Regression (PREFILL R2-1): the CBs must fit below the caller's L1 buffers, else no enqueue (tt-metal's
           // CB clash) but std::invalid_argument; the call fits again once the buffer is gone.
            const auto bank = device().allocator()->get_bank_size(tt::tt_metal::BufferType::L1);
            const ttnn::Tensor held = hold_l1(bank - (16 * 1024));
            CHECK_THROWS_WITH_AS(
                call(c.q, c.k, c.v, c.list_t, out), Has("below the lowest L1 buffer"), std::invalid_argument);
        }
        call(c.q, c.k, c.v, c.list_t, out);
    }

    TEST_CASE("qsa_attention: piece size") {
        // decode-1: R = 32, row 17 n = 2,051, the others n = 0, BFP8_b K/V, bf16 q; per P: 10 warm-up calls, then
        // 200 eager calls enqueued back to back and one Finish; the mean per call (kQsaPieceEntries' comment).
        constexpr std::uint32_t kSeq = 8192, kLen = 2052;
        Ids n(32, 0);
        n[17] = 2051;
        const Ids list = region_list(n, kSeq, kLen, 41);
        Case c = make_case(32, kSeq, list, kLen, DataType::BFLOAT16, DataType::BFLOAT8_B, 17);
        const ttnn::Tensor out = filled_out(c);
        auto& cq = device().mesh_command_queue();
        for (const std::uint32_t p : {32U, 64U, 128U, 256U}) {
            CAPTURE(p);
            for (int i = 0; i < 10; ++i) {
                ttiom::ops::detail::qsa_attention(c.q, c.k, c.v, c.list_t, kScale, out, p);
            }
            tt::tt_metal::distributed::Finish(cq);
            constexpr int kCalls = 200;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kCalls; ++i) {
                ttiom::ops::detail::qsa_attention(c.q, c.k, c.v, c.list_t, kScale, out, p);
            }
            tt::tt_metal::distributed::Finish(cq);
            const double us =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kCalls;
            check_out(c, out.to_vector<float>(), 4e-3, true);
            MESSAGE("decode-1, P = ", p, ": ", us, " us per call");
        }
    }
}
