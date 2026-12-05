// SPDX-License-Identifier: Apache-2.0

// qsa_attention's tests. host: the partition (src/ops/qsa_attention/partition.hpp): every unit once, a row's plan
// independent of R, its index and the other rows, the decode spread, the merge cores and the pool depth, the
// prefill load printed; the fp64 reference and the list builder (qsa_attention_reference.hpp) against hand values.
// device: ttiom::ops::qsa_attention through its header (and detail:: for P) against qsa_reference on q as uploaded
// and K/V as read back; long: the q × K/V dtype pairs, and P's decode-1 timing.

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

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

// Every core's units, by (row, head) in the order the cores run them; checks each core's run order (ascending
// slots) on the way.
std::vector<std::vector<QsaUnit>> units_by_row_head(const QsaPartition& p, const Ids& n) {
    std::vector<std::vector<QsaUnit>> by(std::size_t{p.rows} * 2);
    for (std::uint32_t c = 0; c < p.cores; ++c) {
        std::int64_t last = -1;
        for (const QsaUnit& u : qsa_core_units(p, c, n)) {
            const std::int64_t s = (std::int64_t{u.row} * p.slots_per_row) + (2 * u.piece) + u.head;
            CHECK(s > last);
            CHECK(p.slot_core(static_cast<std::uint32_t>(s)) == c);
            last = s;
            by[(std::size_t{u.row} * 2) + u.head].push_back(u);
        }
    }
    return by;
}

// Every valid unit exactly once, nothing past ⌈n / P⌉, each (row, head)'s pieces those of qsa_row_pieces.
void check_every_unit_once(const QsaPartition& p, const Ids& n, const std::vector<std::vector<QsaUnit>>& by) {
    for (std::uint32_t r = 0; r < p.rows; ++r) {
        const std::vector<QsaPiece> want = qsa_row_pieces(n[r], p.piece_entries);
        for (std::uint32_t g = 0; g < 2; ++g) {
            std::vector<QsaUnit> got = by[(std::size_t{r} * 2) + g];
            std::sort(got.begin(), got.end(), [](const QsaUnit& a, const QsaUnit& b) { return a.piece < b.piece; });
            bool ok = got.size() == want.size();
            for (std::size_t j = 0; ok && j < got.size(); ++j) {
                ok = got[j].row == r && got[j].head == g && got[j].piece == j && got[j].entries == want[j];
            }
            if (!ok) {
                CAPTURE(r);
                CAPTURE(g);
                CAPTURE(n[r]);
                FAIL_CHECK("a (row, KV head)'s units are not its pieces, each once");
            }
        }
    }
}

// Row r's plan: its units per head in merge order (ascending piece), with their entries.
std::vector<QsaUnit> row_plan(const std::vector<std::vector<QsaUnit>>& by, std::uint32_t r) {
    std::vector<QsaUnit> plan;
    for (std::uint32_t g = 0; g < 2; ++g) {
        std::vector<QsaUnit> units = by[(std::size_t{r} * 2) + g];
        std::sort(units.begin(), units.end(), [](const QsaUnit& a, const QsaUnit& b) { return a.piece < b.piece; });
        for (QsaUnit u : units) {
            u.row = 0;  // compared across row indices
            plan.push_back(u);
        }
    }
    return plan;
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

    TEST_CASE("partition: every unit once, a row's plan the same for any R, row index and neighbours") {
        std::mt19937 rng(7);
        std::uniform_int_distribution<std::uint32_t> any_n(0, kFullRow);
        for (const std::uint32_t p : {32U, 64U}) {
            for (const std::uint32_t n_row : {kFullRow, 33U}) {
                std::vector<QsaUnit> first_plan;
                for (const std::uint32_t rows : {32U, 64U, 2048U}) {
                    const QsaPartition part = qsa_partition(rows, kListLen, p, kGridX, kGridY);
                    CHECK(part.slots_per_row == 2 * ceil_div(kListLen, p));
                    CHECK(part.cores == 110);
                    for (const std::uint32_t r : {0U, 17U, rows - 1}) {
                        for (const int mix : {0, 1, 2}) {
                            CAPTURE(p);
                            CAPTURE(n_row);
                            CAPTURE(rows);
                            CAPTURE(r);
                            CAPTURE(mix);
                            Ids n(rows);
                            for (std::uint32_t& x : n) {
                                x = mix == 0 ? 0 : mix == 1 ? kFullRow : any_n(rng);
                            }
                            n[r] = n_row;
                            const auto by = units_by_row_head(part, n);
                            check_every_unit_once(part, n, by);
                            const std::vector<QsaUnit> plan = row_plan(by, r);
                            CHECK(plan.size() == 2 * std::size_t{ceil_div(n_row, p)});
                            if (first_plan.empty()) {
                                first_plan = plan;
                            }
                            CHECK(plan == first_plan);
                        }
                    }
                }
            }
        }
    }

    TEST_CASE("partition: a lone decode row spreads over distinct cores") {
        for (const std::uint32_t p : {32U, 64U}) {
            for (const std::uint32_t r : {0U, 17U, 31U}) {
                CAPTURE(p);
                CAPTURE(r);
                const QsaPartition part = qsa_partition(32, kListLen, p, kGridX, kGridY);
                Ids n(32, 0);
                n[r] = kFullRow;
                std::set<std::uint32_t> busy;
                std::size_t units = 0;
                for (std::uint32_t c = 0; c < part.cores; ++c) {
                    const std::size_t here = qsa_core_units(part, c, n).size();
                    units += here;
                    if (here > 0) {
                        busy.insert(c);
                    }
                }
                CHECK(units == 2 * std::size_t{ceil_div(kFullRow, p)});
                CHECK(busy.size() == std::min<std::size_t>(units, part.cores));
                CHECK(busy.size() == (p == 32 ? 110 : 66));  // 130 units on 110 cores; 66 units
                CHECK(part.merge_core(r, 0) == (2 * r) % part.cores);
                CHECK(part.merge_core(r, 1) == ((2 * r) + 1) % part.cores);
                CHECK(part.pool_depth() == (p == 32 ? 3 : 2));  // 2J = 130 or 66 on 110 cores
            }
        }
    }

    TEST_CASE("partition: the 2R merges on min(2R, C) distinct cores, the pool depth") {
        for (const std::uint32_t rows : {32U, 2048U}) {
            const QsaPartition part = qsa_partition(rows, kListLen, 64, kGridX, kGridY);
            std::vector<std::size_t> merges(part.cores, 0);
            for (std::uint32_t r = 0; r < rows; ++r) {
                for (std::uint32_t g = 0; g < 2; ++g) {
                    ++merges[part.merge_core(r, g)];
                }
            }
            CAPTURE(rows);
            CHECK(static_cast<std::size_t>(std::count_if(merges.begin(), merges.end(), [](std::size_t m) {
                      return m > 0;
                  })) == std::min<std::size_t>(2 * std::size_t{rows}, part.cores));
            CHECK(*std::max_element(merges.begin(), merges.end()) == ceil_div(2 * rows, part.cores));
        }
        // Q = ⌈2J / C⌉ + 1: J = 1 on 64 cores; L = 100,000 at P = 64 (2J = 3,126) on 110.
        CHECK(qsa_partition(32, 32, 32, kGridX, kGridY).pool_depth() == 2);
        CHECK(qsa_partition(32, 100000, 64, kGridX, kGridY).pool_depth() == 30);
    }

    TEST_CASE("partition: prefill units per core (printed for DEVICE and BENCH)") {
        // A 2,048-row chunk at positions 0 .. 2,047 and 6,144 .. 8,191 (the last chunk of an 8k prompt), K = 512.
        for (const std::uint32_t first_pos : {0U, 6144U}) {
            const Ids list = qsa_list(causal_lists(first_pos + 1, 2048, first_pos, 0, 512), kListLen);
            const Ids n = n_of(list, kListLen);
            for (const std::uint32_t p : {32U, 64U}) {
                const QsaPartition part = qsa_partition(2048, kListLen, p, kGridX, kGridY);
                std::size_t max = 0;
                std::size_t total = 0;
                for (std::uint32_t c = 0; c < part.cores; ++c) {
                    const std::size_t here = qsa_core_units(part, c, n).size();
                    max = std::max(max, here);
                    total += here;
                }
                std::size_t want = 0;
                for (const std::uint32_t x : n) {
                    want += 2 * std::size_t{ceil_div(x, p)};
                }
                CHECK(total == want);
                MESSAGE(
                    "prefill R = 2048 from position ",
                    first_pos,
                    ", P = ",
                    p,
                    ": valid units per core max ",
                    max,
                    ", mean ",
                    static_cast<double>(total) / part.cores,
                    "; slots per core ",
                    ceil_div(part.slots(), part.cores),
                    ", ",
                    part.slots() - total,
                    " idle slots");
            }
        }
    }

    TEST_CASE("partition: invalid inputs throw, naming the value") {
        auto part = [](std::uint32_t r, std::uint32_t l, std::uint32_t p, std::uint32_t gx, std::uint32_t gy) {
            return thrown([&] { qsa_partition(r, l, p, gx, gy); });
        };
        CHECK(part(0, kListLen, 32, kGridX, kGridY).find("R = 0") != std::string::npos);
        CHECK(part(16, kListLen, 32, kGridX, kGridY).find("R = 16") != std::string::npos);
        CHECK(part(33, kListLen, 32, kGridX, kGridY).find("R = 33") != std::string::npos);
        CHECK(part(32, 0, 32, kGridX, kGridY).find("L = 0") != std::string::npos);
        CHECK(part(32, kListLen, 0, kGridX, kGridY).find("P = 0") != std::string::npos);
        CHECK(part(32, kListLen, 32, 0, kGridY).find("grid 0 x 10") != std::string::npos);
        CHECK(part(32, kListLen, 32, kGridX, 0).find("grid 11 x 0") != std::string::npos);
        // R·2J = 65,536 · 131,072 = 2³³ slots.
        CHECK(part(65536, 65536, 1, kGridX, kGridY).find("u32 slot index") != std::string::npos);
        CHECK_NOTHROW(qsa_partition(32, 1, 1, 1, 1));
        CHECK(qsa_partition(32, 1, 1, 1, 1).cores == 1);

        const QsaPartition p = qsa_partition(32, kListLen, 32, kGridX, kGridY);
        const Ids n(32, 0);
        CHECK(thrown([&] { qsa_core_units(p, 0, Ids(31, 0)); }).find("31 n values") != std::string::npos);
        CHECK(thrown([&] { qsa_core_units(p, 110, n); }).find("core 110") != std::string::npos);
        Ids over(32, 0);
        over[3] = kListLen + 1;
        CHECK(thrown([&] { qsa_core_units(p, 0, over); }).find("n = 2053") != std::string::npos);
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
};

Case make_case(
    std::uint32_t rows,
    std::uint32_t seq,
    const Ids& list,
    std::uint32_t list_len,
    DataType q_dtype,
    DataType kv_dtype,
    std::uint32_t seed) {
    Case c;
    c.rows = rows;
    c.units = 1;
    c.seq = seq;
    c.list_len = list_len;
    c.q_dtype = q_dtype;
    c.kv_dtype = kv_dtype;
    c.list = list;
    std::vector<float> q(std::size_t{kQHeads} * rows * kHeadDim);
    std::vector<float> k(std::size_t{kKvHeads} * seq * kHeadDim), v(k.size());
    fill(seed, q, -1.0F, 1.0F, q_dtype == DataType::BFLOAT16);
    fill(seed + 1, k, -1.0F, 1.0F, true);
    fill(seed + 2, v, -1.0F, 1.0F, true);
    c.q = ttnn::Tensor::from_vector(
        q, spec(q_dtype, Layout::TILE, {1, static_cast<std::uint32_t>(kQHeads), rows, kHeadDim}), &device());
    const auto kv_spec = spec(kv_dtype, Layout::TILE, {1, static_cast<std::uint32_t>(kKvHeads), seq, kHeadDim});
    c.k = ttnn::Tensor::from_vector(k, kv_spec, &device());
    c.v = ttnn::Tensor::from_vector(v, kv_spec, &device());
    c.list_t =
        ttnn::Tensor::from_vector(list, spec(DataType::UINT32, Layout::ROW_MAJOR, {1, 1, rows, list_len}), &device());
    c.qv = c.q.to_vector<float>();
    c.kv = c.k.to_vector<float>();
    c.vv = c.v.to_vector<float>();
    return c;
}

ttnn::Tensor filled_out(const Case& c, float value = 7.0F) {
    return ttnn::Tensor::from_vector(
        std::vector<float>(std::size_t{c.rows} * kOutWidth, value),
        spec(c.q_dtype, Layout::TILE, {1, 1, c.rows, static_cast<std::uint32_t>(kOutWidth)}),
        &device());
}

std::vector<double> reference(const Case& c) {
    const std::vector<double> q(c.qv.begin(), c.qv.end()), k(c.kv.begin(), c.kv.end()), v(c.vv.begin(), c.vv.end());
    std::vector<double> want(std::size_t{c.rows} * kOutWidth);
    qsa_reference(
        static_cast<int>(c.rows),
        static_cast<int>(c.units),
        static_cast<int>(c.seq),
        static_cast<int>(c.list_len),
        q,
        k,
        v,
        c.list,
        kScale,
        want);
    return want;
}

// Checks out against the reference: every valid row within bound, n = 1 rows bitwise their V row (bits_n1), n = 0
// rows +0; returns the worst valid row's rel L2.
double check_out(const Case& c, std::span<const float> got, double bound, bool bits_n1) {
    const std::vector<double> want = reference(c);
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
                    const float vv = c.vv[(((static_cast<std::size_t>(h / 8) * c.seq) + e) * kHeadDim) + d];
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

    TEST_CASE("qsa_attention: several chunks in one piece, entries off the runs of 4 (P = 4,096)") {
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
        ttiom::ops::detail::qsa_attention(c.q, c.k, c.v, c.list_t, kScale, out, 4096);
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
}

// ---------------------------------------------------------------------------------------------------------------
// long: opt-in device cases.

TEST_SUITE("long") {
    TEST_CASE("qsa_attention: dtypes") {
        // The default case's inputs in the four q × K/V dtype pairs (bounds: bf16 q 4e-3, fp32 q 1e-3), and bf16 q
        // with q, list and out in L1 bitwise equal to the DRAM call.
        constexpr std::uint32_t kSeq = 8192, kLen = 2052;
        const Ids list = region_list(default_n(), kSeq, kLen, 31);
        for (const DataType qd : {DataType::BFLOAT16, DataType::FLOAT32}) {
            for (const DataType kvd : {DataType::BFLOAT8_B, DataType::BFLOAT16}) {
                const bool q32 = qd == DataType::FLOAT32;
                CAPTURE(q32);
                CAPTURE(kvd == DataType::BFLOAT16);
                Case c = make_case(32, kSeq, list, kLen, qd, kvd, 13);
                const ttnn::Tensor out = filled_out(c);
                ttiom::ops::qsa_attention(c.q, c.k, c.v, c.list_t, kScale, out);
                const auto got = out.to_vector<float>();
                const std::string pair = std::string("q ") + (q32 ? "fp32" : "bf16") + ", K/V " +
                                         (kvd == DataType::BFLOAT16 ? "bf16" : "bfp8_b");
                MESSAGE(pair, ": worst row rel L2 ", check_out(c, got, q32 ? 1e-3 : 4e-3, !q32));
                if (!q32 && kvd == DataType::BFLOAT8_B) {
                    const ttnn::Tensor q1 = ttnn::Tensor::from_vector(
                        c.qv,
                        spec(qd, Layout::TILE, {1, static_cast<std::uint32_t>(kQHeads), 32, kHeadDim}, true),
                        &device());
                    const ttnn::Tensor l1 = ttnn::Tensor::from_vector(
                        list, spec(DataType::UINT32, Layout::ROW_MAJOR, {1, 1, 32, kLen}, true), &device());
                    const ttnn::Tensor o1 = ttnn::Tensor::from_vector(
                        std::vector<float>(std::size_t{32} * kOutWidth, 7.0F),
                        spec(qd, Layout::TILE, {1, 1, 32, static_cast<std::uint32_t>(kOutWidth)}, true),
                        &device());
                    ttiom::ops::qsa_attention(q1, c.k, c.v, l1, kScale, o1);
                    const auto got1 = o1.to_vector<float>();
                    std::size_t diff = 0;
                    for (std::size_t i = 0; i < got.size(); ++i) {
                        diff += static_cast<std::size_t>(bits_of(got[i]) != bits_of(got1[i]));
                    }
                    CHECK(diff == 0);
                }
            }
        }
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
        for (const std::uint32_t p : {32U, 64U, 128U, 256U, 512U}) {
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
