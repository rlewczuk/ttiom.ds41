// SPDX-License-Identifier: Apache-2.0

// QSA/STAGE: Qwen's QSA stage (src/models/qwen4/dense/qsa.cpp) on the stage-test driver (support/driver.hpp), run
// directly (program.slots().qsa->run), fed golden attn.x and, through the driver's index_overrides, golden
// indexer.topk as the picks the list reads. Every point against golden per shape bucket (golden q/k points RoPE-
// permuted first, support/rope_permutation.hpp), the stage's own picks against golden's blocks as sets modulo ties of
// its own scores, and the set's state read back (support/qsa_state_io.hpp) against state/{R}: pooled keys, tail
// slots, K and V. Suite `stage`: s1 layer 3 in F2 (Rows32 [0, 64) + Score16 [64, 96) + Decode) and F1 (Chunk [0, 96)
// + Decode). Suite `full`: s1 at layers 3 and 39 in F1 and F2, layer 3 F1 at Precision{} (printed only, all finite),
// and the row-block scoring (B 64 < R at N 8 sets) against the whole-R one.
// Every number is printed with its c (bounds.hpp); no bound is loosened.

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>

#include "device_fixture.hpp"
#include "driver.hpp"
#include "models/qwen4/dense/program.hpp"
#include "models/qwen4/dense/qsa.hpp"
#include "models/qwen4/dense/qsa_state.hpp"
#include "models/qwen4/dense/qsa_tables.hpp"
#include "qsa_picks.hpp"
#include "qsa_state_io.hpp"
#include "rope_permutation.hpp"

namespace {

namespace q = ttiom::models::qwen4;
namespace t = ttiom::test::qwen4;
namespace td = ttiom::test::dense;
using ttiom::test::dense::device;

constexpr int kRot = 64;

// Compared by the driver, golden as it is.
const std::vector<std::string> kCompare = {"qsa.gate", "qsa.attn", "qsa.gated", "attn.y"};
// Captured, compared by the case with golden RoPE-permuted per head of `d`.
const std::vector<std::pair<std::string, int>> kPermuted = {
    {"qsa.q_normed", 256}, {"qsa.k_normed", 256}, {"qsa.q", 256}, {"indexer.qk", 128}, {"indexer.q_normed", 128}};

t::Fixture& fixture(std::vector<int> layers, std::optional<q::Precision> precision = std::nullopt, int sessions = 1) {
    return t::Fixture::get({.layers = std::move(layers), .precision = precision, .top = false, .sessions = sessions});
}

q::QsaState& state(t::Fixture& f) {
    auto* s = dynamic_cast<q::QsaState*>(f.recipe().session_state().qsa.get());
    REQUIRE(s != nullptr);
    return *s;
}

const t::Schedule& schedule(int i) {  // qwen4-fast's s1: 0 F1, 1 F2
    for (const t::Run& r : t::qwen4_fast().runs) {
        if (r.set == "s1") {
            return r.schedules.at(static_cast<std::size_t>(i));
        }
    }
    throw std::logic_error("qwen4-fast has no run of s1");
}

std::string_view shape_name(t::Shape s) {
    switch (s) {
        case t::Shape::Chunk: return "Chunk";
        case t::Shape::Rows32: return "Rows32";
        case t::Shape::Score16: return "Score16";
        case t::Shape::Decode: return "Decode";
    }
    return "?";
}

// The own picks and scores of one row (set 0: scores column j is block j).
struct OwnRow {
    std::int64_t position;
    std::vector<std::int32_t> picks;  // kQsaPicks lanes, −1 = skip_row
    std::vector<float> scores;
};

// A bucket's result: printed, and a miss fails the case when bounded.
void report(const std::string& line, bool miss, bool bounded) {
    const std::string mark = !miss ? "" : bounded ? "  MISS" : "  (over the bound; reported only)";
    MESSAGE((line + mark));
    if (bounded) {
        CHECK_FALSE(miss);
    }
}

// The own indexer.topk per bucket: own picks (set 0: base 0) against golden's blocks as sets modulo ties of the own
// scores (columns past a row's ⌊(p + 1)/4⌋ blocks −inf, ties within kTieTol); untied fraction ≤ untied_bound.
void check_own_topk(const t::Driver& d, const t::Schedule& s, const std::vector<OwnRow>& own, bool bounded) {
    const int layer = d.layer();
    std::vector<t::Shape> order;
    std::map<t::Shape, std::vector<const OwnRow*>> buckets;
    for (const OwnRow& r : own) {
        const t::Shape shape = s.shape_at(r.position);
        if (!buckets.contains(shape)) {
            order.push_back(shape);
        }
        buckets[shape].push_back(&r);
    }
    for (const t::Shape shape : order) {
        const std::vector<const OwnRow*>& rows = buckets[shape];
        const auto n = static_cast<std::int64_t>(rows.size());
        std::int64_t width = 1;
        for (const OwnRow* r : rows) {
            width = std::max(width, (r->position + 1) / 4);
        }
        td::HostTensor<std::int64_t> golden{.shape = {n, t::kQsaPicks}, .data = {}}, ours = golden;
        td::HostTensor<float> scores{.shape = {n, width}, .data = {}};
        for (const OwnRow* r : rows) {
            const t::HostTensor<std::int64_t> g = d.golden().index_rows(layer, "indexer.topk", r->position, 1);
            for (const std::int32_t b : t::golden_block_picks(g.data, 0)) {
                golden.data.push_back(b);
            }
            ours.data.insert(ours.data.end(), r->picks.begin(), r->picks.end());
            const std::int64_t visible = (r->position + 1) / 4;
            REQUIRE(static_cast<std::int64_t>(r->scores.size()) >= visible);
            for (std::int64_t j = 0; j < width; ++j) {
                scores.data.push_back(
                    j < visible ? r->scores[static_cast<std::size_t>(j)] : -std::numeric_limits<float>::infinity());
            }
        }
        const td::SetStats stats = td::compare_topk_sets(golden, ours, scores, td::kTieTol).stats();
        const t::Phase phase = shape == t::Shape::Decode ? t::Phase::Decode : t::Phase::Prefill;
        const auto c = phase == t::Phase::Prefill
                           ? d.report().sets(t::Mode::PerLayer, std::nullopt, layer, "indexer.topk")
                           : d.report().sets_decode_max(t::Mode::PerLayer, layer, "indexer.topk");
        const double fraction = static_cast<double>(stats.untied) / static_cast<double>(stats.rows);
        const double bound = t::untied_bound(d.report(), phase, layer, "indexer.topk");
        std::string line = d.report().set() + " L" + std::to_string(layer) + " own indexer.topk " +
                           std::string(shape_name(shape)) + " (" + std::to_string(stats.rows) + " rows): unequal " +
                           std::to_string(stats.unequal) + " untied " + std::to_string(stats.untied) + " fraction " +
                           std::to_string(fraction) + " gap " + std::to_string(stats.gap);
        line += c ? " | ceiling untied " + std::to_string(c->untied) + " of " + std::to_string(c->rows)
                  : std::string(" | ceiling —");
        line += " | bound " + std::to_string(bound);
        report(line, !(fraction <= bound), bounded);
    }
}

// The captured permuted points against golden permuted.
void check_permuted(
    const t::Driver& d, const t::Schedule& s, const std::map<std::string, t::Captured>& got, bool bounded) {
    for (const auto& [name, dim] : kPermuted) {
        const t::Captured& device = got.at(name);
        t::Captured want{.positions = device.positions, .values = {}, .width = device.width};
        for (const std::int64_t p : device.positions) {
            std::vector<float> row = d.golden().rows(d.layer(), name, p, 1).data;
            t::permute_rows(row, dim, kRot);
            want.values.insert(want.values.end(), row.begin(), row.end());
        }
        REQUIRE(want.values.size() == device.values.size());
        for (const t::BucketResult& b : t::compare_buckets(d.report(), s, d.layer(), name, device, want)) {
            report(b.line + " (golden permuted)", b.miss, bounded);
        }
    }
}

// The set's state at `end` read back: pooled keys [0, end/4) against indexer.keys, the valid tail slots printed, all
// against the floor ("ceiling —", no c for state points); at end 99 the tail slots 0–2 against indexer.qk's raw-key
// columns at 96–98. At 104: K and V per bucket against golden kv. Returns whether K/V were compared.
bool check_state(t::Driver& d, t::Fixture& f, const t::Schedule& s, std::int64_t end, bool bounded) {
    const int layer = d.layer();
    const t::Golden& g = d.golden();
    const t::QsaRows got = t::read_qsa_rows(state(f), q::qsa_index(f.recipe().args(), layer), 0, end);
    const std::string at = g.set() + " L" + std::to_string(layer) + " state at " + std::to_string(end) + ": ";
    const auto floor_check = [&](const std::string& what, std::span<const float> dev, std::span<const float> want) {
        const td::Metrics m = td::compare(dev, want);
        const std::optional<double> bound = t::point_bound("indexer.keys", 0);
        REQUIRE(bound.has_value());
        report(t::report_line(at + what, m, std::nullopt, bound), !(m.rel_l2 <= *bound) || !m.nonfinite_equal, bounded);
    };
    MESSAGE(at << "valid tail slots " << end % 4);
    const auto& states = g.state_at();
    if (std::find(states.begin(), states.end(), end) != states.end()) {
        const std::size_t n = got.pooled.size();
        const std::vector<float> keys = g.state(end, layer, "indexer.keys").data;
        REQUIRE(keys.size() >= n);
        floor_check(
            "pooled keys [0, " + std::to_string(end / 4) + ") (indexer.keys)", got.pooled, std::span(keys).first(n));
    }
    if (end % 4 != 0) {
        const auto slots = static_cast<std::size_t>(end % 4);
        const t::HostTensor<float> qk =
            g.rows(layer, "indexer.qk", end - static_cast<std::int64_t>(slots), static_cast<std::int64_t>(slots));
        std::vector<float> raw;
        for (std::size_t j = 0; j < slots; ++j) {
            const auto row = qk.data.begin() + static_cast<std::ptrdiff_t>(j * 640);
            raw.insert(raw.end(), row + 512, row + 640);
        }
        floor_check(
            "tail slots 0–" + std::to_string(slots - 1) + " (indexer.qk raw-key columns)",
            std::span(got.tail).first(raw.size()),
            raw);
    }
    if (end != 104) {
        return false;
    }
    for (const auto& [name, dev] : {std::pair{"qsa.k", &got.k}, std::pair{"qsa.v", &got.v}}) {
        t::Captured device{.positions = {}, .values = *dev, .width = 512};
        for (std::int64_t p = 0; p < end; ++p) {
            device.positions.push_back(p);
        }
        t::Captured want{.positions = device.positions, .values = g.kv(layer, name, 0, end).data, .width = 512};
        for (const t::BucketResult& b : t::compare_buckets(d.report(), s, layer, name, device, want)) {
            report(at + b.line + " (read back from the set)", b.miss, bounded);
        }
    }
    return true;
}

// What a case captured: every point (Driver::run's) and the own rows.
struct CaseResult {
    std::map<std::string, t::Captured> got;
    std::vector<OwnRow> own;
};

// s1 at `layer` on schedule `s` in set 0, golden picks fed: every point, the own top-k, the state at the step ends of
// `state_ends`. bounded false: every number printed, every captured value finite.
CaseResult qsa_case(
    t::Fixture& f, int layer, const t::Schedule& s, const std::vector<std::int64_t>& state_ends, bool bounded) {
    t::Driver d(f, "s1", layer);
    q::QsaState& st = state(f);
    const std::int64_t S = st.S();
    d.index_overrides.push_back(
        {.point = q::kQsaOwnPicks,
         .layer = layer,
         .rows = [&](const ttiom::dense::Step& step, std::span<const std::int64_t> positions) {
             const std::vector<int> sets(step.sessions.begin(), step.sessions.end());
             return t::golden_picks(d.golden(), layer, positions, sets, S);
         }});
    std::vector<OwnRow> own;
    std::vector<std::int64_t> checked;
    bool kv = false;
    const auto call = [&](t::StepContext& c) {
        q::Buffers& b = c.program.buffers();
        c.write(b.attn_x, "attn.x");
        c.write(b.attn_x32, "attn.x");
        d.eager().probe(q::kQsaOwnPicks, layer);
        d.eager().probe(q::kQsaOwnScores, layer);
        c.program.slots().qsa->run(layer);
        c.point("attn.y", b.attn_y);
        const std::span<const std::int32_t> picks = d.eager().probed_indices(q::kQsaOwnPicks, layer);
        const std::span<const float> scores = d.eager().probed(q::kQsaOwnScores, layer);
        REQUIRE(picks.size() == static_cast<std::size_t>(c.rows) * t::kQsaPicks);
        REQUIRE(scores.size() % static_cast<std::size_t>(c.rows) == 0);
        const std::size_t w = scores.size() / static_cast<std::size_t>(c.rows);
        for (int r = 0; r < c.rows; ++r) {
            const auto i = static_cast<std::size_t>(r);
            own.push_back(
                {.position = c.first + r,
                 .picks =
                     {picks.begin() + static_cast<std::ptrdiff_t>(i * t::kQsaPicks),
                      picks.begin() + static_cast<std::ptrdiff_t>((i + 1) * t::kQsaPicks)},
                 .scores = {
                     scores.begin() + static_cast<std::ptrdiff_t>(i * w),
                     scores.begin() + static_cast<std::ptrdiff_t>((i + 1) * w)}});
        }
        const std::int64_t end = c.first + c.rows;
        if (std::find(state_ends.begin(), state_ends.end(), end) != state_ends.end()) {
            kv = check_state(d, f, s, end, bounded) || kv;
            checked.push_back(end);
        }
    };
    std::vector<std::string> capture;
    for (const auto& [name, dim] : kPermuted) {
        capture.push_back(name);
    }
    if (!bounded) {
        capture.insert(capture.end(), kCompare.begin(), kCompare.end());
    }
    const auto got = d.run(s, bounded ? kCompare : std::vector<std::string>{}, call, capture);
    CHECK(checked == state_ends);
    CHECK(kv);
    check_permuted(d, s, got, bounded);
    check_own_topk(d, s, own, bounded);
    if (bounded) {
        t::expect_compared(d, got, s, kCompare);
        t::expect_compared(d, got, s, capture);  // the permuted points, captured at every position
    } else {
        for (const std::string& name : kCompare) {
            const t::Captured& dev = got.at(name);
            t::Captured want{.positions = dev.positions, .values = {}, .width = dev.width};
            for (const std::int64_t p : dev.positions) {
                const std::vector<float> row = d.golden().rows(layer, name, p, 1).data;
                want.values.insert(want.values.end(), row.begin(), row.end());
            }
            for (const t::BucketResult& b : t::compare_buckets(d.report(), s, layer, name, dev, want)) {
                report(b.line, b.miss, false);
            }
        }
        for (const auto& [name, c] : got) {
            CAPTURE(name);
            CHECK(std::all_of(c.values.begin(), c.values.end(), [](float v) { return std::isfinite(v); }));
        }
    }
    return {.got = got, .own = std::move(own)};
}

}  // namespace

TEST_SUITE("stage") {
    TEST_CASE("qsa: s1 layer 3 F2, golden picks fed: every point, own top-k, state at 64, 96, 99, 104") {
        qsa_case(fixture({3}), 3, schedule(1), {64, 96, 99, 104}, true);
    }

    TEST_CASE(
        "qsa: s1 layer 3 F1 (the R 512 chunk shape), golden picks fed: every point, own top-k, state at 96, 99, "
        "104") {
        qsa_case(fixture({3}), 3, schedule(0), {96, 99, 104}, true);
    }
}  // TEST_SUITE

TEST_SUITE("full") {
    TEST_CASE("qsa: s1 layers 3 and 39, F1 and F2, golden picks fed: every point, own top-k, states") {
        t::Fixture& f = fixture({3, 39});
        for (const int layer : {3, 39}) {
            MESSAGE("s1 L" << layer << " F1: Chunk [0, 96) + Decode");
            qsa_case(f, layer, schedule(0), {96, 99, 104}, true);
            MESSAGE("s1 L" << layer << " F2: Rows32 [0, 64) + Score16 [64, 96) + Decode");
            qsa_case(f, layer, schedule(1), {64, 96, 99, 104}, true);
        }
    }

    // QSA/STAGE review R1-3 and R2-1: at N 8 sets (S 131,072) the chunk shape scores in blocks of 64 rows
    // (qsa_score_rows), the path a multi-Session prefill takes, and F1's chunk rows 64–95 fall in block 1; set 0 then
    // holds what N 1's does, so every point and the own picks equal the whole-R run's (B = R at N 1).
    TEST_CASE("qsa: row-block scoring (B < R): s1 layer 3 F1 at N 8 sets against N 1, bitwise, rows in block 1") {
        constexpr int kSets = 8;
        t::Fixture& one = fixture({3});
        t::Fixture& many = fixture({3}, std::nullopt, kSets);
        const auto T = [&](t::Fixture& f) { return static_cast<std::uint64_t>(state(f).pooled(0).logical_shape()[2]); };
        REQUIRE(state(many).sets() == kSets);
        const std::uint32_t whole_rows = q::qsa_score_rows(t::kChunkR, T(one));
        const std::uint32_t B = q::qsa_score_rows(t::kChunkR, T(many));
        REQUIRE(whole_rows == t::kChunkR);
        MESSAGE("s1 L3 F1 at N 1: B " << whole_rows << "; at N " << kSets << ": B " << B);
        const t::Schedule& s = schedule(0);
        const CaseResult whole = qsa_case(one, 3, s, {96, 99, 104}, true);
        const CaseResult blocks = qsa_case(many, 3, s, {96, 99, 104}, true);
        // The chunk's valid rows (one chunk step from from_state): some must lie at or past B, in block ≥ 1.
        std::int64_t chunk_rows = 0;
        for (const OwnRow& r : whole.own) {
            chunk_rows += s.shape_at(r.position) == t::Shape::Chunk ? 1 : 0;
        }
        CAPTURE(chunk_rows);
        REQUIRE(chunk_rows <= t::kChunkR);
        REQUIRE(chunk_rows > static_cast<std::int64_t>(B));
        REQUIRE(blocks.own.size() == whole.own.size());
        for (std::size_t i = 0; i < whole.own.size(); ++i) {
            CAPTURE(whole.own[i].position);
            CHECK(blocks.own[i].position == whole.own[i].position);
            CHECK(blocks.own[i].picks == whole.own[i].picks);
        }
        REQUIRE(blocks.got.size() == whole.got.size());
        for (const auto& [name, w] : whole.got) {
            CAPTURE(name);
            const t::Captured& b = blocks.got.at(name);
            CHECK(b.positions == w.positions);
            const td::Metrics m = td::compare(b.values, w.values);
            MESSAGE("s1 L3 F1 " << name << ": N " << kSets << " (row blocks) against N 1: max_abs " << m.max_abs);
            CHECK(b.values == w.values);
        }
    }

    TEST_CASE("qsa: s1 layer 3 F1 at Precision{} (bf16 activations): printed only, every value finite") {
        qsa_case(fixture({3}, q::Precision{}), 3, schedule(0), {96, 99, 104}, false);
    }
}  // TEST_SUITE
