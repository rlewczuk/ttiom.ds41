// SPDX-License-Identifier: Apache-2.0

// 007-QWEN4-35B/QWEN-STACK/RUNTIME/LAYERS: Qwen's per-layer and free drivers over the 40-layer LayerStack
// (support/layer_drivers.hpp), QWEN-GOLDEN's qwen4-fast and qwen4-full run through them.
// Suite `host`: the drivers' host pieces (step plans, golden pick weights, set comparison, the worst table) on
// synthetic inputs and golden-tiny's ceiling report.
// Suites `fast`, `fast_kv_bf16`, `fast_fp32_none`: qwen4-fast's two per-layer Runs, Routed Experts zeroed (golden
// routed.out fed), at the defaults, qwen4.kv_format bf16 and qwen4.fp32 ""; the last also the "differs" case.
// Suite `full`: qwen4-full's five Runs with real Routed Experts (an MXFP4 MoeStep).
// Each device suite is one case: one 40-layer open shared by the entry's Runs. Reported only, not bounded (user, LAYERS
// rounds 1-3): the own router.picks and indexer.topk untied fractions in per-layer runs (near-ties flip on the
// device's own inputs). The free mean KL is bounded on max(c, h), h the same Coded Pack's host reference (FREE-KL-GAP;
// c has no MXFP4 Routed Experts). Every float point, the free confident top-1 and the precision and format checks keep
// their bounds. Every number is printed beside its c and bound; no bound is loosened (a miss fails the case and is
// reported).

#include <doctest/doctest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <tt-metalium/experimental/allocation_context.hpp>
#include <tt-metalium/experimental/trace_allocation_tracker.hpp>

#include "dense/testing.hpp"
#include "dense/trace.hpp"
#include "device_fixture.hpp"
#include "layer_drivers.hpp"
#include "models/qwen4/dense/kv_io.hpp"
#include "models/qwen4/dense/session_state.hpp"
#include "models/qwen4/fp32.hpp"
#include "transients.hpp"
#include "ttiom/dense/device.hpp"

namespace {

namespace t = ttiom::test::qwen4;
namespace q = ttiom::models::qwen4;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::test::dense::device;

// ---- host

std::vector<std::int32_t> ids(std::int64_t n) {
    std::vector<std::int32_t> v(static_cast<std::size_t>(n));
    std::iota(v.begin(), v.end(), 1'000);
    return v;
}

struct Want {
    t::Shape shape;
    Mode mode;
    std::int64_t start, rows;
    Logits logits;
};

void check_plan(const std::vector<t::PlanStep>& got, const std::vector<Want>& want, std::span<const std::int32_t> v) {
    REQUIRE(got.size() == want.size());
    for (std::size_t i = 0; i < got.size(); ++i) {
        CAPTURE(i);
        const t::PlanStep& g = got[i];
        CHECK(g.shape == want[i].shape);
        CHECK(g.step.mode == want[i].mode);
        CHECK(g.step.start_pos == want[i].start);
        CHECK(static_cast<std::int64_t>(g.step.tokens.size()) == want[i].rows);
        CHECK(g.step.logits == want[i].logits);
        CHECK(g.step.tokens.data() == v.data() + want[i].start);  // the ids at the step's positions
        CHECK(g.step.positions.empty());
    }
}

std::vector<Want> decodes(std::int64_t from, int n) {
    std::vector<Want> out;
    for (int i = 0; i < n; ++i) {
        out.push_back({t::Shape::Decode, Mode::Decode, from + i, 1, Logits::Last});
    }
    return out;
}

std::vector<Want> operator+(std::vector<Want> a, const std::vector<Want>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

const t::CeilingReport& tiny_report() {
    static const t::CeilingReport r = t::CeilingReport::open("tiny", TTIOM_QWEN4_GOLDEN_TINY);
    return r;
}

// ---- device

// The fast layers' out after s1's first Chunk step [0, 96) on Session 0 from empty, nothing fed.
std::map<int, std::vector<float>> first_chunk_out(t::LayersStack& ls) {
    const t::Golden g = t::Golden::open("s1");
    ls.start_at(g, 0);
    ls.picks().feed(nullptr, {});
    const t::Schedule s{0, {{t::Shape::Chunk, 0, 96}}};
    const std::vector<t::PlanStep> steps = t::to_steps(g.tokens(), g.n_tokens(), s, 2'048);
    REQUIRE(steps.size() == 1);
    const std::vector<int> layers = t::qwen4_fast().runs.front().layers;
    ttiom::dense::EagerMode& m = ls.eager();
    m.clear();
    for (const int L : layers) {
        m.probe("out", L);
    }
    ls.stack().run(steps.front().step);
    std::map<int, std::vector<float>> out;
    for (const int L : layers) {
        const std::span<const float> v = m.probed("out", L);
        out[L].assign(v.begin(), v.end());
    }
    m.clear();
    return out;
}

void report(const std::string& entry, const std::vector<std::string>& misses, const t::WorstTable& worst) {
    std::cout << entry << " worst ratio number / bound per kind:\n" << worst.str() << std::flush;
    std::string all;
    for (const std::string& m : misses) {
        all += "\n  " + m;
    }
    CHECK_MESSAGE(misses.empty(), entry << ": bounds missed (no bound is loosened; QWEN-GOLDEN owns them):" << all);
}

// qwen4-fast's per-layer Runs on the stack, its precision and KV format checked.
void fast_entry(const std::string& entry, t::LayersStack& stack, const std::string& precision, std::uint32_t format) {
    CHECK(stack.recipe().precision().str() == precision);
    CHECK(stack.recipe().session_state().kv_io().format() == format);
    std::vector<std::string> misses;
    t::WorstTable worst;
    for (const t::Run& run : t::qwen4_fast().runs) {
        REQUIRE(run.mode == t::Mode::PerLayer);
        const t::PerLayerResult r = t::per_layer(stack, run);
        CHECK_FALSE(r.buckets.empty());
        CHECK_FALSE(r.sets.empty());
        misses.insert(misses.end(), r.misses.begin(), r.misses.end());
        worst.merge(r.worst);
    }
    report(entry, misses, worst);
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("to_steps: DeepSeek's rule over qwen4-fast's schedules") {
        const std::vector<std::int32_t> s1 = ids(104), l1 = ids(2'568);
        const t::Run& fs1 = t::qwen4_fast().runs.at(0);
        const t::Run& fl1 = t::qwen4_fast().runs.at(1);
        REQUIRE(fs1.set == "s1");
        REQUIRE(fl1.set == "l1");
        check_plan(
            t::to_steps(s1, 96, fs1.schedules.at(0), 2'048),
            std::vector<Want>{{t::Shape::Chunk, Mode::Prefill, 0, 96, Logits::Last}} + decodes(96, 8),
            s1);
        check_plan(
            t::to_steps(s1, 96, fs1.schedules.at(1), 2'048),
            std::vector<Want>{
                {t::Shape::Rows32, Mode::Prefill, 0, 32, Logits::None},
                {t::Shape::Rows32, Mode::Prefill, 32, 32, Logits::None},
                {t::Shape::Score16, Mode::Score, 64, 16, Logits::All},
                {t::Shape::Score16, Mode::Score, 80, 16, Logits::All}} +
                decodes(96, 8),
            s1);
        check_plan(
            t::to_steps(l1, 2'560, fl1.schedules.at(0), 2'048),
            std::vector<Want>{{t::Shape::Chunk, Mode::Prefill, 2'048, 512, Logits::Last}} + decodes(2'560, 8),
            l1);
        // A chunk of 256 cuts l1's [2,048, 2,560) in two; only the second reaches the last prompt position.
        check_plan(
            t::to_steps(l1, 2'560, fl1.schedules.at(0), 256),
            std::vector<Want>{
                {t::Shape::Chunk, Mode::Prefill, 2'048, 256, Logits::None},
                {t::Shape::Chunk, Mode::Prefill, 2'304, 256, Logits::Last}} +
                decodes(2'560, 8),
            l1);
        CHECK_THROWS_AS(t::to_steps(ids(100), 96, fs1.schedules.at(0), 2'048), std::out_of_range);
    }

    TEST_CASE("free_steps: chunks to the first report position, then Rows32 with Logits::All, then the decodes") {
        const std::vector<std::int32_t> s1 = ids(104), l1 = ids(2'568);
        const t::Schedule fs1 = t::qwen4_full().runs.at(3).schedules.at(0);
        const t::Schedule fl1 = t::qwen4_full().runs.at(4).schedules.at(0);
        REQUIRE(t::qwen4_full().runs.at(3).mode == t::Mode::Free);
        REQUIRE(t::qwen4_full().runs.at(4).set == "l1");
        check_plan(
            t::free_steps(s1, 96, fs1, 0, 2'048),
            std::vector<Want>{
                {t::Shape::Rows32, Mode::Prefill, 0, 32, Logits::All},
                {t::Shape::Rows32, Mode::Prefill, 32, 32, Logits::All},
                {t::Shape::Rows32, Mode::Prefill, 64, 32, Logits::All}} +
                decodes(96, 8),
            s1);
        check_plan(
            t::free_steps(l1, 2'560, fl1, 2'496, 2'048),
            std::vector<Want>{
                {t::Shape::Chunk, Mode::Prefill, 0, 2'048, Logits::None},
                {t::Shape::Chunk, Mode::Prefill, 2'048, 448, Logits::None},
                {t::Shape::Rows32, Mode::Prefill, 2'496, 32, Logits::All},
                {t::Shape::Rows32, Mode::Prefill, 2'528, 32, Logits::All}} +
                decodes(2'560, 8),
            l1);
        // A first position off the 32-row grid: the last Rows32 step is short.
        check_plan(
            t::free_steps(s1, 96, fs1, 50, 2'048),
            std::vector<Want>{
                {t::Shape::Chunk, Mode::Prefill, 0, 50, Logits::None},
                {t::Shape::Rows32, Mode::Prefill, 50, 32, Logits::All},
                {t::Shape::Rows32, Mode::Prefill, 82, 14, Logits::All}} +
                decodes(96, 8),
            s1);
        CHECK_THROWS_AS(t::free_steps(s1, 96, fs1, 97, 2'048), std::invalid_argument);
        CHECK_THROWS_AS(t::free_steps(s1, 96, fs1, -1, 2'048), std::invalid_argument);
    }

    TEST_CASE("golden_pick_weights: the own probabilities at the picks, renormalized") {
        const std::vector<float> probs = {0.1F, 0.2F, 0.3F, 0.4F};
        const std::vector<float> w = t::golden_pick_weights(probs, std::vector<std::int32_t>{3, 1});
        REQUIRE(w.size() == 2);
        CHECK(w[0] == doctest::Approx(0.4 / 0.6).epsilon(1e-6));
        CHECK(w[1] == doctest::Approx(0.2 / 0.6).epsilon(1e-6));
        CHECK(w[0] + w[1] == doctest::Approx(1.0).epsilon(1e-6));
        CHECK_THROWS_AS(t::golden_pick_weights(probs, std::vector<std::int32_t>{4}), std::invalid_argument);
        CHECK_THROWS_AS(t::golden_pick_weights(probs, std::vector<std::int32_t>{-1}), std::invalid_argument);
    }

    TEST_CASE("compare_set_buckets: per bucket, ties of the own scores, the untied fraction beside untied_bound") {
        const t::CeilingReport& report = tiny_report();
        const t::Schedule s{0, {{t::Shape::Chunk, 0, 48}, {t::Shape::Decode, 48, 51}}};
        const std::vector<t::SetRow> rows = {
            {.position = 0, .golden = {0, 1}, .own = {0, 1}, .scores = {0.4F, 0.3F, 0.2F, 0.1F}},   // equal
            {.position = 1, .golden = {0, 1}, .own = {0, 2}, .scores = {0.4F, 0.3F, 0.3F, 0.0F}},   // tied
            {.position = 2, .golden = {0, 1}, .own = {0, 3}, .scores = {0.4F, 0.3F, 0.2F, 0.1F}},   // untied
            {.position = 3, .golden = {0, 1}, .own = {1, 0}, .scores = {0.4F, 0.3F, 0.2F, 0.1F}},   // order only
            {.position = 48, .golden = {2, 3}, .own = {3, 2}, .scores = {0.1F, 0.2F, 0.3F, 0.4F}},  // decode, equal
        };
        const std::vector<t::SetResult> got = t::compare_set_buckets(report, s, 0, "router.picks", rows, 0);
        REQUIRE(got.size() == 2);
        CHECK(got[0].shape == t::Shape::Chunk);
        CHECK(got[0].phase == t::Phase::Prefill);
        CHECK(got[0].stats.rows == 4);
        CHECK(got[0].stats.unequal == 2);
        CHECK(got[0].stats.untied == 1);
        CHECK(got[0].fraction == doctest::Approx(0.25));
        CHECK(got[0].bound == doctest::Approx(t::kUntiedFloor));  // c 0 of 48
        CHECK(got[0].line.find("tiny L0 own router.picks Chunk (4 rows): unequal 2 untied 1") == 0);
        CHECK(got[0].line.find("| ceiling untied 0 of 48 | bound") != std::string::npos);
        CHECK(got[0].line.ends_with(" | bound " + std::to_string(t::kUntiedFloor)));
        CHECK(got[1].shape == t::Shape::Decode);
        CHECK(got[1].phase == t::Phase::Decode);
        CHECK(got[1].stats.rows == 1);
        CHECK(got[1].fraction == 0);

        // Rows of different score widths are padded with −inf; ties within the tolerance.
        const std::vector<t::SetRow> topk = {
            {.position = 4, .golden = {1}, .own = {0, -1}, .scores = {0.995F, 1.0F}},
            {.position = 5, .golden = {2}, .own = {2, -1}, .scores = {0.1F, 0.2F, 0.3F}},
        };
        const std::vector<t::SetResult> tk = t::compare_set_buckets(report, s, 3, "indexer.topk", topk, 1e-2);
        REQUIRE(tk.size() == 1);
        CHECK(tk[0].stats.rows == 2);
        CHECK(tk[0].stats.unequal == 1);
        CHECK(tk[0].stats.untied == 0);

        // No c (layer 5 of the 4-layer tiny set): a NaN bound.
        const std::vector<t::SetResult> none = t::compare_set_buckets(report, s, 5, "router.picks", {rows[0]}, 0);
        REQUIRE(none.size() == 1);
        CHECK(std::isnan(none[0].bound));
    }

    TEST_CASE("WorstTable: the worst ratio per kind, NaN the worst, merged") {
        t::WorstTable a;
        a.add(t::WorstTable::kOutMid, 0.01, 0.1, "x");
        a.add(t::WorstTable::kOutMid, 0.02, 0.1, "y");
        a.add(t::WorstTable::kOutMid, 0.015, 0.1, "z");
        a.add(t::WorstTable::kFreeKl, 0.1, 0.2, "kl");
        CHECK(a.entries().at(t::WorstTable::kOutMid).where == "y");
        CHECK(a.entries().at(t::WorstTable::kOutMid).ratio == doctest::Approx(0.2));
        t::WorstTable b;
        b.add(t::WorstTable::kOutMid, std::numeric_limits<double>::quiet_NaN(), 0.1, "nan");
        b.add(t::WorstTable::kFreeKl, 0.05, 0.2, "less");
        a.merge(b);
        CHECK(a.entries().at(t::WorstTable::kOutMid).where == "nan");
        CHECK(a.entries().at(t::WorstTable::kFreeKl).where == "kl");
        a.add(t::WorstTable::kOutMid, 1.0, 0.1, "after nan");
        CHECK(a.entries().at(t::WorstTable::kOutMid).where == "nan");
        CHECK(a.str().find("free KL: ratio 0.500 (1.000e-01 / bound 2.000e-01) at kl\n") != std::string::npos);
    }

    TEST_CASE(
        "free_kl_bound: max(kKlFloor, kChainedFactor max(c, h)), NaN kept; h per set and phase; pack and c checked") {
        CHECK(t::free_kl_bound(0.1, 0.3) == doctest::Approx(0.6));
        CHECK(t::free_kl_bound(0.3, 0.1) == doctest::Approx(0.6));  // never tighter than the chained bound on c
        CHECK(t::free_kl_bound(0.01, 0.02) == doctest::Approx(t::kKlFloor));
        constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
        CHECK(std::isnan(t::free_kl_bound(kNan, 0.3)));  // never the floor (REFDATA: a NaN c gives a NaN bound)
        CHECK(std::isnan(t::free_kl_bound(kNan, 0)));
        CHECK(std::isnan(t::free_kl_bound(0.3, kNan)));
        for (const char* set : {"s1", "l1"}) {
            for (const t::Phase phase : {t::Phase::Prefill, t::Phase::Decode}) {
                const double h = t::free_ref_kl(set, phase);
                CHECK(h > 0);
                CHECK(h < 2);
            }
        }
        CHECK_THROWS_WITH_AS(
            t::free_ref_kl("x9", t::Phase::Decode), doctest::Contains("x9 decode"), std::runtime_error);
        // h holds beside the c it was measured with: the ceiling report's s1 prefill c, and any other
        CHECK_FALSE(t::free_ref_c_miss("s1", t::Phase::Prefill, 0.16559826272005362));
        const std::optional<std::string> stale = t::free_ref_c_miss("s1", t::Phase::Prefill, 0.1656);
        REQUIRE(stale);
        CHECK(stale->find("s1 prefill") != std::string::npos);
        CHECK(stale->find("free_mxfp4_ref.py") != std::string::npos);
        CHECK_FALSE(t::free_ref_pack_miss(t::kFreeRefPack));
        const std::optional<std::string> miss = t::free_ref_pack_miss("rtn");
        REQUIRE(miss);
        CHECK(miss->find("\"rtn\"") != std::string::npos);
        CHECK(miss->find(t::kFreeRefPack) != std::string::npos);
        CHECK(miss->find("free_mxfp4_ref.py") != std::string::npos);
    }
}

TEST_SUITE("fast") {
    TEST_CASE("qwen4_layers_fast: qwen4-fast per-layer at the defaults (Routed Experts zeroed)") {
        fast_entry("qwen4_layers_fast", *t::LayersStack::open({}), "hc,qsa,indexer,router", 2);
    }
}

TEST_SUITE("fast_kv_bf16") {
    TEST_CASE("qwen4_layers_fast_kv_bf16: qwen4-fast per-layer at qwen4.kv_format bf16") {
        fast_entry(
            "qwen4_layers_fast_kv_bf16", *t::LayersStack::open({.kv_format = "bf16"}), "hc,qsa,indexer,router", 3);
    }
}

TEST_SUITE("fast_fp32_none") {
    TEST_CASE("qwen4_layers_fast_fp32_none: qwen4-fast per-layer at qwen4.fp32 \"\"; out differs from the default's") {
        const std::string fallback = q::fp32(ttiom::dense::Config{}).str();
        std::map<int, std::vector<float>> none;
        {
            const std::unique_ptr<t::LayersStack> ls = t::LayersStack::open({.fp32 = ""});
            fast_entry("qwen4_layers_fast_fp32_none", *ls, "", 2);
            if (fallback.empty()) {
                std::cout << "qwen4.fp32's registry default is \"\": the differs case is skipped\n";
                return;
            }
            none = first_chunk_out(*ls);
        }
        const std::unique_ptr<t::LayersStack> ls = t::LayersStack::open({});
        CHECK(ls->recipe().precision().str() == fallback);
        const std::map<int, std::vector<float>> def = first_chunk_out(*ls);
        int differ = 0;
        for (const auto& [L, v] : none) {
            const std::vector<float>& d = def.at(L);
            REQUIRE(d.size() == v.size());
            bool same = true;
            for (std::size_t i = 0; i < v.size() && same; ++i) {
                same = std::bit_cast<std::uint32_t>(v[i]) == std::bit_cast<std::uint32_t>(d[i]);
            }
            std::cout << "s1 Chunk [0, 96) L" << L << " out: \"\" and " << fallback
                      << (same ? " bitwise equal" : " differ") << "\n";
            differ += same ? 0 : 1;
        }
        CHECK(differ > 0);
    }
}

// docs/architecture.md § 4.3 item 5, on the open with the MoeStep (ops without an output allocate transients in the
// captures from A_1 on, among them the MoeStep's combine, which tilizes the Cold rows in A_{L+1} and H; tt-metal warns
// at the first allocation once a trace exists): what was allocated while a capture was open is freed within it (printed
// by segment kind, type and size per bank); nothing alive and allocated after a capture lies in its transients; and
// every buffer tt-metal's tracker (under TT_METAL_TRACE_ALLOC_TRACKING=1, an independent source) lists as unsafe for a
// capture was allocated outside the captures, printed with its context: the kernel binaries of programs first compiled
// after them (load_initial_experts' Promotions), which § 4.3 accepts and the transients check bounds by address.
void check_capture_allocations(const ttiom::test::dense::AllocationLog& log, const ttiom::dense::LayerStack& stack) {
    using ttiom::test::dense::AllocationRecord;
    const std::vector<AllocationRecord> records = log.records();
    const auto& ids = ttiom::dense::testing::trace_ids(stack);
    const auto order = ttiom::dense::segment_order(static_cast<int>(ids.size() / 2));  // 2 · layers + 1
    std::map<std::uint32_t, char> kind;                                                // trace id -> 'A', 'B', 'H'
    for (std::size_t i = 0; i < ids.size(); ++i) {
        kind[*ids[i]] = ttiom::dense::name(order.at(i))[0];
    }
    std::map<std::tuple<char, std::string, std::uint64_t>, int> during;  // (kind, type, size per bank) -> count
    int alive = 0;
    for (const AllocationRecord& r : records) {
        if (r.trace && kind.contains(*r.trace)) {
            ++during[{kind.at(*r.trace), r.type == tt::tt_metal::BufferType::DRAM ? "DRAM" : "L1", r.size_per_bank}];
            alive += r.alive ? 1 : 0;
        }
    }
    for (const auto& [key, count] : during) {
        std::cout << "allocated during a capture: " << std::get<0>(key) << " segments, " << count << " x "
                  << std::get<1>(key) << " " << std::get<2>(key) << " B per bank\n";
    }
    CHECK(alive == 0);
    ttiom::test::dense::expect_no_buffer_in_transients(device(), log, ids);
    if (!tt::tt_metal::trace_allocation_tracking_enabled()) {
        std::cout << "tracker check skipped: needs TT_METAL_TRACE_ALLOC_TRACKING=1\n";
        return;
    }
    std::map<std::size_t, const AllocationRecord*> by_uid;
    for (const AllocationRecord& r : records) {
        by_uid[r.uid] = &r;
    }
    std::map<std::size_t, std::pair<std::string, int>> unsafe;  // uid -> (context, captures it is unsafe for)
    for (const auto& id : ids) {
        for (const auto& [uid, context] :
             tt::tt_metal::distributed::trace_allocation_tracker::get_unsafe_tracked_ids(&device(), id)) {
            auto& u = unsafe[uid];
            u.first = context;
            ++u.second;
        }
    }
    for (const auto& [uid, u] : unsafe) {
        CAPTURE(uid);
        CAPTURE(u.first);
        const auto it = by_uid.find(uid);
        REQUIRE(it != by_uid.end());
        const AllocationRecord& r = *it->second;
        CHECK_FALSE(r.trace.has_value());
        std::cout << "tracker: unsafe for " << u.second << " captures: uid " << uid << ", "
                  << (r.type == tt::tt_metal::BufferType::DRAM ? "DRAM" : "L1") << " at " << r.address << ", "
                  << r.size_per_bank << " B per bank, " << (r.after_open ? "after open" : "in open") << ", "
                  << (r.alive ? "alive" : "freed") << "; " << u.first << "\n";
    }
}

TEST_SUITE("full") {
    TEST_CASE("qwen4_layers_full: qwen4-full's five Runs with real Routed Experts (MXFP4 MoeStep)") {
        // Open at DeviceConfig's trace region, as DeviceBackend opens: the MoeStep's 81 captures with all experts Hot
        // (S = 256 a layer, the most) must fit it by the 1.5 x rule (RUNTIME/MOE-TRACE-SIZE). Replay stays off; open
        // captures anyway.
        const std::shared_ptr<ttiom::test::dense::AllocationLog> log =
            ttiom::test::dense::AllocationLog::install(device());
        const std::unique_ptr<t::LayersStack> ls = t::LayersStack::open({.routed = t::Routed::real});
        log->mark_open_done();
        const ttiom::dense::TraceStats& traces = ls->full().traces();
        traces.print_summary(std::cout);
        CHECK(traces.region_bytes == ttiom::dense::DeviceConfig{}.trace_region_bytes);
        CHECK(3 * traces.total_bytes <= 2 * traces.region_bytes);
        check_capture_allocations(*log, ls->stack());
        CHECK(ls->recipe().precision().str() == "hc,qsa,indexer,router");
        std::vector<std::string> misses;
        t::WorstTable worst;
        for (const t::Run& run : t::qwen4_full().runs) {
            if (run.mode == t::Mode::PerLayer) {
                const t::PerLayerResult r = t::per_layer(*ls, run);
                CHECK_FALSE(r.buckets.empty());
                CHECK_FALSE(r.sets.empty());
                misses.insert(misses.end(), r.misses.begin(), r.misses.end());
                worst.merge(r.worst);
            } else {
                const t::FreeResult r = t::free(*ls, run);
                CHECK_FALSE(r.phases.empty());
                misses.insert(misses.end(), r.misses.begin(), r.misses.end());
                worst.merge(r.worst);
            }
        }
        report("qwen4_layers_full", misses, worst);
    }
}
