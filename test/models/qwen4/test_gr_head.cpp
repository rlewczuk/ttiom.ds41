// SPDX-License-Identifier: Apache-2.0

// Qwen's final mix and head (GR/HEAD; src/models/qwen4/dense/head.cpp) on the stage-test driver, fed golden `out` of
// layer 39 and golden final.x at qwen4-fast's schedules: final.x against bounds.hpp's bounds, the logits per shape
// bucket by the per-layer logits' chained bound (mean KL, confident top-1) and rel L2 ≤ the floor, the device argmax
// against the host's, logits() of Last, All and marked rows, allocation; the segment skeleton (A_1–B_3, A_39, B_39,
// H chained, stand-ins in the sibling slots). Suite `full`: the same at qwen4-full's schedules, hc set and unset.

#include <doctest/doctest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>

#include "alloc_check.hpp"
#include "dense/sampling.hpp"
#include "device_fixture.hpp"
#include "driver.hpp"
#include "gr_cases.hpp"
#include "models/qwen4/dense/program.hpp"
#include "models/qwen4/dense/testing.hpp"
#include "ttiom/dense/layer_stack.hpp"

namespace {

namespace dense = ttiom::dense;
namespace q = ttiom::models::qwen4;
namespace t = ttiom::test::qwen4;
namespace m = ttiom::test::dense;
using t::gr::bitwise_equal;
using t::gr::fast;
using t::gr::fast_run;
using t::gr::kGrPoints;

// What the head's host methods returned in a run, by position.
struct HeadReads {
    std::map<std::int64_t, std::vector<float>> kept;  // logits(step)'s rows
    std::map<std::int64_t, std::int32_t> sampled;     // a greedy sample of the head row
};

// The captured logits row of a position.
std::span<const float> row_of(const t::Captured& c, std::int64_t position) {
    const auto it = std::find(c.positions.begin(), c.positions.end(), position);
    REQUIRE(it != c.positions.end());
    const auto w = static_cast<std::size_t>(c.width);
    return std::span<const float>(c.values).subspan(static_cast<std::size_t>(it - c.positions.begin()) * w, w);
}

// logits(step) by position (Last: the head row; All: every row, or the marked ones) and the greedy sample of the
// head row, which reads the device argmax.
void read_head(t::StepContext& c, HeadReads& out) {
    dense::HeadStage& head = c.program.head();
    const auto vocab = static_cast<std::size_t>(t::kVocab);
    const std::span<const float> got = head.logits(c.step);
    std::vector<std::int64_t> positions;
    for (int r = 0; r < c.rows; ++r) {
        const bool marked = c.step.logit_rows.empty() || c.step.logit_rows[static_cast<std::size_t>(r)] != 0;
        if (c.step.logits == dense::Logits::All ? marked : r == c.rows - 1) {
            positions.push_back(c.step.positions.empty() ? c.first + r : c.step.positions[static_cast<std::size_t>(r)]);
        }
    }
    REQUIRE(got.size() == positions.size() * vocab);
    for (std::size_t i = 0; i < positions.size(); ++i) {
        out.kept[positions[i]].assign(
            got.begin() + static_cast<std::ptrdiff_t>(i * vocab),
            got.begin() + static_cast<std::ptrdiff_t>((i + 1) * vocab));
    }
    const int R = c.program.env().R;
    const std::int64_t last = c.step.positions.empty() ? c.first + c.rows - 1 : c.step.positions.back();
    const std::vector<dense::RowSample> entries{
        {.row = c.rows - 1, .sampling = {.temperature = 0.0f, .top_p = 1.0f, .top_k = 0, .seed = 0}, .position = last}};
    const dense::SampleReads reads = dense::plan_sample_reads(entries, c.rows, c.program.head_row(), R > t::kDecodeR);
    std::int32_t id = -1;
    head.sample(entries, reads, std::span(&id, 1));
    out.sampled[last] = id;
}

// Golden out of layer 39 into the streams, then the final mix and the head (final.x overridden with golden by the
// driver after its probe).
void final_and_head(t::StepContext& c, HeadReads* reads) {
    q::Buffers& b = c.program.buffers();
    c.write(b.streams, c.golden_at(39, "out"));
    c.program.slots().final_mix->run(q::kTopLayer);
    c.program.head().run(q::kTopLayer);
    if (reads != nullptr) {
        read_head(c, *reads);
    }
}

std::string number_line(const std::string& what, double v, double c, double bound) {
    char buf[160];
    std::snprintf(buf, sizeof buf, ": %.3e | ceiling %.3e | bound %.3e", v, c, bound);
    return what + buf;
}

// The logits per Schedule::shape_at bucket on the rows the set holds: mean KL(golden ‖ device) and the top-1
// disagreement on the confident positions against chained_bound of the per-layer logits entry, rel L2 against the
// floor; each line printed with c. Then logits() rows bitwise the probe's, and each sampled id the host argmax of
// the probe's head row.
void check_logits(t::Driver& d, const t::Schedule& schedule, const t::Captured& got, const HeadReads* reads) {
    const t::Golden& g = d.golden();
    const t::CeilingReport& report = d.report();
    const auto vocab = static_cast<std::size_t>(t::kVocab);
    REQUIRE(got.width == t::kVocab);
    std::map<t::Shape, std::vector<std::int64_t>> buckets;
    std::vector<t::Shape> order;
    for (const std::int64_t p : got.positions) {
        if (!g.holds(t::kTop, "logits", p, 1)) {
            continue;
        }
        const t::Shape s = schedule.shape_at(p);
        if (!buckets.contains(s)) {
            order.push_back(s);
        }
        buckets[s].push_back(p);
    }
    REQUIRE_FALSE(order.empty());
    std::string misses;
    for (const t::Shape s : order) {
        const std::vector<std::int64_t>& positions = buckets[s];
        const t::Phase phase = s == t::Shape::Decode ? t::Phase::Decode : t::Phase::Prefill;
        const std::optional<t::CeilingLogits> c = report.logits(t::Mode::PerLayer, phase);
        REQUIRE(c.has_value());
        const t::ChainedBound bound = t::chained_bound(*c);
        std::vector<float> dev, want, dev_top, want_top;
        for (const std::int64_t p : positions) {
            const std::span<const float> r = row_of(got, p);
            const t::HostTensor<float> w = g.rows(t::kTop, "logits", p, 1);
            dev.insert(dev.end(), r.begin(), r.end());
            want.insert(want.end(), w.data.begin(), w.data.end());
            if (std::find(bound.top1_positions.begin(), bound.top1_positions.end(), p) != bound.top1_positions.end()) {
                dev_top.insert(dev_top.end(), r.begin(), r.end());
                want_top.insert(want_top.end(), w.data.begin(), w.data.end());
            }
        }
        const std::vector<double> kl = m::kl_full_vocab(want, dev, t::kVocab);
        const double mean_kl = std::accumulate(kl.begin(), kl.end(), 0.0) / static_cast<double>(kl.size());
        const std::string what = report.set() + " top logits " +
                                 (s == t::Shape::Chunk     ? "Chunk"
                                  : s == t::Shape::Rows32  ? "Rows32"
                                  : s == t::Shape::Score16 ? "Score16"
                                                           : "Decode") +
                                 " (" + std::to_string(positions.size()) + " rows)";
        std::vector<std::string> lines;
        std::vector<bool> missed;
        lines.push_back(number_line(what + " mean KL", mean_kl, c->mean_kl, bound.mean_kl));
        missed.push_back(!(mean_kl <= bound.mean_kl));
        if (!dev_top.empty()) {
            const double dis = 1 - m::top1_agreement(want_top, dev_top, t::kVocab);
            lines.push_back(number_line(
                what + " top-1 disagreement on " + std::to_string(dev_top.size() / vocab) + " confident rows",
                dis,
                1 - c->confident_top1,
                bound.top1_disagreement));
            missed.push_back(!(dis <= bound.top1_disagreement));
        }
        const m::Metrics rel = m::compare(dev, want);
        lines.push_back(t::report_line(what, rel, std::nullopt, t::kPointFloor));
        missed.push_back(!(rel.rel_l2 <= t::kPointFloor) || !rel.nonfinite_equal);
        for (std::size_t i = 0; i < lines.size(); ++i) {
            const std::string line = lines[i] + (missed[i] ? "  MISS" : "");
            MESSAGE(line);
            if (missed[i]) {
                misses += "\n  " + lines[i];
            }
        }
    }
    if (!misses.empty()) {
        FAIL("logits bounds missed (no bound is loosened; QWEN-GOLDEN owns them):" << misses);
    }
    if (reads == nullptr) {
        return;
    }
    for (const auto& [p, row] : reads->kept) {
        CAPTURE(p);
        CHECK(bitwise_equal(row, row_of(got, p)));
    }
    for (const auto& [p, id] : reads->sampled) {
        CAPTURE(p);
        CHECK(id == m::argmax(row_of(got, p)));
    }
}

// The final mix and head over a run's schedules (golden out of 39, final.x overridden), final.x compared and the
// logits checked.
void head_case(t::Fixture& f, const std::string& set, const std::vector<t::Schedule>& schedules) {
    t::Driver d(f, set, t::kTop);
    d.golden_overrides = {{"final.x", t::kTop}};
    for (const t::Schedule& s : schedules) {
        HeadReads reads;
        const auto got = d.run(s, {"final.x"}, [&](t::StepContext& c) { final_and_head(c, &reads); }, {"logits"});
        REQUIRE(reads.sampled.size() == s.steps(t::kChunkR).size());
        check_logits(d, s, got.at("logits"), &reads);
    }
}

// The Engram term's stand-in: golden engram.out of its layer added into the streams.
class GoldenEngram final : public q::EngramStage {
public:
    GoldenEngram(t::Driver& d, int R) :
        d_(d),
        out_(ttnn::zeros(
            ttnn::Shape({1, 1, static_cast<std::uint32_t>(R), t::kHc * t::kDim}),
            ttnn::DataType::FLOAT32,
            ttnn::Layout::TILE,
            std::ref(ttiom::test::dense::device()),
            tt::tt_metal::MemoryConfig{})) {}
    void run(int layer, const ttnn::Tensor&) override {
        const t::StepContext& c = d_.current();
        c.write(out_, c.golden_at(layer, "engram.out"));
        ttnn::Tensor& streams = c.program.buffers().streams;
        ttnn::add(streams, out_, std::nullopt, std::nullopt, streams);
    }

private:
    t::Driver& d_;
    ttnn::Tensor out_;
};

// An Engram hook whose rows are any tensor of the shape: GoldenEngram does not read them.
class AnyRows final : public dense::EngramHook {
public:
    explicit AnyRows(t::Driver& d) : d_(d) {}
    void upload(const dense::Step&, int) override {}
    const ttnn::Tensor& rows(int, int R) override { return d_.program(R).e0(); }

private:
    t::Driver& d_;
};

// A driver at `layer` whose programs at R 32 and 512 have every sibling slot a stand-in, the Engram slot
// GoldenEngram, and SegmentHooks with an Engram hook.
struct Chain {
    t::Driver d;
    AnyRows engram{d};
    std::map<int, std::unique_ptr<dense::SegmentHooks>> hooks;

    Chain(t::Fixture& f, const std::string& set, int layer) : d(f, set, layer) {
        for (const int R : {t::kDecodeR, t::kChunkR}) {
            t::stand_ins(d, R);
            q::testing::set_slot(d.program(R), "engram", std::make_unique<GoldenEngram>(d, R));
            hooks[R] = std::make_unique<dense::SegmentHooks>(
                d.test_hooks(), &engram, d.env(R), d.program(R), f.engram_layers());
        }
    }
    dense::SegmentHooks& at(const t::StepContext& c) { return *hooks.at(c.program.env().R); }
};

}  // namespace

TEST_CASE("final mix and head: s1, both schedules") { head_case(fast(), "s1", fast_run("s1").schedules); }

TEST_CASE("final mix and head: l1 from 2,048") { head_case(fast(), "l1", fast_run("l1").schedules); }

TEST_CASE("head: logits() of marked rows") {
    t::Driver d(fast(), "s1", t::kTop);
    d.golden_overrides = {{"final.x", t::kTop}};
    const std::span<const std::int32_t> ids(d.golden().tokens());
    std::vector<std::uint8_t> marked(16, 0);
    marked[0] = marked[5] = marked[15] = 1;
    const dense::Step step{
        .mode = dense::Mode::Score,
        .tokens = ids.subspan(64, 16),
        .start_pos = 64,
        .logits = dense::Logits::All,
        .logit_rows = marked};
    std::vector<float> kept;
    const auto got = d.run_step(step, t::kDecodeR, {"logits"}, [&](t::StepContext& c) {
        final_and_head(c, nullptr);
        const std::span<const float> l = c.program.head().logits(c.step);
        kept.assign(l.begin(), l.end());
    });
    const t::Captured& logits = got.at("logits");
    REQUIRE(logits.positions.size() == 16);
    const auto vocab = static_cast<std::size_t>(t::kVocab);
    REQUIRE(kept.size() == 3 * vocab);
    const std::vector<std::int64_t> rows{0, 5, 15};
    for (std::size_t i = 0; i < rows.size(); ++i) {
        CAPTURE(rows[i]);
        CHECK(bitwise_equal(std::span<const float>(kept).subspan(i * vocab, vocab), row_of(logits, 64 + rows[i])));
    }
}

TEST_CASE("head: greedy ties go to the lower id, beside a decoy maximum in the other row") {
    // A 2-row step at R 32 with hand-made logits: the head row (1) ties at 1.0, row 0 holds a larger decoy at an id
    // that differs per iteration (a stale fill outside H gives the earlier id), every other logit -1. H's argmax, the
    // rows argmax and a masked row's logits read are each checked.
    t::Driver d(fast(), "s1", t::kTop);
    const auto vocab = static_cast<std::size_t>(t::kVocab);
    const std::span<const std::int32_t> ids(d.golden().tokens());
    struct Tie {
        std::int32_t low, high, decoy;
    };
    const dense::Sampling greedy{.temperature = 0.0f, .top_p = 1.0f, .top_k = 0, .seed = 0};
    const std::vector<std::uint64_t> all_ones((vocab + 63) / 64, ~std::uint64_t{0});
    for (const Tie tie : {Tie{3, t::kVocab - 1, 500}, Tie{70'000, 70'001, 600}}) {
        CAPTURE(tie.low);
        std::vector<float> logits(2 * vocab, -1.0f);
        logits[static_cast<std::size_t>(tie.decoy)] = 2.0f;
        logits[vocab + static_cast<std::size_t>(tie.low)] = logits[vocab + static_cast<std::size_t>(tie.high)] = 1.0f;
        d.value_overrides = {{"logits", t::kTop, [&](const dense::Step&) { return logits; }}};
        const dense::Step step{
            .mode = dense::Mode::Prefill, .tokens = ids.subspan(64, 2), .start_pos = 64, .logits = dense::Logits::None};
        std::vector<std::vector<std::int32_t>> got;
        d.run_step(step, t::kDecodeR, {}, [&](t::StepContext& c) {
            final_and_head(c, nullptr);
            const std::vector<std::vector<dense::RowSample>> lists{
                {{.row = 1, .sampling = greedy, .position = 65}},  // H's argmax
                {{.row = 0, .sampling = greedy, .position = 64},
                 {.row = 1, .sampling = greedy, .position = 65}},                        // the rows argmax
                {{.row = 0, .sampling = greedy, .position = 64, .allowed = all_ones}}};  // row 0's logits read
            for (const std::vector<dense::RowSample>& entries : lists) {
                const dense::SampleReads reads = dense::plan_sample_reads(entries, c.rows, c.program.head_row(), false);
                std::vector<std::int32_t> out(entries.size(), -1);
                c.program.head().sample(entries, reads, out);
                got.push_back(out);
            }
        });
        CHECK(got == std::vector<std::vector<std::int32_t>>{{tie.low}, {tie.decoy, tie.low}, {tie.decoy}});
    }
}

TEST_CASE("final mix and head: a second run allocates nothing (R 32 and 512), nor the fill outside H") {
    t::Driver d(fast(), "s1", t::kTop);
    for (const int R : {t::kDecodeR, t::kChunkR}) {
        CAPTURE(R);
        q::Program& p = d.program(R);
        d.env(R).points = nullptr;
        for (const std::function<void()>& run : std::vector<std::function<void()>>{
                 [&] { p.slots().final_mix->run(q::kTopLayer); }, [&] { p.head().run(q::kTopLayer); }}) {
            run();
            ttiom::test::dense::expect_no_allocation(ttiom::test::dense::device(), run);
        }
    }
    // R 32: the fill of logits_rm outside H, by logits() of every row, then the rows argmax of a 2-entry sample.
    q::Program& p = d.program(t::kDecodeR);
    dense::ShapeEnv& env = d.env(t::kDecodeR);
    const std::span<const std::int32_t> ids(d.golden().tokens());
    const dense::Step all{
        .mode = dense::Mode::Score, .tokens = ids.subspan(64, 32), .start_pos = 64, .logits = dense::Logits::All};
    const dense::Sampling greedy{.temperature = 0.0f, .top_p = 1.0f, .top_k = 0, .seed = 0};
    const std::vector<dense::RowSample> entries{
        {.row = 0, .sampling = greedy, .position = 64}, {.row = 31, .sampling = greedy, .position = 95}};
    const dense::SampleReads reads = dense::plan_sample_reads(entries, 32, 31, false);
    REQUIRE(reads.rows_argmax);
    std::vector<std::int32_t> out(entries.size());
    env.rows = 32;
    const std::function<void()> read = [&] {
        p.head().run(q::kTopLayer);
        ++env.step;
        CHECK(p.head().logits(all).size() == 32 * static_cast<std::size_t>(t::kVocab));
        p.head().sample(entries, reads, out);
    };
    read();
    ttiom::test::dense::expect_no_allocation(ttiom::test::dense::device(), read);
}

TEST_CASE("segments A_1–B_3 chained with stand-ins") {
    for (const int layer : {1, 2, 3}) {
        CAPTURE(layer);
        Chain chain(fast(), "s1", layer);
        chain.d.golden_overrides = {{"in", 1}};
        std::vector<std::string> points = kGrPoints;
        if (layer == 3) {
            std::erase(points, "out");  // emitted in segment A_4
        }
        for (const t::Schedule& s : fast_run("s1").schedules) {
            chain.d.run(s, points, [&](t::StepContext& c) {
                dense::SegmentHooks& h = chain.at(c);
                for (int l = 1; l <= 3; ++l) {
                    c.program.segment_a(l, h);
                    c.program.segment_b(l, h);
                }
            });
        }
    }
}

TEST_CASE("segments A_39, B_39 and H chained with stand-ins") {
    for (const int layer : {39, t::kTop}) {
        CAPTURE(layer);
        Chain chain(fast(), "s1", layer);
        chain.d.golden_overrides = {{"in", 39}};
        const std::vector<std::string> points = layer == 39 ? kGrPoints : std::vector<std::string>{"final.x"};
        for (const t::Schedule& s : fast_run("s1").schedules) {
            const auto got = chain.d.run(
                s,
                points,
                [&](t::StepContext& c) {
                    dense::SegmentHooks& h = chain.at(c);
                    c.program.segment_a(39, h);
                    c.program.segment_b(39, h);
                    c.program.segment_h(h);
                },
                layer == t::kTop ? std::vector<std::string>{"logits"} : std::vector<std::string>{});
            if (layer == t::kTop) {
                check_logits(chain.d, s, got.at("logits"), nullptr);
            }
        }
    }
}

// qwen4-full's one per-layer run of `set` at every layer: s1's (both schedules), l1's from 2,496 (the logits are held
// from there).
t::Run every_layer_run(const std::string& set) {
    std::vector<t::Run> found;
    for (const t::Run& r : t::gr::full_per_layer_runs()) {
        if (r.set == set && static_cast<int>(r.layers.size()) == t::kLayers) {
            found.push_back(r);
        }
    }
    REQUIRE(found.size() == 1);
    return found.front();
}

void head_full(bool hc) {
    t::Fixture& f = t::gr::full(hc);
    for (const std::string set : {"s1", "l1"}) {
        CAPTURE(set);
        const t::Run run = every_layer_run(set);
        head_case(f, run.set, run.schedules);
    }
}

TEST_SUITE("full") {
    TEST_CASE("full: final mix and head, hc set") { head_full(true); }
    TEST_CASE("full: final mix and head, hc unset") { head_full(false); }
}
