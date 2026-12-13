// SPDX-License-Identifier: Apache-2.0

// QSA/STAGE: Qwen's QSA stage (src/models/qwen4/dense/qsa.cpp) on the stage-test driver (support/driver.hpp), run
// directly (program.slots().qsa->run), fed golden attn.x and, through the driver's index_overrides, golden
// indexer.topk as the picks the list reads. Every point against golden per shape bucket (golden q/k points RoPE-
// permuted first, support/rope_permutation.hpp), the stage's own picks against golden's blocks as sets modulo ties of
// its own scores, and the set's state read back (support/qsa_state_io.hpp) against state/{R}: pooled keys, tail
// slots, K and V. Points are those the golden set holds at the layer over the schedule's range: s1 holds the full QSA
// points only at layers 3, 7 and 39, and attn.y, K and V elsewhere; there no picks are fed, and the own picks must be
// every visible block (golden's answer while ⌊(p + 1)/4⌋ ≤ 512). l1 holds every point at all 10 QSA layers from 2,048.
// Suite `stage`: s1 layer 3 in F2 (Rows32 [0, 64) + Score16 [64, 96) + Decode) and F1 (Chunk [0, 96) + Decode);
// padded rows and set independence on 3 sets at C 4,096 through the fixture option context_length (QSA/BREADTH: state
// bytes before and after a step, tile_row_bytes cutting a row out of a page).
// Suite `full`: QSA/BREADTH's sweep, every QSA layer × {s1 F1, s1 F2, l1 from state/2048} × {bfp8_b, bf16} at
// C 131,072 with the worst rel L2 per point printed; layer 3 F1 at Precision{} (printed only, all finite); and the
// row-block scoring (B 64 < R at N 8 sets) against the whole-R one.
// Every number is printed with its c (bounds.hpp); no bound is loosened.

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/matmul/matmul.hpp>

#include "dense/compute_config.hpp"
#include "dense/tensor_helpers.hpp"
#include "device_fixture.hpp"
#include "driver.hpp"
#include "models/qwen4/dense/program.hpp"
#include "models/qwen4/dense/qsa.hpp"
#include "models/qwen4/dense/qsa_state.hpp"
#include "models/qwen4/dense/qsa_tables.hpp"
#include "qsa_picks.hpp"
#include "qsa_state_io.hpp"
#include "rope_permutation.hpp"
#include "stage_calls.hpp"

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

const t::Schedule& schedule(std::string_view set, int i) {  // qwen4-fast's: s1 0 F1, 1 F2; l1 0 from 2,048
    for (const t::Run& r : t::qwen4_fast().runs) {
        if (r.set == set) {
            return r.schedules.at(static_cast<std::size_t>(i));
        }
    }
    throw std::logic_error("qwen4-fast has no run of " + std::string(set));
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

// The worst number per point over a sweep, with where it was and its c: printed at the sweep's end (QSA/BREADTH's
// report and docs). Rel L2 for float points and state reads, the untied fraction for the own indexer.topk.
class Worst {
public:
    void add(const std::string& point, double value, std::optional<double> c, std::string where) {
        const auto it = worst_.find(point);
        if (it == worst_.end() || !(value <= it->second.value)) {
            worst_[point] = {.value = value, .c = c, .where = std::move(where)};
        }
    }
    void add(const t::BucketResult& b, int layer, const std::string& set, const std::string& prefix = {}) {
        add(prefix + b.point,
            b.metrics.rel_l2,
            b.c ? std::optional(b.c->rel_l2) : std::nullopt,
            set + " L" + std::to_string(layer) + " " + std::string(shape_name(b.shape)));
    }
    void print(const std::string& format) const {
        for (const auto& [point, w] : worst_) {
            MESSAGE(
                format << " worst " << point << ": " << w.value << " at " << w.where << " | ceiling "
                       << (w.c ? std::to_string(*w.c) : std::string("—")));
        }
    }

private:
    struct At {
        double value;
        std::optional<double> c;
        std::string where;
    };
    std::map<std::string, At> worst_;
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
void check_own_topk(
    const t::Driver& d, const t::Schedule& s, const std::vector<OwnRow>& own, bool bounded, Worst* worst) {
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
        if (worst != nullptr) {
            worst->add(
                "own indexer.topk untied fraction",
                fraction,
                c && c->rows > 0 ? std::optional(static_cast<double>(c->untied) / static_cast<double>(c->rows))
                                 : std::nullopt,
                d.report().set() + " L" + std::to_string(layer) + " " + std::string(shape_name(shape)));
        }
    }
}

// Where golden holds no indexer.topk (s1 at layers 11–35) the own picks are checked exactly: per row, as a set, every
// visible block 0 … ⌊(p + 1)/4⌋ − 1 (set 0: base 0), the rest −1; what golden's top-k is while every block fits.
void check_own_all_blocks(const t::Driver& d, const std::vector<OwnRow>& own) {
    std::int64_t unequal = 0;
    for (const OwnRow& r : own) {
        const std::int64_t visible = (r.position + 1) / 4;
        REQUIRE(visible <= t::kQsaPicks);
        std::vector<std::int32_t> got;
        for (const std::int32_t b : r.picks) {
            if (b != -1) {
                got.push_back(b);
            }
        }
        std::sort(got.begin(), got.end());
        std::vector<std::int32_t> want(static_cast<std::size_t>(visible));
        for (std::size_t j = 0; j < want.size(); ++j) {
            want[j] = static_cast<std::int32_t>(j);
        }
        if (got != want) {
            ++unequal;
            CAPTURE(r.position);
            CHECK(got == want);
        }
    }
    MESSAGE(
        d.golden().set() << " L" << d.layer() << " own picks (no golden indexer.topk here): " << unequal << " of "
                         << own.size() << " rows not every visible block");
}

// The captured permuted points against golden permuted.
void check_permuted(
    const t::Driver& d,
    const t::Schedule& s,
    const std::map<std::string, t::Captured>& got,
    const std::vector<std::pair<std::string, int>>& permuted,
    bool bounded,
    Worst* worst) {
    for (const auto& [name, dim] : permuted) {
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
            if (worst != nullptr) {
                worst->add(b, d.layer(), d.golden().set());
            }
        }
    }
}

// The set's state at `end` read back: pooled keys [0, end/4) against indexer.keys where the set holds a state at
// `end`, the valid tail slots printed, all against the floor ("ceiling —", no c for state points); where golden
// holds indexer.qk at the tail's positions, the valid tail slots against its raw-key columns. At the schedule's last
// end: K and V of rows [from_state, end) per bucket against golden kv. Returns whether K/V were compared.
bool check_state(t::Driver& d, t::Fixture& f, const t::Schedule& s, std::int64_t end, bool bounded, Worst* worst) {
    const int layer = d.layer();
    const t::Golden& g = d.golden();
    const t::QsaRows got = t::read_qsa_rows(state(f), q::qsa_index(f.recipe().args(), layer), 0, end);
    const std::string where = g.set() + " L" + std::to_string(layer) + " state at " + std::to_string(end);
    const std::string at = where + ": ";
    const auto floor_check = [&](const std::string& point,
                                 const std::string& what,
                                 std::span<const float> dev,
                                 std::span<const float> want) {
        const td::Metrics m = td::compare(dev, want);
        const std::optional<double> bound = t::point_bound("indexer.keys", 0);
        REQUIRE(bound.has_value());
        report(t::report_line(at + what, m, std::nullopt, bound), !(m.rel_l2 <= *bound) || !m.nonfinite_equal, bounded);
        if (worst != nullptr) {
            worst->add(point, m.rel_l2, std::nullopt, where);
        }
    };
    MESSAGE(at << "valid tail slots " << end % 4);
    const auto& states = g.state_at();
    if (std::find(states.begin(), states.end(), end) != states.end()) {
        const std::size_t n = got.pooled.size();
        const std::vector<float> keys = g.state(end, layer, "indexer.keys").data;
        REQUIRE(keys.size() >= n);
        floor_check(
            "state pooled keys",
            "pooled keys [0, " + std::to_string(end / 4) + ") (indexer.keys)",
            got.pooled,
            std::span(keys).first(n));
    }
    const auto slots = end % 4;
    if (slots != 0 && g.holds(layer, "indexer.qk", end - slots, slots)) {
        const t::HostTensor<float> qk = g.rows(layer, "indexer.qk", end - slots, slots);
        std::vector<float> raw;
        for (std::size_t j = 0; j < static_cast<std::size_t>(slots); ++j) {
            const auto row = qk.data.begin() + static_cast<std::ptrdiff_t>(j * 640);
            raw.insert(raw.end(), row + 512, row + 640);
        }
        floor_check(
            "state tail slots",
            "tail slots 0–" + std::to_string(slots - 1) + " (indexer.qk raw-key columns)",
            std::span(got.tail).first(raw.size()),
            raw);
    }
    if (end != s.segments.back().end) {
        return false;
    }
    const std::int64_t from = s.from_state;
    for (const auto& [name, dev] : {std::pair{"qsa.k", &got.k}, std::pair{"qsa.v", &got.v}}) {
        t::Captured device{
            .positions = {},
            .values = {dev->begin() + static_cast<std::ptrdiff_t>(from * 512), dev->end()},
            .width = 512};
        for (std::int64_t p = from; p < end; ++p) {
            device.positions.push_back(p);
        }
        t::Captured want{
            .positions = device.positions, .values = g.kv(layer, name, from, end - from).data, .width = 512};
        for (const t::BucketResult& b : t::compare_buckets(d.report(), s, layer, name, device, want)) {
            report(at + b.line + " (read back from the set)", b.miss, bounded);
            if (worst != nullptr) {
                worst->add(b, layer, g.set(), "state ");
            }
        }
    }
    return true;
}

// What a case captured: every point (Driver::run's) and the own rows.
struct CaseResult {
    std::map<std::string, t::Captured> got;
    std::vector<OwnRow> own;
};

// `set` at `layer` on schedule `s` in set 0 (from_state > 0: state/{from_state} and kv rows [0, from_state) loaded
// first): every point the golden set holds at the layer over the schedule's range, golden picks fed where it holds
// indexer.topk (else own picks, checked as every visible block), the own top-k, the state at the step ends of
// `state_ends`. bounded false: every number printed, every captured value finite. Each number goes to `worst` too.
CaseResult qsa_case(
    t::Fixture& f,
    std::string_view set,
    int layer,
    const t::Schedule& s,
    const std::vector<std::int64_t>& state_ends,
    bool bounded,
    Worst* worst = nullptr) {
    t::Driver d(f, set, layer);
    const t::Golden& g = d.golden();
    q::QsaState& st = state(f);
    const std::int64_t first = s.from_state, last = s.segments.back().end;
    const auto held = [&](const std::string& point) { return g.holds(layer, point, first, last - first); };
    std::vector<std::string> compare;
    std::vector<std::pair<std::string, int>> permuted;
    std::copy_if(kCompare.begin(), kCompare.end(), std::back_inserter(compare), held);
    std::copy_if(
        kPermuted.begin(), kPermuted.end(), std::back_inserter(permuted), [&](const auto& p) { return held(p.first); });
    const bool fed = held("indexer.topk");
    // What the set must hold (header above), so a point golden lacks fails here instead of being dropped:
    // l1 and s1 at layers 3, 7 and 39 every point with golden picks fed; s1 elsewhere at least attn.y.
    const bool full_points = set == "l1" || layer == 3 || layer == 7 || layer == 39;
    CHECK(held("attn.y"));
    if (full_points) {
        CHECK(compare.size() == kCompare.size());
        CHECK(permuted.size() == kPermuted.size());
        CHECK(fed);
    }
    std::string points;
    for (const std::string& p : compare) {
        points += " " + p;
    }
    for (const auto& [p, dim] : permuted) {
        points += " " + p;
    }
    MESSAGE(
        g.set() << " L" << layer << " [" << first << ", " << last << "): points" << points << "; "
                << (fed ? "golden picks fed" : "own picks (no golden indexer.topk)"));
    if (fed) {
        t::use_golden_picks(d, layer);
    }
    const int i = q::qsa_index(f.recipe().args(), layer);
    d.on_start_state = [&](std::int64_t R) { t::load_qsa_rows(st, i, 0, t::golden_qsa_rows(g, layer, R)); };
    std::vector<OwnRow> own;
    std::vector<std::int64_t> checked;
    bool kv = false;
    const auto call = [&](t::StepContext& c) {
        t::qsa_call(d, c, true);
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
            kv = check_state(d, f, s, end, bounded, worst) || kv;
            checked.push_back(end);
        }
    };
    std::vector<std::string> capture;
    for (const auto& [name, dim] : permuted) {
        capture.push_back(name);
    }
    if (!bounded) {
        capture.insert(capture.end(), compare.begin(), compare.end());
    }
    const auto got = d.run(s, bounded ? compare : std::vector<std::string>{}, call, capture);
    CHECK(checked == state_ends);
    CHECK(kv);
    check_permuted(d, s, got, permuted, bounded, worst);
    if (fed) {
        check_own_topk(d, s, own, bounded, worst);
    } else {
        check_own_all_blocks(d, own);
    }
    if (bounded) {
        t::expect_compared(d, got, s, compare);
        t::expect_compared(d, got, s, capture);  // the permuted points, captured at every position
    }
    if (!bounded || worst != nullptr) {
        // Driver::run compared and printed the bounded ones; here the reported-only lines, and the worst numbers.
        for (const std::string& name : compare) {
            const t::Captured& dev = got.at(name);
            t::Captured want{.positions = dev.positions, .values = {}, .width = dev.width};
            for (const std::int64_t p : dev.positions) {
                const std::vector<float> row = g.rows(layer, name, p, 1).data;
                want.values.insert(want.values.end(), row.begin(), row.end());
            }
            for (const t::BucketResult& b : t::compare_buckets(d.report(), s, layer, name, dev, want)) {
                if (!bounded) {
                    report(b.line, b.miss, false);
                }
                if (worst != nullptr) {
                    worst->add(b, layer, g.set());
                }
            }
        }
    }
    if (!bounded) {
        for (const auto& [name, c] : got) {
            CAPTURE(name);
            CHECK(std::all_of(c.values.begin(), c.values.end(), [](float v) { return std::isfinite(v); }));
        }
    }
    return {.got = got, .own = std::move(own)};
}

// ---- QSA/BREADTH: hand-made steps on 3 sets at C 4,096 (padded rows, set independence)

constexpr int kSets = 3;
constexpr std::int64_t kSmallC = 4096;
constexpr int kLayer = 3;

t::Fixture& small_fixture() {
    return t::Fixture::get({.layers = {kLayer}, .top = false, .sessions = kSets, .context_length = kSmallC});
}

// A hand-made step's rows (per-row fields set), s1's ids.
struct StepRows {
    std::vector<std::int32_t> ids, sessions;
    std::vector<std::int64_t> positions;
    std::vector<ttiom::dense::Mode> modes;

    void add(const t::Golden& g, int set, std::int64_t p, ttiom::dense::Mode mode) {
        ids.push_back(g.tokens().at(static_cast<std::size_t>(p)));
        sessions.push_back(set);
        positions.push_back(p);
        modes.push_back(mode);
    }
    ttiom::dense::Step step() const {
        return {
            .mode = modes.front(),
            .tokens = ids,
            .start_pos = positions.front(),
            .logits = ttiom::dense::Logits::Last,
            .sessions = sessions,
            .positions = positions,
            .modes = modes};
    }
};

// One step of QSA at kDecodeR: attn_x and attn_x32 [32, 2,048], the valid rows golden attn.x at their positions, the
// padded rows golden attn.x of s1's positions 0, 1, … (non-zero, not the driver's zeros); own picks (no feed),
// captured with attn.y.
struct StepOut {
    std::map<std::string, t::Captured> got;
    std::vector<std::int32_t> picks;  // [rows, kQsaPicks]
};
StepOut qsa_step(t::Driver& d, const StepRows& rows) {
    std::vector<std::int32_t> picks;
    const auto got = d.run_step(rows.step(), t::kDecodeR, {"attn.y"}, [&](t::StepContext& c) {
        q::Buffers& b = c.program.buffers();
        t::HostTensor<float> x = c.golden("attn.x");
        const t::HostTensor<float> pad = d.golden().rows(kLayer, "attn.x", 0, t::kDecodeR - c.rows);
        x.data.insert(x.data.end(), pad.data.begin(), pad.data.end());
        x.shape[0] = t::kDecodeR;
        c.write(b.attn_x, x);
        c.write(b.attn_x32, x);
        d.eager().probe(q::kQsaOwnPicks, kLayer);
        c.program.slots().qsa->run(kLayer);
        c.point("attn.y", b.attn_y);
        const std::span<const std::int32_t> p = d.eager().probed_indices(q::kQsaOwnPicks, kLayer);
        picks.assign(p.begin(), p.end());
    });
    return {.got = got, .picks = std::move(picks)};
}

void load_golden(t::Fixture& f, const t::Golden& g, int set, std::int64_t R) {
    t::load_qsa_rows(state(f), q::qsa_index(f.recipe().args(), kLayer), set, t::golden_qsa_rows(g, kLayer, R));
}

// Bytes of `a` and `b` that differ, outside the byte ranges `allowed` (offset, size); the first printed.
std::size_t differing(
    std::span<const std::byte> a,
    std::span<const std::byte> b,
    const std::vector<std::pair<std::size_t, std::size_t>>& allowed,
    const std::string& what) {
    REQUIRE(a.size() == b.size());
    std::vector<bool> skip(a.size(), false);
    for (const auto& [at, n] : allowed) {
        std::fill_n(skip.begin() + static_cast<std::ptrdiff_t>(at), n, true);
    }
    std::size_t count = 0;
    for (std::size_t j = 0; j < a.size(); ++j) {
        if (!skip[j] && a[j] != b[j]) {
            if (count == 0) {
                MESSAGE(what << ": first differing byte at " << j);
            }
            ++count;
        }
    }
    return count;
}

// The byte ranges of row r of every page of K's or V's read_qsa_bytes at R = S (head 0's pages, then head 1's).
std::vector<std::pair<std::size_t, std::size_t>> kv_row_bytes(const q::QsaState& s, std::int64_t r) {
    const std::size_t page = t::tile_page_bytes(s.format().dtype);
    const std::int64_t pages_per_head = s.S() / 32 * 8;
    std::vector<std::pair<std::size_t, std::size_t>> out;
    for (std::int64_t g = 0; g < 2; ++g) {
        for (std::int64_t tc = 0; tc < 8; ++tc) {
            const auto p = static_cast<std::size_t>((g * pages_per_head) + ((r / 32) * 8) + tc);
            for (const auto& [at, n] : t::tile_row_bytes(s.format().dtype, static_cast<int>(r % 32))) {
                out.emplace_back((p * page) + at, n);
            }
        }
    }
    return out;
}

// The bytes of rows [from, to) of the pooled pages read_qsa_bytes gives (tile row 0 … , 4 column tiles each).
std::vector<std::byte> pooled_rows(const q::QsaState& s, const std::vector<std::byte>& pooled, int from, int to) {
    const std::size_t page = t::tile_page_bytes(s.format().dtype);
    std::vector<std::byte> out;
    for (int r = from; r < to; ++r) {
        for (int tc = 0; tc < 4; ++tc) {
            const std::size_t p = static_cast<std::size_t>(((r / 32) * 4) + tc) * page;
            for (const auto& [at, n] : t::tile_row_bytes(s.format().dtype, r % 32)) {
                out.insert(
                    out.end(),
                    pooled.begin() + static_cast<std::ptrdiff_t>(p + at),
                    pooled.begin() + static_cast<std::ptrdiff_t>(p + at + n));
            }
        }
    }
    return out;
}

// ---- QSA/BREADTH: the sweep

// Every QSA layer of `layers` × {s1 F1, s1 F2, l1 from state/2048} on one fixture at C 131,072 in `format`: its
// QsaState in `dtype` (Prompt Cache format `pc`), load_report().kv printed against QsaState::bytes_for, every point
// bounded, the worst numbers printed at the end.
void breadth(const std::vector<int>& layers, const std::string& format, ttnn::DataType dtype, std::uint32_t pc) {
    t::Fixture& f = t::Fixture::get({.layers = layers, .top = false, .kv_format = format});
    q::QsaState& st = state(f);
    CHECK(st.format().dtype == dtype);
    CHECK(st.format().format == pc);
    for (int i = 0; i < q::kQsaLayers; ++i) {
        CAPTURE(i);
        CHECK(st.k(i).dtype() == dtype);
        CHECK(st.v(i).dtype() == dtype);
        CHECK(st.pooled(i).dtype() == dtype);
    }
    const std::size_t formula =
        q::QsaState::bytes_for({.context_length = f.config().context_length, .format = st.format()});
    const std::size_t kv = f.load_report().kv;
    MESSAGE(
        format << " at C " << f.config().context_length << ", N 1: load_report().kv " << kv
               << " B; QsaState::bytes_for " << formula << " B; difference " << static_cast<std::int64_t>(kv - formula)
               << " B");
    CHECK(kv >= formula);
    Worst worst;
    for (const int layer : layers) {
        MESSAGE(format << " s1 L" << layer << " F1: Chunk [0, 96) + Decode");
        qsa_case(f, "s1", layer, schedule("s1", 0), {96, 99, 104}, true, &worst);
        MESSAGE(format << " s1 L" << layer << " F2: Rows32 [0, 64) + Score16 [64, 96) + Decode");
        qsa_case(f, "s1", layer, schedule("s1", 1), {64, 96, 99, 104}, true, &worst);
        MESSAGE(format << " l1 L" << layer << ": state/2048, Chunk [2048, 2560) + Decode");
        qsa_case(f, "l1", layer, schedule("l1", 0), {2560, 2563, 2568}, true, &worst);
    }
    worst.print(format);
}

std::vector<int> qsa_layers() { return {t::kQsaLayers.begin(), t::kQsaLayers.end()}; }

}  // namespace

TEST_SUITE("stage") {
    // rope32's x·T at R 32 over H > 2 heads runs on the flat [1,1,H·32,64] page view of the same pages (qsa.cpp): each
    // output tile is the same K = 2 tile dot product as the batched [1,H,32,64] call's, so the two are bitwise equal,
    // for the fp32 x_lo and the bf16 x_hi, at 16 heads (q) and 4 (the indexer's q).
    TEST_CASE("qsa rope32: the flat view's x·T equals the batched [1,H,32,64] matmul bitwise at H 16 and 4") {
        ttnn::MeshDevice& d = td::device();
        std::vector<bfloat16> swap(64 * 64, bfloat16(0.0f));  // a pair swap with a sign, as trans_matrix64's kind
        for (std::size_t i = 0; i < 64; i += 2) {
            swap[(i * 64) + i + 1] = bfloat16(1.0f);
            swap[((i + 1) * 64) + i] = bfloat16(-1.0f);
        }
        const auto spec = [](ttnn::Shape shape, ttnn::DataType dtype) {
            return tt::tt_metal::TensorSpec(
                std::move(shape),
                tt::tt_metal::TensorLayout(
                    dtype, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
        };
        const ttnn::Tensor trans =
            ttnn::Tensor::from_vector(swap, spec(ttnn::Shape({1, 1, 64, 64}), ttnn::DataType::BFLOAT16), &d);
        const ttnn::ComputeKernelConfig config = ttiom::dense::matmul_config(tt::tt_metal::MathFidelity::HiFi4);
        std::mt19937 gen(7);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (const std::uint32_t H : {16U, 4U}) {
            for (const ttnn::DataType dtype : {ttnn::DataType::FLOAT32, ttnn::DataType::BFLOAT16}) {
                CAPTURE(H);
                std::vector<float> v(std::size_t{H} * 32 * 64);
                for (float& x : v) {
                    x = dist(gen);
                }
                const ttnn::Tensor x = ttnn::typecast(
                    ttnn::Tensor::from_vector(v, spec(ttnn::Shape({1, H, 32, 64}), ttnn::DataType::FLOAT32), &d),
                    dtype);
                const auto call = [&](const ttnn::Tensor& a, const ttnn::Tensor& out) {
                    ttnn::matmul(
                        a,
                        trans,
                        false,
                        false,
                        std::nullopt,
                        ttnn::DataType::FLOAT32,
                        std::nullopt,
                        std::nullopt,
                        config,
                        std::nullopt,
                        std::nullopt,
                        out);
                };
                const ttnn::Tensor batched = ttnn::zeros(
                    ttnn::Shape({1, H, 32, 64}),
                    ttnn::DataType::FLOAT32,
                    ttnn::Layout::TILE,
                    std::ref(d),
                    tt::tt_metal::MemoryConfig{});
                const ttnn::Tensor flat = ttnn::zeros(
                    ttnn::Shape({1, H, 32, 64}),
                    ttnn::DataType::FLOAT32,
                    ttnn::Layout::TILE,
                    std::ref(d),
                    tt::tt_metal::MemoryConfig{});
                const ttnn::Shape view({1, 1, H * 32, 64});
                call(x, batched);
                call(ttiom::dense::page_view(x, view), ttiom::dense::page_view(flat, view));
                const std::vector<float> a = t::read_floats(batched), b = t::read_floats(flat);
                REQUIRE(a.size() == b.size());
                CHECK(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
            }
        }
    }

    TEST_CASE("qsa: s1 layer 3 F2, golden picks fed: every point, own top-k, state at 64, 96, 99, 104") {
        qsa_case(fixture({3}), "s1", 3, schedule("s1", 1), {64, 96, 99, 104}, true);
    }

    TEST_CASE(
        "qsa: s1 layer 3 F1 (the R 512 chunk shape), golden picks fed: every point, own top-k, state at 96, 99, "
        "104") {
        qsa_case(fixture({3}), "s1", 3, schedule("s1", 0), {96, 99, 104}, true);
    }

    // QSA/BREADTH: a set at P = 66 (P mod 4 = 2, state/64 then decode of 64, 65), then one valid row and 31 padded
    // rows of non-zero inputs. Every set's K, V and pooled keys and the whole tail tensor (sets 0–2) read back
    // bitwise as before but the row's own targets: K/V row 66 of set 1 (both heads; tile row 2's bytes of the row)
    // and its tail slot 3·1 + 2. Then the targets hold the step's row. The fixture's options (C 4,096, 3 sets).
    TEST_CASE("qsa: padded rows: one valid row (set 1 at 66) and 31 padded rows write only the row's own targets") {
        t::Fixture& f = small_fixture();
        q::QsaState& st = state(f);
        CHECK(f.config().context_length == kSmallC);
        REQUIRE(st.S() == kSmallC);
        REQUIRE(st.sets() == kSets);
        CHECK(st.format().dtype == ttnn::DataType::BFLOAT8_B);  // kv_format unset: the key's default
        const int i = q::qsa_index(f.recipe().args(), kLayer);
        t::Driver d(f, "s1", kLayer);
        const t::Golden& g = d.golden();
        load_golden(f, g, 1, 64);
        for (const std::int64_t p : {64, 65}) {
            StepRows r;
            r.add(g, 1, p, ttiom::dense::Mode::Decode);
            qsa_step(d, r);
        }
        std::vector<t::QsaBytes> before;
        for (int u = 0; u < kSets; ++u) {
            before.push_back(t::read_qsa_bytes(st, i, u, st.S()));
        }
        StepRows row;
        row.add(g, 1, 66, ttiom::dense::Mode::Prefill);
        qsa_step(d, row);
        constexpr std::size_t kTailRow = 128 * sizeof(float);
        for (int u = 0; u < kSets; ++u) {
            CAPTURE(u);
            const t::QsaBytes after = t::read_qsa_bytes(st, i, u, st.S());
            const auto own = [&](auto ranges) { return u == 1 ? ranges : decltype(ranges){}; };
            const std::string set = "set " + std::to_string(u);
            const std::size_t k = differing(after.k, before[u].k, own(kv_row_bytes(st, 66)), set + " K");
            const std::size_t v = differing(after.v, before[u].v, own(kv_row_bytes(st, 66)), set + " V");
            const std::size_t pooled = differing(after.pooled, before[u].pooled, {}, set + " pooled keys");
            const std::size_t tail = differing(
                after.tail,
                before[u].tail,
                own(std::vector<std::pair<std::size_t, std::size_t>>{{2 * kTailRow, kTailRow}}),
                set + " tail");
            MESSAGE(
                "padded rows: " << set << " bytes changed outside the valid row's targets: K " << k << " V " << v
                                << " pooled " << pooled << " tail " << tail);
            CHECK(k == 0);
            CHECK(v == 0);
            CHECK(pooled == 0);
            CHECK(tail == 0);
            if (u == 1) {
                CHECK(differing(after.k, before[u].k, {}, "set 1 K row 66") > 0);
                CHECK(differing(after.v, before[u].v, {}, "set 1 V row 66") > 0);
            }
        }
        // The targets hold the step's row: K/V row 66 against golden kv, tail slot 2 against indexer.qk's raw keys.
        const t::QsaRows rows = t::read_qsa_rows(st, i, 1, 67);
        const std::optional<double> bound = t::point_bound("indexer.keys", 0);
        REQUIRE(bound.has_value());
        const auto check = [&](const std::string& what, std::span<const float> dev, std::span<const float> want) {
            const td::Metrics m = td::compare(dev, want);
            report(t::report_line("s1 L3 set 1 " + what, m, std::nullopt, bound), !(m.rel_l2 <= *bound), true);
        };
        check("K row 66", std::span(rows.k).subspan(66 * 512, 512), g.kv(kLayer, "qsa.k", 66, 1).data);
        check("V row 66", std::span(rows.v).subspan(66 * 512, 512), g.kv(kLayer, "qsa.v", 66, 1).data);
        const std::vector<float> qk = g.rows(kLayer, "indexer.qk", 66, 1).data;
        check("tail slot 2", std::span(rows.tail).subspan(2 * 128, 128), std::span(qk).subspan(512, 128));
    }

    // QSA/BREADTH: s1 [64, 96) as two Score16 steps from state/64, (a) in set 0 at rows 0–15 beside padded rows, (b)
    // in set 2 at rows 0–15 beside a decode row of set 1 (positions 0, 1: set 1 reads only rows it wrote) and padded
    // rows; non-zero inputs everywhere, own picks (windows and list entries at u ≠ 0). attn.y rows, own picks less
    // u·S/4, K/V pages of rows [0, 96), pooled keys [0, 24) bitwise equal; 0 valid tail slots at 96.
    TEST_CASE("qsa: set independence: s1 [64, 96) as Score16 in set 0 and in set 2 beside set 1: bitwise equal") {
        t::Fixture& f = small_fixture();
        q::QsaState& st = state(f);
        const int i = q::qsa_index(f.recipe().args(), kLayer);
        const std::int64_t quarter = st.S() / 4;
        t::Driver d(f, "s1", kLayer);
        const t::Golden& g = d.golden();
        load_golden(f, g, 0, 64);
        load_golden(f, g, 2, 64);
        std::vector<StepOut> a, b;
        for (int k = 0; k < 2; ++k) {
            StepRows r;
            for (std::int64_t p = 64 + (16 * k); p < 80 + (16 * k); ++p) {
                r.add(g, 0, p, ttiom::dense::Mode::Score);
            }
            a.push_back(qsa_step(d, r));
        }
        const t::QsaBytes sa = t::read_qsa_bytes(st, i, 0, 96);
        for (int k = 0; k < 2; ++k) {
            StepRows r;
            for (std::int64_t p = 64 + (16 * k); p < 80 + (16 * k); ++p) {
                r.add(g, 2, p, ttiom::dense::Mode::Score);
            }
            r.add(g, 1, k, ttiom::dense::Mode::Decode);
            b.push_back(qsa_step(d, r));
        }
        const t::QsaBytes sb = t::read_qsa_bytes(st, i, 2, 96);
        for (std::size_t k = 0; k < 2; ++k) {
            CAPTURE(k);
            const t::Captured& ya = a[k].got.at("attn.y");
            const t::Captured& yb = b[k].got.at("attn.y");
            const auto w = static_cast<std::size_t>(ya.width);
            REQUIRE(yb.width == ya.width);
            REQUIRE(ya.values.size() == 16 * w);
            REQUIRE(yb.values.size() == 17 * w);
            const bool y_equal = std::memcmp(ya.values.data(), yb.values.data(), 16 * w * sizeof(float)) == 0;
            const td::Metrics m = td::compare(std::span(yb.values).first(16 * w), ya.values);
            MESSAGE(
                "set independence: step " << k << " attn.y rows 0–15 "
                                          << std::string(y_equal ? "bitwise equal" : "DIFFER") << " (max_abs "
                                          << m.max_abs << ")");
            CHECK(y_equal);
            REQUIRE(a[k].picks.size() == 16 * static_cast<std::size_t>(t::kQsaPicks));
            REQUIRE(b[k].picks.size() == 17 * static_cast<std::size_t>(t::kQsaPicks));
            std::vector<std::int32_t> pb(b[k].picks.begin(), b[k].picks.begin() + (16 * t::kQsaPicks));
            for (std::int32_t& x : pb) {
                x = x == -1 ? -1 : static_cast<std::int32_t>(x - (2 * quarter));
            }
            CHECK(pb == a[k].picks);
        }
        const bool k_equal = sa.k == sb.k, v_equal = sa.v == sb.v;
        const bool pooled_equal = pooled_rows(st, sa.pooled, 0, 24) == pooled_rows(st, sb.pooled, 0, 24);
        MESSAGE(
            "set independence: set 0 against set 2 at 96: K rows [0, 96) "
            << std::string(k_equal ? "equal" : "DIFFER") << ", V " << std::string(v_equal ? "equal" : "DIFFER")
            << ", pooled keys [0, 24) " << std::string(pooled_equal ? "equal" : "DIFFER") << "; valid tail slots "
            << 96 % 4);
        CHECK(k_equal);
        CHECK(v_equal);
        CHECK(pooled_equal);
    }
}  // TEST_SUITE

TEST_SUITE("full") {
    // QSA/STAGE review R1-3 and R2-1: at N 8 sets (S 131,072) the chunk shape scores in blocks of 64 rows
    // (qsa_score_rows), the path a multi-Session prefill takes, and F1's chunk rows 64–95 fall in block 1; set 0 then
    // holds what N 1's does, so every point and the own picks equal the whole-R run's (B = R at N 1).
    TEST_CASE("qsa: row-block scoring (B < R): s1 layer 3 F1 at N 8 sets against N 1, bitwise, rows in block 1") {
        constexpr int kManySets = 8;
        t::Fixture& one = fixture({3});
        t::Fixture& many = fixture({3}, std::nullopt, kManySets);
        const auto T = [&](t::Fixture& f) { return static_cast<std::uint64_t>(state(f).pooled(0).logical_shape()[2]); };
        REQUIRE(state(many).sets() == kManySets);
        const std::uint32_t whole_rows = q::qsa_score_rows(t::kChunkR, T(one));
        const std::uint32_t B = q::qsa_score_rows(t::kChunkR, T(many));
        REQUIRE(whole_rows == t::kChunkR);
        MESSAGE("s1 L3 F1 at N 1: B " << whole_rows << "; at N " << kManySets << ": B " << B);
        const t::Schedule& s = schedule("s1", 0);
        const CaseResult whole = qsa_case(one, "s1", 3, s, {96, 99, 104}, true);
        const CaseResult blocks = qsa_case(many, "s1", 3, s, {96, 99, 104}, true);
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
            MESSAGE("s1 L3 F1 " << name << ": N " << kManySets << " (row blocks) against N 1: max_abs " << m.max_abs);
            CHECK(b.values == w.values);
        }
    }

    TEST_CASE("qsa: s1 layer 3 F1 at Precision{} (bf16 activations): printed only, every value finite") {
        qsa_case(fixture({3}, q::Precision{}), "s1", 3, schedule("s1", 0), {96, 99, 104}, false);
    }

    // QSA/BREADTH: every QSA layer × {s1 F1, s1 F2, l1 from state/2048}, one fixture per KV format at C 131,072.
    TEST_CASE("qsa: breadth bfp8_b: every QSA layer, s1 F1 and F2, l1 from state/2048; worst numbers printed") {
        breadth(qsa_layers(), "bfp8_b", ttnn::DataType::BFLOAT8_B, 2);
    }

    TEST_CASE("qsa: breadth bf16: every QSA layer, s1 F1 and F2, l1 from state/2048; worst numbers printed") {
        breadth(qsa_layers(), "bf16", ttnn::DataType::BFLOAT16, 3);
    }
}  // TEST_SUITE
