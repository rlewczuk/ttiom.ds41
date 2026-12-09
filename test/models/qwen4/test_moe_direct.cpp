// SPDX-License-Identifier: Apache-2.0

// Qwen's MoeStep on the real Coded Pack (007-QWEN4-35B/QWEN-STACK/MOE/MODEL): the MoE test kit at GR's
// shape().moe with the MXFP4 Host Form on $TTIOM_QWEN4_MODEL_DIR's coded-pack.gguf, fed refdata-qwen4's golden
// ffn.x, router.picks and router.weights at qwen4-fast's layers and calls (the distinct steps of its schedules: s1 at
// {0, 1, 2, 3, 39}, l1 from 2,048 at {3, 39}). One MoeStep per placement over all selected layers (all Hot: every
// expert the layer's calls pick; mixed: every second of them by pick count; all Cold: no slot; budget 0: the default
// policy with no cache), in two phases:
// - direct: MoeStep's hook phases called directly (test/moe/support/direct_call.hpp), each call against the separate
//   Hot + Cold sums of its split, DEVEXP's fp32 emulation on the Coded Pack's pages, and (all Hot) golden routed.out;
//   budget 0 bit for bit against all Cold;
// - driver: the same calls through the stage-test driver with the MoeStep as its moe_hook: segment_b (Shared Expert,
//   then the Hot Experts on moe_x()), cold, moe_combine and ffn_combine; routed.out bit for bit the direct phase's,
//   and ffn.y against the emulated routed + sigmoid(golden shared.gate) · golden shared.out within
//   max(kPointFloor, kPointFactor c). Every number is printed (with c where there is one); no bound is loosened.
// TTIOM_QWEN4_MOE_DIRECT_LAYERS (a comma list of qwen4-fast's layers) narrows the layers while developing.

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>

#include "act_quant.hpp"
#include "direct_call.hpp"
#include "driver.hpp"
#include "metrics.hpp"
#include "moe_stack.hpp"
#include "temp_dir.hpp"
#include "ttiom/devexp/hot_expert_ffn.hpp"
#include "ttiom/host/host_form.hpp"

namespace {

namespace moe = ttiom::test::moe;
namespace devexp = ttiom::test::devexp;
namespace q = ttiom::models::qwen4;
namespace t = ttiom::test::qwen4;
using ttiom::HotExpertFfn;
using ttiom::MoeStep;
using ttiom::dense::Mode;
using ttiom::test::dense::pcc;
using ttiom::test::dense::rel_l2;
using Call = ttiom::test::moe::DirectCall;
using Clock = std::chrono::steady_clock;

constexpr int kEmulationGroup = 64;     // experts decoded at a time (≈ 0.8 GB of fp32)
constexpr double kHostBound = 1e-3;     // MoeStep against the separate sums of the same split
constexpr double kEmuBound = 0.03;      // all Hot and mixed against the emulation (MXFP4 on the device)
constexpr double kEmuColdBound = 0.01;  // all Cold against the emulation (the host's MXFP4 kernel)
constexpr double kEmuPcc = 0.9995;
constexpr double kGoldenMargin = 0.02;  // all Hot: device error to golden ≤ the emulation's + this
constexpr double kShareMin = 0.35, kShareMax = 0.65, kBothMin = 0.80;  // mixed (DeepSeek's moe_direct)
constexpr float kSentinel = 7.25F;  // out before each direct call: padding rows must read back 0
const std::vector<std::string> kPoints = {"routed.out", "ffn.y"};

double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

// ---- Layers and sets

std::vector<int> selected_layers() {
    static const std::vector<int> layers = [] {
        std::vector<int> out{0, 1, 2, 3, 39};  // qwen4-fast's
        const char* env = std::getenv("TTIOM_QWEN4_MOE_DIRECT_LAYERS");
        if (env != nullptr && *env != '\0') {
            std::vector<int> narrowed;
            std::stringstream s(env);
            for (std::string item; std::getline(s, item, ',');) {
                const int l = std::stoi(item);
                if (std::find(out.begin(), out.end(), l) == out.end()) {
                    throw std::invalid_argument("TTIOM_QWEN4_MOE_DIRECT_LAYERS: " + item + " is no qwen4-fast layer");
                }
                narrowed.push_back(l);
            }
            std::sort(narrowed.begin(), narrowed.end());
            out = narrowed;
        }
        return out;
    }();
    return layers;
}

// One qwen4-fast per-layer run: its set, schedules, the selected layers among its own, and its distinct steps.
struct SetRun {
    std::string set;
    std::vector<t::Schedule> schedules;
    std::vector<int> layers;
    std::vector<t::PlannedStep> steps;
    const t::Golden* golden;
};

const std::vector<SetRun>& sets() {
    static const std::vector<SetRun> all = [] {
        static std::map<std::string, t::Golden> goldens;
        std::vector<SetRun> out;
        for (const t::Run& r : t::qwen4_fast().runs) {
            SetRun s{.set = r.set, .schedules = r.schedules, .layers = {}, .steps = {}, .golden = nullptr};
            for (const int l : r.layers) {
                const std::vector<int>& sel = selected_layers();
                if (std::find(sel.begin(), sel.end(), l) != sel.end()) {
                    s.layers.push_back(l);
                }
            }
            if (s.layers.empty()) {
                continue;
            }
            std::set<std::tuple<std::int64_t, std::int64_t, t::Shape>> seen;
            for (const t::Schedule& sc : r.schedules) {
                for (const t::PlannedStep& p : sc.steps(t::kChunkR)) {
                    if (seen.insert({p.start, p.rows, p.shape}).second) {
                        s.steps.push_back(p);
                    }
                }
            }
            if (!goldens.contains(r.set)) {
                goldens.emplace(r.set, t::Golden::open(r.set));
            }
            s.golden = &goldens.at(r.set);
            out.push_back(std::move(s));
        }
        return out;
    }();
    return all;
}

// ---- The fixture and the shape

t::Fixture& fixture() { return t::Fixture::get({.layers = {0, 1, 2, 3, 39}}); }
const ttiom::moe::MoeShape& shape() { return fixture().recipe().shape().moe; }
int dim() { return shape().dim; }
int top_k() { return shape().k; }

std::string shape_name(t::Shape s) {
    switch (s) {
        case t::Shape::Chunk: return "Chunk";
        case t::Shape::Rows32: return "Rows32";
        case t::Shape::Score16: return "Score16";
        case t::Shape::Decode: return "Decode";
    }
    return "?";
}

Mode mode_of(t::Shape s) {
    switch (s) {
        case t::Shape::Score16: return Mode::Score;
        case t::Shape::Decode: return Mode::Decode;
        default: return Mode::Prefill;
    }
}

// ---- The calls: golden ffn.x (bf16), router.picks and router.weights of each distinct step

Call read_call(const SetRun& s, int layer, const t::PlannedStep& p) {
    const t::Golden& g = *s.golden;
    const auto first = static_cast<int>(p.start), rows = static_cast<int>(p.rows);
    Call c{
        .what = s.set + " " + shape_name(p.shape) + " @" + std::to_string(first),
        .mode = mode_of(p.shape),
        .R = p.shape == t::Shape::Chunk ? t::kChunkR : t::kDecodeR,
        .first = first,
        .rows = rows};
    c.tokens.assign(g.tokens().begin() + first, g.tokens().begin() + first + rows);
    const std::vector<float> x = g.rows(layer, "ffn.x", first, rows).data;
    c.x.resize(x.size());
    c.x_bf16.resize(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        const std::uint16_t b = devexp::float_to_bf16(x[i]);  // the bf16 the driver writes into ffn_x
        c.x_bf16[i] = std::bit_cast<bfloat16>(b);
        c.x[i] = devexp::bf16_to_float(b);
    }
    const std::vector<std::int64_t> picks = g.index_rows(layer, "router.picks", first, rows).data;
    c.picks.assign(picks.begin(), picks.end());
    c.weights = g.rows(layer, "router.weights", first, rows).data;
    REQUIRE(c.x.size() == static_cast<std::size_t>(rows) * static_cast<std::size_t>(dim()));
    REQUIRE(c.picks.size() == static_cast<std::size_t>(rows) * static_cast<std::size_t>(top_k()));
    REQUIRE(c.weights.size() == c.picks.size());
    return c;
}

const std::vector<Call>& calls(std::size_t si, int layer) {
    static std::map<std::pair<std::size_t, int>, std::vector<Call>> cache;
    const auto key = std::pair{si, layer};
    auto it = cache.find(key);
    if (it == cache.end()) {
        std::vector<Call> out;
        for (const t::PlannedStep& p : sets()[si].steps) {
            out.push_back(read_call(sets()[si], layer, p));
        }
        it = cache.emplace(key, std::move(out)).first;
    }
    return it->second;
}

// The index of the call of a driver step (first, rows) in calls(si, layer).
std::size_t call_index(std::size_t si, int layer, std::int64_t first, int rows) {
    const std::vector<Call>& cs = calls(si, layer);
    for (std::size_t i = 0; i < cs.size(); ++i) {
        if (cs[i].first == first && cs[i].rows == rows) {
            return i;
        }
    }
    throw std::logic_error("no call at " + std::to_string(first) + " of " + std::to_string(rows) + " rows");
}

// U: the experts the layer's calls of every set pick, ascending; and their pick counts.
std::map<int, int> pick_counts(int layer) {
    std::map<int, int> count;
    for (std::size_t si = 0; si < sets().size(); ++si) {
        const std::vector<int>& ls = sets()[si].layers;
        if (std::find(ls.begin(), ls.end(), layer) == ls.end()) {
            continue;
        }
        for (const Call& c : calls(si, layer)) {
            for (const std::int32_t e : c.picks) {
                ++count[e];
            }
        }
    }
    return count;
}

// ---- Placements (load order = the given order; empty at the layers not selected)

std::vector<int> all_hot(int layer) {
    std::vector<int> u;
    for (const auto& [e, n] : pick_counts(layer)) {
        u.push_back(e);
    }
    return u;
}

// U by pick count, descending, ties to the lower id; every second one from the first (DeepSeek's rule).
std::vector<int> mixed(int layer) {
    const std::map<int, int> count = pick_counts(layer);
    std::vector<int> u = all_hot(layer);
    std::stable_sort(u.begin(), u.end(), [&](int a, int b) { return count.at(a) > count.at(b); });
    std::vector<int> hot;
    for (std::size_t i = 0; i < u.size(); i += 2) {
        hot.push_back(u[i]);
    }
    std::sort(hot.begin(), hot.end());
    return hot;
}

std::vector<int> none(int) { return {}; }

std::vector<std::vector<int>> per_layer(std::vector<int> (*placement)(int)) {
    std::vector<std::vector<int>> hot(static_cast<std::size_t>(shape().layers));
    for (const int l : selected_layers()) {
        hot[static_cast<std::size_t>(l)] = placement(l);
    }
    return hot;
}

// ---- The kit

const std::filesystem::path& uniform_profile() {
    static const ttiom::test::TempDir tmp;
    static const std::filesystem::path p =
        moe::write_uniform_profile(tmp.path("MOE-MODEL-uniform.profile"), shape().layers, shape().experts, shape().k);
    return p;
}

moe::DirectCalls& direct_calls() { return moe::direct_calls(dim(), top_k(), {t::kDecodeR, t::kChunkR}); }

std::unique_ptr<moe::MoeStepKit> kit(moe::MoeStepOptions o) {
    o.placement.profile.shipped = uniform_profile();
    return moe::kit_or_skip(fixture().dir(), moe::KitForm{.shape = shape(), .kind = ttiom::host::FormKind::mxfp4}, o);
}

moe::MoeStepOptions forced(std::vector<int> (*placement)(int)) {
    return {.moe = {.forced = moe::forced_placement(shape(), per_layer(placement))}};
}

// The test's own HotExpertFfn for the placement's slot counts, allocated before the placement's prepare().
std::unique_ptr<HotExpertFfn> host_hot_ffn(std::vector<int> (*placement)(int)) {
    std::vector<std::uint16_t> slots;
    for (const std::vector<int>& h : per_layer(placement)) {
        slots.push_back(static_cast<std::uint16_t>(h.size()));
    }
    return moe::scan_ffn(shape(), t::kChunkR, slots);
}

// One Driver per (set, layer) with its programs at both R, made before the MoeStep (whose prepare allocates the
// Expert Cache last); destroyed after it.
struct Drivers {
    std::vector<std::tuple<std::size_t, int, std::unique_ptr<t::Driver>>> all;
};

std::unique_ptr<Drivers> make_drivers() {
    auto d = std::make_unique<Drivers>();
    for (std::size_t si = 0; si < sets().size(); ++si) {
        for (const int l : sets()[si].layers) {
            auto driver = std::make_unique<t::Driver>(fixture(), sets()[si].set, l);
            (void)driver->program(t::kDecodeR);
            (void)driver->program(t::kChunkR);
            d->all.emplace_back(si, l, std::move(driver));
        }
    }
    return d;
}

// ---- The emulation: per (set, layer), per call, once per binary

const std::vector<float>& emulated(std::size_t si, int layer, std::size_t ci) {
    static std::map<std::pair<std::size_t, int>, std::vector<std::vector<float>>> cache;
    const auto key = std::pair{si, layer};
    auto it = cache.find(key);
    if (it == cache.end()) {
        const auto t0 = Clock::now();
        it = cache
                 .emplace(
                     key, moe::emulate(fixture().dir().coded_pack(), shape(), layer, calls(si, layer), kEmulationGroup))
                 .first;
        std::clog << "qwen4_moe_direct emulation " << sets()[si].set << " L" << layer << ": " << seconds_since(t0)
                  << " s\n";
    }
    return it->second.at(ci);
}

// ---- One placement

struct LayerStats {
    std::uint64_t picks = 0, hot_picks = 0;
    int both_rows = 0, prefill_rows = 0;  // of the Prefill-mode calls (Chunk, Rows32): rows with a Hot and a Cold pick
    double worst_host = 0;
};

struct Run {
    std::map<std::pair<std::size_t, int>, std::vector<std::vector<float>>> out;  // (set, layer) → per call, valid rows
    std::map<int, LayerStats> layers;
};

void check_padding(const std::vector<float>& all, const Call& c) {
    std::size_t nonzero = 0;
    for (std::size_t i = static_cast<std::size_t>(c.rows) * static_cast<std::size_t>(dim()); i < all.size(); ++i) {
        nonzero += all[i] != 0.0F ? 1 : 0;
    }
    CHECK_MESSAGE(nonzero == 0, c.what, ": ", nonzero, " non-zero values in the padding rows ", c.rows, "..", c.R - 1);
}

// Direct phase: each set's calls in order, one step over the set's layers per call; then the separate sums.
void direct_phase(const char* name, MoeStep& m, moe::MoeStepKit& k, HotExpertFfn* hot_ffn, Run& run) {
    const std::unique_ptr<ttiom::host::HostKernel> cold = k.form().make_kernel(k.pool(), t::kChunkR);
    const ttiom::MoeCounters before = m.counters();
    std::uint64_t picks = 0, hot_picks = 0;
    for (std::size_t si = 0; si < sets().size(); ++si) {
        const SetRun& s = sets()[si];
        for (std::size_t ci = 0; ci < s.steps.size(); ++ci) {
            const ttiom::dense::Step step = calls(si, s.layers.front())[ci].step();
            m.begin(step);
            for (const int l : s.layers) {
                const Call& c = calls(si, l)[ci];
                CAPTURE(l);
                CAPTURE(c.what);
                const std::vector<float> all = direct_calls().run_layer(m, l, c, step, kSentinel);
                check_padding(all, c);
                run.out[{si, l}].push_back(moe::valid_rows(all, c.rows, dim()));
            }
            m.end(step);
            if (step.mode == Mode::Prefill) {
                m.end_prompt(0);
            }
            for (const int l : s.layers) {
                const Call& c = calls(si, l)[ci];
                CAPTURE(l);
                CAPTURE(c.what);
                const moe::SplitSum split = direct_calls().split_sum(m, k, cold.get(), hot_ffn, l, c);
                LayerStats& st = run.layers[l];
                st.picks += c.picks.size();
                st.hot_picks += split.hot;
                picks += c.picks.size();
                hot_picks += split.hot;
                if (c.mode == Mode::Prefill) {
                    for (int r = 0; r < c.rows; ++r) {
                        const auto i = static_cast<std::size_t>(r);
                        st.both_rows += split.row_hot[i] > 0 && split.row_cold[i] > 0 ? 1 : 0;
                    }
                    st.prefill_rows += c.rows;
                }
                const double err = rel_l2(run.out[{si, l}][ci], split.sum);
                CHECK_MESSAGE(err <= kHostBound, c.what, ": rel L2 ", err, " to the host sum");
                st.worst_host = std::max(st.worst_host, err);
            }
        }
    }
    const ttiom::MoeCounters after = m.counters();
    CHECK(after.routed_picks - before.routed_picks == picks);
    CHECK(after.hot_picks - before.hot_picks == hot_picks);
    for (const auto& [l, st] : run.layers) {
        std::clog << "qwen4_moe_direct " << name << " L" << l << ": " << m.cache().slots(l).count << " slots, Hot "
                  << st.hot_picks << " of " << st.picks << " picks, worst rel L2 to the host sum " << st.worst_host
                  << " (bound " << kHostBound << ")\n";
    }
}

// Against the emulation: every call's rel L2 (and PCC); all Hot also against golden routed.out.
void check_emulation(const char* name, const Run& run, double bound, bool check_pcc, bool golden_margin) {
    double worst = 0, least = 1, margin = -1e9, worst_dev = 0, worst_emu = 0;
    for (const auto& [key, outs] : run.out) {
        const auto [si, l] = key;
        for (std::size_t ci = 0; ci < outs.size(); ++ci) {
            const Call& c = calls(si, l)[ci];
            CAPTURE(l);
            CAPTURE(c.what);
            const std::vector<float>& emu = emulated(si, l, ci);
            const double e = rel_l2(outs[ci], emu), p = pcc(outs[ci], emu);
            CHECK_MESSAGE(e <= bound, c.what, ": rel L2 ", e, " to the emulation, bound ", bound);
            if (check_pcc) {
                CHECK_MESSAGE(p >= kEmuPcc, c.what, ": PCC ", p, " to the emulation, bound ", kEmuPcc);
            }
            worst = std::max(worst, e);
            least = std::min(least, p);
            if (golden_margin) {
                const std::vector<float> golden = sets()[si].golden->rows(l, "routed.out", c.first, c.rows).data;
                const double e_dev = rel_l2(outs[ci], golden), e_emu = rel_l2(emu, golden);
                std::clog << "qwen4_moe_direct " << name << " L" << l << " " << c.what << ": to golden routed.out "
                          << "device " << e_dev << ", emulation " << e_emu << " (bound emulation + " << kGoldenMargin
                          << ")\n";
                CHECK_MESSAGE(
                    e_dev <= e_emu + kGoldenMargin, c.what, ": device ", e_dev, ", emulation ", e_emu, " to golden");
                margin = std::max(margin, e_dev - e_emu);
                worst_dev = std::max(worst_dev, e_dev);
                worst_emu = std::max(worst_emu, e_emu);
            }
        }
    }
    std::clog << "qwen4_moe_direct " << name << ": worst rel L2 to the emulation " << worst << " (bound " << bound
              << "), least PCC " << least;
    if (check_pcc) {
        std::clog << " (bound " << kEmuPcc << ")";
    }
    if (golden_margin) {
        std::clog << "; to golden routed.out: device worst " << worst_dev << ", emulation worst " << worst_emu
                  << ", largest device - emulation " << margin << " (bound " << kGoldenMargin << ")";
    }
    std::clog << "\n";
}

// Driver phase: each (set, layer)'s schedules through Driver::run with the MoeStep as moe_hook.
void driver_phase(const char* name, MoeStep& m, Drivers& drivers, const Run& run) {
    std::size_t steps = 0, differing = 0;
    std::string misses;
    for (auto& [si, l, dp] : drivers.all) {
        t::Driver& d = *dp;
        const std::size_t set = si;
        const int layer = l;
        CAPTURE(layer);
        for (const t::Schedule& s : sets()[set].schedules) {
            d.moe_hook = &m;
            const auto got = d.run(
                s,
                {},
                [&](t::StepContext& c) {
                    q::Buffers& b = c.program.buffers();
                    const int R = b.R();
                    const std::size_t ci = call_index(set, layer, c.first, c.rows);
                    const Call& call = calls(set, layer)[ci];
                    c.write(b.ffn_x, c.golden_padded("ffn.x"));
                    const ttiom::dense::MoeInput in{
                        .step = c.step,
                        .layer = layer,
                        .rows = c.rows,
                        .k = top_k(),
                        .picks = call.picks,
                        .weights = call.weights,
                        .x_host = [&call] { return std::span<const bfloat16>(call.x_bf16); }};
                    m.begin(c.step);
                    m.route(in);
                    c.program.segment_b(layer, d.hooks(R));  // the Shared Expert, then the Hot Experts on moe_x()
                    m.cold(in);
                    // Program::ffn_tail's first two steps (its third, gr_write_ffn, is GR's).
                    d.hooks(R).moe_combine(layer, b.routed);
                    c.point("routed.out", b.routed);
                    c.program.slots().ffn_combine->run(layer);
                    c.point("ffn.y", b.ffn_y);
                    m.end(c.step);
                    if (c.step.mode == Mode::Prefill) {
                        m.end_prompt(0);
                    }
                    const std::vector<float> routed = moe::valid_rows(t::read_floats(b.routed), c.rows, dim());
                    const std::vector<float>& direct = run.out.at({set, layer})[ci];
                    ++steps;
                    if (routed.size() != direct.size() ||
                        std::memcmp(routed.data(), direct.data(), routed.size() * sizeof(float)) != 0) {
                        ++differing;
                        FAIL_CHECK(
                            call.what << ": routed.out differs from the direct phase's (rel L2 "
                                      << rel_l2(routed, direct) << ")");
                    }
                },
                kPoints);
            d.moe_hook = nullptr;
            t::expect_compared(d, got, s, kPoints);

            // ffn.y against emulated routed + sigmoid(golden shared.gate) · golden shared.out, by position.
            std::map<std::int64_t, std::pair<std::size_t, int>> at;  // position → (call, row)
            const std::vector<Call>& cs = calls(set, layer);
            for (std::size_t ci = 0; ci < cs.size(); ++ci) {
                for (int r = 0; r < cs[ci].rows; ++r) {
                    at.emplace(cs[ci].first + r, std::pair{ci, r});
                }
            }
            const t::Captured& y = got.at("ffn.y");
            t::Captured want{.positions = y.positions, .values = {}, .width = y.width};
            const auto w = static_cast<std::size_t>(dim());
            REQUIRE(y.width == dim());
            for (const std::int64_t p : y.positions) {
                const auto [ci, r] = at.at(p);
                const std::vector<float>& emu = emulated(set, layer, ci);
                const float gate = d.golden().rows(layer, "shared.gate", p, 1).data.at(0);
                const std::vector<float> out = d.golden().rows(layer, "shared.out", p, 1).data;
                const double sg = 1.0 / (1.0 + std::exp(-static_cast<double>(gate)));
                for (std::size_t i = 0; i < w; ++i) {
                    want.values.push_back(static_cast<float>(
                        static_cast<double>(emu[(static_cast<std::size_t>(r) * w) + i]) + (sg * out[i])));
                }
            }
            for (const t::BucketResult& bk : t::compare_buckets(d.report(), s, layer, "ffn.y", y, want)) {
                std::optional<double> bound;
                if (bk.c) {
                    bound = std::max(t::kPointFloor, t::kPointFactor * bk.c->rel_l2);
                }
                const bool miss = !bound || !(bk.metrics.rel_l2 <= *bound) || !bk.metrics.nonfinite_equal;
                const std::string line = t::report_line(
                                             std::string(name) + " " + d.report().set() + " L" + std::to_string(layer) +
                                                 " ffn.y vs emulated " + shape_name(bk.shape),
                                             bk.metrics,
                                             bk.c,
                                             bound) +
                                         (bk.c ? "" : " [no c]") + (miss ? "  MISS" : "");
                std::clog << line << "\n";
                if (miss) {
                    misses += "\n  " + line;
                }
            }
        }
    }
    std::clog << "qwen4_moe_direct " << name << " driver: " << steps - differing << " of " << steps
              << " steps' routed.out bit for bit the direct phase's\n";
    if (!misses.empty()) {
        FAIL("ffn.y bounds missed (no bound is loosened):" << misses);
    }
}

Run run_placement(const char* name, const moe::MoeStepOptions& options, HotExpertFfn* hot_ffn, bool driver) {
    const auto t0 = Clock::now();
    // Every device buffer but the Expert Cache first: the direct calls, the drivers' programs.
    (void)direct_calls();
    std::unique_ptr<Drivers> drivers = driver ? make_drivers() : nullptr;
    Run run;
    auto k = kit(options);
    MoeStep& m = k->step();
    m.prepare(moe::direct_context(fixture().dir(), t::kDecodeR, t::kChunkR, "qwen4_moe_direct"));
    m.load_initial_experts(true);
    const double prepared = seconds_since(t0);
    direct_phase(name, m, *k, hot_ffn, run);
    const double direct = seconds_since(t0);
    if (drivers) {
        driver_phase(name, m, *drivers, run);
    }
    std::clog << "qwen4_moe_direct " << name << ": prepare+load " << prepared << " s, direct phase "
              << direct - prepared << " s, driver phase " << seconds_since(t0) - direct << " s\n";
    k.reset();  // before the drivers: the Expert Cache is the last allocation
    return run;
}

}  // namespace

TEST_SUITE("model") {
    TEST_CASE("all Hot: every picked expert Hot; against the host sum, the emulation and golden; ffn.y") {
        const auto t0 = Clock::now();
        REQUIRE(shape().k == 8);
        auto hot_ffn = host_hot_ffn(all_hot);
        const Run r = run_placement("all Hot", forced(all_hot), hot_ffn.get(), true);
        for (const auto& [l, st] : r.layers) {
            CAPTURE(l);
            CHECK(st.hot_picks == st.picks);
        }
        check_emulation("all Hot", r, kEmuBound, true, true);
        std::clog << "qwen4_moe_direct all Hot: " << seconds_since(t0) << " s\n";
    }

    TEST_CASE("mixed: every second picked expert by pick count Hot; against the host sum and the emulation; ffn.y") {
        const auto t0 = Clock::now();
        auto hot_ffn = host_hot_ffn(mixed);
        const Run r = run_placement("mixed", forced(mixed), hot_ffn.get(), true);
        for (const auto& [l, st] : r.layers) {
            CAPTURE(l);
            const double share = static_cast<double>(st.hot_picks) / static_cast<double>(st.picks);
            const double both = static_cast<double>(st.both_rows) / st.prefill_rows;
            std::clog << "qwen4_moe_direct mixed L" << l << ": Hot share " << share << " (bound " << kShareMin << " - "
                      << kShareMax << "), Prefill rows with both " << both << " of " << st.prefill_rows
                      << " rows (bound " << kBothMin << ")\n";
            CHECK(share >= kShareMin);
            CHECK(share <= kShareMax);
            CHECK(both >= kBothMin);
        }
        check_emulation("mixed", r, kEmuBound, true, false);
        std::clog << "qwen4_moe_direct mixed: " << seconds_since(t0) << " s\n";
    }

    TEST_CASE("all Cold and budget 0: no slot; against the host sum and the emulation; ffn.y; budget 0 bit for bit") {
        const auto t0 = Clock::now();
        const Run cold = run_placement("all Cold", forced(none), nullptr, true);
        for (const auto& [l, st] : cold.layers) {
            CHECK(st.hot_picks == 0);
        }
        check_emulation("all Cold", cold, kEmuColdBound, false, false);
        const Run zero =
            run_placement("budget 0", {.moe = {.reproducible = true}, .cache = {.budget_mib = 0}}, nullptr, false);
        std::size_t compared = 0, differing = 0;
        for (const auto& [key, outs] : zero.out) {
            const std::vector<std::vector<float>>& want = cold.out.at(key);
            REQUIRE(outs.size() == want.size());
            for (std::size_t ci = 0; ci < outs.size(); ++ci) {
                ++compared;
                const bool same = outs[ci].size() == want[ci].size() &&
                                  std::memcmp(outs[ci].data(), want[ci].data(), outs[ci].size() * sizeof(float)) == 0;
                differing += same ? 0 : 1;
                CHECK_MESSAGE(
                    same, "layer ", key.second, " ", calls(key.first, key.second)[ci].what, ": budget 0 differs");
            }
        }
        for (const auto& [l, st] : zero.layers) {
            CHECK(st.hot_picks == 0);
        }
        std::clog << "qwen4_moe_direct budget 0: " << compared - differing << " of " << compared
                  << " calls bit-identical to all Cold (bound: all); " << seconds_since(t0) << " s\n";
    }
}
