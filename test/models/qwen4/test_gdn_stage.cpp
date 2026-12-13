// SPDX-License-Identifier: Apache-2.0

// GDN/ROWS32, GDN/CHUNK and GDN/BREADTH: Qwen's GDN stage in its 32-row and chunk shapes
// (src/models/qwen4/dense/gdn.cpp) on the stage-test driver (support/driver.hpp), run directly
// (program.slots().gdn->run), fed golden attn.x. Suite `stage` (layer 0, 3 sets): s1's F2 schedule (Rows32 [0, 64) +
// Score16 [64, 96) + Decode) and F1 schedule (Chunk [0, 96) + Decode) in variant A, both states at the call ends
// against state/{64,96,104}; two parts against one; the stage without a GdnState and the refused chunk options; chunk
// padding invariance, the n = 2 handover, determinism and the program cache; replay = eager and no allocation. Suite
// `full` (the 30 GDN layers, 1 set): s1 at layers 0, 1, 2, 38 in F1, F2 and F3 (Rows32 [0, 64) + Chunk [64, 96) +
// Decode) and F1 at chunk R 1,024; l1 at all 30 GDN layers from state/2496, Chunk [2496, 2560) at R 2,048 + 8 decode
// steps; both variants everywhere, and in every chunk call the fused config against the phased one bitwise (the
// config rule); the transient peak and times of one layer at R 2,048 and 32 rows. Every number is printed with its c
// (bounds.hpp); no bound is loosened.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <functional>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/program_cache.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/trace.hpp>

#include "alloc_check.hpp"
#include "dense/compute_config.hpp"
#include "dense/points.hpp"
#include "dense/runtime.hpp"
#include "device_fixture.hpp"
#include "driver.hpp"
#include "models/qwen4/dense/gdn.hpp"
#include "models/qwen4/dense/gdn_state.hpp"
#include "models/qwen4/dense/program.hpp"
#include "models/qwen4/dense/testing.hpp"
#include "conv_history.hpp"
#include "stage_calls.hpp"

namespace {

namespace q = ttiom::models::qwen4;
namespace t = ttiom::test::qwen4;
using ttiom::test::dense::device;

constexpr int kLayer = 0;
constexpr std::size_t kChannels = 8192, kRecurrent = std::size_t{32} * 128 * 128, kConv = 3 * kChannels;

const std::vector<std::string> kPoints = {
    "gdn.qkv", "gdn.z", "gdn.a", "gdn.b", "gdn.g", "gdn.beta", "gdn.core", "gdn.normed", "attn.y"};

// Layer 0 and 3 state sets: one recipe for every default case.
t::Fixture& fixture() {
    return t::Fixture::get({.layers = {kLayer}, .precision = std::nullopt, .top = false, .sessions = 3});
}

// The 30 GDN layers (every layer but QSA's) and 1 state set: the breadth cases' recipe (suite `full`).
std::vector<int> gdn_layers() {
    std::vector<int> layers;
    for (int layer = 0; layer < t::kLayers; ++layer) {
        if (std::find(t::kQsaLayers.begin(), t::kQsaLayers.end(), layer) == t::kQsaLayers.end()) {
            layers.push_back(layer);
        }
    }
    return layers;
}
t::Fixture& breadth() {
    return t::Fixture::get({.layers = gdn_layers(), .precision = std::nullopt, .top = false, .sessions = 1});
}
// s1's GDN layers with gdn.* points; l1's chunk R.
constexpr std::array<int, 4> kS1Layers = {0, 1, 2, 38};
constexpr int kLongR = 2048;

q::GdnState& state(t::Fixture& f) {
    auto* s = dynamic_cast<q::GdnState*>(f.recipe().session_state().gdn.get());
    REQUIRE(s != nullptr);
    return *s;
}

void finish() { tt::tt_metal::distributed::Finish(device().mesh_command_queue(0)); }

// HF's conv state [8192, 4] → the device's history [3, 8192] (support/conv_history.hpp).
std::vector<float> hf_history(const t::HostTensor<float>& conv) { return t::gdn_hf_history(conv.data); }

// state/{R} of `layer` into `set`.
void restore(t::Fixture& f, const t::Golden& g, int set, std::int64_t R, int layer = kLayer) {
    const t::HostTensor<float> s = g.state(R, layer, "gdn.state");
    state(f).write(set, layer, s.data, hf_history(g.state(R, layer, "gdn.conv")));
}

struct States {
    std::vector<float> recurrent = std::vector<float>(kRecurrent), conv = std::vector<float>(kConv);
};

States read_states(t::Fixture& f, int set, int layer = kLayer) {
    finish();
    States s;
    state(f).read(set, layer, s.recurrent, s.conv);
    return s;
}

std::optional<t::CeilingPoint> ceiling(
    const t::CeilingReport& r, t::Phase phase, const std::string& point, int layer = kLayer) {
    return phase == t::Phase::Prefill ? r.point(t::Mode::PerLayer, std::nullopt, layer, point)
                                      : r.decode_max(t::Mode::PerLayer, layer, point);
}

// Set `set`'s Recurrent State and conv state at the driver's layer at R against state/{R}: the Recurrent State
// bounded by gdn.core's bound and c, the conv state by gdn.qkv's. A report without that point at the layer (l1's
// holds no gdn.* point) gives c = 0, so the bound is the 5e-2 floor, printed with "ceiling —".
void check_states(t::Driver& d, t::Fixture& f, int set, std::int64_t R, t::Phase phase, const std::string& what) {
    const int layer = d.layer();
    const States got = read_states(f, set, layer);
    const t::Golden& g = d.golden();
    struct Item {
        const char* name;
        const std::vector<float>& device;
        std::vector<float> golden;
        const char* point;
    };
    for (const Item& item :
         {Item{"Recurrent State", got.recurrent, g.state(R, layer, "gdn.state").data, "gdn.core"},
          Item{"conv state", got.conv, hf_history(g.state(R, layer, "gdn.conv")), "gdn.qkv"}}) {
        const ttiom::test::dense::Metrics m = ttiom::test::dense::compare(item.device, item.golden);
        const std::optional<t::CeilingPoint> c = ceiling(d.report(), phase, item.point, layer);
        const std::optional<double> bound =
            c ? t::point_bound(d.report(), phase, layer, item.point) : t::point_bound(item.point, 0.0);
        MESSAGE(t::report_line(
            what + " L" + std::to_string(layer) + " " + item.name + " at " + std::to_string(R) +
                " (c, bound: " + item.point + ")",
            m,
            c,
            bound));
        REQUIRE(bound.has_value());
        CHECK(m.nonfinite_equal);
        CHECK(m.rel_l2 <= *bound);
    }
}

std::string name(q::GdnVariant variant) { return variant == q::GdnVariant::A ? "A" : "B"; }

// Records gdn.core (o, token-major [R, 4096]: a pure permute of o) of the stage runs it sees.
class CoreSink : public ttiom::dense::PointSink {
public:
    std::vector<float> core;
    void step_begin(const ttiom::dense::Step&) override {}
    bool runs_layer(int /*layer*/) const override { return true; }
    void at_point(
        std::string_view n, int /*layer*/, ttnn::Tensor& t, int /*rows*/, const ttiom::dense::PointMap*) override {
        if (n == "gdn.core") {
            core = t::read_floats(t);
        }
    }
    void step_end() override {}
};

// The elements of a and b whose bits differ, and their largest absolute difference.
struct Diff {
    std::size_t differing = 0;
    double max_abs = 0;
};
Diff diff(std::span<const float> a, std::span<const float> b) {
    REQUIRE(a.size() == b.size());
    Diff d;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            ++d.differing;
            d.max_abs = std::max(d.max_abs, static_cast<double>(std::abs(a[i] - b[i])));
        }
    }
    return d;
}

// The config checks of a case: chunk calls, and those bitwise equal.
struct Tally {
    int calls = 0, equal = 0;

    // The summary line; with the fused config the factory's default, every call must have been equal.
    void finish(const std::string& what) const {
        MESSAGE("config check " << what << ": " << equal << " of " << calls << " chunk calls bitwise equal");
        CHECK(calls > 0);
        if (std::holds_alternative<ttnn::transformer::ChunkGdnFusedProgramConfig>(q::GdnChunkOptions{}.config)) {
            CHECK(equal == calls);
        }
    }
};

// GDN's config rule (spec § Reproducible Mode): in every chunk call, before the slot's golden run, the fused and
// the phased program config (forward substitution both) run from the set's state, and their o (gdn.core, all R
// rows) and final Recurrent State are compared bitwise; the state is put back after each. Two stages per program
// and variant, made on first use over the program's env; every run is on set 0, so they need no tables() call (their
// set list defaults to {0}). Declare it after its Driver (it holds stages over the driver's programs).
class ConfigCheck {
public:
    ConfigCheck(t::Fixture& f, Tally& tally) : f_(f), tally_(tally) {}

    void run(t::StepContext& c, q::GdnVariant variant, const std::string& what) {
        namespace tr = ttnn::transformer;
        Stages& s = stages_[{&c.program, variant}];
        if (!s.fused) {
            s.fused = q::make_gdn(c.program.env(), variant, {.config = tr::ChunkGdnFusedProgramConfig{}});
            s.phased = q::make_gdn(c.program.env(), variant, {.config = tr::ChunkGdnPhasedProgramConfig{}});
        }
        const int layer = c.layer;
        const States s0 = read_states(f_, 0, layer);
        const auto one = [&](q::Stage& stage, std::vector<float>& core) {
            ttiom::dense::ShapeEnv& env = c.driver.env(c.program.env().R);
            ttiom::dense::PointSink* points = env.points;
            CoreSink sink;
            env.points = &sink;
            stage.run(layer);
            env.points = points;
            core = std::move(sink.core);
            const States after = read_states(f_, 0, layer);
            state(f_).write(0, layer, s0.recurrent, s0.conv);
            return after.recurrent;
        };
        std::vector<float> core_fused, core_phased;
        const std::vector<float> state_fused = one(*s.fused, core_fused);
        const std::vector<float> state_phased = one(*s.phased, core_phased);
        REQUIRE(!core_fused.empty());
        const Diff o = diff(core_fused, core_phased), st = diff(state_fused, state_phased);
        const bool equal = o.differing == 0 && st.differing == 0;
        ++tally_.calls;
        tally_.equal += equal ? 1 : 0;
        MESSAGE(
            "config check " << what << " L" << layer << " variant " << name(variant) << " chunk [" << c.first << ", "
                            << c.first + c.rows << ") at R " << c.program.env().R << ": fused vs phased "
                            << std::string(equal ? "bitwise equal" : "DIFFER") << " (o: " << o.differing << " of "
                            << core_fused.size() << " differ, max abs " << o.max_abs
                            << "; Recurrent State: " << st.differing << " of " << state_fused.size()
                            << " differ, max abs " << st.max_abs << ")");
    }

private:
    struct Stages {
        std::unique_ptr<q::Stage> fused, phased;
    };
    t::Fixture& f_;
    Tally& tally_;
    std::map<std::pair<const q::Program*, q::GdnVariant>, Stages> stages_;
};

// The shared GDN call (support/stage_calls.hpp) in the variant's inputs, with the config check in a chunk call (when
// given); at the driver's layer.
void gdn_call(t::StepContext& c, q::GdnVariant variant, ConfigCheck* check = nullptr, const std::string& what = {}) {
    std::function<void()> before;
    if (check != nullptr && c.program.env().R != t::kDecodeR) {
        before = [&] { check->run(c, variant, what); };
    }
    t::gdn_call(c, variant == q::GdnVariant::B, before);
}

// The schedule of qwen4-fast's s1 run: 0 = F1 (Chunk [0, 96) + Decode [96, 104)), 1 = F2 (Rows32 [0, 64) + Score16
// [64, 96) + Decode).
const t::Schedule& fast_s1(std::size_t i) {
    for (const t::Run& r : t::qwen4_fast().runs) {
        if (r.set == "s1") {
            return r.schedules.at(i);
        }
    }
    throw std::logic_error("qwen4-fast has no run of s1");
}
const t::Schedule& f1() { return fast_s1(0); }
const t::Schedule& f2() { return fast_s1(1); }
// GDN's F3: Rows32 [0, 64) + Chunk [64, 96) + Decode [96, 104), the handover from gdn_step into the chunk.
const t::Schedule& f3() {
    static const t::Schedule s{
        .from_state = 0,
        .segments = {{t::Shape::Rows32, 0, 64}, {t::Shape::Chunk, 64, 96}, {t::Shape::Decode, 96, 104}}};
    return s;
}

// The chunk calls compare gdn.q, gdn.k and gdn.v too (the 32-row shape does not emit them).
const std::vector<std::string> kChunkPoints = {"gdn.q", "gdn.k", "gdn.v"};

// The variant's stage in the driver's programs at R 32 and its chunk R (A is the programs' own).
void use_variant(t::Driver& d, q::GdnVariant variant) {
    if (variant == q::GdnVariant::B) {
        for (const int R : {t::kDecodeR, d.chunk_R}) {
            q::Program& program = d.program(R);
            q::testing::set_slot(program, "gdn", q::make_gdn(program.env(), variant));
        }
    }
}

// s1 at the driver's layer in a schedule from a fresh set 0, one run per segment (the driver needs every captured
// point emitted in every step; the chunk's run also compares kChunkPoints), both states at every call end the set's
// state_at holds, which must be `ends`. The driver's stage is the variant's already (use_variant).
void golden_s1(
    t::Driver& d,
    t::Fixture& f,
    const t::Schedule& s,
    const std::vector<std::int64_t>& ends,
    q::GdnVariant variant,
    const std::string& what,
    ConfigCheck* check = nullptr) {
    REQUIRE(s.from_state == 0);
    state(f).reset(0);
    const std::vector<std::int64_t>& state_at = d.golden().state_at();
    std::vector<std::int64_t> checked;
    const auto call = [&](t::StepContext& c) {
        gdn_call(c, variant, check, what);
        const std::int64_t end = c.first + c.rows;
        if (std::find(state_at.begin(), state_at.end(), end) != state_at.end()) {
            const t::Phase phase = c.step.mode == ttiom::dense::Mode::Decode ? t::Phase::Decode : t::Phase::Prefill;
            check_states(d, f, 0, end, phase, what + " variant " + name(variant));
            checked.push_back(end);
        }
    };
    (void)t::run_segments(d, s, kPoints, call, kChunkPoints);
    CHECK(checked == ends);
}

const std::vector<std::int64_t> kEndsChunk = {96, 104};   // F1: the chunk ends at 96
const std::vector<std::int64_t> kEnds32 = {64, 96, 104};  // F2, F3

void golden_f2(q::GdnVariant variant) {
    t::Fixture& f = fixture();
    t::Driver d(f, "s1", kLayer);
    use_variant(d, variant);
    golden_s1(d, f, f2(), kEnds32, variant, "s1 F2");
}

void golden_f1(q::GdnVariant variant) {
    t::Fixture& f = fixture();
    t::Driver d(f, "s1", kLayer);
    use_variant(d, variant);
    golden_s1(d, f, f1(), kEndsChunk, variant, "s1 F1");
}

bool bitwise(std::span<const float> a, std::span<const float> b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

std::vector<float> random_values(std::size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> v(n);
    for (float& x : v) {
        x = dist(rng);
    }
    return v;
}

// A step of Session 0's Score rows [64, 80), then `extra`: (Session, position, mode) rows.
struct StepRows {
    std::vector<std::int32_t> ids, sessions;
    std::vector<std::int64_t> positions;
    std::vector<ttiom::dense::Mode> modes;

    ttiom::dense::Step step() const {
        return {
            .mode = ttiom::dense::Mode::Decode,
            .tokens = ids,
            .start_pos = positions.front(),
            .logits = ttiom::dense::Logits::Last,
            .sessions = sessions,
            .positions = positions,
            .modes = modes};
    }
};

StepRows score_rows(const t::Golden& g) {
    StepRows r;
    for (std::int64_t p = 64; p < 80; ++p) {
        r.ids.push_back(g.tokens().at(static_cast<std::size_t>(p)));
        r.sessions.push_back(0);
        r.positions.push_back(p);
        r.modes.push_back(ttiom::dense::Mode::Score);
    }
    return r;
}

// A Prefill step of one Session's positions [first, first + n) at the chunk R; ids from the golden set, or 0 past it.
struct ChunkRows {
    std::vector<std::int32_t> ids, sessions;
    std::int64_t first;

    ChunkRows(const t::Golden& g, int session, std::int64_t first_, int n) :
        sessions(static_cast<std::size_t>(n), session), first(first_) {
        for (std::int64_t p = first; p < first + n; ++p) {
            ids.push_back(
                p < static_cast<std::int64_t>(g.tokens().size()) ? g.tokens()[static_cast<std::size_t>(p)] : 0);
        }
    }

    ttiom::dense::Step step() const {
        return {
            .mode = ttiom::dense::Mode::Prefill,
            .tokens = ids,
            .start_pos = first,
            .logits = ttiom::dense::Logits::Last,
            .sessions = sessions};
    }
};

// One chunk step: golden attn.x (zero padding) into the stage, then the stage.
std::map<std::string, t::Captured> run_chunk(
    t::Driver& d, const ChunkRows& rows, const std::vector<std::string>& capture = {}) {
    return d.run_step(rows.step(), t::kChunkR, capture, [&](t::StepContext& c) { gdn_call(c, q::GdnVariant::A); });
}

}  // namespace

TEST_SUITE("stage") {
    TEST_CASE("gdn: s1 layer 0 F2 variant A, golden points and both states at 64, 96, 104") {
        golden_f2(q::GdnVariant::A);
    }

    TEST_CASE("gdn: s1 layer 0 F1 variant A, all eleven points and both states at 96 and 104") {
        golden_f1(q::GdnVariant::A);
    }

    TEST_CASE("gdn: two parts against one, a third set unchanged") {
        t::Fixture& f = fixture();
        t::Driver d(f, "s1", kLayer);
        const t::Golden& g = d.golden();

        // Run 1: A alone, Session 0's Score [64, 80) from state/64.
        const StepRows alone = score_rows(g);
        restore(f, g, 0, 64);
        const auto one = d.run_step(
            alone.step(), t::kDecodeR, {"attn.y"}, [&](t::StepContext& c) { gdn_call(c, q::GdnVariant::A); });
        const States a1 = read_states(f, 0);

        // Run 2: the same rows, then Session 1's decode row at 96 from state/96; set 2 seeded.
        StepRows both = score_rows(g);
        both.ids.push_back(g.tokens().at(96));
        both.sessions.push_back(1);
        both.positions.push_back(96);
        both.modes.push_back(ttiom::dense::Mode::Decode);
        restore(f, g, 0, 64);
        restore(f, g, 1, 96);
        const std::vector<float> r2 = random_values(kRecurrent, 21), c2 = random_values(kConv, 22);
        state(f).write(2, kLayer, r2, c2);
        const auto two =
            d.run_step(both.step(), t::kDecodeR, {"attn.y"}, [&](t::StepContext& c) { gdn_call(c, q::GdnVariant::A); });

        const t::Captured& y1 = one.at("attn.y");
        const t::Captured& y2 = two.at("attn.y");
        const auto w = static_cast<std::size_t>(y1.width);
        REQUIRE(y2.width == y1.width);
        CHECK(bitwise(std::span(y2.values).first(16 * w), y1.values));
        const States a2 = read_states(f, 0);
        CHECK(bitwise(a2.recurrent, a1.recurrent));
        CHECK(bitwise(a2.conv, a1.conv));
        const States s2 = read_states(f, 2);
        CHECK(bitwise(s2.recurrent, r2));
        CHECK(bitwise(s2.conv, c2));

        // B's row against golden, as a sanity check of its part.
        const ttiom::test::dense::Metrics m =
            ttiom::test::dense::compare(std::span(y2.values).subspan(16 * w, w), g.rows(kLayer, "attn.y", 96, 1).data);
        const std::optional<double> bound = t::point_bound(d.report(), t::Phase::Decode, kLayer, "attn.y");
        MESSAGE(t::report_line(
            "s1 L0 attn.y Session 1 decode 96 beside Session 0",
            m,
            ceiling(d.report(), t::Phase::Decode, "attn.y"),
            bound));
        REQUIRE(bound.has_value());
        CHECK(m.rel_l2 <= *bound);
    }

    TEST_CASE(
        "gdn: without a GdnState the stage allocates nothing and run throws, at R 32 and the chunk R; AUTO and "
        "mono refused") {
        t::Fixture& f = fixture();
        t::Driver d(f, "s1", kLayer);
        q::Program& program = d.program(t::kDecodeR);
        q::StageEnv chunk = program.env();
        chunk.R = t::kChunkR;
        q::SessionState& ss = f.recipe().session_state();
        std::unique_ptr<q::StatePart> saved = std::move(ss.gdn);
        for (q::StageEnv* env : {&program.env(), &chunk}) {
            CAPTURE(env->R);
            std::unique_ptr<q::Stage> stage;
            const std::size_t bytes = ttiom::dense::detail::measure(device(), [&] { stage = q::make_gdn(*env); });
            CHECK(bytes == 0);
            CHECK_THROWS_AS(stage->run(kLayer), std::logic_error);
        }
        ss.gdn = std::move(saved);

        // Never AUTO, never the mono program (it refuses flat q/k/v): refused before anything is allocated.
        namespace tr = ttnn::transformer;
        std::unique_ptr<q::Stage> refused;
        const std::size_t bytes = ttiom::dense::detail::measure(device(), [&] {
            CHECK_THROWS_AS(
                refused = q::make_gdn(chunk, q::GdnVariant::A, {.wy_inverse = tr::ChunkGdnWyInverse::AUTO}),
                std::invalid_argument);
            CHECK_THROWS_AS(
                refused = q::make_gdn(chunk, q::GdnVariant::A, {.config = tr::ChunkGdnMonoProgramConfig{}}),
                std::invalid_argument);
        });
        CHECK(bytes == 0);
    }

    TEST_CASE("gdn: chunk padding rows change nothing; sets not in the call unchanged") {
        t::Fixture& f = fixture();
        t::Driver d(f, "s1", kLayer);
        const t::Golden& g = d.golden();
        // Session 1's Chunk [64, 90) from state/64: a non-zero set, a partial tile, a non-zero history.
        constexpr int kSession = 1, kRows = 26;
        const ChunkRows rows(g, kSession, 64, kRows);
        const std::vector<float> r0 = random_values(kRecurrent, 31), c0 = random_values(kConv, 32);
        const std::vector<float> r2 = random_values(kRecurrent, 33), c2 = random_values(kConv, 34);
        const auto prepare = [&] {
            restore(f, g, kSession, 64);
            state(f).write(0, kLayer, r0, c0);
            state(f).write(2, kLayer, r2, c2);
        };

        prepare();
        const auto zero = run_chunk(d, rows, {"attn.y"});
        const States s1 = read_states(f, kSession);

        // The same valid rows with finite non-zero padding rows (±2), written by the case.
        prepare();
        const auto noisy = d.run_step(rows.step(), t::kChunkR, {"attn.y"}, [&](t::StepContext& c) {
            t::HostTensor<float> x = c.golden("attn.x");
            const auto w = static_cast<std::size_t>(x.row_size());
            const std::vector<float> pad = random_values((t::kChunkR - kRows) * w, 35);
            x.data.insert(x.data.end(), pad.begin(), pad.end());
            x.shape[0] = t::kChunkR;
            c.write(c.program.buffers().attn_x, x);
            c.program.slots().gdn->run(kLayer);
            c.point("attn.y", c.program.buffers().attn_y);
        });
        const States s1n = read_states(f, kSession);
        CHECK(bitwise(noisy.at("attn.y").values, zero.at("attn.y").values));
        CHECK(bitwise(s1n.recurrent, s1.recurrent));
        CHECK(bitwise(s1n.conv, s1.conv));
        for (const auto& [set, r, c] : {std::tuple{0, &r0, &c0}, std::tuple{2, &r2, &c2}}) {
            CAPTURE(set);
            const States other = read_states(f, set);
            CHECK(bitwise(other.recurrent, *r));
            CHECK(bitwise(other.conv, *c));
        }

        // Set 1's addressing: attn.y against golden [64, 90).
        const ttiom::test::dense::Metrics m =
            ttiom::test::dense::compare(zero.at("attn.y").values, g.rows(kLayer, "attn.y", 64, kRows).data);
        const std::optional<double> bound = t::point_bound(d.report(), t::Phase::Prefill, kLayer, "attn.y");
        MESSAGE(t::report_line(
            "s1 L0 attn.y Session 1 Chunk [64, 90)", m, ceiling(d.report(), t::Phase::Prefill, "attn.y"), bound));
        REQUIRE(bound.has_value());
        CHECK(m.rel_l2 <= *bound);
    }

    TEST_CASE("gdn: chunk handover, Chunk [0, 94) then [94, 96) gives the history of Chunk [0, 96)") {
        t::Fixture& f = fixture();
        t::Driver d(f, "s1", kLayer);
        const t::Golden& g = d.golden();
        state(f).reset(0);
        run_chunk(d, ChunkRows(g, 0, 0, 96));
        const States whole = read_states(f, 0);
        state(f).reset(0);
        run_chunk(d, ChunkRows(g, 0, 0, 94));
        run_chunk(d, ChunkRows(g, 0, 94, 2));
        const States split = read_states(f, 0);
        CHECK(std::any_of(whole.conv.begin(), whole.conv.end(), [](float v) { return v != 0.0f; }));
        CHECK(bitwise(split.conv, whole.conv));
    }

    TEST_CASE("gdn: the same chunk twice is bitwise equal; other n and sets add no program") {
        t::Fixture& f = fixture();
        t::Driver d(f, "s1", kLayer);
        const t::Golden& g = d.golden();
        q::Program& program = d.program(t::kChunkR);
        ttiom::dense::ShapeEnv& env = d.env(t::kChunkR);
        // Points off, as in a normal run (gdn.core's permute runs only with points).
        const auto quiet = [&](const ChunkRows& rows, bool write_x) {
            d.run_step(rows.step(), t::kChunkR, {}, [&](t::StepContext& c) {
                if (write_x) {
                    c.write(program.buffers().attn_x, "attn.x");
                }
                ttiom::dense::PointSink* sink = env.points;
                env.points = nullptr;
                program.slots().gdn->run(kLayer);
                env.points = sink;
            });
        };
        const ChunkRows rows(g, 0, 64, 32);
        std::vector<float> y[2];
        States s[2];
        for (int i = 0; i < 2; ++i) {
            restore(f, g, 0, 64);
            quiet(rows, true);
            finish();
            y[i] = t::read_floats(program.buffers().attn_y);
            s[i] = read_states(f, 0);
        }
        CHECK(bitwise(y[1], y[0]));
        CHECK(bitwise(s[1].recurrent, s[0].recurrent));
        CHECK(bitwise(s[1].conv, s[0].conv));

        // attn_x keeps the warm-up's rows; the values do not matter here.
        const std::size_t entries = device().get_program_cache().num_entries();
        for (const int set : {0, 1}) {
            for (const int n : {2, 64, t::kChunkR}) {
                CAPTURE(set);
                CAPTURE(n);
                quiet(ChunkRows(g, set, 0, n), false);
                CHECK(device().get_program_cache().num_entries() == entries);
            }
        }
    }

    TEST_CASE("gdn: a and b of the merged a ‖ b matmul at R 32 equal the two Pack-weight matmuls bitwise") {
        t::Fixture& f = fixture();
        t::Driver d(f, "s1", kLayer);
        const StepRows rows = score_rows(d.golden());
        q::Program& program = d.program(t::kDecodeR);
        std::vector<float> want_a, want_b;
        const auto got = d.run_step(rows.step(), t::kDecodeR, {"gdn.a", "gdn.b"}, [&](t::StepContext& c) {
            c.write(program.buffers().attn_x, "attn.x");
            restore(f, d.golden(), 0, 64);
            program.slots().gdn->run(kLayer);
            // The separate calls on the same attn_x, as main makes them: the merge changes no bit.
            const auto separate = [&](const char* name) {
                const ttnn::Tensor out = ttnn::matmul(
                    program.buffers().attn_x,
                    f.recipe().weights().at(kLayer, std::string("linear_attn.") + name),
                    false,
                    false,
                    std::nullopt,
                    ttnn::DataType::FLOAT32,
                    std::nullopt,
                    std::nullopt,
                    ttiom::dense::matmul_config(tt::tt_metal::MathFidelity::HiFi4));
                std::vector<float> v = t::read_floats(out);
                v.resize(rows.ids.size() * 32);  // the step's valid rows
                return v;
            };
            want_a = separate("in_proj_a.weight");
            want_b = separate("in_proj_b.weight");
        });
        CHECK(bitwise(got.at("gdn.a").values, want_a));
        CHECK(bitwise(got.at("gdn.b").values, want_b));
    }

    TEST_CASE("gdn: replay equals eager bitwise, no allocation") {
        namespace trace = ttnn::operations::trace;
        t::Fixture& f = fixture();
        t::Driver d(f, "s1", kLayer);
        const t::Golden& g = d.golden();
        const StepRows rows = score_rows(g);
        q::Program& program = d.program(t::kDecodeR);
        ttiom::dense::ShapeEnv& env = d.env(t::kDecodeR);
        d.run_step(rows.step(), t::kDecodeR, {}, [&](t::StepContext& c) {
            c.write(program.buffers().attn_x, "attn.x");
            ttiom::dense::PointSink* sink = env.points;
            env.points = nullptr;
            const auto run = [&] { program.slots().gdn->run(kLayer); };
            restore(f, g, 0, 64);
            run();  // warm-up: compiles the programs
            ttiom::test::dense::expect_no_allocation(device(), run);
            const ttiom::test::dense::GraphPeak eager = ttiom::test::dense::graph_peak(device(), run);
            MESSAGE(
                "eager run: " << eager.buffer_allocations << " buffer allocations, L1 peak " << eager.l1_peak_bytes
                              << " B, DRAM peak " << eager.dram_peak_bytes << " B");
            // The gated norm's bf16 output, and per DRAM-sharded matmul (in_proj_z, out_proj: ds::Linear) x's L1
            // shard and the L1 output, all freed within the run.
            CHECK(eager.buffer_allocations <= 5);

            restore(f, g, 0, 64);
            run();
            finish();
            const std::vector<float> y = t::read_floats(program.buffers().attn_y);
            const States s = read_states(f, 0);

            restore(f, g, 0, 64);
            const ttnn::MeshTraceId id = trace::begin_trace_capture(&device(), ttnn::QueueId(0));
            run();
            trace::end_trace_capture(&device(), id, ttnn::QueueId(0));
            restore(f, g, 0, 64);  // in case the capture ran the ops
            const ttiom::test::dense::GraphPeak replay = ttiom::test::dense::graph_peak(
                device(), [&] { trace::execute_trace(&device(), id, ttnn::QueueId(0), false); });
            CHECK(replay.buffer_allocations == 0);
            finish();
            CHECK(bitwise(t::read_floats(program.buffers().attn_y), y));
            const States r = read_states(f, 0);
            CHECK(bitwise(r.recurrent, s.recurrent));
            CHECK(bitwise(r.conv, s.conv));
            trace::release_trace(&device(), id);
            env.points = sink;
        });
    }
}  // TEST_SUITE

TEST_SUITE("full") {
    TEST_CASE(
        "gdn: breadth s1 layers 0 1 2 38 in F1 F2 F3, variants A and B, every point and both states; fused "
        "against phased in each chunk call") {
        t::Fixture& f = breadth();
        Tally tally;
        for (const int layer : kS1Layers) {
            for (const q::GdnVariant variant : {q::GdnVariant::A, q::GdnVariant::B}) {
                CAPTURE(layer);
                const std::string variant_name = name(variant);
                CAPTURE(variant_name);
                t::Driver d(f, "s1", layer);
                use_variant(d, variant);
                ConfigCheck check(f, tally);
                golden_s1(d, f, f1(), kEndsChunk, variant, "s1 F1", &check);
                golden_s1(d, f, f2(), kEnds32, variant, "s1 F2", &check);
                golden_s1(d, f, f3(), kEnds32, variant, "s1 F3", &check);
            }
        }
        tally.finish("s1 F1 and F3");
    }

    TEST_CASE("gdn: breadth s1 layer 0 F1 at chunk R 1024, variants A and B; fused against phased") {
        t::Fixture& f = breadth();
        Tally tally;
        for (const q::GdnVariant variant : {q::GdnVariant::A, q::GdnVariant::B}) {
            const std::string variant_name = name(variant);
            CAPTURE(variant_name);
            t::Driver d(f, "s1", kLayer);
            d.chunk_R = 1024;
            use_variant(d, variant);
            ConfigCheck check(f, tally);
            golden_s1(d, f, f1(), kEndsChunk, variant, "s1 F1 R 1024", &check);
        }
        tally.finish("s1 F1 at R 1024");
    }

    TEST_CASE(
        "gdn: breadth l1 all 30 GDN layers from state 2496, Chunk at R 2048 and 8 decode steps, variants A and "
        "B; fused against phased") {
        t::Fixture& f = breadth();
        Tally tally;
        const t::Schedule s{
            .from_state = 2496, .segments = {{t::Shape::Chunk, 2496, 2560}, {t::Shape::Decode, 2560, 2568}}};
        const std::vector<std::string> compare = {"attn.y"};
        for (const q::GdnVariant variant : {q::GdnVariant::A, q::GdnVariant::B}) {
            for (const int layer : gdn_layers()) {
                CAPTURE(layer);
                const std::string variant_name = name(variant);
                CAPTURE(variant_name);
                t::Driver d(f, "l1", layer);
                d.chunk_R = kLongR;
                use_variant(d, variant);
                ConfigCheck check(f, tally);
                const t::Golden& g = d.golden();
                d.on_start_state = [&](std::int64_t R) { restore(f, g, 0, R, layer); };
                std::vector<std::int64_t> checked;
                const auto got = d.run(s, compare, [&](t::StepContext& c) {
                    gdn_call(c, variant, &check, "l1");
                    const std::int64_t end = c.first + c.rows;
                    if (end == 2560 || end == 2568) {
                        const t::Phase phase =
                            c.step.mode == ttiom::dense::Mode::Decode ? t::Phase::Decode : t::Phase::Prefill;
                        check_states(d, f, 0, end, phase, std::string("l1 variant ") + name(variant));
                        checked.push_back(end);
                    }
                });
                CHECK(checked == std::vector<std::int64_t>{2560, 2568});
                t::expect_compared(d, got, s, compare);
            }
        }
        tally.finish("l1 at R 2048");
    }

    TEST_CASE("gdn: one layer at R 2048: transient peak below the reserve; times at 2048 and 32 rows") {
        namespace tr = ttnn::transformer;
        namespace trace = ttnn::operations::trace;
        using Clock = std::chrono::steady_clock;
        t::Fixture& f = breadth();
        t::Driver d(f, "l1", kLayer);
        const t::Golden& g = d.golden();
        const auto median_ms = [](const std::function<void()>& prepare, const std::function<void()>& timed) {
            std::vector<double> ms;
            for (int i = 0; i < 5; ++i) {
                prepare();
                finish();
                const Clock::time_point t0 = Clock::now();
                timed();
                finish();
                ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            }
            std::sort(ms.begin(), ms.end());
            return ms[2];
        };

        // The chunk shape, points off: l1 Chunk [2496, 2560) from state/2496 (64 valid rows, 1,984 padding rows).
        q::Program& chunk = d.program(kLongR);
        ttiom::dense::ShapeEnv& chunk_env = d.env(kLongR);
        d.run_step(ChunkRows(g, 0, 2496, 64).step(), kLongR, {}, [&](t::StepContext& c) {
            c.write(chunk.buffers().attn_x, "attn.x");
            ttiom::dense::PointSink* sink = chunk_env.points;
            chunk_env.points = nullptr;
            const auto prepare = [&] { restore(f, g, 0, 2496); };
            const auto run = [&] { chunk.slots().gdn->run(kLayer); };
            prepare();
            run();  // warm-up: compiles the programs
            prepare();
            finish();
            const ttiom::test::dense::GraphPeak peak = ttiom::test::dense::graph_peak(device(), run);
            constexpr long long kReserve = 600LL << 20;  // cache.reserve_mib's default (arch § 4.3)
            MESSAGE(
                "GDN layer 0 chunk at R " << kLongR << " (the default stage): transient DRAM peak "
                                          << peak.dram_peak_bytes << " B (" << peak.dram_peak_bytes / double(1 << 20)
                                          << " MiB; reserve " << kReserve << " B), " << peak.buffer_allocations
                                          << " buffer allocations, L1 peak " << peak.l1_peak_bytes << " B");
            CHECK(peak.dram_peak_bytes < kReserve);
            for (const auto& [config_name, config] :
                 {std::pair<std::string, tr::ChunkGdnProgramConfig>{"phased", tr::ChunkGdnPhasedProgramConfig{}},
                  {"fused", tr::ChunkGdnFusedProgramConfig{}}}) {
                std::unique_ptr<q::Stage> stage = q::make_gdn(chunk.env(), q::GdnVariant::A, {.config = config});
                prepare();
                stage->run(kLayer);  // warm-up
                const double ms = median_ms(prepare, [&] { stage->run(kLayer); });
                MESSAGE(
                    "GDN layer 0 chunk at R " << kLongR << ", variant A, " << config_name
                                              << " config, eager: median of 5 " << ms << " ms");
            }
            chunk_env.points = sink;
        });

        // The 32-row shape, points off, by trace replay: a 32-row step of one Session and a 1-row decode.
        q::Program& rows32 = d.program(t::kDecodeR);
        ttiom::dense::ShapeEnv& rows32_env = d.env(t::kDecodeR);
        const ChunkRows rows32_step(g, 0, 2496, 32);  // owns the step's ids and Sessions
        const std::vector<std::int32_t> one_id = {g.tokens().at(2496)};
        const ttiom::dense::Step decode{
            .mode = ttiom::dense::Mode::Decode,
            .tokens = one_id,
            .start_pos = 2496,
            .logits = ttiom::dense::Logits::Last};
        for (const auto& [what, step] :
             {std::pair<std::string, ttiom::dense::Step>{"32-row Prefill step", rows32_step.step()},
              {"1-row decode", decode}}) {
            d.run_step(step, t::kDecodeR, {}, [&](t::StepContext& c) {
                c.write(rows32.buffers().attn_x, "attn.x");
                ttiom::dense::PointSink* sink = rows32_env.points;
                rows32_env.points = nullptr;
                const auto prepare = [&] { restore(f, g, 0, 2496); };
                const auto run = [&] { rows32.slots().gdn->run(kLayer); };
                prepare();
                run();  // warm-up
                const ttnn::MeshTraceId id = trace::begin_trace_capture(&device(), ttnn::QueueId(0));
                run();
                trace::end_trace_capture(&device(), id, ttnn::QueueId(0));
                const double ms =
                    median_ms(prepare, [&] { trace::execute_trace(&device(), id, ttnn::QueueId(0), false); });
                trace::release_trace(&device(), id);
                MESSAGE("GDN layer 0 32-row shape, " << what << ", trace replay: median of 5 " << ms << " ms");
                rows32_env.points = sink;
            });
        }
    }
}  // TEST_SUITE
