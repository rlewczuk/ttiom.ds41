// SPDX-License-Identifier: Apache-2.0

// GDN/ROWS32 and GDN/CHUNK: Qwen's GDN stage in its 32-row and chunk shapes (src/models/qwen4/dense/gdn.cpp) on the
// stage-test driver (support/driver.hpp) at layer 0, run directly (program.slots().gdn->run), fed golden attn.x: s1's
// F2 schedule (Rows32 [0, 64) + Score16 [64, 96) + Decode) and F1 schedule (Chunk [0, 96) + Decode) in variant A
// (suite `stage`) and B (suite `full`), both states at the call ends against state/{64,96,104}; two parts against one;
// the stage without a GdnState and the refused chunk options; chunk padding invariance, the n = 2 handover,
// determinism and the program cache; replay = eager and no allocation. Every number is printed with its c
// (bounds.hpp); no bound is loosened.

#include <doctest/doctest.h>

#include <algorithm>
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
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/program_cache.hpp>
#include <ttnn/operations/trace.hpp>

#include "alloc_check.hpp"
#include "dense/runtime.hpp"
#include "device_fixture.hpp"
#include "driver.hpp"
#include "models/qwen4/dense/gdn.hpp"
#include "models/qwen4/dense/gdn_state.hpp"
#include "models/qwen4/dense/program.hpp"
#include "models/qwen4/dense/testing.hpp"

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

q::GdnState& state(t::Fixture& f) {
    auto* s = dynamic_cast<q::GdnState*>(f.recipe().session_state().gdn.get());
    REQUIRE(s != nullptr);
    return *s;
}

void finish() { tt::tt_metal::distributed::Finish(device().mesh_command_queue(0)); }

// qwen4-fast's s1 F2: Rows32 [0, 64) + Score16 [64, 96) + Decode [96, 104).
const t::Schedule& f2() {
    for (const t::Run& r : t::qwen4_fast().runs) {
        if (r.set == "s1") {
            return r.schedules.at(1);
        }
    }
    throw std::logic_error("qwen4-fast has no run of s1");
}

// qwen4-fast's s1 F1: Chunk [0, 96) + Decode [96, 104).
const t::Schedule& f1() {
    for (const t::Run& r : t::qwen4_fast().runs) {
        if (r.set == "s1") {
            return r.schedules.at(0);
        }
    }
    throw std::logic_error("qwen4-fast has no run of s1");
}

// HF's conv state [8192, 4] (channels × the last 4 inputs) → the device's history [3, 8192], oldest first.
std::vector<float> hf_history(const t::HostTensor<float>& conv) {
    REQUIRE(conv.data.size() == kChannels * 4);
    std::vector<float> h(kConv);
    for (std::size_t j = 0; j < 3; ++j) {
        for (std::size_t c = 0; c < kChannels; ++c) {
            h[(j * kChannels) + c] = conv.data[(c * 4) + 1 + j];
        }
    }
    return h;
}

// state/{R} of layer 0 into `set`.
void restore(t::Fixture& f, const t::Golden& g, int set, std::int64_t R) {
    const t::HostTensor<float> s = g.state(R, kLayer, "gdn.state");
    state(f).write(set, kLayer, s.data, hf_history(g.state(R, kLayer, "gdn.conv")));
}

struct States {
    std::vector<float> recurrent = std::vector<float>(kRecurrent), conv = std::vector<float>(kConv);
};

States read_states(t::Fixture& f, int set) {
    finish();
    States s;
    state(f).read(set, kLayer, s.recurrent, s.conv);
    return s;
}

std::optional<t::CeilingPoint> ceiling(const t::CeilingReport& r, t::Phase phase, const std::string& point) {
    return phase == t::Phase::Prefill ? r.point(t::Mode::PerLayer, std::nullopt, kLayer, point)
                                      : r.decode_max(t::Mode::PerLayer, kLayer, point);
}

// Set `set`'s Recurrent State and conv state at R against state/{R}: the Recurrent State bounded by gdn.core's
// bound and c, the conv state by gdn.qkv's.
void check_states(t::Driver& d, t::Fixture& f, int set, std::int64_t R, t::Phase phase, const std::string& what) {
    const States got = read_states(f, set);
    const t::Golden& g = d.golden();
    struct Item {
        const char* name;
        const std::vector<float>& device;
        std::vector<float> golden;
        const char* point;
    };
    for (const Item& item :
         {Item{"Recurrent State", got.recurrent, g.state(R, kLayer, "gdn.state").data, "gdn.core"},
          Item{"conv state", got.conv, hf_history(g.state(R, kLayer, "gdn.conv")), "gdn.qkv"}}) {
        const ttiom::test::dense::Metrics m = ttiom::test::dense::compare(item.device, item.golden);
        const std::optional<double> bound = t::point_bound(d.report(), phase, kLayer, item.point);
        MESSAGE(t::report_line(
            what + " L0 " + item.name + " at " + std::to_string(R) + " (c, bound: " + item.point + ")",
            m,
            ceiling(d.report(), phase, item.point),
            bound));
        REQUIRE(bound.has_value());
        CHECK(m.nonfinite_equal);
        CHECK(m.rel_l2 <= *bound);
    }
}

// Golden attn.x into the stage's input, the stage, attn_y as point attn.y.
void gdn_call(t::StepContext& c, q::GdnVariant variant) {
    q::Buffers& b = c.program.buffers();
    c.write(b.attn_x, "attn.x");
    if (variant == q::GdnVariant::B) {
        c.write(b.attn_x32, "attn.x");
    }
    c.program.slots().gdn->run(kLayer);
    c.point("attn.y", b.attn_y);
}

void golden_f2(q::GdnVariant variant) {
    t::Fixture& f = fixture();
    t::Driver d(f, "s1", kLayer);
    q::Program& program = d.program(t::kDecodeR);
    if (variant == q::GdnVariant::B) {
        q::testing::set_slot(program, "gdn", q::make_gdn(program.env(), variant));
    }
    state(f).reset(0);
    const t::Schedule& s = f2();
    const std::vector<std::int64_t>& state_at = d.golden().state_at();
    std::vector<std::int64_t> checked;
    const auto got = d.run(s, kPoints, [&](t::StepContext& c) {
        gdn_call(c, variant);
        const std::int64_t end = c.first + c.rows;
        if (std::find(state_at.begin(), state_at.end(), end) != state_at.end()) {
            const t::Phase phase = c.step.mode == ttiom::dense::Mode::Decode ? t::Phase::Decode : t::Phase::Prefill;
            check_states(d, f, 0, end, phase, std::string("s1 variant ") + (variant == q::GdnVariant::A ? "A" : "B"));
            checked.push_back(end);
        }
    });
    CHECK(checked == std::vector<std::int64_t>{64, 96, 104});
    t::expect_compared(d, got, s, kPoints);
}

// The chunk calls compare gdn.q, gdn.k and gdn.v too (the 32-row shape does not emit them).
const std::vector<std::string> kChunkPoints = {"gdn.q", "gdn.k", "gdn.v"};

// The variant's stage in both of the driver's programs (A is the programs' own).
void use_variant(t::Driver& d, q::GdnVariant variant) {
    if (variant == q::GdnVariant::B) {
        for (const int R : {t::kDecodeR, t::kChunkR}) {
            q::Program& program = d.program(R);
            q::testing::set_slot(program, "gdn", q::make_gdn(program.env(), variant));
        }
    }
}

const char* name(q::GdnVariant variant) { return variant == q::GdnVariant::A ? "A" : "B"; }

// F1 as two runs on set 0, the chunk's (compare: kPoints and kChunkPoints) and the Decode's (kPoints), since the
// driver needs every captured point emitted in every step.
void golden_f1(q::GdnVariant variant) {
    t::Fixture& f = fixture();
    t::Driver d(f, "s1", kLayer);
    use_variant(d, variant);
    state(f).reset(0);
    const t::Schedule& f1s = f1();
    REQUIRE(f1s.from_state == 0);
    REQUIRE(f1s.segments.size() == 2);
    const std::vector<std::int64_t>& state_at = d.golden().state_at();
    std::vector<std::int64_t> checked;
    const auto call = [&](t::StepContext& c) {
        gdn_call(c, variant);
        const std::int64_t end = c.first + c.rows;
        if (std::find(state_at.begin(), state_at.end(), end) != state_at.end()) {
            const t::Phase phase = c.step.mode == ttiom::dense::Mode::Decode ? t::Phase::Decode : t::Phase::Prefill;
            check_states(d, f, 0, end, phase, std::string("s1 F1 variant ") + name(variant));
            checked.push_back(end);
        }
    };
    const t::Schedule chunk{.from_state = 0, .segments = {f1s.segments[0]}};
    const t::Schedule decode{.from_state = f1s.segments[1].begin, .segments = {f1s.segments[1]}};
    std::vector<std::string> compare = kPoints;
    compare.insert(compare.end(), kChunkPoints.begin(), kChunkPoints.end());
    const auto got_chunk = d.run(chunk, compare, call);
    const auto got_decode = d.run(decode, kPoints, call);
    CHECK(checked == std::vector<std::int64_t>{96, 104});
    t::expect_compared(d, got_chunk, chunk, compare);
    t::expect_compared(d, got_decode, decode, kPoints);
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
            CHECK(eager.buffer_allocations <= 1);  // the gated norm's bf16 output, the stage's one transient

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
    TEST_CASE("gdn: s1 layer 0 F2 variant B, golden points and both states at 64, 96, 104") {
        golden_f2(q::GdnVariant::B);
    }

    TEST_CASE("gdn: s1 layer 0 F1 variant B, all eleven points and both states at 96 and 104") {
        golden_f1(q::GdnVariant::B);
    }
}  // TEST_SUITE
