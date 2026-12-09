// SPDX-License-Identifier: Apache-2.0

// Qwen's Engram device stage and conv history (ENGRAM/STAGE; src/models/qwen4/dense/engram_add.cpp,
// engram_history.cpp) on the stage-test driver (support/driver.hpp) at layer 1: the stage run directly
// (program.slots().engram->run) on rows from a shared engram::EngramStage hook over GoldenEngramSource (or the
// production Lookup), fed golden `in`, in qwen4-fast's two s1 schedules; the history at the call ends against
// state/{R}, a restore from state/64, padding, two Sessions in one step, allocation, the production hook, and the
// stage without the Engram loaded. Every number is printed with its c (bounds.hpp); no bound is loosened.

#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "alloc_check.hpp"
#include "conv_history.hpp"
#include "dense/runtime.hpp"
#include "dense/step_checks.hpp"
#include "device_fixture.hpp"
#include "driver.hpp"
#include "golden_engram_source.hpp"
#include "models/qwen4/dense/engram_add.hpp"
#include "models/qwen4/dense/engram_history.hpp"
#include "models/qwen4/dense/program.hpp"
#include "models/qwen4/model.hpp"
#include "ttiom/engine/model.hpp"
#include "ttiom/engram/engram.hpp"
#include "ttiom/ops/row_write.hpp"

namespace {

namespace q = ttiom::models::qwen4;
namespace t = ttiom::test::qwen4;
using ttiom::test::dense::device;
using ttiom::test::dense::expect_no_allocation;

constexpr int kLayer = t::kEngramLayer;
constexpr int kWide = q::EngramHistory::kWidth;
constexpr int kSlots = q::EngramHistory::kSlots;

const std::vector<std::string> kPoints = {
    "engram.key", "engram.query", "engram.value", "engram.gated", "engram.conv_in", "engram.out"};

// Layer 1 with the Engram weights and a history of 2 sets; and without the Engram (as qwen4_gr loads).
t::Fixture& engram_fixture() {
    return t::Fixture::get(
        {.layers = {kLayer}, .precision = std::nullopt, .top = false, .engram = true, .sessions = 2});
}
t::Fixture& plain_fixture() { return t::Fixture::get({.layers = {kLayer}, .precision = std::nullopt, .top = false}); }

q::EngramHistory& history(t::Fixture& f) {
    auto* h = dynamic_cast<q::EngramHistory*>(f.recipe().session_state().engram.get());
    REQUIRE(h != nullptr);
    return *h;
}

const std::vector<t::Schedule>& s1_schedules() {
    for (const t::Run& r : t::qwen4_fast().runs) {
        if (r.set == "s1") {
            return r.schedules;
        }
    }
    throw std::logic_error("qwen4-fast has no run of s1");
}

void finish() { tt::tt_metal::distributed::Finish(device().mesh_command_queue(0)); }

std::vector<float> read_history(t::Fixture& f) {
    finish();
    return t::read_floats(history(f).tensor());
}

void write_history(t::Fixture& f, std::vector<float> values) {
    ttnn::Tensor& h = history(f).tensor();
    ttnn::copy_to_device(ttnn::Tensor::from_vector(std::move(values), h.tensor_spec()), h);
    finish();
}

std::span<float> set_rows(std::vector<float>& all, int set) {
    return std::span(all).subspan(static_cast<std::size_t>(set) * kSlots * kWide, std::size_t{kSlots} * kWide);
}

// state/{R}'s engram.conv ([8192, 9], HF's order) into `set` in slot order; the other set's rows unchanged.
void restore_set(t::Fixture& f, const t::Golden& g, int set, std::int64_t R) {
    const t::HostTensor<float> hf = g.state(R, kLayer, "engram.conv");
    const std::vector<float> slots = t::hf_to_slots(hf.data, R, kWide);
    std::vector<float> all = read_history(f);
    std::copy(slots.begin(), slots.end(), set_rows(all, set).begin());
    write_history(f, std::move(all));
}

// The shared Engram hook a case drives: prepare once, then per step begin, upload and rows of layer 1. The hook
// stages a step of ≤ 32 rows at R 32 (dense::step_shape, as the Runtime runs it); the driver runs Chunk steps at
// kChunkR, so such a step's rows are copied into rows 0..31 of a zero [kChunkR, 2048] tensor made here.
class Hook {
public:
    explicit Hook(t::Fixture& f, std::unique_ptr<ttiom::engram::EngramStage> stage) : stage_(std::move(stage)) {
        stage_->prepare(ttiom::dense::Context{
            .device = device(),
            .model_dir = f.dir(),
            .decode_rows = t::kDecodeR,
            .chunk_tokens = t::kChunkR,
            .upload = {},
            .upload_sharded = {},
            .engram_layers = {kLayer}});
        wide_ = ttnn::zeros(
            ttnn::Shape({1, 1, t::kChunkR, static_cast<std::uint32_t>(t::kDim)}),
            ttnn::DataType::BFLOAT16,
            ttnn::Layout::ROW_MAJOR,
            std::ref(device()),
            tt::tt_metal::MemoryConfig{});
        std::vector<std::uint32_t> ids(t::kDecodeR);
        for (std::size_t i = 0; i < ids.size(); ++i) {
            ids[i] = static_cast<std::uint32_t>(i);
        }
        const tt::tt_metal::TensorSpec spec(
            ttnn::Shape({static_cast<std::uint32_t>(t::kDecodeR)}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::UINT32,
                tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                tt::tt_metal::MemoryConfig{}));
        identity_ = ttnn::Tensor::from_vector(ids, spec, &device());
    }
    ttiom::engram::EngramStage& stage() { return *stage_; }
    const ttnn::Tensor& rows(const ttiom::dense::Step& step, int R) {
        stage_->begin(step);
        stage_->upload(step, kLayer);
        const int staged = ttiom::dense::step_shape(static_cast<int>(step.tokens.size()), t::kChunkR);
        if (staged == R) {
            return stage_->rows(kLayer, R);
        }
        REQUIRE(R == t::kChunkR);
        ttiom::ops::write_rows(stage_->rows(kLayer, staged), identity_, wide_, 0);
        return wide_;
    }

private:
    std::unique_ptr<ttiom::engram::EngramStage> stage_;
    ttnn::Tensor wide_, identity_;  // [kChunkR, 2048] bf16 ROW_MAJOR; [32] u32 0..31
};

// Golden `in` into the streams, the stage, and the streams after it as point attn.gr.in.
void engram_call(Hook& hook, t::StepContext& c) {
    q::Buffers& b = c.program.buffers();
    const ttnn::Tensor& rows = hook.rows(c.step, b.R());
    c.write(b.streams, "in");
    c.program.slots().engram->run(kLayer, rows);
    c.point("attn.gr.in", b.streams);
}

// GR/STAGES review R1-1: each named point was compared at every position of the run.
void expect_compared(
    const std::map<std::string, t::Captured>& got, const t::Schedule& s, const std::vector<std::string>& points) {
    std::vector<std::int64_t> want;
    for (std::int64_t p = s.from_state; p < s.segments.back().end; ++p) {
        want.push_back(p);
    }
    for (const std::string& p : points) {
        CAPTURE(p);
        REQUIRE(got.contains(p));
        CHECK(got.at(p).positions == want);
    }
}

// The streams after the stage against golden in + engram.out, bounded by engram.out's c.
void check_streams(t::Driver& d, const t::Schedule& s, const std::map<std::string, t::Captured>& got) {
    const t::Captured& device_rows = got.at("attn.gr.in");
    const std::int64_t first = s.from_state, n = s.segments.back().end - first;
    t::HostTensor<float> in = d.golden().rows(kLayer, "in", first, n);
    const t::HostTensor<float> out = d.golden().rows(kLayer, "engram.out", first, n);
    for (std::size_t i = 0; i < in.data.size(); ++i) {
        in.data[i] += out.data[i];
    }
    std::vector<std::int64_t> positions(static_cast<std::size_t>(n));
    std::iota(positions.begin(), positions.end(), first);
    const t::Captured golden{.positions = positions, .values = in.data, .width = device_rows.width};
    for (const t::BucketResult& b : t::compare_buckets(d.report(), s, kLayer, "engram.out", device_rows, golden)) {
        MESSAGE("streams after the stage vs in + " << b.line);
        CHECK_FALSE(b.miss);
    }
}

// A set's history in HF's order at R against state/{R}'s engram.conv (no c in the report: the floor).
void check_history(t::Fixture& f, const t::Golden& g, int set, std::int64_t R) {
    std::vector<float> all = read_history(f);
    const std::span<float> rows = set_rows(all, set);
    const std::vector<float> hf = t::slots_to_hf(rows, R, kWide);
    const t::HostTensor<float> want = g.state(R, kLayer, "engram.conv");
    const ttiom::test::dense::Metrics m = ttiom::test::dense::compare(hf, want.data);
    const std::string line = t::report_line(
        "s1 L1 engram.conv set " + std::to_string(set) + " at R " + std::to_string(R), m, std::nullopt, t::kPointFloor);
    MESSAGE(line);
    CHECK(m.nonfinite_equal);
    CHECK(m.rel_l2 <= t::kPointFloor);
}

// The history rows of positions [R − 9, R) against golden engram.conv_in, in slot order; c is the report's prefill
// engram.conv_in (printed only: the bound is the floor).
void check_history_conv_in(t::Driver& d, t::Fixture& f, int set, std::int64_t R, const std::string& what) {
    const t::Golden& g = d.golden();
    std::vector<float> all = read_history(f);
    const std::span<float> rows = set_rows(all, set);
    std::vector<float> want(rows.size());
    for (std::int64_t p = R - kSlots; p < R; ++p) {
        const t::HostTensor<float> r = g.rows(kLayer, "engram.conv_in", p, 1);
        std::copy(r.data.begin(), r.data.end(), want.begin() + ((p % kSlots) * kWide));
    }
    const ttiom::test::dense::Metrics m =
        ttiom::test::dense::compare(std::vector<float>(rows.begin(), rows.end()), want);
    MESSAGE(t::report_line(
        what + " history vs conv_in [" + std::to_string(R - kSlots) + ", " + std::to_string(R) + ")",
        m,
        d.report().point(t::Mode::PerLayer, std::nullopt, kLayer, "engram.conv_in"),
        t::kPointFloor));
    CHECK(m.rel_l2 <= t::kPointFloor);
}

std::unique_ptr<ttiom::engram::EngramStage> golden_hook(t::GoldenEngramSource& source, const t::Golden& g) {
    source.use(g);
    return std::make_unique<ttiom::engram::EngramStage>(source, t::kDim);
}

bool bitwise_equal(std::span<const float> a, std::span<const float> b) {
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

void schedule_case(std::size_t index, const std::vector<std::int64_t>& history_at) {
    t::Fixture& f = engram_fixture();
    t::Driver d(f, "s1", kLayer);
    t::GoldenEngramSource source;
    Hook hook(f, golden_hook(source, d.golden()));
    const t::Schedule& s = s1_schedules().at(index);
    history(f).reset(0);
    const std::vector<std::int64_t>& state_at = d.golden().state_at();
    std::vector<std::int64_t> checked;
    const auto got = d.run(
        s,
        kPoints,
        [&](t::StepContext& c) {
            engram_call(hook, c);
            const std::int64_t end = c.first + c.rows;
            if (std::find(state_at.begin(), state_at.end(), end) != state_at.end()) {
                check_history(f, d.golden(), 0, end);
                checked.push_back(end);
            }
        },
        {"attn.gr.in"});
    CHECK(checked == history_at);
    expect_compared(got, s, kPoints);
    check_streams(d, s, got);
}

}  // namespace

TEST_CASE("engram: without the Engram loaded the stage allocates nothing and run throws") {
    t::Fixture& f = plain_fixture();
    CHECK(f.recipe().session_state().engram == nullptr);
    t::Driver d(f, "s1", kLayer);
    q::Program& program = d.program(t::kDecodeR);
    std::unique_ptr<q::EngramStage> stage;
    const std::size_t bytes =
        ttiom::dense::detail::measure(device(), [&] { stage = q::make_engram_add(program.env()); });
    CHECK(bytes == 0);
    const ttnn::Tensor& rows = program.buffers().e0;
    CHECK_THROWS_AS(stage->run(kLayer, rows), std::logic_error);
    const std::vector<std::int32_t> ids(4, 0);
    const ttiom::dense::Step step{
        .mode = ttiom::dense::Mode::Prefill, .tokens = ids, .start_pos = 0, .logits = ttiom::dense::Logits::Last};
    CHECK_NOTHROW(stage->tables(step, 0, program.env().tables));
    CHECK_THROWS_AS((void)program.env().tables.tensor("engram.tap1"), std::out_of_range);
}

TEST_CASE("engram: the history's sets, rows and reset") {
    t::Fixture& f = engram_fixture();
    q::EngramHistory& h = history(f);
    CHECK(h.sets() == 2);
    CHECK(q::EngramHistory::first_row(1) == 9);
    CHECK(h.bytes_per_session() == 294912);
    CHECK(f.load_report().kv >= 2 * h.bytes_per_session());
    CHECK(h.tensor().logical_shape() == ttnn::Shape({1, 1, 18, 8192}));
    const std::vector<float> before = random_values(std::size_t{2} * kSlots * kWide, 7);
    write_history(f, before);
    h.reset(1);
    std::vector<float> after = read_history(f);
    std::vector<float> b = before;
    CHECK(bitwise_equal(set_rows(after, 0), set_rows(b, 0)));
    const std::span<float> one = set_rows(after, 1);
    CHECK(std::all_of(one.begin(), one.end(), [](float x) { return x == 0.0f; }));
    CHECK_THROWS_AS(h.reset(2), std::invalid_argument);
}

TEST_CASE("engram: s1 Chunk [0, 96) + Decode, golden rows") { schedule_case(0, {96, 104}); }
TEST_CASE("engram: s1 Rows32 [0, 64) + Score16 + Decode, golden rows") { schedule_case(1, {64, 96, 104}); }

TEST_CASE("engram: a restore from state/64 continues [64, 96) + Decode (GR/STAGES R1-2)") {
    t::Fixture& f = engram_fixture();
    const std::vector<t::Schedule> schedules = {
        {64, {{t::Shape::Chunk, 64, 96}, {t::Shape::Decode, 96, 104}}},
        {64, {{t::Shape::Score16, 64, 96}, {t::Shape::Decode, 96, 104}}}};
    for (const t::Schedule& s : schedules) {
        MESSAGE(
            "restore run: " << std::string(s.segments.front().shape == t::Shape::Chunk ? "Chunk" : "Score16")
                            << " [64, 96) + Decode [96, 104)");
        t::Driver d(f, "s1", kLayer);
        t::GoldenEngramSource source;
        Hook hook(f, golden_hook(source, d.golden()));
        std::vector<std::int64_t> started;
        int steps = 0, steps_at_start = -1;
        d.on_start_state = [&](std::int64_t R) {
            started.push_back(R);
            steps_at_start = steps;
            history(f).reset(0);
            restore_set(f, d.golden(), 0, R);
        };
        d.before_step = [&](const ttiom::dense::Step&) { ++steps; };
        std::vector<std::int64_t> checked;
        const auto got = d.run(
            s,
            kPoints,
            [&](t::StepContext& c) {
                engram_call(hook, c);
                const std::int64_t end = c.first + c.rows;
                if (end == 96 || end == 104) {
                    check_history(f, d.golden(), 0, end);
                    checked.push_back(end);
                }
            },
            {"attn.gr.in"});
        CHECK(checked == std::vector<std::int64_t>{96, 104});
        CHECK(started == std::vector<std::int64_t>{64});
        CHECK(steps_at_start == 0);
        CHECK(steps == static_cast<int>(s.steps(t::kChunkR).size()));
        expect_compared(got, s, kPoints);
        check_streams(d, s, got);
    }
}

TEST_CASE("engram: a padded 32-row step changes only its own Session's slot") {
    t::Fixture& f = engram_fixture();
    t::Driver d(f, "s1", kLayer);
    t::GoldenEngramSource source;
    Hook hook(f, golden_hook(source, d.golden()));
    const std::vector<float> before = random_values(std::size_t{2} * kSlots * kWide, 11);
    write_history(f, before);
    const std::vector<std::int32_t> ids = {d.golden().tokens().at(70)};
    const std::vector<std::int32_t> sessions = {1};
    const std::vector<std::int64_t> positions = {70};
    const ttiom::dense::Step step{
        .mode = ttiom::dense::Mode::Decode,
        .tokens = ids,
        .start_pos = 70,
        .logits = ttiom::dense::Logits::Last,
        .sessions = sessions,
        .positions = positions};
    d.run_step(step, t::kDecodeR, {}, [&](t::StepContext& c) { engram_call(hook, c); });
    std::vector<float> after = read_history(f);
    std::vector<float> b = before;
    CHECK(bitwise_equal(set_rows(after, 0), set_rows(b, 0)));
    const int changed = kSlots + (70 % kSlots);
    for (int r = kSlots; r < 2 * kSlots; ++r) {
        CAPTURE(r);
        const auto row = [&](std::vector<float>& v) { return std::span(v).subspan(std::size_t(r) * kWide, kWide); };
        CHECK(bitwise_equal(row(after), row(b)) == (r != changed));
    }
}

TEST_CASE("engram: two Sessions in one 32-row step, a decode row and a score window") {
    t::Fixture& f = engram_fixture();
    t::Driver d(f, "s1", kLayer);
    t::GoldenEngramSource source;
    Hook hook(f, golden_hook(source, d.golden()));
    const std::vector<std::int32_t>& all_ids = d.golden().tokens();
    // Session A (set 0): Decode at 96 from state/96. Session B (set 1): Score [64, 80) from state/64.
    std::vector<std::int32_t> ids = {all_ids.at(96)};
    std::vector<std::int32_t> sessions = {0};
    std::vector<std::int64_t> positions = {96};
    std::vector<ttiom::dense::Mode> modes = {ttiom::dense::Mode::Decode};
    for (std::int64_t p = 64; p < 80; ++p) {
        ids.push_back(all_ids.at(static_cast<std::size_t>(p)));
        sessions.push_back(1);
        positions.push_back(p);
        modes.push_back(ttiom::dense::Mode::Score);
    }
    history(f).reset(0);
    history(f).reset(1);
    restore_set(f, d.golden(), 0, 96);
    restore_set(f, d.golden(), 1, 64);
    const ttiom::dense::Step step{
        .mode = ttiom::dense::Mode::Decode,
        .tokens = ids,
        .start_pos = 96,
        .logits = ttiom::dense::Logits::Last,
        .sessions = sessions,
        .positions = positions,
        .modes = modes};
    const auto got = d.run_step(step, t::kDecodeR, {"engram.out"}, [&](t::StepContext& c) { engram_call(hook, c); });
    const t::Captured& out = got.at("engram.out");
    REQUIRE(out.positions == positions);
    const auto w = static_cast<std::size_t>(out.width);
    struct Part {
        const char* what;
        std::size_t first, rows;
        std::int64_t pos;
        t::Phase phase;
    };
    for (const Part& part :
         {Part{"Session A decode 96", 0, 1, 96, t::Phase::Decode},
          Part{"Session B score [64, 80)", 1, 16, 64, t::Phase::Prefill}}) {
        const std::span<const float> dev = std::span(out.values).subspan(part.first * w, part.rows * w);
        const t::HostTensor<float> g =
            d.golden().rows(kLayer, "engram.out", part.pos, static_cast<std::int64_t>(part.rows));
        const ttiom::test::dense::Metrics m = ttiom::test::dense::compare(dev, g.data);
        const std::optional<double> bound = t::point_bound(d.report(), part.phase, kLayer, "engram.out");
        const std::optional<t::CeilingPoint> c =
            part.phase == t::Phase::Prefill ? d.report().point(t::Mode::PerLayer, std::nullopt, kLayer, "engram.out")
                                            : d.report().decode_max(t::Mode::PerLayer, kLayer, "engram.out");
        MESSAGE(t::report_line(std::string("s1 L1 engram.out ") + part.what, m, c, bound));
        REQUIRE(bound.has_value());
        CHECK(m.rel_l2 <= *bound);
    }
    check_history_conv_in(d, f, 0, 97, "Session A");
    check_history_conv_in(d, f, 1, 80, "Session B");
}

TEST_CASE("engram: a chunk step and a 32-row step allocate nothing after the warm-up; the memory report") {
    t::Fixture& with = engram_fixture();
    t::Driver d(with, "s1", kLayer);
    t::GoldenEngramSource source;
    Hook hook(with, golden_hook(source, d.golden()));
    history(with).reset(0);
    const std::span<const std::int32_t> ids(d.golden().tokens());
    for (const int R : {t::kChunkR, t::kDecodeR}) {
        CAPTURE(R);
        const int n = R == t::kChunkR ? 64 : 32;
        const ttiom::dense::Step step{
            .mode = ttiom::dense::Mode::Prefill,
            .tokens = ids.subspan(0, static_cast<std::size_t>(n)),
            .start_pos = 0,
            .logits = ttiom::dense::Logits::Last};
        q::Program& program = d.program(R);
        program.tables({&step, 1});
        program.write_tables(0);
        ttiom::dense::ShapeEnv& env = d.env(R);
        env.rows = n;
        ttiom::dense::PointSink* sink = env.points;
        env.points = nullptr;
        const ttnn::Tensor& rows = hook.rows(step, R);
        program.slots().engram->run(kLayer, rows);  // warm-up: compiles the programs
        expect_no_allocation(device(), [&] { program.slots().engram->run(kLayer, rows); });
        env.points = sink;
    }
    // The stage's scratch shows in program construction: with the Engram minus without, at least the listed
    // buffers (X, A, C, tap [R, 8192] and value [R, 2048], fp32: 139,264 B a row).
    t::Fixture& without = plain_fixture();
    for (const int R : {t::kDecodeR, t::kChunkR}) {
        CAPTURE(R);
        std::size_t bytes[2] = {0, 0};
        int i = 0;
        for (t::Fixture* f : {&with, &without}) {
            ttiom::dense::ShapeEnv env{.device = device(), .R = R, .config = f->config()};
            std::unique_ptr<ttiom::dense::LayerProgram> p;
            bytes[i++] = ttiom::dense::detail::measure(device(), [&] { p = f->recipe().program(env); });
        }
        MESSAGE(
            "program construction at R " << R << ": " << bytes[0] << " B with the Engram, " << bytes[1]
                                         << " B without");
        CHECK(bytes[0] >= bytes[1] + (std::size_t{139264} * static_cast<std::size_t>(R)));
    }
    MESSAGE("load report kv: " << with.load_report().kv << " B");
    CHECK(with.load_report().kv >= std::size_t{2} * history(with).bytes_per_session());
    CHECK(without.load_report().kv == 0);
}

TEST_CASE("engram: the production hook over engram.gguf and engram_policy, s1 Chunk [0, 64)") {
    t::Fixture& f = engram_fixture();
    t::Driver d(f, "s1", kLayer);
    const std::unique_ptr<ttiom::engram::HashPolicy> policy = q::model().engram_policy(f.dir());
    REQUIRE(policy != nullptr);
    Hook hook(f, std::make_unique<ttiom::engram::EngramStage>(f.dir().engram(), *policy, ttiom::engram::Config{}));
    hook.stage().reset(0);
    history(f).reset(0);
    const t::Schedule s{0, {{t::Shape::Chunk, 0, 64}}};
    const auto got = d.run(s, {"engram.out"}, [&](t::StepContext& c) { engram_call(hook, c); });
    expect_compared(got, s, {"engram.out"});
}
