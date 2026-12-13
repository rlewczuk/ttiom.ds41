// SPDX-License-Identifier: Apache-2.0

// Qwen's router, Shared Expert and ffn_combine stages (MOE/STAGES; src/models/qwen4/dense/router.cpp,
// shared_expert.cpp, ffn_combine.cpp) on the stage-test driver (support/driver.hpp), fed golden ffn.x of
// refdata-qwen4's s1 and l1 at the ceiling precision: router.logits, shared.out and shared.gate per shape bucket, the
// staging layout, the host pick against golden router.picks as sets modulo ties of the device's probabilities and
// router.weights at the rows with equal sets; ffn_combine bit for bit against a host bf16(routed + shared_y) of the
// same device tensors; allocation, chunk sets, padding. Every number is printed with its c (bounds.hpp); no bound is
// loosened. Suite `device`: s1 at layer 0, the ffn_combine case and the driver's moe_hook; suite `full`: the other
// layers, l1 and the precision and padding cases.

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>

#include <ttnn/operations/matmul/matmul.hpp>

#include "alloc_check.hpp"
#include "dense/compute_config.hpp"
#include "device_fixture.hpp"
#include "driver.hpp"
#include "models/qwen4/dense/program.hpp"

namespace {

namespace q = ttiom::models::qwen4;
namespace t = ttiom::test::qwen4;
namespace dense = ttiom::test::dense;
using ttiom::test::dense::device;

const std::vector<std::string> kPoints = {"router.logits", "shared.out", "shared.gate"};
constexpr int kStagingWidth = (q::kWidth / 2) + q::kExperts;

void finish() { tt::tt_metal::distributed::Finish(device().mesh_command_queue(0)); }

const std::vector<t::Schedule>& schedules(const std::string& set) {
    for (const t::Run& r : t::qwen4_fast().runs) {
        if (r.set == set) {
            return r.schedules;
        }
    }
    throw std::logic_error("qwen4-fast has no run of " + set);
}

t::Fixture& layer0() { return t::Fixture::get({.layers = {0}}); }
t::Fixture& fast() { return t::Fixture::get({.layers = {0, 1, 2, 3, 39}}); }

std::string shape_name(t::Shape s) {
    switch (s) {
        case t::Shape::Chunk: return "Chunk";
        case t::Shape::Rows32: return "Rows32";
        case t::Shape::Score16: return "Score16";
        case t::Shape::Decode: return "Decode";
    }
    return "?";
}

// The device's picks and weights of a run, by position.
struct Picks {
    std::vector<std::int64_t> positions;
    std::vector<std::int32_t> ids;
    std::vector<float> weights;
};

// Golden ffn.x in; the router; staging's x columns bitwise ffn_x; the host pick on the valid rows; the Shared
// Expert.
void stages_call(t::StepContext& c, Picks& picks) {
    q::Buffers& b = c.program.buffers();
    const int layer = c.layer, k = c.driver.fixture().recipe().args().num_experts_per_tok;
    c.write(b.ffn_x, c.golden_padded("ffn.x"));
    c.program.slots().router->run(layer);
    finish();
    const std::vector<float> staging = t::read_floats(b.staging);
    const std::vector<float> x = t::read_floats(b.ffn_x);
    const int R = b.R();
    REQUIRE(staging.size() == static_cast<std::size_t>(R) * kStagingWidth);
    bool x_equal = true;
    for (int r = 0; r < R && x_equal; ++r) {
        std::vector<std::uint16_t> bits(q::kWidth);
        std::memcpy(bits.data(), staging.data() + (static_cast<std::size_t>(r) * kStagingWidth), q::kWidth * 2);
        for (int i = 0; i < q::kWidth; ++i) {
            const auto want = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(x[(r * q::kWidth) + i]) >> 16);
            x_equal = x_equal && bits[i] == want;
        }
    }
    CHECK_MESSAGE(x_equal, "staging's x columns are not ffn_x's bf16 rows at the step at " << c.first);
    const std::size_t n = static_cast<std::size_t>(c.rows) * static_cast<std::size_t>(k);
    std::vector<std::int32_t> ids(n);
    std::vector<float> weights(n);
    c.program.router(layer).pick(
        layer,
        std::span(staging).first(static_cast<std::size_t>(c.rows) * kStagingWidth),
        c.rows,
        ids,
        weights,
        {},
        {});
    for (int r = 0; r < c.rows; ++r) {
        picks.positions.push_back(c.step.positions.empty() ? c.first + r : c.step.positions[r]);
    }
    picks.ids.insert(picks.ids.end(), ids.begin(), ids.end());
    picks.weights.insert(picks.weights.end(), weights.begin(), weights.end());
    c.program.slots().shared_expert->run(layer);
}

// Per shape bucket: the picks against golden router.picks as sets modulo ties of the device's router.probs (tie
// tolerance 0, the ceiling report's for router.picks), the untied fraction against untied_bound with c; at the rows
// with equal sets, the weights in golden's id order against router.weights (compare_buckets). bounded false: printed
// only.
void check_picks(const t::Driver& d, const t::Schedule& s, const Picks& picks, const t::Captured& probs, bool bounded) {
    const int layer = d.layer();
    const auto k = static_cast<std::int64_t>(picks.ids.size() / picks.positions.size());
    REQUIRE(probs.positions == picks.positions);
    std::vector<t::Shape> order;
    std::map<t::Shape, std::vector<std::size_t>> rows;
    for (std::size_t i = 0; i < picks.positions.size(); ++i) {
        const t::Shape shape = s.shape_at(picks.positions[i]);
        if (!rows.contains(shape)) {
            order.push_back(shape);
        }
        rows[shape].push_back(i);
    }
    t::Captured device_w{.positions = {}, .values = {}, .width = k}, golden_w = device_w;
    for (const t::Shape shape : order) {
        const std::vector<std::size_t>& at = rows[shape];
        const auto n = static_cast<std::int64_t>(at.size());
        dense::HostTensor<std::int64_t> golden{.shape = {n, k}, .data = {}}, ours = golden;
        dense::HostTensor<float> p{.shape = {n, probs.width}, .data = {}};
        std::vector<float> golden_weights;
        for (const std::size_t i : at) {
            const std::int64_t pos = picks.positions[i];
            const dense::HostTensor<std::int64_t> g = d.golden().index_rows(layer, "router.picks", pos, 1);
            golden.data.insert(golden.data.end(), g.data.begin(), g.data.end());
            const dense::HostTensor<float> gw = d.golden().rows(layer, "router.weights", pos, 1);
            golden_weights.insert(golden_weights.end(), gw.data.begin(), gw.data.end());
            for (std::int64_t j = 0; j < k; ++j) {
                ours.data.push_back(picks.ids[(i * k) + j]);
            }
            const auto from = probs.values.begin() + static_cast<std::ptrdiff_t>(i * probs.width);
            p.data.insert(p.data.end(), from, from + probs.width);
        }
        const dense::SetRows sets = dense::compare_topk_sets(golden, ours, p, 0);
        const dense::SetStats stats = sets.stats();
        const t::Phase phase = shape == t::Shape::Decode ? t::Phase::Decode : t::Phase::Prefill;
        const auto c = phase == t::Phase::Prefill
                           ? d.report().sets(t::Mode::PerLayer, std::nullopt, layer, "router.picks")
                           : d.report().sets_decode_max(t::Mode::PerLayer, layer, "router.picks");
        const double fraction = static_cast<double>(stats.untied) / static_cast<double>(stats.rows);
        const double bound = t::untied_bound(d.report(), phase, layer, "router.picks");
        const bool miss = bounded && !(fraction <= bound);
        std::string line = d.report().set() + " L" + std::to_string(layer) + " router.picks " + shape_name(shape) +
                           " (" + std::to_string(stats.rows) + " rows): unequal " + std::to_string(stats.unequal) +
                           " untied " + std::to_string(stats.untied) + " fraction " + std::to_string(fraction) +
                           " gap " + std::to_string(stats.gap);
        if (c) {
            line += " | ceiling untied " + std::to_string(c->untied) + " of " + std::to_string(c->rows);
        } else {
            line += " | ceiling —";
        }
        line += bounded ? " | bound " + std::to_string(bound) : std::string(" | reported only");
        line += miss ? "  MISS" : "";
        MESSAGE(line);
        CHECK_FALSE(miss);
        for (std::size_t r = 0; r < at.size(); ++r) {
            if (sets.unequal[r]) {
                continue;
            }
            const std::size_t i = at[r];
            device_w.positions.push_back(picks.positions[i]);
            golden_w.positions.push_back(picks.positions[i]);
            for (std::int64_t j = 0; j < k; ++j) {
                const std::int64_t id = golden.data[(r * k) + j];
                const auto first = picks.ids.begin() + static_cast<std::ptrdiff_t>(i * k);
                const auto it = std::find(first, first + k, id);
                device_w.values.push_back(picks.weights[it - picks.ids.begin()]);
                golden_w.values.push_back(golden_weights[(r * k) + j]);
            }
        }
    }
    for (const t::BucketResult& b : t::compare_buckets(d.report(), s, layer, "router.weights", device_w, golden_w)) {
        MESSAGE(b.line);
        CHECK_FALSE(b.miss);
    }
}

// The router and Shared Expert on a schedule of `set` at `layer`, every point and the picks checked.
void schedule_case(t::Fixture& f, const std::string& set, int layer, const t::Schedule& s, bool picks_bounded = true) {
    t::Driver d(f, set, layer);
    Picks picks;
    const auto got = d.run(s, kPoints, [&](t::StepContext& c) { stages_call(c, picks); }, {"router.probs"});
    t::expect_compared(d, got, s, kPoints);
    check_picks(d, s, picks, got.at("router.probs"), picks_bounded);
}

void both_s1_schedules(t::Fixture& f, int layer) {
    for (const t::Schedule& s : schedules("s1")) {
        MESSAGE(
            "s1 L" << layer << ": " << shape_name(s.segments.front().shape) << " [" << s.from_state << ", "
                   << s.segments.back().end << ")");
        schedule_case(f, "s1", layer, s);
    }
}

// Host: bf16 round to nearest even of an fp32 value (finite), as the packer's.
std::uint32_t bf16_rne(float v) {
    const auto bits = std::bit_cast<std::uint32_t>(v);
    return (bits + 0x7FFFU + ((bits >> 16) & 1U)) & 0xFFFF0000U;
}

// The valid rows of shared_y against a host sigmoid(g) · out on the stage's own shared.out and shared.gate (read back
// at their points), in double. The device's ACCURATE sigmoid and fp32 multiply leave a few fp32 ulps, so rel L2
// ≤ 1e-5 (and max |Δ| / max |ref| ≤ 1e-5) catches a wrong sigmoid mode, a broadcast along the wrong axis or g's padded
// columns read (each an error of 1e-2 or more) without the golden ceiling's noise.
void check_shared_y(const std::map<std::string, t::Captured>& got, const std::vector<float>& shared_y, int rows) {
    const t::Captured &out = got.at("shared.out"), &gate = got.at("shared.gate");
    REQUIRE(out.width == q::kWidth);
    REQUIRE(gate.width == 1);
    REQUIRE(out.values.size() == static_cast<std::size_t>(rows) * q::kWidth);
    std::vector<float> want(out.values.size());
    for (int r = 0; r < rows; ++r) {
        const double s = 1.0 / (1.0 + std::exp(-static_cast<double>(gate.values[r])));
        for (int c = 0; c < q::kWidth; ++c) {
            const std::size_t i = (static_cast<std::size_t>(r) * q::kWidth) + c;
            want[i] = static_cast<float>(s * out.values[i]);
        }
    }
    const std::vector<float> device_rows(shared_y.begin(), shared_y.begin() + static_cast<std::ptrdiff_t>(want.size()));
    const dense::Metrics m = dense::compare(device_rows, want);
    double peak = 0;
    for (const float v : want) {
        peak = std::max(peak, static_cast<double>(std::abs(v)));
    }
    MESSAGE(
        "shared_y vs host sigmoid(shared.gate) · shared.out, " << rows << " rows: rel_l2 " << m.rel_l2 << " max_abs "
                                                               << m.max_abs << " (max |ref| " << peak << ")");
    CHECK(peak > 0);
    CHECK(m.nonfinite_equal);
    CHECK(m.rel_l2 <= 1e-5);
    CHECK(m.max_abs <= 1e-5 * peak);
}

// A MoeHook recording hot's calls, and writing kRecorded into combine's out.
constexpr float kRecorded = 3.5F;
class RecordingMoe final : public ttiom::dense::MoeHook {
public:
    explicit RecordingMoe(t::Driver& d) : d_(d) {}
    int route(const ttiom::dense::MoeInput&) override { return 0; }
    void hot(const ttiom::dense::MoeDeviceInput& in) override {
        hot_layers.push_back(in.layer);
        hot_x.push_back(in.x.buffer()->address());
    }
    void cold(const ttiom::dense::MoeInput&) override {}
    void combine(const ttiom::dense::MoeDeviceInput& in, ttnn::Tensor& out) override {
        combine_layers.push_back(in.layer);
        const auto R = static_cast<std::int64_t>(out.logical_shape()[-2]);
        d_.current().write(
            out,
            dense::HostTensor<float>{
                .shape = {R, q::kWidth},
                .data = std::vector<float>(static_cast<std::size_t>(R) * q::kWidth, kRecorded)});
    }
    std::vector<int> hot_layers, combine_layers;
    std::vector<std::uint64_t> hot_x;

private:
    t::Driver& d_;
};

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("MOE stages: s1 layer 0, both schedules") { both_s1_schedules(layer0(), 0); }

    TEST_CASE("router: logits and the SE gate of the merged matmul at R 32 equal the separate matmuls bitwise") {
        t::Fixture& f = layer0();
        t::Driver d(f, "s1", 0);
        const std::vector<std::int32_t>& tokens = d.golden().tokens();
        constexpr int kRows = 20;
        const ttiom::dense::Step step{
            .mode = ttiom::dense::Mode::Prefill,
            .tokens = std::span(tokens).first(kRows),
            .start_pos = 0,
            .logits = ttiom::dense::Logits::Last};
        std::vector<float> want_logits, want_g;
        const auto got = d.run_step(step, t::kDecodeR, {"router.logits", "shared.gate"}, [&](t::StepContext& c) {
            q::Buffers& b = c.program.buffers();
            REQUIRE(b.shared_gate.has_value());  // the ceiling precision sets router: the merge is on
            c.write(b.ffn_x, c.golden_padded("ffn.x"));
            c.program.slots().router->run(0);
            c.program.slots().shared_expert->run(0);
            // The separate calls as the chunk shape makes them (router.cpp, shared_expert.cpp), on the same ffn_x.
            const auto separate = [&](const char* name, std::size_t width) {
                const ttnn::Tensor out = ttnn::matmul(
                    b.ffn_x,
                    f.recipe().weights().at(0, name),
                    false,
                    false,
                    std::nullopt,
                    ttnn::DataType::FLOAT32,
                    std::nullopt,
                    std::nullopt,
                    ttiom::dense::matmul_config(tt::tt_metal::MathFidelity::HiFi4));
                std::vector<float> v = t::read_floats(out);
                v.resize(kRows * width);  // the step's valid rows
                return v;
            };
            want_logits = separate("mlp.gate.weight", q::kExperts);
            want_g = separate("mlp.shared_expert_gate.weight", 1);
        });
        const auto bitwise = [](const std::vector<float>& a, const std::vector<float>& b) {
            return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
        };
        CHECK(bitwise(got.at("router.logits").values, want_logits));
        CHECK(bitwise(got.at("shared.gate").values, want_g));
    }

    TEST_CASE("ffn_combine: ffn_y = bf16(routed + shared_y) bit for bit; no allocation on a second run; carried") {
        t::Fixture& f = layer0();
        t::Driver d(f, "s1", 0);
        const std::vector<std::int32_t>& tokens = d.golden().tokens();
        for (const auto [R, rows] : {std::pair{t::kDecodeR, 5}, std::pair{t::kChunkR, 100}}) {
            CAPTURE(R);
            const ttiom::dense::Step step{
                .mode = ttiom::dense::Mode::Prefill,
                .tokens = std::span(tokens).first(static_cast<std::size_t>(rows)),
                .start_pos = 0,
                .logits = ttiom::dense::Logits::Last};
            q::Slots* slots = nullptr;
            std::vector<float> shared_y;
            const auto got = d.run_step(step, R, {"shared.out", "shared.gate"}, [&](t::StepContext& c) {
                q::Buffers& b = c.program.buffers();
                slots = &c.program.slots();
                c.write(b.ffn_x, c.golden_padded("ffn.x"));
                slots->router->run(0);  // at R 32 it computes the Shared Expert's g (router.cpp)
                slots->shared_expert->run(0);
                c.write(b.routed, c.golden_padded("routed.out"));
                slots->ffn_combine->run(0);
                finish();
                const std::vector<float> routed = t::read_floats(b.routed), shared = t::read_floats(b.shared_y),
                                         y = t::read_floats(b.ffn_y);
                REQUIRE(y.size() == static_cast<std::size_t>(R) * q::kWidth);
                std::size_t differ = 0, first = y.size();
                for (std::size_t i = 0; i < y.size(); ++i) {
                    if (std::bit_cast<std::uint32_t>(y[i]) != bf16_rne(routed[i] + shared[i])) {
                        first = differ++ == 0 ? i : first;
                    }
                }
                if (differ > 0) {
                    MESSAGE(
                        differ << " values differ; the first at " << first << ": routed " << routed[first]
                               << " shared_y " << shared[first] << " ffn_y " << y[first] << " host "
                               << std::bit_cast<float>(bf16_rne(routed[first] + shared[first])));
                }
                CHECK(differ == 0);
                shared_y = shared;
            });
            REQUIRE(slots != nullptr);
            check_shared_y(got, shared_y, rows);
            ttiom::dense::ShapeEnv& env = d.env(R);
            ttiom::dense::PointSink* points = env.points;
            env.points = nullptr;
            dense::expect_no_allocation(device(), [&] {
                slots->router->run(0);
                slots->shared_expert->run(0);
                slots->ffn_combine->run(0);
            });
            env.points = points;
        }
        q::Program& p = d.program(t::kChunkR);
        q::Buffers& b = p.buffers();
        const auto address = [](const ttnn::Tensor& x) { return x.buffer()->address(); };
        const auto shared = address(b.shared_y), routed = address(b.routed), y = address(b.ffn_y);
        p.add_chunk_sets(1);
        p.bind_chunk(1);
        CHECK(address(b.shared_y) != shared);
        CHECK(address(b.routed) == routed);
        CHECK(address(b.ffn_y) == y);
        p.bind_chunk(0);
        CHECK(address(b.shared_y) == shared);
    }
}

TEST_SUITE("device") {
    TEST_CASE("moe_hook: hooks(R) reach the driver's moe_hook when set, golden routed.out when reset") {
        t::Fixture& f = layer0();
        t::Driver d(f, "s1", 0);
        RecordingMoe rec(d);
        const std::vector<std::int32_t>& tokens = d.golden().tokens();
        constexpr int kRows = 5;
        const ttiom::dense::Step step{
            .mode = ttiom::dense::Mode::Prefill,
            .tokens = std::span(tokens).first(kRows),
            .start_pos = 0,
            .logits = ttiom::dense::Logits::Last};
        (void)d.run_step(step, t::kDecodeR, {}, [&](t::StepContext& c) {
            q::Buffers& b = c.program.buffers();
            c.write(b.ffn_x, c.golden_padded("ffn.x"));
            d.moe_hook = &rec;
            c.program.segment_b(0, d.hooks(t::kDecodeR));
            d.hooks(t::kDecodeR).moe_combine(0, b.routed);
            finish();
            const std::vector<float> set = t::read_floats(b.routed);
            CHECK(std::all_of(set.begin(), set.end(), [](float v) { return v == kRecorded; }));
            d.moe_hook = nullptr;
            d.hooks(t::kDecodeR).moe_combine(0, b.routed);
            finish();
            const std::vector<float> reset = t::read_floats(b.routed);
            const std::vector<float> golden = c.golden("routed.out").data;
            REQUIRE(golden.size() == static_cast<std::size_t>(kRows) * q::kWidth);
            CHECK(std::memcmp(reset.data(), golden.data(), golden.size() * sizeof(float)) == 0);
            CHECK(rec.hot_x == std::vector<std::uint64_t>{c.program.moe_x().buffer()->address()});
        });
        CHECK(rec.hot_layers == std::vector<int>{0});
        CHECK(rec.combine_layers == std::vector<int>{0});
    }
}

TEST_SUITE("full") {
    TEST_CASE("MOE stages: s1 layers 1, 2, 3 and 39, both schedules") {
        for (const int layer : {1, 2, 3, 39}) {
            both_s1_schedules(fast(), layer);
        }
    }

    TEST_CASE("MOE stages: l1 layers 3 and 39 from state 2048") {
        for (const int layer : {3, 39}) {
            for (const t::Schedule& s : schedules("l1")) {
                MESSAGE("l1 L" << layer << " from " << s.from_state);
                schedule_case(fast(), "l1", layer, s);
            }
        }
    }

    TEST_CASE("MOE stages: Precision{} (router off), s1 layer 0: logits and Shared Expert bounded, picks printed") {
        // bf16 logits flip near-ties the ceiling's fp32 logits keep, so c's untied fraction does not apply to them.
        t::Fixture& f = t::Fixture::get({.layers = {0}, .precision = q::Precision{}});
        schedule_case(f, "s1", 0, schedules("s1").front(), false);
    }

    TEST_CASE("MOE stages: the valid rows do not depend on the padded rows") {
        t::Fixture& f = layer0();
        t::Driver d(f, "s1", 0);
        const std::vector<std::int32_t>& tokens = d.golden().tokens();
        const ttiom::dense::Step step{
            .mode = ttiom::dense::Mode::Decode,
            .tokens = std::span(tokens).subspan(40, 5),
            .start_pos = 40,
            .logits = ttiom::dense::Logits::Last};
        const std::vector<std::string> points = {"router.logits", "router.probs", "shared.out", "shared.gate"};
        std::map<t::Padding, Picks> picks;
        std::map<t::Padding, std::map<std::string, t::Captured>> got;
        for (const t::Padding padding : {t::Padding::zeros, t::Padding::golden_rows}) {
            got[padding] = d.run_step(
                step, t::kDecodeR, points, [&](t::StepContext& c) { stages_call(c, picks[padding]); }, padding);
        }
        for (const std::string& p : points) {
            CAPTURE(p);
            const t::Captured &a = got[t::Padding::zeros].at(p), &b = got[t::Padding::golden_rows].at(p);
            REQUIRE(a.values.size() == b.values.size());
            CHECK(std::memcmp(a.values.data(), b.values.data(), a.values.size() * sizeof(float)) == 0);
        }
        CHECK(picks[t::Padding::zeros].ids == picks[t::Padding::golden_rows].ids);
        const std::vector<float>&wz = picks[t::Padding::zeros].weights, &wg = picks[t::Padding::golden_rows].weights;
        CHECK(std::memcmp(wz.data(), wg.data(), wz.size() * sizeof(float)) == 0);
    }
}
