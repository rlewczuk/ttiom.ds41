// SPDX-License-Identifier: Apache-2.0

// GR's reads and writes (GR/STAGES; src/models/qwen4/dense/gr.cpp) on the stage-test driver (support/driver.hpp),
// fed refdata-qwen4's golden inputs at qwen4-fast's layers and schedules, against bounds.hpp's bounds with c printed;
// the embedding through segment A_0 with stand-ins; padding, allocation and chunk sets. Only the driver's public
// interface and Qwen's testing.hpp: what a sibling's cases use.

#include <doctest/doctest.h>

#include <cstdint>
#include <cstring>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "alloc_check.hpp"
#include "device_fixture.hpp"
#include "driver.hpp"
#include "models/qwen4/dense/gr.hpp"
#include "models/qwen4/dense/program.hpp"
#include "models/qwen4/dense/testing.hpp"

namespace {

namespace q = ttiom::models::qwen4;
namespace t = ttiom::test::qwen4;
using ttiom::test::dense::device;
using ttiom::test::dense::expect_no_allocation;

const std::vector<std::string> kGrPoints = {
    "attn.x",
    "attn.post",
    "mid",
    "ffn.x",
    "ffn.post",
    "out",
    "attn.gr.norm",
    "attn.gr.down",
    "attn.gr.up",
    "attn.gr.inject",
    "ffn.gr.norm",
    "ffn.gr.down",
    "ffn.gr.up",
    "ffn.gr.inject"};

t::Fixture& fast() { return t::Fixture::get({.layers = {0, 1, 2, 3, 39}, .precision = std::nullopt, .top = false}); }

const t::Run& fast_run(const std::string& set) {
    for (const t::Run& r : t::qwen4_fast().runs) {
        if (r.set == set) {
            return r;
        }
    }
    throw std::logic_error("qwen4-fast has no run of " + set);
}

// The four GR stages one after the other, each on golden inputs: the attention read from `in` (+ `engram.out` at the
// Engram layer), the attention write from `in`, `attn.y`, `attn.post`, the FFN read from `mid`, the FFN write from
// `mid`, `ffn.y`, `ffn.post`.
void gr_stages(t::StepContext& c) {
    q::Buffers& b = c.program.buffers();
    q::Slots& s = c.program.slots();
    const int L = c.layer;
    t::HostTensor<float> in = c.golden_padded("in");
    if (L == t::kEngramLayer) {
        const t::HostTensor<float> engram = c.golden_padded("engram.out");
        for (std::size_t i = 0; i < in.data.size(); ++i) {
            in.data[i] += engram.data[i];
        }
    }
    c.write(b.streams, in);
    s.gr_read_attn->run(L);
    c.write(b.attn_y, "attn.y");
    c.write(b.attn_post, "attn.post", t::post_map());
    s.gr_write_attn->run(L);
    c.point("mid", b.mid);
    c.write(b.mid, "mid");
    s.gr_read_ffn->run(L);
    c.write(b.ffn_y, "ffn.y");
    c.write(b.ffn_post, "ffn.post", t::post_map());
    s.gr_write_ffn->run(L);
    c.point("out", b.streams);
}

void gr_case(t::Fixture& f, const std::string& set, int layer) {
    t::Driver d(f, set, layer);
    for (const t::Schedule& s : fast_run(set).schedules) {
        d.run(s, kGrPoints, gr_stages);
    }
}

bool bitwise_equal(std::span<const float> a, std::span<const float> b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

}  // namespace

TEST_CASE("driver: golden stand-ins round-trip through writes, pitch maps, probes and buckets") {
    t::Driver d(fast(), "s1", 0);
    const t::Schedule& schedule = fast_run("s1").schedules.at(1);  // Rows32, Score16, Decode at R 32
    q::Buffers& b = d.program(t::kDecodeR).buffers();
    auto post = t::golden_stage(d, "attn.post", b.attn_post, t::post_map());
    auto in = t::golden_stage(d, "in", b.streams);
    const auto got = d.run(
        schedule,
        {"attn.post"},
        [&](t::StepContext& c) {
            post->run(0);
            c.point("attn.post", b.attn_post, t::post_map());
            in->run(0);
            c.point("in", b.streams);
        },
        {"in"});
    for (const std::string point : {"attn.post", "in"}) {
        CAPTURE(point);
        const t::Captured& c = got.at(point);
        const std::int64_t first = c.positions.front();
        const auto n = static_cast<std::int64_t>(c.positions.size());
        const t::HostTensor<float> g = d.golden().rows(0, point, first, n);
        CHECK(c.positions.back() == first + n - 1);
        CHECK(bitwise_equal(c.values, g.data));
    }
}

TEST_CASE("driver: a value 10 % off golden in one bucket misses its bound there only (host)") {
    const t::CeilingReport report = t::CeilingReport::open("s1");
    const t::Schedule& schedule = fast_run("s1").schedules.at(1);
    t::Captured golden{.positions = {}, .values = {}, .width = 8};
    for (std::int64_t p = 0; p < 104; ++p) {
        golden.positions.push_back(p);
        for (int i = 0; i < 8; ++i) {
            golden.values.push_back(static_cast<float>(((p * 8 + i) % 13) - 6) + 0.5f);
        }
    }
    t::Captured device = golden;
    for (std::size_t i = 0; i < device.positions.size(); ++i) {
        if (schedule.shape_at(device.positions[i]) == t::Shape::Decode) {
            for (int k = 0; k < 8; ++k) {
                device.values[(i * 8) + k] *= 1.1f;
            }
        }
    }
    const std::vector<t::BucketResult> r = t::compare_buckets(report, schedule, 0, "attn.x", device, golden);
    REQUIRE(r.size() == 3);
    for (const t::BucketResult& b : r) {
        CAPTURE(b.line);
        REQUIRE(b.bound.has_value());
        CHECK(b.miss == (b.shape == t::Shape::Decode));
        CHECK(b.line.find("ceiling rel_l2") != std::string::npos);
    }
    // A reported-only point is printed, never a miss.
    const auto routed = t::compare_buckets(report, schedule, 0, "routed.out", device, golden);
    CHECK_FALSE(routed.back().bound.has_value());
    CHECK_FALSE(routed.back().miss);
    CHECK(t::ceiling_precision("bf16") == q::Precision{});
    CHECK(t::ceiling_precision("bf16+fp32:hc,router") == q::Precision::parse("hc,router"));
    CHECK_THROWS_AS(t::ceiling_precision("fp32"), std::invalid_argument);
}

TEST_CASE("GR read and write: s1 layer 0") { gr_case(fast(), "s1", 0); }
TEST_CASE("GR read and write: s1 layer 1 (the read on in + engram.out)") { gr_case(fast(), "s1", 1); }
TEST_CASE("GR read and write: s1 layer 2") { gr_case(fast(), "s1", 2); }
TEST_CASE("GR read and write: s1 layer 3") { gr_case(fast(), "s1", 3); }
TEST_CASE("GR read and write: s1 layer 39") { gr_case(fast(), "s1", 39); }
TEST_CASE("GR read and write: l1 layer 3") { gr_case(fast(), "l1", 3); }
TEST_CASE("GR read and write: l1 layer 39") { gr_case(fast(), "l1", 39); }

TEST_CASE("GR read and write at Precision{} (hc off): s1 layer 0") {
    t::Fixture& f = t::Fixture::get({.layers = {0}, .precision = q::Precision{}, .top = false});
    t::Driver d(f, "s1", 0);
    d.run(fast_run("s1").schedules.at(0), kGrPoints, gr_stages);
}

TEST_CASE("GR: a valid row's points do not depend on the padded rows") {
    for (const int layer : {0, 39}) {
        CAPTURE(layer);
        t::Driver d(fast(), "s1", layer);
        const std::span<const std::int32_t> ids(d.golden().tokens());
        const ttiom::dense::Step step{
            .mode = ttiom::dense::Mode::Prefill,
            .tokens = ids.subspan(40, 5),
            .start_pos = 40,
            .logits = ttiom::dense::Logits::Last};
        const auto zeros = d.run_step(step, t::kDecodeR, kGrPoints, gr_stages, t::Padding::zeros);
        const auto others = d.run_step(step, t::kDecodeR, kGrPoints, gr_stages, t::Padding::golden_rows);
        for (const std::string& p : kGrPoints) {
            CAPTURE(p);
            CHECK(zeros.at(p).positions == others.at(p).positions);
            CHECK(bitwise_equal(zeros.at(p).values, others.at(p).values));
        }
    }
}

TEST_CASE("GR: a second run of each stage allocates nothing (R 32 and 512)") {
    t::Driver d(fast(), "s1", 0);
    for (const int R : {t::kDecodeR, t::kChunkR}) {
        CAPTURE(R);
        q::Slots& s = d.program(R).slots();
        d.env(R).points = nullptr;
        for (q::Stage* stage :
             {s.gr_read_attn.get(), s.gr_write_attn.get(), s.gr_read_ffn.get(), s.gr_write_ffn.get()}) {
            stage->run(0);
            expect_no_allocation(device(), [&] { stage->run(0); });
        }
    }
}

TEST_CASE("GR: with chunk set 1 bound, the stages write set 1's mid, ffn_x, ffn_x32, ffn_post; set 0 keeps its own") {
    t::Driver d(fast(), "s1", 0);
    q::Program& program = d.program(t::kChunkR);
    q::Buffers& b = program.buffers();
    const std::span<const std::int32_t> ids(d.golden().tokens());
    const auto step_at = [&](std::int64_t first) {
        return ttiom::dense::Step{
            .mode = ttiom::dense::Mode::Prefill,
            .tokens = ids.subspan(static_cast<std::size_t>(first), 32),
            .start_pos = first,
            .logits = ttiom::dense::Logits::Last};
    };
    const auto run = [&](std::int64_t first) {
        const ttiom::dense::Step step = step_at(first);
        d.run_step(step, t::kChunkR, {}, [](t::StepContext& c) {
            q::Buffers& bb = c.program.buffers();
            q::Slots& s = c.program.slots();
            c.write(bb.streams, "in");
            c.write(bb.attn_y, "attn.y");
            c.write(bb.attn_post, "attn.post", t::post_map());
            s.gr_write_attn->run(c.layer);
            s.gr_read_ffn->run(c.layer);
        });
        return std::vector<std::vector<float>>{
            t::read_floats(b.mid), t::read_floats(b.ffn_x), t::read_floats(b.ffn_x32), t::read_floats(b.ffn_post)};
    };
    const auto sb = run(0);
    const auto sa = run(32);
    REQUIRE(sa != sb);
    program.add_chunk_sets(1);
    program.bind_chunk(1);
    CHECK(run(0) == sb);
    program.bind_chunk(0);
    const std::vector<std::vector<float>> set0{
        t::read_floats(b.mid), t::read_floats(b.ffn_x), t::read_floats(b.ffn_x32), t::read_floats(b.ffn_post)};
    CHECK(set0 == sa);
}

TEST_CASE("A_0, B_0 and A_1's FFN tail with stand-ins: E0 into in bitwise, layer 0's GR points within bounds") {
    t::Driver d(fast(), "s1", 0);
    t::stand_ins(d, t::kDecodeR);
    t::stand_ins(d, t::kChunkR);
    const auto segments = [](t::StepContext& c) {
        ttiom::dense::SegmentHooks& hooks = c.driver.hooks(c.program.env().R);
        c.write_e0();
        c.program.segment_a(0, hooks);
        c.program.segment_b(0, hooks);
        c.program.segment_a(1, hooks);  // layer 0's FFN tail: routed.out and ffn.y golden, gr_write_ffn
    };
    for (const t::Schedule& s : fast_run("s1").schedules) {
        const auto got = d.run(s, {"attn.x", "attn.post", "mid", "ffn.x", "ffn.post", "out"}, segments, {"in"});
        const t::Captured& in = got.at("in");
        const auto n = static_cast<std::int64_t>(in.positions.size());
        const t::HostTensor<float> embed = d.golden().rows(t::kTop, "embed", in.positions.front(), n);
        std::vector<float> want;
        for (std::int64_t r = 0; r < n; ++r) {
            for (int s4 = 0; s4 < t::kHc; ++s4) {
                const auto row = embed.row(r);
                want.insert(want.end(), row.begin(), row.end());
            }
        }
        CHECK(bitwise_equal(in.values, want));
    }
}
