// SPDX-License-Identifier: Apache-2.0

#include "stage_calls.hpp"

#include <cstdint>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <utility>

#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/step_checks.hpp"
#include "device_fixture.hpp"
#include "models/qwen4/dense/program.hpp"
#include "models/qwen4/dense/qsa.hpp"
#include "models/qwen4/dense/qsa_state.hpp"
#include "qsa_picks.hpp"
#include "ttiom/ops/row_write.hpp"

namespace ttiom::test::qwen4 {

using ttiom::test::dense::device;

EngramHook::EngramHook(Fixture& f, std::unique_ptr<ttiom::engram::EngramStage> stage, int chunk_R) :
    stage_(std::move(stage)), chunk_R_(chunk_R) {
    stage_->prepare(ttiom::dense::Context{
        .device = device(),
        .model_dir = f.dir(),
        .decode_rows = kDecodeR,
        .chunk_tokens = chunk_R,
        .upload = {},
        .upload_sharded = {},
        .engram_layers = {kEngramLayer}});
    wide_ = ttnn::zeros(
        ttnn::Shape({1, 1, static_cast<std::uint32_t>(chunk_R), static_cast<std::uint32_t>(kDim)}),
        ttnn::DataType::BFLOAT16,
        ttnn::Layout::ROW_MAJOR,
        std::ref(device()),
        tt::tt_metal::MemoryConfig{});
    std::vector<std::uint32_t> ids(kDecodeR);
    std::iota(ids.begin(), ids.end(), 0U);
    identity_ = ttnn::Tensor::from_vector(
        ids,
        tt::tt_metal::TensorSpec(
            ttnn::Shape({static_cast<std::uint32_t>(kDecodeR)}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::UINT32,
                tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                tt::tt_metal::MemoryConfig{})),
        &device());
}

const ttnn::Tensor& EngramHook::rows(const ttiom::dense::Step& step, int R) {
    stage_->begin(step);
    stage_->upload(step, kEngramLayer);
    const int staged = ttiom::dense::step_shape(static_cast<int>(step.tokens.size()), chunk_R_);
    if (staged == R) {
        return stage_->rows(kEngramLayer, R);
    }
    if (R != chunk_R_) {
        throw std::logic_error(
            "EngramHook: a step staged at R " + std::to_string(staged) + " run at R " + std::to_string(R) +
            ", not the chunk R " + std::to_string(chunk_R_));
    }
    ttiom::ops::write_rows(stage_->rows(kEngramLayer, staged), identity_, wide_, 0);
    return wide_;
}

std::unique_ptr<ttiom::engram::EngramStage> golden_engram_stage(GoldenEngramSource& source, const Golden& golden) {
    source.use(golden);
    return std::make_unique<ttiom::engram::EngramStage>(source, kDim);
}

void engram_call(EngramHook& hook, StepContext& c) {
    q::Buffers& b = c.program.buffers();
    const ttnn::Tensor& rows = hook.rows(c.step, b.R());
    c.write(b.streams, "in");
    c.program.slots().engram->run(c.layer, rows);
    c.point("attn.gr.in", b.streams);
}

void gdn_call(StepContext& c, bool x32, const std::function<void()>& before_run) {
    q::Buffers& b = c.program.buffers();
    c.write(b.attn_x, "attn.x");
    if (x32) {
        c.write(b.attn_x32, "attn.x");
    }
    if (before_run) {
        before_run();
    }
    c.program.slots().gdn->run(c.layer);
    c.point("attn.y", b.attn_y);
}

std::map<std::string, Captured> run_segments(
    Driver& d,
    const Schedule& s,
    const std::vector<std::string>& points,
    const Driver::Call& call,
    const std::vector<std::string>& chunk_points) {
    std::map<std::string, Captured> all;
    for (const Segment& seg : s.segments) {
        const Schedule one{.from_state = seg.begin, .segments = {seg}};
        std::vector<std::string> compare = points;
        if (seg.shape == Shape::Chunk) {
            compare.insert(compare.end(), chunk_points.begin(), chunk_points.end());
        }
        const auto got = d.run(one, compare, call);
        expect_compared(d, got, one, compare);
        for (const auto& [name, c] : got) {
            Captured& into = all[name];
            into.width = c.width;
            into.positions.insert(into.positions.end(), c.positions.begin(), c.positions.end());
            into.values.insert(into.values.end(), c.values.begin(), c.values.end());
        }
    }
    return all;
}

void use_golden_picks(Driver& d, int layer) {
    auto* st = dynamic_cast<q::QsaState*>(d.fixture().recipe().session_state().qsa.get());
    if (st == nullptr) {
        throw std::logic_error("use_golden_picks: the fixture loaded no QSA layer");
    }
    const std::int64_t S = st->S();
    d.index_overrides.push_back(
        {.point = q::kQsaOwnPicks,
         .layer = layer,
         .rows = [&d, layer, S](const ttiom::dense::Step& step, std::span<const std::int64_t> positions) {
             const std::vector<int> sets(step.sessions.begin(), step.sessions.end());
             return golden_picks(d.golden(), layer, positions, sets, S);
         }});
}

void qsa_call(Driver& d, StepContext& c, bool probe_scores) {
    q::Buffers& b = c.program.buffers();
    c.write(b.attn_x, "attn.x");
    c.write(b.attn_x32, "attn.x");
    d.eager().probe(q::kQsaOwnPicks, c.layer);
    if (probe_scores) {
        d.eager().probe(q::kQsaOwnScores, c.layer);
    }
    c.program.slots().qsa->run(c.layer);
    c.point("attn.y", b.attn_y);
}

}  // namespace ttiom::test::qwen4
