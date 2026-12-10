// SPDX-License-Identifier: Apache-2.0

// The stage-test driver's per-step calls of Qwen's Engram, GDN and QSA stages, shared by the stage tests
// (test_engram_device.cpp, test_gdn_stage.cpp, test_qsa_stage.cpp) and the KV I/O golden restore (test_kv_io.cpp):
// one copy of the Engram hook's staging, the golden inputs each stage is fed, and the GDN one-run-per-segment loop.

#pragma once

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <ttnn/tensor/tensor.hpp>

#include "driver.hpp"
#include "golden_engram_source.hpp"
#include "ttiom/engram/engram.hpp"

namespace ttiom::test::qwen4 {

// The shared Engram hook a case drives at kEngramLayer: prepare once, then per step begin, upload and rows. The hook
// stages a step of ≤ 32 rows at R 32 (dense::step_shape, as the Runtime runs it); the driver runs Chunk steps at
// `chunk_R`, so such a step's rows are copied into rows 0..31 of a zero [chunk_R, 2048] tensor made here.
class EngramHook {
public:
    EngramHook(Fixture&, std::unique_ptr<ttiom::engram::EngramStage>, int chunk_R = kChunkR);
    ttiom::engram::EngramStage& stage() { return *stage_; }
    const ttnn::Tensor& rows(const ttiom::dense::Step&, int R);

private:
    std::unique_ptr<ttiom::engram::EngramStage> stage_;
    int chunk_R_;
    ttnn::Tensor wide_, identity_;  // [chunk_R, 2048] bf16 ROW_MAJOR; [32] u32 0..31
};

// An engram::EngramStage over `source`, set to `golden`'s rows.
std::unique_ptr<ttiom::engram::EngramStage> golden_engram_stage(GoldenEngramSource& source, const Golden& golden);

// Golden `in` into the streams, the Engram stage at the step's layer on the hook's rows, and the streams after it as
// point attn.gr.in.
void engram_call(EngramHook&, StepContext&);

// Golden attn.x into the GDN stage's input (and attn_x32 when `x32`, variant B), `before_run` (when given), the stage
// at the step's layer, attn_y as point attn.y.
void gdn_call(StepContext&, bool x32 = false, const std::function<void()>& before_run = {});

// A schedule one run per segment, the state carried on (the driver needs every compared point emitted in every step,
// and a chunk call emits points the 32-row shape does not): `points`, plus `chunk_points` in Chunk segments, compared
// and expect_compared per segment. Returns every segment's captured rows, concatenated in schedule order.
std::map<std::string, Captured> run_segments(
    Driver&,
    const Schedule&,
    const std::vector<std::string>& points,
    const Driver::Call&,
    const std::vector<std::string>& chunk_points = {});

// The driver's QSA own picks overridden at `layer` by golden indexer.topk (golden_picks over the fixture's QsaState S).
void use_golden_picks(Driver&, int layer);

// Golden attn.x into attn_x and attn_x32, the own picks (and own scores when `probe_scores`) probed, the QSA stage at
// the step's layer, attn_y as point attn.y.
void qsa_call(Driver&, StepContext&, bool probe_scores = false);

}  // namespace ttiom::test::qwen4
