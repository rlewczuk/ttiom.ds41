// SPDX-License-Identifier: Apache-2.0

// The stage interfaces and per-shape environment shared between the LayerStack Runtime and DeepSeek's stages.

#pragma once

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/dense/layer_stack.hpp"

namespace ttiom::models::deepseek {
class Program;
}  // namespace ttiom::models::deepseek

namespace ttiom::dense {

class PointSink;
struct PointMap;
struct SampleReads;

// Device work on CQ0 only: no host read or write and no allocation. At R = 32, the same ops on the same buffers
// at every call. Each factory allocates the stage's own scratch.
class Stage {
public:
    virtual ~Stage() = default;
    virtual void run(int layer) = 0;
};

class RouterStage : public Stage {
public:
    // Host: from staging_rows (the readback: rows of fp32 whose last `experts` columns are the scores, the whole
    // staging rows or, at the chunk shape, the scores alone), picks and weights, rows × k each, and rows × A
    // alternates with their weights (route_rows; empty spans: none).
    virtual void pick(
        int layer,
        std::span<const float> staging_rows,
        int rows,
        std::span<std::int32_t> picks,
        std::span<float> weights,
        std::span<std::int32_t> alternates,
        std::span<float> alternate_weights) = 0;
};

class HeadStage : public Stage {
public:
    // Host, after segment H finished: rows × vocab for Logits::All, vocab for Last, none for None.
    virtual std::span<const float> logits(const Step&) = 0;
    // Host, after segment H finished: out[i] for entries[i] by `reads` (plan_sample_reads of the same entries), with
    // the rows argmax enqueued eagerly first when reads asks for it.
    virtual void sample(std::span<const RowSample> entries, const SampleReads& reads, std::span<std::int32_t> out) = 0;
    // Once at open, after the captures: compiles the eager ops sample may enqueue, so no step compiles one.
    virtual void warm() {}
};

// One per shape, the Runtime's. The program's stages read the per-step fields.
struct ShapeEnv {
    ttnn::MeshDevice& device;
    int R;
    const Config& config;
    int rows = 0;                          // the current step's (or sweep chunk's) valid rows
    std::uint64_t step = 0;                // the Runtime's count of this shape's steps; traced replays skip Stage::run
    PointSink* points = nullptr;           // null in normal runs
    perf::Breakdown* breakdown = nullptr;  // Config::breakdown
    int chunk = 0, chunks = 1;             // a Prefill Sweep's bound chunk of `chunks` (1 outside a sweep)
    int variant = 0;                       // the variant of the segment B_L being run or captured (SegmentId's)

    void point(std::string_view name, int layer, ttnn::Tensor& t, const PointMap* map = nullptr) const;
};

// The device phases a program calls inside its segments; the Runtime's, one per shape.
class SegmentHooks {
public:
    // engram_layers: the recipe's engram_layers(), outliving the hooks.
    SegmentHooks(
        MoeHook& moe,
        EngramHook* engram,
        const ShapeEnv& env,
        const models::deepseek::Program& program,
        const std::vector<int>& engram_layers) :
        moe_(moe), engram_(engram), env_(env), program_(program), engram_layers_(engram_layers) {}

    void moe_combine(int layer, ttnn::Tensor& out);  // MoeHook::combine of `layer` into out ([R, dim] fp32)
    void moe_hot(int layer);                         // MoeHook::hot of `layer` on the program's moe_x()
    // EngramHook::rows(layer, R) of the segment's shape; nullptr when the stack has no Engram hook (tests open
    // stacks without one). std::logic_error for a layer outside the recipe's engram_layers(), hook or not.
    const ttnn::Tensor* engram_rows(int layer);

private:
    MoeHook& moe_;
    EngramHook* engram_;
    const ShapeEnv& env_;
    const models::deepseek::Program& program_;
    const std::vector<int>& engram_layers_;
};

}  // namespace ttiom::dense
