// SPDX-License-Identifier: Apache-2.0

// The layer recipe (docs/MODELS.md § 6.3): what a Model gives the shared LayerStack Runtime. The Runtime keeps the
// run and sweep loops, the traces, the readbacks and the hook phases; a Model's recipe and its per-shape program
// say what each segment enqueues.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/dense/session_state.hpp"
#include "ttiom/moe/moe_shape.hpp"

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

struct RecipeShape {             // what the shared Runtime and DeviceBackend size by, parsed once from the Device Pack
    moe::MoeShape moe;           // layers, experts (the staging's router columns), k, dim (the MoE x width), inter
    int vocab = 0;               // logits' columns
    std::int64_t skip_tail = 0;  // ModelInfo::layer_skip_tail under Config::layer_skip; 0: no layer skip
    int skip_source = -1;        // the layer after whose segment A a skipping chunk stops; −1: none
};

// One per shape, the Runtime's; no Model field. The program's stages read the per-step fields.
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

class LayerProgram;

// The device phases a program calls inside its segments; the Runtime's, one per shape.
class SegmentHooks {
public:
    // engram_layers: the recipe's engram_layers(), outliving the hooks.
    SegmentHooks(
        MoeHook& moe,
        EngramHook* engram,
        const ShapeEnv& env,
        const LayerProgram& program,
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
    const LayerProgram& program_;
    const std::vector<int>& engram_layers_;
};

// One shape's stages and buffers. Segments only enqueue device work (no host I/O, no allocation).
class LayerProgram {
public:
    virtual ~LayerProgram() = default;
    // Host phase P: the tables of 1 chunk step, of a sweep's chunk steps, or of 1 step of 0 rows (capture); kept for
    // their non-blocking writes until the next call.
    virtual void tables(std::span<const Step> chunks) = 0;
    virtual std::size_t write_tables(int chunk) = 0;       // chunk c's changed tables; the number of writes
    virtual int head_row() const = 0;                      // the last chunk's head row (R if none)
    virtual void segment_a(int layer, SegmentHooks&) = 0;  // layer − 1's FFN tail, Engram term, layer to staging
    virtual void segment_b(int layer, SegmentHooks&) = 0;  // Shared Expert, then hooks.moe_hot(layer)
    virtual void segment_h(SegmentHooks&) = 0;             // the last layer's FFN tail and the head
    virtual RouterStage& router(int layer) = 0;            // host pick from the staging readback
    virtual HeadStage& head() = 0;
    virtual const ttnn::Tensor& moe_x() const = 0;  // the MoE input [1,1,R,dim] bf16 TILE (MoeDeviceInput::x)
    virtual ttnn::Tensor& e0() = 0;                 // [1,1,R,dim] bf16 ROW_MAJOR: the embedding rows
    virtual ttnn::Tensor& staging() = 0;            // [1,1,R,dim/2 + experts] fp32 ROW_MAJOR: x ‖ router scores
    // A Prefill Sweep's tensor sets (docs/architecture.md § 4.4): `extra` more, once, after the program is made.
    virtual void add_chunk_sets(int extra) = 0;
    virtual int chunk_sets() const = 0;
    virtual void bind_chunk(int c) = 0;
};

// One per LayerStack: a Model's layers.
class LayerRecipe {
public:
    virtual ~LayerRecipe() = default;
    virtual const RecipeShape& shape() const = 0;
    virtual std::vector<int> engram_layers() const = 0;  // ascending: EngramHook::upload before their segment A
    // Once: the dense weights, then the Model's SessionState; the MemoryReport entries it allocates (weights, kv,
    // kv_tile; the Runtime sets kv_session and kv_shared from state()). A recipe with an Engram term loads it only
    // for a non-empty Context::engram_layers.
    virtual void load(const Context&, MemoryReport&) = 0;
    virtual SessionState& state() = 0;                             // after load
    virtual std::unique_ptr<LayerProgram> program(ShapeEnv&) = 0;  // per shape, after load; env outlives it
};

}  // namespace ttiom::dense
