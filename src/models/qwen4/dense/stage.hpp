// SPDX-License-Identifier: Apache-2.0

// Qwen's stage interfaces and what a stage sees (docs/MODELS.md § 6.3; GR's spec § How a sibling adds its stage). A
// stage is made from StageEnv& by its owner's factory, allocates its own scratch, and fills one slot of Program
// (program.cpp's constructor); until then the slot holds missing_stage's placeholder.

#pragma once

#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "dense/points.hpp"
#include "dense/weights.hpp"
#include "models/qwen4/dense/args.hpp"
#include "models/qwen4/dense/buffers.hpp"
#include "models/qwen4/dense/precision.hpp"
#include "models/qwen4/dense/session_state.hpp"
#include "models/qwen4/dense/step_tables.hpp"
#include "ttiom/dense/layer_recipe.hpp"

namespace ttiom::models::qwen4 {

// Which dense weights a Recipe loads (tests load fewer).
struct RecipeOptions {
    std::optional<std::vector<int>> layers;  // only these layers' weights; default all
    bool top = true;                         // hyper_connection_mixer.* and lm_head.weight
};

// run only enqueues (no host I/O, no allocation); tables, in the host phase, fills the stage's own step tables for
// chunk `chunk` of a step (StepTables::host), added at construction.
class Stage : public dense::Stage {
public:
    virtual void tables(const dense::Step&, int /*chunk*/, StepTables&) {}
};

// The Engram term at an Engram layer, on the rows EngramHook::rows staged.
class EngramStage {
public:
    virtual ~EngramStage() = default;
    virtual void run(int layer, const ttnn::Tensor& rows) = 0;
    virtual void tables(const dense::Step&, int /*chunk*/, StepTables&) {}
};

// What a shape's stages see: one per shape, living as long as its program.
struct StageEnv {
    ttnn::MeshDevice& device;
    const Qwen4Args& args;
    const dense::Weights& weights;  // read through weight, top and top_chunks
    const RecipeOptions& options;
    Buffers& buffers;
    StepTables& tables;
    int R;
    const Precision& precision;
    const dense::ShapeEnv& shape;  // the Runtime's per-step fields: rows, step, points, breakdown, chunk
    SessionState& state;

    // A layer's weight by its name without "layers.L."; std::logic_error naming the layer when RecipeOptions left it
    // out, std::out_of_range when it is not in the Pack.
    const ttnn::Tensor& weight(int layer, std::string_view name) const;
    // A top weight, whole or in chunks; std::logic_error naming "top" when RecipeOptions left the top out.
    const ttnn::Tensor& top(std::string_view name) const;
    std::span<const ttnn::Tensor> top_chunks(std::string_view name) const;

    void point(std::string_view name, int layer, ttnn::Tensor& t, const dense::PointMap* map = nullptr) const {
        shape.point(name, layer, t, map);
    }
};

// A stage's scratch: a zero-filled [1,1,R,width] TILE tensor of dtype on env's device (DRAM interleaved).
ttnn::Tensor scratch(StageEnv& env, int width, ttnn::DataType dtype);

// A slot's placeholder until its owner's stage merges: run (the router's pick; the head's logits, sample, warm)
// throws std::logic_error("qwen4: <name> is not built yet (007-QWEN4-35B/QWEN-STACK/<id>)"); tables does nothing.
// Converts to the unique_ptr of each slot's interface.
struct MissingStage {
    std::string name, id;

    operator std::unique_ptr<Stage>() const;               // NOLINT(google-explicit-constructor)
    operator std::unique_ptr<EngramStage>() const;         // NOLINT(google-explicit-constructor)
    operator std::unique_ptr<dense::RouterStage>() const;  // NOLINT(google-explicit-constructor)
    operator std::unique_ptr<dense::HeadStage>() const;    // NOLINT(google-explicit-constructor)
};
// id: the owner's Issue ID after 007-QWEN4-35B/QWEN-STACK/, e.g. "GR/STAGES".
MissingStage missing_stage(std::string_view name, std::string_view id);

}  // namespace ttiom::models::qwen4
