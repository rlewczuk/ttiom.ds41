// SPDX-License-Identifier: Apache-2.0

// Qwen's stage interfaces and what a stage sees (docs/MODELS.md § 6.3; GR's spec § How a sibling adds its stage). A
// stage is made from StageEnv& by its owner's factory, allocates its own scratch, and fills one slot of Program
// (program.cpp's constructor). Below, the helpers the stages share.

#pragma once

#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "dense/dram_sharded.hpp"
#include "dense/points.hpp"
#include "dense/weights.hpp"
#include "models/qwen4/dense/args.hpp"
#include "models/qwen4/dense/buffers.hpp"
#include "models/qwen4/dense/precision.hpp"
#include "models/qwen4/dense/session_state.hpp"
#include "models/qwen4/dense/step_tables.hpp"
#include "ttiom/dense/layer_recipe.hpp"

namespace ttiom::models::qwen4 {

// The layer of the top weights' and points (final.x, logits, argmax).
inline constexpr int kTopLayer = -1;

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
    // `name` of the first of `layers` RecipeOptions loaded (default: every layer); null when it loaded none.
    const ttnn::Tensor* first_loaded(std::string_view name, std::span<const int> layers = {}) const;

    void point(std::string_view name, int layer, ttnn::Tensor& t, const dense::PointMap* map = nullptr) const {
        shape.point(name, layer, t, map);
    }
};

// A dense weight matmul with fp32 accumulation at `fidelity` into a preallocated `out`-dtype output: ds::Linear where
// Weights loaded the weight DRAM-sharded (a dram_sharded_table entry: the output is the plan's padded width), else
// ttnn::matmul on the interleaved weight. Made from one loaded weight of the name (every layer's has its shape and
// dtype); none (no layer of the stage loaded): interleaved, and the stage's weight lookup names the layer.
class WeightMatmul {
public:
    WeightMatmul(
        StageEnv&,
        std::string_view name,
        const ttnn::Tensor* weight,
        tt::tt_metal::MathFidelity,
        ttnn::DataType out,
        ttnn::DataType in0);

    // The output's width for a weight of N columns: N, or the DRAM-sharded plan's padded N.
    std::uint32_t width(std::uint32_t n) const;
    void run(const ttnn::Tensor& x, const ttnn::Tensor& w, const ttnn::Tensor& out) const;
    // Weights of one shape, dtype and memory (x resharded once when DRAM-sharded) into outs[i].
    void run(const ttnn::Tensor& x, std::span<const ttnn::Tensor> ws, std::span<const ttnn::Tensor> outs) const;

private:
    std::optional<dense::ds::Linear> linear_;
    ttnn::ComputeKernelConfig compute_;
    ttnn::DataType out_;
};

// A stage's scratch: a zero-filled [1,1,R,width] TILE tensor of dtype on env's device (DRAM interleaved).
ttnn::Tensor scratch(StageEnv& env, int width, ttnn::DataType dtype);

// A tensor spec of shape, dtype and layout in DRAM interleaved.
tt::tt_metal::TensorSpec spec(ttnn::Shape shape, ttnn::DataType dtype, ttnn::Layout layout = ttnn::Layout::TILE);

// Elementwise into out. fp32 operands take binary_ng's SFPU kernels, every operand unpacked to fp32 (the FPU kernel
// reads an fp32 operand at TF32): mul passes fast_and_approximate_mode = false; add takes the SFPU for two fp32
// operands by default (and refuses the flag for an fp32 output).
void mul(const ttnn::Tensor& a, const ttnn::Tensor& b, const ttnn::Tensor& out);
void add(const ttnn::Tensor& a, const ttnn::Tensor& b, const ttnn::Tensor& out);

// The values of a layer's bf16 Pack weight `name` (without "layers.L."), read to the host; std::invalid_argument
// "qwen4 <stage>: layers.L.<name> is not bf16" or "… has <k> values, not <n>". Load time only.
std::vector<bfloat16> bf16_values(
    const StageEnv& env, int layer, const std::string& name, std::size_t n, std::string_view stage);

}  // namespace ttiom::models::qwen4
