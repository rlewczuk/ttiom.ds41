// SPDX-License-Identifier: Apache-2.0

// The LayerStack Runtime's seam for a Model's recipe files and test plumbing (src/models/<model>/dense/), defined in
// layer_stack.cpp.

#pragma once

#include <cstddef>
#include <memory>

#include <ttnn/device.hpp>

#include "dense/embedding.hpp"
#include "dense/memory_report.hpp"
#include "models/deepseek/dense/program.hpp"
#include "models/deepseek/dense/recipe.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/dense/stage.hpp"

namespace ttiom::dense::detail {

// LayerStack::open over `recipe`, with an embedding table already read (null: open reads embed.weight itself).
std::unique_ptr<LayerStack> open(
    ttnn::MeshDevice&,
    const ModelDir&,
    const Config&,
    std::unique_ptr<models::deepseek::Recipe> recipe,
    MoeHook&,
    EngramHook*,
    std::shared_ptr<const EmbeddingTable> embedding);

std::unique_ptr<LayerStack> open(
    ttnn::MeshDevice&,
    const GgufSet&,
    const Config&,
    std::unique_ptr<models::deepseek::Recipe> recipe,
    MoeHook&,
    EngramHook*,
    std::shared_ptr<const EmbeddingTable> embedding);

models::deepseek::Recipe& recipe(LayerStack&);
const models::deepseek::Recipe& recipe(const LayerStack&);
models::deepseek::Program& program(LayerStack&, int R);  // std::out_of_range for a shape the stack lacks

// The Runtime's checks of a Config: std::invalid_argument for one the Runtime does not run (chunk_tokens a multiple
// of 32 of at least 32, context_length >= 1, sessions in [1, kMaxSessions], the sweep rules, alternates in
// [0, experts − k]).
void check_config(const Config&, int experts, int k);

// The allocator bytes `f` adds.
template <typename F>
std::size_t measure(ttnn::MeshDevice& device, F&& f) {
    const std::size_t before = allocated_bytes(device);
    f();
    return allocated_bytes(device) - before;
}

}  // namespace ttiom::dense::detail
