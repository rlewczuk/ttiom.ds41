// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "dense/buffers.hpp"
#include "models/deepseek/dense/kv_write.hpp"
#include "models/deepseek/dense/layer_table.hpp"
#include "models/deepseek/dense/model_args.hpp"
#include "dense/points.hpp"
#include "dense/sampling.hpp"
#include "models/deepseek/dense/step_tables.hpp"
#include "dense/weights.hpp"
#include "ttiom/dense/layer_recipe.hpp"
#include "ttiom/dense/layer_stack.hpp"

namespace ttiom::models::deepseek {

// Which stages run real (BLOCKS-ENTRY spec § Identity fallback): a layer's eight stage calls where its weights were
// uploaded, the head where head.weight and norm.weight were; identity elsewhere, and everywhere under
// OpenOptions::identity_stages. Fixed at open.
struct StageChoice {
    std::vector<bool> layers;  // by layer
    bool head = false;

    bool layer(int L) const { return layers.at(static_cast<std::size_t>(L)); }
};

// What a shape's stages see: one per shape, living as long as the LayerStack.
struct StageEnv {
    ttnn::MeshDevice& device;
    const ModelArgs& args;
    const dense::Weights& weights;
    const LayerTable& layers;
    dense::Buffers& buffers;
    const StepTables& tables;  // this shape's
    KvWrite kv;                // the session's state through this shape's tables
    int R;
    const StageChoice& real;  // a real factory builds per-layer data for these layers only
    // Tensors both shapes' stages read (e.g. the RoPE tables), built by the first factory that needs them; owned
    // by the LayerStack, which outlives every stage.
    std::map<std::string, ttnn::Tensor, std::less<>>& shared;
    const dense::ShapeEnv& shape;  // the Runtime's per-step fields: rows, step, points, breakdown

    // The per-row op forms of several Sessions (docs/architecture.md § 8.2.3), fixed at open: the 32-row shape at
    // sessions > 1, where StepTables allocates the range tables. Every other call is v1's.
    bool per_row() const { return R == 32 && layers.sessions() > 1; }

    void point(std::string_view name, int layer, ttnn::Tensor& t, const dense::PointMap* map = nullptr) const {
        shape.point(name, layer, t, map);
    }
};

// In ARCH § 3.2's order; ffn_add and ffn_hc_post of layer L run in segment A_{L+1} (H for layer 39).
std::unique_ptr<dense::Stage> make_ffn_add(StageEnv&);
std::unique_ptr<dense::Stage> make_ffn_hc_post(StageEnv&);
std::unique_ptr<dense::Stage> make_hc_attn(StageEnv&);
std::unique_ptr<dense::Stage> make_attention(StageEnv&);
std::unique_ptr<dense::Stage> make_hc_ffn(StageEnv&);
std::unique_ptr<dense::RouterStage> make_router(StageEnv&);
std::unique_ptr<dense::Stage> make_shared_expert(StageEnv&);
std::unique_ptr<dense::HeadStage> make_head(StageEnv&);

}  // namespace ttiom::models::deepseek
