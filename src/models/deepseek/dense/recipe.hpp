// SPDX-License-Identifier: Apache-2.0

// DeepSeek's layer recipe (docs/MODELS.md § 6.3): its hyperparameters, layer table, weights, stage choice and KV
// state, under the shared LayerStack Runtime.

#pragma once

#include <functional>
#include <map>
#include <optional>
#include <memory>
#include <string>
#include <vector>

#include <ttnn/tensor/tensor.hpp>

#include "dense/kv_state.hpp"
#include "dense/layer_table.hpp"
#include "dense/model_args.hpp"
#include "dense/stages/stage.hpp"
#include "dense/testing.hpp"
#include "dense/weights.hpp"
#include "models/deepseek/dense/engram_add.hpp"
#include "ttiom/dense/layer_recipe.hpp"

namespace ttiom::models::deepseek {

class Model;

// The recipe's checks at open, before any device work: std::invalid_argument for a Device Pack whose layers, routed
// experts, k or KV sources differ from the Model's description (naming the value and both numbers), a dim other
// than its stages' 5,120, chunk_tokens over 256 and not a multiple of 256 (the indexer's score blocks),
// context_length over the Model's max_context, and under Config::layer_skip a layout skip_layout refuses.
void check_recipe(const dense::Config&, const dense::ModelArgs&, const Model&);

class Recipe final : public dense::LayerRecipe {
public:
    // Runs check_recipe and builds the layer table; host only. options as testing::open's (embedding unused).
    Recipe(dense::ModelArgs, const dense::Config&, const Model&, dense::testing::OpenOptions options);

    const dense::RecipeShape& shape() const override { return shape_; }
    std::vector<int> engram_layers() const override { return args_.engram_layer_ids; }
    void load(const dense::Context&, dense::MemoryReport&) override;
    std::unique_ptr<dense::LayerProgram> program(dense::ShapeEnv&) override;

    const dense::ModelArgs& args() const { return args_; }
    const dense::LayerTable& layers() const { return layers_; }
    dense::KvState& kv() { return kv_; }
    const dense::Weights& weights() const { return *weights_; }
    const dense::StageChoice& choice() const { return choice_; }
    dense::testing::EngramChoice engram_choice() const { return options_.engram; }
    // The Engram term under EngramChoice::wkv with an Engram hook (load's Context::engram_layers), else null.
    EngramAdd* engram() { return engram_ ? &*engram_ : nullptr; }
    std::map<std::string, ttnn::Tensor, std::less<>>& shared() { return shared_; }

private:
    dense::ModelArgs args_;
    dense::RecipeShape shape_;
    dense::testing::OpenOptions options_;
    dense::LayerTable layers_;
    std::shared_ptr<const dense::Weights> weights_;  // OpenOptions::weights, or this recipe's own
    dense::StageChoice choice_;                      // StageEnv::real of every shape
    std::optional<EngramAdd> engram_;
    dense::KvState kv_;  // every Session's
    // StageEnv::shared; the programs (the Runtime's shapes) go before the recipe, so it outlives them.
    std::map<std::string, ttnn::Tensor, std::less<>> shared_;
};

// Until SEAMS/SESSION-STATE: the Runtime's ring copies, KV I/O, reset and restore reach DeepSeek's layer table and
// KV state through this one bridge (a downcast of a DeepSeek recipe), taken once after load.
struct KvBridge {
    const dense::LayerTable& layers;
    dense::KvState& kv;
};
KvBridge kv_bridge(dense::LayerRecipe&);

}  // namespace ttiom::models::deepseek
