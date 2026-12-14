// SPDX-License-Identifier: Apache-2.0

// DeepSeek's layer recipe (docs/MODELS.md § 6.3): its hyperparameters, layer table, weights, stage choice and
// Session state, under the shared LayerStack Runtime.

#pragma once

#include <functional>
#include <map>
#include <optional>
#include <memory>
#include <string>
#include <vector>

#include <ttnn/tensor/tensor.hpp>

#include "models/deepseek/dense/kv_state.hpp"
#include "models/deepseek/dense/layer_table.hpp"
#include "models/deepseek/dense/model_args.hpp"
#include "models/deepseek/dense/stages/stage.hpp"
#include "models/deepseek/dense/testing.hpp"
#include "dense/weights.hpp"
#include "models/deepseek/dense/engram_add.hpp"
#include "models/deepseek/dense/session_state.hpp"
#include "ttiom/dense/stage.hpp"
#include "ttiom/moe/moe_shape.hpp"

namespace ttiom::models::deepseek {

class Program;

// The recipe's checks at open, before any device work: std::invalid_argument for a Device Pack whose layers, routed
// experts, k or KV sources differ from DeepSeek's constants (naming the value and both numbers), a dim other
// than its stages' 5,120, chunk_tokens over 256 and not a multiple of 256 (the indexer's score blocks),
// context_length over kMaxContext, and under Config::layer_skip a layout skip_layout refuses.
void check_recipe(const dense::Config&, const ModelArgs&);

class Recipe {
public:
    // Runs check_recipe and builds the layer table; host only. options as testing::open's (embedding unused).
    Recipe(ModelArgs, const dense::Config&, testing::OpenOptions options);

    const moe::MoeShape& moe_shape() const { return moe_shape_; }
    int logits_width() const { return args_.vocab_size; }
    std::int64_t layer_skip_tail() const { return skip_tail_; }
    int skip_source() const { return skip_source_; }
    std::vector<int> engram_layers() const { return args_.engram_layer_ids; }
    void load(const dense::Context&, dense::MemoryReport&);
    std::unique_ptr<Program> program(dense::ShapeEnv&);
    SessionState& state() { return session_state(); }  // std::logic_error before load

    const ModelArgs& args() const { return args_; }
    const LayerTable& layers() const { return layers_; }
    KvState& kv() { return session_state().kv(); }  // the Session state's, after load
    const dense::Weights& weights() const { return *weights_; }
    const StageChoice& choice() const { return choice_; }
    testing::EngramChoice engram_choice() const { return options_.engram; }
    // The Engram term under EngramChoice::wkv with an Engram hook (load's Context::engram_layers), else null.
    EngramAdd* engram() { return engram_ ? &*engram_ : nullptr; }
    std::map<std::string, ttnn::Tensor, std::less<>>& shared() { return shared_; }

private:
    SessionState& session_state();

    ModelArgs args_;
    moe::MoeShape moe_shape_{};
    std::int64_t skip_tail_ = 0;
    int skip_source_ = -1;
    testing::OpenOptions options_;
    LayerTable layers_;
    std::shared_ptr<const dense::Weights> weights_;  // OpenOptions::weights, or this recipe's own
    StageChoice choice_;                             // StageEnv::real of every shape
    std::optional<EngramAdd> engram_;
    std::unique_ptr<SessionState> state_;  // every Session's KV state, made by load
    // StageEnv::shared; the programs (the Runtime's shapes) go before the recipe, so it outlives them.
    std::map<std::string, ttnn::Tensor, std::less<>> shared_;
};

}  // namespace ttiom::models::deepseek
