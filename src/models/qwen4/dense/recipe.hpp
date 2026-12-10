// SPDX-License-Identifier: Apache-2.0

// Qwen's layer recipe (docs/MODELS.md § 6.3): its hyperparameters, dense weights, precision and Session state under
// the shared LayerStack Runtime.

#pragma once

#include <memory>
#include <vector>

#include "dense/weights.hpp"
#include "models/qwen4/dense/args.hpp"
#include "models/qwen4/dense/precision.hpp"
#include "models/qwen4/dense/qsa_state.hpp"
#include "models/qwen4/dense/session_state.hpp"
#include "models/qwen4/dense/stage.hpp"
#include "ttiom/dense/layer_recipe.hpp"
#include "ttiom/loader/model_dir.hpp"

namespace ttiom::models::qwen4 {

class Recipe final : public dense::LayerRecipe {
public:
    // Qwen4Args::read of the Device Pack, then check_args against model(): std::invalid_argument before any device
    // work. Host only.
    Recipe(const ModelDir&, const dense::Config&, Precision, RecipeOptions = {});

    const dense::RecipeShape& shape() const override { return shape_; }
    std::vector<int> engram_layers() const override { return args_.engram_layers; }
    // The dense weights (upload_rule: the Engram projections only for a non-empty Context::engram_layers) into
    // MemoryReport::weights, then the Session state's parts into MemoryReport::kv.
    void load(const dense::Context&, dense::MemoryReport&) override;
    dense::SessionState& state() override { return session_state(); }
    std::unique_ptr<dense::LayerProgram> program(dense::ShapeEnv&) override;

    const Qwen4Args& args() const { return args_; }
    const Precision& precision() const { return precision_; }
    const RecipeOptions& options() const { return options_; }
    const dense::Weights& weights() const;  // std::logic_error before load
    SessionState& session_state();          // std::logic_error before load

private:
    Qwen4Args args_;
    // The Runtime's KV sets (dense::Config::sessions: the sessions plus the device Tier's): the Session state's.
    int sets_;
    QsaShape qsa_;  // the Config's C and kv_format, which size the QSA state (dense::Context carries neither)
    dense::RecipeShape shape_;
    Precision precision_;
    RecipeOptions options_;
    std::unique_ptr<const dense::Weights> weights_;
    std::unique_ptr<SessionState> state_;
};

}  // namespace ttiom::models::qwen4
