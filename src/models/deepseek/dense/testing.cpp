// SPDX-License-Identifier: Apache-2.0

// src/models/deepseek/dense/testing.hpp: open over DeepSeek's recipe with test options, and the accessors of
// its recipe's and programs' internals, and models::deepseek::testing::engram_add.

#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "dense/runtime.hpp"
#include "models/deepseek/dense/testing.hpp"
#include "models/deepseek/dense/engram_testing.hpp"
#include "models/deepseek/dense/program.hpp"
#include "models/deepseek/dense/recipe.hpp"
#include "models/deepseek/model.hpp"

namespace ttiom::models::deepseek::testing {

namespace {

template <typename R>
R& deepseek_recipe(auto& recipe) {
    auto* r = dynamic_cast<R*>(&recipe);
    if (r == nullptr) {
        throw std::logic_error("deepseek::testing: the stack's recipe is not DeepSeek's");
    }
    return *r;
}

models::deepseek::Recipe& deepseek(dense::LayerStack& stack) {
    return deepseek_recipe<models::deepseek::Recipe>(dense::detail::recipe(stack));
}

const models::deepseek::Recipe& deepseek(const dense::LayerStack& stack) {
    return deepseek_recipe<const models::deepseek::Recipe>(dense::detail::recipe(stack));
}

}  // namespace

void check_open(const dense::Config& config, const ModelArgs& args) {
    dense::detail::check_config(config, args.n_routed_experts, args.n_activated_experts);
    models::deepseek::check_recipe(config, args, models::deepseek::model());
}

std::unique_ptr<dense::LayerStack> open(
    ttnn::MeshDevice& device,
    const ModelDir& model_dir,
    const dense::Config& config,
    dense::MoeHook& moe,
    dense::EngramHook* engram,
    const OpenOptions& options) {
    const ModelArgs args =
        ModelArgs::parse(model_dir.device_pack().metadata().get<std::string>("ttiom-pack.config.inference"));
    check_open(config, args);
    auto recipe = std::make_unique<models::deepseek::Recipe>(args, config, models::deepseek::model(), options);
    return dense::detail::open(device, model_dir, config, std::move(recipe), moe, engram, options.embedding);
}

dense::Buffers& buffers(dense::LayerStack& stack, int R) {
    return dynamic_cast<models::deepseek::Program&>(dense::detail::program(stack, R)).buffers();
}

const LayerTable& layer_table(const dense::LayerStack& stack) { return deepseek(stack).layers(); }

KvState& kv_state(dense::LayerStack& stack) { return deepseek(stack).kv(); }

const std::map<std::string, ttnn::Tensor, std::less<>>& shared(dense::LayerStack& stack) {
    return deepseek(stack).shared();
}

const dense::Weights& weights(const dense::LayerStack& stack) { return deepseek(stack).weights(); }

EngramAdd& engram_add(dense::LayerStack& stack) {
    auto* r = dynamic_cast<Recipe*>(&dense::detail::recipe(stack));
    if (r == nullptr || r->engram() == nullptr) {
        throw std::logic_error("deepseek::testing::engram_add: the stack has no DeepSeek Engram add");
    }
    return *r->engram();
}

}  // namespace ttiom::models::deepseek::testing
