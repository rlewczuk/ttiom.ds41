// SPDX-License-Identifier: Apache-2.0

// src/models/deepseek/dense/testing.hpp: open over DeepSeek's recipe with test options, and the accessors of
// its recipe's and programs' internals.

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

void check_open(const dense::Config& config, const ModelArgs& args) {
    dense::detail::check_config(config, args.n_routed_experts, args.n_activated_experts);
    check_recipe(config, args);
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
    auto recipe = std::make_unique<Recipe>(args, config, options);
    return dense::detail::open(device, model_dir, config, std::move(recipe), moe, engram, options.embedding);
}

std::unique_ptr<dense::LayerStack> open(
    ttnn::MeshDevice& device,
    const GgufSet& gguf,
    const dense::Config& config,
    dense::MoeHook& moe,
    dense::EngramHook* engram,
    const OpenOptions& options) {
    const ModelArgs args = ModelArgs::from_gguf(gguf.metadata());
    check_open(config, args);
    auto recipe = std::make_unique<Recipe>(args, config, options);
    return dense::detail::open(device, gguf, config, std::move(recipe), moe, engram, options.embedding);
}

dense::Buffers& buffers(dense::LayerStack& stack, int R) { return dense::detail::program(stack, R).buffers(); }

const LayerTable& layer_table(const dense::LayerStack& stack) { return dense::detail::recipe(stack).layers(); }

KvState& kv_state(dense::LayerStack& stack) { return dense::detail::recipe(stack).kv(); }

const std::map<std::string, ttnn::Tensor, std::less<>>& shared(dense::LayerStack& stack) {
    return dense::detail::recipe(stack).shared();
}

const dense::Weights& weights(const dense::LayerStack& stack) { return dense::detail::recipe(stack).weights(); }

EngramAdd& engram_add(dense::LayerStack& stack) {
    EngramAdd* add = dense::detail::recipe(stack).engram();
    if (add == nullptr) {
        throw std::logic_error("deepseek::testing::engram_add: the stack has no DeepSeek Engram add");
    }
    return *add;
}

}  // namespace ttiom::models::deepseek::testing
