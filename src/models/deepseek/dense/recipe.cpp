// SPDX-License-Identifier: Apache-2.0

#include "models/deepseek/dense/recipe.hpp"

#include <cstddef>
#include <format>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "dense/runtime.hpp"
#include "models/deepseek/dense/stages/attention/indexer.hpp"
#include "models/deepseek/dense/stages/layer_stages.hpp"
#include "models/deepseek/dense/program.hpp"
#include "models/deepseek/model.hpp"
#include "ttiom/loader/model_dir.hpp"
#include "models/deepseek/dense/dram_sharded_table.hpp"

namespace ttiom::models::deepseek {

namespace {

constexpr int kDim = 5120;  // its stages' width

}  // namespace

void check_recipe(const dense::Config& config, const dense::ModelArgs& args, const Model& model) {
    (void)moe_shape_of(args, model.constants());  // layers, routed experts and k
    const KvSources& kv = model.kv_sources();
    const auto refuse = [](const std::string& what) {
        return std::invalid_argument("deepseek: the Device Pack's " + what);
    };
    const auto& sources = args.kv_source_layers;
    if (sources.size() != kv.sources.size()) {
        throw refuse(std::format("KV sources are {}, the Model's {}", sources.size(), kv.sources.size()));
    }
    for (std::size_t i = 0; i < sources.size(); ++i) {
        const int layer = sources[i];
        const int ratio = layer >= 0 && static_cast<std::size_t>(layer) < args.compress_ratios.size()
                              ? args.compress_ratios[static_cast<std::size_t>(layer)]
                              : -1;
        const auto [model_layer, model_ratio] = kv.sources[i];
        if (layer != model_layer || ratio != model_ratio) {
            throw refuse(std::format(
                "KV source {} is (layer, ratio) ({}, {}), the Model's ({}, {})",
                i,
                layer,
                ratio,
                model_layer,
                model_ratio));
        }
    }
    if (args.window_size - 1 != kv.ring_positions) {
        throw refuse(
            std::format("window ring holds {} positions, the Model's {}", args.window_size - 1, kv.ring_positions));
    }
    if (args.dim != kDim) {
        throw std::invalid_argument(
            "LayerStack: the model has " + std::to_string(args.n_layers) + " layers of dim " +
            std::to_string(args.dim) + ", not 40 of 5120");
    }
    if (config.chunk_tokens > dense::attn::kScoreBlockRows && config.chunk_tokens % dense::attn::kScoreBlockRows != 0) {
        // The indexer scores a chunk in whole blocks of kScoreBlockRows rows.
        throw std::invalid_argument(
            "LayerStack: chunk_tokens " + std::to_string(config.chunk_tokens) + " over " +
            std::to_string(dense::attn::kScoreBlockRows) + " is not a multiple of " +
            std::to_string(dense::attn::kScoreBlockRows));
    }
    const std::int64_t max_context = model.limits().max_context;
    if (config.context_length > max_context) {
        throw std::invalid_argument(
            "LayerStack: context_length " + std::to_string(config.context_length) + " is outside [1, " +
            std::to_string(max_context) + "]");
    }
    if (config.layer_skip) {
        (void)dense::skip_layout(args);
    }
}

Recipe::Recipe(
    dense::ModelArgs args, const dense::Config& config, const Model& model, dense::testing::OpenOptions options) :
    args_(std::move(args)), options_(std::move(options)) {
    check_recipe(config, args_, model);
    shape_.moe = moe_shape_of(args_, model.constants());
    shape_.vocab = args_.vocab_size;
    if (config.layer_skip) {
        const dense::SkipLayout skip = dense::skip_layout(args_);  // the engine's T and the Runtime's S
        shape_.skip_tail = skip.tail;
        shape_.skip_source = skip.source;
    }
    layers_ = dense::LayerTable::build(args_, config.context_length, config.chunk_tokens, config.sessions);
}

void Recipe::load(const dense::Context& ctx, dense::MemoryReport& report) {
    ttnn::MeshDevice& device = ctx.device;
    report.weights = dense::detail::measure(device, [&] {
        weights_ = options_.weights ? options_.weights
                                    : std::make_shared<const dense::Weights>(
                                          device,
                                          ctx.model_dir.device_pack(),
                                          dense::kDramShardedTable,
                                          options_.weight_layers,
                                          options_.top_weights);
        if (!ctx.engram_layers.empty() && options_.engram == dense::testing::EngramChoice::wkv) {
            engram_.emplace(ctx, args_, ctx.engram_layers);
        }
    });
    choice_ = dense::choose_stages(
        args_.n_layers,
        [&w = *weights_](int L) { return w.has_layer(L); },
        weights_->has_top(),
        options_.identity_stages);
    const std::size_t kv_all =
        dense::detail::measure(device, [&] { state_ = std::make_unique<SessionState>(device, layers_); });
    report.kv = kv_all - state_->tile_bytes();
    report.kv_tile = state_->tile_bytes();
}

SessionState& Recipe::session_state() {
    if (!state_) {
        throw std::logic_error("deepseek::Recipe: no Session state before load");
    }
    return *state_;
}

std::unique_ptr<dense::LayerProgram> Recipe::program(dense::ShapeEnv& env) {
    return std::make_unique<Program>(env, *this);
}

}  // namespace ttiom::models::deepseek
