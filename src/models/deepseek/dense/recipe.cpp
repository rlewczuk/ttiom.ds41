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
#include "models/deepseek/dense/upload_rule.hpp"

namespace ttiom::models::deepseek {

namespace {

constexpr int kDim = 5120;  // its stages' width

}  // namespace

void check_recipe(const dense::Config& config, const ModelArgs& args) {
    (void)moe_shape_of(args, kConstants);  // layers, routed experts and k
    const KvSources& kv = kv_sources();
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
    if (config.chunk_tokens > attn::kScoreBlockRows && config.chunk_tokens % attn::kScoreBlockRows != 0) {
        // The indexer scores a chunk in whole blocks of kScoreBlockRows rows.
        throw std::invalid_argument(
            "LayerStack: chunk_tokens " + std::to_string(config.chunk_tokens) + " over " +
            std::to_string(attn::kScoreBlockRows) + " is not a multiple of " + std::to_string(attn::kScoreBlockRows));
    }
    if (config.context_length > kMaxContext) {
        throw std::invalid_argument(
            "LayerStack: context_length " + std::to_string(config.context_length) + " is outside [1, " +
            std::to_string(kMaxContext) + "]");
    }
    if (config.layer_skip) {
        (void)skip_layout(args);
    }
}

Recipe::Recipe(ModelArgs args, const dense::Config& config, testing::OpenOptions options) :
    args_(std::move(args)), options_(std::move(options)) {
    check_recipe(config, args_);
    moe_shape_ = moe_shape_of(args_, kConstants);
    if (config.layer_skip) {
        const SkipLayout skip = skip_layout(args_);  // the engine's T and the Runtime's S
        skip_tail_ = skip.tail;
        skip_source_ = skip.source;
    }
    layers_ = LayerTable::build(args_, config.context_length, config.chunk_tokens, config.sessions);
}

void Recipe::load(const dense::Context& ctx, dense::MemoryReport& report) {
    ttnn::MeshDevice& device = ctx.device;
    report.weights = dense::detail::measure(device, [&] {
        weights_ = options_.weights ? options_.weights
                                    : (ctx.gguf != nullptr ? std::make_shared<const dense::Weights>(
                                                                 device,
                                                                 *ctx.gguf,
                                                                 kDramShardedTable,
                                                                 gguf_upload_rule(args_.o_groups),
                                                                 options_.weight_layers,
                                                                 options_.top_weights)
                                                           : std::make_shared<const dense::Weights>(
                                                                 device,
                                                                 ctx.model_dir->device_pack(),
                                                                 kDramShardedTable,
                                                                 upload_rule(),
                                                                 options_.weight_layers,
                                                                 options_.top_weights));
        if (!ctx.engram_layers.empty() && options_.engram == testing::EngramChoice::wkv) {
            engram_.emplace(ctx, args_, ctx.engram_layers);
        }
    });
    choice_ = choose_stages(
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

std::unique_ptr<Program> Recipe::program(dense::ShapeEnv& env) { return std::make_unique<Program>(env, *this); }

}  // namespace ttiom::models::deepseek
