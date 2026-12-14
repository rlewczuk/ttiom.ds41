// SPDX-License-Identifier: Apache-2.0

#include "models/deepseek/dense/model_args.hpp"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

#include "ttiom/loader/gguf.hpp"

namespace ttiom::models::deepseek {

namespace {

template <typename T>
T get(const nlohmann::json& config, const char* key) {
    const auto it = config.find(key);
    if (it == config.end()) {
        throw std::invalid_argument(std::string("model config: missing key ") + key);
    }
    try {
        return it->get<T>();
    } catch (const nlohmann::json::exception&) {
        throw std::invalid_argument(std::string("model config: wrong type for key ") + key);
    }
}

}  // namespace

ModelArgs ModelArgs::parse(std::string_view json) {
    nlohmann::json config;
    try {
        config = nlohmann::json::parse(json);
    } catch (const nlohmann::json::parse_error& e) {
        throw std::invalid_argument(std::string("model config: ") + e.what());
    }
    if (!config.is_object()) {
        throw std::invalid_argument("model config: not a JSON object");
    }
    ModelArgs args{
        .vocab_size = get<int>(config, "vocab_size"),
        .dim = get<int>(config, "dim"),
        .n_layers = get<int>(config, "n_layers"),
        .head_dim = get<int>(config, "head_dim"),
        .index_head_dim = get<int>(config, "index_head_dim"),
        .window_size = get<int>(config, "window_size"),
        .compress_ratios = get<std::vector<int>>(config, "compress_ratios"),
        .kv_source_layers = get<std::vector<int>>(config, "kv_source_layers"),
        .index_source_layers = get<std::vector<int>>(config, "index_source_layers"),
        .candidate_source_layer = get<int>(config, "candidate_source_layer"),
        .n_activated_experts = get<int>(config, "n_activated_experts"),
        .route_scale = get<double>(config, "route_scale"),
        .n_routed_experts = get<int>(config, "n_routed_experts"),
        .moe_inter_dim = get<int>(config, "moe_inter_dim"),
        .swiglu_limit = get<double>(config, "swiglu_limit"),
        .engram_layer_ids = get<std::vector<int>>(config, "engram_layer_ids"),
        .norm_eps = get<double>(config, "norm_eps"),
        .hc_eps = get<double>(config, "hc_eps"),
        .hc_mult = get<int>(config, "hc_mult"),
        .hc_sinkhorn_iters = get<int>(config, "hc_sinkhorn_iters"),
        .n_heads = get<int>(config, "n_heads"),
        .q_lora_rank = get<int>(config, "q_lora_rank"),
        .rope_head_dim = get<int>(config, "rope_head_dim"),
        .o_groups = get<int>(config, "o_groups"),
        .o_lora_rank = get<int>(config, "o_lora_rank"),
        .original_seq_len = get<int>(config, "original_seq_len"),
        .rope_theta = get<double>(config, "rope_theta"),
        .compress_rope_theta = get<double>(config, "compress_rope_theta"),
        .rope_factor = get<double>(config, "rope_factor"),
        .beta_fast = get<double>(config, "beta_fast"),
        .beta_slow = get<double>(config, "beta_slow"),
    };
    if (args.n_layers < 1 || args.compress_ratios.size() < static_cast<std::size_t>(args.n_layers)) {
        throw std::invalid_argument("model config: compress_ratios has fewer than n_layers entries");
    }
    args.compress_ratios.resize(args.n_layers);
    return args;
}

namespace {

int gguf_u32_as_int(const gguf::Reader& reader, std::string_view key) {
    try {
        const auto v = reader.get<std::uint32_t>(key);
        if (v > static_cast<std::uint32_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("model config: key " + std::string(key) + " exceeds int range");
        }
        return static_cast<int>(v);
    } catch (const gguf::Error& e) {
        throw std::invalid_argument(std::string("model config: ") + e.what());
    }
}

double gguf_f32_as_double(const gguf::Reader& reader, std::string_view key) {
    try {
        return static_cast<double>(reader.get<float>(key));
    } catch (const gguf::Error& e) {
        throw std::invalid_argument(std::string("model config: ") + e.what());
    }
}

std::vector<int> gguf_i32_array(const gguf::Reader& reader, std::string_view key) {
    try {
        const auto raw = reader.get_array<std::int32_t>(key);
        return std::vector<int>(raw.begin(), raw.end());
    } catch (const gguf::Error& e) {
        throw std::invalid_argument(std::string("model config: ") + e.what());
    }
}

double gguf_uniform_f32_array(const gguf::Reader& reader, std::string_view key, int min_entries) {
    std::vector<float> values;
    try {
        values = reader.get_array<float>(key);
    } catch (const gguf::Error& e) {
        throw std::invalid_argument(std::string("model config: ") + e.what());
    }
    if (values.empty() || values.size() < static_cast<std::size_t>(min_entries)) {
        throw std::invalid_argument("model config: " + std::string(key) + " has fewer entries than block_count");
    }
    const float first = values.front();
    for (float v : values) {
        if (v != first) {
            throw std::invalid_argument("model config: " + std::string(key) + " must be uniform across layers");
        }
    }
    return static_cast<double>(first);
}

}  // namespace

ModelArgs ModelArgs::from_gguf(const gguf::Reader& reader) {
    const int n_layers = gguf_u32_as_int(reader, "deepseek41.block_count");
    if (n_layers < 1) {
        throw std::invalid_argument("model config: deepseek41.block_count must be >= 1");
    }
    ModelArgs args{
        .vocab_size = gguf_u32_as_int(reader, "deepseek41.vocab_size"),
        .dim = gguf_u32_as_int(reader, "deepseek41.embedding_length"),
        .n_layers = n_layers,
        .head_dim = gguf_u32_as_int(reader, "deepseek41.attention.key_length"),
        .index_head_dim = gguf_u32_as_int(reader, "deepseek41.attention.indexer.key_length"),
        .window_size = gguf_u32_as_int(reader, "deepseek41.attention.sliding_window"),
        .compress_ratios = gguf_i32_array(reader, "deepseek41.attention.compress_ratios"),
        .kv_source_layers = gguf_i32_array(reader, "deepseek41.kv_source_layer_ids"),
        .index_source_layers = gguf_i32_array(reader, "deepseek41.index_source_layer_ids"),
        .candidate_source_layer = gguf_u32_as_int(reader, "deepseek41.attention.candidate_source_layer_id"),
        .n_activated_experts = gguf_u32_as_int(reader, "deepseek41.expert_used_count"),
        .route_scale = gguf_f32_as_double(reader, "deepseek41.expert_weights_scale"),
        .n_routed_experts = gguf_u32_as_int(reader, "deepseek41.expert_count"),
        .moe_inter_dim = gguf_u32_as_int(reader, "deepseek41.expert_feed_forward_length"),
        .swiglu_limit = gguf_uniform_f32_array(reader, "deepseek41.swiglu_clamp_shexp", n_layers),
        .engram_layer_ids = gguf_i32_array(reader, "deepseek41.engram.layer_ids"),
        .norm_eps = gguf_f32_as_double(reader, "deepseek41.attention.layer_norm_rms_epsilon"),
        .hc_eps = gguf_f32_as_double(reader, "deepseek41.hyper_connection.epsilon"),
        .hc_mult = gguf_u32_as_int(reader, "deepseek41.hyper_connection.count"),
        .hc_sinkhorn_iters = gguf_u32_as_int(reader, "deepseek41.hyper_connection.sinkhorn_iterations"),
        .n_heads = gguf_u32_as_int(reader, "deepseek41.attention.head_count"),
        .q_lora_rank = gguf_u32_as_int(reader, "deepseek41.attention.q_lora_rank"),
        .rope_head_dim = gguf_u32_as_int(reader, "deepseek41.rope.dimension_count"),
        .o_groups = gguf_u32_as_int(reader, "deepseek41.attention.output_group_count"),
        .o_lora_rank = gguf_u32_as_int(reader, "deepseek41.attention.output_lora_rank"),
        .original_seq_len = gguf_u32_as_int(reader, "deepseek41.rope.scaling.original_context_length"),
        .rope_theta = gguf_f32_as_double(reader, "deepseek41.rope.freq_base"),
        .compress_rope_theta = gguf_f32_as_double(reader, "deepseek41.attention.compress_rope_freq_base"),
        .rope_factor = gguf_f32_as_double(reader, "deepseek41.rope.scaling.factor"),
        .beta_fast = gguf_f32_as_double(reader, "deepseek41.rope.scaling.yarn_beta_fast"),
        .beta_slow = gguf_f32_as_double(reader, "deepseek41.rope.scaling.yarn_beta_slow"),
    };
    if (args.compress_ratios.size() < static_cast<std::size_t>(args.n_layers)) {
        throw std::invalid_argument(
            "model config: deepseek41.attention.compress_ratios has fewer than n_layers entries");
    }
    args.compress_ratios.resize(static_cast<std::size_t>(args.n_layers));
    return args;
}

}  // namespace ttiom::models::deepseek
