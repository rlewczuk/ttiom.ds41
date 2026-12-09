// SPDX-License-Identifier: Apache-2.0

// Qwen's hyperparameters (config.json's text_config, as the Device Pack's ttiom-pack.config.hf holds it), their
// checks at open and the RecipeShape they give. Host only: no device, no tt-metal headers.

#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace ttiom {
class DevicePack;
}
namespace ttiom::dense {
struct Config;
struct RecipeShape;
}  // namespace ttiom::dense
namespace ttiom::engine {
class Model;
}

namespace ttiom::models::qwen4 {

// text_config's fields every Qwen stage reads, named as there; every one required but norm_topk_prob.
struct Qwen4Args {
    // GR
    int hidden_size = 0;
    int hc_count = 0;    // the residual streams
    int hc_lowrank = 0;  // the Gated Residual's down/up width
    double rms_norm_eps = 0;
    int vocab_size = 0;
    int num_hidden_layers = 0;
    std::vector<std::string> layer_types;  // "linear_attention" (GDN) or "full_attention" (QSA); check_args checks
    bool tie_word_embeddings = false;
    // GDN
    int linear_num_key_heads = 0;
    int linear_num_value_heads = 0;
    int linear_key_head_dim = 0;
    int linear_value_head_dim = 0;
    int linear_conv_kernel_dim = 0;
    // QSA
    int num_attention_heads = 0;
    int num_key_value_heads = 0;
    int head_dim = 0;
    double rope_theta = 0;             // rope_parameters.rope_theta
    double partial_rotary_factor = 0;  // rope_parameters.partial_rotary_factor
    std::string output_gate_type;
    int indexer_n_heads = 0;
    int indexer_kv_heads = 0;
    int indexer_head_dim = 0;
    int indexer_compress_ratio = 0;
    int indexer_budget = 0;
    // MOE
    int num_experts = 0;
    int num_experts_per_tok = 0;  // k
    int moe_intermediate_size = 0;
    int shared_expert_intermediate_size = 0;
    std::string hidden_act;      // the Shared Expert's activation; check_args takes silu only
    bool norm_topk_prob = true;  // optional (the real config omits it): absent is HF's default, true
    // ENGRAM
    std::vector<int> ple_layer_ids;  // 1-based: the Engram runs before layer id − 1
    int ple_embed_dim = 0;
    int ple_conv_kernel_size = 0;
    int ngram_size = 0;
    int heads_per_ngram = 0;
    int ngram_vocab_size_base = 0;
    int make_ngram_vocab_size_divisible_by = 0;
    int split_ngram_parts = 0;
    int eos_token_id = 0;
    // Derived
    std::vector<int> qsa_layers;     // the indices of layer_types' "full_attention" entries
    std::vector<int> engram_layers;  // each ple_layer_ids entry − 1

    // The whole config.json; reads its text_config. A missing or mistyped field: std::invalid_argument naming
    // text_config.<field>.
    static Qwen4Args parse(std::string_view json);
    // parse of the Pack's ttiom-pack.config.hf.
    static Qwen4Args read(const DevicePack& pack);

    bool operator==(const Qwen4Args&) const = default;
};

// The checks at open, before any device work: layers, experts and k against model.constants(), the dims GR's stages
// are written for, layer_types, untied embeddings, hidden_act silu and norm_topk_prob true (MOE's stages),
// config.context_length against model.limits(). A mismatch: std::invalid_argument naming the field and its value.
void check_args(const Qwen4Args& args, const dense::Config& config, const engine::Model& model);

// The recipe's shape: moe (no clamp, no FP8 rounding), vocab, no layer skip. Call after check_args.
dense::RecipeShape shape(const Qwen4Args& args);

}  // namespace ttiom::models::qwen4
