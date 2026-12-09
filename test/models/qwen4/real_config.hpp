// SPDX-License-Identifier: Apache-2.0

// Qwen's real config for the host tests (test_recipe.cpp, test_engram_host.cpp), which never read the checkpoint.

#pragma once

#include <string_view>

namespace ttiom::test::qwen4 {

// A literal copy of Qwen4-35B-A3B's config.json, its top-level keys and the text_config fields Qwen4Args reads
// (2026-12-08); test_recipe.cpp's `config` suite checks it against the real file.
inline constexpr std::string_view kConfigJson = R"json(
{
  "architectures": ["Qwen4MoeForConditionalGeneration"],
  "model_type": "qwen4_moe",
  "tie_word_embeddings": false,
  "text_config": {
    "eos_token_id": 248044,
    "hc_count": 4,
    "hc_lowrank": 256,
    "head_dim": 256,
    "heads_per_ngram": 8,
    "hidden_act": "silu",
    "hidden_size": 2048,
    "indexer_budget": 2048,
    "indexer_compress_ratio": 4,
    "indexer_head_dim": 128,
    "indexer_kv_heads": 1,
    "indexer_n_heads": 4,
    "layer_types": [
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention"
    ],
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_value_head_dim": 128,
    "make_ngram_vocab_size_divisible_by": 512,
    "model_type": "qwen4_moe_text",
    "moe_intermediate_size": 512,
    "ngram_size": 3,
    "ngram_vocab_size_base": 10000000,
    "num_attention_heads": 16,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 40,
    "num_key_value_heads": 2,
    "output_gate_type": "sigmoid",
    "ple_conv_kernel_size": 4,
    "ple_embed_dim": 2048,
    "ple_layer_ids": [2],
    "rms_norm_eps": 1e-06,
    "rope_parameters": {
      "mrope_interleaved": true,
      "mrope_section": [11, 11, 10],
      "partial_rotary_factor": 0.25,
      "rope_theta": 10000000,
      "rope_type": "default"
    },
    "shared_expert_intermediate_size": 512,
    "split_ngram_parts": 128,
    "tie_word_embeddings": false,
    "vocab_size": 248320
  }
}
)json";

}  // namespace ttiom::test::qwen4
