// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <string>
#include <string_view>

#include "dense/weights.hpp"

namespace ttiom::models::deepseek {

// DeepSeek's dense weights (dense::Weights): every layers.L.* tensor but ffn.experts.* (the Coded Pack's) and
// engram.* (its hook's), plus head.weight and norm.weight on top; hc_attn_fn and hc_ffn_fn uploaded as their bf16
// halves (docs/architecture.md § 3.9).
const dense::UploadRule& upload_rule();

// The rule's layer of a Pack name: L of an uploaded layers.L.* name, -1 for head.weight and norm.weight, nullopt for
// a name not uploaded.
std::optional<int> uploaded_layer(std::string_view name);

// Maps any of DeepSeek's 33 GGUF dense tensor names (docs/formats.md § Dense, embedding, and head tensors) to its
// internal Weights key and on-the-fly transform parameters. Returns nullopt for non-dense tensors (token_embd,
// routed experts, engram tables, unknown names).
std::optional<dense::GgufTensorRule> resolve_gguf_tensor(std::string_view gguf_name, int o_groups);

// DeepSeek's dense::Weights upload rule for GgufSet: resolves the 30 Weights-managed dense tensors (excluding
// engram.*, which its hook uploads separately) and requires {"head.weight", "norm.weight"} for has_top().
dense::GgufUploadRule gguf_upload_rule(int o_groups);

// Inverse mapping from an internal DeepSeek dense tensor name (e.g. "layers.1.engram.wkv.weight", "head.weight")
// to its GGUF tensor name (e.g. "blk.1.engram_wkv.weight", "output.weight"); nullopt if unknown.
std::optional<std::string> gguf_name_for_internal(std::string_view internal_name);

}  // namespace ttiom::models::deepseek
