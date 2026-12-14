// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <string>
#include <string_view>

#include "dense/weights.hpp"

namespace ttiom::models::deepseek {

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
