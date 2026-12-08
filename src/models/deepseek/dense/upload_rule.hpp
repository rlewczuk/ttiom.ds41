// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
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

}  // namespace ttiom::models::deepseek
