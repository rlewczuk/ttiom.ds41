// SPDX-License-Identifier: Apache-2.0

#include "models/deepseek/dense/upload_rule.hpp"

namespace ttiom::models::deepseek {

std::optional<int> uploaded_layer(std::string_view name) {
    if (name == "head.weight" || name == "norm.weight") {
        return -1;
    }
    const auto layer = dense::pack_layer(name);
    if (!layer || layer->second.starts_with("ffn.experts.") || layer->second.starts_with("engram.")) {
        return std::nullopt;
    }
    return layer->first;
}

const dense::UploadRule& upload_rule() {
    static const dense::UploadRule rule{
        .layer = uploaded_layer, .top = {"head.weight", "norm.weight"}, .split = [](std::string_view name) {
            return name.ends_with(".hc_attn_fn") || name.ends_with(".hc_ffn_fn");
        }};
    return rule;
}

}  // namespace ttiom::models::deepseek
