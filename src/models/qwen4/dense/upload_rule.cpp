// SPDX-License-Identifier: Apache-2.0

#include "models/qwen4/dense/upload_rule.hpp"

#include <optional>
#include <string>
#include <string_view>

namespace ttiom::models::qwen4 {

namespace {

constexpr std::string_view kMixer = "hyper_connection_mixer.";
constexpr std::string_view kHead = "lm_head.weight";

std::optional<int> layer_of(std::string_view name, bool engram) {
    if (name.starts_with(kMixer) || name == kHead) {
        return -1;
    }
    const auto layer = dense::pack_layer(name);
    if (!layer || (!engram && layer->second.starts_with("ple."))) {
        return std::nullopt;
    }
    return layer->first;
}

dense::UploadRule rule(bool engram) {
    return {
        .layer = [engram](std::string_view name) { return layer_of(name, engram); },
        .top =
            {"hyper_connection_mixer.hc_norm.weight",
             "hyper_connection_mixer.input_mix_weight_down.weight",
             "hyper_connection_mixer.input_mix_weight_up.weight",
             std::string(kHead)},
        .split = nullptr};
}

}  // namespace

const dense::UploadRule& upload_rule(bool engram) {
    static const dense::UploadRule with = rule(true), without = rule(false);
    return engram ? with : without;
}

}  // namespace ttiom::models::qwen4
