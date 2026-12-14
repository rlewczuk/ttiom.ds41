// SPDX-License-Identifier: Apache-2.0

#include "models/deepseek/dense/upload_rule.hpp"

#include <array>
#include <charconv>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include <ttnn/types.hpp>

namespace ttiom::models::deepseek {

namespace {

struct LayerEntry {
    std::string_view gguf_suffix;
    std::string_view internal_suffix;
    dense::Orientation orientation;
    ttnn::DataType dtype;
    bool grouped = false;
    bool split_bf16 = false;
    bool in_weights = true;
};

constexpr auto kBf16 = ttnn::DataType::BFLOAT16;
constexpr auto kFp32 = ttnn::DataType::FLOAT32;
constexpr auto kNk = dense::Orientation::nk;
constexpr auto kKn = dense::Orientation::kn;

// Per-layer dense tensors from docs/formats.md § Dense, embedding, and head tensors (31 entries).
constexpr std::array<LayerEntry, 31> kLayerTable{{
    {"attn_norm.weight", "attn_norm.weight", kNk, kBf16},
    {"attn_q_a_norm.weight", "attn.q_norm.weight", kNk, kBf16},
    {"attn_kv_a_norm.weight", "attn.kv_norm.weight", kNk, kBf16},
    {"attn_sinks.weight", "attn.attn_sink", kNk, kFp32},
    {"attn_q_a.weight", "attn.wq_a.weight", kKn, kBf16},
    {"attn_q_b.weight", "attn.wq_b.weight", kKn, kBf16},
    {"attn_kv.weight", "attn.wkv.weight", kKn, kBf16},
    {"attn_output_a.weight", "attn.wo_a.weight", kKn, kBf16, /*grouped=*/true},
    {"attn_output_b.weight", "attn.wo_b.weight", kKn, kBf16},
    {"ffn_norm.weight", "ffn_norm.weight", kNk, kBf16},
    {"ffn_gate_inp.weight", "ffn.gate.weight", kKn, kBf16},
    {"exp_probs_b.bias", "ffn.gate.bias", kNk, kFp32},
    {"ffn_gate_shexp.weight", "ffn.shared_experts.w1.weight", kKn, kBf16},
    {"ffn_up_shexp.weight", "ffn.shared_experts.w3.weight", kKn, kBf16},
    {"ffn_down_shexp.weight", "ffn.shared_experts.w2.weight", kKn, kBf16},
    {"hc_attn_base.weight", "hc_attn_base", kNk, kFp32},
    {"hc_attn_fn.weight", "hc_attn_fn", kKn, kBf16, /*grouped=*/false, /*split_bf16=*/true},
    {"hc_attn_scale.weight", "hc_attn_scale", kNk, kFp32},
    {"hc_ffn_base.weight", "hc_ffn_base", kNk, kFp32},
    {"hc_ffn_fn.weight", "hc_ffn_fn", kKn, kBf16, /*grouped=*/false, /*split_bf16=*/true},
    {"hc_ffn_scale.weight", "hc_ffn_scale", kNk, kFp32},
    {"attn_compressor_norm.weight", "attn.compressor.norm.weight", kNk, kBf16},
    {"attn_compressor_gate.weight", "attn.compressor.wgate.weight", kKn, kBf16},
    {"attn_compressor_kv.weight", "attn.compressor.wkv.weight", kKn, kBf16},
    {"indexer.k_norm.weight", "attn.indexer.k_norm.weight", kNk, kBf16},
    {"indexer.proj.weight", "attn.indexer.weights_proj.weight", kKn, kBf16},
    {"indexer.attn_k.weight", "attn.indexer.wk.weight", kKn, kBf16},
    {"indexer.attn_q_b.weight", "attn.indexer.wq_b.weight", kKn, kBf16},
    {"engram_wkv.weight",
     "engram.wkv.weight",
     kKn,
     kBf16,
     /*grouped=*/false,
     /*split_bf16=*/false,
     /*in_weights=*/false},
    {"engram_q.weight", "engram.q_weight", kNk, kBf16, /*grouped=*/false, /*split_bf16=*/false, /*in_weights=*/false},
    {"engram_k.weight", "engram.k_weight", kNk, kBf16, /*grouped=*/false, /*split_bf16=*/false, /*in_weights=*/false},
}};

// "blk.<L>.<rest>" with L >= 0; nullopt for any other name.
std::optional<std::pair<int, std::string_view>> blk_layer(std::string_view name) {
    constexpr std::string_view prefix = "blk.";
    if (!name.starts_with(prefix)) {
        return std::nullopt;
    }
    int layer = -1;
    const char* first = name.data() + prefix.size();
    const auto [end, ec] = std::from_chars(first, name.data() + name.size(), layer);
    if (ec != std::errc{} || end == first || layer < 0 || end == name.data() + name.size() || *end != '.') {
        return std::nullopt;
    }
    return std::pair{layer, std::string_view(end + 1, name.data() + name.size() - (end + 1))};
}

}  // namespace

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

std::optional<dense::GgufTensorRule> resolve_gguf_tensor(std::string_view gguf_name, int o_groups) {
    if (gguf_name == "output.weight") {
        return dense::GgufTensorRule{.internal_name = "head.weight", .layer = -1, .orientation = kKn, .dtype = kBf16};
    }
    if (gguf_name == "output_norm.weight") {
        return dense::GgufTensorRule{.internal_name = "norm.weight", .layer = -1, .orientation = kNk, .dtype = kBf16};
    }
    const auto parsed = blk_layer(gguf_name);
    if (!parsed) {
        return std::nullopt;
    }
    const auto [layer, suffix] = *parsed;
    for (const LayerEntry& e : kLayerTable) {
        if (e.gguf_suffix == suffix) {
            return dense::GgufTensorRule{
                .internal_name = "layers." + std::to_string(layer) + "." + std::string(e.internal_suffix),
                .layer = layer,
                .orientation = e.orientation,
                .dtype = e.dtype,
                .groups = e.grouped ? o_groups : 1,
                .split_bf16 = e.split_bf16,
                .in_weights = e.in_weights,
            };
        }
    }
    return std::nullopt;
}

dense::GgufUploadRule gguf_upload_rule(int o_groups) {
    return dense::GgufUploadRule{
        .resolve = [o_groups](std::string_view gguf_name) -> std::optional<dense::GgufTensorRule> {
            auto rule = resolve_gguf_tensor(gguf_name, o_groups);
            if (!rule || !rule->in_weights) {
                return std::nullopt;
            }
            return rule;
        },
        .top = {"head.weight", "norm.weight"},
    };
}

std::optional<std::string> gguf_name_for_internal(std::string_view internal_name) {
    if (internal_name == "head.weight") {
        return "output.weight";
    }
    if (internal_name == "norm.weight") {
        return "output_norm.weight";
    }
    const auto parsed = dense::pack_layer(internal_name);
    if (!parsed || parsed->first < 0) {
        return std::nullopt;
    }
    const auto [layer, suffix] = *parsed;
    for (const LayerEntry& e : kLayerTable) {
        if (e.internal_suffix == suffix) {
            return "blk." + std::to_string(layer) + "." + std::string(e.gguf_suffix);
        }
    }
    return std::nullopt;
}

}  // namespace ttiom::models::deepseek
