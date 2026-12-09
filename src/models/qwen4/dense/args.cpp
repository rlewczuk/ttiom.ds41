// SPDX-License-Identifier: Apache-2.0

#include "models/qwen4/dense/args.hpp"

#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include <nlohmann/json.hpp>

#include "ttiom/dense/layer_recipe.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/engine/model.hpp"
#include "ttiom/loader/device_pack.hpp"
#include "ttiom/loader/gguf.hpp"

namespace ttiom::models::qwen4 {

namespace {

using json = nlohmann::json;

// GR's stages are written for these (src/models/qwen4/dense/gr.cpp: the GR reads and writes).
constexpr int kHiddenSize = 2048;
constexpr int kHcCount = 4;
constexpr int kHcLowrank = 256;

constexpr std::string_view kLinear = "linear_attention";
constexpr std::string_view kFull = "full_attention";

template <typename T>
bool holds(const json& v) {
    if constexpr (std::is_same_v<T, bool>) {
        return v.is_boolean();
    } else if constexpr (std::is_same_v<T, int>) {  // and within int's range: get<int> would wrap
        if (v.is_number_unsigned()) {
            return v.get<std::uint64_t>() <= static_cast<std::uint64_t>(std::numeric_limits<int>::max());
        }
        if (!v.is_number_integer()) {
            return false;
        }
        const auto i = v.get<std::int64_t>();
        return i >= std::numeric_limits<int>::min() && i <= std::numeric_limits<int>::max();
    } else if constexpr (std::is_same_v<T, double>) {
        return v.is_number();
    } else if constexpr (std::is_same_v<T, std::string>) {
        return v.is_string();
    } else if constexpr (std::is_same_v<T, json>) {
        return v.is_object();
    } else {  // std::vector<E>
        if (!v.is_array()) {
            return false;
        }
        for (const json& e : v) {
            if (!holds<typename T::value_type>(e)) {
                return false;
            }
        }
        return true;
    }
}

// text_config.<path><key> of the object o, std::invalid_argument naming it when missing or mistyped.
template <typename T>
T get(const json& o, const std::string& path, const char* key) {
    const auto it = o.find(key);
    if (it == o.end()) {
        throw std::invalid_argument("qwen4 config: missing text_config." + path + key);
    }
    if (!holds<T>(*it)) {
        throw std::invalid_argument("qwen4 config: text_config." + path + key + " has the wrong type");
    }
    return it->get<T>();
}

// get, or `fallback` when the key is absent.
template <typename T>
T get_or(const json& o, const std::string& path, const char* key, T fallback) {
    return o.contains(key) ? get<T>(o, path, key) : fallback;
}

[[noreturn]] void refuse(const std::string& what) { throw std::invalid_argument("qwen4: " + what); }

}  // namespace

Qwen4Args Qwen4Args::parse(std::string_view text) {
    json config;
    try {
        config = json::parse(text);
    } catch (const json::parse_error& e) {
        throw std::invalid_argument(std::string("qwen4 config: ") + e.what());
    }
    if (!config.is_object()) {
        throw std::invalid_argument("qwen4 config: not a JSON object");
    }
    const auto it = config.find("text_config");
    if (it == config.end()) {
        throw std::invalid_argument("qwen4 config: missing text_config");
    }
    if (!it->is_object()) {
        throw std::invalid_argument("qwen4 config: text_config has the wrong type");
    }
    const json& t = *it;
    const json rope = get<json>(t, "", "rope_parameters");
    Qwen4Args a{
        .hidden_size = get<int>(t, "", "hidden_size"),
        .hc_count = get<int>(t, "", "hc_count"),
        .hc_lowrank = get<int>(t, "", "hc_lowrank"),
        .rms_norm_eps = get<double>(t, "", "rms_norm_eps"),
        .vocab_size = get<int>(t, "", "vocab_size"),
        .num_hidden_layers = get<int>(t, "", "num_hidden_layers"),
        .layer_types = get<std::vector<std::string>>(t, "", "layer_types"),
        .tie_word_embeddings = get<bool>(t, "", "tie_word_embeddings"),
        .linear_num_key_heads = get<int>(t, "", "linear_num_key_heads"),
        .linear_num_value_heads = get<int>(t, "", "linear_num_value_heads"),
        .linear_key_head_dim = get<int>(t, "", "linear_key_head_dim"),
        .linear_value_head_dim = get<int>(t, "", "linear_value_head_dim"),
        .linear_conv_kernel_dim = get<int>(t, "", "linear_conv_kernel_dim"),
        .num_attention_heads = get<int>(t, "", "num_attention_heads"),
        .num_key_value_heads = get<int>(t, "", "num_key_value_heads"),
        .head_dim = get<int>(t, "", "head_dim"),
        .rope_theta = get<double>(rope, "rope_parameters.", "rope_theta"),
        .partial_rotary_factor = get<double>(rope, "rope_parameters.", "partial_rotary_factor"),
        .output_gate_type = get<std::string>(t, "", "output_gate_type"),
        .indexer_n_heads = get<int>(t, "", "indexer_n_heads"),
        .indexer_kv_heads = get<int>(t, "", "indexer_kv_heads"),
        .indexer_head_dim = get<int>(t, "", "indexer_head_dim"),
        .indexer_compress_ratio = get<int>(t, "", "indexer_compress_ratio"),
        .indexer_budget = get<int>(t, "", "indexer_budget"),
        .num_experts = get<int>(t, "", "num_experts"),
        .num_experts_per_tok = get<int>(t, "", "num_experts_per_tok"),
        .moe_intermediate_size = get<int>(t, "", "moe_intermediate_size"),
        .shared_expert_intermediate_size = get<int>(t, "", "shared_expert_intermediate_size"),
        .hidden_act = get<std::string>(t, "", "hidden_act"),
        .norm_topk_prob = get_or<bool>(t, "", "norm_topk_prob", true),
        .ple_layer_ids = get<std::vector<int>>(t, "", "ple_layer_ids"),
        .ple_embed_dim = get<int>(t, "", "ple_embed_dim"),
        .ple_conv_kernel_size = get<int>(t, "", "ple_conv_kernel_size"),
        .ngram_size = get<int>(t, "", "ngram_size"),
        .heads_per_ngram = get<int>(t, "", "heads_per_ngram"),
        .ngram_vocab_size_base = get<int>(t, "", "ngram_vocab_size_base"),
        .make_ngram_vocab_size_divisible_by = get<int>(t, "", "make_ngram_vocab_size_divisible_by"),
        .split_ngram_parts = get<int>(t, "", "split_ngram_parts"),
        .eos_token_id = get<int>(t, "", "eos_token_id"),
    };
    for (std::size_t i = 0; i < a.layer_types.size(); ++i) {
        if (a.layer_types[i] == kFull) {
            a.qsa_layers.push_back(static_cast<int>(i));
        }
    }
    for (const int id : a.ple_layer_ids) {
        a.engram_layers.push_back(id - 1);
    }
    return a;
}

Qwen4Args Qwen4Args::read(const DevicePack& pack) {
    return parse(pack.metadata().get<std::string>("ttiom-pack.config.hf"));
}

void check_args(const Qwen4Args& args, const dense::Config& config, const engine::Model& model) {
    const engine::ModelConstants& constants = model.constants();
    const auto against_model = [](std::string_view field, int pack, int fixed) {
        if (pack != fixed) {
            refuse(std::format("the Device Pack's {} is {}, the Model's {}", field, pack, fixed));
        }
    };
    against_model("num_hidden_layers", args.num_hidden_layers, constants.layers);
    against_model("num_experts", args.num_experts, constants.experts);
    against_model("num_experts_per_tok", args.num_experts_per_tok, constants.k);
    const auto against_gr = [](std::string_view field, int pack, int fixed) {
        if (pack != fixed) {
            refuse(std::format("the Device Pack's {} is {}, GR's stages' {}", field, pack, fixed));
        }
    };
    against_gr("hidden_size", args.hidden_size, kHiddenSize);
    against_gr("hc_count", args.hc_count, kHcCount);
    against_gr("hc_lowrank", args.hc_lowrank, kHcLowrank);
    if (args.layer_types.size() != static_cast<std::size_t>(args.num_hidden_layers)) {
        refuse(std::format(
            "the Device Pack's layer_types has {} entries, its num_hidden_layers {}",
            args.layer_types.size(),
            args.num_hidden_layers));
    }
    for (std::size_t i = 0; i < args.layer_types.size(); ++i) {
        if (args.layer_types[i] != kLinear && args.layer_types[i] != kFull) {
            refuse(std::format(
                "the Device Pack's layer_types[{}] is {}, not {} or {}", i, args.layer_types[i], kLinear, kFull));
        }
    }
    if (args.tie_word_embeddings) {
        refuse("the Device Pack's tie_word_embeddings is true, GR's head needs false");
    }
    if (args.hidden_act != "silu") {
        refuse(std::format("the Device Pack's hidden_act is {}, MOE's Shared Expert needs silu", args.hidden_act));
    }
    if (!args.norm_topk_prob) {
        refuse("the Device Pack's norm_topk_prob is false, MOE's router needs true");
    }
    if (const std::int64_t max_context = model.limits().max_context; config.context_length > max_context) {
        refuse(std::format("context_length {} is over the Model's max_context {}", config.context_length, max_context));
    }
}

dense::RecipeShape shape(const Qwen4Args& args) {
    return dense::RecipeShape{
        .moe =
            moe::MoeShape{
                .layers = args.num_hidden_layers,
                .experts = args.num_experts,
                .k = args.num_experts_per_tok,
                .dim = args.hidden_size,
                .inter = args.moe_intermediate_size,
                .swiglu_limit = 0.0f,  // none
                .round_fp8 = false},
        .vocab = args.vocab_size,
        .skip_tail = 0,
        .skip_source = -1,
    };
}

}  // namespace ttiom::models::qwen4
