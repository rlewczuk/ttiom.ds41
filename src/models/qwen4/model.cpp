// SPDX-License-Identifier: Apache-2.0

#include "models/qwen4/model.hpp"

#include <cstdint>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>

#include "models/qwen4/dense/args.hpp"
#include "models/qwen4/dense/recipe.hpp"
#include "models/qwen4/engram/hash_policy.hpp"
#include "models/qwen4/fake_kv.hpp"
#include "models/qwen4/fp32.hpp"
#include "models/qwen4/kv_format.hpp"
#include "models/qwen4/kv_policy.hpp"
#include "models/qwen4/kv_reach.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/model_dir.hpp"
#include "ttiom/tokenizer.hpp"

namespace ttiom::models::qwen4 {

namespace {

using engine::HardwareRow;

// The end texts, primary first (generation_config.json's eos_token_id).
constexpr std::string_view im_end = "<|im_end|>";
constexpr std::string_view end_of_text = "<|endoftext|>";

// The fake's codec: the ChatML, reasoning and tool-call texts of the chat template; <|endoftext|> is held down, the
// markup bytes `<`, `/`, `"` (id 3 + b) and the tool-call tags are the ids fake.markup_logit lifts.
engine::FakeCodec fake_codec_of_qwen() {
    return engine::FakeCodec{
        .specials =
            {{std::string(end_of_text), 0},
             {std::string(im_end), 1},
             {"<|im_start|>", 2},
             {"<think>", 259},
             {"</think>", 260},
             {"<tool_call>", 261},
             {"</tool_call>", 262}},
        .pre = "qwen4",
        .joins_strings = false,
        .held_ids = {0},
        .markup_ids = {3 + '<', 3 + '/', 3 + '"', 261, 262}};
}

// Not measured yet (QWEN-RUNS/BENCH): DeepSeek's four (cores, cap) rows, MXFP4 by default, chunk 2,048 and the sweep
// at its "auto" value under both forms. No prefill.layer_skip: it is DeepSeek's key.
std::vector<HardwareRow> estimated_rows() {
    using Values = std::vector<std::pair<std::string, nlohmann::json>>;
    const auto row = [](int cores, std::uint64_t gib, std::string name) {
        const Values values{{"prefill.chunk_tokens", 2048}, {"prefill.sweep_tokens", "auto"}};
        return HardwareRow{
            .cores = cores,
            .cap_mib = gib * 1024,
            .name = std::move(name),
            .form = "mxfp4",
            .forms = {{.form = "mxfp4", .values = values}, {.form = "bfp8_b", .values = values}}};
    };
    return {row(8, 128, "8c-128"), row(8, 160, "8c-top"), row(16, 128, "16c-128"), row(16, 160, "16c-top")};
}

}  // namespace

Model::Model() :
    limits_{
        .max_context = 1'048'576, .chunk_granule = 32, .chunk_granule_above = 256, .host_forms = {"mxfp4", "bfp8_b"}},
    constants_{.layers = 40, .experts = 256, .k = 8, .restore_ids = 2},
    rows_(estimated_rows()),
    fake_(fake_codec_of_qwen()) {}

std::string_view Model::id() const { return "qwen4"; }

std::string_view Model::served_name() const { return "qwen4-35b-a3b"; }

std::string_view Model::manifest_name() const { return "Qwen4-35B-A3B"; }

// The Usage Profile stays optional until QWEN-RUNS/USAGE-PROFILE ships it.
ModelFiles Model::files() const {
    return {
        .required = {FileRole::device_pack, FileRole::coded_pack, FileRole::engram},
        .optional = {FileRole::usage_profile, FileRole::coded_pack_bfp8},
        .shape = {
            .layers = constants_.layers,
            .experts = constants_.experts,
            .hidden = 2048,
            .intermediate = 512,
            .ista_tensors = 0}};
}

// Each Host Form's source: MXFP4's the Coded Pack, BFP8_b's the BFP8_b Coded Pack.
std::vector<std::string> Model::kv_files(std::string_view host_form) const {
    if (host_form == "mxfp4") {
        return {"device-pack", "coded-pack", "engram"};
    }
    if (host_form == "bfp8_b") {
        return {"device-pack", "coded-pack-bfp8", "engram"};
    }
    throw std::invalid_argument("qwen4: no host.form " + std::string(host_form) + "; it has mxfp4 and bfp8_b");
}

// Estimates from DeepSeek's measured constants (src/models/deepseek/model.cpp), each scaled by the sizes it is made
// of: widths 2,048 vs 5,120, vocabularies 248,320 vs 129,280, Engram values per token 1 × 16 × 128 vs 2 × 24 × 256.
engine::LedgerModel Model::ledger() const {
    return {
        // The page-cache allowance, not bound to the file's size: DeepSeek's 1 GB; estimate until QWEN-RUNS/PLACEMENT.
        .engram_allowance = 1'000'000'000,
        // DeepSeek's 1,760,305,696 less its 32-row fp32 logits (16,547,840) × 2,048/5,120, plus 32 × 248,320 × 4 B
        // of logits; estimate until QWEN-RUNS/PLACEMENT.
        .fixed_buffers = 697'503'143 + 31'784'960,
        // DeepSeek's 170,514 less ENGRAM's 24,960, × 2,048/5,120, plus 24,960 × 2,048/12,288; estimate until
        // QWEN-RUNS/PLACEMENT.
        .prefill_per_row = 58'222 + 4'160,
        // DeepSeek's 76,485 less ENGRAM's 24,960, × 2,048/5,120, plus 24,960 × 2,048/12,288; estimate until
        // QWEN-RUNS/PLACEMENT.
        .sweep_per_row = 20'610 + 4'160,
        // DeepSeek's 239 B per Session and context token; estimate until QWEN-RUNS/PLACEMENT.
        .session_token_bytes = 239};
}

std::unique_ptr<engine::Codec> Model::open_codec(const ModelDir& dir) const {
    return codec_of(dir.device_pack().metadata());
}

std::vector<std::int32_t> Model::end_ids(const engine::Codec& codec) const {
    std::vector<std::int32_t> ids;
    for (const std::string_view text : {im_end, end_of_text}) {
        const auto id = codec.special(text);
        if (!id) {
            throw std::runtime_error("qwen4: the codec has no end token " + std::string(text));
        }
        ids.push_back(*id);
    }
    return ids;
}

std::unique_ptr<dense::LayerRecipe> Model::open_recipe(const ModelDir& dir, const dense::Config& config) const {
    return std::make_unique<Recipe>(dir, config, fp32(config));
}

std::unique_ptr<ttiom::engram::HashPolicy> Model::engram_policy(const ModelDir& dir) const {
    return std::make_unique<engram::HashPolicy>(
        engram::HashConstants::from(dir.engram()), Qwen4Args::read(dir.device_pack()));
}

std::unique_ptr<engine::KvPolicy> Model::kv_policy(const engine::Config& config) const {
    return std::make_unique<Qwen4KvPolicy>(kv_format(config).format);
}

std::unique_ptr<engine::KvReachRule> Model::reach_rule(
    const engine::Config&, std::int32_t sets, std::int64_t layer_skip_tail) const {
    if (layer_skip_tail != 0) {
        throw std::logic_error(
            "qwen4: reach_rule with a layer-skip tail of " + std::to_string(layer_skip_tail) +
            "; Qwen has no layer skip");
    }
    return std::make_unique<QwenReach>(sets);
}

std::unique_ptr<engine::FakeKvPolicy> Model::fake_kv_policy() const { return std::make_unique<FakeQwenPolicy>(); }

const Model& model() {
    static const Model m;
    return m;
}

std::unique_ptr<engine::TokenizerCodec> codec_of(const gguf::Reader& header) {
    constexpr std::string_view key = "tokenizer.ggml.pre";
    const std::string pre = header.has(key) ? header.get<std::string>(key) : "";
    if (pre != "qwen4") {
        throw std::runtime_error("qwen4: the Device Pack's " + std::string(key) + " is \"" + pre + "\", not qwen4");
    }
    return std::make_unique<engine::TokenizerCodec>(Tokenizer(header), false);
}

}  // namespace ttiom::models::qwen4
