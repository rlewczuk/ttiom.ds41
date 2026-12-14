// SPDX-License-Identifier: Apache-2.0

#include "models/deepseek/model.hpp"

#include <algorithm>
#include <cstdint>
#include <format>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>

#include "models/deepseek/dense/kv_io.hpp"
#include "models/deepseek/dense/model_args.hpp"
#include "models/deepseek/dense/recipe.hpp"
#include "models/deepseek/kv_policy.hpp"
#include "models/deepseek/kv_reach.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/engram/policy.hpp"
#include "ttiom/loader/model_dir.hpp"
#include "ttiom/tokenizer.hpp"

namespace ttiom::models::deepseek {

namespace {

using engine::HardwareRow;

constexpr std::string_view end_of_sentence = "<｜end▁of▁sentence｜>";

// The fake's codec: the real tokenizer's BOS, EOS and pad texts at their ids (tokenizer.json), then the texts the chat
// template writes; BOS and pad are held down, the markup bytes `<`, `/`, `"` (id 3 + b) and ｜DSML｜ are the ids
// fake.markup_logit lifts.
engine::FakeCodec make_fake_codec() {
    return engine::FakeCodec{
        .specials =
            {{"<｜begin▁of▁sentence｜>", 0},
             {std::string(end_of_sentence), 1},
             {"<｜▁pad▁｜>", 2},
             {"<｜User｜>", 259},
             {"<｜Assistant｜>", 260},
             {"<｜System｜>", 261},
             {"<｜latest_reminder｜>", 262},
             {"<think>", 263},
             {"</think>", 264},
             {"｜DSML｜", 265}},
        .pre = "joyai-llm",
        .held_ids = {0, 2},
        .markup_ids = {3 + '<', 3 + '/', 3 + '"', 265}};
}

// 005-SSD-STREAMING/FINAL-BENCH's selection (docs/engine.md § Hardware defaults, docs/PERF.md § SSD-Streaming
// matrix): MXFP4 in every row but (8 cores, top), where IQ2_XS passes the KL gate (median 0.0804 ≤ 0.0808; 0.0813 at
// 16 cores); MXFP4 takes chunk 2,048 with an 8,192-row sweep everywhere, IQ2_XS too where records stay Offline, and at
// the top cap (all resident) chunk 2,048 at 8 cores and 4,096 at 16 with prefill.layer_skip. The top rows' cap is the
// "auto" cap at RLIMIT_MEMLOCK 160 GiB. No 64 GiB rows (user, 2026-11-27: configurations under 128 GB are not
// targets): smaller caps take the 128 GiB rows, whose values the 64 GiB selection matched. Values every row shares are
// built-in defaults (placement.policy tiered, placement.tiered.swap_io_budget 4 MiB).
std::vector<HardwareRow> measured_rows() {
    using Values = std::vector<std::pair<std::string, nlohmann::json>>;
    const auto values = [](int chunk, int sweep_tokens, bool layer_skip) {
        return Values{
            {"prefill.chunk_tokens", chunk},
            {"prefill.sweep_tokens", sweep_tokens},
            {"prefill.layer_skip", layer_skip}};
    };
    // One row per measured (cores, cap), as docs/engine.md § Hardware defaults lists them.
    const auto row = [](int cores, std::uint64_t gib, std::string name, Values mxfp4, Values quantized) {
        return HardwareRow{
            .cores = cores,
            .cap_mib = gib * 1024,
            .name = std::move(name),
            .forms = {
                {.form = "mxfp4", .values = std::move(mxfp4)}, {.form = "quantized", .values = std::move(quantized)}}};
    };
    return std::vector<HardwareRow>{//  cores, cap GiB, name, MXFP4's values, quantized overlay's values
                                    row(8, 128, "8c-128", values(2048, 8192, false), values(2048, 8192, false)),
                                    row(8, 160, "8c-top", values(2048, 8192, false), values(2048, 2048, true)),
                                    row(16, 128, "16c-128", values(2048, 8192, false), values(2048, 8192, false)),
                                    row(16, 160, "16c-top", values(2048, 8192, false), values(4096, 4096, true))};
}

}  // namespace

const std::vector<engine::HardwareRow>& hardware_rows() {
    static const std::vector<engine::HardwareRow> rows = measured_rows();
    return rows;
}

const KvSources& kv_sources() {
    static const KvSources kv{
        .sources = {{2, 2}, {8, 2}, {14, 2}, {20, 1}},
        .ring_layers = kConstants.layers,
        .ring_positions = kv_io::kRingPositions};
    return kv;
}

ModelFiles model_files() { return ttiom::model_files(); }

// The Host Pack is the IQ2_XS Host Form's source; MXFP4's is the Coded Pack.
std::vector<std::string> kv_files(std::string_view host_form) {
    if (host_form == "iq2_xs") {
        return {"device-pack", "coded-pack", "engram", "host-pack"};
    }
    if (host_form == "mxfp4") {
        return {"device-pack", "coded-pack", "engram"};
    }
    throw std::invalid_argument("deepseek: no host.form " + std::string(host_form) + "; it has iq2_xs and mxfp4");
}

// The sources are .cswd/issues/005-SSD-STREAMING/RSS-BASELINE/findings.md § Ledger table (not committed).
engine::LedgerModel ledger() {
    return {
        // "Engram allowance": the proposed constant (run E), no key.
        .engram_allowance = 1'000'000'000,
        // "Dense and scratch buffers, fixed": K = 1,764.5 MB (heaptrack, fit intercept), less v1's 4 MiB of Promotion
        // staging, which is its own entry.
        .fixed_buffers = 1'764'500'000 - 4'194'304,
        // "Prefill window buffers": the least-squares slope per chunk row of the locked runs D512L, D1024L, A.
        .prefill_per_row = 170'514,
        // "Prefill sweep buffers": the host bytes a row of a sweep past R that span its chunks, from the code
        // (docs/architecture.md § 10.8): MOE's x and y 2 × 20,480, its per-pick and per-row vectors 413, the LayerStep
        // copies 1,920, ENGRAM's Lookup buffers 24,960, DENSE's step tables 8,232.
        .sweep_per_row = 76'485,
        // "Per-Session host state": 239 B per Session and context token.
        .session_token_bytes = 239};
}

std::unique_ptr<engine::Codec> open_codec(const ModelDir& dir) {
    return std::make_unique<engine::TokenizerCodec>(Tokenizer(dir.ista().metadata()));
}

std::unique_ptr<engine::Codec> open_codec(const GgufSet& gguf) {
    return std::make_unique<engine::TokenizerCodec>(Tokenizer(gguf.metadata()));
}

std::vector<std::int32_t> end_ids(const engine::Codec& codec) {
    const auto id = codec.special(end_of_sentence);
    if (!id) {
        throw std::runtime_error("deepseek: the codec has no end token " + std::string(end_of_sentence));
    }
    return {*id};
}

const engine::FakeCodec& fake_codec() {
    static const engine::FakeCodec fake = make_fake_codec();
    return fake;
}

moe::MoeShape moe_shape(const ModelDir& dir) {
    return moe_shape_of(
        ModelArgs::parse(dir.device_pack().metadata().get<std::string>("ttiom-pack.config.inference")), kConstants);
}

moe::MoeShape moe_shape(const GgufSet& gguf) { return moe_shape_of(ModelArgs::from_gguf(gguf.metadata()), kConstants); }

std::unique_ptr<Recipe> open_recipe(const ModelDir& dir, const dense::Config& config) {
    return std::make_unique<Recipe>(
        ModelArgs::parse(dir.device_pack().metadata().get<std::string>("ttiom-pack.config.inference")),
        config,
        testing::OpenOptions{});
}

std::unique_ptr<Recipe> open_recipe(const GgufSet& gguf, const dense::Config& config) {
    return std::make_unique<Recipe>(ModelArgs::from_gguf(gguf.metadata()), config, testing::OpenOptions{});
}

std::unique_ptr<ttiom::engram::HashPolicy> engram_policy(const ModelDir& dir) {
    return ttiom::engram::HashPolicy::open(dir.engram());
}

std::unique_ptr<ttiom::engram::HashPolicy> engram_policy(const GgufSet& gguf) {
    return ttiom::engram::HashPolicy::open(gguf);
}

std::unique_ptr<Format1Policy> kv_policy() { return std::make_unique<Format1Policy>(device_layout()); }

// S = window + max(32, prefill.chunk_tokens) (LayerTable::ring_slots()); the skip's lag T − window.
std::unique_ptr<KvReach> reach_rule(const engine::Config& config, std::int32_t sets, std::int64_t layer_skip_tail) {
    const std::int64_t window = kv_sources().ring_positions + 1;
    return std::make_unique<KvReach>(
        sets,
        window + std::max<std::int64_t>(32, config.get_int("prefill.chunk_tokens")),
        layer_skip_tail != 0 ? layer_skip_tail - window : 0);
}

std::unique_ptr<FakeFormat1Policy> fake_kv_policy() { return std::make_unique<FakeFormat1Policy>(); }

moe::MoeShape moe_shape_of(const ModelArgs& args, const engine::ModelConstants& constants) {
    const auto check = [](std::string_view key, int pack, int fixed) {
        if (pack != fixed) {
            throw std::invalid_argument(
                std::format("deepseek: the Device Pack's {} is {}, the Model's {}", key, pack, fixed));
        }
    };
    check("n_layers", args.n_layers, constants.layers);
    check("n_routed_experts", args.n_routed_experts, constants.experts);
    check("n_activated_experts", args.n_activated_experts, constants.k);
    return moe::MoeShape{
        .layers = constants.layers,
        .experts = constants.experts,
        .k = constants.k,
        .dim = args.dim,
        .inter = args.moe_inter_dim,
        .swiglu_limit = static_cast<float>(args.swiglu_limit)};
}

}  // namespace ttiom::models::deepseek
