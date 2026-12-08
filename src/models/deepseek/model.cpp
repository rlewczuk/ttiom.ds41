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
#include "models/deepseek/engram/hash_policy.hpp"
#include "models/deepseek/kv_policy.hpp"
#include "models/deepseek/kv_reach.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/loader/model_dir.hpp"
#include "ttiom/tokenizer.hpp"

namespace ttiom::models::deepseek {

namespace {

using engine::HardwareRow;

constexpr std::string_view end_of_sentence = "<｜end▁of▁sentence｜>";

// The fake's codec: the real tokenizer's BOS, EOS and pad texts at their ids (tokenizer.json), then the texts the chat
// template writes; BOS and pad are held down, the markup bytes `<`, `/`, `"` (id 3 + b) and ｜DSML｜ are the ids
// fake.markup_logit lifts.
engine::FakeCodec fake_codec_of_deepseek() {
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
        .joins_strings = true,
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
    const auto row = [](int cores, std::uint64_t gib, std::string name, std::string form, Values mxfp4, Values iq2_xs) {
        return HardwareRow{
            .cores = cores,
            .cap_mib = gib * 1024,
            .name = std::move(name),
            .form = std::move(form),
            .forms = {{.form = "mxfp4", .values = std::move(mxfp4)}, {.form = "iq2_xs", .values = std::move(iq2_xs)}}};
    };
    return std::vector<HardwareRow>{
        //  cores, cap GiB, name, host.form, MXFP4's values, IQ2_XS's values
        row(8, 128, "8c-128", "mxfp4", values(2048, 8192, false), values(2048, 8192, false)),
        row(8, 160, "8c-top", "iq2_xs", values(2048, 8192, false), values(2048, 2048, true)),
        row(16, 128, "16c-128", "mxfp4", values(2048, 8192, false), values(2048, 8192, false)),
        row(16, 160, "16c-top", "mxfp4", values(2048, 8192, false), values(4096, 4096, true))};
}

}  // namespace

Model::Model() :
    limits_{.max_context = 131072, .chunk_granule = 32, .chunk_granule_above = 256, .host_forms = {"iq2_xs", "mxfp4"}},
    constants_{.layers = 40, .experts = 384, .k = 6, .restore_ids = 3},
    rows_(measured_rows()),
    kv_sources_{
        .sources = {{2, 2}, {8, 2}, {14, 2}, {20, 1}},
        .ring_layers = constants_.layers,
        .ring_positions = dense::kv_io::kRingPositions},
    fake_(fake_codec_of_deepseek()) {}

std::string_view Model::id() const { return "deepseek"; }

std::string_view Model::served_name() const { return "deepseek-v4.1-flash"; }

std::string_view Model::manifest_name() const { return "DeepSeek-V4.1-Flash-1017"; }

ModelFiles Model::files() const {
    return {
        .required =
            {FileRole::device_pack,
             FileRole::coded_pack,
             FileRole::engram,
             FileRole::ista_shards,
             FileRole::usage_profile},
        .optional = {FileRole::host_pack},
        .shape = {
            .layers = constants_.layers,
            .experts = constants_.experts,
            .hidden = 5120,
            .intermediate = 2304,
            .ista_tensors = 1008}};
}

// The Host Pack is the IQ2_XS Host Form's source; MXFP4's is the Coded Pack.
std::vector<std::string> Model::kv_files(std::string_view host_form) const {
    if (host_form == "iq2_xs") {
        return {"device-pack", "coded-pack", "engram", "host-pack"};
    }
    if (host_form == "mxfp4") {
        return {"device-pack", "coded-pack", "engram"};
    }
    throw std::invalid_argument("deepseek: no host.form " + std::string(host_form) + "; it has iq2_xs and mxfp4");
}

// The sources are .cswd/issues/005-SSD-STREAMING/RSS-BASELINE/findings.md § Ledger table (not committed).
engine::LedgerModel Model::ledger() const {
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

std::unique_ptr<engine::Codec> Model::open_codec(const ModelDir& dir) const {
    return std::make_unique<engine::TokenizerCodec>(Tokenizer(dir.ista().metadata()), true);
}

std::vector<std::int32_t> Model::end_ids(const engine::Codec& codec) const {
    const auto id = codec.special(end_of_sentence);
    if (!id) {
        throw std::runtime_error("deepseek: the codec has no end token " + std::string(end_of_sentence));
    }
    return {*id};
}

moe::MoeShape Model::moe_shape(const ModelDir& dir) const {
    return moe_shape_of(
        dense::ModelArgs::parse(dir.device_pack().metadata().get<std::string>("ttiom-pack.config.inference")),
        constants_);
}

std::unique_ptr<dense::LayerRecipe> Model::open_recipe(const ModelDir& dir, const dense::Config& config) const {
    return std::make_unique<Recipe>(
        dense::ModelArgs::parse(dir.device_pack().metadata().get<std::string>("ttiom-pack.config.inference")),
        config,
        *this,
        dense::testing::OpenOptions{});
}

std::unique_ptr<ttiom::engram::HashPolicy> Model::engram_policy(const ModelDir& dir) const {
    return engram::HashPolicy::open(dir.engram());
}

std::unique_ptr<engine::KvPolicy> Model::kv_policy(const engine::Config&) const {
    return std::make_unique<Format1Policy>(device_layout(*this));
}

// S = window + max(32, prefill.chunk_tokens) (LayerTable::ring_slots()); the skip's lag T − window.
std::unique_ptr<engine::KvReachRule> Model::reach_rule(
    const engine::Config& config, std::int32_t sets, std::int64_t layer_skip_tail) const {
    const std::int64_t window = kv_sources_.ring_positions + 1;
    return std::make_unique<KvReach>(
        sets,
        window + std::max<std::int64_t>(32, config.get_int("prefill.chunk_tokens")),
        layer_skip_tail != 0 ? layer_skip_tail - window : 0);
}

std::unique_ptr<engine::FakeKvPolicy> Model::fake_kv_policy() const {
    return std::make_unique<FakeFormat1Policy>(*this);
}

moe::MoeShape moe_shape_of(const dense::ModelArgs& args, const engine::ModelConstants& constants) {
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
        .swiglu_limit = static_cast<float>(args.swiglu_limit),
        .round_fp8 = true};
}

const Model& model() {
    static const Model m;
    return m;
}

}  // namespace ttiom::models::deepseek
