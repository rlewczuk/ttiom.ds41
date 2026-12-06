// SPDX-License-Identifier: Apache-2.0

#include "models/deepseek/model.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>

#include "dense/kv_io.hpp"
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

std::unique_ptr<engine::Codec> Model::open_codec(const ModelDir& dir) const {
    return std::make_unique<engine::TokenizerCodec>(Tokenizer(dir.ista().metadata()));
}

std::vector<std::int32_t> Model::end_ids(const engine::Codec& codec) const {
    const auto id = codec.special(end_of_sentence);
    if (!id) {
        throw std::runtime_error("deepseek: the codec has no end token " + std::string(end_of_sentence));
    }
    return {*id};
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

const Model& model() {
    static const Model m;
    return m;
}

}  // namespace ttiom::models::deepseek
