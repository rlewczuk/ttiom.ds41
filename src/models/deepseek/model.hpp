// SPDX-License-Identifier: Apache-2.0

// DeepSeek-V4.1-Flash constants and factory helpers.

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engine/memory_ledger.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/engine/hardware_defaults.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/loader/model_dir.hpp"
#include "ttiom/moe/moe_shape.hpp"

namespace ttiom::dense {
struct Config;
}

namespace ttiom::engram {
class HashPolicy;
}

namespace ttiom::models::deepseek {

struct ModelArgs;
class Recipe;
class Format1Policy;
class FakeFormat1Policy;
class KvReach;

inline constexpr std::string_view kModelId = "deepseek";
inline constexpr std::string_view kServedName = "deepseek-v4.1-flash";
inline constexpr std::string_view kManifestName = "DeepSeek-V4.1-Flash-1017";
inline constexpr std::int64_t kMaxContext = 131072;
inline constexpr std::int64_t kChunkGranule = 32;
inline constexpr std::int64_t kChunkGranuleAbove = 256;
inline constexpr engine::ModelConstants kConstants{.layers = 40, .experts = 384, .k = 6, .restore_ids = 3};

struct KvSources {
    std::vector<std::pair<int, int>> sources;  // (layer, ratio) in layer order
    int ring_layers, ring_positions;           // the window ring
};

const std::vector<engine::HardwareRow>& hardware_rows();
const KvSources& kv_sources();
ModelFiles model_files();
std::vector<std::string> kv_files(std::string_view host_form);
engine::LedgerModel ledger();
std::unique_ptr<engine::Codec> open_codec(const ModelDir& dir);
std::unique_ptr<engine::Codec> open_codec(const GgufSet& gguf);
std::vector<std::int32_t> end_ids(const engine::Codec& codec);
const engine::FakeCodec& fake_codec();
std::unique_ptr<Recipe> open_recipe(const ModelDir& dir, const dense::Config& config);
std::unique_ptr<Recipe> open_recipe(const GgufSet& gguf, const dense::Config& config);
moe::MoeShape moe_shape(const ModelDir& dir);
moe::MoeShape moe_shape(const GgufSet& gguf);
std::unique_ptr<ttiom::engram::HashPolicy> engram_policy(const ModelDir& dir);
std::unique_ptr<ttiom::engram::HashPolicy> engram_policy(const GgufSet& gguf);
std::unique_ptr<Format1Policy> kv_policy();
std::unique_ptr<KvReach> reach_rule(const engine::Config& config, std::int32_t sets, std::int64_t layer_skip_tail);
std::unique_ptr<FakeFormat1Policy> fake_kv_policy();

// DeepSeek's MoeShape: layers, experts and k from constants, which the Device Pack's n_layers, n_routed_experts
// and n_activated_experts must equal (std::invalid_argument naming the key and both numbers); dim, moe_inter_dim and
// swiglu_limit from the pack.
moe::MoeShape moe_shape_of(const ModelArgs& args, const engine::ModelConstants& constants = kConstants);

}  // namespace ttiom::models::deepseek
