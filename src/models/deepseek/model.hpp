// SPDX-License-Identifier: Apache-2.0

// DeepSeek-V4.1-Flash's Model (docs/MODELS.md § 6.1).

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ttiom/engine/codec.hpp"
#include "ttiom/engine/model.hpp"
#include "ttiom/moe/moe_shape.hpp"

namespace ttiom::dense {
struct ModelArgs;
}

namespace ttiom::models::deepseek {

struct KvSources {
    std::vector<std::pair<int, int>> sources;  // (layer, ratio) in layer order
    int ring_layers, ring_positions;           // the window ring
};

class Model final : public engine::Model {
public:
    Model();
    std::string_view id() const override;
    std::string_view served_name() const override;
    std::string_view manifest_name() const override;
    const engine::ModelLimits& limits() const override { return limits_; }
    const engine::ModelConstants& constants() const override { return constants_; }
    const std::vector<engine::HardwareRow>& hardware_rows() const override { return rows_; }
    ModelFiles files() const override;
    std::vector<std::string> kv_files(std::string_view host_form) const override;
    engine::LedgerModel ledger() const override;
    std::unique_ptr<engine::Codec> open_codec(const ModelDir& dir) const override;
    std::vector<std::int32_t> end_ids(const engine::Codec& codec) const override;
    const engine::FakeCodec& fake_codec() const override { return fake_; }
    std::unique_ptr<dense::LayerRecipe> open_recipe(const ModelDir& dir, const dense::Config& config) const override;
    // The MoeShape of the Model Directory's Device Pack (moe_shape_of), for the Host Form tools and tests that open
    // no recipe.
    moe::MoeShape moe_shape(const ModelDir& dir) const;
    std::unique_ptr<ttiom::engram::HashPolicy> engram_policy(const ModelDir& dir) const override;
    std::unique_ptr<engine::KvPolicy> kv_policy(const engine::Config& config) const override;
    std::unique_ptr<engine::KvReachRule> reach_rule(
        const engine::Config& config, std::int32_t sets, std::int64_t layer_skip_tail) const override;
    std::unique_ptr<engine::FakeKvPolicy> fake_kv_policy() const override;
    const KvSources& kv_sources() const { return kv_sources_; }  // for its kv_policy and its recipe's check

private:
    engine::ModelLimits limits_;
    engine::ModelConstants constants_;
    std::vector<engine::HardwareRow> rows_;
    KvSources kv_sources_;
    engine::FakeCodec fake_;
};

const Model& model();

// DeepSeek's MoeShape: layers, experts and k from the description, which the Device Pack's n_layers, n_routed_experts
// and n_activated_experts must equal (std::invalid_argument naming the key and both numbers); dim, moe_inter_dim and
// swiglu_limit from the pack; round_fp8 (its QAT) always.
moe::MoeShape moe_shape_of(const dense::ModelArgs& args, const engine::ModelConstants& constants);

}  // namespace ttiom::models::deepseek
