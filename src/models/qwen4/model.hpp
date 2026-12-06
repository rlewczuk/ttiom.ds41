// SPDX-License-Identifier: Apache-2.0

// Qwen4-35B-A3B's Model (docs/MODELS.md § 6.1). Until 007-QWEN4-35B/QWEN-STACK its device factories (open_recipe,
// engram_policy, the device kv_policy and reach_rule) throw; the fake path works in full.

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "ttiom/engine/codec.hpp"
#include "ttiom/engine/model.hpp"

namespace ttiom::gguf {
class Reader;
}

namespace ttiom::models::qwen4 {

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
    std::unique_ptr<ttiom::engram::HashPolicy> engram_policy(const ModelDir& dir) const override;
    std::unique_ptr<engine::KvPolicy> kv_policy(const engine::Config& config) const override;
    std::unique_ptr<engine::KvReachRule> reach_rule(
        const engine::Config& config, std::int32_t sets, std::int64_t layer_skip_tail) const override;
    std::unique_ptr<engine::FakeKvPolicy> fake_kv_policy() const override;

private:
    engine::ModelLimits limits_;
    engine::ModelConstants constants_;
    std::vector<engine::HardwareRow> rows_;
    engine::FakeCodec fake_;
};

const Model& model();

// Qwen's codec over a Device Pack header's tokenizer.ggml.* keys (each string encoded alone, joins_strings false);
// std::runtime_error unless its tokenizer.ggml.pre is qwen4.
std::unique_ptr<engine::TokenizerCodec> codec_of(const gguf::Reader& header);

}  // namespace ttiom::models::qwen4
