// SPDX-License-Identifier: Apache-2.0

// DeepSeek-V4.1-Flash's Model (docs/MODELS.md § 6.1).

#pragma once

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "ttiom/engine/codec.hpp"
#include "ttiom/engine/model.hpp"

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
    std::unique_ptr<engine::Codec> open_codec(const ModelDir& dir) const override;
    std::vector<std::int32_t> end_ids(const engine::Codec& codec) const override;
    const engine::FakeCodec& fake_codec() const override { return fake_; }
    std::unique_ptr<ttiom::engram::HashPolicy> engram_policy(const ModelDir& dir) const override;
    const KvSources& kv_sources() const { return kv_sources_; }  // for its kv_policy and its recipe's check

private:
    engine::ModelLimits limits_;
    engine::ModelConstants constants_;
    std::vector<engine::HardwareRow> rows_;
    KvSources kv_sources_;
    engine::FakeCodec fake_;
};

const Model& model();

}  // namespace ttiom::models::deepseek
