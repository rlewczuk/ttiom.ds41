// SPDX-License-Identifier: Apache-2.0
//
// A set's ceiling report, <root>/reports/ceiling/<set>.json (docs/REFDATA.md § Qwen golden data › Ceiling report):
// the ceiling precision's gap to the fp32 Teacher per mode, phase, layer and point, which the device bounds take as c.
// Include as "qwen4/ceiling_report.hpp".

#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "dense/metrics.hpp"
#include "qwen4/golden.hpp"

namespace ttiom::test::qwen4 {

// per-layer: each layer fed the golden `in`, router.picks and indexer.topk; free: only the ids.
enum class Mode : std::uint8_t { PerLayer, Free };
// The report's names: "per-layer", "free".
std::string_view name(Mode mode);
enum class Phase : std::uint8_t { Prefill, Decode };
std::string_view name(Phase phase);

struct CeilingPoint {
    double rel_l2, max_abs;
};
// One logits entry; positions and margin aligned by index. top1 is top1_agreement over every position,
// confident_top1 the agreement over the `confident` positions whose margin > the report's confident_margin
// (NaN when there are none).
struct CeilingLogits {
    std::vector<std::int64_t> positions;
    std::vector<double> margin;
    double mean_kl, max_kl, top1;
    std::int64_t confident;
    double confident_top1;
};

// The strings "inf", "-inf" and "nan" are read as those values. Absent entries are nullopt.
class CeilingReport {
public:
    // Throws std::runtime_error when the report or its manifest is absent or malformed.
    static CeilingReport open(std::string_view set, const std::filesystem::path& root = refdata_qwen4_dir());

    const std::string& set() const { return set_; }
    // The ceiling precision (reports/ceiling/manifest.json's `ceiling`).
    const std::string& spec() const { return spec_; }

    // A float point at the prefill (decode_step nullopt) or a decode step; layer kTop for "top".
    std::optional<CeilingPoint> point(
        Mode mode, std::optional<int> decode_step, int layer, std::string_view point) const;
    // The decode step with the largest rel_l2 (NaN counts as the largest; the first on ties).
    std::optional<CeilingPoint> decode_max(Mode mode, int layer, std::string_view point) const;
    // A set point (router.picks, indexer.topk).
    std::optional<dense::SetStats> sets(
        Mode mode, std::optional<int> decode_step, int layer, std::string_view point) const;
    // The decode step with the largest untied / rows (0 rows: 0; the first on ties).
    std::optional<dense::SetStats> sets_decode_max(Mode mode, int layer, std::string_view point) const;
    // The prefill's logits, or Decode: the `decode` entry over every decode step's position.
    std::optional<CeilingLogits> logits(Mode mode, Phase phase) const;

private:
    CeilingReport() = default;
    const nlohmann::json* entry(Mode mode, const std::string& phase, int layer, std::string_view point) const;
    std::vector<std::string> decode_phases(Mode mode) const;

    std::string set_, spec_;
    nlohmann::json report_;
};

}  // namespace ttiom::test::qwen4
