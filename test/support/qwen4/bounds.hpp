// SPDX-License-Identifier: Apache-2.0
//
// Qwen's device bounds (docs/REFDATA.md § Qwen golden data › Device bounds (Qwen)): REFDATA § Device bounds' form
// with the ceiling report's number c in REF's place, c being the number of the same set, mode, phase (decode: the
// worst step), layer and point. No test relaxes a bound; the user sets them from QWEN-STACK's reports.
// Include as "qwen4/bounds.hpp".

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "dense/metrics.hpp"
#include "qwen4/ceiling_report.hpp"

namespace ttiom::test::qwen4 {

// per-layer rel L2 of `mid` and `out`: max(kOutFloor, kPointFactor c); of every other float point: max(kPointFloor,
// kPointFactor c).
inline constexpr double kOutFloor = 8.8e-2;
inline constexpr double kPointFloor = 5e-2;
inline constexpr double kPointFactor = 4;
// The own router.picks' and indexer.topk's untied rows: max(kUntiedFloor, kUntiedFactor × c's untied fraction).
inline constexpr double kUntiedFloor = 0.01;
inline constexpr double kUntiedFactor = 2;
// Chained (free): mean KL ≤ max(kKlFloor, kChainedFactor c), top-1 disagreement on the confident positions
// ≤ max(kTop1Floor, kChainedFactor c).
inline constexpr double kKlFloor = 0.05;
inline constexpr double kTop1Floor = 0.15;
inline constexpr double kChainedFactor = 2;
// A position is confident when the Teacher's margin (report `margin`) is over this, in nats.
inline constexpr double kConfidentMargin = 1.0;
// Reported against golden, never bounded (MXFP4 is not in the ceiling; QWEN-STACK/MOE bounds them).
inline constexpr std::array<std::string_view, 2> kReportedOnly = {"routed.out", "ffn.y"};

// A per-layer float point's rel L2 bound; nullopt for reported-only points. A NaN c gives NaN, an infinite c inf.
std::optional<double> point_bound(std::string_view point, double c);
// The untied-rows fraction bound of a set point; 0 rows: the floor.
double untied_bound(const dense::SetStats& c);

// The chained bounds of one set and phase. mean_kl is over every position; top1_disagreement over top1_positions,
// the positions whose report margin > kConfidentMargin (the ones c was scored on). With no confident position in
// the report the top-1 bound is the floor alone.
struct ChainedBound {
    double mean_kl, top1_disagreement;
    std::vector<std::int64_t> top1_positions;
};
ChainedBound chained_bound(const CeilingLogits& c);
// The chained mean-KL bound with real MXFP4 Routed Experts, which c lacks: max(kKlFloor, kChainedFactor max(c, h)),
// h the same Coded Pack's host reference (007-QWEN4-35B/QWEN-STACK/FREE-KL-GAP); a NaN c or h gives NaN.
double free_kl_bound(double c, double h);

// The same with c from the report: point_bound and untied_bound from `per-layer` (Decode: decode_max,
// sets_decode_max), chained_bound from `free`. A missing c throws std::runtime_error naming the set, mode, phase,
// layer and point; point_bound returns nullopt for a reported-only point before it looks.
std::optional<double> point_bound(const CeilingReport& report, Phase phase, int layer, std::string_view point);
double untied_bound(const CeilingReport& report, Phase phase, int layer, std::string_view point);
ChainedBound chained_bound(const CeilingReport& report, Phase phase);

// "<what>: rel_l2 %.3e max_abs %.3e pcc %.6f | ceiling rel_l2 %.3e max_abs %.3e | bound %.3e", with "ceiling —"
// without c and "reported only" without a bound: a device test prints it for every point it compares.
std::string report_line(
    std::string_view what,
    const dense::Metrics& device,
    const std::optional<CeilingPoint>& c,
    std::optional<double> bound);

}  // namespace ttiom::test::qwen4
