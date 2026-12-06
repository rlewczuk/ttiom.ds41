// SPDX-License-Identifier: Apache-2.0
//
// The real-data checks of host_qwen4_testkit_golden, shared with host_qwen4_testkit, which runs them on the tiny set
// so their logic is tested before the real sets exist. doctest checks; test-local.

#pragma once

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <set>
#include <string>
#include <vector>

#include "qwen4/bounds.hpp"
#include "qwen4/ceiling_report.hpp"
#include "qwen4/golden.hpp"
#include "qwen4/selection.hpp"

namespace ttiom::test::qwen4::checks {

// The points a per-layer run compares at a layer and phase: the set's points there but the fed `in` and the input
// engram.ids (the ceiling report's own "Compared" rule, so each has a c).
inline std::vector<std::string> compared_points(const Golden& golden, int layer, bool decode) {
    std::vector<std::string> out;
    for (const std::string& p : golden.points(layer, decode)) {
        if (p != "in" && p != "engram.ids") {
            out.push_back(p);
        }
    }
    return out;
}

// One run of a selection against its set and the set's ceiling report:
// - every schedule starts at 0 or at an R of state_at and is contiguous up to the set's end;
// - per-layer: in and out held over the run's positions at its layers; for a schedule from R > 0, state/{R} at each
//   layer and, at its QSA layers, the kv rows [0, R); every compared point with a c and a finite bound, or reported
//   only;
// - free: the logits held on the report's prefill positions and every decode step, finite chained bounds.
inline void check_run(const Golden& golden, const CeilingReport& report, const Run& run) {
    CAPTURE(run.set);
    CAPTURE(name(run.mode));
    REQUIRE(golden.set() == run.set);
    std::int64_t from = golden.end();
    for (const Schedule& s : run.schedules) {
        CAPTURE(s.from_state);
        REQUIRE_FALSE(s.segments.empty());
        const auto& at = golden.state_at();
        CHECK((s.from_state == 0 || std::find(at.begin(), at.end(), s.from_state) != at.end()));
        CHECK(s.segments.front().begin == s.from_state);
        CHECK(s.segments.back().end == golden.end());
        for (std::size_t i = 1; i < s.segments.size(); ++i) {
            CHECK(s.segments[i].begin == s.segments[i - 1].end);
        }
        from = std::min(from, s.from_state);
    }
    if (run.mode == Mode::PerLayer) {
        for (int layer : run.layers) {
            CAPTURE(layer);
            CHECK(golden.holds(layer, "in", from, golden.end() - from));
            CHECK(golden.holds(layer, "out", from, golden.end() - from));
            const bool qsa = std::find(kQsaLayers.begin(), kQsaLayers.end(), layer) != kQsaLayers.end();
            for (const Schedule& s : run.schedules) {
                if (s.from_state == 0) {
                    continue;
                }
                // what a run from R restores: state/{R} at the layer (QSA: indexer.tail; GDN: gdn.state), and at a
                // QSA layer the kv rows [0, R)
                CAPTURE(s.from_state);
                CHECK_NOTHROW(golden.state(s.from_state, layer, qsa ? "indexer.tail" : "gdn.state"));
                if (qsa) {
                    CHECK(golden.holds(layer, "qsa.k", 0, s.from_state));
                    CHECK(golden.holds(layer, "qsa.v", 0, s.from_state));
                }
            }
            for (Phase phase : {Phase::Prefill, Phase::Decode}) {
                for (const std::string& point : compared_points(golden, layer, phase == Phase::Decode)) {
                    CAPTURE(name(phase));
                    CAPTURE(point);
                    try {
                        if (point == "router.picks" || point == "indexer.topk") {
                            CHECK(std::isfinite(untied_bound(report, phase, layer, point)));
                        } else {
                            const auto bound = point_bound(report, phase, layer, point);
                            CHECK((!bound || std::isfinite(*bound)));
                        }
                    } catch (const std::exception& e) {
                        FAIL_CHECK(e.what());
                    }
                }
            }
        }
        return;
    }
    for (Phase phase : {Phase::Prefill, Phase::Decode}) {
        CAPTURE(name(phase));
        const auto logits = report.logits(Mode::Free, phase);
        REQUIRE(logits);
        CHECK_FALSE(logits->positions.empty());
        for (std::int64_t p : logits->positions) {
            CAPTURE(p);
            CHECK(golden.holds(kTop, "logits", p, 1));
        }
        const ChainedBound bound = chained_bound(report, phase);
        CHECK(std::isfinite(bound.mean_kl));
        CHECK(std::isfinite(bound.top1_disagreement));
        CHECK(static_cast<std::int64_t>(bound.top1_positions.size()) == logits->confident);
    }
    CHECK(golden.holds(kTop, "logits", golden.n_tokens(), golden.n_decode()));
}

// QSA's selection is sparse from `from` on: each indexer.topk row's first `budget` entries are >= 0 and, divided by
// `block`, are exactly budget / block distinct blocks, fewer than the row's complete blocks (p + 1) / block.
inline void check_sparse_topk(const Golden& golden, int layer, std::int64_t from, int budget, int block) {
    CAPTURE(layer);
    REQUIRE(golden.holds(layer, "indexer.topk", from, golden.end() - from));
    for (std::int64_t p = from; p < golden.end(); ++p) {
        CAPTURE(p);
        const auto rows = golden.index_rows(layer, "indexer.topk", p, 1);
        const auto row = rows.row(0);
        REQUIRE(static_cast<std::int64_t>(row.size()) >= budget);
        std::set<std::int64_t> blocks;
        bool all_set = true;
        for (std::int64_t i = 0; i < budget; ++i) {
            const std::int64_t v = row[static_cast<std::size_t>(i)];
            all_set = all_set && v >= 0;
            blocks.insert(v / block);
        }
        CHECK(all_set);
        CHECK(static_cast<std::int64_t>(blocks.size()) == budget / block);
        CHECK(budget / block < (p + 1) / block);
    }
}

}  // namespace ttiom::test::qwen4::checks
