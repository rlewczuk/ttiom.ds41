// SPDX-License-Identifier: Apache-2.0

// All of Qwen's 10,240 Routed Experts Hot under the default policy (007-QWEN4-35B/QWEN-STACK/MOE/MODEL): the MoE test
// kit at GR's shape().moe (a host-only Recipe of $TTIOM_QWEN4_MODEL_DIR, no dense weights loaded) with the MXFP4 Host
// Form, MoeOptions{} (not forced), cache.budget_mib "auto" and the uniform Usage Profile (40 × 256 at k 8). After the
// initial load every (layer, expert) has an Expert Cache slot, and s1's chunk-schedule calls (the 96-row Chunk at R
// 512, 8 Decode steps) with golden ffn.x, router.picks and router.weights at all 40 layers give hot_picks =
// routed_picks, host_picks = offline_picks = 0. Prints the largest S_l, the scan bytes, the initial load time and, per
// decode step, the Hot pick table (L2) writes and bytes (docs/architecture.md § 3.7 row L2: mask 2·S_l B, weights
// 4,096·S_l B).

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <vector>

#include <tt-metalium/bfloat16.hpp>

#include "act_quant.hpp"
#include "direct_call.hpp"
#include "models/qwen4/dense/recipe.hpp"
#include "models/qwen4/model.hpp"
#include "moe_stack.hpp"
#include "qwen4/golden.hpp"
#include "qwen4/selection.hpp"
#include "temp_dir.hpp"
#include "test_paths.hpp"
#include "ttiom/devexp/hot_expert_ffn.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/perf/breakdown.hpp"

namespace {

namespace moe = ttiom::test::moe;
namespace devexp = ttiom::test::devexp;
namespace q = ttiom::models::qwen4;
namespace t = ttiom::test::qwen4;
using ttiom::MoeStep;
using ttiom::dense::Mode;
using Call = ttiom::test::moe::DirectCall;
using Clock = std::chrono::steady_clock;

constexpr int kDecodeR = 32;
constexpr int kChunkR = 512;

double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

const ttiom::ModelDir& model_dir() {
    static const ttiom::ModelDir dir =
        ttiom::ModelDir::open(ttiom::test::require_path("TTIOM_QWEN4_MODEL_DIR"), q::model().files());
    return dir;
}

// GR's shape().moe from a Recipe made on the host only (check_args included; no load).
const ttiom::moe::MoeShape& shape() {
    static const ttiom::moe::MoeShape s = q::Recipe(model_dir(), ttiom::dense::Config{}, q::Precision{}).shape().moe;
    return s;
}

Call read_call(const t::Golden& g, int layer, Mode mode, int R, int first, int rows) {
    Call c{.what = "s1 @" + std::to_string(first), .mode = mode, .R = R, .first = first, .rows = rows};
    c.tokens.assign(g.tokens().begin() + first, g.tokens().begin() + first + rows);
    const std::vector<float> x = g.rows(layer, "ffn.x", first, rows).data;
    c.x.resize(x.size());
    c.x_bf16.resize(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        const std::uint16_t b = devexp::float_to_bf16(x[i]);
        c.x_bf16[i] = std::bit_cast<bfloat16>(b);
        c.x[i] = devexp::bf16_to_float(b);
    }
    const std::vector<std::int64_t> picks = g.index_rows(layer, "router.picks", first, rows).data;
    c.picks.assign(picks.begin(), picks.end());
    c.weights = g.rows(layer, "router.weights", first, rows).data;
    REQUIRE(c.picks.size() == static_cast<std::size_t>(rows) * static_cast<std::size_t>(shape().k));
    return c;
}

}  // namespace

TEST_SUITE("model") {
    TEST_CASE("all Hot: every (layer, expert) in the Expert Cache under the default policy; s1 all Hot at 40 layers") {
        const auto t0 = Clock::now();
        const ttiom::moe::MoeShape& s = shape();
        REQUIRE(s.layers == 40);
        REQUIRE(s.experts == 256);
        REQUIRE(s.k == 8);

        // s1's chunk schedule (qwen4-fast): the Chunk, then the decode steps, every layer.
        const t::Golden g = t::Golden::open("s1");
        const t::Schedule& schedule = t::qwen4_fast().runs.front().schedules.front();
        REQUIRE(t::qwen4_fast().runs.front().set == "s1");
        std::vector<t::PlannedStep> steps = schedule.steps(kChunkR);
        REQUIRE(steps.front().shape == t::Shape::Chunk);
        std::vector<std::vector<Call>> calls(steps.size());  // [step][layer]
        for (std::size_t i = 0; i < steps.size(); ++i) {
            const t::PlannedStep& p = steps[i];
            const bool chunk = p.shape == t::Shape::Chunk;
            for (int l = 0; l < s.layers; ++l) {
                calls[i].push_back(read_call(
                    g,
                    l,
                    chunk ? Mode::Prefill : Mode::Decode,
                    chunk ? kChunkR : kDecodeR,
                    static_cast<int>(p.start),
                    static_cast<int>(p.rows)));
            }
        }

        moe::DirectCalls& direct = moe::direct_calls(s.dim, s.k, {kDecodeR, kChunkR});  // before the Expert Cache
        const ttiom::test::TempDir tmp;
        moe::MoeStepOptions o;
        o.placement.profile.shipped =
            moe::write_uniform_profile(tmp.path("MOE-MODEL-uniform.profile"), s.layers, s.experts, s.k);
        ttiom::perf::Breakdown breakdown;
        o.moe.breakdown = &breakdown;
        auto k = moe::kit_or_skip(model_dir(), {.shape = s, .kind = ttiom::host::FormKind::mxfp4}, o);
        MoeStep& m = k->step();
        m.prepare(moe::direct_context(model_dir(), kDecodeR, kChunkR, "qwen4_moe_all_hot"));
        const auto t1 = Clock::now();
        m.load_initial_experts(true);
        const double load = seconds_since(t1);

        int s_max = 0;
        std::size_t missing = 0;
        std::vector<int> slots(static_cast<std::size_t>(s.layers));
        for (int l = 0; l < s.layers; ++l) {
            slots[static_cast<std::size_t>(l)] = m.cache().slots(l).count;
            s_max = std::max(s_max, slots[static_cast<std::size_t>(l)]);
            for (int e = 0; e < s.experts; ++e) {
                missing += m.cache().slot(l, e) >= 0 ? 0 : 1;
            }
        }
        std::clog << "qwen4_moe_all_hot: largest S_l " << s_max << ", least "
                  << *std::min_element(slots.begin(), slots.end()) << "; scan bytes at S_max "
                  << ttiom::HotExpertFfn::scan_bytes(s, s_max) << " B; initial load " << load << " s; " << missing
                  << " (layer, expert) without a slot (bound 0)\n";
        REQUIRE(missing == 0);

        const ttiom::MoeCounters before = m.counters();
        std::uint64_t picks = 0;
        for (std::size_t i = 0; i < steps.size(); ++i) {
            const ttiom::dense::Step step = calls[i].front().step();
            std::uint64_t writes = 0, full = 0, bytes_max = 0;
            m.begin(step);
            for (int l = 0; l < s.layers; ++l) {
                const Call& c = calls[i][static_cast<std::size_t>(l)];
                const auto w0 = breakdown.totals().class_writes[static_cast<std::size_t>(ttiom::perf::Write::l2)];
                (void)direct.run_layer(m, l, c, step);
                const auto w = breakdown.totals().class_writes[static_cast<std::size_t>(ttiom::perf::Write::l2)] - w0;
                const auto S = static_cast<std::uint64_t>(slots[static_cast<std::size_t>(l)]);
                writes += w;
                full += w == 2 ? 1 : 0;
                // 2 writes: mask and weights; 1: either, at most the weights' bytes.
                bytes_max += w == 2 ? (2 + 4096) * S : w == 1 ? 4096 * S : 0;
                picks += c.picks.size();
            }
            m.end(step);
            if (step.mode == Mode::Prefill) {
                m.end_prompt(0);
            } else {
                std::clog << "qwen4_moe_all_hot decode step at " << step.start_pos << ": L2 writes " << writes << " ("
                          << full << " layers with mask and weights), bytes " << bytes_max
                          << (full * 2 == writes ? "" : " (at most)") << "\n";
            }
        }
        const ttiom::MoeCounters after = m.counters();
        const std::uint64_t routed = after.routed_picks - before.routed_picks, hot = after.hot_picks - before.hot_picks,
                            host = after.host_picks - before.host_picks,
                            offline = after.offline_picks - before.offline_picks;
        std::clog << "qwen4_moe_all_hot: routed " << routed << ", Hot " << hot << ", Host " << host << ", Offline "
                  << offline << " picks; " << seconds_since(t0) << " s\n";
        CHECK(routed == picks);
        CHECK(hot == routed);
        CHECK(host == 0);
        CHECK(offline == 0);
    }
}
