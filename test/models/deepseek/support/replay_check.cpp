// SPDX-License-Identifier: Apache-2.0

#include "replay_check.hpp"

#include <doctest/doctest.h>

#include <format>
#include <string>
#include <utility>

#include "dense/buffers.hpp"
#include "models/deepseek/dense/kv_state.hpp"
#include "models/deepseek/dense/testing.hpp"

namespace ttiom::test::dense {

namespace {

namespace testing = ttiom::models::deepseek::testing;

constexpr int kDecodeRows = 32;

ReplayProbe probe(ttiom::dense::LayerStack& stack, const std::function<Snapshot()>& extra) {
    return {
        .after_rows32 =
            [&stack, &extra] {
                ReplayEntries out;
                ttiom::dense::Buffers& b = testing::buffers(stack, kDecodeRows);
                for (const auto& [name, t] : {
                         std::pair<const char*, const ttnn::Tensor*>{"embed_rows", &b.embed_rows},
                         {"streams", &b.streams},
                         {"streams_mid", &b.streams_mid},
                         {"attn_in", &b.attn_in},
                         {"attn_out", &b.attn_out},
                         {"x", &b.x},
                         {"x_fp8", &b.x_fp8},
                         {"staging", &b.staging},
                         {"moe_out", &b.moe_out},
                         {"ffn_out", &b.ffn_out},
                     }) {
                    out.push_back(read_entry(name, *t));
                }
                if (extra) {
                    for (auto& [name, bytes] : extra()) {
                        out.push_back({.name = "extra " + name, .bytes = std::move(bytes), .element_bytes = 0});
                    }
                }
                return out;
            },
        .final_state =
            [&stack] {
                ReplayEntries out;
                ttiom::models::deepseek::KvState& kv = testing::kv_state(stack);
                for (std::size_t g = 0; g < kv.kv_group.size(); ++g) {
                    out.push_back(read_entry("kv_group " + std::to_string(g), kv.kv_group[g]));
                }
                for (const auto& [source, t] : kv.index_keys) {
                    out.push_back(read_entry("index_keys " + std::to_string(source), t));
                }
                for (const auto& [source, t] : kv.index_key_tiles) {
                    out.push_back(read_entry("index_key_tiles " + std::to_string(source), t));
                }
                for (const auto& [source, t] : kv.compressor_state) {
                    out.push_back(read_entry("compressor_state " + std::to_string(source), t));
                }
                return out;
            }};
}

}  // namespace

std::vector<ReplayMismatch> replay_mismatches(
    ttiom::dense::LayerStack& stack,
    std::span<const ttiom::dense::Step> steps,
    const std::function<Snapshot()>& extra,
    ttiom::dense::EagerMode* untraced,
    const std::function<void(bool, std::size_t)>& after_step,
    const std::function<void(bool, std::size_t)>& before_step) {
    return compare_replay(stack, steps, probe(stack, extra), untraced, after_step, before_step);
}

void expect_replay_equals_eager(
    ttiom::dense::LayerStack& stack,
    std::span<const ttiom::dense::Step> steps,
    const std::function<Snapshot()>& extra) {
    for (const ReplayMismatch& m : replay_mismatches(stack, steps, extra)) {
        INFO(std::format("step {}, {}", m.step, m.name));
        FAIL_CHECK("replayed differs from eager at " << m.where);
    }
}

}  // namespace ttiom::test::dense
