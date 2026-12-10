// SPDX-License-Identifier: Apache-2.0

// DeepSeek's replay = eager check over the Model-free one (test/dense/support/replay_compare.hpp): its role buffers
// and KV state as the probe.

#pragma once

#include <functional>
#include <span>
#include <vector>

#include "replay_compare.hpp"
#include "ttiom/dense/layer_stack.hpp"

namespace ttiom::test::dense {

// Runs steps (steps[0].start_pos == 0) twice: with testing::set_replay(stack, false), then true. After each
// 32-row step it reads every role buffer of testing::buffers(stack, 32) and extra(); after a longer (eager in
// both runs) step nothing; logits() of every step that asks; after the last step the KV state (kv_group,
// index_keys, their TILE copies, compressor_state). CHECKs byte equality, naming step, buffer and first differing
// element. Leaves replay on. Block parts add their stages' own buffers through extra.
void expect_replay_equals_eager(
    ttiom::dense::LayerStack&, std::span<const ttiom::dense::Step> steps, const std::function<Snapshot()>& extra = {});

// expect_replay_equals_eager's runs, returning the entries that differ instead of CHECKing them (a check shared by
// several cases; "extra <name>" for extra's entries); compare_replay's untraced, after_step and before_step.
std::vector<ReplayMismatch> replay_mismatches(
    ttiom::dense::LayerStack&,
    std::span<const ttiom::dense::Step> steps,
    const std::function<Snapshot()>& extra = {},
    ttiom::dense::EagerMode* untraced = nullptr,
    const std::function<void(bool replay, std::size_t i)>& after_step = {},
    const std::function<void(bool replay, std::size_t i)>& before_step = {});

}  // namespace ttiom::test::dense
