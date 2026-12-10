// SPDX-License-Identifier: Apache-2.0

// TRACE's replay = eager check, Model-free: what a Model reads after a step comes from its ReplayProbe (DeepSeek's
// wrappers are test/models/deepseek/support/replay_check.hpp).

#pragma once

#include <cstddef>
#include <functional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <ttnn/tensor/tensor.hpp>

#include "ttiom/dense/layer_stack.hpp"

namespace ttiom::dense {
class EagerMode;
}

namespace ttiom::test::dense {

using Snapshot = std::vector<std::pair<std::string, std::vector<std::byte>>>;  // (name, raw bytes)

// The device tensor's pages, read back raw on CQ0 (bytes as stored, TILE or ROW_MAJOR).
std::vector<std::byte> raw_bytes(const ttnn::Tensor&);

struct ReplayEntry {
    std::string name;
    std::vector<std::byte> bytes;
    std::size_t element_bytes;  // 0: unknown (the mismatch is given as a byte)
};
using ReplayEntries = std::vector<ReplayEntry>;
ReplayEntry read_entry(std::string name, const ttnn::Tensor&);  // raw_bytes, the tensor's element size

// What the check reads besides the logits. Either may be empty.
struct ReplayProbe {
    std::function<ReplayEntries()> after_rows32;  // after each step of at most 32 rows (replayed in the traced run)
    std::function<ReplayEntries()> final_state;   // after the last step, after its logits
};

// One entry that differs between the runs: the step's index, the entry's name, and where its bytes first differ.
struct ReplayMismatch {
    std::size_t step;
    std::string name;
    std::string where;
};

// Runs steps (steps[0].start_pos == 0) twice: with dense::testing::set_replay(stack, false), then true. After step i
// it reads probe.after_rows32() (steps of at most 32 rows), then "logits" (steps that ask for them), then, after the
// last step, probe.final_state(); returns the entries whose bytes differ. REQUIREs the same entries in both runs.
// Leaves replay on. With `untraced`, the untraced run runs under it as the stack's eager mode (testing::set_eager,
// unset after it); after_step(replay, i) runs after step i of each run, before the reads; before_step(replay, i)
// before step i of each run (e.g. a reset(session)).
std::vector<ReplayMismatch> compare_replay(
    ttiom::dense::LayerStack&,
    std::span<const ttiom::dense::Step> steps,
    const ReplayProbe& probe,
    ttiom::dense::EagerMode* untraced = nullptr,
    const std::function<void(bool replay, std::size_t i)>& after_step = {},
    const std::function<void(bool replay, std::size_t i)>& before_step = {});

}  // namespace ttiom::test::dense
