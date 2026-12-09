// SPDX-License-Identifier: Apache-2.0

// Qwen's Engram term (HF's Qwen4MoeTextPLELayer): streams += gated value + its dilated conv, from the rows
// EngramHook::rows staged ([1,1,R,2048] bf16 ROW_MAJOR) and the Session's EngramHistory (engram_history.hpp), which
// the stage updates. Math, precision, scratch and taps: docs/architecture.md § 11.1 rows 3–5; the state:
// docs/MODELS.md § 6.12 item 3.

#pragma once

#include <memory>

#include "models/qwen4/dense/stage.hpp"

namespace ttiom::models::qwen4 {

// The stage of env's program. Without an EngramHistory in env.state (Recipe::load saw no Context::engram_layers, so
// no Engram weights either) it allocates nothing, adds no table, and its run throws std::logic_error. Otherwise its
// scratch is allocated here and its step tables (engram.tap<j>, engram.tap<j>.history for j 1..3,
// engram.history) added; tables throws std::invalid_argument for a Session outside the history's sets or a Session
// whose rows are not contiguous at consecutive positions.
std::unique_ptr<EngramStage> make_engram_add(StageEnv&);

}  // namespace ttiom::models::qwen4
