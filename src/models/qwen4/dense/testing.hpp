// SPDX-License-Identifier: Apache-2.0

// Qwen's program test seam (GR/STAGES' stage-test driver): a stage put into a built Program's slot by name. The slots,
// StageEnv and buffers themselves are Program's accessors.

#pragma once

#include <memory>
#include <string_view>

#include "models/qwen4/dense/program.hpp"

namespace ttiom::models::qwen4::testing {

// Puts `stage` into the named slot of a built program (Slots' member names); std::invalid_argument for an unknown name
// or a slot of another interface.
void set_slot(Program&, std::string_view name, std::unique_ptr<Stage> stage);
void set_slot(Program&, std::string_view name, std::unique_ptr<EngramStage> stage);
void set_slot(Program&, std::string_view name, std::unique_ptr<dense::RouterStage> stage);
void set_slot(Program&, std::string_view name, std::unique_ptr<dense::HeadStage> stage);

}  // namespace ttiom::models::qwen4::testing
