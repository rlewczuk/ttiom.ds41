// SPDX-License-Identifier: Apache-2.0

// Qwen's GDN stage (HF's Qwen4MoeTextGatedDeltaNet; docs/architecture.md § 11.1 rows 9–14) in the `gdn` slot: attn_x
// → attn_y for each linear_attention layer, on the Recurrent State and conv state of the Session's set in GdnState
// (gdn_state.hpp). Math, precision and scratch: arch § 11.1; the state: docs/MODELS.md § 6.5.

#pragma once

#include <cstdint>
#include <memory>

#include "models/qwen4/dense/stage.hpp"

namespace ttiom::models::qwen4 {

// The conv variant: which buffer qkv's projection reads and qkv's dtype (A: bf16 from attn_x; B: fp32 from attn_x32).
// z, a and b read attn_x in both.
enum class GdnVariant : std::uint8_t { A, B };

// The stage of env's program. At R 32 the 32-row shape on ops::gdn_step: its scratch and per-layer constants (the
// loaded GDN layers') are allocated here and its part table `gdn.parts` ([1,1,1,128] u32) added unless env's tables
// hold it already; tables writes gdn_step_table(gdn_parts(step, sets)) and throws gdn_parts' std::invalid_argument.
// Without a GdnState in env.state (a recipe of no GDN layer) it allocates nothing, adds no table, and its run throws
// std::logic_error. At any other R: the chunk shape's placeholder (missing_stage("gdn", "GDN/CHUNK")).
std::unique_ptr<Stage> make_gdn(StageEnv&, GdnVariant = GdnVariant::A);

}  // namespace ttiom::models::qwen4
