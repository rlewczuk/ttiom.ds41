// SPDX-License-Identifier: Apache-2.0

// Qwen's GDN stage (HF's Qwen4MoeTextGatedDeltaNet; docs/architecture.md § 11.1 rows 9–14) in the `gdn` slot: attn_x
// → attn_y for each linear_attention layer, on the Recurrent State and conv state of the Session's set in GdnState
// (gdn_state.hpp). Math, precision and scratch: arch § 11.1; the state: docs/MODELS.md § 6.5.

#pragma once

#include <cstdint>
#include <memory>

#include "models/qwen4/dense/stage.hpp"
#include "ttnn_compat/chunk_gated_delta_rule.hpp"

namespace ttiom::models::qwen4 {

// The conv variant: which buffer qkv's projection reads and qkv's dtype (A: bf16 from attn_x; B: fp32 from attn_x32).
// z, a and b read attn_x in both.
enum class GdnVariant : std::uint8_t { A, B };

// The chunk shape's two pinned choices for ttnn::transformer::chunk_gated_delta_rule (arch § 11.4: never the op's
// own pick); the 32-row shape ignores them. GDN/BREADTH chose them: the fused config, whose o and final state equal
// the phased config's (the bit-exact reference) bit for bit on every breadth chunk run (s1 at R 512 and 1,024, l1's
// 30 layers at R 2,048, both conv variants), and forward substitution, which met every bound. Variant A is the
// default: it met every bound of the breadth (arch § 11.1 rows 10 and 12).
struct GdnChunkOptions {
    ttnn::transformer::ChunkGdnProgramConfig config = ttnn::transformer::ChunkGdnFusedProgramConfig{};
    ttnn::transformer::ChunkGdnWyInverse wy_inverse = ttnn::transformer::ChunkGdnWyInverse::FORWARD_SUBSTITUTION;
};

// The stage of env's program; its scratch and per-layer constants (the loaded GDN layers') are allocated here, and
// its step tables added unless env's tables hold them already. At R 32 the 32-row shape on ops::gdn_step, with the
// part table `gdn.parts` ([1,1,1,128] u32); tables writes gdn_step_table(gdn_parts(step, sets)) and throws
// gdn_parts' std::invalid_argument. At any other R (a multiple of 32) the chunk shape on chunk_gated_delta_rule: one
// Session's chunk per call, with the valid mask `gdn.mask` ([1,1,R/32,1024] u32, chunk_mask) and the history rows
// tables `gdn.history_in` ([3N]) and `gdn.history_out` ([R + 3]); tables throws std::invalid_argument for a step of
// rows of more than one Session. Without a GdnState in env.state (a recipe of no GDN layer) it allocates nothing, adds
// no table, and its run throws std::logic_error. std::invalid_argument, before anything is allocated, for
// wy_inverse AUTO or the mono config (it refuses flat q/k/v).
std::unique_ptr<Stage> make_gdn(StageEnv&, GdnVariant = GdnVariant::A, GdnChunkOptions = {});

}  // namespace ttiom::models::qwen4
