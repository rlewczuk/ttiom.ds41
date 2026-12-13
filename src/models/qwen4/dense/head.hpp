// SPDX-License-Identifier: Apache-2.0

// Qwen's final mix and head in segment H (GR's spec § GR stages, final mix and head; docs/architecture.md § 11.1 rows
// 33, 34): the final mix is a GR read without inject on hyper_connection_mixer.* (no final norm follows, untied
// lm_head), the head lm_head [248,320 ← 2,048] in the Pack's DRAM-sharded chunks into fp32 logits at 32 rows, then
// the argmax of the step's head row. Both run at kTopLayer, so their points are top points.

#pragma once

#include <memory>

#include "models/qwen4/dense/stage.hpp"

namespace ttiom::models::qwen4 {

// streams → attn_x32 (point final.x) and attn_x over R rows, on `share`'s scratch (a GR read of the same program).
std::unique_ptr<Stage> make_final_mix(StageEnv&, const Stage* share);

// At R 32 the matmul reads attn_x; at a chunk the head row (GR's head_row table) moves into row 0 of a 32-row path
// first. The matmul writes persistent fp32 TILE logits; H reads only the head row out of them (ops::read_tile_rows)
// and argmaxes it. Points logits (on the TILE logits: [rows, vocab] at R 32, the head row at a chunk) and argmax ([1]
// u32). The host part is dense::HeadReadback: at R 32 over logits_rm, which logits() and sample() fill from the TILE
// logits outside H, once per step and only when the step reads logit rows or the rows argmax; at a chunk over the
// head row H read. Without the top (RecipeOptions::top false) the head allocates nothing and every method throws
// std::logic_error naming lm_head.weight and the top.
std::unique_ptr<dense::HeadStage> make_head(StageEnv&);

}  // namespace ttiom::models::qwen4
