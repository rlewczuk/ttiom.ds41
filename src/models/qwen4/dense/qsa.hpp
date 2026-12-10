// SPDX-License-Identifier: Apache-2.0

// Qwen's QSA stage (HF's Qwen4MoeTextAttention and Qwen4MoeTextQSAIndexer; docs/architecture.md § 11.1 rows 15–25)
// in the `qsa` slot: attn_x → attn_y for each full_attention layer, on the K, V, pooled index keys and index-key
// tails of the Sessions' sets in QsaState (qsa_state.hpp). Projections, q/k norms, partial RoPE, the K/V writes, the
// indexer (pooling, tails, scores, top blocks), the index list, qsa_attention, the sigmoid output gate and o_proj.
// Every per-row value comes from a `qsa.*` step table (qsa_tables.hpp); run only enqueues. Precision: arch § 11.3.

#pragma once

#include <cstdint>
#include <memory>

#include "models/qwen4/dense/stage.hpp"

namespace ttiom::models::qwen4 {

struct Qwen4Args;

// The stage's own points between top-k and ops::qsa_index_list (golden holds neither): its picks, absolute block ids
// u·S/4 + b, [R, 512] u32 (0xFFFF'FFFF past a row's blocks; an override there is what the list reads); and, eager
// only, its scores [R, W] bf16 of the columns [floor32(kv_start), ceil32(kv_len)) of the step (block id kv_start's
// floor32 + column), −inf past each row's visible blocks. W changes between steps.
inline constexpr const char* kQsaOwnPicks = "indexer.own_picks";
inline constexpr const char* kQsaOwnScores = "indexer.own_scores";

// std::invalid_argument naming the field and its value unless num_attention_heads 16, num_key_value_heads 2,
// head_dim 256, indexer_n_heads 4, indexer_kv_heads 1, indexer_head_dim 128, indexer_compress_ratio 4,
// indexer_budget 2,048 (512 blocks), head_dim · partial_rotary_factor 64 and output_gate_type sigmoid, checked in
// that order. Host.
void check_qsa_args(const Qwen4Args&);

// The rows B of one indexer_score_dsa call at R rows over T pooled-key rows (QsaState's N·S/4 + 32): the largest
// multiple of 32 dividing R whose [B, T] bf16 score transient fits 64 MiB, 32 at least; the stage scores in R / B
// blocks. At S 131,072 and R 512: 512 at N 1, 256 at N 2. std::invalid_argument unless R is a positive multiple of 32
// and T positive. Host.
std::uint32_t qsa_score_rows(std::uint32_t R, std::uint64_t T);

// check_qsa_args first. Without a QsaState in env.state (a recipe of no QSA layer): a stage that allocates nothing,
// adds no table, and whose run throws std::logic_error. Otherwise the stage at env.R (a multiple of 32): its scratch,
// the loaded QSA layers' norm weights and its `qsa.*` step tables (unless env's tables hold them) are made here, and
// Qwen's cos/sin tables are shared by every stage of the device, S and θ (one copy serves both Programs). run(layer)
// of a GDN layer: std::logic_error naming it; tables throws qsa_tables' std::invalid_argument.
std::unique_ptr<Stage> make_qsa(StageEnv&);

}  // namespace ttiom::models::qwen4
