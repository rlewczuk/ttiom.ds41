// SPDX-License-Identifier: Apache-2.0

// GDN's host tables (docs/MODELS.md § 6.5): the Backbone layer → GDN index mapping, the 32-row step's parts and the
// chunk shape's valid mask and history rows tables, as ops::gdn_step_table and ops::write_rows read them. Host only.

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "ttiom/dense/step.hpp"
#include "ttiom/ops/gdn_step.hpp"

namespace ttiom::models::qwen4 {

struct Qwen4Args;

inline constexpr int kGdnLayers = 30;

// Backbone layer → GDN index 0 … 29 (its rank among layer_types' "linear_attention"); std::invalid_argument for a
// QSA layer or a layer outside [0, layer_types.size()).
int gdn_index(const Qwen4Args&, int layer);

// The 32-row step's parts: each run of consecutive rows of one Session is one part {set = Session, first_row, rows,
// commit = rows}. Rows: step.tokens.size(); empty step.sessions = every row Session 0; no rows = no parts.
// std::invalid_argument if a Session's rows are not one run, or a Session is < 0 or >= sets.
std::vector<ops::GdnPart> gdn_parts(const dense::Step&, int sets);

// The chunk shape, one Session's chunk at set s with n valid rows of R. [history ‖ qkv] is [1,1,R + 3,8192] fp32
// ROW_MAJOR: rows 0 … 2 the set's history (positions start − 3 … start − 1, oldest first), row 3 + r the chunk's
// row r. Each fills a span (StepTables::host's vector) and throws std::invalid_argument for n outside [0, R], a set
// outside [0, N), or a span of the wrong size. n = 0 is the Runtime's 0-row warm-up chunk.
inline constexpr std::uint32_t kMaskOne = 0x3F80'0000;  // fp32 1.0f
// [R · 32]: the fp32 TILE [R, 32] (g's and β's layout) in TILE page order, kMaskOne on rows < n, 0 after.
void chunk_mask(int n, std::span<std::uint32_t> mask);
// [3N], src conv(L), dst [history ‖ qkv], row_offset 0: rows[3s + j] = j, else skip_row.
void history_read_rows(int set, std::span<std::uint32_t> rows);
// [R + 3], src [history ‖ qkv], dst conv(L), row_offset 3s: rows[n + j] = j, else skip_row (all of it for n = 0).
void history_handover_rows(int n, std::span<std::uint32_t> rows);

}  // namespace ttiom::models::qwen4
