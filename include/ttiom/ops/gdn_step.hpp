// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <span>

namespace ttiom::ops {

// gdn_step: one Gated DeltaNet layer's causal conv, q/k L2 norm and gated delta rule for the rows of a 32-row step,
// part by part. A part is the consecutive rows of one Session, read and written in that Session's state set.
inline constexpr int kGdnHeadDim = 128, kGdnTaps = 4, kGdnHistory = 3, kGdnRows = 32, kGdnMaxParts = 32;

struct GdnPart {
    std::uint32_t set;        // state set: Recurrent State block and conv history rows
    std::uint32_t first_row;  // first step row of the part
    std::uint32_t rows;       // 1 .. 32, consecutive positions of one Session
    std::uint32_t commit;     // 0 .. rows: state and history are written as they stand after this many rows (0: none)
};

// The state layouts, shared by gdn_step, the prefill path and the state's tiers (N state sets, H_k key heads, H_v
// value heads, C = (2·H_k + H_v)·128 conv channels in qkv's q ‖ k ‖ v order):
//
// clang-format off
// | Tensor     | Shape                 | Dtype   | Layout    | Meaning                                                    |
// |------------|-----------------------|---------|-----------|------------------------------------------------------------|
// | state      | [N, H_v, 128, 128]    | FLOAT32 | TILE      | block (n, h) is set n's S for value head h, K rows × V     |
// |            |                       |         |           | columns (HF's [B, HV, K, V]); DRAM interleaved, in place   |
// | conv_state | [1, 1, 3N, C]         | FLOAT32 | ROW_MAJOR | rows 3n … 3n + 2 are set n's last 3 conv inputs, oldest    |
// |            |                       |         |           | first; DRAM interleaved, in place                          |
// clang-format on
//
// A set named in no part keeps its state and history bit for bit.

// The part table tensor's 128 u32: entry i = u32 [4i, 4i + 4) = set, first_row, rows, commit of parts[i]; unused
// entries all 0. An empty span is valid (no row computed, no set touched). Throws std::invalid_argument, naming the
// part, for > 32 parts, rows 0 or > 32, a row range past row 32, overlapping parts, a repeated set, set >= sets
// (or sets <= 0), or commit > rows. The device reads the table as written: its values are not checked there, so
// only tables from this function are in contract.
std::array<std::uint32_t, 4 * kGdnMaxParts> gdn_step_table(std::span<const GdnPart> parts, int sets);

}  // namespace ttiom::ops
