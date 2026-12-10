// SPDX-License-Identifier: Apache-2.0
//
// DeepSeek's Session state for the plans over several Sessions (test/dense/support/session_plan.hpp, included): a
// Session's state rows as a Snapshot, compared bitwise. Shared by dense_stack's sessions cases and the model runs.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "replay_check.hpp"
#include "session_plan.hpp"
#include "ttiom/dense/layer_stack.hpp"

namespace ttiom::test::dense {

// Session `slot`'s state rows at `position`, the rows it wrote that later steps read (docs/architecture.md § 8.2.2),
// over every layer: "ring L<l>" its small-ring slots of its last min(position, 128) positions in position order; at a
// KV source, with n = ceil(position / ratio), "compressed L<l>" rows [0, n) of its region, "index_keys L<l>" likewise,
// "tile_copy L<l>" the TILE copy's 32-row tiles wholly inside them (bf16 ROW_MAJOR), and at ratio 2 "compressor L<l>"
// its slots 2·slot, 2·slot + 1. Rows past them are stale by design (reset keeps rows).
Snapshot session_state(ttiom::dense::LayerStack&, int slot, std::int64_t position);
std::size_t bytes_of(const Snapshot&);

// CHECKs equal names and bytes, naming the entry and its first differing byte.
void expect_equal(const Snapshot& a, const Snapshot& b);

}  // namespace ttiom::test::dense
