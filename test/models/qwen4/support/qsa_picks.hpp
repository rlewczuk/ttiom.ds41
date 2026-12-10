// SPDX-License-Identifier: Apache-2.0

// QSA's golden-picks conversion (QSA/STAGE): golden indexer.topk rows ([2051] I32: 2,048 position entries of the top
// ≤ 512 blocks in HF's order, then 3 tail entries, −1 for none) → the stage's picks, absolute block ids as
// ops::qsa_index_list reads them. For the driver's index_overrides (the golden picks fed to the list), and BREADTH's
// and KV-POLICY's cases.

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "qwen4/golden.hpp"

namespace ttiom::test::qwen4 {

// The stage's picks width: 512 blocks.
inline constexpr int kQsaPicks = kBudget / kBlock;

// One row: the blocks of the entries ≥ 0 among the first kBudget (runs of kBlock positions 4b … 4b + 3, each run
// giving b), in golden's order, each + base, then −1 (skip_row as int32) to kQsaPicks lanes. std::invalid_argument
// for a row not kBudget + 3 wide, an entry run that is not one block's positions in order, a block twice, or an
// entry ≥ 0 after the first −1.
std::vector<std::int32_t> golden_block_picks(std::span<const std::int64_t> topk_row, std::uint32_t base);

// Rows of a step: golden indexer.topk of `layer` at each position, row r with base sets[r] · S/4 (sets empty: all
// set 0). [positions, kQsaPicks] row-major. std::invalid_argument for sets of another length than positions.
std::vector<std::int32_t> golden_picks(
    const Golden&, int layer, std::span<const std::int64_t> positions, std::span<const int> sets, std::int64_t S);

}  // namespace ttiom::test::qwen4
