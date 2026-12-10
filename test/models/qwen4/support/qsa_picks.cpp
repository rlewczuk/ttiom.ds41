// SPDX-License-Identifier: Apache-2.0

#include "qsa_picks.hpp"

#include <algorithm>
#include <set>
#include <stdexcept>
#include <string>

namespace ttiom::test::qwen4 {

std::vector<std::int32_t> golden_block_picks(std::span<const std::int64_t> row, std::uint32_t base) {
    if (row.size() != static_cast<std::size_t>(kBudget) + 3) {
        throw std::invalid_argument(
            "golden_block_picks: a row of " + std::to_string(row.size()) + " entries, not " +
            std::to_string(kBudget + 3));
    }
    std::vector<std::int32_t> out(static_cast<std::size_t>(kQsaPicks), -1);
    std::set<std::int64_t> seen;
    std::size_t n = 0;
    bool ended = false;
    for (std::size_t i = 0; i < static_cast<std::size_t>(kBudget); i += kBlock) {
        const std::int64_t first = row[i];
        if (first < 0) {
            ended = true;
            if (std::any_of(
                    row.begin() + static_cast<std::ptrdiff_t>(i),
                    row.begin() + static_cast<std::ptrdiff_t>(i + kBlock),
                    [](std::int64_t e) { return e >= 0; })) {
                throw std::invalid_argument(
                    "golden_block_picks: entries " + std::to_string(i) + "… are not one block's positions");
            }
            continue;
        }
        const std::int64_t b = first / kBlock;
        bool run = !ended && first % kBlock == 0;
        for (std::size_t j = 1; j < static_cast<std::size_t>(kBlock) && run; ++j) {
            run = row[i + j] == first + static_cast<std::int64_t>(j);
        }
        if (!run) {
            throw std::invalid_argument(
                "golden_block_picks: entries " + std::to_string(i) + "… are not one block's positions in order" +
                (ended ? " (after a −1)" : ""));
        }
        if (!seen.insert(b).second) {
            throw std::invalid_argument("golden_block_picks: block " + std::to_string(b) + " twice");
        }
        out[n++] = static_cast<std::int32_t>(b + base);
    }
    return out;
}

std::vector<std::int32_t> golden_picks(
    const Golden& g, int layer, std::span<const std::int64_t> positions, std::span<const int> sets, std::int64_t S) {
    if (!sets.empty() && sets.size() != positions.size()) {
        throw std::invalid_argument(
            "golden_picks: " + std::to_string(sets.size()) + " sets for " + std::to_string(positions.size()) +
            " positions");
    }
    std::vector<std::int32_t> out;
    out.reserve(positions.size() * static_cast<std::size_t>(kQsaPicks));
    for (std::size_t r = 0; r < positions.size(); ++r) {
        const HostTensor<std::int64_t> row = g.index_rows(layer, "indexer.topk", positions[r], 1);
        const std::int64_t u = sets.empty() ? 0 : sets[r];
        const std::vector<std::int32_t> picks = golden_block_picks(row.data, static_cast<std::uint32_t>(u * S / 4));
        out.insert(out.end(), picks.begin(), picks.end());
    }
    return out;
}

}  // namespace ttiom::test::qwen4
