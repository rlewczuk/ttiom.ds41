// SPDX-License-Identifier: Apache-2.0

#include "ops/gdn_step/partition.hpp"

#include <algorithm>

#include "ttiom/ops/gdn_step.hpp"

namespace ttiom::ops::detail {

namespace {

std::uint64_t ceil_div(std::uint64_t a, std::uint64_t b) { return (a + b - 1) / b; }

}  // namespace

std::uint32_t gdn_parts(std::span<const std::uint32_t> table) {
    std::uint32_t n = 0;
    while (n < static_cast<std::uint32_t>(kGdnMaxParts) && table[(4 * n) + 2] != 0) {
        ++n;
    }
    return n;
}

std::uint32_t gdn_strips(std::span<const std::uint32_t> table, std::uint32_t value_heads, std::uint32_t cores) {
    const std::uint32_t parts = gdn_parts(table);
    std::uint64_t sum = 0;
    std::uint64_t most = 0;
    for (std::uint32_t p = 0; p < parts; ++p) {
        sum += table[(4 * p) + 2];
        most = std::max<std::uint64_t>(most, table[(4 * p) + 2]);
    }
    for (const std::uint32_t s : {1U, 2U}) {
        if (parts > 0 && s * sum * value_heads >= most * cores) {
            return s;
        }
    }
    return 4;
}

std::vector<GdnUnit> gdn_units(
    std::span<const std::uint32_t> table, std::uint32_t value_heads, std::uint32_t cores, std::uint32_t core) {
    const std::uint32_t parts = gdn_parts(table);
    const std::uint32_t strips = gdn_strips(table, value_heads, cores);
    const std::uint64_t per_part = std::uint64_t{value_heads} * strips;
    std::uint64_t total = 0;
    for (std::uint32_t p = 0; p < parts; ++p) {
        total += table[(4 * p) + 2] * per_part;
    }
    std::vector<GdnUnit> units;
    if (total == 0) {
        return units;
    }
    // core(u) = c iff lo <= P_u < hi
    const std::uint64_t lo = ceil_div(std::uint64_t{core} * total, cores);
    const std::uint64_t hi = ceil_div((std::uint64_t{core} + 1) * total, cores);
    std::uint64_t base = 0;
    for (std::uint32_t p = 0; p < parts; ++p) {
        const std::uint64_t rows = table[(4 * p) + 2];
        const std::uint64_t first = lo > base ? ceil_div(lo - base, rows) : 0;
        const std::uint64_t end = std::min(per_part, hi > base ? ceil_div(hi - base, rows) : 0);
        for (std::uint64_t k = first; k < end; ++k) {
            units.push_back({p, static_cast<std::uint32_t>(k / strips), static_cast<std::uint32_t>(k % strips)});
        }
        base += rows * per_part;
    }
    return units;
}

std::uint32_t gdn_max_units(std::uint32_t value_heads, std::uint32_t cores) {
    return static_cast<std::uint32_t>(ceil_div(std::uint64_t{128} * value_heads, cores));
}

}  // namespace ttiom::ops::detail
