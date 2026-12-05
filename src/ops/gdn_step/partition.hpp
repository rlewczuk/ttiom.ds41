// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <span>
#include <vector>

// The host planning of ttiom::ops::gdn_step. The kernels (kernels/reader.cpp) derive the strips and every core's
// units on the device with the same formulas; these are their host mirror, and the op's sizes.
namespace ttiom::ops::detail {

// A work unit: value head `head`'s V strip `strip` (columns strip·w … strip·w + w − 1, w = 128 / strips) of the
// table's part `part`, run over the part's rows in order.
struct GdnUnit {
    std::uint32_t part, head, strip;
};

// The table's parts: its entries up to the first with rows 0 (gdn_step_table's unused entries).
std::uint32_t gdn_parts(std::span<const std::uint32_t> table);

// Strips per value head for a table: the smallest S in {1, 2, 4} with S · Σrows · H_v >= (max rows) · cores, else 4
// (and 4 for an empty table). Enough units for the cores at short parts, whole heads where there are many rows.
std::uint32_t gdn_strips(std::span<const std::uint32_t> table, std::uint32_t value_heads, std::uint32_t cores);

// The units of `core`, in order. Units are ordered (part, head, strip), each weighing its part's rows; with P_u the
// weight before unit u and T the total, unit u is core floor(P_u · cores / T)'s. A core's units are contiguous and
// found per part by integer division.
std::vector<GdnUnit> gdn_units(
    std::span<const std::uint32_t> table, std::uint32_t value_heads, std::uint32_t cores, std::uint32_t core);

// The most units of one core for any table: ceil(128 · H_v / cores) (T <= 32 rows · 4 strips · H_v, every weight
// >= 1, and a core's weights span at most ceil(T / cores)).
std::uint32_t gdn_max_units(std::uint32_t value_heads, std::uint32_t cores);

}  // namespace ttiom::ops::detail
