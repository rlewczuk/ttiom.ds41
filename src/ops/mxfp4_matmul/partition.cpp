// SPDX-License-Identifier: Apache-2.0

#include "ops/mxfp4_matmul/partition.hpp"

#include <algorithm>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>

namespace ttiom::ops::detail {

std::uint32_t mxfp4_block_k(std::uint32_t kt, std::uint32_t mt) {
    if (kt == 0 || kt % 2 != 0 || mt == 0) {
        throw std::invalid_argument(
            "mxfp4_matmul: no K block for " + std::to_string(kt) + " K tiles, " + std::to_string(mt) + " x tile rows");
    }
    std::uint32_t even = 0;
    for (std::uint32_t kb = kt; kb >= 2; kb -= 2) {
        if (kt % kb != 0 || mt * kb > kMxfp4XBlockTiles) {
            continue;
        }
        if (kb % 8 == 0) {
            return kb;
        }
        even = std::max(even, kb);
    }
    if (even == 0) {
        throw std::invalid_argument(
            "mxfp4_matmul: no K block for " + std::to_string(kt) + " K tiles, " + std::to_string(mt) + " x tile rows");
    }
    return even;
}

Mxfp4Items mxfp4_items(std::uint32_t unit, std::uint32_t nt, std::uint32_t cores, std::uint32_t core) {
    const std::uint32_t first = (core + cores - ((unit * nt) % cores)) % cores;
    return {first, first < nt ? ((nt - 1 - first) / cores) + 1 : 0};
}

std::uint32_t mxfp4_max_items(std::uint32_t nt, std::uint32_t cores) { return (nt + cores - 1) / cores; }

Mxfp4Rect mxfp4_mcast_rect(std::span<const std::pair<std::uint32_t, std::uint32_t>> coords, std::uint32_t grid_y) {
    if (coords.empty()) {
        throw std::invalid_argument("mxfp4_matmul: no cores");
    }
    Mxfp4Rect r{std::numeric_limits<std::uint32_t>::max(), std::numeric_limits<std::uint32_t>::max(), 0, 0};
    const std::set<std::pair<std::uint32_t, std::uint32_t>> seen(coords.begin(), coords.end());
    for (const auto& [x, y] : coords) {
        r.x0 = std::min(r.x0, x);
        r.y0 = std::min(r.y0, y);
        r.x1 = std::max(r.x1, x);
        r.y1 = std::max(r.y1, y);
    }
    // Blackhole's worker columns skip virtual x 8 and 9 (not Tensix); a multicast over the bounding rectangle
    // reaches the Tensix cores in it, as tt-metal's own multicasts over logical core ranges do.
    if (seen.size() != coords.size() || r.y1 - r.y0 + 1 != grid_y) {
        throw std::invalid_argument("mxfp4_matmul: unexpected worker core coordinates");
    }
    return r;
}

namespace {

void require(bool ok, const std::string& what) {
    if (!ok) {
        throw std::invalid_argument("mxfp4_matmul: " + what);
    }
}

std::string shape_str(const Mxfp4Shape& s) {
    return "[" + std::to_string(s[0]) + ", " + std::to_string(s[1]) + ", " + std::to_string(s[2]) + ", " +
           std::to_string(s[3]) + "]";
}

}  // namespace

void mxfp4_check_shapes(
    bool grouped, const Mxfp4Shape& xs, const Mxfp4Shape& ws, const Mxfp4Shape& ss, const Mxfp4Shape& os) {
    constexpr std::uint32_t kTile = 32, kPageWords = 272;
    const std::uint32_t slots = ws[1], k = xs[3], n_out = os[3];
    require(slots >= 1 && ws[3] == kPageWords, "w " + shape_str(ws) + " is not [1, S, P, 272] with S >= 1");
    require(ss[1] == 1 && ss[2] == 1 && ss[3] >= 1, "select " + shape_str(ss) + " is not [1, 1, 1, len]");
    require(k > 0 && k % 64 == 0, "x " + shape_str(xs) + ": K = " + std::to_string(k) + " is not a multiple of 64");
    require(
        n_out > 0 && n_out % kTile == 0,
        "out " + shape_str(os) + ": N = " + std::to_string(n_out) + " is not a multiple of 32");
    if (grouped) {
        const std::uint32_t groups = ss[3], mg = xs[2];
        require(mg == 32 || mg == 64 || mg == 128, "x " + shape_str(xs) + ": Mg is not 32, 64 or 128");
        // A shared x [1, 1, 32, K]: every group reads the same rows (at n = 1 it is also the copied form).
        const bool shared = xs[1] == 1 && mg == kTile;
        require(
            xs[1] == groups || shared,
            "x " + shape_str(xs) + " has not select's " + std::to_string(groups) +
                " groups, nor is it a shared [1, 1, 32, K]");
        require(
            os[1] == groups && os[2] == mg, "out " + shape_str(os) + " is not [1, n, Mg, N] for x " + shape_str(xs));
    } else {
        require(ss[3] == slots, "select " + shape_str(ss) + " is not [1, 1, 1, S] for w " + shape_str(ws));
        require(xs[2] == kTile, "x " + shape_str(xs) + " has not 32 rows");
        require(xs[1] == 1 || xs[1] == slots, "x " + shape_str(xs) + " is neither [1, 1, 32, K] nor [1, S, 32, K]");
        require(os[1] == slots && os[2] == kTile, "out " + shape_str(os) + " is not [1, S, 32, N]");
    }
    require(
        std::uint64_t{ws[2]} * 2048 == std::uint64_t{n_out} * k,
        "w " + shape_str(ws) + " has " + std::to_string(ws[2]) +
            " pages a slot, not N·K / 2048 = " + std::to_string(std::uint64_t{n_out} * k / 2048) + " for x's K " +
            std::to_string(k) + " and out's N " + std::to_string(n_out));
}

std::vector<std::uint32_t> mxfp4_scan_units(std::span<const std::uint16_t> mask) {
    std::vector<std::uint32_t> units;
    for (std::uint32_t s = 0; s < mask.size(); ++s) {
        if ((mask[s] & 0x7FFFU) != 0) {
            units.push_back(s);
        }
    }
    return units;
}

std::vector<std::uint32_t> mxfp4_grouped_units(std::span<const std::uint16_t> indices) {
    std::vector<std::uint32_t> units;
    for (std::uint32_t g = 0; g < indices.size(); ++g) {
        if (indices[g] != kMxfp4Pad) {
            units.push_back(g);
        }
    }
    return units;
}

}  // namespace ttiom::ops::detail
