// SPDX-License-Identifier: Apache-2.0

#include "models/qwen4/dense/gdn_tables.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

#include "models/qwen4/dense/args.hpp"
#include "ttiom/ops/row_write.hpp"

namespace ttiom::models::qwen4 {

namespace {

constexpr int kHistory = ops::kGdnHistory;

std::uint32_t u32(int v) { return static_cast<std::uint32_t>(v); }

void check_n(const char* what, int n, std::size_t R) {
    if (n < 1 || static_cast<std::size_t>(n) > R) {
        throw std::invalid_argument(
            std::string("qwen4 ") + what + ": n " + std::to_string(n) + " outside [1, " + std::to_string(R) + "]");
    }
}

}  // namespace

int gdn_index(const Qwen4Args& args, int layer) {
    if (layer < 0 || static_cast<std::size_t>(layer) >= args.layer_types.size() ||
        args.layer_types[static_cast<std::size_t>(layer)] != "linear_attention") {
        throw std::invalid_argument("qwen4 GDN: layer " + std::to_string(layer) + " is not a GDN layer");
    }
    return static_cast<int>(std::count(args.layer_types.begin(), args.layer_types.begin() + layer, "linear_attention"));
}

std::vector<ops::GdnPart> gdn_parts(const dense::Step& step, int sets) {
    const std::size_t rows = step.tokens.size();
    const auto session = [&](std::size_t r) { return step.sessions.empty() ? 0 : step.sessions[r]; };
    std::vector<ops::GdnPart> parts;
    for (std::size_t r = 0; r < rows;) {
        const int s = session(r);
        if (s < 0 || s >= sets) {
            throw std::invalid_argument(
                "qwen4 gdn_parts: row " + std::to_string(r) + "'s Session " + std::to_string(s) + " outside [0, " +
                std::to_string(sets) + ")");
        }
        for (const ops::GdnPart& p : parts) {
            if (p.set == u32(s)) {
                throw std::invalid_argument(
                    "qwen4 gdn_parts: Session " + std::to_string(s) + "'s rows are not consecutive (row " +
                    std::to_string(r) + ")");
            }
        }
        std::size_t end = r + 1;
        while (end < rows && session(end) == s) {
            ++end;
        }
        const auto n = static_cast<std::uint32_t>(end - r);
        parts.push_back({.set = u32(s), .first_row = static_cast<std::uint32_t>(r), .rows = n, .commit = n});
        r = end;
    }
    return parts;
}

void chunk_mask(int n, std::span<std::uint32_t> mask) {
    check_n("chunk_mask", n, mask.size());
    std::fill(mask.begin(), mask.end(), 0U);
    std::fill_n(mask.begin(), n, kMaskOne);
}

void history_read_rows(int set, std::span<std::uint32_t> rows) {
    if (rows.empty() || rows.size() % kHistory != 0) {
        throw std::invalid_argument(
            "qwen4 history_read_rows: " + std::to_string(rows.size()) + " entries, not 3N with N >= 1");
    }
    const auto sets = static_cast<int>(rows.size() / kHistory);
    if (set < 0 || set >= sets) {
        throw std::invalid_argument(
            "qwen4 history_read_rows: set " + std::to_string(set) + " outside [0, " + std::to_string(sets) + ")");
    }
    std::fill(rows.begin(), rows.end(), ops::skip_row);
    for (int j = 0; j < kHistory; ++j) {
        rows[static_cast<std::size_t>((kHistory * set) + j)] = u32(j);
    }
}

void history_handover_rows(int n, std::span<std::uint32_t> rows) {
    if (rows.size() <= kHistory) {
        throw std::invalid_argument(
            "qwen4 history_handover_rows: " + std::to_string(rows.size()) + " entries, not R + 3 with R >= 1");
    }
    check_n("history_handover_rows", n, rows.size() - kHistory);
    std::fill(rows.begin(), rows.end(), ops::skip_row);
    for (int j = 0; j < kHistory; ++j) {
        rows[static_cast<std::size_t>(n + j)] = u32(j);
    }
}

}  // namespace ttiom::models::qwen4
