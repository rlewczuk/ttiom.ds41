// SPDX-License-Identifier: Apache-2.0

#include "models/qwen4/dense/qsa_tables.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

#include "models/qwen4/dense/args.hpp"
#include "ttiom/ops/row_write.hpp"

namespace ttiom::models::qwen4 {

namespace {

constexpr std::int64_t kBlock = 4;  // indexer_compress_ratio: positions per pooled key
constexpr std::int64_t kTail = kBlock - 1;

std::uint32_t u32(std::int64_t v) { return static_cast<std::uint32_t>(v); }

[[noreturn]] void refuse(const std::string& what) { throw std::invalid_argument("qwen4 qsa_tables: " + what); }

}  // namespace

int qsa_index(const Qwen4Args& args, int layer) {
    const auto it = std::find(args.qsa_layers.begin(), args.qsa_layers.end(), layer);
    if (it == args.qsa_layers.end()) {
        throw std::invalid_argument("qwen4 QSA: layer " + std::to_string(layer) + " is not a QSA layer");
    }
    return static_cast<int>(it - args.qsa_layers.begin());
}

std::int64_t qsa_rows(std::int64_t context_length) {
    if (context_length < 1) {
        throw std::invalid_argument("qwen4 qsa_rows: context_length " + std::to_string(context_length));
    }
    return (context_length + 127) / 128 * 128;
}

QsaTables qsa_tables(const dense::Step& step, int R, int sets, std::int64_t S) {
    const std::size_t rows = step.tokens.size();
    if (R < 1 || rows > static_cast<std::size_t>(R)) {
        refuse(std::to_string(rows) + " rows for R " + std::to_string(R));
    }
    if (S < 128 || S % 128 != 0) {
        refuse("S " + std::to_string(S) + " is not a positive multiple of 128");
    }
    const auto set_of = [&](std::size_t r) { return step.sessions.empty() ? 0 : step.sessions[r]; };
    const auto pos_of = [&](std::size_t r) {
        return step.positions.empty() ? step.start_pos + static_cast<std::int64_t>(r) : step.positions[r];
    };
    const auto n = static_cast<std::size_t>(R);
    const std::int64_t quarter = S / kBlock;

    QsaTables t;
    t.positions.assign(n, 0);
    t.kv_rows.assign(2 * n, ops::skip_row);
    t.pool_sources.assign(4 * n, ops::skip_row);
    t.pool_positions.assign(n, 0);
    t.pooled_rows.assign(n, ops::skip_row);
    t.tail_rows.assign(n, ops::skip_row);
    t.row_kv_len.assign(n, 0);
    t.windows.assign(2 * n, 0);
    t.list_tails.assign(2 * n, 0);

    std::vector<bool> seen(static_cast<std::size_t>(std::max(sets, 0)), false);
    int lowest = -1;
    for (std::size_t first = 0; first < rows;) {
        // One set's run [first, end) at positions P_u … P_end − 1.
        const int u = set_of(first);
        if (u < 0 || u >= sets) {
            refuse(
                "row " + std::to_string(first) + "'s set " + std::to_string(u) + " outside [0, " +
                std::to_string(sets) + ")");
        }
        if (seen[static_cast<std::size_t>(u)]) {
            refuse("set " + std::to_string(u) + "'s rows are not consecutive (row " + std::to_string(first) + ")");
        }
        seen[static_cast<std::size_t>(u)] = true;
        lowest = lowest < 0 ? u : std::min(lowest, u);
        const std::int64_t P = pos_of(first);
        std::size_t end = first + 1;
        while (end < rows && set_of(end) == u) {
            if (pos_of(end) != P + static_cast<std::int64_t>(end - first)) {
                refuse(
                    "set " + std::to_string(u) + "'s row " + std::to_string(end) + " at position " +
                    std::to_string(pos_of(end)) + " after " + std::to_string(pos_of(end - 1)));
            }
            ++end;
        }
        const std::int64_t P_end = P + static_cast<std::int64_t>(end - first);
        if (P < 0 || P_end > S) {
            refuse(
                "set " + std::to_string(u) + "'s positions [" + std::to_string(P) + ", " + std::to_string(P_end) +
                ") outside [0, S = " + std::to_string(S) + ")");
        }
        const std::int64_t tail_from = P_end / kBlock * kBlock;
        const std::int64_t base = u * quarter;
        for (std::size_t r = first; r < end; ++r) {
            const std::int64_t p = pos_of(r);
            const std::int64_t visible = (p + 1) / kBlock;
            t.positions[r] = u32(p);
            for (std::int64_t g = 0; g < 2; ++g) {
                t.kv_rows[(static_cast<std::size_t>(g) * n) + r] = u32(((2 * u + g) * S) + p);
            }
            if (p % kBlock == kTail) {
                const std::int64_t b = p / kBlock;
                for (std::int64_t j = 0; j < kBlock; ++j) {
                    const std::int64_t q = (b * kBlock) + j;
                    t.pool_sources[(4 * r) + static_cast<std::size_t>(j)] =
                        q < P ? u32(R + (kTail * u) + (q % kBlock)) : u32(static_cast<std::int64_t>(r) - (p - q));
                }
                t.pool_positions[r] = u32(b * kBlock);
                t.pooled_rows[r] = u32(base + b);
            }
            if (p >= tail_from) {
                t.tail_rows[r] = u32((kTail * u) + (p % kBlock));
            }
            t.row_kv_len[r] = u32(base + visible);
            t.windows[2 * r] = u32(base);
            t.windows[(2 * r) + 1] = u32(visible);
            t.list_tails[2 * r] = u32(base + visible);
            t.list_tails[(2 * r) + 1] = u32((p + 1) % kBlock);
            t.kv_len = std::max(t.kv_len, t.row_kv_len[r]);
        }
        first = end;
    }
    t.kv_start = lowest < 0 ? 0 : u32(lowest * quarter);
    return t;
}

}  // namespace ttiom::models::qwen4
