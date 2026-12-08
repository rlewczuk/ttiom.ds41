// SPDX-License-Identifier: Apache-2.0

#include "models/deepseek/kv_policy.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "models/deepseek/dense/kv_io.hpp"
#include "models/deepseek/model.hpp"

namespace ttiom::models::deepseek {

Format1Policy::Format1Policy(KvLayout layout) : layout_(std::move(layout)) {}

std::size_t Format1Policy::rows_bytes(std::int64_t first, std::int64_t end) const {
    if (first < 0 || first > end) {
        throw std::invalid_argument(
            "rows_bytes: rows [" + std::to_string(first) + ", " + std::to_string(end) + ") are not a range");
    }
    std::size_t bytes = 0;
    for (const KvSource& k : layout_.sources) {
        const auto rows = static_cast<std::size_t>(end / k.ratio - first / k.ratio);
        bytes += rows * (std::size_t{k.kv_row_bytes} + k.key_row_bytes);
    }
    return bytes;
}

std::vector<std::byte> Format1Policy::slice_rows(
    std::int64_t begin, std::int64_t end, std::int64_t first, std::span<const std::byte> rows) const {
    if (begin < 0 || begin % row_align() != 0 || first % row_align() != 0 || first < begin || first > end ||
        rows.size() != rows_bytes(begin, end)) {
        throw std::invalid_argument(
            "slice_rows: rows [" + std::to_string(first) + ", " + std::to_string(end) + ") of [" +
            std::to_string(begin) + ", " + std::to_string(end) + ") in " + std::to_string(rows.size()) + " bytes");
    }
    std::vector<std::byte> out;
    out.reserve(rows_bytes(first, end));
    std::size_t at = 0;
    for (const KvSource& k : layout_.sources) {
        const auto all = static_cast<std::size_t>(end / k.ratio - begin / k.ratio);
        const auto skip = static_cast<std::size_t>(first / k.ratio - begin / k.ratio);
        for (const std::size_t row : {std::size_t{k.kv_row_bytes}, std::size_t{k.key_row_bytes}}) {
            const auto from = rows.begin() + static_cast<std::ptrdiff_t>(at + skip * row);
            out.insert(out.end(), from, rows.begin() + static_cast<std::ptrdiff_t>(at + all * row));
            at += all * row;
        }
    }
    return out;
}

std::size_t Format1Policy::point_bytes(std::int64_t R) const {
    if (R < 0) {
        throw std::invalid_argument("point_bytes: R " + std::to_string(R) + " below 0");
    }
    std::size_t bytes = static_cast<std::size_t>(layout_.ring_layers) *
                        static_cast<std::size_t>(layout_.ring_positions) * layout_.ring_row_bytes;
    if (R % 2 != 0) {
        for (const KvSource& k : layout_.sources) {
            bytes += k.ratio == 2 ? layout_.state_bytes : 0;
        }
    }
    return bytes;
}

bool Format1Policy::readable(std::int64_t R, std::int64_t position) const {
    return R >= 0 && R <= position && (R % 2 == 0 || R == position);
}

KvLayout device_layout(const Model& model) {
    namespace kv_io = dense::kv_io;
    const KvSources& kv = model.kv_sources();
    KvLayout l{.format = 1};
    for (const auto& [layer, ratio] : kv.sources) {
        l.sources.push_back(
            {.layer = layer,
             .ratio = ratio,
             .kv_row_bytes = static_cast<std::uint32_t>(kv_io::kKvRowBytes),
             .key_row_bytes = static_cast<std::uint32_t>(kv_io::kKeyRowBytes)});
    }
    l.ring_layers = kv.ring_layers;
    l.ring_positions = kv.ring_positions;
    l.ring_row_bytes = static_cast<std::uint32_t>(kv_io::kKvRowBytes);
    l.state_bytes = static_cast<std::uint32_t>(kv_io::kStateBytes);
    return l;
}

}  // namespace ttiom::models::deepseek
