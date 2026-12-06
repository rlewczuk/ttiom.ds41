// SPDX-License-Identifier: Apache-2.0

// DeepSeek's format 1 at the fake's 16-B rows (FakeBackend's KV I/O, docs/MODELS.md § 6.6).

#include <cstddef>
#include <cstdint>
#include <vector>

#include "models/deepseek/kv_policy.hpp"
#include "models/deepseek/model.hpp"

namespace ttiom::models::deepseek {

namespace {

enum class RowKind : std::uint64_t { kv = 1, key = 2, ring = 3, state = 4 };

std::uint64_t tag(RowKind kind, std::int32_t layer) {
    return (static_cast<std::uint64_t>(kind) << 32) | static_cast<std::uint64_t>(layer);
}

KvLayout fake_layout(const Model& model) {
    constexpr auto row = static_cast<std::uint32_t>(engine::FakeKvPolicy::kCellBytes);
    const KvSources& kv = model.kv_sources();
    KvLayout l{.format = 1};
    for (const auto& [layer, ratio] : kv.sources) {
        l.sources.push_back({.layer = layer, .ratio = ratio, .kv_row_bytes = row, .key_row_bytes = row});
    }
    l.ring_layers = kv.ring_layers;
    l.ring_positions = kv.ring_positions;
    l.ring_row_bytes = row;
    l.state_bytes = row;
    return l;
}

}  // namespace

FakeFormat1Policy::FakeFormat1Policy(const Model& model) : policy_(fake_layout(model)) {}

std::vector<engine::FakeCell> FakeFormat1Policy::row_cells(std::int64_t first, std::int64_t end) const {
    std::vector<engine::FakeCell> cells;
    cells.reserve(rows_bytes(first, end) / kCellBytes);
    for (const KvSource& k : layout().sources) {
        for (const RowKind kind : {RowKind::kv, RowKind::key}) {
            for (std::int64_t j = first / k.ratio; j < end / k.ratio; ++j) {
                cells.push_back({.tag = tag(kind, k.layer), .position = (j + 1) * k.ratio - 1});
            }
        }
    }
    return cells;
}

std::vector<engine::FakeCell> FakeFormat1Policy::point_cells(std::int64_t R) const {
    std::vector<engine::FakeCell> cells;
    cells.reserve(point_bytes(R) / kCellBytes);
    const KvLayout& l = layout();
    for (std::int32_t layer = 0; layer < l.ring_layers; ++layer) {
        for (std::int64_t q = R - l.ring_positions; q < R; ++q) {
            cells.push_back({.tag = tag(RowKind::ring, layer), .position = q < 0 ? -1 : q});
        }
    }
    if (R % 2 != 0) {
        for (const KvSource& k : l.sources) {
            if (k.ratio == 2) {
                cells.push_back({.tag = tag(RowKind::state, k.layer), .position = R - 1});
            }
        }
    }
    return cells;
}

}  // namespace ttiom::models::deepseek
