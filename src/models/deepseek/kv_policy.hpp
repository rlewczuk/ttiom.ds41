// SPDX-License-Identifier: Apache-2.0

// DeepSeek's Prompt Cache layout, format 1 (docs/MODELS.md § 6.6, docs/architecture.md § 8.2.10): the compressed rows
// of each KV source, the window ring and the ratio-2 compressor state.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "ttiom/engine/kv_policy.hpp"

namespace ttiom::models::deepseek {

class Model;

struct KvSource {  // one row per `ratio` positions
    std::int32_t layer, ratio;
    std::uint32_t kv_row_bytes, key_row_bytes;
};
struct KvLayout {
    std::uint32_t format = 1;                           // kv_format, part of the namespace
    std::vector<KvSource> sources;                      // in layer order
    std::int32_t ring_layers = 0, ring_positions = 0;   // every layer; window − 1 positions
    std::uint32_t ring_row_bytes = 0, state_bytes = 0;  // state_bytes: per ratio-2 source
};

// Rows [first, end): per source in order its kv rows [first/r, ⌊end/r⌋), then its key rows over the same range, so
// Σ n_k (kv + key), n_k = ⌊end/r⌋ − first/r. The point at R: per ring layer positions R − 127 .. R − 1, oldest first
// (zeros below 0); then, iff R is odd, per ratio-2 source in order its state. R is readable at a position p when
// 0 ≤ R ≤ p and R is even or R = p: the ratio-2 compressor's state exists only at the position.
class Format1Policy : public engine::KvPolicy {
public:
    explicit Format1Policy(KvLayout);
    std::uint32_t format() const override { return layout_.format; }
    std::int64_t row_align() const override { return 2; }
    std::size_t rows_bytes(std::int64_t first, std::int64_t end) const override;
    std::vector<std::byte> slice_rows(
        std::int64_t begin, std::int64_t end, std::int64_t first, std::span<const std::byte> rows) const override;
    std::size_t point_bytes(std::int64_t R) const override;
    bool readable(std::int64_t R, std::int64_t position) const override;
    const KvLayout& layout() const { return layout_; }

private:
    KvLayout layout_;
};

// Format 1 at the fake's 16-B rows, ring and state, each row a FakeCell: tag (kind << 32) | layer, kinds kv 1, key 2,
// ring 3, state 4; a source's row j at position (j + 1)·r − 1, ring positions R − 127 .. R − 1, the state at R − 1.
class FakeFormat1Policy final : public engine::FakeKvPolicy {
public:
    explicit FakeFormat1Policy(const Model&);
    std::uint32_t format() const override { return policy_.format(); }
    std::int64_t row_align() const override { return policy_.row_align(); }
    std::size_t rows_bytes(std::int64_t first, std::int64_t end) const override {
        return policy_.rows_bytes(first, end);
    }
    std::vector<std::byte> slice_rows(
        std::int64_t begin, std::int64_t end, std::int64_t first, std::span<const std::byte> rows) const override {
        return policy_.slice_rows(begin, end, first, rows);
    }
    std::size_t point_bytes(std::int64_t R) const override { return policy_.point_bytes(R); }
    bool readable(std::int64_t R, std::int64_t position) const override { return policy_.readable(R, position); }
    std::vector<engine::FakeCell> row_cells(std::int64_t first, std::int64_t end) const override;
    std::vector<engine::FakeCell> point_cells(std::int64_t R) const override;
    const KvLayout& layout() const { return policy_.layout(); }

private:
    Format1Policy policy_;
};

// The device's layout: the description's KV sources and ring with kv_io's row, ring and state sizes.
KvLayout device_layout(const Model&);

}  // namespace ttiom::models::deepseek
