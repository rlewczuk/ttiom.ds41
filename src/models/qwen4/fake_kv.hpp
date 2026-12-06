// SPDX-License-Identifier: Apache-2.0

// Qwen's Prompt Cache rules at the fake's 16-B rows (FakeBackend's KV I/O, docs/MODELS.md § 6.6), and its reach rule
// under --fake-backend.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "ttiom/engine/kv_policy.hpp"

namespace ttiom::models::qwen4 {

// Format 2 at 16-B rows. A rows payload is whole 32-position groups g in [first/32, ⌈end/32⌉): per group, per QSA layer
// (3, 7, …, 39) its 32 KV rows (positions 32g + j) then its 8 pooled-key rows (positions 32g + 4j + 3), a row at a
// position ≥ end being zeros. The point at R is 41 rows: the 30 GDN layers' Recurrent States, the 10 QSA layers'
// index-key tails, layer 1's Engram conv history, each at R − 1 (zeros at R = 0). R is readable only at the position:
// the recurrent state exists only there. Tags (kind << 32) | layer: kinds KV 1, pooled key 2, GDN state 5, index-key
// tail 6, Engram conv history 7.
class FakeQwenPolicy final : public engine::FakeKvPolicy {
public:
    static constexpr std::int64_t kGroup = 32;
    static constexpr std::size_t kGroupBytes = 10 * (32 + 8) * kCellBytes;  // 6,400
    static constexpr std::size_t kPointCells = 41;

    std::uint32_t format() const override { return 2; }
    std::int64_t row_align() const override { return kGroup; }
    std::size_t rows_bytes(std::int64_t first, std::int64_t end) const override;
    std::vector<std::byte> slice_rows(
        std::int64_t begin, std::int64_t end, std::int64_t first, std::span<const std::byte> rows) const override;
    std::size_t point_bytes(std::int64_t R) const override;
    bool readable(std::int64_t R, std::int64_t position) const override { return R >= 0 && R == position; }
    std::vector<engine::FakeCell> row_cells(std::int64_t first, std::int64_t end) const override;
    std::vector<engine::FakeCell> point_cells(std::int64_t R) const override;
};

// The fake's reach: the state is the Session's at its position alone, so point_reach is the position and source 0.
class QwenReach final : public engine::KvReachRule {
public:
    explicit QwenReach(std::int32_t sets);
    void reset(int session) override;
    void fed(int session, std::int64_t rows, bool skipped) override;
    // In place only at the position (std::invalid_argument otherwise).
    void restored(int session, std::int64_t R, bool with_point) override;
    std::int64_t point_reach(int session) const override;
    std::uint32_t source(int session, std::int64_t R) const override;

private:
    std::size_t index(int session) const;  // std::invalid_argument outside the sets
    std::int64_t& at(int session);
    std::int64_t at(int session) const;
    std::vector<std::int64_t> positions_;
};

}  // namespace ttiom::models::qwen4
