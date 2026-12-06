// SPDX-License-Identifier: Apache-2.0

#include "models/qwen4/fake_kv.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace ttiom::models::qwen4 {

namespace {

constexpr int kLayers = 40;
constexpr std::int64_t kPooledStride = 4;  // a pooled key per 4 positions, at the last of them
constexpr std::int64_t kPooled = FakeQwenPolicy::kGroup / kPooledStride;
constexpr int kEngramLayer = 1;

enum class Kind : std::uint64_t { kv = 1, pooled_key = 2, gdn_state = 5, index_tail = 6, engram_conv = 7 };

bool is_qsa(int layer) { return layer % 4 == 3; }  // every fourth layer; the others are Gated DeltaNet

std::uint64_t tag(Kind kind, int layer) {
    return (static_cast<std::uint64_t>(kind) << 32) | static_cast<std::uint64_t>(layer);
}

std::int64_t groups_to(std::int64_t end) { return (end + FakeQwenPolicy::kGroup - 1) / FakeQwenPolicy::kGroup; }

void check_range(const char* what, std::int64_t first, std::int64_t end) {
    if (first < 0 || first > end || first % FakeQwenPolicy::kGroup != 0) {
        throw std::invalid_argument(
            std::string(what) + ": rows [" + std::to_string(first) + ", " + std::to_string(end) +
            ") are not a range from a multiple of 32");
    }
}

}  // namespace

std::size_t FakeQwenPolicy::rows_bytes(std::int64_t first, std::int64_t end) const {
    check_range("rows_bytes", first, end);
    return kGroupBytes * static_cast<std::size_t>(groups_to(end) - first / kGroup);
}

std::vector<std::byte> FakeQwenPolicy::slice_rows(
    std::int64_t begin, std::int64_t end, std::int64_t first, std::span<const std::byte> rows) const {
    if (begin < 0 || begin % kGroup != 0 || first % kGroup != 0 || first < begin || first > end ||
        rows.size() != rows_bytes(begin, end)) {
        throw std::invalid_argument(
            "slice_rows: rows [" + std::to_string(first) + ", " + std::to_string(end) + ") of [" +
            std::to_string(begin) + ", " + std::to_string(end) + ") in " + std::to_string(rows.size()) + " bytes");
    }
    const auto skip = static_cast<std::ptrdiff_t>(kGroupBytes * static_cast<std::size_t>((first - begin) / kGroup));
    return {rows.begin() + skip, rows.end()};
}

std::size_t FakeQwenPolicy::point_bytes(std::int64_t R) const {
    if (R < 0) {
        throw std::invalid_argument("point_bytes: R " + std::to_string(R) + " < 0");
    }
    return kPointCells * kCellBytes;
}

std::vector<engine::FakeCell> FakeQwenPolicy::row_cells(std::int64_t first, std::int64_t end) const {
    std::vector<engine::FakeCell> cells;
    cells.reserve(rows_bytes(first, end) / kCellBytes);
    const auto at = [&](std::int64_t p) { return p < end ? p : -1; };
    for (std::int64_t g = first / kGroup; g < groups_to(end); ++g) {
        for (int layer = 0; layer < kLayers; ++layer) {
            if (!is_qsa(layer)) {
                continue;
            }
            for (std::int64_t j = 0; j < kGroup; ++j) {
                cells.push_back({.tag = tag(Kind::kv, layer), .position = at((g * kGroup) + j)});
            }
            for (std::int64_t j = 0; j < kPooled; ++j) {
                cells.push_back(
                    {.tag = tag(Kind::pooled_key, layer),
                     .position = at((g * kGroup) + (kPooledStride * j) + kPooledStride - 1)});
            }
        }
    }
    return cells;
}

std::vector<engine::FakeCell> FakeQwenPolicy::point_cells(std::int64_t R) const {
    std::vector<engine::FakeCell> cells;
    cells.reserve(point_bytes(R) / kCellBytes);
    const std::int64_t p = R - 1;  // −1 at R = 0: zeros
    for (int layer = 0; layer < kLayers; ++layer) {
        if (!is_qsa(layer)) {
            cells.push_back({.tag = tag(Kind::gdn_state, layer), .position = p});
        }
    }
    for (int layer = 0; layer < kLayers; ++layer) {
        if (is_qsa(layer)) {
            cells.push_back({.tag = tag(Kind::index_tail, layer), .position = p});
        }
    }
    cells.push_back({.tag = tag(Kind::engram_conv, kEngramLayer), .position = p});
    return cells;
}

QwenReach::QwenReach(std::int32_t sets) : positions_(static_cast<std::size_t>(sets < 0 ? 0 : sets), 0) {
    if (sets < 1) {
        throw std::invalid_argument("QwenReach: sets " + std::to_string(sets));
    }
}

std::size_t QwenReach::index(int session) const {
    if (session < 0 || static_cast<std::size_t>(session) >= positions_.size()) {
        throw std::invalid_argument(
            "QwenReach: session " + std::to_string(session) + " outside [0, " + std::to_string(positions_.size()) +
            ")");
    }
    return static_cast<std::size_t>(session);
}

std::int64_t& QwenReach::at(int session) { return positions_[index(session)]; }

std::int64_t QwenReach::at(int session) const { return positions_[index(session)]; }

void QwenReach::reset(int session) { at(session) = 0; }

void QwenReach::fed(int session, std::int64_t rows, bool) { at(session) += rows; }

void QwenReach::restored(int session, std::int64_t R, bool with_point) {
    std::int64_t& p = at(session);
    if (R < 0 || (!with_point && R != p)) {
        throw std::invalid_argument(
            "QwenReach: an in-place restore at " + std::to_string(R) + ", position " + std::to_string(p));
    }
    p = R;
}

std::int64_t QwenReach::point_reach(int session) const { return at(session); }

std::uint32_t QwenReach::source(int session, std::int64_t R) const {
    if (R != at(session)) {
        throw std::invalid_argument(
            "QwenReach: R " + std::to_string(R) + " is not the position " + std::to_string(at(session)));
    }
    return 0;
}

}  // namespace ttiom::models::qwen4
