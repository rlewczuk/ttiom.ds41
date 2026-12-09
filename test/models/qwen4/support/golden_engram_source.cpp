// SPDX-License-Identifier: Apache-2.0

#include "golden_engram_source.hpp"

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

namespace ttiom::test::qwen4 {

namespace {

constexpr std::size_t kRowsWidth = 2048;  // 16 rows of 128 values

}  // namespace

void GoldenEngramSource::use(const Golden& golden) { golden_ = &golden; }

void GoldenEngramSource::begin(const ttiom::dense::Step& step) {
    if (golden_ == nullptr) {
        throw std::logic_error("GoldenEngramSource: begin before use()");
    }
    positions_.clear();
    for (std::size_t i = 0; i < step.tokens.size(); ++i) {
        positions_.push_back(
            step.positions.empty() ? step.start_pos + static_cast<std::int64_t>(i) : step.positions[i]);
    }
    rows_of_.clear();
}

std::span<const bfloat16> GoldenEngramSource::wait(int layer) {
    if (golden_ == nullptr) {
        throw std::logic_error("GoldenEngramSource: wait before use()");
    }
    if (const auto it = rows_of_.find(layer); it != rows_of_.end()) {
        return it->second;
    }
    std::vector<bfloat16> out;
    out.reserve(positions_.size() * kRowsWidth);
    for (const std::int64_t p : positions_) {
        const HostTensor<float> g = golden_->rows(layer, "engram.rows", p, 1);
        if (static_cast<std::size_t>(g.row_size()) != kRowsWidth) {
            throw std::runtime_error(
                golden_->set() + " L" + std::to_string(layer) + ": engram.rows has " + std::to_string(g.row_size()) +
                " values a row, not 2,048");
        }
        out.insert(out.end(), g.data.begin(), g.data.end());  // bf16 to nearest even: exact for bf16 golden
    }
    return rows_of_.emplace(layer, std::move(out)).first->second;
}

}  // namespace ttiom::test::qwen4
