// SPDX-License-Identifier: Apache-2.0

// Qwen's golden Engram rows in place of the Engram File's reads: an engram::RowSource whose wait(layer) is the set's
// engram.rows of the step's positions as bf16. For tests that run the Engram layer without the Engram File.

#pragma once

#include <cstdint>
#include <map>
#include <span>
#include <vector>

#include <tt-metalium/bfloat16.hpp>

#include "qwen4/golden.hpp"
#include "ttiom/engram/engram.hpp"

namespace ttiom::test::qwen4 {

// use() before the first begin (std::logic_error otherwise). The positions are step.positions row by row when given,
// else start_pos + i; wait throws std::runtime_error unless the rows are [n, 2048].
class GoldenEngramSource final : public ttiom::engram::RowSource {
public:
    void use(const Golden&);
    void begin(const ttiom::dense::Step&) override;
    std::span<const bfloat16> wait(int layer) override;

private:
    const Golden* golden_ = nullptr;
    std::vector<std::int64_t> positions_;
    std::map<int, std::vector<bfloat16>> rows_of_;  // by layer, valid until the next begin
};

}  // namespace ttiom::test::qwen4
