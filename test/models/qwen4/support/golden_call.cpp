// SPDX-License-Identifier: Apache-2.0

#include "golden_call.hpp"

#include <doctest/doctest.h>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>

#include "act_quant.hpp"

namespace ttiom::test::qwen4 {

test::moe::DirectCall golden_call(
    const Golden& g,
    const ttiom::moe::MoeShape& shape,
    int layer,
    ttiom::dense::Mode mode,
    int R,
    int first,
    int rows,
    std::string what) {
    test::moe::DirectCall c{.what = std::move(what), .mode = mode, .R = R, .first = first, .rows = rows};
    c.tokens.assign(g.tokens().begin() + first, g.tokens().begin() + first + rows);
    const std::vector<float> x = g.rows(layer, "ffn.x", first, rows).data;
    c.x.resize(x.size());
    c.x_bf16.resize(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        const std::uint16_t b = test::devexp::float_to_bf16(x[i]);
        c.x_bf16[i] = std::bit_cast<bfloat16>(b);
        c.x[i] = test::devexp::bf16_to_float(b);
    }
    const std::vector<std::int64_t> picks = g.index_rows(layer, "router.picks", first, rows).data;
    c.picks.assign(picks.begin(), picks.end());
    c.weights = g.rows(layer, "router.weights", first, rows).data;
    REQUIRE(c.x.size() == static_cast<std::size_t>(rows) * static_cast<std::size_t>(shape.dim));
    REQUIRE(c.picks.size() == static_cast<std::size_t>(rows) * static_cast<std::size_t>(shape.k));
    REQUIRE(c.weights.size() == c.picks.size());
    return c;
}

}  // namespace ttiom::test::qwen4
