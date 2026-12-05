// SPDX-License-Identifier: Apache-2.0

#include "qsa_index_list_reference.hpp"

#include <algorithm>
#include <cstddef>
#include <random>
#include <unordered_set>

namespace ttiom::test {

namespace {

constexpr std::uint32_t kSkip = 0xFFFF'FFFF;

}  // namespace

std::vector<std::uint32_t> qsa_index_list_reference(
    std::span<const std::uint32_t> picks, std::span<const std::uint32_t> tails, std::uint32_t rows, std::uint32_t k) {
    const std::size_t width = (std::size_t{4} * k) + 4;
    std::vector<std::uint32_t> list(rows * width, kSkip);
    for (std::size_t r = 0; r < rows; ++r) {
        const auto lanes = picks.subspan(r * k, k);
        const auto n = static_cast<std::size_t>(std::find(lanes.begin(), lanes.end(), kSkip) - lanes.begin());
        std::uint32_t* out = list.data() + (r * width);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::uint32_t j = 0; j < 4; ++j) {
                out[(4 * i) + j] = (4 * lanes[i]) + j;
            }
        }
        const std::uint32_t tb = tails[2 * r], tc = tails[(2 * r) + 1];
        for (std::uint32_t j = 0; j < tc; ++j) {
            out[(4 * n) + j] = (4 * tb) + j;
        }
    }
    return list;
}

QsaIndexListInputs qsa_index_list_inputs(
    std::span<const std::uint32_t> valid, std::uint32_t k, std::uint32_t bound, bool junk, std::uint32_t seed) {
    const std::size_t rows = valid.size();
    QsaIndexListInputs in{
        .picks = std::vector<std::uint32_t>(rows * k, kSkip), .tails = std::vector<std::uint32_t>(rows * 2)};
    std::mt19937 rng(seed);
    std::uniform_int_distribution<std::uint32_t> id(0, bound - 1);
    for (std::size_t r = 0; r < rows; ++r) {
        std::uint32_t* lanes = in.picks.data() + (r * k);
        std::unordered_set<std::uint32_t> seen;
        for (std::uint32_t i = 0; i < valid[r]; ++i) {
            std::uint32_t v = id(rng);
            while (!seen.insert(v).second) {
                v = id(rng);
            }
            lanes[i] = v;
        }
        if (junk) {
            for (std::uint32_t i = valid[r] + 1; i < k; ++i) {
                lanes[i] = rng() % 3 == 0 ? kSkip : rng();
            }
        }
        in.tails[2 * r] = id(rng);
        in.tails[(2 * r) + 1] = rng() % 4;
    }
    return in;
}

}  // namespace ttiom::test
