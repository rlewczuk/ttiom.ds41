// SPDX-License-Identifier: Apache-2.0

#include "rope_permutation.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace ttiom::test::qwen4 {

namespace {

void apply(std::span<float> v, int d, int r, bool inverse) {
    const std::vector<int> perm = rope_permutation(d, r);
    const auto w = static_cast<std::size_t>(d);
    if (v.size() % w != 0) {
        throw std::invalid_argument(
            "permute_rows: " + std::to_string(v.size()) + " values are no whole number of rows of " +
            std::to_string(d));
    }
    std::vector<float> head(w);
    for (std::size_t at = 0; at < v.size(); at += w) {
        for (std::size_t j = 0; j < w; ++j) {
            const auto from = static_cast<std::size_t>(perm[j]);
            if (inverse) {
                head[from] = v[at + j];
            } else {
                head[j] = v[at + from];
            }
        }
        std::copy(head.begin(), head.end(), v.begin() + static_cast<std::ptrdiff_t>(at));
    }
}

}  // namespace

std::vector<int> rope_permutation(int d, int r) {
    if (r % 2 != 0 || r <= 0 || r > d) {
        throw std::invalid_argument(
            "rope_permutation: r " + std::to_string(r) + " for d " + std::to_string(d) + ": need an even r in 2…d");
    }
    std::vector<int> perm;
    perm.reserve(static_cast<std::size_t>(d));
    for (int j = r; j < d; ++j) {
        perm.push_back(j);
    }
    for (int i = 0; i < r / 2; ++i) {
        perm.push_back(i);
        perm.push_back(i + (r / 2));
    }
    return perm;
}

void permute_rows(std::span<float> v, int d, int r) { apply(v, d, r, false); }

void unpermute_rows(std::span<float> v, int d, int r) { apply(v, d, r, true); }

}  // namespace ttiom::test::qwen4
