// SPDX-License-Identifier: Apache-2.0

#include "dense/routing.hpp"

#include <array>
#include <stdexcept>
#include <string>
#include <vector>

namespace ttiom::dense {

void route_rows(
    std::span<const float> staging,
    int rows,
    std::span<const float> bias,
    const RouterParams& params,
    std::span<std::int32_t> picks,
    std::span<float> weights) {
    route_rows(staging, rows, bias, params, picks, weights, {}, {});
}

void route_rows(
    std::span<const float> staging,
    int rows,
    std::span<const float> bias,
    const RouterParams& params,
    std::span<std::int32_t> picks,
    std::span<float> weights,
    std::span<std::int32_t> alternates,
    std::span<float> alternate_weights) {
    const std::size_t n = bias.size();
    const auto k = static_cast<std::size_t>(params.k);
    if (rows < 1 || staging.size() % static_cast<std::size_t>(rows) != 0) {
        throw std::invalid_argument(
            "route_rows: " + std::to_string(staging.size()) + " staging values for " + std::to_string(rows) + " rows");
    }
    const std::size_t width = staging.size() / static_cast<std::size_t>(rows);
    const std::size_t out = static_cast<std::size_t>(rows) * k;
    if (params.k < 1 || n < k || width < n || picks.size() != out || weights.size() != out) {
        throw std::invalid_argument(
            "route_rows: width " + std::to_string(width) + ", " + std::to_string(n) + " scores, k " +
            std::to_string(params.k) + ", " + std::to_string(picks.size()) + " picks and " +
            std::to_string(weights.size()) + " weights for " + std::to_string(rows) + " rows");
    }
    const std::size_t a = alternates.size() / static_cast<std::size_t>(rows);
    const std::size_t m = k + a;
    if (alternates.size() != static_cast<std::size_t>(rows) * a || alternate_weights.size() != alternates.size() ||
        m > n) {
        throw std::invalid_argument(
            "route_rows: " + std::to_string(alternates.size()) + " alternates and " +
            std::to_string(alternate_weights.size()) + " weights for " + std::to_string(rows) + " rows of " +
            std::to_string(n) + " scores, k " + std::to_string(params.k));
    }
    // Per row one pass over the scores in ascending id, keeping the best m in order: an id enters only when its biased
    // score is strictly above the m-th's, before the first kept entry it strictly exceeds. The order (biased score
    // descending, ties to the lower id) is a strict total order on distinct ids, so the m ids are a partial sort's.
    // No allocation for m <= kInline (both Models' k + alternates).
    constexpr std::size_t kInline = 32;
    std::array<float, kInline> top_b_inline{};
    std::array<std::int32_t, kInline> top_id_inline{};
    std::vector<float> top_b_heap;
    std::vector<std::int32_t> top_id_heap;
    if (m > kInline) {
        top_b_heap.resize(m);
        top_id_heap.resize(m);
    }
    float* const top_b = m > kInline ? top_b_heap.data() : top_b_inline.data();
    std::int32_t* const top_id = m > kInline ? top_id_heap.data() : top_id_inline.data();
    for (std::size_t r = 0; r < static_cast<std::size_t>(rows); ++r) {
        const float* const scores = staging.data() + (r * width) + width - n;
        std::size_t kept = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const float b = scores[i] + bias[i];
            std::size_t at = kept;
            if (kept == m) {
                if (!(b > top_b[m - 1])) {
                    continue;
                }
                at = m - 1;
            } else {
                ++kept;
            }
            for (; at > 0 && b > top_b[at - 1]; --at) {
                top_b[at] = top_b[at - 1];
                top_id[at] = top_id[at - 1];
            }
            top_b[at] = b;
            top_id[at] = static_cast<std::int32_t>(i);
        }
        float sum = 0.0f;
        for (std::size_t j = 0; j < k; ++j) {
            sum += scores[top_id[j]];
        }
        for (std::size_t j = 0; j < k; ++j) {
            picks[(r * k) + j] = top_id[j];
            weights[(r * k) + j] = scores[top_id[j]] / (sum + 1e-20f) * params.route_scale;
        }
        for (std::size_t j = 0; j < a; ++j) {
            const std::int32_t id = top_id[k + j];
            alternates[(r * a) + j] = id;
            alternate_weights[(r * a) + j] = scores[id] / (sum + 1e-20f) * params.route_scale;
        }
    }
}

}  // namespace ttiom::dense
