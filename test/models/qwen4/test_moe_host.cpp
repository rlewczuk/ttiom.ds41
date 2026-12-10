// SPDX-License-Identifier: Apache-2.0

// MOE/STAGES' host half (src/models/qwen4/dense/): the open refusals of hidden_act and norm_topk_prob on the committed
// copy of the real config.json (real_config.hpp), and the router's host pick (pick_rows) on staging rows built from
// the committed golden-tiny set's router_probs, against its router.picks and router.weights and an independent sort.

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "dense/metrics.hpp"
#include "models/qwen4/dense/args.hpp"
#include "models/qwen4/dense/ffn_stages.hpp"
#include "models/qwen4/model.hpp"
#include "qwen4/golden.hpp"
#include "real_config.hpp"
#include "ttiom/dense/step.hpp"

namespace {

using json = nlohmann::json;
using ttiom::models::qwen4::Qwen4Args;
namespace t = ttiom::test::qwen4;

json copy() { return json::parse(ttiom::test::qwen4::kConfigJson); }

// The std::invalid_argument of parsing j and checking it at open ("" when neither throws).
std::string refusal(const json& j) {
    try {
        const Qwen4Args args = Qwen4Args::parse(j.dump());
        ttiom::models::qwen4::check_args(args, ttiom::dense::Config{}, ttiom::models::qwen4::model());
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return "";
}

json with(const char* key, const json& value) {
    json j = copy();
    j["text_config"][key] = value;
    return j;
}

// The ids of a row by probability, descending, ties to the lower id: a plain stable sort, not route_rows.
std::vector<std::int32_t> ranked(std::span<const float> p) {
    std::vector<std::int32_t> ids(p.size());
    std::iota(ids.begin(), ids.end(), 0);
    std::stable_sort(ids.begin(), ids.end(), [&](std::int32_t a, std::int32_t b) { return p[a] > p[b]; });
    return ids;
}

bool within(float got, float want, double rel) {
    return std::abs(static_cast<double>(got) - want) <= rel * std::abs(static_cast<double>(want));
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("check_args: hidden_act other than silu and norm_topk_prob false are refused naming key and value") {
        CHECK(refusal(copy()) == "");
        CHECK(
            refusal(with("hidden_act", "gelu")) ==
            "qwen4: the Device Pack's hidden_act is gelu, MOE's Shared Expert needs silu");
        CHECK(
            refusal(with("norm_topk_prob", false)) ==
            "qwen4: the Device Pack's norm_topk_prob is false, MOE's router needs true");
    }

    TEST_CASE("Qwen4Args: hidden_act is required, norm_topk_prob optional (absent: true, as HF's default)") {
        json absent = copy();
        absent["text_config"].erase("hidden_act");
        CHECK(refusal(absent) == "qwen4 config: missing text_config.hidden_act");
        CHECK(refusal(with("hidden_act", 1)) == "qwen4 config: text_config.hidden_act has the wrong type");

        REQUIRE_FALSE(copy()["text_config"].contains("norm_topk_prob"));  // as the real config.json
        CHECK(Qwen4Args::parse(copy().dump()).norm_topk_prob);
        const json present = with("norm_topk_prob", true);
        CHECK(Qwen4Args::parse(present.dump()).norm_topk_prob);
        CHECK(refusal(present) == "");
        CHECK(refusal(with("norm_topk_prob", "true")) == "qwen4 config: text_config.norm_topk_prob has the wrong type");
    }

    TEST_CASE("pick_rows: golden-tiny's router picks, weights and two alternates from its router_probs") {
        const t::Golden g = t::Golden::open("tiny", TTIOM_QWEN4_GOLDEN_TINY);
        constexpr int kAlternates = 2;
        for (int layer = 0; layer < 4; ++layer) {
            CAPTURE(layer);
            const std::int64_t n = g.end();
            const t::HostTensor<float> probs = g.router_probs(layer, 0, n);
            const t::HostTensor<std::int64_t> golden_picks = g.index_rows(layer, "router.picks", 0, n);
            const t::HostTensor<float> golden_weights = g.rows(layer, "router.weights", 0, n);
            const auto experts = static_cast<int>(probs.row_size());
            const auto k = static_cast<int>(golden_picks.row_size());
            const auto half = static_cast<std::size_t>(g.rows(layer, "ffn.x", 0, 1).row_size() / 2);
            REQUIRE(k + kAlternates <= experts);
            const auto rows = static_cast<int>(n);
            const std::size_t width = half + static_cast<std::size_t>(experts);

            // x's columns hold values the pick must ignore.
            std::vector<float> staging(static_cast<std::size_t>(rows) * width, 1e30f);
            for (int r = 0; r < rows; ++r) {
                const auto row = probs.row(r);
                std::copy(row.begin(), row.end(), staging.begin() + (r * width) + half);
            }
            std::vector<std::int32_t> picks(static_cast<std::size_t>(rows * k)), alternates(rows * kAlternates);
            std::vector<float> weights(picks.size()), alternate_weights(alternates.size());
            ttiom::models::qwen4::pick_rows(experts, k, staging, rows, picks, weights, alternates, alternate_weights);

            const t::HostTensor<std::int64_t> ours{
                .shape = {rows, k}, .data = std::vector<std::int64_t>(picks.begin(), picks.end())};
            const ttiom::test::dense::SetRows sets =
                ttiom::test::dense::compare_topk_sets(golden_picks, ours, probs, 0);
            CHECK(sets.stats().untied == 0);
            for (int r = 0; r < rows; ++r) {
                CAPTURE(r);
                const auto p = probs.row(r);
                const std::vector<std::int32_t> order = ranked(p);
                float sum = 0.0f;
                for (int i = 0; i < k; ++i) {
                    const std::int32_t id = picks[(r * k) + i];
                    CHECK(id == order[i]);
                    sum += p[id];
                }
                for (int i = 0; i < kAlternates; ++i) {
                    const std::int32_t id = alternates[(r * kAlternates) + i];
                    CHECK(id == order[k + i]);
                    CHECK(within(alternate_weights[(r * kAlternates) + i], p[id] / (sum + 1e-20f), 1e-6));
                }
                if (sets.unequal[r]) {
                    continue;  // tied: the weights of other ids
                }
                for (int i = 0; i < k; ++i) {
                    const std::int64_t id = golden_picks.data[(r * k) + i];
                    const auto at = std::find(picks.begin() + (r * k), picks.begin() + ((r + 1) * k), id);
                    REQUIRE(at != picks.begin() + ((r + 1) * k));
                    CHECK(within(weights[at - picks.begin()], golden_weights.data[(r * k) + i], 1e-6));
                }
            }
        }
    }

    TEST_CASE("pick_rows refuses an expert count outside [0, 256]") {
        // A row wide enough for 257 experts, so route_rows' own width check would pass: only pick_rows' guard,
        // with its message, can make the checks pass.
        const std::vector<float> staging(512, 0.0f);
        std::vector<std::int32_t> picks(2), alternates(0);
        std::vector<float> weights(2), alternate_weights(0);
        for (const int experts : {257, -1}) {
            CAPTURE(experts);
            CHECK_THROWS_WITH_AS(
                ttiom::models::qwen4::pick_rows(experts, 2, staging, 1, picks, weights, alternates, alternate_weights),
                doctest::Contains("at most 256"),
                std::invalid_argument);
        }
    }
}
