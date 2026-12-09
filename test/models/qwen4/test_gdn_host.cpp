// SPDX-License-Identifier: Apache-2.0

// GDN/STATE's host half (src/models/qwen4/dense/gdn_tables.hpp): the Backbone layer → GDN index mapping on the real
// config (real_config.hpp), gdn_parts of 32-row steps, and the chunk shape's valid mask and two history rows tables.
// Expected values are written out by hand from GDN's Spec.

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "models/qwen4/dense/args.hpp"
#include "models/qwen4/dense/gdn_tables.hpp"
#include "real_config.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/ops/gdn_step.hpp"
#include "ttiom/ops/row_write.hpp"

namespace {

namespace q = ttiom::models::qwen4;
using ttiom::ops::GdnPart;
using ttiom::ops::skip_row;

const q::Qwen4Args& args() {
    static const q::Qwen4Args a = q::Qwen4Args::parse(ttiom::test::qwen4::kConfigJson);
    return a;
}

// A Decode step of these rows' Sessions (one token each).
struct StepOf {
    std::vector<std::int32_t> tokens, sessions;
    ttiom::dense::Step step() const {
        return {
            .mode = ttiom::dense::Mode::Decode,
            .tokens = tokens,
            .start_pos = 0,
            .logits = ttiom::dense::Logits::None,
            .sessions = sessions};
    }
};

StepOf rows_of(std::vector<std::int32_t> sessions) {
    return {std::vector<std::int32_t>(sessions.size(), 7), std::move(sessions)};
}

void check_parts(const StepOf& s, int sets, const std::vector<GdnPart>& want) {
    const std::vector<GdnPart> got = q::gdn_parts(s.step(), sets);
    REQUIRE(got.size() == want.size());
    for (std::size_t i = 0; i < got.size(); ++i) {
        CAPTURE(i);
        CHECK(got[i].set == want[i].set);
        CHECK(got[i].first_row == want[i].first_row);
        CHECK(got[i].rows == want[i].rows);
        CHECK(got[i].commit == want[i].commit);
    }
    CHECK_NOTHROW((void)ttiom::ops::gdn_step_table(got, sets));
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("gdn_index: rank among linear_attention layers; a QSA layer or one outside the stack throws") {
        CHECK(q::kGdnLayers == 30);
        CHECK(q::gdn_index(args(), 0) == 0);
        CHECK(q::gdn_index(args(), 1) == 1);
        CHECK(q::gdn_index(args(), 2) == 2);
        CHECK(q::gdn_index(args(), 4) == 3);
        CHECK(q::gdn_index(args(), 38) == 29);
        for (const int layer : {3, 39, -1, 40}) {
            CAPTURE(layer);
            CHECK_THROWS_AS((void)q::gdn_index(args(), layer), std::invalid_argument);
        }
    }

    TEST_CASE("gdn_parts: one part per run of a Session's rows") {
        // Decode rows of Sessions 0, 1, 2.
        check_parts(rows_of({0, 1, 2}), 3, {{0, 0, 1, 1}, {1, 1, 1, 1}, {2, 2, 1, 1}});
        // A 16-row Score Window of Session 1.
        check_parts(rows_of(std::vector<std::int32_t>(16, 1)), 3, {{1, 0, 16, 16}});
        // A 32-row part.
        check_parts(rows_of(std::vector<std::int32_t>(32, 2)), 3, {{2, 0, 32, 32}});
        // A mix: 16 Score rows of Session 2, then decode rows of Sessions 0 and 1.
        std::vector<std::int32_t> mix(16, 2);
        mix.push_back(0);
        mix.push_back(1);
        check_parts(rows_of(mix), 3, {{2, 0, 16, 16}, {0, 16, 1, 1}, {1, 17, 1, 1}});
        // No per-row Sessions: every row Session 0.
        check_parts({std::vector<std::int32_t>(5, 7), {}}, 1, {{0, 0, 5, 5}});
        // No rows: no parts.
        check_parts({}, 3, {});
    }

    TEST_CASE("gdn_parts: a Session's rows not one run, or a Session outside [0, sets), throws") {
        CHECK_THROWS_AS((void)q::gdn_parts(rows_of({0, 1, 0}).step(), 3), std::invalid_argument);
        CHECK_THROWS_AS((void)q::gdn_parts(rows_of({0, 3}).step(), 3), std::invalid_argument);
        CHECK_THROWS_AS((void)q::gdn_parts(rows_of({-1}).step(), 3), std::invalid_argument);
    }

    TEST_CASE("chunk tables: mask by n, read-in by set, handover by n") {
        constexpr int R = 512, N = 3;
        for (const int n : {0, 1, 2, 33, R}) {
            CAPTURE(n);
            // The mask is an fp32 TILE [R, 32]: un-tile it by hand (4 faces of 16 × 16 per tile, row-major faces).
            std::vector<std::uint32_t> mask(std::size_t{R} * 32, 9);
            q::chunk_mask(n, mask);
            std::vector<std::uint32_t> plain(std::size_t{R} * 32, 7);
            for (int t = 0; t < R / 32; ++t) {
                for (int face = 0; face < 4; ++face) {
                    for (int i = 0; i < 16; ++i) {
                        for (int j = 0; j < 16; ++j) {
                            const int r = (32 * t) + (16 * (face / 2)) + i;
                            const int c = (16 * (face % 2)) + j;
                            plain[static_cast<std::size_t>((32 * r) + c)] =
                                mask[static_cast<std::size_t>((1024 * t) + (256 * face) + (16 * i) + j)];
                        }
                    }
                }
            }
            for (int r = 0; r < R; ++r) {
                CAPTURE(r);
                for (int c = 0; c < 32; ++c) {
                    CAPTURE(c);
                    CHECK(plain[static_cast<std::size_t>((32 * r) + c)] == (r < n ? 0x3F800000U : 0U));
                }
            }
            // Handover: [history ‖ qkv] rows n, n + 1, n + 2 (positions n − 3 … n − 1, oldest first) → rows 0, 1, 2;
            // n = 0 (the Runtime's 0-row warm-up) hands nothing over.
            std::vector<std::uint32_t> hand(R + 3, 9);
            q::history_handover_rows(n, hand);
            for (int r = 0; r < R + 3; ++r) {
                CAPTURE(r);
                const std::uint32_t want = n == 0       ? skip_row
                                           : r == n     ? 0U
                                           : r == n + 1 ? 1U
                                           : r == n + 2 ? 2U
                                                        : skip_row;
                CHECK(hand[static_cast<std::size_t>(r)] == want);
            }
        }
        // n = 1: rows 1 and 2 are the old history's last two, row 3 the chunk's row 0.
        std::vector<std::uint32_t> hand(R + 3);
        q::history_handover_rows(1, hand);
        CHECK(hand[0] == skip_row);
        CHECK(hand[1] == 0);
        CHECK(hand[2] == 1);
        CHECK(hand[3] == 2);
        CHECK(hand[4] == skip_row);
        // Read-in: conv rows 3s … 3s + 2 → rows 0, 1, 2.
        for (const int s : {0, N - 1}) {
            CAPTURE(s);
            std::vector<std::uint32_t> in(3 * N, 9);
            q::history_read_rows(s, in);
            for (int r = 0; r < 3 * N; ++r) {
                CAPTURE(r);
                const std::uint32_t want = r / 3 == s ? static_cast<std::uint32_t>(r % 3) : skip_row;
                CHECK(in[static_cast<std::size_t>(r)] == want);
            }
        }
    }

    TEST_CASE("chunk tables: n outside [0, R], a set outside [0, N) or a wrong span size throws") {
        constexpr int R = 512, N = 3;
        std::vector<std::uint32_t> mask(std::size_t{R} * 32), hand(R + 3), in(3 * N);
        CHECK_THROWS_AS(q::chunk_mask(-1, mask), std::invalid_argument);
        CHECK_THROWS_AS(q::chunk_mask(R + 1, mask), std::invalid_argument);
        CHECK_THROWS_AS(q::history_handover_rows(-1, hand), std::invalid_argument);
        CHECK_THROWS_AS(q::history_handover_rows(R + 1, hand), std::invalid_argument);
        CHECK_THROWS_AS(q::history_read_rows(N, in), std::invalid_argument);
        CHECK_THROWS_AS(q::history_read_rows(-1, in), std::invalid_argument);
        std::vector<std::uint32_t> odd(3 * N + 1), small(3), empty, untiled(R);
        CHECK_THROWS_AS(q::history_read_rows(0, odd), std::invalid_argument);
        CHECK_THROWS_AS(q::history_read_rows(0, empty), std::invalid_argument);
        CHECK_THROWS_AS(q::history_handover_rows(1, small), std::invalid_argument);
        CHECK_THROWS_AS(q::chunk_mask(1, empty), std::invalid_argument);
        CHECK_THROWS_AS(q::chunk_mask(1, untiled), std::invalid_argument);  // not whole fp32 tiles
    }

}  // TEST_SUITE
