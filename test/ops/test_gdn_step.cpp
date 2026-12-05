// SPDX-License-Identifier: Apache-2.0

// gdn_step's tests. host: gdn_step_table's rules and packing; gdn_reference (test/ops/gdn_reference.hpp) against
// HF's own functions run in float64 (test/ops/gdn_step_fixture.py, written to TTIOM_GDN_INPUTS).

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "gdn_reference.hpp"
#include "ttiom/ops/gdn_step.hpp"

using ttiom::ops::gdn_step_table;
using ttiom::ops::GdnPart;

namespace {

using Table = std::array<std::uint32_t, 128>;
using ttiom::test::GdnCase;

const std::filesystem::path kInputs = TTIOM_GDN_INPUTS;
constexpr std::size_t kHead = 128;
constexpr std::size_t kHeadBlock = kHead * kHead;
constexpr double kSentinel = -1234.5;

// max |got - want| / max |want| over n values at stride 1: a normwise relative difference, meaningful where
// v − Sᵀk̂ cancels.
double rel_diff(const double* got, const double* want, std::size_t n) {
    double diff = 0;
    double scale = 0;
    for (std::size_t i = 0; i < n; ++i) {
        diff = std::max(diff, std::fabs(got[i] - want[i]));
        scale = std::max(scale, std::fabs(want[i]));
    }
    return diff / scale;
}

bool bitwise_equal(const std::vector<double>& a, const std::vector<double>& b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](double x, double y) {
               return std::bit_cast<std::uint64_t>(x) == std::bit_cast<std::uint64_t>(y);
           });
}

// The fixture case with one more state set, N, in no part: state and history all kSentinel.
struct Call {
    ttiom::test::GdnDims dims;
    std::vector<double> qkv, state, conv_state, out;
};

Call make_call(const GdnCase& c) {
    const auto n = static_cast<std::size_t>(c.dims.sets);
    const auto hv = static_cast<std::size_t>(c.dims.value_heads);
    const std::size_t channels = c.qkv.size() / 32;
    Call call{{c.dims.key_heads, c.dims.value_heads, c.dims.sets + 1}, c.qkv, {}, {}, {}};
    call.state.assign((n + 1) * hv * kHeadBlock, 0.0);
    for (std::size_t s = 0; s < n; ++s) {
        for (std::size_t i = 0; i < c.state_heads.size(); ++i) {
            const double* from = c.state0.data() + (s * c.state_heads.size() + i) * kHeadBlock;
            std::copy_n(from, kHeadBlock, call.state.data() + (s * hv + c.state_heads[i]) * kHeadBlock);
        }
    }
    std::fill(call.state.begin() + static_cast<std::ptrdiff_t>(n * hv * kHeadBlock), call.state.end(), kSentinel);
    call.conv_state = c.history0;
    call.conv_state.resize(3 * (n + 1) * channels, kSentinel);
    call.out.assign(32 * hv * kHead, kSentinel);
    // Rows in no part are never read: NaN there would show in out.
    std::vector<bool> in_part(32, false);
    for (const auto& p : c.parts) {
        std::fill_n(in_part.begin() + p.first_row, p.rows, true);
    }
    for (std::size_t r = 0; r < 32; ++r) {
        if (!in_part[r]) {
            std::fill_n(
                call.qkv.begin() + static_cast<std::ptrdiff_t>(r * channels),
                channels,
                std::numeric_limits<double>::quiet_NaN());
        }
    }
    return call;
}

void run(Call& call, const GdnCase& c, std::span<const ttiom::ops::GdnPart> parts) {
    ttiom::test::gdn_reference(
        call.dims, parts, call.qkv, c.g, c.beta, c.conv_w, call.state, call.conv_state, call.out);
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("gdn_step_table packs each part as set, first row, rows, commit, unused entries 0") {
        const std::vector<GdnPart> parts{{2, 0, 1, 1}, {0, 3, 5, 3}, {1, 12, 16, 16}, {5, 28, 4, 0}};
        Table want{};
        const std::uint32_t entries[] = {2, 0, 1, 1, 0, 3, 5, 3, 1, 12, 16, 16, 5, 28, 4, 0};
        for (int i = 0; i < 16; ++i) {
            want[i] = entries[i];
        }
        CHECK(gdn_step_table(parts, 6) == want);
    }

    TEST_CASE("gdn_step_table accepts an empty part list, one 32-row part and 32 one-row parts") {
        CHECK(gdn_step_table({}, 1) == Table{});

        const std::vector<GdnPart> whole{{3, 0, 32, 32}};
        Table want_whole{};
        want_whole[0] = 3;
        want_whole[2] = 32;
        want_whole[3] = 32;
        CHECK(gdn_step_table(whole, 4) == want_whole);

        std::vector<GdnPart> single;
        Table want_single{};
        for (std::uint32_t i = 0; i < 32; ++i) {
            single.push_back({31 - i, i, 1, i % 2});
            want_single[4 * i] = 31 - i;
            want_single[4 * i + 1] = i;
            want_single[4 * i + 2] = 1;
            want_single[4 * i + 3] = i % 2;
        }
        CHECK(gdn_step_table(single, 32) == want_single);
    }

    TEST_CASE("gdn_step_table rejects each broken rule") {
        auto rejects = [](const std::vector<GdnPart>& parts, int sets) {
            CHECK_THROWS_AS(gdn_step_table(parts, sets), std::invalid_argument);
        };
        SUBCASE("33 parts") {
            std::vector<GdnPart> parts;
            for (std::uint32_t i = 0; i < 33; ++i) {
                parts.push_back({i, i % 32, 1, 1});
            }
            rejects(parts, 64);
        }
        SUBCASE("rows 0") { rejects({{0, 0, 0, 0}}, 1); }
        SUBCASE("rows 33") { rejects({{0, 0, 33, 33}}, 1); }
        SUBCASE("a range past row 32") {
            rejects({{0, 30, 3, 3}}, 1);
            rejects({{0, 32, 1, 1}}, 1);
            rejects({{0, 0xFFFFFFFFu, 2, 2}}, 1);  // first_row + rows wraps in u32
        }
        SUBCASE("an overlap") { rejects({{0, 0, 5, 5}, {1, 4, 2, 2}}, 2); }
        SUBCASE("a repeated set") { rejects({{1, 0, 2, 2}, {1, 2, 2, 2}}, 2); }
        SUBCASE("set >= sets") {
            rejects({{2, 0, 1, 1}}, 2);
            rejects({{0, 0, 1, 1}}, 0);
        }
        SUBCASE("commit > rows") { rejects({{0, 0, 4, 5}}, 1); }
    }

    TEST_CASE("gdn_step_table names the offending part") {
        const std::vector<GdnPart> parts{{0, 0, 1, 1}, {1, 1, 1, 1}, {2, 2, 2, 3}};
        CHECK_THROWS_WITH_AS(gdn_step_table(parts, 3), doctest::Contains("part 2"), std::invalid_argument);
    }

    TEST_CASE("gdn_reference matches HF's float64 values on the fixture") {
        const auto cases = ttiom::test::read_gdn_cases(kInputs);
        REQUIRE(!cases.empty());
        for (const auto& c : cases) {
            CAPTURE(c.name);
            const auto n = static_cast<std::size_t>(c.dims.sets);
            const auto hv = static_cast<std::size_t>(c.dims.value_heads);
            const std::size_t channels = c.qkv.size() / 32;
            Call call = make_call(c);
            const Call before = call;
            run(call, c, c.parts);

            std::vector<bool> in_part(32, false);
            for (const auto& p : c.parts) {
                std::fill_n(in_part.begin() + p.first_row, p.rows, true);
            }
            std::size_t not_plus0 = 0;  // values of rows in no part that are not +0
            for (std::size_t r = 0; r < 32; ++r) {
                for (std::size_t e = 0; !in_part[r] && e < hv * kHead; ++e) {
                    not_plus0 += std::bit_cast<std::uint64_t>(call.out[r * hv * kHead + e]) != 0 ? 1 : 0;
                }
            }
            CHECK(not_plus0 == 0);
            for (const auto& p : c.parts) {  // per part and value head, over the part's rows
                for (std::size_t h = 0; h < hv; ++h) {
                    double worst = 0;
                    for (std::size_t r = p.first_row; r < p.first_row + p.rows; ++r) {
                        const std::size_t at = (r * hv + h) * kHead;
                        worst = std::max(worst, rel_diff(call.out.data() + at, c.out.data() + at, kHead));
                    }
                    CAPTURE(p.set);
                    CAPTURE(h);
                    CHECK(worst <= 1e-12);
                }
            }
            for (std::size_t s = 0; s < n; ++s) {
                CAPTURE(s);
                const std::size_t at = 3 * s * channels;
                CHECK(rel_diff(call.conv_state.data() + at, c.history.data() + at, 3 * channels) <= 1e-12);
                for (std::size_t i = 0; i < c.state_heads.size(); ++i) {
                    CAPTURE(c.state_heads[i]);
                    const double* got = call.state.data() + (s * hv + c.state_heads[i]) * kHeadBlock;
                    const double* want = c.state.data() + (s * c.state_heads.size() + i) * kHeadBlock;
                    CHECK(rel_diff(got, want, kHeadBlock) <= 1e-12);
                }
            }
            // set N, in no part: untouched
            CHECK(std::equal(
                call.state.begin() + static_cast<std::ptrdiff_t>(n * hv * kHeadBlock),
                call.state.end(),
                before.state.begin() + static_cast<std::ptrdiff_t>(n * hv * kHeadBlock)));
            CHECK(std::equal(
                call.conv_state.begin() + static_cast<std::ptrdiff_t>(3 * n * channels),
                call.conv_state.end(),
                before.conv_state.begin() + static_cast<std::ptrdiff_t>(3 * n * channels)));
        }
    }

    TEST_CASE("gdn_reference with commit 0 writes no state or history and gives the same out") {
        const auto cases = ttiom::test::read_gdn_cases(kInputs);
        REQUIRE(!cases.empty());
        const GdnCase& c = cases.front();
        Call committed = make_call(c);
        run(committed, c, c.parts);

        auto parts = c.parts;
        for (auto& p : parts) {
            p.commit = 0;
        }
        Call none = make_call(c);
        const Call before = none;
        run(none, c, parts);
        CHECK(bitwise_equal(none.state, before.state));
        CHECK(bitwise_equal(none.conv_state, before.conv_state));
        CHECK(bitwise_equal(none.out, committed.out));
    }
}
