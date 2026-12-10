// SPDX-License-Identifier: Apache-2.0

// Qwen's device KvPolicy and reach rule (007-QWEN4-35B/QWEN-STACK/KV-POLICY spec § Policy, § Layout, § Reach rule,
// § Tests 1) against the Spec's literals; slice_rows against a marker payload built here from the layout's text; the
// device and the fake policy agreeing on readable and row_align. Host only; writes nothing.

#include <doctest/doctest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "models/qwen4/kv_policy.hpp"
#include "models/qwen4/kv_reach.hpp"
#include "models/qwen4/model.hpp"
#include "ttiom/engine/config.hpp"

namespace {

namespace qwen4 = ttiom::models::qwen4;

struct Sizes {
    std::uint32_t format;
    std::size_t G, block, kv_group, pooled_row;
};
// The Spec's numbers: G, a Cache Block of 512 positions, a head's group (8 tiles of 1,088 / 2,048 B), a pooled row
// (4 slices of 34 / 64 B).
const std::vector<Sizes> kSizes{
    {.format = 2, .G = 359'040, .block = 5'744'640, .kv_group = 8'704, .pooled_row = 136},
    {.format = 3, .G = 675'840, .block = 10'813'440, .kv_group = 16'384, .pooled_row = 256}};

// The rows payload of [first, end) by the Spec's layout text, each unit marked with its (layer, part, group or row):
// per QSA layer K0, K1, V0, V1 (their groups), then its pooled rows [first/4, ⌈end/32⌉·8).
std::vector<std::byte> marked(const Sizes& z, std::int64_t first, std::int64_t end) {
    std::vector<std::byte> out;
    const auto unit = [&](std::size_t bytes, std::uint32_t code) {
        for (std::size_t k = 0; k < bytes; ++k) {
            out.push_back(static_cast<std::byte>(code >> (8 * (k % 4))));
        }
    };
    const std::int64_t g0 = first / 32, g1 = (end + 31) / 32;
    for (std::uint32_t layer = 3; layer < 40; layer += 4) {
        for (std::uint32_t part = 0; part < 4; ++part) {
            for (std::int64_t g = g0; g < g1; ++g) {
                unit(z.kv_group, (layer << 24) | (part << 20) | static_cast<std::uint32_t>(g));
            }
        }
        for (std::int64_t r = first / 4; r < g1 * 8; ++r) {
            unit(z.pooled_row, (layer << 24) | (4U << 20) | static_cast<std::uint32_t>(r));
        }
    }
    return out;
}

}  // namespace

TEST_SUITE("qwen4-kv-policy") {
    TEST_CASE("Qwen KvPolicy: format, row_align, rows_bytes at both formats") {
        for (const Sizes& z : kSizes) {
            CAPTURE(z.format);
            const qwen4::Qwen4KvPolicy p(z.format);
            CHECK(p.format() == z.format);
            CHECK(p.row_align() == 32);
            CHECK(p.rows_bytes(0, 512) == z.block);
            CHECK(p.rows_bytes(0, 32) == z.G);
            CHECK(p.rows_bytes(32, 33) == z.G);
            CHECK(p.rows_bytes(512, 1000) == z.block);
            CHECK(p.rows_bytes(0, 0) == 0);
            CHECK_THROWS_AS((void)p.rows_bytes(16, 64), std::invalid_argument);
            CHECK_THROWS_AS((void)p.rows_bytes(-32, 64), std::invalid_argument);
            CHECK_THROWS_AS((void)p.rows_bytes(64, 32), std::invalid_argument);
        }
        CHECK_THROWS_AS(qwen4::Qwen4KvPolicy(1), std::invalid_argument);
        CHECK_THROWS_AS(qwen4::Qwen4KvPolicy(4), std::invalid_argument);
    }

    TEST_CASE("Qwen KvPolicy: the point is 66,173,952 B at every R; readable exactly at the position") {
        for (const Sizes& z : kSizes) {
            CAPTURE(z.format);
            const qwen4::Qwen4KvPolicy p(z.format);
            for (const std::int64_t R : {0, 1, 3, 4, 31, 32, 4'095, 131'071, 1'048'575}) {
                CAPTURE(R);
                CHECK(p.point_bytes(R) == 66'173'952);
            }
            CHECK_THROWS_AS((void)p.point_bytes(-1), std::invalid_argument);
            for (std::int64_t R = -1; R <= 40; ++R) {
                for (std::int64_t pos = 0; pos <= 40; ++pos) {
                    CHECK(p.readable(R, pos) == (R >= 0 && R == pos));
                }
            }
        }
    }

    TEST_CASE("Qwen KvPolicy: slice_rows is the payload built for [first, end)") {
        for (const Sizes& z : kSizes) {
            CAPTURE(z.format);
            const qwen4::Qwen4KvPolicy p(z.format);
            for (const auto& [begin, end, first] : std::vector<std::array<std::int64_t, 3>>{
                     {0, 100, 0}, {0, 100, 32}, {0, 100, 96}, {0, 96, 96}, {64, 1000, 512}, {0, 0, 0}, {32, 33, 32}}) {
                CAPTURE(begin);
                CAPTURE(end);
                CAPTURE(first);
                const std::vector<std::byte> all = marked(z, begin, end);
                REQUIRE(all.size() == p.rows_bytes(begin, end));
                const std::vector<std::byte> want = marked(z, first, end);
                CHECK(p.slice_rows(begin, end, first, all) == want);
            }
            const std::vector<std::byte> all = marked(z, 0, 100);
            CHECK_THROWS_AS((void)p.slice_rows(32, 100, 0, marked(z, 32, 100)), std::invalid_argument);
            CHECK_THROWS_AS((void)p.slice_rows(0, 100, 48, all), std::invalid_argument);
            CHECK_THROWS_AS((void)p.slice_rows(16, 100, 32, all), std::invalid_argument);
            CHECK_THROWS_AS((void)p.slice_rows(0, 100, 128, all), std::invalid_argument);
            CHECK_THROWS_AS(
                (void)p.slice_rows(0, 100, 32, std::span(all).first(all.size() - 1)), std::invalid_argument);
            CHECK_THROWS_AS((void)p.slice_rows(-32, 100, 0, all), std::invalid_argument);
        }
    }

    TEST_CASE("Qwen reach: point_reach is the position, source 0 there only, in place only at the position") {
        qwen4::QwenReach r(2);
        CHECK(r.point_reach(0) == 0);
        r.fed(0, 37, false);
        r.fed(0, 1, false);
        CHECK(r.point_reach(0) == 38);
        CHECK(r.point_reach(1) == 0);
        CHECK(r.source(0, 38) == 0);
        CHECK_THROWS_AS((void)r.source(0, 37), std::invalid_argument);
        CHECK_THROWS_AS(r.restored(0, 32, false), std::invalid_argument);
        r.restored(0, 38, false);
        CHECK(r.point_reach(0) == 38);
        r.restored(0, 32, true);
        CHECK(r.point_reach(0) == 32);
        CHECK_THROWS_AS(r.restored(0, -1, true), std::invalid_argument);
        r.reset(0);
        CHECK(r.point_reach(0) == 0);
        CHECK_THROWS_AS(r.reset(2), std::invalid_argument);
        CHECK_THROWS_AS(r.fed(-1, 1, false), std::invalid_argument);
        CHECK_THROWS_AS(qwen4::QwenReach(0), std::invalid_argument);
        CHECK_THROWS_AS(r.fed(0, 1, true), std::logic_error);  // Qwen has no layer skip
        CHECK(r.point_reach(0) == 0);
    }

    TEST_CASE("Qwen: reach_rule is QwenReach for the fake and the device; a layer-skip tail is a logic_error") {
        static const std::vector<ttiom::engine::HardwareRow> no_rows;
        for (const bool fake : {true, false}) {
            CAPTURE(fake);
            ttiom::engine::Config c(
                ttiom::engine::ConfigOptions{.fake = fake, .hardware_rows = &no_rows, .model = &qwen4::model()});
            c.apply_set("model_dir=/m");
            c.finish();
            const auto r = qwen4::model().reach_rule(c, 1, 0);
            CHECK(dynamic_cast<const qwen4::QwenReach*>(r.get()) != nullptr);
            r->fed(0, 5, false);
            CHECK(r->point_reach(0) == 5);
            CHECK_THROWS_AS((void)qwen4::model().reach_rule(c, 1, 64), std::logic_error);
        }
    }

    TEST_CASE("Qwen: the device kv_policy follows qwen4.kv_format, 2 by default, 3 at bf16") {
        const ttiom::engine::Model& m = qwen4::model();
        static const std::vector<ttiom::engine::HardwareRow> no_rows;
        for (const auto& [set, format, G] : std::vector<std::tuple<const char*, std::uint32_t, std::size_t>>{
                 {nullptr, 2, 359'040}, {"qwen4.kv_format=bf16", 3, 675'840}}) {
            CAPTURE(format);
            ttiom::engine::Config device(ttiom::engine::ConfigOptions{.hardware_rows = &no_rows, .model = &m});
            device.apply_set("model_dir=/m");
            if (set != nullptr) {
                device.apply_set(set);
            }
            device.finish();
            const auto p = m.kv_policy(device);
            CHECK(p->format() == format);
            CHECK(p->rows_bytes(0, 32) == G);
            CHECK(p->point_bytes(77) == 66'173'952);
            // The device and the fake agree on the cut rule's inputs, so the fake's cut tests hold for the device.
            const auto fake = m.fake_kv_policy();
            CHECK(p->row_align() == fake->row_align());
            for (std::int64_t R = 0; R <= 40; ++R) {
                for (std::int64_t pos = 0; pos <= 40; ++pos) {
                    CHECK(p->readable(R, pos) == fake->readable(R, pos));
                }
            }
        }
    }
}
