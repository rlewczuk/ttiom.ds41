// SPDX-License-Identifier: Apache-2.0

// Qwen's fake Prompt Cache rules and reach (007-QWEN4-35B/QWEN-CODEC spec § Fake Qwen): sizes against the Spec's
// literals (10 QSA layers × (32 + 8) rows × 16 B a group, a 41-row point), the cells, and the reach rule.

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <set>
#include <stdexcept>
#include <vector>

#include "models/qwen4/fake_kv.hpp"
#include "models/qwen4/model.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/engine/kv_policy.hpp"

namespace {

namespace qwen4 = ttiom::models::qwen4;
using ttiom::engine::FakeCell;

std::uint64_t kind_of(const FakeCell& c) { return c.tag >> 32; }
std::uint64_t layer_of(const FakeCell& c) { return c.tag & 0xFFFFFFFFULL; }

}  // namespace

TEST_CASE("Qwen fake KV: format 2, rows in whole 32-position groups of 6,400 B") {
    const auto p = qwen4::model().fake_kv_policy();
    CHECK(p->format() == 2);
    CHECK(p->row_align() == 32);
    CHECK(p->rows_bytes(0, 0) == 0);
    CHECK(p->rows_bytes(0, 1) == 6400);
    CHECK(p->rows_bytes(0, 32) == 6400);
    CHECK(p->rows_bytes(0, 33) == 12800);
    CHECK(p->rows_bytes(512, 1024) == 16 * 6400);
    CHECK(p->rows_bytes(512, 1000) == 16 * 6400);  // ⌈1000/32⌉ − 16 = 16
    CHECK_THROWS_AS((void)p->rows_bytes(-32, 0), std::invalid_argument);
    CHECK_THROWS_AS((void)p->rows_bytes(64, 32), std::invalid_argument);
}

TEST_CASE("Qwen fake KV: a point is 41 rows, 656 B, at every R") {
    const auto p = qwen4::model().fake_kv_policy();
    for (const std::int64_t R : {0, 1, 31, 32, 1000}) {
        CAPTURE(R);
        CHECK(p->point_bytes(R) == 656);
        CHECK(p->point_cells(R).size() == 41);
    }
    CHECK_THROWS_AS((void)p->point_bytes(-1), std::invalid_argument);
}

TEST_CASE("Qwen fake KV: readable only at the position") {
    const auto p = qwen4::model().fake_kv_policy();
    CHECK(p->readable(0, 0));
    CHECK(p->readable(37, 37));
    CHECK(p->readable(64, 64));
    CHECK_FALSE(p->readable(36, 37));
    CHECK_FALSE(p->readable(64, 65));
    CHECK_FALSE(p->readable(38, 37));
}

TEST_CASE("Qwen fake KV: the row cells, zeros past end in the last group") {
    const auto p = qwen4::model().fake_kv_policy();
    const std::vector<FakeCell> cells = p->row_cells(32, 37);
    REQUIRE(cells.size() == 400);
    REQUIRE(cells.size() * 16 == p->rows_bytes(32, 37));
    // Layer 3's 32 KV rows: positions 32 .. 36, then zeros; its 8 pooled keys at 35, then zeros.
    for (std::size_t j = 0; j < 32; ++j) {
        CAPTURE(j);
        CHECK(kind_of(cells[j]) == 1);
        CHECK(layer_of(cells[j]) == 3);
        CHECK(cells[j].position == (j < 5 ? 32 + static_cast<std::int64_t>(j) : -1));
    }
    for (std::size_t j = 0; j < 8; ++j) {
        CAPTURE(j);
        CHECK(kind_of(cells[32 + j]) == 2);
        CHECK(cells[32 + j].position == (j == 0 ? 35 : -1));
    }
    std::set<std::uint64_t> layers;
    for (std::size_t l = 0; l < 10; ++l) {
        layers.insert(layer_of(cells[l * 40]));
    }
    CHECK(layers == std::set<std::uint64_t>{3, 7, 11, 15, 19, 23, 27, 31, 35, 39});
    // Every position of [0, 64) named by the KV rows, none twice per layer.
    const std::vector<FakeCell> full = p->row_cells(0, 64);
    std::set<std::int64_t> positions;
    for (const FakeCell& c : full) {
        if (kind_of(c) == 1 && layer_of(c) == 39) {
            CHECK(positions.insert(c.position).second);
        }
    }
    CHECK(positions.size() == 64);
}

TEST_CASE("Qwen fake KV: slice_rows drops leading groups") {
    const auto p = qwen4::model().fake_kv_policy();
    std::vector<std::byte> rows(p->rows_bytes(0, 70));
    for (std::size_t i = 0; i < rows.size(); ++i) {
        rows[i] = static_cast<std::byte>(i / 6400);  // each group's bytes its index
    }
    const std::vector<std::byte> tail = p->slice_rows(0, 70, 64, rows);
    REQUIRE(tail.size() == p->rows_bytes(64, 70));
    CHECK(tail.front() == std::byte{2});
    CHECK_THROWS_AS((void)p->slice_rows(0, 70, 48, rows), std::invalid_argument);
    CHECK_THROWS_AS((void)p->slice_rows(0, 70, 32, std::span(rows).first(6400)), std::invalid_argument);
}

TEST_CASE("Qwen fake KV: the point's cells, 30 GDN states, 10 index-key tails, the Engram conv history") {
    const auto p = qwen4::model().fake_kv_policy();
    const std::vector<FakeCell> cells = p->point_cells(100);
    std::size_t gdn = 0, tails = 0, conv = 0;
    for (const FakeCell& c : cells) {
        CHECK(c.position == 99);
        const std::uint64_t layer = layer_of(c);
        switch (kind_of(c)) {
            case 5:
                ++gdn;
                CHECK(layer % 4 != 3);
                break;
            case 6:
                ++tails;
                CHECK(layer % 4 == 3);
                break;
            case 7:
                ++conv;
                CHECK(layer == 1);
                break;
            default: FAIL("kind " << kind_of(c));
        }
    }
    CHECK(gdn == 30);
    CHECK(tails == 10);
    CHECK(conv == 1);
    for (const FakeCell& c : p->point_cells(0)) {
        CHECK(c.position == -1);
    }
}

TEST_CASE("Qwen fake reach: point_reach is the position, source 0 there only, in place only at the position") {
    qwen4::QwenReach r(2);
    CHECK(r.point_reach(0) == 0);
    r.fed(0, 37, false);
    r.fed(0, 1, true);
    CHECK(r.point_reach(0) == 38);
    CHECK(r.point_reach(1) == 0);
    CHECK(r.source(0, 38) == 0);
    CHECK_THROWS_AS((void)r.source(0, 37), std::invalid_argument);
    CHECK_THROWS_AS(r.restored(0, 32, false), std::invalid_argument);
    r.restored(0, 38, false);
    CHECK(r.point_reach(0) == 38);
    r.restored(0, 32, true);
    CHECK(r.point_reach(0) == 32);
    r.reset(0);
    CHECK(r.point_reach(0) == 0);
    CHECK_THROWS_AS(r.reset(2), std::invalid_argument);
    CHECK_THROWS_AS(qwen4::QwenReach(0), std::invalid_argument);
}

TEST_CASE("Qwen: reach_rule under --fake-backend is the fake's") {
    ttiom::engine::Config fake(ttiom::engine::ConfigOptions{.fake = true, .model = &qwen4::model()});
    fake.finish();
    const auto r = qwen4::model().reach_rule(fake, 1, 0);
    r->fed(0, 5, false);
    CHECK(r->point_reach(0) == 5);
}
