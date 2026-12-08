// SPDX-License-Identifier: Apache-2.0

// DeepSeek's KvPolicy (docs/MODELS.md § 6.6): format 1's sizes against the Epic's literals (006-CACHE/KV-IO spec
// § Byte layout) and against deepseek::kv_io, their independent owner on the device; the fake's cells.

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "support/deepseek/dense_model_config.hpp"
#include "models/deepseek/dense/kv_io.hpp"
#include "models/deepseek/dense/layer_table.hpp"
#include "models/deepseek/dense/model_args.hpp"
#include "models/deepseek/kv_policy.hpp"
#include "models/deepseek/model.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/engine/kv_policy.hpp"

namespace {

namespace deepseek = ttiom::models::deepseek;
using ttiom::engine::FakeCell;
using ttiom::engine::FakeKvPolicy;
using ttiom::engine::KvPolicy;

// A finished fake Config (DeepSeek's kv_policy reads none of its keys).
const ttiom::engine::Config& config() {
    static const ttiom::engine::Config c = [] {
        ttiom::engine::ConfigOptions o;
        o.fake = true;
        o.topology.emplace();
        for (int core = 0; core < 8; ++core) {
            o.topology->cores.push_back({core});
        }
        o.model_dir_env = "";
        ttiom::engine::Config made(o);
        made.finish();
        return made;
    }();
    return c;
}

std::unique_ptr<KvPolicy> device_policy() { return deepseek::model().kv_policy(config()); }

const deepseek::KvLayout& layout_of(const KvPolicy& p) {
    const auto* f = dynamic_cast<const deepseek::Format1Policy*>(&p);
    REQUIRE(f != nullptr);
    return f->layout();
}

std::uint64_t tag(std::uint64_t kind, std::uint64_t layer) { return (kind << 32) | layer; }

}  // namespace

TEST_SUITE("kv") {
    TEST_CASE("KV: rows_bytes and point_bytes of the device layout") {
        const std::unique_ptr<KvPolicy> p = device_policy();
        // 512 positions: 3 ratio-2 sources × 256 rows × (1,024 + 256) + 512 rows × 1,280.
        CHECK(p->rows_bytes(0, 512) == 1'638'400);
        CHECK(p->rows_bytes(512, 1024) == 1'638'400);
        // [0, 7): 3 ratio-2 rows per ratio-2 source, 7 ratio-1 rows.
        CHECK(p->rows_bytes(0, 7) == 3 * 3 * 1'280 + 7 * 1'280);
        CHECK(p->rows_bytes(0, 7) == 20'480);
        CHECK(p->rows_bytes(6, 7) == 1'280);
        CHECK(p->rows_bytes(4, 4) == 0);
        // 40 layers × 127 positions × 1,024 B; odd R adds 3 states of 4,096 B.
        CHECK(p->point_bytes(0) == 5'201'920);
        CHECK(p->point_bytes(4096) == 5'201'920);
        CHECK(p->point_bytes(4097) == 5'214'208);
        CHECK_THROWS_AS((void)p->rows_bytes(-2, 4), std::invalid_argument);
        CHECK_THROWS_AS((void)p->rows_bytes(6, 4), std::invalid_argument);
        CHECK_THROWS_AS((void)p->point_bytes(-1), std::invalid_argument);
    }

    TEST_CASE("KV: DeepSeek's format, alignment and readable R") {
        const std::unique_ptr<KvPolicy> p = device_policy();
        CHECK(p->format() == 1);
        CHECK(p->row_align() == 2);
        CHECK(p->readable(0, 0));
        CHECK(p->readable(4096, 4097));
        CHECK(p->readable(4097, 4097));  // odd only at the position
        CHECK_FALSE(p->readable(4095, 4097));
        CHECK_FALSE(p->readable(4098, 4097));
        CHECK_FALSE(p->readable(-2, 4097));
    }

    // 006-CACHE/KV-IO/KV-BACKEND acceptance § Interface: the literals of the Epic's § Byte layout.
    TEST_CASE("device_kv_layout: format 1 over the model's LayerTable, sizes as kv_io's") {
        const auto args = ttiom::models::deepseek::ModelArgs::parse(ttiom::test::dense::kModelConfigJson);
        const std::unique_ptr<KvPolicy> p = device_policy();
        const deepseek::KvLayout& l = layout_of(*p);
        CHECK(l.format == 1);
        const std::vector<std::pair<int, int>> want{{2, 2}, {8, 2}, {14, 2}, {20, 1}};
        REQUIRE(l.sources.size() == want.size());
        for (std::size_t i = 0; i < want.size(); ++i) {
            CHECK(l.sources[i].layer == want[i].first);
            CHECK(l.sources[i].ratio == want[i].second);
            CHECK(l.sources[i].kv_row_bytes == 1'024);
            CHECK(l.sources[i].key_row_bytes == 256);
        }
        CHECK(l.ring_layers == 40);
        CHECK(l.ring_positions == 127);
        CHECK(l.ring_row_bytes == 1'024);
        CHECK(l.state_bytes == 4'096);
        for (const int sessions : {1, 4}) {
            CAPTURE(sessions);
            const auto table = ttiom::models::deepseek::LayerTable::build(args, 131'072, 2'048, sessions);
            namespace kv_io = ttiom::models::deepseek::kv_io;
            CHECK(p->rows_bytes(0, 512) == kv_io::rows_bytes(table, 0, 512));
            for (const std::int64_t R : {4'096, 4'095}) {
                CAPTURE(R);
                CHECK(p->point_bytes(R) == kv_io::point_bytes(table, R));
            }
        }
    }

    TEST_CASE("KV: DeepSeek's fake cells, 16 B each, as format 1 at 16-B rows") {
        const std::unique_ptr<FakeKvPolicy> f = deepseek::model().fake_kv_policy();
        CHECK(f->format() == 1);
        CHECK(f->row_align() == 2);
        for (const std::int64_t R : {4096, 4097, 7}) {
            CAPTURE(R);
            CHECK(f->row_cells(0, R).size() * 16 == f->rows_bytes(0, R));
            CHECK(f->row_cells(2, R).size() * 16 == f->rows_bytes(2, R));
            CHECK(f->point_cells(R).size() * 16 == f->point_bytes(R));
        }
        // 3 ratio-2 sources × 2 kinds × 2 rows + 1 ratio-1 source × 2 kinds × 5 rows; 40 × 127 ring and 3 states.
        CHECK(f->rows_bytes(0, 5) == 16 * (3 * 2 * 2 + 2 * 5));
        CHECK(f->point_bytes(4097) == 16 * (40 * 127 + 3));
        CHECK(f->point_bytes(4096) == 16 * 40 * 127);

        // Rows [2, 5): layer 2's kv rows 1 (position 3), then its key row; layer 20's kv rows 2, 3, 4.
        const std::vector<FakeCell> rows = f->row_cells(2, 5);
        REQUIRE(rows.size() == 3 * 2 + 2 * 3);
        CHECK(rows[0].tag == tag(1, 2));
        CHECK(rows[0].position == 3);
        CHECK(rows[1].tag == tag(2, 2));
        CHECK(rows[1].position == 3);
        CHECK(rows[6].tag == tag(1, 20));
        CHECK(rows[6].position == 2);
        CHECK(rows[11].tag == tag(2, 20));
        CHECK(rows[11].position == 4);

        // The point at 5: per layer positions −122 .. 4 (zeros below 0), then the states of 2, 8, 14 at 4.
        const std::vector<FakeCell> point = f->point_cells(5);
        REQUIRE(point.size() == 40 * 127 + 3);
        CHECK(point[0].tag == tag(3, 0));
        CHECK(point[0].position < 0);
        CHECK(point[126].position == 4);
        CHECK(point[127].tag == tag(3, 1));
        CHECK(point[40 * 127].tag == tag(4, 2));
        CHECK(point[40 * 127].position == 4);
        CHECK(point[40 * 127 + 2].tag == tag(4, 14));
    }

    TEST_CASE("slice_rows: rows [first, end) out of [begin, end), per source kv then key rows") {
        deepseek::KvLayout l;
        l.sources = {
            deepseek::KvSource{.layer = 2, .ratio = 2, .kv_row_bytes = 4, .key_row_bytes = 2},
            deepseek::KvSource{.layer = 20, .ratio = 1, .kv_row_bytes = 3, .key_row_bytes = 1}};
        const deepseek::Format1Policy p(l);
        // Each byte names (source, kind, row index).
        const auto rows = [&](std::int64_t first, std::int64_t end) {
            std::vector<std::byte> out;
            for (std::size_t k = 0; k < l.sources.size(); ++k) {
                const deepseek::KvSource& s = l.sources[k];
                for (const std::uint32_t kind : {0u, 1u}) {
                    for (std::int64_t j = first / s.ratio; j < end / s.ratio; ++j) {
                        for (std::uint32_t b = 0; b < (kind == 0 ? s.kv_row_bytes : s.key_row_bytes); ++b) {
                            out.push_back(static_cast<std::byte>(k * 64 + kind * 32 + static_cast<std::uint64_t>(j)));
                        }
                    }
                }
            }
            return out;
        };
        const std::vector<std::byte> all = rows(4, 21);
        CHECK(p.slice_rows(4, 21, 10, all) == rows(10, 21));
        CHECK(p.slice_rows(4, 21, 4, all) == all);
        CHECK(p.slice_rows(4, 21, 20, all) == rows(20, 21));
        CHECK_THROWS_AS(p.slice_rows(4, 21, 3, all), std::invalid_argument);
        CHECK_THROWS_AS(p.slice_rows(4, 21, 10, rows(4, 20)), std::invalid_argument);
    }
}
