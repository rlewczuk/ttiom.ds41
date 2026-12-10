// SPDX-License-Identifier: Apache-2.0

// QSA/STATE's host half: the Backbone layer → QSA index mapping on the real config (real_config.hpp), S, QsaState's
// host bytes form, QSA's step tables (src/models/qwen4/dense/qsa_tables.hpp) and the test support's
// rope_permutation. Table expectations are written out by hand from QSA/STATE's Spec § Tables (R 32, N 4, S 256:
// set u's K rows start at 2u·256, its pooled rows at u·64, its tail slots at 3u).
// QSA/STAGE's host half: the stage's open refusals (check_qsa_args) and the golden-picks conversion (qsa_picks.hpp)
// on hand-written rows (suite host), and on golden s1 rows (suite host_golden, needs TTIOM_DATA_DIR).

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <set>
#include <span>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "models/qwen4/dense/args.hpp"
#include "models/qwen4/dense/qsa.hpp"
#include "models/qwen4/dense/qsa_state.hpp"
#include "models/qwen4/dense/qsa_tables.hpp"
#include "qsa_picks.hpp"
#include "real_config.hpp"
#include "rope_permutation.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/ops/row_write.hpp"

namespace {

namespace q = ttiom::models::qwen4;
namespace dense = ttiom::dense;
using ttiom::ops::skip_row;

constexpr int kR = 32, kSets = 4;
constexpr std::int64_t kS = 256;
constexpr std::uint32_t kSkip = skip_row;

const q::Qwen4Args& args() {
    static const q::Qwen4Args a = q::Qwen4Args::parse(ttiom::test::qwen4::kConfigJson);
    return a;
}

// A step of these rows (Session, position), Decode with per-row fields.
struct StepOf {
    std::vector<std::int32_t> tokens, sessions;
    std::vector<std::int64_t> positions;
    std::vector<dense::Mode> modes;

    void add(int set, std::int64_t first, int n) {
        for (int i = 0; i < n; ++i) {
            tokens.push_back(7);
            sessions.push_back(set);
            positions.push_back(first + i);
            modes.push_back(dense::Mode::Decode);
        }
    }
    dense::Step step() const {
        return {
            .mode = dense::Mode::Decode,
            .tokens = tokens,
            .start_pos = positions.empty() ? 0 : positions.front(),
            .logits = dense::Logits::None,
            .sessions = sessions,
            .positions = positions,
            .modes = modes};
    }
};

// The expected tables, every row padded until set.
struct Want {
    int R;
    q::QsaTables t;

    explicit Want(int rows) : R(rows) {
        const auto n = static_cast<std::size_t>(rows);
        t.positions.assign(n, 0);
        t.kv_rows.assign(2 * n, kSkip);
        t.pool_sources.assign(4 * n, kSkip);
        t.pool_positions.assign(n, 0);
        t.pooled_rows.assign(n, kSkip);
        t.tail_rows.assign(n, kSkip);
        t.row_kv_len.assign(n, 0);
        t.windows.assign(2 * n, 0);
        t.list_tails.assign(2 * n, 0);
    }
    // A valid row: position, K and V targets, row_kv_len, window, list tail; tail target (kSkip: none).
    void row(
        int r,
        std::uint32_t p,
        std::uint32_t k,
        std::uint32_t v,
        std::uint32_t tail,
        std::uint32_t kv_len,
        std::uint32_t window_start,
        std::uint32_t window_len,
        std::uint32_t list_end,
        std::uint32_t list_tc) {
        const auto i = static_cast<std::size_t>(r);
        t.positions[i] = p;
        t.kv_rows[i] = k;
        t.kv_rows[static_cast<std::size_t>(R) + i] = v;
        t.tail_rows[i] = tail;
        t.row_kv_len[i] = kv_len;
        t.windows[2 * i] = window_start;
        t.windows[2 * i + 1] = window_len;
        t.list_tails[2 * i] = list_end;
        t.list_tails[2 * i + 1] = list_tc;
    }
    // A row closing a block: the 4 sources, the RoPE position, the pooled target.
    void pool(int r, std::vector<std::uint32_t> sources, std::uint32_t position, std::uint32_t target) {
        const auto i = static_cast<std::size_t>(r);
        for (std::size_t j = 0; j < 4; ++j) {
            t.pool_sources[4 * i + j] = sources[j];
        }
        t.pool_positions[i] = position;
        t.pooled_rows[i] = target;
    }
};

void check_field(const char* name, const std::vector<std::uint32_t>& got, const std::vector<std::uint32_t>& want) {
    CAPTURE(name);
    REQUIRE(got.size() == want.size());
    int wrong = 0;
    for (std::size_t i = 0; i < got.size() && wrong < 8; ++i) {
        if (got[i] != want[i]) {
            CAPTURE(i);
            CHECK(got[i] == want[i]);
            ++wrong;
        }
    }
    CHECK(wrong == 0);
}

void check_tables(const q::QsaTables& got, const Want& want, std::uint32_t kv_len, std::uint32_t kv_start) {
    check_field("positions", got.positions, want.t.positions);
    check_field("kv_rows", got.kv_rows, want.t.kv_rows);
    check_field("pool_sources", got.pool_sources, want.t.pool_sources);
    check_field("pool_positions", got.pool_positions, want.t.pool_positions);
    check_field("pooled_rows", got.pooled_rows, want.t.pooled_rows);
    check_field("tail_rows", got.tail_rows, want.t.tail_rows);
    check_field("row_kv_len", got.row_kv_len, want.t.row_kv_len);
    check_field("windows", got.windows, want.t.windows);
    check_field("list_tails", got.list_tails, want.t.list_tails);
    CHECK(got.kv_len == kv_len);
    CHECK(got.kv_start == kv_start);
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("qsa_index: rank in qsa_layers; a GDN layer or one outside the stack throws") {
        CHECK(q::kQsaLayers == 10);
        CHECK(q::qsa_index(args(), 3) == 0);
        CHECK(q::qsa_index(args(), 7) == 1);
        CHECK(q::qsa_index(args(), 39) == 9);
        for (const int layer : {0, 38, -1, 40}) {
            CAPTURE(layer);
            CHECK_THROWS_AS((void)q::qsa_index(args(), layer), std::invalid_argument);
        }
    }

    TEST_CASE("qsa_rows: C rounded up to 128") {
        CHECK(q::qsa_rows(4000) == 4096);
        CHECK(q::qsa_rows(128) == 128);
        CHECK(q::qsa_rows(129) == 256);
        CHECK(q::qsa_rows(1) == 128);
        CHECK(q::qsa_rows(131072) == 131072);
        CHECK_THROWS_AS((void)q::qsa_rows(0), std::invalid_argument);
    }

    TEST_CASE("QsaState::bytes_for: 10 · (4·S·256·b + S/4·128·b + 1,536), no N") {
        CHECK(q::QsaState::bytes_for({131072, {ttnn::DataType::BFLOAT8_B, 2}}) == 1'470'643'200U);
        CHECK(q::QsaState::bytes_for({131072, {ttnn::DataType::BFLOAT16, 3}}) == 2'768'256'000U);
        // C = 4,000: S = 4,096 → 10 · (4,096 · 1,122 + 1,536) bfp8_b, 10 · (4,096 · 2,112 + 1,536) bf16.
        CHECK(q::QsaState::bytes_for({4000, {ttnn::DataType::BFLOAT8_B, 2}}) == 45'972'480U);
        CHECK(q::QsaState::bytes_for({4000, {ttnn::DataType::BFLOAT16, 3}}) == 86'522'880U);
    }

    TEST_CASE("qsa_tables: decode rows at sets 0 and 3, P mod 4 = 0 … 3") {
        // One row each at set 0 (K rows 0 + p, V 256 + p) and set 3 (K 1,536 + p, V 1,792 + p; pooled from 192,
        // tails at 9).
        SUBCASE("P = 4: the block's first row; tail slot 0") {
            StepOf s;
            s.add(0, 4, 1);
            s.add(3, 4, 1);
            Want w(kR);
            w.row(0, 4, 4, 260, 0, 1, 0, 1, 1, 1);
            w.row(1, 4, 1540, 1796, 9, 193, 192, 1, 193, 1);
            check_tables(q::qsa_tables(s.step(), kR, kSets, kS), w, 193, 0);
        }
        SUBCASE("P = 5: tail slot 1") {
            StepOf s;
            s.add(0, 5, 1);
            s.add(3, 5, 1);
            Want w(kR);
            w.row(0, 5, 5, 261, 1, 1, 0, 1, 1, 2);
            w.row(1, 5, 1541, 1797, 10, 193, 192, 1, 193, 2);
            check_tables(q::qsa_tables(s.step(), kR, kSets, kS), w, 193, 0);
        }
        SUBCASE("P = 6: tail slot 2") {
            StepOf s;
            s.add(0, 6, 1);
            s.add(3, 6, 1);
            Want w(kR);
            w.row(0, 6, 6, 262, 2, 1, 0, 1, 1, 3);
            w.row(1, 6, 1542, 1798, 11, 193, 192, 1, 193, 3);
            check_tables(q::qsa_tables(s.step(), kR, kSets, kS), w, 193, 0);
        }
        SUBCASE("P = 7: closes block 1 from the 3 tail slots and the row; no tail write") {
            StepOf s;
            s.add(0, 7, 1);
            s.add(3, 7, 1);
            Want w(kR);
            w.row(0, 7, 7, 263, kSkip, 2, 0, 2, 2, 0);
            w.pool(0, {32, 33, 34, 0}, 4, 1);
            w.row(1, 7, 1543, 1799, kSkip, 194, 192, 2, 194, 0);
            w.pool(1, {41, 42, 43, 1}, 4, 193);
            check_tables(q::qsa_tables(s.step(), kR, kSets, kS), w, 194, 0);
        }
    }

    TEST_CASE("qsa_tables: Rows32, one set's 32 rows from P = 66") {
        // Set 3, positions 66 … 97: K 1,602 + r, V 1,858 + r; blocks 16 … 23 close at rows 1, 5, …, 29.
        StepOf s;
        s.add(3, 66, 32);
        Want w(kR);
        for (int r = 0; r < 32; ++r) {
            const auto p = static_cast<std::uint32_t>(66 + r);
            const std::uint32_t tail = p >= 96 ? 9 + (p - 96) : kSkip;  // the last unfinished block: 96, 97
            w.row(
                r,
                p,
                1602 + p - 66,
                1858 + p - 66,
                tail,
                192 + (p + 1) / 4,
                192,
                (p + 1) / 4,
                192 + (p + 1) / 4,
                (p + 1) % 4);
        }
        w.pool(1, {41, 42, 0, 1}, 64, 208);  // block 16: positions 64, 65 from tail slots 0, 1; 66, 67 rows 0, 1
        for (int b = 17; b <= 23; ++b) {
            const auto r = static_cast<std::uint32_t>(4 * b + 3 - 66);
            w.pool(
                static_cast<int>(r),
                {r - 3, r - 2, r - 1, r},
                static_cast<std::uint32_t>(4 * b),
                static_cast<std::uint32_t>(192 + b));
        }
        CHECK(w.t.tail_rows[30] == 9);
        CHECK(w.t.tail_rows[31] == 10);
        check_tables(q::qsa_tables(s.step(), kR, kSets, kS), w, 216, 192);
    }

    TEST_CASE("qsa_tables: 8 rows of set 3 from P = 7 (mod 3) and from P = 8 (mod 0)") {
        // Set 3: K 1,536 + p, V 1,792 + p, pooled from 192, tail slots 9 … 11 (sources R + 9 … R + 11 = 41 … 43).
        SUBCASE("P = 7: block 1 from all 3 tail slots and row 0, block 2 from rows 1 … 4; tails 12 … 14") {
            StepOf s;
            s.add(3, 7, 8);
            Want w(kR);
            w.row(0, 7, 1543, 1799, kSkip, 194, 192, 2, 194, 0);
            w.row(1, 8, 1544, 1800, kSkip, 194, 192, 2, 194, 1);
            w.row(2, 9, 1545, 1801, kSkip, 194, 192, 2, 194, 2);
            w.row(3, 10, 1546, 1802, kSkip, 194, 192, 2, 194, 3);
            w.row(4, 11, 1547, 1803, kSkip, 195, 192, 3, 195, 0);
            w.row(5, 12, 1548, 1804, 9, 195, 192, 3, 195, 1);
            w.row(6, 13, 1549, 1805, 10, 195, 192, 3, 195, 2);
            w.row(7, 14, 1550, 1806, 11, 195, 192, 3, 195, 3);
            w.pool(0, {41, 42, 43, 0}, 4, 193);
            w.pool(4, {1, 2, 3, 4}, 8, 194);
            check_tables(q::qsa_tables(s.step(), kR, kSets, kS), w, 195, 192);
        }
        SUBCASE("P = 8: no tail sources, blocks 2 and 3 from rows; no tail write") {
            StepOf s;
            s.add(3, 8, 8);
            Want w(kR);
            w.row(0, 8, 1544, 1800, kSkip, 194, 192, 2, 194, 1);
            w.row(1, 9, 1545, 1801, kSkip, 194, 192, 2, 194, 2);
            w.row(2, 10, 1546, 1802, kSkip, 194, 192, 2, 194, 3);
            w.row(3, 11, 1547, 1803, kSkip, 195, 192, 3, 195, 0);
            w.row(4, 12, 1548, 1804, kSkip, 195, 192, 3, 195, 1);
            w.row(5, 13, 1549, 1805, kSkip, 195, 192, 3, 195, 2);
            w.row(6, 14, 1550, 1806, kSkip, 195, 192, 3, 195, 3);
            w.row(7, 15, 1551, 1807, kSkip, 196, 192, 4, 196, 0);
            w.pool(3, {0, 1, 2, 3}, 8, 194);
            w.pool(7, {4, 5, 6, 7}, 12, 195);
            check_tables(q::qsa_tables(s.step(), kR, kSets, kS), w, 196, 192);
        }
    }

    TEST_CASE("qsa_tables: a chunk at R 512 from P = 5, 96 valid rows (v1 fields), padding after") {
        std::vector<std::int32_t> tokens(96, 7);
        const dense::Step step{
            .mode = dense::Mode::Prefill, .tokens = tokens, .start_pos = 5, .logits = dense::Logits::None};
        Want w(512);
        for (int r = 0; r < 96; ++r) {
            const auto p = static_cast<std::uint32_t>(5 + r);
            const std::uint32_t tail = p >= 100 ? p - 100 : kSkip;  // P_end 101: the block from 100
            w.row(r, p, p, 256 + p, tail, (p + 1) / 4, 0, (p + 1) / 4, (p + 1) / 4, (p + 1) % 4);
        }
        w.pool(2, {512, 0, 1, 2}, 4, 1);  // block 1: position 4 from tail slot 0 (source R + 0)
        for (std::uint32_t b = 2; b <= 24; ++b) {
            const std::uint32_t r = 4 * b + 3 - 5;
            w.pool(static_cast<int>(r), {r - 3, r - 2, r - 1, r}, 4 * b, b);
        }
        CHECK(w.t.tail_rows[95] == 0);
        check_tables(q::qsa_tables(step, 512, kSets, kS), w, 25, 0);
    }

    TEST_CASE("qsa_tables: Score16, 16 rows of set 1 from P = 61 beside decode rows of sets 0 and 3") {
        StepOf s;
        s.add(1, 61, 16);  // rows 0 … 15, positions 61 … 76: K 512 + p, V 768 + p, pooled from 64, tails at 3
        s.add(0, 10, 1);   // row 16
        s.add(3, 200, 1);  // row 17
        Want w(kR);
        for (int r = 0; r < 16; ++r) {
            const auto p = static_cast<std::uint32_t>(61 + r);
            const std::uint32_t tail = p == 76 ? 3 : kSkip;  // P_end 77: the block from 76
            w.row(r, p, 512 + p, 768 + p, tail, 64 + (p + 1) / 4, 64, (p + 1) / 4, 64 + (p + 1) / 4, (p + 1) % 4);
        }
        w.pool(2, {35, 0, 1, 2}, 60, 79);  // block 15: position 60 from set 1's tail slot 0 (32 + 3)
        w.pool(6, {3, 4, 5, 6}, 64, 80);
        w.pool(10, {7, 8, 9, 10}, 68, 81);
        w.pool(14, {11, 12, 13, 14}, 72, 82);
        w.row(16, 10, 10, 266, 2, 2, 0, 2, 2, 3);
        w.row(17, 200, 1736, 1992, 9, 242, 192, 50, 242, 1);
        check_tables(q::qsa_tables(s.step(), kR, kSets, kS), w, 3 * 64 + 50, 0);
    }

    TEST_CASE("qsa_tables: a call completing no block, 2 rows of set 2 from P = 1") {
        StepOf s;
        s.add(2, 1, 2);
        Want w(kR);
        w.row(0, 1, 1025, 1281, 7, 128, 128, 0, 128, 2);
        w.row(1, 2, 1026, 1282, 8, 128, 128, 0, 128, 3);
        check_tables(q::qsa_tables(s.step(), kR, kSets, kS), w, 128, 128);
    }

    TEST_CASE("qsa_tables: an empty step is all padding, kv_len 1, kv_start 0") {
        StepOf s;
        check_tables(q::qsa_tables(s.step(), kR, kSets, kS), Want(kR), 1, 0);
    }

    TEST_CASE("qsa_tables: refusals") {
        const auto refused = [](const StepOf& s, int R = kR, std::int64_t S = kS) {
            CHECK_THROWS_AS((void)q::qsa_tables(s.step(), R, kSets, S), std::invalid_argument);
        };
        SUBCASE("set 4") {
            StepOf s;
            s.add(4, 0, 1);
            refused(s);
        }
        SUBCASE("set -1") {
            StepOf s;
            s.add(-1, 0, 1);
            refused(s);
        }
        SUBCASE("a set's rows split by another set's row") {
            StepOf s;
            s.add(1, 5, 1);
            s.add(2, 5, 1);
            s.add(1, 6, 1);
            refused(s);
        }
        SUBCASE("positions 5, 7 of one set") {
            StepOf s;
            s.add(1, 5, 1);
            s.add(1, 7, 1);
            refused(s);
        }
        SUBCASE("p = S") {
            StepOf s;
            s.add(0, kS - 1, 2);
            refused(s);
        }
        SUBCASE("p < 0") {
            StepOf s;
            s.add(0, -1, 1);
            refused(s);
        }
        SUBCASE("rows > R") {
            StepOf s;
            s.add(0, 0, kR + 1);
            refused(s);
        }
        SUBCASE("S = 200") {
            StepOf s;
            s.add(0, 0, 1);
            refused(s, kR, 200);
        }
    }

    // Expected values from python/src/ttiom/qwen4/convert/stored.py's rope_permutation (QWEN-PACKS, at 229e8379),
    // generated 2026-12-09 with `uv run --project python python -c 'from ttiom.qwen4.convert.stored import …'`.
    TEST_CASE("rope_permutation: equals stored.py's; apply then inverse is the identity; refusals") {
        namespace t = ttiom::test::qwen4;
        CHECK(t::rope_permutation(4, 2) == std::vector<int>{2, 3, 0, 1});
        CHECK(t::rope_permutation(6, 4) == std::vector<int>{4, 5, 0, 2, 1, 3});
        CHECK(t::rope_permutation(8, 8) == std::vector<int>{0, 4, 1, 5, 2, 6, 3, 7});
        const std::vector<int> p128 = t::rope_permutation(128, 64);
        REQUIRE(p128.size() == 128);
        CHECK(p128[0] == 64);
        CHECK(p128[63] == 127);
        CHECK(p128[64] == 0);
        CHECK(p128[65] == 32);
        CHECK(p128[127] == 63);
        const std::vector<int> p256 = t::rope_permutation(256, 64);
        REQUIRE(p256.size() == 256);
        CHECK(p256[0] == 64);
        CHECK(p256[191] == 255);
        CHECK(p256[192] == 0);
        CHECK(p256[193] == 32);
        CHECK(p256[255] == 63);

        std::mt19937 gen(3);
        std::uniform_real_distribution<float> dist(-1, 1);
        std::vector<float> rows(2 * 256);
        for (float& x : rows) {
            x = dist(gen);
        }
        std::vector<float> moved = rows;
        t::permute_rows(moved, 256, 64);
        CHECK(moved[0] == rows[64]);
        CHECK(moved[256 + 193] == rows[256 + 32]);
        CHECK(moved != rows);
        t::unpermute_rows(moved, 256, 64);
        CHECK(moved == rows);

        CHECK_THROWS_AS((void)t::rope_permutation(3, 1), std::invalid_argument);
        CHECK_THROWS_AS((void)t::rope_permutation(4, 6), std::invalid_argument);
        CHECK_THROWS_AS((void)t::rope_permutation(4, 0), std::invalid_argument);
        std::vector<float> ragged(300);
        CHECK_THROWS_AS(t::permute_rows(ragged, 256, 64), std::invalid_argument);
    }

    TEST_CASE("check_qsa_args: the real config opens; each of the ten values changed is refused, naming it") {
        CHECK_NOTHROW(q::check_qsa_args(args()));
        const std::vector<std::pair<std::string, std::function<void(q::Qwen4Args&)>>> changes = {
            {"num_attention_heads 8", [](q::Qwen4Args& a) { a.num_attention_heads = 8; }},
            {"num_key_value_heads 4", [](q::Qwen4Args& a) { a.num_key_value_heads = 4; }},
            {"head_dim 128", [](q::Qwen4Args& a) { a.head_dim = 128; }},
            {"indexer_n_heads 8", [](q::Qwen4Args& a) { a.indexer_n_heads = 8; }},
            {"indexer_kv_heads 2", [](q::Qwen4Args& a) { a.indexer_kv_heads = 2; }},
            {"indexer_head_dim 64", [](q::Qwen4Args& a) { a.indexer_head_dim = 64; }},
            {"indexer_compress_ratio 8", [](q::Qwen4Args& a) { a.indexer_compress_ratio = 8; }},
            {"indexer_budget 1024", [](q::Qwen4Args& a) { a.indexer_budget = 1024; }},
            {"partial_rotary_factor 256·0.5 = 128", [](q::Qwen4Args& a) { a.partial_rotary_factor = 0.5; }},
            {"output_gate_type swish", [](q::Qwen4Args& a) { a.output_gate_type = "swish"; }},
        };
        for (const auto& [want, change] : changes) {
            CAPTURE(want);
            q::Qwen4Args a = args();
            change(a);
            std::string what;
            try {
                q::check_qsa_args(a);
            } catch (const std::invalid_argument& e) {
                what = e.what();
            }
            CAPTURE(what);
            CHECK(what.find(want) != std::string::npos);
        }
    }

    TEST_CASE("qsa_score_rows: the largest multiple of 32 dividing R in 64 MiB of [B, T] bf16; refusals") {
        constexpr std::uint64_t S = 131072;
        const auto T = [&](std::uint64_t N) { return (N * S / 4) + 32; };  // QsaState's pooled rows
        CHECK(q::qsa_score_rows(512, T(1)) == 512);                        // 33.6 MB
        CHECK(q::qsa_score_rows(512, T(2)) == 256);                        // 512 rows: 67,141,632 B > 64 MiB
        CHECK(q::qsa_score_rows(32, T(2)) == 32);
        CHECK(q::qsa_score_rows(512, T(4)) == 128);
        CHECK(q::qsa_score_rows(96, T(2)) == 96);  // 96 · 65,568 · 2 fits
        CHECK(q::qsa_score_rows(480, T(2)) == 480);
        CHECK(q::qsa_score_rows(512, 65536) == 512);  // exactly 64 MiB fits
        CHECK(q::qsa_score_rows(512, 65537) == 256);
        CHECK(q::qsa_score_rows(160, 2'000'000) == 32);  // none fits (128 MB at 32): 32 rows still
        for (const auto& [R, t] : {std::pair<std::uint32_t, std::uint64_t>{0, 32}, {48, 32}, {512, 0}}) {
            CAPTURE(R);
            CHECK_THROWS_AS(q::qsa_score_rows(R, t), std::invalid_argument);
        }
    }

    TEST_CASE("golden_block_picks: blocks in golden's order + base, then -1; refusals") {
        namespace t = ttiom::test::qwen4;
        const auto row_of = [](const std::vector<std::int64_t>& blocks, std::vector<std::int64_t> tail) {
            std::vector<std::int64_t> row(t::kBudget + 3, -1);
            for (std::size_t i = 0; i < blocks.size(); ++i) {
                for (std::int64_t j = 0; j < t::kBlock; ++j) {
                    row[(i * t::kBlock) + static_cast<std::size_t>(j)] = (blocks[i] * t::kBlock) + j;
                }
            }
            std::copy(tail.begin(), tail.end(), row.begin() + t::kBudget);
            return row;
        };
        const auto expect = [](std::vector<std::int32_t> head) {
            head.resize(static_cast<std::size_t>(t::kQsaPicks), -1);
            return head;
        };
        // An s1-like row at p = 26: every complete block 0 … 5, shuffled, and 3 tail entries.
        const std::vector<std::int64_t> s1 = row_of({0, 5, 2, 3, 1, 4}, {24, 25, 26});
        CHECK(t::golden_block_picks(s1, 0) == expect({0, 5, 2, 3, 1, 4}));
        CHECK(t::golden_block_picks(s1, 2 * 4096) == expect({8192, 8197, 8194, 8195, 8193, 8196}));
        // A sparse row of 512 blocks: every third block from 7, reversed; no −1 left among the picks.
        std::vector<std::int64_t> sparse;
        for (std::int64_t k = 511; k >= 0; --k) {
            sparse.push_back(7 + (3 * k));
        }
        const std::vector<std::int32_t> got = t::golden_block_picks(row_of(sparse, {-1, -1, -1}), 32768);
        REQUIRE(got.size() == static_cast<std::size_t>(t::kQsaPicks));
        CHECK(got.front() == 32768 + 7 + (3 * 511));
        CHECK(got.back() == 32768 + 7);
        CHECK(std::is_sorted(got.rbegin(), got.rend()));
        // No block: all −1.
        CHECK(t::golden_block_picks(row_of({}, {0, 1, -1}), 4) == expect({}));

        std::vector<std::int64_t> bad = s1;
        bad[5] = 22;  // the run 20, 22, …
        CHECK_THROWS_AS((void)t::golden_block_picks(bad, 0), std::invalid_argument);
        bad = s1;
        bad[4] = 21;  // a run from 21
        CHECK_THROWS_AS((void)t::golden_block_picks(bad, 0), std::invalid_argument);
        bad = row_of({0, 0}, {});
        CHECK_THROWS_AS((void)t::golden_block_picks(bad, 0), std::invalid_argument);  // block 0 twice
        bad = row_of({0, 1}, {});
        std::fill(bad.begin(), bad.begin() + 4, -1);  // a block after −1
        CHECK_THROWS_AS((void)t::golden_block_picks(bad, 0), std::invalid_argument);
        CHECK_THROWS_AS(
            (void)t::golden_block_picks(std::vector<std::int64_t>(t::kBudget, -1), 0), std::invalid_argument);
    }
}

TEST_SUITE("host_golden") {
    // s1 picks every complete block, so each row's lanes are, as a set, blocks 0 … ⌊(p + 1)/4⌋ − 1 + base, in the
    // order of golden's first occurrences.
    TEST_CASE("golden_picks: s1 layer 3 at positions 2, 3, 7, 63, 103, sets 0 and 2") {
        namespace t = ttiom::test::qwen4;
        const t::Golden g = t::Golden::open("s1");
        constexpr std::int64_t S = 131072;
        const std::vector<std::int64_t> positions = {2, 3, 7, 63, 103};
        for (const int set : {0, 2}) {
            CAPTURE(set);
            const std::vector<int> sets(positions.size(), set);
            const std::vector<std::int32_t> got = t::golden_picks(g, 3, positions, sets, S);
            REQUIRE(got.size() == positions.size() * static_cast<std::size_t>(t::kQsaPicks));
            const auto base = static_cast<std::int32_t>(set * S / 4);
            for (std::size_t r = 0; r < positions.size(); ++r) {
                const std::int64_t p = positions[r];
                CAPTURE(p);
                const std::span<const std::int32_t> lanes(got.data() + (r * t::kQsaPicks), t::kQsaPicks);
                const auto n = static_cast<std::size_t>((p + 1) / 4);
                std::set<std::int32_t> want;
                for (std::size_t b = 0; b < n; ++b) {
                    want.insert(base + static_cast<std::int32_t>(b));
                }
                CHECK(std::set<std::int32_t>(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(n)) == want);
                CHECK(std::all_of(lanes.begin() + static_cast<std::ptrdiff_t>(n), lanes.end(), [](std::int32_t v) {
                    return v == -1;
                }));
                const t::HostTensor<std::int64_t> row = g.index_rows(3, "indexer.topk", p, 1);
                std::vector<std::int32_t> order;
                for (std::size_t i = 0; i < static_cast<std::size_t>(t::kBudget); i += t::kBlock) {
                    if (row.data[i] >= 0 &&
                        std::find(order.begin(), order.end(), base + row.data[i] / t::kBlock) == order.end()) {
                        order.push_back(base + static_cast<std::int32_t>(row.data[i] / t::kBlock));
                    }
                }
                CHECK(
                    std::vector<std::int32_t>(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(n)) == order);
            }
        }
        CHECK_THROWS_AS((void)t::golden_picks(g, 3, positions, std::vector<int>{0}, S), std::invalid_argument);
    }
}
