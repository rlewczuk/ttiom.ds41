// SPDX-License-Identifier: Apache-2.0

// QSA/STATE's device half: QsaState (src/models/qwen4/dense/qsa_state.hpp) built directly on the real config
// (real_config.hpp) at a small C, no Model Directory: its forms and refusals, golden and synthetic state loaded
// through the device's write path and read back (support/qsa_state_io.hpp), and topk_large_indices' tie order as
// QSA's stage calls it.
// QSA/BREADTH: tile_row_bytes (support/qsa_state_io.hpp) against tt-metal's own TILE pages (packed and unpacked by
// ttnn's host tensors, which open the device context; hence here and not in the host suite).

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/host_buffer.hpp>
#include <ttnn/tensor/host_buffer/functions.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "device_fixture.hpp"
#include "models/qwen4/dense/args.hpp"
#include "models/qwen4/dense/qsa_state.hpp"
#include "models/qwen4/dense/qsa_tables.hpp"
#include "qsa_state_io.hpp"
#include "qwen4/golden.hpp"
#include "real_config.hpp"
#include "rope_permutation.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/ops/row_write.hpp"
#include "ttnn_compat/indexer_ops.hpp"

namespace {

namespace q = ttiom::models::qwen4;
namespace t = ttiom::test::qwen4;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::PageConfig;
using tt::tt_metal::TensorLayout;
using tt::tt_metal::TensorSpec;
using ttiom::test::dense::device;

constexpr q::KvFormat kBfp8{ttnn::DataType::BFLOAT8_B, 2}, kBf16{ttnn::DataType::BFLOAT16, 3};

const q::Qwen4Args& args() {
    static const q::Qwen4Args a = q::Qwen4Args::parse(ttiom::test::qwen4::kConfigJson);
    return a;
}

TensorSpec spec(ttnn::DataType dtype, ttnn::Layout layout, ttnn::Shape shape) {
    return {std::move(shape), TensorLayout(dtype, PageConfig(layout), MemoryConfig{})};
}

bool bitwise(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t j = 0; j < a.size(); ++j) {
        if (std::bit_cast<std::uint32_t>(a[j]) != std::bit_cast<std::uint32_t>(b[j])) {
            MESSAGE("first difference at " << j << ": " << a[j] << " vs " << b[j]);
            return false;
        }
    }
    return true;
}

float bf16(float x) {  // nearest even
    const auto b = std::bit_cast<std::uint32_t>(x);
    return std::bit_cast<float>(((b + 0x7FFF + ((b >> 16) & 1)) >> 16) << 16);
}

// What the state holds of HF-order rows [rows, width] whose heads of width `d` are RoPE-permuted on the device (d 0:
// not permuted), in HF order: permuted, rounded to bf16, for bfp8_b packed by tt-metal's host packer and unpacked,
// then unpermuted. One rule for K, V and pooled keys.
std::vector<float> stored(std::vector<float> v, int width, int d, ttnn::DataType dtype) {
    if (d != 0) {
        t::permute_rows(v, d, 64);
    }
    for (float& x : v) {
        x = bf16(x);
    }
    if (dtype == ttnn::DataType::BFLOAT8_B && !v.empty()) {
        const auto rows = static_cast<std::uint32_t>(v.size() / static_cast<std::size_t>(width));
        const std::uint32_t padded = (rows + 31) / 32 * 32;
        std::vector<float> tiles(std::size_t{padded} * static_cast<std::size_t>(width), 0.0F);
        std::copy(v.begin(), v.end(), tiles.begin());
        const ttnn::Tensor host = ttnn::Tensor::from_vector(
            tiles,
            spec(
                ttnn::DataType::BFLOAT8_B,
                ttnn::Layout::TILE,
                ttnn::Shape({1, 1, padded, static_cast<std::uint32_t>(width)})));
        const std::vector<float> back = host.to_vector<float>();
        std::copy_n(back.begin(), v.size(), v.begin());
    }
    if (d != 0) {
        t::unpermute_rows(v, d, 64);
    }
    return v;
}

void check_stored(const t::QsaRows& got, const t::QsaRows& in, ttnn::DataType dtype) {
    CHECK(bitwise(got.k, stored(in.k, 256, 256, dtype)));
    CHECK(bitwise(got.v, stored(in.v, 256, 0, dtype)));
    CHECK(bitwise(got.pooled, stored(in.pooled, 128, 128, dtype)));
}

std::vector<float> seeded(std::size_t n, std::uint32_t seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-3, 3);
    std::vector<float> v(n);
    for (float& x : v) {
        x = dist(gen);
    }
    return v;
}

void check_tensor(const ttnn::Tensor& x, const ttnn::Shape& shape, ttnn::DataType dtype, ttnn::Layout layout) {
    CHECK(x.logical_shape() == shape);
    CHECK(x.dtype() == dtype);
    CHECK(x.layout() == layout);
    CHECK(x.memory_config() == MemoryConfig{});
}

// One [32, 32] row-major page through ttnn's host tensors in a TILE dtype, as bytes; and back.
std::vector<std::byte> tile_page(ttnn::DataType dtype, const std::vector<float>& values) {
    const ttnn::Tensor host =
        ttnn::Tensor::from_vector(values, spec(dtype, ttnn::Layout::TILE, ttnn::Shape({1, 1, 32, 32})));
    std::vector<std::byte> out;
    if (dtype == ttnn::DataType::BFLOAT16) {
        const auto v = tt::tt_metal::host_buffer::get_as<bfloat16>(host);
        out.resize(v.size() * sizeof(bfloat16));
        std::memcpy(out.data(), v.data(), out.size());
    } else {
        const auto v = tt::tt_metal::host_buffer::get_as<std::uint32_t>(host);
        out.resize(v.size() * sizeof(std::uint32_t));
        std::memcpy(out.data(), v.data(), out.size());
    }
    return out;
}

std::vector<float> tile_values(ttnn::DataType dtype, const std::vector<std::byte>& bytes) {
    const TensorSpec s = spec(dtype, ttnn::Layout::TILE, ttnn::Shape({1, 1, 32, 32}));
    if (dtype == ttnn::DataType::BFLOAT16) {
        std::vector<bfloat16> v(bytes.size() / sizeof(bfloat16));
        std::memcpy(v.data(), bytes.data(), bytes.size());
        return ttnn::Tensor(tt::tt_metal::HostBuffer(std::move(v)), s).to_vector<float>();
    }
    std::vector<std::uint32_t> v(bytes.size() / sizeof(std::uint32_t));
    std::memcpy(v.data(), bytes.data(), bytes.size());
    return ttnn::Tensor(tt::tt_metal::HostBuffer(std::move(v)), s).to_vector<float>();
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("QsaState: forms at N 2, C 200 (S 256), both formats; refusals; make_qsa_state") {
        for (const q::KvFormat& f : {kBfp8, kBf16}) {
            CAPTURE(static_cast<int>(f.dtype));
            const q::QsaShape shape{200, f};
            q::QsaState s(args(), device(), shape, 2);
            CHECK(s.S() == 256);
            CHECK(s.sets() == 2);
            CHECK(s.format() == f);
            CHECK(s.bytes_per_session() == q::QsaState::bytes_for(shape));
            for (int i = 0; i < q::kQsaLayers; ++i) {
                CAPTURE(i);
                check_tensor(s.k(i), ttnn::Shape({2, 2, 256, 256}), f.dtype, ttnn::Layout::TILE);
                check_tensor(s.v(i), ttnn::Shape({2, 2, 256, 256}), f.dtype, ttnn::Layout::TILE);
                check_tensor(s.pooled(i), ttnn::Shape({1, 1, 2 * 64 + 32, 128}), f.dtype, ttnn::Layout::TILE);
                check_tensor(s.tail(i), ttnn::Shape({1, 1, 6, 128}), ttnn::DataType::FLOAT32, ttnn::Layout::ROW_MAJOR);
            }
            CHECK_NOTHROW(s.reset(1));
            CHECK_THROWS_AS(s.reset(2), std::invalid_argument);
            CHECK_THROWS_AS(s.reset(-1), std::invalid_argument);
            CHECK_THROWS_AS((void)s.k(10), std::invalid_argument);
            CHECK_THROWS_AS((void)s.tail(-1), std::invalid_argument);
        }
        const q::QsaShape shape{200, kBfp8};
        CHECK_THROWS_AS(q::QsaState(args(), device(), shape, 0), std::invalid_argument);
        CHECK_THROWS_AS(q::QsaState(args(), device(), {200, {ttnn::DataType::FLOAT32, 2}}, 1), std::invalid_argument);
        CHECK_THROWS_AS(q::QsaState(args(), device(), {0, kBfp8}, 1), std::invalid_argument);
        q::Qwen4Args narrow = args();
        narrow.head_dim = 128;
        CHECK_THROWS_AS(q::QsaState(narrow, device(), shape, 1), std::invalid_argument);
        CHECK(q::make_qsa_state(args(), device(), shape, 1, std::vector<int>{0}) == nullptr);
        CHECK(q::make_qsa_state(args(), device(), shape, 1, std::vector<int>{0, 3}) != nullptr);
        CHECK(q::make_qsa_state(args(), device(), shape, 1, std::nullopt) != nullptr);
    }

    // Golden s1's state at 64 (layers 3 and 39), then a synthetic state at P = 67, into set 1 of 2; set 0 untouched.
    // Compared in HF order: expected = unpermute(the format's rounding of permute(input)) (stored()).
    TEST_CASE("QsaState: round trip of golden and synthetic state into set 1, both formats") {
        const t::Golden g = t::Golden::open("s1");
        for (const q::KvFormat& f : {kBfp8, kBf16}) {
            CAPTURE(static_cast<int>(f.dtype));
            q::QsaState s(args(), device(), {200, f}, 2);
            const std::vector<int> layers{3, 39};
            std::vector<t::QsaBytes> before;
            for (const int L : layers) {
                before.push_back(t::read_qsa_bytes(s, q::qsa_index(args(), L), 0, s.S()));
            }
            for (const int L : layers) {
                CAPTURE(L);
                const int i = q::qsa_index(args(), L);
                const t::QsaRows in = t::golden_qsa_rows(g, L, 64);
                REQUIRE(in.k.size() == std::size_t{64} * 2 * 256);
                REQUIRE(in.pooled.size() == std::size_t{16} * 128);
                REQUIRE(in.tail.empty());
                t::load_qsa_rows(s, i, 1, in);
                check_stored(t::read_qsa_rows(s, i, 1, 64), in, f.dtype);
            }
            // P = 67: K/V rows 0 … 66, pooled blocks 0 … 15, tail slots 0 … 2 of distinct values.
            t::QsaRows syn{.R = 67};
            syn.k = seeded(std::size_t{67} * 512, 1);
            syn.v = seeded(syn.k.size(), 2);
            syn.pooled = seeded(std::size_t{16} * 128, 3);
            syn.tail = seeded(std::size_t{3} * 128, 4);
            const int i = q::qsa_index(args(), 39);
            t::load_qsa_rows(s, i, 1, syn);
            const t::QsaRows got = t::read_qsa_rows(s, i, 1, 67);
            check_stored(got, syn, f.dtype);
            CHECK(bitwise(got.tail, syn.tail));
            for (std::size_t j = 0; j < layers.size(); ++j) {
                CAPTURE(layers[j]);
                CHECK(t::read_qsa_bytes(s, q::qsa_index(args(), layers[j]), 0, s.S()) == before[j]);
            }
        }
    }

    // Stage step 8's call: k 512 over bf16 ROW_MAJOR scores [1, 1, 32, N·S/4 + 32] at N 4, S 16,384, windows from
    // qsa_tables (a decode row of set u at p = 4w − 1: window (u·S/4, w)), equal values spread over each window and a
    // higher value outside. Asserted: picks score-descending (the top-k values the host's), distinct, inside the
    // window, sentinels after min(k, w); equal on two calls; minus the start, identical for every start. The order
    // among tied scores is not asserted (user 2026-12-09): measured, it is a fixed interleave, not by lower id (width
    // 7, 2 at even offsets: 6, 4, 2, 0, 5, 3, 1; width 512, all equal: 511, 495, …, 271, 510, 494, …), and at width
    // 4,096 the 448 picks of the 2-group straddling pick 512 are not its lowest ids (largest 2,556).
    TEST_CASE("topk_large_indices: tie order inside QSA's windows") {
        constexpr int kSets = 4;
        constexpr std::int64_t kS = 16384;
        constexpr std::uint32_t kRows = 32, kT = (kSets * kS / 4) + 32, kK = 512;
        std::vector<std::uint32_t> windows(2 * kRows, 0);
        std::uint32_t r = 0;
        for (const std::uint32_t w : {7U, 512U, 513U, 4096U}) {
            for (const int u : {0, 1, 3}) {
                const std::vector<std::int32_t> tokens{7}, sessions{u};
                const std::vector<std::int64_t> positions{(4 * std::int64_t{w}) - 1};
                const std::vector<ttiom::dense::Mode> modes{ttiom::dense::Mode::Decode};
                const ttiom::dense::Step step{
                    .mode = ttiom::dense::Mode::Decode,
                    .tokens = tokens,
                    .start_pos = positions[0],
                    .logits = ttiom::dense::Logits::None,
                    .sessions = sessions,
                    .positions = positions,
                    .modes = modes};
                const q::QsaTables tables = q::qsa_tables(step, 32, kSets, kS);
                REQUIRE(tables.windows[0] == static_cast<std::uint32_t>(u * kS / 4));
                REQUIRE(tables.windows[1] == w);
                windows[2 * r] = tables.windows[0];
                windows[(2 * r) + 1] = tables.windows[1];
                ++r;
            }
        }
        REQUIRE(r == 12);
        const std::vector<float> scores = t::tie_scores(windows, kT);
        std::vector<bfloat16> bf(scores.size());
        for (std::size_t j = 0; j < scores.size(); ++j) {
            bf[j] = bfloat16(scores[j]);  // small integers: exact
        }
        const ttnn::Tensor x = ttnn::Tensor::from_vector(
            bf, spec(ttnn::DataType::BFLOAT16, ttnn::Layout::ROW_MAJOR, ttnn::Shape({1, 1, kRows, kT})), &device());
        const ttnn::Tensor ranges = ttnn::Tensor::from_vector(
            windows, spec(ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR, ttnn::Shape({kRows, 2})), &device());
        const auto top512 = [&] {
            return ttnn::experimental::topk_large_indices(
                       x,
                       kK,
                       std::nullopt,
                       std::nullopt,
                       0,
                       std::nullopt,
                       std::nullopt,
                       std::nullopt,
                       std::nullopt,
                       ranges)
                .to_vector<std::uint32_t>();
        };
        const std::vector<std::uint32_t> got = top512();
        CHECK(top512() == got);
        const std::vector<std::vector<float>> want = t::expected_top_values(scores, windows, kT, kK);
        REQUIRE(got.size() == std::size_t{kRows} * kK);
        for (std::uint32_t row = 0; row < kRows; ++row) {
            CAPTURE(row);
            CAPTURE(windows[2 * row]);
            CAPTURE(windows[(2 * row) + 1]);
            const std::uint32_t start = windows[2 * row], len = windows[(2 * row) + 1];
            const auto first = got.begin() + static_cast<std::ptrdiff_t>(std::size_t{row} * kK);
            const std::vector<std::uint32_t> picks(first, first + kK);
            const std::size_t n = std::min<std::size_t>(kK, len);
            CHECK(std::all_of(picks.begin(), picks.begin() + static_cast<std::ptrdiff_t>(n), [&](std::uint32_t id) {
                return id >= start && id < start + len;
            }));
            CHECK(std::all_of(picks.begin() + static_cast<std::ptrdiff_t>(n), picks.end(), [](std::uint32_t id) {
                return id == ttiom::ops::skip_row;
            }));
            std::vector<std::uint32_t> ids(picks.begin(), picks.begin() + static_cast<std::ptrdiff_t>(n));
            std::sort(ids.begin(), ids.end());
            CHECK(std::adjacent_find(ids.begin(), ids.end()) == ids.end());
            if (n == 0 || !std::all_of(ids.begin(), ids.end(), [&](std::uint32_t id) { return id < kT; })) {
                continue;
            }
            std::vector<float> values;
            for (std::size_t j = 0; j < n; ++j) {
                values.push_back(scores[(std::size_t{row} * kT) + picks[j]]);
            }
            CHECK(values == want[row]);  // descending, and the window's top values
        }
        // Minus the start, each width's rows are identical; width 7: 7 picks then 505 sentinels.
        for (std::uint32_t wi = 0; wi < 4; ++wi) {
            for (std::uint32_t k = 1; k < 3; ++k) {
                const std::uint32_t a = 3 * wi, b = (3 * wi) + k;
                for (std::uint32_t j = 0; j < kK; ++j) {
                    const std::uint32_t pa = got[(std::size_t{a} * kK) + j], pb = got[(std::size_t{b} * kK) + j];
                    if (pa == ttiom::ops::skip_row || pb == ttiom::ops::skip_row) {
                        CHECK(pa == pb);
                    } else if (pa - windows[2 * a] != pb - windows[2 * b]) {
                        CHECK(pa - windows[2 * a] == pb - windows[2 * b]);
                        break;
                    }
                }
            }
        }
        CHECK(std::count(got.begin(), got.begin() + kK, ttiom::ops::skip_row) == 505);
        CHECK(std::count(got.begin() + (std::size_t{12} * kK), got.end(), ttiom::ops::skip_row) == 20 * kK);
    }
    TEST_CASE("tile_row_bytes: the 32 rows partition a page; changing row r's bytes changes only row r") {
        for (const ttnn::DataType dtype : {ttnn::DataType::BFLOAT16, ttnn::DataType::BFLOAT8_B}) {
            CAPTURE(static_cast<int>(dtype));
            const std::size_t page = t::tile_page_bytes(dtype);
            std::vector<int> owner(page, -1);
            for (int r = 0; r < 32; ++r) {
                for (const auto& [at, n] : t::tile_row_bytes(dtype, r)) {
                    REQUIRE(at + n <= page);
                    for (std::size_t j = at; j < at + n; ++j) {
                        CHECK(owner[j] == -1);
                        owner[j] = r;
                    }
                }
            }
            CHECK(std::count(owner.begin(), owner.end(), -1) == 0);
            // Known values, distinct per row (row r: (r + 1)·(1 + c/64)), packed by ttnn's host tensor.
            std::vector<float> values(32 * 32);
            for (std::size_t i = 0; i < values.size(); ++i) {
                values[i] = static_cast<float>((i / 32) + 1) * (1.0F + (static_cast<float>(i % 32) / 64.0F));
            }
            const std::vector<std::byte> bytes = tile_page(dtype, values);
            REQUIRE(bytes.size() == page);
            const std::vector<float> base = tile_values(dtype, bytes);
            REQUIRE(base.size() == values.size());
            for (int r = 0; r < 32; ++r) {
                CAPTURE(r);
                std::vector<std::byte> flipped = bytes;
                for (const auto& [at, n] : t::tile_row_bytes(dtype, r)) {
                    for (std::size_t j = at; j < at + n; ++j) {
                        flipped[j] ^= std::byte{1};
                    }
                }
                const std::vector<float> got = tile_values(dtype, flipped);
                int changed_rows = 0;
                bool own_changed = false;
                for (int row = 0; row < 32; ++row) {
                    const auto first = static_cast<std::size_t>(row) * 32;
                    const bool same = std::memcmp(&base[first], &got[first], 32 * sizeof(float)) == 0;
                    changed_rows += same ? 0 : 1;
                    own_changed = own_changed || (row == r && !same);
                }
                CHECK(own_changed);
                CHECK(changed_rows == 1);
            }
        }
        CHECK_THROWS_AS((void)t::tile_row_bytes(ttnn::DataType::BFLOAT16, 32), std::invalid_argument);
        CHECK_THROWS_AS((void)t::tile_row_bytes(ttnn::DataType::FLOAT32, 0), std::invalid_argument);
    }
}
