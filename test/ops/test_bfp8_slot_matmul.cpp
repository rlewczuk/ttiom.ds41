// SPDX-License-Identifier: Apache-2.0

// bfp8_slot_matmul's tests. host: the testkit's decode of BFP8_b pages against docs/formats.md § BFP8_b page layout's
// formula on hand-built bytes, make_bfp8_pages' properties, and the op's K block (src/ops/bfp8_slot_matmul/
// partition.hpp). device: the layout against tt-metal's own BFLOAT8_B tiles, and ttiom::ops::bfp8_slot_matmul
// through its header, bitwise on hand-built one-hot cases and against an fp64 host matmul on decode_bfp8_pages
// weights at Qwen's expert shapes.

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <future>
#include <limits>
#include <map>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_buffer.hpp>
#include <tt-metalium/program_cache.hpp>
#include <tt-metalium/tensor/tensor_apis.hpp>
#include <ttnn/device.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "act_quant.hpp"
#include "bfp8.hpp"
#include "device_fixture.hpp"
#include "ops/bfp8_slot_matmul/partition.hpp"
#include "ttiom/ops/bfp8_slot_matmul.hpp"
#include "ttiom/ops/mxfp4_matmul.hpp"

// Both Hot kernels have one function type (moe::DeviceForm holds either as a plain pointer).
static_assert(std::is_same_v<decltype(&ttiom::ops::mxfp4_matmul), decltype(&ttiom::ops::bfp8_slot_matmul)>);

using namespace ttiom::test::devexp;
using namespace ttiom::ops::detail;

namespace {

constexpr std::size_t kPage = 1088;

std::uint32_t bits_of(float f) {
    std::uint32_t b = 0;
    std::memcpy(&b, &f, 4);
    return b;
}

// Qwen's expert shapes: gate and up W [512, 2048], down W [2048, 512]; and a small one with an odd K tile count.
struct Shape {
    const char* name;
    std::uint32_t n, k;
};
constexpr Shape kGate{"gate", 512, 2048};
constexpr Shape kDown{"down", 2048, 512};
constexpr Shape kSmall{"small", 96, 96};

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("decode_bfp8_pages: the layout's example element and its shared exponent") {
        // Element (40, 50) of a [512, 2048] matrix: page 65, byte 450 (matrix byte 71,170); its exponent at page
        // byte 24 (matrix byte 70,744), shared with W[40, 48...63].
        std::vector<std::byte> pages(std::size_t{512} * 2048 / 1024 * kPage, std::byte{0});
        pages[71170] = std::byte{0x85};       // sign, q = 5
        pages[71170 - 2] = std::byte{0x40};   // W[40, 48]: q = 64
        pages[71170 + 13] = std::byte{0x7F};  // W[40, 63]: q = 127
        pages[70744] = std::byte{130};
        const Matrix w = decode_bfp8_pages(pages, 512, 2048);
        CHECK(w.row(40)[50] == -5.0F * std::ldexp(1.0F, 130 - 133));
        CHECK(w.row(40)[48] == 8.0F);  // 64 · 2^-3
        CHECK(w.row(40)[63] == 127.0F / 8.0F);
        std::size_t nonzero = 0;
        for (int n = 0; n < 512; ++n) {
            for (int k = 0; k < 2048; ++k) {
                nonzero += static_cast<std::size_t>(w.row(n)[k] != 0.0F);
            }
        }
        CHECK(nonzero == 3);
    }

    TEST_CASE("decode_bfp8_pages: zero row, magnitudes 1 and 127, both signs, exponents 7 and 254") {
        // One tile [32, 32]. Face 0 row 0: e 7, q 1 (+) at column 0 and q 127 (-) at column 1. Face 3 row 15 (W row
        // 31, columns 16-31): e 254, q 127 (+) at column 31 and q 1 (-) at column 16. Face 1 row 2 (W row 2, columns
        // 16-31): e 0, all zero.
        std::vector<std::byte> page(kPage, std::byte{0});
        page[0] = std::byte{7};
        page[64 + 0] = std::byte{0x01};
        page[64 + 1] = std::byte{0xFF};
        page[(16 * 3) + 15] = std::byte{254};
        page[64 + (256 * 3) + (16 * 15) + 15] = std::byte{0x7F};
        page[64 + (256 * 3) + (16 * 15) + 0] = std::byte{0x81};
        page[16 + 2] = std::byte{0};
        const Matrix w = decode_bfp8_pages(page, 32, 32);
        CHECK(bits_of(w.row(0)[0]) == 0x00800000U);    // 2^-126, the smallest normal
        CHECK(bits_of(w.row(0)[1]) == 0x83FE0000U);    // -127 · 2^-126 = -1.984375 · 2^-120
        CHECK(bits_of(w.row(31)[31]) == 0x7F7E0000U);  // 127 · 2^121 = 1.984375 · 2^127
        CHECK(bits_of(w.row(31)[16]) == 0xFC000000U);  // -2^121
        for (int j = 16; j < 32; ++j) {
            CHECK(bits_of(w.row(2)[j]) == 0U);
        }
    }

    TEST_CASE("decode_bfp8_pages: every element by the layout's formula") {
        // Random bytes in a [64, 96] matrix (6 pages), decoded against the formula written here from the layout's
        // table: tile (tr, tc) = page tr · 3 + tc, element (i, j) at byte 64 + 256 f + 16 fr + fc.
        std::vector<std::byte> pages(6 * kPage);
        std::mt19937 gen(5);
        for (auto& b : pages) {
            b = static_cast<std::byte>(gen() % 256);
        }
        for (std::size_t p = 0; p < 6; ++p) {
            for (std::size_t e = 0; e < 64; ++e) {
                pages[(p * kPage) + e] = static_cast<std::byte>(100 + (gen() % 40));
            }
        }
        const Matrix w = decode_bfp8_pages(pages, 64, 96);
        for (int r = 0; r < 64; ++r) {
            for (int c = 0; c < 96; ++c) {
                const int tr = r / 32, tc = c / 32, i = r % 32, j = c % 32;
                const int f = (2 * (i / 16)) + (j / 16), fr = i % 16, fc = j % 16;
                const std::size_t page = kPage * static_cast<std::size_t>((tr * 3) + tc);
                const auto byte = std::to_integer<unsigned>(pages[page + 64 + (256 * f) + (16 * fr) + fc]);
                const int e = std::to_integer<int>(pages[page + (16 * f) + fr]);
                const double v = static_cast<double>(byte & 0x7FU) * std::pow(2.0, e - 133);
                CHECK(w.row(r)[c] == static_cast<float>((byte & 0x80U) != 0 ? -v : v));
            }
        }
    }

    TEST_CASE("make_bfp8_pages is deterministic, valid and normalized") {
        const auto a = make_bfp8_pages(512, 2048, 7);
        CHECK(a == make_bfp8_pages(512, 2048, 7));
        CHECK(a != make_bfp8_pages(512, 2048, 8));
        REQUIRE(a.size() == std::size_t{1024} * kPage);
        bool ok = true;
        for (std::size_t p = 0; p < 1024; ++p) {
            const std::byte* page = a.data() + (p * kPage);
            for (std::size_t row = 0; row < 64; ++row) {
                const auto e = std::to_integer<unsigned>(page[row]);
                ok = ok && e >= 117 && e <= 127;
                unsigned qmax = 0;
                for (std::size_t c = 0; c < 16; ++c) {
                    const auto b = std::to_integer<unsigned>(page[64 + (16 * row) + c]);
                    ok = ok && b != 0x80;
                    qmax = std::max(qmax, b & 0x7FU);
                }
                ok = ok && qmax >= 64;
            }
        }
        CHECK(ok);
    }

    TEST_CASE("bfp8_block_k at Qwen's shapes and an odd K tile count") {
        struct Want {
            std::uint32_t mg, gate, down;
        };
        for (const Want w : {Want{32, 64, 16}, Want{64, 64, 16}, Want{128, 32, 16}}) {
            CAPTURE(w.mg);
            CHECK(bfp8_block_k(kGate.k / 32, w.mg / 32) == w.gate);
            CHECK(bfp8_block_k(kDown.k / 32, w.mg / 32) == w.down);
        }
        CHECK(bfp8_block_k(3, 1) == 3);
        CHECK(bfp8_block_k(3, 4) == 3);
        for (const std::uint32_t kt : {1U, 3U, 7U, 16U, 64U, 96U, 160U, 162U, 320U}) {
            for (const std::uint32_t mt : {1U, 2U, 4U}) {
                CAPTURE(kt);
                CAPTURE(mt);
                const std::uint32_t kb = bfp8_block_k(kt, mt);
                CHECK(kt % kb == 0);
                CHECK(mt * kb <= 160);
            }
        }
        CHECK_THROWS_AS(bfp8_block_k(0, 1), std::invalid_argument);
        CHECK_THROWS_AS(bfp8_block_k(4, 0), std::invalid_argument);
    }

    TEST_CASE("the size checks throw") {
        const std::vector<std::byte> page(kPage);
        CHECK_THROWS_AS(decode_bfp8_pages(page, 32, 64), std::invalid_argument);  // 2 pages expected
        CHECK_THROWS_AS(decode_bfp8_pages(page, 32, 48), std::invalid_argument);
        CHECK_THROWS_AS(decode_bfp8_pages(page, 0, 32), std::invalid_argument);
        CHECK_THROWS_AS(make_bfp8_pages(32, 40, 1), std::invalid_argument);
        CHECK_THROWS_AS(make_bfp8_pages(0, 32, 1), std::invalid_argument);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// device: the layout against tt-metal, and ttiom::ops::bfp8_slot_matmul through its public header.

namespace {

using tt::tt_metal::DataType;
using ttiom::ops::SlotMode;
using ttiom::test::dense::device;
using Layout = ttnn::Layout;

tt::tt_metal::TensorSpec spec(DataType dtype, Layout layout, std::vector<std::uint32_t> shape) {
    return tt::tt_metal::TensorSpec(
        ttnn::Shape(shape), tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout), {}));
}

std::vector<std::uint32_t> words_of(std::span<const std::byte> bytes) {
    std::vector<std::uint32_t> v(bytes.size() / 4);
    std::memcpy(v.data(), bytes.data(), bytes.size());
    return v;
}

// The slot tensor [1, S, P, 272] UINT32 of each slot's pages.
ttnn::Tensor slot_tensor(const std::vector<std::vector<std::byte>>& slots) {
    const std::size_t bytes = slots.front().size();
    std::vector<std::uint32_t> v(slots.size() * bytes / 4);
    for (std::size_t s = 0; s < slots.size(); ++s) {
        REQUIRE(slots[s].size() == bytes);
        std::memcpy(v.data() + (s * bytes / 4), slots[s].data(), bytes);
    }
    const auto pages = static_cast<std::uint32_t>(bytes / kPage);
    return ttnn::Tensor::from_vector(
        v,
        spec(DataType::UINT32, Layout::ROW_MAJOR, {1, static_cast<std::uint32_t>(slots.size()), pages, 272}),
        &device());
}

ttnn::Tensor mask_tensor(const std::vector<float>& m) {
    return ttnn::Tensor::from_vector(
        m, spec(DataType::BFLOAT16, Layout::ROW_MAJOR, {1, 1, 1, static_cast<std::uint32_t>(m.size())}), &device());
}

ttnn::Tensor index_tensor(const std::vector<std::uint16_t>& g) {
    return ttnn::Tensor::from_vector(
        g, spec(DataType::UINT16, Layout::ROW_MAJOR, {1, 1, 1, static_cast<std::uint32_t>(g.size())}), &device());
}

ttnn::Tensor tile_tensor(const std::vector<float>& v, DataType dtype, std::vector<std::uint32_t> shape) {
    return ttnn::Tensor::from_vector(v, spec(dtype, Layout::TILE, std::move(shape)), &device());
}

// An output filled with `value` before the call, so that a place the op leaves out shows.
ttnn::Tensor filled(DataType dtype, std::vector<std::uint32_t> shape, float value = 7.0F) {
    std::size_t n = 1;
    for (const std::uint32_t d : shape) {
        n *= d;
    }
    return tile_tensor(std::vector<float>(n, value), dtype, std::move(shape));
}

std::size_t differing_bits(std::span<const float> got, std::span<const float> want) {
    REQUIRE(got.size() == want.size());
    std::size_t d = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        d += static_cast<std::size_t>(bits_of(got[i]) != bits_of(want[i]));
    }
    return d;
}

// The matmul cases' weights: make_bfp8_pages of W [N, K] per (shape, slot) and their decode, made once per binary.
struct Weights {
    std::vector<std::byte> pages;
    Matrix w;
};
constexpr int kSlots = 4;  // S_l

const Weights& weights(const Shape& m, int slot) {
    static std::map<std::pair<std::string, int>, Weights> cache;
    const auto key = std::pair(std::string(m.name), slot);
    auto it = cache.find(key);
    if (it == cache.end()) {
        const std::uint64_t seed = (std::uint64_t{m.n} * 31) + m.k + (std::uint64_t{1000} * slot);
        Weights wt{make_bfp8_pages(static_cast<int>(m.n), static_cast<int>(m.k), seed), {}};
        wt.w = decode_bfp8_pages(wt.pages, static_cast<int>(m.n), static_cast<int>(m.k));
        it = cache.emplace(key, std::move(wt)).first;
    }
    return it->second;
}

ttnn::Tensor slots_of(const Shape& m) {
    std::vector<std::vector<std::byte>> pages;
    pages.reserve(static_cast<std::size_t>(kSlots));
    for (int s = 0; s < kSlots; ++s) {
        pages.push_back(weights(m, s).pages);
    }
    return slot_tensor(pages);
}

// Random bf16 activations [rows, cols] (a normal sample rounded to bf16; no FP8 rounding).
std::vector<float> bf16_rows(std::size_t rows, std::size_t cols, std::uint32_t seed) {
    std::mt19937 gen(seed);
    std::normal_distribution<float> nd(0.0F, 1.0F);
    std::vector<float> x(rows * cols);
    for (auto& v : x) {
        v = round_bf16(nd(gen));
    }
    return x;
}

// out[r, n] = sum_k x[r, k] W[n, k] in double, for the rows of x [rows, K]; threads over the columns.
std::vector<float> host_mm(std::span<const float> x, std::size_t rows, const Matrix& w) {
    const auto n = static_cast<std::size_t>(w.rows), k = static_cast<std::size_t>(w.cols);
    std::vector<float> out(rows * n);
    const std::size_t threads = std::clamp<std::size_t>(std::thread::hardware_concurrency(), 1, 16);
    std::vector<std::future<void>> jobs;
    jobs.reserve(threads);
    for (std::size_t t = 0; t < threads; ++t) {
        jobs.push_back(std::async(std::launch::async, [&, t] {
            for (std::size_t j = t; j < n; j += threads) {
                const float* wr = w.row(static_cast<int>(j));
                for (std::size_t r = 0; r < rows; ++r) {
                    double acc = 0;
                    for (std::size_t i = 0; i < k; ++i) {
                        acc += double(x[(r * k) + i]) * wr[i];
                    }
                    out[(r * n) + j] = static_cast<float>(acc);
                }
            }
        }));
    }
    for (auto& j : jobs) {
        j.get();
    }
    return out;
}

// The worst PCC and rel L2 of a test case's comparisons, reported once at its end (the hand-over's numbers).
struct Worst {
    double pcc = 1, rel_l2 = 0;
    ~Worst() { MESSAGE("worst 1 - PCC " << 1 - pcc << ", rel L2 " << rel_l2); }
};

// Against the fp64 reference: bf16 out (the reference rounded once) or fp32 out.
void check_close(std::span<const float> got, std::span<const float> exact, bool fp32, Worst& worst) {
    std::vector<float> want(exact.begin(), exact.end());
    if (!fp32) {
        for (auto& v : want) {
            v = round_bf16(v);
        }
    }
    double sg = 0, sw = 0, sgg = 0, sww = 0, sgw = 0, d2 = 0;
    const auto n = static_cast<double>(got.size());
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double g = got[i], w = want[i];
        sg += g, sw += w, sgg += g * g, sww += w * w, sgw += g * w;
        d2 += (g - w) * (g - w);
    }
    const double cov = (sgw / n) - (sg / n * sw / n);
    const double pcc = cov / std::sqrt(((sgg / n) - (sg / n * sg / n)) * ((sww / n) - (sw / n * sw / n)));
    const double rel = std::sqrt(d2 / sww);
    worst.pcc = std::min(worst.pcc, pcc);
    worst.rel_l2 = std::max(worst.rel_l2, rel);
    CAPTURE(pcc);
    CAPTURE(rel);
    CHECK(pcc >= 0.99999);
    CHECK(rel <= (fp32 ? 1e-3 : 4e-3));
}

std::span<const float> rows_of(std::span<const float> v, std::size_t first, std::size_t count, std::size_t cols) {
    return v.subspan(first * cols, count * cols);
}

bool all_pos_zero(std::span<const float> v) {
    return std::all_of(v.begin(), v.end(), [](float f) { return bits_of(f) == 0; });
}

// Scan mode: S = 4, active sets {}, {1}, {0, 2} and all, out filled non-zero before each call.
void scan_case(const Shape& m, bool per_slot, bool fp32) {
    Worst worst;
    const ttnn::Tensor w = slots_of(m);
    const std::uint32_t xs = per_slot ? kSlots : 1;
    const auto x = bf16_rows(std::size_t{xs} * 32, m.k, 7 + m.n);
    const ttnn::Tensor xt = tile_tensor(x, DataType::BFLOAT16, {1, xs, 32, m.k});
    std::vector<std::vector<float>> want;  // per slot: [32, N]
    want.reserve(static_cast<std::size_t>(kSlots));
    for (int s = 0; s < kSlots; ++s) {
        want.push_back(host_mm(rows_of(x, per_slot ? 32 * s : 0, 32, m.k), 32, weights(m, s).w));
    }
    const DataType dtype = fp32 ? DataType::FLOAT32 : DataType::BFLOAT16;
    for (const std::vector<int>& active : {std::vector<int>{}, {1}, {0, 2}, {0, 1, 2, 3}}) {
        CAPTURE(active.size());
        std::vector<float> mask(kSlots, 0.0F);
        for (const int s : active) {
            mask[s] = 1.0F;
        }
        const ttnn::Tensor out = filled(dtype, {1, kSlots, 32, m.n});
        ttiom::ops::bfp8_slot_matmul(SlotMode::scan, xt, w, mask_tensor(mask), out);
        const auto got = out.to_vector<float>();
        for (int s = 0; s < kSlots; ++s) {
            CAPTURE(s);
            const auto place = rows_of(got, std::size_t{32} * s, 32, m.n);
            if (mask[s] != 0) {
                check_close(place, want[s], fp32, worst);
            } else {
                CHECK(all_pos_zero(place));
            }
        }
    }
}

// Grouped mode: n = 3 groups, slot 2 twice, at Mg 32, 64 and 128.
void grouped_case(const Shape& m, bool fp32) {
    Worst worst;
    const ttnn::Tensor w = slots_of(m);
    const std::vector<std::uint16_t> idx = {2, 0, 2};
    const auto groups = static_cast<std::uint32_t>(idx.size());
    const DataType dtype = fp32 ? DataType::FLOAT32 : DataType::BFLOAT16;
    for (const std::uint32_t mg : {32U, 64U, 128U}) {
        CAPTURE(mg);
        if (mg == 128 && m.k == kGate.k) {
            CHECK(m.k / 32 / bfp8_block_k(m.k / 32, 4) > 1);  // the K-blocked path
        }
        const auto x = bf16_rows(std::size_t{groups} * mg, m.k, 11 + mg);
        const ttnn::Tensor out = filled(dtype, {1, groups, mg, m.n});
        ttiom::ops::bfp8_slot_matmul(
            SlotMode::grouped, tile_tensor(x, DataType::BFLOAT16, {1, groups, mg, m.k}), w, index_tensor(idx), out);
        const auto got = out.to_vector<float>();
        for (std::uint32_t g = 0; g < groups; ++g) {
            CAPTURE(g);
            const auto want = host_mm(rows_of(x, std::size_t{g} * mg, mg, m.k), mg, weights(m, idx[g]).w);
            check_close(rows_of(got, std::size_t{g} * mg, mg, m.n), want, fp32, worst);
        }
    }
}

// The losslessness pages of W [32, 128] (4 tiles): each face holds the 255 bytes other than 0x80 and a second 0x00,
// rotated per face and tile; the 64 face rows of a tile carry the exponents below, rotated per tile, so small-q
// (non-normalized) rows and every exponent meet several faces.
std::vector<std::byte> lossless_pages() {
    std::vector<unsigned> bytes = {0x00};
    for (unsigned b = 0; b < 256; ++b) {
        if (b != 0x80) {
            bytes.push_back(b);
        }
    }
    std::vector<unsigned> exps = {7, 254};
    for (unsigned e = 110; e <= 130; ++e) {
        exps.push_back(e);
    }
    for (const unsigned e : {8U, 20U, 35U, 50U, 65U, 80U, 95U, 109U, 131U, 150U, 170U, 190U, 210U, 230U, 245U, 253U}) {
        exps.push_back(e);
    }
    std::vector<std::byte> pages(4 * kPage);
    for (std::size_t t = 0; t < 4; ++t) {
        std::byte* page = pages.data() + (t * kPage);
        for (std::size_t r = 0; r < 64; ++r) {
            page[r] = static_cast<std::byte>(exps[(r + (17 * t)) % exps.size()]);
        }
        for (std::size_t f = 0; f < 4; ++f) {
            for (std::size_t m = 0; m < 256; ++m) {
                page[64 + (256 * f) + m] = static_cast<std::byte>(bytes[(m + (37 * f) + (101 * t)) % 256]);
            }
        }
    }
    return pages;
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("device: the layout is tt-metal's BFLOAT8_B tile") {
        // tt-metal's host path reads the pages as a BFLOAT8_B TILE [1, 1, N, K] to decode_bfp8_pages' values, and
        // its host packer writes those values back to the same bytes.
        for (const Shape& m : {kSmall, kGate}) {
            CAPTURE(m.name);
            const auto pages = make_bfp8_pages(static_cast<int>(m.n), static_cast<int>(m.k), 41);
            const Matrix w = decode_bfp8_pages(pages, static_cast<int>(m.n), static_cast<int>(m.k));
            const auto s = spec(DataType::BFLOAT8_B, Layout::TILE, {1, 1, m.n, m.k});
            const auto read = ttnn::Tensor(tt::tt_metal::HostBuffer(words_of(pages)), s).to_vector<float>();
            CHECK(differing_bits(read, *w.data) == 0);
            const auto packed = ttnn::Tensor::from_vector(*w.data, s);
            const auto words = tt::tt_metal::host_buffer::get_as<std::uint32_t>(packed.host_tensor());
            CHECK(std::vector<std::uint32_t>(words.begin(), words.end()) == words_of(pages));
        }
    }

    TEST_CASE("device: losslessness on hand-built pages, fp32 and bf16 out") {
        // W [32, 128]; grouped, Mg = 128, x = the identity [128, 128]: out[m, n] = W[n, m], one weight times 1.0.
        const auto pages = lossless_pages();
        const Matrix w = decode_bfp8_pages(pages, 32, 128);
        std::vector<float> x(std::size_t{128} * 128, 0.0F), want(std::size_t{128} * 32);
        for (int m = 0; m < 128; ++m) {
            x[(m * 128) + m] = 1.0F;
            for (int n = 0; n < 32; ++n) {
                want[(m * 32) + n] = w.row(n)[m];
            }
        }
        const ttnn::Tensor wt = slot_tensor({pages});
        const ttnn::Tensor xt = tile_tensor(x, DataType::BFLOAT16, {1, 1, 128, 128});
        for (const DataType dtype : {DataType::FLOAT32, DataType::BFLOAT16}) {
            CAPTURE(dtype == DataType::FLOAT32);
            const ttnn::Tensor out = filled(dtype, {1, 1, 128, 32});
            ttiom::ops::bfp8_slot_matmul(SlotMode::grouped, xt, wt, index_tensor({0}), out);
            const auto got = out.to_vector<float>();
            const std::size_t d = differing_bits(got, want);
            if (d != 0) {
                for (std::size_t i = 0, shown = 0; i < got.size() && shown < 8; ++i) {
                    if (bits_of(got[i]) != bits_of(want[i])) {
                        MESSAGE("out[" << i / 32 << ", " << i % 32 << "] = " << got[i] << ", want " << want[i]);
                        ++shown;
                    }
                }
            }
            CHECK(d == 0);
        }
    }

    TEST_CASE("device: invalid calls throw std::invalid_argument naming the tensor") {
        using Has = doctest::Contains;
        // A valid call: S = 2, W [32, 64] (P = 2), scan and grouped.
        const auto pages = make_bfp8_pages(32, 64, 3);
        const ttnn::Tensor w = slot_tensor({pages, pages});
        const ttnn::Tensor mask = mask_tensor({1.0F, 0.0F});
        const ttnn::Tensor idx = index_tensor({1, 0});
        const ttnn::Tensor x = filled(DataType::BFLOAT16, {1, 1, 32, 64}, 1.0F);
        const ttnn::Tensor xg = filled(DataType::BFLOAT16, {1, 2, 32, 64}, 1.0F);
        const ttnn::Tensor out = filled(DataType::FLOAT32, {1, 2, 32, 32});
        ttiom::ops::bfp8_slot_matmul(SlotMode::scan, x, w, mask, out);
        ttiom::ops::bfp8_slot_matmul(SlotMode::grouped, xg, w, idx, out);
        const auto scan =
            [&](const ttnn::Tensor& xx, const ttnn::Tensor& ww, const ttnn::Tensor& ss, const ttnn::Tensor& oo) {
                ttiom::ops::bfp8_slot_matmul(SlotMode::scan, xx, ww, ss, oo);
            };
        const auto grouped =
            [&](const ttnn::Tensor& xx, const ttnn::Tensor& ww, const ttnn::Tensor& ss, const ttnn::Tensor& oo) {
                ttiom::ops::bfp8_slot_matmul(SlotMode::grouped, xx, ww, ss, oo);
            };
        CHECK_THROWS_WITH_AS(
            scan(filled(DataType::FLOAT32, {1, 1, 32, 64}), w, mask, out),
            Has("bfp8_slot_matmul: x is not BFLOAT16"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            scan(
                x,
                ttnn::Tensor::from_vector(
                    std::vector<std::uint32_t>(std::size_t{2} * 32 * 288),
                    spec(DataType::UINT32, Layout::TILE, {1, 2, 32, 288}),
                    &device()),
                mask,
                out),
            Has("w is not in ROW_MAJOR layout"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(scan(x, w, idx, out), Has("select is not BFLOAT16"), std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            scan(x, w, mask, filled(DataType::BFLOAT8_B, {1, 2, 32, 32})),
            Has("out is not BFLOAT16 or FLOAT32"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            scan(x, w, mask, filled(DataType::FLOAT32, {1, 2, 32, 48})),
            Has("N = 48 is not a multiple of 32"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            scan(
                ttnn::Tensor::from_vector(
                    std::vector<float>(std::size_t{32} * 48),
                    spec(DataType::BFLOAT16, Layout::TILE, {1, 1, 32, 48}),
                    &device()),
                w,
                mask,
                out),
            Has("K = 48 is not a multiple of 32"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(  // the x/W K mismatch: x K 96, W built for K 64
            scan(filled(DataType::BFLOAT16, {1, 1, 32, 96}), w, mask, out),
            Has("w [1, 2, 2, 272] has 2 pages a slot, not N·K / 1024 = 3"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            grouped(filled(DataType::BFLOAT16, {1, 2, 96, 64}), w, idx, filled(DataType::FLOAT32, {1, 2, 96, 32})),
            Has("Mg is not 32, 64 or 128"),
            std::invalid_argument);
        const ttnn::Tensor xo = filled(DataType::BFLOAT16, {1, 2, 32, 64});
        CHECK_THROWS_WITH_AS(grouped(xo, w, idx, xo), Has("out and x are the same buffer"), std::invalid_argument);
        CHECK_THROWS_WITH_AS(scan(x.cpu(), w, mask, out), Has("x is not on the device"), std::invalid_argument);
    }

    TEST_CASE("device: scan gate, shared x, bf16 out") { scan_case(kGate, false, false); }

    TEST_CASE("device: scan down, per-slot x, fp32 out") { scan_case(kDown, true, true); }

    TEST_CASE("device: grouped gate, bf16 out") { grouped_case(kGate, false); }

    TEST_CASE("device: grouped down, fp32 out") { grouped_case(kDown, true); }

    TEST_CASE("device: the odd shape [96, 96] in both modes") {
        scan_case(kSmall, true, true);
        grouped_case(kSmall, false);
    }

    TEST_CASE("device: same bits in both modes") {
        // Slot 1's scan output rows against the grouped output of the same x rows and slot, at Mg 32 (one K block)
        // and Mg 128 (gate: 2 K blocks; the x rows are the group's first 32), bf16 and fp32 out.
        constexpr std::uint32_t kSlot = 1;
        for (const Shape* m : {&kGate, &kDown}) {
            const ttnn::Tensor w = slots_of(*m);
            const auto x = bf16_rows(128, m->k, 21);
            const auto rows = rows_of(x, 0, 32, m->k);
            for (const bool per_slot : {false, true}) {
                for (const bool fp32 : {false, true}) {
                    CAPTURE(m->name);
                    CAPTURE(per_slot);
                    CAPTURE(fp32);
                    const DataType dtype = fp32 ? DataType::FLOAT32 : DataType::BFLOAT16;
                    const std::uint32_t xs = per_slot ? kSlots : 1;
                    std::vector<float> xscan(std::size_t{xs} * 32 * m->k, 0.0F);
                    std::copy(
                        rows.begin(), rows.end(), xscan.begin() + (per_slot ? std::ptrdiff_t{kSlot} * 32 * m->k : 0));
                    std::vector<float> mask(kSlots, 0.0F);
                    mask[kSlot] = 1.0F;
                    const ttnn::Tensor scan_out = filled(dtype, {1, kSlots, 32, m->n});
                    ttiom::ops::bfp8_slot_matmul(
                        SlotMode::scan,
                        tile_tensor(xscan, DataType::BFLOAT16, {1, xs, 32, m->k}),
                        w,
                        mask_tensor(mask),
                        scan_out);
                    const auto scan = scan_out.to_vector<float>();
                    for (const std::uint32_t mg : {32U, 128U}) {
                        CAPTURE(mg);
                        const ttnn::Tensor out = filled(dtype, {1, 1, mg, m->n});
                        ttiom::ops::bfp8_slot_matmul(
                            SlotMode::grouped,
                            tile_tensor(
                                std::vector<float>(x.begin(), x.begin() + std::ptrdiff_t{mg} * m->k),
                                DataType::BFLOAT16,
                                {1, 1, mg, m->k}),
                            w,
                            index_tensor({kSlot}),
                            out);
                        const auto got = out.to_vector<float>();
                        CHECK(
                            differing_bits(
                                rows_of(got, 0, 32, m->n), rows_of(scan, std::size_t{32} * kSlot, 32, m->n)) == 0);
                    }
                }
            }
        }
    }

    TEST_CASE("device: row and slot independence") {
        // A row's bits do not change when the other rows of its x change (scan: the other 31 rows; grouped: the other
        // rows of its Mg 128 block), and slot s's bits are equal with active sets {s} and all.
        constexpr std::size_t kRow = 5;
        for (const Shape* m : {&kGate, &kDown}) {
            CAPTURE(m->name);
            const bool fp32 = m == &kDown;
            const DataType dtype = fp32 ? DataType::FLOAT32 : DataType::BFLOAT16;
            const ttnn::Tensor w = slots_of(*m);
            const auto a = bf16_rows(128, m->k, 51);
            auto b = bf16_rows(128, m->k, 52);
            std::copy(
                a.begin() + std::ptrdiff_t(kRow * m->k),
                a.begin() + std::ptrdiff_t((kRow + 1) * m->k),
                b.begin() + std::ptrdiff_t(kRow * m->k));
            const auto scan = [&](const std::vector<float>& x, const std::vector<float>& mask) {
                const ttnn::Tensor out = filled(dtype, {1, kSlots, 32, m->n});
                ttiom::ops::bfp8_slot_matmul(
                    SlotMode::scan,
                    tile_tensor(
                        std::vector<float>(x.begin(), x.begin() + std::ptrdiff_t{32} * m->k),
                        DataType::BFLOAT16,
                        {1, 1, 32, m->k}),
                    w,
                    mask_tensor(mask),
                    out);
                return out.to_vector<float>();
            };
            const auto grouped = [&](const std::vector<float>& x) {
                const ttnn::Tensor out = filled(dtype, {1, 1, 128, m->n});
                ttiom::ops::bfp8_slot_matmul(
                    SlotMode::grouped,
                    tile_tensor(x, DataType::BFLOAT16, {1, 1, 128, m->k}),
                    w,
                    index_tensor({3}),
                    out);
                return out.to_vector<float>();
            };
            const std::vector<float> all(kSlots, 1.0F);
            const auto sa = scan(a, all), sb = scan(b, all);
            for (int s = 0; s < kSlots; ++s) {
                CAPTURE(s);
                const std::size_t row = (std::size_t{32} * s) + kRow;
                CHECK(differing_bits(rows_of(sa, row, 1, m->n), rows_of(sb, row, 1, m->n)) == 0);
                std::vector<float> one(kSlots, 0.0F);
                one[s] = 1.0F;
                const auto so = scan(a, one);
                CHECK(
                    differing_bits(
                        rows_of(so, std::size_t{32} * s, 32, m->n), rows_of(sa, std::size_t{32} * s, 32, m->n)) == 0);
            }
            const auto ga = grouped(a), gb = grouped(b);
            CHECK(differing_bits(rows_of(ga, kRow, 1, m->n), rows_of(gb, kRow, 1, m->n)) == 0);
            CHECK(differing_bits(rows_of(ga, 0, 1, m->n), rows_of(gb, 0, 1, m->n)) != 0);  // the x rows do differ
        }
    }

    TEST_CASE("device: trace replay with new masks") {
        // One captured scan call (gate, shared x, bf16 out), replayed after each of three masks is written into the
        // same select buffer; each replay equals the eager call on that mask, bitwise, and no program is added.
        const ttnn::Tensor w = slots_of(kGate);
        const ttnn::Tensor x = tile_tensor(bf16_rows(32, kGate.k, 31), DataType::BFLOAT16, {1, 1, 32, kGate.k});
        ttnn::Tensor mask = mask_tensor({1.0F, 1.0F, 1.0F, 1.0F});
        const ttnn::Tensor out = filled(DataType::BFLOAT16, {1, kSlots, 32, kGate.n});
        const ttnn::Tensor eager = filled(DataType::BFLOAT16, {1, kSlots, 32, kGate.n});
        ttnn::MeshDevice* mesh = &device();
        auto& cache = device().get_program_cache();
        ttiom::ops::bfp8_slot_matmul(SlotMode::scan, x, w, mask, out);  // compiled
        const std::size_t entries = cache.num_entries();
        const auto id = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
        ttiom::ops::bfp8_slot_matmul(SlotMode::scan, x, w, mask, out);
        ttnn::operations::trace::end_trace_capture(mesh, id, ttnn::QueueId(0));
        for (const std::vector<float>& m :
             {std::vector<float>{0.0F, 1.0F, 0.0F, 0.0F}, {1.0F, 0.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F, 0.0F}}) {
            ttnn::copy_to_device(ttnn::Tensor::from_vector(m, mask.tensor_spec()), mask, ttnn::QueueId(0));
            ttnn::operations::trace::execute_trace(mesh, id, ttnn::QueueId(0), true);
            const auto replayed = out.to_vector<float>();
            ttiom::ops::bfp8_slot_matmul(SlotMode::scan, x, w, mask, eager);
            CHECK(differing_bits(replayed, eager.to_vector<float>()) == 0);
            CHECK(cache.num_entries() == entries);
        }
        ttnn::operations::trace::release_trace(mesh, id);
    }

    TEST_CASE("device: calls allocate no device memory") {
        const auto pages = make_bfp8_pages(64, 128, 5);
        const ttnn::Tensor w = slot_tensor({pages, pages});
        const ttnn::Tensor x = filled(DataType::BFLOAT16, {1, 2, 32, 128}, 1.0F);
        const ttnn::Tensor mask = mask_tensor({1.0F, 0.0F});
        const ttnn::Tensor idx = index_tensor({1, 0});
        const ttnn::Tensor out = filled(DataType::FLOAT32, {1, 2, 32, 64});
        ttiom::ops::bfp8_slot_matmul(SlotMode::scan, x, w, mask, out);  // compiled
        ttiom::ops::bfp8_slot_matmul(SlotMode::grouped, x, w, idx, out);
        tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
        const auto& allocator = device().allocator();
        const std::size_t dram = allocator->get_statistics(tt::tt_metal::BufferType::DRAM).total_allocated_bytes;
        const std::size_t l1 = allocator->get_statistics(tt::tt_metal::BufferType::L1).total_allocated_bytes;
        for (int i = 0; i < 3; ++i) {
            ttiom::ops::bfp8_slot_matmul(SlotMode::scan, x, w, mask, out);
            ttiom::ops::bfp8_slot_matmul(SlotMode::grouped, x, w, idx, out);
        }
        tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
        CHECK(allocator->get_statistics(tt::tt_metal::BufferType::DRAM).total_allocated_bytes == dram);
        CHECK(allocator->get_statistics(tt::tt_metal::BufferType::L1).total_allocated_bytes == l1);
    }
}
