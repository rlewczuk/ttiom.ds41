// SPDX-License-Identifier: Apache-2.0

// The BFP8_b Host Form's kernel (007-QWEN4-35B/BFP8-HOST-FORM) on synthetic BFP8_b records: each matrix against an
// fp64 dot over decode_bfp8_pages' values, the FFN rows against devexp's emulation, the bits across pools and rows,
// the ascending-id sums, the refusals and the scratch bytes. Nothing is written to disk.

#include <doctest/doctest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

#include "alloc_hook.hpp"
#include "bfp8.hpp"
#include "emulation.hpp"
#include "host/bfp8_form.hpp"
#include "host/bfp8_kernels.hpp"
#include "host/cpu_features.hpp"
#include "host_test.hpp"
#include "mxfp4_fixture.hpp"
#include "record_fixture.hpp"
#include "sweep_harness.hpp"
#include "synthetic.hpp"
#include "ttiom/host/host_form.hpp"

using ttiom::host::ColdPick;
using ttiom::host::HostKernel;
using ttiom::host::ThreadPool;
using ttiom::host::WaveReads;
namespace hd = ttiom::host::detail;
namespace th = ttiom::test::host;
namespace devexp = ttiom::test::devexp;

namespace {

constexpr int kLayers = 2;
constexpr int kExperts = 16;
constexpr int kDim = 2048;
constexpr int kInter = 512;
constexpr int kK = 8;
constexpr int kMaxRows = 2048;
constexpr std::size_t kPage = 1088;

constexpr ttiom::moe::MoeShape shape(float limit = 0.0F) { return {kLayers, kExperts, kK, kDim, kInter, limit, false}; }

// layers × experts records: per (layer, matrix) one page set from make_bfp8_pages; expert e's matrices are those
// pages rotated by 3e mod Rt whole tile rows (devexp::Matrix::shifted by 32 times that), its record gate | up | down
// back to back in 4 KiB-aligned memory.
class Bfp8Records {
public:
    static const Bfp8Records& get() {
        static const Bfp8Records records;
        return records;
    }
    const std::byte* record(int layer, int e) const {
        return records_->data() + static_cast<std::size_t>(layer * kExperts + e) * record_bytes_;
    }
    const devexp::Expert& expert(int layer, int e) const {
        return experts_[static_cast<std::size_t>(layer * kExperts + e)];
    }

private:
    Bfp8Records() :
        record_bytes_(hd::bfp8_record_bytes(shape())),
        records_(std::make_unique<th::AlignedBytes>(record_bytes_ * kLayers * kExperts)),
        experts_(static_cast<std::size_t>(kLayers * kExperts)) {
        const std::size_t matrix_bytes = record_bytes_ / 3;
        const int dims[3][2] = {{kInter, kDim}, {kInter, kDim}, {kDim, kInter}};  // N, K of gate, up, down
        std::vector<std::thread> threads;
        for (int l = 0; l < kLayers; ++l) {
            for (int m = 0; m < 3; ++m) {
                threads.emplace_back([this, l, m, &dims, matrix_bytes] {
                    const int N = dims[m][0], K = dims[m][1];
                    const auto pages =
                        devexp::make_bfp8_pages(N, K, 0xBF80000ULL + static_cast<std::uint64_t>(l * 3 + m));
                    const devexp::Matrix w = devexp::decode_bfp8_pages(pages, N, K);
                    const int rt = N / 32;
                    const std::size_t row_bytes = static_cast<std::size_t>(K / 32) * kPage;  // one tile row
                    for (int e = 0; e < kExperts; ++e) {
                        const int by = 3 * e % rt;
                        auto* dst = const_cast<std::byte*>(record(l, e)) + static_cast<std::size_t>(m) * matrix_bytes;
                        const std::size_t head = static_cast<std::size_t>(rt - by) * row_bytes;
                        std::memcpy(dst, pages.data() + static_cast<std::size_t>(by) * row_bytes, head);
                        std::memcpy(dst + head, pages.data(), static_cast<std::size_t>(by) * row_bytes);
                        devexp::Expert& x = experts_[static_cast<std::size_t>(l * kExperts + e)];
                        (m == 0 ? x.gate : m == 1 ? x.up : x.down) = w.shifted(32 * by);
                    }
                });
            }
        }
        for (auto& t : threads) {
            t.join();
        }
    }

    std::size_t record_bytes_;
    std::unique_ptr<th::AlignedBytes> records_;
    std::vector<devexp::Expert> experts_;
};

ThreadPool& pool_of(int workers) {
    static std::unique_ptr<ThreadPool> pools[15];
    auto& p = pools[workers];
    if (!p) {
        p = std::make_unique<ThreadPool>(th::pool_options(static_cast<std::size_t>(workers)));
    }
    return *p;
}

// bf16 bytes of bf16-exact values (the kernel's activations).
std::vector<std::byte> bf16_bytes(const std::vector<float>& v) {
    std::vector<std::byte> out(v.size() * 2);
    for (std::size_t i = 0; i < v.size(); ++i) {
        std::uint32_t b = 0;
        std::memcpy(&b, &v[i], 4);
        REQUIRE((b & 0xFFFFU) == 0);
        const auto h = static_cast<std::uint16_t>(b >> 16);
        std::memcpy(out.data() + 2 * i, &h, 2);
    }
    return out;
}

struct MatrixCheck {
    double worst = 0;  // max |got − ref| ÷ bound
    long outputs = 0;
    long over = 0;
};

// One matrix (pages mat, weights w [N, K]) on n_rows rows of x (bf16-exact): bfp8::matmul_rows over all rows, or with
// edge_only rows_dot of the first and last tile row, against an fp64 dot of the same x with w, |got − ref| ≤ 2^-16 ·
// Σ_k |x_k · w_k| (fp32 accumulation over ≤ 2,048 bf16 products, with margin).
MatrixCheck matrix_check(
    const std::byte* mat, const devexp::Matrix& w, const std::vector<float>& x, int n_rows, bool edge_only) {
    const int N = w.rows, K = w.cols;
    const auto acts = bf16_bytes(x);
    std::vector<const std::byte*> ap(static_cast<std::size_t>(n_rows));
    std::vector<float> y(static_cast<std::size_t>(n_rows) * N, std::nanf(""));
    std::vector<float*> yp(static_cast<std::size_t>(n_rows));
    for (int r = 0; r < n_rows; ++r) {
        ap[static_cast<std::size_t>(r)] = acts.data() + static_cast<std::size_t>(r) * K * 2;
        yp[static_cast<std::size_t>(r)] = y.data() + static_cast<std::size_t>(r) * N;
    }
    std::vector<int> trs;
    if (edge_only) {
        trs = {0, N / 32 - 1};
        for (const int tr : trs) {
            std::vector<float*> o(yp);
            for (auto& p : o) {
                p += 32 * tr;
            }
            hd::bfp8::rows_dot(mat, K / 32, tr, n_rows, ap.data(), o.data());
        }
    } else {
        hd::bfp8::matmul_rows(mat, N, K, n_rows, ap.data(), yp.data());
        for (int tr = 0; tr < N / 32; ++tr) {
            trs.push_back(tr);
        }
    }
    MatrixCheck c;
    for (int r = 0; r < n_rows; ++r) {
        const float* xr = x.data() + static_cast<std::size_t>(r) * K;
        for (const int tr : trs) {
            for (int n = 32 * tr; n < 32 * tr + 32; ++n) {
                const float* wn = w.row(n);
                double ref = 0, mag = 0;
                for (int k = 0; k < K; ++k) {
                    const double p = static_cast<double>(xr[k]) * wn[k];
                    ref += p;
                    mag += std::abs(p);
                }
                const double got = y[static_cast<std::size_t>(r) * N + static_cast<std::size_t>(n)];
                const double err = std::abs(got - ref), bound = std::ldexp(mag, -16);
                ++c.outputs;
                if (!(err <= bound)) {
                    ++c.over;
                }
                if (bound > 0) {
                    c.worst = std::max(c.worst, err / bound);
                }
            }
        }
    }
    return c;
}

void check_expert(int layer, int expert, int n_rows, bool edge_only) {
    const auto& recs = Bfp8Records::get();
    const auto& w = recs.expert(layer, expert);
    const std::byte* rec = recs.record(layer, expert);
    const auto x = th::mxfp4_rows(n_rows, kDim, 1.0, 900 + static_cast<std::uint64_t>(n_rows));
    const auto h = th::mxfp4_rows(n_rows, kInter, 0.5, 901 + static_cast<std::uint64_t>(n_rows));
    const char* names[3] = {"gate", "up", "down"};
    const devexp::Matrix* mats[3] = {&w.gate, &w.up, &w.down};
    const std::size_t matrix_bytes = hd::bfp8_matrix_bytes(kInter, kDim);
    for (int m = 0; m < 3; ++m) {
        CAPTURE(names[m]);
        const auto c = matrix_check(rec + m * matrix_bytes, *mats[m], m == 2 ? h : x, n_rows, edge_only);
        std::printf(
            "matrix check, %d rows, %s: worst err / bound %.4f over %ld outputs\n",
            n_rows,
            names[m],
            c.worst,
            c.outputs);
        CHECK(c.over == 0);
        CHECK(c.worst <= 1.0);
        CHECK(c.outputs == static_cast<long>(n_rows) * (edge_only ? 64 : mats[m]->rows));
    }
}

struct Batch {
    int n_rows = 0;
    std::vector<float> x;  // bf16-exact
    std::vector<ColdPick> picks;
};

std::vector<int> first_experts(int n) {
    std::vector<int> e(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        e[static_cast<std::size_t>(i)] = i;
    }
    return e;
}

// n_rows rows of x (scale 0.004, block scales as mxfp4_rows); row r has per_row[r % size] distinct experts of
// `experts` drawn at random (weights 0.05-0.5), each pick with its record of layer.
Batch batch(
    int layer, int n_rows, const std::vector<int>& per_row, const std::vector<int>& experts, std::uint64_t seed) {
    Batch b;
    b.n_rows = n_rows;
    b.x = th::mxfp4_rows(n_rows, kDim, 0.004, seed);
    th::Rng rng(seed + 1);
    for (int r = 0; r < n_rows; ++r) {
        auto pool = experts;
        const int k = per_row[static_cast<std::size_t>(r) % per_row.size()];
        for (int i = 0; i < k; ++i) {
            const std::size_t j = i + rng.below(pool.size() - static_cast<std::size_t>(i));
            std::swap(pool[static_cast<std::size_t>(i)], pool[j]);
            const int e = pool[static_cast<std::size_t>(i)];
            b.picks.push_back(
                {r, e, static_cast<float>(rng.uniform(0.05, 0.5)), 0, Bfp8Records::get().record(layer, e), nullptr});
        }
    }
    return b;
}

std::vector<float> run(HostKernel& k, int layer, const Batch& b, const WaveReads& waves = {}) {
    std::vector<float> y(static_cast<std::size_t>(b.n_rows) * kDim, 123.0F);
    k.start(layer, b.x, b.n_rows, b.picks, y, -1, waves);
    k.wait();
    return y;
}

// The rows of b alone, as their own batch (rows renumbered from 0).
Batch rows_of(const Batch& b, int r0, int n) {
    Batch out;
    out.n_rows = n;
    out.x.assign(
        b.x.begin() + static_cast<std::ptrdiff_t>(r0) * kDim, b.x.begin() + static_cast<std::ptrdiff_t>(r0 + n) * kDim);
    for (ColdPick p : b.picks) {
        if (p.row >= r0 && p.row < r0 + n) {
            p.row -= r0;
            out.picks.push_back(p);
        }
    }
    return out;
}

// 4 rows over the 6 experts 1, 3, 6, 8, 11 and 14, every expert in 1 to 3 rows.
Batch six_experts(int layer) {
    Batch b;
    b.n_rows = 4;
    b.x = th::mxfp4_rows(4, kDim, 0.004, 960);
    th::Rng rng(961);
    const int rows[6][3] = {{0, 1, -1}, {1, 2, 3}, {0, -1, -1}, {2, 3, -1}, {0, 1, 3}, {2, -1, -1}};
    const int experts[6] = {1, 3, 6, 8, 11, 14};
    for (int i = 0; i < 6; ++i) {
        for (const int r : rows[i]) {
            if (r >= 0) {
                b.picks.push_back(
                    {r,
                     experts[i],
                     static_cast<float>(rng.uniform(0.05, 0.5)),
                     0,
                     Bfp8Records::get().record(layer, experts[i]),
                     nullptr});
            }
        }
    }
    return b;
}

double rel_l2(const float* got, const float* want, int n) {
    double num = 0, den = 0;
    for (int i = 0; i < n; ++i) {
        num += (static_cast<double>(got[i]) - want[i]) * (static_cast<double>(got[i]) - want[i]);
        den += static_cast<double>(want[i]) * want[i];
    }
    return std::sqrt(num / den);
}

// FFN rows of b against devexp's emulation on the decoded matrices: per row with picks rel L2 ≤ 2e-3 (only bf16
// rounding flips of g, u and h differ), rows without picks exactly +0.
void check_rows(int layer, const Batch& b, float limit) {
    std::vector<devexp::Pick> picks;
    picks.reserve(b.picks.size());
    for (const auto& p : b.picks) {
        picks.push_back({p.row, p.expert, p.weight, &Bfp8Records::get().expert(layer, p.expert)});
    }
    const auto want = devexp::row_sums(b.n_rows, picks, devexp::pick_outputs(b.x, picks, kDim, limit, false), kDim);
    auto k = hd::make_bfp8_kernel(shape(limit), pool_of(14), kMaxRows);
    const auto y = run(*k, layer, b);
    double worst = 0;
    for (int r = 0; r < b.n_rows; ++r) {
        CAPTURE(r);
        const float* yr = y.data() + static_cast<std::size_t>(r) * kDim;
        const bool picked = std::any_of(b.picks.begin(), b.picks.end(), [r](const ColdPick& p) { return p.row == r; });
        if (!picked) {
            CHECK(std::all_of(yr, yr + kDim, [](float v) { return v == 0.0F && !std::signbit(v); }));
            continue;
        }
        const double l2 = rel_l2(yr, want.data() + static_cast<std::size_t>(r) * kDim, kDim);
        worst = std::max(worst, l2);
        CHECK(l2 <= 2e-3);
    }
    std::printf(
        "FFN rows, limit %g, %d rows, %zu picks: worst rel L2 %.2e\n",
        static_cast<double>(limit),
        b.n_rows,
        b.picks.size(),
        worst);
}

}  // namespace

TEST_SUITE("bfp8") {
    TEST_CASE("the record sizes: 1,114,112 B a Qwen gate, 3,342,336 B a Qwen record") {
        CHECK(hd::bfp8_matrix_bytes(512, 2048) == 1114112);
        CHECK(hd::bfp8_record_bytes({40, 256, 8, 2048, 512, 0.0F, false}) == 3342336);
        CHECK(hd::bfp8_matrix_bytes(96, 96) == 9 * kPage);
        // The pack's 4 KiB tensor alignment: a 64 x 64 matrix's 4,352 B of pages take 8,192 B.
        CHECK(hd::bfp8_matrix_stride(512, 2048) == 1114112);
        CHECK(hd::bfp8_matrix_stride(64, 64) == 8192);
        CHECK(hd::bfp8_record_bytes({1, 2, 2, 64, 64, 0.0F, false}) == 2 * 8192 + 4352);
    }

    TEST_CASE("FFN rows at 64 x 64: matrices at the 4 KiB stride, padding of 0xFF, against devexp's emulation") {
        constexpr int d = 64, n_experts = 2;
        const ttiom::moe::MoeShape mini{1, n_experts, 2, d, d, 0.0F, false};
        const std::size_t stride = hd::bfp8_matrix_stride(d, d), matrix = hd::bfp8_matrix_bytes(d, d);
        const std::size_t slot = (hd::bfp8_record_bytes(mini) + 4095) / 4096 * 4096;
        th::AlignedBytes mem(slot * n_experts);
        std::memset(mem.data(), 0xFF, mem.size);
        std::vector<devexp::Expert> experts(n_experts);
        for (int e = 0; e < n_experts; ++e) {
            devexp::Expert& x = experts[static_cast<std::size_t>(e)];
            devexp::Matrix* mats[3] = {&x.gate, &x.up, &x.down};
            for (int m = 0; m < 3; ++m) {
                const auto pages = devexp::make_bfp8_pages(d, d, 0xB0F0ULL + static_cast<std::uint64_t>(3 * e + m));
                std::memcpy(mem.data() + e * slot + m * stride, pages.data(), matrix);
                *mats[m] = devexp::decode_bfp8_pages(pages, d, d);
            }
        }
        const std::vector<float> x = th::mxfp4_rows(3, d, 0.05, 990);
        // Row 0 picks both experts, row 1 expert 1, row 2 none.
        const std::vector<ColdPick> picks = {
            {0, 0, 0.3F, 0, mem.data(), nullptr},
            {0, 1, 0.2F, 0, mem.data() + slot, nullptr},
            {1, 1, 0.4F, 0, mem.data() + slot, nullptr}};
        std::vector<devexp::Pick> want_picks;
        for (const auto& p : picks) {
            want_picks.push_back({p.row, p.expert, p.weight, &experts[static_cast<std::size_t>(p.expert)]});
        }
        const auto want = devexp::row_sums(3, want_picks, devexp::pick_outputs(x, want_picks, d, 0.0F, false), d);
        auto k = hd::make_bfp8_kernel(mini, pool_of(2), 32);
        std::vector<float> y(3 * d, 123.0F);
        k->start(0, x, 3, picks, y, -1, {});
        k->wait();
        CHECK(rel_l2(y.data(), want.data(), d) <= 2e-3);
        CHECK(rel_l2(y.data() + d, want.data() + d, d) <= 2e-3);
        CHECK(std::all_of(y.begin() + 2 * d, y.end(), [](float v) { return v == 0.0F && !std::signbit(v); }));
    }

    TEST_CASE("matrix check: every output of gate, up and down at 1, 8 and 32 rows is within the bound") {
        check_expert(0, 5, 1, false);
        check_expert(1, 11, 8, false);
        check_expert(0, 14, 32, false);
    }

    TEST_CASE("matrix check: a 96 x 96 matrix (3 K tiles) at 1, 3 and 17 rows") {
        const auto pages = devexp::make_bfp8_pages(96, 96, 77);
        const auto w = devexp::decode_bfp8_pages(pages, 96, 96);
        for (const int rows : {1, 3, 17}) {
            CAPTURE(rows);
            const auto c = matrix_check(pages.data(), w, th::mxfp4_rows(rows, 96, 1.0, 78), rows, false);
            CHECK(c.over == 0);
            CHECK(c.outputs == 96L * rows);
        }
    }

    TEST_CASE("matrix check: hand-built tile with a zero row, magnitudes 1 and 127, both signs, exponents 7 and 254") {
        // op_bfp8_slot_matmul's host tile: face 0 row 0 (W row 0, columns 0-15): e 7, q 1 (+) at column 0, q 127 (-)
        // at column 1. Face 3 row 15 (W row 31, columns 16-31): e 254, q 127 (+) at column 31, q 1 (-) at column 16.
        // Face 1 row 2 (W row 2, columns 16-31): e 0, all zero. vdpbf16ps flushes subnormals and the e-254 values
        // overflow with large x: |x| in [1, 2) at columns 0-15 keeps the e-7 products normal, |x| ≤ 2^-4 at columns
        // 16-31 the e-254 ones finite.
        std::vector<std::byte> page(kPage, std::byte{0});
        page[0] = std::byte{7};
        page[64 + 0] = std::byte{0x01};
        page[64 + 1] = std::byte{0xFF};
        page[(16 * 3) + 15] = std::byte{254};
        page[64 + (256 * 3) + (16 * 15) + 15] = std::byte{0x7F};
        page[64 + (256 * 3) + (16 * 15) + 0] = std::byte{0x81};
        // more rows: W row 5 (face 0 row 5) e 130 with every magnitude 64..79 and alternating signs
        page[5] = std::byte{130};
        for (int j = 0; j < 16; ++j) {
            page[64 + (16 * 5) + j] = static_cast<std::byte>((64 + j) | ((j & 1) != 0 ? 0x80 : 0));
        }
        const auto w = devexp::decode_bfp8_pages(page, 32, 32);
        std::vector<float> x(std::size_t{2} * 32);
        for (int r = 0; r < 2; ++r) {
            for (int j = 0; j < 32; ++j) {
                x[static_cast<std::size_t>(r * 32 + j)] =
                    j < 16 ? 1.0F + static_cast<float>((j + 3 * r) % 8) / 8.0F
                           : std::ldexp(1.0F + static_cast<float>(j % 4) / 4.0F, -5 - r);
            }
        }
        for (const int rows : {1, 2}) {
            CAPTURE(rows);
            const auto c = matrix_check(page.data(), w, x, rows, false);
            CHECK(c.over == 0);
        }
        // the zero rows give +0 exactly; W row 0 and 31 give their exact sums
        const auto acts = bf16_bytes(x);
        const std::byte* ap[1] = {acts.data()};
        float y[32];
        float* yp[1] = {y};
        hd::bfp8::matmul_rows(page.data(), 32, 32, 1, ap, yp);
        CHECK(y[2] == 0.0F);
        CHECK(y[0] == std::ldexp(x[0] - 127.0F * x[1], -126));
        CHECK(y[31] == std::ldexp(127.0F * x[31] - x[16], 121));
    }

    TEST_CASE("matrix check: 2,048 rows, the first and last tile row of gate, up and down, within the bound") {
        check_expert(1, 2, 2048, true);
    }

    TEST_CASE("FFN rows against devexp's emulation: 1 row of 8 experts, 9 rows over 12 experts with an empty row") {
        check_rows(0, batch(0, 1, {8}, first_experts(16), 920), 0.0F);
        check_rows(1, batch(1, 9, {8, 3, 1, 8, 2, 5, 4, 8, 0}, {0, 1, 2, 3, 5, 7, 8, 9, 11, 12, 13, 15}, 921), 0.0F);
    }

    TEST_CASE("FFN rows against devexp's emulation at swiglu_limit 10") {
        // x 64 times larger, so g and u reach the clamp.
        Batch b = batch(1, 8, {8}, first_experts(16), 922);
        for (float& v : b.x) {
            v *= 64.0F;
        }
        check_rows(1, b, 10.0F);
    }

    TEST_CASE("bits: the same y on pools of 1, 2, 5 and 14, and a row's bits alone, in 32 rows and in 2,048") {
        const Batch big = batch(1, 2048, {8}, first_experts(16), 930);
        const Batch b32 = rows_of(big, 0, 32);
        std::vector<float> want;
        for (const int workers : {1, 2, 5, 14}) {
            CAPTURE(workers);
            auto k = hd::make_bfp8_kernel(shape(), pool_of(workers), kMaxRows);
            const auto y = run(*k, 1, b32);
            if (want.empty()) {
                want = y;
            }
            CHECK(th::same_bits(y, want));
        }
        auto k = hd::make_bfp8_kernel(shape(), pool_of(14), kMaxRows);
        const auto y = run(*k, 1, big);
        CHECK(th::same_bits(std::span<const float>(y).first(std::size_t{32} * kDim), want));
        for (const int r : {0, 2047}) {
            CAPTURE(r);
            const auto alone = run(*k, 1, rows_of(big, r, 1));
            CHECK(th::same_bits(std::span<const float>(y).subspan(static_cast<std::size_t>(r) * kDim, kDim), alone));
        }
    }

    TEST_CASE("a row's bits in a Prefill Sweep's 8,192-row job equal its own 2,048-row chunk's") {
        const Batch big = batch(1, 4 * kMaxRows, {1, 2}, first_experts(16), 940);
        auto k = hd::make_bfp8_kernel(shape(), pool_of(14), 4 * kMaxRows);
        const auto y = run(*k, 1, big);
        for (const int c : {0, 3}) {
            CAPTURE(c);
            const auto alone = run(*k, 1, rows_of(big, c * kMaxRows, kMaxRows));
            CHECK(th::same_bits(
                std::span<const float>(y).subspan(static_cast<std::size_t>(c) * kMaxRows * kDim, alone.size()), alone));
        }
    }

    // 64 splits × 3 orders on a 4-worker pool and one wave chain, each against the 14-worker pool's all-resident bits
    // (4 workers: see test_mxfp4.cpp's case).
    TEST_CASE(
        "ascending-id sums: every Host/Offline split and arrival order, and a wave chain, give the all-resident bits") {
        const int layer = 1;
        const Batch b = six_experts(layer);
        const std::vector<int> experts = {1, 3, 6, 8, 11, 14};
        auto k = hd::make_bfp8_kernel(shape(), pool_of(14), kMaxRows);
        const auto want = run(*k, layer, b);
        auto k4 = hd::make_bfp8_kernel(shape(), pool_of(4), kMaxRows);
        th::Slots slots(
            {hd::bfp8_record_bytes(shape()), [](int e) { return Bfp8Records::get().record(layer, e); }}, kExperts);
        th::Rng rng(962);
        int same = 0;
        int runs = 0;
        for (int split = 0; split < 64; ++split) {
            std::vector<int> offline;
            for (int i = 0; i < 6; ++i) {
                if ((split >> i & 1) != 0) {
                    offline.push_back(experts[static_cast<std::size_t>(i)]);
                }
            }
            for (int order = 0; order < 3; ++order) {
                auto arrival = offline;
                for (std::size_t i = arrival.size(); i > 1; --i) {
                    std::swap(arrival[i - 1], arrival[rng.below(i)]);
                }
                const auto picks = th::split_picks(b.picks, slots, offline);
                std::atomic<bool> go{false};
                std::thread t = th::arrive(slots, arrival, rng.next(), go);
                std::vector<float> y(want.size(), 123.0F);
                k4->start(layer, b.x, b.n_rows, picks, y, -1, {});
                go.store(true, std::memory_order_release);
                k4->wait();
                t.join();
                same += th::same_bits(y, want) ? 1 : 0;
                ++runs;
            }
        }
        CHECK(same == runs);
        // a wave chain: slot 1 holds 1, then 6, then 14
        th::FakeReader reader(slots);
        slots.poison(1);
        slots.land(1, 1);
        auto picks = b.picks;
        for (auto& p : picks) {
            if (p.expert == 1 || p.expert == 6 || p.expert == 14) {
                p.record = slots.slot(1);
                p.landed = p.expert == 1 ? nullptr : &slots.mark(1);
            }
        }
        const std::vector<ttiom::host::WaveRead> reads = {{1, 6, &slots.mark(1), 1}, {6, 14, &slots.mark(1), 1}};
        Batch waved = b;
        waved.picks = picks;
        CHECK(th::same_bits(run(*k, layer, waved, reader.hook(reads)), want));
        CHECK(reader.calls() == 2);
    }

    TEST_CASE("start refuses a pick without a record and an expert with two records, before writing y") {
        auto k = hd::make_bfp8_kernel(shape(), pool_of(14), kMaxRows);
        const Batch b = batch(0, 2, {8}, first_experts(16), 940);
        std::vector<float> y(std::size_t{2} * kDim, 7.0F);
        auto none = b.picks;
        none[3].record = nullptr;
        CHECK_THROWS_WITH_AS(
            k->start(0, b.x, 2, none, y, -1, {}), doctest::Contains("HostKernel (bfp8_b)"), std::invalid_argument);
        auto two = b.picks;
        two.push_back({1, two[0].expert, 0.1F, 0, Bfp8Records::get().record(0, (two[0].expert + 1) % 16), nullptr});
        CHECK_THROWS_WITH_AS(
            k->start(0, b.x, 2, two, y, -1, {}),
            doctest::Contains("differ in record or landed"),
            std::invalid_argument);
        CHECK_THROWS_AS(k->start(2, b.x, 2, b.picks, y, -1, {}), std::invalid_argument);
        CHECK(std::all_of(y.begin(), y.end(), [](float v) { return v == 7.0F; }));
    }

    TEST_CASE(
        "make_bfp8_kernel refuses round_fp8, dims off the tile grid, max_rows 0, no experts and a CPU without "
        "AVX512_BF16") {
        auto bad = shape();
        bad.round_fp8 = true;
        CHECK_THROWS_WITH_AS(
            (void)hd::make_bfp8_kernel(bad, pool_of(1), 32), doctest::Contains("round_fp8"), std::invalid_argument);
        bad = shape();
        bad.dim = 2050;
        CHECK_THROWS_WITH_AS(
            (void)hd::make_bfp8_kernel(bad, pool_of(1), 32), doctest::Contains("dim 2050"), std::invalid_argument);
        bad = shape();
        bad.inter = 512 + 16;
        CHECK_THROWS_AS((void)hd::make_bfp8_kernel(bad, pool_of(1), 32), std::invalid_argument);
        CHECK_THROWS_AS((void)hd::make_bfp8_kernel(shape(), pool_of(1), 0), std::invalid_argument);
        bad = shape();
        bad.experts = 0;
        CHECK_THROWS_AS((void)hd::make_bfp8_kernel(bad, pool_of(1), 32), std::invalid_argument);
        bad = shape();
        bad.k = 1 << 20;
        CHECK_THROWS_AS((void)hd::make_bfp8_kernel(bad, pool_of(1), 1 << 12), std::invalid_argument);
        // inter a multiple of 32 but not of 64 is fine
        bad = shape();
        bad.inter = 96;
        CHECK_NOTHROW((void)hd::make_bfp8_kernel(bad, pool_of(1), 32));
        hd::CpuFeatures fake = hd::detect_cpu_features();
        fake.avx512bf16 = false;
        const hd::ScopedCpuFeatures scoped(fake);
        CHECK_THROWS_WITH_AS(
            (void)hd::make_bfp8_kernel(shape(), pool_of(1), 32), doctest::Contains("AVX512_BF16"), std::runtime_error);
    }

    TEST_CASE(
        "make_kernel allocates at most scratch_bytes, at R 2,048 on 16 workers at least 95 %; start and wait nothing") {
        ThreadPool pool(th::pool_options(16));
        const std::size_t want = hd::bfp8_scratch_bytes(shape(), kMaxRows);
        th::start_counting_allocations();
        auto k = hd::make_bfp8_kernel(shape(), pool, kMaxRows);
        th::stop_counting_allocations();
        const std::size_t got = th::allocated_bytes();
        // The fixture has 16 experts; docs/architecture.md § 10.5 gives Qwen's figure (256 experts, 8 picks).
        const std::size_t model = hd::bfp8_scratch_bytes({40, 256, 8, 2048, 512, 0.0F, false}, kMaxRows);
        std::printf(
            "scratch_bytes(2,048) = %zu B (Qwen's shape: %zu B); make_kernel allocated %zu B\n", want, model, got);
        CHECK(got <= want);
        CHECK(static_cast<double>(got) >= 0.95 * static_cast<double>(want));
        const Batch b = batch(0, 32, {8}, first_experts(16), 950);
        std::vector<float> y(std::size_t{32} * kDim);
        k->start(0, b.x, 32, b.picks, y, -1, {});  // warm
        k->wait();
        th::start_counting_allocations();
        k->start(0, b.x, 32, b.picks, y, -1, {});
        k->wait();
        CHECK(th::stop_counting_allocations() == 0);
    }
}
