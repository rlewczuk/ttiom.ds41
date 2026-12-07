// SPDX-License-Identifier: Apache-2.0

#include "oracle.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <stdexcept>
#include <thread>

#include "ggml/ref_dequant.h"
#include "host/kernels.hpp"

namespace ttiom::test::host {

namespace hd = ttiom::host::detail;

void dequantize_weight_row(int type, const void* row, float* out, int k) {
    switch (type) {
        case hd::type_iq2_xxs: dequantize_row_iq2_xxs(row, out, k); return;
        case hd::type_iq2_xs: dequantize_row_iq2_xs(row, out, k); return;
        case hd::type_iq2_s: dequantize_row_iq2_s(row, out, k); return;
        case hd::type_iq3_xxs: dequantize_row_iq3_xxs(row, out, k); return;
        default: throw std::invalid_argument("dequantize_weight_row: unknown type");
    }
}

void dequantize_q8k(const void* blocks, int k_blocks, double* out) {
    const auto* p = static_cast<const std::byte*>(blocks);
    for (int b = 0; b < k_blocks; ++b, p += hd::q8k_block_bytes) {
        float d = 0.0F;
        std::memcpy(&d, p, sizeof d);
        const auto* qs = reinterpret_cast<const std::int8_t*>(p + 4);
        for (int j = 0; j < hd::qk_k; ++j) {
            out[b * hd::qk_k + j] = static_cast<double>(d) * qs[j];
        }
    }
}

namespace {

// Columns per pass over an x row: each x row is read once per block instead of once per column.
constexpr int column_block = 8;

// o[j] = W_j · xr for the NB weight columns w[j * k, (j + 1) * k). Lane l of acc[j] is
// chain l, the sum of w[i + l] · xr[i + l] over i in steps of 4, and the four are summed as
// (0 + 1) + (2 + 3): the bits of the scalar four-chain loop over one column. The target is
// AVX without FMA, so no multiply-add is fused. Only the AVX-512 suites call the oracle (main.cpp).
template <int NB>
__attribute__((target("avx"))) void dot_columns(const double* w, const double* xr, int k, double* o) {
    __m256d acc[NB];  // four chains per column: fp64 keeps the error negligible
    for (int j = 0; j < NB; ++j) {
        acc[j] = _mm256_setzero_pd();
    }
    for (int i = 0; i < k; i += 4) {
        const __m256d xi = _mm256_loadu_pd(xr + i);
#pragma GCC unroll 8  // at -O2, a rolled loop over j keeps acc in memory
        for (int j = 0; j < NB; ++j) {
            const __m256d wi = _mm256_loadu_pd(w + static_cast<std::ptrdiff_t>(j) * k + i);
            acc[j] = _mm256_add_pd(acc[j], _mm256_mul_pd(wi, xi));
        }
    }
    for (int j = 0; j < NB; ++j) {
        alignas(32) double c[4];
        _mm256_store_pd(c, acc[j]);
        o[j] = (c[0] + c[1]) + (c[2] + c[3]);
    }
}

using DotColumns = void (*)(const double*, const double*, int, double*);
constexpr DotColumns dots[column_block + 1] = {
    nullptr,
    dot_columns<1>,
    dot_columns<2>,
    dot_columns<3>,
    dot_columns<4>,
    dot_columns<5>,
    dot_columns<6>,
    dot_columns<7>,
    dot_columns<8>};

}  // namespace

void oracle_matmul_f64(std::span<const OracleMatmulF64> calls) {
    // Threads claim (call, column block) items from one counter rather than an even split:
    // under load a preempted thread holds back the batch by one block, not by 1/threads of it.
    // Each column's sum is the same whichever thread computes it.
    std::vector<int> first_block(calls.size() + 1, 0);  // call i owns items [first_block[i], first_block[i + 1])
    int max_k = 0;
    for (std::size_t i = 0; i < calls.size(); ++i) {
        const int n_cols = calls[i].c1 - calls[i].c0;
        first_block[i + 1] = first_block[i] + (n_cols + column_block - 1) / column_block;
        max_k = std::max(max_k, calls[i].k_blocks * hd::qk_k);
    }
    const int n_items = first_block.back();
    std::atomic<int> next_item{0};
    const auto columns = [&] {
        std::vector<float> wf(static_cast<std::size_t>(max_k));
        std::vector<double> w(static_cast<std::size_t>(column_block) * static_cast<std::size_t>(max_k));
        for (int item = next_item.fetch_add(1, std::memory_order_relaxed); item < n_items;
             item = next_item.fetch_add(1, std::memory_order_relaxed)) {
            const auto at = static_cast<std::size_t>(
                std::upper_bound(first_block.begin(), first_block.end(), item) - first_block.begin() - 1);
            const OracleMatmulF64& m = calls[at];
            const int k = m.k_blocks * hd::qk_k;
            const int n_cols = m.c1 - m.c0;
            const int c = m.c0 + (item - first_block[at]) * column_block;
            const int nb = std::min(column_block, m.c1 - c);
            for (int j = 0; j < nb; ++j) {
                dequantize_weight_row(
                    m.type,
                    static_cast<const std::byte*>(m.weights) + static_cast<std::size_t>(c + j) * m.row_bytes,
                    wf.data(),
                    k);
                std::copy(wf.begin(), wf.begin() + k, w.begin() + static_cast<std::ptrdiff_t>(j) * k);
            }
            for (int r = 0; r < m.n_rows; ++r) {
                const double* xr = m.x + static_cast<std::size_t>(r) * static_cast<std::size_t>(k);
                double* o = m.out + static_cast<std::size_t>(r) * static_cast<std::size_t>(n_cols) + (c - m.c0);
                dots[nb](w.data(), xr, k, o);
            }
        }
    };
    // 16 is the machine's physical core count: more threads add spawn and TLS cost, not speed.
    constexpr int max_threads = 16;
    const int threads =
        std::max(1, std::min({max_threads, static_cast<int>(std::thread::hardware_concurrency()), n_items}));
    std::vector<std::thread> pool;
    pool.reserve(static_cast<std::size_t>(threads));
    for (int t = 0; t < threads; ++t) {
        pool.emplace_back(columns);
    }
    for (auto& th : pool) {
        th.join();
    }
}

void oracle_matmul_f64(
    int type,
    const void* weights,
    std::size_t row_bytes,
    int k_blocks,
    int c0,
    int c1,
    int n_rows,
    const double* x,
    double* out) {
    const OracleMatmulF64 call{type, weights, row_bytes, k_blocks, c0, c1, n_rows, x, out};
    oracle_matmul_f64(std::span(&call, 1));
}

void oracle_matmul(
    int type,
    const void* weights,
    std::size_t row_bytes,
    int k_blocks,
    int c0,
    int c1,
    int n_rows,
    const void* const* x,
    double* out) {
    const std::size_t k = static_cast<std::size_t>(k_blocks) * hd::qk_k;
    std::vector<double> xd(static_cast<std::size_t>(n_rows) * k);
    for (int r = 0; r < n_rows; ++r) {
        dequantize_q8k(x[r], k_blocks, xd.data() + static_cast<std::size_t>(r) * k);
    }
    oracle_matmul_f64(type, weights, row_bytes, k_blocks, c0, c1, n_rows, xd.data(), out);
}

double rel_l2(const float* got, const double* want, std::size_t n) {
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double e = static_cast<double>(got[i]) - want[i];
        num += e * e;
        den += want[i] * want[i];
    }
    return den == 0.0 ? std::sqrt(num) : std::sqrt(num / den);
}

}  // namespace ttiom::test::host
