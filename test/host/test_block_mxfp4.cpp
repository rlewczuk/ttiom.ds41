// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "ggml/ref_mxfp4.h"
#include "host/cpu_features.hpp"
#include "host/mxfp4_kernels.hpp"
#include "host_test.hpp"
#include "synthetic.hpp"
#include "ttiom/host/quant_registry.hpp"
#include "ttiom/host/thread_pool.hpp"

namespace {

using namespace ttiom;
using namespace ttiom::host;
namespace th = ttiom::test::host;

// Standard OCP MXFP4 E2M1 table (unswapped): index -> float value.
constexpr std::array<float, 16> kE2m1 = {
    0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F, -0.0F, -0.5F, -1.0F, -1.5F, -2.0F, -3.0F, -4.0F, -6.0F};

constexpr std::size_t kBlockBytes = 17;

float e8m0_to_float(std::uint8_t e) {
    if (e == 0) {
        return 0.0F;
    }
    return std::ldexp(1.0F, static_cast<int>(e) - 127);
}

// Independent FP32 reference: exact dequant of row-major block_mxfp4 dotted with fp32 activations.
float ref_block_mxfp4_dot(const std::byte* row_ptr, int k, const float* act) {
    const int nb = k / 32;
    double acc = 0.0;
    for (int b = 0; b < nb; ++b) {
        const auto* blk = reinterpret_cast<const std::uint8_t*>(row_ptr + static_cast<std::size_t>(b) * kBlockBytes);
        const float scale = e8m0_to_float(blk[0]);
        for (int j = 0; j < 16; ++j) {
            const std::uint8_t byte = blk[1 + j];
            const float w_lo = kE2m1[byte & 0x0FU] * scale;
            const float w_hi = kE2m1[byte >> 4U] * scale;
            acc += static_cast<double>(w_lo) * static_cast<double>(act[32 * b + j]);
            acc += static_cast<double>(w_hi) * static_cast<double>(act[32 * b + 16 + j]);
        }
    }
    return static_cast<float>(acc);
}

// Generates deterministic row-major block_mxfp4 weights [N, K] with realistic E8M0 scales.
std::vector<std::byte> make_random_mxfp4(int n, int k, std::uint64_t seed) {
    th::Rng rng(seed);
    const std::size_t row_bytes = static_cast<std::size_t>(k / 32) * kBlockBytes;
    std::vector<std::byte> w(static_cast<std::size_t>(n) * row_bytes);
    for (int r = 0; r < n; ++r) {
        for (int b = 0; b < k / 32; ++b) {
            auto* blk = reinterpret_cast<std::uint8_t*>(
                w.data() + static_cast<std::size_t>(r) * row_bytes + static_cast<std::size_t>(b) * kBlockBytes);
            // Scales in [2^-12, 2^-4] -> e in [115, 123]
            blk[0] = static_cast<std::uint8_t>(115 + rng.below(9));
            for (int j = 0; j < 16; ++j) {
                blk[1 + j] = static_cast<std::uint8_t>(rng.below(256));
            }
        }
    }
    return w;
}

// Generates deterministic fp32 activations [n_rows, k].
std::vector<float> make_random_x(int n_rows, int k, double scale, std::uint64_t seed) {
    th::Rng rng(seed);
    std::vector<float> x(static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(k));
    for (float& v : x) {
        v = static_cast<float>(rng.uniform(-scale, scale));
    }
    return x;
}

double rel_l2(const std::vector<float>& got, const std::vector<float>& ref) {
    REQUIRE(got.size() == ref.size());
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

TEST_SUITE("block_mxfp4") {
    TEST_CASE("MXFP4 is registered in QuantRegistry with AVX512_BF16 gating") {
        const QuantKernel& k = QuantRegistry::instance().require(gguf::Type::MXFP4);
        CHECK(k.type == gguf::Type::MXFP4);
        CHECK(k.act_format == ActFormat::bf16_act_quant);
        CHECK(k.col_block == 32);
        CHECK(k.min_k_multiple == 32);
        CHECK(k.workspace_bytes == 0);
        REQUIRE(k.matmul_rows != nullptr);
        REQUIRE(k.missing_cpu_feature != nullptr);

        detail::CpuFeatures no_bf16 = detail::detect_cpu_features();
        no_bf16.avx512bf16 = false;
        detail::ScopedCpuFeatures guard(no_bf16);
        try {
            (void)QuantRegistry::instance().require(gguf::Type::MXFP4);
            FAIL("expected std::runtime_error");
        } catch (const std::runtime_error& e) {
            const std::string msg = e.what();
            CHECK(msg.find("AVX512_BF16") != std::string::npos);
        }
    }

    TEST_CASE("exact single-block decode covers all 16 E2M1 codes, nibble split, and e=0/1/127") {
        // 16 output rows x 32 K: row c has all low nibbles = c, high nibbles = (15 - c).
        // Activations are 1.0 for K 0..15 and 2.0 for K 16..31 (exact in BF16 and E4M3).
        constexpr int n = 16;
        constexpr int k = 32;
        std::vector<std::byte> w(static_cast<std::size_t>(n) * kBlockBytes);
        for (int c = 0; c < n; ++c) {
            auto* blk = reinterpret_cast<std::uint8_t*>(w.data() + static_cast<std::size_t>(c) * kBlockBytes);
            blk[0] = (c == 0) ? 0 : (c == 1 ? 128 : 127);  // e=0 (zero), e=128 (2x), e=127 (1x)
            const auto lo = static_cast<std::uint8_t>(c & 0x0F);
            const auto hi = static_cast<std::uint8_t>((15 - c) & 0x0F);
            for (int j = 0; j < 16; ++j) {
                blk[1 + j] = static_cast<std::uint8_t>(lo | (hi << 4U));
            }
        }

        std::array<float, k> x_f32{};
        for (int j = 0; j < 16; ++j) {
            x_f32[static_cast<std::size_t>(j)] = 1.0F;
            x_f32[static_cast<std::size_t>(16 + j)] = 2.0F;
        }
        std::vector<std::byte> x_q(act_bytes(ActFormat::bf16_act_quant, k));
        quantize_act_row(ActFormat::bf16_act_quant, x_f32.data(), k, x_q.data());
        std::array<float, k> x_act{};
        detail::mxfp4::act_values(x_q.data(), k, x_act.data());

        std::vector<float> y(n, -999.0F);
        const void* xp[1] = {x_q.data()};
        float* yp[1] = {y.data()};
        const QuantKernel& kern = QuantRegistry::instance().require(gguf::Type::MXFP4);
        kern.matmul_rows(QuantMatmulArgs{
            .weights = w.data(),
            .row_bytes = kBlockBytes,
            .n_k = k,
            .c0 = 0,
            .c1 = n,
            .n_rows = 1,
            .x = xp,
            .y = yp,
            .accumulate = false,
            .workspace = nullptr,
        });

        for (int c = 0; c < n; ++c) {
            const float expected =
                ref_block_mxfp4_dot(w.data() + static_cast<std::size_t>(c) * kBlockBytes, k, x_act.data());
            CHECK(y[static_cast<std::size_t>(c)] == doctest::Approx(expected).epsilon(1e-5));
        }
    }

    TEST_CASE("matches FP32 reference (rel L2 <= 1e-3) and ref_mxfp4.c") {
        constexpr int n = 128;
        constexpr int k = 1024;
        constexpr int n_rows = 8;
        const std::size_t row_bytes = static_cast<std::size_t>(k / 32) * kBlockBytes;
        const auto w = make_random_mxfp4(n, k, 42);
        const auto x_f32 = make_random_x(n_rows, k, 0.05, 100);

        const std::size_t ab = act_bytes(ActFormat::bf16_act_quant, k);
        std::vector<std::byte> x_q(static_cast<std::size_t>(n_rows) * ab);
        std::vector<float> x_act(static_cast<std::size_t>(n_rows) * k);
        std::vector<const void*> xp(n_rows);
        for (int r = 0; r < n_rows; ++r) {
            quantize_act_row(
                ActFormat::bf16_act_quant,
                x_f32.data() + static_cast<std::size_t>(r) * k,
                k,
                x_q.data() + static_cast<std::size_t>(r) * ab);
            detail::mxfp4::act_values(
                x_q.data() + static_cast<std::size_t>(r) * ab, k, x_act.data() + static_cast<std::size_t>(r) * k);
            xp[static_cast<std::size_t>(r)] = x_q.data() + static_cast<std::size_t>(r) * ab;
        }

        std::vector<float> y(static_cast<std::size_t>(n_rows) * n, 0.0F);
        std::vector<float*> yp(n_rows);
        for (int r = 0; r < n_rows; ++r) {
            yp[static_cast<std::size_t>(r)] = y.data() + static_cast<std::size_t>(r) * n;
        }

        const QuantKernel& kern = QuantRegistry::instance().require(gguf::Type::MXFP4);
        kern.matmul_rows(QuantMatmulArgs{
            .weights = w.data(),
            .row_bytes = row_bytes,
            .n_k = k,
            .c0 = 0,
            .c1 = n,
            .n_rows = n_rows,
            .x = xp.data(),
            .y = yp.data(),
            .accumulate = false,
            .workspace = nullptr,
        });

        // 1. Exact FP32 block_mxfp4 dequant + act_values
        std::vector<float> ref_fp32(static_cast<std::size_t>(n_rows) * n);
        for (int r = 0; r < n_rows; ++r) {
            for (int c = 0; c < n; ++c) {
                ref_fp32[static_cast<std::size_t>(r) * n + static_cast<std::size_t>(c)] = ref_block_mxfp4_dot(
                    w.data() + static_cast<std::size_t>(c) * row_bytes,
                    k,
                    x_act.data() + static_cast<std::size_t>(r) * k);
            }
        }
        CHECK(rel_l2(y, ref_fp32) <= 1e-3);

        // 2. ref_mxfp4.c (Q8_0 activations vs BF16 act_quant: E4M3 quantization noise is ~2-3%)
        const std::size_t q8_bytes = act_bytes(ActFormat::q8_0, k);
        std::vector<std::byte> x_q8(q8_bytes);
        std::vector<float> ref_ggml(static_cast<std::size_t>(n_rows) * n);
        for (int r = 0; r < n_rows; ++r) {
            quantize_row_q8_0_ref(x_f32.data() + static_cast<std::size_t>(r) * k, x_q8.data(), k);
            for (int c = 0; c < n; ++c) {
                float s = 0.0F;
                ggml_vec_dot_mxfp4_q8_0_generic(
                    k, &s, 0, w.data() + static_cast<std::size_t>(c) * row_bytes, 0, x_q8.data(), 0, 1);
                ref_ggml[static_cast<std::size_t>(r) * n + static_cast<std::size_t>(c)] = s;
            }
        }
        CHECK(rel_l2(y, ref_ggml) <= 0.05);
    }

    TEST_CASE("accumulate flag and partial [c0, c1) with non-multiple-of-4 tail") {
        constexpr int n = 39;
        constexpr int k = 128;
        const std::size_t row_bytes = static_cast<std::size_t>(k / 32) * kBlockBytes;
        const auto w = make_random_mxfp4(n, k, 7);
        const auto x_f32 = make_random_x(2, k, 0.1, 8);
        const std::size_t ab = act_bytes(ActFormat::bf16_act_quant, k);
        std::vector<std::byte> x_q(2 * ab);
        quantize_act_row(ActFormat::bf16_act_quant, x_f32.data(), k, x_q.data());
        quantize_act_row(ActFormat::bf16_act_quant, x_f32.data() + k, k, x_q.data() + ab);
        const void* xp[2] = {x_q.data(), x_q.data() + ab};

        constexpr int c0 = 5;
        constexpr int c1 = 38;  // 33 columns (8*4 + 1 tail)
        constexpr int cols = c1 - c0;
        std::vector<float> y_store(2 * cols, 99.0F);
        std::vector<float> y_acc(2 * cols, 3.5F);
        float* yp_store[2] = {y_store.data(), y_store.data() + cols};
        float* yp_acc[2] = {y_acc.data(), y_acc.data() + cols};

        const QuantKernel& kern = QuantRegistry::instance().require(gguf::Type::MXFP4);
        kern.matmul_rows({w.data(), row_bytes, k, c0, c1, 2, xp, yp_store, false, nullptr});
        kern.matmul_rows({w.data(), row_bytes, k, c0, c1, 2, xp, yp_acc, true, nullptr});

        for (std::size_t i = 0; i < y_store.size(); ++i) {
            CHECK(y_acc[i] == doctest::Approx(y_store[i] + 3.5F).epsilon(1e-6));
        }
    }

    TEST_CASE("all nc tail widths 1..8 with accumulate false/true match FP32 reference") {
        constexpr int k = 128;
        constexpr int max_n = 24;
        constexpr int n_rows = 3;
        const std::size_t row_bytes = static_cast<std::size_t>(k / 32) * kBlockBytes;
        const auto w = make_random_mxfp4(max_n, k, 13);
        const auto x_f32 = make_random_x(n_rows, k, 0.1, 17);

        const std::size_t ab = act_bytes(ActFormat::bf16_act_quant, k);
        std::vector<std::byte> x_q(static_cast<std::size_t>(n_rows) * ab);
        std::vector<float> x_act(static_cast<std::size_t>(n_rows) * k);
        std::vector<const void*> xp(n_rows);
        for (int r = 0; r < n_rows; ++r) {
            quantize_act_row(
                ActFormat::bf16_act_quant,
                x_f32.data() + static_cast<std::size_t>(r) * k,
                k,
                x_q.data() + static_cast<std::size_t>(r) * ab);
            detail::mxfp4::act_values(
                x_q.data() + static_cast<std::size_t>(r) * ab, k, x_act.data() + static_cast<std::size_t>(r) * k);
            xp[static_cast<std::size_t>(r)] = x_q.data() + static_cast<std::size_t>(r) * ab;
        }

        const QuantKernel& kern = QuantRegistry::instance().require(gguf::Type::MXFP4);
        constexpr int c0 = 3;
        for (int tail = 1; tail <= 8; ++tail) {
            // Exercise both pure-tail (cols = tail) and multi-iteration + tail (cols = 8 + tail).
            for (int base_cols : {0, 8}) {
                const int cols = base_cols + tail;
                const int c1 = c0 + cols;
                // Sentinel padding around each row to catch out-of-bounds writes past nc.
                constexpr float sentinel = -1234.5F;
                const int stride = cols + 2;
                std::vector<float> y_store(static_cast<std::size_t>(n_rows) * stride, sentinel);
                std::vector<float> y_acc(static_cast<std::size_t>(n_rows) * stride, sentinel);
                std::vector<float*> yp_store(n_rows), yp_acc(n_rows);
                for (int r = 0; r < n_rows; ++r) {
                    yp_store[static_cast<std::size_t>(r)] = y_store.data() + static_cast<std::size_t>(r) * stride + 1;
                    yp_acc[static_cast<std::size_t>(r)] = y_acc.data() + static_cast<std::size_t>(r) * stride + 1;
                    for (int c = 0; c < cols; ++c) {
                        yp_acc[static_cast<std::size_t>(r)][c] = 2.25F;
                    }
                }

                kern.matmul_rows({w.data(), row_bytes, k, c0, c1, n_rows, xp.data(), yp_store.data(), false, nullptr});
                kern.matmul_rows({w.data(), row_bytes, k, c0, c1, n_rows, xp.data(), yp_acc.data(), true, nullptr});

                std::vector<float> got, ref;
                for (int r = 0; r < n_rows; ++r) {
                    CHECK(y_store[static_cast<std::size_t>(r) * stride] == sentinel);
                    CHECK(y_store[static_cast<std::size_t>(r) * stride + cols + 1] == sentinel);
                    CHECK(y_acc[static_cast<std::size_t>(r) * stride] == sentinel);
                    CHECK(y_acc[static_cast<std::size_t>(r) * stride + cols + 1] == sentinel);
                    for (int c = 0; c < cols; ++c) {
                        const float v = yp_store[static_cast<std::size_t>(r)][c];
                        CHECK(yp_acc[static_cast<std::size_t>(r)][c] == doctest::Approx(v + 2.25F).epsilon(1e-6));
                        got.push_back(v);
                        ref.push_back(ref_block_mxfp4_dot(
                            w.data() + static_cast<std::size_t>(c0 + c) * row_bytes,
                            k,
                            x_act.data() + static_cast<std::size_t>(r) * k));
                    }
                }
                CHECK(rel_l2(got, ref) <= 1e-3);
            }
        }
    }

    TEST_CASE("e=0 zero-scale mask works independently across all 8 lanes") {
        constexpr int n = 8;
        constexpr int k = 64;  // 2 blocks per row
        const std::size_t row_bytes = static_cast<std::size_t>(k / 32) * kBlockBytes;

        std::array<float, k> x_f32{};
        for (int j = 0; j < k; ++j) {
            x_f32[static_cast<std::size_t>(j)] = (j % 2 == 0) ? 1.0F : 0.5F;
        }
        std::vector<std::byte> x_q(act_bytes(ActFormat::bf16_act_quant, k));
        quantize_act_row(ActFormat::bf16_act_quant, x_f32.data(), k, x_q.data());
        std::array<float, k> x_act{};
        detail::mxfp4::act_values(x_q.data(), k, x_act.data());
        const void* xp[1] = {x_q.data()};

        const QuantKernel& kern = QuantRegistry::instance().require(gguf::Type::MXFP4);

        // Test single-lane zero, single-lane nonzero, alternating, low-4, high-4, and all-zero patterns.
        std::vector<std::uint8_t> masks = {0x00, 0xFF, 0x55, 0xAA, 0x0F, 0xF0};
        for (int lane = 0; lane < 8; ++lane) {
            masks.push_back(static_cast<std::uint8_t>(1U << lane));
            masks.push_back(static_cast<std::uint8_t>(~(1U << lane) & 0xFFU));
        }

        for (std::uint8_t mask : masks) {
            std::vector<std::byte> w(static_cast<std::size_t>(n) * row_bytes);
            for (int c = 0; c < n; ++c) {
                for (int b = 0; b < 2; ++b) {
                    auto* blk = reinterpret_cast<std::uint8_t*>(
                        w.data() + static_cast<std::size_t>(c) * row_bytes + static_cast<std::size_t>(b) * kBlockBytes);
                    // Block 0 uses mask; block 1 uses inverted mask so zero/non-zero mix across K too.
                    const bool active = ((b == 0 ? mask : static_cast<std::uint8_t>(~mask)) & (1U << c)) != 0;
                    blk[0] = active ? static_cast<std::uint8_t>(125 + ((c + b) % 5)) : 0;
                    for (int j = 0; j < 16; ++j) {
                        blk[1 + j] = static_cast<std::uint8_t>(((c + j + 1) & 0x0F) | (((7 - c + j) & 0x0F) << 4U));
                    }
                }
            }

            std::vector<float> y(n, -99.0F);
            float* yp[1] = {y.data()};
            kern.matmul_rows({w.data(), row_bytes, k, 0, n, 1, xp, yp, false, nullptr});
            for (int c = 0; c < n; ++c) {
                const float expected =
                    ref_block_mxfp4_dot(w.data() + static_cast<std::size_t>(c) * row_bytes, k, x_act.data());
                CHECK(y[static_cast<std::size_t>(c)] == doctest::Approx(expected).epsilon(1e-5));
            }
        }
    }

    TEST_CASE("bit-for-bit identical across batch sizes (1, 2, 7, 8, 9, 16) and thread counts (1, 8, 16)") {
        constexpr int n = 256;
        constexpr int k = 512;
        constexpr int n_rows = 16;
        const std::size_t row_bytes = static_cast<std::size_t>(k / 32) * kBlockBytes;
        const auto w = make_random_mxfp4(n, k, 99);
        const auto x_f32 = make_random_x(n_rows, k, 0.05, 101);
        const std::size_t ab = act_bytes(ActFormat::bf16_act_quant, k);
        std::vector<std::byte> x_q(static_cast<std::size_t>(n_rows) * ab);
        std::vector<const void*> xp(n_rows);
        for (int r = 0; r < n_rows; ++r) {
            quantize_act_row(
                ActFormat::bf16_act_quant,
                x_f32.data() + static_cast<std::size_t>(r) * k,
                k,
                x_q.data() + static_cast<std::size_t>(r) * ab);
            xp[static_cast<std::size_t>(r)] = x_q.data() + static_cast<std::size_t>(r) * ab;
        }

        const QuantKernel& kern = QuantRegistry::instance().require(gguf::Type::MXFP4);

        // 1 row at a time (reference bit pattern)
        std::vector<float> y_single(static_cast<std::size_t>(n_rows) * n, 0.0F);
        for (int r = 0; r < n_rows; ++r) {
            const void* x1[1] = {xp[static_cast<std::size_t>(r)]};
            float* y1[1] = {y_single.data() + static_cast<std::size_t>(r) * n};
            kern.matmul_rows({w.data(), row_bytes, k, 0, n, 1, x1, y1, false, nullptr});
        }

        // Batch sizes NR = 2, 7, 8, 9, 16 must match NR = 1 bit-for-bit
        for (int nr : {2, 7, 8, 9, 16}) {
            std::vector<float> y_nr(static_cast<std::size_t>(nr) * n, 0.0F);
            std::vector<float*> yp(static_cast<std::size_t>(nr));
            for (int r = 0; r < nr; ++r) {
                yp[static_cast<std::size_t>(r)] = y_nr.data() + static_cast<std::size_t>(r) * n;
            }
            kern.matmul_rows({w.data(), row_bytes, k, 0, n, nr, xp.data(), yp.data(), false, nullptr});
            CHECK(std::memcmp(y_nr.data(), y_single.data(), y_nr.size() * sizeof(float)) == 0);
        }

        // 1 thread vs 8 threads vs 16 threads splitting output columns into 32-col blocks
        auto run_threaded = [&](std::size_t threads) {
            ThreadPool pool(th::pool_options(threads));
            std::vector<float> out(static_cast<std::size_t>(n_rows) * n, 0.0F);
            pool.run(static_cast<std::size_t>(n / 32), [&](std::size_t task, int /*worker*/) {
                const int c0 = static_cast<int>(task) * 32;
                float* y_blk[n_rows];
                for (int r = 0; r < n_rows; ++r) {
                    y_blk[r] = out.data() + static_cast<std::size_t>(r) * n + c0;
                }
                kern.matmul_rows({w.data(), row_bytes, k, c0, c0 + 32, n_rows, xp.data(), y_blk, false, nullptr});
            });
            return out;
        };
        const auto y_1t = run_threaded(1);
        const auto y_8t = run_threaded(8);
        const auto y_16t = run_threaded(16);
        CHECK(std::memcmp(y_1t.data(), y_8t.data(), y_1t.size() * sizeof(float)) == 0);
        CHECK(std::memcmp(y_1t.data(), y_16t.data(), y_1t.size() * sizeof(float)) == 0);
        CHECK(std::memcmp(y_1t.data(), y_single.data(), y_1t.size() * sizeof(float)) == 0);
    }

    TEST_CASE("odd nb (K = 96, nb = 3) matches FP32 reference, handles e=0 tail, and is NR-invariant") {
        constexpr int n = 13;  // non-multiple of 4
        constexpr int k = 96;  // nb = 3 (1 unrolled pair + 1 odd trailing block)
        constexpr int n_rows = 9;
        const std::size_t row_bytes = static_cast<std::size_t>(k / 32) * kBlockBytes;
        auto w = make_random_mxfp4(n, k, 2026);
        // Zero out e=0 in the odd trailing block for selected rows to exercise the tail mask path.
        for (int c : {0, 3, 5, 12}) {
            auto* tail_blk =
                reinterpret_cast<std::uint8_t*>(w.data() + static_cast<std::size_t>(c) * row_bytes + 2 * kBlockBytes);
            tail_blk[0] = 0;
        }

        const auto x_f32 = make_random_x(n_rows, k, 0.08, 2027);
        const std::size_t ab = act_bytes(ActFormat::bf16_act_quant, k);
        std::vector<std::byte> x_q(static_cast<std::size_t>(n_rows) * ab);
        std::vector<float> x_act(static_cast<std::size_t>(n_rows) * k);
        std::vector<const void*> xp(n_rows);
        for (int r = 0; r < n_rows; ++r) {
            quantize_act_row(
                ActFormat::bf16_act_quant,
                x_f32.data() + static_cast<std::size_t>(r) * k,
                k,
                x_q.data() + static_cast<std::size_t>(r) * ab);
            detail::mxfp4::act_values(
                x_q.data() + static_cast<std::size_t>(r) * ab, k, x_act.data() + static_cast<std::size_t>(r) * k);
            xp[static_cast<std::size_t>(r)] = x_q.data() + static_cast<std::size_t>(r) * ab;
        }

        const QuantKernel& kern = QuantRegistry::instance().require(gguf::Type::MXFP4);
        std::vector<float> y_single(static_cast<std::size_t>(n_rows) * n, 0.0F);
        for (int r = 0; r < n_rows; ++r) {
            const void* x1[1] = {xp[static_cast<std::size_t>(r)]};
            float* y1[1] = {y_single.data() + static_cast<std::size_t>(r) * n};
            kern.matmul_rows({w.data(), row_bytes, k, 0, n, 1, x1, y1, false, nullptr});
        }

        std::vector<float> ref_fp32(static_cast<std::size_t>(n_rows) * n);
        for (int r = 0; r < n_rows; ++r) {
            for (int c = 0; c < n; ++c) {
                ref_fp32[static_cast<std::size_t>(r) * n + static_cast<std::size_t>(c)] = ref_block_mxfp4_dot(
                    w.data() + static_cast<std::size_t>(c) * row_bytes,
                    k,
                    x_act.data() + static_cast<std::size_t>(r) * k);
            }
        }
        CHECK(rel_l2(y_single, ref_fp32) <= 1e-3);

        for (int nr : {2, 4, 8, 9}) {
            std::vector<float> y_nr(static_cast<std::size_t>(nr) * n, 0.0F);
            std::vector<float*> yp(static_cast<std::size_t>(nr));
            for (int r = 0; r < nr; ++r) {
                yp[static_cast<std::size_t>(r)] = y_nr.data() + static_cast<std::size_t>(r) * n;
            }
            kern.matmul_rows({w.data(), row_bytes, k, 0, n, nr, xp.data(), yp.data(), false, nullptr});
            CHECK(std::memcmp(y_nr.data(), y_single.data(), y_nr.size() * sizeof(float)) == 0);
        }
    }
}

}  // namespace
