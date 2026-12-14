// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "ggml/ref_dequant_legacy.h"
#include "gguf_writer.hpp"
#include "host/cpu_features.hpp"
#include "host_test.hpp"
#include "oracle.hpp"
#include "synthetic.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/host/quant_registry.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/moe/moe_shape.hpp"

namespace {

namespace fs = std::filesystem;
using namespace ttiom;
using namespace ttiom::host;
namespace th = ttiom::test::host;
using ttiom::test::GgufWriter;

struct TempDir {
    fs::path path;
    explicit TempDir(const char* name) {
        static std::atomic<int> seq{0};
        path = fs::temp_directory_path() /
               ("ttiom-quant-legacy-" + std::string(name) + "-" + std::to_string(seq.fetch_add(1)));
        fs::remove_all(path);
        fs::create_directories(path);
    }
    ~TempDir() { fs::remove_all(path); }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

constexpr std::array<gguf::Type, 5> kLegacyQuantTypes = {
    gguf::Type::Q4_0,
    gguf::Type::Q4_1,
    gguf::Type::Q5_0,
    gguf::Type::Q5_1,
    gguf::Type::Q8_0,
};

bool has_min_field(gguf::Type type) { return type == gguf::Type::Q4_1 || type == gguf::Type::Q5_1; }

float fp16_to_fp32(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h >> 15U) << 31U;
    const std::uint32_t exp = (h >> 10U) & 0x1FU;
    const std::uint32_t mant = h & 0x3FFU;
    if (exp == 0) {
        if (mant == 0) {
            return sign != 0 ? -0.0F : 0.0F;
        }
        const float v = std::ldexp(static_cast<float>(mant), -24);
        return sign != 0 ? -v : v;
    }
    const std::uint32_t bits = sign | ((exp + 112U) << 23U) | (mant << 13U);
    float out = 0.0F;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

std::uint16_t fp32_to_fp16(float f) {
    std::uint32_t w = 0;
    std::memcpy(&w, &f, sizeof(w));
    const std::uint32_t sign = (w >> 16U) & 0x8000U;
    const std::uint32_t exp = (w >> 23U) & 0xFFU;
    const std::uint32_t mant = w & 0x7FFFFFU;
    if (exp == 0) {
        return static_cast<std::uint16_t>(sign);
    }
    if (exp == 0xFFU) {
        return static_cast<std::uint16_t>(sign | 0x7C00U | (mant != 0 ? 0x0200U : 0U));
    }
    const int new_exp = static_cast<int>(exp) - 127 + 15;
    if (new_exp >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7BFFU);
    }
    if (new_exp <= 0) {
        return static_cast<std::uint16_t>(sign);
    }
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(new_exp) << 10U) | (mant >> 13U));
}

std::vector<std::byte> make_weights(gguf::Type type, int n_cols, int n_k, std::uint64_t seed) {
    th::Rng rng(seed);
    const auto tr = gguf::traits(type);
    const int nb = n_k / static_cast<int>(tr.block_elems);
    const std::size_t row_bytes = static_cast<std::size_t>(nb) * tr.block_bytes;
    std::vector<std::byte> buf(static_cast<std::size_t>(n_cols) * row_bytes);

    for (int c = 0; c < n_cols; ++c) {
        for (int b = 0; b < nb; ++b) {
            std::byte* blk =
                buf.data() + static_cast<std::size_t>(c) * row_bytes + static_cast<std::size_t>(b) * tr.block_bytes;
            for (std::size_t j = 0; j < tr.block_bytes; ++j) {
                blk[j] = static_cast<std::byte>(rng.below(256));
            }
            const float scale_f = static_cast<float>(rng.uniform(0.01, 0.25)) * (rng.below(2) == 0 ? 1.0F : -1.0F);
            const std::uint16_t d16 = fp32_to_fp16(scale_f);
            std::memcpy(blk, &d16, sizeof(d16));
            if (has_min_field(type)) {
                const float min_f = static_cast<float>(rng.uniform(0.01, 0.25)) * (rng.below(2) == 0 ? 1.0F : -1.0F);
                const std::uint16_t m16 = fp32_to_fp16(min_f);
                std::memcpy(blk + 2, &m16, sizeof(m16));
            }
        }
    }
    return buf;
}

void dequantize_legacy_row(gguf::Type type, const void* row, float* out, int k) {
    switch (type) {
        case gguf::Type::Q4_0: dequantize_row_q4_0(row, out, k); return;
        case gguf::Type::Q4_1: dequantize_row_q4_1(row, out, k); return;
        case gguf::Type::Q5_0: dequantize_row_q5_0(row, out, k); return;
        case gguf::Type::Q5_1: dequantize_row_q5_1(row, out, k); return;
        case gguf::Type::Q8_0: dequantize_row_q8_0(row, out, k); return;
        default: throw std::invalid_argument("dequantize_legacy_row: unexpected type");
    }
}

void dequantize_act_f64(ActFormat fmt, const void* blocks, int k, double* out) {
    if (fmt == ActFormat::q8_0) {
        const auto* p = static_cast<const std::byte*>(blocks);
        const int nb = k / 32;
        for (int b = 0; b < nb; ++b, p += 34) {
            std::uint16_t d16 = 0;
            std::memcpy(&d16, p, sizeof(d16));
            const double d = static_cast<double>(fp16_to_fp32(d16));
            const auto* qs = reinterpret_cast<const std::int8_t*>(p + 2);
            for (int j = 0; j < 32; ++j) {
                out[b * 32 + j] = d * static_cast<double>(qs[j]);
            }
        }
        return;
    }
    if (fmt == ActFormat::q8_1) {
        const auto* p = static_cast<const std::byte*>(blocks);
        const int nb = k / 32;
        for (int b = 0; b < nb; ++b, p += 36) {
            std::uint16_t d16 = 0;
            std::memcpy(&d16, p, sizeof(d16));
            const double d = static_cast<double>(fp16_to_fp32(d16));
            const auto* qs = reinterpret_cast<const std::int8_t*>(p + 4);
            for (int j = 0; j < 32; ++j) {
                out[b * 32 + j] = d * static_cast<double>(qs[j]);
            }
        }
        return;
    }
    throw std::invalid_argument("dequantize_act_f64: unexpected ActFormat");
}

std::vector<double> oracle_matmul_legacy(
    gguf::Type type,
    ActFormat act_fmt,
    const std::byte* weights,
    std::size_t row_bytes,
    int n_k,
    int c0,
    int c1,
    int n_rows,
    const void* const* x_rows) {
    const int cols = c1 - c0;
    std::vector<double> out(static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(cols), 0.0);
    std::vector<double> xd(static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(n_k));
    for (int r = 0; r < n_rows; ++r) {
        dequantize_act_f64(act_fmt, x_rows[r], n_k, xd.data() + static_cast<std::size_t>(r) * n_k);
    }
    const auto tr = gguf::traits(type);
    std::vector<float> wf(static_cast<std::size_t>(n_k));
    for (int c = c0; c < c1; ++c) {
        const std::byte* wrow = weights + static_cast<std::size_t>(c) * row_bytes;
        dequantize_legacy_row(type, wrow, wf.data(), n_k);
        for (int r = 0; r < n_rows; ++r) {
            const double* xr = xd.data() + static_cast<std::size_t>(r) * n_k;
            double acc = 0.0;
            for (int k = 0; k < n_k; ++k) {
                acc += static_cast<double>(wf[static_cast<std::size_t>(k)]) * xr[k];
            }
            if (act_fmt == ActFormat::q8_1) {
                // block_q8_1 stores s = fp16(d * sum(qs)); vec_dot uses m * s instead of m * d * sum(qs).
                const int nb = n_k / 32;
                const auto* xblk = static_cast<const std::byte*>(x_rows[r]);
                for (int b = 0; b < nb; ++b) {
                    std::uint16_t m16 = 0;
                    std::memcpy(&m16, wrow + static_cast<std::size_t>(b) * tr.block_bytes + 2, sizeof(m16));
                    std::uint16_t d16 = 0;
                    std::uint16_t s16 = 0;
                    std::memcpy(&d16, xblk + static_cast<std::size_t>(b) * 36, sizeof(d16));
                    std::memcpy(&s16, xblk + static_cast<std::size_t>(b) * 36 + 2, sizeof(s16));
                    const auto* qs = reinterpret_cast<const std::int8_t*>(xblk + static_cast<std::size_t>(b) * 36 + 4);
                    int qsum = 0;
                    for (int j = 0; j < 32; ++j) {
                        qsum += qs[j];
                    }
                    const double m = static_cast<double>(fp16_to_fp32(m16));
                    const double d = static_cast<double>(fp16_to_fp32(d16));
                    const double s = static_cast<double>(fp16_to_fp32(s16));
                    acc += m * (s - d * static_cast<double>(qsum));
                }
            }
            out[static_cast<std::size_t>(r) * cols + static_cast<std::size_t>(c - c0)] = acc;
        }
    }
    return out;
}

std::vector<std::byte> make_stacked_weights(gguf::Type type, int experts, int n_cols, int n_k, std::uint64_t seed) {
    return make_weights(type, experts * n_cols, n_k, seed);
}

std::vector<std::byte> load_record(const GgufSet& gs, int layer, int expert) {
    std::vector<std::byte> rec;
    io::AlignedBuffer tmp(4096);
    for (Matrix m : {Matrix::gate, Matrix::up, Matrix::down}) {
        const FileRange r = gs.expert_slice(layer, m, expert);
        const auto bytes = gs.read(r, tmp);
        rec.insert(rec.end(), bytes.begin(), bytes.end());
    }
    return rec;
}

std::vector<double> oracle_ffn(
    const std::array<gguf::Type, 3>& types,
    const moe::MoeShape& shape,
    const std::vector<float>& x,
    int n_rows,
    const std::vector<ColdPick>& picks) {
    const auto& reg = QuantRegistry::instance();
    const QuantKernel& kg = reg.require(types[0]);
    const QuantKernel& ku = reg.require(types[1]);
    const QuantKernel& kd = reg.require(types[2]);

    const auto trg = gguf::traits(types[0]);
    const auto tru = gguf::traits(types[1]);
    const auto trd = gguf::traits(types[2]);
    const std::size_t g_row_b =
        static_cast<std::size_t>(shape.dim / static_cast<int>(trg.block_elems)) * trg.block_bytes;
    const std::size_t u_row_b =
        static_cast<std::size_t>(shape.dim / static_cast<int>(tru.block_elems)) * tru.block_bytes;
    const std::size_t d_row_b =
        static_cast<std::size_t>(shape.inter / static_cast<int>(trd.block_elems)) * trd.block_bytes;
    const std::size_t up_off = static_cast<std::size_t>(shape.inter) * g_row_b;
    const std::size_t down_off = up_off + static_cast<std::size_t>(shape.inter) * u_row_b;

    std::vector<double> y_ref(static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(shape.dim), 0.0);
    std::vector<std::byte> xg_q(act_bytes(kg.act_format, shape.dim));
    std::vector<std::byte> xu_q(act_bytes(ku.act_format, shape.dim));
    std::vector<std::byte> h_q(act_bytes(kd.act_format, shape.inter));
    std::vector<float> h_f(static_cast<std::size_t>(shape.inter));

    for (const ColdPick& p : picks) {
        const float* xr = x.data() + static_cast<std::size_t>(p.row) * static_cast<std::size_t>(shape.dim);
        quantize_act_row(kg.act_format, xr, shape.dim, xg_q.data());
        quantize_act_row(ku.act_format, xr, shape.dim, xu_q.data());
        const void* xg_ptr = xg_q.data();
        const void* xu_ptr = xu_q.data();

        const auto g =
            oracle_matmul_legacy(types[0], kg.act_format, p.record, g_row_b, shape.dim, 0, shape.inter, 1, &xg_ptr);
        const auto u = oracle_matmul_legacy(
            types[1], ku.act_format, p.record + up_off, u_row_b, shape.dim, 0, shape.inter, 1, &xu_ptr);
        for (int j = 0; j < shape.inter; ++j) {
            const float gv = std::min(static_cast<float>(g[static_cast<std::size_t>(j)]), shape.swiglu_limit);
            const float uv =
                std::clamp(static_cast<float>(u[static_cast<std::size_t>(j)]), -shape.swiglu_limit, shape.swiglu_limit);
            const float silu = gv / (1.0F + std::exp(-gv));
            h_f[static_cast<std::size_t>(j)] = p.weight * silu * uv;
        }
        quantize_act_row(kd.act_format, h_f.data(), shape.inter, h_q.data());
        const void* h_ptr = h_q.data();
        const auto d = oracle_matmul_legacy(
            types[2], kd.act_format, p.record + down_off, d_row_b, shape.inter, 0, shape.dim, 1, &h_ptr);
        for (int j = 0; j < shape.dim; ++j) {
            y_ref
                [static_cast<std::size_t>(p.row) * static_cast<std::size_t>(shape.dim) + static_cast<std::size_t>(j)] +=
                d[static_cast<std::size_t>(j)];
        }
    }
    return y_ref;
}

TEST_SUITE("quant_legacy") {
    TEST_CASE("QuantRegistry resolves all 5 legacy quants and rejects missing CPU features") {
        const auto& reg = QuantRegistry::instance();
        for (const gguf::Type type : kLegacyQuantTypes) {
            CAPTURE(gguf::type_name(type));
            const QuantKernel& k = reg.require(type);
            CHECK(k.type == type);
            CHECK(k.col_block == 32);
            CHECK(k.min_k_multiple == 32);
            CHECK(k.workspace_bytes == 0);
            CHECK(k.matmul_rows != nullptr);
            CHECK(k.missing_cpu_feature != nullptr);
            if (has_min_field(type)) {
                CHECK(k.act_format == ActFormat::q8_1);
            } else {
                CHECK(k.act_format == ActFormat::q8_0);
            }
        }

        // Reject when CPU features are missing
        detail::CpuFeatures no_avx2{};
        detail::ScopedCpuFeatures fake(no_avx2);
        for (const gguf::Type type : kLegacyQuantTypes) {
            CAPTURE(gguf::type_name(type));
            try {
                (void)reg.require(type);
                FAIL("expected std::runtime_error");
            } catch (const std::runtime_error& e) {
                const std::string msg = e.what();
                CHECK(msg.find(gguf::type_name(type)) != std::string::npos);
            }
        }
    }

    TEST_CASE("single-row decode and multi-row batch match FP64 oracle") {
        const auto& reg = QuantRegistry::instance();
        constexpr int n_cols = 64;
        constexpr int n_k = 512;

        for (const gguf::Type type : kLegacyQuantTypes) {
            CAPTURE(gguf::type_name(type));
            const QuantKernel& kern = reg.require(type);
            const auto tr = gguf::traits(type);
            const std::size_t row_bytes =
                static_cast<std::size_t>(n_k / static_cast<int>(tr.block_elems)) * tr.block_bytes;
            const auto weights = make_weights(type, n_cols, n_k, 0x1100ULL + static_cast<std::uint64_t>(type));

            for (const int n_rows : {1, 32}) {
                CAPTURE(n_rows);
                th::Rng rng(0x2100ULL + static_cast<std::uint64_t>(type) * 100 + static_cast<std::uint64_t>(n_rows));
                const std::size_t x_row_b = act_bytes(kern.act_format, n_k);
                std::vector<std::byte> x_buf(static_cast<std::size_t>(n_rows) * x_row_b);
                std::vector<const void*> x_ptrs(static_cast<std::size_t>(n_rows));
                std::vector<float> xf(n_k);
                for (int r = 0; r < n_rows; ++r) {
                    for (float& v : xf) {
                        v = static_cast<float>(rng.normal() * 0.5);
                    }
                    std::byte* dst = x_buf.data() + static_cast<std::size_t>(r) * x_row_b;
                    quantize_act_row(kern.act_format, xf.data(), n_k, dst);
                    x_ptrs[static_cast<std::size_t>(r)] = dst;
                }

                std::vector<float> y(static_cast<std::size_t>(n_rows) * n_cols, 0.0F);
                std::vector<float*> y_ptrs(static_cast<std::size_t>(n_rows));
                for (int r = 0; r < n_rows; ++r) {
                    y_ptrs[static_cast<std::size_t>(r)] = y.data() + static_cast<std::size_t>(r) * n_cols;
                }

                kern.matmul_rows({
                    .weights = weights.data(),
                    .row_bytes = row_bytes,
                    .n_k = n_k,
                    .c0 = 0,
                    .c1 = n_cols,
                    .n_rows = n_rows,
                    .x = x_ptrs.data(),
                    .y = y_ptrs.data(),
                    .accumulate = false,
                    .workspace = nullptr,
                });

                const auto want = oracle_matmul_legacy(
                    type, kern.act_format, weights.data(), row_bytes, n_k, 0, n_cols, n_rows, x_ptrs.data());
                const double err = th::rel_l2(y.data(), want.data(), y.size());
                CHECK(err <= 1e-5);
            }
        }
    }

    TEST_CASE("non-zero column slice with sentinels and accumulate false/true") {
        const auto& reg = QuantRegistry::instance();
        constexpr int n_cols = 96;
        constexpr int c0 = 32;
        constexpr int c1 = 80;
        constexpr int slice = c1 - c0;
        constexpr int n_k = 512;
        constexpr int n_rows = 4;
        constexpr int guard = 8;
        constexpr float kSentinel = -12345.5F;
        constexpr float kInit = 3.25F;

        for (const gguf::Type type : kLegacyQuantTypes) {
            CAPTURE(gguf::type_name(type));
            const QuantKernel& kern = reg.require(type);
            const auto tr = gguf::traits(type);
            const std::size_t row_bytes =
                static_cast<std::size_t>(n_k / static_cast<int>(tr.block_elems)) * tr.block_bytes;
            const auto weights = make_weights(type, n_cols, n_k, 0x3100ULL + static_cast<std::uint64_t>(type));

            th::Rng rng(0x4100ULL + static_cast<std::uint64_t>(type));
            const std::size_t x_row_b = act_bytes(kern.act_format, n_k);
            std::vector<std::byte> x_buf(static_cast<std::size_t>(n_rows) * x_row_b);
            std::vector<const void*> x_ptrs(static_cast<std::size_t>(n_rows));
            std::vector<float> xf(n_k);
            for (int r = 0; r < n_rows; ++r) {
                for (float& v : xf) {
                    v = static_cast<float>(rng.normal() * 0.5);
                }
                std::byte* dst = x_buf.data() + static_cast<std::size_t>(r) * x_row_b;
                quantize_act_row(kern.act_format, xf.data(), n_k, dst);
                x_ptrs[static_cast<std::size_t>(r)] = dst;
            }

            const auto want = oracle_matmul_legacy(
                type, kern.act_format, weights.data(), row_bytes, n_k, c0, c1, n_rows, x_ptrs.data());

            for (const bool accumulate : {false, true}) {
                CAPTURE(accumulate);
                const std::size_t row_stride = static_cast<std::size_t>(slice + 2 * guard);
                std::vector<float> y_buf(static_cast<std::size_t>(n_rows) * row_stride, kSentinel);
                std::vector<float*> y_ptrs(static_cast<std::size_t>(n_rows));
                for (int r = 0; r < n_rows; ++r) {
                    float* row = y_buf.data() + static_cast<std::size_t>(r) * row_stride + guard;
                    std::fill_n(row, slice, kInit);
                    y_ptrs[static_cast<std::size_t>(r)] = row;
                }

                kern.matmul_rows({
                    .weights = weights.data(),
                    .row_bytes = row_bytes,
                    .n_k = n_k,
                    .c0 = c0,
                    .c1 = c1,
                    .n_rows = n_rows,
                    .x = x_ptrs.data(),
                    .y = y_ptrs.data(),
                    .accumulate = accumulate,
                    .workspace = nullptr,
                });

                std::vector<float> got(static_cast<std::size_t>(n_rows) * slice);
                std::vector<double> expected = want;
                for (int r = 0; r < n_rows; ++r) {
                    const float* base = y_buf.data() + static_cast<std::size_t>(r) * row_stride;
                    for (int g = 0; g < guard; ++g) {
                        CHECK(base[g] == kSentinel);
                        CHECK(base[guard + slice + g] == kSentinel);
                    }
                    for (int j = 0; j < slice; ++j) {
                        got[static_cast<std::size_t>(r) * slice + static_cast<std::size_t>(j)] = base[guard + j];
                        if (accumulate) {
                            expected[static_cast<std::size_t>(r) * slice + static_cast<std::size_t>(j)] += kInit;
                        }
                    }
                }
                CHECK(th::rel_l2(got.data(), expected.data(), got.size()) <= 1e-5);
            }
        }
    }

    TEST_CASE("extreme block values: large finite FP16 scales/mins, +-127 activations, and nibble/5-bit patterns") {
        const auto& reg = QuantRegistry::instance();
        constexpr int n_k = 256;
        // row 0: all-zero payload, row 1: all-0xFF payload, row 2: alternating 0xAA, row 3: alternating 0x55
        constexpr int n_cols = 4;
        constexpr std::uint16_t kMaxFp16 = 0x7BFFU;     // +65504.0
        constexpr std::uint16_t kNegMaxFp16 = 0xFBFFU;  // -65504.0

        for (const gguf::Type type : kLegacyQuantTypes) {
            CAPTURE(gguf::type_name(type));
            const QuantKernel& kern = reg.require(type);
            const auto tr = gguf::traits(type);
            const int nb = n_k / static_cast<int>(tr.block_elems);
            const std::size_t row_bytes = static_cast<std::size_t>(nb) * tr.block_bytes;
            std::vector<std::byte> weights(static_cast<std::size_t>(n_cols) * row_bytes);

            for (int c = 0; c < n_cols; ++c) {
                for (int b = 0; b < nb; ++b) {
                    std::byte* blk = weights.data() + static_cast<std::size_t>(c) * row_bytes +
                                     static_cast<std::size_t>(b) * tr.block_bytes;
                    const std::uint8_t fill = (c == 0) ? 0x00U : (c == 1 ? 0xFFU : (c == 2 ? 0xAAU : 0x55U));
                    std::memset(blk, fill, tr.block_bytes);
                    const std::uint16_t d16 = (c % 2 == 0) ? kMaxFp16 : kNegMaxFp16;
                    std::memcpy(blk, &d16, sizeof(d16));
                    if (has_min_field(type)) {
                        const std::uint16_t m16 = (c < 2) ? kMaxFp16 : kNegMaxFp16;
                        std::memcpy(blk + 2, &m16, sizeof(m16));
                    }
                }
            }

            // Build activations that quantize to exact +-127
            std::vector<float> xf_pos(n_k, 127.0F);
            std::vector<float> xf_alt(n_k);
            for (int i = 0; i < n_k; ++i) {
                xf_alt[static_cast<std::size_t>(i)] = (i % 2 == 0) ? 127.0F : -127.0F;
            }
            const std::size_t x_row_b = act_bytes(kern.act_format, n_k);
            std::vector<std::byte> x_buf(2 * x_row_b);
            quantize_act_row(kern.act_format, xf_pos.data(), n_k, x_buf.data());
            quantize_act_row(kern.act_format, xf_alt.data(), n_k, x_buf.data() + x_row_b);
            const void* x_ptrs[2] = {x_buf.data(), x_buf.data() + x_row_b};

            std::vector<float> y(2 * n_cols, 0.0F);
            float* y_ptrs[2] = {y.data(), y.data() + n_cols};
            kern.matmul_rows({
                .weights = weights.data(),
                .row_bytes = row_bytes,
                .n_k = n_k,
                .c0 = 0,
                .c1 = n_cols,
                .n_rows = 2,
                .x = x_ptrs,
                .y = y_ptrs,
                .accumulate = false,
                .workspace = nullptr,
            });

            for (const float v : y) {
                CHECK(std::isfinite(v));
            }
            const auto want =
                oracle_matmul_legacy(type, kern.act_format, weights.data(), row_bytes, n_k, 0, n_cols, 2, x_ptrs);
            CHECK(th::rel_l2(y.data(), want.data(), y.size()) <= 1e-5);
        }
    }

    TEST_CASE("mixed-type layer combining q8_0 and q8_1 matches FP64 FFN oracle") {
        TempDir dir("mixed-layer");
        constexpr int layers = 2;
        constexpr int experts = 4;
        constexpr int dim = 256;
        constexpr int inter = 128;
        const moe::MoeShape shape{
            .layers = layers, .experts = experts, .k = 2, .dim = dim, .inter = inter, .swiglu_limit = 10.0F};

        // Layer 0: gate=Q4_0 (q8_0), up=Q4_1 (q8_1), down=Q5_1 (q8_1)
        // Layer 1: gate=Q5_1 (q8_1), up=Q8_0 (q8_0), down=Q4_0 (q8_0)
        const std::array<std::array<gguf::Type, 3>, 2> layer_types = {{
            {gguf::Type::Q4_0, gguf::Type::Q4_1, gguf::Type::Q5_1},
            {gguf::Type::Q5_1, gguf::Type::Q8_0, gguf::Type::Q4_0},
        }};

        const fs::path gguf_path = dir.path / "mixed.gguf";
        GgufWriter w;
        w.set_alignment(32);
        w.add_string("general.architecture", "deepseek41");
        w.add_u32("deepseek41.block_count", layers);
        w.add_u32("deepseek41.expert_count", experts);
        w.add_u32("deepseek41.embedding_length", dim);
        w.add_u32("deepseek41.expert_feed_forward_length", inter);
        for (int l = 0; l < layers; ++l) {
            const std::string pfx = "blk." + std::to_string(l) + ".";
            const auto& t = layer_types[static_cast<std::size_t>(l)];
            w.add_tensor(
                pfx + "ffn_gate_exps.weight",
                t[0],
                {dim, inter, experts},
                make_stacked_weights(t[0], experts, inter, dim, 510 + 10 * l));
            w.add_tensor(
                pfx + "ffn_up_exps.weight",
                t[1],
                {dim, inter, experts},
                make_stacked_weights(t[1], experts, inter, dim, 511 + 10 * l));
            w.add_tensor(
                pfx + "ffn_down_exps.weight",
                t[2],
                {inter, dim, experts},
                make_stacked_weights(t[2], experts, dim, inter, 512 + 10 * l));
        }
        w.write(gguf_path);

        GgufSet gs(gguf_path);
        auto form = make_host_form(gs, shape, /*is_lossless_main=*/false);
        CHECK(form->copies_feed_promotions() == false);

        constexpr int n_rows = 6;
        th::Rng rng(711);
        std::vector<float> x(static_cast<std::size_t>(n_rows) * dim);
        for (float& v : x) {
            v = static_cast<float>(rng.normal() * 0.25);
        }

        ThreadPool pool(th::pool_options(4));
        auto kern = form->make_kernel(pool, n_rows);

        for (int l = 0; l < layers; ++l) {
            CAPTURE(l);
            std::vector<std::vector<std::byte>> recs;
            for (int e = 0; e < experts; ++e) {
                recs.push_back(load_record(gs, l, e));
            }
            std::vector<ColdPick> picks;
            for (int r = 0; r < n_rows; ++r) {
                picks.push_back(
                    {r, r % experts, 0.45F, 0, recs[static_cast<std::size_t>(r % experts)].data(), nullptr});
                picks.push_back(
                    {r,
                     (r + 1) % experts,
                     0.55F,
                     0,
                     recs[static_cast<std::size_t>((r + 1) % experts)].data(),
                     nullptr});
            }
            std::vector<float> y(static_cast<std::size_t>(n_rows) * dim, 0.0F);
            kern->start(l, x, n_rows, picks, y, -1, {});
            kern->wait();

            const auto y_ref = oracle_ffn(layer_types[static_cast<std::size_t>(l)], shape, x, n_rows, picks);
            CHECK(th::rel_l2(y.data(), y_ref.data(), y.size()) <= 1e-5);
        }
    }

    TEST_CASE("determinism and synthetic GGUF overlay round-trip for all 5 legacy quants") {
        TempDir dir("overlay-roundtrip");
        constexpr int layers = static_cast<int>(kLegacyQuantTypes.size());
        constexpr int experts = 4;
        constexpr int dim = 256;
        constexpr int inter = 128;
        const moe::MoeShape shape{
            .layers = layers, .experts = experts, .k = 2, .dim = dim, .inter = inter, .swiglu_limit = 10.0F};

        const fs::path gguf_path = dir.path / "overlay_all_legacy.gguf";
        GgufWriter w;
        w.set_alignment(32);  // unaligned 32-byte GGUF alignment for O_DIRECT widening check
        w.add_string("general.architecture", "deepseek41");
        w.add_u32("deepseek41.block_count", layers);
        w.add_u32("deepseek41.expert_count", experts);
        w.add_u32("deepseek41.embedding_length", dim);
        w.add_u32("deepseek41.expert_feed_forward_length", inter);
        for (int l = 0; l < layers; ++l) {
            const gguf::Type t = kLegacyQuantTypes[static_cast<std::size_t>(l)];
            const std::string pfx = "blk." + std::to_string(l) + ".";
            w.add_tensor(
                pfx + "ffn_gate_exps.weight",
                t,
                {dim, inter, experts},
                make_stacked_weights(t, experts, inter, dim, 910 + 10 * l));
            w.add_tensor(
                pfx + "ffn_up_exps.weight",
                t,
                {dim, inter, experts},
                make_stacked_weights(t, experts, inter, dim, 911 + 10 * l));
            w.add_tensor(
                pfx + "ffn_down_exps.weight",
                t,
                {inter, dim, experts},
                make_stacked_weights(t, experts, dim, inter, 912 + 10 * l));
        }
        w.write(gguf_path);

        GgufSet gs(gguf_path);
        auto form = make_host_form(gs, shape, /*is_lossless_main=*/false);
        CHECK(form->copies_feed_promotions() == false);

        constexpr int n_rows = 32;
        th::Rng rng(1244);
        std::vector<float> x(static_cast<std::size_t>(n_rows) * dim);
        for (float& v : x) {
            v = static_cast<float>(rng.normal() * 0.25);
        }

        ThreadPool pool1(th::pool_options(1));
        ThreadPool pool4(th::pool_options(4));
        auto k1 = form->make_kernel(pool1, n_rows);
        auto k4 = form->make_kernel(pool4, n_rows);

        for (int l = 0; l < layers; ++l) {
            const gguf::Type t = kLegacyQuantTypes[static_cast<std::size_t>(l)];
            CAPTURE(gguf::type_name(t));

            std::vector<std::vector<std::byte>> recs;
            for (int e = 0; e < experts; ++e) {
                recs.push_back(load_record(gs, l, e));
            }
            std::vector<ColdPick> picks;
            for (int r = 0; r < n_rows; ++r) {
                const int e0 = r % experts;
                const int e1 = (r + 1) % experts;
                picks.push_back({r, e0, 0.4F, 0, recs[static_cast<std::size_t>(e0)].data(), nullptr});
                picks.push_back({r, e1, 0.6F, 0, recs[static_cast<std::size_t>(e1)].data(), nullptr});
            }

            std::vector<float> y1(static_cast<std::size_t>(n_rows) * dim, 0.0F);
            std::vector<float> y4(static_cast<std::size_t>(n_rows) * dim, 0.0F);
            k1->start(l, x, n_rows, picks, y1, -1, {});
            k1->wait();
            k4->start(l, x, n_rows, picks, y4, -1, {});
            k4->wait();

            // 1-thread vs multi-thread bit-identical determinism
            CHECK(std::memcmp(y1.data(), y4.data(), y1.size() * sizeof(float)) == 0);

            // Single-row decode vs multi-row batch bit-identical determinism (check first 4 rows)
            for (int r = 0; r < 4; ++r) {
                const std::span<const float> xr(x.data() + static_cast<std::size_t>(r) * dim, dim);
                const int e0 = r % experts;
                const int e1 = (r + 1) % experts;
                const std::array<ColdPick, 2> row_picks = {{
                    {0, e0, 0.4F, 0, recs[static_cast<std::size_t>(e0)].data(), nullptr},
                    {0, e1, 0.6F, 0, recs[static_cast<std::size_t>(e1)].data(), nullptr},
                }};
                std::vector<float> y_single(dim, 0.0F);
                k4->start(l, xr, 1, row_picks, y_single, -1, {});
                k4->wait();
                CHECK(
                    std::memcmp(y_single.data(), y4.data() + static_cast<std::size_t>(r) * dim, dim * sizeof(float)) ==
                    0);
            }

            // Verify overlay round-trip against independent FP64 FFN oracle (check first 4 rows for speed)
            std::vector<ColdPick> oracle_picks;
            for (int r = 0; r < 4; ++r) {
                const int e0 = r % experts;
                const int e1 = (r + 1) % experts;
                oracle_picks.push_back({r, e0, 0.4F, 0, recs[static_cast<std::size_t>(e0)].data(), nullptr});
                oracle_picks.push_back({r, e1, 0.6F, 0, recs[static_cast<std::size_t>(e1)].data(), nullptr});
            }
            const auto y_ref = oracle_ffn({t, t, t}, shape, x, 4, oracle_picks);
            CHECK(th::rel_l2(y4.data(), y_ref.data(), y_ref.size()) <= 1e-5);
        }
    }
}

}  // namespace
