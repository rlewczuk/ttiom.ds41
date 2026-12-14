// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include "ggml/ref_dequant_k.h"
#include "gguf_writer.hpp"
#include "host_test.hpp"
#include "oracle.hpp"
#include "synthetic.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/host/quant_registry.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/hostcache/host_cache.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/moe/moe_shape.hpp"
#include "ttiom/reader/reader.hpp"

namespace {

namespace fs = std::filesystem;
using namespace ttiom;
using namespace ttiom::host;
namespace th = ttiom::test::host;
using ttiom::test::GgufWriter;

constexpr std::array<gguf::Type, 5> kKQuantTypes = {
    gguf::Type::Q2_K, gguf::Type::Q3_K, gguf::Type::Q4_K, gguf::Type::Q5_K, gguf::Type::Q6_K};

struct TempDir {
    fs::path path;
    explicit TempDir(const char* name) {
        static std::atomic<int> seq{0};
        path =
            fs::temp_directory_path() / ("ttiom-quant-k-" + std::string(name) + "-" + std::to_string(seq.fetch_add(1)));
        fs::remove_all(path);
        fs::create_directories(path);
    }
    ~TempDir() { fs::remove_all(path); }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

// IEEE 754 binary32 -> binary16 (truncating) for synthetic test block scales.
std::uint16_t fp32_to_fp16(float f) {
    std::uint32_t w = 0;
    std::memcpy(&w, &f, sizeof(w));
    const std::uint32_t sign = (w >> 16U) & 0x8000U;
    const int exp = static_cast<int>((w >> 23U) & 0xFFU) - 127;
    const std::uint32_t mant = w & 0x7FFFFFU;
    if (exp < -14) {
        return static_cast<std::uint16_t>(sign);
    }
    if (exp > 15) {
        return static_cast<std::uint16_t>(sign | 0x7BFFU);
    }
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp + 15) << 10U) | (mant >> 13U));
}

void write_u16(std::byte* dst, std::size_t off, std::uint16_t val) { std::memcpy(dst + off, &val, sizeof(val)); }

void dequant_k_row(gguf::Type type, const void* row, float* out, int k) {
    switch (type) {
        case gguf::Type::Q2_K: dequantize_row_q2_K(row, out, k); return;
        case gguf::Type::Q3_K: dequantize_row_q3_K(row, out, k); return;
        case gguf::Type::Q4_K: dequantize_row_q4_K(row, out, k); return;
        case gguf::Type::Q5_K: dequantize_row_q5_K(row, out, k); return;
        case gguf::Type::Q6_K: dequantize_row_q6_K(row, out, k); return;
        default: FAIL("unexpected type in dequant_k_row");
    }
}

void fill_k_block(gguf::Type type, std::byte* dst, th::Rng& rng, bool extreme) {
    const auto tr = gguf::traits(type);
    if (extreme) {
        std::fill_n(dst, tr.block_bytes, std::byte{0xFF});
        const std::uint16_t big = fp32_to_fp16(16.0F);
        switch (type) {
            case gguf::Type::Q2_K:
                write_u16(dst, 80, big);
                write_u16(dst, 82, big);
                break;
            case gguf::Type::Q3_K: write_u16(dst, 108, big); break;
            case gguf::Type::Q4_K:
            case gguf::Type::Q5_K:
                write_u16(dst, 0, big);
                write_u16(dst, 2, big);
                break;
            case gguf::Type::Q6_K:
                // Signed int8 scales at [192..207]: max magnitude +127.
                std::fill_n(dst + 192, 16, std::byte{0x7F});
                write_u16(dst, 208, big);
                break;
            default: FAIL("unexpected type in fill_k_block");
        }
        return;
    }

    for (std::size_t i = 0; i < tr.block_bytes; ++i) {
        dst[i] = static_cast<std::byte>(rng.below(256));
    }
    const auto rand_scale = [&]() {
        const float v = static_cast<float>(rng.uniform(0.02, 0.25));
        return fp32_to_fp16(v);
    };
    switch (type) {
        case gguf::Type::Q2_K:
            write_u16(dst, 80, rand_scale());
            write_u16(dst, 82, rand_scale());
            break;
        case gguf::Type::Q3_K: write_u16(dst, 108, rand_scale()); break;
        case gguf::Type::Q4_K:
        case gguf::Type::Q5_K:
            write_u16(dst, 0, rand_scale());
            write_u16(dst, 2, rand_scale());
            break;
        case gguf::Type::Q6_K: write_u16(dst, 208, rand_scale()); break;
        default: FAIL("unexpected type in fill_k_block");
    }
}

std::vector<std::byte> make_k_tensor(
    gguf::Type type, int experts, int n, int k, std::uint64_t seed, bool extreme = false) {
    th::Rng rng(seed);
    const auto tr = gguf::traits(type);
    const int nb = k / static_cast<int>(tr.block_elems);
    const std::size_t row_bytes = static_cast<std::size_t>(nb) * tr.block_bytes;
    std::vector<std::byte> buf(static_cast<std::size_t>(experts) * static_cast<std::size_t>(n) * row_bytes);
    for (int e = 0; e < experts; ++e) {
        for (int r = 0; r < n; ++r) {
            std::byte* row = buf.data() + (static_cast<std::size_t>(e) * static_cast<std::size_t>(n) + r) * row_bytes;
            for (int b = 0; b < nb; ++b) {
                fill_k_block(type, row + static_cast<std::size_t>(b) * tr.block_bytes, rng, extreme);
            }
        }
    }
    return buf;
}

double oracle_dot_f64(gguf::Type type, const void* wrow, const double* x_f64, int k) {
    std::vector<float> w(static_cast<std::size_t>(k));
    dequant_k_row(type, wrow, w.data(), k);
    double acc = 0.0;
    for (int i = 0; i < k; ++i) {
        acc += static_cast<double>(w[static_cast<std::size_t>(i)]) * x_f64[static_cast<std::size_t>(i)];
    }
    return acc;
}

float oracle_dot_f32(gguf::Type type, const void* wrow, const double* x_f64, int k) {
    std::vector<float> w(static_cast<std::size_t>(k));
    dequant_k_row(type, wrow, w.data(), k);
    float acc = 0.0F;
    for (int i = 0; i < k; ++i) {
        acc += w[static_cast<std::size_t>(i)] * static_cast<float>(x_f64[static_cast<std::size_t>(i)]);
    }
    return acc;
}

std::vector<double> oracle_ffn_k(
    const GgufSet& gs,
    int layer,
    const moe::MoeShape& shape,
    const std::vector<float>& x,
    int n_rows,
    const std::vector<ColdPick>& picks) {
    const gguf::Type tg = gs.expert_type(layer, Matrix::gate);
    const gguf::Type tu = gs.expert_type(layer, Matrix::up);
    const gguf::Type td = gs.expert_type(layer, Matrix::down);
    const auto trg = gguf::traits(tg);
    const auto tru = gguf::traits(tu);
    const auto trd = gguf::traits(td);

    const std::size_t g_row_bytes =
        static_cast<std::size_t>(shape.dim / static_cast<int>(trg.block_elems)) * trg.block_bytes;
    const std::size_t u_row_bytes =
        static_cast<std::size_t>(shape.dim / static_cast<int>(tru.block_elems)) * tru.block_bytes;
    const std::size_t d_row_bytes =
        static_cast<std::size_t>(shape.inter / static_cast<int>(trd.block_elems)) * trd.block_bytes;
    const std::size_t g_slice = static_cast<std::size_t>(shape.inter) * g_row_bytes;
    const std::size_t u_slice = static_cast<std::size_t>(shape.inter) * u_row_bytes;

    std::vector<double> y_ref(static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(shape.dim), 0.0);
    std::vector<std::byte> xq(act_bytes(ActFormat::q8_k, shape.dim));
    std::vector<double> x_f64(static_cast<std::size_t>(shape.dim));
    std::vector<std::byte> hq(act_bytes(ActFormat::q8_k, shape.inter));
    std::vector<double> h_f64(static_cast<std::size_t>(shape.inter));
    std::vector<float> h_buf(static_cast<std::size_t>(shape.inter));

    for (const ColdPick& p : picks) {
        const float* xr = x.data() + static_cast<std::size_t>(p.row) * static_cast<std::size_t>(shape.dim);
        quantize_act_row(ActFormat::q8_k, xr, shape.dim, xq.data());
        th::dequantize_q8k(xq.data(), shape.dim / 256, x_f64.data());

        for (int c = 0; c < shape.inter; ++c) {
            const float gv = static_cast<float>(
                oracle_dot_f64(tg, p.record + static_cast<std::size_t>(c) * g_row_bytes, x_f64.data(), shape.dim));
            const float uv = static_cast<float>(oracle_dot_f64(
                tu, p.record + g_slice + static_cast<std::size_t>(c) * u_row_bytes, x_f64.data(), shape.dim));
            const float gc = std::min(gv, shape.swiglu_limit);
            const float uc = std::clamp(uv, -shape.swiglu_limit, shape.swiglu_limit);
            const float silu = gc / (1.0F + std::exp(-gc));
            h_buf[static_cast<std::size_t>(c)] = p.weight * silu * uc;
        }
        quantize_act_row(ActFormat::q8_k, h_buf.data(), shape.inter, hq.data());
        th::dequantize_q8k(hq.data(), shape.inter / 256, h_f64.data());

        for (int c = 0; c < shape.dim; ++c) {
            y_ref
                [static_cast<std::size_t>(p.row) * static_cast<std::size_t>(shape.dim) + static_cast<std::size_t>(c)] +=
                oracle_dot_f64(
                    td,
                    p.record + g_slice + u_slice + static_cast<std::size_t>(c) * d_row_bytes,
                    h_f64.data(),
                    shape.inter);
        }
    }
    return y_ref;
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

TEST_SUITE("quant_k") {
    TEST_CASE("Q2_K..Q6_K matmul_rows: decode, batch, slices with sentinels, and accumulate") {
        constexpr int k = 512;
        constexpr int n = 96;
        constexpr int max_rows = 32;
        const auto& reg = QuantRegistry::instance();

        th::Rng rng(12345);
        std::vector<float> x_raw(static_cast<std::size_t>(max_rows) * k);
        for (float& v : x_raw) {
            v = static_cast<float>(rng.normal());
        }
        const std::size_t act_row_bytes = act_bytes(ActFormat::q8_k, k);
        std::vector<std::byte> x_q(static_cast<std::size_t>(max_rows) * act_row_bytes);
        std::vector<const void*> x_ptrs(max_rows);
        std::vector<std::vector<double>> x_f64(max_rows, std::vector<double>(k));
        for (int r = 0; r < max_rows; ++r) {
            std::byte* dst = x_q.data() + static_cast<std::size_t>(r) * act_row_bytes;
            quantize_act_row(ActFormat::q8_k, x_raw.data() + static_cast<std::size_t>(r) * k, k, dst);
            x_ptrs[static_cast<std::size_t>(r)] = dst;
            th::dequantize_q8k(dst, k / 256, x_f64[static_cast<std::size_t>(r)].data());
        }

        for (std::size_t ti = 0; ti < kKQuantTypes.size(); ++ti) {
            const gguf::Type type = kKQuantTypes[ti];
            CAPTURE(gguf::type_name(type));
            const QuantKernel& kern = reg.require(type);
            const auto tr = gguf::traits(type);
            const std::size_t row_bytes =
                static_cast<std::size_t>(k / static_cast<int>(tr.block_elems)) * tr.block_bytes;
            const auto weights = make_k_tensor(type, 1, n, k, 1000 + ti);

            // 1. Single-row decode (n_rows = 1) and multi-row batch (n_rows = 32)
            for (const int n_rows : {1, max_rows}) {
                CAPTURE(n_rows);
                std::vector<float> out(static_cast<std::size_t>(n_rows) * n, -777.0F);
                std::vector<float*> y_ptrs(static_cast<std::size_t>(n_rows));
                for (int r = 0; r < n_rows; ++r) {
                    y_ptrs[static_cast<std::size_t>(r)] = out.data() + static_cast<std::size_t>(r) * n;
                }
                kern.matmul_rows(
                    {weights.data(), row_bytes, k, 0, n, n_rows, x_ptrs.data(), y_ptrs.data(), false, nullptr});

                std::vector<double> ref_f64(static_cast<std::size_t>(n_rows) * n);
                std::vector<double> ref_f32_as_f64(static_cast<std::size_t>(n_rows) * n);
                for (int r = 0; r < n_rows; ++r) {
                    for (int c = 0; c < n; ++c) {
                        const std::size_t idx = static_cast<std::size_t>(r) * n + static_cast<std::size_t>(c);
                        const void* wrow = weights.data() + static_cast<std::size_t>(c) * row_bytes;
                        ref_f64[idx] = oracle_dot_f64(type, wrow, x_f64[static_cast<std::size_t>(r)].data(), k);
                        ref_f32_as_f64[idx] = static_cast<double>(
                            oracle_dot_f32(type, wrow, x_f64[static_cast<std::size_t>(r)].data(), k));
                    }
                }
                CHECK(th::rel_l2(out.data(), ref_f64.data(), out.size()) <= 1e-5);
                CHECK(th::rel_l2(out.data(), ref_f32_as_f64.data(), out.size()) <= 1e-5);
            }

            // 2. Non-zero column slice [c0, c1) with guard sentinels, accumulate = false and true
            constexpr int c0 = 32;
            constexpr int c1 = 64;
            constexpr int cols = c1 - c0;
            constexpr int slice_rows = 5;
            constexpr int pad = 4;
            constexpr float sentinel = -12345.0F;
            std::vector<float> buf(static_cast<std::size_t>(slice_rows) * (cols + 2 * pad), sentinel);
            std::vector<float*> y_ptrs(slice_rows);
            for (int r = 0; r < slice_rows; ++r) {
                y_ptrs[static_cast<std::size_t>(r)] = buf.data() + static_cast<std::size_t>(r) * (cols + 2 * pad) + pad;
            }

            kern.matmul_rows(
                {weights.data(), row_bytes, k, c0, c1, slice_rows, x_ptrs.data(), y_ptrs.data(), false, nullptr});

            std::vector<float> got(static_cast<std::size_t>(slice_rows) * cols);
            std::vector<double> want(static_cast<std::size_t>(slice_rows) * cols);
            for (int r = 0; r < slice_rows; ++r) {
                const float* row_base = buf.data() + static_cast<std::size_t>(r) * (cols + 2 * pad);
                for (int p = 0; p < pad; ++p) {
                    CHECK(row_base[p] == sentinel);
                    CHECK(row_base[pad + cols + p] == sentinel);
                }
                for (int j = 0; j < cols; ++j) {
                    const std::size_t idx = static_cast<std::size_t>(r) * cols + static_cast<std::size_t>(j);
                    got[idx] = row_base[pad + j];
                    const void* wrow = weights.data() + static_cast<std::size_t>(c0 + j) * row_bytes;
                    want[idx] = oracle_dot_f64(type, wrow, x_f64[static_cast<std::size_t>(r)].data(), k);
                }
            }
            CHECK(th::rel_l2(got.data(), want.data(), got.size()) <= 1e-5);

            // accumulate = true: add the same dot product on top of a known base
            constexpr float base_val = 3.5F;
            for (int r = 0; r < slice_rows; ++r) {
                std::fill_n(y_ptrs[static_cast<std::size_t>(r)], cols, base_val);
            }
            kern.matmul_rows(
                {weights.data(), row_bytes, k, c0, c1, slice_rows, x_ptrs.data(), y_ptrs.data(), true, nullptr});
            for (int r = 0; r < slice_rows; ++r) {
                const float* row_base = buf.data() + static_cast<std::size_t>(r) * (cols + 2 * pad);
                for (int p = 0; p < pad; ++p) {
                    CHECK(row_base[p] == sentinel);
                    CHECK(row_base[pad + cols + p] == sentinel);
                }
                for (int j = 0; j < cols; ++j) {
                    const std::size_t idx = static_cast<std::size_t>(r) * cols + static_cast<std::size_t>(j);
                    got[idx] = row_base[pad + j];
                    want[idx] += static_cast<double>(base_val);
                }
            }
            CHECK(th::rel_l2(got.data(), want.data(), got.size()) <= 1e-5);
        }
    }

    TEST_CASE("Q2_K..Q6_K matmul_rows: extreme block values and +-127 activations") {
        constexpr int k = 512;
        constexpr int n = 32;
        const auto& reg = QuantRegistry::instance();

        // Row 0: all +127.0F (quantizes to qs = +127); Row 1: alternating +-127.0F (quantizes to qs = +-127).
        std::vector<float> x0(k, 127.0F);
        std::vector<float> x1(k);
        for (int i = 0; i < k; ++i) {
            x1[static_cast<std::size_t>(i)] = (i % 2 == 0) ? 127.0F : -127.0F;
        }
        const std::size_t act_row_bytes = act_bytes(ActFormat::q8_k, k);
        std::vector<std::byte> xq0(act_row_bytes), xq1(act_row_bytes);
        quantize_act_row(ActFormat::q8_k, x0.data(), k, xq0.data());
        quantize_act_row(ActFormat::q8_k, x1.data(), k, xq1.data());
        std::array<const void*, 2> x_ptrs = {xq0.data(), xq1.data()};
        std::array<std::vector<double>, 2> x_f64 = {std::vector<double>(k), std::vector<double>(k)};
        th::dequantize_q8k(xq0.data(), k / 256, x_f64[0].data());
        th::dequantize_q8k(xq1.data(), k / 256, x_f64[1].data());

        for (std::size_t ti = 0; ti < kKQuantTypes.size(); ++ti) {
            const gguf::Type type = kKQuantTypes[ti];
            CAPTURE(gguf::type_name(type));
            const QuantKernel& kern = reg.require(type);
            const auto tr = gguf::traits(type);
            const std::size_t row_bytes =
                static_cast<std::size_t>(k / static_cast<int>(tr.block_elems)) * tr.block_bytes;
            const auto weights = make_k_tensor(type, 1, n, k, 2000 + ti, /*extreme=*/true);

            std::vector<float> out(2 * n, 0.0F);
            std::array<float*, 2> y_ptrs = {out.data(), out.data() + n};
            kern.matmul_rows({weights.data(), row_bytes, k, 0, n, 2, x_ptrs.data(), y_ptrs.data(), false, nullptr});

            std::vector<double> want(2 * n);
            for (int r = 0; r < 2; ++r) {
                for (int c = 0; c < n; ++c) {
                    const std::size_t idx = static_cast<std::size_t>(r) * n + static_cast<std::size_t>(c);
                    CHECK(std::isfinite(out[idx]));
                    want[idx] = oracle_dot_f64(
                        type,
                        weights.data() + static_cast<std::size_t>(c) * row_bytes,
                        x_f64[static_cast<std::size_t>(r)].data(),
                        k);
                }
            }
            CHECK(th::rel_l2(out.data(), want.data(), out.size()) <= 1e-5);
        }
    }

    TEST_CASE("mixed-type K-quant layers dispatch via HostForm and match reference oracle") {
        TempDir dir("mixed-k");
        constexpr int layers = 2;
        constexpr int experts = 3;
        constexpr int dim = 512;
        constexpr int inter = 512;
        const moe::MoeShape shape{
            .layers = layers, .experts = experts, .k = 2, .dim = dim, .inter = inter, .swiglu_limit = 10.0F};

        const fs::path gguf_path = dir.path / "mixed_k.gguf";
        GgufWriter w;
        w.set_alignment(32);
        w.add_string("general.architecture", "deepseek41");
        w.add_u32("deepseek41.block_count", layers);
        w.add_u32("deepseek41.expert_count", experts);
        w.add_u32("deepseek41.embedding_length", dim);
        w.add_u32("deepseek41.expert_feed_forward_length", inter);

        // Layer 0: gate=Q4_K, up=Q5_K, down=Q6_K
        w.add_tensor(
            "blk.0.ffn_gate_exps.weight",
            gguf::Type::Q4_K,
            {dim, inter, experts},
            make_k_tensor(gguf::Type::Q4_K, experts, inter, dim, 300));
        w.add_tensor(
            "blk.0.ffn_up_exps.weight",
            gguf::Type::Q5_K,
            {dim, inter, experts},
            make_k_tensor(gguf::Type::Q5_K, experts, inter, dim, 301));
        w.add_tensor(
            "blk.0.ffn_down_exps.weight",
            gguf::Type::Q6_K,
            {inter, dim, experts},
            make_k_tensor(gguf::Type::Q6_K, experts, dim, inter, 302));

        // Layer 1: gate=Q2_K, up=Q3_K, down=Q4_K
        w.add_tensor(
            "blk.1.ffn_gate_exps.weight",
            gguf::Type::Q2_K,
            {dim, inter, experts},
            make_k_tensor(gguf::Type::Q2_K, experts, inter, dim, 303));
        w.add_tensor(
            "blk.1.ffn_up_exps.weight",
            gguf::Type::Q3_K,
            {dim, inter, experts},
            make_k_tensor(gguf::Type::Q3_K, experts, inter, dim, 304));
        w.add_tensor(
            "blk.1.ffn_down_exps.weight",
            gguf::Type::Q4_K,
            {inter, dim, experts},
            make_k_tensor(gguf::Type::Q4_K, experts, dim, inter, 305));
        w.write(gguf_path);

        GgufSet gs(gguf_path);
        auto form = make_host_form(gs, shape, /*is_lossless_main=*/false);
        CHECK(form->copies_feed_promotions() == false);

        constexpr int n_rows = 4;
        th::Rng rng(99);
        std::vector<float> x(static_cast<std::size_t>(n_rows) * dim);
        for (float& v : x) {
            v = static_cast<float>(rng.uniform(-0.2, 0.2));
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
                    {r, r % experts, 0.35F, 0, recs[static_cast<std::size_t>(r % experts)].data(), nullptr});
                picks.push_back(
                    {r,
                     (r + 1) % experts,
                     0.65F,
                     0,
                     recs[static_cast<std::size_t>((r + 1) % experts)].data(),
                     nullptr});
            }
            std::vector<float> y(static_cast<std::size_t>(n_rows) * dim, 42.0F);
            kern->start(l, x, n_rows, picks, y, -1, {});
            kern->wait();

            const auto y_ref = oracle_ffn_k(gs, l, shape, x, n_rows, picks);
            CHECK(th::rel_l2(y.data(), y_ref.data(), y.size()) <= 1e-5);
        }
    }

    TEST_CASE("per-row bit-identical determinism: 1 vs 4 threads and decode vs batch for every K-quant") {
        constexpr int experts = 3;
        constexpr int dim = 256;
        constexpr int inter = 256;
        constexpr int n_rows = 4;
        const moe::MoeShape shape{
            .layers = 1, .experts = experts, .k = 2, .dim = dim, .inter = inter, .swiglu_limit = 10.0F};

        th::Rng rng(555);
        std::vector<float> x(static_cast<std::size_t>(n_rows) * dim);
        for (float& v : x) {
            v = static_cast<float>(rng.uniform(-0.25, 0.25));
        }

        ThreadPool pool1(th::pool_options(1));
        ThreadPool pool4(th::pool_options(4));

        for (std::size_t ti = 0; ti < kKQuantTypes.size(); ++ti) {
            const gguf::Type type = kKQuantTypes[ti];
            CAPTURE(gguf::type_name(type));

            TempDir dir("det");
            const fs::path gguf_path = dir.path / "det.gguf";
            GgufWriter w;
            w.set_alignment(32);
            w.add_string("general.architecture", "deepseek41");
            w.add_u32("deepseek41.block_count", 1);
            w.add_u32("deepseek41.expert_count", experts);
            w.add_u32("deepseek41.embedding_length", dim);
            w.add_u32("deepseek41.expert_feed_forward_length", inter);
            w.add_tensor(
                "blk.0.ffn_gate_exps.weight",
                type,
                {dim, inter, experts},
                make_k_tensor(type, experts, inter, dim, 400 + 3 * ti));
            w.add_tensor(
                "blk.0.ffn_up_exps.weight",
                type,
                {dim, inter, experts},
                make_k_tensor(type, experts, inter, dim, 401 + 3 * ti));
            w.add_tensor(
                "blk.0.ffn_down_exps.weight",
                type,
                {inter, dim, experts},
                make_k_tensor(type, experts, dim, inter, 402 + 3 * ti));
            w.write(gguf_path);

            GgufSet gs(gguf_path);
            auto form = make_host_form(gs, shape, /*is_lossless_main=*/false);
            std::vector<std::vector<std::byte>> recs;
            for (int e = 0; e < experts; ++e) {
                recs.push_back(load_record(gs, 0, e));
            }

            std::vector<ColdPick> batch_picks;
            for (int r = 0; r < n_rows; ++r) {
                batch_picks.push_back(
                    {r, r % experts, 0.4F, 0, recs[static_cast<std::size_t>(r % experts)].data(), nullptr});
                batch_picks.push_back(
                    {r, (r + 1) % experts, 0.6F, 0, recs[static_cast<std::size_t>((r + 1) % experts)].data(), nullptr});
            }

            auto k1 = form->make_kernel(pool1, n_rows);
            auto k4 = form->make_kernel(pool4, n_rows);
            std::vector<float> y1(static_cast<std::size_t>(n_rows) * dim, 99.0F);
            std::vector<float> y4(static_cast<std::size_t>(n_rows) * dim, 99.0F);
            k1->start(0, x, n_rows, batch_picks, y1, -1, {});
            k1->wait();
            k4->start(0, x, n_rows, batch_picks, y4, -1, {});
            k4->wait();

            // 1-thread vs 4-thread bit-identical
            CHECK(std::memcmp(y1.data(), y4.data(), y1.size() * sizeof(float)) == 0);

            // Single-row decode vs multi-row batch bit-identical per row
            for (int r = 0; r < n_rows; ++r) {
                std::vector<float> xr(
                    x.begin() + static_cast<std::ptrdiff_t>(r) * dim,
                    x.begin() + static_cast<std::ptrdiff_t>(r + 1) * dim);
                std::vector<ColdPick> row_picks;
                for (const ColdPick& p : batch_picks) {
                    if (p.row == r) {
                        ColdPick single = p;
                        single.row = 0;
                        row_picks.push_back(single);
                    }
                }
                std::vector<float> y_single(dim, -1.0F);
                k4->start(0, xr, 1, row_picks, y_single, -1, {});
                k4->wait();
                CHECK(
                    std::memcmp(
                        y_single.data(),
                        y4.data() + static_cast<std::size_t>(r) * dim,
                        static_cast<std::size_t>(dim) * sizeof(float)) == 0);
            }
        }
    }

    TEST_CASE("synthetic GGUF overlay round-trip via GgufSet + HostForm + HostCache O_DIRECT (32 B aligned)") {
        TempDir dir("odirect-roundtrip");
        constexpr int layers = 1;
        constexpr int experts = 3;
        constexpr int dim = 256;
        constexpr int inter = 256;
        const moe::MoeShape shape{
            .layers = layers, .experts = experts, .k = 2, .dim = dim, .inter = inter, .swiglu_limit = 10.0F};

        const fs::path gguf_path = dir.path / "overlay_k.gguf";
        GgufWriter w;
        w.set_alignment(32);  // < 4 KiB -> forces widened O_DIRECT reads through reader::Reader + HostCache
        w.add_string("general.architecture", "deepseek41");
        w.add_u32("deepseek41.block_count", layers);
        w.add_u32("deepseek41.expert_count", experts);
        w.add_u32("deepseek41.embedding_length", dim);
        w.add_u32("deepseek41.expert_feed_forward_length", inter);
        const auto gate_buf = make_k_tensor(gguf::Type::Q4_K, experts, inter, dim, 600);
        const auto up_buf = make_k_tensor(gguf::Type::Q3_K, experts, inter, dim, 601);
        const auto down_buf = make_k_tensor(gguf::Type::Q6_K, experts, dim, inter, 602);
        w.add_tensor("blk.0.ffn_gate_exps.weight", gguf::Type::Q4_K, {dim, inter, experts}, gate_buf);
        w.add_tensor("blk.0.ffn_up_exps.weight", gguf::Type::Q3_K, {dim, inter, experts}, up_buf);
        w.add_tensor("blk.0.ffn_down_exps.weight", gguf::Type::Q6_K, {inter, dim, experts}, down_buf);
        w.write(gguf_path);

        // Assemble ground-truth per-expert records from the written tensors (independent of O_DIRECT reads).
        const std::size_t gate_slice = gate_buf.size() / static_cast<std::size_t>(experts);
        const std::size_t up_slice = up_buf.size() / static_cast<std::size_t>(experts);
        const std::size_t down_slice = down_buf.size() / static_cast<std::size_t>(experts);
        std::vector<std::vector<std::byte>> ref_records(static_cast<std::size_t>(experts));
        for (int e = 0; e < experts; ++e) {
            auto& rec = ref_records[static_cast<std::size_t>(e)];
            rec.resize(gate_slice + up_slice + down_slice);
            const auto eu = static_cast<std::size_t>(e);
            std::memcpy(rec.data(), gate_buf.data() + eu * gate_slice, gate_slice);
            std::memcpy(rec.data() + gate_slice, up_buf.data() + eu * up_slice, up_slice);
            std::memcpy(rec.data() + gate_slice + up_slice, down_buf.data() + eu * down_slice, down_slice);
        }

        GgufSet gs(gguf_path);
        auto form = make_host_form(gs, shape, /*is_lossless_main=*/false);
        std::vector<std::array<FileRange, 3>> records;
        for (int e = 0; e < experts; ++e) {
            records.push_back(form->locate_slices(0, e));
        }

        reader::ReaderConfig rcfg;
        reader::Reader rdr(gs, &gs, rcfg);
        placement::HostBudget budget;
        budget.classes = {{.slot_bytes = form->slot_bytes(0, 0), .slots = 4, .reserve_floor = 2}};
        budget.record_class.assign(experts, 0);
        HostCache cache(budget, records, rdr, {.layers = layers, .experts = experts, .lock = false});

        std::vector<HostSlot> slots;
        for (int e = 0; e < experts; ++e) {
            auto slot = cache.lease(0, e);
            REQUIRE(slot.has_value());
            cache.demand(*slot);
            while (!cache.landed(*slot).load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            REQUIRE(!cache.failed(*slot));
            CHECK(
                std::memcmp(
                    slot->data,
                    ref_records[static_cast<std::size_t>(e)].data(),
                    ref_records[static_cast<std::size_t>(e)].size()) == 0);
            slots.push_back(*slot);
        }

        constexpr int n_rows = 3;
        th::Rng rng(707);
        std::vector<float> x(static_cast<std::size_t>(n_rows) * dim);
        for (float& v : x) {
            v = static_cast<float>(rng.uniform(-0.2, 0.2));
        }
        std::vector<ColdPick> picks;
        std::vector<ColdPick> ref_picks;
        for (int r = 0; r < n_rows; ++r) {
            const auto e0 = static_cast<std::size_t>(r % experts);
            const auto e1 = static_cast<std::size_t>((r + 1) % experts);
            picks.push_back({r, static_cast<int>(e0), 0.5F, 0, slots[e0].data, nullptr});
            picks.push_back({r, static_cast<int>(e1), 0.5F, 0, slots[e1].data, nullptr});
            ref_picks.push_back({r, static_cast<int>(e0), 0.5F, 0, ref_records[e0].data(), nullptr});
            ref_picks.push_back({r, static_cast<int>(e1), 0.5F, 0, ref_records[e1].data(), nullptr});
        }

        ThreadPool pool(th::pool_options(2));
        auto kern = form->make_kernel(pool, n_rows);
        std::vector<float> y(static_cast<std::size_t>(n_rows) * dim, 0.0F);
        kern->start(0, x, n_rows, picks, y, -1, {});
        kern->wait();

        const auto y_ref = oracle_ffn_k(gs, 0, shape, x, n_rows, ref_picks);
        CHECK(th::rel_l2(y.data(), y_ref.data(), y.size()) <= 1e-5);
    }
}

}  // namespace
