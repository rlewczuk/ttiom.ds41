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
#include <new>
#include <string>
#include <thread>
#include <vector>

#include "gguf_writer.hpp"
#include "host/kernels.hpp"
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

struct TempDir {
    fs::path path;
    explicit TempDir(const char* name) {
        static std::atomic<int> seq{0};
        path = fs::temp_directory_path() /
               ("ttiom-quant-ista-" + std::string(name) + "-" + std::to_string(seq.fetch_add(1)));
        fs::remove_all(path);
        fs::create_directories(path);
    }
    ~TempDir() { fs::remove_all(path); }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

struct ForceGgmlGuard {
    explicit ForceGgmlGuard(bool on) { detail::force_ggml_vec_dots(on); }
    ~ForceGgmlGuard() { detail::force_ggml_vec_dots(false); }
    ForceGgmlGuard(const ForceGgmlGuard&) = delete;
    ForceGgmlGuard& operator=(const ForceGgmlGuard&) = delete;
};

struct ForcePathGuard {
    explicit ForcePathGuard(detail::Path p) { detail::force_path(p); }
    ~ForcePathGuard() { detail::force_path(detail::Path::by_rows); }
    ForcePathGuard(const ForcePathGuard&) = delete;
    ForcePathGuard& operator=(const ForcePathGuard&) = delete;
};

struct AlignedScratch {
    std::byte* ptr = nullptr;
    std::size_t bytes = 0;

    explicit AlignedScratch(std::size_t n) : bytes(n) {
        if (n > 0) {
            ptr = static_cast<std::byte*>(::operator new(n, std::align_val_t{64}));
        }
    }
    ~AlignedScratch() {
        if (ptr != nullptr) {
            ::operator delete(ptr, std::align_val_t{64});
        }
    }
    AlignedScratch(const AlignedScratch&) = delete;
    AlignedScratch& operator=(const AlignedScratch&) = delete;
};

int detail_type_id(gguf::Type type) {
    switch (type) {
        case gguf::Type::IQ2_XXS: return detail::type_iq2_xxs;
        case gguf::Type::IQ2_XS: return detail::type_iq2_xs;
        case gguf::Type::IQ2_S: return detail::type_iq2_s;
        case gguf::Type::IQ3_XXS: return detail::type_iq3_xxs;
        default: throw std::invalid_argument("detail_type_id: unexpected type");
    }
}

std::vector<std::byte> make_ista_tensor(gguf::Type type, int experts, int n, int k, std::uint64_t seed) {
    th::Rng rng(seed);
    const int tid = detail_type_id(type);
    const std::size_t blocks_per_row = static_cast<std::size_t>(k / detail::qk_k);
    const std::size_t total_blocks = static_cast<std::size_t>(experts) * static_cast<std::size_t>(n) * blocks_per_row;
    std::vector<std::byte> buf(total_blocks * th::block_bytes(tid));
    th::fill_random_blocks(tid, buf.data(), total_blocks, rng);
    return buf;
}

std::vector<std::byte> load_record_from_set(const GgufSet& gs, int layer, int expert) {
    std::vector<std::byte> rec;
    io::AlignedBuffer tmp(4096);
    for (const Matrix m : {Matrix::gate, Matrix::up, Matrix::down}) {
        const auto bytes = gs.read(gs.expert_slice(layer, m, expert), tmp);
        rec.insert(rec.end(), bytes.begin(), bytes.end());
    }
    return rec;
}

std::vector<double> ref_ffn_fp32(
    const GgufSet& gs,
    int layer,
    const moe::MoeShape& shape,
    std::span<const float> x,
    int n_rows,
    std::span<const ColdPick> picks) {
    const int g_tid = detail_type_id(gs.expert_type(layer, Matrix::gate));
    const int u_tid = detail_type_id(gs.expert_type(layer, Matrix::up));
    const int d_tid = detail_type_id(gs.expert_type(layer, Matrix::down));
    const std::size_t g_row_bytes = static_cast<std::size_t>(shape.dim / detail::qk_k) * th::block_bytes(g_tid);
    const std::size_t u_row_bytes = static_cast<std::size_t>(shape.dim / detail::qk_k) * th::block_bytes(u_tid);
    const std::size_t d_row_bytes = static_cast<std::size_t>(shape.inter / detail::qk_k) * th::block_bytes(d_tid);
    const std::size_t g_slice_bytes = static_cast<std::size_t>(shape.inter) * g_row_bytes;
    const std::size_t u_slice_bytes = static_cast<std::size_t>(shape.inter) * u_row_bytes;

    std::vector<double> y(static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(shape.dim), 0.0);
    std::vector<float> w_row(static_cast<std::size_t>(std::max(shape.dim, shape.inter)));
    std::vector<double> h(static_cast<std::size_t>(shape.inter));

    for (const ColdPick& p : picks) {
        const float* xr = x.data() + static_cast<std::size_t>(p.row) * static_cast<std::size_t>(shape.dim);
        const std::byte* gate = p.record;
        const std::byte* up = gate + g_slice_bytes;
        const std::byte* down = up + u_slice_bytes;

        for (int c = 0; c < shape.inter; ++c) {
            th::dequantize_weight_row(g_tid, gate + static_cast<std::size_t>(c) * g_row_bytes, w_row.data(), shape.dim);
            double gv = 0.0;
            for (int k = 0; k < shape.dim; ++k) {
                gv += static_cast<double>(w_row[static_cast<std::size_t>(k)]) *
                      static_cast<double>(xr[static_cast<std::size_t>(k)]);
            }

            th::dequantize_weight_row(u_tid, up + static_cast<std::size_t>(c) * u_row_bytes, w_row.data(), shape.dim);
            double uv = 0.0;
            for (int k = 0; k < shape.dim; ++k) {
                uv += static_cast<double>(w_row[static_cast<std::size_t>(k)]) *
                      static_cast<double>(xr[static_cast<std::size_t>(k)]);
            }

            const double g_clamped = std::min(gv, static_cast<double>(shape.swiglu_limit));
            const double u_clamped =
                std::clamp(uv, -static_cast<double>(shape.swiglu_limit), static_cast<double>(shape.swiglu_limit));
            const double silu = g_clamped / (1.0 + std::exp(-g_clamped));
            h[static_cast<std::size_t>(c)] = static_cast<double>(p.weight) * silu * u_clamped;
        }

        double* yr = y.data() + static_cast<std::size_t>(p.row) * static_cast<std::size_t>(shape.dim);
        for (int c = 0; c < shape.dim; ++c) {
            th::dequantize_weight_row(
                d_tid, down + static_cast<std::size_t>(c) * d_row_bytes, w_row.data(), shape.inter);
            double acc = 0.0;
            for (int k = 0; k < shape.inter; ++k) {
                acc += static_cast<double>(w_row[static_cast<std::size_t>(k)]) * h[static_cast<std::size_t>(k)];
            }
            yr[static_cast<std::size_t>(c)] += acc;
        }
    }
    return y;
}

TEST_SUITE("quant_ista") {
    TEST_CASE("all four ISTA kernels via QuantRegistry match ggml bit for bit and ref_dequant within tolerance") {
        constexpr std::array<gguf::Type, 4> kTypes = {
            gguf::Type::IQ2_XXS,
            gguf::Type::IQ2_XS,
            gguf::Type::IQ2_S,
            gguf::Type::IQ3_XXS,
        };
        constexpr int n_cols = 128;
        constexpr int n_k = 512;
        constexpr int k_blocks = n_k / detail::qk_k;
        constexpr int n_rows = 4;

        const auto& reg = QuantRegistry::instance();
        th::Rng rng(0x157A0001ULL);

        std::vector<float> x_fp32(static_cast<std::size_t>(n_rows) * n_k);
        std::vector<double> x_fp64(x_fp32.size());
        for (std::size_t i = 0; i < x_fp32.size(); ++i) {
            x_fp32[i] = static_cast<float>(0.25 * rng.normal());
            x_fp64[i] = static_cast<double>(x_fp32[i]);
        }

        const std::size_t x_row_bytes = act_bytes(ActFormat::q8_k, n_k);
        std::vector<std::byte> x_q8k(static_cast<std::size_t>(n_rows) * x_row_bytes);
        std::array<const void*, n_rows> x_ptrs{};
        for (int r = 0; r < n_rows; ++r) {
            std::byte* dst = x_q8k.data() + static_cast<std::size_t>(r) * x_row_bytes;
            quantize_act_row(ActFormat::q8_k, x_fp32.data() + static_cast<std::size_t>(r) * n_k, n_k, dst);
            x_ptrs[static_cast<std::size_t>(r)] = dst;
        }

        for (const gguf::Type type : kTypes) {
            CAPTURE(gguf::type_name(type));
            const QuantKernel& kern = reg.require(type);
            const int tid = detail_type_id(type);
            const std::size_t row_bytes = static_cast<std::size_t>(k_blocks) * th::block_bytes(tid);
            std::vector<std::byte> weights(static_cast<std::size_t>(n_cols) * row_bytes);
            th::fill_random_blocks(tid, weights.data(), static_cast<std::size_t>(n_cols) * k_blocks, rng);

            AlignedScratch ws(kern.workspace_bytes);

            auto run_matmul = [&](bool accumulate, const std::vector<float>& init) {
                std::vector<float> out = init;
                std::array<float*, n_rows> y_ptrs{};
                for (int r = 0; r < n_rows; ++r) {
                    y_ptrs[static_cast<std::size_t>(r)] = out.data() + static_cast<std::size_t>(r) * n_cols;
                }
                kern.matmul_rows(QuantMatmulArgs{
                    .weights = weights.data(),
                    .row_bytes = row_bytes,
                    .n_k = n_k,
                    .c0 = 0,
                    .c1 = n_cols,
                    .n_rows = n_rows,
                    .x = x_ptrs.data(),
                    .y = y_ptrs.data(),
                    .accumulate = accumulate,
                    .workspace = ws.ptr,
                });
                return out;
            };

            const std::vector<float> zeros(static_cast<std::size_t>(n_rows) * n_cols, 0.0F);
            const std::vector<float> bias(static_cast<std::size_t>(n_rows) * n_cols, 0.75F);

            // Default AVX-512 path
            const std::vector<float> y_avx512 = run_matmul(false, zeros);
            const std::vector<float> y_avx512_acc = run_matmul(true, bias);

            // ggml AVX2 fallback via force_ggml_vec_dots(true): must match bit for bit
            std::vector<float> y_ggml;
            std::vector<float> y_ggml_acc;
            {
                ForceGgmlGuard ggml(true);
                y_ggml = run_matmul(false, zeros);
                y_ggml_acc = run_matmul(true, bias);
            }
            CHECK(std::memcmp(y_avx512.data(), y_ggml.data(), y_avx512.size() * sizeof(float)) == 0);
            CHECK(std::memcmp(y_avx512_acc.data(), y_ggml_acc.data(), y_avx512_acc.size() * sizeof(float)) == 0);

            // Tiled path via force_path(Path::tiled)
            std::vector<float> y_tiled;
            {
                ForcePathGuard tiled(detail::Path::tiled);
                y_tiled = run_matmul(false, zeros);
            }

            // FP64 oracle over ref_dequant.c: unquantized FP32 activations (Q8_K tolerance <= 0.05)
            std::vector<double> ref_fp32(y_avx512.size());
            th::oracle_matmul_f64(
                tid, weights.data(), row_bytes, k_blocks, 0, n_cols, n_rows, x_fp64.data(), ref_fp32.data());
            CHECK(th::rel_l2(y_avx512.data(), ref_fp32.data(), ref_fp32.size()) <= 0.05);
            CHECK(th::rel_l2(y_tiled.data(), ref_fp32.data(), ref_fp32.size()) <= 0.05);

            // FP64 oracle over Q8_K activations: tight kernel accuracy check
            std::vector<double> ref_q8k(y_avx512.size());
            th::oracle_matmul(
                tid, weights.data(), row_bytes, k_blocks, 0, n_cols, n_rows, x_ptrs.data(), ref_q8k.data());
            CHECK(th::rel_l2(y_avx512.data(), ref_q8k.data(), ref_q8k.size()) <= 1e-4);
            CHECK(th::rel_l2(y_tiled.data(), ref_q8k.data(), ref_q8k.size()) <= 1e-4);
        }
    }

    TEST_CASE("mixed-type 32 B-aligned synthetic shards through GgufHostForm and HostCache O_DIRECT") {
        TempDir dir("mixed-ista");
        constexpr int layers = 2;
        constexpr int experts = 4;
        constexpr int dim = 512;
        constexpr int inter = 256;
        const moe::MoeShape shape{
            .layers = layers, .experts = experts, .k = 2, .dim = dim, .inter = inter, .swiglu_limit = 10.0F};

        // Two 32 B-aligned shards mixing all four ISTA types across layers and matrices.
        const fs::path s0 = dir.path / "ista-00001-of-00002.gguf";
        const fs::path s1 = dir.path / "ista-00002-of-00002.gguf";
        {
            GgufWriter w;
            w.set_alignment(32);
            w.add_string("general.architecture", "deepseek41");
            w.add_u32("deepseek41.block_count", layers);
            w.add_u32("deepseek41.expert_count", experts);
            w.add_u32("deepseek41.embedding_length", dim);
            w.add_u32("deepseek41.expert_feed_forward_length", inter);
            w.add_u16("split.no", 0);
            w.add_u16("split.count", 2);
            w.add_i32("split.tensors.count", 6);
            w.add_tensor(
                "blk.0.ffn_gate_exps.weight",
                gguf::Type::IQ2_XXS,
                {dim, inter, experts},
                make_ista_tensor(gguf::Type::IQ2_XXS, experts, inter, dim, 100));
            w.add_tensor(
                "blk.0.ffn_up_exps.weight",
                gguf::Type::IQ2_XS,
                {dim, inter, experts},
                make_ista_tensor(gguf::Type::IQ2_XS, experts, inter, dim, 101));
            w.add_tensor(
                "blk.1.ffn_gate_exps.weight",
                gguf::Type::IQ3_XXS,
                {dim, inter, experts},
                make_ista_tensor(gguf::Type::IQ3_XXS, experts, inter, dim, 103));
            w.write(s0);
        }
        {
            GgufWriter w;
            w.set_alignment(32);
            w.add_u16("split.no", 1);
            w.add_u16("split.count", 2);
            w.add_i32("split.tensors.count", 6);
            w.add_tensor(
                "blk.0.ffn_down_exps.weight",
                gguf::Type::IQ2_S,
                {inter, dim, experts},
                make_ista_tensor(gguf::Type::IQ2_S, experts, dim, inter, 102));
            w.add_tensor(
                "blk.1.ffn_up_exps.weight",
                gguf::Type::IQ2_S,
                {dim, inter, experts},
                make_ista_tensor(gguf::Type::IQ2_S, experts, inter, dim, 104));
            w.add_tensor(
                "blk.1.ffn_down_exps.weight",
                gguf::Type::IQ2_XXS,
                {inter, dim, experts},
                make_ista_tensor(gguf::Type::IQ2_XXS, experts, dim, inter, 105));
            w.write(s1);
        }

        GgufSet gs(s0);
        auto overlay_form = make_host_form(gs, shape, /*is_lossless_main=*/false);
        auto main_form = make_host_form(gs, shape, /*is_lossless_main=*/true);
        CHECK(overlay_form->copies_feed_promotions() == false);
        CHECK(main_form->copies_feed_promotions() == false);

        // Set up HostCache + real reader::Reader(gs, &gs, {}) for widened O_DIRECT reads of 32 B-aligned slices.
        std::vector<std::array<FileRange, 3>> records;
        records.reserve(static_cast<std::size_t>(layers) * experts);
        std::uint64_t max_slot = 0;
        for (int l = 0; l < layers; ++l) {
            max_slot = std::max(max_slot, overlay_form->slot_bytes(l, 0));
            for (int e = 0; e < experts; ++e) {
                records.push_back(overlay_form->locate_slices(l, e));
            }
        }
        reader::Reader rdr(gs, &gs, reader::ReaderConfig{});
        placement::HostBudget budget;
        budget.classes = {{.slot_bytes = max_slot, .slots = layers * experts, .reserve_floor = 0}};
        budget.record_class.assign(static_cast<std::size_t>(layers) * experts, 0);
        HostCache cache(budget, records, rdr, {.layers = layers, .experts = experts, .lock = false});

        constexpr int n_rows = 6;
        th::Rng rng(0x157A0002ULL);
        std::vector<float> x(static_cast<std::size_t>(n_rows) * dim);
        for (float& v : x) {
            v = static_cast<float>(0.2 * rng.normal());
        }

        ThreadPool pool1(th::pool_options(1));
        ThreadPool pool16(th::pool_options(16));
        auto k1 = overlay_form->make_kernel(pool1, n_rows);
        auto k16 = overlay_form->make_kernel(pool16, n_rows);

        for (int layer = 0; layer < layers; ++layer) {
            CAPTURE(layer);

            // Load records both in-memory and via HostCache O_DIRECT.
            std::vector<std::vector<std::byte>> mem_recs(experts);
            std::vector<HostSlot> cache_slots;
            cache_slots.reserve(experts);
            for (int e = 0; e < experts; ++e) {
                mem_recs[static_cast<std::size_t>(e)] = load_record_from_set(gs, layer, e);
                auto slot = cache.lease(layer, e);
                REQUIRE(slot.has_value());
                cache.demand(*slot);
                cache_slots.push_back(*slot);
            }
            for (const auto& slot : cache_slots) {
                while (!cache.landed(slot).load(std::memory_order_acquire)) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                REQUIRE(!cache.failed(slot));
            }

            std::vector<ColdPick> mem_picks;
            std::vector<ColdPick> cache_picks;
            for (int r = 0; r < n_rows; ++r) {
                const int e0 = (r + layer) % experts;
                const int e1 = (r + layer + 1) % experts;
                mem_picks.push_back({r, e0, 0.6F, 0, mem_recs[static_cast<std::size_t>(e0)].data(), nullptr});
                mem_picks.push_back({r, e1, 0.4F, 0, mem_recs[static_cast<std::size_t>(e1)].data(), nullptr});
                cache_picks.push_back({r, e0, 0.6F, 0, cache_slots[static_cast<std::size_t>(e0)].data, nullptr});
                cache_picks.push_back({r, e1, 0.4F, 0, cache_slots[static_cast<std::size_t>(e1)].data, nullptr});
            }

            // 1. In-memory vs HostCache O_DIRECT (16 threads): bit-for-bit identical
            std::vector<float> y_mem16(x.size(), 99.0F);
            std::vector<float> y_cache16(x.size(), 99.0F);
            k16->start(layer, x, n_rows, mem_picks, y_mem16, -1, {});
            k16->wait();
            k16->start(layer, x, n_rows, cache_picks, y_cache16, -1, {});
            k16->wait();
            CHECK(std::memcmp(y_mem16.data(), y_cache16.data(), y_mem16.size() * sizeof(float)) == 0);

            // 2. 1 thread vs 16 threads: bit-for-bit identical
            std::vector<float> y_cache1(x.size(), 99.0F);
            k1->start(layer, x, n_rows, cache_picks, y_cache1, -1, {});
            k1->wait();
            CHECK(std::memcmp(y_cache1.data(), y_cache16.data(), y_cache1.size() * sizeof(float)) == 0);

            // 3. 1-row vs batched: bit-for-bit identical
            std::vector<float> y_single(x.size(), 99.0F);
            for (int r = 0; r < n_rows; ++r) {
                std::vector<ColdPick> one;
                for (const ColdPick& p : cache_picks) {
                    if (p.row == r) {
                        ColdPick cp = p;
                        cp.row = 0;
                        one.push_back(cp);
                    }
                }
                const auto off = static_cast<std::size_t>(r) * dim;
                k16->start(
                    layer,
                    std::span<const float>(x).subspan(off, dim),
                    1,
                    one,
                    std::span<float>(y_single).subspan(off, dim),
                    -1,
                    {});
                k16->wait();
            }
            CHECK(std::memcmp(y_single.data(), y_cache16.data(), y_single.size() * sizeof(float)) == 0);

            // 4. Default AVX-512 vs ggml AVX2 fallback: bit-for-bit identical
            std::vector<float> y_ggml(x.size(), 99.0F);
            {
                ForceGgmlGuard ggml(true);
                k16->start(layer, x, n_rows, cache_picks, y_ggml, -1, {});
                k16->wait();
            }
            CHECK(std::memcmp(y_ggml.data(), y_cache16.data(), y_ggml.size() * sizeof(float)) == 0);

            // 5. FP32 reference over ref_dequant.c: rel L2 <= 0.05
            const std::vector<double> y_ref = ref_ffn_fp32(gs, layer, shape, x, n_rows, cache_picks);
            CHECK(th::rel_l2(y_cache16.data(), y_ref.data(), y_ref.size()) <= 0.05);
        }
    }
}

}  // namespace
