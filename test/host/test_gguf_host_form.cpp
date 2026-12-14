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
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

#include "alloc_hook.hpp"
#include "gguf_writer.hpp"
#include "host/cpu_features.hpp"
#include "host/gguf_host_form.hpp"
#include "host/mxfp4_kernels.hpp"
#include "host_test.hpp"
#include "synthetic.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/host/quant_registry.hpp"
#include "ttiom/host/thread_pool.hpp"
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
               ("ttiom-gguf-hostform-" + std::string(name) + "-" + std::to_string(seq.fetch_add(1)));
        fs::remove_all(path);
        fs::create_directories(path);
    }
    ~TempDir() { fs::remove_all(path); }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

constexpr std::array<float, 16> kE2m1 = {
    0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F, -0.0F, -0.5F, -1.0F, -1.5F, -2.0F, -3.0F, -4.0F, -6.0F};

float e8m0_to_float(std::uint8_t e) { return e == 0 ? 0.0F : std::ldexp(1.0F, static_cast<int>(e) - 127); }

std::vector<std::byte> make_mxfp4_tensor(int experts, int n, int k, std::uint64_t seed) {
    th::Rng rng(seed);
    const std::size_t row_bytes = static_cast<std::size_t>(k / 32) * 17;
    std::vector<std::byte> buf(static_cast<std::size_t>(experts) * static_cast<std::size_t>(n) * row_bytes);
    for (int e = 0; e < experts; ++e) {
        for (int r = 0; r < n; ++r) {
            for (int b = 0; b < k / 32; ++b) {
                auto* blk = reinterpret_cast<std::uint8_t*>(
                    buf.data() + (static_cast<std::size_t>(e) * static_cast<std::size_t>(n) + r) * row_bytes +
                    static_cast<std::size_t>(b) * 17);
                blk[0] = static_cast<std::uint8_t>(118 + rng.below(6));
                for (int j = 0; j < 16; ++j) {
                    blk[1 + j] = static_cast<std::uint8_t>(rng.below(256));
                }
            }
        }
    }
    return buf;
}

float ref_mxfp4_dot(const std::byte* row, int k, const float* x) {
    double acc = 0.0;
    for (int b = 0; b < k / 32; ++b) {
        const auto* blk = reinterpret_cast<const std::uint8_t*>(row + static_cast<std::size_t>(b) * 17);
        const float s = e8m0_to_float(blk[0]);
        for (int j = 0; j < 16; ++j) {
            const std::uint8_t byte = blk[1 + j];
            acc += static_cast<double>(kE2m1[byte & 0x0FU] * s) * static_cast<double>(x[32 * b + j]);
            acc += static_cast<double>(kE2m1[byte >> 4U] * s) * static_cast<double>(x[32 * b + 16 + j]);
        }
    }
    return static_cast<float>(acc);
}

// Synthetic Q4_0 mock kernel: treats each 18-byte block (32 weights) as constant weight = (first_byte - 128) / 64.
// Uses Q8_0 activations (fp16 d * qs[j]) so we test mixed ActFormat dispatch (bf16_act_quant + q8_0).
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

void mock_q4_0_matmul(const QuantMatmulArgs& args) {
    const auto* base = static_cast<const std::uint8_t*>(args.weights);
    const int nb = args.n_k / 32;
    for (int r = 0; r < args.n_rows; ++r) {
        const auto* xq = static_cast<const std::byte*>(args.x[r]);
        for (int c = args.c0; c < args.c1; ++c) {
            const std::uint8_t* wrow = base + static_cast<std::size_t>(c) * args.row_bytes;
            float sum = 0.0F;
            for (int b = 0; b < nb; ++b) {
                const float w_val = (static_cast<float>(wrow[static_cast<std::size_t>(b) * 18]) - 128.0F) * 0.015625F;
                std::uint16_t d16 = 0;
                std::memcpy(&d16, xq + static_cast<std::size_t>(b) * 34, 2);
                const float d = fp16_to_fp32(d16);
                const auto* qs = reinterpret_cast<const std::int8_t*>(xq + static_cast<std::size_t>(b) * 34 + 2);
                int qsum = 0;
                for (int j = 0; j < 32; ++j) {
                    qsum += qs[j];
                }
                sum += w_val * d * static_cast<float>(qsum);
            }
            if (args.accumulate) {
                args.y[r][c - args.c0] += sum;
            } else {
                args.y[r][c - args.c0] = sum;
            }
        }
    }
}

const char* no_features_needed(const detail::CpuFeatures& /*f*/) { return nullptr; }

// Assembles contiguous [gate | up | down] record for (layer, expert) from GgufSet.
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

TEST_SUITE("gguf_hostform") {
    TEST_CASE("pure MXFP4 single-shard: slot_bytes, locate_slices, copies_feed_promotions, and kernel accuracy") {
        TempDir dir("pure-mxfp4");
        constexpr int layers = 2;
        constexpr int experts = 3;
        constexpr int dim = 128;
        constexpr int inter = 64;
        const moe::MoeShape shape{
            .layers = layers, .experts = experts, .k = 2, .dim = dim, .inter = inter, .swiglu_limit = 10.0F};

        const fs::path gguf_path = dir.path / "model.gguf";
        GgufWriter w;
        w.set_alignment(4096);
        w.add_string("general.architecture", "deepseek41");
        w.add_u32("deepseek41.block_count", layers);
        w.add_u32("deepseek41.expert_count", experts);
        w.add_u32("deepseek41.embedding_length", dim);
        w.add_u32("deepseek41.expert_feed_forward_length", inter);
        for (int l = 0; l < layers; ++l) {
            const std::string pfx = "blk." + std::to_string(l) + ".";
            w.add_tensor(
                pfx + "ffn_gate_exps.weight",
                gguf::Type::MXFP4,
                {dim, inter, experts},
                make_mxfp4_tensor(experts, inter, dim, 100 + 3 * l));
            w.add_tensor(
                pfx + "ffn_up_exps.weight",
                gguf::Type::MXFP4,
                {dim, inter, experts},
                make_mxfp4_tensor(experts, inter, dim, 101 + 3 * l));
            w.add_tensor(
                pfx + "ffn_down_exps.weight",
                gguf::Type::MXFP4,
                {inter, dim, experts},
                make_mxfp4_tensor(experts, dim, inter, 102 + 3 * l));
        }
        w.write(gguf_path);

        GgufSet gs(gguf_path);
        auto main_form = make_host_form(gs, shape, /*is_lossless_main=*/true);
        auto overlay_form = make_host_form(gs, shape, /*is_lossless_main=*/false);

        CHECK(main_form->copies_feed_promotions() == true);
        CHECK(overlay_form->copies_feed_promotions() == false);

        const std::uint64_t expected_payload = static_cast<std::uint64_t>(inter) * (dim / 32) * 17 * 2 +
                                               static_cast<std::uint64_t>(dim) * (inter / 32) * 17;
        const std::uint64_t expected_slot = (expected_payload + 4095) / 4096 * 4096;
        CHECK(main_form->slot_bytes(0, 0) == expected_slot);
        CHECK(main_form->slot_bytes(1, 2) == expected_slot);

        const auto main_slices = main_form->locate_slices(0, 1);
        const auto overlay_slices = overlay_form->locate_slices(0, 1);
        for (int m = 0; m < 3; ++m) {
            CHECK(reader::file_pack(main_slices[static_cast<std::size_t>(m)].file) == reader::Pack::coded);
            CHECK(reader::file_shard(main_slices[static_cast<std::size_t>(m)].file) == 0);
            CHECK(reader::file_pack(overlay_slices[static_cast<std::size_t>(m)].file) == reader::Pack::host);
            CHECK(reader::file_shard(overlay_slices[static_cast<std::size_t>(m)].file) == 0);
        }
        CHECK(main_form->scratch_bytes(8) > 0);
        CHECK(main_form->sweep_row_scratch() > 0);

        // Run kernel and compare against independent FP32 reference
        std::vector<std::vector<std::byte>> recs;
        for (int e = 0; e < experts; ++e) {
            recs.push_back(load_record(gs, 0, e));
        }
        constexpr int n_rows = 4;
        th::Rng rng(77);
        std::vector<float> x(static_cast<std::size_t>(n_rows) * dim);
        for (float& v : x) {
            v = static_cast<float>(rng.uniform(-0.1, 0.1));
        }
        std::vector<ColdPick> picks;
        for (int r = 0; r < n_rows; ++r) {
            picks.push_back({r, r % experts, 0.4F, 0, recs[static_cast<std::size_t>(r % experts)].data(), nullptr});
            picks.push_back(
                {r, (r + 1) % experts, 0.6F, 0, recs[static_cast<std::size_t>((r + 1) % experts)].data(), nullptr});
        }

        ThreadPool pool1(th::pool_options(1));
        ThreadPool pool4(th::pool_options(4));
        auto k1 = main_form->make_kernel(pool1, n_rows);
        auto k4 = main_form->make_kernel(pool4, n_rows);

        std::vector<float> y1(static_cast<std::size_t>(n_rows) * dim, 99.0F);
        std::vector<float> y4(static_cast<std::size_t>(n_rows) * dim, 99.0F);
        k1->start(0, x, n_rows, picks, y1, -1, {});
        k1->wait();
        k4->start(0, x, n_rows, picks, y4, -1, {});
        k4->wait();

        // Bit-for-bit determinism across thread counts
        CHECK(std::memcmp(y1.data(), y4.data(), y1.size() * sizeof(float)) == 0);

        // Compare against independent FP32 reference
        const std::size_t gate_bytes = static_cast<std::size_t>(inter) * (dim / 32) * 17;
        const std::size_t down_row_bytes = static_cast<std::size_t>(inter / 32) * 17;
        const std::size_t gate_row_bytes = static_cast<std::size_t>(dim / 32) * 17;
        std::vector<float> y_ref(static_cast<std::size_t>(n_rows) * dim, 0.0F);
        for (const ColdPick& p : picks) {
            const float* xr = x.data() + static_cast<std::size_t>(p.row) * dim;
            std::vector<std::byte> xq(act_bytes(ActFormat::bf16_act_quant, dim));
            quantize_act_row(ActFormat::bf16_act_quant, xr, dim, xq.data());
            std::vector<float> x_act(dim);
            detail::mxfp4::act_values(xq.data(), dim, x_act.data());

            std::vector<float> g(inter), u(inter), h(inter);
            for (int c = 0; c < inter; ++c) {
                g[static_cast<std::size_t>(c)] =
                    ref_mxfp4_dot(p.record + static_cast<std::size_t>(c) * gate_row_bytes, dim, x_act.data());
                u[static_cast<std::size_t>(c)] = ref_mxfp4_dot(
                    p.record + gate_bytes + static_cast<std::size_t>(c) * gate_row_bytes, dim, x_act.data());
            }
            for (int c = 0; c < inter; c += 32) {
                detail::mxfp4::h_block(g.data() + c, u.data() + c, p.weight, shape.swiglu_limit, h.data() + c);
            }
            std::vector<std::byte> hq(act_bytes(ActFormat::bf16_act_quant, inter));
            quantize_act_row(ActFormat::bf16_act_quant, h.data(), inter, hq.data());
            std::vector<float> h_act(inter);
            detail::mxfp4::act_values(hq.data(), inter, h_act.data());

            for (int c = 0; c < dim; ++c) {
                y_ref[static_cast<std::size_t>(p.row) * dim + static_cast<std::size_t>(c)] += ref_mxfp4_dot(
                    p.record + 2 * gate_bytes + static_cast<std::size_t>(c) * down_row_bytes, inter, h_act.data());
            }
        }
        double num = 0.0, den = 0.0;
        for (std::size_t i = 0; i < y1.size(); ++i) {
            const double d = static_cast<double>(y1[i]) - static_cast<double>(y_ref[i]);
            num += d * d;
            den += static_cast<double>(y_ref[i]) * static_cast<double>(y_ref[i]);
        }
        CHECK(std::sqrt(num / std::max(den, 1e-30)) <= 1e-3);
    }

    TEST_CASE("multi-shard GGUF encodes reader::file_id(pack, shard) per slice") {
        TempDir dir("multi-shard");
        constexpr int layers = 1;
        constexpr int experts = 2;
        constexpr int dim = 64;
        constexpr int inter = 64;
        const moe::MoeShape shape{
            .layers = layers, .experts = experts, .k = 1, .dim = dim, .inter = inter, .swiglu_limit = 10.0F};

        const fs::path s0 = dir.path / "m-00001-of-00002.gguf";
        const fs::path s1 = dir.path / "m-00002-of-00002.gguf";
        {
            GgufWriter w;
            w.set_alignment(4096);
            w.add_string("general.architecture", "deepseek41");
            w.add_u32("deepseek41.block_count", layers);
            w.add_u32("deepseek41.expert_count", experts);
            w.add_u32("deepseek41.embedding_length", dim);
            w.add_u32("deepseek41.expert_feed_forward_length", inter);
            w.add_u16("split.no", 0);
            w.add_u16("split.count", 2);
            w.add_i32("split.tensors.count", 3);
            w.add_tensor("blk.0.ffn_gate_exps.weight", gguf::Type::MXFP4, {dim, inter, experts});
            w.add_tensor("blk.0.ffn_up_exps.weight", gguf::Type::MXFP4, {dim, inter, experts});
            w.write(s0);
        }
        {
            GgufWriter w;
            w.set_alignment(4096);
            w.add_u16("split.no", 1);
            w.add_u16("split.count", 2);
            w.add_i32("split.tensors.count", 3);
            w.add_tensor("blk.0.ffn_down_exps.weight", gguf::Type::MXFP4, {inter, dim, experts});
            w.write(s1);
        }

        GgufSet gs(s0);
        auto form = make_host_form(gs, shape, /*is_lossless_main=*/true);
        const auto slices = form->locate_slices(0, 1);
        CHECK(slices[0].file == reader::file_id(reader::Pack::coded, 0));
        CHECK(slices[1].file == reader::file_id(reader::Pack::coded, 0));
        CHECK(slices[2].file == reader::file_id(reader::Pack::coded, 1));
    }

    TEST_CASE("mixed per-layer/per-matrix types via QuantRegistry mock kernel") {
        ScopedRegistration guard(QuantKernel{
            .type = gguf::Type::Q4_0,
            .act_format = ActFormat::q8_0,
            .col_block = 16,
            .min_k_multiple = 32,
            .workspace_bytes = 64,
            .missing_cpu_feature = &no_features_needed,
            .matmul_rows = &mock_q4_0_matmul,
        });

        TempDir dir("mixed-types");
        constexpr int layers = 2;
        constexpr int experts = 2;
        constexpr int dim = 64;
        constexpr int inter = 64;
        const moe::MoeShape shape{
            .layers = layers, .experts = experts, .k = 1, .dim = dim, .inter = inter, .swiglu_limit = 10.0F};

        // Layer 0: gate=Q4_0, up=MXFP4, down=Q4_0 (tests mixed ActFormat within one layer + baseline SwiGLU)
        // Layer 1: all MXFP4
        const fs::path gguf_path = dir.path / "mixed.gguf";
        GgufWriter w;
        w.set_alignment(32);
        w.add_string("general.architecture", "deepseek41");
        w.add_u32("deepseek41.block_count", layers);
        w.add_u32("deepseek41.expert_count", experts);
        w.add_u32("deepseek41.embedding_length", dim);
        w.add_u32("deepseek41.expert_feed_forward_length", inter);

        std::vector<std::byte> q4_gate(static_cast<std::size_t>(experts) * inter * (dim / 32) * 18, std::byte{160});
        std::vector<std::byte> q4_down(static_cast<std::size_t>(experts) * dim * (inter / 32) * 18, std::byte{144});
        w.add_tensor("blk.0.ffn_gate_exps.weight", gguf::Type::Q4_0, {dim, inter, experts}, q4_gate);
        w.add_tensor(
            "blk.0.ffn_up_exps.weight",
            gguf::Type::MXFP4,
            {dim, inter, experts},
            make_mxfp4_tensor(experts, inter, dim, 5));
        w.add_tensor("blk.0.ffn_down_exps.weight", gguf::Type::Q4_0, {inter, dim, experts}, q4_down);

        w.add_tensor(
            "blk.1.ffn_gate_exps.weight",
            gguf::Type::MXFP4,
            {dim, inter, experts},
            make_mxfp4_tensor(experts, inter, dim, 6));
        w.add_tensor(
            "blk.1.ffn_up_exps.weight",
            gguf::Type::MXFP4,
            {dim, inter, experts},
            make_mxfp4_tensor(experts, inter, dim, 7));
        w.add_tensor(
            "blk.1.ffn_down_exps.weight",
            gguf::Type::MXFP4,
            {inter, dim, experts},
            make_mxfp4_tensor(experts, dim, inter, 8));
        w.write(gguf_path);

        GgufSet gs(gguf_path);
        // Even with is_lossless_main=true, mixed types => copies_feed_promotions() must be false!
        auto form = make_host_form(gs, shape, /*is_lossless_main=*/true);
        CHECK(form->copies_feed_promotions() == false);

        const std::uint64_t l0_payload = static_cast<std::uint64_t>(inter) * (dim / 32) * 18 +
                                         static_cast<std::uint64_t>(inter) * (dim / 32) * 17 +
                                         static_cast<std::uint64_t>(dim) * (inter / 32) * 18;
        const std::uint64_t l1_payload = static_cast<std::uint64_t>(inter) * (dim / 32) * 17 * 2 +
                                         static_cast<std::uint64_t>(dim) * (inter / 32) * 17;
        CHECK(form->slot_bytes(0, 0) == (l0_payload + 4095) / 4096 * 4096);
        CHECK(form->slot_bytes(1, 0) == (l1_payload + 4095) / 4096 * 4096);

        // Execute both layer 0 (mixed Q4_0 + MXFP4) and layer 1 (all MXFP4) on the same kernel
        ThreadPool pool(th::pool_options(2));
        auto kern = form->make_kernel(pool, 2);
        std::vector<float> x(2 * dim, 0.5F);

        auto rec0 = load_record(gs, 0, 0);
        std::vector<ColdPick> picks0 = {{0, 0, 1.0F, 0, rec0.data(), nullptr}};
        std::vector<float> y0(2 * dim, -1.0F);
        kern->start(0, x, 2, picks0, y0, -1, {});
        kern->wait();
        // Row 1 had no picks => zeroed; row 0 had finite non-zero output
        for (int c = 0; c < dim; ++c) {
            CHECK(std::isfinite(y0[static_cast<std::size_t>(c)]));
            CHECK(y0[static_cast<std::size_t>(dim + c)] == 0.0F);
        }

        auto rec1 = load_record(gs, 1, 1);
        std::vector<ColdPick> picks1 = {{1, 1, 0.5F, 0, rec1.data(), nullptr}};
        std::vector<float> y1(2 * dim, -1.0F);
        kern->start(1, x, 2, picks1, y1, -1, {});
        kern->wait();
        for (int c = 0; c < dim; ++c) {
            CHECK(y1[static_cast<std::size_t>(c)] == 0.0F);
            CHECK(std::isfinite(y1[static_cast<std::size_t>(dim + c)]));
        }
    }

    TEST_CASE("fail-fast on unregistered type, mismatched shape, or missing CPU feature") {
        TempDir dir("fail-fast");
        constexpr int dim = 64;
        constexpr int inter = 64;

        // 1. Unregistered type (F16 is never registered as a Cold Expert quant kernel)
        {
            const fs::path p = dir.path / "unreg.gguf";
            GgufWriter w;
            w.set_alignment(4096);
            w.add_string("general.architecture", "deepseek41");
            w.add_u32("deepseek41.block_count", 1);
            w.add_u32("deepseek41.expert_count", 1);
            w.add_u32("deepseek41.embedding_length", dim);
            w.add_u32("deepseek41.expert_feed_forward_length", inter);
            w.add_tensor("blk.0.ffn_gate_exps.weight", gguf::Type::F16, {dim, inter, 1});
            w.add_tensor("blk.0.ffn_up_exps.weight", gguf::Type::MXFP4, {dim, inter, 1});
            w.add_tensor("blk.0.ffn_down_exps.weight", gguf::Type::MXFP4, {inter, dim, 1});
            w.write(p);

            GgufSet gs(p);
            const moe::MoeShape shape{
                .layers = 1, .experts = 1, .k = 1, .dim = dim, .inter = inter, .swiglu_limit = 10.0F};
            try {
                (void)make_host_form(gs, shape, false);
                FAIL("expected std::runtime_error for unregistered F16");
            } catch (const std::runtime_error& e) {
                CHECK(std::string(e.what()).find("F16") != std::string::npos);
            }
        }

        // 2. Mismatched shape and missing CPU feature on valid MXFP4 GGUF
        {
            const fs::path p = dir.path / "valid.gguf";
            GgufWriter w;
            w.set_alignment(4096);
            w.add_string("general.architecture", "deepseek41");
            w.add_u32("deepseek41.block_count", 1);
            w.add_u32("deepseek41.expert_count", 1);
            w.add_u32("deepseek41.embedding_length", dim);
            w.add_u32("deepseek41.expert_feed_forward_length", inter);
            w.add_tensor("blk.0.ffn_gate_exps.weight", gguf::Type::MXFP4, {dim, inter, 1});
            w.add_tensor("blk.0.ffn_up_exps.weight", gguf::Type::MXFP4, {dim, inter, 1});
            w.add_tensor("blk.0.ffn_down_exps.weight", gguf::Type::MXFP4, {inter, dim, 1});
            w.write(p);

            GgufSet gs(p);
            const moe::MoeShape bad_dim{
                .layers = 1, .experts = 1, .k = 1, .dim = dim * 2, .inter = inter, .swiglu_limit = 10.0F};
            CHECK_THROWS_AS(make_host_form(gs, bad_dim, true), std::invalid_argument);
            const moe::MoeShape bad_inter{
                .layers = 1, .experts = 1, .k = 1, .dim = dim, .inter = inter * 2, .swiglu_limit = 10.0F};
            CHECK_THROWS_AS(make_host_form(gs, bad_inter, true), std::invalid_argument);

            detail::CpuFeatures no_bf16 = detail::detect_cpu_features();
            no_bf16.avx512bf16 = false;
            detail::ScopedCpuFeatures guard(no_bf16);
            const moe::MoeShape ok_shape{
                .layers = 1, .experts = 1, .k = 1, .dim = dim, .inter = inter, .swiglu_limit = 10.0F};
            CHECK_THROWS_AS(make_host_form(gs, ok_shape, true), std::runtime_error);
        }
    }

    TEST_CASE("make_gguf_kernel supports mixed per-layer types and gguf_uniform_scratch_bytes bounds allocation") {
        ScopedRegistration guard(QuantKernel{
            .type = gguf::Type::Q4_0,
            .act_format = ActFormat::q8_0,
            .col_block = 16,
            .min_k_multiple = 32,
            .workspace_bytes = 64,
            .missing_cpu_feature = &no_features_needed,
            .matmul_rows = &mock_q4_0_matmul,
        });

        constexpr int dim = 64;
        constexpr int inter = 64;
        const moe::MoeShape shape{.layers = 2, .experts = 2, .k = 1, .dim = dim, .inter = inter, .swiglu_limit = 10.0F};
        const std::array<std::array<gguf::Type, 3>, 2> layer_types = {{
            {gguf::Type::Q4_0, gguf::Type::MXFP4, gguf::Type::Q4_0},
            {gguf::Type::MXFP4, gguf::Type::MXFP4, gguf::Type::MXFP4},
        }};

        ThreadPool pool(th::pool_options(2));
        auto kern = detail::make_gguf_kernel(layer_types, shape, pool, 2);

        // Wrong layer_types length must be refused.
        CHECK_THROWS_AS(
            detail::make_gguf_kernel(std::span(layer_types).first(1), shape, pool, 2), std::invalid_argument);

        // Run layer 0 (mixed) and layer 1 (all MXFP4) with contiguous synthetic records.
        std::vector<std::byte> rec0;
        const std::size_t q4_slice = static_cast<std::size_t>(inter) * (dim / 32) * 18;
        rec0.insert(rec0.end(), q4_slice, std::byte{160});
        const auto mx_up = make_mxfp4_tensor(1, inter, dim, 11);
        rec0.insert(rec0.end(), mx_up.begin(), mx_up.end());
        rec0.insert(rec0.end(), q4_slice, std::byte{144});

        std::vector<std::byte> rec1;
        for (int m = 0; m < 3; ++m) {
            const auto s = make_mxfp4_tensor(1, (m == 2 ? dim : inter), (m == 2 ? inter : dim), 20 + m);
            rec1.insert(rec1.end(), s.begin(), s.end());
        }

        std::vector<float> x(2 * dim, 0.25F);
        std::vector<float> y(2 * dim, -1.0F);
        std::vector<ColdPick> p0 = {{0, 0, 1.0F, 0, rec0.data(), nullptr}};
        kern->start(0, x, 2, p0, y, -1, {});
        kern->wait();
        for (int c = 0; c < dim; ++c) {
            CHECK(std::isfinite(y[static_cast<std::size_t>(c)]));
            CHECK(y[static_cast<std::size_t>(dim + c)] == 0.0F);
        }

        std::vector<ColdPick> p1 = {{1, 1, 0.5F, 0, rec1.data(), nullptr}};
        kern->start(1, x, 2, p1, y, -1, {});
        kern->wait();
        for (int c = 0; c < dim; ++c) {
            CHECK(y[static_cast<std::size_t>(c)] == 0.0F);
            CHECK(std::isfinite(y[static_cast<std::size_t>(dim + c)]));
        }

        // gguf_uniform_scratch_bytes must bound actual allocation on 16 workers and be tight at R=2048.
        const moe::MoeShape bench_shape{
            .layers = 2, .experts = 16, .k = 6, .dim = 5120, .inter = 2304, .swiglu_limit = 10.0F};
        ThreadPool pool16(th::pool_options(16));
        const std::size_t budget = detail::gguf_uniform_scratch_bytes(gguf::Type::MXFP4, bench_shape, 2048);
        th::start_counting_allocations();
        auto k16 = detail::make_uniform_gguf_kernel(gguf::Type::MXFP4, bench_shape, pool16, 2048);
        th::stop_counting_allocations();
        const std::size_t got = th::allocated_bytes();
        CHECK(got <= budget);
        CHECK(static_cast<double>(got) >= 0.95 * static_cast<double>(budget));
    }
}

}  // namespace
