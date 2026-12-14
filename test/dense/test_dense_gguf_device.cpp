// SPDX-License-Identifier: Apache-2.0

// Device bitwise test: builds a synthetic GgufSet (covering interleaved nk F32/F32->BF16/BF16, interleaved kn BF16,
// width-sharded unpadded and padded, multi-chunk head.weight (8 chunks) and engram.wkv.weight (2 chunks),
// height-sharded and interleaved wo_a, and split_bf16 hc_attn_fn), uploads via dense::Weights / dense::upload_sharded
// / dense::upload_gguf_tensor, and verifies raw device buffer pages bitwise against independent host expectations.

#include <doctest/doctest.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

#include "dense/dram_sharded.hpp"
#include "dense/tensor_helpers.hpp"
#include "dense/tilize.hpp"
#include "dense/weights.hpp"
#include "device_fixture.hpp"
#include "gguf_writer.hpp"
#include "models/deepseek/dense/dram_sharded_table.hpp"
#include "models/deepseek/dense/upload_rule.hpp"
#include "ttiom/loader/gguf_set.hpp"

namespace {

namespace fs = std::filesystem;
namespace ds = ttiom::dense::ds;
using ttiom::GgufSet;
using ttiom::dense::Weights;
using ttiom::models::deepseek::gguf_upload_rule;
using ttiom::models::deepseek::kDramShardedTable;
using ttiom::models::deepseek::resolve_gguf_tensor;
using ttiom::test::GgufWriter;
using ttiom::test::dense::device;

struct TempDir {
    fs::path path;
    TempDir() {
        const char* env = std::getenv("TTIOM_TEST_TMP_DIR");
        const fs::path base = (env != nullptr && *env != '\0') ? fs::path(env) : fs::path("/dev/shm");
        path = base / ("ttiom-dense-gguf-dev-" + std::to_string(::getpid()));
        fs::create_directories(path);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

std::vector<std::byte> raw_device_bytes(const ttnn::Tensor& t) {
    std::vector<std::byte> bytes(t.tensor_spec().compute_packed_buffer_size_bytes());
    ttnn::copy_to_host(t.device()->mesh_command_queue(0), t, bytes.data());
    return bytes;
}

void check_tensor_pages(
    const ttnn::Tensor& got,
    ttnn::DataType want_dtype,
    const ttnn::Shape& want_shape,
    const tt::tt_metal::MemoryConfig& want_mc,
    std::span<const std::byte> want_bytes,
    const std::string& label) {
    CAPTURE(label);
    CHECK(got.dtype() == want_dtype);
    CHECK(got.layout() == ttnn::Layout::TILE);
    CHECK(got.logical_shape() == want_shape);
    CHECK(got.memory_config() == want_mc);
    const auto got_bytes = raw_device_bytes(got);
    REQUIRE(got_bytes.size() == want_bytes.size());
    CHECK(std::memcmp(got_bytes.data(), want_bytes.data(), want_bytes.size()) == 0);
}

template <typename T>
std::vector<std::byte> to_bytes(const std::vector<T>& v) {
    std::vector<std::byte> out(v.size() * sizeof(T));
    std::memcpy(out.data(), v.data(), out.size());
    return out;
}

std::vector<std::uint16_t> make_bf16(std::size_t n, std::uint32_t seed) {
    std::vector<std::uint16_t> v(n);
    std::uint32_t s = seed;
    for (std::size_t i = 0; i < n; ++i) {
        s = (s * 1'664'525U) + 1'013'904'223U;
        v[i] = static_cast<std::uint16_t>(0x0080U + ((s >> 16) % 32'507U));
    }
    return v;
}

std::vector<float> make_f32(std::size_t n, std::uint32_t seed) {
    std::vector<float> v(n);
    std::uint32_t s = seed;
    for (std::size_t i = 0; i < n; ++i) {
        s = (s * 1'664'525U) + 1'013'904'223U;
        v[i] = (static_cast<float>(s >> 8) / 8'388'608.0f) - 1.0f;
    }
    return v;
}

// Independent element-by-element TILED_NFACES packer.
template <typename T>
std::vector<std::byte> ref_tilize(std::span<const T> mat, std::uint32_t B, std::uint32_t R, std::uint32_t C) {
    const std::uint32_t rt = (R + 31U) / 32U;
    const std::uint32_t ct = (C + 31U) / 32U;
    const std::size_t tiles_per_b = std::size_t{rt} * ct;
    std::vector<T> dst(std::size_t{B} * tiles_per_b * 1024U, T{});
    for (std::uint32_t b = 0; b < B; ++b) {
        for (std::uint32_t r = 0; r < R; ++r) {
            for (std::uint32_t c = 0; c < C; ++c) {
                const std::size_t t = (std::size_t{b} * tiles_per_b) + (std::size_t{r / 32U} * ct) + (c / 32U);
                const std::uint32_t i = r % 32U;
                const std::uint32_t j = c % 32U;
                const std::uint32_t f = (2U * (i / 16U)) + (j / 16U);
                const std::size_t m = (std::size_t{256U} * f) + (std::size_t{16U} * (i % 16U)) + (j % 16U);
                dst[(t * 1024U) + m] = mat[(((std::size_t{b} * R) + r) * C) + c];
            }
        }
    }
    return to_bytes(dst);
}

template <typename T>
std::vector<T> transpose_2d(const std::vector<T>& src, std::uint32_t N, std::uint32_t K) {
    std::vector<T> out(std::size_t{K} * N);
    for (std::uint32_t n = 0; n < N; ++n) {
        for (std::uint32_t k = 0; k < K; ++k) {
            out[(std::size_t{k} * N) + n] = src[(std::size_t{n} * K) + k];
        }
    }
    return out;
}

}  // namespace

TEST_CASE("GgufSet Weights, upload_sharded, and upload_gguf_tensor match host reference pages bitwise on Blackhole") {
    TempDir tmp;
    constexpr std::uint32_t kDim = 256;
    constexpr std::uint32_t kInter = 32;
    const ds::Device facts = ds::device_facts(device());
    const tt::tt_metal::MemoryConfig kInterleaved{};

    GgufWriter gw;
    gw.set_alignment(4096);
    gw.add_string("general.architecture", "deepseek41");
    gw.add_u32("deepseek41.block_count", 2);
    gw.add_u32("deepseek41.expert_count", 1);
    gw.add_u32("deepseek41.embedding_length", kDim);
    gw.add_u32("deepseek41.expert_feed_forward_length", kInter);
    // Minimal stacked routed experts required by GgufSet validation (not uploaded by Weights)
    for (int l = 0; l < 2; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        gw.add_tensor(p + "ffn_gate_exps.weight", ttiom::gguf::Type::MXFP4, {kDim, kInter, 1});
        gw.add_tensor(p + "ffn_up_exps.weight", ttiom::gguf::Type::MXFP4, {kDim, kInter, 1});
        gw.add_tensor(p + "ffn_down_exps.weight", ttiom::gguf::Type::MXFP4, {kInter, kDim, 1});
    }

    // 1. Interleaved nk F32->BF16 norm (top: output_norm.weight -> norm.weight)
    std::vector<std::byte> want_norm;
    {
        const auto f32 = make_f32(kDim, 10);
        gw.add_tensor("output_norm.weight", ttiom::gguf::Type::F32, {kDim}, to_bytes(f32));
        std::vector<std::uint16_t> bf16(kDim);
        for (std::size_t i = 0; i < kDim; ++i) {
            bf16[i] = ttiom::dense::to_bf16(f32[i]);
        }
        want_norm = ref_tilize<std::uint16_t>(bf16, 1, 1, kDim);
    }

    // 2. Interleaved nk F32 (blk.0.attn_sinks.weight -> layers.0.attn.attn_sink, 1-D [64])
    std::vector<std::byte> want_sink;
    {
        const auto f32 = make_f32(64, 20);
        gw.add_tensor("blk.0.attn_sinks.weight", ttiom::gguf::Type::F32, {64}, to_bytes(f32));
        want_sink = ref_tilize<float>(f32, 1, 1, 64);
    }

    // 3. Interleaved kn BF16 (blk.0.indexer.attn_k.weight -> layers.0.attn.indexer.wk.weight, [256, 128])
    std::vector<std::byte> want_wk;
    {
        constexpr std::uint32_t K = 256, N = 128;
        const auto bf16 = make_bf16(std::size_t{N} * K, 30);
        gw.add_tensor("blk.0.indexer.attn_k.weight", ttiom::gguf::Type::BF16, {K, N}, to_bytes(bf16));
        const auto t = transpose_2d(bf16, N, K);
        want_wk = ref_tilize<std::uint16_t>(t, 1, K, N);
    }

    // 4. Width-sharded unpadded (blk.0.attn_q_a.weight -> layers.0.attn.wq_a.weight, [256, 256], readers=1)
    std::vector<std::byte> want_wq_a;
    const ds::Plan wq_a_plan = ds::plan(*ds::entry(kDramShardedTable, "attn.wq_a.weight"), 256, 256, facts);
    {
        constexpr std::uint32_t K = 256, N = 256;
        const auto bf16 = make_bf16(std::size_t{N} * K, 40);
        gw.add_tensor("blk.0.attn_q_a.weight", ttiom::gguf::Type::BF16, {K, N}, to_bytes(bf16));
        const auto t = transpose_2d(bf16, N, K);
        want_wq_a = ref_tilize<std::uint16_t>(t, 1, K, N);
    }

    // 5. Width-sharded padded (blk.0.ffn_gate_inp.weight -> layers.0.ffn.gate.weight, [256, 384] -> padded to 512)
    std::vector<std::byte> want_gate;
    const ds::Plan gate_plan = ds::plan(*ds::entry(kDramShardedTable, "ffn.gate.weight"), 256, 384, facts);
    {
        constexpr std::uint32_t K = 256, N = 384;
        const auto bf16 = make_bf16(std::size_t{N} * K, 50);
        gw.add_tensor("blk.0.ffn_gate_inp.weight", ttiom::gguf::Type::BF16, {K, N}, to_bytes(bf16));
        const auto t = transpose_2d(bf16, N, K);
        const auto tiled = ref_tilize<std::uint16_t>(t, 1, K, N);
        want_gate = ds::column_pages(tiled, ttiom::dense::kBf16TileBytes, K / 32U, N / 32U, 0, gate_plan.chunk_tiles);
    }

    // 6. Multi-chunk head.weight (output.weight -> head.weight, 8 chunks; N=544 exercises full, partial, and zero
    // chunks)
    std::vector<std::byte> head_tiled;
    const ds::Plan head_plan = ds::plan(*ds::entry(kDramShardedTable, "head.weight"), 256, 544, facts);
    {
        constexpr std::uint32_t K = 256, N = 544;
        const auto bf16 = make_bf16(std::size_t{N} * K, 60);
        gw.add_tensor("output.weight", ttiom::gguf::Type::BF16, {K, N}, to_bytes(bf16));
        const auto t = transpose_2d(bf16, N, K);
        head_tiled = ref_tilize<std::uint16_t>(t, 1, K, N);
    }

    // 7. Height-sharded wo_a (blk.0.attn_output_a.weight -> layers.0.attn.wo_a.weight, o_groups=8, [8, 256, 64])
    std::vector<std::byte> want_wo_a;
    std::vector<std::uint16_t> wo_a_raw;
    const ds::BatchedPlan wo_a_plan = ds::plan_batched(8, 256, 64, facts);
    {
        constexpr std::uint32_t K = 256, N = 512, G = 8, ng = N / G;
        wo_a_raw = make_bf16(std::size_t{N} * K, 70);
        gw.add_tensor("blk.0.attn_output_a.weight", ttiom::gguf::Type::BF16, {K, N}, to_bytes(wo_a_raw));
        std::vector<std::uint16_t> grouped(std::size_t{G} * K * ng);
        for (std::uint32_t g = 0; g < G; ++g) {
            for (std::uint32_t n = 0; n < ng; ++n) {
                for (std::uint32_t k = 0; k < K; ++k) {
                    grouped[(((std::size_t{g} * K) + k) * ng) + n] = wo_a_raw[(std::size_t{g * ng + n} * K) + k];
                }
            }
        }
        want_wo_a = ref_tilize<std::uint16_t>(grouped, G, K, ng);
    }

    // 8. split_bf16 (blk.0.hc_attn_fn.weight -> layers.0.hc_attn_fn.{hi,lo}, F32 [256, 24])
    std::vector<std::byte> want_hc_hi;
    std::vector<std::byte> want_hc_lo;
    {
        constexpr std::uint32_t K = 256, N = 24;
        const auto f32 = make_f32(std::size_t{N} * K, 80);
        gw.add_tensor("blk.0.hc_attn_fn.weight", ttiom::gguf::Type::F32, {K, N}, to_bytes(f32));
        const auto t = transpose_2d(f32, N, K);
        std::vector<std::uint16_t> hi(t.size());
        std::vector<std::uint16_t> lo(t.size());
        ttiom::dense::split_bf16(t, hi, lo);
        want_hc_hi = ref_tilize<std::uint16_t>(hi, 1, K, N);
        want_hc_lo = ref_tilize<std::uint16_t>(lo, 1, K, N);
    }

    // 9. Engram tensors (excluded from Weights; uploaded via upload_sharded and upload_gguf_tensor)
    std::vector<std::byte> wkv_tiled;
    const ds::Plan wkv_plan = ds::plan(*ds::entry(kDramShardedTable, "engram.wkv.weight"), 256, 1024, facts);
    {
        // Multi-chunk engram.wkv.weight (2 chunks of 16 tiles = 512 cols each)
        constexpr std::uint32_t K = 256, N = 1024;
        const auto bf16 = make_bf16(std::size_t{N} * K, 90);
        gw.add_tensor("blk.1.engram_wkv.weight", ttiom::gguf::Type::BF16, {K, N}, to_bytes(bf16));
        const auto t = transpose_2d(bf16, N, K);
        wkv_tiled = ref_tilize<std::uint16_t>(t, 1, K, N);
    }
    std::vector<std::byte> want_engram_q;
    {
        // Interleaved nk BF16 engram.q_weight ([4, 256])
        constexpr std::uint32_t R = 4, C = 256;
        const auto bf16 = make_bf16(std::size_t{R} * C, 100);
        gw.add_tensor("blk.1.engram_q.weight", ttiom::gguf::Type::BF16, {C, R}, to_bytes(bf16));
        want_engram_q = ref_tilize<std::uint16_t>(bf16, 1, R, C);
    }

    const fs::path gguf_path = tmp.path / "synthetic.gguf";
    gw.write(gguf_path);

    const GgufSet gguf(gguf_path);

    // Upload via Weights (layer 0 + top)
    const Weights w_gguf(device(), gguf, kDramShardedTable, gguf_upload_rule(8), std::vector<int>{0}, true);

    CHECK(w_gguf.size() == 9);  // 2 top (norm.weight, head.weight) + 7 layer-0 (incl. hc_attn_fn.{hi,lo})
    CHECK(w_gguf.has_layer(0));
    CHECK(!w_gguf.has_layer(1));
    CHECK(w_gguf.has_top());

    check_tensor_pages(
        w_gguf.top("norm.weight"),
        ttnn::DataType::BFLOAT16,
        ttnn::Shape({1, kDim}),
        kInterleaved,
        want_norm,
        "norm.weight");

    const auto g_head = w_gguf.top_chunks("head.weight");
    REQUIRE(g_head.size() == 8);
    const auto head_mc = ds::weight_memory_config(head_plan, device());
    for (std::size_t c = 0; c < g_head.size(); ++c) {
        const auto want_chunk = ds::column_pages(
            head_tiled,
            ttiom::dense::kBf16TileBytes,
            256 / 32U,
            544 / 32U,
            static_cast<std::uint32_t>(c) * head_plan.chunk_tiles,
            head_plan.chunk_tiles);
        check_tensor_pages(
            g_head[c],
            ttnn::DataType::BFLOAT16,
            ttnn::Shape({256, head_plan.chunk_tiles * 32U}),
            head_mc,
            want_chunk,
            "head.weight chunk " + std::to_string(c));
    }

    check_tensor_pages(
        w_gguf.at(0, "attn.attn_sink"),
        ttnn::DataType::FLOAT32,
        ttnn::Shape({1, 64}),
        kInterleaved,
        want_sink,
        "attn.attn_sink");
    check_tensor_pages(
        w_gguf.at(0, "attn.indexer.wk.weight"),
        ttnn::DataType::BFLOAT16,
        ttnn::Shape({256, 128}),
        kInterleaved,
        want_wk,
        "attn.indexer.wk.weight");
    check_tensor_pages(
        w_gguf.at(0, "attn.wq_a.weight"),
        ttnn::DataType::BFLOAT16,
        ttnn::Shape({256, 256}),
        ds::weight_memory_config(wq_a_plan, device()),
        want_wq_a,
        "attn.wq_a.weight");
    check_tensor_pages(
        w_gguf.at(0, "ffn.gate.weight"),
        ttnn::DataType::BFLOAT16,
        ttnn::Shape({256, gate_plan.chunk_tiles * 32U}),
        ds::weight_memory_config(gate_plan, device()),
        want_gate,
        "ffn.gate.weight");
    check_tensor_pages(
        w_gguf.at(0, "attn.wo_a.weight"),
        ttnn::DataType::BFLOAT16,
        ttnn::Shape({8, 256, 64}),
        ds::batched_weight_memory_config(wo_a_plan, device()),
        want_wo_a,
        "attn.wo_a.weight");
    check_tensor_pages(
        w_gguf.at(0, "hc_attn_fn.hi"),
        ttnn::DataType::BFLOAT16,
        ttnn::Shape({256, 24}),
        kInterleaved,
        want_hc_hi,
        "hc_attn_fn.hi");
    check_tensor_pages(
        w_gguf.at(0, "hc_attn_fn.lo"),
        ttnn::DataType::BFLOAT16,
        ttnn::Shape({256, 24}),
        kInterleaved,
        want_hc_lo,
        "hc_attn_fn.lo");

    // Interleaved wo_a fallback when o_groups does not divide banks (o_groups = 4 on 8-bank Blackhole)
    {
        const Weights w_interleaved(device(), gguf, kDramShardedTable, gguf_upload_rule(4), std::vector<int>{0}, false);
        const ttnn::Tensor& wo_a = w_interleaved.at(0, "attn.wo_a.weight");
        constexpr std::uint32_t K = 256, N = 512, G = 4, ng = N / G;
        std::vector<std::uint16_t> grouped(std::size_t{G} * K * ng);
        for (std::uint32_t g = 0; g < G; ++g) {
            for (std::uint32_t n = 0; n < ng; ++n) {
                for (std::uint32_t k = 0; k < K; ++k) {
                    grouped[(((std::size_t{g} * K) + k) * ng) + n] = wo_a_raw[(std::size_t{g * ng + n} * K) + k];
                }
            }
        }
        check_tensor_pages(
            wo_a,
            ttnn::DataType::BFLOAT16,
            ttnn::Shape({4, 256, 128}),
            kInterleaved,
            ref_tilize<std::uint16_t>(grouped, G, K, ng),
            "attn.wo_a.weight interleaved");
    }

    // upload_sharded: engram.wkv.weight (2 chunks)
    {
        const auto rule = resolve_gguf_tensor("blk.1.engram_wkv.weight", 8);
        REQUIRE(rule.has_value());
        const auto g_wkv =
            ttiom::dense::upload_sharded(device(), gguf, kDramShardedTable, "blk.1.engram_wkv.weight", *rule);
        REQUIRE(g_wkv.size() == 2);
        const auto wkv_mc = ds::weight_memory_config(wkv_plan, device());
        for (std::size_t c = 0; c < g_wkv.size(); ++c) {
            const auto want_chunk = ds::column_pages(
                wkv_tiled,
                ttiom::dense::kBf16TileBytes,
                256 / 32U,
                1024 / 32U,
                static_cast<std::uint32_t>(c) * wkv_plan.chunk_tiles,
                wkv_plan.chunk_tiles);
            check_tensor_pages(
                g_wkv[c],
                ttnn::DataType::BFLOAT16,
                ttnn::Shape({256, wkv_plan.chunk_tiles * 32U}),
                wkv_mc,
                want_chunk,
                "engram.wkv.weight chunk " + std::to_string(c));
        }
    }

    // upload_gguf_tensor: engram.q_weight (2-D nk BF16)
    {
        const auto rule = resolve_gguf_tensor("blk.1.engram_q.weight", 8);
        REQUIRE(rule.has_value());
        const auto g_q = ttiom::dense::upload_gguf_tensor(device(), gguf, "blk.1.engram_q.weight", *rule);
        check_tensor_pages(
            g_q, ttnn::DataType::BFLOAT16, ttnn::Shape({4, 256}), kInterleaved, want_engram_q, "engram.q_weight");
    }

    // Error paths: missing tensor, non-table tensor in upload_sharded
    {
        const auto q_rule = resolve_gguf_tensor("blk.1.engram_q.weight", 8);
        REQUIRE(q_rule.has_value());
        CHECK_THROWS_AS(
            ttiom::dense::upload_gguf_tensor(device(), gguf, "blk.99.missing.weight", *q_rule), std::out_of_range);
        CHECK_THROWS_AS(
            ttiom::dense::upload_sharded(device(), gguf, kDramShardedTable, "blk.1.engram_q.weight", *q_rule),
            std::invalid_argument);
    }
}
