// SPDX-License-Identifier: Apache-2.0

// Host tests for dense::tilize_* against an independent element-by-element TILED_NFACES reference
// (docs/formats.md § Dense TILED_NFACES tile layout / python/src/ttiom/convert/tiles.py) and ds::column_pages.

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

#include "dense/dram_sharded.hpp"
#include "dense/tensor_helpers.hpp"
#include "dense/tilize.hpp"
#include "dense/weights.hpp"
#include "models/deepseek/dense/upload_rule.hpp"

namespace {

using ttiom::dense::kBf16TileBytes;
using ttiom::dense::kFp32TileBytes;
using ttiom::dense::split_bf16;
using ttiom::dense::tilize_kn_bf16;
using ttiom::dense::tilize_kn_f32;
using ttiom::dense::tilize_kn_f32_split_bf16;
using ttiom::dense::tilize_nk_bf16;
using ttiom::dense::tilize_nk_f32;
using ttiom::dense::tilize_nk_f32_to_bf16;
using ttiom::dense::tilize_wo_a_bf16;
using ttiom::dense::to_bf16;

// Independent reference: pack [B, R, C] row-major elements of type T into TILED_NFACES bytes
// using the exact formula from docs/formats.md / tiles.py.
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
                const std::uint32_t fr = i % 16U;
                const std::uint32_t fc = j % 16U;
                const std::size_t m = (std::size_t{256U} * f) + (std::size_t{16U} * fr) + fc;
                dst[(t * 1024U) + m] = mat[(((std::size_t{b} * R) + r) * C) + c];
            }
        }
    }
    std::vector<std::byte> out(dst.size() * sizeof(T));
    std::memcpy(out.data(), dst.data(), out.size());
    return out;
}

template <typename T>
std::span<const std::byte> as_bytes(const std::vector<T>& v) {
    return std::as_bytes(std::span<const T>(v));
}

std::vector<std::uint16_t> make_bf16_pattern(std::size_t n, std::uint32_t seed = 1) {
    std::vector<std::uint16_t> v(n);
    std::uint32_t s = seed;
    for (std::size_t i = 0; i < n; ++i) {
        s = (s * 1'664'525U) + 1'013'904'223U;
        // Finite normal bf16 bit patterns
        v[i] = static_cast<std::uint16_t>(0x0080U + ((s >> 16) % 32'507U));
    }
    return v;
}

std::vector<float> make_f32_pattern(std::size_t n, std::uint32_t seed = 7) {
    std::vector<float> v(n);
    std::uint32_t s = seed;
    for (std::size_t i = 0; i < n; ++i) {
        s = (s * 1'664'525U) + 1'013'904'223U;
        v[i] = (static_cast<float>(s >> 8) / 8'388'608.0f) - 1.0f;
    }
    return v;
}

}  // namespace

TEST_CASE("tilize_nk_f32 and tilize_nk_f32_to_bf16 match reference on 1-D and 2-D shapes") {
    for (const auto [R, C] :
         std::vector<std::pair<std::uint32_t, std::uint32_t>>{{1, 3}, {1, 24}, {1, 64}, {1, 100}, {4, 37}, {35, 70}}) {
        CAPTURE(R);
        CAPTURE(C);
        const auto src = make_f32_pattern(std::size_t{R} * C, R * 31U + C);

        std::vector<std::byte> got_f32;
        tilize_nk_f32(as_bytes(src), R, C, got_f32);
        CHECK(got_f32 == ref_tilize<float>(src, 1, R, C));

        std::vector<std::uint16_t> narrowed(src.size());
        for (std::size_t i = 0; i < src.size(); ++i) {
            narrowed[i] = to_bf16(src[i]);
        }
        std::vector<std::byte> got_bf16;
        tilize_nk_f32_to_bf16(as_bytes(src), R, C, got_bf16);
        CHECK(got_bf16 == ref_tilize<std::uint16_t>(narrowed, 1, R, C));
    }

    // Invalid size / zero dim rejected
    std::vector<std::byte> out;
    const std::vector<float> small(4, 1.0f);
    CHECK_THROWS_AS(tilize_nk_f32(as_bytes(small), 0, 4, out), std::invalid_argument);
    CHECK_THROWS_AS(tilize_nk_f32(as_bytes(small), 1, 5, out), std::invalid_argument);
    CHECK_THROWS_AS(tilize_nk_f32_to_bf16(as_bytes(small), 1, 5, out), std::invalid_argument);
}

TEST_CASE("tilize_nk_bf16 matches reference on odd and tile-aligned shapes") {
    for (const auto [R, C] :
         std::vector<std::pair<std::uint32_t, std::uint32_t>>{{1, 5}, {4, 512}, {35, 70}, {64, 96}}) {
        CAPTURE(R);
        CAPTURE(C);
        const auto src = make_bf16_pattern(std::size_t{R} * C, R * 17U + C);
        std::vector<std::byte> got;
        tilize_nk_bf16(as_bytes(src), R, C, got);
        CHECK(got == ref_tilize<std::uint16_t>(src, 1, R, C));
    }
}

TEST_CASE("tilize_kn_bf16 matches reference on odd, tile-aligned, padded, and multi-chunk shapes") {
    // Unpadded odd and tile-aligned
    for (const auto [K, N] :
         std::vector<std::pair<std::uint32_t, std::uint32_t>>{{37, 53}, {64, 96}, {1, 33}, {33, 1}}) {
        CAPTURE(K);
        CAPTURE(N);
        const auto src = make_bf16_pattern(std::size_t{N} * K, K * 13U + N);
        std::vector<std::uint16_t> transposed(std::size_t{K} * N);
        for (std::uint32_t n = 0; n < N; ++n) {
            for (std::uint32_t k = 0; k < K; ++k) {
                transposed[(std::size_t{k} * N) + n] = src[(std::size_t{n} * K) + k];
            }
        }
        std::vector<std::byte> got;
        tilize_kn_bf16(as_bytes(src), K, N, N, got);
        CHECK(got == ref_tilize<std::uint16_t>(transposed, 1, K, N));
    }

    // Width-sharded padded (like ffn.gate.weight: N=384 padded to 512 = 16 tiles)
    {
        constexpr std::uint32_t K = 64, N = 384, padded_n = 512;
        const auto src = make_bf16_pattern(std::size_t{N} * K, 42);
        std::vector<std::byte> full;
        tilize_kn_bf16(as_bytes(src), K, N, N, full);
        const auto want = ttiom::dense::ds::column_pages(full, kBf16TileBytes, K / 32, N / 32, 0, padded_n / 32);

        std::vector<std::byte> got;
        tilize_kn_bf16(as_bytes(src), K, N, padded_n, got);
        CHECK(got == want);
    }

    // Multi-chunk (8 chunks like head.weight with trailing padding, and 2 chunks like engram.wkv.weight)
    for (const auto [K, N, chunks, chunk_tiles] :
         std::vector<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>>{
             {64, 240, 8, 1},  // 8 chunks of 32 cols = 256 padded cols; last chunk has 16 valid cols + 16 zeros
             {64, 256, 2, 4},  // 2 exact chunks of 128 cols (engram.wkv-like)
         }) {
        CAPTURE(K);
        CAPTURE(N);
        CAPTURE(chunks);
        const auto src = make_bf16_pattern(std::size_t{N} * K, 99 + chunks);
        std::vector<std::byte> full;
        tilize_kn_bf16(as_bytes(src), K, N, N, full);
        const std::uint32_t k_tiles = (K + 31U) / 32U;
        const std::uint32_t n_tiles = (N + 31U) / 32U;
        const std::uint32_t chunk_cols = chunk_tiles * 32U;

        for (std::uint32_t c = 0; c < chunks; ++c) {
            CAPTURE(c);
            const std::uint32_t first_col = c * chunk_cols;
            const std::uint32_t valid = first_col >= N ? 0U : std::min(chunk_cols, N - first_col);
            const auto slice = as_bytes(src).subspan(
                std::size_t{first_col} * K * sizeof(std::uint16_t), std::size_t{valid} * K * sizeof(std::uint16_t));
            std::vector<std::byte> got;
            tilize_kn_bf16(slice, K, valid, chunk_cols, got);
            const auto want =
                ttiom::dense::ds::column_pages(full, kBf16TileBytes, k_tiles, n_tiles, c * chunk_tiles, chunk_tiles);
            CHECK(got == want);
        }
    }
}

TEST_CASE("tilize_wo_a_bf16 splits into [o_groups, K, N/o_groups] and rejects non-divisible N") {
    constexpr std::uint32_t K = 64, N = 256, G = 8;
    const auto src = make_bf16_pattern(std::size_t{N} * K, 77);
    const std::uint32_t ng = N / G;
    std::vector<std::uint16_t> ref_in(std::size_t{G} * K * ng);
    for (std::uint32_t g = 0; g < G; ++g) {
        for (std::uint32_t n = 0; n < ng; ++n) {
            for (std::uint32_t k = 0; k < K; ++k) {
                ref_in[(((std::size_t{g} * K) + k) * ng) + n] = src[(std::size_t{g * ng + n} * K) + k];
            }
        }
    }
    std::vector<std::byte> got;
    tilize_wo_a_bf16(as_bytes(src), K, N, G, got);
    CHECK(got == ref_tilize<std::uint16_t>(ref_in, G, K, ng));

    // Odd K and odd N/G
    {
        constexpr std::uint32_t odd_K = 35, odd_G = 3, odd_N = 3 * 20;
        const auto odd_src = make_bf16_pattern(std::size_t{odd_N} * odd_K, 88);
        std::vector<std::uint16_t> odd_ref(std::size_t{odd_G} * odd_K * 20);
        for (std::uint32_t g = 0; g < odd_G; ++g) {
            for (std::uint32_t n = 0; n < 20; ++n) {
                for (std::uint32_t k = 0; k < odd_K; ++k) {
                    odd_ref[(((std::size_t{g} * odd_K) + k) * 20) + n] = odd_src[(std::size_t{g * 20 + n} * odd_K) + k];
                }
            }
        }
        std::vector<std::byte> odd_got;
        tilize_wo_a_bf16(as_bytes(odd_src), odd_K, odd_N, odd_G, odd_got);
        CHECK(odd_got == ref_tilize<std::uint16_t>(odd_ref, odd_G, odd_K, 20));
    }

    CHECK_THROWS_AS(tilize_wo_a_bf16(as_bytes(src), K, N, 0, got), std::invalid_argument);
    CHECK_THROWS_AS(tilize_wo_a_bf16(as_bytes(src), K, N, 7, got), std::invalid_argument);
}

TEST_CASE("tilize_kn_f32_split_bf16 matches tilize_kn_f32 followed by split_bf16") {
    // Matches hc_attn_fn / hc_ffn_fn column count 24 (padded to 32)
    constexpr std::uint32_t K = 96, N = 24;
    const auto src = make_f32_pattern(std::size_t{N} * K, 123);

    std::vector<float> transposed(std::size_t{K} * N);
    for (std::uint32_t n = 0; n < N; ++n) {
        for (std::uint32_t k = 0; k < K; ++k) {
            transposed[(std::size_t{k} * N) + n] = src[(std::size_t{n} * K) + k];
        }
    }
    const auto want_f32_bytes = ref_tilize<float>(transposed, 1, K, N);

    std::vector<std::byte> got_f32;
    tilize_kn_f32(as_bytes(src), K, N, got_f32);
    CHECK(got_f32 == want_f32_bytes);

    std::vector<float> want_f32(want_f32_bytes.size() / sizeof(float));
    std::memcpy(want_f32.data(), want_f32_bytes.data(), want_f32_bytes.size());
    std::vector<std::uint16_t> want_hi(want_f32.size()), want_lo(want_f32.size());
    split_bf16(want_f32, want_hi, want_lo);

    std::vector<std::byte> got_hi, got_lo;
    tilize_kn_f32_split_bf16(as_bytes(src), K, N, got_hi, got_lo);
    REQUIRE(got_hi.size() == want_hi.size() * sizeof(std::uint16_t));
    REQUIRE(got_lo.size() == want_lo.size() * sizeof(std::uint16_t));
    CHECK(std::memcmp(got_hi.data(), want_hi.data(), got_hi.size()) == 0);
    CHECK(std::memcmp(got_lo.data(), want_lo.data(), got_lo.size()) == 0);
}

TEST_CASE("tilize parallel path (>= 4 MiB) matches independent reference bitwise") {
    // 1024 x 2560 BF16 = 5 MiB (> 4 MiB parallel threshold)
    constexpr std::uint32_t K = 1024, N = 2560;
    const auto src = make_bf16_pattern(std::size_t{N} * K, 31415);

    std::vector<std::byte> got_kn;
    tilize_kn_bf16(as_bytes(src), K, N, N, got_kn);
    std::vector<std::uint16_t> transposed(std::size_t{K} * N);
    for (std::uint32_t n = 0; n < N; ++n) {
        for (std::uint32_t k = 0; k < K; ++k) {
            transposed[(std::size_t{k} * N) + n] = src[(std::size_t{n} * K) + k];
        }
    }
    CHECK(got_kn == ref_tilize<std::uint16_t>(transposed, 1, K, N));

    std::vector<std::byte> got_nk;
    tilize_nk_bf16(as_bytes(src), N, K, got_nk);
    CHECK(got_nk == ref_tilize<std::uint16_t>(src, 1, N, K));
}

TEST_CASE("DeepSeek GGUF upload rule maps all 33 dense tensors and excludes non-dense tensors") {
    using ttiom::dense::Orientation;
    using ttiom::models::deepseek::gguf_name_for_internal;
    using ttiom::models::deepseek::gguf_upload_rule;
    using ttiom::models::deepseek::resolve_gguf_tensor;

    struct Case {
        const char* gguf;
        const char* internal;
        int layer;
        Orientation orient;
        ttnn::DataType dtype;
        int groups;
        bool split;
        bool in_weights;
    };
    constexpr auto BF16 = ttnn::DataType::BFLOAT16;
    constexpr auto FP32 = ttnn::DataType::FLOAT32;
    const std::vector<Case> all_33{
        // 2 top tensors
        {"output.weight", "head.weight", -1, Orientation::kn, BF16, 1, false, true},
        {"output_norm.weight", "norm.weight", -1, Orientation::nk, BF16, 1, false, true},
        // 28 per-layer Weights tensors
        {"blk.7.attn_norm.weight", "layers.7.attn_norm.weight", 7, Orientation::nk, BF16, 1, false, true},
        {"blk.7.attn_q_a_norm.weight", "layers.7.attn.q_norm.weight", 7, Orientation::nk, BF16, 1, false, true},
        {"blk.7.attn_kv_a_norm.weight", "layers.7.attn.kv_norm.weight", 7, Orientation::nk, BF16, 1, false, true},
        {"blk.7.attn_sinks.weight", "layers.7.attn.attn_sink", 7, Orientation::nk, FP32, 1, false, true},
        {"blk.7.attn_q_a.weight", "layers.7.attn.wq_a.weight", 7, Orientation::kn, BF16, 1, false, true},
        {"blk.7.attn_q_b.weight", "layers.7.attn.wq_b.weight", 7, Orientation::kn, BF16, 1, false, true},
        {"blk.7.attn_kv.weight", "layers.7.attn.wkv.weight", 7, Orientation::kn, BF16, 1, false, true},
        {"blk.7.attn_output_a.weight", "layers.7.attn.wo_a.weight", 7, Orientation::kn, BF16, 8, false, true},
        {"blk.7.attn_output_b.weight", "layers.7.attn.wo_b.weight", 7, Orientation::kn, BF16, 1, false, true},
        {"blk.7.ffn_norm.weight", "layers.7.ffn_norm.weight", 7, Orientation::nk, BF16, 1, false, true},
        {"blk.7.ffn_gate_inp.weight", "layers.7.ffn.gate.weight", 7, Orientation::kn, BF16, 1, false, true},
        {"blk.7.exp_probs_b.bias", "layers.7.ffn.gate.bias", 7, Orientation::nk, FP32, 1, false, true},
        {"blk.7.ffn_gate_shexp.weight",
         "layers.7.ffn.shared_experts.w1.weight",
         7,
         Orientation::kn,
         BF16,
         1,
         false,
         true},
        {"blk.7.ffn_up_shexp.weight",
         "layers.7.ffn.shared_experts.w3.weight",
         7,
         Orientation::kn,
         BF16,
         1,
         false,
         true},
        {"blk.7.ffn_down_shexp.weight",
         "layers.7.ffn.shared_experts.w2.weight",
         7,
         Orientation::kn,
         BF16,
         1,
         false,
         true},
        {"blk.7.hc_attn_base.weight", "layers.7.hc_attn_base", 7, Orientation::nk, FP32, 1, false, true},
        {"blk.7.hc_attn_fn.weight", "layers.7.hc_attn_fn", 7, Orientation::kn, BF16, 1, true, true},
        {"blk.7.hc_attn_scale.weight", "layers.7.hc_attn_scale", 7, Orientation::nk, FP32, 1, false, true},
        {"blk.7.hc_ffn_base.weight", "layers.7.hc_ffn_base", 7, Orientation::nk, FP32, 1, false, true},
        {"blk.7.hc_ffn_fn.weight", "layers.7.hc_ffn_fn", 7, Orientation::kn, BF16, 1, true, true},
        {"blk.7.hc_ffn_scale.weight", "layers.7.hc_ffn_scale", 7, Orientation::nk, FP32, 1, false, true},
        {"blk.2.attn_compressor_norm.weight",
         "layers.2.attn.compressor.norm.weight",
         2,
         Orientation::nk,
         BF16,
         1,
         false,
         true},
        {"blk.2.attn_compressor_gate.weight",
         "layers.2.attn.compressor.wgate.weight",
         2,
         Orientation::kn,
         BF16,
         1,
         false,
         true},
        {"blk.2.attn_compressor_kv.weight",
         "layers.2.attn.compressor.wkv.weight",
         2,
         Orientation::kn,
         BF16,
         1,
         false,
         true},
        {"blk.2.indexer.k_norm.weight",
         "layers.2.attn.indexer.k_norm.weight",
         2,
         Orientation::nk,
         BF16,
         1,
         false,
         true},
        {"blk.2.indexer.proj.weight",
         "layers.2.attn.indexer.weights_proj.weight",
         2,
         Orientation::kn,
         BF16,
         1,
         false,
         true},
        {"blk.2.indexer.attn_k.weight", "layers.2.attn.indexer.wk.weight", 2, Orientation::kn, BF16, 1, false, true},
        {"blk.2.indexer.attn_q_b.weight",
         "layers.2.attn.indexer.wq_b.weight",
         2,
         Orientation::kn,
         BF16,
         1,
         false,
         true},
        // 3 Engram dense tensors (hook-uploaded, excluded from Weights)
        {"blk.1.engram_wkv.weight", "layers.1.engram.wkv.weight", 1, Orientation::kn, BF16, 1, false, false},
        {"blk.1.engram_q.weight", "layers.1.engram.q_weight", 1, Orientation::nk, BF16, 1, false, false},
        {"blk.1.engram_k.weight", "layers.1.engram.k_weight", 1, Orientation::nk, BF16, 1, false, false},
    };
    REQUIRE(all_33.size() == 33);

    const auto upload = gguf_upload_rule(8);
    CHECK(upload.top == std::vector<std::string>{"head.weight", "norm.weight"});

    for (const auto& c : all_33) {
        CAPTURE(c.gguf);
        const auto got = resolve_gguf_tensor(c.gguf, 8);
        REQUIRE(got.has_value());
        CHECK(got->internal_name == c.internal);
        CHECK(got->layer == c.layer);
        CHECK(got->orientation == c.orient);
        CHECK(got->dtype == c.dtype);
        CHECK(got->groups == c.groups);
        CHECK(got->split_bf16 == c.split);
        CHECK(got->in_weights == c.in_weights);

        const auto inv = gguf_name_for_internal(c.internal);
        REQUIRE(inv.has_value());
        CHECK(*inv == c.gguf);

        const auto in_w = upload.resolve(c.gguf);
        CHECK(in_w.has_value() == c.in_weights);
    }

    // Exclusions: token_embd, routed experts, engram tables, unknown names, negative layer
    for (const char* excluded :
         {"token_embd.weight",
          "blk.0.ffn_gate_exps.weight",
          "blk.0.ffn_up_exps.weight",
          "blk.0.ffn_down_exps.weight",
          "blk.1.engram_embed.weight",
          "engram_token_map.weight",
          "engram_primes.weight",
          "blk.-1.attn_norm.weight",
          "blk.0.unknown.weight",
          "unknown.weight"}) {
        CAPTURE(excluded);
        CHECK(!resolve_gguf_tensor(excluded, 8).has_value());
        CHECK(!upload.resolve(excluded).has_value());
    }
    CHECK(!gguf_name_for_internal("embed.weight").has_value());
    CHECK(!gguf_name_for_internal("layers.0.ffn.experts.0.w1.weight").has_value());
}
