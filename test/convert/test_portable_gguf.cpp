// SPDX-License-Identifier: Apache-2.0

// Python -> C++ round-trip test: runs ttiom-convert build on a mini checkpoint (single-file and
// multi-shard) and verifies both outputs through ttiom::GgufSet and ttiom::Tokenizer.

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/tokenizer.hpp"

namespace {

const std::filesystem::path portable_dir{TTIOM_CONVERT_PORTABLE_DIR};

nlohmann::json read_expected() {
    std::ifstream f(portable_dir / "expected.json");
    REQUIRE(f.good());
    return nlohmann::json::parse(f);
}

// Independent C++ decoder for one ggml block_mxfp4 (17 bytes -> 32 float32 values).
std::array<float, 32> decode_mxfp4_block(const std::byte* block) {
    static constexpr std::array<float, 16> e2m1 = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, 0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    const std::uint8_t e = std::to_integer<std::uint8_t>(block[0]);
    REQUIRE(e != 0xFF);
    const float scale = std::ldexp(1.0f, static_cast<int>(e) - 127);
    std::array<float, 32> out{};
    for (std::size_t j = 0; j < 16; ++j) {
        const std::uint8_t b = std::to_integer<std::uint8_t>(block[1 + j]);
        const std::uint8_t lo = b & 0x0Fu;
        const std::uint8_t hi = (b >> 4) & 0x0Fu;
        CHECK(lo != 0x8u);
        CHECK(hi != 0x8u);
        out[j] = e2m1[lo] * scale;
        out[16 + j] = e2m1[hi] * scale;
    }
    return out;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("portable gguf: single-file opens in GgufSet and Tokenizer with exact dense, MXFP4, and Engram data") {
        const nlohmann::json exp = read_expected();
        const ttiom::GgufSet set(portable_dir / "single.gguf");

        CHECK(set.shard_count() == 1);
        CHECK(set.layers() == exp["layers"].get<int>());
        CHECK(set.experts() == exp["experts"].get<int>());
        CHECK(set.hidden_size() == exp["hidden"].get<std::uint64_t>());
        CHECK(set.intermediate_size() == exp["intermediate"].get<std::uint64_t>());

        const auto& meta = set.metadata();
        CHECK(meta.get<std::string>("general.architecture") == "deepseek41");
        CHECK(meta.get<std::uint32_t>("general.alignment") == 4096);
        CHECK_FALSE(meta.has("split.count"));
        CHECK_FALSE(meta.has("split.no"));
        CHECK(meta.get<std::uint32_t>("deepseek41.vocab_size") == exp["vocab_size"].get<std::uint32_t>());
        CHECK(
            meta.get<std::uint32_t>("deepseek41.attention.candidate_source_layer_id") ==
            exp["candidate_source_layer"].get<std::uint32_t>());
        CHECK(meta.get<bool>("deepseek41.engram.present"));
        for (const auto& k : meta.keys()) {
            CHECK_FALSE(k.starts_with("ttiom-"));
            CHECK(k.find("header_pad") == std::string::npos);
        }

        // Tokenizer loads cleanly from shard 0 metadata and round-trips text.
        const ttiom::Tokenizer tok(meta);
        CHECK(tok.vocab_size() == exp["vocab_size"].get<std::size_t>());
        CHECK(tok.bos() == 0);
        CHECK(tok.eos() == 1);
        const auto ids = tok.encode(" the THE");
        REQUIRE_FALSE(ids.empty());
        CHECK(tok.decode(ids) == " the THE");

        // Dense tensors: un-reshaped 2-D wo_a, row-major BF16 token_embd, F32 output_norm.
        const auto embd = set.find("token_embd.weight");
        REQUIRE(embd.has_value());
        CHECK(embd->info->type == ttiom::gguf::Type::BF16);
        CHECK(embd->info->ne == std::vector<std::uint64_t>{set.hidden_size(), exp["vocab_size"].get<std::uint64_t>()});

        const auto wo_a = set.find("blk.0.attn_output_a.weight");
        REQUIRE(wo_a.has_value());
        CHECK(wo_a->info->type == ttiom::gguf::Type::BF16);
        CHECK(wo_a->info->ne.size() == 2);

        const auto out_norm = set.find("output_norm.weight");
        REQUIRE(out_norm.has_value());
        CHECK(out_norm->info->type == ttiom::gguf::Type::F32);
        CHECK(out_norm->info->ne == std::vector<std::uint64_t>{set.hidden_size()});

        // Stacked MXFP4 expert slice decode matches checkpoint quant.dequant_fp4.
        CHECK(set.expert_type(0, ttiom::Matrix::gate) == ttiom::gguf::Type::MXFP4);
        const ttiom::FileRange slice = set.expert_slice(0, ttiom::Matrix::gate, 1);
        ttiom::io::AlignedBuffer buf(slice.size);
        const auto raw_slice = set.read(slice, buf);
        REQUIRE(raw_slice.size() == slice.size);
        const auto decoded = decode_mxfp4_block(raw_slice.data());
        const auto want_vals = exp["expert_0_1_gate_row0_first32"].get<std::vector<float>>();
        REQUIRE(want_vals.size() == 32);
        for (std::size_t i = 0; i < 32; ++i) {
            CHECK(decoded[i] == want_vals[i]);
        }

        // Engram unpadded 264-B rows and 4 hash-table tensors.
        const auto eng0 = set.find("blk.0.engram_embed.weight");
        REQUIRE(eng0.has_value());
        CHECK(eng0->info->type == ttiom::gguf::Type::I8);
        CHECK(eng0->info->ne == std::vector<std::uint64_t>{264, exp["engram_num_embeddings"][0].get<std::uint64_t>()});
        ttiom::io::AlignedBuffer eng_buf(264);
        const auto row0 = set.read(ttiom::FileRange{eng0->shard, eng0->info->offset, 264}, eng_buf);
        const auto want_row0 = exp["engram_layer0_row0_bytes"].get<std::vector<std::uint8_t>>();
        REQUIRE(want_row0.size() == 264);
        for (std::size_t i = 0; i < 264; ++i) {
            CHECK(std::to_integer<std::uint8_t>(row0[i]) == want_row0[i]);
        }

        for (const std::string& hname :
             {"engram_token_map.weight",
              "engram_primes.weight",
              "engram_offsets.weight",
              "engram_multipliers.weight"}) {
            CHECK(set.find(hname).has_value());
        }
    }

    TEST_CASE("portable gguf: multi-shard discovered from non-0 shard matches single-file payloads") {
        const nlohmann::json exp = read_expected();
        const ttiom::GgufSet single(portable_dir / "single.gguf");
        const std::filesystem::path last_shard = portable_dir / exp["multi_last_shard"].get<std::string>();
        const ttiom::GgufSet multi(last_shard);

        CHECK(multi.shard_count() == exp["multi_shard_count"].get<std::uint32_t>());
        CHECK(multi.shard_count() > 1);
        CHECK(multi.layers() == single.layers());
        CHECK(multi.experts() == single.experts());

        // Compare stacked MXFP4 slice bytes between single-file and multi-shard.
        const ttiom::FileRange s_slice = single.expert_slice(2, ttiom::Matrix::down, 3);
        const ttiom::FileRange m_slice = multi.expert_slice(2, ttiom::Matrix::down, 3);
        REQUIRE(s_slice.size == m_slice.size);
        ttiom::io::AlignedBuffer s_buf(s_slice.size);
        ttiom::io::AlignedBuffer m_buf(m_slice.size);
        const auto s_bytes = single.read(s_slice, s_buf);
        const auto m_bytes = multi.read(m_slice, m_buf);
        CHECK(std::memcmp(s_bytes.data(), m_bytes.data(), s_slice.size) == 0);

        // Compare Engram row table bytes between single-file and multi-shard.
        const auto s_eng = single.find("blk.1.engram_embed.weight");
        const auto m_eng = multi.find("blk.1.engram_embed.weight");
        REQUIRE(s_eng.has_value());
        REQUIRE(m_eng.has_value());
        REQUIRE(s_eng->info->size == m_eng->info->size);
        ttiom::io::AlignedBuffer se_buf(s_eng->info->size);
        ttiom::io::AlignedBuffer me_buf(m_eng->info->size);
        const auto se_bytes = single.read({s_eng->shard, s_eng->info->offset, s_eng->info->size}, se_buf);
        const auto me_bytes = multi.read({m_eng->shard, m_eng->info->offset, m_eng->info->size}, me_buf);
        CHECK(std::memcmp(se_bytes.data(), me_bytes.data(), s_eng->info->size) == 0);
    }
}
