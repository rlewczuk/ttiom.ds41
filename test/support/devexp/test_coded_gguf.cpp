// SPDX-License-Identifier: Apache-2.0

// host_devexp_coded_gguf: tests decode_coded_experts(const ttiom::GgufSet&, ...).

#include <doctest/doctest.h>
#include <unistd.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "coded.hpp"
#include "gguf_writer.hpp"
#include "ttiom/loader/gguf_set.hpp"

using ttiom::GgufSet;
using ttiom::test::GgufWriter;
using ttiom::test::devexp::decode_coded_experts;

namespace {

struct TempDir {
    std::filesystem::path path;

    explicit TempDir(std::string_view tag) {
        const char* fast = std::getenv("TTIOM_TEST_TMP_DIR");
        const std::filesystem::path base =
            (fast != nullptr && fast[0] != '\0') ? std::filesystem::path(fast) : std::filesystem::temp_directory_path();
        static std::uint64_t seq = 0;
        const std::string name =
            "devexp-coded-" + std::to_string(::getpid()) + "-" + std::to_string(++seq) + "-" + std::string(tag);
        path = base / name;
        std::filesystem::create_directories(path);
    }

    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

// Build one 17-byte MXFP4 block from an E8M0 scale byte and 32 4-bit nibbles (lo = 0..15, hi = 16..31).
std::array<std::byte, 17> make_mxfp4_block(std::uint8_t scale, const std::array<std::uint8_t, 32>& nibbles) {
    std::array<std::byte, 17> out{};
    out[0] = static_cast<std::byte>(scale);
    for (std::size_t j = 0; j < 16; ++j) {
        out[1 + j] = static_cast<std::byte>((nibbles[j] & 0x0FU) | ((nibbles[16 + j] & 0x0FU) << 4U));
    }
    return out;
}

std::vector<std::byte> repeat_blocks(
    std::uint64_t rows, std::uint64_t cols, std::uint64_t experts, const std::array<std::byte, 17>& block) {
    const std::uint64_t n_blocks = (rows * cols / 32) * experts;
    std::vector<std::byte> out(n_blocks * 17);
    for (std::uint64_t b = 0; b < n_blocks; ++b) {
        std::copy(block.begin(), block.end(), out.begin() + static_cast<std::ptrdiff_t>(b * 17));
    }
    return out;
}

}  // namespace

TEST_CASE("decode_coded_experts(GgufSet) decodes exact OCP E2M1 values, -0 as +0, and e == 0 as 0") {
    TempDir tmp("exact");
    const std::uint64_t dim = 64;
    const std::uint64_t inter = 32;
    const std::uint64_t experts = 3;

    // All 16 nibbles twice: 0..15 for indices 0..15, then 15..0 for indices 16..31.
    // Includes 0x8 (-0 -> must decode to +0.0F) and unswapped 3.0 (nibble 5) / 4.0 (nibble 6).
    std::array<std::uint8_t, 32> nibs{};
    for (std::size_t i = 0; i < 16; ++i) {
        nibs[i] = static_cast<std::uint8_t>(i);
        nibs[16 + i] = static_cast<std::uint8_t>(15 - i);
    }

    // gate: scale = 128 (2^1 = 2.0), up: scale = 127 (2^0 = 1.0), down: scale = 0 (all zeros).
    const auto gate_blk_e0 = make_mxfp4_block(128, nibs);
    const auto gate_blk_e1 = make_mxfp4_block(126, nibs);  // 2^-1 = 0.5
    const auto up_blk = make_mxfp4_block(127, nibs);
    const auto down_blk = make_mxfp4_block(0, nibs);

    // Distinct data per expert in gate.
    const std::uint64_t gate_slice_blocks = (inter * dim) / 32;
    std::vector<std::byte> gate_bytes(experts * gate_slice_blocks * 17);
    for (std::uint64_t e = 0; e < experts; ++e) {
        const auto& blk = (e == 1) ? gate_blk_e1 : gate_blk_e0;
        for (std::uint64_t b = 0; b < gate_slice_blocks; ++b) {
            const std::size_t off = static_cast<std::size_t>((e * gate_slice_blocks + b) * 17);
            std::copy(blk.begin(), blk.end(), gate_bytes.begin() + static_cast<std::ptrdiff_t>(off));
        }
    }

    GgufWriter w;
    w.set_alignment(4096);
    w.add_string("general.architecture", "deepseek41");
    w.add_u32("deepseek41.block_count", 1);
    w.add_u32("deepseek41.expert_count", static_cast<std::uint32_t>(experts));
    w.add_u32("deepseek41.embedding_length", static_cast<std::uint32_t>(dim));
    w.add_u32("deepseek41.expert_feed_forward_length", static_cast<std::uint32_t>(inter));
    w.add_tensor("blk.0.ffn_gate_exps.weight", ttiom::gguf::Type::MXFP4, {dim, inter, experts}, gate_bytes);
    w.add_tensor(
        "blk.0.ffn_up_exps.weight",
        ttiom::gguf::Type::MXFP4,
        {dim, inter, experts},
        repeat_blocks(inter, dim, experts, up_blk));
    w.add_tensor(
        "blk.0.ffn_down_exps.weight",
        ttiom::gguf::Type::MXFP4,
        {inter, dim, experts},
        repeat_blocks(dim, inter, experts, down_blk));

    const auto path = tmp.path / "model.gguf";
    w.write(path);

    const GgufSet model(path);
    const std::array<int, 2> wanted = {0, 1};
    const auto decoded = decode_coded_experts(model, 0, wanted);
    REQUIRE(decoded.size() == 2);

    static constexpr std::array<float, 16> kE2M1 = {
        0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F, 0.0F, -0.5F, -1.0F, -1.5F, -2.0F, -3.0F, -4.0F, -6.0F};

    // Expert 0 gate: [inter, dim], scale = 2.0.
    const auto& e0 = decoded.at(0);
    CHECK(e0.gate.rows == static_cast<int>(inter));
    CHECK(e0.gate.cols == static_cast<int>(dim));
    CHECK(e0.up.rows == static_cast<int>(inter));
    CHECK(e0.up.cols == static_cast<int>(dim));
    CHECK(e0.down.rows == static_cast<int>(dim));
    CHECK(e0.down.cols == static_cast<int>(inter));

    for (std::size_t i = 0; i < 32; ++i) {
        const float expected = kE2M1[nibs[i]] * 2.0F;
        CHECK(e0.gate.row(0)[i] == expected);
        if (nibs[i] == 8) {
            CHECK_FALSE(std::signbit(e0.gate.row(0)[i]));  // -0 decoded as +0
        }
        CHECK(e0.up.row(0)[i] == kE2M1[nibs[i]]);
        CHECK(e0.down.row(0)[i] == 0.0F);
        CHECK_FALSE(std::signbit(e0.down.row(0)[i]));
    }

    // Expert 1 gate: scale = 0.5.
    const auto& e1 = decoded.at(1);
    for (std::size_t i = 0; i < 32; ++i) {
        CHECK(e1.gate.row(0)[i] == kE2M1[nibs[i]] * 0.5F);
    }
}

TEST_CASE("decode_coded_experts(GgufSet) rejects non-MXFP4 expert tensors") {
    TempDir tmp("non-mxfp4");
    GgufWriter w;
    w.set_alignment(4096);
    w.add_string("general.architecture", "deepseek41");
    w.add_u32("deepseek41.block_count", 1);
    w.add_u32("deepseek41.expert_count", 1);
    w.add_u32("deepseek41.embedding_length", 256);
    w.add_u32("deepseek41.expert_feed_forward_length", 256);
    w.add_tensor("blk.0.ffn_gate_exps.weight", ttiom::gguf::Type::IQ2_XS, {256, 256, 1});
    w.add_tensor("blk.0.ffn_up_exps.weight", ttiom::gguf::Type::IQ2_XS, {256, 256, 1});
    w.add_tensor("blk.0.ffn_down_exps.weight", ttiom::gguf::Type::IQ2_XS, {256, 256, 1});

    const auto path = tmp.path / "iq2.gguf";
    w.write(path);

    const GgufSet model(path);
    const std::array<int, 1> wanted = {0};
    CHECK_THROWS_AS((void)decode_coded_experts(model, 0, wanted), std::invalid_argument);
}
