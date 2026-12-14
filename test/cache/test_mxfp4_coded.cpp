// SPDX-License-Identifier: Apache-2.0

// Unit tests for on-the-fly block_mxfp4 -> Coded Form 1,088 B page conversion
// (011-PORTABLE-GGUF/PROMOTE-MXFP4).

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "cache/mxfp4_coded.hpp"
#include "coded.hpp"
#include "host/cpu_features.hpp"

using namespace ttiom::cache::detail;
using ttiom::host::detail::CpuFeatures;
using ttiom::host::detail::ScopedCpuFeatures;
using ttiom::test::devexp::decode_coded;

namespace {

std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

// Independent reference decoder for raw block_mxfp4 (docs/formats.md § Stacked Routed Expert tensors):
// byte 0 = E8M0 scale s (value 2^(s - 127)), byte 1 + j holds element j in low nibble and 16 + j in high nibble.
// Standard FP4 E2M1 magnitudes: {0, 0.5, 1, 1.5, 2, 3, 4, 6}, with -0 canonicalized to +0.
std::vector<float> decode_mxfp4(std::span<const std::byte> src, int rows, int cols) {
    static constexpr std::array<float, 8> kE2M1 = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
    const auto n = static_cast<std::size_t>(rows);
    const auto k = static_cast<std::size_t>(cols);
    const std::size_t blocks_per_row = k / 32;
    std::vector<float> out(n * k);
    for (std::size_t r = 0; r < n; ++r) {
        for (std::size_t b = 0; b < blocks_per_row; ++b) {
            const std::byte* blk = src.data() + (r * blocks_per_row + b) * kMxfp4BlockBytes;
            const int s = std::to_integer<int>(blk[0]);
            const int exp = s - 127;
            for (std::size_t j = 0; j < 16; ++j) {
                const auto packed = std::to_integer<unsigned>(blk[1 + j]);
                const unsigned lo = packed & 0x0FU;
                const unsigned hi = packed >> 4U;
                auto to_float = [&](unsigned nib) {
                    float v = std::ldexp(kE2M1[nib & 7U], exp);
                    if ((nib & 8U) != 0 && v != 0.0F) {
                        v = -v;
                    }
                    return v;
                };
                out[r * k + b * 32 + j] = to_float(lo);
                out[r * k + b * 32 + 16 + j] = to_float(hi);
            }
        }
    }
    return out;
}

std::vector<std::byte> random_mxfp4(int rows, int cols, std::uint64_t seed) {
    const auto n = static_cast<std::size_t>(rows);
    const auto k = static_cast<std::size_t>(cols);
    const std::size_t blocks = n * (k / 32);
    std::vector<std::byte> out(blocks * kMxfp4BlockBytes);
    std::uint64_t state = seed;
    for (std::size_t b = 0; b < blocks; ++b) {
        std::byte* blk = out.data() + b * kMxfp4BlockBytes;
        blk[0] = static_cast<std::byte>(kMinValidScale + (splitmix64(state) % (kMaxValidScale - kMinValidScale + 1)));
        const std::uint64_t w0 = splitmix64(state);
        const std::uint64_t w1 = splitmix64(state);
        for (std::size_t j = 0; j < 8; ++j) {
            blk[1 + j] = static_cast<std::byte>((w0 >> (8U * j)) & 0xFFU);
            blk[9 + j] = static_cast<std::byte>((w1 >> (8U * j)) & 0xFFU);
        }
    }
    return out;
}

bool has_avx512_converter() {
    const auto f = ttiom::host::detail::cpu_features();
    return f.avx512f && f.avx512bw && f.avx512vl;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("mxfp4_coded: random strips decode identically to raw block_mxfp4 and match scalar vs avx512") {
        const std::array<std::pair<int, int>, 4> shapes = {{{32, 64}, {64, 128}, {96, 192}, {128, 256}}};
        for (const auto& [rows, cols] : shapes) {
            const auto src = random_mxfp4(rows, cols, static_cast<std::uint64_t>(rows * 1009 + cols));
            std::vector<std::byte> dst_scalar(src.size());
            const auto err_s = mxfp4_strips_to_coded_scalar(src, dst_scalar, static_cast<std::size_t>(cols));
            REQUIRE(!err_s.has_value());

            const auto expected = decode_mxfp4(src, rows, cols);
            const auto actual = decode_coded(dst_scalar, rows, cols);
            REQUIRE(actual.data->size() == expected.size());
            for (std::size_t i = 0; i < expected.size(); ++i) {
                CHECK((*actual.data)[i] == expected[i]);
                CHECK(std::signbit((*actual.data)[i]) == std::signbit(expected[i]));
            }

            if (has_avx512_converter()) {
                std::vector<std::byte> dst_avx(src.size());
                const auto err_a = mxfp4_strips_to_coded_avx512(src, dst_avx, static_cast<std::size_t>(cols));
                REQUIRE(!err_a.has_value());
                CHECK(dst_avx == dst_scalar);
            }

            std::vector<std::byte> dst_dispatch(src.size());
            const auto err_d = mxfp4_strips_to_coded(src, dst_dispatch, static_cast<std::size_t>(cols));
            REQUIRE(!err_d.has_value());
            CHECK(dst_dispatch == dst_scalar);

            // Runtime fallback when AVX-512 is absent.
            CpuFeatures no_avx512{};
            ScopedCpuFeatures scope(no_avx512);
            std::vector<std::byte> dst_fallback(src.size());
            const auto err_f = mxfp4_strips_to_coded(src, dst_fallback, static_cast<std::size_t>(cols));
            REQUIRE(!err_f.has_value());
            CHECK(dst_fallback == dst_scalar);
        }
    }

    TEST_CASE("mxfp4_coded: DeepSeek matrix shapes [2304, 5120] and [5120, 2304] match bitwise") {
        const std::array<std::pair<int, int>, 2> shapes = {{{2304, 5120}, {5120, 2304}}};
        for (const auto& [rows, cols] : shapes) {
            const auto src = random_mxfp4(rows, cols, static_cast<std::uint64_t>(rows) * 31ULL + cols);
            REQUIRE(src.size() == 6266880);
            std::vector<std::byte> dst_scalar(src.size());
            REQUIRE(!mxfp4_strips_to_coded_scalar(src, dst_scalar, static_cast<std::size_t>(cols)).has_value());

            if (has_avx512_converter()) {
                std::vector<std::byte> dst_avx(src.size());
                REQUIRE(!mxfp4_strips_to_coded_avx512(src, dst_avx, static_cast<std::size_t>(cols)).has_value());
                CHECK(dst_avx == dst_scalar);
            }

            // Spot-check first and last strips through decode_coded against independent decode_mxfp4.
            const std::size_t strip = mxfp4_strip_bytes(static_cast<std::size_t>(cols));
            for (const std::size_t offset : {std::size_t{0}, src.size() - strip}) {
                const auto src_strip = std::span<const std::byte>(src).subspan(offset, strip);
                const auto dst_strip = std::span<const std::byte>(dst_scalar).subspan(offset, strip);
                const auto expected = decode_mxfp4(src_strip, 32, cols);
                const auto actual = decode_coded(dst_strip, 32, cols);
                CHECK(*actual.data == expected);
            }
        }
    }

    TEST_CASE("mxfp4_coded: nibble remap (5<->6, 13<->14, 8->0) and all-zero blocks") {
        constexpr int rows = 32;
        constexpr int cols = 64;
        std::vector<std::byte> src(mxfp4_strip_bytes(cols), std::byte{0});

        // Fill every block with valid scale 127 and all 16 nibble values in both low and high halves.
        for (std::size_t r = 0; r < 32; ++r) {
            for (std::size_t b = 0; b < 2; ++b) {
                std::byte* blk = src.data() + (r * 2 + b) * kMxfp4BlockBytes;
                blk[0] = std::byte{127};
                if (r == 0 && b == 0) {
                    // All-zero block (all nibbles 0).
                    continue;
                }
                for (std::size_t j = 0; j < 16; ++j) {
                    const auto lo = static_cast<unsigned>((j + r) & 0x0FU);
                    const auto hi = static_cast<unsigned>((15U - j + b) & 0x0FU);
                    blk[1 + j] = static_cast<std::byte>(lo | (hi << 4U));
                }
            }
        }

        std::vector<std::byte> dst_scalar(src.size());
        REQUIRE(!mxfp4_strips_to_coded_scalar(src, dst_scalar, cols).has_value());

        // Check no stored nibble equals 8 (-0 must be canonicalized to +0).
        for (std::size_t i = 0; i < kCodedPageBytes; ++i) {
            if (i >= 512 && i < 576) {
                CHECK(std::to_integer<unsigned>(dst_scalar[i]) == 128U);  // 127 + 1
                continue;
            }
            const auto byte = std::to_integer<unsigned>(dst_scalar[i]);
            CHECK((byte & 0x0FU) != 8U);
            CHECK((byte >> 4U) != 8U);
        }

        // Verify exact FP4 values via decode_coded (including +0 signbit on all-zero block and remapped 8->0).
        const auto expected = decode_mxfp4(src, rows, cols);
        const auto actual = decode_coded(dst_scalar, rows, cols);
        REQUIRE(actual.data->size() == expected.size());
        for (std::size_t i = 0; i < expected.size(); ++i) {
            CHECK((*actual.data)[i] == expected[i]);
            CHECK(std::signbit((*actual.data)[i]) == std::signbit(expected[i]));
        }

        if (has_avx512_converter()) {
            std::vector<std::byte> dst_avx(src.size());
            REQUIRE(!mxfp4_strips_to_coded_avx512(src, dst_avx, cols).has_value());
            CHECK(dst_avx == dst_scalar);
        }
    }

    TEST_CASE("mxfp4_coded: scale bounds accept 3 and 252, reject 0, 1, 2, 253, 254, 255") {
        constexpr int cols = 64;
        std::vector<std::byte> src(mxfp4_strip_bytes(cols), std::byte{0});
        auto set_all_scales = [&](std::uint8_t s) {
            for (std::size_t r = 0; r < 32; ++r) {
                for (std::size_t b = 0; b < 2; ++b) {
                    src[(r * 2 + b) * kMxfp4BlockBytes] = static_cast<std::byte>(s);
                }
            }
        };

        std::vector<std::byte> dst_s(src.size());
        std::vector<std::byte> dst_a(src.size());

        for (const std::uint8_t valid : {std::uint8_t{3}, std::uint8_t{252}}) {
            set_all_scales(valid);
            REQUIRE(!mxfp4_strips_to_coded_scalar(src, dst_s, cols).has_value());
            for (std::size_t i = 512; i < 576; ++i) {
                CHECK(std::to_integer<unsigned>(dst_s[i]) == static_cast<unsigned>(valid) + 1U);
            }
            if (has_avx512_converter()) {
                REQUIRE(!mxfp4_strips_to_coded_avx512(src, dst_a, cols).has_value());
                CHECK(dst_a == dst_s);
            }
        }

        for (const std::uint8_t bad :
             {std::uint8_t{0},
              std::uint8_t{1},
              std::uint8_t{2},
              std::uint8_t{253},
              std::uint8_t{254},
              std::uint8_t{255}}) {
            set_all_scales(127);
            const std::size_t bad_row = 19;
            const std::size_t bad_block = 1;
            src[(bad_row * 2 + bad_block) * kMxfp4BlockBytes] = static_cast<std::byte>(bad);

            const auto err_s = mxfp4_strips_to_coded_scalar(src, dst_s, cols);
            REQUIRE(err_s.has_value());
            CHECK(err_s->row == bad_row);
            CHECK(err_s->block == bad_block);
            CHECK(err_s->scale == bad);

            if (has_avx512_converter()) {
                const auto err_a = mxfp4_strips_to_coded_avx512(src, dst_a, cols);
                REQUIRE(err_a.has_value());
                CHECK(err_a->row == bad_row);
                CHECK(err_a->block == bad_block);
                CHECK(err_a->scale == bad);
            }
        }
    }

    TEST_CASE("mxfp4_coded: preconditions reject invalid cols or mismatched strip sizes") {
        std::vector<std::byte> buf(mxfp4_strip_bytes(64));
        std::vector<std::byte> small(16);
        CHECK_THROWS_AS(mxfp4_strips_to_coded(buf, buf, 0), std::invalid_argument);
        CHECK_THROWS_AS(mxfp4_strips_to_coded(buf, buf, 32), std::invalid_argument);
        CHECK_THROWS_AS(mxfp4_strips_to_coded(buf, small, 64), std::invalid_argument);
        CHECK_THROWS_AS(mxfp4_strips_to_coded(small, small, 64), std::invalid_argument);
        CHECK(!mxfp4_strips_to_coded({}, {}, 64).has_value());
    }
}
