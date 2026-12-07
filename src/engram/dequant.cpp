// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "ttiom/engram/policy.hpp"

namespace ttiom::engram {

namespace {

constexpr std::size_t kBlock = 32;  // values per E8M0 scale

// Every E4M3fn code: 1 sign, 4 exponent (bias 7), 3 mantissa bits; S.1111.111 is NaN, there is no infinity.
const std::array<float, 256>& e4m3_table() {
    static const std::array<float, 256> table = [] {
        std::array<float, 256> t{};
        for (unsigned c = 0; c < 256; ++c) {
            const unsigned e = (c >> 3) & 15, m = c & 7;
            float v = std::ldexp(e ? 1.0f + static_cast<float>(m) / 8 : static_cast<float>(m) / 8, e ? int(e) - 7 : -6);
            if ((c & 0x7F) == 0x7F) {
                v = std::numeric_limits<float>::quiet_NaN();
            }
            t[c] = c & 0x80 ? -v : v;
        }
        return t;
    }();
    return table;
}

// E8M0 e: 2^(e - 127), exact (e = 0 is a subnormal fp32); 255 is NaN.
const std::array<float, 256>& e8m0_table() {
    static const std::array<float, 256> table = [] {
        std::array<float, 256> t{};
        for (int e = 0; e < 256; ++e) {
            t[e] = e == 255 ? std::numeric_limits<float>::quiet_NaN() : std::ldexp(1.0f, e - 127);
        }
        return t;
    }();
    return table;
}

// fp32 → bf16, round to nearest even; NaN stays a (quiet) NaN, which the plain carry could turn into infinity.
bfloat16 bf16_rne(float v) {
    const auto u = std::bit_cast<std::uint32_t>(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return std::bit_cast<bfloat16>(static_cast<std::uint16_t>((u >> 16) | 0x0040u));
    }
    return std::bit_cast<bfloat16>(static_cast<std::uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16));
}

// IEEE fp16 bits → fp32, exact: subnormals, ±0, infinities and NaNs included.
float fp16_to_fp32(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const std::uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    if (e == 0) {
        const float v = std::ldexp(static_cast<float>(m), -24);  // m · 2^-24, exact
        return sign ? -v : v;
    }
    if (e == 31) {
        return std::bit_cast<float>(sign | 0x7F800000u | (m << 13));
    }
    return std::bit_cast<float>(sign | ((e + 112) << 23) | (m << 13));
}

}  // namespace

void dequantize_q8_0(std::span<const std::byte> row, std::span<bfloat16> out) {
    constexpr std::size_t block_bytes = 2 + kBlock;
    const std::size_t n = out.size();
    if (n % kBlock != 0 || row.size() != n / kBlock * block_bytes) {
        throw std::invalid_argument(
            "dequantize_q8_0: " + std::to_string(row.size()) + " B into " + std::to_string(n) +
            " values, not a multiple of 32 values in blocks of 34 B");
    }
    for (std::size_t b = 0; b < n / kBlock; ++b) {
        const std::byte* block = row.data() + b * block_bytes;
        const float d = fp16_to_fp32(
            static_cast<std::uint16_t>(std::to_integer<unsigned>(block[0]) | std::to_integer<unsigned>(block[1]) << 8));
        for (std::size_t i = 0; i < kBlock; ++i) {
            const auto q = static_cast<std::int8_t>(std::to_integer<std::uint8_t>(block[2 + i]));
            out[b * kBlock + i] = bf16_rne(static_cast<float>(q) * d);
        }
    }
}

void dequantize_e4m3(std::span<const std::byte> row, std::span<bfloat16> out) {
    const std::size_t n = out.size();
    if (n % kBlock != 0 || row.size() != n + n / kBlock) {
        throw std::invalid_argument(
            "dequantize_e4m3: " + std::to_string(row.size()) + " B into " + std::to_string(n) +
            " values, not a multiple of 32 values with one scale per 32");
    }
    const auto& values = e4m3_table();
    const auto& scales = e8m0_table();
    for (std::size_t b = 0; b < n / kBlock; ++b) {
        const float scale = scales[std::to_integer<unsigned>(row[n + b])];
        for (std::size_t i = b * kBlock; i < (b + 1) * kBlock; ++i) {
            out[i] = bf16_rne(values[std::to_integer<unsigned>(row[i])] * scale);
        }
    }
}

}  // namespace ttiom::engram
