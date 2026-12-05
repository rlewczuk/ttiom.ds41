// SPDX-License-Identifier: Apache-2.0

#include "bfp8.hpp"

#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace ttiom::test::devexp {
namespace {

constexpr std::size_t kPage = 1088;  // 64 exponent bytes, 1,024 sign-magnitude bytes

std::size_t page_count(int rows, int cols) {
    if (rows <= 0 || cols <= 0 || rows % 32 != 0 || cols % 32 != 0) {
        throw std::invalid_argument(
            "BFP8_b shape " + std::to_string(rows) + " x " + std::to_string(cols) +
            ": rows and cols must be positive multiples of 32");
    }
    return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) / 1024;
}

// splitmix64: the same stream on every standard library.
std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

}  // namespace

Matrix decode_bfp8_pages(std::span<const std::byte> pages, int rows, int cols) {
    const std::size_t npages = page_count(rows, cols);
    if (pages.size() != npages * kPage) {
        throw std::invalid_argument(
            "BFP8_b pages of " + std::to_string(rows) + " x " + std::to_string(cols) + ": " +
            std::to_string(pages.size()) + " bytes, expected " + std::to_string(npages * kPage));
    }
    const auto k = static_cast<std::size_t>(cols);
    const std::size_t ct = k / 32;
    auto w = std::make_shared<std::vector<float>>(static_cast<std::size_t>(rows) * k);
    for (std::size_t p = 0; p < npages; ++p) {
        const std::byte* page = pages.data() + p * kPage;
        const std::size_t tr = p / ct, tc = p % ct;
        for (std::size_t m = 0; m < 1024; ++m) {
            const std::size_t f = m / 256, fr = (m % 256) / 16, fc = m % 16;
            const std::size_t i = 16 * (f / 2) + fr, j = 16 * (f % 2) + fc;
            const auto byte = std::to_integer<unsigned>(page[64 + m]);
            const int e = std::to_integer<int>(page[16 * f + fr]);
            const float v = std::ldexp(static_cast<float>(byte & 0x7FU), e - 133);
            (*w)[(32 * tr + i) * k + 32 * tc + j] = (byte & 0x80U) != 0 ? -v : v;
        }
    }
    return Matrix{std::move(w), rows, cols};
}

std::vector<std::byte> make_bfp8_pages(int rows, int cols, std::uint64_t seed) {
    const std::size_t npages = page_count(rows, cols);
    std::vector<std::byte> out(npages * kPage);
    std::uint64_t state = seed;
    for (std::size_t p = 0; p < npages; ++p) {
        std::byte* page = out.data() + p * kPage;
        for (std::size_t row = 0; row < 64; ++row) {  // face row (f, fr) = row: exponent byte row, bytes 64 + 16 row
            page[row] = static_cast<std::byte>(117 + splitmix64(state) % 11);
            std::byte* mag = page + 64 + 16 * row;
            bool normal = false;
            while (!normal) {
                for (std::size_t c = 0; c < 16; ++c) {
                    unsigned b = splitmix64(state) % 255;  // 0-254 onto the bytes other than 0x80
                    b += b >= 0x80 ? 1 : 0;
                    mag[c] = static_cast<std::byte>(b);
                    normal = normal || (b & 0x7FU) >= 64;
                }
            }
        }
    }
    return out;
}

}  // namespace ttiom::test::devexp
