// SPDX-License-Identifier: Apache-2.0

#include "mxfp4_coded.hpp"

#include <array>
#include <stdexcept>
#include <string>

#include "host/cpu_features.hpp"

namespace ttiom::cache::detail {

std::optional<Mxfp4ScaleError> mxfp4_strips_to_coded_scalar(
    std::span<const std::byte> src, std::span<std::byte> dst, std::size_t cols) {
    // Nibble remap (docs/formats.md § Coded Form): 5 <-> 6, 13 <-> 14, 8 (-0) -> 0 (+0).
    static constexpr std::array<std::uint8_t, 16> kRemap = {0, 1, 2, 3, 4, 6, 5, 7, 0, 9, 10, 11, 12, 14, 13, 15};

    const std::size_t blocks_per_row = cols / kMxfp4BlockElems;
    const std::size_t row_bytes = blocks_per_row * kMxfp4BlockBytes;
    const std::size_t pages_per_strip = cols / 64;
    const std::size_t strip_bytes = mxfp4_strip_bytes(cols);
    const std::size_t strips = src.size() / strip_bytes;

    for (std::size_t strip = 0; strip < strips; ++strip) {
        const auto* strip_src = reinterpret_cast<const std::uint8_t*>(src.data() + strip * strip_bytes);
        auto* strip_dst = reinterpret_cast<std::uint8_t*>(dst.data() + strip * strip_bytes);
        for (std::size_t p = 0; p < pages_per_strip; ++p) {
            std::uint8_t* page = strip_dst + p * kCodedPageBytes;
            for (std::size_t half = 0; half < 2; ++half) {
                const std::size_t tc = 2 * p + half;
                std::uint8_t* codes = page + (half != 0 ? 576 : 0);
                std::uint8_t* exps = page + (half != 0 ? 544 : 512);
                const std::uint8_t* col_src = strip_src + tc * kMxfp4BlockBytes;
                for (std::size_t i = 0; i < kStripRows; ++i) {
                    const std::uint8_t* blk = col_src + i * row_bytes;
                    const std::uint8_t s = blk[0];
                    if (static_cast<std::uint8_t>(s - kMinValidScale) > kMaxValidScale - kMinValidScale) {
                        return Mxfp4ScaleError{strip * kStripRows + i, tc, s};
                    }
                    exps[i] = static_cast<std::uint8_t>(s + 1);
                    const std::size_t face_base = (i < 16 ? 0 : 256) + 8 * (i & 15U);
                    std::uint8_t* left = codes + face_base;
                    std::uint8_t* right = codes + face_base + 128;
                    for (std::size_t b = 0; b < 8; ++b) {
                        const std::uint8_t x0 = blk[1 + 2 * b];
                        const std::uint8_t x1 = blk[1 + 2 * b + 1];
                        left[b] = static_cast<std::uint8_t>(kRemap[x0 & 0x0FU] | (kRemap[x1 & 0x0FU] << 4U));
                        right[b] = static_cast<std::uint8_t>(kRemap[x0 >> 4U] | (kRemap[x1 >> 4U] << 4U));
                    }
                }
            }
        }
    }
    return std::nullopt;
}

std::optional<Mxfp4ScaleError> mxfp4_strips_to_coded(
    std::span<const std::byte> src, std::span<std::byte> dst, std::size_t cols) {
    if (cols == 0 || cols % 64 != 0) {
        throw std::invalid_argument(
            "mxfp4_strips_to_coded: cols (" + std::to_string(cols) + ") must be a positive multiple of 64");
    }
    const std::size_t strip = mxfp4_strip_bytes(cols);
    if (src.size() != dst.size() || src.size() % strip != 0) {
        throw std::invalid_argument(
            "mxfp4_strips_to_coded: buffer size mismatch (src=" + std::to_string(src.size()) +
            ", dst=" + std::to_string(dst.size()) + ", strip=" + std::to_string(strip) + ")");
    }
    if (src.empty()) {
        return std::nullopt;
    }
    const auto f = host::detail::cpu_features();
    if (f.avx512f && f.avx512bw && f.avx512vl) {
        return mxfp4_strips_to_coded_avx512(src, dst, cols);
    }
    return mxfp4_strips_to_coded_scalar(src, dst, cols);
}

}  // namespace ttiom::cache::detail
