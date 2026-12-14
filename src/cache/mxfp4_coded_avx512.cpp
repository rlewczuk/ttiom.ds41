// SPDX-License-Identifier: Apache-2.0

#include "mxfp4_coded.hpp"

#include <immintrin.h>

namespace ttiom::cache::detail {

std::optional<Mxfp4ScaleError> mxfp4_strips_to_coded_avx512(
    std::span<const std::byte> src, std::span<std::byte> dst, std::size_t cols) {
    const std::size_t blocks_per_row = cols / kMxfp4BlockElems;
    const std::size_t row_bytes = blocks_per_row * kMxfp4BlockBytes;
    const std::size_t pages_per_strip = cols / 64;
    const std::size_t strip_bytes = mxfp4_strip_bytes(cols);
    const std::size_t strips = src.size() / strip_bytes;

    // Nibble remap LUT: 5 <-> 6, 13 <-> 14, 8 (-0) -> 0 (+0).
    const __m128i lut128 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 5, 7, 0, 9, 10, 11, 12, 14, 13, 15);
    const __m512i lut = _mm512_broadcast_i32x4(lut128);
    const __m512i mask_lo = _mm512_set1_epi8(0x0F);
    // Multiply-add unsigned pairs: byte[2b] * 1 + byte[2b+1] * 16 packs two 4-bit nibbles into one byte.
    const __m512i pack_mul = _mm512_set1_epi16(0x1001);
    const __m256i scale_min = _mm256_set1_epi8(static_cast<char>(kMinValidScale));
    const __m256i scale_span = _mm256_set1_epi8(static_cast<char>(kMaxValidScale - kMinValidScale));
    const __m256i one = _mm256_set1_epi8(1);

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

                alignas(32) std::uint8_t scales[kStripRows];
                for (std::size_t i = 0; i < kStripRows; ++i) {
                    scales[i] = col_src[i * row_bytes];
                }
                const __m256i sv = _mm256_load_si256(reinterpret_cast<const __m256i*>(scales));
                const __mmask32 bad = _mm256_cmpgt_epu8_mask(_mm256_sub_epi8(sv, scale_min), scale_span);
                if (__builtin_expect(bad != 0, 0)) {
                    const auto bad_i = static_cast<std::size_t>(__builtin_ctz(bad));
                    return Mxfp4ScaleError{strip * kStripRows + bad_i, tc, scales[bad_i]};
                }
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(exps), _mm256_add_epi8(sv, one));

                for (std::size_t i = 0; i < kStripRows; i += 4) {
                    const std::uint8_t* r0 = col_src + i * row_bytes + 1;
                    const std::uint8_t* r1 = r0 + row_bytes;
                    const std::uint8_t* r2 = r1 + row_bytes;
                    const std::uint8_t* r3 = r2 + row_bytes;

                    const __m256i v01 = _mm256_inserti128_si256(
                        _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r0))),
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(r1)),
                        1);
                    const __m256i v23 = _mm256_inserti128_si256(
                        _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r2))),
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(r3)),
                        1);
                    const __m512i v = _mm512_inserti64x4(_mm512_castsi256_si512(v01), v23, 1);

                    const __m512i lo = _mm512_and_si512(v, mask_lo);
                    const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), mask_lo);

                    const __m512i lo_r = _mm512_shuffle_epi8(lut, lo);
                    const __m512i hi_r = _mm512_shuffle_epi8(lut, hi);

                    const __m256i left = _mm512_cvtepi16_epi8(_mm512_maddubs_epi16(lo_r, pack_mul));
                    const __m256i right = _mm512_cvtepi16_epi8(_mm512_maddubs_epi16(hi_r, pack_mul));

                    const std::size_t face_base = (i < 16 ? 0 : 256) + 8 * (i & 15U);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(codes + face_base), left);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(codes + face_base + 128), right);
                }
            }
        }
    }
    return std::nullopt;
}

}  // namespace ttiom::cache::detail
