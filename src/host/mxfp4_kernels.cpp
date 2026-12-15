// SPDX-License-Identifier: Apache-2.0

// Lifted from MXFP4-KERNEL-BENCH's prototype (research/mxfp4-kernel-bench 1e109c0, test/host/mxfp4/mxfp4_kernels.cpp):
// its K-BF16 path with the measured settings fixed (tile prefetch 8 tiles ahead, tile-row mode on).

#include "host/mxfp4_kernels.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include "ttiom/host/quant_registry.hpp"

namespace ttiom::host::detail::mxfp4 {

namespace {

constexpr int prefetch_tiles = 8;
constexpr int tile_row_rows = 2;  // up to 2 rows: all four W-groups per tile, the tile read once and in order
constexpr int group_rows = 8;     // rows per group_dot call
constexpr int chunk_rows = 16;    // rows per rows_dot chunk

// Group 0's sweep pulls the whole tile prefetch_tiles ahead into L2 for the other three sweeps.
inline void prefetch_tile(const std::byte* mat, int t, int t_end, int g) {
    if (g == 0 && t + prefetch_tiles < t_end) {
        const char* p = reinterpret_cast<const char*>(mat) +
                        static_cast<std::size_t>((t + prefetch_tiles) >> 1) * page_bytes +
                        static_cast<std::ptrdiff_t>((t + prefetch_tiles) & 1) * 576;
        for (int l = 0; l < 576; l += 64) {
            _mm_prefetch(p + l, _MM_HINT_T1);
        }
    }
}

// A tile's code bytes and its 32 exponent bytes e = s + 1 (page layout).
inline const std::uint8_t* tile_codes(const std::byte* mat, int t) {
    return reinterpret_cast<const std::uint8_t*>(mat) + static_cast<std::size_t>(t >> 1) * page_bytes +
           static_cast<std::ptrdiff_t>(t & 1) * 576;
}
inline const std::uint8_t* tile_exps(const std::byte* mat, int t) {
    return reinterpret_cast<const std::uint8_t*>(mat) + static_cast<std::size_t>(t >> 1) * page_bytes + 512 +
           static_cast<std::ptrdiff_t>(t & 1) * 32;
}
// W-group g's first code byte in a tile: face 2(g/2) rows 8(g%2)..; the face to its right is 128 bytes on.
inline int group_offset(int g) { return (g >> 1) * 256 + (g & 1) * 64; }
inline const std::uint8_t* gcodes(const std::byte* mat, int ct, int tr, int tc, int g) {
    return tile_codes(mat, tr * ct + tc) + group_offset(g);
}
inline const std::uint8_t* gexps(const std::byte* mat, int ct, int tr, int tc, int g) {
    return tile_exps(mat, tr * ct + tc) + std::ptrdiff_t{8} * g;
}
constexpr int face_b = 128;

// ---- e2m1 to bf16 words with the block scale folded into the exponent ----------------------------------------

// Constant data, not __m512i globals: those get a dynamic initializer that runs AVX-512 code before main, ahead of
// the CPU check (test host_isa_static_init guards this for every ISA TU).
alignas(16) constexpr std::uint8_t lut_lo_bytes[16] = {
    0, 0, 0x80, 0xC0, 0, 0x80, 0x40, 0xC0, 0, 0, 0x80, 0xC0, 0, 0x80, 0x40, 0xC0};
alignas(16) constexpr std::uint8_t lut_hi_bytes[16] = {
    0, 0x3F, 0x3F, 0x3F, 0x40, 0x40, 0x40, 0x40, 0x80, 0xBF, 0xBF, 0xBF, 0xC0, 0xC0, 0xC0, 0xC0};

inline __m512i lut(const std::uint8_t (&bytes)[16]) {
    return _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(bytes)));
}

// Per 128-bit lane L of the word vectors below: A holds W row 2L (of the group), B row 2L + 1.
struct Words {
    __m512i a0, a1, b0, b1;  // a0: K 0-7 of rows 0,2,4,6; a1: K 8-15; b0, b1 the same for rows 1,3,5,7
};

inline __m512i fold(__m512i w, __m512i off) {
    return _mm512_mask_add_epi16(w, _mm512_test_epi16_mask(w, _mm512_set1_epi16(0x7FFF)), w, off);
}

inline Words words_of(__m512i v, __m512i off_a, __m512i off_b) {
    const __m512i m4 = _mm512_set1_epi8(0x0F);
    const __m512i lo = _mm512_and_si512(v, m4);
    const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), m4);
    const __m512i ia = _mm512_unpacklo_epi8(lo, hi);  // row 2L: K 0..15 as nibble indices
    const __m512i ib = _mm512_unpackhi_epi8(lo, hi);
    const __m512i lut_lo = lut(lut_lo_bytes), lut_hi = lut(lut_hi_bytes);
    const __m512i la = _mm512_shuffle_epi8(lut_lo, ia), ha = _mm512_shuffle_epi8(lut_hi, ia);
    const __m512i lb = _mm512_shuffle_epi8(lut_lo, ib), hb = _mm512_shuffle_epi8(lut_hi, ib);
    return {
        fold(_mm512_unpacklo_epi8(la, ha), off_a),
        fold(_mm512_unpackhi_epi8(la, ha), off_a),
        fold(_mm512_unpacklo_epi8(lb, hb), off_b),
        fold(_mm512_unpackhi_epi8(lb, hb), off_b)};
}

// (e - 128) << 7 per word: lane L of A takes row 2L's e, of B row 2L + 1's.
inline void offsets(const std::uint8_t* e8p, __m512i& off_a, __m512i& off_b) {
    const __m512i e =
        _mm512_cvtepu8_epi16(_mm256_castsi128_si256(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(e8p))));
    const __m512i ia = _mm512_set_epi16(
        6, 6, 6, 6, 6, 6, 6, 6, 4, 4, 4, 4, 4, 4, 4, 4, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i ib = _mm512_add_epi16(ia, _mm512_set1_epi16(1));
    const __m512i c128 = _mm512_set1_epi16(128);
    off_a = _mm512_slli_epi16(_mm512_sub_epi16(_mm512_permutexvar_epi16(ia, e), c128), 7);
    off_b = _mm512_slli_epi16(_mm512_sub_epi16(_mm512_permutexvar_epi16(ib, e), c128), 7);
}

// ---- vdpbf16ps over the folded words and the float path's bf16 values -----------------------------------------

// NG groups g .. g + NG - 1 per call (each tile read once for all of them); out[r] holds 8 · NG floats. A row's
// result is the same bits for any NR and NG: the ops per (row, group) do not change.
template <int NR, int NG>
void dot_bf16(const std::byte* mat, int ct, int tr, int g, const std::byte* const* acts, float* const* out) {
    __m512 acc_a[NG][NR], acc_b[NG][NR];
    const std::uint16_t* a[NR];
#pragma GCC unroll 16
    for (int r = 0; r < NR; ++r) {
        for (int gi = 0; gi < NG; ++gi) {
            acc_a[gi][r] = acc_b[gi][r] = _mm512_setzero_ps();
        }
        a[r] = reinterpret_cast<const std::uint16_t*>(acts[r]);
    }
    for (int tc = 0; tc < ct; ++tc) {
        const int t = tr * ct + tc;
        prefetch_tile(mat, t, (tr + 1) * ct, g);
#pragma GCC unroll 4
        for (int gi = 0; gi < NG; ++gi) {
            const std::uint8_t* c = gcodes(mat, ct, tr, tc, g + gi);
            __m512i off_a, off_b;
            offsets(gexps(mat, ct, tr, tc, g + gi), off_a, off_b);
            const Words f0 = words_of(_mm512_loadu_si512(c), off_a, off_b);
            const Words f1 = words_of(_mm512_loadu_si512(c + face_b), off_a, off_b);
#pragma GCC unroll 16
            for (int r = 0; r < NR; ++r) {
                const std::uint16_t* ar = a[r] + 32 * tc;
                const __m512i x0 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ar)));
                const __m512i x1 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ar + 8)));
                const __m512i x2 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ar + 16)));
                const __m512i x3 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ar + 24)));
                __m512& A = acc_a[gi][r];
                __m512& B = acc_b[gi][r];
                A = _mm512_dpbf16_ps(A, (__m512bh)f0.a0, (__m512bh)x0);
                A = _mm512_dpbf16_ps(A, (__m512bh)f0.a1, (__m512bh)x1);
                A = _mm512_dpbf16_ps(A, (__m512bh)f1.a0, (__m512bh)x2);
                A = _mm512_dpbf16_ps(A, (__m512bh)f1.a1, (__m512bh)x3);
                B = _mm512_dpbf16_ps(B, (__m512bh)f0.b0, (__m512bh)x0);
                B = _mm512_dpbf16_ps(B, (__m512bh)f0.b1, (__m512bh)x1);
                B = _mm512_dpbf16_ps(B, (__m512bh)f1.b0, (__m512bh)x2);
                B = _mm512_dpbf16_ps(B, (__m512bh)f1.b1, (__m512bh)x3);
            }
        }
    }
    for (int gi = 0; gi < NG; ++gi) {
        for (int r = 0; r < NR; ++r) {
            alignas(64) float va[16], vb[16];
            _mm512_store_ps(va, acc_a[gi][r]);
            _mm512_store_ps(vb, acc_b[gi][r]);
            float* o = out[r] + std::ptrdiff_t{8} * gi;
            for (std::ptrdiff_t l = 0; l < 4; ++l) {
                o[2 * l] = (va[4 * l] + va[4 * l + 1]) + (va[4 * l + 2] + va[4 * l + 3]);
                o[2 * l + 1] = (vb[4 * l] + vb[4 * l + 1]) + (vb[4 * l + 2] + vb[4 * l + 3]);
            }
        }
    }
}

using DotFn = void (*)(const std::byte*, int, int, int, const std::byte* const*, float* const*);

constexpr DotFn bf16_table[] = {
    nullptr,
    &dot_bf16<1, 1>,
    &dot_bf16<2, 1>,
    &dot_bf16<3, 1>,
    &dot_bf16<4, 1>,
    &dot_bf16<5, 1>,
    &dot_bf16<6, 1>,
    &dot_bf16<7, 1>,
    &dot_bf16<8, 1>};
constexpr DotFn bf16_table4[] = {nullptr, &dot_bf16<1, 4>, &dot_bf16<2, 4>};

// W-group g (8 outputs) of tile row tr for n_rows rows, out[r]: 8 floats.
void group_dot(
    const std::byte* mat, int ct, int tr, int g, int n_rows, const std::byte* const* acts, float* const* out) {
    for (int r0 = 0; r0 < n_rows; r0 += group_rows) {
        const int n = std::min(group_rows, n_rows - r0);
        bf16_table[n](mat, ct, tr, g, acts + r0, out + r0);
    }
}

// The 32 outputs of tile row tr for 1 to tile_row_rows rows.
void tile_row_dot(const std::byte* mat, int ct, int tr, int n_rows, const std::byte* const* acts, float* const* out) {
    bf16_table4[n_rows](mat, ct, tr, 0, acts, out);
}

// ---- roundings ------------------------------------------------------------------------------------------------

inline std::uint32_t bits_of(float f) {
    std::uint32_t b;
    std::memcpy(&b, &f, 4);
    return b;
}
inline float float_of(std::uint32_t b) {
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

// act_quant's scale: 2^ceil(log2(max(amax, 1e-4) * fp32(1/448))).
inline float fp8_scale(float amax) {
    const float p = std::max(amax, 1e-4F) * (1.0F / 448.0F);
    const std::uint32_t b = bits_of(p);
    const int k = static_cast<int>((b >> 23) & 0xFF) - 127 + ((b & 0x7FFFFF) != 0 ? 1 : 0);
    return float_of(static_cast<std::uint32_t>(k + 127) << 23);
}

// E4M3 (bias 7, 3 mantissa bits, subnormal step 2^-9), round to nearest even, |q| <= 448.
inline __m512 e4m3_round(__m512 q) {
    q = _mm512_min_ps(_mm512_max_ps(q, _mm512_set1_ps(-448.0F)), _mm512_set1_ps(448.0F));
    const __m512 e = _mm512_max_ps(_mm512_getexp_ps(q), _mm512_set1_ps(-6.0F));  // getexp(0) = -inf
    const __m512 sh = _mm512_sub_ps(_mm512_set1_ps(3.0F), e);
    const __m512 r = _mm512_roundscale_ps(_mm512_scalef_ps(q, sh), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return _mm512_scalef_ps(r, _mm512_sub_ps(_mm512_setzero_ps(), sh));
}

inline __m512 bf16_round(__m512 v) {
    const __m512i b = _mm512_castps_si512(v);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(b, 16), _mm512_set1_epi32(1));
    const __m512i r = _mm512_add_epi32(_mm512_add_epi32(b, _mm512_set1_epi32(0x7FFF)), lsb);
    return _mm512_castsi512_ps(_mm512_and_si512(r, _mm512_set1_epi32(static_cast<int>(0xFFFF0000U))));
}

// The float path's 32 values of one block, from its bf16-rounded input.
inline void fp8_block(const float* v, __m512& y0, __m512& y1) {
    const __m512 v0 = bf16_round(_mm512_loadu_ps(v));
    const __m512 v1 = bf16_round(_mm512_loadu_ps(v + 16));
    const float s = fp8_scale(_mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1))));
    const __m512 vs = _mm512_set1_ps(s);
    y0 = _mm512_mul_ps(e4m3_round(_mm512_div_ps(v0, vs)), vs);
    y1 = _mm512_mul_ps(e4m3_round(_mm512_div_ps(v1, vs)), vs);
}

// exp on AVX-512: 2^n · p(r), r = x − n ln 2 (Cody-Waite), degree-6 polynomial; ~1 ulp over the range silu needs.
inline __m512 exp512(__m512 x) {
    x = _mm512_max_ps(_mm512_min_ps(x, _mm512_set1_ps(88.0F)), _mm512_set1_ps(-87.0F));
    const __m512 n = _mm512_roundscale_ps(
        _mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341F)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375F), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4F), r);
    __m512 p = _mm512_set1_ps(1.9875691500e-4F);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3F));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3F));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2F));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1F));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1F));
    p = _mm512_fmadd_ps(_mm512_mul_ps(p, r), r, _mm512_add_ps(r, _mm512_set1_ps(1.0F)));
    return _mm512_scalef_ps(p, n);
}

}  // namespace

void quantize_row(const float* v, int n_vals, std::byte* out) {
    for (int b = 0; b < n_vals / 32; ++b) {
        __m512 y0, y1;
        fp8_block(v + std::ptrdiff_t{32} * b, y0, y1);
        // exact: the upper 16 bits
        auto* o = reinterpret_cast<std::uint16_t*>(out) + std::ptrdiff_t{32} * b;
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(o), _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_castps_si512(y0), 16)));
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(o + 16), _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_castps_si512(y1), 16)));
    }
}

void act_values(const std::byte* act, int n_vals, float* dst) {
    const auto* h = reinterpret_cast<const std::uint16_t*>(act);
    for (int i = 0; i < n_vals; ++i) {
        dst[i] = float_of(static_cast<std::uint32_t>(h[i]) << 16);
    }
}

void h_block(const float* g, const float* u, float weight, float limit, float* h) {
    if (!(limit > 0.0F)) {
        throw std::invalid_argument("mxfp4::h_block: limit must be positive");
    }
    const __m512 lim = _mm512_set1_ps(limit);
    const __m512 neg = _mm512_set1_ps(-limit);
    for (int i = 0; i < 32; i += 16) {
        __m512 gb = _mm512_min_ps(bf16_round(_mm512_loadu_ps(g + i)), lim);
        __m512 ub = _mm512_max_ps(_mm512_min_ps(bf16_round(_mm512_loadu_ps(u + i)), lim), neg);
        const __m512 silu =
            _mm512_div_ps(gb, _mm512_add_ps(_mm512_set1_ps(1.0F), exp512(_mm512_sub_ps(_mm512_setzero_ps(), gb))));
        _mm512_storeu_ps(h + i, bf16_round(_mm512_mul_ps(_mm512_set1_ps(weight), _mm512_mul_ps(silu, ub))));
    }
}

void rows_dot(const std::byte* mat, int ct, int tr, int n_rows, const std::byte* const* acts, float* const* out) {
    for (int r0 = 0; r0 < n_rows; r0 += chunk_rows) {
        const int n = std::min(chunk_rows, n_rows - r0);
        if (n <= tile_row_rows) {
            tile_row_dot(mat, ct, tr, n, acts + r0, out + r0);
            continue;
        }
        float* og[chunk_rows];
        for (int grp = 0; grp < 4; ++grp) {
            for (int i = 0; i < n; ++i) {
                og[i] = out[r0 + i] + std::ptrdiff_t{8} * grp;
            }
            group_dot(mat, ct, tr, grp, n, acts + r0, og);
        }
    }
}

void matmul_rows(const std::byte* mat, int N, int K, int n_rows, const std::byte* const* acts, float* const* out) {
    constexpr int step = 256;
    float* o[step];
    for (int r0 = 0; r0 < n_rows; r0 += step) {
        const int n = std::min(step, n_rows - r0);
        for (int tr = 0; tr < N / 32; ++tr) {
            for (int i = 0; i < n; ++i) {
                o[i] = out[r0 + i] + std::ptrdiff_t{32} * tr;
            }
            rows_dot(mat, K / 32, tr, n, acts + r0, o);
        }
    }
}

namespace {

// Standard OCP MXFP4 E2M1 BF16 lookup table (unswapped: 5->3.0/0x4040, 6->4.0/0x4080, 13->-3.0/0xC040,
// 14->-4.0/0xC080). Constant data (not __m512i globals) so host_isa_static_init stays green.
alignas(16) constexpr std::uint8_t raw_lut_lo_bytes[16] = {
    0, 0, 0x80, 0xC0, 0, 0x40, 0x80, 0xC0, 0, 0, 0x80, 0xC0, 0, 0x40, 0x80, 0xC0};
alignas(16) constexpr std::uint8_t raw_lut_hi_bytes[16] = {
    0, 0x3F, 0x3F, 0x3F, 0x40, 0x40, 0x40, 0x40, 0x80, 0xBF, 0xBF, 0xBF, 0xC0, 0xC0, 0xC0, 0xC0};

alignas(64) constexpr std::uint16_t raw_perm_a_idx[32] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                                                          2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3};
alignas(64) constexpr std::uint16_t raw_perm_b_idx[32] = {4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
                                                          6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7};

inline __m512i raw_fold(__m512i w, __m512i off, __mmask32 nz_e, __m512i mask_7fff) {
    const __mmask32 nz = _mm512_mask_test_epi16_mask(nz_e, w, mask_7fff);
    return _mm512_maskz_add_epi16(nz, w, off);
}

inline __m512i load_bcast(const std::uint16_t* ar) {
    return _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ar)));
}

inline __m512i load4x128(
    const std::uint8_t* b0, const std::uint8_t* b1, const std::uint8_t* b2, const std::uint8_t* b3) {
    const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b0 + 1));
    const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b1 + 1));
    const __m128i q2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b2 + 1));
    const __m128i q3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b3 + 1));
    const __m256i v01 = _mm256_inserti128_si256(_mm256_castsi128_si256(q0), q1, 1);
    const __m256i v23 = _mm256_inserti128_si256(_mm256_castsi128_si256(q2), q3, 1);
    return _mm512_inserti64x4(_mm512_castsi256_si512(v01), v23, 1);
}

struct RawWords {
    __m512i w0, w1, w2, w3;
};

// block_mxfp4 nibble split: low nibble = K 0..15, high nibble = K 16..31.
inline RawWords raw_decode4(
    __m512i v, __m512i off, __mmask32 nz_e, __m512i m4, __m512i lut_lo, __m512i lut_hi, __m512i mask_7fff) {
    const __m512i lo = _mm512_and_si512(v, m4);
    const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), m4);
    const __m512i lo_b0 = _mm512_shuffle_epi8(lut_lo, lo);
    const __m512i lo_b1 = _mm512_shuffle_epi8(lut_hi, lo);
    const __m512i hi_b0 = _mm512_shuffle_epi8(lut_lo, hi);
    const __m512i hi_b1 = _mm512_shuffle_epi8(lut_hi, hi);
    return {
        raw_fold(_mm512_unpacklo_epi8(lo_b0, lo_b1), off, nz_e, mask_7fff),
        raw_fold(_mm512_unpackhi_epi8(lo_b0, lo_b1), off, nz_e, mask_7fff),
        raw_fold(_mm512_unpacklo_epi8(hi_b0, hi_b1), off, nz_e, mask_7fff),
        raw_fold(_mm512_unpackhi_epi8(hi_b0, hi_b1), off, nz_e, mask_7fff),
    };
}

// Computes 4 weight rows (p0..p3, nc active in [1, 4]) against NR activation rows (NR = 1..8) using 2-way K-unrolling
// (2 independent __m512 accumulators acc0[r], acc1[r] per row) to saturate Zen 5's dual BF16 pipes at low NR while
// keeping 4 memory streams for 14-core DRAM efficiency. Every (row, weight_row) executes the exact same even/odd
// vdpbf16ps, acc0 + acc1, and horizontal reduction sequence regardless of NR or thread count.
template <int NR>
void raw_dot4(
    const std::uint8_t* p0,
    const std::uint8_t* p1,
    const std::uint8_t* p2,
    const std::uint8_t* p3,
    int nb,
    int nc,
    int col_off,
    const void* const* x,
    float* const* y,
    bool accumulate) {
    constexpr int block_bytes = 17;
    constexpr int prefetch_blocks = 16;
    const __m512i m4 = _mm512_set1_epi8(0x0F);
    const __m512i lut_lo = lut(raw_lut_lo_bytes);
    const __m512i lut_hi = lut(raw_lut_hi_bytes);
    const __m512i mask_7fff = _mm512_set1_epi16(0x7FFF);
    const __m512i c127 = _mm512_set1_epi16(127);
    const __m512i perm_a = _mm512_load_si512(raw_perm_a_idx);
    const __m512i perm_b = _mm512_load_si512(raw_perm_b_idx);

    __m512 acc0[NR], acc1[NR];
    const std::uint16_t* a[NR];
#pragma GCC unroll 8
    for (int r = 0; r < NR; ++r) {
        acc0[r] = _mm512_setzero_ps();
        acc1[r] = _mm512_setzero_ps();
        a[r] = static_cast<const std::uint16_t*>(x[r]);
    }

    int b = 0;
    for (; b + 1 < nb; b += 2) {
        const std::ptrdiff_t boff = static_cast<std::ptrdiff_t>(b) * block_bytes;
        if (b + prefetch_blocks < nb) {
            const std::ptrdiff_t poff = static_cast<std::ptrdiff_t>(b + prefetch_blocks) * block_bytes;
            _mm_prefetch(reinterpret_cast<const char*>(p0 + poff), _MM_HINT_T1);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + poff), _MM_HINT_T1);
            _mm_prefetch(reinterpret_cast<const char*>(p2 + poff), _MM_HINT_T1);
            _mm_prefetch(reinterpret_cast<const char*>(p3 + poff), _MM_HINT_T1);
        }
        const std::uint8_t* b0 = p0 + boff;
        const std::uint8_t* b1 = p1 + boff;
        const std::uint8_t* b2 = p2 + boff;
        const std::uint8_t* b3 = p3 + boff;

        const std::uint32_t ea_lo = static_cast<std::uint32_t>(b0[0]) | (static_cast<std::uint32_t>(b1[0]) << 8U);
        const std::uint32_t ea_hi = static_cast<std::uint32_t>(b2[0]) | (static_cast<std::uint32_t>(b3[0]) << 8U);
        const std::uint32_t eb_lo =
            static_cast<std::uint32_t>(b0[block_bytes]) | (static_cast<std::uint32_t>(b1[block_bytes]) << 8U);
        const std::uint32_t eb_hi =
            static_cast<std::uint32_t>(b2[block_bytes]) | (static_cast<std::uint32_t>(b3[block_bytes]) << 8U);
        const std::uint64_t e64 = static_cast<std::uint64_t>(ea_lo | (ea_hi << 16U)) |
                                  (static_cast<std::uint64_t>(eb_lo | (eb_hi << 16U)) << 32U);
        const __m512i e =
            _mm512_cvtepu8_epi16(_mm256_castsi128_si256(_mm_cvtsi64_si128(static_cast<std::int64_t>(e64))));
        const __m512i ea = _mm512_permutexvar_epi16(perm_a, e);
        const __m512i eb = _mm512_permutexvar_epi16(perm_b, e);
        const __mmask32 nz_ea = _mm512_test_epi16_mask(ea, ea);
        const __mmask32 nz_eb = _mm512_test_epi16_mask(eb, eb);
        const __m512i off_a = _mm512_slli_epi16(_mm512_sub_epi16(ea, c127), 7);
        const __m512i off_b = _mm512_slli_epi16(_mm512_sub_epi16(eb, c127), 7);

        {
            const RawWords wa = raw_decode4(load4x128(b0, b1, b2, b3), off_a, nz_ea, m4, lut_lo, lut_hi, mask_7fff);
#pragma GCC unroll 8
            for (int r = 0; r < NR; ++r) {
                const std::uint16_t* ar = a[r] + std::ptrdiff_t{32} * b;
                __m512& A = acc0[r];
                A = _mm512_dpbf16_ps(A, (__m512bh)wa.w0, (__m512bh)load_bcast(ar));
                A = _mm512_dpbf16_ps(A, (__m512bh)wa.w1, (__m512bh)load_bcast(ar + 8));
                A = _mm512_dpbf16_ps(A, (__m512bh)wa.w2, (__m512bh)load_bcast(ar + 16));
                A = _mm512_dpbf16_ps(A, (__m512bh)wa.w3, (__m512bh)load_bcast(ar + 24));
            }
        }
        {
            const RawWords wb = raw_decode4(
                load4x128(b0 + block_bytes, b1 + block_bytes, b2 + block_bytes, b3 + block_bytes),
                off_b,
                nz_eb,
                m4,
                lut_lo,
                lut_hi,
                mask_7fff);
#pragma GCC unroll 8
            for (int r = 0; r < NR; ++r) {
                const std::uint16_t* ar = a[r] + std::ptrdiff_t{32} * (b + 1);
                __m512& B = acc1[r];
                B = _mm512_dpbf16_ps(B, (__m512bh)wb.w0, (__m512bh)load_bcast(ar));
                B = _mm512_dpbf16_ps(B, (__m512bh)wb.w1, (__m512bh)load_bcast(ar + 8));
                B = _mm512_dpbf16_ps(B, (__m512bh)wb.w2, (__m512bh)load_bcast(ar + 16));
                B = _mm512_dpbf16_ps(B, (__m512bh)wb.w3, (__m512bh)load_bcast(ar + 24));
            }
        }
    }

    if (b < nb) {
        const std::ptrdiff_t boff = static_cast<std::ptrdiff_t>(b) * block_bytes;
        const std::uint8_t* b0 = p0 + boff;
        const std::uint8_t* b1 = p1 + boff;
        const std::uint8_t* b2 = p2 + boff;
        const std::uint8_t* b3 = p3 + boff;

        const std::uint32_t e32 = static_cast<std::uint32_t>(b0[0]) | (static_cast<std::uint32_t>(b1[0]) << 8U) |
                                  (static_cast<std::uint32_t>(b2[0]) << 16U) |
                                  (static_cast<std::uint32_t>(b3[0]) << 24U);
        const __m512i e =
            _mm512_cvtepu8_epi16(_mm256_castsi128_si256(_mm_cvtsi32_si128(static_cast<std::int32_t>(e32))));
        const __m512i ea = _mm512_permutexvar_epi16(perm_a, e);
        const __mmask32 nz_ea = _mm512_test_epi16_mask(ea, ea);
        const __m512i off_a = _mm512_slli_epi16(_mm512_sub_epi16(ea, c127), 7);

        const RawWords wa = raw_decode4(load4x128(b0, b1, b2, b3), off_a, nz_ea, m4, lut_lo, lut_hi, mask_7fff);
#pragma GCC unroll 8
        for (int r = 0; r < NR; ++r) {
            const std::uint16_t* ar = a[r] + std::ptrdiff_t{32} * b;
            __m512& A = acc0[r];
            A = _mm512_dpbf16_ps(A, (__m512bh)wa.w0, (__m512bh)load_bcast(ar));
            A = _mm512_dpbf16_ps(A, (__m512bh)wa.w1, (__m512bh)load_bcast(ar + 8));
            A = _mm512_dpbf16_ps(A, (__m512bh)wa.w2, (__m512bh)load_bcast(ar + 16));
            A = _mm512_dpbf16_ps(A, (__m512bh)wa.w3, (__m512bh)load_bcast(ar + 24));
        }
    }

    alignas(64) float va[NR][16];
#pragma GCC unroll 8
    for (int r = 0; r < NR; ++r) {
        _mm512_store_ps(va[r], _mm512_add_ps(acc0[r], acc1[r]));
    }
    for (int r = 0; r < NR; ++r) {
        float* o = y[r] + col_off;
        for (int l = 0; l < nc; ++l) {
            const float sum = (va[r][4 * l] + va[r][4 * l + 1]) + (va[r][4 * l + 2] + va[r][4 * l + 3]);
            if (accumulate) {
                o[l] += sum;
            } else {
                o[l] = sum;
            }
        }
    }
}

using RawDot4Fn = void (*)(
    const std::uint8_t*,
    const std::uint8_t*,
    const std::uint8_t*,
    const std::uint8_t*,
    int,
    int,
    int,
    const void* const*,
    float* const*,
    bool);

constexpr RawDot4Fn raw_dot4_table[] = {
    nullptr,
    &raw_dot4<1>,
    &raw_dot4<2>,
    &raw_dot4<3>,
    &raw_dot4<4>,
    &raw_dot4<5>,
    &raw_dot4<6>,
    &raw_dot4<7>,
    &raw_dot4<8>,
};

}  // namespace

void block_matmul_rows(const QuantMatmulArgs& args) {
    if (args.n_rows <= 0 || args.c1 <= args.c0) {
        return;
    }
    const auto* base = static_cast<const std::uint8_t*>(args.weights);
    const int nb = args.n_k / 32;
    for (int c = args.c0; c < args.c1; c += 4) {
        const int nc = std::min(4, args.c1 - c);
        const std::uint8_t* p0 = base + static_cast<std::size_t>(c) * args.row_bytes;
        const std::uint8_t* p1 = nc > 1 ? p0 + args.row_bytes : p0;
        const std::uint8_t* p2 = nc > 2 ? p1 + args.row_bytes : p0;
        const std::uint8_t* p3 = nc > 3 ? p2 + args.row_bytes : p0;
        for (int r0 = 0; r0 < args.n_rows; r0 += group_rows) {
            const int nr = std::min(group_rows, args.n_rows - r0);
            raw_dot4_table[nr](p0, p1, p2, p3, nb, nc, c - args.c0, args.x + r0, args.y + r0, args.accumulate);
        }
    }
}

}  // namespace ttiom::host::detail::mxfp4
