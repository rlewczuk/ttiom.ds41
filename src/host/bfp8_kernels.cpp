// SPDX-License-Identifier: Apache-2.0

// The BFP8_b kernel: the MXFP4 kernel's K-BF16 structure (mxfp4_kernels.cpp: tile prefetch 8 tiles ahead, tile-row
// mode for up to 2 rows, 8-row W-groups) with the decode of BFP8_b face rows in place of e2m1 nibbles.

#include "host/bfp8_kernels.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace ttiom::host::detail::bfp8 {

namespace {

constexpr int prefetch_tiles = 8;
constexpr int tile_row_rows = 2;  // up to 2 rows: all four W-groups per tile, the tile read once and in order
constexpr int group_rows = 8;     // rows per group_dot call
constexpr int chunk_rows = 16;    // rows per rows_dot chunk
constexpr int face_b = 256;       // the face to the right (K 16-31) of a face row

inline const std::uint8_t* tile_of(const std::byte* mat, int t) {
    return reinterpret_cast<const std::uint8_t*>(mat) + static_cast<std::size_t>(t) * page_bytes;
}

// Group 0's sweep pulls the whole tile prefetch_tiles ahead into L2 for the other three sweeps.
inline void prefetch_tile(const std::byte* mat, int t, int t_end, int g) {
    if (g == 0 && t + prefetch_tiles < t_end) {
        const char* p = reinterpret_cast<const char*>(tile_of(mat, t + prefetch_tiles));
        for (int l = 0; l < page_bytes; l += 64) {
            _mm_prefetch(p + l, _MM_HINT_T1);
        }
    }
}

// W-group g (tile rows 8g..8g + 7) lies in face f0 = 2⌊g/2⌋ (K 0-15) and f0 + 1 (K 16-31), face rows 8(g mod 2)..:
// its K 0-15 bytes are 128 contiguous bytes (16 per W row), its exponents 8 contiguous bytes per face.
inline int group_codes(int g) { return 64 + 256 * 2 * (g >> 1) + 16 * 8 * (g & 1); }
inline int group_exps(int g) { return 16 * 2 * (g >> 1) + 8 * (g & 1); }

// ---- sign-magnitude bytes to bf16 words with the face row's exponent folded in -------------------------------

// bf16 bits of q = 0..127 (exact: at most 7 significant bits).
constexpr std::uint16_t bf16_of_int(int q) {
    if (q == 0) {
        return 0;
    }
    int e = 0;
    while ((q >> (e + 1)) != 0) {
        ++e;
    }
    return static_cast<std::uint16_t>(((127 + e) << 7) | ((q << (7 - e)) & 0x7F));
}

// Constant data, not __m512i globals: those get a dynamic initializer that runs AVX-512 code before main, ahead of
// the CPU check (test host_isa_static_init).
constexpr std::array<std::uint16_t, 128> make_q_table() {
    std::array<std::uint16_t, 128> t{};
    for (int q = 0; q < 128; ++q) {
        t[static_cast<std::size_t>(q)] = bf16_of_int(q);
    }
    return t;
}
alignas(64) constexpr std::array<std::uint16_t, 128> q_table = make_q_table();

struct Tables {
    __m512i t0, t1, t2, t3;
};
inline Tables tables() {
    return {
        _mm512_load_si512(q_table.data()),
        _mm512_load_si512(q_table.data() + 32),
        _mm512_load_si512(q_table.data() + 64),
        _mm512_load_si512(q_table.data() + 96)};
}

// 32 bytes widened to words w → (−1)^s · bf16(q) with off = (e − 133) << 7 added to the exponent of nonzero words.
inline __m512i decode(__m512i w, __m512i off, const Tables& tb) {
    const __m512i lo = _mm512_permutex2var_epi16(tb.t0, w, tb.t1);  // q 0-63 (index bits 0-5)
    const __m512i hi = _mm512_permutex2var_epi16(tb.t2, w, tb.t3);  // q 64-127
    __m512i v = _mm512_mask_mov_epi16(lo, _mm512_test_epi16_mask(w, _mm512_set1_epi16(0x40)), hi);
    // v | (w << 8 & 0x8000): the sign
    v = _mm512_ternarylogic_epi32(v, _mm512_slli_epi16(w, 8), _mm512_set1_epi16(static_cast<short>(0x8000)), 0xF8);
    return _mm512_mask_add_epi16(v, _mm512_test_epi16_mask(w, _mm512_set1_epi16(0x7F)), v, off);
}

// Per 128-bit lane L of the word vectors below: A holds W row L (of the group), B row 4 + L.
struct Words {
    __m512i a0, a1, b0, b1;  // a0: K 0-7 of rows 0-3; a1: K 8-15; b0, b1 the same for rows 4-7
};

// The 4 face rows at c (16 bytes each) as K 0-7 and K 8-15 words, lane L = row L.
inline void widen(const std::uint8_t* c, __m512i& k0, __m512i& k1) {
    const __m512i v = _mm512_loadu_si512(c);
    const __m512i p = _mm512_permutexvar_epi64(_mm512_set_epi64(7, 5, 3, 1, 6, 4, 2, 0), v);
    k0 = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(p));
    k1 = _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(p, 1));
}

inline Words words_of(const std::uint8_t* c, __m512i off_a, __m512i off_b, const Tables& tb) {
    __m512i a0, a1, b0, b1;
    widen(c, a0, a1);
    widen(c + 64, b0, b1);
    return {decode(a0, off_a, tb), decode(a1, off_a, tb), decode(b0, off_b, tb), decode(b1, off_b, tb)};
}

// (e − 133) << 7 per word: lane L of A takes row L's e, of B row 4 + L's.
inline void offsets(const std::uint8_t* e8p, __m512i& off_a, __m512i& off_b) {
    const __m512i e =
        _mm512_cvtepu8_epi16(_mm256_castsi128_si256(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(e8p))));
    const __m512i ia = _mm512_set_epi16(
        3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i ib = _mm512_add_epi16(ia, _mm512_set1_epi16(4));
    const __m512i c133 = _mm512_set1_epi16(133);
    off_a = _mm512_slli_epi16(_mm512_sub_epi16(_mm512_permutexvar_epi16(ia, e), c133), 7);
    off_b = _mm512_slli_epi16(_mm512_sub_epi16(_mm512_permutexvar_epi16(ib, e), c133), 7);
}

// ---- vdpbf16ps over the decoded words and the bf16 activations ------------------------------------------------

// NG groups g .. g + NG - 1 per call (each tile read once for all of them); out[r] holds 8 · NG floats. A row's
// result is the same bits for any NR and NG: the ops per (row, group) do not change.
template <int NR, int NG>
void dot_bf16(const std::byte* mat, int ct, int tr, int g, const std::byte* const* acts, float* const* out) {
    const Tables tb = tables();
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
        const std::uint8_t* tile = tile_of(mat, t);
#pragma GCC unroll 4
        for (int gi = 0; gi < NG; ++gi) {
            const std::uint8_t* c = tile + group_codes(g + gi);
            const std::uint8_t* e = tile + group_exps(g + gi);
            __m512i off_a, off_b;
            offsets(e, off_a, off_b);
            const Words f0 = words_of(c, off_a, off_b, tb);
            offsets(e + 16, off_a, off_b);
            const Words f1 = words_of(c + face_b, off_a, off_b, tb);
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
                o[l] = (va[4 * l] + va[4 * l + 1]) + (va[4 * l + 2] + va[4 * l + 3]);
                o[4 + l] = (vb[4 * l] + vb[4 * l + 1]) + (vb[4 * l + 2] + vb[4 * l + 3]);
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

}  // namespace

void rows_dot(const std::byte* mat, int ct, int tr, int n_rows, const std::byte* const* acts, float* const* out) {
    for (int r0 = 0; r0 < n_rows; r0 += chunk_rows) {
        const int n = std::min(chunk_rows, n_rows - r0);
        if (n <= tile_row_rows) {
            bf16_table4[n](mat, ct, tr, 0, acts + r0, out + r0);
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

}  // namespace ttiom::host::detail::bfp8
