// SPDX-License-Identifier: Apache-2.0

// gdn_step's compute, fp32 Dest (full sync: 8 tiles), every CB it reads unpacked to Dest in fp32, every step on the
// SFPU: nothing passes through srcA, so nothing is rounded to TF32. Started from TTNN's
// fused_recurrent_gated_delta_rule.cpp (ttnn/cpp/ttnn/operations/transformer/fused_recurrent_gated_delta_rule/device/
// kernels/, tt-metal 670c211f1e): its per-token loop and S ring carry over; the math is SFPU passes over Dest entries.
//
// Dest entries: an SFPLOAD of entry e = 8f + 2b + p of an fp32 tile (f its face) holds rows 4b … 4b + 3 of face f, one
// row a subvector (lanes 8i … 8i + 7: row 4b + i), the 8 columns of parity p (lane 8i + m: column 2m + p). The reader
// lays every tile out for that view (reader.cpp):
//   taps / weights (row tiles)           entry 8cf + 2t + p, row j: tap j, lanes: channel 32t + 16cf + 2m + p
//                                        (q, k: t 0-3; v: t < nv, g in entry 16 and β in entry 24, every lane)
//   state S_b (k block b)                as stored: row 16rf + 4q + i of entry 8(2rf + cf) + 2q + p is k row
//                                        32b + 16rf + 4q + i
// Per row of a unit (prep, once): the q, k conv: taps ⊙ weights, the 4 tap rows summed ((r0 + r1) + (r2 + r3), via
// SFPTRANSP) into 8 compact entries (one channel a lane); SiLU; the norm Σ x² over the entries in order, the rows and
// the lanes, + 1e-6, rsqrt, x · it (q also · 128^(−1/2)), spread so that entry n of q̂ / k̂ ("rep") holds the
// channel of state entry n's row i in every lane of row i. The v conv: the 4 tap rows summed the same way, SiLU (v
// rep: entry 8cf + 2t + p, every row). exp(g). Out: cb_qk (q̂, k̂) and
// cb_vrep (v rep with exp(g) and β). A one-row unit of the same part and key head as the unit before (record word
// 7) reuses its q̂, k̂: they are the same values.
// Per V tile column j (one Dest section; one `column` for every j, j a run-time Dest offset of the u step's v loads:
// four copies of its unrolled loops did not fit the kernel config buffer under the watcher): for each column group
// (cf, p), over the 32 state entries (b, rf, q) in order:
//   A  S_d = S ⊙ exp(g);  acc_w += S_d ⊙ k̂            then w = the rows' sum of acc_w
//   u = (v − w) · β
//   B  S' = S_d + k̂ ⊙ u;  acc_o += S' ⊙ q̂             then o = the rows' sum of acc_o, in row 0 of tile 7
// S' goes to the ring (rows after) and cb_state_out (row commit), o to cb_out. The sums run the same for every lane,
// row, unit, core and strip, so the bits of a part's rows depend only on its inputs.
#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/debug/kernel_profiler.hpp"

constexpr uint32_t cb_tqk = get_compile_time_arg_val(0);
constexpr uint32_t cb_tv = get_compile_time_arg_val(1);
constexpr uint32_t cb_wqk = get_compile_time_arg_val(2);
constexpr uint32_t cb_wv = get_compile_time_arg_val(3);
constexpr uint32_t cb_s0 = get_compile_time_arg_val(4);
constexpr uint32_t cb_ring = get_compile_time_arg_val(5);
constexpr uint32_t cb_qk = get_compile_time_arg_val(6);
constexpr uint32_t cb_vrep = get_compile_time_arg_val(7);
constexpr uint32_t cb_out = get_compile_time_arg_val(8);
constexpr uint32_t cb_state_out = get_compile_time_arg_val(9);
constexpr uint32_t cb_units = get_compile_time_arg_val(10);

namespace gdn_dest {
constexpr int T = 32;  // Dest entries an fp32 tile

// Prep's Dest tiles: q taps → q̂, k taps → k̂, their weights, v taps → v rep, v weights, q and k compact, norms; g
// (v prep: tile 7).
constexpr int tq = 0, tk = 1, twq = 2, twk = 3, tv = 4, twv = 5, tc = 6, tn = 7, tg = 7;
// A column's: S_0 … S_3 in 0-3, then q̂, k̂, v rep, out (o in entries 0, 1, 8, 9; scratch from entry 16).
constexpr int cq = 4, ck = 5, cv = 6, co = 7;
constexpr int e_g = 16, e_beta = 24;  // in the v tile
}  // namespace gdn_dest

#ifdef TRISC_MATH
namespace ttiom_gdn_step {

using sfpi::dst_reg;
using sfpi::vFloat;

using namespace gdn_dest;

// Each of the four vectors a … d summed over its 4 rows, (r0 + r1) + (r2 + r3) in every lane, into every row of
// a2 … d2.
sfpi_inline void rows_sum(int a, int b, int c, int d, int a2, int b2, int c2, int d2) {
    vFloat x0 = dst_reg[a], x1 = dst_reg[b], x2 = dst_reg[c], x3 = dst_reg[d];
    vFloat x4 = 0.0f, x5 = 0.0f, x6 = 0.0f, x7 = 0.0f;
    sfpi::subvec_transp(x0, x1, x2, x3, x4, x5, x6, x7);  // x_i row k: vector k's row i
    const vFloat t = (x0 + x1) + (x2 + x3);               // row k: vector k's sum
    x0 = t;
    x1 = t;
    x2 = t;
    x3 = t;
    sfpi::subvec_transp(x0, x1, x2, x3, x4, x5, x6, x7);  // x_i: vector i's sum in every row
    dst_reg[a2] = x0;
    dst_reg[b2] = x1;
    dst_reg[c2] = x2;
    dst_reg[d2] = x3;
}

// x rotated right by k lanes in each row (lane l takes lane l − k).
template <int k>
sfpi_inline vFloat ror(vFloat x) {
#pragma GCC unroll 7
    for (int i = 0; i < k; ++i) {
        x = sfpi::subvec_shflror1(x);
    }
    return x;
}

// vConstTileId holds twice the lane: (it & 15) / 2 is the lane in its row.
sfpi_inline sfpi::vInt lane() { return sfpi::vConstTileId & 15; }

// Lane m of each row in all 8 lanes of the row (zeros elsewhere added: exact).
template <int m>
sfpi_inline vFloat spread(vFloat x) {
    vFloat b = 0.0f;
    v_if(lane() == 2 * m) { b = x; }
    v_endif;
    b = b + ror<1>(b);
    b = b + ror<2>(b);
    return b + ror<4>(b);
}

// The q and k conv (row tiles, as v's: tap j of tile column t in row 4t + j of faces 0, 1): per tile column t, the
// taps ⊙ weights of its 4 entries (row 2f + p of the result: face f, parity p) summed over the 4 rows
// ((r0 + r1) + (r2 + r3), via SFPTRANSP) into compact entry t (q) or 4 + t (k) of tile tc: row 2f + p, lane m holds
// channel 32t + 16f + 2m + p.
template <int t = 0>
inline void conv() {
    constexpr int e[4] = {2 * t, (2 * t) + 1, (2 * t) + 8, (2 * t) + 9};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        dst_reg[(tq * T) + e[i]] = vFloat(dst_reg[(tq * T) + e[i]]) * vFloat(dst_reg[(twq * T) + e[i]]);
        dst_reg[(tk * T) + e[i]] = vFloat(dst_reg[(tk * T) + e[i]]) * vFloat(dst_reg[(twk * T) + e[i]]);
    }
    vFloat x0 = dst_reg[(tq * T) + e[0]], x1 = dst_reg[(tq * T) + e[1]], x2 = dst_reg[(tq * T) + e[2]],
           x3 = dst_reg[(tq * T) + e[3]];
    vFloat x4 = dst_reg[(tk * T) + e[0]], x5 = dst_reg[(tk * T) + e[1]], x6 = dst_reg[(tk * T) + e[2]],
           x7 = dst_reg[(tk * T) + e[3]];
    sfpi::subvec_transp(x0, x1, x2, x3, x4, x5, x6, x7);  // x_i row r: entry r's tap i
    dst_reg[(tc * T) + t] = (x0 + x1) + (x2 + x3);
    dst_reg[(tc * T) + 4 + t] = (x4 + x5) + (x6 + x7);
    if constexpr (t < 3) {
        conv<t + 1>();
    }
}

template <int t>
sfpi_inline void conv_v_column() {
    constexpr int e = (tv * T) + (2 * t), w = (twv * T) + (2 * t);
    dst_reg[e] = vFloat(dst_reg[e]) * vFloat(dst_reg[w]);
    dst_reg[e + 1] = vFloat(dst_reg[e + 1]) * vFloat(dst_reg[w + 1]);
    dst_reg[e + 8] = vFloat(dst_reg[e + 8]) * vFloat(dst_reg[w + 8]);
    dst_reg[e + 9] = vFloat(dst_reg[e + 9]) * vFloat(dst_reg[w + 9]);
    rows_sum(e, e + 1, e + 8, e + 9, e, e + 1, e + 8, e + 9);
}

// The v conv of tile columns 0 … nv − 1 into tile tv; g to tile tg.
inline void conv_v(uint32_t nv) {
    conv_v_column<0>();
    if (nv > 1) {
        conv_v_column<1>();
    }
    if (nv > 2) {
        conv_v_column<2>();
        conv_v_column<3>();
    }
    dst_reg[tg * T] = vFloat(dst_reg[(tv * T) + e_g]);
}

// Σ x² of q and k (compact, after SiLU): over their 4 entries in order, then the rows ((r0 + r1) + (r2 + r3)), then
// the lanes (((l7 + l6) + (l5 + l4)) + ((l3 + l2) + (l1 + l0)), from lane 7), + 1e-6, into entries 0, 1 of tile tn.
inline void norm_sums() {
    vFloat sq = 0.0f, sk = 0.0f;
#pragma GCC unroll 4
    for (int a = 0; a < 4; ++a) {
        const vFloat q = dst_reg[(tc * T) + a];
        const vFloat k = dst_reg[(tc * T) + 4 + a];
        sq = sq + (q * q);
        sk = sk + (k * k);
    }
    dst_reg[(tn * T) + 2] = sq;
    dst_reg[(tn * T) + 3] = sk;
    rows_sum((tn * T) + 2, (tn * T) + 3, (tn * T) + 4, (tn * T) + 5, tn * T, (tn * T) + 1, (tn * T) + 4, (tn * T) + 5);
    const vFloat eps = 1e-6f;
#pragma GCC unroll 2
    for (int h = 0; h < 2; ++h) {
        vFloat x = dst_reg[(tn * T) + h];
        x = x + ror<1>(x);
        x = x + ror<2>(x);
        x = x + ror<4>(x);
        dst_reg[(tn * T) + h] = spread<7>(x) + eps;
    }
}

// Rep entries 8b + 4rf + qq (row i: channel 32b + 16rf + 4qq + i, the k row of the state entries 8b + 4rf + qq) of
// the tile at `base` from compact entry b's values c. R_rf has rows (c₂ᵣ, c₂ᵣ₊₁, d₂ᵣ, d₂ᵣ₊₁) (r = rf, d = c one lane
// to the left), built by two SFPTRANSPs; rep entry (rf, qq) is R_rf's lane 2qq in every lane of each row.
template <int qq = 0>
sfpi_inline void rep_lanes(int e, vFloat r0, vFloat r1) {
    dst_reg[e + qq] = spread<2 * qq>(r0);
    dst_reg[e + 4 + qq] = spread<2 * qq>(r1);
    if constexpr (qq < 3) {
        rep_lanes<qq + 1>(e, r0, r1);
    }
}

// (Dest entries 8-23 of tile tn are its scratch: the SFPU's 8 registers hold one SFPTRANSP's operands and no more.)
constexpr int scratch = (tn * T) + 8;

sfpi_inline void rep(int e, vFloat c) {
    dst_reg[scratch] = c;
    dst_reg[scratch + 1] = ror<7>(c);  // lane l: c's lane l + 1
    {
        vFloat x0 = dst_reg[scratch], x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
        vFloat x4 = dst_reg[scratch + 1], x5 = 0.0f, x6 = 0.0f, x7 = 0.0f;
        sfpi::subvec_transp(x0, x1, x2, x3, x4, x5, x6, x7);  // x_i: (c_i, 0, 0, 0); x_(4+i): (d_i, 0, 0, 0)
        dst_reg[scratch + 8] = x0;
        dst_reg[scratch + 9] = x1;
        dst_reg[scratch + 10] = x4;
        dst_reg[scratch + 11] = x5;
        dst_reg[scratch + 12] = x2;
        dst_reg[scratch + 13] = x3;
        dst_reg[scratch + 14] = x6;
        dst_reg[scratch + 15] = x7;
    }
    vFloat y0 = dst_reg[scratch + 8], y1 = dst_reg[scratch + 9], y2 = dst_reg[scratch + 10], y3 = dst_reg[scratch + 11];
    vFloat y4 = dst_reg[scratch + 12], y5 = dst_reg[scratch + 13], y6 = dst_reg[scratch + 14],
           y7 = dst_reg[scratch + 15];
    sfpi::subvec_transp(y0, y1, y2, y3, y4, y5, y6, y7);  // y0: R_0, y4: R_1
    dst_reg[scratch + 2] = y0;
    dst_reg[scratch + 3] = y4;
    rep_lanes(e, dst_reg[scratch + 2], dst_reg[scratch + 3]);
}

// q̂ = (q · 1/‖q‖) · 128^(−1/2), k̂ = k · 1/‖k‖, from compact entries b (q) and 4 + b (k) to rep tiles tq, tk.
template <int b = 0>
inline void norm_apply() {
    const vFloat scale = __builtin_bit_cast(float, 0x3DB504F3U);  // fp32(128^(−1/2))
    rep((tq * T) + (8 * b), (vFloat(dst_reg[(tc * T) + b]) * vFloat(dst_reg[tn * T])) * scale);
    rep((tk * T) + (8 * b), vFloat(dst_reg[(tc * T) + 4 + b]) * vFloat(dst_reg[(tn * T) + 1]));
    if constexpr (b < 3) {
        norm_apply<b + 1>();
    }
}

inline void decay_out() { dst_reg[(tv * T) + e_g] = vFloat(dst_reg[tg * T]); }

// The delta rule on one V tile column j (v rep entries 8cf + 2j + p of tile cv). j is a run-time argument: one
// instantiation for every j, so the unrolled loops are in the kernel once. Only the u step's 4 v loads use it (the
// SFPI compiler writes those SFPLOADs with the address added in): no branch, and no copy, on the column's path.
inline void column(int j) {
    const vFloat d = dst_reg[(cv * T) + e_g];
#pragma GCC unroll 4
    for (int g = 0; g < 4; ++g) {
        const int cf = g >> 1, p = g & 1;
        vFloat acc = 0.0f;
#pragma GCC unroll 32
        for (int n = 0; n < 32; ++n) {
            const int b = n >> 3, rf = (n >> 2) & 1, q = n & 3;
            const int e = (b * T) + (8 * ((2 * rf) + cf)) + (2 * q) + p;
            const vFloat s = vFloat(dst_reg[e]) * d;
            dst_reg[e] = s;
            acc = acc + (s * vFloat(dst_reg[(ck * T) + n]));
        }
        dst_reg[(co * T) + 16 + g] = acc;
    }
    rows_sum(
        (co * T) + 16,
        (co * T) + 17,
        (co * T) + 18,
        (co * T) + 19,
        (co * T) + 16,
        (co * T) + 17,
        (co * T) + 18,
        (co * T) + 19);
    const vFloat beta = dst_reg[(cv * T) + e_beta];
#pragma GCC unroll 4
    for (int g = 0; g < 4; ++g) {
        const int cf = g >> 1, p = g & 1;
        const vFloat v = dst_reg[(cv * T) + (8 * cf) + (2 * j) + p];
        dst_reg[(co * T) + 20 + g] = (v - vFloat(dst_reg[(co * T) + 16 + g])) * beta;
    }
#pragma GCC unroll 4
    for (int g = 0; g < 4; ++g) {
        const int cf = g >> 1, p = g & 1;
        const vFloat u = dst_reg[(co * T) + 20 + g];
        vFloat acc = 0.0f;
#pragma GCC unroll 32
        for (int n = 0; n < 32; ++n) {
            const int b = n >> 3, rf = (n >> 2) & 1, q = n & 3;
            const int e = (b * T) + (8 * ((2 * rf) + cf)) + (2 * q) + p;
            const vFloat s = vFloat(dst_reg[e]) + (vFloat(dst_reg[(ck * T) + n]) * u);
            dst_reg[e] = s;
            acc = acc + (s * vFloat(dst_reg[(cq * T) + n]));
        }
        dst_reg[(co * T) + 24 + g] = acc;
    }
    rows_sum(
        (co * T) + 24, (co * T) + 25, (co * T) + 26, (co * T) + 27, co * T, (co * T) + 1, (co * T) + 8, (co * T) + 9);
}

}  // namespace ttiom_gdn_step
#endif

namespace {

#ifdef TRISC_MATH
template <typename F, typename... A>
inline void sfpu(F f, A... a) {
    ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>();
    _llk_math_eltwise_unary_sfpu_params_(f, 0, VectorMode::None, a...);
}
#endif

inline void pack(uint32_t first, uint32_t n, uint32_t cb) {
    cb_reserve_back(cb, n);
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile(first + i, cb);
    }
    cb_push_back(cb, n);
}

// The row's q̂, k̂ into cb_qk.
inline void prep_qk() {
    DeviceZoneScopedN("c-prep-qk");
    using namespace gdn_dest;
    tile_regs_acquire();
    copy_init(cb_tqk);
    copy_tile(cb_tqk, 0, tq);
    copy_tile(cb_tqk, 1, tk);
    copy_init(cb_wqk);
    copy_tile(cb_wqk, 0, twq);
    copy_tile(cb_wqk, 1, twk);
    {
        DeviceZoneScopedN("c-qk-math");
        MATH((sfpu(ttiom_gdn_step::conv<>)));
        silu_tile_init();
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            ckernel::sfpu::calculate_silu<DST_ACCUM_MODE, 8>, tc, VectorMode::None)));
        MATH((sfpu(ttiom_gdn_step::norm_sums)));
        rsqrt_tile_init();
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            ckernel::sfpu::calculate_rsqrt<APPROX, 2, DST_ACCUM_MODE, false>, tn, VectorMode::None)));
        MATH((sfpu(ttiom_gdn_step::norm_apply<>)));
    }
    tile_regs_commit();
    tile_regs_wait();
    pack(tq, 2, cb_qk);
    tile_regs_release();
}

// The row's v rep with exp(g) and β into cb_vrep.
inline void prep_v(uint32_t nv) {
    DeviceZoneScopedN("c-prep-v");
    using namespace gdn_dest;
    tile_regs_acquire();
    copy_init(cb_tv);
    copy_tile(cb_tv, 0, tv);
    copy_init(cb_wv);
    copy_tile(cb_wv, 0, twv);
    MATH((sfpu(ttiom_gdn_step::conv_v, nv)));
    silu_tile_init();
    MATH((
        _llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::calculate_silu<DST_ACCUM_MODE, 16>, tv, VectorMode::None)));
    exp_tile_init<false>();
    exp_tile<false, false, InputClamping::ClampToNegative, 1>(tg, VectorMode::None);
    MATH((sfpu(ttiom_gdn_step::decay_out)));
    tile_regs_commit();
    tile_regs_wait();
    pack(tv, 1, cb_vrep);
    tile_regs_release();
}

// The delta rule on V tile column j: state tiles from src (popped), S' to the ring and/or state_out, o to cb_out.
inline void column(uint32_t j, uint32_t src, bool ring, bool store) {
    DeviceZoneScopedN("c-column");
    using namespace gdn_dest;
    cb_wait_front(src, 4);
    tile_regs_acquire();
    copy_init(src);
    for (uint32_t b = 0; b < 4; ++b) {
        copy_tile(src, b, b);
    }
    copy_init(cb_qk);
    copy_tile(cb_qk, 0, cq);
    copy_tile(cb_qk, 1, ck);
    copy_init(cb_vrep);
    copy_tile(cb_vrep, 0, cv);
    MATH((sfpu(ttiom_gdn_step::column, static_cast<int>(j))));
    tile_regs_commit();
    tile_regs_wait();
    if (ring) {
        pack(0, 4, cb_ring);
    }
    if (store) {
        pack(0, 4, cb_state_out);
    }
    pack(co, 1, cb_out);
    tile_regs_release();
    cb_pop_front(src, 4);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(cb_tqk, cb_wqk, cb_out);
    cb_wait_front(cb_units, 1);
    const uint32_t count = read_tile_value(cb_units, 0, 0);
    const uint32_t nv = 4 / read_tile_value(cb_units, 0, 1);
    const auto field = [](uint32_t n, uint32_t i) { return read_tile_value(cb_units, 0, 4 + (8 * n) + i); };
    for (uint32_t n = 0; n < count; ++n) {
        const uint32_t rows = field(n, 2);
        const uint32_t commit = field(n, 3);
        const bool shared = field(n, 7) != 0;                     // q̂, k̂ of the unit before (one row)
        const bool keep = n + 1 < count && field(n + 1, 7) != 0;  // q̂, k̂ for the unit after
        if (field(n, 6) != 0) {                                   // a new key head: its q, k weights
            if (n > 0) {
                cb_pop_front(cb_wqk, 2);
            }
            cb_wait_front(cb_wqk, 2);
        }
        cb_wait_front(cb_wv, 1);
        for (uint32_t r = 0; r < rows; ++r) {
            if (!shared) {
                cb_wait_front(cb_tqk, 2);
                prep_qk();
                cb_pop_front(cb_tqk, 2);
            }
            cb_wait_front(cb_tv, 1);
            prep_v(nv);
            cb_pop_front(cb_tv, 1);
            cb_wait_front(cb_qk, 2);
            cb_wait_front(cb_vrep, 1);
            const uint32_t src = r == 0 ? cb_s0 : cb_ring;
            for (uint32_t j = 0; j < nv; ++j) {
                column(j, src, r + 1 < rows, r + 1 == commit);
            }
            cb_pop_front(cb_vrep, 1);
            if (!keep) {
                cb_pop_front(cb_qk, 2);
            }
        }
        cb_pop_front(cb_wv, 1);
    }
    if (count > 0) {
        cb_pop_front(cb_wqk, 2);
    }
    cb_pop_front(cb_units, 1);
}
