// SPDX-License-Identifier: Apache-2.0

// gdn_step's compute, fp32 Dest (full sync: 8 tiles), every CB it reads unpacked to Dest in fp32, every step on the
// SFPU: nothing passes through srcA, so nothing is rounded to TF32. Started from TTNN's
// fused_recurrent_gated_delta_rule.cpp (ttnn/cpp/ttnn/operations/transformer/fused_recurrent_gated_delta_rule/device/
// kernels/, tt-metal 670c211f1e): its per-token loop and S ring carry over; the math is rewritten on the SFPU.
//
// Per unit (from cb_units_c, the reader's), per row:
//   conv     taps ⊙ weights; q, k in column form (channel r in row r): one-tree row_sum into column 0; v in row form
//            (channel c in column c): sfpu_reduce column sum into row 0; SiLU
//   norm     q, k: Σ_b x_b² in order b = 0..3, column sum into (0, 0), + 1e-6, rsqrt, x_b · it (row broadcast),
//            q also · 128^(−1/2)                                            → cb_qk (q̂ 0-3, k̂ 4-7, column form)
//   decay    exp(g) in column 0                                             → cb_d
//   per V tile column j (state tiles S_b = k block b):
//     A1  S_d,b = S_b ⊙ bcast_col(d)                                       → cb_sd
//     A2  w = column sum of Σ_b S_d,b ⊙ bcast_col(k̂_b) (b in order); u = (v − w) · β   (row 0)  → cb_u
//     B   S'_b = S_d,b + (1 ⊙ bcast_row(u)) ⊙ bcast_col(k̂_b)               → cb_snew, the ring (rows after),
//                                                                             cb_state_out (row commit)
//     C   o = column sum of Σ_b S'_b ⊙ bcast_col(q̂_b) (row 0)             → cb_out (fp32)
// Row 0 of every row-form tile and column 0 of every column-form tile hold the values; the rest is never read into
// them. Each value's operations do not depend on its step row, core or strip: the bits of a part's rows depend only
// on its inputs. The inits run before every SFPU call, since the ops share SFPU state.
#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"

constexpr uint32_t cb_tqk = get_compile_time_arg_val(0);
constexpr uint32_t cb_tv = get_compile_time_arg_val(1);
constexpr uint32_t cb_wqk = get_compile_time_arg_val(2);
constexpr uint32_t cb_wv = get_compile_time_arg_val(3);
constexpr uint32_t cb_s0 = get_compile_time_arg_val(4);
constexpr uint32_t cb_ring = get_compile_time_arg_val(5);
constexpr uint32_t cb_gb = get_compile_time_arg_val(6);
constexpr uint32_t cb_one = get_compile_time_arg_val(7);
constexpr uint32_t cb_qk = get_compile_time_arg_val(8);
constexpr uint32_t cb_v = get_compile_time_arg_val(9);
constexpr uint32_t cb_d = get_compile_time_arg_val(10);
constexpr uint32_t cb_sd = get_compile_time_arg_val(11);
constexpr uint32_t cb_u = get_compile_time_arg_val(12);
constexpr uint32_t cb_snew = get_compile_time_arg_val(13);
constexpr uint32_t cb_out = get_compile_time_arg_val(14);
constexpr uint32_t cb_state_out = get_compile_time_arg_val(15);
constexpr uint32_t cb_units = get_compile_time_arg_val(16);

constexpr uint32_t eps_bits = 0x358637BDU;    // fp32(1e-6)
constexpr uint32_t scale_bits = 0x3DB504F3U;  // fp32(128^(−1/2))

#ifdef TRISC_MATH
namespace ttiom_gdn_step {

using sfpi::dst_reg;
using sfpi::vFloat;

// Each row's sum of its 32 values into column 0 of that row, one fp32 tree for every row. Copied from
// src/ops/block_norm/kernels/compute.cpp (embedded kernels cannot include a sibling's), which has the why.
inline void row_sum() {
#pragma GCC unroll 2
    for (int pair = 0; pair < 32; pair += 16) {
#pragma GCC unroll 4
        for (int g = 0; g < 8; g += 2) {
            const int left = pair + g;
            const int right = pair + 8 + g;
            vFloat s = (vFloat(dst_reg[left]) + vFloat(dst_reg[left + 1])) +
                       (vFloat(dst_reg[right]) + vFloat(dst_reg[right + 1]));
            vFloat t = sfpi::subvec_shflror1(s);
            t = sfpi::subvec_shflror1(t);
            t = sfpi::subvec_shflror1(t);
            t = sfpi::subvec_shflror1(t);
            s = s + t;
            t = sfpi::subvec_shflror1(s);
            t = sfpi::subvec_shflror1(t);
            s = s + t;
            dst_reg[left] = s + sfpi::subvec_shflror1(s);
        }
    }
}

}  // namespace ttiom_gdn_step
#endif

namespace {

inline void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

inline void mul(uint32_t a, uint32_t b, uint32_t out) {
    mul_binary_tile_init();
    mul_binary_tile(a, b, out);
}

inline void add(uint32_t a, uint32_t b, uint32_t out) {
    add_binary_tile_init();
    add_binary_tile(a, b, out);
}

inline void mul_col(uint32_t data, uint32_t col) {
    sfpu_mul_bcast_col_init();
    sfpu_mul_bcast_col(data, col);
}

inline void mul_row(uint32_t data, uint32_t row) {
    sfpu_mul_bcast_row_init();
    sfpu_mul_bcast_row(data, row);
}

inline void column_sum(uint32_t d) {
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_COL>(d);
}

inline void silu(uint32_t d) {
    silu_tile_init();
    silu_tile(d);
}

inline void pack(uint32_t first, uint32_t n, uint32_t cb) {
    cb_reserve_back(cb, n);
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile(first + i, cb);
    }
    cb_push_back(cb, n);
}

// Conv, SiLU and norm of q (blocks 0-3 of the taps) or k (4-7), into cb_qk.
inline void conv_norm(uint32_t first, bool q) {
    tile_regs_acquire();
    for (uint32_t b = 0; b < 4; ++b) {
        load(cb_tqk, first + b, b);
        load(cb_wqk, first + b, 4);
        mul(b, 4, b);
        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gdn_step::row_sum, b, VectorMode::None)));
        silu(b);
    }
    for (uint32_t b = 0; b < 4; ++b) {
        mul(b, b, 4 + b);
    }
    add(4, 5, 4);
    add(4, 6, 4);
    add(4, 7, 4);
    column_sum(4);
    binop_with_scalar_tile_init();
    add_unary_tile(4, eps_bits);
    rsqrt_tile_init();
    rsqrt_tile(4);
    for (uint32_t b = 0; b < 4; ++b) {
        mul_row(b, 4);
    }
    if (q) {
        binop_with_scalar_tile_init();
        for (uint32_t b = 0; b < 4; ++b) {
            mul_unary_tile(b, scale_bits);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack(0, 4, cb_qk);
    tile_regs_release();
}

// Conv and SiLU of the nv v tiles, into cb_v; exp(g) into cb_d.
inline void conv_v(uint32_t nv) {
    for (uint32_t t = 0; t < nv; ++t) {
        tile_regs_acquire();
        load(cb_tv, t, 0);
        load(cb_wv, t, 1);
        mul(0, 1, 0);
        column_sum(0);
        silu(0);
        tile_regs_commit();
        tile_regs_wait();
        pack(0, 1, cb_v);
        tile_regs_release();
    }
    tile_regs_acquire();
    load(cb_gb, 0, 0);
    exp_tile_init<false>();
    exp_tile<false>(0);
    tile_regs_commit();
    tile_regs_wait();
    pack(0, 1, cb_d);
    tile_regs_release();
}

// The delta rule on V tile column j: state tiles from src (popped), S' to the ring and/or state_out, o to cb_out.
inline void column(uint32_t j, uint32_t src, bool ring, bool store) {
    // A1: decay
    cb_wait_front(src, 4);
    tile_regs_acquire();
    for (uint32_t b = 0; b < 4; ++b) {
        load(src, b, b);
    }
    load(cb_d, 0, 4);
    for (uint32_t b = 0; b < 4; ++b) {
        mul_col(b, 4);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack(0, 4, cb_sd);
    tile_regs_release();
    cb_pop_front(src, 4);

    // A2: u = (v − Σ_b column sums of S_d,b ⊙ k̂_b) · β
    cb_wait_front(cb_sd, 4);
    tile_regs_acquire();
    for (uint32_t b = 0; b < 4; ++b) {
        load(cb_sd, b, b);
        load(cb_qk, 4 + b, 4 + b);
        mul_col(b, 4 + b);
    }
    add(0, 1, 0);
    add(0, 2, 0);
    add(0, 3, 0);
    column_sum(0);
    load(cb_v, j, 1);
    sub_binary_tile_init();
    sub_binary_tile(1, 0, 1);
    load(cb_gb, 1, 2);
    mul_col(1, 2);
    tile_regs_commit();
    tile_regs_wait();
    pack(1, 1, cb_u);
    tile_regs_release();

    // B: S'_b = S_d,b + k̂_b uᵀ
    cb_wait_front(cb_u, 1);
    tile_regs_acquire();
    for (uint32_t b = 0; b < 4; ++b) {
        load(cb_sd, b, b);
    }
    load(cb_u, 0, 4);
    for (uint32_t b = 0; b < 4; ++b) {
        load(cb_one, 0, 5);
        mul_row(5, 4);
        load(cb_qk, 4 + b, 6);
        mul_col(5, 6);
        add(b, 5, b);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack(0, 4, cb_snew);
    if (ring) {
        pack(0, 4, cb_ring);
    }
    if (store) {
        pack(0, 4, cb_state_out);
    }
    tile_regs_release();
    cb_pop_front(cb_u, 1);
    cb_pop_front(cb_sd, 4);

    // C: o = Σ_b column sums of S'_b ⊙ q̂_b
    cb_wait_front(cb_snew, 4);
    tile_regs_acquire();
    for (uint32_t b = 0; b < 4; ++b) {
        load(cb_snew, b, b);
        load(cb_qk, b, 4 + b);
        mul_col(b, 4 + b);
    }
    add(0, 1, 0);
    add(0, 2, 0);
    add(0, 3, 0);
    column_sum(0);
    tile_regs_commit();
    tile_regs_wait();
    pack(0, 1, cb_out);
    tile_regs_release();
    cb_pop_front(cb_snew, 4);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(cb_tqk, cb_wqk, cb_out);
    cb_wait_front(cb_units, 1);
    const uint32_t count = read_tile_value(cb_units, 0, 0);
    const uint32_t nv = 4 / read_tile_value(cb_units, 0, 1);
    cb_wait_front(cb_one, 1);
    for (uint32_t n = 0; n < count; ++n) {
        const uint32_t rows = read_tile_value(cb_units, 0, 4 + (8 * n) + 2);
        const uint32_t commit = read_tile_value(cb_units, 0, 4 + (8 * n) + 3);
        cb_wait_front(cb_wqk, 8);
        cb_wait_front(cb_wv, nv);
        for (uint32_t r = 0; r < rows; ++r) {
            cb_wait_front(cb_tqk, 8);
            cb_wait_front(cb_tv, nv);
            cb_wait_front(cb_gb, 2);
            conv_norm(0, true);
            conv_norm(4, false);
            conv_v(nv);
            cb_pop_front(cb_tqk, 8);
            cb_pop_front(cb_tv, nv);
            cb_wait_front(cb_qk, 8);
            cb_wait_front(cb_v, nv);
            cb_wait_front(cb_d, 1);
            const uint32_t src = r == 0 ? cb_s0 : cb_ring;
            for (uint32_t j = 0; j < nv; ++j) {
                column(j, src, r + 1 < rows, r + 1 == commit);
            }
            cb_pop_front(cb_qk, 8);
            cb_pop_front(cb_v, nv);
            cb_pop_front(cb_d, 1);
            cb_pop_front(cb_gb, 2);
        }
        cb_pop_front(cb_wqk, 8);
        cb_pop_front(cb_wv, nv);
    }
    cb_pop_front(cb_one, 1);
    cb_pop_front(cb_units, 1);
}
