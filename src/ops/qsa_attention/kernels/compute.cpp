// SPDX-License-Identifier: Apache-2.0
//
// qsa_attention's compute, fp32 Dest, HiFi4, exact exp; every fp32 CB unpacked straight to Dest. The 8 q heads of
// one KV head sit in rows 0 .. 7 of every tile, so a row's bits never depend on where it sits in R. m and l are
// column vectors (column 0 of rows 0 .. 7), applied to tiles by the SFPU's column broadcast in fp32.
// Tasks come from the reader through cb_ctrl ([type, count]):
//   unit (count = chunks of 32 entries): per chunk
//     S   = mask + Σ_t q_t · K_tᵀ           (mask: 0, or -inf past the chunk's entries; FPU into fp32 Dest)
//     m'  = max(m, rowmax S)                 (FPU row max; m only has to be the same value wherever it is used)
//     corr = exp((m − m')·scale)             (SFPU, after the first chunk)
//     p   = exp((S − m')·scale)              (SFPU; packed bf16 to nearest even for bf16 q, else fp32)
//     l'  = l · corr + rowsum p              (FPU row sum of p as packed, so l matches p · V)
//     o'_t = o_t · corr + p · V_t            (FPU p · V; SFPU rescale and add)
//   then its partial (m, l, o_0 .. o_7) to cb_part, unnormalized.
//   merge (count = pieces): partials from cb_min folded in ascending piece order:
//     m = max(m_a, m_b); c_x = exp((m_x − m)·scale); l = l_a c_a + l_b c_b; o_t = o_a,t c_a + o_b,t c_b
//   then out_t = o_t · (1 / l), typecast to bf16 to nearest even for bf16 q, to cb_out. pieces = 0: nothing.
#include <cstdint>

#include "api/compute/binary_max_min.h"
#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"

constexpr uint32_t cb_ctrl = get_compile_time_arg_val(0);
constexpr uint32_t cb_q = get_compile_time_arg_val(1);
constexpr uint32_t cb_mask = get_compile_time_arg_val(2);
constexpr uint32_t cb_k = get_compile_time_arg_val(3);
constexpr uint32_t cb_v = get_compile_time_arg_val(4);
constexpr uint32_t cb_scaler = get_compile_time_arg_val(5);
constexpr uint32_t cb_s = get_compile_time_arg_val(6);
constexpr uint32_t cb_m = get_compile_time_arg_val(7);
constexpr uint32_t cb_l = get_compile_time_arg_val(8);
constexpr uint32_t cb_corr = get_compile_time_arg_val(9);
constexpr uint32_t cb_p = get_compile_time_arg_val(10);
constexpr uint32_t cb_oc = get_compile_time_arg_val(11);
constexpr uint32_t cb_o = get_compile_time_arg_val(12);
constexpr uint32_t cb_part = get_compile_time_arg_val(13);
constexpr uint32_t cb_min = get_compile_time_arg_val(14);
constexpr uint32_t cb_acc = get_compile_time_arg_val(15);
constexpr uint32_t cb_out = get_compile_time_arg_val(16);
constexpr uint32_t scale_bits = get_compile_time_arg_val(17);  // fp32 bits of scale
constexpr bool q_fp32 = get_compile_time_arg_val(18) != 0;
constexpr uint32_t cb_sr = get_compile_time_arg_val(19);  // S again, through srcA for the row max
constexpr uint32_t cb_fc = get_compile_time_arg_val(20);  // a fold's two corrections

namespace {

constexpr uint32_t kEnd = 0, kUnit = 1, kMerge = 2;  // dataflow.cpp has the same
constexpr uint32_t kDt = 8;
constexpr uint32_t f32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t bf16 = static_cast<uint32_t>(DataFormat::Float16_b);

uint32_t pack_cb = cb_s;  // the CB the packer is configured for

inline void pack_to(uint32_t dst, uint32_t cb) {
    if (pack_cb != cb) {
        pack_reconfig_data_format(cb);
        pack_cb = cb;
    }
    pack_tile(dst, cb);
}

// One tile to Dest, straight for fp32 CBs.
inline void copy(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

// dst = exp((dst − sub) · scale), sub a full tile (column vector: column = false) or a column vector broadcast.
template <bool column>
inline void scaled_exp(uint32_t dst, uint32_t sub) {
    if constexpr (column) {
        sfpu_sub_bcast_col_init();
        sfpu_sub_bcast_col(dst, sub);
    } else {
        sub_binary_tile_init();
        sub_binary_tile(dst, sub, dst);
    }
    binop_with_scalar_tile_init();
    mul_unary_tile(dst, scale_bits);
    exp_tile_init<false>();
    exp_tile<false>(dst);
}

// Dest 0 .. n-1 += a_row (one tile row, kDt tiles from a0) · b tiles (from b0, transposed for Q·Kᵀ).
inline void matmul_row(uint32_t a_cb, uint32_t b_cb, uint32_t a0, uint32_t b0, uint32_t n, bool transpose) {
    reconfig_data_format(b_cb, a_cb);
    matmul_init(a_cb, b_cb, transpose ? 1 : 0);
    if (transpose) {
        for (uint32_t t = 0; t < kDt; ++t) {
            matmul_tiles(a_cb, b_cb, a0 + t, b0 + t, 0);
        }
    } else {
        for (uint32_t t = 0; t < n; ++t) {
            matmul_tiles(a_cb, b_cb, a0, b0 + t, t);
        }
    }
}

inline void unit(uint32_t chunks) {
    cb_wait_front(cb_q, kDt);
    for (uint32_t c = 0; c < chunks; ++c) {
        const bool first = c == 0;
        // S = mask + q · Kᵀ
        cb_wait_front(cb_k, kDt);
        cb_wait_front(cb_mask, 1);
        cb_reserve_back(cb_s, 1);
        cb_reserve_back(cb_sr, 1);
        tile_regs_acquire();
        copy(cb_mask, 0, 0);
        matmul_row(cb_q, cb_k, 0, 0, 1, true);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_s);
        pack_to(0, cb_sr);
        tile_regs_release();
        cb_push_back(cb_s, 1);
        cb_push_back(cb_sr, 1);
        cb_pop_front(cb_mask, 1);

        // m' = max(m, rowmax S); corr = exp((m − m')·scale); p = exp((S − m')·scale). One acquire, so that m' is
        // never read back from cb_m at an index past its front (a tile index does not wrap around a CB's end).
        cb_wait_front(cb_sr, 1);
        cb_wait_front(cb_s, 1);
        cb_reserve_back(cb_m, 1);
        cb_reserve_back(cb_p, 1);
        if (!first) {
            cb_reserve_back(cb_corr, 1);
            cb_wait_front(cb_m, 1);
        }
        tile_regs_acquire();
        reconfig_data_format(cb_sr, cb_scaler);
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_sr, cb_scaler, cb_m);
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_sr, cb_scaler, 0, 0, 0);
        reduce_uninit();
        if (!first) {
            copy(cb_m, 0, 1);  // m, the front of cb_m
            binary_max_tile_init();
            binary_max_tile(0, 1, 0);
            scaled_exp<false>(1, 0);
        }
        copy(cb_s, 0, 2);
        scaled_exp<true>(2, 0);
        if constexpr (!q_fp32) {
            typecast_tile_init<f32, bf16>();
            typecast_tile<f32, bf16>(2);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_m);
        if (!first) {
            pack_to(1, cb_corr);
        }
        pack_to(2, cb_p);
        tile_regs_release();
        cb_push_back(cb_m, 1);
        cb_push_back(cb_p, 1);
        if (!first) {
            cb_push_back(cb_corr, 1);
        }
        cb_pop_front(cb_sr, 1);
        cb_pop_front(cb_s, 1);
        cb_pop_front(cb_k, kDt);

        // l' = l · corr + rowsum p
        cb_wait_front(cb_p, 1);
        if (!first) {
            cb_wait_front(cb_corr, 1);
            cb_wait_front(cb_l, 1);
        }
        cb_reserve_back(cb_l, 1);
        tile_regs_acquire();
        reconfig_data_format(cb_scaler, cb_p);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_p, cb_scaler, cb_l);
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_p, cb_scaler, 0, 0, 0);
        reduce_uninit();
        if (!first) {
            copy(cb_l, 0, 1);
            copy(cb_corr, 0, 2);
            mul_binary_tile_init();
            mul_binary_tile(1, 2, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_l);
        tile_regs_release();
        cb_push_back(cb_l, 1);

        // o' = o · corr + p · V
        cb_wait_front(cb_v, kDt);
        const uint32_t pv = first ? cb_o : cb_oc;
        for (uint32_t t0 = 0; t0 < kDt; t0 += 4) {
            cb_reserve_back(pv, 4);
            tile_regs_acquire();
            matmul_row(cb_p, cb_v, 0, t0, 4, false);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < 4; ++t) {
                pack_to(t, pv);
            }
            tile_regs_release();
            cb_push_back(pv, 4);
        }
        cb_pop_front(cb_v, kDt);
        cb_pop_front(cb_p, 1);
        if (!first) {
            cb_wait_front(cb_oc, kDt);
            cb_wait_front(cb_o, kDt);
            for (uint32_t t = 0; t < kDt; ++t) {
                cb_reserve_back(cb_o, 1);
                tile_regs_acquire();
                copy(cb_oc, t, 0);
                copy(cb_o, t, 1);
                copy(cb_corr, 0, 2);
                sfpu_mul_bcast_col_init();
                sfpu_mul_bcast_col(1, 2);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_to(0, cb_o);
                tile_regs_release();
                cb_push_back(cb_o, 1);
            }
            cb_pop_front(cb_oc, kDt);
            cb_pop_front(cb_o, kDt);
            cb_pop_front(cb_corr, 1);
            cb_pop_front(cb_l, 1);
            cb_pop_front(cb_m, 1);
        }
    }
    cb_pop_front(cb_q, kDt);

    // The partial: m, l, o_0 .. o_7.
    cb_wait_front(cb_m, 1);
    cb_wait_front(cb_l, 1);
    cb_wait_front(cb_o, kDt);
    cb_reserve_back(cb_part, 2 + kDt);
    for (uint32_t i = 0; i < 2 + kDt; ++i) {
        tile_regs_acquire();
        copy(i == 0 ? cb_m : i == 1 ? cb_l : cb_o, i < 2 ? 0 : i - 2, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_part);
        tile_regs_release();
    }
    cb_push_back(cb_part, 2 + kDt);
    cb_pop_front(cb_m, 1);
    cb_pop_front(cb_l, 1);
    cb_pop_front(cb_o, kDt);
}

// Folds the partial at the front of cb_min into the one at the front of cb_acc, at the back of cb_acc. Tile reads
// stay within one 10-tile partial from a front at page 0 or 10 (a tile index does not wrap around a CB's end).
inline void fold() {
    cb_wait_front(cb_acc, 2 + kDt);
    cb_wait_front(cb_min, 2 + kDt);
    cb_reserve_back(cb_acc, 2 + kDt);
    cb_reserve_back(cb_fc, 2);
    tile_regs_acquire();
    copy(cb_acc, 0, 0);
    copy(cb_min, 0, 1);
    binary_max_tile_init();
    binary_max_tile(0, 1, 2);
    scaled_exp<false>(0, 2);
    scaled_exp<false>(1, 2);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(2, cb_acc);
    pack_to(0, cb_fc);
    pack_to(1, cb_fc);
    tile_regs_release();
    cb_push_back(cb_fc, 2);
    cb_wait_front(cb_fc, 2);
    for (uint32_t i = 1; i < 2 + kDt; ++i) {
        tile_regs_acquire();
        copy(cb_acc, i, 0);
        copy(cb_fc, 0, 1);
        copy(cb_min, i, 2);
        copy(cb_fc, 1, 3);
        if (i == 1) {
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            mul_binary_tile(2, 3, 2);
        } else {
            sfpu_mul_bcast_col_init();
            sfpu_mul_bcast_col(0, 1);
            sfpu_mul_bcast_col(2, 3);
        }
        add_binary_tile_init();
        add_binary_tile(0, 2, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_acc);
        tile_regs_release();
    }
    cb_pop_front(cb_fc, 2);
    cb_push_back(cb_acc, 2 + kDt);
    cb_pop_front(cb_acc, 2 + kDt);
    cb_pop_front(cb_min, 2 + kDt);
}

// out_t = o_t / l of the partial at a0 of cb_a, into cb_out.
inline void finish(uint32_t cb_a, uint32_t a0) {
    cb_reserve_back(cb_corr, 1);
    tile_regs_acquire();
    copy(cb_a, a0 + 1, 0);
    recip_tile_init();
    recip_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, cb_corr);
    tile_regs_release();
    cb_push_back(cb_corr, 1);
    cb_wait_front(cb_corr, 1);
    cb_reserve_back(cb_out, kDt);
    for (uint32_t t = 0; t < kDt; ++t) {
        tile_regs_acquire();
        copy(cb_a, a0 + 2 + t, 0);
        copy(cb_corr, 0, 1);
        sfpu_mul_bcast_col_init();
        sfpu_mul_bcast_col(0, 1);
        if constexpr (!q_fp32) {
            typecast_tile_init<f32, bf16>();
            typecast_tile<f32, bf16>(0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_out);
        tile_regs_release();
    }
    cb_push_back(cb_out, kDt);
    cb_pop_front(cb_corr, 1);
}

inline void merge(uint32_t pieces) {
    constexpr uint32_t n = 2 + kDt;
    if (pieces == 0) {
        return;
    }
    cb_wait_front(cb_min, n);
    if (pieces == 1) {
        finish(cb_min, 0);
        cb_pop_front(cb_min, n);
        return;
    }
    cb_reserve_back(cb_acc, n);
    for (uint32_t i = 0; i < n; ++i) {
        tile_regs_acquire();
        copy(cb_min, i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_acc);
        tile_regs_release();
    }
    cb_push_back(cb_acc, n);
    cb_pop_front(cb_min, n);
    for (uint32_t j = 1; j < pieces; ++j) {
        fold();
    }
    cb_wait_front(cb_acc, n);
    finish(cb_acc, 0);
    cb_pop_front(cb_acc, n);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(cb_k, cb_q, cb_s);
    pack_reconfig_data_format(cb_s);
    cb_wait_front(cb_scaler, 1);
    while (true) {
        cb_wait_front(cb_ctrl, 1);
        const uint32_t type = read_tile_value(cb_ctrl, 0, 0);
        const uint32_t count = read_tile_value(cb_ctrl, 0, 1);
        cb_pop_front(cb_ctrl, 1);
        if (type == kEnd) {
            break;
        }
        if (type == kUnit) {
            unit(count);
        } else {
            merge(count);
        }
    }
}
