// SPDX-License-Identifier: Apache-2.0
//
// qsa_attention's compute, fp32 Dest in full-sync mode (8 tiles), HiFi4, exact exp; every fp32 CB unpacked straight
// to Dest. The 8 q heads of one KV head sit in rows 0 .. 7 of every tile, so a row's bits never depend on where it
// sits in R; rows 8 .. 31 carry whatever L1 held and never reach rows 0 .. 7. m and l are column vectors (column 0),
// applied to tiles by the SFPU's column broadcast in fp32.
// Tasks come from the reader through cb_ctrl ([type, a, b, c]):
//   piece (a = chunks of 32 entries, b = the last chunk is short, c = the unit's last piece: pop q), max first:
//     S_c = mask + Σ_t q_t · K_c,tᵀ            (mask on the short chunk: 0, or -inf past its entries; FPU into Dest)
//     m   = rowmax over all S_c               (FPU row max, accumulated over the chunks)
//     p_c = exp(S_c·scale − m·scale)          (SFPU on rows 0 .. 7 only; bf16 to nearest even for bf16 q, else fp32)
//     l   = Σ_c rowsum p_c                    (FPU row sums of p as packed, so l matches p · V)
//     o_t = Σ_c p_c · V_c,t                   (FPU, the 8 d tiles accumulated in Dest)
//   then its partial (M = m·scale, l, o_0 .. o_7) to cb_part, unnormalized.
//   node (a = inputs, b = finish): records (4 tiles: M, L, O0, O1, dataflow.cpp), the first from cb_first, the
//   others from cb_min, folded in order (one record per CB front, so a tile index never wraps a CB's end):
//     M = max(M_a, M_b) (M = m·scale); c_x = exp(M_x − M); l = l_a c_a + l_b c_b; o = o_a c_a + o_b c_b
//   then the record to cb_node, or, when finish, out = o · (1 / l), typecast to bf16 to nearest even for bf16 q,
//   to cb_out (2 tiles in the record's O0, O1 layout).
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
#include "api/debug/kernel_profiler.hpp"

constexpr uint32_t cb_ctrl = get_compile_time_arg_val(0);
constexpr uint32_t cb_q = get_compile_time_arg_val(1);
constexpr uint32_t cb_mask = get_compile_time_arg_val(2);
constexpr uint32_t cb_k = get_compile_time_arg_val(3);
constexpr uint32_t cb_v = get_compile_time_arg_val(4);
constexpr uint32_t cb_scaler = get_compile_time_arg_val(5);
constexpr uint32_t cb_s = get_compile_time_arg_val(6);
constexpr uint32_t cb_sr = get_compile_time_arg_val(7);  // S again, through srcA for the row max
constexpr uint32_t cb_m = get_compile_time_arg_val(8);
constexpr uint32_t cb_p = get_compile_time_arg_val(9);
constexpr uint32_t cb_part = get_compile_time_arg_val(10);
constexpr uint32_t cb_min = get_compile_time_arg_val(11);
constexpr uint32_t cb_acc = get_compile_time_arg_val(12);
constexpr uint32_t cb_node = get_compile_time_arg_val(13);
constexpr uint32_t cb_out = get_compile_time_arg_val(14);
constexpr uint32_t scale_bits = get_compile_time_arg_val(15);  // fp32 bits of scale
constexpr bool q_fp32 = get_compile_time_arg_val(16) != 0;
constexpr uint32_t cb_first = get_compile_time_arg_val(17);    // a node's first input
constexpr uint32_t max_chunks = get_compile_time_arg_val(18);  // P / 32: cb_s, cb_sr and cb_p move whole, front at 0
constexpr uint32_t cb_lfirst = get_compile_time_arg_val(19);   // a local node's inputs (dataflow.cpp, kInput)
constexpr uint32_t cb_lmin = get_compile_time_arg_val(20);

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// The column-broadcast binop on tile rows 0 .. 7 only (row bands 0, 1 of faces 0 / 1): the full-tile op's code per
// element, so rows 0 .. 7 get the full-tile op's bits.
template <BinaryOp BINOP>
inline void qsa_bcast_col_rows8(std::uint32_t data, std::uint32_t col, std::uint32_t out) {
    for (std::uint32_t band = 0; band < 2; ++band) {
        const std::uint32_t off = band * ROW_BAND_STRIDE;
        _process_col_bcast_row_band_<BINOP>(
            (col * DEST_TILE_SIZE_RAW) + FACE0_BASE + off,
            FACE0_BASE + off,
            FACE1_BASE + off,
            data * DEST_TILE_SIZE_RAW,
            out * DEST_TILE_SIZE_RAW);
    }
}
}  // namespace ckernel::sfpu
#endif

namespace {

// SFPU ops on q rows 0 .. 7 only (faces 0 / 1, 4 iterations of 2 rows each; VectorMode::R): the full-tile ops'
// per-element code, so rows 0 .. 7 keep their bits; rows 8 .. 31 are never read into rows 0 .. 7.
inline void scale_rows8(uint32_t d) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_binop_with_scalar,
        (APPROX, MUL_UNARY, 4, DST_ACCUM_MODE),
        d,
        VectorMode::R,
        scale_bits));
}
inline void sub_col_rows8(uint32_t d, uint32_t col) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, qsa_bcast_col_rows8, (ckernel::BinaryOp::SUB), d, col, d, VectorMode::None)));
}
inline void exp_rows8(uint32_t d) { exp_tile<false, false, InputClamping::ClampToNegative, 4>(d, VectorMode::R); }
inline void bf16_rows8(uint32_t d) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_fp32_to_fp16b, (APPROX, 4), d, VectorMode::R));
}
// SUB on column vectors (faces 0 / 2, all rows: the record's M repeats m in every row band).
inline void sub_cols(uint32_t a, uint32_t b, uint32_t out) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sfpu_binary,
        (APPROX, ckernel::BinaryOp::SUB, 8, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default),
        a,
        b,
        out,
        VectorMode::C)));
}

constexpr uint32_t kEnd = 0, kPiece = 1, kNode = 2;  // dataflow.cpp has the same
constexpr uint32_t kDt = 8;
constexpr uint32_t kRec = 4;  // tiles of a record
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

inline void copy_from(uint32_t cb) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
}

inline void piece(uint32_t chunks, bool masked, bool last) {
    cb_wait_front(cb_q, kDt);
    // S_c = mask + q · K_cᵀ, the chunks in Dest 0 .. chunks − 1.
    cb_reserve_back(cb_s, max_chunks);
    cb_reserve_back(cb_sr, max_chunks);
    {
        DeviceZoneScopedN("c-s");
        tile_regs_acquire();
        if (masked) {
            cb_wait_front(cb_mask, 1);
            copy_from(cb_mask);
            copy_tile(cb_mask, 0, chunks - 1);
        }
        reconfig_data_format(cb_k, cb_q);
        matmul_init(cb_q, cb_k, 1);
        for (uint32_t c = 0; c < chunks; ++c) {
            cb_wait_front(cb_k, kDt);
            for (uint32_t t = 0; t < kDt; ++t) {
                matmul_tiles(cb_q, cb_k, t, t, c);
            }
            cb_pop_front(cb_k, kDt);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < chunks; ++c) {
            pack_to(c, cb_s);
        }
        for (uint32_t c = 0; c < chunks; ++c) {
            pack_to(c, cb_sr);
        }
        tile_regs_release();
        cb_push_back(cb_s, max_chunks);
        cb_push_back(cb_sr, max_chunks);
        if (masked) {
            cb_pop_front(cb_mask, 1);
        }
    }
    DeviceZoneScopedN("c-rest");

    // m = rowmax over the chunks: to cb_m and as the partial's first tile.
    cb_reserve_back(cb_part, 2 + kDt);
    cb_wait_front(cb_sr, max_chunks);
    cb_reserve_back(cb_m, 1);
    tile_regs_acquire();
    reconfig_data_format(cb_sr, cb_scaler);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_sr, cb_scaler, cb_m);
    for (uint32_t c = 0; c < chunks; ++c) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_sr, cb_scaler, c, 0, 0);
    }
    reduce_uninit();
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, cb_m);
    tile_regs_release();
    cb_push_back(cb_m, 1);
    cb_pop_front(cb_sr, max_chunks);

    // M = m·scale (the partial's first tile) and p_c = exp(S_c·scale − M), up to 7 chunks per pass beside M.
    cb_wait_front(cb_m, 1);
    cb_wait_front(cb_s, max_chunks);
    cb_reserve_back(cb_p, max_chunks);
    for (uint32_t c0 = 0; c0 < chunks; c0 += 7) {
        const uint32_t n = chunks - c0 < 7 ? chunks - c0 : 7;
        tile_regs_acquire();
        copy_from(cb_m);
        copy_tile(cb_m, 0, 0);
        copy_from(cb_s);
        for (uint32_t c = 0; c < n; ++c) {
            copy_tile(cb_s, c0 + c, 1 + c);
        }
        binop_with_scalar_tile_init();
        for (uint32_t c = 0; c <= n; ++c) {
            scale_rows8(c);
        }
        sfpu_sub_bcast_col_init();
        for (uint32_t c = 0; c < n; ++c) {
            sub_col_rows8(1 + c, 0);
        }
        exp_tile_init<false>();
        for (uint32_t c = 0; c < n; ++c) {
            exp_rows8(1 + c);
        }
        if constexpr (!q_fp32) {
            typecast_tile_init<f32, bf16>();
            for (uint32_t c = 0; c < n; ++c) {
                bf16_rows8(1 + c);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        if (c0 == 0) {
            pack_to(0, cb_part);
        }
        for (uint32_t c = 0; c < n; ++c) {
            pack_to(1 + c, cb_p);
        }
        tile_regs_release();
    }
    cb_push_back(cb_p, max_chunks);
    cb_pop_front(cb_s, max_chunks);
    cb_pop_front(cb_m, 1);

    // l = Σ rowsum p_c.
    cb_wait_front(cb_p, max_chunks);
    tile_regs_acquire();
    reconfig_data_format(cb_scaler, cb_p);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_p, cb_scaler, cb_part);
    for (uint32_t c = 0; c < chunks; ++c) {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_p, cb_scaler, c, 0, 0);
    }
    reduce_uninit();
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, cb_part);
    tile_regs_release();

    // o_t = Σ p_c · V_c,t in Dest 0 .. 7.
    tile_regs_acquire();
    reconfig_data_format(cb_v, cb_p);
    matmul_init(cb_p, cb_v, 0);
    for (uint32_t c = 0; c < chunks; ++c) {
        cb_wait_front(cb_v, kDt);
        for (uint32_t t = 0; t < kDt; ++t) {
            matmul_tiles(cb_p, cb_v, c, t, t);
        }
        cb_pop_front(cb_v, kDt);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < kDt; ++t) {
        pack_to(t, cb_part);
    }
    tile_regs_release();
    cb_push_back(cb_part, 2 + kDt);
    cb_pop_front(cb_p, max_chunks);
    if (last) {
        cb_pop_front(cb_q, kDt);
    }
}

// Folds record b (tile b0 of cb_b) into record a (tile a0 of cb_a), into the back of `out`, in one Dest pass:
//   0, 1: M_a, M_b, then c_a, c_b = exp(M_x − M) (M = m·scale, so no scaling here); 2: M = max(M_a, M_b);
//   3, 4: L_a, L_b; 5, 6: O0_a, O0_b; 7: O1_a; then 4 again: O1_b. M only needs column 0 (faces 0 and 2).
inline void fold(uint32_t cb_a, uint32_t a0, uint32_t cb_b, uint32_t b0, uint32_t out) {
    DeviceZoneScopedN("fold");
    cb_reserve_back(out, kRec);
    tile_regs_acquire();
    copy_from(cb_a);
    copy_tile(cb_a, a0, 0);
    copy_tile(cb_b, b0, 1);
    binary_max_tile_init();
    binary_max_tile(0, 1, 2, VectorMode::C);
    sub_binary_tile_init();
    sub_cols(0, 2, 0);
    sub_cols(1, 2, 1);
    exp_tile_init<false>();
    exp_tile<false>(0, VectorMode::C);
    exp_tile<false>(1, VectorMode::C);
    copy_from(cb_a);
    for (uint32_t x = 0; x < 3; ++x) {  // L, O0, O1_a
        copy_tile(cb_a, a0 + 1 + x, 3 + (2 * x));
        if (x < 2) {
            copy_tile(cb_b, b0 + 1 + x, 4 + (2 * x));
        }
    }
    sfpu_mul_bcast_col_init();
    for (uint32_t x = 0; x < 3; ++x) {
        sfpu_mul_bcast_col(3 + (2 * x), 0);
        if (x < 2) {
            sfpu_mul_bcast_col(4 + (2 * x), 1);
        }
    }
    add_binary_tile_init();
    add_binary_tile(3, 4, 3);
    add_binary_tile(5, 6, 5);
    copy_from(cb_b);
    copy_tile(cb_b, b0 + 3, 4);
    sfpu_mul_bcast_col_init();
    sfpu_mul_bcast_col(4, 1);
    add_binary_tile_init();
    add_binary_tile(7, 4, 7);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(2, out);
    pack_to(3, out);
    pack_to(5, out);
    pack_to(7, out);
    tile_regs_release();
    cb_push_back(out, kRec);
}

// out = o / l of the record at tile x0 of cb_x, into cb_out.
inline void finish(uint32_t cb_x, uint32_t x0) {
    cb_reserve_back(cb_out, 2);
    tile_regs_acquire();
    copy_from(cb_x);
    copy_tile(cb_x, x0 + 1, 0);
    copy_tile(cb_x, x0 + 2, 1);
    copy_tile(cb_x, x0 + 3, 2);
    recip_tile_init();
    recip_tile(0, VectorMode::C);
    sfpu_mul_bcast_col_init();
    sfpu_mul_bcast_col(1, 0);
    sfpu_mul_bcast_col(2, 0);
    if constexpr (!q_fp32) {
        typecast_tile_init<f32, bf16>();
        typecast_tile<f32, bf16>(1);
        typecast_tile<f32, bf16>(2);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(1, cb_out);
    pack_to(2, cb_out);
    tile_regs_release();
    cb_push_back(cb_out, 2);
}

inline void node(uint32_t inputs, bool finish_it, bool local) {
    DeviceZoneScopedN("node");
    const uint32_t first = local ? cb_lfirst : cb_first, others = local ? cb_lmin : cb_min;
    cb_wait_front(first, kRec);
    if (inputs == 1) {
        finish(first, 0);
        cb_pop_front(first, kRec);
        return;
    }
    cb_wait_front(others, kRec);
    fold(first, 0, others, 0, inputs == 2 && !finish_it ? cb_node : cb_acc);
    cb_pop_front(first, kRec);
    cb_pop_front(others, kRec);
    for (uint32_t c = 2; c < inputs; ++c) {
        cb_wait_front(cb_acc, kRec);
        cb_wait_front(others, kRec);
        fold(cb_acc, 0, others, 0, c + 1 == inputs && !finish_it ? cb_node : cb_acc);
        cb_pop_front(cb_acc, kRec);
        cb_pop_front(others, kRec);
    }
    if (finish_it) {
        cb_wait_front(cb_acc, kRec);
        finish(cb_acc, 0);
        cb_pop_front(cb_acc, kRec);
    }
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(cb_k, cb_q, cb_s);
    pack_reconfig_data_format(cb_s);
    cb_wait_front(cb_scaler, 1);
    while (true) {
        cb_wait_front(cb_ctrl, 1);
        const uint32_t type = read_tile_value(cb_ctrl, 0, 0);
        const uint32_t a = read_tile_value(cb_ctrl, 0, 1);
        const uint32_t b = read_tile_value(cb_ctrl, 0, 2);
        const uint32_t c = read_tile_value(cb_ctrl, 0, 3);
        cb_pop_front(cb_ctrl, 1);
        if (type == kEnd) {
            break;
        }
        if (type == kPiece) {
            DeviceZoneScopedN("piece");
            piece(a, b != 0, c != 0);
        } else {
            node(a, b != 0, c != 0);
        }
    }
}
