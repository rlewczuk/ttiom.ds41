// SPDX-License-Identifier: Apache-2.0

// gdn_step's writer (NCRISC). Started from TTNN's writer_fused_recurrent_gated_delta_rule.cpp
// (ttnn/cpp/ttnn/operations/transformer/fused_recurrent_gated_delta_rule/device/kernels/, tt-metal 670c211f1e): o
// per token, the state once; per-set addressing, face-row writes and the zero rows are new.
//
// The units come from the reader (cb_units_w). First +0 into the rows in no part, at out's tile columns
// c ≡ core (mod cores). Then per unit, per row, per V tile column j (as compute makes them): at row commit the 4
// state tiles of (set, head, column j) to state; o's row 0 into out's row (first_row + r), tile column
// 4 · head + strip · nv + j, as two face rows (fp32: 64 B each; bf16: rounded to nearest even, 32 B each). NoC writes
// need 16 B (DRAM and L1), so face rows go straight into the TILE tensor. Runtime args: out and state addresses,
// this core's index.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t hv = get_compile_time_arg_val(0);
constexpr uint32_t num_cores = get_compile_time_arg_val(1);
constexpr bool out_bf16 = get_compile_time_arg_val(2) != 0;
constexpr uint32_t cb_out = get_compile_time_arg_val(3);
constexpr uint32_t cb_state_out = get_compile_time_arg_val(4);
constexpr uint32_t cb_units = get_compile_time_arg_val(5);
constexpr uint32_t cb_scratch = get_compile_time_arg_val(6);
constexpr auto out_args = TensorAccessorArgs<7>();
constexpr auto state_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

constexpr uint32_t f32_tile = 4096;
constexpr uint32_t esz = out_bf16 ? 2 : 4;
constexpr uint32_t out_tile = 1024 * esz;
constexpr uint32_t face_row = 16 * esz;

inline volatile tt_l1_ptr uint32_t* words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

// Byte offset of row r's face row (columns 0-15, or 16-31 when right) in an out tile.
inline uint32_t row_offset(uint32_t r, bool right) {
    return (((((r >> 4) * 2) + (right ? 1 : 0)) * 256) * esz) + ((r & 15) * face_row);
}

inline uint32_t to_bf16(uint32_t x) {
    if ((x & 0x7FFFFFFFU) > 0x7F800000U) {
        return (x >> 16) | 0x40U;  // NaN stays NaN
    }
    return (x + 0x7FFFU + ((x >> 16) & 1U)) >> 16;
}

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t state_addr = get_arg_val<uint32_t>(1);
    const uint32_t core = get_arg_val<uint32_t>(2);
    const auto out = TensorAccessor(out_args, out_addr, out_tile);
    const auto state = TensorAccessor(state_args, state_addr, f32_tile);

    const uint32_t scratch = (get_write_ptr(cb_scratch) + 63) & ~63U;  // 64 B of zeros, then 64 B of bf16
    volatile tt_l1_ptr uint32_t* z = words(scratch);
    for (uint32_t i = 0; i < 16; ++i) {
        z[i] = 0;
    }
    const uint32_t bf16_l1 = scratch + 64;
    volatile tt_l1_ptr uint16_t* bf = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(bf16_l1);

    cb_wait_front(cb_units, 1);
    volatile tt_l1_ptr uint32_t* rec = words(get_read_ptr(cb_units));
    const uint32_t count = rec[0];
    const uint32_t nv = 4 / rec[1];
    const uint32_t mask = rec[2];

    for (uint32_t c = core; c < hv * 4; c += num_cores) {
        for (uint32_t r = 0; r < 32; ++r) {
            if (((mask >> r) & 1U) == 0) {
                noc_async_write(scratch, out.get_noc_addr(c, row_offset(r, false)), face_row);
                noc_async_write(scratch, out.get_noc_addr(c, row_offset(r, true)), face_row);
            }
        }
    }

    for (uint32_t n = 0; n < count; ++n) {
        volatile tt_l1_ptr uint32_t* u = rec + 4 + (8 * n);
        const uint32_t set = u[0], first_row = u[1], rows = u[2], commit = u[3], head = u[4], strip = u[5];
        const uint32_t block = ((set * hv) + head) * 4;
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t row = first_row + r;
            for (uint32_t j = 0; j < nv; ++j) {
                const uint32_t col = (strip * nv) + j;
                if (r + 1 == commit) {
                    cb_wait_front(cb_state_out, 4);
                    const uint32_t src = get_read_ptr(cb_state_out);
                    for (uint32_t b = 0; b < 4; ++b) {
                        noc_async_write(src + (b * f32_tile), state.get_noc_addr(((block + b) * 4) + col), f32_tile);
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(cb_state_out, 4);
                }
                cb_wait_front(cb_out, 1);
                const uint32_t src = get_read_ptr(cb_out);
                const uint32_t tile = (4 * head) + col;
                if constexpr (out_bf16) {
                    volatile tt_l1_ptr uint32_t* o = words(src);
                    for (uint32_t c = 0; c < 16; ++c) {
                        bf[c] = static_cast<uint16_t>(to_bf16(o[c]));
                        bf[16 + c] = static_cast<uint16_t>(to_bf16(o[256 + c]));
                    }
                    noc_async_write(bf16_l1, out.get_noc_addr(tile, row_offset(row, false)), face_row);
                    noc_async_write(bf16_l1 + 32, out.get_noc_addr(tile, row_offset(row, true)), face_row);
                } else {
                    noc_async_write(src, out.get_noc_addr(tile, row_offset(row, false)), face_row);
                    noc_async_write(src + 1024, out.get_noc_addr(tile, row_offset(row, true)), face_row);
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_out, 1);
            }
        }
    }
    noc_async_write_barrier();
    cb_pop_front(cb_units, 1);
}
