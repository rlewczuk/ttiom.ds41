// SPDX-License-Identifier: Apache-2.0

// gdn_step's writer (BRISC). Started from TTNN's writer_fused_recurrent_gated_delta_rule.cpp
// (ttnn/cpp/ttnn/operations/transformer/fused_recurrent_gated_delta_rule/device/kernels/, tt-metal 670c211f1e): o
// per token, the state once; per-set addressing, face-row writes and the zero rows are new.
//
// The units come from the reader (cb_units_w). First +0 into the rows in no part, at out's tile columns
// c ≡ core (mod cores). Then per unit, per row, per V tile column j (as compute makes them): at row commit the 4
// state tiles of (set, head, column j) to state; o's row 0 into out's row (first_row + r), tile column
// 4 · head + strip · nv + j, as two face rows (fp32: 64 B each; bf16: rounded to nearest even, 32 B each). NoC writes
// need 16 B (DRAM and L1), so face rows go straight into the TILE tensor.
//
// It also reads the state tiles of (set, head) at the strip's tile columns into cb_s0 (k block b of tile column j at
// 4j + b), two units ahead of compute, on its own NoC while the reader reads the conv inputs; and it makes the q and k
// conv weight tiles (cb_wqk) of every unit that starts a key head (record word 6), while
// the reader reads: the conv_w slices of the key head, in compute's row layout (reader.cpp, compute.cpp). Runtime
// args: out, state and conv_w addresses, this core's index.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

constexpr uint32_t hv = get_compile_time_arg_val(0);
constexpr uint32_t num_cores = get_compile_time_arg_val(1);
constexpr bool out_bf16 = get_compile_time_arg_val(2) != 0;
constexpr uint32_t cb_out = get_compile_time_arg_val(3);
constexpr uint32_t cb_state_out = get_compile_time_arg_val(4);
constexpr uint32_t cb_units = get_compile_time_arg_val(5);
constexpr uint32_t cb_scratch = get_compile_time_arg_val(6);
constexpr uint32_t hk = get_compile_time_arg_val(7);
constexpr bool conv_bf16 = get_compile_time_arg_val(8) != 0;
constexpr uint32_t cb_wqk = get_compile_time_arg_val(9);
constexpr uint32_t conv_w_page = get_compile_time_arg_val(10);  // aligned page bytes
constexpr uint32_t cb_s0 = get_compile_time_arg_val(11);
constexpr uint32_t sem_fed = get_compile_time_arg_val(12);
constexpr auto out_args = TensorAccessorArgs<13>();
constexpr auto state_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
constexpr auto conv_w_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();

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

using word = uint32_t;
using l1_words = tt_l1_ptr word*;

// 8 elements from byte address src (bf16: 4-B aligned) as fp32 words. A copy of reader.cpp's (embedded kernels cannot
// include a sibling's).
template <bool bf16>
inline void load8(word (&v)[8], uint32_t src) {
    const tt_l1_ptr word* s = reinterpret_cast<const tt_l1_ptr word*>(src);
    if constexpr (bf16) {
#pragma GCC unroll 4
        for (uint32_t k = 0; k < 4; ++k) {
            const word w = s[k];
            v[2 * k] = w << 16;
            v[(2 * k) + 1] = w & 0xFFFF0000U;
        }
    } else {
#pragma GCC unroll 8
        for (uint32_t k = 0; k < 8; ++k) {
            v[k] = s[k];
        }
    }
}

// nv tile columns of 32 channels of 4 rows (byte addresses r[j] of channel 0, tap j) into compute's row layout: tap
// j of column t in row 4t + j of faces 0 (channels 0-15) and 1 (16-31). A copy of reader.cpp's.
template <bool bf16>
inline void row_tile(l1_words dst, const uint32_t (&r)[4], uint32_t nv) {
    constexpr uint32_t esz = bf16 ? 2 : 4;
    for (uint32_t t = 0; t < nv; ++t) {
#pragma GCC unroll 4
        for (uint32_t j = 0; j < 4; ++j) {
            l1_words d = dst + (16 * ((4 * t) + j));
#pragma GCC unroll 4
            for (uint32_t h = 0; h < 4; ++h) {
                word v[8];
                load8<bf16>(v, r[j] + (((32 * t) + (8 * h)) * esz));
                l1_words e = d + ((h >> 1) * 256) + ((h & 1) * 8);
#pragma GCC unroll 8
                for (uint32_t k = 0; k < 8; ++k) {
                    e[k] = v[k];
                }
            }
        }
    }
}

// Key head `key`'s q and k conv weights into cb_wqk (staging: 4 rows of q at byte 0 and k at byte 512, 1 KiB apart).
template <typename Accessor>
inline void qk_weights(const Accessor& conv_w, uint32_t key, uint32_t staging) {
    constexpr uint32_t esz = conv_bf16 ? 2 : 4;
    for (uint32_t j = 0; j < 4; ++j) {
        noc_async_read(conv_w.get_noc_addr(j, 128 * key * esz), staging + (1024 * j), 128 * esz);
        noc_async_read(conv_w.get_noc_addr(j, ((hk * 128) + (128 * key)) * esz), staging + (1024 * j) + 512, 128 * esz);
    }
    noc_async_read_barrier();
    asm volatile("" ::: "memory");
    cb_reserve_back(cb_wqk, 2);
    const l1_words w = reinterpret_cast<l1_words>(get_write_ptr(cb_wqk));
    for (uint32_t h = 0; h < 2; ++h) {
        const uint32_t o = staging + (512 * h);
        const uint32_t r[4] = {o, o + 1024, o + 2048, o + 3072};
        row_tile<conv_bf16>(w + (1024 * h), r, 4);
    }
    asm volatile("" ::: "memory");
    cb_push_back(cb_wqk, 2);
}

// Unit n's state tiles into cb_s0.
template <typename Accessor>
inline void read_state(const Accessor& state, volatile tt_l1_ptr uint32_t* rec, uint32_t n, uint32_t nv) {
    volatile tt_l1_ptr uint32_t* u = rec + 4 + (8 * n);
    const uint32_t block = ((u[0] * hv) + u[4]) * 4, col = u[5] * nv;
    cb_reserve_back(cb_s0, 4 * nv);
    const uint32_t dst = get_write_ptr(cb_s0);
    for (uint32_t j = 0; j < nv; ++j) {
        for (uint32_t b = 0; b < 4; ++b) {
            noc_async_read(state.get_noc_addr(((block + b) * 4) + col + j), dst + (((4 * j) + b) * f32_tile), f32_tile);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_s0, 4 * nv);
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
    const uint32_t conv_w_addr = get_arg_val<uint32_t>(2);
    const uint32_t core = get_arg_val<uint32_t>(3);
    const auto out = TensorAccessor(out_args, out_addr, out_tile);
    const auto state = TensorAccessor(state_args, state_addr, f32_tile);
    const auto conv_w = TensorAccessor(conv_w_args, conv_w_addr, conv_w_page);

    const uint32_t scratch = (get_write_ptr(cb_scratch) + 63) & ~63U;  // 64 B of bf16, the q, k staging, zeros
    const uint32_t bf16_l1 = scratch;
    const uint32_t staging = scratch + 64;  // 4 KiB: the q, k conv_w slices
    const uint32_t zeros = staging + 4096;  // a tile of zeros
    volatile tt_l1_ptr uint16_t* bf = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(bf16_l1);

    cb_wait_front(cb_units, 1);
    volatile tt_l1_ptr uint32_t* rec = words(get_read_ptr(cb_units));
    const uint32_t count = rec[0];
    const uint32_t nv = 4 / rec[1];
    const uint32_t mask = rec[2];
    constexpr uint32_t ratio = hv / hk;
    // The q, k weights one key head ahead: cb_wqk holds two sets, compute pops a set when the next key head starts.
    uint32_t built = 0;  // unit 0 always starts a key head
    const auto build_next = [&](uint32_t from) {
        for (uint32_t m = from; m < count; ++m) {
            if (rec[4 + (8 * m) + 6] != 0) {
                qk_weights(conv_w, rec[4 + (8 * m) + 4] / ratio, staging);
                built = m;
                return;
            }
        }
        built = count;
    };
    if (count > 0) {
        build_next(0);
        build_next(1);
        // the state reads once the reader's first conv inputs have landed: 2 MB from every core would delay them
        volatile tt_l1_ptr uint32_t* fed = words(get_semaphore(sem_fed));
        noc_semaphore_wait(fed, 1);
        noc_semaphore_set(fed, 0);
    }
    for (uint32_t n = 0; n < count && n < 2; ++n) {
        read_state(state, rec, n, nv);
    }

    // +0 into the rows in no part: runs of zero face rows, in byte order (face f, row i at (256f + 16i) · esz)
    for (uint32_t i = 0; i < out_tile / 4; ++i) {
        words(zeros)[i] = 0;
    }
    for (uint32_t c = core; c < hv * 4; c += num_cores) {
        uint32_t run = 0;  // face rows in the current run
        for (uint32_t k = 0; k <= 64; ++k) {
            const uint32_t r = (16 * (k >> 5)) + (k & 15);  // face k >> 4, row k & 15: tile row
            const bool zero = k < 64 && ((mask >> r) & 1U) == 0;
            if (zero) {
                ++run;
            } else if (run > 0) {
                noc_async_write(zeros, out.get_noc_addr(c, (k - run) * face_row), run * face_row);
                run = 0;
            }
        }
    }

    for (uint32_t n = 0; n < count; ++n) {
        volatile tt_l1_ptr uint32_t* u = rec + 4 + (8 * n);
        const uint32_t set = u[0], first_row = u[1], rows = u[2], commit = u[3], head = u[4], strip = u[5];
        const uint32_t block = ((set * hv) + head) * 4;
        if (n > 0 && n == built) {
            build_next(n + 1);  // after compute's pop of the set before unit n's
        }
        for (uint32_t r = 0; r < rows; ++r) {
            DeviceZoneScopedN("wr-row");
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
        if (n + 2 < count) {
            read_state(state, rec, n + 2, nv);
        }
    }
    noc_async_write_barrier();
    cb_pop_front(cb_units, 1);
}
