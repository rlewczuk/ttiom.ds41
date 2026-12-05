// SPDX-License-Identifier: Apache-2.0

// gdn_step's reader (NCRISC). Started from TTNN's
// reader_fused_recurrent_gated_delta_rule.cpp
// (ttnn/cpp/ttnn/operations/transformer/fused_recurrent_gated_delta_rule/device/kernels/, tt-metal 670c211f1e): its
// per-head initial state read and per-token reads into fp32 CBs; the table, the conv inputs and the history are new.
//
// Every core reads the part table and derives its units (partition.hpp mirrors the formulas on the host): strips S
// per value head, units (part, head, strip) of weight rows dealt to core floor(P_u · cores / T). It hands them to
// compute (cb_units_c) and the writer (cb_units_w): count, S, the mask of rows in a part, then per unit set,
// first_row, rows, commit, head, strip, 1 where the unit's key head differs from the unit before's (new q, k
// weights), and 1 where a one-row unit has the part and key head of the unit before (its q̂, k̂ are reused: no q, k
// reads or taps).
//
// Per unit (key head i = head / (H_v / H_k), nv = 4 / S tiles of V, strip columns s · 32nv … ):
//   window   the conv inputs of its channels, fp32 bits as given (bf16 widened by << 16, exact): rows 0-2 the set's
//            history (conv_state rows 3n …, 64-B aligned slices), row 3 + r the part's row r (from its qkv tiles'
//            rows); channels q 0-127, k 128-255, v 256 … (row stride 384)
//   (cb_wqk, the q and k conv weights at a new key head, is the writer's, in the row layout below)
//   cb_wv    the v conv weights, 1 tile in compute's row layout (compute.cpp: tap j of tile column t in row 4t + j
//            of faces 0 and 1)
//   (cb_s0, the state tiles, is the writer's)
//   per row  cb_tqk (2 tiles, the q, k taps, row layout: 4 tile columns), cb_tv (the v taps, g in entry 16, β in
//            24): taps j = window rows r … r + 3 of the channels
// Word moves are plain loads and stores at compile-time offsets (the RISC's volatile word loop cost ≈ 20 cycles a
// word).
//
// History in place: the unit (part, i · H_v / H_k, 0) owns key head i's q and k channels, every unit its v strip.
// An owner with commit > 0 keeps window rows commit … commit + 2 of its channels in its slot. After its last read,
// every reader adds 1 to core 0's counter; core 0's reader waits for all cores and multicasts the go; then each
// reader writes its slots to conv_state. Nothing waits on the go but these writes.
//
// Runtime args: qkv, g, beta, conv_w, parts, state (unused: the writer's), conv_state addresses, this core's index,
// sender (1 on core 0), core 0's NoC x, y, the multicast rectangle's NoC start x, y and end x, y.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/debug/assert.h"
#include "api/debug/kernel_profiler.hpp"

constexpr uint32_t hk = get_compile_time_arg_val(0);
constexpr uint32_t hv = get_compile_time_arg_val(1);
constexpr uint32_t channels = get_compile_time_arg_val(2);
constexpr uint32_t num_cores = get_compile_time_arg_val(3);
constexpr uint32_t max_units = get_compile_time_arg_val(4);
constexpr bool qkv_bf16 = get_compile_time_arg_val(5) != 0;
constexpr bool conv_bf16 = get_compile_time_arg_val(6) != 0;
constexpr uint32_t cb_tqk = get_compile_time_arg_val(7);
constexpr uint32_t cb_tv = get_compile_time_arg_val(8);
constexpr uint32_t cb_wqk = get_compile_time_arg_val(9);
constexpr uint32_t cb_wv = get_compile_time_arg_val(10);
constexpr uint32_t cb_s0 = get_compile_time_arg_val(11);
constexpr uint32_t cb_units_c = get_compile_time_arg_val(12);
constexpr uint32_t cb_units_w = get_compile_time_arg_val(13);
constexpr uint32_t cb_scratch = get_compile_time_arg_val(14);
constexpr uint32_t sem_count = get_compile_time_arg_val(15);
constexpr uint32_t sem_go = get_compile_time_arg_val(16);
constexpr uint32_t sem_one = get_compile_time_arg_val(17);
constexpr uint32_t sem_fed = get_compile_time_arg_val(18);
constexpr uint32_t conv_w_page = get_compile_time_arg_val(19);  // aligned page bytes
constexpr uint32_t parts_page = get_compile_time_arg_val(20);
constexpr uint32_t conv_state_page = get_compile_time_arg_val(21);
constexpr auto qkv_args = TensorAccessorArgs<22>();
constexpr auto g_args = TensorAccessorArgs<qkv_args.next_compile_time_args_offset()>();
constexpr auto beta_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
constexpr auto conv_w_args = TensorAccessorArgs<beta_args.next_compile_time_args_offset()>();
constexpr auto parts_args = TensorAccessorArgs<conv_w_args.next_compile_time_args_offset()>();
constexpr auto state_args = TensorAccessorArgs<parts_args.next_compile_time_args_offset()>();
constexpr auto conv_state_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();

constexpr uint32_t f32_tile = 4096;
constexpr uint32_t qkv_tile = qkv_bf16 ? 2048 : 4096;
constexpr uint32_t conv_esz = conv_bf16 ? 2 : 4;
constexpr uint32_t row_floats = 384;  // a window row: q 128, k 128, v up to 128
constexpr uint32_t row_bytes = row_floats * 4;
constexpr uint32_t slot_bytes = 3 * row_bytes;
constexpr uint32_t record_words = 8;
constexpr uint32_t header_words = 4;

// The scratch CB's layout, 64-B aligned: table, g and β tiles, qkv tiles, conv_w rows as given, window, history
// slots.
constexpr uint32_t off_table = 0;
constexpr uint32_t off_gb = 512;
constexpr uint32_t off_tiles = off_gb + (2 * f32_tile);
constexpr uint32_t off_weights = off_tiles + (12 * f32_tile);
constexpr uint32_t off_window = off_weights + (4 * row_bytes);
constexpr uint32_t off_slots = off_window + ((3 + 32) * row_bytes);

using word = uint32_t;
using l1_words = tt_l1_ptr word*;

inline void compiler_fence() { asm volatile("" ::: "memory"); }

inline uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

inline volatile tt_l1_ptr uint32_t* words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

// 8 elements from byte address src (bf16: 4-B aligned) as fp32 words; every load before any store of the caller.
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

// n (a multiple of 8) elements from byte address src to fp32 words at dst.
template <bool bf16>
inline void widen(l1_words dst, uint32_t src, uint32_t n) {
    constexpr uint32_t esz = bf16 ? 2 : 4;
    for (uint32_t i = 0; i < n; i += 8) {
        word v[8];
        load8<bf16>(v, src + (i * esz));
#pragma GCC unroll 8
        for (uint32_t k = 0; k < 8; ++k) {
            dst[i + k] = v[k];
        }
    }
}

// nv tile columns of 32 channels of 4 rows (byte addresses r[j] of channel 0, tap j) into compute's row layout: tap
// j of column t in row 4t + j of faces 0 (channels 0-15) and 1 (16-31).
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

// A qkv tile's rows first … first + rows − 1 into dst at their places in the tile: the whole tile, or for a few rows
// the 64-B chunks of their face rows (most cores read every tile of their key head: fewer bytes, less contention).
template <typename Accessor>
inline void read_rows(const Accessor& qkv, uint32_t page, uint32_t dst, uint32_t first, uint32_t rows) {
    if (rows > 4) {
        noc_async_read(qkv.get_noc_addr(page), dst, qkv_tile);
        return;
    }
    constexpr uint32_t esz = qkv_tile / 1024;
    for (uint32_t row = first; row < first + rows; ++row) {
        const uint32_t off = ((((row >> 4) * 512) + ((row & 15) * 16)) * esz) & ~63U;
        noc_async_read(qkv.get_noc_addr(page, off), dst + off, 64);
        noc_async_read(qkv.get_noc_addr(page, off + (256 * esz)), dst + off + (256 * esz), 64);
    }
}

void kernel_main() {
    uint32_t arg = 0;
    const uint32_t qkv_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t g_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t beta_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t conv_w_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t parts_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t state_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t conv_state_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t core = get_arg_val<uint32_t>(arg++);
    const uint32_t sender = get_arg_val<uint32_t>(arg++);
    const uint32_t sender_x = get_arg_val<uint32_t>(arg++);
    const uint32_t sender_y = get_arg_val<uint32_t>(arg++);
    const uint32_t mc_x0 = get_arg_val<uint32_t>(arg++);
    const uint32_t mc_y0 = get_arg_val<uint32_t>(arg++);
    const uint32_t mc_x1 = get_arg_val<uint32_t>(arg++);
    const uint32_t mc_y1 = get_arg_val<uint32_t>(arg++);

    const auto qkv = TensorAccessor(qkv_args, qkv_addr, qkv_tile);
    const auto g = TensorAccessor(g_args, g_addr, f32_tile);
    const auto beta = TensorAccessor(beta_args, beta_addr, f32_tile);
    const auto conv_w = TensorAccessor(conv_w_args, conv_w_addr, conv_w_page);
    const auto parts = TensorAccessor(parts_args, parts_addr, parts_page);
    const auto conv_state = TensorAccessor(conv_state_args, conv_state_addr, conv_state_page);

    const uint32_t scratch = (get_write_ptr(cb_scratch) + 63) & ~63U;
    const uint32_t table_l1 = scratch + off_table;
    const uint32_t gb_l1 = scratch + off_gb;
    const uint32_t tiles_l1 = scratch + off_tiles;
    const uint32_t weights_l1 = scratch + off_weights;
    const uint32_t window_l1 = scratch + off_window;
    const uint32_t slots_l1 = scratch + off_slots;

    // The table, the strips and this core's units (partition.hpp).
    noc_async_read(parts.get_noc_addr(0), table_l1, 512);
    noc_async_read_barrier();
    constexpr uint32_t ratio = hv / hk;
    volatile tt_l1_ptr uint32_t* table = words(table_l1);
    uint32_t n_parts = 0;
    uint32_t sum = 0, most = 0, mask = 0;
    while (n_parts < 32 && table[(4 * n_parts) + 2] != 0) {
        const uint32_t rows = table[(4 * n_parts) + 2];
        sum += rows;
        most = rows > most ? rows : most;
        mask |= (rows == 32 ? ~0U : ((1U << rows) - 1U)) << table[(4 * n_parts) + 1];
        ++n_parts;
    }
    uint32_t strips = 4;
    if (n_parts > 0 && sum * hv >= most * num_cores) {
        strips = 1;
    } else if (n_parts > 0 && 2 * sum * hv >= most * num_cores) {
        strips = 2;
    }
    const uint32_t nv = 4 / strips;
    const uint32_t width = 32 * nv;
    const uint32_t per_part = hv * strips;
    const uint32_t total = sum * per_part;

    cb_reserve_back(cb_units_c, 1);
    cb_reserve_back(cb_units_w, 1);
    volatile tt_l1_ptr uint32_t* rec = words(get_write_ptr(cb_units_c));
    uint32_t count = 0;
    if (total > 0) {
        const uint32_t lo = ceil_div(core * total, num_cores);
        const uint32_t hi = ceil_div((core + 1) * total, num_cores);
        uint32_t base = 0;
        uint32_t last_key = ~0U, last_part = ~0U;
        for (uint32_t p = 0; p < n_parts; ++p) {
            const uint32_t rows = table[(4 * p) + 2];
            const uint32_t first = lo > base ? ceil_div(lo - base, rows) : 0;
            uint32_t end = hi > base ? ceil_div(hi - base, rows) : 0;
            end = end < per_part ? end : per_part;
            for (uint32_t k = first; k < end; ++k) {
                ASSERT(count < max_units);  // partition.hpp's bound
                volatile tt_l1_ptr uint32_t* u = rec + header_words + (count * record_words);
                const uint32_t head = k / strips;
                u[0] = table[4 * p];
                u[1] = table[(4 * p) + 1];
                u[2] = rows;
                u[3] = table[(4 * p) + 3];
                u[4] = head;
                u[5] = k % strips;
                u[6] = head / ratio != last_key ? 1 : 0;
                u[7] = rows == 1 && p == last_part && head / ratio == last_key ? 1 : 0;
                last_key = head / ratio;
                last_part = p;
                ++count;
            }
            base += rows * per_part;
        }
    }
    rec[0] = count;
    rec[1] = strips;
    rec[2] = mask;
    {
        volatile tt_l1_ptr uint32_t* w = words(get_write_ptr(cb_units_w));
        for (uint32_t i = 0; i < header_words + (count * record_words); ++i) {
            w[i] = rec[i];
        }
    }
    cb_push_back(cb_units_c, 1);
    cb_push_back(cb_units_w, 1);

    constexpr uint32_t v_base = 2 * hk * 128;  // v's first channel
    const l1_words window = reinterpret_cast<l1_words>(window_l1);
    for (uint32_t n = 0; n < count; ++n) {
        volatile tt_l1_ptr uint32_t* u = rec + header_words + (n * record_words);
        const uint32_t set = u[0], first_row = u[1], rows = u[2], commit = u[3], head = u[4], strip = u[5];
        const bool shared = u[7] != 0;  // one row, q̂ and k̂ of the unit before: no q, k inputs
        const uint32_t key = head / ratio;
        const uint32_t q_ch = 128 * key, k_ch = (hk * 128) + (128 * key),
                       v_ch = v_base + (128 * head) + (strip * width);

        {
            DeviceZoneScopedN("rd-reads");
            // conv weights: rows 0-3 of the unit's v channels
            for (uint32_t j = 0; j < 4; ++j) {
                const uint32_t dst = weights_l1 + (j * row_bytes);
                noc_async_read(conv_w.get_noc_addr(j, v_ch * conv_esz), dst + 1024, width * conv_esz);
            }
            // history: the set's 3 rows of the unit's channels
            for (uint32_t j = 0; j < 3; ++j) {
                const uint32_t page = (3 * set) + j;
                const uint32_t dst = window_l1 + (j * row_bytes);
                if (!shared) {
                    noc_async_read(conv_state.get_noc_addr(page, q_ch * 4), dst, 512);
                    noc_async_read(conv_state.get_noc_addr(page, k_ch * 4), dst + 512, 512);
                }
                noc_async_read(conv_state.get_noc_addr(page, v_ch * 4), dst + 1024, width * 4);
            }
            // qkv: the 8 + nv tiles of the unit's channels (one tile row), g and β of its head
            for (uint32_t t = shared ? 8 : 0; t < 8 + nv; ++t) {
                const uint32_t page = t < 4 ? (q_ch / 32) + t : t < 8 ? (k_ch / 32) + t - 4 : (v_ch / 32) + t - 8;
                read_rows(qkv, page, tiles_l1 + (t * f32_tile), first_row, rows);
            }
            // g and β: the face row of (row, head) for each of the unit's rows, at its offset in the tile
            for (uint32_t r = 0; r < rows; ++r) {
                const uint32_t row = first_row + r;
                const uint32_t e = (((row >> 4) * 512) + ((row & 15) * 16) + (((head % 32) >> 4) * 256)) * 4;
                noc_async_read(g.get_noc_addr(head / 32, e), gb_l1 + e, 64);
                noc_async_read(beta.get_noc_addr(head / 32, e), gb_l1 + f32_tile + e, 64);
            }
            {
                DeviceZoneScopedN("rd-wait");
                noc_async_read_barrier();
            }
            compiler_fence();
            if (n == 0) {
                *words(get_semaphore(sem_fed)) = 1;  // the writer's state reads may start (they would delay these)
            }
        }

        {
            DeviceZoneScopedN("rd-relayout");
            // the part's rows into window rows 3 …: row R of a tile is face row R & 15 of faces 2(R >> 4), + 1
            for (uint32_t t = shared ? 8 : 0; t < 8 + nv; ++t) {
                const uint32_t col0 = t < 8 ? 32 * t : 256 + (32 * (t - 8));
                const uint32_t src = tiles_l1 + (t * f32_tile);
                for (uint32_t r = 0; r < rows; ++r) {
                    const uint32_t row = first_row + r;
                    const uint32_t e = ((row >> 4) * 512) + ((row & 15) * 16);
                    l1_words d = window + ((3 + r) * row_floats) + col0;
                    widen<qkv_bf16>(d, src + (e * (qkv_tile / 1024)), 16);
                    widen<qkv_bf16>(d + 16, src + ((e + 256) * (qkv_tile / 1024)), 16);
                }
            }
            // the v weights into their tile (the writer makes the q, k ones); a staged conv_w row holds v at byte 1024
            cb_reserve_back(cb_wv, 1);
            {
                const uint32_t o = weights_l1 + 1024;
                const uint32_t r[4] = {o, o + row_bytes, o + (2 * row_bytes), o + (3 * row_bytes)};
                row_tile<conv_bf16>(reinterpret_cast<l1_words>(get_write_ptr(cb_wv)), r, nv);
            }
            compiler_fence();
            cb_push_back(cb_wv, 1);
        }

        // the history slot: window rows commit … commit + 2 (the owned channels are written from it), by one local
        // NoC read: the next unit's history reads overwrite the window
        if (commit > 0) {
            noc_async_read(get_noc_addr(window_l1 + (commit * row_bytes)), slots_l1 + (n * slot_bytes), slot_bytes);
            noc_async_read_barrier();
        }

        // per row: the taps, g and β
        const l1_words gt = reinterpret_cast<l1_words>(gb_l1);
        const l1_words bt = reinterpret_cast<l1_words>(gb_l1 + f32_tile);
        const uint32_t hc = head % 32;
        for (uint32_t r = 0; r < rows; ++r) {
            DeviceZoneScopedN("rd-row");
            const uint32_t w0 = window_l1 + (r * row_bytes);
            const uint32_t wq[4] = {w0, w0 + row_bytes, w0 + (2 * row_bytes), w0 + (3 * row_bytes)};
            const uint32_t wk[4] = {wq[0] + 512, wq[1] + 512, wq[2] + 512, wq[3] + 512};
            const uint32_t wv[4] = {wq[0] + 1024, wq[1] + 1024, wq[2] + 1024, wq[3] + 1024};
            if (!shared) {
                cb_reserve_back(cb_tqk, 2);
                const l1_words tq = reinterpret_cast<l1_words>(get_write_ptr(cb_tqk));
                row_tile<false>(tq, wq, 4);
                row_tile<false>(tq + 1024, wk, 4);
                compiler_fence();
                cb_push_back(cb_tqk, 2);
            }
            cb_reserve_back(cb_tv, 1);
            const l1_words tv = reinterpret_cast<l1_words>(get_write_ptr(cb_tv));
            row_tile<false>(tv, wv, nv);
            const uint32_t row = first_row + r;
            const uint32_t e = ((row >> 4) * 512) + ((row & 15) * 16) + ((hc >> 4) * 256) + (hc & 15);
            const word gv = gt[e], bv = bt[e];
#pragma GCC unroll 16
            for (uint32_t k = 0; k < 64; ++k) {
                tv[512 + k] = gv;  // face 2, rows 0-3: entries 16, 17
                tv[768 + k] = bv;  // face 3, rows 0-3: entries 24, 25
            }
            compiler_fence();
            cb_push_back(cb_tv, 1);
        }
    }

    // The barrier: every core's history reads are done; then the owned slots go to conv_state.
    DeviceZoneScopedN("rd-end");
    const uint32_t count_addr = get_semaphore(sem_count);
    const uint32_t go_addr = get_semaphore(sem_go);
    const uint32_t one_addr = get_semaphore(sem_one);
    volatile tt_l1_ptr uint32_t* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(go_addr);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr) = 1;
    noc_semaphore_inc(get_noc_addr(sender_x, sender_y, count_addr), 1);
    if (sender != 0) {
        volatile tt_l1_ptr uint32_t* cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(count_addr);
        noc_semaphore_wait(cnt, num_cores);
        noc_semaphore_set(cnt, 0);
        noc_semaphore_set_multicast_loopback_src(
            one_addr, get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, go_addr), num_cores);
        noc_async_write_barrier();
    }
    noc_semaphore_wait(go, 1);
    noc_semaphore_set(go, 0);
    for (uint32_t n = 0; n < count; ++n) {
        volatile tt_l1_ptr uint32_t* u = rec + header_words + (n * record_words);
        const uint32_t set = u[0], commit = u[3], head = u[4], strip = u[5];
        if (commit == 0) {
            continue;
        }
        const uint32_t key = head / ratio;
        const uint32_t slot = slots_l1 + (n * slot_bytes);
        const bool owns_qk = strip == 0 && head % ratio == 0;
        for (uint32_t j = 0; j < 3; ++j) {
            const uint32_t page = (3 * set) + j;
            const uint32_t src = slot + (j * row_bytes);
            if (owns_qk) {
                noc_async_write(src, conv_state.get_noc_addr(page, 128 * key * 4), 512);
                noc_async_write(src + 512, conv_state.get_noc_addr(page, ((hk * 128) + (128 * key)) * 4), 512);
            }
            noc_async_write(
                src + 1024, conv_state.get_noc_addr(page, (v_base + (128 * head) + (strip * width)) * 4), width * 4);
        }
    }
    noc_async_write_barrier();
}
