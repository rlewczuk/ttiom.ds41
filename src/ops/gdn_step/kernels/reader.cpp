// SPDX-License-Identifier: Apache-2.0

// gdn_step's reader (BRISC, NOC 0). Started from TTNN's reader_fused_recurrent_gated_delta_rule.cpp
// (ttnn/cpp/ttnn/operations/transformer/fused_recurrent_gated_delta_rule/device/kernels/, tt-metal 670c211f1e): its
// per-head initial state read and per-token reads into fp32 CBs; the table, the conv inputs and the history are new.
//
// Every core reads the part table and derives its units (partition.hpp mirrors the formulas on the host): strips S
// per value head, units (part, head, strip) of weight rows dealt to core floor(P_u · cores / T). It hands them to
// compute (cb_units_c) and the writer (cb_units_w): count, S, the mask of rows in a part, then per unit set,
// first_row, rows, commit, head, strip.
//
// Per unit (key head i = head / (H_v / H_k), nv = 4 / S tiles of V, strip columns s · 32nv … ):
//   window   the conv inputs of its channels, fp32 bits as given (bf16 widened by << 16, exact): rows 0-2 the set's
//            history (conv_state rows 3n …, 64-B aligned slices), row 3 + r the part's row r (from whole qkv tiles);
//            channels q 0-127, k 128-255, v 256 … (row stride 384)
//   cb_wqk   8 conv weight tiles of q and k in column form: channel r of block b in row r, tap j in column j
//   cb_wv    nv conv weight tiles of v in row form: tap j in row j, the 32 channels in the columns
//   cb_s0    the state tiles of (set, head) at the strip's tile columns, k block b of column j at 4j + b
//   per row  cb_tqk (8, column form) and cb_tv (nv, row form): taps j = window rows r … r + 3 of the channels;
//            cb_gb: g of (row, head) in column 0 of every row of tile 0, β at (0, 0) of tile 1
// Taps and weight tiles are zero outside their taps: every CB page is zeroed once and each CB holds one form.
//
// History in place: the unit (part, i · H_v / H_k, 0) owns key head i's q and k channels, every unit its v strip.
// An owner with commit > 0 keeps window rows commit … commit + 2 of its channels in its slot. After its last read,
// every reader adds 1 to core 0's counter; core 0's reader waits for all cores and multicasts the go; then each
// reader writes its slots to conv_state. Nothing waits on the go but these writes.
//
// Runtime args: qkv, g, beta, conv_w, parts, state, conv_state addresses, this core's index, sender (1 on core 0),
// core 0's NoC x, y, the multicast rectangle's NoC start x, y and end x, y.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/debug/assert.h"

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
constexpr uint32_t cb_gb = get_compile_time_arg_val(12);
constexpr uint32_t cb_one = get_compile_time_arg_val(13);
constexpr uint32_t cb_units_c = get_compile_time_arg_val(14);
constexpr uint32_t cb_units_w = get_compile_time_arg_val(15);
constexpr uint32_t cb_scratch = get_compile_time_arg_val(16);
constexpr uint32_t sem_count = get_compile_time_arg_val(17);
constexpr uint32_t sem_go = get_compile_time_arg_val(18);
constexpr uint32_t sem_one = get_compile_time_arg_val(19);
constexpr uint32_t pages_tqk = get_compile_time_arg_val(20);  // CB pages, zeroed at start
constexpr uint32_t pages_tv = get_compile_time_arg_val(21);
constexpr uint32_t conv_w_page = get_compile_time_arg_val(22);  // aligned page bytes
constexpr uint32_t parts_page = get_compile_time_arg_val(23);
constexpr uint32_t conv_state_page = get_compile_time_arg_val(24);
constexpr auto qkv_args = TensorAccessorArgs<25>();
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

// The scratch CB's layout, 64-B aligned: table, g and β tiles, qkv tiles, conv_w rows, window, history slots.
constexpr uint32_t off_table = 0;
constexpr uint32_t off_gb = 512;
constexpr uint32_t off_tiles = off_gb + (2 * f32_tile);
constexpr uint32_t off_weights = off_tiles + (12 * f32_tile);
constexpr uint32_t off_window = off_weights + (4 * row_bytes);
constexpr uint32_t off_slots = off_window + ((3 + 32) * row_bytes);

// Element (r, c) of a 32 x 32 tile, in elements: faces of 16 x 16, row-major in each.
constexpr uint32_t at(uint32_t r, uint32_t c) {
    return ((((r >> 4) * 2) + (c >> 4)) * 256) + ((r & 15) * 16) + (c & 15);
}

inline uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

inline volatile tt_l1_ptr uint32_t* words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

inline uint32_t widen(uint32_t addr, uint32_t i, bool bf16) {
    if (bf16) {
        return static_cast<uint32_t>(reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr)[i]) << 16;
    }
    return words(addr)[i];
}

void zero(uint32_t addr, uint32_t bytes) {
    volatile tt_l1_ptr uint32_t* w = words(addr);
    for (uint32_t i = 0; i < bytes / 4; ++i) {
        w[i] = 0;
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
    const auto state = TensorAccessor(state_args, state_addr, f32_tile);
    const auto conv_state = TensorAccessor(conv_state_args, conv_state_addr, conv_state_page);

    const uint32_t scratch = (get_write_ptr(cb_scratch) + 63) & ~63U;
    const uint32_t table_l1 = scratch + off_table;
    const uint32_t gb_l1 = scratch + off_gb;
    const uint32_t tiles_l1 = scratch + off_tiles;
    const uint32_t weights_l1 = scratch + off_weights;
    const uint32_t window_l1 = scratch + off_window;
    const uint32_t slots_l1 = scratch + off_slots;

    // The taps and weight CBs, zeroed once; then the ones tile.
    zero(get_write_ptr(cb_tqk), pages_tqk * f32_tile);
    zero(get_write_ptr(cb_tv), pages_tv * f32_tile);
    zero(get_write_ptr(cb_wqk), 8 * f32_tile);
    zero(get_write_ptr(cb_wv), 4 * f32_tile);
    cb_reserve_back(cb_one, 1);
    {
        volatile tt_l1_ptr uint32_t* one = words(get_write_ptr(cb_one));
        for (uint32_t i = 0; i < 1024; ++i) {
            one[i] = 0x3F800000U;
        }
    }
    cb_push_back(cb_one, 1);

    // The table, the strips and this core's units (partition.hpp).
    noc_async_read(parts.get_noc_addr(0), table_l1, 512);
    noc_async_read_barrier();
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
        for (uint32_t p = 0; p < n_parts; ++p) {
            const uint32_t rows = table[(4 * p) + 2];
            const uint32_t first = lo > base ? ceil_div(lo - base, rows) : 0;
            uint32_t end = hi > base ? ceil_div(hi - base, rows) : 0;
            end = end < per_part ? end : per_part;
            for (uint32_t k = first; k < end; ++k) {
                ASSERT(count < max_units);  // partition.hpp's bound
                volatile tt_l1_ptr uint32_t* u = rec + header_words + (count * record_words);
                u[0] = table[4 * p];
                u[1] = table[(4 * p) + 1];
                u[2] = rows;
                u[3] = table[(4 * p) + 3];
                u[4] = k / strips;
                u[5] = k % strips;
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

    constexpr uint32_t ratio = hv / hk;
    constexpr uint32_t v_base = 2 * hk * 128;  // v's first channel
    volatile tt_l1_ptr uint32_t* window = words(window_l1);
    for (uint32_t n = 0; n < count; ++n) {
        volatile tt_l1_ptr uint32_t* u = rec + header_words + (n * record_words);
        const uint32_t set = u[0], first_row = u[1], rows = u[2], commit = u[3], head = u[4], strip = u[5];
        const uint32_t key = head / ratio;
        const uint32_t q_ch = 128 * key, k_ch = (hk * 128) + (128 * key),
                       v_ch = v_base + (128 * head) + (strip * width);

        // conv weights: rows 0-3 of the unit's channels, then into the weight tiles
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t dst = weights_l1 + (j * row_bytes);
            noc_async_read(conv_w.get_noc_addr(j, q_ch * conv_esz), dst, 128 * conv_esz);
            noc_async_read(conv_w.get_noc_addr(j, k_ch * conv_esz), dst + 512, 128 * conv_esz);
            noc_async_read(conv_w.get_noc_addr(j, v_ch * conv_esz), dst + 1024, width * conv_esz);
        }
        // history: the set's 3 rows of the unit's channels
        for (uint32_t j = 0; j < 3; ++j) {
            const uint32_t page = (3 * set) + j;
            const uint32_t dst = window_l1 + (j * row_bytes);
            noc_async_read(conv_state.get_noc_addr(page, q_ch * 4), dst, 512);
            noc_async_read(conv_state.get_noc_addr(page, k_ch * 4), dst + 512, 512);
            noc_async_read(conv_state.get_noc_addr(page, v_ch * 4), dst + 1024, width * 4);
        }
        // qkv: the 8 + nv tiles of the unit's channels (one tile row), g and β of its head
        for (uint32_t b = 0; b < 4; ++b) {
            noc_async_read(qkv.get_noc_addr((q_ch / 32) + b), tiles_l1 + (b * f32_tile), qkv_tile);
            noc_async_read(qkv.get_noc_addr((k_ch / 32) + b), tiles_l1 + ((4 + b) * f32_tile), qkv_tile);
        }
        for (uint32_t j = 0; j < nv; ++j) {
            noc_async_read(qkv.get_noc_addr((v_ch / 32) + j), tiles_l1 + ((8 + j) * f32_tile), qkv_tile);
        }
        noc_async_read(g.get_noc_addr(head / 32), gb_l1, f32_tile);
        noc_async_read(beta.get_noc_addr(head / 32), gb_l1 + f32_tile, f32_tile);
        noc_async_read_barrier();

        // the part's rows into window rows 3 …
        for (uint32_t t = 0; t < 8 + nv; ++t) {
            const uint32_t col0 = t < 8 ? 32 * t : 256 + (32 * (t - 8));
            const uint32_t src = tiles_l1 + (t * f32_tile);
            for (uint32_t r = 0; r < rows; ++r) {
                volatile tt_l1_ptr uint32_t* dst = window + ((3 + r) * row_floats) + col0;
                for (uint32_t c = 0; c < 32; ++c) {
                    dst[c] = widen(src, at(first_row + r, c), qkv_bf16);
                }
            }
        }

        cb_reserve_back(cb_wqk, 8);
        {
            volatile tt_l1_ptr uint32_t* w = words(get_write_ptr(cb_wqk));
            // a staged conv_w row holds q at byte 0, k at byte 512, v at byte 1024, in conv_w's element size
            for (uint32_t b = 0; b < 8; ++b) {
                const uint32_t e0 = b < 4 ? 32 * b : (512 / conv_esz) + (32 * (b - 4));
                for (uint32_t j = 0; j < 4; ++j) {
                    const uint32_t src = weights_l1 + (j * row_bytes);
                    for (uint32_t r = 0; r < 32; ++r) {
                        w[(b * 1024) + at(r, j)] = widen(src, e0 + r, conv_bf16);
                    }
                }
            }
        }
        cb_push_back(cb_wqk, 8);
        cb_reserve_back(cb_wv, nv);
        {
            volatile tt_l1_ptr uint32_t* w = words(get_write_ptr(cb_wv));
            for (uint32_t t = 0; t < nv; ++t) {
                for (uint32_t j = 0; j < 4; ++j) {
                    const uint32_t src = weights_l1 + (j * row_bytes);
                    for (uint32_t c = 0; c < 32; ++c) {
                        w[(t * 1024) + at(j, c)] = widen(src, (1024 / conv_esz) + (32 * t) + c, conv_bf16);
                    }
                }
            }
        }
        cb_push_back(cb_wv, nv);

        // the state tiles of (set, head) at the strip's tile columns
        cb_reserve_back(cb_s0, 4 * nv);
        {
            const uint32_t dst = get_write_ptr(cb_s0);
            const uint32_t block = ((set * hv) + head) * 4;
            for (uint32_t j = 0; j < nv; ++j) {
                for (uint32_t b = 0; b < 4; ++b) {
                    noc_async_read(
                        state.get_noc_addr(((block + b) * 4) + (strip * nv) + j),
                        dst + (((4 * j) + b) * f32_tile),
                        f32_tile);
                }
            }
            noc_async_read_barrier();
        }
        cb_push_back(cb_s0, 4 * nv);

        // the history slot: window rows commit … commit + 2 of the owned channels
        if (commit > 0) {
            volatile tt_l1_ptr uint32_t* slot = words(slots_l1 + (n * slot_bytes));
            const bool owns_qk = strip == 0 && head % ratio == 0;
            for (uint32_t j = 0; j < 3; ++j) {
                const uint32_t from = owns_qk ? 0 : 256;
                for (uint32_t c = from; c < 256 + width; ++c) {
                    slot[(j * row_floats) + c] = window[((commit + j) * row_floats) + c];
                }
            }
        }

        // per row: the taps, g and β
        volatile tt_l1_ptr uint32_t* gt = words(gb_l1);
        volatile tt_l1_ptr uint32_t* bt = words(gb_l1 + f32_tile);
        for (uint32_t r = 0; r < rows; ++r) {
            cb_reserve_back(cb_tqk, 8);
            volatile tt_l1_ptr uint32_t* tq = words(get_write_ptr(cb_tqk));
            for (uint32_t b = 0; b < 8; ++b) {
                for (uint32_t j = 0; j < 4; ++j) {
                    volatile tt_l1_ptr uint32_t* src = window + ((r + j) * row_floats) + (32 * b);
                    for (uint32_t c = 0; c < 32; ++c) {
                        tq[(b * 1024) + at(c, j)] = src[c];
                    }
                }
            }
            cb_push_back(cb_tqk, 8);
            cb_reserve_back(cb_tv, nv);
            volatile tt_l1_ptr uint32_t* tv = words(get_write_ptr(cb_tv));
            for (uint32_t t = 0; t < nv; ++t) {
                for (uint32_t j = 0; j < 4; ++j) {
                    volatile tt_l1_ptr uint32_t* src = window + ((r + j) * row_floats) + 256 + (32 * t);
                    for (uint32_t c = 0; c < 32; ++c) {
                        tv[(t * 1024) + at(j, c)] = src[c];
                    }
                }
            }
            cb_push_back(cb_tv, nv);
            cb_reserve_back(cb_gb, 2);
            volatile tt_l1_ptr uint32_t* gbt = words(get_write_ptr(cb_gb));
            const uint32_t gv = gt[at(first_row + r, head % 32)];
            for (uint32_t k = 0; k < 32; ++k) {
                gbt[at(k, 0)] = gv;
            }
            gbt[1024 + at(0, 0)] = bt[at(first_row + r, head % 32)];
            cb_push_back(cb_gb, 2);
        }
    }

    // The barrier: every core's history reads are done; then the owned slots go to conv_state.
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
