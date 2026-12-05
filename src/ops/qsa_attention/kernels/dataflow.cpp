// SPDX-License-Identifier: Apache-2.0
//
// qsa_attention's data movement, one source for both RISCs (compile-time arg 0, the role), so the gather exists once.
//   role 0 (BRISC, NoC 0): walks this core's tasks (partition.hpp) and hands them to compute (cb_ctrl) and role 1
//     (cb_task); per unit the q block, each chunk's mask and K; per merge its pieces' partials pulled from their
//     cores' pools.
//   role 1 (NCRISC, NoC 1): per unit each chunk's V, then the partial into this core's pool and `published`; per
//     merge its out rows (+0 for n = 0).
// Tasks, in this order on every core: for each row r ascending, its slots s ≡ core (mod C) of row r ascending (slot
// s = r·2J + 2j + g is piece j of KV head g; a unit when list[r, jP] is valid), then its merges (r, g) with
// (2r + g) mod C = core, g ascending. Every wait is on an earlier task of some core (partition.hpp, pool_depth).
//
// Layouts. A K/V chunk is 32 list entries as the rows of 8 tiles (d tiles t = 0 .. 7), position c in row c. The
// source row of entry e: tile row (u·2 + g)·S/32 + s/32 (u = e / S, s = e mod S), tile column t, row s mod 32. Row i
// of a tile is face row i mod 16 of faces 2⌊i/16⌋ and 2⌊i/16⌋ + 1. bfp8_b: 64 exponent bytes (face f row i at
// 16f + i), then faces of 16-B rows from byte 64; bf16: faces of 32-B rows. Blackhole's NoC reads DRAM correctly only
// from a 64-B aligned source into an L1 destination at the same offset mod 64, so an aligned run of 4 entries (entry
// and position ≡ 0 mod 4, consecutive) moves its mantissa rows straight into place, and everything else goes through
// a 64-B aligned bounce block and a RISC copy. Rows past a chunk's count are zeroed in K and V (stale L1 can be NaN;
// 0 · NaN would poison p · v), and q's rows 8 .. 31 stay the zeros written at start.
// A partial is 10 fp32 tiles (m, l, out 0 .. 7) of which rows 0 .. 7 matter; its pool record is, per tile, rows 0 .. 7
// of face 0 then of face 1 (512 B each).
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t role = get_compile_time_arg_val(0);
constexpr uint32_t rows = get_compile_time_arg_val(1);           // R
constexpr uint32_t list_len = get_compile_time_arg_val(2);       // L
constexpr uint32_t piece = get_compile_time_arg_val(3);          // P, a multiple of 32
constexpr uint32_t slots_per_row = get_compile_time_arg_val(4);  // 2J
constexpr uint32_t num_cores = get_compile_time_arg_val(5);      // C
constexpr uint32_t pool_depth = get_compile_time_arg_val(6);     // Q
constexpr uint32_t seq = get_compile_time_arg_val(7);            // S
constexpr bool kv_bfp8 = get_compile_time_arg_val(8) != 0;
constexpr bool q_fp32 = get_compile_time_arg_val(9) != 0;  // q and out fp32
constexpr uint32_t cb_ctrl = get_compile_time_arg_val(10);
constexpr uint32_t cb_task = get_compile_time_arg_val(11);
constexpr uint32_t cb_q = get_compile_time_arg_val(12);
constexpr uint32_t cb_mask = get_compile_time_arg_val(13);
constexpr uint32_t cb_k = get_compile_time_arg_val(14);
constexpr uint32_t cb_v = get_compile_time_arg_val(15);
constexpr uint32_t cb_scaler = get_compile_time_arg_val(16);
constexpr uint32_t cb_part = get_compile_time_arg_val(17);
constexpr uint32_t cb_min = get_compile_time_arg_val(18);
constexpr uint32_t cb_out = get_compile_time_arg_val(19);
constexpr uint32_t cb_scratch = get_compile_time_arg_val(20);  // this role's
constexpr uint32_t cb_pool = get_compile_time_arg_val(21);
constexpr uint32_t sem_published = get_compile_time_arg_val(22);
constexpr uint32_t list_page = get_compile_time_arg_val(23);  // list's aligned page
constexpr auto q_args = TensorAccessorArgs<24>();
constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
constexpr auto list_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
constexpr auto out_args = TensorAccessorArgs<list_args.next_compile_time_args_offset()>();

namespace {

constexpr uint32_t kSkip = 0xFFFF'FFFFU;
constexpr uint32_t kEnd = 0, kUnit = 1, kMerge = 2;  // task types (compute.cpp has the same)
constexpr uint32_t kDt = 8;                          // d tiles
constexpr uint32_t kv_tile = kv_bfp8 ? 1088 : 2048;
constexpr uint32_t es = q_fp32 ? 4 : 2;  // q and out element bytes
constexpr uint32_t q_tile = 1024 * es;
constexpr uint32_t face_row = 16 * es;  // q and out face row bytes
constexpr uint32_t f32_tile = 4096;
constexpr uint32_t part_tiles = 10;
constexpr uint32_t record_bytes = part_tiles * 1024;
constexpr uint32_t pool_header = ((16 * pool_depth) + 63) & ~63U;
constexpr uint32_t row_tiles = seq / 32;  // tile rows of one (u, g)
constexpr uint32_t bounce_slot = 128;     // one bounce block (a 64-B read may need two)
constexpr uint32_t list_bytes = (((piece * 4) + 63) & ~63U) + 128;

// Scratch: role 0 [list | scan 32 x 64 | poll 64 | bounce 128 x 128]; role 1 [bounce 128 x 128 | stage 128 x 128 |
// zero 128].
constexpr uint32_t scan_off = list_bytes;
constexpr uint32_t poll_off = scan_off + (32 * 64);
constexpr uint32_t bounce0_off = poll_off + 64;
constexpr uint32_t stage_off = 128 * bounce_slot;
constexpr uint32_t zero_off = stage_off + (128 * bounce_slot);

inline uint32_t ceil64(uint32_t x) { return (x + 63) & ~63U; }

inline void zero_l1(uint32_t addr, uint32_t bytes) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    for (uint32_t i = 0; i < bytes / 4; ++i) {
        p[i] = 0;
    }
}

inline void copy_l1(uint32_t dst, uint32_t src, uint32_t bytes) {
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
    for (uint32_t i = 0; i < bytes / 4; ++i) {
        d[i] = s[i];
    }
}

inline void copy_bytes(uint32_t dst, uint32_t src, uint32_t bytes) {
    volatile tt_l1_ptr uint8_t* d = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(dst);
    volatile tt_l1_ptr uint8_t* s = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(src);
    for (uint32_t i = 0; i < bytes; ++i) {
        d[i] = s[i];
    }
}

// Reads the 64-B aligned blocks holding [a, a + len) into `slot` (64-B aligned); returns where byte a landed.
inline uint32_t read_aligned(uint64_t a, uint32_t len, uint32_t slot) {
    const uint32_t lo = static_cast<uint32_t>(a) & 63U;
    noc_async_read(a - lo, slot, ceil64(lo + len));
    return slot + lo;
}

// One K or V chunk of `cnt` entries (head g) into the 8 tiles at dst; rows cnt .. 31 zeroed.
template <typename A>
void gather_chunk(
    const A& acc, uint32_t g, volatile tt_l1_ptr uint32_t* ent, uint32_t cnt, uint32_t dst, uint32_t bounce) {
    for (uint32_t t = 0; t < kDt; ++t) {
        const uint32_t tile = dst + (t * kv_tile);
        // Pass 1 issues the reads, pass 2 copies the bounced bytes; both walk the entries alike.
        for (uint32_t pass = 0; pass < 2; ++pass) {
            uint32_t b = bounce;
            for (uint32_t c = 0; c < cnt;) {
                const uint32_t e = ent[c];
                const bool run = (c & 3U) == 0 && c + 3 < cnt && (e & 3U) == 0 && ent[c + 1] == e + 1 &&
                                 ent[c + 2] == e + 2 && ent[c + 3] == e + 3;
                const uint32_t u = e / seq, s = e % seq;
                const uint32_t page = ((((u * 2) + g) * row_tiles) + (s / 32)) * kDt + t;
                const uint32_t rho = s & 31U;
                const uint32_t n = run ? 4 : 1;
                for (uint32_t h = 0; h < 2; ++h) {
                    const uint32_t f = (2 * (rho / 16)) + h, fd = (2 * (c / 16)) + h;
                    if constexpr (kv_bfp8) {
                        const uint32_t src = 64 + (256 * f) + (16 * (rho & 15U));
                        const uint32_t to = tile + 64 + (256 * fd) + (16 * (c & 15U));
                        if (run) {
                            if (pass == 0) {
                                noc_async_read(acc.get_noc_addr(page, src), to, 64);
                            }
                        } else if (pass == 0) {
                            read_aligned(acc.get_noc_addr(page, src), 16, b + ((1 + h) * 64));
                        } else {
                            copy_l1(to, b + ((1 + h) * 64) + (src & 63U), 16);
                        }
                    } else {
                        const uint32_t src = (512 * f) + (32 * (rho & 15U));
                        const uint32_t to = tile + (512 * fd) + (32 * (c & 15U));
                        if (run) {
                            if (pass == 0) {
                                noc_async_read(acc.get_noc_addr(page, src), to, 128);
                            }
                        } else if (pass == 0) {
                            read_aligned(acc.get_noc_addr(page, src), 32, b + (h * 64));
                        } else {
                            copy_l1(to, b + (h * 64) + (src & 63U), 32);
                        }
                    }
                }
                if constexpr (kv_bfp8) {
                    // The face rows' exponents: bytes 16f + (rho mod 16) of the tile's exponent section.
                    if (pass == 0) {
                        noc_async_read(acc.get_noc_addr(page, 0), b, 64);
                    } else {
                        for (uint32_t h = 0; h < 2; ++h) {
                            const uint32_t f = (2 * (rho / 16)) + h, fd = (2 * (c / 16)) + h;
                            copy_bytes(tile + (16 * fd) + (c & 15U), b + (16 * f) + (rho & 15U), n);
                        }
                    }
                    b += run ? 64 : 3 * 64;
                } else {
                    b += run ? 0 : 2 * 64;
                }
                c += n;
            }
            if (pass == 0) {
                noc_async_read_barrier();
                invalidate_l1_cache();
            }
        }
        for (uint32_t c = cnt; c < 32; ++c) {
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t fd = (2 * (c / 16)) + h;
                if constexpr (kv_bfp8) {
                    *reinterpret_cast<volatile tt_l1_ptr uint8_t*>(tile + (16 * fd) + (c & 15U)) = 0;
                    zero_l1(tile + 64 + (256 * fd) + (16 * (c & 15U)), 16);
                } else {
                    zero_l1(tile + (512 * fd) + (32 * (c & 15U)), 32);
                }
            }
        }
    }
}

// Rows 0 .. 7 of the 8-tile q block: q head 8g + i of row r in row i (TILE row r mod 32 of tile (h, r / 32, t)).
template <typename A>
void gather_q(const A& q, uint32_t r, uint32_t g, uint32_t dst, uint32_t bounce) {
    const uint32_t rho = r & 31U;
    for (uint32_t pass = 0; pass < 2; ++pass) {
        uint32_t b = bounce;
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t h = (8 * g) + i;
            for (uint32_t t = 0; t < kDt; ++t) {
                const uint32_t page = ((((h * (rows / 32)) + (r / 32)) * kDt) + t);
                for (uint32_t hh = 0; hh < 2; ++hh) {
                    const uint32_t off = (((2 * (rho / 16)) + hh) * 256 * es) + ((rho & 15U) * face_row);
                    const uint64_t a = q.get_noc_addr(page, off);
                    if (pass == 0) {
                        read_aligned(a, face_row, b);
                    } else {
                        copy_l1(dst + (t * q_tile) + (hh * 256 * es) + (i * face_row), b + (a & 63U), face_row);
                    }
                    b += bounce_slot;
                }
            }
        }
        if (pass == 0) {
            noc_async_read_barrier();
            invalidate_l1_cache();
        }
    }
}

// fp32 mask rows 0 .. 7: 0 in columns < cnt, -inf from cnt on (rows 8 .. 31 stay the zeros written at start).
void write_mask(uint32_t tile, uint32_t cnt) {
    volatile tt_l1_ptr uint32_t* m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile);
    for (uint32_t i = 0; i < 8; ++i) {
        for (uint32_t col = 0; col < 32; ++col) {
            m[((col / 16) * 256) + (i * 16) + (col & 15U)] = col < cnt ? 0U : 0xFF80'0000U;
        }
    }
}

struct Core {
    uint32_t x, y;
};

// NoC coordinates of core i, from the common runtime args (x | y << 16 per core).
Core core_xy(uint32_t i) {
    const uint32_t xy = get_common_arg_val<uint32_t>(i);
    return {xy & 0xFFFFU, xy >> 16};
}

}  // namespace

void kernel_main() {
    const uint32_t q_addr = get_arg_val<uint32_t>(0);
    const uint32_t k_addr = get_arg_val<uint32_t>(1);
    const uint32_t v_addr = get_arg_val<uint32_t>(2);
    const uint32_t list_addr = get_arg_val<uint32_t>(3);
    const uint32_t out_addr = get_arg_val<uint32_t>(4);
    const uint32_t core = get_arg_val<uint32_t>(5);
    const auto q = TensorAccessor(q_args, q_addr, q_tile);
    const auto k = TensorAccessor(k_args, k_addr, kv_tile);
    const auto v = TensorAccessor(v_args, v_addr, kv_tile);
    const auto list = TensorAccessor(list_args, list_addr, list_page);
    const auto out = TensorAccessor(out_args, out_addr, q_tile);

    const uint32_t scr = (get_write_ptr(cb_scratch) + 63) & ~63U;
    const uint32_t pool = (get_write_ptr(cb_pool) + 63) & ~63U;  // the same address on every core
    const uint32_t published = get_semaphore(sem_published);
    constexpr uint32_t pieces_per_row = slots_per_row / 2;  // J

    if constexpr (role == 0) {
        zero_l1(get_write_ptr(cb_q), 2 * kDt * q_tile);
        zero_l1(get_write_ptr(cb_mask), 2 * f32_tile);
        zero_l1(get_write_ptr(cb_min), 2 * part_tiles * f32_tile);
        cb_reserve_back(cb_scaler, 1);
        volatile tt_l1_ptr uint32_t* one = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scaler));
        for (uint32_t i = 0; i < 512; ++i) {
            one[i] = 0x3F80'3F80U;  // bf16 1.0 everywhere
        }
        cb_push_back(cb_scaler, 1);

        const uint32_t bounce = scr + bounce0_off;
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t base = r * slots_per_row;
            for (uint32_t s = base + ((core + num_cores - (base % num_cores)) % num_cores); s < base + slots_per_row;
                 s += num_cores) {
                const uint32_t kk = s - base, j = kk / 2, g = kk & 1U;
                const uint32_t first = j * piece;
                const uint32_t avail = list_len - first < piece ? list_len - first : piece;
                volatile tt_l1_ptr uint32_t* ent = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                    read_aligned(list.get_noc_addr(r, first * 4), avail * 4, scr));
                noc_async_read_barrier();
                invalidate_l1_cache();
                uint32_t cnt = 0;
                while (cnt < avail && ent[cnt] != kSkip) {
                    ++cnt;
                }
                if (cnt == 0) {
                    continue;
                }
                const uint32_t chunks = (cnt + 31) / 32;
                cb_reserve_back(cb_task, 1);
                volatile tt_l1_ptr uint32_t* task =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_task));
                task[0] = kUnit;
                task[1] = r;
                task[2] = g;
                task[3] = s / num_cores;
                task[4] = cnt;
                for (uint32_t i = 0; i < cnt; ++i) {
                    task[16 + i] = ent[i];
                }
                cb_push_back(cb_task, 1);
                cb_reserve_back(cb_ctrl, 1);
                volatile tt_l1_ptr uint32_t* ctrl =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctrl));
                ctrl[0] = kUnit;
                ctrl[1] = chunks;
                cb_push_back(cb_ctrl, 1);

                cb_reserve_back(cb_q, kDt);
                gather_q(q, r, g, get_write_ptr(cb_q), bounce);
                cb_push_back(cb_q, kDt);
                for (uint32_t c = 0; c < chunks; ++c) {
                    const uint32_t cc = cnt - (32 * c) < 32 ? cnt - (32 * c) : 32;
                    cb_reserve_back(cb_mask, 1);
                    write_mask(get_write_ptr(cb_mask), cc);
                    cb_push_back(cb_mask, 1);
                    cb_reserve_back(cb_k, kDt);
                    gather_chunk(k, g, ent + (32 * c), cc, get_write_ptr(cb_k), bounce);
                    cb_push_back(cb_k, kDt);
                }
            }
            for (uint32_t g = 0; g < 2; ++g) {
                if (((2 * r) + g) % num_cores != core) {
                    continue;
                }
                // The pieces: j = 0, 1, ... while list[r, jP] is valid, read 32 at a time.
                uint32_t pieces = 0;
                for (uint32_t j0 = 0; j0 < pieces_per_row && pieces == j0; j0 += 32) {
                    const uint32_t nb = pieces_per_row - j0 < 32 ? pieces_per_row - j0 : 32;
                    for (uint32_t b = 0; b < nb; ++b) {
                        read_aligned(list.get_noc_addr(r, (j0 + b) * piece * 4), 4, scr + scan_off + (b * 64));
                    }
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    for (uint32_t b = 0; b < nb; ++b) {
                        const uint32_t a = static_cast<uint32_t>(list.get_noc_addr(r, (j0 + b) * piece * 4)) & 63U;
                        if (*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr + scan_off + (b * 64) + a) == kSkip) {
                            break;
                        }
                        ++pieces;
                    }
                }
                cb_reserve_back(cb_task, 1);
                volatile tt_l1_ptr uint32_t* task =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_task));
                task[0] = kMerge;
                task[1] = r;
                task[2] = g;
                task[3] = pieces;
                cb_push_back(cb_task, 1);
                cb_reserve_back(cb_ctrl, 1);
                volatile tt_l1_ptr uint32_t* ctrl =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctrl));
                ctrl[0] = kMerge;
                ctrl[1] = pieces;
                cb_push_back(cb_ctrl, 1);
                for (uint32_t j = 0; j < pieces; ++j) {
                    const uint32_t s = base + (2 * j) + g;
                    const Core pc = core_xy(s % num_cores);
                    const uint32_t ord = s / num_cores, slot = ord % pool_depth;
                    const uint64_t pub = get_noc_addr(pc.x, pc.y, published);
                    while (true) {
                        const uint32_t at = read_aligned(pub, 4, scr + poll_off);
                        noc_async_read_barrier();
                        invalidate_l1_cache();
                        if (*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(at) >= ord + 1) {
                            break;
                        }
                    }
                    cb_reserve_back(cb_min, part_tiles);
                    const uint32_t d = get_write_ptr(cb_min);
                    const uint32_t rec = pool + pool_header + (slot * record_bytes);
                    for (uint32_t t = 0; t < part_tiles; ++t) {
                        for (uint32_t h = 0; h < 2; ++h) {
                            noc_async_read(
                                get_noc_addr(pc.x, pc.y, rec + (t * 1024) + (h * 512)),
                                d + (t * f32_tile) + (h * 1024),
                                512);
                        }
                    }
                    noc_async_read_barrier();
                    noc_semaphore_inc(get_noc_addr(pc.x, pc.y, pool + (16 * slot)), 1);
                    cb_push_back(cb_min, part_tiles);
                }
            }
        }
        cb_reserve_back(cb_task, 1);
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_task))[0] = kEnd;
        cb_push_back(cb_task, 1);
        cb_reserve_back(cb_ctrl, 1);
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctrl))[0] = kEnd;
        cb_push_back(cb_ctrl, 1);
        noc_async_atomic_barrier();
    } else {
        zero_l1(pool, pool_header);
        const uint32_t bounce = scr;
        const uint32_t stage = scr + stage_off;
        const uint32_t zero = scr + zero_off;
        zero_l1(zero, 128);
        uint32_t written[pool_depth];  // valid partials written into each pool slot
        for (uint32_t i = 0; i < pool_depth; ++i) {
            written[i] = 0;
        }
        while (true) {
            cb_wait_front(cb_task, 1);
            volatile tt_l1_ptr uint32_t* task = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_task));
            const uint32_t type = task[0];
            if (type == kEnd) {
                cb_pop_front(cb_task, 1);
                break;
            }
            const uint32_t r = task[1], g = task[2];
            if (type == kUnit) {
                const uint32_t ord = task[3], cnt = task[4];
                for (uint32_t c = 0; c * 32 < cnt; ++c) {
                    const uint32_t cc = cnt - (32 * c) < 32 ? cnt - (32 * c) : 32;
                    cb_reserve_back(cb_v, kDt);
                    gather_chunk(v, g, task + 16 + (32 * c), cc, get_write_ptr(cb_v), bounce);
                    cb_push_back(cb_v, kDt);
                }
                const uint32_t slot = ord % pool_depth;
                cb_wait_front(cb_part, part_tiles);
                noc_semaphore_wait_min(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pool + (16 * slot)), written[slot]);
                const uint32_t src = get_read_ptr(cb_part);
                const uint32_t rec = pool + pool_header + (slot * record_bytes);
                for (uint32_t t = 0; t < part_tiles; ++t) {
                    for (uint32_t h = 0; h < 2; ++h) {
                        noc_async_read(
                            get_noc_addr(src + (t * f32_tile) + (h * 1024)), rec + (t * 1024) + (h * 512), 512);
                    }
                }
                noc_async_read_barrier();
                ++written[slot];
                noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(published), ord + 1);
                cb_pop_front(cb_part, part_tiles);
            } else {
                const uint32_t pieces = task[3];
                const uint32_t rho = r & 31U;
                if (pieces > 0) {
                    cb_wait_front(cb_out, kDt);
                }
                const uint32_t src = get_read_ptr(cb_out);
                uint32_t st = stage;
                for (uint32_t i = 0; i < 8; ++i) {
                    const uint32_t h = (8 * g) + i;
                    for (uint32_t t = 0; t < kDt; ++t) {
                        const uint32_t page = ((r / 32) * 128) + (8 * h) + t;
                        for (uint32_t hh = 0; hh < 2; ++hh) {
                            const uint32_t off = (((2 * (rho / 16)) + hh) * 256 * es) + ((rho & 15U) * face_row);
                            const uint64_t a = out.get_noc_addr(page, off);
                            const uint32_t lo = static_cast<uint32_t>(a) & 63U;
                            if (pieces == 0) {
                                noc_async_write(zero + lo, a, face_row);
                            } else {
                                copy_l1(st + lo, src + (t * q_tile) + (hh * 256 * es) + (i * face_row), face_row);
                                noc_async_write(st + lo, a, face_row);
                                st += bounce_slot;
                            }
                        }
                    }
                }
                noc_async_writes_flushed();
                if (pieces > 0) {
                    cb_pop_front(cb_out, kDt);
                }
            }
            cb_pop_front(cb_task, 1);
        }
        noc_async_write_barrier();
    }
}
