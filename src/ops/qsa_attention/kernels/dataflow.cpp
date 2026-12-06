// SPDX-License-Identifier: Apache-2.0
//
// qsa_attention's data movement, one source for both RISCs (compile-time arg 0, the role), so the gather exists once.
//   role 0 (reader): walks this core's tasks (partition.hpp; its qsa_core_tasks is the host model of this walk) and
//     hands them to compute (cb_ctrl) and role 1 (cb_task); per piece its list entries, the mask of a short last
//     chunk and K; per node its input records, local or pulled from other cores' pools.
//   role 1 (writer): per piece q and V, then the partial into its record; node results into records, copies,
//     publications, and the out rows (+0 for n = 0).
//
// Records. A record is a partial in 4 fp32 tiles: M and L (m and l of the 8 q heads in rows 0 .. 7 of column 0,
// repeated in rows 8 .. 15, 16 .. 23, 24 .. 31) and O0, O1 (o's d tiles 0 .. 3 and 4 .. 7: rows 0 .. 7 of d tile t
// in rows 8(t mod 4) .. 8(t mod 4) + 7), so the fold and the finish work on 4 tiles, not 10. Pool record q of a core
// at pool + header + 16 KiB q (the same address on every core); the header holds per pool slot the count of its
// records taken by other cores (`freed`, 16 B apart). A core's `published` semaphore counts its publications, its
// `written` semaphore the records role 1 has written.
//
// Layouts. A K/V chunk is 32 list entries as the rows of 8 tiles (d tiles t = 0 .. 7), position c in row c. The
// source row of entry e: tile row (u·2 + g)·S/32 + s/32 (u = e / S, s = e mod S), tile column t, row s mod 32; with
// 8 DRAM banks, d tile t of every tile row is in bank t, at bank_base[t] + tile row · page. Row i of a tile is face
// row i mod 16 of faces 2⌊i/16⌋ and 2⌊i/16⌋ + 1. bfp8_b: 64 exponent bytes (face f row i at 16f + i), then faces of
// 16-B rows from byte 64; bf16: faces of 32-B rows. Blackhole's NoC reads DRAM correctly only from a 64-B aligned
// source into an L1 destination at the same offset mod 64, so an aligned run of 4 entries (entry and position
// ≡ 0 mod 4, consecutive) moves its mantissa rows straight into place, and everything else (and every exponent)
// goes through a 64-B aligned bounce block and a RISC copy. A short chunk's rows past its count are written as zeros
// (bfp8_b: exponents and mantissas, an exponent of 0 alone gave Inf; bf16: the rows), so the mask's -inf keeps them
// out (0 · NaN would poison p · v); q's, S's and p's rows 8 .. 31 are never read into rows 0 .. 7.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

constexpr uint32_t role = get_compile_time_arg_val(0);
constexpr uint32_t rows = get_compile_time_arg_val(1);           // R
constexpr uint32_t list_len = get_compile_time_arg_val(2);       // L
constexpr uint32_t piece = get_compile_time_arg_val(3);          // P, a multiple of 32, <= 256
constexpr uint32_t fan_in = get_compile_time_arg_val(4);         // F
constexpr uint32_t unit_level = get_compile_time_arg_val(5);     // u
constexpr uint32_t unit_pieces = get_compile_time_arg_val(6);    // F^u
constexpr uint32_t slots_per_row = get_compile_time_arg_val(7);  // 2U
constexpr uint32_t num_cores = get_compile_time_arg_val(8);      // C
constexpr uint32_t pool_depth = get_compile_time_arg_val(9);     // Q
constexpr uint32_t top_level = get_compile_time_arg_val(10);     // D(J)
constexpr uint32_t seq = get_compile_time_arg_val(11);           // S
constexpr bool kv_bfp8 = get_compile_time_arg_val(12) != 0;
constexpr bool q_fp32 = get_compile_time_arg_val(13) != 0;  // q and out fp32
constexpr uint32_t cb_ctrl = get_compile_time_arg_val(14);
constexpr uint32_t cb_task = get_compile_time_arg_val(15);
constexpr uint32_t cb_q = get_compile_time_arg_val(16);
constexpr uint32_t cb_mask = get_compile_time_arg_val(17);
constexpr uint32_t cb_k = get_compile_time_arg_val(18);
constexpr uint32_t cb_v = get_compile_time_arg_val(19);
constexpr uint32_t cb_scaler = get_compile_time_arg_val(20);
constexpr uint32_t cb_part = get_compile_time_arg_val(21);
constexpr uint32_t cb_min = get_compile_time_arg_val(22);
constexpr uint32_t cb_node = get_compile_time_arg_val(23);
constexpr uint32_t cb_out = get_compile_time_arg_val(24);
constexpr uint32_t cb_scratch = get_compile_time_arg_val(25);  // this role's
constexpr uint32_t cb_pool = get_compile_time_arg_val(26);
constexpr uint32_t cb_stack = get_compile_time_arg_val(27);
constexpr uint32_t sem_published = get_compile_time_arg_val(28);
constexpr uint32_t sem_written = get_compile_time_arg_val(29);
constexpr uint32_t list_page = get_compile_time_arg_val(30);  // list's aligned page
constexpr uint32_t cb_first = get_compile_time_arg_val(31);   // a node's first input
// The scratch layout's sizes, from the host (which sizes cb_scratch0/1 by them).
constexpr uint32_t kWindow = get_compile_time_arg_val(32);       // slots whose lists are read at once
constexpr uint32_t kBounceBytes = get_compile_time_arg_val(33);  // one chunk of runs' source tiles
constexpr uint32_t kStageBytes = get_compile_time_arg_val(34);
constexpr auto q_args = TensorAccessorArgs<35>();
constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
constexpr auto list_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
constexpr auto out_args = TensorAccessorArgs<list_args.next_compile_time_args_offset()>();

namespace {

constexpr uint32_t kSkip = 0xFFFF'FFFFU;
// Tasks. cb_ctrl (compute): [kPiece, chunks, masked, last of its unit] | [kNode, inputs, finish] | [kEnd].
// cb_task (role 1): [kPiece, r, g, cnt, dst, fresh q + 1, first of its unit, -, entries from word 16 ...] |
// [kCopy, src, dst, fresh q + 1] | [kStore, dst] | [kPublish, q, real] | [kOut, r, g] | [kZero, r, g] | [kEnd].
constexpr uint32_t kEnd = 0, kPiece = 1, kNode = 2, kCopy = 3, kStore = 4, kPublish = 5, kOut = 6, kZero = 7;
constexpr uint32_t kDt = 8;  // d tiles
constexpr uint32_t kv_tile = kv_bfp8 ? 1088 : 2048;
constexpr uint32_t es = q_fp32 ? 4 : 2;  // q and out element bytes
constexpr uint32_t q_tile = 1024 * es;
constexpr uint32_t face_row = 16 * es;  // q and out face row bytes
constexpr uint32_t f32_tile = 4096;
constexpr uint32_t record_bytes = 4 * f32_tile;
constexpr uint32_t pool_header = ((16 * pool_depth) + 63) & ~63U;
constexpr uint32_t row_tiles = seq / 32;                               // tile rows of one (u, g)
constexpr uint32_t list_bytes = (((piece + 1) * 4) + 63 + 63) & ~63U;  // P + 1 entries from any offset
constexpr uint32_t kMaxSlotsPerRow = pool_depth - 1;                   // ⌈2U / C⌉

// Scratch. role 0: [window kWindow x list_bytes | unit list | bounce]; role 1: [bounce | stage | zero 64].
static_assert(kBounceBytes >= 32 * kv_tile, "the bounce holds a chunk's 32 source tiles of one d tile");
static_assert(kBounceBytes >= 64 * (((256 * es) + 64 + 63) & ~63U), "the bounce holds gather_q's 64 windows");
static_assert(kStageBytes >= (q_fp32 ? 2 * q_tile : (4 * q_tile) + 32), "the stage holds 2 out tiles, bf16 twice");
constexpr uint32_t unit_list_off = kWindow * list_bytes;
constexpr uint32_t bounce0_off = unit_list_off + list_bytes;
constexpr uint32_t stage_off = kBounceBytes;
constexpr uint32_t zero_off = stage_off + kStageBytes;

inline uint32_t ceil64(uint32_t x) { return (x + 63) & ~63U; }

template <typename T = uint32_t>
inline volatile tt_l1_ptr T* l1(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr T*>(addr);
}

// Reads the 64-B aligned blocks holding [a, a + len) into `slot` (64-B aligned); returns where byte a landed.
inline uint32_t read_aligned(uint64_t a, uint32_t len, uint32_t slot) {
    const uint32_t lo = static_cast<uint32_t>(a) & 63U;
    noc_async_read(a - lo, slot, ceil64(lo + len));
    return slot + lo;
}

inline void local_copy(uint32_t dst, uint32_t src, uint32_t bytes) { noc_async_read(get_noc_addr(src), dst, bytes); }

// The 8 banks of a K/V tensor: d tile t of tile row rt at bank t, address base_lo[t] + rt · stride.
struct Banks {
    uint64_t addr[kDt];
    uint32_t stride;
};

template <typename A>
Banks banks_of(const A& acc) {
    Banks b;
    for (uint32_t t = 0; t < kDt; ++t) {
        b.addr[t] = acc.get_noc_addr(t, 0);
    }
    b.stride = static_cast<uint32_t>(acc.get_noc_addr(kDt, 0)) - static_cast<uint32_t>(b.addr[0]);
    return b;
}

// A chunk's items, each an aligned run of 4 entries or a single entry: the source tile's offset in its bank (the
// same for all 8 d tiles), the h = 0 face row's offset in that tile (rin) and in the destination tile (to), and the
// BFP8_b exponent bytes from (16f + ρ mod 16) and to (16fd + c mod 16). The second face (h = 1) is 256 B on in
// BFP8_b, 512 B in bf16, at both ends.
struct ChunkPlan {
    uint32_t tile[32];
    uint16_t rin[32], to[32], win[32];
    uint8_t ef[32], et[32], run[32], high[32];
    uint32_t items;
};

void plan_chunk(ChunkPlan& pl, uint32_t g, volatile tt_l1_ptr uint32_t* ent, uint32_t cnt, uint32_t stride) {
    uint32_t k = 0;
    for (uint32_t c = 0; c < cnt;) {
        const uint32_t e = ent[c];
        const bool run = (c & 3U) == 0 && c + 3 < cnt && (e & 3U) == 0 && ent[c + 1] == e + 1 && ent[c + 2] == e + 2 &&
                         ent[c + 3] == e + 3;
        const uint32_t u = e / seq, sq = e % seq, rho = sq & 31U;
        const uint32_t f = 2 * (rho / 16), fd = 2 * (c / 16);
        pl.tile[k] = ((((u * 2) + g) * row_tiles) + (sq / 32)) * stride;
        if constexpr (kv_bfp8) {
            pl.rin[k] = static_cast<uint16_t>(64 + (256 * f) + (16 * (rho & 15U)));
            pl.to[k] = static_cast<uint16_t>(64 + (256 * fd) + (16 * (c & 15U)));
        } else {
            pl.rin[k] = static_cast<uint16_t>((512 * f) + (32 * (rho & 15U)));
            pl.to[k] = static_cast<uint16_t>((512 * fd) + (32 * (c & 15U)));
        }
        // The window of the tile its face rows sit in (see gather_chunk): rows 4⌊ρ/4⌋ .. + 3 of faces f, f + 1.
        const uint32_t q4 = (rho & 15U) / 4;
        pl.high[k] = f != 0 ? 1 : 0;
        pl.win[k] = static_cast<uint16_t>(kv_bfp8 ? (f == 0 ? 0 : 576 + (64 * q4)) : (512 * f) + (128 * q4));
        pl.ef[k] = static_cast<uint8_t>((16 * f) + (rho & 15U));
        pl.et[k] = static_cast<uint8_t>((16 * fd) + (c & 15U));
        pl.run[k] = run ? 1 : 0;
        ++k;
        c += run ? 4 : 1;
    }
    pl.items = k;
}

// One K or V chunk of `cnt` entries (head g) into the 8 tiles at dst. Every item's face rows (and BFP8_b
// exponents) come in one read of the part of its source tile that holds them, into the item's slot of the bounce
// at the tile's own offsets (under load DRAM is bound by the count of reads first, then by bytes: one read instead
// of an exponent read and two face-row reads), as many d tiles as the bounce holds before one barrier; then the face
// rows move by local NoC copies and the exponents by RISC copies. Rows cnt .. 31 are written as zeros. d tile t is in
// bank t, so the tiles are taken from t = rot on: cores and chunks that start at different banks do not all queue on
// one bank.
void gather_chunk(
    const Banks& bk,
    uint32_t g,
    volatile tt_l1_ptr uint32_t* ent,
    uint32_t cnt,
    uint32_t dst,
    uint32_t bounce,
    uint32_t rot) {
    ChunkPlan pl;
    plan_chunk(pl, g, ent, cnt, bk.stride);
    constexpr uint32_t h1 = kv_bfp8 ? 256 : 512;          // the second face of a face row pair
    constexpr uint32_t run_bytes = kv_bfp8 ? 64 : 128;    // 4 face rows
    constexpr uint32_t single_bytes = kv_bfp8 ? 16 : 32;  // 1 face row
    const uint32_t n = pl.items;
    const uint32_t per_tile = n * kv_tile;
    const uint32_t group = per_tile == 0 ? kDt : (kBounceBytes / per_tile < kDt ? kBounceBytes / per_tile : kDt);
    const uint64_t self = get_noc_addr(0);
    for (uint32_t t0 = 0; t0 < kDt; t0 += group) {
        const uint32_t t1 = t0 + group < kDt ? t0 + group : kDt;
        uint32_t b = bounce;
        for (uint32_t j = t0; j < t1; ++j) {
            const uint32_t t = (j + rot) & (kDt - 1);
            const uint32_t base = static_cast<uint32_t>(bk.addr[t]);
            if constexpr (kv_bfp8) {
                // Faces 0, 1 (ρ < 16): the exponents and both face rows in one read of [0, 576); faces 2, 3: the
                // whole tile (one read of 1,088 B beat two of 64 + 320 B, decode-1 -3 µs).
                noc_async_read_one_packet_set_state(bk.addr[t], 576);
                for (uint32_t k = 0; k < n; ++k) {
                    if (pl.high[k] == 0) {
                        noc_async_read_one_packet_with_state(base + pl.tile[k], b + (k * kv_tile));
                    }
                }
                noc_async_read_one_packet_set_state(bk.addr[t], kv_tile);
                for (uint32_t k = 0; k < n; ++k) {
                    if (pl.high[k] != 0) {
                        noc_async_read_one_packet_with_state(base + pl.tile[k], b + (k * kv_tile));
                    }
                }
            } else {
                // The 640-B window from face f's row 4⌊ρ/4⌋ to face f + 1's row 4⌊ρ/4⌋ + 3.
                noc_async_read_one_packet_set_state(bk.addr[t], 640);
                for (uint32_t k = 0; k < n; ++k) {
                    noc_async_read_one_packet_with_state(base + pl.tile[k] + pl.win[k], b + (k * kv_tile) + pl.win[k]);
                }
            }
            b += n * kv_tile;
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        // Runs, then singles: one copy size each.
        for (uint32_t pass = 0; pass < 2; ++pass) {
            const uint32_t want = pass == 0 ? 1 : 0;
            noc_async_read_one_packet_set_state(self, pass == 0 ? run_bytes : single_bytes);
            b = bounce;
            for (uint32_t j = t0; j < t1; ++j) {
                const uint32_t tile = dst + (((j + rot) & (kDt - 1)) * kv_tile);
                for (uint32_t k = 0; k < n; ++k, b += kv_tile) {
                    if (pl.run[k] != want) {
                        continue;
                    }
                    noc_async_read_one_packet_with_state(b + pl.rin[k], tile + pl.to[k]);
                    noc_async_read_one_packet_with_state(b + pl.rin[k] + h1, tile + pl.to[k] + h1);
                    if constexpr (kv_bfp8) {
                        if (want != 0) {  // the exponents of 4 rows: 4 aligned bytes a face
                            l1(tile + pl.et[k])[0] = l1(b + pl.ef[k])[0];
                            l1(tile + pl.et[k] + 16)[0] = l1(b + pl.ef[k] + 16)[0];
                        } else {
                            *l1<uint8_t>(tile + pl.et[k]) = *l1<uint8_t>(b + pl.ef[k]);
                            *l1<uint8_t>(tile + pl.et[k] + 16) = *l1<uint8_t>(b + pl.ef[k] + 16);
                        }
                    }
                }
            }
        }
        noc_async_read_barrier();
    }
    if (cnt < 32) {
        for (uint32_t t = 0; t < kDt; ++t) {
            const uint32_t tile = dst + (t * kv_tile);
            for (uint32_t c = cnt; c < 32; ++c) {
                for (uint32_t h = 0; h < 2; ++h) {
                    const uint32_t fd = (2 * (c / 16)) + h;
                    if constexpr (kv_bfp8) {
                        *l1<uint8_t>(tile + (16 * fd) + (c & 15U)) = 0;
                        for (uint32_t w = 0; w < 4; ++w) {
                            l1(tile + 64 + (256 * fd) + (16 * (c & 15U)))[w] = 0;
                        }
                    } else {
                        for (uint32_t w = 0; w < 8; ++w) {
                            l1(tile + (512 * fd) + (32 * (c & 15U)))[w] = 0;
                        }
                    }
                }
            }
        }
    }
}

// Rows 0 .. 7 of the 8-tile q block: q head 8g + i of row r in row i (TILE row r mod 32 of tile (h, r / 32, t)).
// One read per (head, d tile) of the window from r's face row in the first face to its face row in the second
// (a core's reads are bound by their count, not bytes), into the bounce; then local NoC copies of the face rows.
template <typename A>
void gather_q(const A& q, uint32_t r, uint32_t g, uint32_t dst, uint32_t bounce) {
    const uint32_t rho = r & 31U;
    const uint32_t row_off = ((2 * (rho / 16)) * 256 * es) + ((rho & 15U) * face_row);
    const uint32_t lo = row_off & 63U;
    const uint32_t blk = row_off - lo;
    constexpr uint32_t win = (256 * es) + 64;  // to the second face's 64-B block
    constexpr uint32_t slot = (win + 63) & ~63U;
    for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t h = (8 * g) + i;
        for (uint32_t t = 0; t < kDt; ++t) {
            noc_async_read(
                q.get_noc_addr((((h * (rows / 32)) + (r / 32)) * kDt) + t, blk),
                bounce + (((i * kDt) + t) * slot),
                win);
        }
    }
    noc_async_read_barrier();
    noc_async_read_one_packet_set_state(get_noc_addr(0), face_row);
    for (uint32_t i = 0; i < 8; ++i) {
        for (uint32_t t = 0; t < kDt; ++t) {
            const uint32_t from = bounce + (((i * kDt) + t) * slot) + lo;
            for (uint32_t hh = 0; hh < 2; ++hh) {
                noc_async_read_one_packet_with_state(
                    from + (hh * 256 * es), dst + (t * q_tile) + (hh * 256 * es) + (i * face_row));
            }
        }
    }
    noc_async_read_barrier();
}

// fp32 mask rows 0 .. 7: 0 in columns < cnt, -inf from cnt on.
void write_mask(uint32_t tile, uint32_t cnt) {
    for (uint32_t i = 0; i < 8; ++i) {
        for (uint32_t col = 0; col < 32; ++col) {
            l1(tile)[((col / 16) * 256) + (i * 16) + (col & 15U)] = col < cnt ? 0U : 0xFF80'0000U;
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

uint32_t power(uint32_t f, uint32_t e) {
    uint32_t x = 1;
    for (uint32_t i = 0; i < e; ++i) {
        x *= f;
    }
    return x;
}

// e(s) for unit index i >= 1 (QsaPartition::chain_end).
uint32_t chain_end(uint32_t i) {
    uint32_t e = unit_level;
    for (; i != 0 && i % fan_in == 0; i /= fan_in) {
        ++e;
    }
    return e;
}

// partition.cpp's qsa_publication: slot's rank among its core's publications, 1-based.
uint32_t publication(uint32_t slot) {
    const uint32_t x = slot % num_cores, r = slot / slots_per_row, base = r * slots_per_row;
    const auto upto = [&](uint32_t n) { return n > x ? ((n - x - 1) / num_cores) + 1 : 0; };
    uint32_t k = upto(base);
    uint32_t at = 0;
    for (uint32_t rr = 0; rr < r; ++rr) {
        k -= (at == x ? 1 : 0) + ((at + 1) % num_cores == x ? 1 : 0);
        at = (at + slots_per_row) % num_cores;
    }
    const uint32_t e = chain_end((slot - base) / 2);
    for (uint32_t s = base + ((x + num_cores - (base % num_cores)) % num_cores); s < base + slots_per_row;
         s += num_cores) {
        if (s - base >= 2 && s != slot) {
            const uint32_t es2 = chain_end((s - base) / 2);
            k += (es2 < e || (es2 == e && s < slot)) ? 1 : 0;
        }
    }
    return k + 1;
}

inline uint32_t pool_record(uint32_t pool, uint32_t q) { return pool + pool_header + (q * record_bytes); }

// ---- role 0 -------------------------------------------------------------------------------------------------

struct Reader {
    uint32_t core, scr, pool, stack, bounce;
    uint32_t writes_issued = 0;
    // The window: this core's slots k0 .. k0 + n − 1 (s = core + k·C), each slot's list from its unit's first entry.
    uint32_t win_k0 = 0, win_n = 0;
    uint32_t win_lo[kWindow];
    uint32_t win_avail[kWindow];

    template <typename A>
    volatile tt_l1_ptr uint32_t* window(const A& list, uint32_t k, uint32_t& avail) {
        if (k >= win_k0 + win_n || k < win_k0) {
            DeviceZoneScopedN("list-window");
            win_k0 = k;
            win_n = 0;
            for (uint32_t w = 0; w < kWindow; ++w) {
                const uint32_t s = core + ((k + w) * num_cores);
                if (s >= rows * slots_per_row) {
                    break;
                }
                const uint32_t r = s / slots_per_row, i = (s % slots_per_row) / 2;
                const uint32_t first = i * unit_pieces * piece;
                const uint32_t n = list_len - first < piece + 1 ? list_len - first : piece + 1;
                win_lo[w] = read_aligned(list.get_noc_addr(r, first * 4), n * 4, scr + (w * list_bytes)) - scr -
                            (w * list_bytes);
                win_avail[w] = n;
                ++win_n;
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
        }
        const uint32_t w = k - win_k0;
        avail = win_avail[w];
        return l1(scr + (w * list_bytes) + win_lo[w]);
    }

    void ctrl(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
        cb_reserve_back(cb_ctrl, 1);
        volatile tt_l1_ptr uint32_t* x = l1(get_write_ptr(cb_ctrl));
        x[0] = a;
        x[1] = b;
        x[2] = c;
        x[3] = d;
        cb_push_back(cb_ctrl, 1);
    }

    volatile tt_l1_ptr uint32_t* task_begin() {
        cb_reserve_back(cb_task, 1);
        return l1(get_write_ptr(cb_task));
    }
    void task_end() { cb_push_back(cb_task, 1); }

    void task(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
        volatile tt_l1_ptr uint32_t* x = task_begin();
        x[0] = a;
        x[1] = b;
        x[2] = c;
        x[3] = d;
        task_end();
    }

    // One piece of (r, g): its entries `ent` (cnt valid), its partial into record dst.
    void run_piece(
        const Banks& kb,
        uint32_t r,
        uint32_t g,
        volatile tt_l1_ptr uint32_t* ent,
        uint32_t cnt,
        uint32_t dst,
        uint32_t fresh_q1,
        bool first_of_unit,
        bool last_of_unit) {
        const uint32_t chunks = (cnt + 31) / 32;
        const bool masked = (cnt & 31U) != 0;
        volatile tt_l1_ptr uint32_t* t = task_begin();
        t[0] = kPiece;
        t[1] = r;
        t[2] = g;
        t[3] = cnt;
        t[4] = dst;
        t[5] = fresh_q1;
        t[6] = first_of_unit ? 1 : 0;
        for (uint32_t i = 0; i < cnt; ++i) {
            t[16 + i] = ent[i];
        }
        task_end();
        ++writes_issued;
        ctrl(kPiece, chunks, masked ? 1 : 0, last_of_unit ? 1 : 0);
        if (masked) {
            cb_reserve_back(cb_mask, 1);
            write_mask(get_write_ptr(cb_mask), cnt & 31U);
            cb_push_back(cb_mask, 1);
        }
        for (uint32_t c = 0; c < chunks; ++c) {
            const uint32_t cc = cnt - (32 * c) < 32 ? cnt - (32 * c) : 32;
            DeviceZoneScopedN("gather-k");
            cb_reserve_back(cb_k, kDt);
            gather_chunk(kb, g, ent + (32 * c), cc, get_write_ptr(cb_k), bounce, core + c);
            cb_push_back(cb_k, kDt);
        }
    }

    // The units of row r whose first piece exists (the valid entries are a prefix of the row, so these are units
    // 0 .. count − 1): their start words read into the bounce, as many as it holds before one barrier.
    template <typename A>
    uint32_t row_units(const A& list, uint32_t r) const {
        constexpr uint32_t n_units = slots_per_row / 2;
        constexpr uint32_t stride = unit_pieces * piece;  // entries from one unit's start to the next
        constexpr uint32_t batch = kBounceBytes / 64;
        for (uint32_t i0 = 0; i0 < n_units; i0 += batch) {
            const uint32_t i1 = i0 + batch < n_units ? i0 + batch : n_units;
            for (uint32_t i = i0; i < i1 && i * stride < list_len; ++i) {
                read_aligned(list.get_noc_addr(r, i * stride * 4), 4, bounce + ((i - i0) * 64));
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t i = i0; i < i1; ++i) {
                if (i * stride >= list_len) {
                    return i;
                }
                const uint32_t lo = static_cast<uint32_t>(list.get_noc_addr(r, i * stride * 4)) & 63U;
                if (*l1(bounce + ((i - i0) * 64) + lo) == kSkip) {
                    return i;
                }
            }
        }
        return n_units;
    }

    // A local record into cb_first (a node's first input) or cb_min, after role 1 wrote it.
    void input(uint32_t rec, bool first = false) {
        const uint32_t cb = first ? cb_first : cb_min;
        cb_reserve_back(cb, 4);
        noc_semaphore_wait_min(l1(get_semaphore(sem_written)), writes_issued);
        local_copy(get_write_ptr(cb), rec, record_bytes);
        noc_async_read_barrier();
        cb_push_back(cb, 4);
    }

    // A node's other children into cb_min, in order: child t is record rec[t] of pool slot qs[t] on core from[t],
    // pulled once that core published pub[t] records. (Polling every pending child in one batch of reads, one
    // barrier a round, measured 0.5 us slower on decode-1; a push hand-off would save at most the poll's detection
    // and the 0.5 us pull a level: docs/PERF.md, the qsa_attention decode speed record.)
    void remote_inputs(const uint32_t* from, const uint32_t* rec, const uint32_t* qs, const uint32_t* pub, uint32_t n) {
        for (uint32_t t = 0; t < n; ++t) {
            const Core pc = core_xy(from[t]);
            {
                DeviceZoneScopedN("poll");
                const uint64_t at = get_noc_addr(pc.x, pc.y, get_semaphore(sem_published));
                while (true) {
                    noc_async_read(at, bounce, 4);
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    if (*l1(bounce) >= pub[t]) {
                        break;
                    }
                }
            }
            DeviceZoneScopedN("pull");
            cb_reserve_back(cb_min, 4);
            noc_async_read(get_noc_addr(pc.x, pc.y, rec[t]), get_write_ptr(cb_min), record_bytes);
            noc_async_read_barrier();
            noc_semaphore_inc(get_noc_addr(pc.x, pc.y, pool + (16 * qs[t])), 1);
            cb_push_back(cb_min, 4);
        }
    }
};

}  // namespace

void kernel_main() {
    const uint32_t q_addr = get_arg_val<uint32_t>(0);
    const uint32_t k_addr = get_arg_val<uint32_t>(1);
    const uint32_t v_addr = get_arg_val<uint32_t>(2);
    const uint32_t list_addr = get_arg_val<uint32_t>(3);
    const uint32_t out_addr = get_arg_val<uint32_t>(4);
    const uint32_t core = get_arg_val<uint32_t>(5);
    const auto q = TensorAccessor(q_args, q_addr, q_tile);
    const auto list = TensorAccessor(list_args, list_addr, list_page);
    const auto out = TensorAccessor(out_args, out_addr, q_tile);

    const uint32_t scr = (get_write_ptr(cb_scratch) + 63) & ~63U;
    const uint32_t pool = (get_write_ptr(cb_pool) + 63) & ~63U;  // the same address on every core
    const uint32_t stack = (get_write_ptr(cb_stack) + 63) & ~63U;
    const auto stack_record = [&](uint32_t l) { return stack + (l * record_bytes); };

    if constexpr (role == 0) {
        const Banks kb = banks_of(TensorAccessor(k_args, k_addr, kv_tile));
        Reader rd{.core = core, .scr = scr, .pool = pool, .stack = stack, .bounce = scr + bounce0_off};
        uint32_t k_next = 0;  // this core's next slot ordinal
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t base = r * slots_per_row;
            // This core's slots of row r: ordinals k0 .. k0 + count − 1.
            const uint32_t k0 = k_next;
            uint32_t count = 0;
            while (core + ((k0 + count) * num_cores) < base + slots_per_row) {
                ++count;
            }
            k_next = k0 + count;
            bool valid[kMaxSlotsPerRow > 0 ? kMaxSlotsPerRow : 1];
            // Units.
            for (uint32_t w = 0; w < count; ++w) {
                const uint32_t s = core + ((k0 + w) * num_cores);
                const uint32_t i = (s - base) / 2, g = (s - base) & 1U;
                uint32_t avail = 0;
                volatile tt_l1_ptr uint32_t* ent = rd.window(list, k0 + w, avail);
                valid[w] = ent[0] != kSkip;
                if (!valid[w]) {
                    continue;
                }
                DeviceZoneScopedN("unit");
                const uint32_t qslot = (s / num_cores) % pool_depth;
                const uint32_t pool_rec = pool_record(pool, qslot);
                const uint32_t j0 = i * unit_pieces;
                for (uint32_t j = j0; j < j0 + unit_pieces; ++j) {
                    if (j != j0) {
                        const uint32_t first = j * piece;
                        avail = list_len - first < piece + 1 ? list_len - first : piece + 1;
                        ent = l1(read_aligned(list.get_noc_addr(r, first * 4), avail * 4, scr + unit_list_off));
                        noc_async_read_barrier();
                        invalidate_l1_cache();
                    }
                    const uint32_t lim = avail < piece ? avail : piece;
                    uint32_t cnt = 0;
                    while (cnt < lim && ent[cnt] != kSkip) {
                        ++cnt;
                    }
                    const bool last = j + 1 == j0 + unit_pieces || cnt < piece || avail <= piece || ent[piece] == kSkip;
                    const uint32_t dst0 = unit_level == 0 ? pool_rec : stack_record(0);
                    rd.run_piece(kb, r, g, ent, cnt, dst0, unit_level == 0 ? qslot + 1 : 0, j == j0, last);
                    // The stack: fold the finished level-(l − 1) node into level l while nodes complete.
                    uint32_t x = dst0;
                    uint32_t idx = j;
                    for (uint32_t l = 1; l <= unit_level; ++l, idx /= fan_in) {
                        const uint32_t dl = l == unit_level ? pool_rec : stack_record(l);
                        if (idx % fan_in == 0) {
                            rd.task(kCopy, x, dl, l == unit_level ? qslot + 1 : 0);
                            ++rd.writes_issued;
                        } else {
                            rd.ctrl(kNode, 2, 0, 0);
                            rd.input(dl, true);
                            rd.input(x);
                            rd.task(kStore, dl, 0, 0);
                            ++rd.writes_issued;
                        }
                        if (idx % fan_in != fan_in - 1 && !last) {
                            break;
                        }
                        x = dl;
                    }
                    if (last) {
                        break;
                    }
                }
            }
            // Whether piece x of row r exists (x is a multiple of F^u here, so the first piece of a unit): the row's
            // units are counted once, from their start words read in one batch, when a combine level first asks.
            uint32_t units = kSkip;
            const auto exists = [&](uint32_t x) {
                if (units == kSkip) {
                    units = rd.row_units(list, r);
                }
                return x / unit_pieces < units;
            };
            // The combine levels.
            for (uint32_t l = unit_level; l <= (top_level > unit_level ? top_level : unit_level); ++l) {
                const uint32_t span = power(fan_in, l);
                for (uint32_t w = 0; w < count; ++w) {
                    const uint32_t s = core + ((k0 + w) * num_cores);
                    const uint32_t i = (s - base) / 2, g = (s - base) & 1U;
                    const uint32_t qslot = (s / num_cores) % pool_depth;
                    const uint32_t own = pool_record(pool, qslot);
                    if (i == 0) {
                        if (!valid[w]) {
                            if (l == unit_level) {
                                rd.task(kZero, r, g, 0);
                            }
                            continue;
                        }
                        if (l > unit_level && !exists(power(fan_in, l - 1))) {
                            continue;  // the root was below l
                        }
                    }
                    const uint32_t e = i == 0 ? 0 : chain_end(i);
                    if (i != 0 && (l > e || !valid[w])) {
                        if (l == e) {
                            rd.task(kPublish, qslot, 0, 0);
                        }
                        continue;
                    }
                    const bool finish = i == 0 && !exists(span);
                    const uint32_t index = (i * unit_pieces) / span;
                    // The inputs past the own record.
                    uint32_t from[16], rec[16], qs[16], pub[16];
                    uint32_t n = 0;
                    if (l > unit_level) {
                        const uint32_t child_span = span / fan_in;
                        for (uint32_t t = 1; t < fan_in; ++t) {
                            const uint32_t c = (index * fan_in) + t;
                            if (!exists(c * child_span)) {
                                break;
                            }
                            const uint32_t sc = base + (2 * c * (child_span / unit_pieces)) + g;
                            from[n] = sc % num_cores;
                            qs[n] = (sc / num_cores) % pool_depth;
                            rec[n] = pool_record(pool, qs[n]);
                            pub[n] = publication(sc);
                            ++n;
                        }
                    }
                    if (n > 0 || finish) {
                        DeviceZoneScopedN("node");
                        rd.ctrl(kNode, n + 1, finish ? 1 : 0, 0);
                        rd.input(own, true);
                        rd.remote_inputs(from, rec, qs, pub, n);
                        if (finish) {
                            rd.task(kOut, r, g, 0);
                        } else {
                            rd.task(kStore, own, 0, 0);
                            ++rd.writes_issued;
                        }
                    }
                    if (i != 0 && l == e) {
                        rd.task(kPublish, qslot, 1, 0);
                    }
                }
            }
        }
        rd.task(kEnd, 0, 0, 0);
        rd.ctrl(kEnd, 0, 0, 0);
        noc_async_atomic_barrier();
    } else {
        // Role 1 (idle until role 0's first task, so the setup stores are here).
        for (uint32_t i = 0; i < pool_header / 4; ++i) {
            l1(pool)[i] = 0;  // the freed counts, before any publication
        }
        cb_reserve_back(cb_scaler, 1);
        for (uint32_t i = 0; i < 512; ++i) {
            l1(get_write_ptr(cb_scaler))[i] = 0x3F80'3F80U;  // bf16 1.0 everywhere
        }
        cb_push_back(cb_scaler, 1);
        const Banks vb = banks_of(TensorAccessor(v_args, v_addr, kv_tile));
        const uint32_t bounce = scr;
        const uint32_t stage = scr + stage_off;
        const uint32_t zero = scr + zero_off;
        for (uint32_t i = 0; i < 16; ++i) {
            l1(zero)[i] = 0;
        }
        volatile tt_l1_ptr uint32_t* published = l1(get_semaphore(sem_published));
        volatile tt_l1_ptr uint32_t* written = l1(get_semaphore(sem_written));
        uint32_t n_published = 0, n_written = 0;
        uint32_t need[pool_depth];  // records of each pool slot that other cores take
        for (uint32_t i = 0; i < pool_depth; ++i) {
            need[i] = 0;
        }
        const auto fresh = [&](uint32_t q1) {
            if (q1 != 0) {
                noc_semaphore_wait_min(l1(pool + (16 * (q1 - 1))), need[q1 - 1]);
            }
        };
        const auto wrote = [&] {
            noc_async_read_barrier();
            noc_semaphore_set(written, ++n_written);
        };
        // Out rows of (r, g): 8 q heads × 8 d tiles × 2 face rows, from the 2 record-layout tiles at src (0: +0). A
        // write's L1 source must sit at its destination's offset mod 64: the 2 tiles are copied once to a 64-B aligned
        // stage, and for bf16 once more 32 B on, so each face row has a copy at either parity.
        const auto write_out = [&](uint32_t r, uint32_t g, uint32_t src) {
            const uint32_t rho = r & 31U;
            const uint32_t row_off = ((2 * (rho / 16)) * 256 * es) + ((rho & 15U) * face_row);
            const uint32_t lo = row_off & 63U;  // the out pages are 64-B aligned
            constexpr uint32_t stage1 = 2 * q_tile + 32;
            if (src != 0) {
                local_copy(stage, src, 2 * q_tile);
                if constexpr (!q_fp32) {
                    local_copy(stage + stage1, src, 2 * q_tile);
                }
                noc_async_read_barrier();
            }
            const auto from_of = [&](uint32_t i, uint32_t t, uint32_t hh) {
                if (src == 0) {
                    return zero + lo;
                }
                const uint32_t tt = t & 3U;
                const uint32_t rel =
                    ((t / 4) * q_tile) + (((2 * (tt / 2)) + hh) * 256 * es) + (((8 * (tt & 1U)) + i) * face_row);
                if constexpr (!q_fp32) {
                    if ((rel & 63U) != lo) {
                        return stage + stage1 + rel;
                    }
                }
                return stage + rel;
            };
            if constexpr (out_args.is_dram) {
                // Out page (r/32)·128 + 8h + t: bank t, in-bank index (r/32)·16 + h. One state per bank.
                for (uint32_t t = 0; t < kDt; ++t) {
                    const uint64_t a0 = out.get_noc_addr(t, 0);
                    const uint32_t stride =
                        static_cast<uint32_t>(out.get_noc_addr(t + kDt, 0)) - static_cast<uint32_t>(a0);
                    const uint32_t base = static_cast<uint32_t>(a0) + ((((r / 32) * 16) + (8 * g)) * stride) + row_off;
                    noc_async_write_one_packet_set_state(a0, face_row);
                    for (uint32_t i = 0; i < 8; ++i) {
                        for (uint32_t hh = 0; hh < 2; ++hh) {
                            noc_async_write_one_packet_with_state(
                                from_of(i, t, hh), base + (i * stride) + (hh * 256 * es));
                        }
                    }
                }
                noc_async_writes_flushed();
                return;
            }
            for (uint32_t i = 0; i < 8; ++i) {
                for (uint32_t t = 0; t < kDt; ++t) {
                    const uint64_t a = out.get_noc_addr(((r / 32) * 128) + (8 * ((8 * g) + i)) + t, row_off);
                    for (uint32_t hh = 0; hh < 2; ++hh) {
                        noc_async_write(from_of(i, t, hh), a + (hh * 256 * es), face_row);
                    }
                }
            }
            noc_async_writes_flushed();
        };
        while (true) {
            cb_wait_front(cb_task, 1);
            volatile tt_l1_ptr uint32_t* task = l1(get_read_ptr(cb_task));
            const uint32_t type = task[0];
            if (type == kEnd) {
                cb_pop_front(cb_task, 1);
                break;
            }
            if (type == kPiece) {
                const uint32_t r = task[1], g = task[2], cnt = task[3], dst = task[4], q1 = task[5];
                if (task[6] != 0) {
                    DeviceZoneScopedN("gather-q");
                    cb_reserve_back(cb_q, kDt);
                    gather_q(q, r, g, get_write_ptr(cb_q), bounce);
                    cb_push_back(cb_q, kDt);
                }
                for (uint32_t c = 0; c * 32 < cnt; ++c) {
                    const uint32_t cc = cnt - (32 * c) < 32 ? cnt - (32 * c) : 32;
                    DeviceZoneScopedN("gather-v");
                    cb_reserve_back(cb_v, kDt);
                    gather_chunk(vb, g, task + 16 + (32 * c), cc, get_write_ptr(cb_v), bounce, core + c + 4);
                    cb_push_back(cb_v, kDt);
                }
                // The partial's 10 tiles (m, l, o 0 .. 7) into the record layout, rows 0 .. 7 of a face at a time.
                cb_wait_front(cb_part, 10);
                fresh(q1);
                const uint32_t src = get_read_ptr(cb_part);
                for (uint32_t x = 0; x < 2; ++x) {  // M, L
                    for (uint32_t rep = 0; rep < 4; ++rep) {
                        local_copy(
                            dst + (x * f32_tile) + ((rep / 2) * 2048) + ((rep & 1U) * 512), src + (x * f32_tile), 512);
                    }
                }
                for (uint32_t t = 0; t < kDt; ++t) {
                    const uint32_t o = dst + ((2 + (t / 4)) * f32_tile);
                    const uint32_t tt = t & 3U;
                    for (uint32_t h = 0; h < 2; ++h) {
                        local_copy(
                            o + (((2 * (tt / 2)) + h) * 1024) + ((tt & 1U) * 512),
                            src + ((2 + t) * f32_tile) + (h * 1024),
                            512);
                    }
                }
                wrote();
                cb_pop_front(cb_part, 10);
            } else if (type == kCopy) {
                fresh(task[3]);
                local_copy(task[2], task[1], record_bytes);
                wrote();
            } else if (type == kStore) {
                cb_wait_front(cb_node, 4);
                local_copy(task[1], get_read_ptr(cb_node), record_bytes);
                wrote();
                cb_pop_front(cb_node, 4);
            } else if (type == kPublish) {
                if (task[2] != 0) {
                    ++need[task[1]];
                }
                noc_semaphore_set(published, ++n_published);
            } else if (type == kOut) {
                DeviceZoneScopedN("write-out");
                cb_wait_front(cb_out, 2);
                write_out(task[1], task[2], get_read_ptr(cb_out));
                cb_pop_front(cb_out, 2);
            } else {
                write_out(task[1], task[2], 0);
            }
            cb_pop_front(cb_task, 1);
        }
        noc_async_write_barrier();
    }
}
