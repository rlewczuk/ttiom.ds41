// SPDX-License-Identifier: Apache-2.0
//
// ttiom QSA index list: the units [first, first + count) of partition.hpp, u = r * C + c, each list columns
// [a, b) = [16 * g0, min(16 * g1, L)) of row r. Per unit the core reads the picks prefix that the chunk can need
// (lanes 0 .. min(K, b / 4)) and the tails row into one of two L1 slots, finds n' (the first skip_row lane in the
// prefix, else its end: either n itself or a value whose 4 n' >= b, so that no tail or sentinel falls in the chunk),
// forms the chunk's entries (pick rows, the tail rows, sentinels) and writes it to the list. Unit k + 1's reads are
// in flight while unit k is formed; a slot is refilled only after its last write has left L1.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

namespace {

constexpr uint32_t sentinel = 0xFFFFFFFF;
constexpr uint32_t granule = 16;  // u32 entries, 64 B

constexpr uint32_t round_up(uint32_t x, uint32_t m) { return (x + m - 1) / m * m; }
constexpr uint32_t min_u32(uint32_t x, uint32_t y) { return x < y ? x : y; }
constexpr uint32_t max_u32(uint32_t x, uint32_t y) { return x > y ? x : y; }

}  // namespace

void kernel_main() {
    const uint32_t picks_addr = get_arg_val<uint32_t>(0);
    const uint32_t tails_addr = get_arg_val<uint32_t>(1);
    const uint32_t list_addr = get_arg_val<uint32_t>(2);
    const uint32_t first = get_arg_val<uint32_t>(3);
    const uint32_t count = get_arg_val<uint32_t>(4);
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(0);   // 2 * slot_bytes + align bytes
    constexpr uint32_t align = get_compile_time_arg_val(1);        // the largest NoC alignment, a power of 2, <= 64
    constexpr uint32_t chunks = get_compile_time_arg_val(2);       // C
    constexpr uint32_t picks_width = get_compile_time_arg_val(3);  // K
    constexpr uint32_t width = 4 * picks_width + 4;                // L
    constexpr auto picks_args = TensorAccessorArgs<4>();
    constexpr auto tails_args = TensorAccessorArgs<picks_args.next_compile_time_args_offset()>();
    constexpr auto list_args = TensorAccessorArgs<tails_args.next_compile_time_args_offset()>();
    const auto picks = TensorAccessor(picks_args, picks_addr);
    const auto tails = TensorAccessor(tails_args, tails_addr);
    const auto list = TensorAccessor(list_args, list_addr);

    // A chunk's granules: the first G % C chunks get one more; the last granule of the row may be partial. The device
    // twin of QsaIndexListPartition::bounds (partition.cpp), with unit() below: change both together.
    constexpr uint32_t granules = (width + granule - 1) / granule;
    constexpr uint32_t q = granules / chunks;
    constexpr uint32_t extra = granules % chunks;
    constexpr uint32_t chunk_bytes = (q + (extra != 0 ? 1 : 0)) * granule * 4;
    // A slot: the list chunk, the picks prefix, the tails row; every part a multiple of 64 B.
    constexpr uint32_t picks_off = chunk_bytes;
    constexpr uint32_t tails_off = picks_off + round_up(picks_width * 4, 64);
    constexpr uint32_t slot_bytes = tails_off + 64;

    // Scratch, never pushed. An L1 address must match its DRAM peer modulo the NoC alignment, and every DRAM page
    // and offset here is a multiple of 64 B, so the slots start aligned up.
    CircularBuffer scratch_cb(cb_scratch);
    scratch_cb.reserve_back(1);
    const uint32_t base_l1 = (scratch_cb.get_write_ptr() + align - 1) & ~(align - 1);

    struct Unit {
        uint32_t row, a, b;  // list columns [a, b)
    };
    const auto unit = [&](uint32_t u) {
        const uint32_t r = u / chunks;
        const uint32_t c = u - r * chunks;
        const uint32_t g0 = c * q + (c < extra ? c : extra);
        const uint32_t n = q + (c < extra ? 1 : 0);
        return Unit{r, g0 * granule, min_u32((g0 + n) * granule, width)};
    };
    // The picks lanes a chunk ending at b can need: entry x < b comes from lane x / 4 < b / 4 (b is a multiple of 4).
    const auto prefix = [](const Unit& w) { return min_u32(picks_width, w.b / 4); };
    const auto issue_reads = [&](uint32_t u, uint32_t slot_l1) {
        const Unit w = unit(u);
        noc_async_read(picks.get_noc_addr(w.row), slot_l1 + picks_off, prefix(w) * 4);
        noc_async_read(tails.get_noc_addr(w.row), slot_l1 + tails_off, 8);
    };

    if (count > 0) {
        issue_reads(first, base_l1);
    }
    for (uint32_t k = 0; k < count; ++k) {
        const uint32_t slot_l1 = base_l1 + (k & 1) * slot_bytes;
        noc_async_read_barrier();  // unit k's reads (and k + 1's are not yet issued)
        if (k + 1 < count) {
            noc_async_writes_flushed();  // unit k - 1's write has left the other slot
            issue_reads(first + k + 1, base_l1 + ((k + 1) & 1) * slot_bytes);
        }
        const Unit w = unit(first + k);
        // Plain pointers, so that the loops' loads and stores overlap; the compiler barriers keep them after the
        // read barrier and the stores before the write.
        asm volatile("" ::: "memory");
        auto* e = reinterpret_cast<tt_l1_ptr uint32_t*>(slot_l1) - w.a;  // e[x] for list column x in [a, b)
        const auto* p = reinterpret_cast<const tt_l1_ptr uint32_t*>(slot_l1 + picks_off);
        const auto* t = reinterpret_cast<const tt_l1_ptr uint32_t*>(slot_l1 + tails_off);

        const uint32_t end = prefix(w);
        uint32_t n = 0;
        while (n < end && p[n] != sentinel) {
            ++n;
        }
        // Picks: lanes [a / 4, min(n, b / 4)), 4 rows each.
        const uint32_t i_end = min_u32(n, w.b / 4);
        for (uint32_t i = w.a / 4; i < i_end; ++i) {
            const uint32_t v = p[i] << 2;
            e[4 * i] = v;
            e[4 * i + 1] = v + 1;
            e[4 * i + 2] = v + 2;
            e[4 * i + 3] = v + 3;
        }
        // The tail: columns [4n, 4n + tc) within [a, b); tc above 3 is out of contract and read as 3, so that the
        // row keeps its last sentinel and nothing is written past it.
        const uint32_t tail = 4 * n;
        const uint32_t tail_end = tail + min_u32(t[1], 3);
        const uint32_t tb = t[0] << 2;
        const uint32_t x0 = max_u32(w.a, tail), x1 = min_u32(w.b, tail_end);
        for (uint32_t x = x0; x < x1; ++x) {
            e[x] = tb + (x - tail);
        }
        // Sentinels to b.
        for (uint32_t x = max_u32(w.a, tail_end); x < w.b; ++x) {
            e[x] = sentinel;
        }
        asm volatile("" ::: "memory");
        noc_async_write(slot_l1, list.get_noc_addr(w.row, w.a * 4), (w.b - w.a) * 4);
    }
    noc_async_write_barrier();
}
