// SPDX-License-Identifier: Apache-2.0
//
// ttiom TILE row read: for the src rows r whose target t = rows[r] passes row_write's limit (t < T - row_offset,
// which also skips 0xFFFFFFFF), copies this core's tile columns [c0, c0 + n) of src row r into dst row
// t + row_offset, bytes c0 * 128 .. (c0 + n) * 128. Row i of an fp32 tile is face row i % 16 of faces 2 (i / 16)
// (columns 0-15) and 2 (i / 16) + 1 (columns 16-31): two 64-byte pieces, 1,024 bytes apart, which sit side by side
// in the ROW_MAJOR row. The core reads all row ids in one read, then takes src's tile rows in turn:
// - fewer than dense_rows written rows (the row-by-row path): per row, its 2 n pieces from DRAM into a row slot, a
//   read barrier, and one write of the slot. The write of one row overlaps the reads of the next; the writes are
//   flushed before a slot is reused.
// - dense_rows or more (the dense path): whole 4 KiB tiles, chunk_tiles at a time into two tile buffers, so the next
//   chunk's reads overlap this chunk's work; each written row's slice assembled from the tiles by local L1 -> L1
//   NoC reads (64-B pieces are far cheaper there than from DRAM), and one write per slice.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t rows_addr = get_arg_val<uint32_t>(1);
    const uint32_t dst_addr = get_arg_val<uint32_t>(2);
    const uint32_t c0 = get_arg_val<uint32_t>(3);
    const uint32_t n = get_arg_val<uint32_t>(4);
    const uint32_t row_offset = get_arg_val<uint32_t>(5);
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(0);
    constexpr uint32_t align = get_compile_time_arg_val(1);         // the largest NoC alignment, a power of 2, <= 64
    constexpr uint32_t ids_bytes = get_compile_time_arg_val(2);     // a multiple of align
    constexpr uint32_t ids_align = get_compile_time_arg_val(3);     // the alignment of `rows`, a power of 2
    constexpr uint32_t num_ids = get_compile_time_arg_val(4);       // R
    constexpr uint32_t num_dst_rows = get_compile_time_arg_val(5);  // T
    constexpr uint32_t row_tiles = get_compile_time_arg_val(6);     // W / 32
    constexpr uint32_t slots = get_compile_time_arg_val(7);
    constexpr uint32_t slot_bytes = get_compile_time_arg_val(8);    // >= n * 128, a multiple of align
    constexpr uint32_t dense_rows = get_compile_time_arg_val(9);    // a tile row with this many written rows: dense
    constexpr uint32_t chunk_tiles = get_compile_time_arg_val(10);  // the dense path's tiles per chunk
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(11);
    constexpr auto rows_args = TensorAccessorArgs<12>();
    constexpr auto src_args = TensorAccessorArgs<rows_args.next_compile_time_args_offset()>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto rows = TensorAccessor(rows_args, rows_addr);
    const auto src = TensorAccessor(src_args, src_addr);
    const auto dst = TensorAccessor(dst_args, dst_addr);
    constexpr uint32_t piece = 64;  // 16 fp32 values
    constexpr uint32_t face_bytes = 1024;

    // Scratch, never pushed. An L1 address must match its DRAM peer modulo the NoC alignment; every DRAM page is
    // aligned and every piece offset is a multiple of 64, so each part starts aligned.
    CircularBuffer scratch_cb(cb_scratch);
    scratch_cb.reserve_back(1);
    const uint32_t ids_l1 = (scratch_cb.get_write_ptr() + align - 1) & ~(align - 1);
    const uint32_t slots_l1 = ids_l1 + ids_bytes;
    const auto* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids_l1);

    // The read is rounded up to the alignment of `rows`, which keeps it inside its aligned page.
    noc_async_read(rows.get_noc_addr(0), ids_l1, (num_ids * 4 + ids_align - 1) & ~(ids_align - 1));
    noc_async_read_barrier();
    invalidate_l1_cache();

    const uint32_t limit = row_offset < num_dst_rows ? num_dst_rows - row_offset : 0;
    uint32_t slot = 0;
    for (uint32_t tr = 0; tr < num_ids / 32; ++tr) {
        // The tile row's written rows: dense from dense_rows on, else row by row.
        uint32_t lane[32];  // row in tile
        uint32_t target[32];
        uint32_t k = 0;
        for (uint32_t i = 0; i < 32; ++i) {
            const uint32_t t = ids[tr * 32 + i];
            if (t < limit) {
                lane[k] = i;
                target[k++] = t;
            }
        }
        if (k == 0) {
            continue;
        }
        const uint32_t first_page = tr * row_tiles + c0;
        if (k < dense_rows) {
            for (uint32_t j = 0; j < k; ++j) {
                if (slot == slots) {
                    noc_async_writes_flushed();
                    slot = 0;
                }
                const uint32_t l1 = slots_l1 + slot * slot_bytes;
                const uint32_t at = (lane[j] >> 4) * 2 * face_bytes + (lane[j] & 15) * piece;
                for (uint32_t c = 0; c < n; ++c) {
                    const uint64_t tile = src.get_noc_addr(first_page + c);
                    noc_async_read(tile + at, l1 + c * 2 * piece, piece);
                    noc_async_read(tile + at + face_bytes, l1 + c * 2 * piece + piece, piece);
                }
                noc_async_read_barrier();
                noc_async_write(l1, dst.get_noc_addr(target[j] + row_offset, c0 * 2 * piece), n * 2 * piece);
                ++slot;
            }
            continue;
        }
        // Dense: whole tiles, chunk_tiles at a time into two tile buffers (the next chunk's reads overlap this
        // chunk's assembly), each written row's slice assembled in its row buffer, one write per slice.
        noc_async_writes_flushed();  // the slots share this memory
        slot = 0;
        const uint32_t tiles_l1[2] = {slots_l1, slots_l1 + chunk_tiles * tile_bytes};
        const uint32_t row_l1 = slots_l1 + 2 * chunk_tiles * tile_bytes;
        const auto read_chunk = [&](uint32_t c, uint32_t buf) {
            const uint32_t m = c + chunk_tiles < n ? chunk_tiles : n - c;
            for (uint32_t q = 0; q < m; ++q) {
                noc_async_read_page(first_page + c + q, src, tiles_l1[buf] + q * tile_bytes);
            }
        };
        read_chunk(0, 0);
        noc_async_read_barrier();
        uint32_t buf = 0;
        for (uint32_t c = 0; c < n; c += chunk_tiles, buf ^= 1) {
            const uint32_t m = c + chunk_tiles < n ? chunk_tiles : n - c;
            if (c + chunk_tiles < n) {
                read_chunk(c + chunk_tiles, buf ^ 1);
            }
            noc_async_writes_flushed();  // the row buffers are free again
            const uint32_t tiles = tiles_l1[buf];
            for (uint32_t j = 0; j < k; ++j) {
                const uint32_t at = (lane[j] >> 4) * 2 * face_bytes + (lane[j] & 15) * piece;
                const uint32_t out = row_l1 + j * chunk_tiles * 2 * piece;
                for (uint32_t q = 0; q < m; ++q) {
                    const uint32_t from = tiles + q * tile_bytes + at;
                    const uint32_t to = out + q * 2 * piece;
                    noc_async_read(get_noc_addr(from), to, piece);
                    noc_async_read(get_noc_addr(from + face_bytes), to + piece, piece);
                }
            }
            noc_async_read_barrier();  // the assembly (NoC) and the next chunk's tiles
            for (uint32_t j = 0; j < k; ++j) {
                noc_async_write(
                    row_l1 + j * chunk_tiles * 2 * piece,
                    dst.get_noc_addr(target[j] + row_offset, (c0 + c) * 2 * piece),
                    m * 2 * piece);
            }
        }
        noc_async_writes_flushed();
    }
    noc_async_write_barrier();
}
