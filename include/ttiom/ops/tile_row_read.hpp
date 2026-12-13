// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <ttnn/tensor/tensor.hpp>

#include "ttiom/ops/row_write.hpp"  // skip_row

namespace ttiom::ops {

// A src tile row with at least this many written rows is read whole (the dense path), else row by row.
inline constexpr std::uint32_t tile_row_read_dense_rows = 3;

// The reverse of write_tile_rows, scattering as write_rows does: for each r < R with rows[r] != skip_row and
// rows[r] + row_offset < T: dst row (rows[r] + row_offset) = src row r, unpacked from src's TILE format, byte for
// byte (bit-exact, -0 and NaN payloads included). Every other byte of dst is unchanged. Enqueued on CQ0; allocates
// nothing; traceable: row_offset is a runtime argument, so calls that differ only in it or in buffer addresses share
// one program, and a trace replays the captured value.
//
// src [1, 1, R, W]: FLOAT32, TILE (32 x 32 tiles of 16 x 16 faces), interleaved, in DRAM; R and W positive multiples
// of 32 (a dense::page_view of a wider tensor's first pages works). dst [1, 1, T, W]: FLOAT32, ROW_MAJOR,
// interleaved, in DRAM, T >= 1. rows [R]: UINT32, ROW_MAJOR, interleaved, in DRAM or L1. The targets of written rows
// must be distinct; a dst row written twice has unspecified content. BFLOAT16 is refused: its 32-byte face rows do
// not keep the 64-byte NoC alignment of DRAM reads.
//
// Each row of a tile is two 64-byte face-row pieces. A src tile row with fewer than tile_row_read_dense_rows written
// rows is read row by row, only those pieces (one fp32 row of [32, 248,320]: ~46 us); one with at least that many is
// read in whole tiles and rearranged in L1 (32 rows of it: ~270 us). The path is chosen on the device per tile row,
// from the table, so one program and one trace serve both. The W / 32 tile columns are split over the compute grid; a
// core keeps all row ids and either 4 rows of its columns (128 bytes a column) or the dense path's tile and row buffers
// (at least one tile) in the op's 512 KiB per-core L1 scratch, and a larger call throws.
void read_tile_rows(
    const ttnn::Tensor& src, const ttnn::Tensor& rows, const ttnn::Tensor& dst, std::uint32_t row_offset = 0);

}  // namespace ttiom::ops
