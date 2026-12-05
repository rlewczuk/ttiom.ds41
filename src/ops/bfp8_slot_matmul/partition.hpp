// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// The host planning of ttiom::ops::bfp8_slot_matmul. The units, items and multicast rectangle are mxfp4_matmul's
// form-free ones (src/ops/mxfp4_matmul/partition.hpp); only the K block differs.
namespace ttiom::ops::detail {

// K tiles per K block for x blocks of mt tile rows: the largest divisor of kt that is a multiple of 8 with
// mt · kb <= 160 (kMxfp4XBlockTiles), else the largest divisor with mt · kb <= 160 (kt may be odd). Throws
// std::invalid_argument when kt or mt is 0 or mt > 160.
std::uint32_t bfp8_block_k(std::uint32_t kt, std::uint32_t mt);

}  // namespace ttiom::ops::detail
