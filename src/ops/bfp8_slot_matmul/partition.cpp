// SPDX-License-Identifier: Apache-2.0

#include "ops/bfp8_slot_matmul/partition.hpp"

#include <stdexcept>
#include <string>

#include "ops/mxfp4_matmul/partition.hpp"

namespace ttiom::ops::detail {

std::uint32_t bfp8_block_k(std::uint32_t kt, std::uint32_t mt) {
    if (kt == 0 || mt == 0 || mt > kMxfp4XBlockTiles) {
        throw std::invalid_argument(
            "bfp8_slot_matmul: no K block for " + std::to_string(kt) + " K tiles, " + std::to_string(mt) +
            " x tile rows");
    }
    std::uint32_t any = 0;
    for (std::uint32_t kb = kt; kb >= 1; --kb) {
        if (kt % kb != 0 || mt * kb > kMxfp4XBlockTiles) {
            continue;
        }
        if (kb % 8 == 0) {
            return kb;
        }
        if (any == 0) {
            any = kb;
        }
    }
    return any;
}

}  // namespace ttiom::ops::detail
