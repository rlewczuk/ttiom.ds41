// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace ttiom::ops {

// How a Hot kernel (mxfp4_matmul, bfp8_slot_matmul) picks its slots: scan, every slot against a device mask; grouped,
// one slot per group of x rows from device indices.
enum class SlotMode : std::uint8_t { scan, grouped };

}  // namespace ttiom::ops
