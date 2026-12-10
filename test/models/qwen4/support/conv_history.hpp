// SPDX-License-Identifier: Apache-2.0

// Qwen's Engram conv history between EngramHistory's slot order and HF's cache order (docs/MODELS.md § 6.12 item 3):
// a set's 9 rows hold position p at slot p mod 9; HF's conv state at R is [width, 9], column i the position
// R − 9 + i (oldest first), zeros before position 0. Also GDN's conv state from HF's order into GdnState's. Host only.

#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace ttiom::test::qwen4 {

inline constexpr int kConvSlots = 9;

// A set's rows [9, width] in slot order at R → HF's [width, 9]: column i is slot (R + i) mod 9.
std::vector<float> slots_to_hf(std::span<const float> slots, std::int64_t R, int width);
// HF's [width, 9] at R → the set's rows [9, width] in slot order.
std::vector<float> hf_to_slots(std::span<const float> hf, std::int64_t R, int width);

// GDN's conv state: HF's [8192, 4] (channels × the last 4 inputs) → GdnState's history [3, 8192], oldest first (HF's
// column 0 is dropped). std::invalid_argument unless 8192 · 4 values.
std::vector<float> gdn_hf_history(std::span<const float> hf);

}  // namespace ttiom::test::qwen4
