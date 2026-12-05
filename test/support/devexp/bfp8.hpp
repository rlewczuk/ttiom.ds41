// SPDX-License-Identifier: Apache-2.0

// The host decode and random writer of BFP8_b Coded Form pages (docs/formats.md § Coded Pack, BFP8_b page layout):
// the reference values of bfp8_slot_matmul's tests and the synthetic BFP8_b slots of the 8-bit run's. Host code only.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "emulation.hpp"

namespace ttiom::test::devexp {

// W [rows, cols] = [N, K] in fp32 from one matrix's BFP8_b pages, exact: (-1)^sign · q · 2^(e - 133) for any bytes.
// Throws std::invalid_argument unless rows % 32 == 0, cols % 32 == 0 (both > 0) and pages.size() == rows · cols / 1024
// · 1088.
Matrix decode_bfp8_pages(std::span<const std::byte> pages, int rows, int cols);

// Deterministic random BFP8_b pages of W [rows, cols]: exponents uniform in 117-127, magnitude bytes uniform over the
// 255 other than 0x80, a face row's 16 redrawn until one has q >= 64 (so e is the row's largest fp32 exponent, as
// tt-metal's packer writes it). Throws as decode_bfp8_pages.
std::vector<std::byte> make_bfp8_pages(int rows, int cols, std::uint64_t seed);

}  // namespace ttiom::test::devexp
