// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <span>

#include "ttiom/host/host_form.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/moe/moe_shape.hpp"

namespace ttiom::host::detail {

std::unique_ptr<HostForm> make_gguf_host_form(const GgufSet& source, const moe::MoeShape& shape, bool is_lossless_main);

// Creates a HostKernel directly for explicit per-layer (gate, up, down) quant types without
// writing a GGUF file (used by mixed-quant synthetic tests).
std::unique_ptr<HostKernel> make_gguf_kernel(
    std::span<const std::array<gguf::Type, 3>> layer_types, const moe::MoeShape& shape, ThreadPool& pool, int max_rows);

// Creates a HostKernel directly for a uniform quant type across all layers/matrices (used by
// synthetic benchmarking without writing temporary GGUF files).
std::unique_ptr<HostKernel> make_uniform_gguf_kernel(
    gguf::Type type, const moe::MoeShape& shape, ThreadPool& pool, int max_rows);

// Upper bound on GgufHostKernel scratch allocation for a uniform quant type (mirrors HostForm::scratch_bytes).
std::uint64_t gguf_uniform_scratch_bytes(gguf::Type type, const moe::MoeShape& shape, int max_rows);

}  // namespace ttiom::host::detail
