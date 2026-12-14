// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>

#include "ttiom/host/host_form.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/moe/moe_shape.hpp"

namespace ttiom::host::detail {

std::unique_ptr<HostForm> make_gguf_host_form(const GgufSet& source, const moe::MoeShape& shape, bool is_lossless_main);

// Creates a HostKernel directly for a uniform quant type across all layers/matrices (used by
// synthetic benchmarking without writing temporary GGUF files).
std::unique_ptr<HostKernel> make_uniform_gguf_kernel(
    gguf::Type type, const moe::MoeShape& shape, ThreadPool& pool, int max_rows);

}  // namespace ttiom::host::detail
