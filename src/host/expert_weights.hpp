// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/io.hpp"

namespace ttiom::host::detail {

struct StackedExperts {
    gguf::Type type;
    std::array<std::uint64_t, 3> ne;  // GGUF order {K, N, X}
    FileRange bytes;
    std::uint64_t slice_size;
};

// What ColdExpertFfn reads: the metadata (block_count, expert_used_count,
// swiglu_clamp_exp), each layer's stacked expert tensors, experts[3 * layer + Matrix],
// and each tensor's first byte, data[i] for experts[i]. Tests build it over synthetic
// buffers.
struct ExpertSource {
    const gguf::Reader* metadata = nullptr;
    std::vector<StackedExperts> experts;
    std::vector<const std::byte*> data;
};

}  // namespace ttiom::host::detail
