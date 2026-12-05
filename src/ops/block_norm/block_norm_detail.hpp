// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <ttnn/tensor/tensor.hpp>

namespace ttiom::ops::detail {

// ttiom::ops::block_norm at `chunks` chunks per group (0: the default, block_norm_partition), for opbench's sweep.
void block_norm(
    const ttnn::Tensor& in,
    const ttnn::Tensor& weight,
    float eps,
    const ttnn::Tensor& out,
    std::uint32_t chunks,
    std::uint32_t group = 0,
    bool zero_centred = false);

}  // namespace ttiom::ops::detail
