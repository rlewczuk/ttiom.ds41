// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <ttnn/tensor/tensor.hpp>

namespace ttiom::ops::detail {

// ttiom::ops::qsa_index_list at `chunks` column chunks per row (0: the default, qsa_index_list_partition), for
// opbench's sweep and the tests.
void qsa_index_list(
    const ttnn::Tensor& picks, const ttnn::Tensor& tails, const ttnn::Tensor& list, std::uint32_t chunks);

}  // namespace ttiom::ops::detail
