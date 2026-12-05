// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <ttnn/tensor/tensor.hpp>

namespace ttiom::ops::detail {

// ttiom::ops::qsa_attention with pieces of piece_entries list entries (a positive multiple of 32, else
// std::invalid_argument) in place of kQsaPieceEntries, for the tests and opbench's sweep.
void qsa_attention(
    const ttnn::Tensor& q,
    const ttnn::Tensor& k,
    const ttnn::Tensor& v,
    const ttnn::Tensor& list,
    float scale,
    const ttnn::Tensor& out,
    std::uint32_t piece_entries);

}  // namespace ttiom::ops::detail
