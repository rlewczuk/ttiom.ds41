// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <ttnn/tensor/tensor.hpp>

#include "ops/qsa_attention/partition.hpp"

namespace ttiom::ops::detail {

// ttiom::ops::qsa_attention with pieces of piece_entries list entries (a multiple of 32 in [32, 256]) and a combine
// fan-in F in [2, 16] (else std::invalid_argument) in place of kQsaPieceEntries and kQsaCombineFanIn, and at most
// stage_slots slots of the K/V stage (partition.hpp, QsaStage; 0: unstaged, 1: a window over 3,520 rows falls back
// to DRAM), for the tests and opbench's sweep.
void qsa_attention(
    const ttnn::Tensor& q,
    const ttnn::Tensor& k,
    const ttnn::Tensor& v,
    const ttnn::Tensor& list,
    float scale,
    const ttnn::Tensor& out,
    std::uint32_t piece_entries,
    std::uint32_t fan_in = kQsaCombineFanIn,
    std::uint32_t stage_slots = kQsaStageAuto);

}  // namespace ttiom::ops::detail
