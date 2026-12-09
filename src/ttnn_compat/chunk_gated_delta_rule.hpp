// SPDX-License-Identifier: Apache-2.0

#pragma once

// ttnn::transformer::chunk_gated_delta_rule is exported by _ttnncpp.so, but its headers are not installed
// (docs/architecture.md § Open issues, TTMETAL-DEV-HEADERS). The declarations of the installed commit 670c211f1e,
// ttnn/cpp/ttnn/operations/transformer/chunk_gated_delta_rule/chunk_gated_delta_rule{,_config}.hpp, without comments
// (the config variant is part of the mangled signature and its layout is ABI; see there for the parameters); drop this
// file once the headers ship.

#include <cstdint>
#include <optional>
#include <tuple>
#include <variant>

#include <ttnn/operations/core/compute_kernel/compute_kernel_config.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/types.hpp>

namespace ttnn::transformer {

struct ChunkGdnMonoProgramConfig {};

struct ChunkGdnPhasedProgramConfig {
    bool use_mcast = true;
    bool scan_serial = false;
    bool prep_serial = false;
};

struct ChunkGdnFusedProgramConfig {
    std::optional<uint32_t> num_producers;
    std::optional<uint32_t> num_receivers;
    std::optional<bool> row_local;
    std::optional<uint32_t> handoff_depth;
    bool unicast = true;
    bool posted = false;
    std::optional<bool> producer_pool;
    std::optional<float> pool_extra_share;
    bool handoff_checks = false;
    uint32_t handoff_fault = 0;
    std::optional<uint32_t> wave_heads;
};

using ChunkGdnProgramConfig =
    std::variant<ChunkGdnMonoProgramConfig, ChunkGdnPhasedProgramConfig, ChunkGdnFusedProgramConfig>;

enum class ChunkGdnWyInverse : uint32_t {
    AUTO = 0,
    HORNER = 1,
    FORWARD_SUBSTITUTION = 2,
};

std::tuple<ttnn::Tensor, std::optional<ttnn::Tensor>> chunk_gated_delta_rule(
    const ttnn::Tensor& q,
    const ttnn::Tensor& k,
    const ttnn::Tensor& v,
    const ttnn::Tensor& g,
    const ttnn::Tensor& beta,
    std::optional<float> scale = std::nullopt,
    const std::optional<ttnn::Tensor>& initial_state = std::nullopt,
    bool output_final_state = false,
    uint32_t chunk_size = 64,
    bool use_qk_l2norm = false,
    bool output_head_major = false,
    const std::optional<ChunkGdnProgramConfig>& program_config = std::nullopt,
    ChunkGdnWyInverse wy_inverse = ChunkGdnWyInverse::AUTO,
    const std::optional<ttnn::MemoryConfig>& memory_config = std::nullopt,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config = std::nullopt,
    const std::optional<ttnn::Tensor>& eye = std::nullopt,
    const std::optional<ttnn::Tensor>& tril = std::nullopt,
    const std::optional<ttnn::Tensor>& ones = std::nullopt,
    const std::optional<ttnn::Tensor>& masks = std::nullopt,
    std::optional<uint32_t> num_key_heads = std::nullopt);

}  // namespace ttnn::transformer
