// SPDX-License-Identifier: Apache-2.0

#include "models/qwen4/dense/buffers.hpp"

#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>

#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

namespace ttiom::models::qwen4 {

namespace {

// tt-metal does not clear DRAM, and the first steps read rows no write touched (docs/architecture.md § 3.7).
ttnn::Tensor zeros(
    ttnn::MeshDevice& device,
    int R,
    int width,
    ttnn::DataType dtype = ttnn::DataType::FLOAT32,
    ttnn::Layout layout = ttnn::Layout::TILE) {
    return ttnn::zeros(
        ttnn::Shape({1, 1, static_cast<std::uint32_t>(R), static_cast<std::uint32_t>(width)}),
        dtype,
        layout,
        std::ref(device),
        tt::tt_metal::MemoryConfig{});
}

}  // namespace

Buffers::Buffers(ttnn::MeshDevice& device, int R) :
    e0(zeros(device, R, kWidth, ttnn::DataType::BFLOAT16, ttnn::Layout::ROW_MAJOR)),
    streams(zeros(device, R, kStreams * kWidth)),
    attn_x(zeros(device, R, kWidth, ttnn::DataType::BFLOAT16)),
    attn_x32(zeros(device, R, kWidth)),
    attn_post(zeros(device, R, kPostWidth)),
    ffn_post(zeros(device, R, kPostWidth)),
    attn_y(zeros(device, R, kWidth)),
    mid(zeros(device, R, kStreams * kWidth)),
    ffn_x(zeros(device, R, kWidth, ttnn::DataType::BFLOAT16)),
    ffn_x32(zeros(device, R, kWidth)),
    routed(zeros(device, R, kWidth)),
    ffn_y(zeros(device, R, kWidth)),
    shared_y(zeros(device, R, kWidth)),
    staging(zeros(device, R, (kWidth / 2) + kExperts, ttnn::DataType::FLOAT32, ttnn::Layout::ROW_MAJOR)),
    R_(R) {
    sets_.emplace_back();
    // The chunk sets' members, one line each, under their owner.
    // 007-QWEN4-35B/QWEN-STACK/GR: the attention output's residual and the FFN's inputs and post
    carry(mid);
    carry(ffn_x);
    carry(ffn_x32);
    carry(ffn_post);
    // 007-QWEN4-35B/QWEN-STACK/MOE: the Shared Expert's output (segment B_L), read in layer L's FFN tail (segment
    // A_{L+1}, or H at the last layer)
    carry(shared_y);
}

void Buffers::carry(ttnn::Tensor& t) {
    if (added_) {
        throw std::logic_error("qwen4 buffers: a carried tensor after add_chunk_sets");
    }
    carried_.push_back(&t);
    sets_[0].push_back(t);
}

void Buffers::add_chunk_sets(int extra) {
    if (added_) {
        throw std::logic_error("qwen4 buffers: chunk sets are already added");
    }
    if (extra < 0) {
        throw std::invalid_argument("qwen4 buffers: a negative number of chunk sets");
    }
    if (extra > 0 && shared_gate.has_value()) {
        throw std::logic_error("qwen4 buffers: chunk sets with the router's Shared Expert gate (one set only)");
    }
    added_ = true;
    for (int c = 1; c <= extra; ++c) {
        std::vector<ttnn::Tensor> set;
        set.reserve(carried_.size());
        for (const ttnn::Tensor& src : sets_[0]) {
            ttnn::Tensor dst = ttnn::create_device_tensor(src.tensor_spec(), src.device());
            ttnn::copy(src, dst);
            set.push_back(dst);
        }
        sets_.push_back(std::move(set));
    }
}

void Buffers::bind_chunk(int c) {
    if (c < 0 || c >= chunk_sets()) {
        throw std::out_of_range(
            "qwen4 buffers: chunk set " + std::to_string(c) + " of " + std::to_string(chunk_sets()));
    }
    if (c == bound_) {
        return;
    }
    const std::vector<ttnn::Tensor>& set = sets_[static_cast<std::size_t>(c)];
    for (std::size_t i = 0; i < carried_.size(); ++i) {
        *carried_[i] = set[i];
    }
    bound_ = c;
}

}  // namespace ttiom::models::qwen4
