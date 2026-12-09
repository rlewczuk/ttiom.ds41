// SPDX-License-Identifier: Apache-2.0

#include "models/qwen4/dense/engram_history.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include <ttnn/operations/creation/creation.hpp>

#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/ops/row_write.hpp"

namespace ttiom::models::qwen4 {

namespace {

ttnn::Tensor zeros(ttnn::MeshDevice& device, std::uint32_t rows) {
    return ttnn::zeros(
        ttnn::Shape({1, 1, rows, static_cast<std::uint32_t>(EngramHistory::kWidth)}),
        ttnn::DataType::FLOAT32,
        ttnn::Layout::ROW_MAJOR,
        std::ref(device),
        tt::tt_metal::MemoryConfig{});
}

}  // namespace

EngramHistory::EngramHistory(ttnn::MeshDevice& device, int sets) : sets_(sets) {
    if (sets < 1) {
        throw std::invalid_argument("qwen4 EngramHistory: " + std::to_string(sets) + " sets");
    }
    history_ = zeros(device, static_cast<std::uint32_t>(kSlots * sets));
    zeros_ = zeros(device, kSlots);
    std::vector<std::uint32_t> ids(kSlots);
    for (int i = 0; i < kSlots; ++i) {
        ids[static_cast<std::size_t>(i)] = static_cast<std::uint32_t>(i);
    }
    const tt::tt_metal::TensorSpec spec(
        ttnn::Shape({static_cast<std::uint32_t>(kSlots)}),
        tt::tt_metal::TensorLayout(
            ttnn::DataType::UINT32, tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR), tt::tt_metal::MemoryConfig{}));
    slots_ = ttnn::Tensor::from_vector(ids, spec, &device);
}

void EngramHistory::reset(int set) {
    if (set < 0 || set >= sets_) {
        throw std::invalid_argument(
            "qwen4 EngramHistory::reset: set " + std::to_string(set) + " outside [0, " + std::to_string(sets_) + ")");
    }
    ops::write_rows(zeros_, slots_, history_, static_cast<std::uint32_t>(first_row(set)));
}

std::unique_ptr<EngramHistory> make_engram_history(const dense::Context& ctx, int sets) {
    if (ctx.engram_layers.empty()) {
        return nullptr;
    }
    return std::make_unique<EngramHistory>(ctx.device, sets);
}

}  // namespace ttiom::models::qwen4
