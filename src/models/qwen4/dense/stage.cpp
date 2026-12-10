// SPDX-License-Identifier: Apache-2.0

#include "models/qwen4/dense/stage.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>

namespace ttiom::models::qwen4 {

ttnn::Tensor scratch(StageEnv& env, int width, ttnn::DataType dtype) {
    return ttnn::zeros(
        ttnn::Shape({1, 1, static_cast<std::uint32_t>(env.R), static_cast<std::uint32_t>(width)}),
        dtype,
        ttnn::Layout::TILE,
        std::ref(env.device),
        tt::tt_metal::MemoryConfig{});
}

tt::tt_metal::TensorSpec spec(ttnn::Shape shape, ttnn::DataType dtype, ttnn::Layout layout) {
    return {
        std::move(shape),
        tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout), tt::tt_metal::MemoryConfig{})};
}

void mul(const ttnn::Tensor& a, const ttnn::Tensor& b, const ttnn::Tensor& out) {
    ttnn::multiply(a, b, std::nullopt, std::nullopt, out, {}, {}, {}, /*fast_and_approximate_mode=*/false);
}

void add(const ttnn::Tensor& a, const ttnn::Tensor& b, const ttnn::Tensor& out) {
    ttnn::add(a, b, std::nullopt, std::nullopt, out);
}

std::vector<bfloat16> bf16_values(
    const StageEnv& env, int layer, const std::string& name, std::size_t n, std::string_view stage) {
    const ttnn::Tensor& w = env.weight(layer, name);
    const std::string what = "qwen4 " + std::string(stage) + ": layers." + std::to_string(layer) + "." + name;
    if (w.dtype() != ttnn::DataType::BFLOAT16) {
        throw std::invalid_argument(what + " is not bf16");
    }
    std::vector<bfloat16> v = w.to_vector<bfloat16>();
    if (v.size() != n) {
        throw std::invalid_argument(what + " has " + std::to_string(v.size()) + " values, not " + std::to_string(n));
    }
    return v;
}

const ttnn::Tensor& StageEnv::weight(int layer, std::string_view name) const {
    if (options.layers && std::find(options.layers->begin(), options.layers->end(), layer) == options.layers->end()) {
        throw std::logic_error(
            "qwen4: a stage asked for " + std::string(name) + " of layer " + std::to_string(layer) +
            ", which RecipeOptions::layers left out");
    }
    return weights.at(layer, name);
}

const ttnn::Tensor& StageEnv::top(std::string_view name) const {
    if (!options.top) {
        throw std::logic_error(
            "qwen4: a stage asked for " + std::string(name) + " of the top, which RecipeOptions left out");
    }
    return weights.top(name);
}

std::span<const ttnn::Tensor> StageEnv::top_chunks(std::string_view name) const {
    if (!options.top) {
        throw std::logic_error(
            "qwen4: a stage asked for " + std::string(name) + " of the top, which RecipeOptions left out");
    }
    return weights.top_chunks(name);
}

}  // namespace ttiom::models::qwen4
