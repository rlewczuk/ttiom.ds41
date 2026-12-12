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
#include <ttnn/operations/matmul/matmul.hpp>

#include "dense/compute_config.hpp"
#include "models/qwen4/dense/dram_sharded_table.hpp"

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

WeightMatmul::WeightMatmul(
    StageEnv& env,
    std::string_view name,
    const ttnn::Tensor* weight,
    tt::tt_metal::MathFidelity fidelity,
    ttnn::DataType out,
    ttnn::DataType in0) :
    compute_(dense::matmul_config(fidelity)), out_(out) {
    if (weight != nullptr && weight->memory_config().is_sharded()) {
        linear_.emplace(dense::ds::Linear::of(
            env.device,
            dram_sharded_table(weight->dtype()),
            name,
            *weight,
            static_cast<std::uint32_t>(env.R),
            fidelity,
            out,
            in0));
    }
}

std::uint32_t WeightMatmul::width(std::uint32_t n) const { return linear_ ? linear_->plan().chunk_tiles * 32 : n; }

void WeightMatmul::run(const ttnn::Tensor& x, const ttnn::Tensor& w, const ttnn::Tensor& out) const {
    run(x, std::span(&w, 1), std::span(&out, 1));
}

void WeightMatmul::run(
    const ttnn::Tensor& x, std::span<const ttnn::Tensor> ws, std::span<const ttnn::Tensor> outs) const {
    if (linear_) {
        linear_->run(x, ws, outs);
        return;
    }
    if (ws.size() != outs.size()) {
        throw std::invalid_argument("qwen4 WeightMatmul: weights and outputs differ in count");
    }
    for (std::size_t i = 0; i < ws.size(); ++i) {
        ttnn::matmul(
            x,
            ws[i],
            false,
            false,
            std::nullopt,
            out_,
            std::nullopt,
            std::nullopt,
            compute_,
            std::nullopt,
            std::nullopt,
            outs[i]);
    }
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

const ttnn::Tensor* StageEnv::first_loaded(std::string_view name, std::span<const int> layers) const {
    const auto loaded = [&](int L) {
        return !options.layers || std::find(options.layers->begin(), options.layers->end(), L) != options.layers->end();
    };
    if (!layers.empty()) {
        for (const int L : layers) {
            if (loaded(L)) {
                return &weights.at(L, name);
            }
        }
        return nullptr;
    }
    for (int L = 0; L < args.num_hidden_layers; ++L) {
        if (loaded(L)) {
            return &weights.at(L, name);
        }
    }
    return nullptr;
}

std::span<const ttnn::Tensor> StageEnv::top_chunks(std::string_view name) const {
    if (!options.top) {
        throw std::logic_error(
            "qwen4: a stage asked for " + std::string(name) + " of the top, which RecipeOptions left out");
    }
    return weights.top_chunks(name);
}

}  // namespace ttiom::models::qwen4
