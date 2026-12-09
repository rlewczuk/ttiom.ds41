// SPDX-License-Identifier: Apache-2.0

#include "models/qwen4/dense/stage.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>

#include <ttnn/operations/creation/creation.hpp>

#include "dense/sampling.hpp"

namespace ttiom::models::qwen4 {

ttnn::Tensor scratch(StageEnv& env, int width, ttnn::DataType dtype) {
    return ttnn::zeros(
        ttnn::Shape({1, 1, static_cast<std::uint32_t>(env.R), static_cast<std::uint32_t>(width)}),
        dtype,
        ttnn::Layout::TILE,
        std::ref(env.device),
        tt::tt_metal::MemoryConfig{});
}

namespace {

[[noreturn]] void missing(const MissingStage& m) {
    throw std::logic_error("qwen4: " + m.name + " is not built yet (007-QWEN4-35B/QWEN-STACK/" + m.id + ")");
}

class Missing final : public Stage {
public:
    explicit Missing(MissingStage m) : m_(std::move(m)) {}
    void run(int) override { missing(m_); }

private:
    MissingStage m_;
};

class MissingEngram final : public EngramStage {
public:
    explicit MissingEngram(MissingStage m) : m_(std::move(m)) {}
    void run(int, const ttnn::Tensor&) override { missing(m_); }

private:
    MissingStage m_;
};

class MissingRouter final : public dense::RouterStage {
public:
    explicit MissingRouter(MissingStage m) : m_(std::move(m)) {}
    void run(int) override { missing(m_); }
    void pick(
        int,
        std::span<const float>,
        int,
        std::span<std::int32_t>,
        std::span<float>,
        std::span<std::int32_t>,
        std::span<float>) override {
        missing(m_);
    }

private:
    MissingStage m_;
};

class MissingHead final : public dense::HeadStage {
public:
    explicit MissingHead(MissingStage m) : m_(std::move(m)) {}
    void run(int) override { missing(m_); }
    std::span<const float> logits(const dense::Step&) override { missing(m_); }
    void sample(std::span<const dense::RowSample>, const dense::SampleReads&, std::span<std::int32_t>) override {
        missing(m_);
    }
    void warm() override { missing(m_); }

private:
    MissingStage m_;
};

}  // namespace

MissingStage::operator std::unique_ptr<Stage>() const { return std::make_unique<Missing>(*this); }
MissingStage::operator std::unique_ptr<EngramStage>() const { return std::make_unique<MissingEngram>(*this); }
MissingStage::operator std::unique_ptr<dense::RouterStage>() const { return std::make_unique<MissingRouter>(*this); }
MissingStage::operator std::unique_ptr<dense::HeadStage>() const { return std::make_unique<MissingHead>(*this); }

MissingStage missing_stage(std::string_view name, std::string_view id) {
    return {.name = std::string(name), .id = std::string(id)};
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
