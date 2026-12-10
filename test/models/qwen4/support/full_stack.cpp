// SPDX-License-Identifier: Apache-2.0

#include "full_stack.hpp"

#include <chrono>
#include <format>
#include <fstream>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>

#include "dense/testing.hpp"
#include "device_fixture.hpp"
#include "models/qwen4/model.hpp"
#include "qwen4/golden.hpp"
#include "test_paths.hpp"

namespace ttiom::test::qwen4 {

namespace q = ttiom::models::qwen4;
using ttiom::test::dense::device;

void ZeroMoe::prepare(const ttiom::dense::Context& ctx) {
    for (const int R : {ctx.decode_rows, ctx.chunk_tokens}) {
        zeros_[static_cast<std::uint32_t>(R)] = ttnn::zeros(
            ttnn::Shape({1, 1, static_cast<std::uint32_t>(R), static_cast<std::uint32_t>(kDim)}),
            ttnn::DataType::FLOAT32,
            ttnn::Layout::TILE,
            std::ref(ctx.device),
            tt::tt_metal::MemoryConfig{});
    }
}

void ZeroMoe::combine(const ttiom::dense::MoeDeviceInput&, ttnn::Tensor& out) {
    ttnn::copy(zeros_.at(out.logical_shape()[-2]), out);
}

FullStack::FullStack(const FullStackOptions& o) {
    const auto t0 = std::chrono::steady_clock::now();
    dir_ = std::make_unique<ModelDir>(
        ModelDir::open(ttiom::test::require_path("TTIOM_QWEN4_MODEL_DIR"), q::model().files()));
    policy_ = q::model().engram_policy(*dir_);
    engram_ = std::make_unique<ttiom::engram::EngramStage>(dir_->engram(), *policy_, ttiom::engram::Config{});
    config_ = ttiom::dense::Config{
        .context_length = o.context_length,
        .chunk_tokens = o.chunk_tokens,
        .sessions = o.sessions,
        .sweep_tokens = o.sweep_tokens};
    if (o.fp32) {
        config_.model_keys.emplace("qwen4.fp32", *o.fp32);
    }
    if (o.kv_format) {
        config_.model_keys.emplace("qwen4.kv_format", *o.kv_format);
    }
    ttiom::dense::MoeHook& moe = o.moe ? o.moe(*dir_) : zero_;
    std::unique_ptr<ttiom::dense::LayerRecipe> recipe = q::model().open_recipe(*dir_, config_);
    recipe_ = dynamic_cast<q::Recipe*>(recipe.get());
    if (recipe_ == nullptr) {
        throw std::logic_error("FullStack: Qwen's open_recipe made no models::qwen4::Recipe");
    }
    stack_ = ttiom::dense::LayerStack::open(device(), *dir_, config_, std::move(recipe), moe, engram_.get());
    ttiom::dense::testing::set_replay(*stack_, o.replay);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::ostringstream line;
    line << "qwen4 full stack: sessions " << o.sessions << ", context " << o.context_length << ", chunk "
         << o.chunk_tokens << ", sweep " << o.sweep_tokens << ", open " << s << " s; ";
    traces().print_summary(line);
    std::cout << line.str() << (line.str().ends_with('\n') ? "" : "\n") << std::flush;
}

FullStack::~FullStack() {
    stack_.reset();
    engram_.reset();
}

const ttiom::dense::TraceStats& FullStack::traces() const { return ttiom::dense::testing::trace_stats(*stack_); }

void FullStack::reset(int session) {
    stack_->reset(session);
    engram_->reset(session);
}

std::string machine_state() {
    std::string load, io;
    std::ifstream("/proc/loadavg") >> load;
    std::ifstream pressure("/proc/pressure/io");
    for (std::string line; std::getline(pressure, line);) {
        if (line.starts_with("full")) {
            const auto at = line.find("avg60=");
            io = line.substr(at + 6, line.find(' ', at) - at - 6);
        }
    }
    return std::format("1-min load {}, io full avg60 {}", load, io);
}

}  // namespace ttiom::test::qwen4
