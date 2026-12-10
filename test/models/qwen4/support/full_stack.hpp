// SPDX-License-Identifier: Apache-2.0

// Qwen's 40-layer LayerStack on the device fixture: $TTIOM_QWEN4_MODEL_DIR, the production EngramStage over its Engram
// File, the recipe from models::qwen4::model().open_recipe, so qwen4.fp32 and qwen4.kv_format reach the stages through
// Config::model_keys. Routed Experts zeroed (ZeroMoe) unless the caller gives its own hook. The one 40-layer open of
// the support library.

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>

#include <ttnn/tensor/tensor.hpp>

#include "dense/trace.hpp"
#include "models/qwen4/dense/recipe.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/engram/engram.hpp"
#include "ttiom/loader/model_dir.hpp"

namespace ttiom::test::qwen4 {

// Routed Experts zeroed: combine writes [1, 1, R, 2048] fp32 TILE zeros (Qwen's width; DeepSeek's ZeroMoeHook is
// 5,120 wide); cold_sum does nothing, so a Prefill Sweep runs.
class ZeroMoe final : public ttiom::dense::MoeHook {
public:
    void prepare(const ttiom::dense::Context&) override;
    void route(const ttiom::dense::MoeInput&) override {}
    void hot(const ttiom::dense::MoeDeviceInput&) override {}
    void cold(const ttiom::dense::MoeInput&) override {}
    void cold_sum(const ttiom::dense::MoeInput&) override {}
    void combine(const ttiom::dense::MoeDeviceInput&, ttnn::Tensor& out) override;

private:
    std::map<std::uint32_t, ttnn::Tensor> zeros_;
};

struct FullStackOptions {
    int sessions = 1;
    std::int64_t context_length = 8'192;
    int chunk_tokens = 2'048;
    int sweep_tokens = 0;                  // dense::Config::sweep_tokens; 0: the chunk (no sweep)
    std::optional<std::string> fp32;       // qwen4.fp32 in Config::model_keys; nullopt: the registry default
    std::optional<std::string> kv_format;  // qwen4.kv_format likewise
    bool replay = true;                    // dense::testing::set_replay after open
    // The stack's MoE hook, made after the directory opens and before LayerStack::open (it outlives the stack); empty:
    // the stack's own ZeroMoe.
    std::function<ttiom::dense::MoeHook&(const ModelDir&)> moe;
};

class FullStack {
public:
    explicit FullStack(const FullStackOptions& = {});  // opens on device(); prints the open line
    ~FullStack();                                      // the stack before its hooks
    FullStack(const FullStack&) = delete;
    FullStack& operator=(const FullStack&) = delete;

    ttiom::dense::LayerStack& stack() { return *stack_; }
    ttiom::engram::EngramStage& engram() { return *engram_; }
    const ttiom::dense::TraceStats& traces() const;
    const ModelDir& dir() const { return *dir_; }
    models::qwen4::Recipe& recipe() { return *recipe_; }  // owned by the stack
    const ttiom::dense::Config& config() const { return config_; }
    void reset(int session);  // stack().reset(s) and the Engram's per-Session reset

private:
    std::unique_ptr<ModelDir> dir_;
    std::unique_ptr<ttiom::engram::HashPolicy> policy_;
    std::unique_ptr<ttiom::engram::EngramStage> engram_;
    ZeroMoe zero_;
    ttiom::dense::Config config_;
    models::qwen4::Recipe* recipe_ = nullptr;
    std::unique_ptr<ttiom::dense::LayerStack> stack_;
};

// "1-min load L, io full avg60 P" from /proc (test/models/deepseek/support/model_stack.cpp's helper, a copy).
std::string machine_state();

}  // namespace ttiom::test::qwen4
