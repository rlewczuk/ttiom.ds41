// SPDX-License-Identifier: Apache-2.0

// Qwen's combine (HF's Qwen4MoeTextSparseMoeBlock: experts + shared, in bf16; docs/architecture.md § 11.1 row 32), the
// FFN tail of layer L after hooks.moe_combine(L, routed). Calibrated on DeepSeek's ffn_add.cpp, not shared with it.

#include <cstdint>
#include <optional>

#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>

#include "models/qwen4/dense/ffn_stages.hpp"

namespace ttiom::models::qwen4 {

namespace {

// ffn_y = bf16(routed + shared_y): one program; fast_and_approximate_mode = false takes binary_ng's SFPU add, every
// operand unpacked to fp32 DST, the packer rounding to bf16 RNE (DeepSeek's ffn_add.cpp, FFN-ADD-TF32); then widened
// exactly into GR's fp32 ffn_y.
class FfnCombine final : public Stage {
public:
    explicit FfnCombine(StageEnv& env) :
        routed_(env.buffers.routed),
        shared_y_(env.buffers.shared_y),
        ffn_y_(env.buffers.ffn_y),
        sum_(scratch(env, kWidth, ttnn::DataType::BFLOAT16)) {}

    void run(int /*layer*/) override {
        ttnn::add(
            routed_,
            shared_y_,
            ttnn::DataType::BFLOAT16,
            std::nullopt,
            sum_,
            {},
            {},
            {},
            /*fast_and_approximate_mode=*/false);
        ttnn::typecast(sum_, ttnn::DataType::FLOAT32, std::nullopt, ffn_y_);
    }

private:
    ttnn::Tensor &routed_, &shared_y_, &ffn_y_;  // [1,1,R,2,048] fp32 TILE, the program's
    ttnn::Tensor sum_;                           // [1,1,R,2,048] bf16 TILE
};

}  // namespace

std::unique_ptr<Stage> make_ffn_combine(StageEnv& env) { return std::make_unique<FfnCombine>(env); }

}  // namespace ttiom::models::qwen4
