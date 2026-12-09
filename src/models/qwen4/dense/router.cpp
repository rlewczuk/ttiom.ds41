// SPDX-License-Identifier: Apache-2.0

// Qwen's router (HF's Qwen4MoeTextTopKRouter; docs/architecture.md § 11.1 row 27): logits = ffn_x · mlp.gate.weight,
// an fp32 softmax over the 256 experts, and the staging copy x ‖ probabilities for the host pick. The router reads
// the bf16 ffn_x at both precisions (HF's router sees the bf16 stream); Precision::router changes only the logits'
// dtype and fidelity. Calibrated on DeepSeek's router.cpp, not shared with it (docs/MODELS.md § 6.3 item 9).

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <optional>
#include <span>

#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/experimental/slice_write/slice_write.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/normalization/softmax/softmax.hpp>

#include "dense/compute_config.hpp"
#include "dense/routing.hpp"
#include "dense/tensor_helpers.hpp"
#include "models/qwen4/dense/ffn_stages.hpp"

namespace ttiom::models::qwen4 {

namespace {

class Router final : public dense::RouterStage {
public:
    explicit Router(StageEnv& env) :
        env_(env),
        x_(env.buffers.ffn_x),
        staging_(env.buffers.staging),
        // staging's bytes as bf16 ROW_MAJOR rows twice as wide: x's 2,048 bf16 are its first 1,024 fp32 columns.
        staging_x_(dense::page_view(
            staging_,
            ttnn::Shape({1, 1, static_cast<std::uint32_t>(env.R), static_cast<std::uint32_t>(2 * staging_width())}),
            0,
            ttnn::Layout::ROW_MAJOR,
            ttnn::DataType::BFLOAT16)),
        fp32_logits_(env.precision.router),
        probs_(scratch(env, kExperts, ttnn::DataType::FLOAT32)),
        logits_(fp32_logits_ ? probs_ : scratch(env, kExperts, ttnn::DataType::BFLOAT16)),
        matmul_(
            dense::matmul_config(fp32_logits_ ? tt::tt_metal::MathFidelity::HiFi4 : tt::tt_metal::MathFidelity::HiFi2)),
        softmax_(dense::matmul_config(tt::tt_metal::MathFidelity::HiFi4)),
        experts_(env.args.num_experts),
        k_(env.args.num_experts_per_tok) {}

    void run(int layer) override {
        const auto R = static_cast<std::uint32_t>(env_.R);
        ttnn::matmul(
            x_,
            env_.weight(layer, "mlp.gate.weight"),
            false,
            false,
            std::nullopt,
            fp32_logits_ ? ttnn::DataType::FLOAT32 : ttnn::DataType::BFLOAT16,
            std::nullopt,
            std::nullopt,
            matmul_,
            std::nullopt,
            std::nullopt,
            logits_);
        env_.point("router.logits", layer, logits_);
        if (!fp32_logits_) {
            ttnn::typecast(logits_, ttnn::DataType::FLOAT32, std::nullopt, probs_);  // bf16 widens exactly
        }
        // The maximum subtracted, exp and sum in fp32 (fp32_dest_acc_en).
        ttnn::softmax_in_place(probs_, -1, ttnn::SoftmaxDefaultProgramConfig{}, softmax_, true);
        env_.point("router.probs", layer, probs_);
        const auto half = static_cast<std::uint32_t>(kWidth / 2), width = static_cast<std::uint32_t>(staging_width());
        ttnn::experimental::slice_write(ttnn::untilize(x_), staging_x_, {0, 0, 0, 0}, {1, 1, R, kWidth}, {1, 1, 1, 1});
        ttnn::experimental::slice_write(
            ttnn::untilize(probs_), staging_, {0, 0, 0, half}, {1, 1, R, width}, {1, 1, 1, 1});
    }

    void pick(
        int /*layer*/,
        std::span<const float> staging_rows,
        int rows,
        std::span<std::int32_t> picks,
        std::span<float> weights,
        std::span<std::int32_t> alternates,
        std::span<float> alternate_weights) override {
        pick_rows(experts_, k_, staging_rows, rows, picks, weights, alternates, alternate_weights);
    }

private:
    static int staging_width() { return (kWidth / 2) + kExperts; }

    StageEnv& env_;
    // References to the program's buffers, so bind_chunk redirects ffn_x (staging is not carried).
    ttnn::Tensor& x_;        // [1,1,R,2,048] bf16 TILE
    ttnn::Tensor& staging_;  // [1,1,R,1,280] fp32 ROW_MAJOR
    ttnn::Tensor staging_x_;
    bool fp32_logits_;
    ttnn::Tensor probs_;   // [1,1,R,256] fp32 TILE
    ttnn::Tensor logits_;  // [1,1,R,256]: probs_ itself with fp32 logits, else its own bf16
    ttnn::ComputeKernelConfig matmul_, softmax_;
    int experts_, k_;
};

}  // namespace

std::unique_ptr<dense::RouterStage> make_router(StageEnv& env) { return std::make_unique<Router>(env); }

void pick_rows(
    int experts,
    int k,
    std::span<const float> staging_rows,
    int rows,
    std::span<std::int32_t> picks,
    std::span<float> weights,
    std::span<std::int32_t> alternates,
    std::span<float> alternate_weights) {
    // No bias, route_scale 1: route_rows' weights are then p / (Σ picks' p + 1e-20), HF's renormalization.
    static constexpr std::array<float, kExperts> kZeroBias{};
    if (experts < 0 || experts > kExperts) {
        throw std::invalid_argument("qwen4 pick_rows: " + std::to_string(experts) + " experts, at most 256");
    }
    dense::route_rows(
        staging_rows,
        rows,
        std::span(kZeroBias).first(static_cast<std::size_t>(experts)),
        {.k = k, .route_scale = 1.0f},
        picks,
        weights,
        alternates,
        alternate_weights);
}

}  // namespace ttiom::models::qwen4
