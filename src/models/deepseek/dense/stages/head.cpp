// SPDX-License-Identifier: Apache-2.0

// The model's head in segment H after ffn_hc_post of layer 39 (HEAD spec § Head; model.py 1272-1273, 999-1019): the
// final hc_pre with block 39's FFN pre-mix, the fp32-statistic norm and fp32 logits at 32 rows, then the greedy
// argmax of the step's last valid row only, which write_rows copies into a one-row buffer by head_row. A prefill chunk
// runs the hc_pre and the norm over its R rows and moves the norm's last valid row into row 0 of that path, the other
// rows zero, so its programs depend on R only; its argmax row is row 0. The host methods (logits, sample, warm) are
// dense::HeadReadback's, shared with every Model's head.

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/pad/pad.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/reduction/argmax/argmax.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/dram_sharded.hpp"
#include "models/deepseek/dense/hc.hpp"
#include "dense/tensor_helpers.hpp"
#include "dense/head_readback.hpp"
#include "models/deepseek/dense/stages/hc_shared.hpp"
#include "models/deepseek/dense/stages/identity.hpp"
#include "models/deepseek/dense/stages/stage.hpp"
#include "ttiom/ops/block_norm.hpp"
#include "ttiom/ops/row_write.hpp"
#include "ttiom/ops/tile_row_write.hpp"
#include "models/deepseek/dense/dram_sharded_table.hpp"

namespace ttiom::models::deepseek {

namespace {

constexpr int kHeadRows = 32;  // the head path's rows in both shapes
constexpr int kTopLayer = -1;  // the eager points' layer of top.safetensors

ttnn::Tensor zeros(
    StageEnv& env, int width, ttnn::DataType dtype, ttnn::Layout layout, std::uint32_t rows = kHeadRows) {
    return ttnn::zeros(
        ttnn::Shape({1, 1, rows, static_cast<std::uint32_t>(width)}),
        dtype,
        layout,
        std::ref(env.device),
        tt::tt_metal::MemoryConfig{});
}

ttnn::Tensor& added(dense::Buffers& b, const char* name, ttnn::Tensor t) {
    b.add(name, std::move(t));
    return b.get(name);
}

// A chunk's head row table: row 0 of the 32-row path to row 0, the others skipped.
ttnn::Tensor chunk_row_table(StageEnv& env) {
    std::vector<std::uint32_t> rows(kHeadRows, ops::skip_row);
    rows[0] = 0;
    const tt::tt_metal::TensorSpec spec(
        ttnn::Shape({kHeadRows}),
        tt::tt_metal::TensorLayout(
            ttnn::DataType::UINT32, tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR), tt::tt_metal::MemoryConfig{}));
    return ttnn::Tensor::from_vector(std::move(rows), spec, &env.device);
}

class Head : public dense::HeadStage {
public:
    explicit Head(StageEnv& env) :
        env_(env),
        hc_(hc_buffers(env)),
        vocab_(static_cast<std::size_t>(env.args.vocab_size)),
        norm_eps_(static_cast<float>(env.args.norm_eps)),
        head_in_(added(env.buffers, "head_in", zeros(env, env.args.dim, ttnn::DataType::FLOAT32, ttnn::Layout::TILE))),
        head_x_(added(env.buffers, "head_x", zeros(env, env.args.dim, ttnn::DataType::BFLOAT16, ttnn::Layout::TILE))),
        logits_rm_(added(
            env.buffers,
            "logits_rm",
            zeros(env, env.args.vocab_size, ttnn::DataType::FLOAT32, ttnn::Layout::ROW_MAJOR))),
        head_logits_(added(
            env.buffers,
            "head_logits",
            zeros(env, env.args.vocab_size, ttnn::DataType::FLOAT32, ttnn::Layout::ROW_MAJOR, 1))),
        argmax_out_(
            added(env.buffers, "argmax_out", zeros(env, 1, ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR, 1))),
        argmax_rows_(
            env.R == kHeadRows
                ? added(env.buffers, "argmax_rows", zeros(env, 1, ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR))
                : ttnn::Tensor()),
        chunk_row_(env.R == kHeadRows ? ttnn::Tensor() : chunk_row_table(env)),
        chunks_(env.weights.top_chunks("head.weight")),
        matmul_(dense::ds::Linear::of(
            env.device,
            kDramShardedTable,
            "head.weight",
            chunks_.front(),
            kHeadRows,
            tt::tt_metal::MathFidelity::HiFi4)),
        readback_(env.shape, vocab_, logits_rm_, argmax_out_, env.R == kHeadRows ? &argmax_rows_ : nullptr) {}

    void run(int layer) override {
        dense::Buffers& b = env_.buffers;
        // As HC's consumers publish their inputs.
        env_.point("ffn.mix.pre", layer, hc_.pre_mix, mix_point_map(dense::kStreams));
        if (env_.R == kHeadRows) {
            hc::pre(b.streams, hc_.pre_mix, head_in_);
            top_point("final.x", head_in_);
            ops::block_norm(head_in_, env_.weights.top("norm.weight"), norm_eps_, head_x_);
        } else {
            // Over all R rows, on HC's scratch and attn_in (idle in segment H), then the norm of the last valid row
            // into row 0 by head_row; rows 1-31 stay zero from the allocation. No program sees the valid rows.
            hc::pre(b.streams, hc_.pre_mix, hc_.hc_pre_out);
            if (env_.shape.points != nullptr) {
                // Eager probes only, so the slice may compile per count; an override of final.x misses the head.
                ttnn::copy(last_row_padded(hc_.hc_pre_out), head_in_);
                top_point("final.x", head_in_);
            }
            ops::block_norm(hc_.hc_pre_out, env_.weights.top("norm.weight"), norm_eps_, b.attn_in);
            ops::write_tile_rows(ttnn::untilize(b.attn_in), env_.tables.head_row(), head_x_);
        }
        top_point("final.norm", head_x_);
        {
            // The chunks' outputs go into page views of one padded logits tensor (chunk c at tile column c · chunk,
            // the padding last), so the vocabulary is its first pages: no slice, no concat.
            const std::uint32_t chunk = matmul_.plan().chunk_tiles * 32;
            const ttnn::Tensor logits = ttnn::create_device_tensor(
                tt::tt_metal::TensorSpec(
                    ttnn::Shape({1, 1, kHeadRows, chunk * static_cast<std::uint32_t>(chunks_.size())}),
                    tt::tt_metal::TensorLayout(
                        ttnn::DataType::FLOAT32,
                        tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                        tt::tt_metal::MemoryConfig{})),
                &env_.device);
            std::vector<ttnn::Tensor> outs;
            outs.reserve(chunks_.size());
            for (std::size_t c = 0; c < chunks_.size(); ++c) {
                outs.push_back(
                    dense::page_view(logits, ttnn::Shape({1, 1, kHeadRows, chunk}), c * matmul_.plan().chunk_tiles));
            }
            matmul_.run(head_x_, chunks_, outs);
            const auto vocab = static_cast<std::uint32_t>(vocab_);
            ttnn::copy(ttnn::untilize(dense::page_view(logits, ttnn::Shape({1, 1, kHeadRows, vocab}))), logits_rm_);
        }
        top_point("logits", logits_rm_);
        ops::write_rows(logits_rm_, env_.R == kHeadRows ? env_.tables.head_row() : chunk_row_, head_logits_, 0);
        ttnn::argmax(head_logits_, -1, true, std::nullopt, std::nullopt, argmax_out_);
        top_point("argmax", argmax_out_, 1);
    }

    std::span<const float> logits(const dense::Step& step) override { return readback_.logits(step); }
    void sample(std::span<const dense::RowSample> entries, const dense::SampleReads& reads, std::span<std::int32_t> out)
        override {
        readback_.sample(entries, reads, out);
    }
    void warm() override { readback_.warm(); }

private:
    // Row env_.shape.rows - 1 of t into row 0 of 32, the other rows zero.
    ttnn::Tensor last_row_padded(const ttnn::Tensor& t) const {
        const auto last = static_cast<std::uint32_t>(env_.shape.rows - 1);
        const std::uint32_t w = t.logical_shape()[-1];
        const ttsl::SmallVector<std::uint32_t> begins{0, 0, last, 0}, ends{1, 1, last + 1, w}, step{1, 1, 1, 1};
        const ttsl::SmallVector<std::array<std::uint32_t, 2>> pad{{0, 0}, {0, 0}, {0, kHeadRows - 1}, {0, 0}};
        return ttnn::pad(ttnn::slice(t, begins, ends, step), pad, 0.0f);
    }

    // The top points carry the step's rows at R = 32, one row in a chunk, or `rows`.
    void top_point(const char* name, ttnn::Tensor& t, std::optional<int> rows = std::nullopt) const {
        if (env_.shape.points != nullptr) {
            env_.shape.points->at_point(
                name, kTopLayer, t, rows.value_or(env_.R == kHeadRows ? env_.shape.rows : 1), nullptr);
        }
    }

    StageEnv& env_;
    HcBuffers hc_;
    std::size_t vocab_;
    float norm_eps_;
    ttnn::Tensor& head_in_;                 // [1,1,32,5120] fp32 TILE: the final hc_pre (a chunk's: eager probes only)
    ttnn::Tensor& head_x_;                  // [1,1,32,5120] bf16 TILE: the norm
    ttnn::Tensor& logits_rm_;               // [1,1,32,129280] fp32 ROW_MAJOR
    ttnn::Tensor& head_logits_;             // [1,1,1,129280] fp32 ROW_MAJOR: the step's last valid row of logits_rm
    ttnn::Tensor& argmax_out_;              // [1,1,1,1] u32 ROW_MAJOR: its argmax
    ttnn::Tensor argmax_rows_;              // [1,1,32,1] u32 ROW_MAJOR: rows_argmax's; R = 32 only (in env.buffers)
    ttnn::Tensor chunk_row_;                // [32] u32: a chunk's head row table (chunk_row_table); empty at R = 32
    std::span<const ttnn::Tensor> chunks_;  // head.weight in ds's chunks
    dense::ds::Linear matmul_;
    dense::HeadReadback readback_;
};

}  // namespace

// The real head only where head.weight and norm.weight were uploaded: its buffers (≈ 17 MB a shape) exist only then.
std::unique_ptr<dense::HeadStage> make_head(StageEnv& env) {
    if (!env.real.head) {
        return make_identity_head(env);
    }
    return std::make_unique<Head>(env);
}

}  // namespace ttiom::models::deepseek
