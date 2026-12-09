// SPDX-License-Identifier: Apache-2.0

#include "models/qwen4/dense/head.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/reduction/argmax/argmax.hpp>

#include "dense/dram_sharded.hpp"
#include "dense/head_readback.hpp"
#include "dense/tensor_helpers.hpp"
#include "models/qwen4/dense/dram_sharded_table.hpp"
#include "models/qwen4/dense/gr.hpp"
#include "ttiom/ops/row_write.hpp"
#include "ttiom/ops/tile_row_write.hpp"

namespace ttiom::models::qwen4 {

namespace {

constexpr int kHeadRows = dense::HeadReadback::kRows;
constexpr const char* kHeadWeight = "lm_head.weight";

ttnn::Tensor zeros(StageEnv& env, std::uint32_t rows, int width, ttnn::DataType dtype, ttnn::Layout layout) {
    return ttnn::zeros(
        ttnn::Shape({1, 1, rows, static_cast<std::uint32_t>(width)}),
        dtype,
        layout,
        std::ref(env.device),
        tt::tt_metal::MemoryConfig{});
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

dense::ds::Linear head_matmul(StageEnv& env, const ttnn::Tensor& chunk) {
    const auto table = dram_sharded_table(chunk.dtype());
    return dense::ds::Linear::of(env.device, table, kHeadWeight, chunk, kHeadRows, tt::tt_metal::MathFidelity::HiFi4);
}

class Head final : public dense::HeadStage {
public:
    explicit Head(StageEnv& env) :
        env_(env),
        chunked_(env.R != kHeadRows),
        vocab_(static_cast<std::size_t>(env.args.vocab_size)),
        head_x_(
            chunked_ ? zeros(env, kHeadRows, env.args.hidden_size, ttnn::DataType::BFLOAT16, ttnn::Layout::TILE)
                     : ttnn::Tensor()),
        logits_rm_(zeros(env, kHeadRows, env.args.vocab_size, ttnn::DataType::FLOAT32, ttnn::Layout::ROW_MAJOR)),
        head_logits_(zeros(env, 1, env.args.vocab_size, ttnn::DataType::FLOAT32, ttnn::Layout::ROW_MAJOR)),
        argmax_out_(zeros(env, 1, 1, ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR)),
        argmax_rows_(
            chunked_ ? ttnn::Tensor() : zeros(env, kHeadRows, 1, ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR)),
        chunk_row_(chunked_ ? chunk_row_table(env) : ttnn::Tensor()),
        chunks_(env.top_chunks(kHeadWeight)),
        matmul_(head_matmul(env, chunks_.front())),
        readback_(env.shape, vocab_, logits_rm_, argmax_out_, chunked_ ? nullptr : &argmax_rows_) {}

    void run(int layer) override {
        Buffers& b = env_.buffers;
        const ttnn::Tensor& head_row = env_.tables.tensor("head_row");
        if (chunked_) {
            // The chunk's last valid row into row 0; rows 1-31 stay zero from the allocation.
            ops::write_tile_rows(ttnn::untilize(b.attn_x), head_row, head_x_);
        }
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
            matmul_.run(chunked_ ? head_x_ : b.attn_x, chunks_, outs);
            const auto vocab = static_cast<std::uint32_t>(vocab_);
            ttnn::copy(ttnn::untilize(dense::page_view(logits, ttnn::Shape({1, 1, kHeadRows, vocab}))), logits_rm_);
        }
        point("logits", layer, logits_rm_, chunked_ ? 1 : env_.shape.rows);
        ops::write_rows(logits_rm_, chunked_ ? chunk_row_ : head_row, head_logits_, 0);
        ttnn::argmax(head_logits_, -1, true, std::nullopt, std::nullopt, argmax_out_);
        point("argmax", layer, argmax_out_, 1);
    }

    std::span<const float> logits(const dense::Step& step) override { return readback_.logits(step); }
    void sample(std::span<const dense::RowSample> entries, const dense::SampleReads& reads, std::span<std::int32_t> out)
        override {
        readback_.sample(entries, reads, out);
    }
    void warm() override { readback_.warm(); }

private:
    void point(const char* name, int layer, ttnn::Tensor& t, int rows) const {
        if (env_.shape.points != nullptr) {
            env_.shape.points->at_point(name, layer, t, rows, nullptr);
        }
    }

    StageEnv& env_;
    bool chunked_;  // R > 32
    std::size_t vocab_;
    ttnn::Tensor head_x_;                   // [1,1,32,2048] bf16 TILE: a chunk's head row in row 0; empty at R 32
    ttnn::Tensor logits_rm_;                // [1,1,32,vocab] fp32 ROW_MAJOR
    ttnn::Tensor head_logits_;              // [1,1,1,vocab] fp32 ROW_MAJOR: the head row of logits_rm
    ttnn::Tensor argmax_out_;               // [1,1,1,1] u32 ROW_MAJOR: its argmax
    ttnn::Tensor argmax_rows_;              // [1,1,32,1] u32 ROW_MAJOR: HeadReadback's rows argmax; empty at a chunk
    ttnn::Tensor chunk_row_;                // [32] u32: a chunk's head row table (chunk_row_table); empty at R 32
    std::span<const ttnn::Tensor> chunks_;  // lm_head.weight in the Pack's chunks
    dense::ds::Linear matmul_;
    dense::HeadReadback readback_;
};

// A program whose recipe left the top out: no head buffers.
class NoTopHead final : public dense::HeadStage {
public:
    void run(int) override { fail(); }
    std::span<const float> logits(const dense::Step&) override { fail(); }
    void sample(std::span<const dense::RowSample>, const dense::SampleReads&, std::span<std::int32_t>) override {
        fail();
    }
    void warm() override { fail(); }

private:
    [[noreturn]] static void fail() {
        throw std::logic_error(
            std::string("qwen4: the head asked for ") + kHeadWeight + " of the top, which RecipeOptions left out");
    }
};

}  // namespace

std::unique_ptr<Stage> make_final_mix(StageEnv& env, const Stage* share) {
    Buffers& b = env.buffers;
    return make_gr_read(
        env,
        GrReadSpec{
            .points = "final",
            .weights = "hyper_connection_mixer.",
            .top = true,
            .in = b.streams,
            .x = &b.attn_x,
            .x32 = b.attn_x32,
            .post = nullptr,
            .share = share});
}

std::unique_ptr<dense::HeadStage> make_head(StageEnv& env) {
    if (!env.options.top) {
        return std::make_unique<NoTopHead>();
    }
    return std::make_unique<Head>(env);
}

}  // namespace ttiom::models::qwen4
