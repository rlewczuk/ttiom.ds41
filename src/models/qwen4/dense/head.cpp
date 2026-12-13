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
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/reduction/argmax/argmax.hpp>

#include "dense/dram_sharded.hpp"
#include "dense/head_readback.hpp"
#include "dense/tensor_helpers.hpp"
#include "models/qwen4/dense/dram_sharded_table.hpp"
#include "models/qwen4/dense/gr.hpp"
#include "ttiom/ops/row_write.hpp"
#include "ttiom/ops/tile_row_read.hpp"
#include "ttiom/ops/tile_row_write.hpp"
#include "ttiom/perf/breakdown.hpp"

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

// Rows [0, n) of the 32-row path to themselves, the others skipped: n = 1 is a chunk's head row table, n = a step's
// valid rows the fill of logits_rm.
ttnn::Tensor row_table(StageEnv& env, int n) {
    std::vector<std::uint32_t> rows(kHeadRows, ops::skip_row);
    for (int r = 0; r < n; ++r) {
        rows[static_cast<std::size_t>(r)] = static_cast<std::uint32_t>(r);
    }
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
        chunks_(env.top_chunks(kHeadWeight)),
        matmul_(head_matmul(env, chunks_.front())),
        logits_(logits_tensor(env, matmul_.plan().chunk_tiles, chunks_.size())),
        vocab_view_(
            dense::page_view(logits_, ttnn::Shape({1, 1, kHeadRows, static_cast<std::uint32_t>(env.args.vocab_size)}))),
        logits_rm_(
            chunked_ ? ttnn::Tensor()
                     : zeros(env, kHeadRows, env.args.vocab_size, ttnn::DataType::FLOAT32, ttnn::Layout::ROW_MAJOR)),
        head_logits_(zeros(env, 1, env.args.vocab_size, ttnn::DataType::FLOAT32, ttnn::Layout::ROW_MAJOR)),
        argmax_out_(zeros(env, 1, 1, ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR)),
        argmax_rows_(
            chunked_ ? ttnn::Tensor() : zeros(env, kHeadRows, 1, ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR)),
        readback_(
            env.shape, vocab_, chunked_ ? head_logits_ : logits_rm_, argmax_out_, chunked_ ? nullptr : &argmax_rows_) {
        // The chunks' outputs are page views of logits_ (chunk c at tile column c · chunk, the padding last), so the
        // vocabulary is its first pages: no slice, no concat.
        const std::uint32_t chunk = matmul_.plan().chunk_tiles * 32;
        outs_.reserve(chunks_.size());
        for (std::size_t c = 0; c < chunks_.size(); ++c) {
            outs_.push_back(
                dense::page_view(logits_, ttnn::Shape({1, 1, kHeadRows, chunk}), c * matmul_.plan().chunk_tiles));
        }
        if (chunked_) {
            rows_.push_back(row_table(env, 1));
        } else {
            for (int n = 1; n <= kHeadRows; ++n) {
                rows_.push_back(row_table(env, n));
            }
        }
    }

    void run(int layer) override {
        Buffers& b = env_.buffers;
        filled_step_.reset();
        const ttnn::Tensor& head_row = env_.tables.tensor("head_row");
        if (chunked_) {
            // The chunk's last valid row into row 0; rows 1-31 stay zero from the allocation.
            ops::write_tile_rows(ttnn::untilize(b.attn_x), head_row, head_x_);
        }
        matmul_.run(chunked_ ? head_x_ : b.attn_x, chunks_, outs_);
        point("logits", layer, vocab_view_, chunked_ ? 1 : env_.shape.rows);
        // Only the head row leaves the TILE logits inside H; logits_rm is filled outside H when a step reads it.
        ops::read_tile_rows(vocab_view_, chunked_ ? rows_.front() : head_row, head_logits_);
        ttnn::argmax(head_logits_, -1, true, std::nullopt, std::nullopt, argmax_out_);
        point("argmax", layer, argmax_out_, 1);
    }

    std::span<const float> logits(const dense::Step& step) override {
        if (step.logits != dense::Logits::None) {
            fill();
        }
        return readback_.logits(step);
    }
    void sample(std::span<const dense::RowSample> entries, const dense::SampleReads& reads, std::span<std::int32_t> out)
        override {
        if (reads.rows_argmax || reads.logit_count > 0) {
            fill();
        }
        readback_.sample(entries, reads, out);
    }
    void warm() override {
        if (!chunked_) {
            ops::read_tile_rows(vocab_view_, rows_.back(), logits_rm_);
        }
        readback_.warm();
    }

private:
    static ttnn::Tensor logits_tensor(StageEnv& env, std::uint32_t chunk_tiles, std::size_t chunks) {
        return ttnn::create_device_tensor(
            tt::tt_metal::TensorSpec(
                ttnn::Shape({1, 1, kHeadRows, chunk_tiles * 32 * static_cast<std::uint32_t>(chunks)}),
                tt::tt_metal::TensorLayout(
                    ttnn::DataType::FLOAT32,
                    tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                    tt::tt_metal::MemoryConfig{})),
            &env.device);
    }

    // R 32: the step's valid rows of the TILE logits into logits_rm, at most once per step (a traced replay skips
    // run() but advances the step). A chunk reads its head row from head_logits_, which H filled.
    void fill() {
        if (chunked_ || filled_step_ == env_.shape.step) {
            return;
        }
        const int rows = env_.shape.rows;
        if (rows < 1 || rows > kHeadRows) {
            throw std::logic_error("qwen4 head: a step of " + std::to_string(rows) + " rows at R 32");
        }
        const perf::Scope dispatch(env_.shape.breakdown, perf::Part::dispatch);
        ops::read_tile_rows(vocab_view_, rows_[static_cast<std::size_t>(rows - 1)], logits_rm_);
        filled_step_ = env_.shape.step;
    }

    void point(const char* name, int layer, ttnn::Tensor& t, int rows) const {
        if (env_.shape.points != nullptr) {
            env_.shape.points->at_point(name, layer, t, rows, nullptr);
        }
    }

    StageEnv& env_;
    bool chunked_;  // R > 32
    std::size_t vocab_;
    ttnn::Tensor head_x_;                   // [1,1,32,2048] bf16 TILE: a chunk's head row in row 0; empty at R 32
    std::span<const ttnn::Tensor> chunks_;  // lm_head.weight in the Pack's chunks
    dense::ds::Linear matmul_;
    ttnn::Tensor logits_;             // [1,1,32,chunk·chunks] fp32 TILE: the matmul's output, padding last
    std::vector<ttnn::Tensor> outs_;  // its chunks' page views
    ttnn::Tensor vocab_view_;         // [1,1,32,vocab]: its first pages
    ttnn::Tensor logits_rm_;          // [1,1,32,vocab] fp32 ROW_MAJOR: fill()'s; empty at a chunk
    ttnn::Tensor head_logits_;        // [1,1,1,vocab] fp32 ROW_MAJOR: the head row
    ttnn::Tensor argmax_out_;         // [1,1,1,1] u32 ROW_MAJOR: its argmax
    ttnn::Tensor argmax_rows_;        // [1,1,32,1] u32 ROW_MAJOR: HeadReadback's rows argmax; empty at a chunk
    std::vector<ttnn::Tensor> rows_;  // [32] u32 row_table(n) for n = 1..32 (R 32), n = 1 (a chunk)
    std::optional<std::uint64_t> filled_step_;  // the step fill() last ran at; reset by run()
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
