// SPDX-License-Identifier: Apache-2.0

// Qwen's layer program (docs/MODELS.md § 6.3): one shape's buffers, step tables and stage slots, and its segments
// (GR's spec § Recipe and program).

#pragma once

#include <cstddef>
#include <memory>
#include <span>

#include <ttnn/tensor/tensor.hpp>

#include "models/qwen4/dense/buffers.hpp"
#include "models/qwen4/dense/stage.hpp"
#include "models/qwen4/dense/step_tables.hpp"
#include "ttiom/dense/layer_recipe.hpp"

namespace ttiom::models::qwen4 {

class Recipe;

// The program's stage slots, each filled in one line of Program's constructor.
struct Slots {
    std::unique_ptr<Stage> gdn, qsa;  // the attention of a linear_attention, a full_attention layer
    std::unique_ptr<EngramStage> engram;
    std::unique_ptr<dense::RouterStage> router;
    std::unique_ptr<Stage> ffn_combine, shared_expert;
    std::unique_ptr<Stage> gr_read_attn, gr_write_attn, gr_read_ffn, gr_write_ffn;
    std::unique_ptr<Stage> final_mix;
    std::unique_ptr<dense::HeadStage> head;
};

class Program final : public dense::LayerProgram {
public:
    // After recipe.load; shape and recipe outlive the program.
    Program(dense::ShapeEnv& shape, Recipe& recipe);
    Program(const Program&) = delete;
    Program& operator=(const Program&) = delete;

    // GR's positions [R] (each row's absolute position, padded rows 0) and head_row [R] (0 at the chunk's last valid
    // row, ops::skip_row elsewhere), then each Stage and EngramStage slot's tables, in segment order.
    void tables(std::span<const dense::Step> chunks) override;
    std::size_t write_tables(int chunk) override { return tables_.write(chunk); }
    int head_row() const override { return head_row_; }
    void segment_a(int layer, dense::SegmentHooks&) override;
    void segment_b(int layer, dense::SegmentHooks&) override;
    void segment_h(dense::SegmentHooks&) override;
    dense::RouterStage& router(int /*layer*/) override { return *slots_.router; }
    dense::HeadStage& head() override { return *slots_.head; }
    const ttnn::Tensor& moe_x() const override { return b_.ffn_x; }
    ttnn::Tensor& e0() override { return b_.e0; }
    ttnn::Tensor& staging() override { return b_.staging; }
    void add_chunk_sets(int extra) override { b_.add_chunk_sets(extra); }
    int chunk_sets() const override { return b_.chunk_sets(); }
    void bind_chunk(int c) override { b_.bind_chunk(c); }

    // Tests and the stage-test driver (testing.hpp puts a stage into a slot by name).
    Slots& slots() { return slots_; }
    StageEnv& env() { return env_; }
    Buffers& buffers() { return b_; }

private:
    bool engram_layer(int layer) const;
    bool qsa_layer(int layer) const;
    void ffn_tail(int layer, dense::SegmentHooks&);  // layer's, in segment A of the next layer or H

    Recipe& recipe_;
    int last_;  // the last layer
    Buffers b_;
    StepTables tables_;
    StageEnv env_;
    Slots slots_;
    int head_row_;  // the last tables() call's last chunk's
};

}  // namespace ttiom::models::qwen4
