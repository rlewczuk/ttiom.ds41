// SPDX-License-Identifier: Apache-2.0

// DeepSeek's layer program (docs/MODELS.md § 6.3): one shape's buffers, step tables and stages, and its segments.

#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include <ttnn/tensor/tensor.hpp>

#include "dense/buffers.hpp"
#include "models/deepseek/dense/stages/layer_stages.hpp"
#include "models/deepseek/dense/stages/stage.hpp"
#include "models/deepseek/dense/step_tables.hpp"
#include "ttiom/dense/stage.hpp"

namespace ttiom::models::deepseek {

class Recipe;

class Program {
public:
    // After recipe.load; shape and recipe outlive the program.
    Program(dense::ShapeEnv& shape, Recipe& recipe);
    Program(const Program&) = delete;
    Program& operator=(const Program&) = delete;

    void tables(std::span<const dense::Step> chunks);
    std::size_t write_tables(int chunk);
    int head_row() const;
    void segment_a(int layer, dense::SegmentHooks&);
    void segment_b(int layer, dense::SegmentHooks&);
    void segment_h(dense::SegmentHooks&);
    dense::RouterStage& router(int layer) { return stages_.router(layer); }
    dense::HeadStage& head() { return stages_.head(); }
    const ttnn::Tensor& moe_x() const { return b_.x_fp8; }
    ttnn::Tensor& e0() { return b_.embed_rows; }
    ttnn::Tensor& staging() { return b_.staging; }
    void add_chunk_sets(int extra) { b_.add_chunk_sets(extra); }
    int chunk_sets() const { return b_.chunk_sets(); }
    void bind_chunk(int c) { b_.bind_chunk(c); }

    dense::Buffers& buffers() { return b_; }

private:
    bool runs(int layer) const;
    // A layer whose stages leave `streams` as it is, so `streams` carries a chunk's rows to the next layer
    // (docs/architecture.md § 4.4 Carry layers): an identity layer or one the point sink skips.
    bool carry(int layer) const;
    bool engram_layer(int layer) const;
    // The Engram term on hooks.engram_rows(layer) by the recipe's EngramChoice; nothing without an Engram hook.
    void engram(int layer, dense::SegmentHooks&);
    void ffn_post(int layer, dense::SegmentHooks&);  // layer's FFN tail, in segment A of the next layer or H

    const dense::ShapeEnv& shape_;
    Recipe& recipe_;
    int last_;  // the last layer
    dense::Buffers b_;
    StepTables tables_;
    StageEnv env_;
    LayerStages stages_;
    // Host tables that non-blocking writes read: rewritten only after the next step's blocking readbacks. A chunk
    // step's (and capture's), and a Prefill Sweep's per chunk (docs/architecture.md § 3.2).
    HostStepTables host_tables_;
    std::vector<HostStepTables> sweep_tables_;
    bool sweep_ = false;  // the last tables() call was a sweep's
};

}  // namespace ttiom::models::deepseek
