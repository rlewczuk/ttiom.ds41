// SPDX-License-Identifier: Apache-2.0

#include "models/qwen4/dense/program.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

#include <tracy/Tracy.hpp>

#include "dense/embedding.hpp"
#include "models/qwen4/dense/engram_add.hpp"
#include "models/qwen4/dense/ffn_stages.hpp"
#include "models/qwen4/dense/gdn.hpp"
#include "models/qwen4/dense/gr.hpp"
#include "models/qwen4/dense/head.hpp"
#include "models/qwen4/dense/qsa.hpp"
#include "models/qwen4/dense/recipe.hpp"
#include "ttiom/ops/row_write.hpp"

namespace ttiom::models::qwen4 {

Program::Program(dense::ShapeEnv& shape, Recipe& recipe) :
    recipe_(recipe),
    last_(recipe.args().num_hidden_layers - 1),
    b_(shape.device, shape.R),
    tables_(shape.device, shape.R),
    env_{
        .device = shape.device,
        .args = recipe.args(),
        .weights = recipe.weights(),
        .options = recipe.options(),
        .buffers = b_,
        .tables = tables_,
        .R = shape.R,
        .precision = recipe.precision(),
        .shape = shape,
        .state = recipe.session_state()},
    head_row_(shape.R) {
    const auto r = static_cast<std::uint32_t>(shape.R);
    tables_.add("positions", {r});
    tables_.add("head_row", {r});
    // The slots, one line each under their owner: a sibling replaces its line with its factory call.
    // 007-QWEN4-35B/QWEN-STACK/GDN
    slots_.gdn = make_gdn(env_);
    // 007-QWEN4-35B/QWEN-STACK/QSA
    slots_.qsa = make_qsa(env_);
    // 007-QWEN4-35B/QWEN-STACK/ENGRAM
    slots_.engram = make_engram_add(env_);
    // 007-QWEN4-35B/QWEN-STACK/MOE: router
    slots_.router = make_router(env_);
    // 007-QWEN4-35B/QWEN-STACK/MOE: ffn_combine
    slots_.ffn_combine = make_ffn_combine(env_);
    // 007-QWEN4-35B/QWEN-STACK/MOE: shared_expert
    slots_.shared_expert = make_shared_expert(env_);
    // 007-QWEN4-35B/QWEN-STACK/GR/STAGES: gr_read_attn
    slots_.gr_read_attn = make_gr_read(env_, Sublayer::attn);
    // 007-QWEN4-35B/QWEN-STACK/GR/STAGES: gr_write_attn
    slots_.gr_write_attn = make_gr_write(env_, Sublayer::attn);
    // 007-QWEN4-35B/QWEN-STACK/GR/STAGES: gr_read_ffn
    slots_.gr_read_ffn = make_gr_read(env_, Sublayer::ffn, slots_.gr_read_attn.get());  // shares its scratch
    // 007-QWEN4-35B/QWEN-STACK/GR/STAGES: gr_write_ffn
    slots_.gr_write_ffn = make_gr_write(env_, Sublayer::ffn);
    // 007-QWEN4-35B/QWEN-STACK/GR/HEAD: final_mix
    slots_.final_mix = make_final_mix(env_, slots_.gr_read_attn.get());  // shares its scratch
    // 007-QWEN4-35B/QWEN-STACK/GR/HEAD: head
    slots_.head = make_head(env_);
}

void Program::tables(std::span<const dense::Step> chunks) {
    const int R = env_.R;
    tables_.chunks(static_cast<int>(chunks.size()));
    for (std::size_t c = 0; c < chunks.size(); ++c) {
        const dense::Step& step = chunks[c];
        const int chunk = static_cast<int>(c);
        const auto rows = static_cast<int>(step.tokens.size());
        if (rows > R || (!step.positions.empty() && step.positions.size() < step.tokens.size())) {
            throw std::invalid_argument(
                "qwen4: a step of " + std::to_string(rows) + " rows (" + std::to_string(step.positions.size()) +
                " positions) at R " + std::to_string(R));
        }
        std::vector<std::uint32_t>& positions = tables_.host("positions", chunk);
        std::vector<std::uint32_t>& head = tables_.host("head_row", chunk);
        std::fill(positions.begin(), positions.end(), 0);
        std::fill(head.begin(), head.end(), ops::skip_row);
        for (int i = 0; i < rows; ++i) {
            const std::int64_t p = step.positions.empty() ? step.start_pos + i : step.positions[i];
            positions[static_cast<std::size_t>(i)] = static_cast<std::uint32_t>(p);
        }
        if (rows > 0) {
            head[static_cast<std::size_t>(rows - 1)] = 0;
        }
        head_row_ = rows > 0 ? rows - 1 : R;
        // The stages' own tables, in segment order.
        for (Stage* s : {slots_.ffn_combine.get(), slots_.gr_write_ffn.get()}) {
            s->tables(step, chunk, tables_);
        }
        slots_.engram->tables(step, chunk, tables_);
        for (Stage* s :
             {slots_.gr_read_attn.get(),
              slots_.gdn.get(),
              slots_.qsa.get(),
              slots_.gr_write_attn.get(),
              slots_.gr_read_ffn.get(),
              slots_.shared_expert.get(),
              slots_.final_mix.get()}) {
            s->tables(step, chunk, tables_);
        }
    }
}

bool Program::engram_layer(int layer) const {
    const std::vector<int>& ids = recipe_.args().engram_layers;
    return std::find(ids.begin(), ids.end(), layer) != ids.end();
}

bool Program::qsa_layer(int layer) const {
    const std::vector<int>& ids = recipe_.args().qsa_layers;
    return std::find(ids.begin(), ids.end(), layer) != ids.end();
}

// The ttiom.stage.<slot> Tracy zones name the ops a stage issues (docs/PERF.md § Segment profiles); the segments run
// only eagerly and at capture, never on a replay.
void Program::ffn_tail(int layer, dense::SegmentHooks& hooks) {
    hooks.moe_combine(layer, b_.routed);
    env_.point("routed.out", layer, b_.routed);
    {
        ZoneScopedN("ttiom.stage.ffn_combine");
        slots_.ffn_combine->run(layer);  // ffn_y = bf16(routed + shared_y)
    }
    env_.point("ffn.y", layer, b_.ffn_y);
    {
        ZoneScopedN("ttiom.stage.gr_write_ffn");
        slots_.gr_write_ffn->run(layer);  // streams = mid + ffn_post · ffn_y
    }
    env_.point("out", layer, b_.streams);
}

void Program::segment_a(int layer, dense::SegmentHooks& hooks) {
    if (layer == 0) {
        ZoneScopedN("ttiom.stage.embed");
        dense::expand_embedding(b_.e0, b_.streams);
    } else {
        ffn_tail(layer - 1, hooks);
    }
    env_.point("in", layer, b_.streams);
    if (engram_layer(layer)) {
        if (const ttnn::Tensor* rows = hooks.engram_rows(layer)) {  // null: a stack without an Engram hook (tests)
            ZoneScopedN("ttiom.stage.engram");
            slots_.engram->run(layer, *rows);
        }
    }
    {
        ZoneScopedN("ttiom.stage.gr_read_attn");
        slots_.gr_read_attn->run(layer);  // streams → attn_x, attn_x32, attn_post
    }
    if (qsa_layer(layer)) {
        ZoneScopedN("ttiom.stage.qsa");
        slots_.qsa->run(layer);  // attn_x → attn_y
    } else {
        ZoneScopedN("ttiom.stage.gdn");
        slots_.gdn->run(layer);  // attn_x → attn_y
    }
    {
        ZoneScopedN("ttiom.stage.gr_write_attn");
        slots_.gr_write_attn->run(layer);  // mid = streams + attn_post · attn_y
    }
    env_.point("mid", layer, b_.mid);
    {
        ZoneScopedN("ttiom.stage.gr_read_ffn");
        slots_.gr_read_ffn->run(layer);  // mid → ffn_x, ffn_x32, ffn_post
    }
    {
        ZoneScopedN("ttiom.stage.router");
        slots_.router->run(layer);  // staging = ffn_x ‖ probabilities
    }
}

void Program::segment_b(int layer, dense::SegmentHooks& hooks) {
    {
        ZoneScopedN("ttiom.stage.shared_expert");
        slots_.shared_expert->run(layer);
    }
    hooks.moe_hot(layer);
}

void Program::segment_h(dense::SegmentHooks& hooks) {
    ffn_tail(last_, hooks);
    {
        ZoneScopedN("ttiom.stage.final_mix");
        slots_.final_mix->run(kTopLayer);  // streams → attn_x32 (final.x), attn_x
    }
    {
        ZoneScopedN("ttiom.stage.head");
        slots_.head->run(kTopLayer);
    }
}

}  // namespace ttiom::models::qwen4
