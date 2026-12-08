// SPDX-License-Identifier: Apache-2.0

#include "models/deepseek/dense/program.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

#include <tracy/Tracy.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>

#include "dense/embedding.hpp"
#include "models/deepseek/dense/kv_write.hpp"
#include "dense/points.hpp"
#include "models/deepseek/dense/stages/identity.hpp"
#include "models/deepseek/dense/recipe.hpp"

namespace ttiom::models::deepseek {

namespace {

dense::StageSet real_stages(dense::StageEnv& env) {
    return {
        .ffn_add = dense::make_ffn_add(env),
        .ffn_hc_post = dense::make_ffn_hc_post(env),
        .hc_attn = dense::make_hc_attn(env),
        .attention = dense::make_attention(env),
        .hc_ffn = dense::make_hc_ffn(env),
        .router = dense::make_router(env),
        .shared_expert = dense::make_shared_expert(env),
        .head = dense::make_head(env)};
}

dense::StageSet identity_stages(dense::StageEnv& env) {
    return {
        .ffn_add = dense::make_identity_ffn_add(env),
        .ffn_hc_post = dense::make_identity_ffn_hc_post(env),
        .hc_attn = dense::make_identity_hc_attn(env),
        .attention = dense::make_identity_attention(env),
        .hc_ffn = dense::make_identity_hc_ffn(env),
        .router = dense::make_identity_router(env),
        .shared_expert = dense::make_identity_shared_expert(env),
        .head = dense::make_identity_head(env)};
}

}  // namespace

Program::Program(dense::ShapeEnv& shape, Recipe& recipe) :
    shape_(shape),
    recipe_(recipe),
    last_(recipe.args().n_layers - 1),
    b_(shape.device, shape.R, recipe.args().dim, recipe.args().n_routed_experts),
    tables_(shape.device, shape.R, recipe.layers().sessions()),
    env_{
        .device = shape.device,
        .args = recipe.args(),
        .weights = recipe.weights(),
        .layers = recipe.layers(),
        .buffers = b_,
        .tables = tables_,
        .kv = dense::KvWrite{.layers = recipe.layers(), .state = recipe.kv(), .tables = tables_},
        .R = shape.R,
        .real = recipe.choice(),
        .shared = recipe.shared(),
        .shape = shape},
    stages_(real_stages(env_), identity_stages(env_), recipe.choice()) {
    if (EngramAdd* engram = recipe.engram()) {
        engram->allocate(shape.R);
    }
}

// A chunk at several Sessions (one Session, check_step) runs relative to its Session (docs/architecture.md
// § 8.2.3); every other step's writes are v1's or carry absolute targets.
void Program::tables(std::span<const dense::Step> chunks) {
    const dense::LayerTable& layers = recipe_.layers();
    const int R = shape_.R;
    sweep_ = chunks.size() > 1;
    if (sweep_) {
        sweep_tables_.resize(chunks.size());
        for (std::size_t c = 0; c < chunks.size(); ++c) {
            sweep_tables_[c] = dense::compute_step_tables(layers, chunks[c], R);
        }
    } else {
        host_tables_ = dense::compute_step_tables(layers, chunks.front(), R);
    }
    const dense::Step& first = chunks.front();
    env_.kv.chunk_session = R == dense::kDecodeRows || layers.sessions() == 1 ? -1
                            : first.sessions.empty()                          ? 0
                                                                              : first.sessions[0];
}

std::size_t Program::write_tables(int chunk) {
    return tables_.write(sweep_ ? sweep_tables_.at(static_cast<std::size_t>(chunk)) : host_tables_);
}

int Program::head_row() const {
    const std::vector<std::uint32_t>& row = (sweep_ ? sweep_tables_.back() : host_tables_).head_row;
    return static_cast<int>(std::find(row.begin(), row.end(), 0u) - row.begin());
}

bool Program::runs(int layer) const { return shape_.points == nullptr || shape_.points->runs_layer(layer); }

bool Program::carry(int layer) const { return !runs(layer) || !recipe_.choice().layer(layer); }

bool Program::engram_layer(int layer) const {
    const std::vector<int>& ids = recipe_.args().engram_layer_ids;
    return std::find(ids.begin(), ids.end(), layer) != ids.end();
}

// The ttiom.stage.<name> Tracy zones name the ops a stage issues (docs/PERF.md § Decode segments). The segments run
// these calls only eagerly and at capture, never on a replay, so no replay and no traced op sequence changes.
void Program::ffn_post(int layer, dense::SegmentHooks& hooks) {
    hooks.moe_combine(layer, b_.moe_out);
    env_.point("routed.out", layer, b_.moe_out);
    if (runs(layer)) {
        {
            ZoneScopedN("ttiom.stage.ffn_add");
            stages_.ffn_add(layer).run(layer);
        }
        {
            ZoneScopedN("ttiom.stage.ffn_hc_post");
            stages_.ffn_hc_post(layer).run(layer);
        }
    }
    if (shape_.chunks > 1 && carry(layer)) {
        ttnn::copy(b_.streams_mid, b_.streams);  // the chunk's rows, parked at the end of its segment A
    }
    env_.point("out", layer, b_.streams);
}

void Program::engram(int layer, dense::SegmentHooks& hooks) {
    const ttnn::Tensor* rows = hooks.engram_rows(layer);
    if (rows == nullptr) {
        return;
    }
    env_.point("engram.in", layer, b_.streams);
    ZoneScopedN("ttiom.stage.engram");
    switch (recipe_.engram_choice()) {
        case dense::testing::EngramChoice::wkv: {
            EngramAdd* add = recipe_.engram();
            if (add == nullptr) {  // Recipe::load saw no Context::engram_layers, yet the hooks gave rows
                throw std::logic_error(
                    "Program::engram: rows for layer " + std::to_string(layer) +
                    " but the recipe has no Engram add (Context::engram_layers empty)");
            }
            add->add(layer, *rows, b_.streams);
            break;
        }
        case dense::testing::EngramChoice::delta:
            ttnn::add(b_.streams, *rows, std::nullopt, std::nullopt, b_.streams);
            break;
        case dense::testing::EngramChoice::none: break;
    }
}

void Program::segment_a(int layer, dense::SegmentHooks& hooks) {
    if (layer == 0) {
        {
            ZoneScopedN("ttiom.stage.embed");
            dense::expand_embedding(b_.embed_rows, b_.streams);
        }
    } else {
        ffn_post(layer - 1, hooks);
    }
    if (engram_layer(layer)) {
        engram(layer, hooks);
    }
    env_.point("in", layer, b_.streams);
    if (runs(layer)) {
        {
            ZoneScopedN("ttiom.stage.hc_attn");
            stages_.hc_attn(layer).run(layer);
        }
        {
            ZoneScopedN("ttiom.stage.attention");
            stages_.attention(layer).run(layer);
        }
        {
            ZoneScopedN("ttiom.stage.hc_ffn");
            stages_.hc_ffn(layer).run(layer);
        }
        {
            ZoneScopedN("ttiom.stage.router");
            stages_.router(layer).run(layer);
        }
    }
    if (shape_.chunks > 1 && carry(layer)) {
        // The next chunk's segment A rewrites `streams`; no stage of a carry layer writes streams_mid (§ 4.4).
        ttnn::copy(b_.streams, b_.streams_mid);
    }
}

void Program::segment_b(int layer, dense::SegmentHooks& hooks) {
    if (runs(layer)) {
        {
            ZoneScopedN("ttiom.stage.shared_expert");
            stages_.shared_expert(layer).run(layer);
        }
    }
    hooks.moe_hot(layer);
}

void Program::segment_h(dense::SegmentHooks& hooks) {
    ffn_post(last_, hooks);
    if (runs(last_)) {
        {
            ZoneScopedN("ttiom.stage.head");
            stages_.head().run(last_);
        }
    }
}

}  // namespace ttiom::models::deepseek
