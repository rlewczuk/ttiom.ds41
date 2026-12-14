// SPDX-License-Identifier: Apache-2.0

#include "ttiom/dense/layer_stack.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tracy/Tracy.hpp>
#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/embedding.hpp"
#include "dense/memory_report.hpp"
#include "dense/points.hpp"
#include "dense/runtime.hpp"
#include "dense/sampling.hpp"
#include "dense/step_checks.hpp"
#include "dense/testing.hpp"
#include "dense/trace.hpp"
#include "dense/weights.hpp"
#include "models/deepseek/dense/program.hpp"
#include "models/deepseek/dense/recipe.hpp"
#include "models/deepseek/dense/session_state.hpp"
#include "models/deepseek/dense/upload_rule.hpp"
#include "models/deepseek/model.hpp"
#include "ttiom/dense/stage.hpp"

namespace ttiom::dense {

void MoeHook::cold_sum(const MoeInput& in) {
    throw std::logic_error(
        "MoeHook::cold_sum: this hook runs no Prefill Sweep (layer " + std::to_string(in.layer) + ", chunk " +
        std::to_string(in.chunk) + " of " + std::to_string(in.chunks) + ")");
}

void EngramHook::upload_rows(const Step& step, int layer, int first_row, int rows) {
    if (first_row != 0 || static_cast<std::size_t>(rows) != step.tokens.size()) {
        throw std::logic_error(
            "EngramHook::upload: this hook uploads whole Steps only, not rows " + std::to_string(first_row) + " .. " +
            std::to_string(first_row + rows - 1) + " of " + std::to_string(step.tokens.size()));
    }
    upload(step, layer);
}

namespace detail {

// The fewest staged rows read back as scores only (Shape::scores). Measured in 007-QWEN4-35B/QWEN-PERF/FIXES/
// ROUTE-OVERLAP runs-log.md): the whole staging read takes ≈ 0.74 µs a row (1.51 ms for 2,048 rows of 5,120 B), the
// scores alone ≈ 0.15 µs; the device copy ≈ 22 µs plus its dispatch, what ≈ 40-100 rows of the difference save.
constexpr int kScoresReadRows = 128;

// One shape: its env, the recipe's program over it, the segment hooks and the host staging; the program and hooks
// refer into it, so it never moves.
struct Shape {
    Shape(
        ttnn::MeshDevice& device,
        const Config& config,
        models::deepseek::Recipe& recipe,
        MoeHook& moe,
        EngramHook* engram,
        const std::vector<int>& engram_layers,
        int R,
        int alternates_per_row) :
        R(R),
        env{.device = device, .R = R, .config = config},
        program(recipe.program(env)),
        hooks(moe, engram, env, *program, engram_layers),
        row_bytes(static_cast<std::size_t>(recipe.moe_shape().dim) * 2),
        staging_width(static_cast<std::size_t>((recipe.moe_shape().dim / 2) + recipe.moe_shape().experts)),
        e0_host(R * row_bytes),
        zero_host(R * row_bytes),
        staging_host(R * staging_width),
        experts(static_cast<std::size_t>(recipe.moe_shape().experts)),
        x_host(static_cast<std::size_t>(R) * recipe.moe_shape().dim),
        picks(static_cast<std::size_t>(R) * recipe.moe_shape().k),
        weights(picks.size()),
        alternates(static_cast<std::size_t>(R) * static_cast<std::size_t>(alternates_per_row)),
        alternate_weights(alternates.size()) {
        if (R > kDecodeRows) {
            scores = ttnn::create_device_tensor(
                tt::tt_metal::TensorSpec(
                    ttnn::Shape({1, 1, static_cast<std::uint32_t>(R), static_cast<std::uint32_t>(experts)}),
                    tt::tt_metal::TensorLayout(
                        ttnn::DataType::FLOAT32,
                        tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                        tt::tt_metal::MemoryConfig{})),
                &device);
            scores_host.resize(static_cast<std::size_t>(R) * experts);
        }
    }
    Shape(const Shape&) = delete;
    Shape& operator=(const Shape&) = delete;

    int R;
    ShapeEnv env;
    std::unique_ptr<models::deepseek::Program> program;
    SegmentHooks hooks;

    // Host buffers that non-blocking writes read: rewritten only after the next step's blocking readbacks.
    std::size_t row_bytes, staging_width;
    std::vector<std::byte> e0_host, zero_host;
    int e0_rows = 0;  // valid rows of the shape's last step
    std::vector<float> staging_host;
    // The chunk shape's readback at kScoresReadRows rows or more (docs/architecture.md § 3.2 step 2): staging's
    // score columns, copied on the device into `scores` ([1, 1, R, experts] fp32 ROW_MAJOR), read into scores_host;
    // the whole staging rows only when a hook asks for x (scores_only, the lazy read in moe_input's x_host).
    std::size_t experts;
    std::optional<ttnn::Tensor> scores;
    std::vector<float> scores_host;
    bool scores_only = false;
    std::vector<bfloat16> x_host;
    bool x_host_ready = false;
    std::vector<std::int32_t> picks;
    std::vector<float> weights;
    std::vector<std::int32_t> alternates;  // rows × Config::alternates
    std::vector<float> alternate_weights;
};

struct Runtime {
    Runtime(
        ttnn::MeshDevice& device,
        const ModelDir* model_dir,
        const GgufSet* gguf,
        const Config& config,
        std::unique_ptr<models::deepseek::Recipe> recipe,
        MoeHook& moe,
        EngramHook* engram,
        std::shared_ptr<const EmbeddingTable> embedding);

    ttnn::MeshDevice& device;
    const ModelDir* model_dir = nullptr;
    const GgufSet* gguf = nullptr;
    Config config;
    MoeHook& moe;
    EngramHook* engram;
    std::unique_ptr<models::deepseek::Recipe> recipe;  // before shapes: their programs refer into it
    std::vector<int> engram_layers;                    // recipe's; Context::engram_layers only with an Engram hook
    std::shared_ptr<const EmbeddingTable> embedding;
    std::vector<std::unique_ptr<Shape>> shapes;
    std::optional<Context> context;
    MemoryReport report;
    PointSink* sink = nullptr;
    std::vector<std::int64_t> positions;  // per Session
    // last_step's owned spans
    std::vector<std::int32_t> last_tokens, last_sessions;
    std::vector<std::int64_t> last_positions;
    std::vector<Mode> last_modes;
    std::vector<std::uint8_t> last_logit_rows;
    Step last_step{};
    Shape* last_shape = nullptr;
    int last_first_row = 0;     // the row of last_step where last_shape's tables start: a sweep's last chunk's
    bool last_skipped = false;  // the last step stopped after the skip source's segment A: no head ran
    bool replay_on = true;
    std::vector<Step> chunk_steps;  // a sweep's chunk steps for its program's tables: views of its Step, that call only
    Traces traces{
        device, recipe->moe_shape().layers};  // last: its destructor releases the traces before any buffer goes

    Shape& shape(int R);
    models::deepseek::SessionState& state() { return recipe->state(); }
    bool engram_layer(int layer) const {
        return engram != nullptr && std::find(engram_layers.begin(), engram_layers.end(), layer) != engram_layers.end();
    }

    void run(const Step&);
    // A Step of more than R rows (docs/architecture.md § 3.2 Prefill Sweep), after run's begins.
    void sweep(const Step&, Shape&, int call_session);
    void run_segment(Shape&, SegmentId, bool replay);
    // The host routing of the `rows` staged rows into the shape's picks, weights and alternates.
    void route_rows(Shape&, int layer, int rows);
    // Layer `layer`'s MoeInput of `rows` rows from the shape's host buffers: with picks, weights, alternates and the
    // staged x rows when `picked`, else empty ones (a sweep's cold_sum); chunk, chunks and first_row as MoeInput's.
    MoeInput moe_input(
        const Step&, Shape&, int layer, int rows, bool picked = true, int chunk = 0, int chunks = 1, int first_row = 0);
    void reset(int s);
    void restore(int s, std::int64_t R, std::span<const std::byte> point, std::uint32_t source);
    void write_e0(Shape&, std::span<const std::int32_t> tokens);
    // Readback L1 of the `rows` staged rows: their scores only at the chunk shape from kScoresReadRows rows on (x
    // then on first use, moe_input), else the whole rows.
    void read_staging(Shape&, int rows);
    void read_staging_rows(Shape&, int rows);  // the whole staged rows into staging_host
    void copy_scores(Shape&);                  // the staging's score columns into Shape::scores, on the device
    // Device work only, hook device phases included, so TRACE can wrap them in capture and replay.
    void segment(Shape&, SegmentId);
    void capture();
};

struct Access {
    static Runtime& runtime(LayerStack& stack) { return *stack.runtime_; }
    static const Runtime& runtime(const LayerStack& stack) { return *stack.runtime_; }
    static std::unique_ptr<LayerStack> make(std::unique_ptr<Runtime> r) {
        return std::unique_ptr<LayerStack>(new LayerStack(std::move(r)));
    }
};

Runtime::Runtime(
    ttnn::MeshDevice& device_,
    const ModelDir* model_dir_,
    const GgufSet* gguf_,
    const Config& config_,
    std::unique_ptr<models::deepseek::Recipe> recipe_,
    MoeHook& moe_,
    EngramHook* engram_,
    std::shared_ptr<const EmbeddingTable> embedding_) :
    device(device_),
    model_dir(model_dir_),
    gguf(gguf_),
    config(config_),
    moe(moe_),
    engram(engram_),
    recipe(std::move(recipe_)),
    engram_layers(recipe->engram_layers()) {
    check_config(config, recipe->moe_shape().experts, recipe->moe_shape().k);
    if (gguf != nullptr) {
        embedding = embedding_ ? std::move(embedding_) : std::make_shared<const EmbeddingTable>(*gguf);
        const int o_groups = recipe->args().o_groups;
        context.emplace(Context{
            .device = device,
            .model_dir = nullptr,
            .gguf = gguf,
            .decode_rows = kDecodeRows,
            .chunk_tokens = config.chunk_tokens,
            .upload =
                [&device = device, gguf = gguf, o_groups](std::string_view name) {
                    const auto gguf_name = models::deepseek::gguf_name_for_internal(name);
                    if (!gguf_name) {
                        throw std::out_of_range("upload: unknown internal tensor name " + std::string(name));
                    }
                    const auto rule = models::deepseek::resolve_gguf_tensor(*gguf_name, o_groups);
                    if (!rule) {
                        throw std::out_of_range("upload: no GGUF upload rule for " + *gguf_name);
                    }
                    return upload_gguf_tensor(device, *gguf, *gguf_name, *rule);
                },
            .upload_sharded =
                [&device = device, gguf = gguf, o_groups](std::span<const ds::Entry> table, std::string_view name) {
                    const auto gguf_name = models::deepseek::gguf_name_for_internal(name);
                    if (!gguf_name) {
                        throw std::out_of_range("upload_sharded: unknown internal tensor name " + std::string(name));
                    }
                    const auto rule = models::deepseek::resolve_gguf_tensor(*gguf_name, o_groups);
                    if (!rule) {
                        throw std::out_of_range("upload_sharded: no GGUF upload rule for " + *gguf_name);
                    }
                    return upload_sharded(device, *gguf, table, *gguf_name, *rule);
                },
            .sweep_tokens = sweep_rows(config),
            .engram_layers = engram != nullptr ? engram_layers : std::vector<int>{}});
    } else {
        const DevicePack& pack = model_dir->device_pack();
        embedding =
            embedding_ ? std::move(embedding_) : std::make_shared<const EmbeddingTable>(pack, model_dir->embedding());
        context.emplace(Context{
            .device = device,
            .model_dir = model_dir,
            .gguf = nullptr,
            .decode_rows = kDecodeRows,
            .chunk_tokens = config.chunk_tokens,
            .upload =
                [&device = device, &pack](std::string_view name) {
                    const PackTensor* t = pack.find(name);
                    if (t == nullptr) {
                        throw std::out_of_range("upload: the Device Pack has no tensor " + std::string(name));
                    }
                    return upload_pack_tensor(device, pack, *t);
                },
            .upload_sharded =
                [&device = device, &pack](std::span<const ds::Entry> table, std::string_view name) {
                    const PackTensor* t = pack.find(name);
                    if (t == nullptr) {
                        throw std::out_of_range("upload_sharded: the Device Pack has no tensor " + std::string(name));
                    }
                    return upload_sharded(device, pack, table, *t);
                },
            .sweep_tokens = sweep_rows(config),
            .engram_layers = engram != nullptr ? engram_layers : std::vector<int>{}});
    }

    recipe->load(*context, report);  // the weights, then the Session state
    report.kv_session = state().bytes_per_session();
    report.kv_shared = report.kv_all() - (static_cast<std::size_t>(config.sessions) * report.kv_session);
    positions.assign(static_cast<std::size_t>(config.sessions), 0);
    report.activations = measure(device, [&] {
        for (int R : {kDecodeRows, config.chunk_tokens}) {
            if (shapes.empty() || shapes.back()->R != R) {
                shapes.push_back(
                    std::make_unique<Shape>(device, config, *recipe, moe, engram, engram_layers, R, config.alternates));
            }
        }
    });
    // The Prefill Sweep's store (docs/architecture.md § 4.4): W_max − 1 more chunk sets, before the hooks' prepare so
    // that MOE's "auto" budget sees them.
    report.sweep_store = measure(device, [&] {
        shape(config.chunk_tokens).program->add_chunk_sets((sweep_rows(config) / config.chunk_tokens) - 1);
    });

    state().warm();  // its transients are freed before the hooks' prepare sizes the Expert Cache

    if (engram != nullptr) {
        report.hooks.emplace_back("engram", measure(device, [&] { engram->prepare(*context); }));
    }
    report.hooks.emplace_back("moe", measure(device, [&] { moe.prepare(*context); }));
    for (auto& s : shapes) {
        s->env.breakdown = config.breakdown;
    }
    report.trace_region = trace_region_bytes(device);
    report.free_dram = free_dram_bytes(device);
    report.print(std::clog);
    capture();
}

// docs/architecture.md § 6.3: first every other shape (the chunk) runs each segment once eagerly, hook device phases
// included, so its programs and their buffers exist before the first capture (§ 4.3 item 5); then the 32-row
// captures. Every row is padding, so no state is written, and embed_rows is still zero from its allocation.
void Runtime::capture() {
    const Step zero{.mode = Mode::Prefill, .tokens = {}, .start_pos = 0, .logits = Logits::None};  // 0 rows at 0
    for (auto& chunk : shapes) {
        if (chunk->R == kDecodeRows) {
            continue;
        }
        const auto start = std::chrono::steady_clock::now();
        chunk->env.rows = 0;
        chunk->env.points = nullptr;
        // The chunk call of Session 0 with 0 rows, the state's begin_call and end_call included, so that no Session
        // compiles anything at its first chunk.
        chunk->program->tables(std::span(&zero, 1));
        chunk->program->write_tables(0);
        state().begin_call(0, 0, 0);
        for (const SegmentId id : segment_order(recipe->moe_shape().layers)) {
            segment(*chunk, id);
        }
        state().end_call(0);
        if (chunk->scores) {  // 0 rows read nothing: the scores copy of read_staging's chunks from kScoresReadRows on
            copy_scores(*chunk);
        }
        tt::tt_metal::distributed::Finish(device.mesh_command_queue(0));
        const std::chrono::duration<double, std::milli> ms = std::chrono::steady_clock::now() - start;
        std::clog << "dense warm-up: chunk R=" << chunk->R << " " << std::lround(ms.count()) << " ms\n";
    }
    Shape& s = shape(kDecodeRows);
    s.env.rows = 0;
    s.env.points = nullptr;
    s.program->tables(std::span(&zero, 1));
    s.program->write_tables(0);
    traces.capture([&](SegmentId id) { segment(s, id); }, [&](int layer) { return moe.variants(layer); });
    // The rows argmax's compile, on the zero logits: sample enqueues it eagerly after a step.
    s.program->head().warm();
    tt::tt_metal::distributed::Finish(device.mesh_command_queue(0));
    for (int session = 0; session < config.sessions; ++session) {
        reset(session);
    }
    traces.stats().print_summary(std::clog);
}

Shape& Runtime::shape(int R) {
    for (auto& s : shapes) {
        if (s->R == R) {
            return *s;
        }
    }
    throw std::out_of_range("LayerStack: no shape of " + std::to_string(R) + " rows");
}

void Runtime::reset(int s) {
    state().reset(s);
    positions[static_cast<std::size_t>(s)] = 0;
}

// The caller has checked s and R; the state checks the point before any change, so a refused restore changes nothing.
void Runtime::restore(int s, std::int64_t R, std::span<const std::byte> point, std::uint32_t source) {
    const auto at = static_cast<std::size_t>(s);
    state().restore(s, R, positions[at], point, source);
    last_shape = nullptr;
    if (R != 0) {
        tt::tt_metal::distributed::Finish(device.mesh_command_queue(0));
    }
    positions[at] = R;
}

void Runtime::write_e0(Shape& s, std::span<const std::int32_t> tokens) {
    const int rows = static_cast<int>(tokens.size());
    embedding->gather(tokens, std::span(s.e0_host).first(tokens.size() * s.row_bytes));
    auto& queue = device.mesh_command_queue(0);
    const std::vector<E0Region> regions = e0_regions(s.e0_rows, rows);
    perf::count_writes(config.breakdown, perf::Write::e0, regions.size());
    for (const E0Region& r : regions) {
        const std::byte* src = r.zero ? s.zero_host.data() : s.e0_host.data();
        ttnn::copy_to_device(
            queue, src, s.program->e0(), tt::tt_metal::BufferRegion(r.first_row * s.row_bytes, r.rows * s.row_bytes));
    }
    s.e0_rows = rows;
}

// The whole blocking read counts as device_a: its wait for segment A and its transfer are not timed apart. An event
// recorded after A and waited on before the read split them, but cost ~130-190 µs per readback (002-ENGINE/PERF/
// BREAKDOWN runs-log); after a sync_segments Finish the read is the transfer alone.
void Runtime::read_staging(Shape& s, int rows) {
    s.x_host_ready = false;
    s.scores_only = s.scores.has_value() && rows >= kScoresReadRows;
    if (!s.scores_only) {
        read_staging_rows(s, rows);
        return;
    }
    perf::Breakdown* bd = config.breakdown;
    {
        const perf::Scope dispatch(bd, perf::Part::dispatch);
        copy_scores(s);
    }
    perf::count_readback(bd);
    const perf::Scope read(bd, bd != nullptr && bd->sync_segments() ? perf::Part::sync : perf::Part::device_a);
    ttnn::copy_to_host(
        device.mesh_command_queue(0),
        *s.scores,
        reinterpret_cast<std::byte*>(s.scores_host.data()),
        tt::tt_metal::BufferRegion(0, static_cast<std::size_t>(rows) * s.experts * sizeof(float)));
}

// Whole rows at the Shape's R: its program does not depend on the valid-row count, and capture() compiles it at open.
void Runtime::copy_scores(Shape& s) {
    const auto R = static_cast<std::uint32_t>(s.R);
    const auto width = static_cast<std::uint32_t>(s.staging_width);
    const auto first = static_cast<std::uint32_t>(s.staging_width - s.experts);
    (void)ttnn::slice(
        s.program->staging(),
        std::array<std::uint32_t, 4>{0, 0, 0, first},
        std::array<std::uint32_t, 4>{1, 1, R, width},
        std::array<std::uint32_t, 4>{1, 1, 1, 1},
        std::nullopt,
        s.scores);
}

void Runtime::read_staging_rows(Shape& s, int rows) {
    perf::Breakdown* bd = config.breakdown;
    perf::count_readback(bd);
    const perf::Scope read(bd, bd != nullptr && bd->sync_segments() ? perf::Part::sync : perf::Part::device_a);
    const std::size_t bytes = static_cast<std::size_t>(rows) * s.staging_width * sizeof(float);
    ttnn::copy_to_host(
        device.mesh_command_queue(0),
        s.program->staging(),
        reinterpret_cast<std::byte*>(s.staging_host.data()),
        tt::tt_metal::BufferRegion(0, bytes));
}

void Runtime::segment(Shape& s, SegmentId id) {
    s.env.variant = id.variant;
    switch (id.kind) {
        case SegmentId::Kind::A: s.program->segment_a(id.layer, s.hooks); break;
        case SegmentId::Kind::B: s.program->segment_b(id.layer, s.hooks); break;
        case SegmentId::Kind::H: s.program->segment_h(s.hooks); break;
    }
}

void Runtime::run(const Step& step) {
    const int R = check_step(step, positions, config, recipe->logits_width());
    const std::vector<int> restarted = restarted_sessions(step);
    for (std::size_t i = 0; i < step.tokens.size(); ++i) {
        const int session = step.sessions.empty() ? 0 : step.sessions[i];
        if (state().stale(session) && std::find(restarted.begin(), restarted.end(), session) == restarted.end()) {
            throw std::logic_error(
                "LayerStack::run: Session " + std::to_string(session) +
                "'s index keys were written (write_rows) without a restore or reset since");
        }
    }
    for (const int session : restarted) {
        reset(session);
    }
    Shape& s = shape(R);
    // A call at the chunk shape is one Session's (check_step); the state's begin_call and end_call wrap it.
    const int call_session = R == kDecodeRows ? -1 : step.sessions.empty() ? 0 : step.sessions[0];
    perf::Breakdown* bd = config.breakdown;
    if (bd != nullptr) {
        bd->step();
    }
    const int rows = static_cast<int>(step.tokens.size());
    s.env.rows = rows;
    ++s.env.step;
    s.env.points = sink;
    last_shape = nullptr;
    if (sink != nullptr) {
        sink->step_begin(step);
    }
    if (engram != nullptr) {
        engram->begin(step);
    }
    moe.begin(step);

    last_first_row = 0;
    if (rows > R) {
        sweep(step, s, call_session);
    } else {
        {
            const perf::Scope upload(bd, perf::Part::sync);
            s.program->tables(std::span(&step, 1));
            perf::count_writes(bd, perf::Write::p, s.program->write_tables(0));
            write_e0(s, step.tokens);
        }
        s.env.point("embed", -1, s.program->e0());
        if (call_session >= 0) {
            state().begin_call(call_session, positions[static_cast<std::size_t>(call_session)], rows);
        }

        // A point sink is the eager mode: its points and runs_layer are host calls inside the segments.
        const bool replay = replays(R, replay_on, sink != nullptr);
        // prefill.layer_skip (docs/architecture.md § 3.1): a chunk before its prompt's tail stops after the source's
        // segment A, which writes its ring, compressed KV, index keys and candidates; nothing reads its FFN, the
        // later layers or H. A_S's router stage runs with the captured segment, its output unread.
        const bool skips = step.full_from != 0;
        for (int layer = 0; layer < recipe->moe_shape().layers; ++layer) {
            if (engram_layer(layer)) {
                engram->upload(step, layer);
            }
            run_segment(s, {.kind = SegmentId::Kind::A, .layer = layer}, replay);
            if (layer > 0) {
                perf::mark(bd, layer - 1, perf::Event::a_next_enqueued);
            }
            if (skips && layer == recipe->skip_source()) {
                break;
            }
            read_staging(s, rows);
            perf::landed(bd, layer);
            route_rows(s, layer, rows);
            perf::mark(bd, layer, perf::Event::picks);
            const MoeInput in = moe_input(step, s, layer, rows);
            const int variant = moe.route(in);
            run_segment(s, {.kind = SegmentId::Kind::B, .layer = layer, .variant = variant}, replay);
            perf::mark(bd, layer, perf::Event::b_enqueued);
            moe.cold(in);
        }
        if (!skips) {
            run_segment(s, {.kind = SegmentId::Kind::H, .layer = recipe->moe_shape().layers}, replay);
            perf::mark(bd, recipe->moe_shape().layers - 1, perf::Event::a_next_enqueued);
        }
        if (call_session >= 0) {
            state().end_call(call_session);
        }
    }
    if (engram != nullptr) {
        engram->end(step);
    }
    moe.end(step);
    if (sink != nullptr) {
        sink->step_end();
    }
    advance_positions(step, positions);
    last_tokens.assign(step.tokens.begin(), step.tokens.end());
    last_sessions.assign(step.sessions.begin(), step.sessions.end());
    last_positions.assign(step.positions.begin(), step.positions.end());
    last_modes.assign(step.modes.begin(), step.modes.end());
    last_logit_rows.assign(step.logit_rows.begin(), step.logit_rows.end());
    last_step = Step{
        .mode = step.mode,
        .tokens = last_tokens,
        .start_pos = step.start_pos,
        .logits = step.logits,
        .sessions = last_sessions,
        .positions = last_positions,
        .modes = last_modes,
        .logit_rows = last_logit_rows};
    last_shape = &s;
    last_skipped = step.full_from != 0;
}

// Under sync_segments a Finish after every segment, its device time per kind and per layer.
void Runtime::run_segment(Shape& s, SegmentId id, bool replay) {
    perf::Breakdown* bd = config.breakdown;
    const bool sync_segments = bd != nullptr && bd->sync_segments();
    const auto t0 = sync_segments ? bd->now() : perf::Breakdown::Clock::time_point{};
    {
        const perf::Scope dispatch(bd, perf::Part::dispatch);
        if (replay) {
            traces.replay(id);
            perf::count_replay(bd);
        } else {
            segment(s, id);
        }
    }
    if (!sync_segments) {
        return;
    }
    const perf::Part kind = id.kind == SegmentId::Kind::A   ? perf::Part::device_a
                            : id.kind == SegmentId::Kind::B ? perf::Part::device_b
                                                            : perf::Part::device_h;
    {
        const perf::Scope wait(bd, kind);
        tt::tt_metal::distributed::Finish(device.mesh_command_queue(0));
    }
    bd->add_segment(kind, id.layer, std::chrono::duration<double, std::milli>(bd->now() - t0).count());
}

void Runtime::route_rows(Shape& s, int layer, int rows) {
    const perf::Scope routing(config.breakdown, perf::Part::routing);
    const std::size_t p = static_cast<std::size_t>(rows) * static_cast<std::size_t>(recipe->moe_shape().k);
    const std::size_t alts = static_cast<std::size_t>(rows) * static_cast<std::size_t>(config.alternates);
    s.program->router(layer).pick(
        layer,
        s.scores_only ? std::span<const float>(s.scores_host).first(rows * s.experts)
                      : std::span<const float>(s.staging_host).first(rows * s.staging_width),
        rows,
        std::span(s.picks).first(p),
        std::span(s.weights).first(p),
        std::span(s.alternates).first(alts),
        std::span(s.alternate_weights).first(alts));
}

MoeInput Runtime::moe_input(
    const Step& step, Shape& s, int layer, int rows, bool picked, int chunk_, int chunks_, int first_row) {
    const int k = recipe->moe_shape().k;
    const std::size_t p = picked ? static_cast<std::size_t>(rows) * static_cast<std::size_t>(k) : 0;
    const std::size_t alts = picked ? static_cast<std::size_t>(rows) * static_cast<std::size_t>(config.alternates) : 0;
    std::function<std::span<const bfloat16>()> x_host;
    if (picked) {
        // The staged x rows, copied out of the readback on first use (valid until the next readback); after a
        // scores-only readback the whole rows are read first: the staging tensor holds them until the next segment A.
        x_host = [this, &s, rows, dim = static_cast<std::size_t>(recipe->moe_shape().dim)] {
            if (!s.x_host_ready) {
                if (s.scores_only) {
                    read_staging_rows(s, rows);
                }
                for (std::size_t i = 0; i < static_cast<std::size_t>(rows); ++i) {
                    std::memcpy(&s.x_host[i * dim], &s.staging_host[i * s.staging_width], dim * sizeof(bfloat16));
                }
                s.x_host_ready = true;
            }
            return std::span<const bfloat16>(s.x_host).first(rows * dim);
        };
    }
    return MoeInput{
        .step = step,
        .layer = layer,
        .rows = rows,
        .k = k,
        .picks = std::span<const std::int32_t>(s.picks).first(p),
        .weights = std::span<const float>(s.weights).first(p),
        .x_host = std::move(x_host),
        .alternates = std::span<const std::int32_t>(s.alternates).first(alts),
        .alternate_weights = std::span<const float>(s.alternate_weights).first(alts),
        .chunk = chunk_,
        .chunks = chunks_,
        .first_row = first_row};
}

// docs/architecture.md § 3.2 Prefill Sweep, steps 1-5: per layer every chunk's tables, E0 or Cold sum, Engram rows,
// segment A, readback and route; then every chunk's segment B; then the layer's one `cold`. After layer 39 only the
// last chunk's Cold sum and segment H. Each chunk runs on its own tensor set (§ 4.4), with the host tables, E0 rows
// and Engram rows of its chunk step.
void Runtime::sweep(const Step& step, Shape& s, int call_session) {
    perf::Breakdown* bd = config.breakdown;
    const int R = s.R;
    const int n = static_cast<int>(step.tokens.size());
    const std::vector<SweepChunk> cut = sweep_chunks(step, R);  // views of `step`: this call only
    const int W = static_cast<int>(cut.size());
    if (W > s.program->chunk_sets()) {
        throw std::logic_error(
            "LayerStack: a sweep of " + std::to_string(W) + " chunks, " + std::to_string(s.program->chunk_sets()) +
            " chunk sets");
    }
    {
        const perf::Scope upload(bd, perf::Part::sync);
        chunk_steps.clear();
        for (const SweepChunk& ch : cut) {
            chunk_steps.push_back(ch.step);
        }
        s.program->tables(chunk_steps);
    }
    state().begin_call(call_session, positions[static_cast<std::size_t>(call_session)], n);
    // Chunk 0's set and no carry copies again when the call ends, by an exception too.
    struct Unbind {
        Shape& s;
        ~Unbind() {
            s.program->bind_chunk(0);
            s.env.chunk = 0;
            s.env.chunks = 1;
        }
    } unbind{s};
    s.env.chunks = W;
    const auto bind = [&](int c) {
        s.program->bind_chunk(c);
        s.env.chunk = c;
        s.env.rows = cut[static_cast<std::size_t>(c)].rows;
        if (sink != nullptr) {
            sink->chunk_begin(cut[static_cast<std::size_t>(c)].first_row);
        }
    };
    // Chunk c's MoeInput: with picks only after its routing, which the next chunk's overwrites.
    const auto chunk_input = [&](int layer, int c, bool picked) {
        const SweepChunk& ch = cut[static_cast<std::size_t>(c)];
        return moe_input(step, s, layer, ch.rows, picked, c, W, ch.first_row);
    };

    for (int layer = 0; layer < recipe->moe_shape().layers; ++layer) {
        for (int c = 0; c < W; ++c) {
            const SweepChunk& ch = cut[static_cast<std::size_t>(c)];
            bind(c);
            {
                const perf::Scope upload(bd, perf::Part::sync);
                perf::count_writes(bd, perf::Write::p, s.program->write_tables(c));
                if (layer == 0) {
                    write_e0(s, ch.step.tokens);
                }
            }
            if (layer == 0) {
                s.env.point("embed", -1, s.program->e0());
            } else {
                moe.cold_sum(chunk_input(layer - 1, c, false));
            }
            if (engram_layer(layer)) {
                engram->upload(step, layer, ch.first_row, ch.rows);
            }
            run_segment(s, {.kind = SegmentId::Kind::A, .layer = layer}, false);
            if (layer > 0) {
                perf::mark(bd, layer - 1, perf::Event::a_next_enqueued);
            }
            read_staging(s, ch.rows);
            perf::landed(bd, layer);
            route_rows(s, layer, ch.rows);
            perf::mark(bd, layer, perf::Event::picks);
            if (moe.route(chunk_input(layer, c, true)) != 0) {
                throw std::logic_error("LayerStack: the MoE hook chose a segment B variant at the chunk shape");
            }
        }
        for (int c = 0; c < W; ++c) {
            bind(c);
            run_segment(s, {.kind = SegmentId::Kind::B, .layer = layer}, false);
        }
        perf::mark(bd, layer, perf::Event::b_enqueued);
        moe.cold(chunk_input(layer, W - 1, true));
    }
    // The other chunks' layer-39 output reaches nothing: no logits, and attention wrote their KV rows.
    bind(W - 1);
    moe.cold_sum(chunk_input(recipe->moe_shape().layers - 1, W - 1, false));
    run_segment(s, {.kind = SegmentId::Kind::H, .layer = recipe->moe_shape().layers}, false);
    perf::mark(bd, recipe->moe_shape().layers - 1, perf::Event::a_next_enqueued);
    state().end_call(call_session);
    last_first_row = cut.back().first_row;
}

}  // namespace detail

LayerStack::LayerStack(std::unique_ptr<detail::Runtime> runtime) : runtime_(std::move(runtime)) {}
// The program cache keeps each compiled program's kernel binaries in DRAM. Programs first compiled after MOE measured
// its "auto" budget (the warm-up, the captures, later shapes) take them out of the reserve, so left in the cache they
// would lower the next open's budget by bytes the reserve already covers (docs/architecture.md § 4.3).
LayerStack::~LayerStack() {
    ttnn::MeshDevice& device = runtime_->device;
    runtime_.reset();  // the traces, then the buffers
    try {
        tt::tt_metal::distributed::Finish(device.mesh_command_queue(0));
        device.clear_program_cache();
    } catch (const std::exception&) {  // NOLINT(bugprone-empty-catch): a destructor; the device is reset after
    }
}

std::unique_ptr<LayerStack> LayerStack::open(
    ttnn::MeshDevice& device,
    const ModelDir& model_dir,
    const Config& config,
    std::unique_ptr<models::deepseek::Recipe> recipe,
    MoeHook& moe,
    EngramHook* engram) {
    return detail::open(device, model_dir, config, std::move(recipe), moe, engram, nullptr);
}

// Opens DeepSeek's recipe from the Model Directory.
std::unique_ptr<LayerStack> LayerStack::open(
    ttnn::MeshDevice& device, const ModelDir& model_dir, const Config& config, MoeHook& moe, EngramHook* engram) {
    return open(device, model_dir, config, models::deepseek::open_recipe(model_dir, config), moe, engram);
}

std::unique_ptr<LayerStack> LayerStack::open(
    ttnn::MeshDevice& device,
    const GgufSet& gguf,
    const Config& config,
    std::unique_ptr<models::deepseek::Recipe> recipe,
    MoeHook& moe,
    EngramHook* engram) {
    return detail::open(device, gguf, config, std::move(recipe), moe, engram, nullptr);
}

std::unique_ptr<LayerStack> LayerStack::open(
    ttnn::MeshDevice& device, const GgufSet& gguf, const Config& config, MoeHook& moe, EngramHook* engram) {
    return open(device, gguf, config, models::deepseek::open_recipe(gguf, config), moe, engram);
}

void LayerStack::run(const Step& step) { runtime_->run(step); }

std::span<const float> LayerStack::logits() {
    {
        const perf::Scope wait(runtime_->config.breakdown, perf::Part::device_h);
        tt::tt_metal::distributed::Finish(runtime_->device.mesh_command_queue(0));
    }
    if (runtime_->last_shape == nullptr) {
        return {};
    }
    if (runtime_->last_skipped) {
        throw std::logic_error("LayerStack::logits: the last step skipped the layers past the source (full_from)");
    }
    return runtime_->last_shape->program->head().logits(runtime_->last_step);
}

std::vector<int32_t> LayerStack::sample(std::span<const RowSample> entries) {
    detail::Runtime& r = *runtime_;
    if (r.last_shape == nullptr) {
        throw std::logic_error("LayerStack::sample: no step has run");
    }
    if (r.last_skipped) {
        throw std::logic_error("LayerStack::sample: the last step skipped the layers past the source (full_from)");
    }
    const std::size_t words = (static_cast<std::size_t>(r.recipe->logits_width()) + 63) / 64;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const std::span<const std::uint64_t> allowed = entries[i].allowed;
        if (!allowed.empty() && allowed.size() != words) {
            throw std::invalid_argument(
                "LayerStack::sample: entry " + std::to_string(i) + " (row " + std::to_string(entries[i].row) +
                ") has a mask of " + std::to_string(allowed.size()) + " words; the vocabulary takes " +
                std::to_string(words));
        }
        check_penalties(entries[i].penalties, static_cast<std::size_t>(r.recipe->logits_width()));
    }
    const auto rows = static_cast<int>(r.last_step.tokens.size());
    const int h_row = r.last_first_row + r.last_shape->program->head_row();
    const SampleReads reads = plan_sample_reads(entries, rows, h_row, r.last_shape->R != kDecodeRows);
    {
        const perf::Scope wait(r.config.breakdown, perf::Part::device_h);
        tt::tt_metal::distributed::Finish(r.device.mesh_command_queue(0));
    }
    std::vector<int32_t> out(entries.size());
    if (!entries.empty()) {
        r.last_shape->program->head().sample(entries, reads, out);
    }
    return out;
}

int32_t LayerStack::sample(
    const Sampling& sampling, std::span<const std::uint64_t> allowed, const Penalties& penalties) {
    if (runtime_->last_shape == nullptr) {
        throw std::logic_error("LayerStack::sample: no step has run");
    }
    if (runtime_->last_skipped) {
        throw std::logic_error("LayerStack::sample: the last step skipped the layers past the source (full_from)");
    }
    const Step& last = runtime_->last_step;
    const auto rows = static_cast<int>(last.tokens.size());
    const auto session = static_cast<std::size_t>(last.sessions.empty() ? 0 : last.sessions.back());
    const RowSample entry{
        .row = rows - 1,
        .sampling = sampling,
        .position = runtime_->positions[session],
        .allowed = allowed,
        .penalties = penalties};
    return sample(std::span(&entry, 1))[0];
}

namespace {

void check_session(int session, int sessions, const char* what) {
    if (session < 0 || session >= sessions) {
        throw std::invalid_argument(
            std::string("LayerStack::") + what + ": session " + std::to_string(session) + " is outside [0, " +
            std::to_string(sessions) + ")");
    }
}

}  // namespace

void LayerStack::reset(int session) {
    check_session(session, runtime_->config.sessions, "reset");
    runtime_->reset(session);
}

void LayerStack::reset() { reset(0); }

int64_t LayerStack::position(int session) const {
    check_session(session, runtime_->config.sessions, "position");
    return runtime_->positions[static_cast<std::size_t>(session)];
}

int64_t LayerStack::position() const { return position(0); }

void LayerStack::read_rows(int session, int64_t first, int64_t end, std::span<std::byte> out) {
    check_session(session, runtime_->config.sessions, "read_rows");
    runtime_->state().read_rows(session, first, end, out);
}

void LayerStack::write_rows(int session, int64_t first, int64_t end, std::span<const std::byte> in) {
    check_session(session, runtime_->config.sessions, "write_rows");
    runtime_->state().write_rows(session, first, end, in);
}

void LayerStack::read_point(int session, int64_t R, std::span<std::byte> out, std::uint32_t source) {
    check_session(session, runtime_->config.sessions, "read_point");
    runtime_->state().read_point(session, R, out, source);
}

void LayerStack::restore(int session, int64_t R, std::span<const std::byte> point, std::uint32_t source) {
    detail::Runtime& r = *runtime_;
    check_session(session, r.config.sessions, "restore");
    if (R < 0 || R >= r.config.context_length) {
        throw std::invalid_argument(
            "LayerStack::restore: R " + std::to_string(R) + " is outside [0, " +
            std::to_string(r.config.context_length) + ")");
    }
    r.restore(session, R, point, source);
}

const MemoryReport& LayerStack::memory() const { return runtime_->report; }

ttnn::MeshDevice& LayerStack::device() { return runtime_->device; }

namespace detail {

void check_config(const Config& config, int experts, int k) {
    if (config.chunk_tokens < kDecodeRows || config.chunk_tokens % kDecodeRows != 0) {
        throw std::invalid_argument(
            "LayerStack: chunk_tokens " + std::to_string(config.chunk_tokens) +
            " is not a multiple of 32 of at least 32");
    }
    if (config.context_length < 1) {
        throw std::invalid_argument(
            "LayerStack: context_length " + std::to_string(config.context_length) + " is below 1");
    }
    if (config.sessions < 1 || config.sessions > kMaxSessions) {
        throw std::invalid_argument(
            "LayerStack: sessions " + std::to_string(config.sessions) + " is outside [1, " +
            std::to_string(kMaxSessions) + "]");
    }
    const int sweep = config.sweep_tokens;
    if (sweep != 0 && (sweep < config.chunk_tokens || sweep % config.chunk_tokens != 0)) {
        throw std::invalid_argument(
            "LayerStack: sweep_tokens " + std::to_string(sweep) + " is not 0 or a multiple of chunk_tokens " +
            std::to_string(config.chunk_tokens) + " of at least it");
    }
    if (sweep_rows(config) > config.chunk_tokens && config.chunk_tokens <= kDecodeRows) {
        // A sweep runs at the chunk shape, which a 32-row chunk_tokens does not have.
        throw std::invalid_argument(
            "LayerStack: sweep_tokens " + std::to_string(sweep) + " needs chunk_tokens over 32, not " +
            std::to_string(config.chunk_tokens));
    }
    if (sweep_rows(config) > config.chunk_tokens && sweep_rows(config) > config.context_length) {
        throw std::invalid_argument(
            "LayerStack: sweep_tokens " + std::to_string(sweep) + " exceeds context_length " +
            std::to_string(config.context_length));
    }
    if (config.alternates < 0 || config.alternates > experts - k) {
        throw std::invalid_argument(
            "LayerStack: alternates " + std::to_string(config.alternates) + " is outside [0, " +
            std::to_string(experts - k) + "]");
    }
}

std::unique_ptr<LayerStack> open(
    ttnn::MeshDevice& device,
    const ModelDir& model_dir,
    const Config& config,
    std::unique_ptr<models::deepseek::Recipe> recipe,
    MoeHook& moe,
    EngramHook* engram,
    std::shared_ptr<const EmbeddingTable> embedding) {
    return Access::make(std::make_unique<Runtime>(
        device, &model_dir, nullptr, config, std::move(recipe), moe, engram, std::move(embedding)));
}

std::unique_ptr<LayerStack> open(
    ttnn::MeshDevice& device,
    const GgufSet& gguf,
    const Config& config,
    std::unique_ptr<models::deepseek::Recipe> recipe,
    MoeHook& moe,
    EngramHook* engram,
    std::shared_ptr<const EmbeddingTable> embedding) {
    return Access::make(std::make_unique<Runtime>(
        device, nullptr, &gguf, config, std::move(recipe), moe, engram, std::move(embedding)));
}

models::deepseek::Recipe& recipe(LayerStack& stack) { return *Access::runtime(stack).recipe; }
const models::deepseek::Recipe& recipe(const LayerStack& stack) { return *Access::runtime(stack).recipe; }
models::deepseek::Program& program(LayerStack& stack, int R) { return *Access::runtime(stack).shape(R).program; }

}  // namespace detail

void ShapeEnv::point(std::string_view name, int layer, ttnn::Tensor& t, const PointMap* map) const {
    if (points != nullptr) {
        points->at_point(name, layer, t, rows, map);
    }
}

void SegmentHooks::moe_combine(int layer, ttnn::Tensor& out) {
    ZoneScopedN("ttiom.stage.moe_combine");
    moe_.combine(MoeDeviceInput{.layer = layer, .x = program_.moe_x(), .chunk = env_.chunk}, out);
}

void SegmentHooks::moe_hot(int layer) {
    ZoneScopedN("ttiom.stage.moe_hot");
    moe_.hot(MoeDeviceInput{.layer = layer, .x = program_.moe_x(), .chunk = env_.chunk, .variant = env_.variant});
}

const ttnn::Tensor* SegmentHooks::engram_rows(int layer) {
    if (std::find(engram_layers_.begin(), engram_layers_.end(), layer) == engram_layers_.end()) {
        throw std::logic_error("SegmentHooks::engram_rows: layer " + std::to_string(layer) + " is no Engram layer");
    }
    return engram_ == nullptr ? nullptr : &engram_->rows(layer, env_.R);
}

namespace testing {

using detail::Access;

const MemoryReport& memory_report(const LayerStack& stack) { return Access::runtime(stack).report; }

void set_point_sink(LayerStack& stack, PointSink* sink) { Access::runtime(stack).sink = sink; }

void set_breakdown(LayerStack& stack, perf::Breakdown* bd) {
    detail::Runtime& r = Access::runtime(stack);
    r.config.breakdown = bd;
    for (auto& s : r.shapes) {
        s->env.breakdown = bd;
    }
}

void set_replay(LayerStack& stack, bool on) { Access::runtime(stack).replay_on = on; }

void warm_kv_io(LayerStack& stack) { Access::runtime(stack).state().warm(); }

const TraceStats& trace_stats(const LayerStack& stack) { return Access::runtime(stack).traces.stats(); }
const std::vector<ttnn::MeshTraceId>& trace_ids(const LayerStack& stack) { return Access::runtime(stack).traces.ids(); }
ttnn::MeshTraceId trace_id(const LayerStack& stack, SegmentId id) { return Access::runtime(stack).traces.id(id); }

}  // namespace testing

}  // namespace ttiom::dense
