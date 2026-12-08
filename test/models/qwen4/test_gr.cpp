// SPDX-License-Identifier: Apache-2.0

// Qwen's recipe and program skeleton (GR/SKELETON; src/models/qwen4/dense/) on $TTIOM_QWEN4_MODEL_DIR: a Recipe of
// layers {0, 3} (one GDN, one QSA layer) and the top, loaded once; its weights and memory report, the empty
// SessionState, every slot's placeholder, GR's step tables at R 32 and 512, the chunk sets and StageEnv's weight
// check. GR/STAGES and GR/HEAD add their stage cases here.

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <tt-metalium/buffer.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "alloc_check.hpp"
#include "dense/dram_sharded.hpp"
#include "dense/sampling.hpp"
#include "dense/weights.hpp"
#include "device_fixture.hpp"
#include "models/qwen4/dense/dram_sharded_table.hpp"
#include "models/qwen4/dense/program.hpp"
#include "models/qwen4/dense/recipe.hpp"
#include "models/qwen4/dense/testing.hpp"
#include "models/qwen4/model.hpp"
#include "test_paths.hpp"
#include "ttiom/dense/memory_report.hpp"
#include "ttiom/loader/device_pack.hpp"
#include "ttiom/loader/model_dir.hpp"
#include "ttiom/ops/row_write.hpp"

namespace {

namespace dense = ttiom::dense;
namespace qwen4 = ttiom::models::qwen4;
using ttiom::test::dense::before_device_close;
using ttiom::test::dense::device;

constexpr int kMissingLayer = 1;

// The recipe of layers {0, 3} and the top, loaded once with no Engram layers; released before the device closes.
struct Gr {
    ttiom::ModelDir dir;
    dense::Config config;
    std::unique_ptr<qwen4::Recipe> recipe;
    dense::MemoryReport report;
};

Gr& gr() {
    static Gr* g = [] {
        auto* s = new Gr{
            .dir = ttiom::ModelDir::open(ttiom::test::require_path("TTIOM_QWEN4_MODEL_DIR"), qwen4::model().files()),
            .config = {},
            .recipe = nullptr,
            .report = {}};
        s->recipe = std::make_unique<qwen4::Recipe>(
            s->dir, s->config, qwen4::Precision{}, qwen4::RecipeOptions{.layers = std::vector<int>{0, 3}, .top = true});
        const dense::Context ctx{
            .device = device(),
            .model_dir = s->dir,
            .decode_rows = 32,
            .chunk_tokens = s->config.chunk_tokens,
            .upload = {},
            .upload_sharded = {}};
        s->recipe->load(ctx, s->report);
        before_device_close([s] { delete s; });
        return s;
    }();
    return *g;
}

// One shape's program over the shared recipe.
struct Shape {
    dense::ShapeEnv env;
    std::unique_ptr<dense::LayerProgram> program;

    explicit Shape(int R) :
        env{.device = device(), .R = R, .config = gr().config}, program(gr().recipe->program(env)) {}
    qwen4::Program& qwen() { return static_cast<qwen4::Program&>(*program); }
};

std::string logic_error_of(const std::function<void()>& f) {
    try {
        f();
    } catch (const std::logic_error& e) {
        return e.what();
    }
    return "";
}

std::string missing(std::string_view name, std::string_view id) {
    return "qwen4: " + std::string(name) + " is not built yet (007-QWEN4-35B/QWEN-STACK/" + std::string(id) + ")";
}

std::vector<std::uint32_t> read(const ttnn::Tensor& t) { return t.to_vector<std::uint32_t>(); }

// positions: start + i for rows rows (or the given ones), then zeros; head_row: 0 at the last row, skip elsewhere.
void check_tables(Shape& s, int chunk, const std::vector<std::uint32_t>& want_positions) {
    qwen4::StepTables& t = s.qwen().env().tables;
    std::vector<std::uint32_t> positions(static_cast<std::size_t>(s.env.R), 0);
    std::copy(want_positions.begin(), want_positions.end(), positions.begin());
    std::vector<std::uint32_t> head(static_cast<std::size_t>(s.env.R), ttiom::ops::skip_row);
    head[want_positions.size() - 1] = 0;
    CAPTURE(chunk);
    CHECK(read(t.tensor("positions")) == positions);
    CHECK(read(t.tensor("head_row")) == head);
}

std::vector<std::uint32_t> iota(std::uint32_t first, std::uint32_t n) {
    std::vector<std::uint32_t> v(n);
    std::iota(v.begin(), v.end(), first);
    return v;
}

}  // namespace

TEST_CASE("load: layers {0, 3} but their Engram projections, the mixer and lm_head in chunks; no embed.weight") {
    const Gr& g = gr();
    const dense::Weights& w = g.recipe->weights();
    const ttiom::DevicePack& pack = g.dir.device_pack();
    const dense::ds::Device facts = dense::ds::device_facts(device());
    std::size_t uploaded = 0, bytes = 0;
    for (const ttiom::PackTensor& t : pack.tensors()) {
        CAPTURE(t.name);
        if (const auto layer = dense::pack_layer(t.name)) {
            const bool want = (layer->first == 0 || layer->first == 3) && !layer->second.starts_with("ple.");
            if (want) {
                CHECK_NOTHROW((void)w.at(layer->first, layer->second));
                ++uploaded;
                bytes += t.bytes.size;
            } else {
                CHECK_THROWS_AS((void)w.at(layer->first, layer->second), std::out_of_range);
            }
        } else if (t.name.starts_with("hyper_connection_mixer.")) {
            CHECK_NOTHROW((void)w.top(t.name));
            ++uploaded;
            bytes += t.bytes.size;
        } else if (t.name == "lm_head.weight") {
            const auto table = qwen4::dram_sharded_table(ttiom::to_data_type(t.format));
            const dense::ds::Entry* e = dense::ds::entry(table, t.name);
            REQUIRE(e != nullptr);
            const dense::ds::Plan p = dense::ds::plan(*e, t.shape[1], t.shape[2], facts, ttiom::to_data_type(t.format));
            const auto chunks = w.top_chunks(t.name);
            REQUIRE(chunks.size() == e->chunks);
            for (const ttnn::Tensor& c : chunks) {
                CHECK(c.dtype() == ttiom::to_data_type(t.format));
                CHECK(c.memory_config().memory_layout() == tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED);
                CHECK(c.memory_config().buffer_type() == tt::tt_metal::BufferType::DRAM);
                CHECK(c.logical_shape()[-1] == p.chunk_tiles * 32);
            }
            ++uploaded;
            bytes += t.bytes.size / p.n_tiles * (std::size_t{p.chunk_tiles} * p.chunks);  // ds pads N
        } else {
            CHECK(t.name == "embed.weight");
            CHECK_THROWS_AS((void)w.top(t.name), std::out_of_range);
        }
    }
    CHECK(w.size() == uploaded);
    CHECK(w.has_layer(0));
    CHECK(w.has_layer(3));
    CHECK_FALSE(w.has_layer(kMissingLayer));
    CHECK(w.has_top());
    CAPTURE(bytes);
    CHECK(std::abs(static_cast<double>(g.report.weights) - static_cast<double>(bytes)) <= bytes * 0.001);
}

TEST_CASE("SessionState: no part, no bytes; KV I/O throws naming KV-POLICY") {
    qwen4::SessionState& s = gr().recipe->session_state();
    CHECK(&gr().recipe->state() == &s);
    CHECK(s.bytes_per_session() == 0);
    CHECK(gr().report.kv == 0);
    s.reset(0);
    s.begin_call(0, 0, 1);
    s.end_call(0);
    std::vector<std::byte> buf(16);
    const std::string id = "007-QWEN4-35B/QWEN-STACK/KV-POLICY";
    CHECK(logic_error_of([&] { s.read_rows(0, 0, 1, buf); }).find(id) != std::string::npos);
    CHECK(logic_error_of([&] { s.write_rows(0, 0, 1, buf); }).find(id) != std::string::npos);
    CHECK(logic_error_of([&] { s.read_point(0, 1, buf, 0); }).find(id) != std::string::npos);
    CHECK(logic_error_of([&] { s.restore(0, 1, 1, buf, 0); }).find(id) != std::string::npos);
}

TEST_CASE("slots: each placeholder throws naming its stage and owner; set_slot by name") {
    Shape s(32);
    qwen4::Slots& slots = s.qwen().slots();
    const std::vector<std::pair<std::string, qwen4::Stage*>> stages{
        {"gdn", slots.gdn.get()},
        {"qsa", slots.qsa.get()},
        {"ffn_combine", slots.ffn_combine.get()},
        {"shared_expert", slots.shared_expert.get()},
        {"gr_read_attn", slots.gr_read_attn.get()},
        {"gr_write_attn", slots.gr_write_attn.get()},
        {"gr_read_ffn", slots.gr_read_ffn.get()},
        {"gr_write_ffn", slots.gr_write_ffn.get()},
        {"final_mix", slots.final_mix.get()}};
    const auto owner = [](std::string_view name) -> std::string {
        if (name == "gdn") {
            return "GDN";
        }
        if (name == "qsa") {
            return "QSA";
        }
        if (name == "ffn_combine" || name == "shared_expert") {
            return "MOE";
        }
        return name == "final_mix" ? "GR/HEAD" : "GR/STAGES";
    };
    for (const auto& [name, stage] : stages) {
        CAPTURE(name);
        CHECK(logic_error_of([&] { stage->run(0); }) == missing(name, owner(name)));
    }
    CHECK(logic_error_of([&] { slots.engram->run(1, s.qwen().e0()); }) == missing("engram", "ENGRAM"));
    dense::RouterStage& router = s.program->router(0);
    CHECK(logic_error_of([&] { router.run(0); }) == missing("router", "MOE"));
    CHECK(logic_error_of([&] { router.pick(0, {}, 0, {}, {}, {}, {}); }) == missing("router", "MOE"));
    dense::HeadStage& head = s.program->head();
    const std::vector<std::int32_t> tokens{1};
    const dense::Step step{
        .mode = dense::Mode::Decode, .tokens = tokens, .start_pos = 0, .logits = dense::Logits::Last};
    CHECK(logic_error_of([&] { head.run(39); }) == missing("head", "GR/HEAD"));
    CHECK(logic_error_of([&] { (void)head.logits(step); }) == missing("head", "GR/HEAD"));
    CHECK(logic_error_of([&] { head.sample({}, dense::SampleReads{}, {}); }) == missing("head", "GR/HEAD"));
    CHECK(logic_error_of([&] { head.warm(); }) == missing("head", "GR/HEAD"));
    // Every segment throws until the siblings merge (segment_a, b and h need SegmentHooks: the Runtime's).

    // set_slot: by name and interface.
    struct Probe final : qwen4::Stage {
        int runs = 0;
        void run(int) override { ++runs; }
    };
    auto probe = std::make_unique<Probe>();
    Probe* p = probe.get();
    qwen4::testing::set_slot(s.qwen(), "gr_read_attn", std::move(probe));
    slots.gr_read_attn->run(0);
    CHECK(p->runs == 1);
    CHECK_THROWS_WITH_AS(
        qwen4::testing::set_slot(s.qwen(), "nope", std::make_unique<Probe>()),
        "qwen4 testing: no slot nope",
        std::invalid_argument);
    CHECK_THROWS_WITH_AS(
        qwen4::testing::set_slot(s.qwen(), "head", std::make_unique<Probe>()),
        "qwen4 testing: slot head is not a Stage slot",
        std::invalid_argument);
}

TEST_CASE("tables at R 32: positions and the head row of a v1 step and of 3 Sessions; unchanged bytes write nothing") {
    Shape s(32);
    const std::vector<std::int32_t> five(5, 7);
    const dense::Step v1{.mode = dense::Mode::Decode, .tokens = five, .start_pos = 100, .logits = dense::Logits::Last};
    s.program->tables({&v1, 1});
    CHECK(s.program->head_row() == 4);
    CHECK(s.program->write_tables(0) == 2);
    check_tables(s, 0, iota(100, 5));

    const std::vector<std::int32_t> six(6, 7), sessions{0, 0, 1, 1, 2, 2};
    const std::vector<std::int64_t> positions{10, 11, 0, 1, 500, 501};
    const std::vector<dense::Mode> modes(6, dense::Mode::Decode);
    const dense::Step rows{
        .mode = dense::Mode::Decode,
        .tokens = six,
        .start_pos = 10,
        .logits = dense::Logits::All,
        .sessions = sessions,
        .positions = positions,
        .modes = modes};
    s.program->tables({&rows, 1});
    CHECK(s.program->head_row() == 5);
    CHECK(s.program->write_tables(0) == 2);
    check_tables(s, 0, {10, 11, 0, 1, 500, 501});

    // The same step again: no table written, nothing allocated.
    ttiom::test::dense::expect_no_allocation(device(), [&] {
        s.program->tables({&rows, 1});
        CHECK(s.program->write_tables(0) == 0);
    });
    // The capture's step of 0 rows: no head row.
    const dense::Step none{.mode = dense::Mode::Decode, .tokens = {}, .start_pos = 0, .logits = dense::Logits::None};
    s.program->tables({&none, 1});
    CHECK(s.program->head_row() == 32);
}

TEST_CASE("tables at R 512: a 300-row chunk and a 2-chunk sweep") {
    Shape s(512);
    const std::vector<std::int32_t> tokens(512, 7);
    const dense::Step chunk{
        .mode = dense::Mode::Prefill,
        .tokens = std::span(tokens).first(300),
        .start_pos = 0,
        .logits = dense::Logits::Last};
    s.program->tables({&chunk, 1});
    CHECK(s.program->head_row() == 299);
    CHECK(s.program->write_tables(0) == 2);
    check_tables(s, 0, iota(0, 300));

    const std::vector<dense::Step> sweep{
        {.mode = dense::Mode::Prefill, .tokens = tokens, .start_pos = 0, .logits = dense::Logits::None},
        {.mode = dense::Mode::Prefill,
         .tokens = std::span(tokens).first(100),
         .start_pos = 512,
         .logits = dense::Logits::Last}};
    s.program->tables(sweep);
    CHECK(s.program->head_row() == 99);
    CHECK(s.program->write_tables(0) == 2);
    check_tables(s, 0, iota(0, 512));
    CHECK(s.program->write_tables(1) == 2);
    check_tables(s, 1, iota(512, 100));
    ttiom::test::dense::expect_no_allocation(device(), [&] {
        s.program->tables(sweep);
        CHECK(s.program->write_tables(0) == 2);  // the tables hold chunk 1's
        CHECK(s.program->write_tables(1) == 2);
        CHECK(s.program->write_tables(1) == 0);
    });
}

TEST_CASE("chunk sets: bind_chunk switches mid, ffn_x, ffn_x32 and ffn_post") {
    Shape s(512);
    qwen4::Buffers& b = s.qwen().buffers();
    const auto addresses = [&] {
        return std::vector<std::uint64_t>{
            b.mid.buffer()->address(),
            b.ffn_x.buffer()->address(),
            b.ffn_x32.buffer()->address(),
            b.ffn_post.buffer()->address()};
    };
    const std::uint64_t streams = b.streams.buffer()->address();
    const std::vector<std::uint64_t> set0 = addresses();
    s.program->add_chunk_sets(1);
    CHECK(s.program->chunk_sets() == 2);
    s.program->bind_chunk(1);
    const std::vector<std::uint64_t> set1 = addresses();
    for (std::size_t i = 0; i < set0.size(); ++i) {
        CAPTURE(i);
        CHECK(set1[i] != set0[i]);
    }
    CHECK(b.streams.buffer()->address() == streams);
    s.program->bind_chunk(0);
    CHECK(addresses() == set0);
    CHECK_THROWS_AS(s.program->bind_chunk(2), std::out_of_range);
}

TEST_CASE("StageEnv: a weight of a layer RecipeOptions left out is a logic_error naming the layer") {
    Shape s(32);
    const qwen4::StageEnv& env = s.qwen().env();
    const std::string name = "attn_hyper_connection.hc_norm.weight";
    CHECK_NOTHROW((void)env.weight(0, name));
    CHECK_NOTHROW((void)env.weight(3, name));
    CHECK(logic_error_of([&] { (void)env.weight(kMissingLayer, name); }).find("layer 1") != std::string::npos);
    CHECK_NOTHROW((void)env.top("hyper_connection_mixer.hc_norm.weight"));
    const ttiom::PackTensor* head = gr().dir.device_pack().find("lm_head.weight");
    REQUIRE(head != nullptr);
    CHECK(env.top_chunks("lm_head.weight").size() == qwen4::head_chunks(ttiom::to_data_type(head->format)));
}
