// SPDX-License-Identifier: Apache-2.0

// Qwen's recipe and program skeleton (GR/SKELETON; src/models/qwen4/dense/) on $TTIOM_QWEN4_MODEL_DIR: a Recipe of
// layers {0, 3} (one GDN, one QSA layer) and the top, loaded once; its weights and memory report, the empty
// SessionState, every slot's placeholder, GR's step tables at R 32 and 512, the chunk sets and StageEnv's weight
// check. GR's stages: test_gr_stages.cpp; the final mix and head: test_gr_head.cpp.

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
#include "dense/weights.hpp"
#include "device_fixture.hpp"
#include "models/qwen4/dense/dram_sharded_table.hpp"
#include "models/qwen4/dense/gdn_state.hpp"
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

// The recipe of layers {0, 3} and the top, loaded once with no Engram layers, 3 state sets (the R 32 tables case's
// Sessions); released before the device closes.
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
        s->config.sessions = 3;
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
    const auto table = qwen4::dram_sharded_table(ttnn::DataType::BFLOAT8_B);
    // A table weight's bytes as loaded: N padded to the plan's (one chunk); it is width-sharded in DRAM.
    const auto loaded_bytes = [&](const ttiom::PackTensor& t, std::string_view key, const ttnn::Tensor& d) {
        const dense::ds::Entry* e = dense::ds::entry(table, key);
        if (e == nullptr) {
            CHECK_FALSE(d.memory_config().is_sharded());
            return std::size_t{t.bytes.size};
        }
        const dense::ds::Plan p = dense::ds::plan(*e, t.shape[1], t.shape[2], facts, ttiom::to_data_type(t.format));
        CHECK(d.memory_config().memory_layout() == tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED);
        CHECK(d.memory_config().buffer_type() == tt::tt_metal::BufferType::DRAM);
        CHECK(d.logical_shape()[-1] == p.chunk_tiles * 32);
        return std::size_t{t.bytes.size} / p.n_tiles * (std::size_t{p.chunk_tiles} * p.chunks);
    };
    std::size_t sharded = 0;
    for (const ttiom::PackTensor& t : pack.tensors()) {
        CAPTURE(t.name);
        if (const auto layer = dense::pack_layer(t.name)) {
            const bool want = (layer->first == 0 || layer->first == 3) && !layer->second.starts_with("ple.");
            if (want) {
                REQUIRE_NOTHROW((void)w.at(layer->first, layer->second));
                ++uploaded;
                bytes += loaded_bytes(t, layer->second, w.at(layer->first, layer->second));
                sharded += dense::ds::entry(table, layer->second) != nullptr ? 1 : 0;
            } else {
                CHECK_THROWS_AS((void)w.at(layer->first, layer->second), std::out_of_range);
            }
        } else if (t.name.starts_with("hyper_connection_mixer.")) {
            REQUIRE_NOTHROW((void)w.top(t.name));
            ++uploaded;
            bytes += loaded_bytes(t, t.name, w.top(t.name));
            sharded += dense::ds::entry(table, t.name) != nullptr ? 1 : 0;
        } else if (t.name == "lm_head.weight") {
            const auto head = qwen4::dram_sharded_table(ttiom::to_data_type(t.format));
            const dense::ds::Entry* e = dense::ds::entry(head, t.name);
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
    // Layer 0 (GDN): GR down ×2, out_proj, in_proj_z, the Shared Expert's 3; layer 3 (QSA): GR down ×2, o, k, v, the
    // indexer, the Shared Expert's 3; the mixer's down. Every table Entry but lm_head.
    CHECK(sharded == 7 + 9 + 1);
    CHECK(w.has_layer(0));
    CHECK(w.has_layer(3));
    CHECK_FALSE(w.has_layer(kMissingLayer));
    CHECK(w.has_top());
    CAPTURE(bytes);
    CHECK(std::abs(static_cast<double>(g.report.weights) - static_cast<double>(bytes)) <= bytes * 0.001);
}

TEST_CASE("SessionState: the GDN and QSA parts; without the Engram, KV I/O throws naming it") {
    qwen4::SessionState& s = gr().recipe->session_state();
    CHECK(&gr().recipe->state() == &s);
    // Layer 0 is GDN: GdnState of all 30 layers; layer 3 is QSA: QsaState of all 10 at the fixture's C 131,072 and the
    // key's default bfp8_b (QSA/STATE's host bytes form); no Engram.
    constexpr std::size_t kQsaBytes = 1'470'643'200;
    CHECK(s.gdn != nullptr);
    CHECK(s.engram == nullptr);
    REQUIRE(s.qsa != nullptr);
    CHECK(s.qsa->bytes_per_session() == kQsaBytes);
    CHECK(s.bytes_per_session() == qwen4::GdnState::kBytesPerSet + kQsaBytes);
    // The sets' bytes plus GDN's reset sources (2.3 MB allocated) and, at 3 sets, each GDN layer's 9 conv rows rounded
    // up to two rows in each of the 8 DRAM banks (30 × 7 rows of 32 KiB): 9,290,240 B over 3 × kBytesPerSet
    // (2026-12-09); QSA adds its shared pooled pad rows and its tails' bank rounding.
    const auto sets = static_cast<std::size_t>(gr().config.sessions);
    const std::size_t per_set = qwen4::GdnState::kBytesPerSet + kQsaBytes;
    MESSAGE("load report kv: " << gr().report.kv << " B");
    CHECK(gr().report.kv >= per_set * sets);
    CHECK(gr().report.kv <= (per_set * sets) + (std::size_t{10} << 20));
    s.reset(0);
    s.begin_call(0, 0, 1);
    s.end_call(0);
    s.warm();  // partial parts: nothing built, no error
    std::vector<std::byte> buf(16);
    // KV-POLICY's KV I/O needs all three parts; this recipe loads no Engram hook (std::logic_error naming it).
    const std::string id = "no Engram hook";
    CHECK(logic_error_of([&] { s.read_rows(0, 0, 1, buf); }).find(id) != std::string::npos);
    CHECK(logic_error_of([&] { s.write_rows(0, 0, 1, buf); }).find(id) != std::string::npos);
    CHECK(logic_error_of([&] { s.read_point(0, 1, buf, 0); }).find(id) != std::string::npos);
    CHECK(logic_error_of([&] { s.restore(0, 1, 1, buf, 0); }).find(id) != std::string::npos);
}

TEST_CASE("slots: every slot built, each refusing a layer it cannot run; set_slot by name") {
    Shape s(32);
    qwen4::Slots& slots = s.qwen().slots();
    // QSA/STAGE built the qsa stage in both shapes (test_qsa_stage.cpp); a GDN layer is refused naming it.
    CHECK(logic_error_of([&] { slots.qsa->run(0); }) == "qwen4 qsa: layer 0 is not a QSA layer");
    // GDN/ROWS32 and GDN/CHUNK built the gdn stage in both shapes (test_gdn_stage.cpp).
    // ENGRAM/STAGE built the engram slot: without the Engram loaded (this recipe's) its run throws naming the cause.
    CHECK(logic_error_of([&] { slots.engram->run(1, s.qwen().e0()); }).find("loaded no Engram") != std::string::npos);
    // MOE/STAGES built router, shared_expert and ffn_combine (test_moe_stages.cpp); GR/HEAD built final_mix and
    // head (test_gr_head.cpp).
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
    CHECK(s.qwen().env().tables.contains("gdn.parts"));
    CHECK(s.qwen().env().tables.contains("qsa.positions"));
    // positions, head_row, the GDN stage's gdn.parts and the QSA stage's 12 qsa.* tables but qsa.kv_start (0 at set 0,
    // as the fresh table).
    CHECK(s.program->write_tables(0) == 3 + 11);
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
    CHECK(s.program->write_tables(0) == 3 + 11);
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
    // positions, head_row, the GDN stage's gdn.mask, gdn.history_in (set 0's rows) and gdn.history_out, and the QSA
    // stage's 12 qsa.* tables but qsa.kv_start (0 at set 0).
    CHECK(s.program->write_tables(0) == 5 + 11);
    check_tables(s, 0, iota(0, 300));

    const std::vector<dense::Step> sweep{
        {.mode = dense::Mode::Prefill, .tokens = tokens, .start_pos = 0, .logits = dense::Logits::None},
        {.mode = dense::Mode::Prefill,
         .tokens = std::span(tokens).first(100),
         .start_pos = 512,
         .logits = dense::Logits::Last}};
    s.program->tables(sweep);
    CHECK(s.program->head_row() == 99);
    // Each chunk: positions, head_row, gdn.mask and gdn.history_out (by n); gdn.history_in stays set 0's. And 9 of the
    // 12 qsa.* tables: qsa.kv_start stays 0, and no chunk ending at 300, 512 or 612 reads or leaves a tail
    // (qsa.pool_from_tails and qsa.tail_rows stay all skip_row).
    CHECK(s.program->write_tables(0) == 4 + 9);
    check_tables(s, 0, iota(0, 512));
    CHECK(s.program->write_tables(1) == 4 + 9);
    check_tables(s, 1, iota(512, 100));
    ttiom::test::dense::expect_no_allocation(device(), [&] {
        s.program->tables(sweep);
        CHECK(s.program->write_tables(0) == 4 + 9);  // the tables hold chunk 1's
        CHECK(s.program->write_tables(1) == 4 + 9);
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
