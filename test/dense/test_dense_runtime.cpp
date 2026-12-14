// SPDX-License-Identifier: Apache-2.0

// RUNTIME on the device, on the real Model Directory, with identity stages: the uploads, the memory report,
// the hook contract, padding, rejected steps and reset, the point sink and no allocation inside a step.
// Expected values come from the Pack (bytes, checksums, sizes), docs/architecture.md § 4.2 and the Spec's
// call order, never from the code under test. The cases share one LayerStack (context 4,096, chunk 2,048,
// the weights of layers 0, 2, 20 and 24, head and norm); the last case replaces it with a 131,072 one.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/buffer_types.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

#include "dense/dram_sharded.hpp"
#include "dense/tilize.hpp"
#include "models/deepseek/dense/kv_write.hpp"
#include "models/deepseek/dense/layer_table.hpp"
#include "dense/memory_report.hpp"
#include "dense/runtime.hpp"
#include "dense/compute_config.hpp"
#include "models/deepseek/dense/step_tables.hpp"
#include "dense/tensor_helpers.hpp"
#include "models/deepseek/dense/testing.hpp"
#include "models/deepseek/dense/upload_rule.hpp"
#include "dense/weights.hpp"
#include "device_fixture.hpp"
#include "test_paths.hpp"
#include "ttiom/dense/stage.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/loader/io.hpp"
#include "models/deepseek/dense/dram_sharded_table.hpp"

using ttiom::GgufSet;
using ttiom::ShardTensor;
using ttiom::dense::Config;
using ttiom::dense::Context;
using ttiom::dense::EngramHook;
using ttiom::dense::GgufTensorRule;
using ttiom::dense::LayerStack;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::MoeDeviceInput;
using ttiom::dense::MoeHook;
using ttiom::dense::MoeInput;
using ttiom::dense::Orientation;
using ttiom::dense::PointMap;
using ttiom::dense::PointSink;
using ttiom::dense::Step;
using ttiom::test::dense::before_device_close;
using ttiom::test::dense::device;
namespace testing = ttiom::models::deepseek::testing;

namespace {

constexpr int kLayers = 40;
constexpr int kDim = 5120;
constexpr int kVocab = 129'280;
const std::vector<int> kWeightLayers{0, 2, 20, 24};
const std::set<int> kEngramLayers{1, 14};  // the config's engram_layer_ids

// $TTIOM_MODEL, opened once, or exit 77 (ctest's skip) if it does not exist.
const GgufSet& model_gguf() {
    static const GgufSet gguf = [] {
        const auto path = ttiom::test::require_path("TTIOM_MODEL");
        if (!std::filesystem::exists(path)) {
            std::cerr << "skipped: no " << path.string() << "; set TTIOM_MODEL to a portable GGUF model\n";
            std::exit(77);
        }
        return GgufSet(path);
    }();
    return gguf;
}

int model_o_groups() {
    static const int g = ttiom::models::deepseek::ModelArgs::from_gguf(model_gguf().metadata()).o_groups;
    return g;
}

ShardTensor gguf_tensor(std::string_view name) {
    const auto st = model_gguf().find(name);
    REQUIRE_MESSAGE(st.has_value(), name);
    return *st;
}

// The device buffer's pages, read back raw.
std::vector<std::byte> raw(const ttnn::Tensor& t) {
    std::vector<std::byte> bytes(t.tensor_spec().compute_packed_buffer_size_bytes());
    ttnn::copy_to_host(t.device()->mesh_command_queue(0), t, bytes.data());
    return bytes;
}

// Logical device shape for a GGUF tensor uploaded under `rule`.
ttnn::Shape expected_shape(const ttiom::gguf::TensorInfo& info, const GgufTensorRule& rule) {
    if (rule.orientation == Orientation::nk) {
        const auto r = static_cast<std::uint32_t>(info.ne.size() == 1 ? 1U : info.ne[1]);
        const auto c = static_cast<std::uint32_t>(info.ne[0]);
        return ttnn::Shape({r, c});
    }
    const auto k = static_cast<std::uint32_t>(info.ne[0]);
    const auto n = static_cast<std::uint32_t>(info.ne[1]);
    if (rule.groups > 1) {
        return ttnn::Shape({static_cast<std::uint32_t>(rule.groups), k, n / static_cast<std::uint32_t>(rule.groups)});
    }
    return ttnn::Shape({k, n});
}

std::vector<std::byte> expected_tilized(const ShardTensor& st, const GgufTensorRule& rule) {
    ttiom::io::AlignedBuffer io_buf;
    const auto src = model_gguf().read({.file = st.shard, .offset = st.info->offset, .size = st.info->size}, io_buf);
    std::vector<std::byte> out;
    if (rule.orientation == Orientation::nk) {
        const auto r = static_cast<std::uint32_t>(st.info->ne.size() == 1 ? 1U : st.info->ne[1]);
        const auto c = static_cast<std::uint32_t>(st.info->ne[0]);
        if (st.info->type == ttiom::gguf::Type::BF16) {
            ttiom::dense::tilize_nk_bf16(src, r, c, out);
        } else if (rule.dtype == ttnn::DataType::BFLOAT16) {
            ttiom::dense::tilize_nk_f32_to_bf16(src, r, c, out);
        } else {
            ttiom::dense::tilize_nk_f32(src, r, c, out);
        }
    } else {
        const auto k = static_cast<std::uint32_t>(st.info->ne[0]);
        const auto n = static_cast<std::uint32_t>(st.info->ne[1]);
        if (rule.groups > 1) {
            ttiom::dense::tilize_wo_a_bf16(src, k, n, static_cast<std::uint32_t>(rule.groups), out);
        } else if (st.info->type == ttiom::gguf::Type::BF16) {
            ttiom::dense::tilize_kn_bf16(src, k, n, n, out);
        } else {
            ttiom::dense::tilize_kn_f32(src, k, n, out);
        }
    }
    return out;
}

// `pages` false: the tensor's dtype, layout, shape and placement only, no readback (the default upload case reads back
// one tensor of each kind; device_dense_runtime_pages every one).
void check_upload(const ShardTensor& st, const GgufTensorRule& rule, const ttnn::Tensor& d, bool pages = true) {
    CAPTURE(rule.internal_name);
    CHECK(d.dtype() == rule.dtype);
    CHECK(d.layout() == ttnn::Layout::TILE);
    CHECK(d.logical_shape() == expected_shape(*st.info, rule));
    CHECK(d.memory_config().buffer_type() == tt::tt_metal::BufferType::DRAM);
    CHECK(d.memory_config().memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED);
    if (pages) {
        CHECK(raw(d) == expected_tilized(st, rule));
    }
}

// The table key of an internal name (src/dense/dram_sharded.hpp): without "layers.L.".
std::string_view table_name(std::string_view name) {
    return name.starts_with("layers.") ? name.substr(name.find('.', 7) + 1) : name;
}

// A width-sharded entry's plan for a GGUF tensor, nullopt for any other tensor.
std::optional<ttiom::dense::ds::Plan> ds_plan(const ttiom::gguf::TensorInfo& info, const GgufTensorRule& rule) {
    const ttiom::dense::ds::Entry* e =
        ttiom::dense::ds::entry(ttiom::models::deepseek::kDramShardedTable, table_name(rule.internal_name));
    if (e == nullptr || e->readers == 0) {
        return std::nullopt;
    }
    return ttiom::dense::ds::plan(
        *e,
        static_cast<std::uint32_t>(info.ne[0]),
        static_cast<std::uint32_t>(info.ne[1]),
        ttiom::dense::ds::device_facts(device()));
}

std::size_t tilized_bytes(const ttiom::gguf::TensorInfo& info, const GgufTensorRule& rule) {
    const std::size_t tile_bytes =
        rule.dtype == ttnn::DataType::BFLOAT16 ? ttiom::dense::kBf16TileBytes : ttiom::dense::kFp32TileBytes;
    const auto tiles = [](std::uint64_t d) -> std::size_t { return static_cast<std::size_t>((d + 31U) / 32U); };
    if (rule.split_bf16) {
        return 2U * tiles(info.ne[0]) * tiles(info.ne[1]) * ttiom::dense::kBf16TileBytes;
    }
    if (rule.orientation == Orientation::nk) {
        const std::uint64_t r = info.ne.size() == 1 ? 1U : info.ne[1];
        const std::uint64_t c = info.ne[0];
        return tiles(r) * tiles(c) * tile_bytes;
    }
    const std::uint64_t k = info.ne[0];
    const std::uint64_t n = info.ne[1];
    if (rule.groups > 1) {
        return static_cast<std::size_t>(rule.groups) * tiles(k) * tiles(n / static_cast<std::uint64_t>(rule.groups)) *
               tile_bytes;
    }
    return tiles(k) * tiles(n) * tile_bytes;
}

// The extra bytes of a tensor's padding to its plan's N (tile pages).
std::size_t padding_bytes(const ttiom::gguf::TensorInfo& info, const GgufTensorRule& rule) {
    const auto p = ds_plan(info, rule);
    if (!p) {
        return 0;
    }
    const std::size_t extra_cols = (std::size_t{p->chunk_tiles} * p->chunks) - p->n_tiles;
    return extra_cols * p->k_tiles * ttiom::dense::kBf16TileBytes;
}

// A loaded weight of DeepSeek's table (`kDramShardedTable`): sharded as ds plans it, its logical pages the tilized
// payload's (a padded or chunked one's the payload's tile columns, zero past N). Other tensors: check_upload.
void check_weight(
    const ShardTensor& st, const GgufTensorRule& rule, std::span<const ttnn::Tensor> chunks, bool pages = true) {
    CAPTURE(rule.internal_name);
    const ttiom::dense::ds::Entry* e =
        ttiom::dense::ds::entry(ttiom::models::deepseek::kDramShardedTable, table_name(rule.internal_name));
    if (e == nullptr) {
        REQUIRE(chunks.size() == 1);
        check_upload(st, rule, chunks.front(), pages);
        return;
    }
    if (e->readers == 0) {  // batched: one group per bank
        REQUIRE(chunks.size() == 1);
        const ttnn::Tensor& d = chunks.front();
        const auto k = static_cast<std::uint32_t>(st.info->ne[0]);
        const auto n = static_cast<std::uint32_t>(st.info->ne[1]);
        const auto g = static_cast<std::uint32_t>(rule.groups);
        CHECK(d.logical_shape() == expected_shape(*st.info, rule));
        CHECK(
            d.memory_config() ==
            ttiom::dense::ds::batched_weight_memory_config(
                ttiom::dense::ds::plan_batched(g, k, n / g, ttiom::dense::ds::device_facts(device())), device()));
        if (pages) {
            CHECK(raw(d) == expected_tilized(st, rule));
        }
        return;
    }
    const auto plan = ds_plan(*st.info, rule);
    REQUIRE(plan.has_value());
    const ttiom::dense::ds::Plan p = *plan;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
    REQUIRE(chunks.size() == p.chunks);
    const std::size_t page = ttiom::dense::kBf16TileBytes;
    const auto k = static_cast<std::uint32_t>(st.info->ne[0]);
    std::vector<std::byte> payload(std::size_t{p.k_tiles} * p.n_tiles * page);
    for (std::uint32_t c = 0; c < p.chunks; ++c) {
        CAPTURE(c);
        const ttnn::Tensor& d = chunks[c];
        CHECK(d.dtype() == rule.dtype);
        CHECK(d.logical_shape() == ttnn::Shape({k, p.chunk_tiles * 32}));
        CHECK(d.memory_config() == ttiom::dense::ds::weight_memory_config(p, device()));
        if (!pages) {
            continue;
        }
        const auto got = raw(d);
        REQUIRE(got.size() == std::size_t{p.k_tiles} * p.chunk_tiles * page);
        const std::uint32_t first = c * p.chunk_tiles;
        const std::uint32_t copied = first >= p.n_tiles ? 0 : std::min(p.chunk_tiles, p.n_tiles - first);
        bool padding_zero = true;
        for (std::uint32_t r = 0; r < p.k_tiles; ++r) {
            const std::byte* row = got.data() + (std::size_t{r} * p.chunk_tiles * page);
            std::memcpy(
                payload.data() + ((std::size_t{r} * p.n_tiles + first) * page), row, std::size_t{copied} * page);
            padding_zero = padding_zero && std::all_of(
                                               row + (std::size_t{copied} * page),
                                               row + (std::size_t{p.chunk_tiles} * page),
                                               [](std::byte b) { return b == std::byte{0}; });
        }
        CHECK(padding_zero);
    }
    if (pages) {
        CHECK(payload == expected_tilized(st, rule));
    }
}

// hc_*_fn's halves (docs/architecture.md § 3.9): bf16 TILE of the stored shape, their pages split_bf16 of the
// tilized fp32 values, element for element. `pages` false: dtype, layout and shape only.
void check_split_upload(
    const ShardTensor& st,
    const GgufTensorRule& rule,
    const ttnn::Tensor& hi,
    const ttnn::Tensor& lo,
    bool pages = true) {
    CAPTURE(rule.internal_name);
    const ttnn::Shape shape = expected_shape(*st.info, rule);
    if (!pages) {
        for (const ttnn::Tensor* d : {&hi, &lo}) {
            CHECK(d->dtype() == ttnn::DataType::BFLOAT16);
            CHECK(d->layout() == ttnn::Layout::TILE);
            CHECK(d->logical_shape() == shape);
        }
        return;
    }
    ttiom::io::AlignedBuffer io_buf;
    const auto src = model_gguf().read({.file = st.shard, .offset = st.info->offset, .size = st.info->size}, io_buf);
    std::vector<std::byte> want_hi, want_lo;
    ttiom::dense::tilize_kn_f32_split_bf16(
        src, static_cast<std::uint32_t>(st.info->ne[0]), static_cast<std::uint32_t>(st.info->ne[1]), want_hi, want_lo);
    for (const auto& [d, want] : {std::pair{&hi, &want_hi}, std::pair{&lo, &want_lo}}) {
        CHECK(d->dtype() == ttnn::DataType::BFLOAT16);
        CHECK(d->layout() == ttnn::Layout::TILE);
        CHECK(d->logical_shape() == shape);
        CHECK(raw(*d) == *want);
    }
}

bool layer_selected(const GgufTensorRule& rule, const std::vector<int>& layers) {
    if (rule.layer < 0) {
        return true;
    }
    if (layers.empty()) {
        return true;
    }
    return std::find(layers.begin(), layers.end(), rule.layer) != layers.end();
}

// Expected embeddings come from token_embd.weight in GgufSet, one O_DIRECT read of a row (10 KiB) by offset,
// never from the engine's table. Each distinct row is cached per process.
std::vector<std::byte> embedding_rows(std::span<const std::int32_t> tokens) {
    static std::unordered_map<std::int32_t, std::vector<std::byte>> read_rows;
    const ShardTensor embed = gguf_tensor("token_embd.weight");
    const std::size_t row = std::size_t{kDim} * 2;
    std::vector<std::byte> out(tokens.size() * row);
    ttiom::io::AlignedBuffer buf;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        auto [it, missed] = read_rows.try_emplace(tokens[i]);
        if (missed) {
            const auto bytes = model_gguf().read(
                {.file = embed.shard, .offset = embed.info->offset + (tokens[i] * row), .size = row}, buf);
            it->second.assign(bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>(row));
        }
        std::memcpy(out.data() + (i * row), it->second.data(), row);
    }
    return out;
}

// Pseudo-random tokens from a pool of 257 distinct ids, rows 0 and kVocab - 1 included; the LCG's high bits pick
// the id (its low bits have short periods).
std::vector<std::int32_t> tokens(int rows, std::uint32_t seed) {
    constexpr std::uint32_t kPool = 257;
    std::vector<std::int32_t> t(rows);
    std::uint32_t s = seed;
    for (auto& v : t) {
        s = (s * 1'664'525U) + 1'013'904'223U;
        const std::uint32_t j = (s >> 16) % kPool;
        v = static_cast<std::int32_t>(j * std::uint32_t{kVocab - 1} / (kPool - 1));
    }
    return t;
}

void check_role(const ttnn::Tensor& t, int R, std::uint32_t width, ttnn::DataType dtype, ttnn::Layout layout) {
    CHECK(t.logical_shape() == ttnn::Shape({1, 1, static_cast<std::uint32_t>(R), width}));
    CHECK(t.dtype() == dtype);
    CHECK(t.layout() == layout);
}

// Both hooks write into one call list, so the order across them shows.
struct Recorder {
    std::vector<std::string> calls;
    // What the next step's hook calls must see; R 0: open's, whose shapes are recorded in open_R.
    int R = 0, rows = 0;
    std::vector<std::byte> x;  // the bf16 rows x_host() must equal; empty: all zeros
    std::vector<int> open_R;   // the device phases' shapes during open, each run once
    void add(const std::string& name, int layer = -1) {
        calls.push_back(layer < 0 ? name : name + " " + std::to_string(layer));
    }
    // The R a device phase's tensor t must have.
    int shape(const ttnn::Tensor& t) { return shape(static_cast<int>(t.logical_shape()[2])); }
    // The R a device phase given R = r must have.
    int shape(int r) {
        if (R != 0) {
            return R;
        }
        if (open_R.empty() || open_R.back() != r) {
            open_R.push_back(r);
        }
        return r;
    }
};

class RecordingMoeHook : public MoeHook {
public:
    explicit RecordingMoeHook(Recorder& r) : r_(r) {}

    void prepare(const Context& ctx) override {
        r_.add("moe.prepare");
        allocated_at_prepare = ttiom::dense::allocated_bytes(ctx.device);
    }
    void begin(const Step&) override { r_.add("moe.begin"); }
    void end(const Step&) override { r_.add("moe.end"); }

    int route(const MoeInput& in) override {
        r_.add("moe.route", in.layer);
        CAPTURE(in.layer);
        CHECK(in.rows == r_.rows);
        CHECK(in.step.tokens.size() == static_cast<std::size_t>(r_.rows));
        CHECK(in.k == 6);
        REQUIRE(in.picks.size() == static_cast<std::size_t>(in.rows) * 6);
        REQUIRE(in.weights.size() == in.picks.size());
        bool picks = true, weights = true;
        for (std::size_t i = 0; i < in.picks.size(); ++i) {
            picks = picks && in.picks[i] == static_cast<std::int32_t>(i % 6);
            weights = weights && in.weights[i] == 0.25f;
        }
        CHECK(picks);
        CHECK(weights);
        check_x(in);
        return 0;
    }

    void hot(const MoeDeviceInput& in) override {
        r_.add("moe.hot", in.layer);
        check_role(in.x, r_.shape(in.x), kDim, ttnn::DataType::BFLOAT16, ttnn::Layout::TILE);
    }

    void cold(const MoeInput& in) override {
        r_.add("moe.cold", in.layer);
        check_x(in);
    }

    void combine(const MoeDeviceInput& in, ttnn::Tensor& out) override {
        r_.add("moe.combine", in.layer);
        const int R = r_.shape(out);
        check_role(in.x, R, kDim, ttnn::DataType::BFLOAT16, ttnn::Layout::TILE);
        check_role(out, R, kDim, ttnn::DataType::FLOAT32, ttnn::Layout::TILE);
    }

    std::size_t allocated_at_prepare = 0;

private:
    void check_x(const MoeInput& in) {
        const auto x = in.x_host();
        REQUIRE(x.size() == static_cast<std::size_t>(in.rows) * kDim);
        const auto* bytes = reinterpret_cast<const std::byte*>(x.data());
        if (r_.x.empty()) {
            CHECK(std::all_of(bytes, bytes + x.size_bytes(), [](std::byte b) { return b == std::byte{0}; }));
        } else {
            REQUIRE(r_.x.size() == x.size_bytes());
            CHECK(std::memcmp(bytes, r_.x.data(), x.size_bytes()) == 0);
        }
    }

    Recorder& r_;
};

constexpr std::size_t kEngramPrepareBytes = std::size_t{4} << 20;

class RecordingEngramHook : public EngramHook {
public:
    explicit RecordingEngramHook(Recorder& r) : r_(r) {}

    void prepare(const Context& ctx) override {
        r_.add("engram.prepare");
        context = std::make_unique<Context>(ctx);
        allocated_at_prepare = ttiom::dense::allocated_bytes(ctx.device);
        buffer = ttnn::zeros(  // 1,024 × 1,024 fp32: 4 MiB
            ttnn::Shape({1024, 1024}),
            ttnn::DataType::FLOAT32,
            ttnn::Layout::TILE,
            std::ref(ctx.device),
            tt::tt_metal::MemoryConfig{});
    }
    void begin(const Step&) override { r_.add("engram.begin"); }
    void end(const Step&) override { r_.add("engram.end"); }
    void upload(const Step&, int layer) override { r_.add("engram.upload", layer); }
    // Opened with EngramChoice::none: the recipe takes the rows and adds nothing.
    const ttnn::Tensor& rows(int layer, int R) override {
        r_.add("engram.rows", layer);
        CHECK(R == r_.shape(R));
        return buffer;
    }

    std::unique_ptr<Context> context;
    std::size_t allocated_at_prepare = 0;
    ttnn::Tensor buffer;

private:
    Recorder& r_;
};

// The calls spec § Run makes for one step; with `skip_source` >= 0, a step whose full_from skips the layers past it:
// segment A of the source runs (the combine of the layer before it at its head), nothing after.
std::vector<std::string> expected_calls(bool engram, int skip_source = -1) {
    std::vector<std::string> c;
    const auto add = [&](const std::string& name, int layer = -1) {
        c.push_back(layer < 0 ? name : name + " " + std::to_string(layer));
    };
    if (engram) {
        add("engram.begin");
    }
    add("moe.begin");
    for (int L = 0; L < kLayers; ++L) {
        const bool at_engram = engram && kEngramLayers.contains(L);
        if (at_engram) {
            add("engram.upload", L);
        }
        if (L > 0) {
            add("moe.combine", L - 1);
        }
        if (at_engram) {
            add("engram.rows", L);
        }
        if (L == skip_source) {
            break;
        }
        add("moe.route", L);
        add("moe.hot", L);
        add("moe.cold", L);
    }
    if (skip_source < 0) {
        add("moe.combine", kLayers - 1);
    }
    if (engram) {
        add("engram.end");
    }
    add("moe.end");
    return c;
}

// The shared stack, its hooks and the memory report open printed.
struct Shared {
    Recorder recorder;
    RecordingMoeHook moe{recorder};
    RecordingEngramHook engram{recorder};
    std::string open_log;
    std::size_t allocated_after_open = 0;
    std::unique_ptr<LayerStack> stack;
};

std::unique_ptr<Shared> shared_state;

Shared& shared() {
    if (!shared_state) {
        (void)model_gguf();  // opens the model (or skips) before the device
        auto s = std::make_unique<Shared>();
        std::ostringstream log;
        std::streambuf* old = std::clog.rdbuf(log.rdbuf());
        try {
            s->stack = testing::open(
                device(),
                model_gguf(),
                Config{.context_length = 4'096, .chunk_tokens = 2'048, .layer_skip = true},
                s->moe,
                &s->engram,
                testing::OpenOptions{
                    .weight_layers = kWeightLayers,
                    .top_weights = true,
                    .identity_stages = true,
                    .engram = testing::EngramChoice::none});
        } catch (...) {
            std::clog.rdbuf(old);
            throw;
        }
        std::clog.rdbuf(old);
        CHECK(s->recorder.open_R == std::vector<int>{2'048, 32});  // the chunk's warm-up, then the 32-row captures
        s->allocated_after_open = ttiom::dense::allocated_bytes(device());
        s->open_log = log.str();
        std::clog << s->open_log;
        shared_state = std::move(s);
        before_device_close([] { shared_state.reset(); });  // its traces go before the device
    }
    return *shared_state;
}

// Runs one step of `rows` tokens on the shared stack, the hooks checking R, the rows and x_host().
void run_step(Shared& s, Mode mode, int rows, std::int64_t start_pos, Logits logits, std::uint32_t seed) {
    const auto t = tokens(rows, seed);
    s.recorder.R = rows <= 32 ? 32 : 2'048;
    s.recorder.rows = rows;
    s.recorder.x = embedding_rows(t);
    s.stack->run(Step{.mode = mode, .tokens = t, .start_pos = start_pos, .logits = logits});
    CHECK(s.stack->position() == start_pos + rows);
}

std::size_t allocated(tt::tt_metal::BufferType type) {
    return device().allocator()->get_statistics(type).total_allocated_bytes;
}

// The first row and the zero rows [zero_from, R) of a shape's embed_rows.
void check_embed_rows(Shared& s, int R, std::span<const std::int32_t> first, int zero_from) {
    const auto bytes = raw(testing::buffers(*s.stack, R).embed_rows);
    const std::size_t row = std::size_t{kDim} * 2;
    REQUIRE(bytes.size() == R * row);
    const auto expected = embedding_rows(first);
    CHECK(std::memcmp(bytes.data(), expected.data(), expected.size()) == 0);
    CHECK(std::all_of(bytes.begin() + static_cast<std::ptrdiff_t>(zero_from * row), bytes.end(), [](std::byte b) {
        return b == std::byte{0};
    }));
}

}  // namespace

TEST_CASE("upload_gguf_tensor writes the tilized pages unchanged: bf16 2-D, wo_a 3-D, a [1, n] fp32 row") {
    for (const char* name : {"blk.0.attn_q_a.weight", "blk.0.attn_output_a.weight", "blk.0.hc_attn_scale.weight"}) {
        const auto rule = ttiom::models::deepseek::resolve_gguf_tensor(name, model_o_groups());
        REQUIRE(rule.has_value());
        const ShardTensor st = gguf_tensor(name);
        check_upload(st, *rule, ttiom::dense::upload_gguf_tensor(device(), model_gguf(), name, *rule));
    }
}

TEST_CASE("open refuses a Config DENSE does not run") {
    Recorder recorder;
    RecordingMoeHook moe(recorder);
    for (const Config& c : {Config{.context_length = 4'096, .chunk_tokens = 48}, Config{.context_length = 0}}) {
        CHECK_THROWS_AS(
            testing::open(device(), model_gguf(), c, moe, nullptr, testing::OpenOptions{}), std::invalid_argument);
    }
}

namespace {

// Every tensor open uploads, by name, with its dtype, shape, split or chunks and placement; the pages read back of
// `every_page` (device_dense_runtime_pages) or else of the first tensor of each kind: a plain layer weight, a batched
// and a chunked one of the sharded table, an hc_*_fn split and a plain top tensor. head.weight (half the 2.7 GB) only
// by its chunks' dtype, shape and placement there: its pages take the chunked path that Engram's wkv, several chunks
// through upload_sharded, takes in full below. With the Engram's Context::upload and upload_sharded after open.
void check_open_uploads(bool every_page) {
    Shared& s = shared();
    const auto& weights = testing::weights(*s.stack);
    const auto upload_rule = ttiom::models::deepseek::gguf_upload_rule(model_o_groups());
    std::set<std::string> read_back;  // the kinds whose first tensor's pages were read back
    const auto pages = [&](const std::string& kind) { return read_back.insert(kind).second || every_page; };
    const auto kind = [](const GgufTensorRule& rule) -> std::string {
        const ttiom::dense::ds::Entry* e =
            ttiom::dense::ds::entry(ttiom::models::deepseek::kDramShardedTable, table_name(rule.internal_name));
        return e == nullptr ? "plain" : e->readers == 0 ? "batched" : "chunked";
    };
    std::size_t expected = 0;
    for (std::uint32_t shard = 0; shard < model_gguf().shard_count(); ++shard) {
        for (const ttiom::gguf::TensorInfo& info : model_gguf().shard_header(shard).tensors()) {
            const auto rule = upload_rule.resolve(info.name);
            if (!rule || !layer_selected(*rule, kWeightLayers)) {
                continue;
            }
            const ShardTensor st{.shard = shard, .info = &info};
            if (rule->layer < 0) {
                ++expected;
                if (rule->internal_name == "head.weight") {
                    check_weight(st, *rule, weights.top_chunks(rule->internal_name), every_page);
                    CHECK_THROWS_AS(weights.top(rule->internal_name), std::out_of_range);
                } else {
                    check_upload(st, *rule, weights.top(rule->internal_name), pages("top"));
                }
                continue;
            }
            const std::string name = std::string(table_name(rule->internal_name));
            if (rule->split_bf16) {
                expected += 2;
                check_split_upload(
                    st,
                    *rule,
                    weights.at(rule->layer, name + ".hi"),
                    weights.at(rule->layer, name + ".lo"),
                    pages("split"));
                CHECK_THROWS_AS(weights.at(rule->layer, name), std::out_of_range);
            } else {
                ++expected;
                check_weight(st, *rule, std::span(&weights.at(rule->layer, name), 1), pages(kind(*rule)));
            }
        }
    }
    CHECK(weights.size() == expected);
    CHECK(read_back == std::set<std::string>{"batched", "chunked", "plain", "split", "top"});
    CHECK_THROWS_AS(weights.at(1, "attn.wq_a.weight"), std::out_of_range);

    // Context::upload, saved by the Engram hook, after open.
    REQUIRE(s.engram.context != nullptr);
    const auto q_rule = ttiom::models::deepseek::resolve_gguf_tensor("blk.1.engram_q.weight", model_o_groups());
    REQUIRE(q_rule.has_value());
    check_upload(gguf_tensor("blk.1.engram_q.weight"), *q_rule, s.engram.context->upload(q_rule->internal_name));
    CHECK_THROWS_AS(s.engram.context->upload("layers.1.no_such_tensor"), std::out_of_range);
    // Context::upload_sharded: Engram's wkv as ds's width-sharded chunks; a tensor outside the table refused.
    const auto wkv_rule = ttiom::models::deepseek::resolve_gguf_tensor("blk.1.engram_wkv.weight", model_o_groups());
    REQUIRE(wkv_rule.has_value());
    check_weight(
        gguf_tensor("blk.1.engram_wkv.weight"),
        *wkv_rule,
        s.engram.context->upload_sharded(ttiom::models::deepseek::kDramShardedTable, wkv_rule->internal_name));
    CHECK_THROWS_AS(
        s.engram.context->upload_sharded(ttiom::models::deepseek::kDramShardedTable, q_rule->internal_name),
        std::invalid_argument);
}

}  // namespace

// 5.9-6.2 s with the shared open (load 15-17, 2026-12-10): every tensor's placement and one of each kind's pages.
// Each kind is one upload path, so a dropped, misplaced or reordered tensor class shows on its first tensor; the
// readback of every page (2.7 GB, 2.4 s more) runs in device_dense_runtime_pages (007-QWEN4-35B/QUICKCHECK-OPTIMIZE).
TEST_CASE("open uploads exactly the dense tensors of the chosen layers; one tensor's pages of each kind unchanged") {
    check_open_uploads(false);
}

// 6.1-6.4 s quiet (load 3.6, io full 4), 9.3 s at CPU load 32 (11.8 s in a Quickcheck at load 60; 2026-12-07,
// RUNTIME-OPEN-UPLOADS-12S-AT-LOAD-60), the shared open included: reads back every uploaded page (2.7 GB) without
// reading the Pack again. Only in device_dense_runtime_pages (opt-in).
TEST_CASE("open uploads exactly the dense tensors of the chosen layers, every page unchanged") {
    check_open_uploads(true);
}

// Regression: a prefill chunk of another size than 2,048 (moe_repro's 256 rows) must run ds's R > 32 path. ttnn's own
// config for today's call on a sharded wq_a / w1 / w3 failed there (TT_FATAL dfb.cpp:56: an in1 dataflow buffer that
// must be L1) though it ran at 2,048 rows. Against today's call on an interleaved copy; dense_blocks covers R = 32 and
// 2,048.
TEST_CASE("ds::Linear at a 256-row chunk: wq_a and w1 as today's interleaved call") {
    namespace ds = ttiom::dense::ds;
    Shared& s = shared();
    const auto& weights = testing::weights(*s.stack);
    constexpr std::uint32_t kRows = 256;
    const auto host = [](const ttnn::Tensor& t) {
        return ttnn::to_layout(ttnn::typecast(t, ttnn::DataType::FLOAT32), ttnn::Layout::ROW_MAJOR).to_vector<float>();
    };
    for (const char* name : {"attn.wq_a.weight", "ffn.shared_experts.w1.weight"}) {
        CAPTURE(name);
        const ttnn::Tensor& w = weights.at(2, name);
        const std::uint32_t K = w.logical_shape()[-2], N = w.logical_shape()[-1];
        std::vector<float> v(std::size_t{kRows} * K);
        std::uint32_t z = 12345;
        for (float& x : v) {
            z = (z * 1'664'525U) + 1'013'904'223U;
            x = (static_cast<float>(z >> 8) / 16777216.0f) - 0.5f;
        }
        const tt::tt_metal::TensorSpec spec(
            ttnn::Shape({1, 1, kRows, K}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::FLOAT32, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
        const ttnn::Tensor x =
            ttnn::typecast(ttnn::Tensor::from_vector(std::move(v), spec, &device()), ttnn::DataType::BFLOAT16);
        const ttnn::Tensor out = ttnn::zeros(
            ttnn::Shape({1, 1, kRows, N}),
            ttnn::DataType::BFLOAT16,
            ttnn::Layout::TILE,
            std::ref(device()),
            tt::tt_metal::MemoryConfig{});
        const auto lofi = tt::tt_metal::MathFidelity::LoFi;
        ds::Linear::of(device(), ttiom::models::deepseek::kDramShardedTable, name, w, kRows, lofi).run(x, w, out);
        const ttnn::Tensor want = ttnn::linear(
            x,
            ttnn::to_memory_config(w, tt::tt_metal::MemoryConfig{}),
            std::nullopt,
            false,
            false,
            std::nullopt,
            ttnn::DataType::BFLOAT16,
            std::nullopt,
            std::nullopt,
            ttiom::dense::matmul_config(lofi));
        CHECK(host(out) == host(want));  // the same call on the same pages
    }
}

TEST_CASE("ds::Linear / upload_sharded / Weights reject non-bf16 inputs") {
    namespace ds = ttiom::dense::ds;
    Shared& s = shared();
    const ttnn::Tensor& w_bf16 = testing::weights(*s.stack).at(2, "attn.wq_a.weight");
    const std::uint32_t K = w_bf16.logical_shape()[-2], N = w_bf16.logical_shape()[-1];
    const auto lofi = tt::tt_metal::MathFidelity::LoFi;

    const ttnn::Tensor fp32_tile = ttnn::zeros(
        ttnn::Shape({1, 1, 32, 32}),
        ttnn::DataType::FLOAT32,
        ttnn::Layout::TILE,
        std::ref(device()),
        tt::tt_metal::MemoryConfig{});
    CHECK_THROWS_WITH_AS(
        ds::Linear::of(device(), ttiom::models::deepseek::kDramShardedTable, "attn.wq_a.weight", fp32_tile, 32, lofi),
        doctest::Contains("weight must be bf16"),
        std::invalid_argument);

    const ds::Linear linear =
        ds::Linear::of(device(), ttiom::models::deepseek::kDramShardedTable, "attn.wq_a.weight", w_bf16, 32, lofi);
    const ttnn::Tensor x_fp32 = ttnn::zeros(
        ttnn::Shape({1, 1, 32, K}),
        ttnn::DataType::FLOAT32,
        ttnn::Layout::TILE,
        std::ref(device()),
        tt::tt_metal::MemoryConfig{});
    const ttnn::Tensor out = ttnn::zeros(
        ttnn::Shape({1, 1, 32, N}),
        ttnn::DataType::BFLOAT16,
        ttnn::Layout::TILE,
        std::ref(device()),
        tt::tt_metal::MemoryConfig{});
    CHECK_THROWS_WITH_AS(linear.run(x_fp32, w_bf16, out), doctest::Contains("x must be bf16"), std::invalid_argument);

    const ShardTensor fp32_st = gguf_tensor("blk.0.hc_attn_scale.weight");
    REQUIRE(fp32_st.info->type == ttiom::gguf::Type::F32);
    static constexpr std::array<ds::Entry, 1> fp32_table{{
        {.name = "hc_attn_scale", .readers = 1, .chunks = 1, .out = ttnn::DataType::BFLOAT16, .pads = false},
    }};
    const GgufTensorRule fp32_rule{
        .internal_name = "layers.0.hc_attn_scale",
        .layer = 0,
        .orientation = Orientation::nk,
        .dtype = ttnn::DataType::FLOAT32,
    };
    CHECK_THROWS_WITH_AS(
        ttiom::dense::upload_sharded(device(), model_gguf(), fp32_table, "blk.0.hc_attn_scale.weight", fp32_rule),
        doctest::Contains("BF16"),
        std::invalid_argument);

    const ttiom::dense::GgufUploadRule rule{
        .resolve = [fp32_rule](std::string_view name) -> std::optional<GgufTensorRule> {
            return name == "blk.0.hc_attn_scale.weight" ? std::optional<GgufTensorRule>{fp32_rule} : std::nullopt;
        },
        .top = {},
    };
    CHECK_THROWS_WITH_AS(
        ttiom::dense::Weights(device(), model_gguf(), fp32_table, rule, std::vector<int>{0}, false),
        doctest::Contains("must be bf16"),
        std::invalid_argument);
}

// DeepSeek's attention.cpp's o at R = 32 in L1: its wo_a groups and dense::rope's ROW_MAJOR rows are page views of it.
TEST_CASE("dense::page_view of an L1-interleaved tensor: the same pages as of a DRAM copy; sharded refused") {
    namespace dense = ttiom::dense;
    constexpr std::uint32_t H = 64, R = 32, D = 512, G = 8;
    std::vector<bfloat16> v(std::size_t{H} * R * D);
    for (std::size_t i = 0; i < v.size(); ++i) {  // finite normal bf16 bit patterns, no period of a power of two
        v[i] = std::bit_cast<bfloat16>(static_cast<std::uint16_t>(0x0080 + (i % 32'507)));
    }
    const auto make = [&](const tt::tt_metal::MemoryConfig& mc) {
        const tt::tt_metal::TensorSpec spec(
            ttnn::Shape({1, H, R, D}),
            tt::tt_metal::TensorLayout(ttnn::DataType::BFLOAT16, tt::tt_metal::PageConfig(ttnn::Layout::TILE), mc));
        return ttnn::Tensor::from_vector(std::vector<bfloat16>(v), spec, &device());
    };
    const auto bits = [](const ttnn::Tensor& t) {
        std::vector<std::uint16_t> b;
        for (const bfloat16 x : t.to_vector<bfloat16>()) {
            b.push_back(std::bit_cast<std::uint16_t>(x));
        }
        return b;
    };
    const ttnn::Tensor l1 = make(ttnn::L1_MEMORY_CONFIG), dram = make(tt::tt_metal::MemoryConfig{});
    REQUIRE(l1.memory_config() == ttnn::L1_MEMORY_CONFIG);

    // wo_a's groups [1,8,32,4096]: group g's row r is heads 8g .. 8g+7's row r, side by side.
    const ttnn::Tensor groups = dense::page_view(l1, ttnn::Shape({1, G, R, H / G * D}));
    CHECK(groups.memory_config() == ttnn::L1_MEMORY_CONFIG);
    std::vector<std::uint16_t> want(v.size());
    for (std::uint32_t h = 0; h < H; ++h) {
        for (std::uint32_t r = 0; r < R; ++r) {
            for (std::uint32_t d = 0; d < D; ++d) {
                const std::size_t to =
                    ((((std::size_t{h} / G) * R) + r) * (H / G) * D) + ((std::size_t{h} % G) * D) + d;
                want[to] = std::bit_cast<std::uint16_t>(v[(((std::size_t{h} * R) + r) * D) + d]);
            }
        }
    }
    CHECK(bits(groups) == want);
    // dense::rope's rows in DeepSeek's o [1,64,16,1024] ROW_MAJOR: as of the DRAM copy.
    const ttnn::Shape rows({1, H * R / 32, D / 32, 1024});
    CHECK(
        bits(dense::page_view(l1, rows, 0, ttnn::Layout::ROW_MAJOR)) ==
        bits(dense::page_view(dram, rows, 0, ttnn::Layout::ROW_MAJOR)));

    const tt::tt_metal::MemoryConfig sharded(
        tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED,
        tt::tt_metal::BufferType::L1,
        tt::tt_metal::ShardSpec(
            tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange({0, 0}, {7, 7})),
            {H * R / 64, D},
            tt::tt_metal::ShardOrientation::ROW_MAJOR));
    CHECK_THROWS_AS(dense::page_view(make(sharded), ttnn::Shape({1, G, R, H / G * D})), std::invalid_argument);
}

TEST_CASE("The memory report at open: every class, weights, the default uploads' bound, the hook lines") {
    Shared& s = shared();
    const auto& report = testing::memory_report(*s.stack);
    for (const char* line :
         {"weights", "kv", "activations", "sweep_store", "hook engram", "hook moe", "trace_region", "free_dram"}) {
        CAPTURE(line);
        CHECK(s.open_log.find(std::string("dense memory: ") + line + " ") != std::string::npos);
    }
    std::size_t chosen = 0, all = 0;
    const auto upload_rule = ttiom::models::deepseek::gguf_upload_rule(model_o_groups());
    for (std::uint32_t shard = 0; shard < model_gguf().shard_count(); ++shard) {
        for (const ttiom::gguf::TensorInfo& info : model_gguf().shard_header(shard).tensors()) {
            const auto rule = upload_rule.resolve(info.name);
            if (!rule) {
                continue;
            }
            const std::size_t bytes = tilized_bytes(info, *rule);
            if (layer_selected(*rule, kWeightLayers)) {
                chosen += bytes + padding_bytes(info, *rule);  // ds pads N
            }
            all += bytes;
        }
    }
    CHECK(std::abs(static_cast<double>(report.weights) - static_cast<double>(chosen)) <= chosen * 0.001);
    CHECK(all <= std::size_t{14'809'202'688});  // docs/architecture.md § 4.2's dense weights + tile padding
    REQUIRE(report.hooks.size() == 2);
    CHECK(report.hooks[0].first == "engram");
    CHECK(report.hooks[1].first == "moe");
    const auto engram = static_cast<std::int64_t>(report.hooks[0].second);
    CHECK(std::abs(engram - static_cast<std::int64_t>(kEngramPrepareBytes)) <= 64 * 1024);
    CHECK(report.trace_region == ttiom::dense::DeviceConfig{}.trace_region_bytes);
    CHECK(report.free_dram > 0);
    CHECK(report.sweep_store == 0);  // sweep_tokens = chunk_tokens: no Prefill Sweep, no store

    // The hooks' prepare ran once each, Engram first, after every DENSE buffer; the MoE hook allocates nothing.
    std::vector<std::string> prepares;
    std::copy_if(s.recorder.calls.begin(), s.recorder.calls.end(), std::back_inserter(prepares), [](const auto& c) {
        return c.ends_with(".prepare");
    });
    CHECK(prepares == std::vector<std::string>{"engram.prepare", "moe.prepare"});
    CHECK(s.moe.allocated_at_prepare - s.engram.allocated_at_prepare == report.hooks[0].second);
    CHECK(report.hooks[1].second == 0);
    // After the MoE hook's prepare, open only warms the chunk shape and captures the traces, whose warm-ups compile
    // programs: their kernel binaries take about 352 KiB of DRAM. A role buffer allocated there ([1, 1, 32, 5120]
    // bf16, 320 KiB) would take from what docs/architecture.md § 4.3 leaves to the MoE hook.
    CHECK(s.allocated_after_open - s.moe.allocated_at_prepare < std::size_t{512} << 10);
}

TEST_CASE("engram_rows: the hook's rows at an Engram layer, nullptr without a hook, a throw at any other layer") {
    Shared& s = shared();
    const Config config{.context_length = 4'096, .chunk_tokens = 2'048};
    ttiom::dense::ShapeEnv env{.device = device(), .R = 32, .config = config};
    ttiom::models::deepseek::Program& program = ttiom::dense::detail::program(*s.stack, 32);
    const std::vector<int> layers{1, 14};
    ttiom::dense::SegmentHooks without(s.moe, nullptr, env, program, layers);
    CHECK(without.engram_rows(1) == nullptr);
    CHECK_THROWS_AS(without.engram_rows(2), std::logic_error);
    ttiom::dense::SegmentHooks with(s.moe, &s.engram, env, program, layers);
    s.recorder.R = 32;
    s.recorder.calls.clear();
    CHECK(with.engram_rows(14) == &s.engram.buffer);
    CHECK_THROWS_AS(with.engram_rows(2), std::logic_error);
    CHECK(s.recorder.calls == std::vector<std::string>{"engram.rows 14"});
    s.recorder.calls.clear();
}

TEST_CASE("The hook contract with identity stages: call order and data over six steps") {
    Shared& s = shared();
    struct Planned {
        Mode mode;
        int rows;
        bool restart;
        Logits logits;
    };
    const std::vector<Planned> steps{
        {Mode::Decode, 1, true, Logits::Last},
        {Mode::Score, 16, false, Logits::All},
        {Mode::Prefill, 20, false, Logits::Last},
        {Mode::Prefill, 2'048, true, Logits::Last},
        {Mode::Prefill, 1'000, false, Logits::Last},
        {Mode::Decode, 1, false, Logits::Last},
    };
    const auto expected = expected_calls(true);
    // The eager call order; TRACE checks the replayed one.
    testing::set_replay(*s.stack, false);
    for (std::size_t i = 0; i < steps.size(); ++i) {
        CAPTURE(i);
        const Planned& p = steps[i];
        s.recorder.calls.clear();
        run_step(s, p.mode, p.rows, p.restart ? 0 : s.stack->position(), p.logits, 100 + i);
        CHECK(s.recorder.calls == expected);
        if (i == 4) {  // the 1,000-row chunk leaves rows 1,000-2,047 of the chunk shape zero
            check_embed_rows(s, 2'048, tokens(1'000, 100 + i), 1'000);
        }
    }
    testing::set_replay(*s.stack, true);
}

TEST_CASE("A layer-skip chunk calls the hooks of the layers up to the source only; the next steps run every layer") {
    Shared& s = shared();
    const int source = ttiom::models::deepseek::skip_layout(testing::layer_table(*s.stack).args()).source;
    REQUIRE(source > 0);
    REQUIRE(source < kLayers - 1);
    for (const bool replay : {false, true}) {  // the decode step after it eager, then replayed
        CAPTURE(replay);
        testing::set_replay(*s.stack, replay);
        const auto t = tokens(2'048, 400);
        s.recorder.R = 2'048;
        s.recorder.rows = 2'048;
        s.recorder.x = embedding_rows(t);
        s.recorder.calls.clear();
        s.stack->run(
            Step{.mode = Mode::Prefill, .tokens = t, .start_pos = 0, .logits = Logits::None, .full_from = 2'048});
        CHECK(s.stack->position() == 2'048);
        CHECK(s.recorder.calls == expected_calls(true, source));  // a chunk runs eagerly: its calls are host calls
        CHECK_THROWS_AS((void)s.stack->logits(), std::logic_error);
        CHECK_THROWS_AS((void)s.stack->sample(ttiom::dense::Sampling{}), std::logic_error);
        s.recorder.calls.clear();
        run_step(s, Mode::Prefill, 1'000, s.stack->position(), Logits::Last, 401);
        CHECK(s.recorder.calls == expected_calls(true));
        CHECK(s.stack->logits().size() == std::size_t{kVocab});
        run_step(s, Mode::Decode, 1, s.stack->position(), Logits::Last, 402);
        CHECK(s.stack->sample(ttiom::dense::Sampling{}) == 0);
    }
    testing::set_replay(*s.stack, true);
}

TEST_CASE("Padding rows of embed_rows read back zero; logits() as Step::logits asked") {
    Shared& s = shared();
    run_step(s, Mode::Score, 16, 0, Logits::All, 200);
    auto logits = s.stack->logits();
    CHECK(logits.size() == std::size_t{16} * kVocab);
    CHECK(std::all_of(logits.begin(), logits.end(), [](float v) { return v == 0.0f; }));

    run_step(s, Mode::Decode, 1, s.stack->position(), Logits::Last, 201);
    check_embed_rows(s, 32, tokens(1, 201), 1);
    logits = s.stack->logits();
    CHECK(logits.size() == std::size_t{kVocab});
    CHECK(std::all_of(logits.begin(), logits.end(), [](float v) { return v == 0.0f; }));
    CHECK(s.stack->sample(ttiom::dense::Sampling{}) == 0);

    run_step(s, Mode::Decode, 1, s.stack->position(), Logits::None, 202);
    CHECK(s.stack->logits().empty());
}

TEST_CASE("A rejected step makes no hook call; start_pos 0 resets the compressor state and position()") {
    Shared& s = shared();
    run_step(s, Mode::Prefill, 20, 0, Logits::Last, 300);
    s.recorder.calls.clear();
    const auto t = tokens(2, 301);
    for (const Step& bad : {
             Step{.mode = Mode::Decode, .tokens = t, .start_pos = 20, .logits = Logits::Last},  // 2 decode rows
             Step{.mode = Mode::Prefill, .tokens = t, .start_pos = 7, .logits = Logits::Last},  // neither 0 nor 20
         }) {
        CHECK_THROWS_AS(s.stack->run(bad), std::invalid_argument);
        CHECK(s.recorder.calls.empty());
        CHECK(s.stack->position() == 20);
    }

    // A pattern in layer 2's compressor state through write_compressor_state: row 0 at p = 0 targets slot 0.
    const ttiom::models::deepseek::LayerTable& layers = testing::layer_table(*s.stack);
    ttiom::models::deepseek::KvState& kv = testing::kv_state(*s.stack);
    ttiom::models::deepseek::StepTables tables(device(), 32);
    tables.write(ttiom::models::deepseek::compute_step_tables(layers, 0, 1, 32));
    const tt::tt_metal::TensorSpec spec(
        ttnn::Shape({1, 1, 32, 1'024}),
        tt::tt_metal::TensorLayout(
            ttnn::DataType::FLOAT32, tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR), tt::tt_metal::MemoryConfig{}));
    const auto pattern = ttnn::Tensor::from_vector(std::vector<float>(std::size_t{32} * 1'024, 7.0f), spec, &device());
    ttiom::models::deepseek::write_compressor_state(ttiom::models::deepseek::KvWrite{layers, kv, tables}, 2, pattern);
    const auto written = kv.compressor_state.at(2).to_vector<float>();
    REQUIRE(written.size() == std::size_t{2} * 1'024);
    REQUIRE(std::all_of(written.begin(), written.begin() + 1'024, [](float v) { return v == 7.0f; }));

    run_step(s, Mode::Prefill, 5, 0, Logits::Last, 302);
    CHECK(s.stack->position() == 5);
    for (const auto& [layer, state] : kv.compressor_state) {
        CAPTURE(layer);
        const auto v = state.to_vector<float>();
        bool reset = v.size() == std::size_t{2} * 1'024;
        for (std::size_t i = 0; reset && i < v.size(); ++i) {
            reset = i % 1'024 < 512 ? std::bit_cast<std::uint32_t>(v[i]) == 0
                                    : v[i] == -std::numeric_limits<float>::infinity();
        }
        CHECK(reset);
    }
}

namespace {

class RecordingSink : public PointSink {
public:
    RecordingSink(LayerStack& stack, int R, bool runs) : stack_(stack), R_(R), runs_(runs) {}

    void step_begin(const Step& step) override {
        calls.emplace_back("step_begin");
        rows_ = static_cast<int>(step.tokens.size());
    }
    bool runs_layer(int /*layer*/) const override { return runs_; }
    void at_point(std::string_view name, int layer, ttnn::Tensor& t, int rows, const PointMap* map) override {
        calls.push_back(std::string(name) + " " + std::to_string(layer));
        CAPTURE(calls.back());
        CHECK(rows == rows_);
        CHECK(map == nullptr);
        ttiom::dense::Buffers& b = testing::buffers(stack_, R_);
        const ttnn::Tensor* role = name == "embed" ? &b.embed_rows : name == "routed.out" ? &b.moe_out : &b.streams;
        CHECK(&t == role);
    }
    void step_end() override { calls.emplace_back("step_end"); }

    // spec § Run's points of one step.
    static std::vector<std::string> expected(bool engram) {
        std::vector<std::string> c{"step_begin", "embed -1"};
        const auto at = [&](const char* name, int layer) {
            c.push_back(std::string(name) + " " + std::to_string(layer));
        };
        for (int L = 0; L < kLayers; ++L) {
            if (L > 0) {
                at("routed.out", L - 1);
                at("out", L - 1);
            }
            if (engram && kEngramLayers.contains(L)) {
                at("engram.in", L);
            }
            at("in", L);
        }
        at("routed.out", kLayers - 1);
        at("out", kLayers - 1);
        c.emplace_back("step_end");
        return c;
    }

    std::vector<std::string> calls;

private:
    LayerStack& stack_;
    int R_, rows_ = 0;
    bool runs_;
};

}  // namespace

TEST_CASE("A recording PointSink gets RUNTIME's points of a Score Window, with the role tensors") {
    Shared& s = shared();
    RecordingSink sink(*s.stack, 32, true);
    testing::set_point_sink(*s.stack, &sink);
    run_step(s, Mode::Score, 16, 0, Logits::Last, 400);
    testing::set_point_sink(*s.stack, nullptr);
    CHECK(sink.calls == RecordingSink::expected(true));
}

TEST_CASE("No allocation inside a step: DRAM and L1 totals around Decode, a Score Window and a 2,048-row chunk") {
    Shared& s = shared();
    using tt::tt_metal::BufferType;
    // Warm-up of each mode, then the measured steps.
    run_step(s, Mode::Prefill, 2'048, 0, Logits::Last, 500);
    run_step(s, Mode::Score, 16, s.stack->position(), Logits::All, 501);
    run_step(s, Mode::Decode, 1, s.stack->position(), Logits::Last, 502);
    struct Planned {
        Mode mode;
        int rows;
        bool restart;
        Logits logits;
    };
    for (const Planned& p : {
             Planned{Mode::Decode, 1, false, Logits::Last},
             Planned{Mode::Score, 16, false, Logits::All},
             Planned{Mode::Prefill, 2'048, true, Logits::Last},
         }) {
        CAPTURE(static_cast<int>(p.mode));
        const std::size_t dram = allocated(BufferType::DRAM), l1 = allocated(BufferType::L1);
        run_step(s, p.mode, p.rows, p.restart ? 0 : s.stack->position(), p.logits, 510);
        tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
        CHECK(allocated(BufferType::DRAM) == dram);
        CHECK(allocated(BufferType::L1) == l1);
    }
}

// The last case: it replaces the shared stack.
TEST_CASE(
    "Open at 131,072 with no weights and no Engram hook: KV and activation bounds, a first step skipping "
    "every layer") {
    Shared& s = shared();
    s.stack.reset();
    Recorder recorder;
    RecordingMoeHook moe(recorder);
    std::ostringstream log;
    std::streambuf* old = std::clog.rdbuf(log.rdbuf());
    std::unique_ptr<LayerStack> stack;
    try {
        stack = testing::open(
            device(),
            model_gguf(),
            Config{.context_length = 131'072, .chunk_tokens = 2'048},
            moe,
            nullptr,
            testing::OpenOptions{.weight_layers = std::vector<int>{}, .top_weights = false});
    } catch (...) {
        std::clog.rdbuf(old);
        throw;
    }
    std::clog.rdbuf(old);
    std::clog << log.str();
    CHECK(recorder.open_R == std::vector<int>{2'048, 32});
    REQUIRE(!recorder.calls.empty());
    CHECK(recorder.calls.front() == "moe.prepare");
    recorder.calls.clear();  // the rest are the capture's device phases
    const auto& report = testing::memory_report(*stack);
    CHECK(report.weights == 0);
    CHECK(testing::weights(*stack).size() == 0);
    // docs/architecture.md § 4.2: the KV cache line, and the activation lines of both shapes, the RoPE tables and the
    // index keys' TILE copies.
    CHECK(std::abs(static_cast<std::int64_t>(report.kv) - std::int64_t{508'583'936}) <= std::int64_t{1} << 20);
    std::clog << "memory report: activations " << report.activations << " B\n";
    CHECK(report.activations <= std::size_t{1'672'596'480} + 45'394'944 + 67'182'592 + 61'446'144);

    RecordingSink sink(*stack, 32, false);
    testing::set_point_sink(*stack, &sink);
    const auto t = tokens(1, 600);
    recorder.R = 32;
    recorder.rows = 1;
    recorder.x.clear();  // no layer ran: x_host() is all zeros
    stack->run(Step{.mode = Mode::Decode, .tokens = t, .start_pos = 0, .logits = Logits::Last});
    CHECK(recorder.calls == expected_calls(false));
    CHECK(sink.calls == RecordingSink::expected(false));
    stack.reset();
}
