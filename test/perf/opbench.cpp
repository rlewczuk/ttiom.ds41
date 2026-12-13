// SPDX-License-Identifier: Apache-2.0

// opbench (docs/PERF.md § Op microbenchmarks): times alternative configurations of one TTNN or ttiom op at the decode
// segments' shapes (R = 32; the `prefill-*` benches at a chunk's R = 2,048). Each bench runs eagerly twice (compile,
// validate), then `reps` calls are captured in one trace and replayed 6 times; the first replay is dropped and the
// median and best of the rest, ÷ reps, are printed. The host clock spans execute_trace + Finish, so a call's time
// includes the in-trace dispatch gap, as an op's share of a segment does, and no device profiler is needed.
//   opbench [--list] [--reps N] [glob ...]     (globs: fnmatch on the bench names; none: all)
// A bench is one table entry {name, reps, weight bytes, make}; make builds its tensors on the device and returns the
// Case to time, so --list never opens the device. A family of variants is one add_<family>() function, listed in
// benches().

#include <fnmatch.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <format>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/tensor/mesh_tensor.hpp>
#include <tt-metalium/work_split.hpp>
#include <ttnn/device.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/concat/concat.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/ternary/ternary.hpp>
#include <ttnn/operations/experimental/slice_write/slice_write.hpp>
#include <ttnn/operations/experimental/transformer/nlp_create_qkv_heads/nlp_create_qkv_heads.hpp>
#include <ttnn/operations/experimental/transformer/rotary_embedding_llama/rotary_embedding_llama.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/normalization/softmax/softmax.hpp>
#include <ttnn/operations/reduction/argmax/argmax.hpp>
#include <ttnn/operations/reduction/generic/generic_reductions.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/operations/transformer/concatenate_heads/concatenate_heads.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/dram_sharded.hpp"
#include "models/deepseek/dense/layer_table.hpp"
#include "models/deepseek/dense/model_args.hpp"
#include "models/deepseek/dense/hc.hpp"
#include "dense/tensor_helpers.hpp"
#include "dense/rope.hpp"
#include "dense/compute_config.hpp"
#include "models/deepseek/dense/stages/hc_shared.hpp"
#include "models/deepseek/dense/step_tables.hpp"
#include "dense_model_config.hpp"
#include "act_quant.hpp"
#include "bfp8.hpp"
#include "coded.hpp"
#include "gdn_reference.hpp"
#include "hc_reference.hpp"
#include "qsa_attention_reference.hpp"
#include "qsa_index_list_reference.hpp"
#include "ops/block_norm/block_norm_detail.hpp"
#include "ops/hc_mixes/hc_mixes_detail.hpp"
#include "ops/index_list/index_list_detail.hpp"
#include "ops/qsa_attention/qsa_attention_detail.hpp"
#include "ops/qsa_index_list/qsa_index_list_detail.hpp"
#include "ops/sinkhorn/sinkhorn_detail.hpp"
#include "ttiom/dense/device.hpp"
#include "ttiom/ops/hc_post.hpp"
#include "ttiom/ops/hc_pre.hpp"
#include "ttiom/ops/index_candidates.hpp"
#include "ttiom/ops/bfp8_slot_matmul.hpp"
#include "ttiom/ops/gdn_step.hpp"
#include "ttiom/ops/mxfp4_matmul.hpp"
#include "ttiom/ops/qsa_attention.hpp"
#include "ttiom/ops/rounding.hpp"
#include "ttiom/ops/row_write.hpp"
#include "ttiom/ops/sinkhorn.hpp"
#include "ttiom/ops/tile_row_read.hpp"
#include "ttnn_compat/gather.hpp"

namespace {

using tt::tt_metal::BufferType;
using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;
using tt::tt_metal::DataType;
using tt::tt_metal::Layout;
using tt::tt_metal::MathFidelity;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::ShardOrientation;
using tt::tt_metal::ShardSpec;
using tt::tt_metal::TensorMemoryLayout;
using ttiom::dense::matmul_config;
using ttnn::Tensor;
namespace mm = ttnn::operations::matmul;
namespace hc = ttiom::models::deepseek::hc;
namespace hc_reference = ttiom::test::hc_reference;
namespace ds = ttiom::dense::ds;

constexpr std::uint32_t R = 32;         // decode rows
constexpr std::uint32_t kChunk = 2048;  // a prefill chunk's rows (Config::chunk_tokens)

// What one bench times: `run` is one call of the variant (unset: the variant does no device work, a page view);
// `check`, if set, is the relative L2 of the variant's output against `against` (today's), `max_abs` the largest
// absolute difference (0: equal but perhaps for the sign of a zero), and `differing` the count of values whose bits
// differ, all computed eagerly on the same inputs after the replays. With a `bound`, each check line also says
// whether it is within it (<= bound). `before_replay(r)`, if set, runs before replay r, untimed (then a Finish).
struct Case {
    std::function<void()> run{};
    std::function<double()> check{};
    std::function<double()> max_abs{};
    std::function<std::size_t()> differing{};
    std::function<void(int replay)> before_replay{};
    std::string against = "today";
    std::optional<double> bound{};
};

struct Bench {
    std::string name;  // <family>/<variant>
    int reps;          // calls per trace
    double bytes;      // the model weight's bytes the call reads (gdn_step: its state's), as GB/s; 0: none printed
    std::function<Case(ttnn::MeshDevice&)> make;
    std::uint32_t rows = R;  // x's rows: R, or kChunk for a prefill-* bench
};

using Table = std::vector<Bench>;

// ---- tensors -------------------------------------------------------------------------------------------------------

ttnn::Shape shape(std::vector<std::uint32_t> d) {
    while (d.size() < 4) {
        d.insert(d.begin(), 1);
    }
    return ttnn::Shape(ttsl::SmallVector<std::uint32_t>(d.begin(), d.end()));
}

std::vector<float> normal(std::size_t n, float scale, std::uint32_t seed) {
    std::vector<float> v(n);
    std::mt19937 g(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    for (float& x : v) {
        x = dist(g);
    }
    return v;
}

// Host values as an fp32 TILE DRAM tensor, then typecast (exact for values `dt` represents) and laid out.
Tensor upload(
    ttnn::MeshDevice& dev,
    std::vector<float> v,
    const std::vector<std::uint32_t>& d,
    DataType dt,
    Layout layout = Layout::TILE) {
    const tt::tt_metal::TensorSpec spec(
        shape(d),
        tt::tt_metal::TensorLayout(DataType::FLOAT32, tt::tt_metal::PageConfig(Layout::TILE), MemoryConfig{}));
    Tensor t = Tensor::from_vector(std::move(v), spec, &dev);
    if (dt != DataType::FLOAT32) {
        t = ttnn::typecast(t, dt);
    }
    if (layout != Layout::TILE) {
        t = ttnn::to_layout(t, layout);
    }
    return t;
}

std::size_t volume(const std::vector<std::uint32_t>& d) {
    std::size_t n = 1;
    for (const std::uint32_t x : d) {
        n *= x;
    }
    return n;
}

Tensor rnd(
    ttnn::MeshDevice& dev,
    const std::vector<std::uint32_t>& d,
    DataType dt,
    float scale = 1.0f,
    Layout layout = Layout::TILE) {
    const std::size_t n = volume(d);
    return upload(dev, normal(n, scale, 1234 + static_cast<std::uint32_t>(n)), d, dt, layout);
}

// Weights and outputs are zeros: a matmul's time does not depend on the values, and a 1.3 GB head weight needs no
// host upload.
Tensor zeros(
    ttnn::MeshDevice& dev,
    const std::vector<std::uint32_t>& d,
    DataType dt,
    Layout layout = Layout::TILE,
    const MemoryConfig& mc = MemoryConfig{}) {
    return ttnn::zeros(shape(d), dt, layout, std::ref(dev), mc);
}

void finish(ttnn::MeshDevice& dev) { tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0)); }

std::vector<float> host_values(const Tensor& t) {
    return ttnn::to_layout(ttnn::typecast(t, DataType::FLOAT32), Layout::ROW_MAJOR).to_vector<float>();
}

double rel_l2(const Tensor& a, const Tensor& b) {
    const std::vector<float> va = host_values(a), vb = host_values(b);
    if (va.size() != vb.size()) {
        throw std::runtime_error("rel_l2: sizes differ");
    }
    double num = 0, den = 0;
    for (std::size_t i = 0; i < va.size(); ++i) {
        const double d = double(va[i]) - double(vb[i]);
        num += d * d;
        den += double(vb[i]) * vb[i];
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

// A view of t's DRAM-interleaved TILE buffer with another logical shape of the same pages in the same order (as
// ttiom::dense::page_view): [1,1,32,20480]'s pages are its 640 tile columns, [1,S,32,20480/S]'s batch-major, the same
// order. The view carries its parent, so a Case that captures the view keeps the borrowed buffer alive.
struct PageView {
    Tensor view, parent;
};

PageView page_view(const Tensor& t, const std::vector<std::uint32_t>& d, Layout layout = Layout::TILE) {
    return {ttiom::dense::page_view(t, shape(d), 0, layout), t};
}

// max |a - b| over the values on the host (∞ where either is NaN); 0 is bitwise equal for bf16 values.
double max_abs(const Tensor& a, const Tensor& b) {
    const std::vector<float> va = host_values(a), vb = host_values(b);
    if (va.size() != vb.size()) {
        throw std::runtime_error("max_abs: sizes differ");
    }
    double m = 0;
    for (std::size_t i = 0; i < va.size(); ++i) {
        const double d = std::abs(double(va[i]) - double(vb[i]));
        m = std::isnan(d) ? INFINITY : std::max(m, d);
    }
    return m;
}

// The count of values whose bits differ between two fp32 tensors.
std::size_t differing(const Tensor& a, const Tensor& b) {
    const std::vector<float> va = a.to_vector<float>(), vb = b.to_vector<float>();
    if (va.size() != vb.size()) {
        throw std::runtime_error("differing: sizes differ");
    }
    std::size_t n = 0;
    for (std::size_t i = 0; i < va.size(); ++i) {
        n += static_cast<std::size_t>(std::bit_cast<std::uint32_t>(va[i]) != std::bit_cast<std::uint32_t>(vb[i]));
    }
    return n;
}

// The count of values whose bits differ between two bf16 tensors (exact through an fp32 typecast).
std::size_t bf16_differing(const Tensor& a, const Tensor& b) {
    return differing(ttnn::typecast(a, DataType::FLOAT32), ttnn::typecast(b, DataType::FLOAT32));
}

ttnn::Tensor slice(const Tensor& t, std::array<std::uint32_t, 4> begin, std::array<std::uint32_t, 4> end) {
    return ttnn::slice(
        t,
        ttsl::SmallVector<std::uint32_t>(begin.begin(), begin.end()),
        ttsl::SmallVector<std::uint32_t>(end.begin(), end.end()),
        ttsl::SmallVector<std::uint32_t>{1, 1, 1, 1});
}

// The engine's ttnn::linear call: no bias, no transposes, `out_dtype` (nullopt: the input's), fp32 accumulation at
// `fidelity`, into `out` when given.
Tensor linear(
    const Tensor& a,
    const Tensor& w,
    MathFidelity fidelity,
    std::optional<DataType> out_dtype,
    const std::optional<Tensor>& out = std::nullopt) {
    return ttnn::linear(
        a,
        w,
        std::nullopt,
        false,
        false,
        std::nullopt,
        out_dtype,
        std::nullopt,
        std::nullopt,
        matmul_config(fidelity),
        std::nullopt,
        std::nullopt,
        out);
}

// ---- weight matmuls: today's interleaved call against the engine's DRAM-sharded ds::Linear ------------------------

struct WeightMatmul {
    std::uint32_t K, N;
    MathFidelity fidelity;
    std::optional<DataType> out_dtype;  // nullopt: the input's (bf16), as attention.cpp's linear
};

// x [rows, K] bf16 · w [K, N] bf16, as the engine's stage matmuls call ttnn::linear: attention.cpp (LoFi, out dtype
// nullopt), shared_expert.cpp (LoFi, bf16), router.cpp (HiFi4, fp32), all into a preallocated output.
Case weight_today(ttnn::MeshDevice& dev, const WeightMatmul& m, std::uint32_t rows) {
    const Tensor x = rnd(dev, {rows, m.K}, DataType::BFLOAT16);
    const Tensor w = zeros(dev, {m.K, m.N}, DataType::BFLOAT16);
    const Tensor out = zeros(dev, {rows, m.N}, m.out_dtype.value_or(DataType::BFLOAT16));
    return {.run = [=] { linear(x, w, m.fidelity, m.out_dtype, out); }};
}

// The weight as Weights loads a table entry (ds::plan: width-sharded over the DRAM banks, N padded, in `chunks`
// tensors), called through ds::Linear: at R = 32 x resharded to L1 once, a DRAM-sharded matmul per chunk and its
// L1 output copied back into an interleaved buffer; at R > 32 the weight copied to an interleaved transient.
Case weight_ds(
    ttnn::MeshDevice& dev, const WeightMatmul& m, std::uint32_t readers, std::uint32_t chunks, std::uint32_t rows) {
    const DataType out_dt = m.out_dtype.value_or(DataType::BFLOAT16);
    const ds::Plan p = ds::plan(m.K, m.N, readers, chunks, ds::device_facts(dev), out_dt);
    const auto lin = std::make_shared<ds::Linear>(dev, p, rows, m.fidelity, out_dt);
    const Tensor x = rnd(dev, {rows, m.K}, DataType::BFLOAT16);
    std::vector<Tensor> ws, outs;
    for (std::uint32_t c = 0; c < chunks; ++c) {
        ws.push_back(
            zeros(dev, {m.K, p.chunk_tiles * 32}, DataType::BFLOAT16, Layout::TILE, ds::weight_memory_config(p, dev)));
        outs.push_back(zeros(dev, {rows, p.chunk_tiles * 32}, out_dt));
    }
    return {.run = [=] { lin->run(x, ws, outs); }};
}

// Today's ttnn::linear on the sharded weight, ttnn choosing the program config: what ds::Linear does not do at R > 32.
Case weight_direct(ttnn::MeshDevice& dev, const WeightMatmul& m, std::uint32_t readers, std::uint32_t rows) {
    const DataType out_dt = m.out_dtype.value_or(DataType::BFLOAT16);
    const ds::Plan p = ds::plan(m.K, m.N, readers, 1, ds::device_facts(dev), out_dt);
    const Tensor x = rnd(dev, {rows, m.K}, DataType::BFLOAT16);
    const Tensor w =
        zeros(dev, {m.K, p.chunk_tiles * 32}, DataType::BFLOAT16, Layout::TILE, ds::weight_memory_config(p, dev));
    const Tensor out = zeros(dev, {rows, p.chunk_tiles * 32}, out_dt);
    return {.run = [=] { linear(x, w, m.fidelity, m.out_dtype, out); }};
}

// today; ds-w1-reshard and ds-w2-reshard (1 or 2 readers per bank); at R = 2,048 prefill-today, prefill-direct
// (today's call on the sharded weight) and prefill-unshard (ds::Linear's path), at the table's readers.
void add_weight_matmul(Table& t, const std::string& family, WeightMatmul m, int reps, std::uint32_t readers) {
    const double bytes = 2.0 * m.K * m.N;
    t.push_back({family + "/today", reps, bytes, [m](ttnn::MeshDevice& d) { return weight_today(d, m, R); }});
    for (const std::uint32_t r : {1U, 2U}) {
        t.push_back({family + "/ds-w" + std::to_string(r) + "-reshard", reps, bytes, [m, r](ttnn::MeshDevice& d) {
                         return weight_ds(d, m, r, 1, R);
                     }});
    }
    if (readers == 0) {
        return;  // measure-only: decode shapes only
    }
    t.push_back(
        {family + "/prefill-today", 2, bytes, [m](ttnn::MeshDevice& d) { return weight_today(d, m, kChunk); }, kChunk});
    t.push_back(
        {family + "/prefill-direct",
         2,
         bytes,
         [m, readers](ttnn::MeshDevice& d) { return weight_direct(d, m, readers, kChunk); },
         kChunk});
    t.push_back(
        {family + "/prefill-unshard",
         2,
         bytes,
         [m, readers](ttnn::MeshDevice& d) { return weight_ds(d, m, readers, 1, kChunk); },
         kChunk});
}

void add_weight_matmuls(Table& t) {
    const auto lofi = MathFidelity::LoFi, hifi4 = MathFidelity::HiFi4;
    const auto fp32 = DataType::FLOAT32, bf16 = DataType::BFLOAT16;
    add_weight_matmul(t, "wq_a", {5120, 1280, lofi, std::nullopt}, 20, 1);
    add_weight_matmul(t, "wkv", {5120, 512, lofi, std::nullopt}, 20, 2);
    add_weight_matmul(t, "router", {5120, 384, hifi4, fp32}, 20, 2);
    add_weight_matmul(t, "w1", {5120, 2304, lofi, bf16}, 20, 1);
    add_weight_matmul(t, "w2", {2304, 5120, lofi, bf16}, 20, 2);
    add_weight_matmul(t, "wq_b", {1280, 32768, lofi, std::nullopt}, 10, 2);
    add_weight_matmul(t, "wo_b", {8192, 5120, lofi, std::nullopt}, 20, 1);
    add_weight_matmul(t, "wo_a_group", {4096, 1024, lofi, std::nullopt}, 20, 0);  // one of wo_a's 8 groups
    // compressor.cpp pool2 (ratio 2, fp32 out; its ratio-1 wkv is bf16) and indexer.cpp run's weights_proj (N 1 → 16
    // tiles).
    add_weight_matmul(t, "compressor_wkv", {5120, 512, hifi4, fp32}, 20, 2);
    add_weight_matmul(t, "compressor_wgate", {5120, 512, hifi4, fp32}, 20, 2);
    add_weight_matmul(t, "indexer_weights_proj", {5120, 32, hifi4, std::nullopt}, 20, 2);
    // Measured only (DRAM-SHARDED spec § Measure-only weights), at their decode calls: indexer.cpp keys and run.
    add_weight_matmul(t, "indexer_wq_b", {1280, 4096, lofi, std::nullopt}, 20, 0);
    add_weight_matmul(t, "indexer_wk", {512, 128, hifi4, std::nullopt}, 20, 0);
    const WeightMatmul engram{6144, 25600, lofi, bf16};
    t.push_back({"engram_wkv/today", 4, 2.0 * 6144 * 25600, [engram](ttnn::MeshDevice& d) {
                     return weight_today(d, engram, R);
                 }});
    for (const std::uint32_t chunks : {1U, 2U, 4U}) {  // one chunk overflows the circular buffers (ds::plan)
        t.push_back(
            {"engram_wkv/ds-w2-" + std::to_string(chunks) + "chunks",
             4,
             2.0 * 6144 * 25600,
             [engram, chunks](ttnn::MeshDevice& d) { return weight_ds(d, engram, 2, chunks, R); }});
    }
    // models/deepseek/dense/engram_add.cpp's wkv: the table's 2 chunks at 2 readers; a prefill block unshards each
    // chunk.
    t.push_back(
        {"engram_wkv/prefill-today",
         2,
         2.0 * 6144 * 25600,
         [engram](ttnn::MeshDevice& d) { return weight_today(d, engram, kChunk); },
         kChunk});
    t.push_back(
        {"engram_wkv/prefill-unshard-2chunks",
         2,
         2.0 * 6144 * 25600,
         [engram](ttnn::MeshDevice& d) { return weight_ds(d, engram, 2, 2, kChunk); },
         kChunk});
}

// ---- Qwen's dense weight matmuls (src/models/qwen4/dense/*.cpp) at the default Device Pack's weight dtypes ---------
// and the stages' x, out and fidelity under the default qwen4.fp32 (QWEN-PERF/FIXES/DENSE-DS-CONFIGS).

struct QwenMatmul {
    std::uint32_t K, N;
    DataType w;  // the Pack's weight dtype
    DataType x, out;
    MathFidelity fidelity;
    std::uint32_t weights = 1;  // weights of one plan per call, x resharded once (the Shared Expert's gate and up)
};

double weight_bytes(const QwenMatmul& m) { return (m.w == DataType::BFLOAT8_B ? 1.0625 : 2.0) * m.K * m.N * m.weights; }

// The stage's call today: ttnn::matmul (as ttnn::linear) per weight on the interleaved weight, into its output.
Case qwen_today(ttnn::MeshDevice& dev, const QwenMatmul& m, std::uint32_t rows) {
    const Tensor x = rnd(dev, {rows, m.K}, m.x);
    std::vector<Tensor> ws, outs;
    for (std::uint32_t i = 0; i < m.weights; ++i) {
        ws.push_back(zeros(dev, {m.K, m.N}, m.w));
        outs.push_back(zeros(dev, {rows, m.N}, m.out));
    }
    return {.run = [=] {
        for (std::size_t i = 0; i < ws.size(); ++i) {
            linear(x, ws[i], m.fidelity, m.out, outs[i]);
        }
    }};
}

// ds::Linear on the weight as Weights loads a table entry at `readers` (in0 counted at x's dtype); `in0_block_w`,
// when set, overrides the plan's (measure-only).
Case qwen_ds(
    ttnn::MeshDevice& dev,
    const QwenMatmul& m,
    std::uint32_t readers,
    std::uint32_t rows,
    std::optional<std::uint32_t> in0_block_w = std::nullopt) {
    ds::Plan p = ds::plan(m.K, m.N, readers, 1, ds::device_facts(dev), m.out, m.w, m.x);
    if (in0_block_w) {
        p.in0_block_w = *in0_block_w;
    }
    const auto lin = std::make_shared<ds::Linear>(dev, p, rows, m.fidelity, m.out);
    const Tensor x = rnd(dev, {rows, m.K}, m.x);
    // Random weights (N padded with zero columns), so the check against today's call on the same values means
    // something: ≈ 1e-7 is fp32 summation order, ≈ 1e-3 a lost x precision.
    const std::uint32_t W = p.chunk_tiles * 32;
    const std::vector<float> wv = normal(std::size_t{m.K} * m.N, 0.02f, 7);
    std::vector<float> padded(std::size_t{m.K} * W, 0.0f);
    for (std::size_t k = 0; k < m.K; ++k) {
        std::copy_n(
            wv.begin() + static_cast<std::ptrdiff_t>(k * m.N),
            m.N,
            padded.begin() + static_cast<std::ptrdiff_t>(k * W));
    }
    const Tensor w_today = upload(dev, wv, {m.K, m.N}, m.w);
    const Tensor w_ds = ttnn::to_memory_config(upload(dev, padded, {m.K, W}, m.w), ds::weight_memory_config(p, dev));
    std::vector<Tensor> ws, outs;
    for (std::uint32_t i = 0; i < m.weights; ++i) {
        ws.push_back(w_ds);
        outs.push_back(zeros(dev, {rows, W}, m.out));
    }
    return {
        .run = [=] { lin->run(x, ws, outs); },
        .check =
            [=] {
                const Tensor today = linear(x, w_today, m.fidelity, m.out);
                return rel_l2(slice(outs[0], {0, 0, 0, 0}, {1, 1, rows, m.N}), today);
            }};
}

// Qwen's lm_head [2048, 248320] bfp8_b in `chunks` DRAM-sharded weights at `readers`, as head.cpp runs it: each
// chunk's output copied back into its page view of one padded fp32 logits tensor, allocated per call (no untilize:
// the tail after the matmul is NARROW-OPS's).
Case qwen_head(
    ttnn::MeshDevice& d,
    std::uint32_t chunks,
    std::uint32_t readers,
    std::optional<std::uint32_t> in0_block_w = std::nullopt) {
    constexpr std::uint32_t K = 2048, vocab = 248320;
    ds::Plan p = ds::plan(K, vocab, readers, chunks, ds::device_facts(d), DataType::FLOAT32, DataType::BFLOAT8_B);
    if (in0_block_w) {
        p.in0_block_w = *in0_block_w;
    }
    const auto lin = std::make_shared<ds::Linear>(d, p, R, MathFidelity::HiFi4, DataType::FLOAT32);
    const Tensor x = rnd(d, {R, K}, DataType::BFLOAT16);
    std::vector<Tensor> ws;
    for (std::uint32_t c = 0; c < p.chunks; ++c) {
        ws.push_back(
            zeros(d, {K, p.chunk_tiles * 32}, DataType::BFLOAT8_B, Layout::TILE, ds::weight_memory_config(p, d)));
    }
    return {.run = [=, &d] {
        const Tensor logits = ttnn::create_device_tensor(
            tt::tt_metal::TensorSpec(
                shape({R, p.chunks * p.chunk_tiles * 32}),
                tt::tt_metal::TensorLayout(DataType::FLOAT32, tt::tt_metal::PageConfig(Layout::TILE), MemoryConfig{})),
            &d);
        std::vector<Tensor> outs;
        outs.reserve(p.chunks);
        for (std::uint32_t c = 0; c < p.chunks; ++c) {
            outs.push_back(
                ttiom::dense::page_view(logits, shape({R, p.chunk_tiles * 32}), std::uint64_t{c} * p.chunk_tiles));
        }
        lin->run(x, ws, outs);
    }};
}

// Per family: today and ds-w1/w2-reshard at R = 32; prefill-today and prefill-unshard-w1/w2 (ds::Linear's R > 32
// path: an interleaved copy of the weight per call) at 2,048 rows. A plan ds::plan refuses prints FAILED eager.
void add_qwen_matmuls(Table& t) {
    const auto hifi2 = MathFidelity::HiFi2, hifi4 = MathFidelity::HiFi4;
    const auto fp32 = DataType::FLOAT32, bf16 = DataType::BFLOAT16, bfp8 = DataType::BFLOAT8_B;
    const std::pair<const char*, QwenMatmul> all[] = {
        // gr.cpp: down_inject [8192, 256 + 128] (N 12 tiles: pads), the final mix's input_mix_weight_down.
        {"qwen_gr_down", {8192, 384, bf16, fp32, fp32, hifi4}},
        {"qwen_gr_final", {8192, 256, bf16, fp32, fp32, hifi4}},
        // gdn.cpp: out_proj, in_proj_z.
        {"qwen_gdn_out", {4096, 2048, bf16, bf16, fp32, hifi4}},
        {"qwen_gdn_z", {2048, 4096, bfp8, bf16, bf16, hifi4}},
        // qsa.cpp: o_proj (gated_ fp32), k_proj (fp32 out), v_proj (bf16 out), the indexer's index_qk_proj (N 20
        // tiles).
        {"qwen_qsa_o", {4096, 2048, bf16, fp32, fp32, hifi4}},
        {"qwen_qsa_k", {2048, 512, bfp8, fp32, fp32, hifi4}},
        {"qwen_qsa_v", {2048, 512, bfp8, fp32, bf16, hifi4}},
        {"qwen_qsa_index_qk", {2048, 640, bfp8, fp32, fp32, hifi4}},
        // shared_expert.cpp: gate_proj and up_proj (two weights of one plan), down_proj.
        {"qwen_se_gate_up", {2048, 512, bfp8, bf16, bf16, hifi2, 2}},
        {"qwen_se_down", {512, 2048, bfp8, bf16, bf16, hifi2}},
    };
    for (const auto& [name, m] : all) {
        const std::string f = name;
        const double bytes = weight_bytes(m);
        t.push_back({f + "/today", 20, bytes, [m](ttnn::MeshDevice& d) { return qwen_today(d, m, R); }});
        for (const std::uint32_t r : {1U, 2U}) {
            t.push_back({f + "/ds-w" + std::to_string(r) + "-reshard", 20, bytes, [m, r](ttnn::MeshDevice& d) {
                             return qwen_ds(d, m, r, R);
                         }});
        }
        t.push_back(
            {f + "/prefill-today", 2, bytes, [m](ttnn::MeshDevice& d) { return qwen_today(d, m, kChunk); }, kChunk});
        for (const std::uint32_t r : {1U, 2U}) {
            t.push_back(
                {f + "/prefill-unshard-w" + std::to_string(r),
                 2,
                 bytes,
                 [m, r](ttnn::MeshDevice& d) { return qwen_ds(d, m, r, kChunk); },
                 kChunk});
        }
    }
    // Measure-only: in0_block_w other than ds::plan's (8 for GR down; 2 for the head).
    const QwenMatmul gr_down = all[0].second;
    for (const std::uint32_t bw : {4U, 16U}) {
        t.push_back(
            {"qwen_gr_down/ds-w1-reshard-bw" + std::to_string(bw),
             20,
             weight_bytes(gr_down),
             [gr_down, bw](ttnn::MeshDevice& d) { return qwen_ds(d, gr_down, 1, R, bw); }});
    }
    const double head_bytes = 1.0625 * 2048 * 248320;
    t.push_back({"qwen_head/today", 4, head_bytes, [](ttnn::MeshDevice& d) { return qwen_head(d, 5, 2); }});
    for (const std::uint32_t chunks : {4U, 5U, 6U, 7U}) {
        for (const std::uint32_t r : {1U, 2U}) {
            t.push_back(
                {"qwen_head/ds-" + std::to_string(chunks) + "chunks-w" + std::to_string(r),
                 4,
                 head_bytes,
                 [chunks, r](ttnn::MeshDevice& d) { return qwen_head(d, chunks, r); }});
        }
    }
    for (const std::uint32_t bw : {1U, 4U, 8U}) {
        t.push_back({"qwen_head/ds-5chunks-w2-bw" + std::to_string(bw), 4, head_bytes, [bw](ttnn::MeshDevice& d) {
                         return qwen_head(d, 5, 2, bw);
                     }});
    }
}

// ---- wo_a: the grouped [1,8,R,4096] · [1,8,4096,1024] (attention.cpp) ---------------------------------------------

Case wo_a_today(ttnn::MeshDevice& d, std::uint32_t rows) {
    const Tensor a = rnd(d, {1, 8, rows, 4096}, DataType::BFLOAT16);
    const Tensor w = zeros(d, {1, 8, 4096, 1024}, DataType::BFLOAT16);
    const Tensor o = zeros(d, {1, 8, rows, 1024}, DataType::BFLOAT16);
    const auto lofi = matmul_config(MathFidelity::LoFi);
    return {.run = [=] { ds::batched_matmul(a, w, lofi, o); }};
}

// The weight height-sharded over the banks, one group per bank (ds::plan_batched), through ds::BatchedLinear; with
// `direct`, today's ttnn::matmul on that weight.
Case wo_a_ds(ttnn::MeshDevice& d, std::uint32_t rows, bool direct = false) {
    const ds::BatchedPlan p = ds::plan_batched(8, 4096, 1024, ds::device_facts(d));
    const auto lin = std::make_shared<ds::BatchedLinear>(d, p, rows, MathFidelity::LoFi);
    const Tensor a = rnd(d, {1, 8, rows, 4096}, DataType::BFLOAT16);
    const Tensor w =
        zeros(d, {1, 8, 4096, 1024}, DataType::BFLOAT16, Layout::TILE, ds::batched_weight_memory_config(p, d));
    const Tensor o = zeros(d, {1, 8, rows, 1024}, DataType::BFLOAT16);
    const auto lofi = matmul_config(MathFidelity::LoFi);
    if (direct) {
        return {.run = [=] { ds::batched_matmul(a, w, lofi, o); }};
    }
    return {.run = [=] { lin->run(a, w, o); }};
}

void add_wo_a(Table& t) {
    const double bytes = 2.0 * 8 * 4096 * 1024;
    t.push_back({"wo_a/today", 10, bytes, [](ttnn::MeshDevice& d) { return wo_a_today(d, R); }});
    t.push_back({"wo_a/batched-ds-bw4-reshard", 10, bytes, [](ttnn::MeshDevice& d) { return wo_a_ds(d, R); }});
    t.push_back({"wo_a/eight-separate", 10, bytes, [](ttnn::MeshDevice& d) {
                     std::vector<Tensor> as, ws, os;
                     for (int g = 0; g < 8; ++g) {
                         as.push_back(rnd(d, {R, 4096}, DataType::BFLOAT16));
                         ws.push_back(zeros(d, {4096, 1024}, DataType::BFLOAT16));
                         os.push_back(zeros(d, {R, 1024}, DataType::BFLOAT16));
                     }
                     return Case{.run = [=] {
                         for (std::size_t g = 0; g < 8; ++g) {
                             linear(as[g], ws[g], MathFidelity::LoFi, std::nullopt, os[g]);
                         }
                     }};
                 }});
    t.push_back({"wo_a/prefill-today", 2, bytes, [](ttnn::MeshDevice& d) { return wo_a_today(d, kChunk); }, kChunk});
    t.push_back(
        {"wo_a/prefill-direct", 2, bytes, [](ttnn::MeshDevice& d) { return wo_a_ds(d, kChunk, true); }, kChunk});
    t.push_back({"wo_a/prefill-unshard", 2, bytes, [](ttnn::MeshDevice& d) { return wo_a_ds(d, kChunk); }, kChunk});
}

// ---- head: [R,5120] · [5120,129280] fp32 HiFi4 (head.cpp) ---------------------------------------------------------

constexpr std::uint32_t kDim = 5120, kVocab = 129280;

void add_head(Table& t) {
    const double bytes = 2.0 * kDim * kVocab;
    const WeightMatmul head{kDim, kVocab, MathFidelity::HiFi4, DataType::FLOAT32};
    t.push_back({"head/today", 4, bytes, [head](ttnn::MeshDevice& d) {
                     const Tensor x = rnd(d, {R, kDim}, DataType::BFLOAT16);
                     const Tensor w = zeros(d, {kDim, kVocab}, DataType::BFLOAT16);
                     return Case{.run = [=] { linear(x, w, head.fidelity, head.out_dtype); }};
                 }});
    // N in `chunks` DRAM-sharded weights (the whole N's output does not fit the cores' L1), 2 readers per bank.
    for (const std::uint32_t chunks : {8U, 10U}) {
        t.push_back(
            {"head/ds-" + std::to_string(chunks) + "chunks-w2-reshard", 4, bytes, [head, chunks](ttnn::MeshDevice& d) {
                 return weight_ds(d, head, 2, chunks, R);
             }});
    }
    // As head.cpp: each chunk's output copied into its page view of one padded [32, chunks · chunk] fp32 logits
    // buffer, allocated per call, then the untilize of the vocabulary's pages (head_tail/untilize's work).
    t.push_back(
        {"head/ds-8chunks-view", 4, bytes, [head](ttnn::MeshDevice& d) {
             const ds::Plan p = ds::plan(kDim, kVocab, 2, 8, ds::device_facts(d), DataType::FLOAT32);
             const auto lin = std::make_shared<ds::Linear>(d, p, R, head.fidelity, DataType::FLOAT32);
             const Tensor x = rnd(d, {R, kDim}, DataType::BFLOAT16);
             std::vector<Tensor> ws;
             ws.reserve(p.chunks);
             for (std::uint32_t c = 0; c < p.chunks; ++c) {
                 ws.push_back(zeros(
                     d, {kDim, p.chunk_tiles * 32}, DataType::BFLOAT16, Layout::TILE, ds::weight_memory_config(p, d)));
             }
             return Case{.run = [=, &d] {
                 const Tensor logits = ttnn::create_device_tensor(
                     tt::tt_metal::TensorSpec(
                         shape({R, p.chunks * p.chunk_tiles * 32}),
                         tt::tt_metal::TensorLayout(
                             DataType::FLOAT32, tt::tt_metal::PageConfig(Layout::TILE), MemoryConfig{})),
                     &d);
                 std::vector<Tensor> outs;
                 outs.reserve(p.chunks);
                 for (std::uint32_t c = 0; c < p.chunks; ++c) {
                     outs.push_back(ttiom::dense::page_view(
                         logits, shape({R, p.chunk_tiles * 32}), std::uint64_t{c} * p.chunk_tiles));
                 }
                 lin->run(x, ws, outs);
                 ttnn::untilize(ttiom::dense::page_view(logits, shape({R, kVocab})));
             }};
         }});
}

// ---- HC's mixes projection: x [R,20480] (bf16 hi, lo) · fn [20480,24] (hi, lo), fp32 HiFi4 (mix_projection) --------

constexpr std::uint32_t kStreamsW = 4 * kDim;  // 20480
constexpr auto kMixes = static_cast<std::uint32_t>(hc::kMixes);
constexpr auto kPitch =
    static_cast<std::uint32_t>(ttiom::dense::kColumnPitch);  // the mixes' column pitch (sinkhorn.hpp)

float bf16_value(std::uint16_t bits) { return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16); }

// x and fn split into bf16 halves on the host (ttiom::dense::split_bf16), as hc_reference::mix_projection and the
// loader do; kept as the fp32 values of the halves so that they can be stacked and padded.
struct MixOperands {
    std::vector<float> x_hi, x_lo, fn_hi, fn_lo;  // [R, 20480], [20480, 24]

    MixOperands() {
        const auto halves = [](const std::vector<float>& v, std::vector<float>& hi, std::vector<float>& lo) {
            std::vector<std::uint16_t> h(v.size()), l(v.size());
            ttiom::dense::split_bf16(v, h, l);
            hi.resize(v.size());
            lo.resize(v.size());
            std::transform(h.begin(), h.end(), hi.begin(), bf16_value);
            std::transform(l.begin(), l.end(), lo.begin(), bf16_value);
        };
        halves(normal(std::size_t{R} * kStreamsW, 1.0f, 1), x_hi, x_lo);
        halves(normal(std::size_t{kStreamsW} * kMixes, 0.02f, 2), fn_hi, fn_lo);
    }
};

Tensor project(const Tensor& a, const Tensor& b, const std::optional<Tensor>& out) {
    return linear(a, b, MathFidelity::HiFi4, DataType::FLOAT32, out);
}

struct MixTensors {
    Tensor xh, xl, fh, fl, m;  // m: today's [R,24] fp32 result

    MixTensors(ttnn::MeshDevice& d, const MixOperands& o) :
        xh(upload(d, o.x_hi, {R, kStreamsW}, DataType::BFLOAT16)),
        xl(upload(d, o.x_lo, {R, kStreamsW}, DataType::BFLOAT16)),
        fh(upload(d, o.fn_hi, {kStreamsW, kMixes}, DataType::BFLOAT16)),
        fl(upload(d, o.fn_lo, {kStreamsW, kMixes}, DataType::BFLOAT16)),
        m(zeros(d, {R, kMixes}, DataType::FLOAT32)) {}

    // today: hi·hi + hi·lo + lo·hi, as hc::mixes
    void today() const {
        project(xh, fh, m);
        ttnn::add(m, project(xh, fl, std::nullopt), std::nullopt, std::nullopt, m);
        ttnn::add(m, project(xl, fh, std::nullopt), std::nullopt, std::nullopt, m);
    }
};

void add_hc_mixes(Table& t) {
    t.push_back({"hc_mixes/today-3mm-2add", 20, 0, [](ttnn::MeshDevice& d) {
                     const auto m = std::make_shared<MixTensors>(d, MixOperands());
                     return Case{.run = [m] { m->today(); }};
                 }});
    t.push_back({"hc_mixes/one-matmul", 20, 0, [](ttnn::MeshDevice& d) {
                     const auto m = std::make_shared<MixTensors>(d, MixOperands());
                     return Case{.run = [m] { project(m->xh, m->fh, m->m); }};
                 }});
    // K split S ways by page views ([1,S,R,K/S] · [1,S,K/S,24], batched), the partials summed over the batch.
    for (const std::uint32_t S : {10U, 20U, 40U}) {
        t.push_back({"hc_mixes/ksplit-S" + std::to_string(S), 20, 0, [S](ttnn::MeshDevice& d) {
                         const auto m = std::make_shared<MixTensors>(d, MixOperands());
                         const std::uint32_t Kc = kStreamsW / S;
                         const PageView xhv = page_view(m->xh, {1, S, R, Kc}), xlv = page_view(m->xl, {1, S, R, Kc});
                         const PageView fhv = page_view(m->fh, {1, S, Kc, kMixes}),
                                        flv = page_view(m->fl, {1, S, Kc, kMixes});
                         const Tensor out = zeros(d, {R, kMixes}, DataType::FLOAT32);
                         const auto run = [=] {
                             const auto part = [](const Tensor& a, const Tensor& b) {
                                 return ttnn::sum(
                                     ttnn::matmul(
                                         a,
                                         b,
                                         false,
                                         false,
                                         std::nullopt,
                                         DataType::FLOAT32,
                                         std::nullopt,
                                         std::nullopt,
                                         matmul_config(MathFidelity::HiFi4)),
                                     1,
                                     true);
                             };
                             const Tensor a = part(xhv.view, fhv.view), b = part(xhv.view, flv.view),
                                          c = part(xlv.view, fhv.view);
                             ttnn::add(a, b, std::nullopt, std::nullopt, out);
                             ttnn::add(out, c, std::nullopt, std::nullopt, out);
                         };
                         return Case{.run = run, .check = [m, run, out] {
                                         m->today();
                                         run();
                                         return rel_l2(out, m->m);
                                     }};
                     }});
    }
    // The three products as one: [x_hi; x_lo] [2R,20480] · [fn_hi | fn_lo] [20480,64] (each half in its own 32
    // columns, so every slice starts on a tile), hi·hi + hi·lo + lo·hi taken from three of the 4 output tiles.
    const auto stacked = [](ttnn::MeshDevice& d, bool with_sum) {
        const MixOperands o;
        const auto m = std::make_shared<MixTensors>(d, o);
        std::vector<float> xs(o.x_hi);
        xs.insert(xs.end(), o.x_lo.begin(), o.x_lo.end());
        std::vector<float> fs(std::size_t{kStreamsW} * 64, 0.0f);
        for (std::size_t k = 0; k < kStreamsW; ++k) {
            for (std::size_t j = 0; j < kMixes; ++j) {
                fs[(k * 64) + j] = o.fn_hi[(k * kMixes) + j];
                fs[(k * 64) + 32 + j] = o.fn_lo[(k * kMixes) + j];
            }
        }
        const Tensor x2 = upload(d, std::move(xs), {2 * R, kStreamsW}, DataType::BFLOAT16);
        const Tensor f2 = upload(d, std::move(fs), {kStreamsW, 64}, DataType::BFLOAT16);
        const Tensor out4 = zeros(d, {2 * R, 64}, DataType::FLOAT32);
        const Tensor out = zeros(d, {R, kMixes}, DataType::FLOAT32);
        const auto run = [=](bool sum) {
            project(x2, f2, out4);
            if (sum) {
                ttnn::add(
                    slice(out4, {0, 0, 0, 0}, {1, 1, R, kMixes}),
                    slice(out4, {0, 0, 0, 32}, {1, 1, R, 32 + kMixes}),
                    std::nullopt,
                    std::nullopt,
                    out);
                ttnn::add(out, slice(out4, {0, 0, R, 0}, {1, 1, 2 * R, kMixes}), std::nullopt, std::nullopt, out);
            }
        };
        return Case{
            .run = [run, with_sum] { run(with_sum); },
            .check =
                [m, run, out] {
                    m->today();
                    run(true);
                    return rel_l2(out, m->m);
                }};
    };
    t.push_back({"hc_mixes/stacked", 20, 0, [stacked](ttnn::MeshDevice& d) { return stacked(d, true); }});
    t.push_back({"hc_mixes/stacked-matmul", 20, 0, [stacked](ttnn::MeshDevice& d) { return stacked(d, false); }});
}

// ---- hc_mixes op: ttiom::ops::hc_mixes against the composite it replaced (hc_reference::mix_projection) ------------

struct HcMixesOp {
    static constexpr float kEps = 1e-6f;  // norm_eps
    Tensor streams, fn_hi, fn_lo, mixes, x_hi, x_lo, today;

    HcMixesOp(ttnn::MeshDevice& d, std::uint32_t rows) :
        streams(rnd(d, {rows, kStreamsW}, DataType::FLOAT32)),
        fn_hi(zeros(d, {kStreamsW, kMixes}, DataType::BFLOAT16)),
        fn_lo(zeros(d, {kStreamsW, kMixes}, DataType::BFLOAT16)),
        mixes(zeros(d, {rows, kMixes}, DataType::FLOAT32)),
        x_hi(zeros(d, {rows, kStreamsW}, DataType::BFLOAT16)),
        x_lo(zeros(d, {rows, kStreamsW}, DataType::BFLOAT16)),
        today(zeros(d, {rows, kMixes}, DataType::FLOAT32)) {
        const MixOperands o;
        fn_hi = upload(d, o.fn_hi, {kStreamsW, kMixes}, DataType::BFLOAT16);
        fn_lo = upload(d, o.fn_lo, {kStreamsW, kMixes}, DataType::BFLOAT16);
    }

    void op(std::uint32_t chunks) const { ttiom::ops::detail::hc_mixes(streams, fn_hi, fn_lo, kEps, mixes, chunks); }

    void composite() const { hc_reference::mix_projection(streams, fn_hi, fn_lo, kEps, x_hi, x_lo, today); }
};

// op-*: the op at the grid's default C (check: rel L2 to the composite); op-r32-c<C>: the C sweep at R = 32.
void add_hc_mixes_op(Table& t) {
    const auto op = [](std::uint32_t rows, std::uint32_t chunks) {
        return [rows, chunks](ttnn::MeshDevice& d) {
            const auto m = std::make_shared<HcMixesOp>(d, rows);
            return Case{
                .run = [m, chunks] { m->op(chunks); },
                .check =
                    [m, chunks] {
                        m->op(chunks);
                        m->composite();
                        return rel_l2(m->mixes, m->today);
                    }};
        };
    };
    for (const std::uint32_t rows : {R, kChunk}) {
        const std::string at = rows == R ? "r32" : "r2048";
        const int reps = rows == R ? 20 : 4;
        t.push_back({"hc_mixes/op-" + at, reps, 0, op(rows, 0), rows});
        t.push_back(
            {"hc_mixes/composite-" + at,
             reps,
             0,
             [rows](ttnn::MeshDevice& d) {
                 const auto m = std::make_shared<HcMixesOp>(d, rows);
                 return Case{.run = [m] { m->composite(); }};
             },
             rows});
    }
    for (const std::uint32_t chunks : {20U, 32U, 40U, 80U}) {
        t.push_back({"hc_mixes/op-r32-c" + std::to_string(chunks), 20, 0, op(R, chunks), R});
    }
}

// ---- rms: rms_scale's Σ x² over a row of fp32 (hc.cpp rms_scale) -------------------------------------------------

void add_rms(Table& t) {
    const auto sumsq = [](const Tensor& x) { return ttnn::sum(ttnn::multiply(x, x), -1, true); };
    t.push_back({"rms/today", 20, 0, [sumsq](ttnn::MeshDevice& d) {
                     const Tensor x = rnd(d, {R, kStreamsW}, DataType::FLOAT32);
                     return Case{.run = [=] { sumsq(x); }};
                 }});
    // Row sums of S page-view slices [1,S,R,20480/S], then the sum over the S.
    for (const std::uint32_t S : {20U, 40U}) {
        t.push_back({"rms/ksplit-S" + std::to_string(S), 20, 0, [S, sumsq](ttnn::MeshDevice& d) {
                         const Tensor x = rnd(d, {R, kStreamsW}, DataType::FLOAT32);
                         const PageView xv = page_view(x, {1, S, R, kStreamsW / S});
                         return Case{
                             .run = [=] { ttnn::sum(sumsq(xv.view), 1, true); },
                             .check = [=] { return rel_l2(ttnn::sum(sumsq(xv.view), 1, true), sumsq(x)); }};
                     }});
    }
    // A 5120-wide row (block_norm's statistic), for reference.
    t.push_back({"sum5120/today", 20, 0, [sumsq](ttnn::MeshDevice& d) {
                     const Tensor x = rnd(d, {R, kDim}, DataType::FLOAT32);
                     return Case{.run = [=] { sumsq(x); }};
                 }});
    t.push_back({"sum5120/ksplit-S5", 20, 0, [sumsq](ttnn::MeshDevice& d) {
                     const Tensor x = rnd(d, {R, kDim}, DataType::FLOAT32);
                     const PageView xv = page_view(x, {1, 5, R, kDim / 5});
                     return Case{
                         .run = [=] { ttnn::sum(sumsq(xv.view), 1, true); },
                         .check = [=] { return rel_l2(ttnn::sum(sumsq(xv.view), 1, true), sumsq(x)); }};
                 }});
}

// ---- hc_column: the composites' column(mix, c) and the products with it (hc_reference pre, post) -------------------

void add_hc_column(Table& t) {
    // today: hc_reference::column of a mix at the column pitch, a tile-aligned slice
    t.push_back({"hc_column/today", 20, 0, [](ttnn::MeshDevice& d) {
                     const Tensor mix = rnd(d, {R, 4 * kPitch}, DataType::FLOAT32);
                     return Case{.run = [=] { hc_reference::column(mix, 2); }};
                 }});
    // unaligned: the slice of a [R,4] fp32 mix before the pitch (untilize, slice, tilize inside the op)
    t.push_back({"hc_column/unaligned", 20, 0, [](ttnn::MeshDevice& d) {
                     const Tensor mix = rnd(d, {R, 4}, DataType::FLOAT32);
                     return Case{.run = [=] { slice(mix, {0, 0, 0, 2}, {1, 1, R, 3}); }};
                 }});
    const auto operands = [](ttnn::MeshDevice& d) {
        const Tensor mix = rnd(d, {R, 4 * kPitch}, DataType::FLOAT32);
        return std::array<Tensor, 3>{
            rnd(d, {R, kDim}, DataType::FLOAT32), hc_reference::column(mix, 2), zeros(d, {R, kDim}, DataType::FLOAT32)};
    };
    t.push_back({"hc_column/multiply", 20, 0, [operands](ttnn::MeshDevice& d) {
                     const auto [x, col, y] = operands(d);
                     return Case{.run = [=] { ttnn::multiply(x, col, std::nullopt, std::nullopt, y); }};
                 }});
    t.push_back({"hc_column/addcmul", 20, 0, [operands](ttnn::MeshDevice& d) {
                     const auto [x, col, y] = operands(d);
                     return Case{.run = [=] { ttnn::addcmul(y, x, col, 1.0f, std::nullopt, y); }};
                 }});
}

// ---- hc: the engine's own HC functions at R = 32, so a baseline follows the code -----------------------------------

void add_hc(Table& t) {
    constexpr float kEps = 1e-6f;  // norm_eps, hc_eps
    t.push_back({"hc/pre", 20, 0, [](ttnn::MeshDevice& d) {
                     const Tensor streams = rnd(d, {R, kStreamsW}, DataType::FLOAT32);
                     const Tensor mix = rnd(d, {R, 4 * kPitch}, DataType::FLOAT32, 0.5f);
                     const Tensor out = zeros(d, {R, kDim}, DataType::FLOAT32);
                     return Case{.run = [=] { hc::pre(streams, mix, out); }};
                 }});
    t.push_back({"hc/post", 20, 0, [](ttnn::MeshDevice& d) {
                     const Tensor x = rnd(d, {R, kDim}, DataType::BFLOAT16);
                     const Tensor residual = rnd(d, {R, kStreamsW}, DataType::FLOAT32);
                     const Tensor post = rnd(d, {R, 4 * kPitch}, DataType::FLOAT32, 0.5f);
                     const Tensor comb = rnd(d, {R, 16 * kPitch}, DataType::FLOAT32, 0.25f);
                     const Tensor out = zeros(d, {R, kStreamsW}, DataType::FLOAT32);
                     return Case{.run = [=] { hc::post(x, residual, post, comb, out); }};
                 }});
    t.push_back({"hc/rms_scale", 20, 0, [](ttnn::MeshDevice& d) {
                     const Tensor streams = rnd(d, {R, kStreamsW}, DataType::FLOAT32);
                     return Case{.run = [=] { hc::rms_scale(streams, kEps); }};
                 }});
    // The whole of Block.hc_mixes: the hc_mixes op and the Sinkhorn split (20 iterations, compiled
    // in; scale and base are runtime arguments, so their values do not change the time).
    t.push_back(
        {"hc/mixes", 20, 0, [](ttnn::MeshDevice& d) {
             const MixOperands o;
             const Tensor streams = rnd(d, {R, kStreamsW}, DataType::FLOAT32);
             const Tensor fn_hi = upload(d, o.fn_hi, {kStreamsW, kMixes}, DataType::BFLOAT16);
             const Tensor fn_lo = upload(d, o.fn_lo, {kStreamsW, kMixes}, DataType::BFLOAT16);
             const Tensor m = zeros(d, {R, kMixes}, DataType::FLOAT32);
             const Tensor pre = zeros(d, {R, 4 * kPitch}, DataType::FLOAT32);
             const Tensor post = zeros(d, {R, 4 * kPitch}, DataType::FLOAT32);
             const Tensor comb = zeros(d, {R, 16 * kPitch}, DataType::FLOAT32);
             ttiom::ops::SinkhornParams params{.scale = {1.0f, 1.0f, 1.0f}, .base = {}, .iters = 20, .eps = kEps};
             return Case{.run = [=] {
                 hc::mixes(streams, {.fn_hi = fn_hi, .fn_lo = fn_lo, .sinkhorn = params}, kEps, m, pre, post, comb);
             }};
         }});
}

// ---- the head's tail: logits untilize + copy, argmax (head.cpp:106-108) -------------------------------------------

void add_head_tail(Table& t) {
    t.push_back({"head_tail/untilize-copy", 10, 0, [](ttnn::MeshDevice& d) {
                     const Tensor logits = rnd(d, {R, kVocab}, DataType::FLOAT32);
                     const Tensor rm = zeros(d, {R, kVocab}, DataType::FLOAT32, Layout::ROW_MAJOR);
                     return Case{.run = [=] { ttnn::copy(ttnn::untilize(logits), rm); }};
                 }});
    t.push_back({"head_tail/untilize", 10, 0, [](ttnn::MeshDevice& d) {
                     const Tensor logits = rnd(d, {R, kVocab}, DataType::FLOAT32);
                     return Case{.run = [=] { ttnn::untilize(logits); }};
                 }});
    t.push_back({"argmax/today-32rows", 4, 0, [](ttnn::MeshDevice& d) {
                     const Tensor rm = rnd(d, {R, kVocab}, DataType::FLOAT32, 1.0f, Layout::ROW_MAJOR);
                     const Tensor am = zeros(d, {R, 1}, DataType::UINT32, Layout::ROW_MAJOR);
                     return Case{.run = [=] { ttnn::argmax(rm, -1, true, std::nullopt, std::nullopt, am); }};
                 }});
    t.push_back({"argmax/one-row", 10, 0, [](ttnn::MeshDevice& d) {
                     const Tensor rm = rnd(d, {1, kVocab}, DataType::FLOAT32, 1.0f, Layout::ROW_MAJOR);
                     const Tensor am = zeros(d, {1, 1}, DataType::UINT32, Layout::ROW_MAJOR);
                     return Case{.run = [=] { ttnn::argmax(rm, -1, true, std::nullopt, std::nullopt, am); }};
                 }});
    t.push_back({"argmax/slice-row0", 10, 0, [](ttnn::MeshDevice& d) {
                     const Tensor rm = rnd(d, {R, kVocab}, DataType::FLOAT32, 1.0f, Layout::ROW_MAJOR);
                     const Tensor am = zeros(d, {1, 1}, DataType::UINT32, Layout::ROW_MAJOR);
                     return Case{.run = [=] {
                         ttnn::argmax(
                             slice(rm, {0, 0, 0, 0}, {1, 1, 1, kVocab}), -1, true, std::nullopt, std::nullopt, am);
                     }};
                 }});
}

// ---- tile_row_read: ttiom::ops::read_tile_rows of Qwen's fp32 TILE logits [32, 248,320] (OP-TILE-ROW-READ) -------
// row1: H's head row into [1, vocab]; rows<n>: rows [0, n) into [n, vocab] (row by row below
// tile_row_read_dense_rows, else dense); against today's untilize + copy and an
// untilize transient + write_rows of one row, at the same vocabulary (head_tail/* is at DeepSeek's).

void add_tile_row_read(Table& t) {
    constexpr std::uint32_t vocab = 248'320;  // Qwen's
    // n rows: H's head row (the step's last) into [1, vocab] at n = 1, else rows [0, n) into [n, vocab].
    const auto table = [](ttnn::MeshDevice& d, std::uint32_t n) {
        std::vector<std::uint32_t> v(R, ttiom::ops::skip_row);
        if (n == 1) {
            v[R - 1] = 0;
        } else {
            std::iota(v.begin(), v.begin() + n, 0U);
        }
        const tt::tt_metal::TensorSpec spec(
            ttnn::Shape({R}),
            tt::tt_metal::TensorLayout(DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        return Tensor::from_vector(std::move(v), spec, &d);
    };
    for (const std::uint32_t n : {1U, 2U, 3U, 4U, 8U, R}) {
        const std::string name = n == 1 ? "tile_row_read/row1" : "tile_row_read/rows" + std::to_string(n);
        t.push_back({name, 10, 0, [=](ttnn::MeshDevice& d) {
                         const Tensor logits = rnd(d, {R, vocab}, DataType::FLOAT32);
                         const Tensor rows = table(d, n);
                         const Tensor out = zeros(d, {n, vocab}, DataType::FLOAT32, Layout::ROW_MAJOR);
                         const Tensor want = zeros(d, {n, vocab}, DataType::FLOAT32, Layout::ROW_MAJOR);
                         return Case{
                             .run = [=] { ttiom::ops::read_tile_rows(logits, rows, out); },
                             .differing =
                                 [=] {
                                     ttiom::ops::write_rows(ttnn::untilize(logits), rows, want, 0);
                                     ttiom::ops::read_tile_rows(logits, rows, out);
                                     return differing(out, want);
                                 },
                             .against = "untilize",
                             .bound = 0};
                     }});
    }
    t.push_back({"tile_row_read/untilize-copy", 10, 0, [](ttnn::MeshDevice& d) {
                     const Tensor logits = rnd(d, {R, vocab}, DataType::FLOAT32);
                     const Tensor rm = zeros(d, {R, vocab}, DataType::FLOAT32, Layout::ROW_MAJOR);
                     return Case{.run = [=] { ttnn::copy(ttnn::untilize(logits), rm); }};
                 }});
    t.push_back({"tile_row_read/untilize-write_rows", 10, 0, [=](ttnn::MeshDevice& d) {
                     const Tensor logits = rnd(d, {R, vocab}, DataType::FLOAT32);
                     const Tensor rows = table(d, true);
                     const Tensor out = zeros(d, {1, vocab}, DataType::FLOAT32, Layout::ROW_MAJOR);
                     return Case{.run = [=] { ttiom::ops::write_rows(ttnn::untilize(logits), rows, out, 0); }};
                 }});
}

// ---- qwen_*: Qwen's narrow decode ops (NARROW-OPS), at R = 32 and the Pack's dtypes (a, b, the SE gate and the
// router bf16) -------------------------------------------------------------------------------------------------------
// qwen_gdn_ab (gdn.cpp project: in_proj_a and in_proj_b), qwen_se_scalar_gate (shared_expert.cpp's g), qwen_router
// (router.cpp's logits) and qwen_router_softmax: x [32, 2,048] bf16, fp32 out at HiFi4, as Qwen's stages call
// ttnn::matmul. A merged variant's columns are checked bitwise against the separate calls. qwen_rope32: qsa.cpp
// rope32's two x·trans64 matmuls at H heads. qwen_head_tail: head.cpp after lm_head at Qwen's vocabulary.

constexpr std::uint32_t kQwenWidth = 2048, kQwenExperts = 256, kQwenVocab = 248320, kQwenRot = 64;

void qwen_matmul(
    const Tensor& a, const Tensor& w, const Tensor& out, const std::optional<mm::MatmulProgramConfig>& config = {}) {
    ttnn::matmul(
        a,
        w,
        false,
        false,
        std::nullopt,
        out.dtype(),
        config,
        std::nullopt,
        matmul_config(MathFidelity::HiFi4),
        std::nullopt,
        std::nullopt,
        out);
}

// A 1-D multicast-in0 config for one tile row of x and one output tile per core, x's K in blocks of `block` tiles
// (the variants' -bw<block>).
mm::MatmulProgramConfig one_row_config(ttnn::MeshDevice& d, std::uint32_t block) {
    return mm::MatmulMultiCoreReuseMultiCast1DProgramConfig{
        .compute_with_storage_grid_size = d.compute_with_storage_grid_size(),
        .in0_block_w = block,
        .out_subblock_h = 1,
        .out_subblock_w = 1,
        .out_block_h = 1,
        .out_block_w = 1,
        .per_core_M = 1,
        .per_core_N = 1,
        .fuse_batch = true,
        .fused_activation = std::nullopt,
        .mcast_in0 = true};
}

std::optional<mm::MatmulProgramConfig> block_config(ttnn::MeshDevice& d, std::uint32_t block) {
    return block == 0 ? std::nullopt : std::optional(one_row_config(d, block));
}

std::string block_tag(std::uint32_t block) { return block == 0 ? "" : "-bw" + std::to_string(block); }

std::uint32_t dram_banks(ttnn::MeshDevice& d) { return d.allocator()->get_num_banks(BufferType::DRAM); }

// Bits differing between columns [from, from + width) of t (a [R, ·] TILE) and want.
std::size_t columns_differing(const Tensor& t, std::uint32_t from, std::uint32_t width, const Tensor& want) {
    return differing(slice(t, {0, 0, 0, from}, {1, 1, R, from + width}), want);
}

// Host: [K, n_i] row-major blocks side by side at tile column offsets `at` (in columns), zeros elsewhere, width
// `width`.
std::vector<float> side_by_side(
    std::uint32_t K,
    std::uint32_t width,
    const std::vector<std::pair<std::uint32_t, const std::vector<float>*>>& blocks,
    const std::vector<std::uint32_t>& widths) {
    std::vector<float> out(std::size_t{K} * width, 0.0f);
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        const auto [at, v] = blocks[i];
        for (std::uint32_t k = 0; k < K; ++k) {
            std::copy_n(
                v->begin() + std::ptrdiff_t{k} * widths[i], widths[i], out.begin() + std::ptrdiff_t{k} * width + at);
        }
    }
    return out;
}

void add_qwen_gdn_ab(Table& t) {
    constexpr std::uint32_t kN = 32;
    const double bytes = 2.0 * 2 * kQwenWidth * kN;
    struct Ab {
        std::vector<float> va, vb;
        Tensor x, wa, wb, a, b;
    };
    const auto ab = [](ttnn::MeshDevice& d) {
        std::vector<float> va = normal(kQwenWidth * kN, 0.02f, 11), vb = normal(kQwenWidth * kN, 0.02f, 12);
        const Tensor wa = upload(d, va, {kQwenWidth, kN}, DataType::BFLOAT16);
        const Tensor wb = upload(d, vb, {kQwenWidth, kN}, DataType::BFLOAT16);
        return Ab{
            std::move(va),
            std::move(vb),
            rnd(d, {R, kQwenWidth}, DataType::BFLOAT16),
            wa,
            wb,
            zeros(d, {R, kN}, DataType::FLOAT32),
            zeros(d, {R, kN}, DataType::FLOAT32)};
    };
    t.push_back({"qwen_gdn_ab/today-2calls", 20, bytes, [ab](ttnn::MeshDevice& d) {
                     const Ab o = ab(d);
                     return Case{.run = [=] {
                         qwen_matmul(o.x, o.wa, o.a);
                         qwen_matmul(o.x, o.wb, o.b);
                     }};
                 }});
    // a at tile column 0 and b at tile column `gap` + 1 of one weight, the rest zero; the output's columns checked
    // bitwise against the two calls. gap 0: [2,048, 64]; gap banks − 1: b's output tile is page `banks`, so a and b
    // are page views of one DRAM-interleaved output (a view starts in bank 0), what the stage can use.
    std::vector<std::pair<bool, std::uint32_t>> variants = {{false, 0}, {true, 0}};
    for (const std::uint32_t block : {2U, 4U, 8U, 16U, 32U, 64U}) {
        variants.emplace_back(true, block);
    }
    for (const auto [aligned, block] : variants) {
        t.push_back(
            {std::string("qwen_gdn_ab/merged") + (aligned ? "-bank-aligned" : "") + block_tag(block),
             20,
             bytes,
             [ab, aligned, block](ttnn::MeshDevice& d) {
                 const Ab o = ab(d);
                 const std::uint32_t b_tile = aligned ? dram_banks(d) : 1, width = (b_tile + 1) * kN;
                 const Tensor w = upload(
                     d,
                     side_by_side(kQwenWidth, width, {{0, &o.va}, {b_tile * kN, &o.vb}}, {kN, kN}),
                     {kQwenWidth, width},
                     DataType::BFLOAT16);
                 const Tensor out = zeros(d, {R, width}, DataType::FLOAT32);
                 const std::optional<mm::MatmulProgramConfig> config = block_config(d, block);
                 return Case{
                     .run = [=] { qwen_matmul(o.x, w, out, config); },
                     .differing =
                         [=] {
                             qwen_matmul(o.x, o.wa, o.a);
                             qwen_matmul(o.x, o.wb, o.b);
                             return columns_differing(out, 0, kN, o.a) + columns_differing(out, b_tile * kN, kN, o.b);
                         }};
             }});
    }
    const WeightMatmul one{kQwenWidth, kN, MathFidelity::HiFi4, DataType::FLOAT32};
    for (const std::uint32_t r : {1U, 2U}) {
        t.push_back({"qwen_gdn_ab/ds-w" + std::to_string(r) + "-2calls", 20, bytes, [one, r](ttnn::MeshDevice& d) {
                         const Case a = weight_ds(d, one, r, 1, R), b = weight_ds(d, one, r, 1, R);
                         return Case{.run = [=] {
                             a.run();
                             b.run();
                         }};
                     }});
    }
}

void add_qwen_router(Table& t) {
    const double se_bytes = 2.0 * kQwenWidth, router_bytes = 2.0 * kQwenWidth * kQwenExperts;
    t.push_back({"qwen_se_scalar_gate/today", 20, se_bytes, [](ttnn::MeshDevice& d) {
                     const Tensor x = rnd(d, {R, kQwenWidth}, DataType::BFLOAT16);
                     const Tensor w = upload(d, normal(kQwenWidth, 0.02f, 13), {kQwenWidth, 1}, DataType::BFLOAT16);
                     const Tensor g = zeros(d, {R, 1}, DataType::FLOAT32);
                     return Case{.run = [=] { qwen_matmul(x, w, g); }};
                 }});
    const WeightMatmul se{kQwenWidth, 1, MathFidelity::HiFi4, DataType::FLOAT32};
    const WeightMatmul router{kQwenWidth, kQwenExperts, MathFidelity::HiFi4, DataType::FLOAT32};
    for (const std::uint32_t r : {1U, 2U}) {
        t.push_back({"qwen_se_scalar_gate/ds-w" + std::to_string(r), 20, se_bytes, [se, r](ttnn::MeshDevice& d) {
                         return weight_ds(d, se, r, 1, R);
                     }});
    }
    t.push_back(
        {"qwen_router/today", 20, router_bytes, [](ttnn::MeshDevice& d) {
             const Tensor x = rnd(d, {R, kQwenWidth}, DataType::BFLOAT16);
             const Tensor w = upload(
                 d, normal(kQwenWidth * kQwenExperts, 0.02f, 14), {kQwenWidth, kQwenExperts}, DataType::BFLOAT16);
             const Tensor out = zeros(d, {R, kQwenExperts}, DataType::FLOAT32);
             return Case{.run = [=] { qwen_matmul(x, w, out); }};
         }});
    // One [2,048, 257] weight router ‖ SE gate (padded to 288): the logits are pages 0-7 of the output, g page 8;
    // the time to beat is router/today + se_scalar_gate/today.
    for (const std::uint32_t block : {0U, 2U, 4U, 8U, 16U, 32U, 64U}) {
        t.push_back(
            {"qwen_router/merged-se-gate" + block_tag(block),
             20,
             router_bytes + se_bytes,
             [block](ttnn::MeshDevice& d) {
                 const std::vector<float> vr = normal(kQwenWidth * kQwenExperts, 0.02f, 14);
                 const std::vector<float> vg = normal(kQwenWidth, 0.02f, 13);
                 constexpr std::uint32_t width = kQwenExperts + 32;
                 const Tensor x = rnd(d, {R, kQwenWidth}, DataType::BFLOAT16);
                 const Tensor wr = upload(d, vr, {kQwenWidth, kQwenExperts}, DataType::BFLOAT16);
                 const Tensor wg = upload(d, vg, {kQwenWidth, 1}, DataType::BFLOAT16);
                 const Tensor w = upload(
                     d,
                     side_by_side(kQwenWidth, width, {{0, &vr}, {kQwenExperts, &vg}}, {kQwenExperts, 1}),
                     {kQwenWidth, width},
                     DataType::BFLOAT16);
                 const Tensor out = zeros(d, {R, width}, DataType::FLOAT32);
                 const Tensor logits = zeros(d, {R, kQwenExperts}, DataType::FLOAT32);
                 const Tensor g = zeros(d, {R, 1}, DataType::FLOAT32);
                 const std::optional<mm::MatmulProgramConfig> config = block_config(d, block);
                 return Case{
                     .run = [=] { qwen_matmul(x, w, out, config); },
                     .differing =
                         [=] {
                             qwen_matmul(x, wr, logits);
                             qwen_matmul(x, wg, g);
                             return columns_differing(out, 0, kQwenExperts, logits) +
                                    columns_differing(out, kQwenExperts, 1, g);
                         }};
             }});
    }
    for (const std::uint32_t r : {1U, 2U}) {
        t.push_back({"qwen_router/ds-w" + std::to_string(r), 20, router_bytes, [router, r](ttnn::MeshDevice& d) {
                         return weight_ds(d, router, r, 1, R);
                     }});
    }
    // ttnn's softmax has no multi-core config for one tile row: the default program factory splits by tile rows and
    // the sharded one needs a shard as wide as the tensor (softmax_device_operation.cpp). Today's call, the record.
    t.push_back({"qwen_router_softmax/today", 20, 0, [](ttnn::MeshDevice& d) {
                     const Tensor p = rnd(d, {R, kQwenExperts}, DataType::FLOAT32);
                     const auto cfg = matmul_config(MathFidelity::HiFi4);
                     return Case{
                         .run = [=] { ttnn::softmax_in_place(p, -1, ttnn::SoftmaxDefaultProgramConfig{}, cfg, true); }};
                 }});
}

// rope32's x_lo·T (fp32) and x_hi·T (bf16) into fp32 at H heads: today on [1,H,32,64]; view-flat on the same pages
// as [1,1,H·32,64]; view-flat-hilo one matmul on [fp32(x_hi) ; x_lo] stacked, its halves checked bitwise.
void add_qwen_rope32(Table& t) {
    for (const std::uint32_t H : {16U, 4U, 2U}) {  // q, the indexer's q, k
        const std::string h = "-H" + std::to_string(H);
        struct Ops {
            Tensor lo, hi, trans, tmp, xt;
        };
        const auto ops = [H](ttnn::MeshDevice& d) {
            const Tensor lo = rnd(d, {1, H, R, kQwenRot}, DataType::FLOAT32, 1e-3f);
            return Ops{
                lo,
                rnd(d, {1, H, R, kQwenRot}, DataType::BFLOAT16),
                rnd(d, {1, 1, kQwenRot, kQwenRot}, DataType::BFLOAT16),
                zeros(d, {1, H, R, kQwenRot}, DataType::FLOAT32),
                zeros(d, {1, H, R, kQwenRot}, DataType::FLOAT32)};
        };
        t.push_back({"qwen_rope32/today" + h, 20, 0, [ops](ttnn::MeshDevice& d) {
                         const Ops o = ops(d);
                         return Case{.run = [=] {
                             qwen_matmul(o.lo, o.trans, o.tmp);
                             qwen_matmul(o.hi, o.trans, o.xt);
                         }};
                     }});
        t.push_back({"qwen_rope32/view-flat" + h, 20, 0, [ops, H](ttnn::MeshDevice& d) {
                         const Ops o = ops(d);
                         const auto flat = [H](const Tensor& x) { return page_view(x, {1, 1, H * R, kQwenRot}); };
                         const PageView lo = flat(o.lo), hi = flat(o.hi), tmp = flat(o.tmp), xt = flat(o.xt);
                         const Tensor want_tmp = zeros(d, {1, H, R, kQwenRot}, DataType::FLOAT32);
                         const Tensor want_xt = zeros(d, {1, H, R, kQwenRot}, DataType::FLOAT32);
                         return Case{
                             .run =
                                 [=] {
                                     qwen_matmul(lo.view, o.trans, tmp.view);
                                     qwen_matmul(hi.view, o.trans, xt.view);
                                 },
                             .differing =
                                 [=] {
                                     qwen_matmul(o.lo, o.trans, want_tmp);
                                     qwen_matmul(o.hi, o.trans, want_xt);
                                     return differing(o.tmp, want_tmp) + differing(o.xt, want_xt);
                                 }};
                     }});
        if (H == 2) {
            continue;  // the stacked halves' second starts at page 4, not bank-aligned
        }
        t.push_back({"qwen_rope32/view-flat-hilo" + h, 20, 0, [ops, H](ttnn::MeshDevice& d) {
                         const Ops o = ops(d);
                         const Tensor stacked = zeros(d, {1, 1, 2 * H * R, kQwenRot}, DataType::FLOAT32);
                         const Tensor out = zeros(d, {1, 1, 2 * H * R, kQwenRot}, DataType::FLOAT32);
                         const std::uint64_t half = std::uint64_t{H} * (R / 32) * (kQwenRot / 32);
                         const auto at = [H](const Tensor& x, std::uint64_t first) {
                             return ttiom::dense::page_view(x, shape({1, 1, H * R, kQwenRot}), first);
                         };
                         const Tensor s_hi = at(stacked, 0), s_lo = at(stacked, half);
                         const Tensor o_hi = at(out, 0), o_lo = at(out, half);
                         ttnn::typecast(at(o.hi, 0), DataType::FLOAT32, std::nullopt, s_hi);
                         ttnn::copy(at(o.lo, 0), s_lo);
                         const Tensor want_tmp = zeros(d, {1, H, R, kQwenRot}, DataType::FLOAT32);
                         const Tensor want_xt = zeros(d, {1, H, R, kQwenRot}, DataType::FLOAT32);
                         return Case{
                             .run = [=] { qwen_matmul(stacked, o.trans, out); },
                             .differing =
                                 [=] {
                                     qwen_matmul(o.lo, o.trans, want_tmp);
                                     qwen_matmul(o.hi, o.trans, want_xt);
                                     return differing(at(want_tmp, 0), o_lo) + differing(at(want_xt, 0), o_hi);
                                 }};
                     }});
    }
}

// head.cpp after lm_head at Qwen's vocabulary (HEAD-ROW-READ's and OP-TILE-ROW-READ's basis): today untilize of the
// padded logits, copy into logits_rm, write_rows of the head row, argmax of that row; no-copy write_rows from the
// untilize's transient; tile-argmax-32rows ttnn's argmax on the TILE logits; argmax-one-row the last call alone.
void add_qwen_head_tail(Table& t) {
    struct Tail {
        Tensor logits, rm, row, head, am;
    };
    const auto tail = [](ttnn::MeshDevice& d) {
        std::vector<std::uint32_t> rows(R, ttiom::ops::skip_row);
        rows[5] = 0;
        const tt::tt_metal::TensorSpec spec(
            ttnn::Shape({R}),
            tt::tt_metal::TensorLayout(DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        return Tail{
            rnd(d, {R, kQwenVocab}, DataType::FLOAT32),
            zeros(d, {R, kQwenVocab}, DataType::FLOAT32, Layout::ROW_MAJOR),
            Tensor::from_vector(std::move(rows), spec, &d),
            zeros(d, {1, kQwenVocab}, DataType::FLOAT32, Layout::ROW_MAJOR),
            zeros(d, {1, 1}, DataType::UINT32, Layout::ROW_MAJOR)};
    };
    t.push_back({"qwen_head_tail/today", 4, 0, [tail](ttnn::MeshDevice& d) {
                     const Tail o = tail(d);
                     return Case{.run = [=] {
                         ttnn::copy(ttnn::untilize(o.logits), o.rm);
                         ttiom::ops::write_rows(o.rm, o.row, o.head, 0);
                         ttnn::argmax(o.head, -1, true, std::nullopt, std::nullopt, o.am);
                     }};
                 }});
    t.push_back({"qwen_head_tail/no-copy", 4, 0, [tail](ttnn::MeshDevice& d) {
                     const Tail o = tail(d);
                     return Case{.run = [=] {
                         ttiom::ops::write_rows(ttnn::untilize(o.logits), o.row, o.head, 0);
                         ttnn::argmax(o.head, -1, true, std::nullopt, std::nullopt, o.am);
                     }};
                 }});
    t.push_back({"qwen_head_tail/tile-argmax-32rows", 1, 0, [tail](ttnn::MeshDevice& d) {
                     const Tail o = tail(d);
                     const Tensor am = zeros(d, {R, 1}, DataType::UINT32, Layout::ROW_MAJOR);
                     return Case{.run = [=] { ttnn::argmax(o.logits, -1, true, std::nullopt, std::nullopt, am); }};
                 }});
    t.push_back({"qwen_head_tail/argmax-one-row", 10, 0, [tail](ttnn::MeshDevice& d) {
                     const Tail o = tail(d);
                     return Case{.run = [=] { ttnn::argmax(o.head, -1, true, std::nullopt, std::nullopt, o.am); }};
                 }});
}

void add_qwen_narrow(Table& t) {
    add_qwen_gdn_ab(t);
    add_qwen_router(t);
    add_qwen_rope32(t);
    add_qwen_head_tail(t);
}

// ---- round_*: ttiom's rounding ops at every shape the decode step calls them with, against a typecast ------------
// <op>/<tag>-op is the call site's op on that tensor, <op>/<tag>-typecast-bound a bf16 -> fp32 typecast of the same
// tensor (the bound OP-ROUNDING aims at). Bits are rounding_device's, not checked here.

void add_rounding(Table& t) {
    using ttiom::ops::Fp4Scale;
    const auto add = [&t](
                         const std::string& op, const std::string& tag, const std::vector<std::uint32_t>& d, int reps) {
        t.push_back({op + "/" + tag + "-op", reps, 0, [op, d](ttnn::MeshDevice& dev) {
                         const Tensor x = rnd(dev, d, DataType::BFLOAT16);
                         const Tensor out = zeros(dev, d, DataType::BFLOAT16);
                         if (op == "round_fp8") {
                             return Case{.run = [=] { ttiom::ops::round_fp8_e4m3(x, out); }};
                         }
                         const Fp4Scale s = op == "round_fp4_32" ? Fp4Scale::E8M0_per32 : Fp4Scale::E4M3_per16;
                         return Case{.run = [=] { ttiom::ops::round_fp4_e2m1(x, out, s); }};
                     }});
        t.push_back({op + "/" + tag + "-typecast-bound", reps, 0, [d](ttnn::MeshDevice& dev) {
                         const Tensor x = rnd(dev, d, DataType::BFLOAT16);
                         return Case{.run = [=] { ttnn::typecast(x, DataType::FLOAT32); }};
                     }});
    };
    add("round_fp8", "al", {1, 64, R, 512}, 10);     // attention's o before wo_a
    add("round_fp8", "oa", {R, 8192}, 20);           // attention's o_a before wo_b
    add("round_fp8", "engram", {R, 6144}, 20);       // Engram
    add("round_fp8", "x", {R, kDim}, 20);            // a [R,5120] block input (attention, router)
    add("round_fp8", "h", {R, 2304}, 20);            // the Shared Expert's h
    add("round_fp8", "qa", {R, 1280}, 20);           // attention's q_a
    add("round_fp4_32", "iq", {1, 32, R, 128}, 20);  // the indexer's q
    add("round_fp4_32", "ik", {R, 128}, 20);         // the indexer's k
    add("round_fp4_16", "kv", {R, 512}, 20);         // the compressor's rows
}

// ---- attn_glue: the attention stage's head layouts and RoPE (attention.cpp, attention/rope.cpp) -------------------

// Today's composites as the stage ran them before ATTN-GLUE, kept here so a rerun still shows the before.
void split_heads_today(const Tensor& x, int heads, const Tensor& out) {  // attention/common.hpp split_heads
    ttnn::experimental::nlp_create_qkv_heads(
        x, std::nullopt, heads, 0, false, false, std::nullopt, std::vector<std::optional<Tensor>>{out, out, out});
}

Tensor concat_heads_today(const Tensor& x) {  // attention.cpp concat_heads: [B,H,R,D] → [1,B,R,H·D]
    const auto& s = x.logical_shape();
    return ttnn::reshape(ttnn::transformer::concatenate_heads(x), ttnn::Shape({1, s[0], s[2], s[1] * s[3]}));
}

const ttsl::SmallVector<std::uint32_t> kStep1{1, 1, 1, 1};

// The 6-program rope: slices of the 64 RoPE dims and the D − 64 others into preallocated scratch (each a slice and a
// copy), rotary_embedding_llama, a concat.
Tensor rope_today(
    const Tensor& x, const Tensor& cos, const Tensor& sin, const Tensor& trans, const Tensor& nope, const Tensor& rot) {
    const auto& s = x.logical_shape();
    const std::uint32_t H = s[1], rows = s[2], D = s[3], split = D - 64;
    ttnn::slice(x, ttsl::SmallVector<std::uint32_t>{0, 0, 0, split}, {1, H, rows, D}, kStep1, std::nullopt, rot);
    ttnn::slice(x, ttsl::SmallVector<std::uint32_t>{0, 0, 0, 0}, {1, H, rows, split}, kStep1, std::nullopt, nope);
    const Tensor rotated = ttnn::experimental::rotary_embedding_llama(
        rot, cos, sin, trans, false, std::nullopt, matmul_config(MathFidelity::HiFi4));
    return ttnn::concat({nope, rotated}, -1);
}

Tensor trans_tensor(ttnn::MeshDevice& d, bool inverse) {
    std::vector<float> m;
    for (const bfloat16 v : ttiom::dense::trans_matrix(inverse)) {
        m.push_back(static_cast<float>(v));
    }
    return upload(d, std::move(m), {32, 32}, DataType::BFLOAT16);
}

struct RopeOperands {
    Tensor x, cos, sin, trans;
};

// cos (or sin) of random angles, [rows, 64] with each pair's value twice, as dense::rope_table: a rotation, so x
// stays bounded over a trace's repeated in-place calls.
std::vector<float> rope_angles(std::uint32_t rows, bool sine) {
    const std::vector<float> a = normal(std::size_t{rows} * 32, 3.0f, 11);
    std::vector<float> v(std::size_t{rows} * 64);
    for (std::size_t i = 0; i < v.size(); ++i) {
        v[i] = sine ? std::sin(a[i / 2]) : std::cos(a[i / 2]);
    }
    return v;
}

// Random x [1,H,rows,D] (the same values on every call for a shape), cos/sin [1,1,rows,64] bf16, the real pair-swap
// matrix.
RopeOperands rope_operands(ttnn::MeshDevice& d, std::uint32_t H, std::uint32_t rows, std::uint32_t D, bool inverse) {
    const Tensor cos = upload(d, rope_angles(rows, false), {rows, 64}, DataType::BFLOAT16);
    const Tensor sin = upload(d, rope_angles(rows, true), {rows, 64}, DataType::BFLOAT16);
    return {rnd(d, {1, H, rows, D}, DataType::BFLOAT16), cos, sin, trans_tensor(d, inverse)};
}

void add_attn_glue(Table& t) {
    // A: head split and concats as page views at R = 32 (one tile row: the same pages in the same order).
    struct Layout2 {
        std::string tag;
        std::vector<std::uint32_t> from, to;
        int heads;  // > 0: split_heads of `from` into `heads`; 0: concat_heads of `from` viewed as `concat_in`
        std::vector<std::uint32_t> concat_in;
    };
    for (const Layout2& l : std::vector<Layout2>{
             {"split-q", {1, 1, R, 64 * 512}, {1, 64, R, 512}, 64, {}},
             {"split-iq", {1, 1, R, 32 * 128}, {1, 32, R, 128}, 32, {}},
             {"concat-groups", {1, 64, R, 512}, {1, 8, R, 4096}, 0, {8, 8, R, 512}},
             {"concat-oa", {1, 8, R, 1024}, {1, 1, R, 8192}, 0, {}}}) {
        const auto today = [l](const Tensor& x, const Tensor& out) {
            if (l.heads > 0) {
                split_heads_today(x, l.heads, out);
                return out;
            }
            return concat_heads_today(l.concat_in.empty() ? x : ttnn::reshape(x, shape(l.concat_in)));
        };
        t.push_back({"attn_glue/" + l.tag + "-today", 20, 0, [l, today](ttnn::MeshDevice& d) {
                         const Tensor x = rnd(d, l.from, DataType::BFLOAT16);
                         const Tensor out = zeros(d, l.to, DataType::BFLOAT16);
                         return Case{.run = [=] { today(x, out); }};
                     }});
        t.push_back({"attn_glue/" + l.tag + "-view", 20, 0, [l, today](ttnn::MeshDevice& d) {
                         const Tensor x = rnd(d, l.from, DataType::BFLOAT16);
                         const Tensor out = zeros(d, l.to, DataType::BFLOAT16);
                         return Case{.max_abs = [=] { return max_abs(page_view(x, l.to).view, today(x, out)); }};
                     }});
    }
    // B: RoPE in place through the ROW_MAJOR page view (dense::rope), against today's 6 programs.
    struct RopeShape {
        std::string tag;
        std::uint32_t H, rows, D;
        bool inverse;
        int reps;
    };
    for (const RopeShape& r : std::vector<RopeShape>{
             {"q", 64, R, 512, false, 20},
             {"o", 64, R, 512, true, 20},
             {"kv", 1, R, 512, false, 20},
             {"iq", 32, R, 128, false, 20},
             {"ik", 1, R, 128, false, 20},
             {"prefill-q", 64, kChunk, 512, false, 2}}) {
        const std::uint32_t rows = r.rows;
        const auto scratch = [r](ttnn::MeshDevice& d) {
            return std::pair{
                zeros(d, {1, r.H, r.rows, r.D - 64}, DataType::BFLOAT16),
                zeros(d, {1, r.H, r.rows, 64}, DataType::BFLOAT16)};
        };
        // today's result on fresh operands against `variant` run in place on another copy of them
        const auto exact = [r, scratch](ttnn::MeshDevice& d, const std::function<void(const RopeOperands&)>& variant) {
            // NOLINTNEXTLINE(clang-analyzer-cplusplus.NewDeleteLeaks): the capture's std::function copy, not a leak
            return [&d, r, scratch, variant] {
                const RopeOperands a = rope_operands(d, r.H, r.rows, r.D, r.inverse);
                const RopeOperands b = rope_operands(d, r.H, r.rows, r.D, r.inverse);
                const auto [nope, rot] = scratch(d);
                const Tensor want = rope_today(a.x, a.cos, a.sin, a.trans, nope, rot);
                variant(b);
                return max_abs(b.x, want);
            };
        };
        const std::string name = "attn_glue/rope-" + r.tag;
        t.push_back(
            {name + "-today",
             r.reps,
             0,
             [r, scratch](ttnn::MeshDevice& d) {
                 const RopeOperands o = rope_operands(d, r.H, r.rows, r.D, r.inverse);
                 const auto [nope, rot] = scratch(d);
                 return Case{.run = [=] { rope_today(o.x, o.cos, o.sin, o.trans, nope, rot); }};
             },
             rows});
        t.push_back(
            {name + "-inplace",
             r.reps,
             0,
             [r, scratch, exact](ttnn::MeshDevice& d) {
                 const RopeOperands o = rope_operands(d, r.H, r.rows, r.D, r.inverse);
                 const Tensor rot = scratch(d).second;
                 const auto inplace = [rot](const RopeOperands& p) {
                     ttiom::dense::rope(p.x, p.cos, p.sin, p.trans, {.rot = rot});
                 };
                 return Case{.run = [=] { inplace(o); }, .max_abs = exact(d, inplace)};
             },
             rows});
        if (r.rows != R) {
            continue;
        }
        t.push_back({name + "-inplace-transient", r.reps, 0, [r, exact](ttnn::MeshDevice& d) {
                         const RopeOperands o = rope_operands(d, r.H, r.rows, r.D, r.inverse);
                         const auto variant = [](const RopeOperands& p) {
                             ttiom::dense::rope(p.x, p.cos, p.sin, p.trans, {});  // R = 32's path: no scratch
                         };
                         return Case{.run = [=] { variant(o); }, .max_abs = exact(d, variant)};
                     }});
    }
    // Spec B.3 for the indexer's q: one rotation over all 128 dims, cos = 1 and sin = 0 on the first 64 (timing; its
    // check is informative only).
    t.push_back({"attn_glue/rope-iq-full128", 20, 0, [](ttnn::MeshDevice& d) {
                     const RopeOperands o = rope_operands(d, 32, R, 128, false);
                     std::vector<float> c(std::size_t{R} * 128, 1.0f), s(std::size_t{R} * 128, 0.0f);
                     const std::vector<float> c64 = rope_angles(R, false), s64 = rope_angles(R, true);
                     for (std::uint32_t i = 0; i < R; ++i) {
                         for (std::uint32_t j = 0; j < 64; ++j) {
                             c[(i * 128) + 64 + j] = c64[(i * 64) + j];
                             s[(i * 128) + 64 + j] = s64[(i * 64) + j];
                         }
                     }
                     const Tensor cos = upload(d, c, {R, 128}, DataType::BFLOAT16);
                     const Tensor sin = upload(d, s, {R, 128}, DataType::BFLOAT16);
                     const auto full = [cos, sin](const RopeOperands& p) {
                         return ttnn::experimental::rotary_embedding_llama(
                             p.x, cos, sin, p.trans, false, std::nullopt, matmul_config(MathFidelity::HiFi4));
                     };
                     return Case{
                         .run = [=] { full(o); },
                         .max_abs =
                             [&d, full] {
                                 const RopeOperands a = rope_operands(d, 32, R, 128, false);
                                 const Tensor nope = zeros(d, {1, 32, R, 64}, DataType::BFLOAT16);
                                 const Tensor rot = zeros(d, {1, 32, R, 64}, DataType::BFLOAT16);
                                 return max_abs(full(a), rope_today(a.x, a.cos, a.sin, a.trans, nope, rot));
                             }};
                 }});
}

// ---- sdpa_glue: q's untilize before sparse_sdpa and o's tilize after it (attention.cpp), R = 32 --------------------

// The same 2 MiB bf16 in DRAM in shapes ttnn spreads over all 110 cores (`bound-*`): what a 110-core split of the
// [1,64,32,512] calls (64 cores, one 16-tile row each) could at best save; their outputs are not q's or o's layout.
// `o-chain-*`: o's tilize and its readers as the stage runs them at R = 32 (inverse RoPE, the FP8 rounding in place,
// wo_a's ds::BatchedLinear on the group view), o in DRAM (today) or L1.
void add_sdpa_glue(Table& t) {
    const auto untilize = [&t](const std::string& tag, const std::vector<std::uint32_t>& d) {
        t.push_back({"sdpa_glue/q-untilize-" + tag, 20, 0, [d](ttnn::MeshDevice& dev) {
                         const Tensor q = rnd(dev, d, DataType::BFLOAT16);
                         return Case{.run = [=] { ttnn::untilize(q); }};  // attention.cpp:174
                     }});
    };
    untilize("today", {1, 64, R, 512});
    untilize("bound-w32768", {1, 1, R, 32768});
    untilize("bound-w128", {1, 1, 8192, 128});
    const std::vector<std::uint32_t> o_shape{1, 64, R, 512};
    const auto tilize = [](const Tensor& o_rm, bool l1) {  // attention.cpp:205
        return l1 ? ttnn::to_layout(o_rm, Layout::TILE, std::nullopt, ttnn::L1_MEMORY_CONFIG)
                  : ttnn::to_layout(o_rm, Layout::TILE);
    };
    const auto tilize_bench = [&t, tilize](const std::string& tag, const std::vector<std::uint32_t>& d, bool l1) {
        t.push_back({"sdpa_glue/o-tilize-" + tag, 20, 0, [d, l1, tilize](ttnn::MeshDevice& dev) {
                         const Tensor o_rm = rnd(dev, d, DataType::BFLOAT16, 1.0f, Layout::ROW_MAJOR);
                         Case c{.run = [=] { tilize(o_rm, l1); }};
                         if (l1) {
                             c.differing = [=] { return bf16_differing(tilize(o_rm, true), tilize(o_rm, false)); };
                         }
                         return c;
                     }});
    };
    tilize_bench("today", o_shape, false);
    tilize_bench("l1", o_shape, true);
    tilize_bench("bound-w128", {1, 1, 8192, 128}, false);
    for (const bool l1 : {false, true}) {
        t.push_back({std::string("sdpa_glue/o-chain-") + (l1 ? "l1" : "today"), 10, 0, [=](ttnn::MeshDevice& d) {
                         const RopeOperands r = rope_operands(d, 64, R, 512, true);
                         const Tensor o_rm = ttnn::to_layout(r.x, Layout::ROW_MAJOR);
                         // wo_a as attention.cpp builds it (ds::BatchedLinear::of): random, for the check
                         const ds::BatchedPlan p = ds::plan_batched(8, 4096, 1024, ds::device_facts(d));
                         const auto lin = std::make_shared<ds::BatchedLinear>(d, p, R, MathFidelity::LoFi);
                         const Tensor w = ttnn::to_memory_config(
                             rnd(d, {1, 8, 4096, 1024}, DataType::BFLOAT16, 0.02f),
                             ds::batched_weight_memory_config(p, d));
                         const auto chain = [=](bool in_l1, const Tensor& oa) {  // attention.cpp:203-221
                             Tensor o = tilize(o_rm, in_l1);
                             ttiom::dense::rope(o, r.cos, r.sin, r.trans, {});
                             ttiom::ops::round_fp8_e4m3(o, o);
                             lin->run(ttiom::dense::page_view(o, shape({1, 8, R, 4096})), w, oa);
                             o.deallocate();
                         };
                         const Tensor oa = zeros(d, {1, 8, R, 1024}, DataType::BFLOAT16);
                         Case c{.run = [=] { chain(l1, oa); }};
                         if (l1) {
                             c.differing = [=, &d] {
                                 const Tensor want = zeros(d, {1, 8, R, 1024}, DataType::BFLOAT16);
                                 const Tensor got = zeros(d, {1, 8, R, 1024}, DataType::BFLOAT16);
                                 chain(false, want);
                                 chain(true, got);
                                 return bf16_differing(got, want);
                             };
                         }
                         return c;
                     }});
    }
}

// ---- hc_post: ttiom::ops::hc_post against hc_reference::post (the composite), R = 32 -------------------------------

void add_hc_post(Table& t) {
    // The operands of hc/post (the same seeds), the mixes in DRAM (prefill) or in L1 (decode).
    const auto bench = [](DataType x_dtype, bool l1_mixes) {
        return [=](ttnn::MeshDevice& d) {
            const Tensor x = rnd(d, {R, kDim}, x_dtype);
            const Tensor residual = rnd(d, {R, kStreamsW}, DataType::FLOAT32);
            Tensor post = rnd(d, {R, 4 * kPitch}, DataType::FLOAT32, 0.5f);
            Tensor comb = rnd(d, {R, 16 * kPitch}, DataType::FLOAT32, 0.25f);
            if (l1_mixes) {
                const MemoryConfig l1{TensorMemoryLayout::INTERLEAVED, BufferType::L1};
                post = ttnn::to_memory_config(post, l1);
                comb = ttnn::to_memory_config(comb, l1);
            }
            const Tensor out = zeros(d, {R, kStreamsW}, DataType::FLOAT32);
            const Tensor want = zeros(d, {R, kStreamsW}, DataType::FLOAT32);
            const auto run = [=] { ttiom::ops::hc_post(x, residual, post, comb, out); };
            return Case{.run = run, .differing = [=] {
                            hc_reference::post(x, residual, post, comb, want);
                            run();
                            return differing(out, want);
                        }};
        };
    };
    t.push_back({"hc_post/op", 20, 0, bench(DataType::BFLOAT16, false)});
    t.push_back({"hc_post/op-fp32x", 20, 0, bench(DataType::FLOAT32, false)});
    t.push_back({"hc_post/op-l1mix", 20, 0, bench(DataType::BFLOAT16, true)});
}

// ---- hc_pre: ttiom::ops::hc_pre against hc_reference::pre (the composite), R = 32 ----------------------------------

void add_hc_pre(Table& t) {
    // The operands of hc/pre (the same seeds), the mix in DRAM (prefill) or in L1 (decode).
    const auto bench = [](bool l1_mix) {
        return [=](ttnn::MeshDevice& d) {
            const Tensor streams = rnd(d, {R, kStreamsW}, DataType::FLOAT32);
            Tensor mix = rnd(d, {R, 4 * kPitch}, DataType::FLOAT32, 0.5f);
            if (l1_mix) {
                mix = ttnn::to_memory_config(mix, MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::L1});
            }
            const Tensor out = zeros(d, {R, kDim}, DataType::FLOAT32);
            const Tensor want = zeros(d, {R, kDim}, DataType::FLOAT32);
            const auto run = [=] { ttiom::ops::hc_pre(streams, mix, out); };
            return Case{.run = run, .differing = [=] {
                            hc_reference::pre(streams, mix, want);
                            run();
                            return differing(out, want);
                        }};
        };
    };
    t.push_back({"hc_pre/op", 20, 0, bench(false)});
    t.push_back({"hc_pre/op-l1mix", 20, 0, bench(true)});
}

// ---- block_norm: ttiom::ops::block_norm against today's composite (deepseek::block_norm), W = 5120, w<W>-* at the
// attention norms' widths W = 128, 512, 1280, and g<G>-w<W>-* grouped and zero-centred

void add_block_norm(Table& t) {
    // in at `rows` x `width` (DRAM, or L1 for op-r32-l1in), the op at `chunks` (0: the default C); differing: vs today.
    const auto bench = [](std::uint32_t rows, std::uint32_t width, std::uint32_t chunks, bool op, bool l1_in) {
        return [=](ttnn::MeshDevice& d) {
            constexpr float kEps = 1e-6f;
            Tensor in = rnd(d, {rows, width}, DataType::FLOAT32);
            if (l1_in) {
                in = ttnn::to_memory_config(in, MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::L1});
            }
            const Tensor w = rnd(d, {1, width}, DataType::BFLOAT16);
            const Tensor out = zeros(d, {rows, width}, DataType::BFLOAT16);
            const Tensor want = zeros(d, {rows, width}, DataType::BFLOAT16);
            if (!op) {
                return Case{.run = [=] { ttiom::models::deepseek::block_norm(in, w, kEps, want); }};
            }
            const auto run = [=] { ttiom::ops::detail::block_norm(in, w, kEps, out, chunks); };
            const Tensor dram_in = l1_in ? ttnn::to_memory_config(in, MemoryConfig{}) : in;
            return Case{.run = run, .differing = [=] {
                            ttiom::models::deepseek::block_norm(dram_in, w, kEps, want);
                            run();
                            return differing(out, want);
                        }};
        };
    };
    for (const std::uint32_t rows : {R, kChunk}) {
        const std::string at = rows == R ? "r32" : "r2048";
        const int reps = rows == R ? 20 : 4;
        t.push_back({"block_norm/today-" + at, reps, 0, bench(rows, kDim, 0, false, false), rows});
        t.push_back({"block_norm/op-" + at, reps, 0, bench(rows, kDim, 0, true, false), rows});
    }
    for (const std::uint32_t chunks : {10U, 16U, 20U, 32U, 40U}) {
        t.push_back({"block_norm/op-r32-c" + std::to_string(chunks), 20, 0, bench(R, kDim, chunks, true, false)});
    }
    t.push_back({"block_norm/op-r32-l1in", 20, 0, bench(R, kDim, 0, true, true)});
    // Every divisor C <= 110 of Wt at R = 32; at R = 2048 the same C at 512 and 1280 (the prefill chunk's few calls).
    const std::pair<std::uint32_t, std::vector<std::uint32_t>> widths[] = {
        {128, {1, 2, 4}}, {512, {1, 2, 4, 8, 16}}, {1280, {1, 2, 4, 5, 8, 10, 20, 40}}};
    for (const auto& [width, divisors] : widths) {
        const std::string w = "block_norm/w" + std::to_string(width) + "-";
        t.push_back({w + "today-r32", 20, 0, bench(R, width, 0, false, false)});
        t.push_back({w + "op-r32", 20, 0, bench(R, width, 0, true, false)});
        for (const std::uint32_t c : divisors) {
            t.push_back({w + "op-r32-c" + std::to_string(c), 20, 0, bench(R, width, c, true, false)});
        }
        if (width == 128) {
            continue;
        }
        t.push_back({w + "today-r2048", 4, 0, bench(kChunk, width, 0, false, false), kChunk});
        for (const std::uint32_t c : divisors) {
            t.push_back({w + "op-r2048-c" + std::to_string(c), 4, 0, bench(kChunk, width, c, true, false), kChunk});
        }
    }

    // g<G>-w<W>-<out>-r<R>[-c<C>]: groups of G, a zero-centred weight (Qwen's norms: the GR read, the q/k and the
    // indexer norms), the default C or C; no differing (no other implementation).
    const auto grouped =
        [](std::uint32_t rows, std::uint32_t width, std::uint32_t group, bool fp32_out, std::uint32_t c) {
            return [=](ttnn::MeshDevice& d) {
                const Tensor in = rnd(d, {rows, width}, DataType::FLOAT32);
                const Tensor w = rnd(d, {1, width}, DataType::BFLOAT16);
                const Tensor out = zeros(d, {rows, width}, fp32_out ? DataType::FLOAT32 : DataType::BFLOAT16);
                return Case{.run = [=] { ttiom::ops::detail::block_norm(in, w, 1e-6f, out, c, group, true); }};
            };
        };
    const std::pair<std::uint32_t, std::uint32_t> shapes[] = {{8192, 2048}, {4096, 256}, {512, 128}};
    for (const auto& [width, group] : shapes) {
        const std::string g = "block_norm/g" + std::to_string(group) + "-w" + std::to_string(width) + "-";
        for (const bool fp32_out : {false, true}) {
            t.push_back({g + (fp32_out ? "fp32" : "bf16") + "-r32", 20, 0, grouped(R, width, group, fp32_out, 0)});
        }
        for (std::uint32_t c = 1; c <= std::min(group / 32, 64U); ++c) {
            if (group / 32 % c == 0) {
                t.push_back({g + "bf16-r32-c" + std::to_string(c), 20, 0, grouped(R, width, group, false, c)});
            }
        }
    }
    t.push_back({"block_norm/g2048-w8192-bf16-r2048", 4, 0, grouped(kChunk, 8192, 2048, false, 0), kChunk});
}

// ---- index_list: ttiom::ops::index_list against the five programs attn::build_index_list ran before INDEX-LIST-OPS

// The five programs attn::build_index_list ran before INDEX-LIST-OPS, on a preallocated sentinel-filled source
// [1,1,R,672]: per part a u32 add of its base (a transient) and a slice_write into the source, then the gather by the
// perm.
void index_list_today(
    const Tensor& slots,
    std::uint32_t ring_base,
    const Tensor* picks,
    std::uint32_t compressed_base,
    const Tensor& perm,
    const Tensor& source,
    const Tensor& list) {
    const std::uint32_t rows = perm.logical_shape()[-2];
    const auto place = [&](const Tensor& part, std::uint32_t base, std::uint32_t first) {
        const std::uint32_t width = part.logical_shape()[-1];
        Tensor s = source;
        ttnn::experimental::slice_write(
            ttnn::add(part, base), s, {0, 0, 0, first}, {1, 1, rows, first + width}, kStep1);
    };
    place(slots, ring_base, 0);
    if (picks != nullptr) {
        place(*picks, compressed_base, 128);
    }
    ttnn::gather(source, -1, perm, false, std::nullopt, list);
}

void add_index_list(Table& t) {
    // Real step tables at start 3,001 (all rows valid), layer 20's bases, synthetic picks (each row's first
    // min(512, p + 1) lanes distinct rows below 512, shuffled; the rest -1). chunks 0: the default C.
    const auto bench = [](std::uint32_t rows, bool with_picks, bool op, std::uint32_t chunks) {
        return [=](ttnn::MeshDevice& d) {
            namespace deepseek = ttiom::models::deepseek;
            const deepseek::LayerTable table = deepseek::LayerTable::build(
                deepseek::ModelArgs::parse(ttiom::test::dense::kModelConfigJson), 131'072, 2'048);
            constexpr int layer = 20;
            const deepseek::HostStepTables h =
                deepseek::compute_step_tables(table, 3'001, static_cast<int>(rows), static_cast<int>(rows));
            const auto& g = table.groups()[table[layer].kv_group];
            const auto rb = static_cast<std::uint32_t>(table[layer].ring_base);
            const auto cb = static_cast<std::uint32_t>(g.compressed_base);
            std::vector<std::uint32_t> host_picks(std::size_t{rows} * 512, 0xFFFF'FFFF);
            std::mt19937 rng(20);
            for (std::uint32_t i = 0; i < rows; ++i) {
                std::vector<std::uint32_t> ids(512);
                std::iota(ids.begin(), ids.end(), 0U);
                std::shuffle(ids.begin(), ids.end(), rng);
                std::copy_n(
                    ids.begin(),
                    std::min<std::int64_t>(512, 3'001 + i + 1),
                    host_picks.begin() + (std::ptrdiff_t{i} * 512));
            }
            const auto u32 = [&](const std::vector<std::uint32_t>& v, std::uint32_t width) {
                const tt::tt_metal::TensorSpec spec(
                    shape({rows, width}),
                    tt::tt_metal::TensorLayout(
                        DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
                return Tensor::from_vector(v, spec, &d);
            };
            const Tensor slots = u32(h.window_slots, 128);
            const Tensor perm = u32(with_picks ? h.index_perm1 : h.index_perm0, 640);
            const Tensor picks = u32(host_picks, 512);
            const Tensor source = u32(std::vector<std::uint32_t>(std::size_t{rows} * 672, 0xFFFF'FFFF), 672);
            const Tensor want = zeros(d, {rows, 640}, DataType::UINT32, Layout::ROW_MAJOR);
            const auto today = [=] {
                index_list_today(slots, rb, with_picks ? &picks : nullptr, cb, perm, source, want);
            };
            if (!op) {
                return Case{.run = today};
            }
            const Tensor out = zeros(d, {rows, 640}, DataType::UINT32, Layout::ROW_MAJOR);
            const auto run = [=] {
                ttiom::ops::detail::index_list(slots, rb, with_picks ? &picks : nullptr, cb, perm, out, chunks);
            };
            return Case{.run = run, .differing = [=] {
                            today();
                            run();
                            const std::vector<std::uint32_t> a = out.to_vector<std::uint32_t>();
                            const std::vector<std::uint32_t> b = want.to_vector<std::uint32_t>();
                            std::size_t n = 0;
                            for (std::size_t i = 0; i < a.size(); ++i) {
                                n += static_cast<std::size_t>(a[i] != b[i]);
                            }
                            return n;
                        }};
        };
    };
    t.push_back({"index_list/today-r32", 20, 0, bench(R, true, false, 0)});
    t.push_back({"index_list/today-r32-nopicks", 20, 0, bench(R, false, false, 0)});
    t.push_back({"index_list/today-r2048", 4, 0, bench(kChunk, true, false, 0), kChunk});
    t.push_back({"index_list/op-r32", 20, 0, bench(R, true, true, 0)});
    t.push_back({"index_list/op-r32-nopicks", 20, 0, bench(R, false, true, 0)});
    t.push_back({"index_list/op-r2048", 4, 0, bench(kChunk, true, true, 0), kChunk});
    for (const std::uint32_t chunks : {1U, 2U, 3U, 4U}) {
        t.push_back({"index_list/op-r32-c" + std::to_string(chunks), 20, 0, bench(R, true, true, chunks)});
    }
}

// ---- qsa_index_list: ttiom::ops::qsa_index_list at K = 512, checked bitwise against the host reference. full: every
// row 512 distinct random block ids and tc 3; half: 256 ids, then skip_row lanes, and tc 3. chunks 0: the default C.

void add_qsa_index_list(Table& t) {
    const auto bench = [](std::uint32_t rows, std::uint32_t valid, std::uint32_t chunks) {
        return [=](ttnn::MeshDevice& d) {
            constexpr std::uint32_t k = 512;
            const std::vector<std::uint32_t> counts(rows, valid);
            ttiom::test::QsaIndexListInputs in =
                ttiom::test::qsa_index_list_inputs(counts, k, (1U << 30) - 1, false, rows + valid);
            for (std::uint32_t r = 0; r < rows; ++r) {
                in.tails[(2 * r) + 1] = 3;
            }
            const auto u32 = [&](const std::vector<std::uint32_t>& v, std::uint32_t width) {
                const tt::tt_metal::TensorSpec spec(
                    shape({rows, width}),
                    tt::tt_metal::TensorLayout(
                        DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
                return Tensor::from_vector(v, spec, &d);
            };
            const Tensor picks = u32(in.picks, k);
            const Tensor tails = u32(in.tails, 2);
            const Tensor out = zeros(d, {rows, (4 * k) + 4}, DataType::UINT32, Layout::ROW_MAJOR);
            const std::vector<std::uint32_t> want = ttiom::test::qsa_index_list_reference(in.picks, in.tails, rows, k);
            const auto run = [=] { ttiom::ops::detail::qsa_index_list(picks, tails, out, chunks); };
            return Case{
                .run = run,
                .differing =
                    [=] {
                        run();
                        const std::vector<std::uint32_t> got = out.to_vector<std::uint32_t>();
                        std::size_t n = got.size() == want.size() ? 0 : std::max(got.size(), want.size());
                        for (std::size_t i = 0; n == 0 && i < got.size(); ++i) {
                            n += static_cast<std::size_t>(got[i] != want[i]);
                        }
                        return n;
                    },
                .against = "reference"};
        };
    };
    t.push_back({"qsa_index_list/r32-full", 20, 0, bench(R, 512, 0)});
    t.push_back({"qsa_index_list/r32-half", 20, 0, bench(R, 256, 0)});
    t.push_back({"qsa_index_list/r2048-full", 4, 0, bench(kChunk, 512, 0), kChunk});
    t.push_back({"qsa_index_list/r2048-half", 4, 0, bench(kChunk, 256, 0), kChunk});
    for (const std::uint32_t chunks : {1U, 2U, 3U, 4U}) {
        t.push_back({"qsa_index_list/r32-full-c" + std::to_string(chunks), 20, 0, bench(R, 512, chunks)});
    }
}

// ---- index_candidates: ttiom::ops::candidate_block_maxima and mask_candidate_blocks, R = 32, on random finite scores.
// v1-L<L>: one valid_len L at T = 131,104 (layer 20's key capacity), pins at each row's last valid block, candidates
// random blocks below L / 8. ranges-L<L>: the range forms at T = 32 L + 32, row i at start i L with length L, W = L
// (32 Sessions' regions), pins and candidates likewise in the row's region. The mask runs in place, so later calls
// mask masked values (the same reads and writes).

void add_index_candidates(Table& t) {
    constexpr std::uint32_t kFull = 131'104, kIds = 2048;
    const auto bench = [](std::uint32_t L, bool mask, bool ranges) {
        return [=](ttnn::MeshDevice& d) {
            // The shape as given (pin is rank 1, the table rank 2).
            const auto u32 = [&](const std::vector<std::uint32_t>& v, const std::vector<std::uint32_t>& dims) {
                const tt::tt_metal::TensorSpec spec(
                    ttnn::Shape(ttsl::SmallVector<std::uint32_t>(dims.begin(), dims.end())),
                    tt::tt_metal::TensorLayout(
                        DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
                return Tensor::from_vector(v, spec, &d);
            };
            const std::uint32_t T = ranges ? (32 * L) + 32 : kFull;
            const Tensor scores = rnd(d, {R, T}, DataType::BFLOAT16, 1.0f, Layout::ROW_MAJOR);
            // Row i's first block: 0 for v1, i L / 8 in its region for the range forms.
            const auto base = [&](std::uint32_t i) { return ranges ? i * L / 8 : 0; };
            std::vector<std::uint32_t> pins(R), table;
            for (std::uint32_t i = 0; i < R; ++i) {
                pins[i] = base(i) + ((L - 1) / 8);
                table.insert(table.end(), {ranges ? i * L : 0, L});
            }
            const Tensor pin = u32(pins, {R});
            const Tensor valid_len = u32({L}, {1, 1});
            const Tensor range_table = u32(table, {R, 2});
            std::mt19937 rng(L);
            std::vector<std::uint32_t> ids(std::size_t{R} * kIds);
            for (std::size_t k = 0; k < ids.size(); ++k) {
                ids[k] = base(static_cast<std::uint32_t>(k / kIds)) + static_cast<std::uint32_t>(rng() % (L / 8));
            }
            const Tensor candidates = u32(ids, {1, 1, R, kIds});
            if (ranges && mask) {
                return Case{.run = [=] { ttiom::ops::mask_candidate_blocks(scores, {range_table, L}, candidates, 0); }};
            }
            if (ranges) {
                return Case{.run = [=] { (void)ttiom::ops::candidate_block_maxima(scores, {range_table, L}, pin, 0); }};
            }
            if (mask) {
                return Case{.run = [=] { ttiom::ops::mask_candidate_blocks(scores, valid_len, candidates, 0); }};
            }
            return Case{.run = [=] { (void)ttiom::ops::candidate_block_maxima(scores, valid_len, pin, 0); }};
        };
    };
    for (const std::uint32_t L : {4096U, 16384U}) {
        const std::string l = "-L" + std::to_string(L);
        t.push_back({"index_candidates/maxima-v1" + l, 20, 0, bench(L, false, false)});
        t.push_back({"index_candidates/mask-v1" + l, 20, 0, bench(L, true, false)});
        t.push_back({"index_candidates/maxima-ranges" + l, 20, 0, bench(L, false, true)});
        t.push_back({"index_candidates/mask-ranges" + l, 20, 0, bench(L, true, true)});
    }
}

// ---- sinkhorn: ttiom::ops::split_sinkhorn, mixes and outputs interleaved in L1 at R = 32 (as the decode step
// buffers), DRAM at 2,048. op-*: the default cores a tile; s<S>-r32: S cores a tile, differing: vs S = 1.

void add_sinkhorn(Table& t) {
    const auto bench = [](std::uint32_t rows, std::uint32_t cores_per_tile) {
        return [=](ttnn::MeshDevice& d) {
            const MemoryConfig mc =
                rows == R ? MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::L1} : MemoryConfig{};
            const Tensor m = ttnn::to_memory_config(rnd(d, {rows, kMixes}, DataType::FLOAT32), mc);
            const auto out = [&](std::uint32_t width) {
                return zeros(d, {rows, width}, DataType::FLOAT32, Layout::TILE, mc);
            };
            const Tensor pre = out(4 * kPitch), post = out(4 * kPitch), comb = out(16 * kPitch);
            const ttiom::ops::SinkhornParams p{.scale = {0.5f, 0.5f, 0.5f}, .base = {}, .iters = 20, .eps = 1e-6f};
            const auto run = [=] { ttiom::ops::detail::split_sinkhorn(m, p, pre, post, comb, cores_per_tile); };
            if (cores_per_tile <= 1) {
                return Case{.run = run};
            }
            const Tensor want_pre = out(4 * kPitch), want_post = out(4 * kPitch), want_comb = out(16 * kPitch);
            return Case{.run = run, .differing = [=] {
                            ttiom::ops::detail::split_sinkhorn(m, p, want_pre, want_post, want_comb, 1);
                            run();
                            return differing(pre, want_pre) + differing(post, want_post) + differing(comb, want_comb);
                        }};
        };
    };
    t.push_back({"sinkhorn/op-r32", 20, 0, bench(R, 0)});
    t.push_back({"sinkhorn/op-r2048", 4, 0, bench(kChunk, 0), kChunk});
    for (const std::uint32_t s : {1U, 2U, 3U, 5U, 9U, 17U}) {
        t.push_back({"sinkhorn/s" + std::to_string(s) + "-r32", 20, 0, bench(R, s)});
    }
}

// ---- mxfp4_matmul: ttiom::ops::mxfp4_matmul on real Coded Form pages (make_coded_pages) in S_l = 20 slots, gate, up
// [2304, 5120] and down [5120, 2304]. <m>-scan-n<n>: decode, 32 rows on n of the 20 slots (active i · 20 / n, the
// prototype's), shared x and bf16 out for gate and up, per-slot h and fp32 out for down (as HotExpertFfn);
// <m>-grouped-mg<Mg>-g<n>: prefill, n groups of Mg rows on slots i · 20 / n. check: rel L2 of the active slots' (the
// groups') rows against an fp64 host matmul on the decoded pages, with the op tests' bounds. bl-slotlist-n<n>: one
// layer's gate, up and down scan calls, the shared mask rewritten on CQ0 before each replay (untimed) to another
// set of n; the last replay's outputs against eager calls on that mask. GB/s: the active pages' read rate.

struct MxShape {
    const char* name;
    std::uint32_t n, k;
};
constexpr MxShape kMxShapes[] = {{"gate", 2304, 5120}, {"up", 2304, 5120}, {"down", 5120, 2304}};
constexpr std::uint32_t kMxSlots = 20;  // S_l
constexpr double kMxPageBytes = 1088;   // a Coded Form page: 2,048 weights (MXFP4) or 1,024 (BFP8_b)

// The page form of the slots: MXFP4 (make_coded_pages) or BFP8_b (make_bfp8_pages, bfp8_slot_matmul/*).
enum class MxForm : std::uint8_t { mxfp4, bfp8 };

struct MxWeights {
    std::vector<std::byte> pages;
    ttiom::test::devexp::Matrix w;
};

// The slots' pages of a matrix in a form and their decode, made once per run, in parallel (~0.2 s a slot at
// DeepSeek's shapes).
const std::vector<MxWeights>& mx_weights(
    const MxShape& m, MxForm form = MxForm::mxfp4, std::uint32_t count = kMxSlots) {
    static std::map<std::string, std::vector<MxWeights>> cache;
    const std::string key =
        std::format("{}-{}x{}-{}-s{}", m.name, m.n, m.k, form == MxForm::bfp8 ? "bfp8" : "mx", count);
    auto it = cache.find(key);
    if (it == cache.end()) {
        std::vector<MxWeights> slots(count);
        std::vector<std::future<void>> jobs;
        jobs.reserve(count);
        for (std::uint32_t s = 0; s < count; ++s) {
            jobs.push_back(std::async(std::launch::async, [&, s] {
                const std::uint64_t seed = (std::uint64_t{m.n} * 31) + m.k + (std::uint64_t{1000} * s) +
                                           (std::string_view(m.name) == "up" ? 7 : 0);
                const int n = static_cast<int>(m.n), k = static_cast<int>(m.k);
                if (form == MxForm::bfp8) {
                    slots[s].pages = ttiom::test::devexp::make_bfp8_pages(n, k, seed);
                    slots[s].w = ttiom::test::devexp::decode_bfp8_pages(slots[s].pages, n, k);
                } else {
                    slots[s].pages = ttiom::test::devexp::make_coded_pages(n, k, seed);
                    slots[s].w = ttiom::test::devexp::decode_coded(slots[s].pages, n, k);
                }
            }));
        }
        for (auto& j : jobs) {
            j.get();
        }
        it = cache.emplace(key, std::move(slots)).first;
    }
    return it->second;
}

tt::tt_metal::TensorSpec mx_spec(DataType dt, Layout layout, const std::vector<std::uint32_t>& d) {
    return {shape(d), tt::tt_metal::TensorLayout(dt, tt::tt_metal::PageConfig(layout), MemoryConfig{})};
}

// The slot tensor [1, S, P, 272] UINT32 (as test_mxfp4_matmul.cpp's slot_tensor); P = N·K / 2048 (MXFP4) or
// N·K / 1024 (BFP8_b).
Tensor mx_slots(ttnn::MeshDevice& dev, const MxShape& m, MxForm form = MxForm::mxfp4, std::uint32_t count = kMxSlots) {
    const auto& slots = mx_weights(m, form, count);
    const std::size_t bytes = slots.front().pages.size();
    std::vector<std::uint32_t> v(slots.size() * bytes / 4);
    for (std::size_t s = 0; s < slots.size(); ++s) {
        std::memcpy(v.data() + (s * bytes / 4), slots[s].pages.data(), bytes);
    }
    const auto pages = static_cast<std::uint32_t>(bytes / 1088);
    return Tensor::from_vector(
        std::move(v), mx_spec(DataType::UINT32, Layout::ROW_MAJOR, {1, count, pages, 272}), &dev);
}

std::vector<float> mx_mask(const std::vector<std::uint32_t>& active, std::uint32_t count = kMxSlots) {
    std::vector<float> m(count, 0.0F);
    for (const std::uint32_t s : active) {
        m[s] = 1.0F;
    }
    return m;
}

Tensor mx_mask_tensor(ttnn::MeshDevice& dev, const std::vector<std::uint32_t>& active, std::uint32_t count = kMxSlots) {
    return Tensor::from_vector(
        mx_mask(active, count), mx_spec(DataType::BFLOAT16, Layout::ROW_MAJOR, {1, 1, 1, count}), &dev);
}

// i · S / n for i < n: the prototype's active slots and groups' slots (S = 20).
std::vector<std::uint32_t> mx_spread(std::uint32_t n, std::uint32_t count = kMxSlots) {
    std::vector<std::uint32_t> v;
    v.reserve(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        v.push_back(i * count / n);
    }
    return v;
}

// FP8-grid activations [rows, K] (act_quant of a bf16 normal sample; sigma 1.0 for gate and up, 0.05 for down's h).
std::vector<float> mx_fp8_rows(std::size_t rows, std::size_t cols, std::uint32_t seed, float sigma) {
    std::mt19937 gen(seed);
    std::normal_distribution<float> nd(0.0F, sigma);
    std::vector<float> x(rows * cols);
    for (auto& v : x) {
        v = ttiom::test::devexp::round_bf16(nd(gen));
    }
    return ttiom::test::devexp::act_quant_fp8(std::span<const float>(x));
}

// out[r, n] = sum_k x[r, k] W[n, k] in double for the rows of x [rows, K] (test_mxfp4_matmul.cpp's host_mm); threads
// over the columns.
std::vector<float> mx_host_mm(std::span<const float> x, std::size_t rows, const ttiom::test::devexp::Matrix& w) {
    const auto n = static_cast<std::size_t>(w.rows), k = static_cast<std::size_t>(w.cols);
    std::vector<float> out(rows * n);
    const std::size_t threads = std::clamp<std::size_t>(std::thread::hardware_concurrency(), 1, 16);
    std::vector<std::future<void>> jobs;
    jobs.reserve(threads);
    for (std::size_t t = 0; t < threads; ++t) {
        jobs.push_back(std::async(std::launch::async, [&, t] {
            for (std::size_t j = t; j < n; j += threads) {
                const float* wr = w.row(static_cast<int>(j));
                for (std::size_t r = 0; r < rows; ++r) {
                    double acc = 0;
                    for (std::size_t i = 0; i < k; ++i) {
                        acc += double(x[(r * k) + i]) * wr[i];
                    }
                    out[(r * n) + j] = static_cast<float>(acc);
                }
            }
        }));
    }
    for (auto& j : jobs) {
        j.get();
    }
    return out;
}

// The rel L2 of out's row blocks `blocks` ([rows, N] each, in order) against the host matmul of x's row blocks
// `x_blocks` by the slots `slots`; the reference rounded to bf16 for bf16 out (the op tests' check_close).
double mx_check(
    const Tensor& out,
    const std::vector<float>& x,
    const MxShape& m,
    std::uint32_t rows,
    const std::vector<std::uint32_t>& blocks,
    const std::vector<std::uint32_t>& x_blocks,
    const std::vector<std::uint32_t>& slots,
    MxForm form = MxForm::mxfp4,
    std::uint32_t count = kMxSlots) {
    const bool fp32 = out.dtype() == DataType::FLOAT32;
    const std::vector<float> got = out.to_vector<float>();
    const std::size_t block = std::size_t{rows} * m.n;
    double d2 = 0, w2 = 0;
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        const auto xs =
            std::span<const float>(x).subspan(std::size_t{x_blocks[i]} * rows * m.k, std::size_t{rows} * m.k);
        const std::vector<float> want = mx_host_mm(xs, rows, mx_weights(m, form, count)[slots[i]].w);
        for (std::size_t j = 0; j < block; ++j) {
            const double w = fp32 ? want[j] : ttiom::test::devexp::round_bf16(want[j]);
            const double d = double(got[(blocks[i] * block) + j]) - w;
            d2 += d * d;
            w2 += w * w;
        }
    }
    return std::sqrt(d2 / std::max(w2, 1e-30));
}

double mx_bound(DataType out) { return out == DataType::FLOAT32 ? 1e-3 : 4e-3; }

Tensor mx_x(ttnn::MeshDevice& dev, const std::vector<float>& x, const std::vector<std::uint32_t>& d) {
    return Tensor::from_vector(x, mx_spec(DataType::BFLOAT16, Layout::TILE, d), &dev);
}

// A grouped call over the groups' `slots` of `count` slots at m: 32 rows a group, x shared ([1, 1, 32, K]) or copied
// ([1, G, 32, K]: x repeated into every group, or with per_group each group its own rows, as down's h). check: +inf
// when any group's rows differ in a bit from the scan output of the same x rows and slot (run once in make), else the
// rel L2 against the fp64 host matmul. per_group needs distinct slots (the scan's per-slot x holds one block a slot).
// A slot of ttiom::ops::kMxfp4Pad is a padding group: its rows must be +0.
Case mx_grouped_case(
    ttnn::MeshDevice& d,
    const MxShape& m,
    std::uint32_t count,
    const std::vector<std::uint32_t>& slots,
    bool shared,
    bool per_group,
    DataType odt,
    float sigma,
    std::uint32_t seed) {
    using ttiom::ops::Mxfp4Mode;
    const auto G = static_cast<std::uint32_t>(slots.size());
    const Tensor w = mx_slots(d, m, MxForm::mxfp4, count);
    const std::vector<std::uint16_t> idx(slots.begin(), slots.end());
    const Tensor it = Tensor::from_vector(idx, mx_spec(DataType::UINT16, Layout::ROW_MAJOR, {1, 1, 1, G}), &d);
    const std::size_t block = std::size_t{R} * m.k;
    const std::vector<float> x = mx_fp8_rows(std::size_t{per_group ? G : 1U} * R, m.k, seed, sigma);
    std::vector<std::uint32_t> groups(G), x_blocks(G, 0), real, real_x, real_slots;  // real: not padding
    std::iota(groups.begin(), groups.end(), 0U);
    if (per_group) {
        x_blocks = groups;
    }
    for (std::uint32_t g = 0; g < G; ++g) {
        if (slots[g] != ttiom::ops::kMxfp4Pad) {
            real.push_back(g);
            real_x.push_back(x_blocks[g]);
            real_slots.push_back(slots[g]);
        }
    }
    Tensor xt;
    if (shared) {
        xt = mx_x(d, x, {1, 1, R, m.k});
    } else {
        std::vector<float> copies;
        copies.reserve(block * G);
        for (std::uint32_t g = 0; g < G; ++g) {
            const auto first = x.begin() + static_cast<std::ptrdiff_t>(block * x_blocks[g]);
            copies.insert(copies.end(), first, first + static_cast<std::ptrdiff_t>(block));
        }
        xt = mx_x(d, copies, {1, G, R, m.k});
    }
    // the scan of the same x rows and slots
    std::vector<float> scan_x(per_group ? block * count : block, 0.0F);
    for (std::size_t i = 0; i < (per_group ? real.size() : 1U); ++i) {
        std::copy_n(
            x.begin() + static_cast<std::ptrdiff_t>(block * (per_group ? real[i] : 0)),
            block,
            scan_x.begin() + static_cast<std::ptrdiff_t>(per_group ? block * real_slots[i] : 0));
    }
    const Tensor scan_out = zeros(d, {1, count, R, m.n}, odt);
    ttiom::ops::mxfp4_matmul(
        Mxfp4Mode::scan,
        mx_x(d, scan_x, {1, per_group ? count : 1U, R, m.k}),
        w,
        mx_mask_tensor(d, real_slots, count),
        scan_out);
    const auto scan = std::make_shared<const std::vector<float>>(scan_out.to_vector<float>());
    const Tensor out = zeros(d, {1, G, R, m.n}, odt);
    return Case{
        .run = [=] { ttiom::ops::mxfp4_matmul(Mxfp4Mode::grouped, xt, w, it, out); },
        .check =
            [=] {
                const std::vector<float> got = out.to_vector<float>();
                const std::size_t rows = std::size_t{R} * m.n;
                const std::vector<float> zero(rows, 0.0F);
                for (std::uint32_t g = 0; g < G; ++g) {
                    const float* want =
                        slots[g] == ttiom::ops::kMxfp4Pad ? zero.data() : scan->data() + (rows * slots[g]);
                    if (std::memcmp(got.data() + (rows * g), want, rows * sizeof(float)) != 0) {
                        return std::numeric_limits<double>::infinity();
                    }
                }
                return mx_check(out, x, m, R, real, real_x, real_slots, MxForm::mxfp4, count);
            },
        .against = "fp64 host, bitwise scan",
        .bound = mx_bound(odt)};
}

// The groups' slots of a compact call with `distinct` picked slots i · count / distinct, padded to G groups by
// repeating the last (devexp::CompactStage under bfp8_slot_matmul, and before OP-MXFP4-MATMUL-COMPACT) or with the
// padding index (pad).
std::vector<std::uint32_t> mx_padded(std::uint32_t distinct, std::uint32_t G, std::uint32_t count, bool pad = false) {
    std::vector<std::uint32_t> v = mx_spread(distinct, count);
    v.resize(G, pad ? std::uint32_t{ttiom::ops::kMxfp4Pad} : v.back());
    return v;
}

void add_mxfp4_matmul(Table& t) {
    using ttiom::ops::Mxfp4Mode;
    const auto bytes = [](const MxShape& m, std::uint32_t n) { return n * (double(m.n) * m.k / 2048) * kMxPageBytes; };
    for (const MxShape& m : kMxShapes) {
        const bool down = m.n == 5120;
        const DataType odt = down ? DataType::FLOAT32 : DataType::BFLOAT16;
        const float sigma = down ? 0.05F : 1.0F;
        for (const std::uint32_t n : {1U, 2U, 8U, 20U}) {
            const auto make = [=](ttnn::MeshDevice& d) {
                const Tensor w = mx_slots(d, m);
                const std::vector<std::uint32_t> active = mx_spread(n);
                const Tensor mask = mx_mask_tensor(d, active);
                const std::uint32_t xs = down ? kMxSlots : 1;  // down: per-slot h
                const std::vector<float> x = mx_fp8_rows(std::size_t{xs} * R, m.k, 7 + m.n, sigma);
                const Tensor xt = mx_x(d, x, {1, xs, R, m.k});
                const Tensor out = zeros(d, {1, kMxSlots, R, m.n}, odt);
                return Case{
                    .run = [=] { ttiom::ops::mxfp4_matmul(Mxfp4Mode::scan, xt, w, mask, out); },
                    .check =
                        [=] {
                            const std::vector<std::uint32_t> xb = down ? active : std::vector<std::uint32_t>(n, 0);
                            return mx_check(out, x, m, R, active, xb, active);
                        },
                    .against = "fp64 host",
                    .bound = mx_bound(odt)};
            };
            t.push_back({std::format("mxfp4_matmul/{}-scan-n{}", m.name, n), 20, bytes(m, n), make});
        }
        for (const std::uint32_t mg : {32U, 64U, 128U}) {
            for (const std::uint32_t n : {1U, 8U}) {
                const auto make = [=](ttnn::MeshDevice& d) {
                    const Tensor w = mx_slots(d, m);
                    const std::vector<std::uint32_t> slots = mx_spread(n);
                    const std::vector<std::uint16_t> idx(slots.begin(), slots.end());
                    const Tensor it =
                        Tensor::from_vector(idx, mx_spec(DataType::UINT16, Layout::ROW_MAJOR, {1, 1, 1, n}), &d);
                    const std::vector<float> x = mx_fp8_rows(std::size_t{n} * mg, m.k, 11 + mg + n, sigma);
                    const Tensor xt = mx_x(d, x, {1, n, mg, m.k});
                    const Tensor out = zeros(d, {1, n, mg, m.n}, odt);
                    std::vector<std::uint32_t> groups(n);
                    std::iota(groups.begin(), groups.end(), 0U);
                    return Case{
                        .run = [=] { ttiom::ops::mxfp4_matmul(Mxfp4Mode::grouped, xt, w, it, out); },
                        .check = [=] { return mx_check(out, x, m, mg, groups, groups, slots); },
                        .against = "fp64 host",
                        .bound = mx_bound(odt)};
                };
                t.push_back(
                    {std::format("mxfp4_matmul/{}-grouped-mg{}-g{}", m.name, mg, n), 20, bytes(m, n), make, n * mg});
            }
        }
        // The compact path (DECODE-MOE-COMPACT): 8 groups on 6 distinct slots (DeepSeek's k) and 2 repeats of the
        // last, x copied into each group (before OP-MXFP4-MATMUL-COMPACT) or shared; -g6: the 6 alone; -g8-pad: the
        // 6 and 2 padding groups (kMxfp4Pad, the compact path since). Down reads per-group h, never a shared x: its
        // groups are copied, the 6 alone or with 2 padding groups.
        const auto compact = [&](const std::string& variant, std::uint32_t G, bool shared, bool pad) {
            const std::vector<std::uint32_t> slots = mx_padded(6, G, kMxSlots, pad);
            const auto make = [=](ttnn::MeshDevice& d) {
                return mx_grouped_case(d, m, kMxSlots, slots, shared, down, odt, sigma, 13 + m.n);
            };
            t.push_back({std::format("mxfp4_matmul/{}-{}", m.name, variant), 20, bytes(m, pad ? 6 : G), make});
        };
        if (down) {
            compact("grouped-copied-g6", 6, false, false);
            compact("grouped-copied-g8-pad", 8, false, true);
            continue;
        }
        compact("grouped-copied-g8", 8, false, false);
        compact("grouped-shared-g8", 8, true, false);
        compact("grouped-shared-g6", 6, true, false);
        compact("grouped-shared-g8-pad", 8, true, true);
    }
    for (const std::uint32_t n : {1U, 2U, 8U}) {
        // Replay r's set: the eager set shifted by 1, 2, 3, 4, 6, 7 (never a multiple of 5, n = 8's period), so each
        // differs from the last and from the eager calls'.
        const auto set = [n](int replay) {
            const std::uint32_t shift = replay + 1 + (replay >= 4 ? 1 : 0);
            std::vector<std::uint32_t> v = mx_spread(n);
            for (std::uint32_t& s : v) {
                s = (s + shift) % kMxSlots;
            }
            return v;
        };
        const auto make = [=](ttnn::MeshDevice& d) {
            const MxShape g = kMxShapes[0], u = kMxShapes[1], dn = kMxShapes[2];
            const Tensor wg = mx_slots(d, g), wu = mx_slots(d, u), wd = mx_slots(d, dn);
            const auto mask = std::make_shared<Tensor>(mx_mask_tensor(d, mx_spread(n)));
            const Tensor x = mx_x(d, mx_fp8_rows(R, g.k, 1, 1.0F), {1, 1, R, g.k});
            const Tensor h = mx_x(d, mx_fp8_rows(std::size_t{kMxSlots} * R, dn.k, 2, 0.05F), {1, kMxSlots, R, dn.k});
            const auto outs = [&] {
                return std::array<Tensor, 3>{
                    zeros(d, {1, kMxSlots, R, g.n}, DataType::BFLOAT16),
                    zeros(d, {1, kMxSlots, R, u.n}, DataType::BFLOAT16),
                    zeros(d, {1, kMxSlots, R, dn.n}, DataType::FLOAT32)};
            };
            const std::array<Tensor, 3> out = outs(), eager = outs();
            const auto layer = [=](const std::array<Tensor, 3>& o) {
                ttiom::ops::mxfp4_matmul(Mxfp4Mode::scan, x, wg, *mask, o[0]);
                ttiom::ops::mxfp4_matmul(Mxfp4Mode::scan, x, wu, *mask, o[1]);
                ttiom::ops::mxfp4_matmul(Mxfp4Mode::scan, h, wd, *mask, o[2]);
            };
            return Case{
                .run = [=] { layer(out); },
                .differing =
                    [=] {
                        layer(eager);  // on the last replay's mask
                        return bf16_differing(out[0], eager[0]) + bf16_differing(out[1], eager[1]) +
                               differing(out[2], eager[2]);
                    },
                .before_replay =
                    [=](int r) {
                        const Tensor host = Tensor::from_vector(mx_mask(set(r)), mask->tensor_spec());
                        ttnn::copy_to_device(host, *mask, ttnn::QueueId(0));
                    },
                .against = "eager",
                .bound = 0};
        };
        const double layer_bytes = bytes(kMxShapes[0], n) + bytes(kMxShapes[1], n) + bytes(kMxShapes[2], n);
        t.push_back({std::format("mxfp4_matmul/bl-slotlist-n{}", n), 20, layer_bytes, make});
    }
    // Qwen's decode shapes (OP-MXFP4-MATMUL-COMPACT), S = 64 slots as bfp8_slot_matmul's twins: gate [512, 2048] (up
    // is gate's shape) and down [2048, 512], G groups or active slots on slots i · 64 / G.
    // qwen-gate-grouped-copied-g<G> (DECODE-MOE-COMPACT's compact path), -grouped-shared-g<G> (its gate and up after
    // this leaf), -scan-n<G> (shared x); -grouped-shared-g8-u6: 6 distinct slots and 2 repeats of the last, -g8-pad6:
    // the 6 and 2 padding groups, -g6: the 6 alone. qwen-down: per-group h, -grouped-copied and -scan-n<G> (per-slot
    // h).
    constexpr std::uint32_t kQwenSlots = 64;
    constexpr MxShape kQwenGate{"gate", 512, 2048}, kQwenDown{"down", 2048, 512};
    for (const MxShape& m : {kQwenGate, kQwenDown}) {
        const bool down = m.n > m.k;
        const DataType odt = down ? DataType::FLOAT32 : DataType::BFLOAT16;
        const float sigma = down ? 0.05F : 1.0F;
        const auto grouped = [&](const std::string& variant, const std::vector<std::uint32_t>& slots, bool shared) {
            const auto make = [=](ttnn::MeshDevice& d) {
                return mx_grouped_case(d, m, kQwenSlots, slots, shared, down, odt, sigma, 17 + m.n);
            };
            t.push_back(
                {std::format("mxfp4_matmul/qwen-{}-{}", m.name, variant),
                 20,
                 bytes(
                     m,
                     static_cast<std::uint32_t>(std::count_if(
                         slots.begin(), slots.end(), [](std::uint32_t v) { return v != ttiom::ops::kMxfp4Pad; }))),
                 make});
        };
        for (const std::uint32_t G : {8U, 16U, 32U, 64U}) {
            grouped(std::format("grouped-copied-g{}", G), mx_spread(G, kQwenSlots), false);
            if (!down) {
                grouped(std::format("grouped-shared-g{}", G), mx_spread(G, kQwenSlots), true);
            }
            const auto make = [=](ttnn::MeshDevice& d) {
                const Tensor w = mx_slots(d, m, MxForm::mxfp4, kQwenSlots);
                const std::vector<std::uint32_t> active = mx_spread(G, kQwenSlots);
                const Tensor mask = mx_mask_tensor(d, active, kQwenSlots);
                const std::uint32_t xs = down ? kQwenSlots : 1;  // down: per-slot h
                const std::vector<float> x = mx_fp8_rows(std::size_t{xs} * R, m.k, 7 + m.n, sigma);
                const Tensor xt = mx_x(d, x, {1, xs, R, m.k});
                const Tensor out = zeros(d, {1, kQwenSlots, R, m.n}, odt);
                return Case{
                    .run = [=] { ttiom::ops::mxfp4_matmul(Mxfp4Mode::scan, xt, w, mask, out); },
                    .check =
                        [=] {
                            const std::vector<std::uint32_t> xb = down ? active : std::vector<std::uint32_t>(G, 0);
                            return mx_check(out, x, m, R, active, xb, active, MxForm::mxfp4, kQwenSlots);
                        },
                    .against = "fp64 host",
                    .bound = mx_bound(odt)};
            };
            t.push_back({std::format("mxfp4_matmul/qwen-{}-scan-n{}", m.name, G), 20, bytes(m, G), make});
        }
        if (!down) {
            grouped("grouped-shared-g8-u6", mx_padded(6, 8, kQwenSlots), true);
            grouped("grouped-shared-g8-pad6", mx_padded(6, 8, kQwenSlots, true), true);
            grouped("grouped-shared-g6", mx_spread(6, kQwenSlots), true);
        }
    }
}

// ---- bfp8_slot_matmul: ttiom::ops::bfp8_slot_matmul on BFP8_b pages (make_bfp8_pages) in S = 64 slots at Qwen's
// expert dims, gate [512, 2048] (up is gate's shape) and down [2048, 512]; each case beside its twin mx-<case>,
// mxfp4_matmul at the same dims, x and picks on make_coded_pages. <m>-scan-n<n>: decode, 32 rows on n of the 64
// slots (i · 64 / n), shared x and bf16 out for gate, per-slot h and fp32 out for down; <m>-grouped-mg<Mg>-g<n>:
// prefill, n groups of Mg rows on slots i · 64 / n. x: random bf16 (sigma 1.0 gate, 0.05 down), no FP8 rounding for
// bfp8 (HiFi4: exact products); the mx twins' rounded to FP8 as the Hot path's (LoFi drops bf16 x's low bits, over
// the bounds).
// check: rel L2 against an fp64 host matmul on the decoded pages, with the op tests' bounds. GB/s: the active pages'
// read rate.

void add_bfp8_slot_matmul(Table& t) {
    using ttiom::ops::SlotMode;
    constexpr std::uint32_t kSlots = 64;
    constexpr MxShape kShapes[] = {{"gate", 512, 2048}, {"down", 2048, 512}};
    const auto bf16_rows = [](MxForm form, std::size_t rows, std::size_t cols, std::uint32_t seed, float sigma) {
        if (form == MxForm::mxfp4) {
            return mx_fp8_rows(rows, cols, seed, sigma);
        }
        std::mt19937 gen(seed);
        std::normal_distribution<float> nd(0.0F, sigma);
        std::vector<float> x(rows * cols);
        for (auto& v : x) {
            v = ttiom::test::devexp::round_bf16(nd(gen));
        }
        return x;
    };
    std::array<Table, 2> forms;  // bfp8, then the mx twins in the same order
    for (const MxForm form : {MxForm::bfp8, MxForm::mxfp4}) {
        Table& f = forms[form == MxForm::bfp8 ? 0 : 1];
        const auto op = form == MxForm::bfp8 ? &ttiom::ops::bfp8_slot_matmul : &ttiom::ops::mxfp4_matmul;
        const std::string prefix = form == MxForm::bfp8 ? "" : "mx-";
        const double page_elems = form == MxForm::bfp8 ? 1024 : 2048;
        const auto bytes = [=](const MxShape& m, std::uint32_t n) {
            return n * (double(m.n) * m.k / page_elems) * kMxPageBytes;
        };
        for (const MxShape& m : kShapes) {
            const bool down = m.n > m.k;
            const DataType odt = down ? DataType::FLOAT32 : DataType::BFLOAT16;
            const float sigma = down ? 0.05F : 1.0F;
            for (const std::uint32_t n : {1U, 8U, 64U}) {
                const auto make = [=](ttnn::MeshDevice& d) {
                    const Tensor w = mx_slots(d, m, form, kSlots);
                    const std::vector<std::uint32_t> active = mx_spread(n, kSlots);
                    const Tensor mask = mx_mask_tensor(d, active, kSlots);
                    const std::uint32_t xs = down ? kSlots : 1;  // down: per-slot h
                    const std::vector<float> x = bf16_rows(form, std::size_t{xs} * R, m.k, 7 + m.n, sigma);
                    const Tensor xt = mx_x(d, x, {1, xs, R, m.k});
                    const Tensor out = zeros(d, {1, kSlots, R, m.n}, odt);
                    return Case{
                        .run = [=] { op(SlotMode::scan, xt, w, mask, out); },
                        .check =
                            [=] {
                                const std::vector<std::uint32_t> xb = down ? active : std::vector<std::uint32_t>(n, 0);
                                return mx_check(out, x, m, R, active, xb, active, form, kSlots);
                            },
                        .against = "fp64 host",
                        .bound = mx_bound(odt)};
                };
                f.push_back({std::format("bfp8_slot_matmul/{}{}-scan-n{}", prefix, m.name, n), 20, bytes(m, n), make});
            }
            for (const std::uint32_t mg : {32U, 64U, 128U}) {
                for (const std::uint32_t n : {1U, 8U}) {
                    const auto make = [=](ttnn::MeshDevice& d) {
                        const Tensor w = mx_slots(d, m, form, kSlots);
                        const std::vector<std::uint32_t> slots = mx_spread(n, kSlots);
                        const std::vector<std::uint16_t> idx(slots.begin(), slots.end());
                        const Tensor it =
                            Tensor::from_vector(idx, mx_spec(DataType::UINT16, Layout::ROW_MAJOR, {1, 1, 1, n}), &d);
                        const std::vector<float> x = bf16_rows(form, std::size_t{n} * mg, m.k, 11 + mg + n, sigma);
                        const Tensor xt = mx_x(d, x, {1, n, mg, m.k});
                        const Tensor out = zeros(d, {1, n, mg, m.n}, odt);
                        std::vector<std::uint32_t> groups(n);
                        std::iota(groups.begin(), groups.end(), 0U);
                        return Case{
                            .run = [=] { op(SlotMode::grouped, xt, w, it, out); },
                            .check = [=] { return mx_check(out, x, m, mg, groups, groups, slots, form, kSlots); },
                            .against = "fp64 host",
                            .bound = mx_bound(odt)};
                    };
                    f.push_back(
                        {std::format("bfp8_slot_matmul/{}{}-grouped-mg{}-g{}", prefix, m.name, mg, n),
                         20,
                         bytes(m, n),
                         make,
                         n * mg});
                }
            }
        }
    }
    for (std::size_t i = 0; i < forms[0].size(); ++i) {  // each case beside its twin
        t.push_back(forms[0][i]);
        t.push_back(forms[1][i]);
    }
}

// ---- qsa_attention: ttiom::ops::qsa_attention on K/V [1, 2, 131,072, 256] of seeded bf16-exact values stored as
// BFP8_b or bf16, q [1, 16, R, 256] bf16 (fp32: -fp32q), lists by qsa_list at L = 2,052 (K = 512), out filled with
// 7.0 before the replays. decode-1: R = 32, row 0 n = 2,051 picked over all 131,072 rows, rows 1-31 padded;
// decode-32: row r n = 2,051 in region r of 4,096 rows; pad-32: every row padded; prefill-2048: causal_lists of an
// 8k prompt's last chunk (positions 6,144 .. 8,191, K = 512: n 2,048 .. 2,051). Bounding-term variants (BFP8_b,
// bf16 q, through detail::qsa_attention): -p<P> at P entries a piece (the others: kQsaPieceEntries), -f<F> at combine
// fan-in F (the others: kQsaCombineFanIn); decode-1-n128 one row of n = 128 (one piece); prefill-2048-bfp8-stage<s>
// with at most s slots of the K/V stage (0: every entry from DRAM; 1: 3,520 rows staged, the rest of the window from
// DRAM).
// check: the worst sampled row's rel L2 (every row at R = 32, every 64th of prefill's) against qsa_reference on q as
// uploaded and the row's K/V rows as read back; a NaN row, or a padded row not all +0, counts as +inf. GB/s: the K/V
// bytes the valid entries name (a 256-value row: 272 B BFP8_b, 512 B bf16; 2 heads, K and V), the gather's rate.

namespace qsa = ttiom::test::qsa;

constexpr std::uint32_t kQsaSeq = 131'072;
constexpr std::uint32_t kQsaListLen = 2052;
constexpr std::uint32_t kQsaFullRow = 2051;
constexpr float kQsaScale = 1.0F / 16.0F;

// The worst rel L2 of the sampled rows r = 0, step, 2·step, ...: each row against qsa_reference on a compact copy of
// the K/V rows it names (entries remapped to 0 .. n − 1: the same fp64 result), so no fp64 copy of all of K/V.
double qsa_check(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& out,
    const std::vector<std::uint32_t>& list,
    std::uint32_t rows,
    std::uint32_t step) {
    constexpr std::size_t kD = qsa::kHeadDim;
    const std::vector<float> qv = q.to_vector<float>(), kv = k.to_vector<float>(), vv = v.to_vector<float>();
    const std::vector<float> got = out.to_vector<float>();
    double worst = 0;
    for (std::uint32_t r = 0; r < rows; r += step) {
        const auto row = std::span(list).subspan(std::size_t{r} * kQsaListLen, kQsaListLen);
        const std::uint32_t n = qsa::valid_entries(row);
        if (n == 0) {
            const auto got_row = std::span(got).subspan(std::size_t{r} * qsa::kOutWidth, qsa::kOutWidth);
            if (std::any_of(
                    got_row.begin(), got_row.end(), [](float x) { return std::bit_cast<std::uint32_t>(x) != 0; })) {
                return INFINITY;
            }
            continue;
        }
        std::vector<double> qc(qsa::kQHeads * kD), kc(qsa::kKvHeads * n * kD), vc(kc.size());
        for (std::size_t h = 0; h < qsa::kQHeads; ++h) {
            std::copy_n(&qv[((h * rows) + r) * kD], kD, &qc[h * kD]);
        }
        for (std::size_t g = 0; g < qsa::kKvHeads; ++g) {
            for (std::size_t j = 0; j < n; ++j) {
                const std::size_t from = ((g * kQsaSeq) + row[j]) * kD, to = ((g * n) + j) * kD;
                std::copy_n(&kv[from], kD, &kc[to]);
                std::copy_n(&vv[from], kD, &vc[to]);
            }
        }
        std::vector<std::uint32_t> entries(n);
        std::iota(entries.begin(), entries.end(), 0U);
        std::vector<double> want(qsa::kOutWidth);
        const int ni = static_cast<int>(n);
        qsa::qsa_reference(1, 1, ni, ni, qc, kc, vc, entries, kQsaScale, want);
        const double e =
            qsa::row_rel_l2(want, std::span(got).subspan(std::size_t{r} * qsa::kOutWidth, qsa::kOutWidth), 0);
        worst = std::isnan(e) ? INFINITY : std::max(worst, e);  // std::max would drop a NaN row
    }
    return worst;
}

void add_qsa_attention(Table& t) {
    using Rows = std::vector<qsa::RowPicks>;
    const auto decode = [](std::uint32_t n) {
        return [=] {
            Rows rows(R);
            rows[0] = qsa::region_picks(51, 0, kQsaSeq, n);
            return rows;
        };
    };
    const auto decode_32 = [] {
        Rows rows;
        for (std::uint32_t r = 0; r < R; ++r) {
            rows.push_back(qsa::region_picks(52 + r, r * 4096, 4096, kQsaFullRow));
        }
        return rows;
    };
    const auto pad_32 = [] { return Rows(R); };
    const auto prefill = [] { return qsa::causal_lists(53, kChunk, 6144, 0, 512); };
    // n of every row, for the GB/s column without building the lists: decode n, decode-32 32 · 2,051, prefill the
    // causal rows' 2,048 + (p + 1) mod 4.
    double prefill_entries = 0;
    for (std::uint32_t p = 6144; p < 6144 + kChunk; ++p) {
        prefill_entries += 2048 + ((p + 1) % 4);
    }
    const auto add = [&](const std::string& name,
                         std::uint32_t rows,
                         double entries,
                         const std::function<Rows()>& lists,
                         DataType kv_dt,
                         DataType q_dt,
                         std::uint32_t piece,  // 0 (and fan_in 0): ttiom::ops::qsa_attention's own P and F
                         std::uint32_t fan_in = 0,
                         std::uint32_t stage_slots = ttiom::ops::detail::kQsaStageAuto) {
        const auto make = [=](ttnn::MeshDevice& d) {
            const std::vector<std::uint32_t> list = qsa::qsa_list(lists(), kQsaListLen);
            std::vector<float> host(std::size_t{qsa::kKvHeads} * kQsaSeq * qsa::kHeadDim);
            const auto kv_spec = mx_spec(kv_dt, Layout::TILE, {1, qsa::kKvHeads, kQsaSeq, qsa::kHeadDim});
            qsa::fill(61, host, -1.0F, 1.0F, true);
            const Tensor k = Tensor::from_vector(host, kv_spec, &d);
            qsa::fill(62, host, -1.0F, 1.0F, true);
            const Tensor v = Tensor::from_vector(host, kv_spec, &d);
            std::vector<float> qh(std::size_t{qsa::kQHeads} * rows * qsa::kHeadDim);
            qsa::fill(63, qh, -1.0F, 1.0F, q_dt == DataType::BFLOAT16);
            const Tensor q =
                Tensor::from_vector(qh, mx_spec(q_dt, Layout::TILE, {1, qsa::kQHeads, rows, qsa::kHeadDim}), &d);
            const Tensor lt =
                Tensor::from_vector(list, mx_spec(DataType::UINT32, Layout::ROW_MAJOR, {1, 1, rows, kQsaListLen}), &d);
            const Tensor out = Tensor::from_vector(
                std::vector<float>(std::size_t{rows} * qsa::kOutWidth, 7.0F),
                mx_spec(q_dt, Layout::TILE, {1, 1, rows, qsa::kOutWidth}),
                &d);
            const std::uint32_t step = rows == R ? 1 : rows / 32;
            return Case{
                .run =
                    [=] {
                        if (piece == 0 && fan_in == 0 && stage_slots == ttiom::ops::detail::kQsaStageAuto) {
                            ttiom::ops::qsa_attention(q, k, v, lt, kQsaScale, out);
                        } else {
                            ttiom::ops::detail::qsa_attention(
                                q,
                                k,
                                v,
                                lt,
                                kQsaScale,
                                out,
                                piece == 0 ? ttiom::ops::detail::kQsaPieceEntries : piece,
                                fan_in == 0 ? ttiom::ops::detail::kQsaCombineFanIn : fan_in,
                                stage_slots);
                        }
                    },
                .check = [=] { return qsa_check(q, k, v, out, list, rows, step); },
                .against = "fp64 host",
                .bound = q_dt == DataType::FLOAT32 ? 1e-3 : 4e-3};
        };
        const double row_bytes = kv_dt == DataType::BFLOAT8_B ? 272 : 512;
        t.push_back({"qsa_attention/" + name, rows == R ? 20 : 1, entries * qsa::kKvHeads * 2 * row_bytes, make, rows});
    };
    const auto f32 = DataType::FLOAT32;
    const auto bf16 = DataType::BFLOAT16;
    for (const auto [kv_dt, tag] : {std::pair{DataType::BFLOAT8_B, "bfp8"}, std::pair{bf16, "bf16"}}) {
        add(std::format("decode-1-{}", tag), R, kQsaFullRow, decode(kQsaFullRow), kv_dt, bf16, 0);
        if (kv_dt == DataType::BFLOAT8_B) {
            add("decode-1-bfp8-fp32q", R, kQsaFullRow, decode(kQsaFullRow), kv_dt, f32, 0);
        }
        add(std::format("decode-32-{}", tag), R, 32.0 * kQsaFullRow, decode_32, kv_dt, bf16, 0);
        add(std::format("pad-32-{}", tag), R, 0, pad_32, kv_dt, bf16, 0);
        add(std::format("prefill-2048-{}", tag), kChunk, prefill_entries, prefill, kv_dt, bf16, 0);
    }
    const auto bfp8 = DataType::BFLOAT8_B;
    for (const std::uint32_t p : {32U, 64U, 96U, 128U, 160U, 192U, 256U}) {
        add(std::format("decode-1-bfp8-p{}", p), R, kQsaFullRow, decode(kQsaFullRow), bfp8, bf16, p);
    }
    for (const std::uint32_t f : {2U, 3U, 4U, 8U, 16U}) {
        add(std::format("decode-1-bfp8-f{}", f), R, kQsaFullRow, decode(kQsaFullRow), bfp8, bf16, 0, f);
    }
    add("decode-1-bfp8-n128", R, 128, decode(128), bfp8, bf16, 0);
    for (const std::uint32_t p : {64U, 128U, 256U}) {
        add(std::format("prefill-2048-bfp8-p{}", p), kChunk, prefill_entries, prefill, bfp8, bf16, p);
    }
    for (const std::uint32_t slots : {0U, 1U}) {
        add(std::format("prefill-2048-bfp8-stage{}", slots), kChunk, prefill_entries, prefill, bfp8, bf16, 0, 0, slots);
    }
}

// ---- gdn_step: ttiom::ops::gdn_step at Qwen's dims (H_k 16, H_v 32, N 32), qkv, conv_w and out bf16 (the caller's
// dtypes), g and β fp32, every tensor in DRAM. One fixed part table per bench: d1 one row of set 0; w16 16 rows; p32
// 32 rows; s32 32 Sessions of one row (set i at row i); mix sets 0-7 one row each, set 8 rows 8-23, set 9 rows 24-31.
// Random inputs (g by the decay class of the value head h % 3: 0, [−1e-3, 0), [−5, −1e-3)), every set's state and
// history random. check: rel L2 of the whole out against gdn_reference (fp64) from the same start (state and history
// rewritten first: the replays changed them), with DEVICE's bf16 out bound. GB/s: s32's state read + write.

void add_gdn_step(Table& t) {
    using ttiom::ops::GdnPart;
    constexpr int kHk = 16, kHv = 32, kSets = 32;
    constexpr std::uint32_t kC = (2 * kHk + kHv) * 128, kOutW = kHv * 128, kSetElems = kHv * 128 * 128;
    struct Host {
        std::vector<float> qkv, g, beta, conv_w, state, conv_state;
    };
    const auto bench = [](std::vector<GdnPart> parts) {
        return [=](ttnn::MeshDevice& d) {
            const auto host = std::make_shared<Host>();
            std::mt19937 gen(17);
            std::normal_distribution<float> nd(0.0F, 1.0F);
            std::uniform_real_distribution<float> uni(0.0F, 1.0F);
            const auto bf16 = [](float x) {
                return std::bit_cast<float>(std::bit_cast<std::uint32_t>(x) & 0xFFFF0000U);
            };
            for (std::uint32_t i = 0; i < R * kC; ++i) {
                host->qkv.push_back(bf16(nd(gen)));
            }
            for (std::uint32_t i = 0; i < R * kHv; ++i) {
                const float u = uni(gen);
                const int c = static_cast<int>(i % kHv) % 3;
                host->g.push_back(
                    c == 0 ? 0.0F : (c == 1 ? -1e-3F * (0.01F + 0.99F * u) : -1e-3F - (5.0F - 1e-3F) * u));
                host->beta.push_back(0.02F + 0.96F * uni(gen));
            }
            for (std::uint32_t i = 0; i < 4 * kC; ++i) {
                host->conv_w.push_back(bf16(0.5F * nd(gen)));
            }
            for (std::uint32_t i = 0; i < kSets * kSetElems; ++i) {
                host->state.push_back(0.1F * nd(gen));
            }
            for (std::uint32_t i = 0; i < 3 * kSets * kC; ++i) {
                host->conv_state.push_back(nd(gen));
            }
            const auto spec = [](DataType dt, Layout layout, const std::vector<std::uint32_t>& dims) {
                return tt::tt_metal::TensorSpec(
                    shape(dims), tt::tt_metal::TensorLayout(dt, tt::tt_metal::PageConfig(layout), MemoryConfig{}));
            };
            const auto put =
                [&](const std::vector<float>& v, DataType dt, Layout layout, std::vector<std::uint32_t> s) {
                    return Tensor::from_vector(v, spec(dt, layout, s), &d);
                };
            const Tensor qkv = put(host->qkv, DataType::BFLOAT16, Layout::TILE, {R, kC});
            const Tensor g = put(host->g, DataType::FLOAT32, Layout::TILE, {R, kHv});
            const Tensor beta = put(host->beta, DataType::FLOAT32, Layout::TILE, {R, kHv});
            const Tensor conv_w = put(host->conv_w, DataType::BFLOAT16, Layout::ROW_MAJOR, {4, kC});
            const auto table = ttiom::ops::gdn_step_table(parts, kSets);
            const Tensor pt = Tensor::from_vector(
                std::vector<std::uint32_t>(table.begin(), table.end()),
                spec(DataType::UINT32, Layout::ROW_MAJOR, {1, 128}),
                &d);
            const Tensor state = put(host->state, DataType::FLOAT32, Layout::TILE, {kSets, kHv, 128, 128});
            const Tensor conv_state = put(host->conv_state, DataType::FLOAT32, Layout::ROW_MAJOR, {3 * kSets, kC});
            const Tensor out = zeros(d, {R, kOutW}, DataType::BFLOAT16);
            const auto run = [=] { ttiom::ops::gdn_step(qkv, g, beta, conv_w, pt, state, conv_state, out, kHk); };
            const auto check = [=] {
                const auto refill = [](const std::vector<float>& v, Tensor to) {  // a handle on the same buffer
                    ttnn::copy_to_device(Tensor::from_vector(v, to.tensor_spec()), to, ttnn::QueueId(0));
                };
                refill(host->state, state);
                refill(host->conv_state, conv_state);
                run();
                const std::vector<float> got = out.to_vector<float>();
                const auto wide = [](const std::vector<float>& v) { return std::vector<double>(v.begin(), v.end()); };
                std::vector<double> s = wide(host->state), cs = wide(host->conv_state), want(R * kOutW);
                ttiom::test::gdn_reference(
                    {kHk, kHv, kSets},
                    parts,
                    wide(host->qkv),
                    wide(host->g),
                    wide(host->beta),
                    wide(host->conv_w),
                    s,
                    cs,
                    want);
                double num = 0, den = 0;
                for (std::size_t i = 0; i < want.size(); ++i) {
                    num += (got[i] - want[i]) * (got[i] - want[i]);
                    den += want[i] * want[i];
                }
                return std::sqrt(num / den);
            };
            return Case{.run = run, .check = check, .against = "gdn_reference", .bound = 4e-3};
        };
    };
    std::vector<GdnPart> s32, mix;
    for (std::uint32_t i = 0; i < 32; ++i) {
        s32.push_back({i, i, 1, 1});
    }
    for (std::uint32_t i = 0; i < 8; ++i) {
        mix.push_back({i, i, 1, 1});
    }
    mix.push_back({8, 8, 16, 16});
    mix.push_back({9, 24, 8, 8});
    t.push_back({"gdn_step/d1", 20, 0, bench({{0, 0, 1, 1}})});
    t.push_back({"gdn_step/w16", 20, 0, bench({{0, 0, 16, 16}})});
    t.push_back({"gdn_step/p32", 20, 0, bench({{0, 0, 32, 32}})});
    t.push_back({"gdn_step/s32", 20, 2.0 * kSets * kSetElems * 4, bench(s32)});
    t.push_back({"gdn_step/mix", 20, 0, bench(mix)});
}

Table benches() {
    Table t;
    add_weight_matmuls(t);
    add_qwen_matmuls(t);
    add_wo_a(t);
    add_head(t);
    add_hc_mixes(t);
    add_hc_mixes_op(t);
    add_rms(t);
    add_hc_column(t);
    add_hc(t);
    add_hc_post(t);
    add_hc_pre(t);
    add_block_norm(t);
    add_index_list(t);
    add_qsa_index_list(t);
    add_index_candidates(t);
    add_sinkhorn(t);
    add_head_tail(t);
    add_tile_row_read(t);
    add_rounding(t);
    add_attn_glue(t);
    add_sdpa_glue(t);
    add_mxfp4_matmul(t);
    add_bfp8_slot_matmul(t);
    add_qsa_attention(t);
    add_gdn_step(t);
    add_qwen_narrow(t);
    return t;
}

// ---- the timing core -----------------------------------------------------------------------------------------------

constexpr int kReplays = 6;  // the first is dropped

void time_bench(ttnn::MeshDevice& dev, const Bench& b, int reps) {
    namespace trace = ttnn::operations::trace;
    Case c;
    const auto verdict = [&](double v) {
        return c.bound ? std::format(" (bound {:.3g}: {})", *c.bound, v <= *c.bound ? "ok" : "FAIL") : std::string();
    };
    const auto checks = [&] {
        const char* name = b.name.c_str();
        const char* vs = c.against.c_str();
        if (c.check) {
            try {
                const double v = c.check();
                std::printf("  %s check rel L2 vs %s: %.3g%s\n", name, vs, v, verdict(v).c_str());
            } catch (const std::exception& e) {
                std::printf("  %s check FAILED: %.300s\n", name, e.what());
            }
        }
        if (c.max_abs) {
            try {
                const double v = c.max_abs();
                std::printf("  %s check max abs vs %s: %.3g%s\n", name, vs, v, verdict(v).c_str());
            } catch (const std::exception& e) {
                std::printf("  %s check FAILED: %.300s\n", name, e.what());
            }
        }
        if (c.differing) {
            try {
                const std::size_t v = c.differing();
                std::printf("  %s check differing values vs %s: %zu%s\n", name, vs, v, verdict(double(v)).c_str());
            } catch (const std::exception& e) {
                std::printf("  %s check FAILED: %.300s\n", name, e.what());
            }
        }
        std::fflush(stdout);
    };
    try {
        c = b.make(dev);
        if (c.run) {
            c.run();
            c.run();
        }
        finish(dev);
    } catch (const std::exception& e) {
        std::printf("%-34s FAILED eager: %.300s\n", b.name.c_str(), e.what());
        std::fflush(stdout);
        return;
    }
    if (!c.run) {
        std::printf("%-34s no device work (a page view)\n", b.name.c_str());
        checks();
        return;
    }
    std::vector<double> us;
    std::optional<ttnn::MeshTraceId> id;
    try {
        id = trace::begin_trace_capture(&dev, ttnn::QueueId(0));
        for (int i = 0; i < reps; ++i) {
            c.run();
        }
        trace::end_trace_capture(&dev, *id, ttnn::QueueId(0));
        for (int r = 0; r < kReplays; ++r) {
            if (c.before_replay) {
                c.before_replay(r);
                finish(dev);
            }
            const auto t0 = std::chrono::steady_clock::now();
            trace::execute_trace(&dev, *id, ttnn::QueueId(0), false);
            finish(dev);
            const auto t1 = std::chrono::steady_clock::now();
            if (r > 0) {
                us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / reps);
            }
        }
        trace::release_trace(&dev, *id);
    } catch (const std::exception& e) {
        std::printf("%-34s FAILED trace: %.300s\n", b.name.c_str(), e.what());
        std::fflush(stdout);
        if (id) {
            try {  // leave capture mode and free the trace if tt-metal still can; the error above is the result
                trace::end_trace_capture(&dev, *id, ttnn::QueueId(0));
            } catch (const std::exception&) {  // NOLINT(bugprone-empty-catch): the first error is the result
            }
            try {
                trace::release_trace(&dev, *id);
            } catch (const std::exception&) {  // NOLINT(bugprone-empty-catch): the first error is the result
            }
        }
        return;
    }
    std::sort(us.begin(), us.end());
    const double median = us[us.size() / 2];
    std::printf("%-34s %9.1f us/call (best %9.1f)", b.name.c_str(), median, us.front());
    if (b.bytes > 0) {
        std::printf("  %6.1f GB/s", b.bytes / (median * 1e3));
    }
    std::printf("\n");
    checks();
}

std::string command_output(const std::string& command) {
    std::string out;
    if (FILE* pipe = ::popen(command.c_str(), "r")) {  // NOLINT(cert-env33-c): fixed commands, no user input
        std::array<char, 256> buffer{};
        while (std::fgets(buffer.data(), buffer.size(), pipe) != nullptr) {
            out += buffer.data();
        }
        ::pclose(pipe);
    }
    while (!out.empty() && (out.back() == '\n' || out.back() == ' ')) {
        out.pop_back();
    }
    return out;
}

std::string ttiom_commit() {
    const std::string git = "git -C '" TTIOM_SOURCE_DIR "' ";
    std::string commit = command_output(git + "rev-parse --short=10 HEAD 2>/dev/null");
    if (!command_output(git + "status --porcelain --untracked-files=no 2>/dev/null").empty()) {
        commit += "-dirty";
    }
    return commit;
}

// "1-min load <l>, io full avg60 <p>", as the model benchmarks' machine_state()
// (test/models/deepseek/support/model_stack.hpp), whose library brings doctest's main.
std::string machine_state() {
    std::string load, io;
    std::ifstream("/proc/loadavg") >> load;
    std::ifstream pressure("/proc/pressure/io");
    for (std::string line; std::getline(pressure, line);) {
        if (line.starts_with("full")) {
            const auto at = line.find("avg60=");
            io = line.substr(at + 6, line.find(' ', at) - at - 6);
        }
    }
    return std::format("1-min load {}, io full avg60 {}", load, io);
}

constexpr const char* kUsage =
    "usage: opbench [--list] [--reps N] [glob ...]\n"
    "  glob     fnmatch pattern on the bench names, e.g. 'w1/*' (none: every bench)\n"
    "  --list   print the selected benches (name, reps, weight MB) without opening the device\n"
    "  --reps N calls per trace for every selected bench (default: each bench's own)\n"
    "  TTIOM_OPBENCH_ARGS: more arguments, split on spaces, after the command line's\n";

int opbench_main(int argc, char** argv) {
    std::vector<std::string> args(argv + 1, argv + argc);
    if (const char* extra = std::getenv("TTIOM_OPBENCH_ARGS")) {
        std::istringstream words(extra);
        args.insert(args.end(), std::istream_iterator<std::string>(words), std::istream_iterator<std::string>());
    }
    bool list = false;
    std::optional<int> reps;
    std::vector<std::string> globs;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        if (a == "--help" || a == "-h") {
            std::cout << kUsage;
            return 0;
        }
        if (a == "--list") {
            list = true;
        } else if (a == "--reps") {
            std::size_t used = 0;
            int n = 0;
            try {
                n = i + 1 < args.size() ? std::stoi(args[i + 1], &used) : 0;
            } catch (const std::exception&) {
                used = 0;
            }
            if (i + 1 >= args.size() || used != args[i + 1].size() || n < 1) {
                std::cerr << "opbench: --reps needs a positive integer\n" << kUsage;
                return 2;
            }
            reps = n;
            ++i;
        } else if (a.starts_with("-")) {
            std::cerr << "opbench: unknown option '" << a << "'\n" << kUsage;
            return 2;
        } else {
            globs.push_back(a);
        }
    }
    const Table table = benches();
    {
        std::vector<std::string> names;
        for (const Bench& b : table) {
            names.push_back(b.name);
        }
        std::sort(names.begin(), names.end());
        if (const auto dup = std::adjacent_find(names.begin(), names.end()); dup != names.end()) {
            std::cerr << "opbench: bench name '" << *dup << "' is repeated\n";
            return 2;
        }
    }
    std::vector<const Bench*> selected;
    for (const std::string& g : globs) {
        if (std::none_of(table.begin(), table.end(), [&](const Bench& b) {
                return ::fnmatch(g.c_str(), b.name.c_str(), 0) == 0;
            })) {
            std::cerr << "opbench: '" << g << "' matches no bench (--list shows them)\n";
            return 2;
        }
    }
    for (const Bench& b : table) {
        if (globs.empty() || std::any_of(globs.begin(), globs.end(), [&](const std::string& g) {
                return ::fnmatch(g.c_str(), b.name.c_str(), 0) == 0;
            })) {
            selected.push_back(&b);
        }
    }
    if (list) {
        for (const Bench* b : selected) {
            std::printf("%-34s reps %3d  rows %4u", b->name.c_str(), reps.value_or(b->reps), b->rows);
            if (b->bytes > 0) {
                std::printf("  weight %7.1f MB", b->bytes / 1e6);
            }
            std::printf("\n");
        }
        return 0;
    }

    std::printf(
        "opbench: ttiom %s, tt-metal %s\n",
        ttiom_commit().c_str(),
        command_output("dpkg-query -W -f '${Version}' tt-metalium 2>/dev/null").c_str());
    std::printf("opbench: start: %s\n", machine_state().c_str());
    std::fflush(stdout);
    {
        // The engine's device configuration (L1 layout, trace region, CQs), so ops are placed as in the engine.
        const auto device = ttiom::dense::open_device(ttiom::dense::DeviceConfig{});
        const CoreCoord g = device->compute_with_storage_grid_size(), dg = device->dram_grid_size();
        std::printf("opbench: grid %zux%zu, dram grid %zux%zu, %zu benches\n", g.x, g.y, dg.x, dg.y, selected.size());
        std::fflush(stdout);
        for (const Bench* b : selected) {
            time_bench(*device, *b, reps.value_or(b->reps));  // its tensors are freed before the next bench
        }
    }
    std::printf("opbench: end: %s\n", machine_state().c_str());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return opbench_main(argc, argv);
    } catch (const std::exception& e) {  // the error and exit 1, not an abort
        std::fprintf(stderr, "opbench: %s\n", e.what());
        return 1;
    }
}
