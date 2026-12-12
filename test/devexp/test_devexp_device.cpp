// SPDX-License-Identifier: Apache-2.0

// HotExpertFfn on synthetic Coded Form slots at real shapes against the host emulation (002-ENGINE/DEVEXP
// acceptance 1, 3, 4; 004-IQUANTS/CODED-FFN). Weights N(0, 0.02) rounded to FP4 values per 32 along K (the Coded
// Form's scale block), packed by pack_coded once per matrix. Slot s of a matrix holds those pages rotated by a
// slot-specific number of tile rows, a distinct expert; the reference is the emulation on the host decode of the
// pages. Inputs are golden s2 ffn.x rows, FP8-rounded.

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <future>
#include <iterator>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/allocator.hpp>
#include <tt-metalium/mesh_command_queue.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "act_quant.hpp"
#include "bfp8.hpp"
#include "alloc_check.hpp"
#include "coded.hpp"
#include "deepseek_shape.hpp"
#include "device_fixture.hpp"
#include "devexp/tables.hpp"
#include "devexp_test.hpp"
#include "emulation.hpp"
#include "golden.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/devexp/hot_expert_ffn.hpp"
#include "ttiom/ops/bfp8_slot_matmul.hpp"
#include "ttiom/ops/mxfp4_matmul.hpp"

using namespace ttiom;
using namespace ttiom::test::devexp;
using ttiom::test::dense::device;

namespace {

constexpr int kMaxRows = 128;

// One packing of an FP4-valued N(0, 0.02) matrix, gate and up [2304, 5120], down [5120, 2304]: its Coded Form pages
// and their host decode.
struct Base {
    std::vector<std::byte> pages;
    Matrix weights;
    int tile_rows;
};

std::vector<float> normal_weights(int rows, int cols, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0F, 0.02F);
    std::vector<float> w(static_cast<std::size_t>(rows) * cols);
    for (float& v : w) {
        v = normal(rng);
    }
    return w;
}

// pack_coded's Coded Form pages of gate, up or down (matrix 0, 1, 2) at (dim, inter).
Base make_coded_base(int matrix, int dim = kDim, int inter = kInter) {
    const int rows = matrix == 2 ? dim : inter;
    const int cols = matrix == 2 ? inter : dim;
    std::vector<float> w = normal_weights(rows, cols, static_cast<unsigned>(100 + matrix));
    round_fp4_per32(w);
    std::vector<std::byte> pages = pack_coded(w, rows, cols);
    Matrix m = decode_coded(pages, rows, cols);
    return Base{std::move(pages), std::move(m), rows / 32};
}

// The three Coded Form packings, built on three threads once.
const Base& coded_base(int matrix) {
    static const std::vector<Base> bases = [] {
        std::vector<std::future<Base>> built;
        built.reserve(3);
        for (int m = 0; m < 3; ++m) {
            built.push_back(std::async(std::launch::async, [m] { return make_coded_base(m); }));
        }
        std::vector<Base> out;
        out.reserve(built.size());
        for (auto& b : built) {
            out.push_back(b.get());
        }
        return out;
    }();
    return bases[matrix];
}

struct Layer {
    SlotTensors slots;
    std::vector<Expert> experts;    // by slot
    std::vector<std::int16_t> ids;  // expert id by slot
};

// S slots; slot s holds expert order[s] (s when order is empty): expert j's matrices are the bases rotated by
// rotation(j) tile rows, and its id is id(j); [1, S, P, 272] UINT32 ROW_MAJOR tensors, P the base's 1,088-B pages
// (N·K / 2048 MXFP4, N·K / 1024 BFP8_b). base(m): matrix m's packing (coded_base's by default).
Layer make_layer(int S, int seed, std::vector<int> order = {}, const Base& (*base)(int) = coded_base) {
    if (order.empty()) {
        for (int s = 0; s < S; ++s) {
            order.push_back(s);
        }
    }
    Layer layer;
    layer.slots.count = static_cast<std::uint16_t>(S);
    layer.experts.resize(S);
    for (int m = 0; m < 3; ++m) {
        const Base& b = base(m);
        const tt::tt_metal::TensorSpec spec(
            ttnn::Shape({1, static_cast<std::uint32_t>(S), static_cast<std::uint32_t>(b.pages.size() / 1088), 272}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::UINT32,
                tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                tt::tt_metal::MemoryConfig{}));
        ttnn::Tensor t = ttnn::create_device_tensor(spec, &device());
        const auto row_bytes = static_cast<std::ptrdiff_t>(b.pages.size() / b.tile_rows);
        for (int s = 0; s < S; ++s) {
            const int rotation = (7 * order[s] + 3 * m + seed) % b.tile_rows;
            std::vector<std::byte> pages(b.pages.begin() + rotation * row_bytes, b.pages.end());
            pages.insert(pages.end(), b.pages.begin(), b.pages.begin() + rotation * row_bytes);
            ttnn::copy_to_device(
                device().mesh_command_queue(0),
                pages.data(),
                t,
                tt::tt_metal::BufferRegion(s * pages.size(), pages.size()));
            Matrix& e = m == 0 ? layer.experts[s].gate : m == 1 ? layer.experts[s].up : layer.experts[s].down;
            e = b.weights.shifted(32 * rotation);
        }
        (m == 0 ? layer.slots.gate : m == 1 ? layer.slots.up : layer.slots.down) = std::move(t);
    }
    for (int s = 0; s < S; ++s) {
        layer.ids.push_back(static_cast<std::int16_t>((5 * order[s] + 3 * seed) % 64));
    }
    return layer;
}

// A Qwen-like MoeShape (docs/MODELS.md § 6.11): dims 2,048 / 512, k 8, no clamp, no FP8 rounding of h.
constexpr ttiom::moe::MoeShape kQwenLike{
    .layers = 1, .experts = 64, .k = 8, .dim = 2048, .inter = 512, .swiglu_limit = 0.0F, .round_fp8 = false};

// The three packings at kQwenLike's dims, built once.
const Base& qwen_base(int matrix) {
    static const std::vector<Base> bases = [] {
        std::vector<Base> out;
        for (int m = 0; m < 3; ++m) {
            out.push_back(make_coded_base(m, kQwenLike.dim, kQwenLike.inter));
        }
        return out;
    }();
    return bases[static_cast<std::size_t>(matrix)];
}

// The BFP8_b pages of the three matrices at kQwenLike's dims (make_bfp8_pages) and their exact decode, built once.
const Base& qwen_bfp8_base(int matrix) {
    static const std::vector<Base> bases = [] {
        std::vector<Base> out;
        for (int m = 0; m < 3; ++m) {
            const int rows = m == 2 ? kQwenLike.dim : kQwenLike.inter;
            const int cols = m == 2 ? kQwenLike.inter : kQwenLike.dim;
            std::vector<std::byte> pages = make_bfp8_pages(rows, cols, 0xB8F00ULL + static_cast<std::uint64_t>(m));
            Matrix w = decode_bfp8_pages(pages, rows, cols);
            out.push_back(Base{std::move(pages), std::move(w), rows / 32});
        }
        return out;
    }();
    return bases[static_cast<std::size_t>(matrix)];
}

// The mini Qwen directory's MoeShape (LOADER's qwen4-model/): dims 64 / 64, k 2, no clamp, no FP8 rounding. Its
// buffers' pages per slot (2) are not a multiple of the DRAM banks, and gate's and up's fp32 copies (2 × 64 columns)
// do not fit in y's 64.
constexpr ttiom::moe::MoeShape kMiniShape{
    .layers = 1, .experts = 4, .k = 2, .dim = 64, .inter = 64, .swiglu_limit = 0.0F, .round_fp8 = false};

const Base& mini_base(int matrix) {
    static const std::vector<Base> bases = [] {
        std::vector<Base> out;
        for (int m = 0; m < 3; ++m) {
            out.push_back(make_coded_base(m, kMiniShape.dim, kMiniShape.inter));
        }
        return out;
    }();
    return bases[static_cast<std::size_t>(matrix)];
}

// The test model: per layer its slots; layer 4 has none (an all-CPU layer); layer 5 holds layer 2's experts in other
// slots.
struct Model {
    std::vector<Layer> layers;
    std::unique_ptr<HotExpertFfn> ffn;
};

Model& model() {
    static std::unique_ptr<Model> m;
    if (!m) {
        m = std::make_unique<Model>();
        m->layers.push_back(make_layer(8, 0));
        m->layers.push_back(make_layer(7, 1));
        m->layers.push_back(make_layer(6, 2));
        m->layers.push_back(make_layer(6, 3));
        m->layers.emplace_back();
        m->layers.push_back(make_layer(6, 2, {5, 3, 1, 4, 0, 2}));
        m->ffn =
            std::make_unique<HotExpertFfn>(device(), ttiom::test::kDeepSeekShape, &ttiom::ops::mxfp4_matmul, kMaxRows);
        std::vector<std::uint16_t> slots;
        for (const Layer& l : m->layers) {
            slots.push_back(l.slots.count);
        }
        m->ffn->allocate_scan(slots);
        test::dense::before_device_close([] { m.reset(); });
    }
    return *m;
}

// rows golden s2 ffn.x rows of layer 0 from position first, FP8-rounded: [rows, 5120].
std::vector<float> golden_x(int first, int rows) {
    static const test::dense::Golden golden = test::dense::Golden::open("s2");
    const auto x = golden.rows(0, "ffn.x", first, rows);
    return act_quant_fp8(std::span<const float>(x.data));
}

// picks for rows [0, rows): row r takes k slots starting at (r + start) % S, weights in (0, 0.5].
std::vector<HotPick> picks_for(const Layer& layer, int rows, int k, int start) {
    std::mt19937 rng(static_cast<unsigned>(rows * 100 + k * 10 + start));
    std::uniform_real_distribution<float> weight(0.01F, 0.5F);
    std::vector<HotPick> picks;
    const int S = layer.slots.count;
    for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < k; ++j) {
            const int slot = (r + start + j) % S;
            picks.push_back({r, layer.ids[slot], static_cast<std::int16_t>(slot), weight(rng)});
        }
    }
    return picks;
}

// The emulation's row sums of the picks over x [rows, 5120].
std::vector<float> emulated(const Layer& layer, const std::vector<float>& x, std::span<const HotPick> picks) {
    const std::vector<Pick> emu = emulation_picks(picks, layer.experts);
    return row_sums(static_cast<int>(x.size() / kDim), emu, pick_outputs(x, emu));
}

// got [R, 5120] against the emulation on the used rows; every other row must be 0, and so must every row without
// picks.
void check_out(
    int layer_index, const std::vector<float>& got, const std::vector<float>& want, std::size_t picks, int dim = kDim) {
    std::size_t nonzero_elsewhere = 0;
    for (std::size_t i = want.size(); i < got.size(); ++i) {
        nonzero_elsewhere += got[i] != 0.0F;
    }
    CHECK(nonzero_elsewhere == 0);
    const std::span<const float> used(got.data(), want.size());
    if (picks == 0) {
        CHECK(std::all_of(used.begin(), used.end(), [](float v) { return v == 0.0F; }));
        return;
    }
    const Compared c = compare(used, want);
    MESSAGE(
        "layer ", layer_index, ": ", want.size() / dim, " rows, ", picks, " picks: PCC ", c.pcc, ", rel L2 ", c.rel_l2);
    CHECK(c.pcc >= 0.9995);
    CHECK(c.rel_l2 <= 0.03);
}

std::vector<float> run_call(int layer_index, int R, const std::vector<float>& x, std::span<const HotPick> picks) {
    Model& m = model();
    ttnn::Tensor out = device_out(R);
    m.ffn->run(layer_index, m.layers[layer_index].slots, device_x(x, R), picks, out);
    return to_host(out);
}

// Runs the call and checks it against the emulation.
void check_call(int layer_index, int R, const std::vector<float>& x, std::span<const HotPick> picks) {
    Model& m = model();
    const Layer& layer = m.layers[layer_index];
    const ttnn::Tensor x_device = device_x(x, R);
    ttnn::Tensor out = device_out(R);
    m.ffn->run(layer_index, layer.slots, x_device, picks, out);
    check_out(layer_index, to_host(out), emulated(layer, x, picks), picks.size());
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("decode: one row with 0 to 6 picks") {
        const std::vector<float> x = golden_x(5, 1);
        for (int layer = 0; layer < 4; ++layer) {
            CAPTURE(layer);
            for (int k = 0; k <= 6; ++k) {
                CAPTURE(k);
                check_call(layer, 32, x, picks_for(model().layers[layer], 1, k, k));
            }
        }
    }

    TEST_CASE("a layer without slots writes zeros") {
        const std::vector<float> x = golden_x(5, 1);
        check_call(4, 32, x, {});
    }

    TEST_CASE("score window: 16 rows with 6 picks each") {
        const std::vector<float> x = golden_x(20, 16);
        for (int layer = 0; layer < 4; ++layer) {
            CAPTURE(layer);
            check_call(layer, 32, x, picks_for(model().layers[layer], 16, 6, layer));
        }
    }

    TEST_CASE("other active slots after a call, eager and replayed from a trace: no stale places") {
        Model& m = model();
        const Layer& layer = m.layers[0];
        const std::vector<float> x = golden_x(40, 2);
        const std::vector<HotPick> first{
            {0, layer.ids[0], 0, 0.3F}, {0, layer.ids[1], 1, 0.2F}, {1, layer.ids[2], 2, 0.4F}};
        const std::vector<HotPick> second{{0, layer.ids[5], 5, 0.3F}, {1, layer.ids[7], 7, 0.25F}};
        const std::vector<float> want_first = emulated(layer, x, first);
        const std::vector<float> want_second = emulated(layer, x, second);
        const ttnn::Tensor x_device = device_x(x, 32);
        ttnn::Tensor out = device_out(32);
        SUBCASE("eager") {
            m.ffn->run(0, layer.slots, x_device, first, out);
            check_out(0, to_host(out), want_first, first.size());
            m.ffn->run(0, layer.slots, x_device, second, out);
            check_out(0, to_host(out), want_second, second.size());
            m.ffn->run(0, layer.slots, x_device, {}, out);
            check_out(0, to_host(out), want_second, 0);
        }
        SUBCASE("traced") {
            m.ffn->run(0, layer.slots, x_device, first, out);  // compiles every program before the capture
            auto& d = device();
            const auto trace = ttnn::operations::trace::begin_trace_capture(&d, ttnn::QueueId(0));
            m.ffn->enqueue(0, layer.slots, x_device, out);
            ttnn::operations::trace::end_trace_capture(&d, trace, ttnn::QueueId(0));
            for (const auto* picks : {&second, &first}) {
                m.ffn->write_picks(0, 32, *picks);
                ttnn::operations::trace::execute_trace(&d, trace, ttnn::QueueId(0), true);
                check_out(0, to_host(out), picks == &first ? want_first : want_second, picks->size());
            }
            ttnn::operations::trace::release_trace(&d, trace);
        }
    }

    // ~0.65 s quiet (load 4-8, io full avg60 5.5-9.5); before the emulation's AVX-512 clone 1.45 s (load 3-19, io
    // 5.3-6.9) and up to 14.6 s in a Quickcheck at load 51-76 (io full avg60 0.00); no faster version keeps its
    // coverage: the host fp32 emulation of 768 picks at 4 layers of distinct slot counts (8/7/6/6: 4, 4 and 3 passes),
    // the independent reference (005-SSD-STREAMING/DEVICE-CASES-OVER-10S-AT-LOAD-76).
    TEST_CASE("prefill chunk: 128 rows with 6 picks each, in several passes") {
        // Layer 0 has 8 slots: every slot gets 96 of the 128 rows, 2 groups of 128 rows fit a pass (2R = 256): 4
        // passes; layers 1-3 have 6 or 7.
        const std::vector<float> x = golden_x(0, kMaxRows);
        for (int layer = 0; layer < 4; ++layer) {
            CAPTURE(layer);
            check_call(layer, kMaxRows, x, picks_for(model().layers[layer], kMaxRows, 6, layer));
        }
    }

    TEST_CASE("a prefill chunk without picks writes zeros") {
        const std::vector<float> x = golden_x(0, kMaxRows);
        // device_out() fills out with 7s; the first call leaves passes in the prefill tables.
        (void)run_call(3, kMaxRows, x, picks_for(model().layers[3], kMaxRows, 6, 0));
        check_call(3, kMaxRows, x, {});
        check_call(4, kMaxRows, x, {});
    }

    TEST_CASE("prefill and the 32-row path agree on the same rows and picks") {
        Model& m = model();
        const Layer& layer = m.layers[2];
        const std::vector<float> x = golden_x(60, 16);
        const std::vector<HotPick> picks = picks_for(layer, 16, 6, 1);
        ttnn::Tensor scan_out = device_out(32);
        m.ffn->run(2, layer.slots, device_x(x, 32), picks, scan_out);
        ttnn::Tensor chunk_out = device_out(kMaxRows);
        m.ffn->run(2, layer.slots, device_x(x, kMaxRows), picks, chunk_out);
        const std::vector<float> a = to_host(scan_out);
        const std::vector<float> b = to_host(chunk_out);
        std::size_t same = 0;
        for (std::size_t i = 0; i < 16 * static_cast<std::size_t>(kDim); ++i) {
            same += a[i] == b[i];
        }
        // One FFN chain and the same summation order (ARCH § 5.2): the same bits.
        CHECK(same == 16 * static_cast<std::size_t>(kDim));
        CHECK(std::all_of(b.begin() + std::ptrdiff_t{16} * kDim, b.end(), [](float v) { return v == 0.0F; }));
    }

    TEST_CASE("prefill groups: a row's output is the same bits alone and among other rows' picks in its groups") {
        // 005-SSD-STREAMING/LAYER-SKIP (findings § 10 rule 12): rows a layer-skip prompt changes (the cone rows at
        // stale inputs) must not change a needed row's Hot sums through the grouped passes. Alone, each slot holds one
        // row (one group of 32); among the others ~96 rows a slot, several passes of 128-row groups.
        const std::vector<float> x = golden_x(0, kMaxRows);
        for (const int layer : {0, 3}) {
            CAPTURE(layer);
            const Layer& l = model().layers[layer];
            const std::vector<HotPick> all = picks_for(l, kMaxRows, 6, layer);
            for (const int t : {0, 77, kMaxRows - 1}) {
                CAPTURE(t);
                std::vector<HotPick> mine;
                for (const HotPick& p : all) {
                    if (p.row == t) {
                        mine.push_back(p);
                    }
                }
                REQUIRE(mine.size() == 6);
                const std::vector<float> alone = run_call(layer, kMaxRows, x, mine);
                const std::vector<float> among = run_call(layer, kMaxRows, x, all);
                const std::size_t at = static_cast<std::size_t>(t) * kDim;
                CHECK(
                    // NOLINTNEXTLINE(bugprone-suspicious-memory-comparison): bit-exact rows wanted
                    std::memcmp(among.data() + at, alone.data() + at, kDim * sizeof(float)) == 0);
            }
        }
    }

    TEST_CASE("decode scan: a row's output is the same bits alone and among 31 other rows") {
        // 002-ENGINE/BATCH/MOE-ROWS: a row's Hot output must not depend on the other sessions' rows in the step.
        const std::vector<float> golden = golden_x(100, 32);
        const auto golden_row = [&](int g) {
            return std::span<const float>(golden).subspan(static_cast<std::size_t>(g) * kDim, kDim);
        };
        for (int layer = 0; layer < 4; ++layer) {
            CAPTURE(layer);
            const Layer& l = model().layers[layer];
            const std::vector<HotPick> mine = picks_for(l, 1, 6, 0);
            const std::vector<float> alone =
                run_call(layer, 32, std::vector<float>(golden.begin(), golden.begin() + kDim), mine);
            const std::vector<HotPick> others = picks_for(l, 32, 6, layer);  // with 6+ picks each, every slot active
            for (const int t : {0, 17, 31}) {
                CAPTURE(t);
                std::vector<float> x(32 * static_cast<std::size_t>(kDim));
                for (int r = 0; r < 32; ++r) {
                    const auto src = golden_row(r == t ? 0 : r < t ? r + 1 : r);
                    std::copy(src.begin(), src.end(), x.begin() + static_cast<std::ptrdiff_t>(r) * kDim);
                }
                std::vector<HotPick> picks;
                for (HotPick p : mine) {
                    p.row = t;
                    picks.push_back(p);
                }
                for (const HotPick& p : others) {
                    if (p.row != t) {
                        picks.push_back(p);
                    }
                }
                const std::vector<float> among = run_call(layer, 32, x, picks);
                CHECK(
                    // NOLINTNEXTLINE(bugprone-suspicious-memory-comparison): bit-exact rows wanted
                    std::memcmp(
                        among.data() + static_cast<std::size_t>(t) * kDim, alone.data(), kDim * sizeof(float)) == 0);
            }
        }
    }

    TEST_CASE("a repeated call and permuted picks give the same bits") {
        const Layer& layer = model().layers[0];
        std::mt19937 rng(11);
        for (const auto [R, rows] : {std::pair{32, 1}, std::pair{32, 16}, std::pair{kMaxRows, kMaxRows}}) {
            CAPTURE(R);
            const std::vector<float> x = golden_x(3, rows);
            std::vector<HotPick> picks = picks_for(layer, rows, 6, 2);
            const std::vector<float> first = run_call(0, R, x, picks);
            CHECK(run_call(0, R, x, picks) == first);
            std::shuffle(picks.begin(), picks.end(), rng);
            CHECK(run_call(0, R, x, picks) == first);
        }
    }

    TEST_CASE("experts in other slots: the same bits per pick, rows within fp32 summation order") {
        // Layer 5 holds layer 2's experts: expert j of layer 2's slot j sits in layer 5's slot at(j).
        const Layer& two = model().layers[2];
        const Layer& five = model().layers[5];
        auto at = [&](int slot) {
            const auto it = std::find(five.ids.begin(), five.ids.end(), two.ids[slot]);
            REQUIRE(it != five.ids.end());
            return static_cast<std::int16_t>(it - five.ids.begin());
        };
        auto moved = [&](std::vector<HotPick> picks) {
            for (HotPick& p : picks) {
                p.slot = at(p.slot);
            }
            return picks;
        };
        for (const int R : {32, kMaxRows}) {
            CAPTURE(R);
            const std::vector<float> x = golden_x(9, 1);
            for (std::int16_t slot = 0; slot < 6; ++slot) {
                const std::vector<HotPick> one{{0, two.ids[slot], slot, 0.37F}};
                CHECK(run_call(2, R, x, one) == run_call(5, R, x, moved(one)));
            }
            const int rows = R == 32 ? 16 : kMaxRows;
            const std::vector<float> xs = golden_x(30, rows);
            const std::vector<HotPick> picks = picks_for(two, rows, 6, 4);
            const std::vector<float> a = run_call(2, R, xs, picks);
            const std::vector<float> b = run_call(5, R, xs, moved(picks));
            double worst = 0;
            for (int r = 0; r < rows; ++r) {
                const auto row = [&](const std::vector<float>& v) {
                    return std::span(v).subspan(static_cast<std::size_t>(r) * kDim, kDim);
                };
                worst = std::max(worst, rel_l2(row(b), row(a)));
            }
            MESSAGE("R ", R, ": largest row rel. L2 between the two placements ", worst);
            CHECK(worst <= 1e-5);
        }
    }

    TEST_CASE("300 calls of mixed shapes leave the allocator's totals unchanged") {
        // Per layer one pick set per shape, so that the warm-up compiles every program the calls use (a program's
        // first run allocates its kernel binaries); the calls then cycle through layers and shapes: 1 in 25 a
        // 128-row prefill chunk, 1 in 5 a 16-row window, the rest decode with 0-6 picks. 25 and 5 are coprime with
        // the 6 layers, so each layer gets every shape.
        // 300 calls, not DEVEXP Acceptance 4's 1,000: every layer x shape x pick count several times
        // (002-ENGINE/DEVEXP-1000-CALLS-OVER-5S).
        constexpr int kCalls = 300;
        Model& m = model();
        struct Sets {
            std::vector<std::vector<HotPick>> decode;  // by pick count
            std::vector<HotPick> window, chunk;
        };
        std::vector<Sets> sets;
        for (const Layer& l : m.layers) {
            Sets s;
            const int most = std::min<int>(6, l.slots.count);
            for (int k = 0; k <= most; ++k) {
                s.decode.push_back(picks_for(l, 1, k, k));
            }
            s.window = picks_for(l, 16, most, 1);
            s.chunk = picks_for(l, kMaxRows, most, 2);
            sets.push_back(std::move(s));
        }
        const ttnn::Tensor x32 = device_x(golden_x(0, 16), 32);
        const ttnn::Tensor x_chunk = device_x(golden_x(0, kMaxRows), kMaxRows);
        ttnn::Tensor out32 = device_out(32);
        ttnn::Tensor out_chunk = device_out(kMaxRows);
        auto call = [&](int i) {
            const int layer = i % static_cast<int>(m.layers.size());
            const Sets& s = sets[layer];
            const SlotTensors& slots = m.layers[layer].slots;
            if (i % 25 == 0) {
                m.ffn->run(layer, slots, x_chunk, s.chunk, out_chunk);
            } else if (i % 5 == 0) {
                m.ffn->run(layer, slots, x32, s.window, out32);
            } else {
                m.ffn->run(layer, slots, x32, s.decode[(i / 6) % s.decode.size()], out32);
            }
        };
        for (int layer = 0; layer < static_cast<int>(m.layers.size()); ++layer) {
            m.ffn->run(layer, m.layers[layer].slots, x32, sets[layer].window, out32);
            m.ffn->run(layer, m.layers[layer].slots, x_chunk, sets[layer].chunk, out_chunk);
        }
        test::dense::expect_no_allocation(device(), [&] {
            for (int i = 0; i < kCalls; ++i) {
                call(i);
            }
        });
    }
}

namespace {

// What allocate_scan takes for one layer of `slots` slots at the shape, at max_rows 32 (no prefill buffers or tables),
// in the budget's unit. The layer's mask and weights tables are measured by allocating tensors of their specs; the rest
// of allocate_scan's allocation is the scan buffers. A first allocate_scan at the same shape and slots, unmeasured,
// leaves its new programs' binaries behind (4-6 KiB a bank when the case runs alone), so they are not counted.
std::uint64_t scan_taken(
    const ttiom::moe::MoeShape& shape, std::uint32_t slots, ttiom::moe::HotKernel hot = &ttiom::ops::mxfp4_matmul) {
    auto& d = device();
    HotExpertFfn(d, shape, hot, 32).allocate_scan(std::vector<std::uint16_t>{static_cast<std::uint16_t>(slots)});
    std::size_t scan_alloc = 0;
    {
        HotExpertFfn ffn(d, shape, hot, 32);
        const auto [b, a] = test::dense::allocation_around(
            d,
            [&] { ffn.allocate_scan(std::vector<std::uint16_t>{static_cast<std::uint16_t>(slots)}); },
            "allocate_scan");
        scan_alloc = a.dram - b.dram;
    }
    std::size_t tables = 0;
    {
        std::vector<ttnn::Tensor> held;
        const auto [b, a] = test::dense::allocation_around(
            d,
            [&] {
                held.push_back(ttnn::create_device_tensor(
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape({1, 1, 1, slots}),
                        tt::tt_metal::TensorLayout(
                            ttnn::DataType::BFLOAT16,
                            tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                            tt::tt_metal::MemoryConfig{})),
                    &d));
                held.push_back(ttnn::create_device_tensor(
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape({1, slots, 32, 1}),
                        tt::tt_metal::TensorLayout(
                            ttnn::DataType::FLOAT32,
                            tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                            tt::tt_metal::MemoryConfig{})),
                    &d));
            },
            "the tables");
        tables = a.dram - b.dram;
    }
    // The allocator's unit, measured: total_allocated_bytes may count one bank's share of an interleaved buffer (it
    // does here: its fullest bank's pages), so the scan buffers come out in whole bank rows, as scan_bytes counts them.
    const std::size_t banks = d.allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
    std::size_t unit = 0;
    {
        ttnn::Tensor probe;
        const auto [b, a] = test::dense::allocation_around(
            d,
            [&] {
                probe = ttnn::create_device_tensor(
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape({1, 1, 32, 32 * static_cast<std::uint32_t>(banks)}),
                        tt::tt_metal::TensorLayout(
                            ttnn::DataType::FLOAT32,
                            tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                            tt::tt_metal::MemoryConfig{})),
                    &d);
            },
            "one fp32 tile per bank");
        const std::size_t probe_bytes = a.dram - b.dram;
        REQUIRE((probe_bytes == 4096 || probe_bytes == 4096 * banks));
        unit = 4096 * banks / probe_bytes;
    }
    MESSAGE("allocate_scan ", scan_alloc, ", tables ", tables, ", unit x", unit);
    return (scan_alloc - tables) * unit;
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("scan_bytes equals what allocate_scan takes for a layer of 7 slots") {
        CHECK(
            scan_taken(ttiom::test::kDeepSeekShape, 7) ==
            HotExpertFfn::scan_bytes(ttiom::test::kDeepSeekShape, 7, &ttiom::ops::mxfp4_matmul));
    }

    // MOE/MINI: the mini's buffers are not whole bank rows (6 and 8 bf16 pages, y_one) and y holds more than S × dim;
    // the formula rounds each up to whole bank rows, as the allocator does, so it is exact here too, and the header's
    // "144 KiB at the mini Qwen's" holds at 3 and 4 slots.
    TEST_CASE("scan_bytes equals what allocate_scan takes at the mini shape, 3 and 4 slots") {
        for (const std::uint32_t S : {3U, 4U}) {
            CAPTURE(S);
            const std::uint64_t taken = scan_taken(kMiniShape, S),
                                bound = HotExpertFfn::scan_bytes(kMiniShape, S, &ttiom::ops::mxfp4_matmul);
            MESSAGE("mini, ", S, " slots: allocate_scan takes ", taken, " B, scan_bytes ", bound, " B");
            CHECK(taken == bound);
            CHECK(bound == 147456);
        }
    }

    TEST_CASE("each extra prefill table set takes prefill_table_bytes") {
        // Three sets against one at max_rows 128, the same largest layer: the difference is two sets' tables. The
        // budget's unit is free bytes per bank × banks; total_allocated_bytes counts one bank's share here.
        constexpr std::uint16_t kSlots = 7;
        auto& d = device();
        const std::size_t banks = d.allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
        const auto taken = [&](int sets) {
            HotExpertFfn ffn(d, ttiom::test::kDeepSeekShape, &ttiom::ops::mxfp4_matmul, kMaxRows);
            const auto [b, a] = test::dense::allocation_around(
                d, [&] { ffn.allocate_scan(std::vector<std::uint16_t>{kSlots, 3}, sets); }, "allocate_scan");
            return a.dram - b.dram;
        };
        (void)taken(1);  // a first zeros_like in the process compiles its program, whose binary stays in DRAM
        const std::size_t one = taken(1), three = taken(3);
        HotExpertFfn ffn(d, ttiom::test::kDeepSeekShape, &ttiom::ops::mxfp4_matmul, kMaxRows);
        MESSAGE("one set ", one, ", three sets ", three, ", a set ", ffn.prefill_table_bytes(kSlots));
        CHECK((three - one) * banks == 2 * ffn.prefill_table_bytes(kSlots));
        CHECK(ffn.prefill_table_bytes(0) == 0);
        CHECK(
            HotExpertFfn(d, ttiom::test::kDeepSeekShape, &ttiom::ops::mxfp4_matmul, 32).prefill_table_bytes(kSlots) ==
            0);
    }
}

TEST_SUITE("device") {
    TEST_CASE("table sets: three chunks' tables written back to back, each chunk's sum as its own call") {
        // A Prefill Sweep's layer (docs/architecture.md § 10.7): every chunk's write_picks before the first enqueue,
        // each chunk in its own set, against the one-set FFN's run of that chunk alone, bit for bit.
        constexpr int kSets = 3;
        Model& m = model();
        const Layer& layer = m.layers[0];
        HotExpertFfn ffn(device(), ttiom::test::kDeepSeekShape, &ttiom::ops::mxfp4_matmul, kMaxRows);
        std::vector<std::uint16_t> slots;
        for (const Layer& l : m.layers) {
            slots.push_back(l.slots.count);
        }
        ffn.allocate_scan(slots, kSets);
        const std::vector<float> x = golden_x(0, kMaxRows);
        const ttnn::Tensor x_device = device_x(x, kMaxRows);
        std::vector<std::vector<HotPick>> picks;
        for (int c = 0; c < kSets; ++c) {
            picks.push_back(picks_for(layer, kMaxRows - (16 * c), 6 - c, 3 * c));  // other rows, ranks and slots
        }
        for (int c = 0; c < kSets; ++c) {
            CHECK(ffn.write_picks(0, kMaxRows, picks[c], c) == 4);
        }
        std::vector<ttnn::Tensor> outs;
        for (int c = 0; c < kSets; ++c) {
            outs.push_back(device_out(kMaxRows));
            ffn.enqueue(0, layer.slots, x_device, outs.back(), c);
        }
        for (int c = 0; c < kSets; ++c) {
            CAPTURE(c);
            ttnn::Tensor alone = device_out(kMaxRows);
            m.ffn->run(0, layer.slots, x_device, picks[c], alone);
            CHECK(to_host(outs[c]) == to_host(alone));
        }
        CHECK_THROWS_AS(ffn.write_picks(0, kMaxRows, picks[0], kSets), std::out_of_range);
        CHECK_THROWS_AS(ffn.write_picks(0, 32, {}, 1), std::out_of_range);
        ttnn::Tensor out = device_out(kMaxRows);
        CHECK_THROWS_AS(ffn.enqueue(0, layer.slots, x_device, out, -1), std::out_of_range);
    }
}

TEST_SUITE("device") {
    TEST_CASE("decode device time, printed: a traced call with 0 and 6 active slots") {
        // Not a bound: the numbers of docs/architecture.md § 5.2 (Debug packages; trace replays, so no host time).
        Model& m = model();
        auto& d = device();
        const ttnn::Tensor x = device_x(golden_x(5, 1), 32);
        ttnn::Tensor out = device_out(32);
        for (const int layer : {0, 1}) {
            const Layer& l = m.layers[layer];
            m.ffn->run(layer, l.slots, x, picks_for(l, 1, 6, 0), out);
            const auto trace = ttnn::operations::trace::begin_trace_capture(&d, ttnn::QueueId(0));
            m.ffn->enqueue(layer, l.slots, x, out);
            ttnn::operations::trace::end_trace_capture(&d, trace, ttnn::QueueId(0));
            double us[2] = {};
            for (const int k : {0, 6}) {
                m.ffn->write_picks(layer, 32, picks_for(l, 1, k, 0));
                ttnn::operations::trace::execute_trace(&d, trace, ttnn::QueueId(0), true);
                const auto start = std::chrono::steady_clock::now();
                for (int i = 0; i < 20; ++i) {
                    ttnn::operations::trace::execute_trace(&d, trace, ttnn::QueueId(0), false);
                }
                tt::tt_metal::distributed::Finish(d.mesh_command_queue(0));
                us[k == 6] =
                    std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 20;
            }
            ttnn::operations::trace::release_trace(&d, trace);
            MESSAGE(
                "layer ",
                layer,
                " (",
                l.slots.count,
                " slots, Coded Form): ",
                us[0],
                " us with 0 active, ",
                us[1],
                " us with 6 active: ",
                (us[1] - us[0]) / 6,
                " us per active slot");
        }
    }
}

TEST_SUITE("device") {
    // Not a bound: the trace bytes and device time of the 32-row scan's slot-sum add ([1, 1, 32, dim] fp32, out += y)
    // by core grid, at DeepSeek's and Qwen's dim (docs/architecture.md § 5.2, RUNTIME/MOE-TRACE-SIZE). Each grid
    // captures 32 adds in one trace and replays it 20 times.
    TEST_CASE("scan slot sum, printed: trace bytes and device time per add by core grid") {
        auto& d = device();
        const tt::tt_metal::CoreCoord grid = d.compute_with_storage_grid_size();
        MESSAGE("compute grid ", grid.x, " x ", grid.y);
        for (const int dim : {2048, kDim}) {
            const ttnn::Tensor y = device_out(32, dim);
            ttnn::Tensor out = device_out(32, dim);
            for (const int cores : {0, 80, 64, 40, 32, 20, 16, 8}) {
                std::optional<tt::tt_metal::CoreRangeSet> cells;
                if (cores > 0) {
                    int cols = std::min<int>(cores, static_cast<int>(grid.x));
                    while (cores % cols != 0) {
                        --cols;
                    }
                    cells = tt::tt_metal::CoreRangeSet(
                        tt::tt_metal::CoreRange({0, 0}, {std::size_t(cols - 1), std::size_t(cores / cols - 1)}));
                }
                const auto add = [&] {
                    ttnn::add(out, y, std::nullopt, std::nullopt, out, {}, {}, {}, std::nullopt, cells);
                };
                add();
                const std::size_t before = d.get_trace_buffers_size();
                const auto trace = ttnn::operations::trace::begin_trace_capture(&d, ttnn::QueueId(0));
                for (int i = 0; i < 32; ++i) {
                    add();
                }
                ttnn::operations::trace::end_trace_capture(&d, trace, ttnn::QueueId(0));
                const double bytes = static_cast<double>(d.get_trace_buffers_size() - before) / 32;
                ttnn::operations::trace::execute_trace(&d, trace, ttnn::QueueId(0), true);
                const auto start = std::chrono::steady_clock::now();
                for (int i = 0; i < 20; ++i) {
                    ttnn::operations::trace::execute_trace(&d, trace, ttnn::QueueId(0), false);
                }
                tt::tt_metal::distributed::Finish(d.mesh_command_queue(0));
                const double us =
                    std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 20 /
                    32;
                ttnn::operations::trace::release_trace(&d, trace);
                MESSAGE(
                    "dim ",
                    dim,
                    ", ",
                    cores == 0 ? "full grid" : std::to_string(cores) + " cores",
                    ": ",
                    bytes,
                    " B and ",
                    us,
                    " us per add");
            }
        }
    }

    // The bytes and device time (20 replays) of one traced 32-row enqueue() of a Qwen-like layer at 8 and 40 slots,
    // and the bytes per slot (S + 1 slot-sum adds a layer), bounded: the slot sum on its small grid takes 5,888 B a
    // slot (18,688 on the full grid, which overflowed the trace region with Qwen's 256 slots a layer;
    // RUNTIME/MOE-TRACE-SIZE). The time is printed, not bounded.
    TEST_CASE("scan slot sum: trace bytes per slot of a Qwen-like 32-row call at 8 and 40 slots") {
        auto& d = device();
        static std::unique_ptr<HotExpertFfn> ffn;
        static std::vector<Layer> layers;
        ffn = std::make_unique<HotExpertFfn>(d, kQwenLike, &ttiom::ops::mxfp4_matmul, 32);
        layers.clear();
        layers.push_back(make_layer(8, 5, {}, qwen_base));
        layers.push_back(make_layer(40, 6, {}, qwen_base));
        test::dense::before_device_close([] {
            ffn.reset();
            layers.clear();
        });
        ffn->allocate_scan(std::vector<std::uint16_t>{8, 40});
        const ttnn::Tensor x = device_x(std::vector<float>(kQwenLike.dim, 0.5F), 32, kQwenLike.dim);
        ttnn::Tensor out = device_out(32, kQwenLike.dim);
        double bytes[2] = {}, us[2] = {};
        for (const int layer : {0, 1}) {
            const Layer& l = layers[static_cast<std::size_t>(layer)];
            // 2 rows of 8 picks: 9 distinct slots, so the scan (variant 0, the one captured below) compiles first.
            ffn->run(layer, l.slots, x, picks_for(l, 2, kQwenLike.k, 0), out);
            const std::size_t before = d.get_trace_buffers_size();
            const auto trace = ttnn::operations::trace::begin_trace_capture(&d, ttnn::QueueId(0));
            ffn->enqueue(layer, l.slots, x, out);
            ttnn::operations::trace::end_trace_capture(&d, trace, ttnn::QueueId(0));
            bytes[layer] = static_cast<double>(d.get_trace_buffers_size() - before);
            ttnn::operations::trace::execute_trace(&d, trace, ttnn::QueueId(0), true);
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < 20; ++i) {
                ttnn::operations::trace::execute_trace(&d, trace, ttnn::QueueId(0), false);
            }
            tt::tt_metal::distributed::Finish(d.mesh_command_queue(0));
            us[layer] =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 20;
            ttnn::operations::trace::release_trace(&d, trace);
        }
        MESSAGE(
            "Qwen-like 32-row call: ",
            bytes[0],
            " B and ",
            us[0],
            " us at 8 slots, ",
            bytes[1],
            " B and ",
            us[1],
            " us at 40 slots: ",
            (bytes[1] - bytes[0]) / 32,
            " B per slot");
        CHECK((bytes[1] - bytes[0]) / 32 <= 5888 * 1.25);
        ffn.reset();
        layers.clear();
    }
}

TEST_SUITE("device") {
    // A Qwen-like shape (docs/MODELS.md § 6.11): dims 2,048 / 512, k 8, no clamp, h not FP8-rounded, x bf16 as the
    // recipe gives it. Its own HotExpertFfn over 10 synthetic slots (one layer), released before the device closes.
    TEST_CASE("a Qwen-like shape at 32 rows and at the chunk shape: 8 picks a row, a row without picks is 0") {
        const ttiom::moe::MoeShape& qwen = kQwenLike;
        static std::unique_ptr<HotExpertFfn> ffn;
        static std::unique_ptr<Layer> layer;
        ffn = std::make_unique<HotExpertFfn>(device(), qwen, &ttiom::ops::mxfp4_matmul, kMaxRows);
        layer = std::make_unique<Layer>(make_layer(10, 4, {}, qwen_base));
        test::dense::before_device_close([] {
            ffn.reset();
            layer.reset();
        });
        ffn->allocate_scan(std::vector<std::uint16_t>{layer->slots.count});
        for (const int R : {32, kMaxRows}) {
            CAPTURE(R);
            // bf16-exact N(0, 1) rows; the last row has no picks.
            std::mt19937 rng(static_cast<unsigned>(R));
            std::normal_distribution<float> normal(0.0F, 1.0F);
            std::vector<float> x(static_cast<std::size_t>(R) * qwen.dim);
            for (float& v : x) {
                v = round_bf16(normal(rng));
            }
            const std::vector<HotPick> picks = picks_for(*layer, R - 1, qwen.k, R);
            const std::vector<Pick> emu = emulation_picks(picks, layer->experts);
            const std::vector<float> want =
                row_sums(R, emu, pick_outputs(x, emu, qwen.dim, qwen.swiglu_limit, qwen.round_fp8), qwen.dim);
            ttnn::Tensor out = device_out(R, qwen.dim);
            ffn->run(0, layer->slots, device_x(x, R, qwen.dim), picks, out);
            const std::vector<float> got = to_host(out);
            check_out(0, got, want, picks.size(), qwen.dim);
            const auto last = got.begin() + static_cast<std::ptrdiff_t>(R - 1) * qwen.dim;
            CHECK(std::all_of(last, last + qwen.dim, [](float v) { return v == 0.0F; }));
        }
        ffn.reset();
        layer.reset();
    }
}

TEST_SUITE("device") {
    // 007-QWEN4-35B/QWEN-RUNS/8BIT: the BFP8_b DeviceForm's Hot kernel, bfp8_slot_matmul, over 10 synthetic BFP8_b
    // slots
    // ([1, S, N·K / 1024, 272]) at the Qwen-like shape, against the emulation on the pages' exact decode.
    TEST_CASE(
        "bfp8_b: a Qwen-like shape on bfp8_slot_matmul at 32 rows and the chunk shape, a row without picks is 0") {
        const ttiom::moe::MoeShape& qwen = kQwenLike;
        static std::unique_ptr<HotExpertFfn> ffn;
        static std::unique_ptr<Layer> layer;
        ffn = std::make_unique<HotExpertFfn>(device(), qwen, &ttiom::ops::bfp8_slot_matmul, kMaxRows);
        layer = std::make_unique<Layer>(make_layer(10, 4, {}, qwen_bfp8_base));
        test::dense::before_device_close([] {
            ffn.reset();
            layer.reset();
        });
        ffn->allocate_scan(std::vector<std::uint16_t>{layer->slots.count});
        for (const int R : {32, kMaxRows}) {
            CAPTURE(R);
            std::mt19937 rng(static_cast<unsigned>(R + 8));
            std::normal_distribution<float> normal(0.0F, 1.0F);
            std::vector<float> x(static_cast<std::size_t>(R) * qwen.dim);
            for (float& v : x) {
                v = round_bf16(normal(rng));
            }
            const std::vector<HotPick> picks = picks_for(*layer, R - 1, qwen.k, R);
            const std::vector<Pick> emu = emulation_picks(picks, layer->experts);
            const std::vector<float> want =
                row_sums(R, emu, pick_outputs(x, emu, qwen.dim, qwen.swiglu_limit, qwen.round_fp8), qwen.dim);
            ttnn::Tensor out = device_out(R, qwen.dim);
            ffn->run(0, layer->slots, device_x(x, R, qwen.dim), picks, out);
            const std::vector<float> got = to_host(out);
            check_out(0, got, want, picks.size(), qwen.dim);
            const auto last = got.begin() + static_cast<std::ptrdiff_t>(R - 1) * qwen.dim;
            CHECK(std::all_of(last, last + qwen.dim, [](float v) { return v == 0.0F; }));
            if (R == 32) {
                // Row 0's picks alone (8 distinct slots of 10): the compact variant (docs/architecture.md § 5.4), the
                // scan call's row 0 bitwise.
                CHECK(ffn->variant(0) == 0);
                std::vector<HotPick> row0;
                std::copy_if(
                    picks.begin(), picks.end(), std::back_inserter(row0), [](const HotPick& p) { return p.row == 0; });
                ttnn::Tensor out0 = device_out(R, qwen.dim);
                ffn->run(0, layer->slots, device_x(x, R, qwen.dim), row0, out0);
                CHECK(ffn->variant(0) == 1);
                const std::vector<float> got0 = to_host(out0);
                // NOLINTNEXTLINE(bugprone-suspicious-memory-comparison): bit-exact rows wanted
                CHECK(std::memcmp(got0.data(), got.data(), static_cast<std::size_t>(qwen.dim) * sizeof(float)) == 0);
            }
        }
        ffn.reset();
        layer.reset();
    }

    // Regression (007-QWEN4-35B/QWEN-STACK/MOE/MINI): the scan buffers' per-slot views and the fp32 copies of gate and
    // up assumed DeepSeek-sized dims (whole multiples of the DRAM banks in pages, 2 · inter ≤ dim); allocate_scan threw
    // at the mini's 64 / 64. 3 and 4 slots (6 and 8 pages), at 32 rows and the chunk shape, against the emulation.
    TEST_CASE("the mini shape (64 / 64, k 2) at 3 and 4 slots, 32 rows and the chunk shape") {
        const ttiom::moe::MoeShape& mini = kMiniShape;
        for (const int S : {3, 4}) {
            CAPTURE(S);
            static std::unique_ptr<HotExpertFfn> ffn;
            static std::unique_ptr<Layer> layer;
            ffn = std::make_unique<HotExpertFfn>(device(), mini, &ttiom::ops::mxfp4_matmul, kMaxRows);
            layer = std::make_unique<Layer>(make_layer(S, 2, {}, mini_base));
            test::dense::before_device_close([] {
                ffn.reset();
                layer.reset();
            });
            ffn->allocate_scan(std::vector<std::uint16_t>{layer->slots.count});
            for (const int R : {32, kMaxRows}) {
                CAPTURE(R);
                std::mt19937 rng(static_cast<unsigned>(R + S));
                std::normal_distribution<float> normal(0.0F, 1.0F);
                std::vector<float> x(static_cast<std::size_t>(R) * mini.dim);
                for (float& v : x) {
                    v = round_bf16(normal(rng));
                }
                const std::vector<HotPick> picks = picks_for(*layer, R - 1, mini.k, R);
                const std::vector<Pick> emu = emulation_picks(picks, layer->experts);
                const std::vector<float> want =
                    row_sums(R, emu, pick_outputs(x, emu, mini.dim, mini.swiglu_limit, mini.round_fp8), mini.dim);
                ttnn::Tensor out = device_out(R, mini.dim);
                ffn->run(0, layer->slots, device_x(x, R, mini.dim), picks, out);
                const std::vector<float> got = to_host(out);
                check_out(0, got, want, picks.size(), mini.dim);
                const auto last = got.begin() + static_cast<std::ptrdiff_t>(R - 1) * mini.dim;
                CHECK(std::all_of(last, last + mini.dim, [](float v) { return v == 0.0F; }));
            }
            ffn.reset();
            layer.reset();
        }
    }
}

namespace {

// Up to k random distinct slots a row over R rows: row r takes k − (r % 4) picks (rows with fewer than k, every
// fourth with k − 3), weights in (0, 0.5].
std::vector<HotPick> uneven_picks(const Layer& layer, int R, int k, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> slot(0, layer.slots.count - 1);
    std::uniform_real_distribution<float> weight(0.01F, 0.5F);
    std::vector<HotPick> picks;
    for (int r = 0; r < R; ++r) {
        std::vector<int> used;
        while (static_cast<int>(used.size()) < k - (r % 4)) {
            const int s = slot(rng);
            if (std::find(used.begin(), used.end(), s) == used.end()) {
                used.push_back(s);
                picks.push_back({r, layer.ids[s], static_cast<std::int16_t>(s), weight(rng)});
            }
        }
    }
    return picks;
}

// A skewed routing of kMaxRows (128) rows at k 8 over 16 slots, so every size class of the prefill pieces occurs
// (devexp::prefill_passes): slots 0 and 1 in every row (one 128-row piece each), slot 2 in 80 rows (a 64 and a 32),
// slot 3 in 52 (a 64), slot 4 in 20 (a 32), the rest random among slots 5-15; with `full`, every row has k picks,
// else row r has k − (r % 3).
std::vector<HotPick> skewed_picks(const Layer& layer, int k, bool full, unsigned seed) {
    REQUIRE(layer.slots.count == 16);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> slot(5, 15);
    std::uniform_real_distribution<float> weight(0.01F, 0.5F);
    std::vector<HotPick> picks;
    for (int r = 0; r < kMaxRows; ++r) {
        std::vector<int> used{0, 1};
        if (r < 80) {
            used.push_back(2);
        }
        if (r % 5 < 2 || r == 127) {
            used.push_back(3);
        }
        if (r < 20) {
            used.push_back(4);
        }
        const int want = full ? k : k - (r % 3);
        while (static_cast<int>(used.size()) < want) {
            const int s = slot(rng);
            if (std::find(used.begin(), used.end(), s) == used.end()) {
                used.push_back(s);
            }
        }
        for (const int s : used) {
            picks.push_back({r, layer.ids[s], static_cast<std::int16_t>(s), weight(rng)});
        }
    }
    return picks;
}

// One 128-row prefill call against the 32-row path on each 32-row block of the same rows and picks: every bit equal.
void check_blocks(
    HotExpertFfn& ffn,
    int layer_index,
    const Layer& layer,
    const std::vector<float>& x,
    const std::vector<HotPick>& picks,
    int dim) {
    ttnn::Tensor out = device_out(kMaxRows, dim);
    ffn.run(layer_index, layer.slots, device_x(x, kMaxRows, dim), picks, out);
    const std::vector<float> chunk = to_host(out);
    for (int b = 0; b < kMaxRows / 32; ++b) {
        CAPTURE(b);
        std::vector<HotPick> block;
        for (const HotPick& p : picks) {
            if (p.row / 32 == b) {
                block.push_back({p.row - (32 * b), p.expert, p.slot, p.weight});
            }
        }
        const auto first = static_cast<std::ptrdiff_t>(32 * b) * dim;
        const std::vector<float> xb(x.begin() + first, x.begin() + first + std::ptrdiff_t{32} * dim);
        ttnn::Tensor out32 = device_out(32, dim);
        ffn.run(layer_index, layer.slots, device_x(xb, 32, dim), block, out32);
        const std::vector<float> scan = to_host(out32);
        std::size_t equal_rows = 0;
        for (int r = 0; r < 32; ++r) {
            const auto at = static_cast<std::size_t>(r) * dim;
            // NOLINTNEXTLINE(bugprone-suspicious-memory-comparison): bit-exact rows wanted
            equal_rows += std::memcmp(chunk.data() + first + at, scan.data() + at, dim * sizeof(float)) == 0;
        }
        CHECK(equal_rows == 32);
    }
}

}  // namespace

TEST_SUITE("device") {
    // The prefill combine's claim (007-QWEN4-35B/QWEN-PERF/FIXES/PREFILL-MOE-COMBINE): each row's picks are added in
    // ascending slot order from +0, as the 32-row path adds them, however the passes group them. Several passes at
    // both shapes (DeepSeek's layer 0: 8 slots, ~72 rows a slot; Qwen-like: 16 slots, ~52 rows a slot), rows with k
    // down to k − 3 picks, so every rank plane is used; then skewed Qwen-like routings with every piece size class
    // (devexp::prefill_passes), with and without every row at k picks (the combine buffer's zero fill skipped).
    TEST_CASE("prefill: a 128-row call equals the 32-row path block by block, bit for bit") {
        SUBCASE("mini DeepSeek shape, k 6") {
            const Layer& layer = model().layers[0];
            check_blocks(
                *model().ffn, 0, layer, golden_x(0, kMaxRows), uneven_picks(layer, kMaxRows, 6, 6000 + kDim), kDim);
        }
        SUBCASE("Qwen-like shape, k 8") {
            static std::unique_ptr<HotExpertFfn> ffn;
            static std::unique_ptr<Layer> layer;
            ffn = std::make_unique<HotExpertFfn>(device(), kQwenLike, &ttiom::ops::mxfp4_matmul, kMaxRows);
            layer = std::make_unique<Layer>(make_layer(16, 7, {}, qwen_base));
            test::dense::before_device_close([] {
                ffn.reset();
                layer.reset();
            });
            ffn->allocate_scan(std::vector<std::uint16_t>{layer->slots.count});
            std::mt19937 rng(11);
            std::normal_distribution<float> normal(0.0F, 1.0F);
            std::vector<float> x(static_cast<std::size_t>(kMaxRows) * kQwenLike.dim);
            for (float& v : x) {
                v = round_bf16(normal(rng));
            }
            const int k = kQwenLike.k;
            check_blocks(
                *ffn, 0, *layer, x, uneven_picks(*layer, kMaxRows, k, (k * 1000) + kQwenLike.dim), kQwenLike.dim);
            // Every size class, a slot split into 64 + 32 and tail passes; then every row with k picks (the combine
            // buffer's zero fill skipped: every plane row is written) and again rows with fewer, after it: a skipped
            // fill there would leave the full call's values in their unwritten planes.
            check_blocks(*ffn, 0, *layer, x, skewed_picks(*layer, k, false, 31), kQwenLike.dim);
            check_blocks(*ffn, 0, *layer, x, skewed_picks(*layer, k, true, 32), kQwenLike.dim);
            check_blocks(*ffn, 0, *layer, x, skewed_picks(*layer, k, false, 33), kQwenLike.dim);
            ffn.reset();
            layer.reset();
        }
    }
}

namespace {

// The compact variant's fixture (docs/architecture.md § 5.4): a small Qwen-like shape whose dim / 32 pages (8) are
// whole DRAM bank rows, k 8; layer 0 of 12 slots (it has the variant), layer 1 of none. Its compact output is checked
// against the scan's bitwise through row independence: the same rows among a filler row that picks every slot (12
// distinct, so the scan), and against the emulation.
constexpr ttiom::moe::MoeShape kCompactShape{
    .layers = 2, .experts = 64, .k = 8, .dim = 256, .inter = 128, .swiglu_limit = 0.0F, .round_fp8 = false};
constexpr int kFillerRow = 31;

const Base& compact_base(int matrix) {
    static const std::vector<Base> bases = [] {
        std::vector<Base> out;
        for (int m = 0; m < 3; ++m) {
            out.push_back(make_coded_base(m, kCompactShape.dim, kCompactShape.inter));
        }
        return out;
    }();
    return bases[static_cast<std::size_t>(matrix)];
}

struct CompactFixture {
    std::unique_ptr<HotExpertFfn> ffn;
    Layer layer, none;
    std::vector<float> x;  // [32, dim] bf16-exact N(0, 1)
};

CompactFixture& compact() {
    static std::unique_ptr<CompactFixture> f;
    if (!f) {
        f = std::make_unique<CompactFixture>();
        f->ffn = std::make_unique<HotExpertFfn>(device(), kCompactShape, &ttiom::ops::mxfp4_matmul, 32);
        f->layer = make_layer(12, 7, {}, compact_base);
        f->ffn->allocate_scan(std::vector<std::uint16_t>{12, 0});
        std::mt19937 rng(11);
        std::normal_distribution<float> normal(0.0F, 1.0F);
        f->x.resize(std::size_t{32} * kCompactShape.dim);
        for (float& v : f->x) {
            v = round_bf16(normal(rng));
        }
        test::dense::before_device_close([] { f.reset(); });
    }
    return *f;
}

struct Called {
    std::vector<float> out;
    int variant;
};

Called compact_call(std::span<const HotPick> picks) {
    CompactFixture& f = compact();
    ttnn::Tensor out = device_out(32, kCompactShape.dim);
    f.ffn->run(0, f.layer.slots, device_x(f.x, 32, kCompactShape.dim), picks, out);
    return {to_host(out), f.ffn->variant(0)};
}

// picks plus the filler row on every slot: the scan.
std::vector<HotPick> with_filler(std::span<const HotPick> picks) {
    std::vector<HotPick> all(picks.begin(), picks.end());
    for (int s = 0; s < 12; ++s) {
        all.push_back({kFillerRow, compact().layer.ids[s], static_cast<std::int16_t>(s), 0.125F});
    }
    return all;
}

bool same_rows(const std::vector<float>& a, const std::vector<float>& b, int rows) {
    const std::size_t n = static_cast<std::size_t>(rows) * kCompactShape.dim;
    // NOLINTNEXTLINE(bugprone-suspicious-memory-comparison): bit-exact rows wanted
    return a.size() >= n && b.size() >= n && std::memcmp(a.data(), b.data(), n * sizeof(float)) == 0;
}

// The compact call of picks (rows below kFillerRow) takes variant 1 and gives the scan's bits on rows 0-30, and the
// emulation's values.
void check_compact(std::span<const HotPick> picks) {
    const Called c = compact_call(picks);
    const Called scan = compact_call(with_filler(picks));
    CHECK(c.variant == 1);
    CHECK(scan.variant == 0);
    CHECK(same_rows(c.out, scan.out, kFillerRow));
    const std::vector<Pick> emu = emulation_picks(picks, compact().layer.experts);
    const std::vector<float> want = row_sums(
        32,
        emu,
        pick_outputs(compact().x, emu, kCompactShape.dim, kCompactShape.swiglu_limit, kCompactShape.round_fp8),
        kCompactShape.dim);
    check_out(0, c.out, want, picks.size(), kCompactShape.dim);
}

std::vector<HotPick> row_picks(int row, std::initializer_list<int> slots, float weight0 = 0.1F) {
    std::vector<HotPick> picks;
    float w = weight0;
    for (const int s : slots) {
        picks.push_back({row, compact().layer.ids[s], static_cast<std::int16_t>(s), w});
        w += 0.05F;
    }
    return picks;
}

}  // namespace

// The compact variant against the scan, bitwise, on the small fixture: ~1 s in all.
TEST_SUITE("device") {
    TEST_CASE("scan_bytes equals what allocate_scan takes where a layer has the compact variant, both Hot kernels") {
        // 12 slots at kCompactShape: the variant's 8 copies of x (8 dim / 32 pages each) only under bfp8_slot_matmul;
        // mxfp4_matmul's gate and up read the layer's x. scan_taken leaves out only the scan's tables, so it also
        // counts the variant's own (idx and weights, from the reserve, not in scan_bytes) under both kernels alike:
        // the two kernels' takes differ by the copies, as their scan_bytes do.
        constexpr std::uint64_t kCopies =
            std::uint64_t{ttiom::devexp::kCompactGroups} * (kCompactShape.dim / 32) * 2048;
        const std::uint64_t mx = HotExpertFfn::scan_bytes(kCompactShape, 12, &ttiom::ops::mxfp4_matmul);
        const std::uint64_t b8 = HotExpertFfn::scan_bytes(kCompactShape, 12, &ttiom::ops::bfp8_slot_matmul);
        CHECK(b8 == mx + kCopies);
        CHECK(scan_taken(kCompactShape, 12, &ttiom::ops::bfp8_slot_matmul) - scan_taken(kCompactShape, 12) == b8 - mx);
    }

    TEST_CASE("compact: variants per layer, and 1 row with 8 then 1 to 7 picks (padding groups)") {
        CompactFixture& f = compact();
        CHECK(f.ffn->variants(0) == 2);
        CHECK(f.ffn->variants(1) == 1);
        CHECK(f.ffn->variant(0) == 0);
        check_compact(row_picks(0, {2, 4, 5, 7, 8, 9, 10, 11}));  // G = 8 exactly: no padding
        std::vector<int> slots{11, 1, 6, 3, 0, 9, 4};
        for (std::size_t n = 1; n <= slots.size(); ++n) {
            CAPTURE(n);
            std::vector<HotPick> picks;
            for (std::size_t i = 0; i < n; ++i) {
                picks.push_back(
                    {5,
                     f.layer.ids[slots[i]],
                     static_cast<std::int16_t>(slots[i]),
                     0.3F - (0.02F * static_cast<float>(i))});
            }
            check_compact(picks);
        }
    }

    TEST_CASE("compact: 4 rows sharing 6 slots, and routing-weight ties") {
        std::vector<HotPick> picks;
        for (const auto& row :
             {row_picks(0, {1, 3, 5}),
              row_picks(1, {3, 5, 7, 9}),
              row_picks(2, {1, 9, 10}),
              row_picks(30, {10, 7, 5, 3, 1, 9})}) {
            picks.insert(picks.end(), row.begin(), row.end());
        }
        check_compact(picks);
        // Ties: equal weights in a row, and two rows on one slot with one weight.
        std::vector<HotPick> ties;
        for (const int s : {2, 6, 8}) {
            ties.push_back({4, compact().layer.ids[s], static_cast<std::int16_t>(s), 0.25F});
        }
        ties.push_back({9, compact().layer.ids[6], 6, 0.25F});
        check_compact(ties);
    }

    TEST_CASE("compact: no Hot pick takes the scan and writes +0; 9 distinct slots take the scan; a 0-slot layer") {
        CompactFixture& f = compact();
        const Called none = compact_call({});
        CHECK(none.variant == 0);
        CHECK(std::all_of(
            none.out.begin(), none.out.end(), [](float v) { return std::bit_cast<std::uint32_t>(v) == 0; }));
        const std::vector<HotPick> nine = row_picks(3, {0, 1, 2, 3, 4, 5, 6, 7, 8});
        const Called scan = compact_call(nine);
        CHECK(scan.variant == 0);
        CHECK(same_rows(scan.out, compact_call(with_filler(nine)).out, kFillerRow));
        ttnn::Tensor out = device_out(32, kCompactShape.dim);
        f.ffn->run(1, f.none.slots, device_x(f.x, 32, kCompactShape.dim), {}, out);
        CHECK(f.ffn->variant(1) == 0);
        const std::vector<float> zeros = to_host(out);
        CHECK(std::all_of(zeros.begin(), zeros.end(), [](float v) { return v == 0.0F; }));
        CHECK_THROWS_AS(
            f.ffn->enqueue(1, f.none.slots, device_x(f.x, 32, kCompactShape.dim), out, 0, 1), std::out_of_range);
    }

    TEST_CASE("compact: replays of both variants equal eager calls, alternating, the scan tables right after compact") {
        CompactFixture& f = compact();
        auto& d = device();
        const ttnn::Tensor x = device_x(f.x, 32, kCompactShape.dim);
        ttnn::Tensor out = device_out(32, kCompactShape.dim);
        // Both variants' programs compiled before the first capture.
        f.ffn->run(0, f.layer.slots, x, row_picks(0, {1, 2}), out);
        f.ffn->run(0, f.layer.slots, x, with_filler({}), out);
        ttnn::MeshTraceId traces[2];
        for (const int v : {0, 1}) {
            traces[v] = ttnn::operations::trace::begin_trace_capture(&d, ttnn::QueueId(0));
            f.ffn->enqueue(0, f.layer.slots, x, out, 0, v);
            ttnn::operations::trace::end_trace_capture(&d, traces[v], ttnn::QueueId(0));
        }
        const std::vector<std::vector<HotPick>> steps{
            row_picks(0, {3, 4, 5, 6, 7, 8, 9, 10}),
            with_filler(row_picks(1, {2, 3})),
            row_picks(2, {11, 0}),
            with_filler(row_picks(0, {3, 4})),
            row_picks(7, {5}),
            {},
            row_picks(4, {1, 2, 3}),
            with_filler({}),
        };
        int last = -1;
        for (std::size_t i = 0; i < steps.size(); ++i) {
            CAPTURE(i);
            const Called eager = compact_call(steps[i]);
            f.ffn->write_picks(0, 32, steps[i]);
            const int v = f.ffn->variant(0);
            CHECK(v == eager.variant);
            ttnn::operations::trace::execute_trace(&d, traces[v], ttnn::QueueId(0), true);
            CHECK(same_rows(to_host(out), eager.out, 32));
            CHECK(v != last);  // the steps alternate
            last = v;
        }
        for (const auto t : traces) {
            ttnn::operations::trace::release_trace(&d, t);
        }
    }
}

TEST_SUITE("long") {
    TEST_CASE("prefill chunk of DENSE's prefill rows (2,048) with 6 picks each") {
        Model& m = model();
        const int R = dense::Config{}.chunk_tokens;
        HotExpertFfn ffn(device(), ttiom::test::kDeepSeekShape, &ttiom::ops::mxfp4_matmul, R);
        std::vector<std::uint16_t> slots;
        slots.reserve(m.layers.size());
        for (const Layer& l : m.layers) {
            slots.push_back(l.slots.count);
        }
        ffn.allocate_scan(slots);
        // s2's 200 prefill rows, repeated.
        const std::vector<float> distinct = golden_x(0, 200);
        std::vector<float> x;
        while (x.size() < static_cast<std::size_t>(R) * kDim) {
            x.insert(
                x.end(),
                distinct.begin(),
                distinct.begin() + static_cast<std::ptrdiff_t>(
                                       std::min(distinct.size(), static_cast<std::size_t>(R) * kDim - x.size())));
        }
        for (const int layer : {0, 2}) {
            CAPTURE(layer);
            const Layer& l = m.layers[layer];
            const std::vector<HotPick> picks = picks_for(l, R, 6, layer);
            ttnn::Tensor out = device_out(R);
            ffn.run(layer, l.slots, device_x(x, R), picks, out);
            check_out(layer, to_host(out), emulated(l, x, picks), picks.size());
        }
    }
}
