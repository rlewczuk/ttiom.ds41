// SPDX-License-Identifier: Apache-2.0

// MoeStep's hook phases called directly, without a LayerStack (002-ENGINE/MOE/DIRECT, the Epic's acceptance items 2
// and 3): golden s2's calls at dense-fast's layers (4 decode steps, a Score Window of the last 16 prompt rows, the
// 200-row prompt as one prefill chunk), one MoeStep per (layer, placement) with slots only at that layer. Checked:
// the routed output against separate HotExpertFfn::run and IQ2_XS HostKernel calls (on the kit's Host Pack records)
// on the same split; all Hot against the golden routed output, with DEVEXP's emulation on the Coded Pack's experts as
// the yardstick; all Cold against REF-ISTA's dumps; budget 0 against all Cold, bit for bit. REF-ISTA's full dumps hold
// the same rows as s2 (the "calls" case), so one call set serves as both. TTIOM_MOE_DIRECT_LAYERS (a comma list)
// narrows the layers while developing.

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/distributed.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "deepseek_shape.hpp"
#include "act_quant.hpp"
#include "coded.hpp"
#include "device_fixture.hpp"
#include "emulation.hpp"
#include "golden.hpp"
#include "deepseek_kit.hpp"
#include "direct_call.hpp"
#include "metrics.hpp"
#include "moe_stack.hpp"
#include "ref_dump.hpp"
#include "test_paths.hpp"
#include "ttiom/devexp/hot_expert_ffn.hpp"
#include "ttiom/host/host_form.hpp"

namespace moe = ttiom::test::moe;
namespace devexp = ttiom::test::devexp;
namespace placement = ttiom::placement;
using ttiom::HotExpertFfn;
using ttiom::MoeStep;
using ttiom::dense::Mode;
using ttiom::test::dense::before_device_close;
using ttiom::test::dense::device;
using ttiom::test::dense::Golden;
using ttiom::test::dense::pcc;
using ttiom::test::dense::rel_l2;
using Call = ttiom::test::moe::DirectCall;

namespace {

using Clock = std::chrono::steady_clock;
constexpr int kLayers = 40;
constexpr int kExperts = 384;
constexpr int kK = 6;
constexpr int kDim = 5120;
constexpr int kDecodeRows = 32;
constexpr int kChunk = 256;
constexpr int kPromptRows = 200;  // s2's prompt
constexpr int kScoreRows = 16;
constexpr int kColdSlots = 14;
constexpr int kEmulationGroup = 33;  // experts decoded at a time (~5 GB), as test_devexp_model.cpp does
constexpr double kHostBound = 1e-3;
constexpr double kGoldenMargin = 0.02;

double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

// The exit 77 before any case runs (test/moe/test_moe_device.cpp).
struct CheckModelDirAtRunStart : doctest::IReporter {
    explicit CheckModelDirAtRunStart(const doctest::ContextOptions&) {}
    void report_query(const doctest::QueryData&) override {}
    void test_run_start() override { (void)moe::model_dir(); }
    void test_run_end(const doctest::TestRunStats&) override {}
    void test_case_start(const doctest::TestCaseData&) override {}
    void test_case_reenter(const doctest::TestCaseData&) override {}
    void test_case_end(const doctest::CurrentTestCaseStats&) override {}
    void test_case_exception(const doctest::TestCaseException&) override {}
    void subcase_start(const doctest::SubcaseSignature&) override {}
    void subcase_end() override {}
    void log_assert(const doctest::AssertData&) override {}
    void log_message(const doctest::MessageData&) override {}
    void test_case_skipped(const doctest::TestCaseData&) override {}
};

DOCTEST_REGISTER_LISTENER("ttiom_moe_direct_model_dir", 2, CheckModelDirAtRunStart);

std::vector<int> layers() {
    static const std::vector<int> selected = [] {
        std::vector<int> out{0, 1, 2, 3, 14, 20, 21, 24, 39};  // dense-fast's (test/support/deepseek/selection.cpp)
        const char* env = std::getenv("TTIOM_MOE_DIRECT_LAYERS");
        if (env != nullptr && *env != '\0') {
            out.clear();
            std::stringstream s(env);
            for (std::string item; std::getline(s, item, ',');) {
                out.push_back(std::stoi(item));
            }
            std::sort(out.begin(), out.end());
        }
        return out;
    }();
    return selected;
}

// ---- The calls

const Golden& s2() {
    static const Golden g = Golden::open("s2");
    return g;
}

Call read_call(int layer, std::string what, Mode mode, int R, int first, int rows) {
    const Golden& g = s2();
    Call c{.what = std::move(what), .mode = mode, .R = R, .first = first, .rows = rows};
    c.tokens.assign(g.tokens().begin() + first, g.tokens().begin() + first + rows);
    c.x = g.rows(layer, "ffn.x", first, rows).data;
    c.x_bf16.resize(c.x.size());
    std::transform(c.x.begin(), c.x.end(), c.x_bf16.begin(), [](float v) {
        return std::bit_cast<bfloat16>(devexp::float_to_bf16(v));
    });
    c.x_device = devexp::act_quant_fp8(std::span<const float>(c.x));
    const auto picks = g.index_rows(layer, "router.picks", first, rows).data;
    c.picks.assign(picks.begin(), picks.end());
    c.weights = g.rows(layer, "router.weights", first, rows).data;
    REQUIRE(c.x.size() == static_cast<std::size_t>(rows) * kDim);
    REQUIRE(c.picks.size() == static_cast<std::size_t>(rows) * kK);
    REQUIRE(c.weights.size() == c.picks.size());
    return c;
}

// The layer's calls: s2's 4 decode steps, the Score Window of rows 184-199, and the prompt as one prefill chunk.
const std::vector<Call>& calls(int layer) {
    static std::map<int, std::vector<Call>> cache;
    auto it = cache.find(layer);
    if (it == cache.end()) {
        const Golden& g = s2();
        REQUIRE(g.n_tokens() == kPromptRows);
        std::vector<Call> out;
        out.reserve(static_cast<std::size_t>(g.n_decode()) + 2);
        for (int k = 0; k < g.n_decode(); ++k) {
            out.push_back(
                read_call(layer, "decode " + std::to_string(k), Mode::Decode, kDecodeRows, kPromptRows + k, 1));
        }
        out.push_back(read_call(layer, "score", Mode::Score, kDecodeRows, kPromptRows - kScoreRows, kScoreRows));
        out.push_back(read_call(layer, "prefill", Mode::Prefill, kChunk, 0, kPromptRows));
        it = cache.emplace(layer, std::move(out)).first;
    }
    return it->second;
}

// U: the experts the layer's calls pick, ascending.
std::vector<int> picked(int layer) {
    std::set<int> u;
    for (const Call& c : calls(layer)) {
        u.insert(c.picks.begin(), c.picks.end());
    }
    return {u.begin(), u.end()};
}

std::filesystem::path dump_path(int layer) {
    char name[24];
    std::snprintf(name, sizeof name, "L%02d.safetensors", layer);
    return ttiom::test::require_path("TTIOM_DATA_DIR") / "ref/ista/experts/full" / name;
}

// ---- Placements at one layer (load order = the given order)

std::vector<int> all_hot(int layer) { return picked(layer); }

// U by the calls' pick count, descending, ties to the lower id; every second one from the first (plan.md Q1).
std::vector<int> mixed(int layer) {
    std::vector<int> count(kExperts, 0);
    for (const Call& c : calls(layer)) {
        for (const std::int32_t e : c.picks) {
            ++count[e];
        }
    }
    std::vector<int> u = picked(layer);
    std::stable_sort(u.begin(), u.end(), [&](int a, int b) { return count[a] > count[b]; });
    std::vector<int> hot;
    for (std::size_t i = 0; i < u.size(); i += 2) {
        hot.push_back(u[i]);
    }
    std::sort(hot.begin(), hot.end());
    return hot;
}

// The lowest-id experts outside U, min(14, 384 - |U|) of them.
std::vector<int> all_cold(int layer) {
    const std::vector<int> u = picked(layer);
    const std::set<int> in(u.begin(), u.end());
    std::vector<int> out;
    for (int e = 0; e < kExperts && static_cast<int>(out.size()) < kColdSlots; ++e) {
        if (!in.contains(e)) {
            out.push_back(e);
        }
    }
    return out;
}

// ---- The direct calls (support/direct_call.hpp)

moe::DirectCalls& direct_calls() { return moe::direct_calls(kDim, kK, {kDecodeRows, kChunk}); }

// One layer of one step; out's valid rows.
std::vector<float> run_layer(MoeStep& m, int layer, const Call& c, const ttiom::dense::Step& step) {
    return moe::valid_rows(direct_calls().run_layer(m, layer, c, step), c.rows, kDim);
}

// One step at one layer.
std::vector<float> direct(MoeStep& m, int layer, const Call& c) {
    const ttiom::dense::Step step = c.step();
    m.begin(step);
    std::vector<float> out = run_layer(m, layer, c, step);
    m.end(step);
    if (c.mode == Mode::Prefill) {
        m.end_prompt(0);
    }
    return out;
}

ttiom::dense::Context context() { return moe::direct_context(moe::model_dir(), kDecodeRows, kChunk, "moe_direct"); }

std::unique_ptr<moe::MoeStepKit> kit(const moe::MoeStepOptions& o) {
    return moe::kit_or_skip(moe::model_dir(), moe::deepseek_kit(moe::model_dir()), o);
}

std::unique_ptr<moe::MoeStepKit> forced_kit(int layer, const std::vector<int>& experts) {
    std::vector<std::vector<int>> hot(kLayers);
    hot[layer] = experts;
    return kit({.moe = {.forced = moe::forced_placement(ttiom::test::kDeepSeekShape, hot)}});
}

// The test's own HotExpertFfn for a placement's slot counts at the selected layers, allocated before the placement's
// first prepare().
std::unique_ptr<HotExpertFfn> host_hot_ffn(std::vector<int> (*placement)(int)) {
    std::vector<std::uint16_t> slots(kLayers, 0);
    for (const int l : layers()) {
        slots[l] = static_cast<std::uint16_t>(placement(l).size());
    }
    return moe::scan_ffn(ttiom::test::kDeepSeekShape, kChunk, slots);
}

struct Times {
    double prepare = 0, calls = 0, host = 0, emulation = 0;
    std::string text() const {
        std::ostringstream s;
        s.precision(3);
        s << "prepare+load " << prepare << " s, MoeStep calls " << calls << " s, host sums " << host << " s";
        if (emulation > 0) {
            s << ", emulation " << emulation << " s";
        }
        return s.str();
    }
};

struct Worst {
    double host = 0, device = 0, emulation = 0, margin = -1e9;
    double hot_share_min = 1, hot_share_max = 0;
};

// One placement at one layer: every call through the MoeStep, each against the host sum of the same split.
struct LayerRun {
    std::vector<std::vector<float>> out;  // per call, its valid rows
    std::uint64_t picks = 0, hot_picks = 0;
    int both_rows = 0;  // of the prefill call: rows with a Hot and a Cold pick
    double worst_host = 0;
    std::uint16_t slots = 0;
};

LayerRun run_placement(int layer, const std::vector<int>& experts, HotExpertFfn* hot_ffn, Times& times) {
    CAPTURE(layer);
    LayerRun run;
    const auto t0 = Clock::now();
    auto k = forced_kit(layer, experts);
    MoeStep& m = k->step();
    m.prepare(context());
    m.load_initial_experts(true);
    times.prepare += seconds_since(t0);
    // The IQ2_XS kernel over the kit's mapped Host Pack records, the MoeStep's Cold path's own.
    const std::unique_ptr<ttiom::host::HostKernel> cold = k->form().make_kernel(k->pool(), kChunk);
    run.slots = m.cache().slots(layer).count;
    const ttiom::MoeCounters before = m.counters();
    for (const Call& c : calls(layer)) {
        CAPTURE(c.what);
        const auto t1 = Clock::now();
        run.out.push_back(direct(m, layer, c));
        times.calls += seconds_since(t1);

        const auto t2 = Clock::now();
        const moe::SplitSum split = direct_calls().split_sum(m, *k, cold.get(), hot_ffn, layer, c);
        run.picks += c.picks.size();
        run.hot_picks += split.hot;
        if (c.mode == Mode::Prefill) {
            for (int r = 0; r < c.rows; ++r) {
                run.both_rows += split.row_hot[r] > 0 && split.row_cold[r] > 0 ? 1 : 0;
            }
        }
        const double err = rel_l2(run.out.back(), split.sum);
        CHECK_MESSAGE(err <= kHostBound, c.what, ": rel L2 ", err, " to the host sum");
        run.worst_host = std::max(run.worst_host, err);
        times.host += seconds_since(t2);
    }
    const ttiom::MoeCounters after = m.counters();
    CHECK(after.routed_picks - before.routed_picks == run.picks);
    CHECK(after.hot_picks - before.hot_picks == run.hot_picks);
    return run;
}

double hot_share(const LayerRun& r) { return static_cast<double>(r.hot_picks) / static_cast<double>(r.picks); }

void report_layer(const char* placement, int layer, const LayerRun& r, const std::string& extra = {}) {
    std::clog << "moe_direct " << placement << ", layer " << layer << ": " << r.slots << " slots, Hot share "
              << hot_share(r) << " (" << r.hot_picks << " of " << r.picks << "), worst rel L2 to the host sum "
              << r.worst_host << extra << "\n";
}

void note(Worst& w, const LayerRun& r) {
    w.host = std::max(w.host, r.worst_host);
    w.hot_share_min = std::min(w.hot_share_min, hot_share(r));
    w.hot_share_max = std::max(w.hot_share_max, hot_share(r));
}

// ---- The emulation of the all-Hot calls

// Per call: the emulation's routed output of all its picks, from the Coded Pack's experts (the device's exact FP4
// weights), decoded U in groups of 33.
std::vector<std::vector<float>> emulate(int layer, const std::vector<Call>& cs) {
    const std::vector<int> u = picked(layer);
    std::vector<std::vector<devexp::Pick>> picks(cs.size());
    std::vector<std::vector<float>> outputs(cs.size());
    for (std::size_t g0 = 0; g0 < u.size(); g0 += kEmulationGroup) {
        const std::size_t n = std::min<std::size_t>(kEmulationGroup, u.size() - g0);
        const std::map<int, devexp::Expert> group =
            devexp::decode_coded_experts(moe::model_dir().coded_pack(), layer, std::span(u).subspan(g0, n));
        for (std::size_t ci = 0; ci < cs.size(); ++ci) {
            const Call& c = cs[ci];
            std::vector<devexp::Pick> here;
            for (int r = 0; r < c.rows; ++r) {
                for (int j = 0; j < kK; ++j) {
                    const std::size_t i = (static_cast<std::size_t>(r) * kK) + j;
                    const auto it = group.find(c.picks[i]);
                    if (it != group.end()) {
                        here.push_back({.row = r, .expert = it->first, .weight = c.weights[i], .ffn = &it->second});
                    }
                }
            }
            if (here.empty()) {
                continue;
            }
            const std::vector<float> y = devexp::pick_outputs(c.x_device, here);
            for (devexp::Pick& p : here) {
                p.ffn = nullptr;  // row_sums reads row, expert and the outputs only
            }
            picks[ci].insert(picks[ci].end(), here.begin(), here.end());
            outputs[ci].insert(outputs[ci].end(), y.begin(), y.end());
        }
    }
    std::vector<std::vector<float>> sums;
    sums.reserve(cs.size());
    for (std::size_t ci = 0; ci < cs.size(); ++ci) {
        sums.push_back(devexp::row_sums(cs[ci].rows, picks[ci], outputs[ci]));
    }
    return sums;
}

// ---- The Prefill Sweep (LAYER-MAJOR-SWEEP): s2's prompt as W = 4 chunks of the R = 64 shape, the last of 8 rows

constexpr int kSweepR = 64;
constexpr int kSweepTokens = 256;

struct SweepShape {
    std::vector<ttnn::Tensor> x_fp8;  // one per chunk, as DENSE's store binds them
    ttnn::Tensor out;
};

SweepShape& sweep_shape() {
    static std::unique_ptr<SweepShape> s;
    if (!s) {
        s = std::make_unique<SweepShape>();
        for (int c = 0; c < kSweepTokens / kSweepR; ++c) {
            s->x_fp8.push_back(moe::zero_tensor(ttnn::DataType::BFLOAT16, kSweepR, kDim));
        }
        s->out = moe::zero_tensor(ttnn::DataType::FLOAT32, kSweepR, kDim);
        before_device_close([] { s.reset(); });
    }
    return *s;
}

ttiom::dense::Context sweep_context() {
    ttiom::dense::Context c = context();
    c.chunk_tokens = kSweepR;
    c.sweep_tokens = kSweepTokens;
    return c;
}

// The prefill call as one Prefill Sweep at one layer, in LayerStack::run's sweep order (docs/architecture.md § 3.2):
// each chunk's route, each chunk's hot, one cold, then per chunk cold_sum and combine; out's valid rows in row order.
std::vector<float> sweep_direct(MoeStep& m, int layer, const Call& c) {
    SweepShape& sh = sweep_shape();
    const int W = (c.rows + kSweepR - 1) / kSweepR;
    REQUIRE(W >= 3);
    REQUIRE(c.rows % kSweepR != 0);  // a short last chunk
    const ttiom::dense::Step step = c.step();
    const auto chunk_in = [&](int ch, bool picked) {
        const int first = ch * kSweepR, rows = std::min(kSweepR, c.rows - first);
        const auto at = static_cast<std::size_t>(first);
        const std::size_t p = picked ? static_cast<std::size_t>(rows) * kK : 0;
        return ttiom::dense::MoeInput{
            .step = step,
            .layer = layer,
            .rows = rows,
            .k = kK,
            .picks = std::span<const std::int32_t>(c.picks).subspan(at * kK, p),
            .weights = std::span<const float>(c.weights).subspan(at * kK, p),
            .x_host = [&c, at, rows] { return std::span<const bfloat16>(c.x_bf16).subspan(at * kDim, rows * kDim); },
            .chunk = ch,
            .chunks = W,
            .first_row = first};
    };
    for (int ch = 0; ch < W; ++ch) {
        ttnn::Tensor& t = sh.x_fp8[static_cast<std::size_t>(ch)];
        std::vector<bfloat16> v(static_cast<std::size_t>(kSweepR) * kDim, bfloat16(0.0F));
        const std::size_t from = static_cast<std::size_t>(ch) * kSweepR * kDim;
        const std::size_t n = std::min(v.size(), c.x_device.size() - from);
        for (std::size_t i = 0; i < n; ++i) {
            v[i] = std::bit_cast<bfloat16>(devexp::float_to_bf16(c.x_device[from + i]));
        }
        ttnn::copy_to_device(ttnn::Tensor::from_vector(std::move(v), t.tensor_spec()), t);
    }
    tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
    m.begin(step);
    for (int ch = 0; ch < W; ++ch) {
        m.route(chunk_in(ch, true));
    }
    for (int ch = 0; ch < W; ++ch) {
        m.hot({.layer = layer, .x = sh.x_fp8[static_cast<std::size_t>(ch)], .chunk = ch});
    }
    m.cold(chunk_in(W - 1, true));
    std::vector<float> out;
    for (int ch = 0; ch < W; ++ch) {
        const ttiom::dense::MoeInput in = chunk_in(ch, false);
        m.cold_sum(in);
        m.combine({.layer = layer, .x = sh.x_fp8[static_cast<std::size_t>(ch)], .chunk = ch}, sh.out);
        const std::vector<float> rows = moe::valid_rows(sh.out.to_vector<float>(), in.rows, kDim);
        out.insert(out.end(), rows.begin(), rows.end());
    }
    m.end(step);
    m.end_prompt(0);
    return out;
}

void report_case(const char* name, const Worst& w, const Times& t, double seconds, const std::string& extra = {}) {
    std::clog << "moe_direct " << name << ": worst rel L2 to the host sum " << w.host << ", Hot share "
              << w.hot_share_min << " - " << w.hot_share_max << extra << "; " << t.text() << "; " << seconds << " s\n";
}

}  // namespace

TEST_SUITE("model") {
    TEST_CASE("calls: REF-ISTA's full dumps hold s2's rows of each layer, bit for bit") {
        for (const int layer : layers()) {
            CAPTURE(layer);
            const auto dump = ttiom::test::RefDump::open(dump_path(layer));
            REQUIRE(dump.shape("x") == std::vector<std::int64_t>{s2().end(), kDim});
            REQUIRE(s2().end() == kPromptRows + 4);
            const auto x = dump.data<std::uint16_t>("x");
            const auto picks = dump.data<std::int32_t>("picks");
            const auto weights = dump.data<float>("weights");
            for (const Call& c : calls(layer)) {
                CAPTURE(c.what);
                const std::size_t xo = static_cast<std::size_t>(c.first) * kDim;
                const std::size_t po = static_cast<std::size_t>(c.first) * kK;
                CHECK(std::memcmp(x.data() + xo, c.x_bf16.data(), c.x_bf16.size() * 2) == 0);
                CHECK(std::equal(c.picks.begin(), c.picks.end(), picks.begin() + static_cast<std::ptrdiff_t>(po)));
                CHECK(std::memcmp(weights.data() + po, c.weights.data(), c.weights.size() * sizeof(float)) == 0);
            }
        }
    }

    TEST_CASE("mixed: every second picked expert by pick count Hot; MoeStep against the host sum") {
        const auto t0 = Clock::now();
        (void)direct_calls();
        auto hot_ffn = host_hot_ffn(mixed);
        Times times;
        Worst worst;
        double both_min = 1;
        for (const int layer : layers()) {
            CAPTURE(layer);
            const LayerRun r = run_placement(layer, mixed(layer), hot_ffn.get(), times);
            const double both = static_cast<double>(r.both_rows) / kPromptRows;
            report_layer("mixed", layer, r, ", prefill rows with Hot and Cold " + std::to_string(both));
            CHECK(hot_share(r) >= 0.35);
            CHECK(hot_share(r) <= 0.65);
            CHECK(both >= 0.80);
            note(worst, r);
            both_min = std::min(both_min, both);
        }
        report_case(
            "mixed", worst, times, seconds_since(t0), ", least prefill rows with both " + std::to_string(both_min));
    }

    TEST_CASE("all Cold and budget 0: no Hot pick; against REF-ISTA; budget 0 bit for bit with all Cold") {
        const auto t0 = Clock::now();
        (void)direct_calls();
        Times times;
        Worst worst;
        double worst_ref = 0, least_pcc = 1;
        std::map<int, std::vector<std::vector<float>>> cold_out;
        for (const int layer : layers()) {
            CAPTURE(layer);
            LayerRun r = run_placement(layer, all_cold(layer), nullptr, times);
            CHECK(r.hot_picks == 0);
            CHECK(r.slots >= 1);
            // REF-ISTA's routed of the same rows, over all the calls' rows.
            const auto dump = ttiom::test::RefDump::open(dump_path(layer));
            const auto routed = dump.data<float>("routed");
            std::vector<float> got, want;
            const std::vector<Call>& cs = calls(layer);
            for (std::size_t ci = 0; ci < cs.size(); ++ci) {
                got.insert(got.end(), r.out[ci].begin(), r.out[ci].end());
                const auto from = routed.begin() + static_cast<std::ptrdiff_t>(cs[ci].first) * kDim;
                want.insert(want.end(), from, from + static_cast<std::ptrdiff_t>(cs[ci].rows) * kDim);
            }
            const double l2 = rel_l2(got, want);
            const double corr = pcc(got, want);
            std::ostringstream extra;
            extra << ", to REF-ISTA's routed (" << got.size() / kDim << " rows): rel L2 " << l2 << ", PCC " << corr;
            report_layer("all Cold", layer, r, extra.str());
            CHECK(l2 <= 0.10);
            CHECK(corr >= 0.995);
            worst_ref = std::max(worst_ref, l2);
            least_pcc = std::min(least_pcc, corr);
            note(worst, r);
            cold_out.emplace(layer, std::move(r.out));
        }

        // Budget 0: one MoeStep for all the layers, each call one step over them in ascending order.
        const auto t1 = Clock::now();
        auto k = kit({.moe = {.reproducible = true}, .cache = {.budget_mib = 0}});
        MoeStep& m = k->step();
        m.prepare(context());
        m.load_initial_experts(true);
        for (const int layer : layers()) {
            CHECK(m.cache().slots(layer).count == 0);
        }
        std::size_t differing = 0, compared = 0;
        const std::size_t n_calls = calls(layers().front()).size();
        for (std::size_t ci = 0; ci < n_calls; ++ci) {
            const ttiom::dense::Step step = calls(layers().front())[ci].step();
            m.begin(step);
            for (const int layer : layers()) {
                CAPTURE(layer);
                const Call& c = calls(layer)[ci];
                CAPTURE(c.what);
                const std::vector<float> out = run_layer(m, layer, c, step);
                const std::vector<float>& want = cold_out.at(layer)[ci];
                REQUIRE(out.size() == want.size());
                ++compared;
                if (std::memcmp(out.data(), want.data(), out.size() * sizeof(float)) != 0) {
                    ++differing;
                    std::size_t i = 0;
                    while (std::bit_cast<std::uint32_t>(out[i]) == std::bit_cast<std::uint32_t>(want[i])) {
                        ++i;
                    }
                    std::size_t bad = 0;
                    bool zeros_only = true;
                    for (std::size_t j = 0; j < out.size(); ++j) {
                        if (std::bit_cast<std::uint32_t>(out[j]) != std::bit_cast<std::uint32_t>(want[j])) {
                            ++bad;
                            zeros_only = zeros_only && out[j] == 0.0F && want[j] == 0.0F;
                        }
                    }
                    FAIL_CHECK(
                        "budget 0 differs from all Cold in ",
                        bad,
                        " values, first at row ",
                        i / kDim,
                        " column ",
                        i % kDim,
                        ": ",
                        out[i],
                        " (0x",
                        std::hex,
                        std::bit_cast<std::uint32_t>(out[i]),
                        ") against ",
                        want[i],
                        " (0x",
                        std::bit_cast<std::uint32_t>(want[i]),
                        std::dec,
                        ")",
                        zeros_only ? "; all of them +-0" : "");
                }
            }
            m.end(step);
            if (step.mode == Mode::Prefill) {
                m.end_prompt(0);
            }
        }
        times.calls += seconds_since(t1);
        std::ostringstream extra;
        extra << ", worst to REF-ISTA rel L2 " << worst_ref << ", least PCC " << least_pcc
              << "; budget 0: " << compared - differing << " of " << compared << " calls bit-identical to all Cold";
        report_case("all Cold", worst, times, seconds_since(t0), extra.str());
    }

    TEST_CASE("all Hot: every picked expert Hot; MoeStep against the host sum and the golden") {
        const auto t0 = Clock::now();
        (void)direct_calls();
        auto hot_ffn = host_hot_ffn(all_hot);
        Times times;
        Worst worst;
        for (const int layer : layers()) {
            CAPTURE(layer);
            const LayerRun r = run_placement(layer, all_hot(layer), hot_ffn.get(), times);
            CHECK(r.hot_picks == r.picks);
            const auto t1 = Clock::now();
            const std::vector<Call>& cs = calls(layer);
            const std::vector<std::vector<float>> emu = emulate(layer, cs);
            times.emulation += seconds_since(t1);
            double worst_dev = 0, worst_emu = 0;
            for (std::size_t ci = 0; ci < cs.size(); ++ci) {
                const Call& c = cs[ci];
                CAPTURE(c.what);
                const std::vector<float> golden = s2().routed_out(layer, c.first, c.rows).data;
                const double e_dev = rel_l2(r.out[ci], golden);
                const double e_emu = rel_l2(emu[ci], golden);
                CHECK_MESSAGE(
                    e_dev <= e_emu + kGoldenMargin,
                    c.what,
                    ": device ",
                    e_dev,
                    ", emulation ",
                    e_emu,
                    " to the golden");
                worst_dev = std::max(worst_dev, e_dev);
                worst_emu = std::max(worst_emu, e_emu);
                worst.margin = std::max(worst.margin, e_dev - e_emu);
            }
            std::ostringstream extra;
            extra << ", to the golden: device worst " << worst_dev << ", emulation worst " << worst_emu;
            report_layer("all Hot", layer, r, extra.str());
            note(worst, r);
            worst.device = std::max(worst.device, worst_dev);
            worst.emulation = std::max(worst.emulation, worst_emu);
        }
        std::ostringstream extra;
        extra << ", to the golden: device worst " << worst.device << ", emulation worst " << worst.emulation
              << ", largest device - emulation " << worst.margin;
        report_case("all Hot", worst, times, seconds_since(t0), extra.str());
    }

    // LAYER-MAJOR-SWEEP (docs/architecture.md § 10.7 Accuracy): the prefill call's 200 rows as one Prefill Sweep of
    // W = 4 chunks at R = 64 (sweep_tokens 256, the last chunk 8 rows), under all Cold and all Hot, each MoeStep with
    // slots only at its layer. All Cold: against the IQ2_XS host kernel's sum (kHostBound) and REF-ISTA's routed
    // (the all-Cold case's bounds). All Hot: against the HotExpertFfn sum at the chunk shape 256 (kHostBound), and to
    // the golden within kGoldenMargin of that sum's own error.
    TEST_CASE("sweep: s2's prompt as a Prefill Sweep, all Cold and all Hot") {
        const auto t0 = Clock::now();
        (void)direct_calls();
        (void)sweep_shape();
        auto hot_ffn = host_hot_ffn(all_hot);
        double worst_host = 0, worst_ref = 0, least_pcc = 1, worst_margin = -1e9;
        for (const int layer : layers()) {
            CAPTURE(layer);
            const Call& c = calls(layer).back();
            REQUIRE(c.mode == Mode::Prefill);
            const std::size_t n = static_cast<std::size_t>(c.rows) * kDim;
            {  // all Cold
                auto k = forced_kit(layer, all_cold(layer));
                MoeStep& m = k->step();
                m.prepare(sweep_context());
                m.load_initial_experts(true);
                const std::vector<float> got = sweep_direct(m, layer, c);
                const std::unique_ptr<ttiom::host::HostKernel> cold = k->form().make_kernel(k->pool(), kChunk);
                const moe::SplitSum split = direct_calls().split_sum(m, *k, cold.get(), nullptr, layer, c);
                REQUIRE(split.hot == 0);
                const double host = rel_l2(got, split.sum);
                const auto dump = ttiom::test::RefDump::open(dump_path(layer));
                const auto routed = dump.data<float>("routed");
                const std::vector<float> want(routed.begin(), routed.begin() + static_cast<std::ptrdiff_t>(n));
                const double l2 = rel_l2(got, want), corr = pcc(got, want);
                std::clog << "moe_direct sweep all Cold, layer " << layer << ": rel L2 to the host sum " << host
                          << ", to REF-ISTA's routed rel L2 " << l2 << ", PCC " << corr << "\n";
                CHECK(host <= kHostBound);
                CHECK(l2 <= 0.10);
                CHECK(corr >= 0.995);
                worst_host = std::max(worst_host, host);
                worst_ref = std::max(worst_ref, l2);
                least_pcc = std::min(least_pcc, corr);
            }
            {  // all Hot
                auto k = forced_kit(layer, all_hot(layer));
                MoeStep& m = k->step();
                m.prepare(sweep_context());
                m.load_initial_experts(true);
                const std::vector<float> got = sweep_direct(m, layer, c);
                const moe::SplitSum split = direct_calls().split_sum(m, *k, nullptr, hot_ffn.get(), layer, c);
                REQUIRE(split.cold == 0);
                const std::vector<float>& sum = split.sum;
                const std::vector<float> golden = s2().routed_out(layer, c.first, c.rows).data;
                const double host = rel_l2(got, sum), e_dev = rel_l2(got, golden), e_chunk = rel_l2(sum, golden);
                std::clog << "moe_direct sweep all Hot, layer " << layer << ": rel L2 to the host sum " << host
                          << ", to the golden " << e_dev << " (the chunk shape's sum " << e_chunk << ")\n";
                CHECK(host <= kHostBound);
                CHECK(e_dev <= e_chunk + kGoldenMargin);
                worst_host = std::max(worst_host, host);
                worst_margin = std::max(worst_margin, e_dev - e_chunk);
            }
        }
        std::clog << "moe_direct sweep: worst rel L2 to the host sums " << worst_host << ", all Cold to REF-ISTA worst "
                  << worst_ref << ", least PCC " << least_pcc << ", all Hot to the golden worst margin " << worst_margin
                  << "; " << seconds_since(t0) << " s\n";
    }
}
