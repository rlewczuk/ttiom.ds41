// SPDX-License-Identifier: Apache-2.0

// MoeStep at Qwen's form on LOADER's mini Qwen Model Directory (007-QWEN4-35B/QWEN-STACK/MOE/MINI): the MoE test
// kit at the mini's own MoeShape (4 layers, 4 experts, dims 64 / 64, k 2, no clamp, no FP8 rounding) with the MXFP4
// Host Form on its coded-pack.gguf, and a uniform synthetic Usage Profile. MoeStep's hook phases are called directly
// (route, hot, cold, combine; no LayerStack) with moe_direct's harness (test/moe/support/direct_call.hpp), on
// synthetic seeded x and picks: per layer a decode row (R 32), a Score Window of 16 rows (R 32) and a 100-row prefill
// chunk (R 128), all 4 layers in one MoeStep per placement. Checked: the output against separate HotExpertFfn + MXFP4
// kernel sums on the same split, against DEVEXP's fp32 emulation on the Coded Pack's pages, padding rows exactly 0;
// budget 0 bit for bit equal to all Cold. The same at host.form bfp8_b (QWEN-RUNS/8BIT): coded-pack-bfp8.gguf on
// bfp8_slot_matmul and the BFP8_b CPU kernel. Suite `host`: the uniform profile writer and the kit loading it.

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>
#include <tt-metalium/bfloat16.hpp>

#include "act_quant.hpp"
#include "device_fixture.hpp"
#include "direct_call.hpp"
#include "metrics.hpp"
#include "models/qwen4/dense/args.hpp"
#include "moe/adapters.hpp"
#include "moe_stack.hpp"
#include "temp_dir.hpp"
#include "ttiom/dense/layer_recipe.hpp"
#include "ttiom/devexp/hot_expert_ffn.hpp"
#include "ttiom/engine/model.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/loader/model_dir.hpp"
#include "ttiom/moe/device_form.hpp"

namespace moe = ttiom::test::moe;
namespace devexp = ttiom::test::devexp;
namespace placement = ttiom::placement;
using ttiom::HotExpertFfn;
using ttiom::MoeStep;
using ttiom::dense::Mode;
using ttiom::test::dense::pcc;
using ttiom::test::dense::rel_l2;
using Call = ttiom::test::moe::DirectCall;

namespace {

using json = nlohmann::json;

constexpr int kDecodeRows = 32;
constexpr int kChunk = 128;
constexpr int kPromptRows = 100;
constexpr int kScoreRows = 16;
constexpr int kPool = 8;
constexpr double kHostBound = 1e-3;     // MoeStep against the separate sums of the same split
constexpr double kEmuBound = 0.03;      // all Hot and mixed against the emulation (MXFP4 on the device)
constexpr double kEmuColdBound = 0.01;  // all Cold against the emulation (the host's MXFP4 kernel)
constexpr double kEmuPcc = 0.9995;
constexpr float kSentinel = 7.25F;  // out before each call: padding rows must read back 0

// ---- The mini directory

const ttiom::ModelDir& mini_dir() {
    static const ttiom::ModelDir dir = [] {
        const std::filesystem::path fixtures = TTIOM_LOADER_FIXTURES;
        std::ifstream f(fixtures / "record.json");
        if (!f) {
            throw std::runtime_error("no " + (fixtures / "record.json").string() + ": run the loader_fixtures fixture");
        }
        const json record = json::parse(f);
        const json& shape = record["qwen4"]["shape"];
        ttiom::ModelFiles files = ttiom::engine::model_by_id("qwen4").files();
        files.shape.layers = shape["layers"].get<int>();
        files.shape.experts = shape["experts"].get<int>();
        files.shape.hidden = shape["hidden"].get<std::uint32_t>();
        files.shape.intermediate = shape["intermediate"].get<std::uint32_t>();
        return ttiom::ModelDir::open(fixtures / record["qwen4"]["dir"].get<std::string>(), files);
    }();
    return dir;
}

// The mini's own MoeShape: shape() reads the fields only; check_args would refuse the mini's 4 layers.
const ttiom::moe::MoeShape& mini_shape() {
    static const ttiom::moe::MoeShape s =
        ttiom::models::qwen4::shape(ttiom::models::qwen4::Qwen4Args::read(mini_dir().device_pack())).moe;
    return s;
}

int dim() { return mini_shape().dim; }
int top_k() { return mini_shape().k; }
int n_layers() { return mini_shape().layers; }
int n_experts() { return mini_shape().experts; }

using ttiom::host::FormKind;

// The run's form: mxfp4 (coded-pack.gguf, QWEN-STACK/MOE/MINI) or bfp8_b (coded-pack-bfp8.gguf, QWEN-RUNS/8BIT), on
// both the Hot and the Cold side.
moe::KitForm mini_kit(FormKind kind) { return {.shape = mini_shape(), .kind = kind}; }

const ttiom::CodedPack& mini_pack(FormKind kind) {
    return kind == FormKind::bfp8_b ? mini_dir().coded_pack_bfp8() : mini_dir().coded_pack();
}

// The uniform profile of the mini's dims, written once into the run's temp directory.
const std::filesystem::path& mini_profile() {
    static const ttiom::test::TempDir tmp;
    static const std::filesystem::path p =
        moe::write_uniform_profile(tmp.path("MINI-uniform.profile"), n_layers(), n_experts(), top_k());
    return p;
}

// ---- The calls: synthetic, seeded per (layer, call)

Call make_call(int layer, int index, std::string what, Mode mode, int R, int first, int rows) {
    Call c{.what = std::move(what), .mode = mode, .R = R, .first = first, .rows = rows};
    std::mt19937_64 rng(0x4d494e49ULL + (static_cast<std::uint64_t>(layer) << 8U) + static_cast<std::uint64_t>(index));
    const auto unit = [&rng] { return static_cast<double>(rng() >> 11U) * 0x1.0p-53; };  // [0, 1)
    c.tokens.resize(static_cast<std::size_t>(rows));
    for (int r = 0; r < rows; ++r) {
        c.tokens[static_cast<std::size_t>(r)] = first + r;
    }
    const std::size_t n = static_cast<std::size_t>(rows) * static_cast<std::size_t>(dim());
    c.x.resize(n);
    c.x_bf16.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint16_t b = devexp::float_to_bf16(static_cast<float>((unit() * 4.0) - 2.0));
        c.x_bf16[i] = std::bit_cast<bfloat16>(b);
        c.x[i] = devexp::bf16_to_float(b);
    }
    const int k = top_k();
    for (int r = 0; r < rows; ++r) {
        std::vector<int> ids(static_cast<std::size_t>(n_experts()));
        for (int e = 0; e < n_experts(); ++e) {
            ids[static_cast<std::size_t>(e)] = e;
        }
        std::vector<float> w(static_cast<std::size_t>(k));
        float sum = 0;
        for (int j = 0; j < k; ++j) {  // a partial Fisher-Yates: k distinct experts
            const auto at =
                static_cast<std::size_t>(j) + static_cast<std::size_t>(unit() * static_cast<double>(n_experts() - j));
            std::swap(ids[static_cast<std::size_t>(j)], ids[at]);
            w[static_cast<std::size_t>(j)] = static_cast<float>(0.1 + unit());
            sum += w[static_cast<std::size_t>(j)];
        }
        for (int j = 0; j < k; ++j) {
            c.picks.push_back(ids[static_cast<std::size_t>(j)]);
            c.weights.push_back(w[static_cast<std::size_t>(j)] / sum);
        }
    }
    return c;
}

// Per layer: a decode row, a Score Window of 16 rows, a 100-row prefill chunk.
const std::vector<std::vector<Call>>& calls() {
    static const std::vector<std::vector<Call>> all = [] {
        std::vector<std::vector<Call>> out;
        for (int l = 0; l < n_layers(); ++l) {
            out.push_back(
                {make_call(l, 0, "decode", Mode::Decode, kDecodeRows, kPromptRows, 1),
                 make_call(l, 1, "score", Mode::Score, kDecodeRows, kPromptRows - kScoreRows, kScoreRows),
                 make_call(l, 2, "prefill", Mode::Prefill, kChunk, 0, kPromptRows)});
        }
        return out;
    }();
    return all;
}

std::size_t n_calls() { return calls().front().size(); }

// ---- The direct calls (test/moe/support/direct_call.hpp)

moe::DirectCalls& direct_calls() { return moe::direct_calls(dim(), top_k(), {kDecodeRows, kChunk}); }

std::unique_ptr<moe::MoeStepKit> kit(moe::MoeStepOptions o, FormKind kind = FormKind::mxfp4) {
    o.placement.profile.shipped = mini_profile();
    o.pool_size = kPool;
    return moe::kit_or_skip(mini_dir(), mini_kit(kind), o);
}

// The HotExpertFfn of the separate sums, on the form's Hot kernel.
std::unique_ptr<HotExpertFfn> hot_ffn_for(const std::vector<std::vector<int>>& hot, FormKind kind) {
    return moe::scan_ffn(mini_shape(), kChunk, hot, ttiom::moe::make_device_form(kind, mini_dir()).hot);
}

// ---- Placements (the same experts Hot at every layer)

std::vector<std::vector<int>> every_layer(const std::vector<int>& experts) {
    return std::vector<std::vector<int>>(static_cast<std::size_t>(n_layers()), experts);
}

std::vector<int> all_experts() {
    std::vector<int> e(static_cast<std::size_t>(n_experts()));
    for (int i = 0; i < n_experts(); ++i) {
        e[static_cast<std::size_t>(i)] = i;
    }
    return e;
}

// ---- One placement: every call through one MoeStep, each layer against the separate sums of the same split

struct Run {
    std::vector<std::vector<std::vector<float>>> out;  // [layer][call]: its valid rows
    std::uint64_t picks = 0, hot_picks = 0;
    int both_rows = 0, prefill_rows = 0;  // of the prefill calls: rows with a Hot and a Cold pick
    int hot_only_rows = 0, cold_only_rows = 0;
    double worst_host = 0;
};

Run run_placement(
    const char* name, moe::MoeStepOptions options, HotExpertFfn* hot_ffn, FormKind kind = FormKind::mxfp4) {
    Run run;
    run.out.resize(static_cast<std::size_t>(n_layers()));
    auto k = kit(std::move(options), kind);
    MoeStep& m = k->step();
    m.prepare(moe::direct_context(mini_dir(), kDecodeRows, kChunk, "qwen4_moe_mini"));
    m.load_initial_experts(true);
    const std::unique_ptr<ttiom::host::HostKernel> cold = k->form().make_kernel(k->pool(), kChunk);
    const ttiom::MoeCounters before = m.counters();
    for (std::size_t ci = 0; ci < n_calls(); ++ci) {
        const ttiom::dense::Step step = calls().front()[ci].step();
        m.begin(step);
        for (int l = 0; l < n_layers(); ++l) {
            const Call& c = calls()[static_cast<std::size_t>(l)][ci];
            CAPTURE(l);
            CAPTURE(c.what);
            const std::vector<float> all = direct_calls().run_layer(m, l, c, step, kSentinel);
            run.out[static_cast<std::size_t>(l)].push_back(moe::valid_rows(all, c.rows, dim()));
        }
        m.end(step);
        if (step.mode == Mode::Prefill) {
            m.end_prompt(0);
        }
        // The separate sums, after the step, on the same split.
        for (int l = 0; l < n_layers(); ++l) {
            const Call& c = calls()[static_cast<std::size_t>(l)][ci];
            CAPTURE(l);
            CAPTURE(c.what);
            const moe::SplitSum split = direct_calls().split_sum(m, *k, cold.get(), hot_ffn, l, c);
            run.picks += c.picks.size();
            run.hot_picks += split.hot;
            if (c.mode == Mode::Prefill) {
                for (int r = 0; r < c.rows; ++r) {
                    const bool h = split.row_hot[static_cast<std::size_t>(r)] > 0,
                               co = split.row_cold[static_cast<std::size_t>(r)] > 0;
                    run.both_rows += h && co ? 1 : 0;
                    run.hot_only_rows += h && !co ? 1 : 0;
                    run.cold_only_rows += co && !h ? 1 : 0;
                }
                run.prefill_rows += c.rows;
            }
            const double err = rel_l2(run.out[static_cast<std::size_t>(l)][ci], split.sum);
            CHECK_MESSAGE(err <= kHostBound, c.what, ": rel L2 ", err, " to the host sum");
            run.worst_host = std::max(run.worst_host, err);
        }
    }
    const ttiom::MoeCounters after = m.counters();
    CHECK(after.routed_picks - before.routed_picks == run.picks);
    CHECK(after.hot_picks - before.hot_picks == run.hot_picks);
    std::clog << "qwen4_moe_mini " << name << ": Hot picks " << run.hot_picks << " of " << run.picks
              << ", worst rel L2 to the host sum " << run.worst_host << " (bound " << kHostBound << ")\n";
    return run;
}

// The emulation's routed output per layer and call: every pick, on the form's Coded Pack's exact weights.
void check_emulation(const char* name, const Run& run, double bound, bool check_pcc, FormKind kind = FormKind::mxfp4) {
    double worst = 0, least = 1;
    for (int l = 0; l < n_layers(); ++l) {
        const std::vector<Call>& cs = calls()[static_cast<std::size_t>(l)];
        const std::vector<std::vector<float>> emu = moe::emulate(mini_pack(kind), mini_shape(), l, cs, n_experts());
        for (std::size_t ci = 0; ci < n_calls(); ++ci) {
            const Call& c = cs[ci];
            CAPTURE(l);
            CAPTURE(c.what);
            const std::vector<float>& want = emu[ci];
            const std::vector<float>& got = run.out[static_cast<std::size_t>(l)][ci];
            const double e = rel_l2(got, want), p = pcc(got, want);
            CHECK_MESSAGE(e <= bound, c.what, ": rel L2 ", e, " to the emulation, bound ", bound);
            if (check_pcc) {
                CHECK_MESSAGE(p >= kEmuPcc, c.what, ": PCC ", p, " to the emulation, bound ", kEmuPcc);
            }
            worst = std::max(worst, e);
            least = std::min(least, p);
        }
    }
    std::clog << "qwen4_moe_mini " << name << ": worst rel L2 to the emulation " << worst << " (bound " << bound
              << "), least PCC " << least;
    if (check_pcc) {
        std::clog << " (bound " << kEmuPcc << ")";
    }
    std::clog << "\n";
}

// The mini's shape, from its Device Pack, as the Spec states it.
void check_shape() {
    const ttiom::moe::MoeShape& s = mini_shape();
    REQUIRE(s.layers == 4);
    REQUIRE(s.experts == 4);
    REQUIRE(s.dim == 64);
    REQUIRE(s.inter == 64);
    REQUIRE(s.k == 2);
    REQUIRE(s.swiglu_limit == 0.0F);
    REQUIRE_FALSE(s.round_fp8);
}

Run run_all_cold(FormKind kind = FormKind::mxfp4) {
    const std::vector<std::vector<int>> none(static_cast<std::size_t>(n_layers()));
    Run r = run_placement("all Cold", {.moe = {.forced = moe::forced_placement(mini_shape(), none)}}, nullptr, kind);
    CHECK(r.hot_picks == 0);
    return r;
}

// Budget 0 (Reproducible Mode, no slot) against an all-Cold run, bit for bit.
void check_budget_zero(const Run& cold, FormKind kind) {
    const Run zero =
        run_placement("budget 0", {.moe = {.reproducible = true}, .cache = {.budget_mib = 0}}, nullptr, kind);
    CHECK(zero.hot_picks == 0);
    std::size_t compared = 0, differing = 0;
    for (int l = 0; l < n_layers(); ++l) {
        for (std::size_t ci = 0; ci < n_calls(); ++ci) {
            const std::vector<float>& a = zero.out[static_cast<std::size_t>(l)][ci];
            const std::vector<float>& b = cold.out[static_cast<std::size_t>(l)][ci];
            REQUIRE(a.size() == b.size());
            ++compared;
            const bool same = std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
            differing += same ? 0 : 1;
            CHECK_MESSAGE(
                same,
                "layer ",
                l,
                " ",
                calls()[static_cast<std::size_t>(l)][ci].what,
                ": budget 0 differs from all Cold");
        }
    }
    std::clog << "qwen4_moe_mini budget 0: " << compared - differing << " of " << compared
              << " calls bit-identical to all Cold (bound: all)\n";
}

// The device opens before the first `device` case's timer starts (doctest starts it after every listener's
// test_case_start; priority 0 comes before TestTimes' write snapshot), so no case's time holds the open. Not at the
// run's start: suite `host` (ctest host_qwen4_moe_profile) runs without the device lock. -ltc runs no case.
struct OpenDeviceBeforeFirstDeviceCase : doctest::IReporter {
    bool tried = false;
    explicit OpenDeviceBeforeFirstDeviceCase(const doctest::ContextOptions&) {}
    void report_query(const doctest::QueryData&) override {}
    void test_run_start() override {}
    void test_run_end(const doctest::TestRunStats&) override {}
    void test_case_start(const doctest::TestCaseData& in) override {
        if (tried || std::strcmp(in.m_test_suite, "device") != 0) {
            return;
        }
        tried = true;
        const auto t0 = std::chrono::steady_clock::now();
        try {
            (void)ttiom::test::dense::device();
        } catch (const std::exception& e) {  // the case's own device() call fails with it
            std::clog << "qwen4_moe_mini: device open failed: " << e.what() << "\n";
            return;
        }
        std::clog << "qwen4_moe_mini: device open "
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << " s\n";
    }
    void test_case_reenter(const doctest::TestCaseData&) override {}
    void test_case_end(const doctest::CurrentTestCaseStats&) override {}
    void test_case_exception(const doctest::TestCaseException&) override {}
    void subcase_start(const doctest::SubcaseSignature&) override {}
    void subcase_end() override {}
    void log_assert(const doctest::AssertData&) override {}
    void log_message(const doctest::MessageData&) override {}
    void test_case_skipped(const doctest::TestCaseData&) override {}
};

DOCTEST_REGISTER_LISTENER("ttiom_qwen4_moe_mini_open", 0, OpenDeviceBeforeFirstDeviceCase);

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("write_uniform_profile: 4 x 4 at k 2 and 40 x 256 at k 8, every count equal, < 1 MiB") {
        const ttiom::test::TempDir tmp;
        for (const auto [layers, experts, k] : {std::tuple{4, 4, 2}, std::tuple{40, 256, 8}}) {
            CAPTURE(layers);
            const std::filesystem::path p =
                moe::write_uniform_profile(tmp.path("MINI-" + std::to_string(layers) + ".profile"), layers, experts, k);
            const auto bytes = std::filesystem::file_size(p);
            std::clog << "write_uniform_profile " << layers << " x " << experts << " at k " << k << ": " << bytes
                      << " B (bound 1 MiB)\n";
            CHECK(bytes < (std::uintmax_t{1} << 20U));
            const placement::UsageProfile u =
                placement::UsageProfile::load({.shipped = p, .read_only = true, .shipped_only = true});
            CHECK(u.layers() == layers);
            CHECK(u.experts() == experts);
            CHECK(u.k() == static_cast<std::uint32_t>(k));
            for (int l = 0; l < layers; ++l) {
                const auto counts = u.counts(static_cast<std::uint16_t>(l));
                REQUIRE(counts.size() == static_cast<std::size_t>(experts));
                CHECK(std::all_of(counts.begin(), counts.end(), [](std::uint64_t c) { return c == 1; }));
            }
        }
        CHECK_THROWS_AS(moe::write_uniform_profile(tmp.path("MINI-bad.profile"), 4, 4, 5), std::invalid_argument);
    }

    // Regression: pack_dims read k from the Coded Pack's ttiom-coded.config.inference, which only DeepSeek's has.
    TEST_CASE("pack_dims: the mini Coded Pack's layers and experts, k from the MoeShape") {
        check_shape();
        const ttiom::placement::TraceDims d = ttiom::moe::pack_dims(mini_dir().coded_pack(), mini_shape());
        CHECK(d.layers == 4);
        CHECK(d.experts == 4);
        CHECK(d.picks == 2);
    }

    TEST_CASE("the kit on the mini directory loads the uniform profile as profile.shipped") {
        check_shape();
        auto k = kit({});
        CHECK(k->profile().layers() == 4);
        CHECK(k->profile().experts() == 4);
        CHECK(k->profile().k() == 2);
        for (int l = 0; l < 4; ++l) {
            const auto counts = k->profile().counts(static_cast<std::uint16_t>(l));
            CHECK(std::all_of(counts.begin(), counts.end(), [](std::uint64_t c) { return c == 1; }));
        }
        CHECK(k->form().kind() == ttiom::host::FormKind::mxfp4);
        CHECK(k->form().slots_hold_coded_form());
        CHECK(k->device_form().pack == &mini_dir().coded_pack());
        auto b = kit({}, FormKind::bfp8_b);
        CHECK(b->form().kind() == FormKind::bfp8_b);
        CHECK(b->form().slots_hold_coded_form());
        CHECK(b->device_form().pack == &mini_dir().coded_pack_bfp8());
    }

    TEST_CASE("the kit refuses a shape other than the Coded Pack's, and forced_placement other dims") {
        ttiom::moe::MoeShape wrong = mini_shape();
        wrong.experts = 8;
        moe::MoeStepOptions o;
        o.placement.profile.shipped = mini_profile();
        CHECK_THROWS_AS(
            (void)moe::make_moe_step(mini_dir(), {.shape = wrong, .kind = ttiom::host::FormKind::mxfp4}, o),
            std::logic_error);
        CHECK_THROWS_AS(moe::forced_placement(mini_shape(), std::vector<std::vector<int>>(5)), std::invalid_argument);
        CHECK_THROWS_AS(moe::forced_placement(mini_shape(), every_layer({4})), std::invalid_argument);
        const placement::CardPlacement p = moe::forced_placement(mini_shape(), every_layer({3, 0}));
        CHECK(p.slots == std::vector<std::uint16_t>(4, 2));
        CHECK(p.loads.size() == 8);
    }
}

TEST_SUITE("device") {
    // The file's first device case: it pays the first runs of the Hot and Cold kernels and the emulation, not the
    // device open (OpenDeviceBeforeFirstDeviceCase). 0.33-0.34 s, the open 0.53-0.55 s beside it (load 0.9-1.0, io
    // full avg60 6-7, 2026-12-12); with the open inside 0.86-1.04 s there, and 10.7 s at load 10-14, io full avg60
    // 8-23 (007-QWEN4-35B/QWEN-RUNS/QWEN4-MOE-MINI-ALL-HOT-11S-AT-LOAD-14).
    TEST_CASE("all Hot: every expert of every layer Hot; MoeStep against the host sum and the emulation") {
        check_shape();
        (void)direct_calls();
        const std::vector<std::vector<int>> hot = every_layer(all_experts());
        auto hot_ffn = moe::scan_ffn(mini_shape(), kChunk, hot);  // before the placement's prepare()
        const Run r =
            run_placement("all Hot", {.moe = {.forced = moe::forced_placement(mini_shape(), hot)}}, hot_ffn.get());
        CHECK(r.hot_picks == r.picks);
        check_emulation("all Hot", r, kEmuBound, true);
    }

    TEST_CASE("budget 0: no slot; bit for bit equal to all Cold") {
        check_shape();
        (void)direct_calls();
        check_budget_zero(run_all_cold(), FormKind::mxfp4);
    }
}

TEST_SUITE("device") {
    TEST_CASE("mixed: experts 0 and 2 Hot at every layer; against the host sum and the emulation") {
        check_shape();
        (void)direct_calls();
        const std::vector<std::vector<int>> hot = every_layer({0, 2});
        auto hot_ffn = moe::scan_ffn(mini_shape(), kChunk, hot);  // before the placement's prepare()
        const Run r =
            run_placement("mixed", {.moe = {.forced = moe::forced_placement(mini_shape(), hot)}}, hot_ffn.get());
        const double both = static_cast<double>(r.both_rows) / r.prefill_rows;
        std::clog << "qwen4_moe_mini mixed: Hot " << r.hot_picks << " and Cold " << r.picks - r.hot_picks
                  << " picks (bound > 0 each); prefill rows with both " << both << " (bound 0.5), all Hot "
                  << r.hot_only_rows << ", all Cold " << r.cold_only_rows << " (bound > 0 each)\n";
        CHECK(r.hot_picks > 0);
        CHECK(r.hot_picks < r.picks);
        CHECK(both >= 0.5);
        CHECK(r.hot_only_rows > 0);
        CHECK(r.cold_only_rows > 0);
        check_emulation("mixed", r, kEmuBound, true);
    }

    TEST_CASE("all Cold: no Hot slot; against the host sum and the emulation") {
        check_shape();
        (void)direct_calls();
        const Run r = run_all_cold();
        check_emulation("all Cold", r, kEmuColdBound, false);
    }
}

// 007-QWEN4-35B/QWEN-RUNS/8BIT: the same placements at host.form bfp8_b: Hot picks on bfp8_slot_matmul and Cold picks
// on the BFP8_b CPU kernel, both over coded-pack-bfp8.gguf's bytes, against the emulation on that pack's exact decode.
TEST_SUITE("device") {
    TEST_CASE("bfp8_b: all Hot and mixed, against the host sum and the emulation") {
        check_shape();
        (void)direct_calls();
        {
            const std::vector<std::vector<int>> hot = every_layer(all_experts());
            auto hot_ffn = hot_ffn_for(hot, FormKind::bfp8_b);  // before the placement's prepare()
            const Run r = run_placement(
                "bfp8_b all Hot",
                {.moe = {.forced = moe::forced_placement(mini_shape(), hot)}},
                hot_ffn.get(),
                FormKind::bfp8_b);
            CHECK(r.hot_picks == r.picks);
            check_emulation("bfp8_b all Hot", r, kEmuBound, true, FormKind::bfp8_b);
        }
        const std::vector<std::vector<int>> hot = every_layer({0, 2});
        auto hot_ffn = hot_ffn_for(hot, FormKind::bfp8_b);
        const Run r = run_placement(
            "bfp8_b mixed",
            {.moe = {.forced = moe::forced_placement(mini_shape(), hot)}},
            hot_ffn.get(),
            FormKind::bfp8_b);
        CHECK(r.hot_picks > 0);
        CHECK(r.hot_picks < r.picks);
        check_emulation("bfp8_b mixed", r, kEmuBound, true, FormKind::bfp8_b);
    }

    TEST_CASE("bfp8_b: all Cold against the emulation; budget 0 bit for bit equal to all Cold") {
        check_shape();
        (void)direct_calls();
        const Run cold = run_all_cold(FormKind::bfp8_b);
        check_emulation("bfp8_b all Cold", cold, kEmuColdBound, false, FormKind::bfp8_b);
        check_budget_zero(cold, FormKind::bfp8_b);
    }
}
