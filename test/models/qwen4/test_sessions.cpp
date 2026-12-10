// SPDX-License-Identifier: Apache-2.0

// SESSIONS for Qwen: its whole 40-layer program (dense stages real, the production EngramStage, Routed Experts zeroed)
// on LayerStack at 4 and 32 Sessions, on the support's FullStack (test/models/deepseek/test_stack_sessions.cpp's form).
// Suite case1 (4 Sessions): a plan of mixed steps traced = eager (role buffers, logits, every Session's rows and
// point), each Session the same bits as its run alone in slot 3 − s (docs/architecture.md § 8.2.7 row 4, § 11.4), and
// a Session that holds state unchanged by a 32-row step and a chunk of other Sessions. Suite case2 (32 Sessions): the
// 81 captures within the trace region and no allocation inside a step (§ 4.3). Expected values come from the same
// Session run alone, never from the multi-Session run. Each suite shares one FullStack (context 4,096, chunk 2,048).

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <format>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "alloc_check.hpp"
#include "dense/step_checks.hpp"
#include "dense/trace.hpp"
#include "device_fixture.hpp"
#include "full_stack.hpp"
#include "models/qwen4/dense/args.hpp"
#include "real_config.hpp"
#include "replay_compare.hpp"
#include "session_plan.hpp"

namespace {

namespace t = ttiom::test::qwen4;
using ttiom::dense::Config;
using ttiom::dense::LayerStack;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::Step;
using namespace ttiom::test::dense;  // NOLINT(google-build-using-namespace)

constexpr std::int64_t kContext = 4'096;
constexpr int kChunkTokens = 2'048;

int vocab() {
    static const int v = ttiom::models::qwen4::Qwen4Args::parse(t::kConfigJson).vocab_size;
    return v;
}

Config config(int sessions) {
    return Config{.context_length = kContext, .chunk_tokens = kChunkTokens, .sessions = sessions};
}

// DeepSeek's case 1 plan (test_stack_sessions.cpp) M1-M5 with reset(0), plus M6: a 32-row step of Sessions 0, 1 and
// 3 while Session 2 holds 1,118 positions.
Plan case1_plan(TokenFn tokens) {
    Plan p(std::move(tokens));
    p.step({{0, Mode::Prefill, 0, 20}, {1, Mode::Prefill, 0, 12}}, Logits::All);  // M1
    p.step(
        {{0, Mode::Decode, 20, 1}, {1, Mode::Score, 12, 16}, {2, Mode::Prefill, 0, 15, false}},
        Logits::All);                                       // M2: Session 2's prompt reads no logits
    p.step({{2, Mode::Prefill, 15, 1'100}}, Logits::Last);  // C: Sessions 0 and 1 idle with state
    p.step(
        {{0, Mode::Decode, 21, 1}, {1, Mode::Decode, 28, 1}, {2, Mode::Decode, 1'115, 1}, {3, Mode::Prefill, 0, 29}},
        Logits::All);  // M3
    p.reset(0);
    p.step(
        {{0, Mode::Prefill, 0, 16, true, 4},
         {1, Mode::Decode, 29, 1},
         {2, Mode::Decode, 1'116, 1},
         {3, Mode::Decode, 29, 1}},
        Logits::All);  // M4: Session 0's restart on stream 4
    p.step(
        {{0, Mode::Decode, 16, 1, true, 4},
         {1, Mode::Decode, 30, 1},
         {2, Mode::Decode, 1'117, 1},
         {3, Mode::Decode, 30, 1}},
        Logits::All);  // M5
    p.step(
        {{0, Mode::Decode, 17, 1, true, 4}, {1, Mode::Score, 31, 16}, {3, Mode::Prefill, 31, 15}},
        Logits::All);  // M6: 32 rows, Session 2 idle with state
    return p;
}
constexpr std::int64_t kCase1End[4] = {18, 47, 1'118, 46};  // each Session's position after M6
constexpr std::int64_t kCase1Logits[4] = {40, 47, 4, 46};   // each Session's logits rows
// The idle checks by step (C: Sessions 0 and 1; M6: Session 2), in each of the two runs.
const std::map<std::size_t, int> kCase1Idle{{2, 2}, {6, 1}};

// DeepSeek's case 2 plan: B1, the mixed step B2, the chunk B3.
Plan case2_plan(TokenFn tokens) {
    Plan p(std::move(tokens));
    p.step({{0, Mode::Prefill, 0, 8}, {7, Mode::Prefill, 0, 8}, {19, Mode::Prefill, 0, 12}}, Logits::All);
    p.step(
        {{0, Mode::Decode, 8, 1}, {7, Mode::Score, 8, 16}, {19, Mode::Prefill, 12, 12}, {31, Mode::Prefill, 0, 3}},
        Logits::All);
    p.step({{19, Mode::Prefill, 24, 500}}, Logits::Last);
    return p;
}

// check_step over the plan's entries, each Session's position tracked as the stack does.
void check_plan(const Plan& plan, int sessions) {
    const Config c = config(sessions);
    std::vector<std::int64_t> positions(static_cast<std::size_t>(sessions), 0);
    const std::vector<Step> steps = plan.steps();
    for (std::size_t i = 0; i < steps.size(); ++i) {
        CAPTURE(i);
        for (const int s : plan.resets_before(i)) {
            positions.at(static_cast<std::size_t>(s)) = 0;
        }
        CHECK_NOTHROW(ttiom::dense::check_step(steps[i], positions, c, vocab()));
        ttiom::dense::advance_positions(steps[i], positions);
    }
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// The suite's stack; its traces go before the device.
std::unique_ptr<t::FullStack> shared_stack;

t::FullStack& shared(int sessions) {
    if (!shared_stack) {
        std::cout << "qwen4_sessions open: " << t::machine_state() << "\n";
        shared_stack =
            std::make_unique<t::FullStack>(t::FullStackOptions{.sessions = sessions, .context_length = kContext});
        before_device_close([] { shared_stack.reset(); });
    }
    REQUIRE(shared_stack->config().sessions == sessions);
    return *shared_stack;
}

// CHECKs a's R, rows and point against b's bitwise, naming the part and its first differing byte.
void expect_equal(const t::SessionBytes& a, const t::SessionBytes& b) {
    REQUIRE(a.R == b.R);
    for (const auto& [name, x, y] : {std::tuple{"rows", &a.rows, &b.rows}, {"point", &a.point, &b.point}}) {
        INFO(name);
        REQUIRE(x->size() == y->size());
        const auto diff = std::mismatch(x->begin(), x->end(), y->begin());
        if (diff.first != x->end()) {
            FAIL_CHECK("differs first at byte " << (diff.first - x->begin()) << " of " << x->size());
        }
    }
}

// What case1's traced = eager pass leaves for the alone runs.
struct Case1Multi {
    Record logits;
    std::vector<t::SessionBytes> state = std::vector<t::SessionBytes>(4);
    bool done = false;
};
Case1Multi& case1_multi() {
    static Case1Multi m;
    return m;
}

}  // namespace

TEST_SUITE("case1") {
    // Host only: the plan, its rows and logits rows, and each alone plan pass check_step at 4 Sessions.
    TEST_CASE("Plan: the plan and its alone plans pass check_step; M6 is 32 rows with Session 2 idle") {
        const Plan plan = case1_plan(t::token);
        check_plan(plan, 4);
        const std::vector<Step> steps = plan.steps();
        REQUIRE(steps.size() == 7);
        CHECK(steps[6].tokens.size() == 32);
        CHECK(std::count(steps[6].sessions.begin(), steps[6].sessions.end(), 2) == 0);
        std::vector<std::int64_t> end(4, 0);
        for (std::size_t i = 0; i < steps.size(); ++i) {
            for (const int s : plan.resets_before(i)) {
                end.at(static_cast<std::size_t>(s)) = 0;
            }
            ttiom::dense::advance_positions(steps[i], end);
        }
        for (int s = 0; s < 4; ++s) {
            CAPTURE(s);
            CHECK(end[static_cast<std::size_t>(s)] == kCase1End[s]);
            CHECK(plan.logit_rows_of(s) == kCase1Logits[s]);
            const Plan alone = plan.alone(s, 3 - s);
            check_plan(alone, 4);
            CHECK(alone.logit_rows_of(3 - s) == kCase1Logits[s]);
        }
    }

    // The 40-layer open at 4 Sessions (the dense weights' upload, the Engram File, the 81 captures).
    TEST_CASE("Open at 4 Sessions: 81 captures within the trace region") {
        t::FullStack& full = shared(4);
        CHECK(full.traces().bytes.size() == 81);
        CHECK(full.traces().total_bytes <= full.traces().region_bytes);
    }

    // Spec (a) and (c): replay = eager over the plan, every Session's rows and point in the probe, the resets before
    // their step; before and after each step, every Session that holds state and has no row in it read and compared.
    TEST_CASE("Traced = eager over the plan; a Session holding state is unchanged by steps without its rows") {
        t::FullStack& full = shared(4);
        LayerStack& stack = full.stack();
        const Plan plan = case1_plan(t::token);
        const std::vector<Step> steps = plan.steps();
        Case1Multi& multi = case1_multi();
        multi = {};
        std::map<std::size_t, t::SessionBytes> idle;
        std::map<std::pair<bool, std::size_t>, int> idle_checks;

        const auto before = [&](bool, std::size_t i) {
            if (i == 0) {
                t::clear_sessions(full);
            }
            for (const int s : plan.resets_before(i)) {
                full.reset(s);
            }
            for (int s = 0; s < 4; ++s) {
                const bool has_rows =
                    std::find(steps[i].sessions.begin(), steps[i].sessions.end(), s) != steps[i].sessions.end();
                if (!has_rows && stack.position(s) > 0) {
                    idle[static_cast<std::size_t>(s)] = t::session_bytes(stack, s);
                }
            }
        };
        const auto after = [&](bool replay, std::size_t i) {
            for (const auto& [s, bytes] : idle) {
                INFO(std::format("{} run, step {}, idle Session {}", replay ? "traced" : "eager", i, s));
                expect_equal(bytes, t::session_bytes(stack, static_cast<int>(s)));
                ++idle_checks[{replay, i}];
            }
            idle.clear();
            full.calls().clear();
            if (!replay) {
                return;
            }
            record_step(stack, plan, i, multi.logits);
            if (i + 1 == steps.size()) {
                for (int s = 0; s < 4; ++s) {
                    CHECK(stack.position(s) == kCase1End[s]);
                    multi.state[static_cast<std::size_t>(s)] = t::session_bytes(stack, s);
                }
            }
        };
        const auto t0 = std::chrono::steady_clock::now();
        const std::vector<ReplayMismatch> mismatches =
            compare_replay(stack, steps, t::replay_probe(full, 4), nullptr, after, before);
        std::cout << std::format("qwen4_sessions eager and traced passes: {:.1f} s\n", seconds_since(t0));
        for (const ReplayMismatch& m : mismatches) {
            INFO(std::format("step {}, {}", m.step, m.name));
            FAIL_CHECK("replayed differs from eager at " << m.where);
        }
        for (const bool replay : {false, true}) {
            for (std::size_t i = 0; i < steps.size(); ++i) {
                CAPTURE(replay);
                CAPTURE(i);
                const auto want = kCase1Idle.find(i);
                CHECK(idle_checks[{replay, i}] == (want == kCase1Idle.end() ? 0 : want->second));
            }
        }
        multi.done = true;
    }

    // Spec (b): Session s alone in slot 3 − s, from zeroed state (zero_session: both slots start as the multi run's
    // clear_sessions left them), its resets through FullStack::reset; its logits rows and its rows and point at its
    // end position the same bits as Session s's in the multi run. Blind spot (as clear_sessions'): a valid row that
    // reads pre-run bytes of its own slot reads zeros in both runs.
    TEST_CASE("Each Session alone in slot 3 - s: its logits rows, rows and point the same bits as in the multi run") {
        t::FullStack& full = shared(4);
        LayerStack& stack = full.stack();
        const Case1Multi& multi = case1_multi();
        REQUIRE(multi.done);
        const Plan plan = case1_plan(t::token);
        const auto t0 = std::chrono::steady_clock::now();
        for (int s = 0; s < 4; ++s) {
            CAPTURE(s);
            const int slot = 3 - s;
            t::zero_session(full, slot);
            const Record alone = run(stack, plan.alone(s, slot), {}, [&full](int x) { full.reset(x); });
            full.calls().clear();
            expect_equal(multi.logits, s, alone, slot);
            CHECK(multi.logits.rows_of(s) == plan.logit_rows_of(s));
            CHECK(alone.rows_of(slot) == plan.logit_rows_of(s));
            CHECK(stack.position(slot) == kCase1End[s]);
            const t::SessionBytes state = t::session_bytes(stack, slot);
            const t::SessionBytes& want = multi.state[static_cast<std::size_t>(s)];
            expect_equal(want, state);
            std::cout << std::format(
                "qwen4_sessions: S{} {} logits rows, {} state bytes compared\n",
                s,
                multi.logits.rows_of(s),
                state.rows.size() + state.point.size());
        }
        std::cout << std::format("qwen4_sessions alone runs: {:.1f} s\n", seconds_since(t0));
    }
}

TEST_SUITE("case2") {
    // The 40-layer open at 32 Sessions: its 81 captures within the trace region, printed; then DeepSeek's case 2 plan
    // once as a warm-up, its four Sessions reset (FullStack::reset: the Engram Lookup's tail too), B1, and B2 and B3
    // under the allocation check and graph_peak.
    TEST_CASE("32 Sessions: the 81 captures fit the trace region, and a step allocates nothing") {
        t::FullStack& full = shared(32);
        LayerStack& stack = full.stack();
        ttnn::MeshDevice& dev = stack.device();
        const ttiom::dense::TraceStats& stats = full.traces();
        std::ostringstream summary;
        stats.print_summary(summary);
        std::cout << std::format(
            "qwen4_sessions32 traces: {} B ({:.1f} MiB); {}\n",
            stats.total_bytes,
            static_cast<double>(stats.total_bytes) / (1 << 20),
            summary.str());
        CHECK(stats.bytes.size() == 81);
        CHECK(stats.total_bytes <= stats.region_bytes);

        const Plan plan = case2_plan(t::token);
        const auto t0 = std::chrono::steady_clock::now();
        (void)run(stack, plan, {}, [&full](int s) { full.reset(s); });  // warm-up
        for (const int s : {0, 7, 19, 31}) {
            full.reset(s);
        }
        full.calls().clear();
        const std::vector<Step> steps = plan.steps();
        const auto step = [&](const Step& s) {
            stack.run(s);
            stack.logits();
        };
        step(steps.at(0));
        for (std::size_t i = 1; i < steps.size(); ++i) {
            const bool chunk = steps[i].tokens.size() > 32;
            const std::string name = chunk ? "B3 chunk" : "B2 mixed";
            CAPTURE(name);
            GraphPeak peak{};
            const auto [before, after] =
                allocation_around(dev, [&] { peak = graph_peak(dev, [&] { step(steps[i]); }); }, name);
            std::cout << std::format(
                "qwen4_sessions32 graph peak, {}: {} buffer allocations, dram peak {} B, l1 peak {} B\n",
                name,
                peak.buffer_allocations,
                peak.dram_peak_bytes,
                peak.l1_peak_bytes);
            CHECK(after.dram == before.dram);
            CHECK(after.l1 == before.l1);
            if (chunk) {
                CHECK(peak.dram_peak_bytes < static_cast<long long>(transient_reserve_bytes));
            } else {
                CHECK(peak.buffer_allocations == 0);
            }
            full.calls().clear();
        }
        std::cout << std::format("qwen4_sessions32 plan runs: {:.1f} s\n", seconds_since(t0));
    }
}
