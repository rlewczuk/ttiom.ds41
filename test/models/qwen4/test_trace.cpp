// SPDX-License-Identifier: Apache-2.0

// TRACE for Qwen: its whole 40-layer program (dense stages real, the production EngramStage, Routed Experts zeroed)
// traced on LayerStack at 1 Session, on the support's FullStack: the 81 captures of open and their total, the hook
// calls during open and by step kind, replay = eager, no allocation in a step and the chunks' graph peaks. Expected
// calls come from the segment contents (docs/architecture.md § 6.1) and Qwen's config.json (the Engram layer), never
// from the code under test. Each suite shares one FullStack (context 8,192, chunk 2,048), its cases in file order.

#include <doctest/doctest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "alloc_check.hpp"
#include "dense/memory_report.hpp"
#include "dense/runtime.hpp"
#include "dense/testing.hpp"
#include "dense/trace.hpp"
#include "device_fixture.hpp"
#include "full_stack.hpp"
#include "models/qwen4/dense/kv_io.hpp"
#include "models/qwen4/dense/program.hpp"
#include "models/qwen4/kv_policy.hpp"
#include "qwen4/golden.hpp"
#include "replay_compare.hpp"

namespace {

namespace t = ttiom::test::qwen4;
namespace q = ttiom::models::qwen4;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::SegmentId;
using ttiom::dense::Step;
using ttiom::test::dense::device;
using ttiom::test::dense::read_entry;
using ttiom::test::dense::ReplayEntries;
using ttiom::test::qwen4::HookCall;

constexpr int kLayers = 40;
constexpr int kDecodeRows = 32;
constexpr int kChunk = 2'048;
const std::set<std::string> kDevicePhases{"moe.combine", "moe.hot", "engram.rows"};

// The device phases a segment calls (docs/architecture.md § 6.1): A_L combine of L−1 and the Engram rows at the
// Engram layer (config.json's ple_layer_ids, 1-based); B_L hot; H combine of 39.
std::vector<std::pair<std::string, int>> device_phases(SegmentId id) {
    std::vector<std::pair<std::string, int>> c;
    switch (id.kind) {
        case SegmentId::Kind::A:
            if (id.layer > 0) {
                c.emplace_back("moe.combine", id.layer - 1);
            }
            if (id.layer == t::kEngramLayer) {
                c.emplace_back("engram.rows", id.layer);
            }
            break;
        case SegmentId::Kind::B: c.emplace_back("moe.hot", id.layer); break;
        case SegmentId::Kind::H: c.emplace_back("moe.combine", kLayers - 1); break;
    }
    return c;
}

std::string describe(const std::string& phase, int layer, int R, bool capturing) {
    return phase + " " + std::to_string(layer) + " R " + std::to_string(R) + (capturing ? " capturing" : "");
}
std::string describe(const HookCall& c) { return describe(c.phase, c.layer, c.R, c.capturing); }

// Every segment's device phases at R, in segment_order(40).
std::vector<std::string> step_device_calls(int R, bool capturing) {
    std::vector<std::string> out;
    for (const SegmentId id : ttiom::dense::segment_order(kLayers)) {
        for (const auto& [phase, layer] : device_phases(id)) {
            out.push_back(describe(phase, layer, R, capturing));
        }
    }
    return out;
}

// The suite's stack, what open printed on stdout and the hook calls it made.
struct Shared {
    std::unique_ptr<t::FullStack> full;
    std::string open_out;
    std::vector<HookCall> open_calls;
};

std::unique_ptr<Shared> shared_state;

Shared& shared() {
    if (!shared_state) {
        auto s = std::make_unique<Shared>();
        std::ostringstream out;
        std::streambuf* old = std::cout.rdbuf(out.rdbuf());
        try {
            s->full = std::make_unique<t::FullStack>(t::FullStackOptions{});
        } catch (...) {
            std::cout.rdbuf(old);
            throw;
        }
        std::cout.rdbuf(old);
        s->open_out = out.str();
        std::cout << s->open_out << std::flush;
        s->open_calls = s->full->calls();
        s->full->calls().clear();
        shared_state = std::move(s);
        ttiom::test::dense::before_device_close([] { shared_state.reset(); });  // its traces go before the device
    }
    return *shared_state;
}

// Steps of Session 0 with their tokens kept alive.
struct Sequence {
    std::vector<std::vector<std::int32_t>> tokens;
    std::vector<Step> steps;
    std::int64_t position;

    explicit Sequence(std::int64_t start) : position(start) {}
    void add(Mode mode, int rows, Logits logits) {
        auto& v = tokens.emplace_back();
        for (int r = 0; r < rows; ++r) {
            v.push_back(t::token(0, position + r));
        }
        steps.push_back(Step{.mode = mode, .tokens = {}, .start_pos = position, .logits = logits});
        position += rows;
    }
    std::span<const Step> view() {
        for (std::size_t i = 0; i < steps.size(); ++i) {
            steps[i].tokens = tokens[i];
        }
        return steps;
    }
};

// Qwen's 32-row role buffers and Session 0's rows and point.
ttiom::test::dense::ReplayProbe probe(t::FullStack& full) {
    return {.after_rows32 = [&full] {
        q::Buffers& b = dynamic_cast<q::Program&>(ttiom::dense::detail::program(full.stack(), kDecodeRows)).buffers();
        ReplayEntries out;
        for (const auto& [name, tensor] : {
                 std::pair<const char*, const ttnn::Tensor*>{"e0", &b.e0},
                 {"streams", &b.streams},
                 {"attn_x", &b.attn_x},
                 {"attn_x32", &b.attn_x32},
                 {"attn_post", &b.attn_post},
                 {"ffn_post", &b.ffn_post},
                 {"attn_y", &b.attn_y},
                 {"mid", &b.mid},
                 {"ffn_x", &b.ffn_x},
                 {"ffn_x32", &b.ffn_x32},
                 {"routed", &b.routed},
                 {"ffn_y", &b.ffn_y},
                 {"shared_y", &b.shared_y},
                 {"staging", &b.staging},
             }) {
            out.push_back(read_entry(name, *tensor));
        }
        t::SessionBytes s = t::session_bytes(full.stack(), 0);
        out.push_back({.name = "session 0 rows", .bytes = std::move(s.rows), .element_bytes = 0});
        out.push_back({.name = "session 0 point", .bytes = std::move(s.point), .element_bytes = 0});
        return out;
    }};
}

// Session 0 reset, its rows [0, context_length) and point zeroed.
void zero_session(t::FullStack& full) {
    const q::Qwen4KvPolicy policy(full.recipe().session_state().kv_io().format());
    const std::int64_t end = full.config().context_length;
    full.reset(0);
    full.stack().write_rows(0, 0, end, std::vector<std::byte>(policy.rows_bytes(0, end)));
    // At R 32: a restore at 0 is a reset, which writes no part.
    full.stack().restore(0, 32, std::vector<std::byte>(policy.point_bytes(32)));
    full.reset(0);
}

// The same device state before each run: the bytes a step leaves past its rows (the rest of the last 32-row group,
// the QSA tail rows past R mod 4) and the 32-row shape's scratch rows that only padding rows read (a decode's rows
// 1-31 follow what the last step of up to 32 rows left there) would otherwise hold the other run's. Session 0 zeroed,
// a full 32-row step to set the scratch, zeroed again; the hook calls cleared.
void clear_session(t::FullStack& full) {
    zero_session(full);
    std::vector<std::int32_t> tokens;
    for (int r = 0; r < kDecodeRows; ++r) {
        tokens.push_back(t::token(1, r));
    }
    full.stack().run(Step{.mode = Mode::Prefill, .tokens = tokens, .start_pos = 0, .logits = Logits::Last});
    zero_session(full);
    full.calls().clear();
}

// Replay = eager over `steps` from position 0 (Session 0 cleared and its Engram history reset before each run's first
// step). With `calls`, each step's device-phase calls by (replay, step), and every hook call after open is CHECKed not
// capturing.
void check_replay(
    Shared& s, std::span<const Step> steps, std::map<std::pair<bool, std::size_t>, std::vector<std::string>>* calls) {
    s.full->calls().clear();
    const auto before = [&s](bool, std::size_t i) {
        if (i == 0) {
            clear_session(*s.full);
        }
    };
    const auto after = [&s, calls](bool replay, std::size_t i) {
        for (const HookCall& c : s.full->calls()) {
            CAPTURE(describe(c));
            CHECK_FALSE(c.capturing);
            if (calls != nullptr && kDevicePhases.contains(c.phase)) {
                (*calls)[{replay, i}].push_back(describe(c));
            }
        }
        s.full->calls().clear();
    };
    for (const auto& m :
         ttiom::test::dense::compare_replay(s.full->stack(), steps, probe(*s.full), nullptr, after, before)) {
        INFO("step " << m.step << ", " << m.name);
        FAIL_CHECK("replayed differs from eager at " << m.where);
    }
}

std::function<void()> run_step(Shared& s, const Step& step) {
    return [&s, &step] {
        s.full->stack().run(step);
        if (step.logits != Logits::None) {
            (void)s.full->stack().logits();
        }
    };
}

}  // namespace

TEST_SUITE("fast") {
    // Carries the 40-layer open (≈ 5 s quiet: the dense weights' upload, the Engram File, 3 × 81 segment runs and
    // the 81 captures), which every later case reuses.
    TEST_CASE("Capture: open captures 81 segments, each > 0 bytes, within the trace region, and prints one line") {
        Shared& s = shared();
        const ttiom::dense::TraceStats& stats = s.full->traces();
        stats.print(std::cout);
        REQUIRE(stats.bytes.size() == 81);
        const auto order = ttiom::dense::segment_order(kLayers);
        for (std::size_t i = 0; i < order.size(); ++i) {
            CAPTURE(ttiom::dense::name(stats.bytes[i].first));
            CHECK(ttiom::dense::name(stats.bytes[i].first) == ttiom::dense::name(order[i]));
            CHECK(stats.bytes[i].second > 0);
        }
        CHECK(stats.total_bytes == device().get_trace_buffers_size());
        CHECK(stats.region_bytes == ttiom::dense::trace_region_bytes(device()));
        CHECK(stats.total_bytes <= stats.region_bytes);
        const std::string prefix = "qwen4 full stack: sessions 1, context 8192, chunk 2048, sweep 0, open ";
        const auto at = s.open_out.find(prefix);
        REQUIRE(at != std::string::npos);
        CHECK(s.open_out.find("qwen4 full stack:", at + 1) == std::string::npos);
        const std::string line = s.open_out.substr(at, s.open_out.find('\n', at) - at);
        CAPTURE(line);
        CHECK(line.find(" s; dense traces: 81 segments, total ") != std::string::npos);
        CHECK(line.find(", largest ") != std::string::npos);
    }

    // Every segment eagerly at the chunk shape, then at 32, then every segment capturing at 32 (docs/architecture.md
    // § 4.3 item 5); no host phase during open.
    TEST_CASE("Hooks during open: the prepares, every segment's device phases eagerly, then capturing; no host phase") {
        Shared& s = shared();
        std::vector<std::string> expected{"engram.prepare -1 R 0", "moe.prepare -1 R 0"};
        for (const auto [R, capture] : {std::pair{kChunk, false}, {kDecodeRows, false}, {kDecodeRows, true}}) {
            for (std::string& c : step_device_calls(R, capture)) {
                expected.push_back(std::move(c));
            }
        }
        std::vector<std::string> calls;
        calls.reserve(s.open_calls.size());
        for (const HookCall& c : s.open_calls) {
            calls.push_back(describe(c));
        }
        CHECK(calls == expected);
    }

    TEST_CASE("Replay = eager over Prefill 20, 3 decodes, Score 16 and a decode; device phases by step kind") {
        Shared& s = shared();
        Sequence seq(0);
        seq.add(Mode::Prefill, 20, Logits::Last);
        for (int i = 0; i < 3; ++i) {
            seq.add(Mode::Decode, 1, Logits::Last);
        }
        seq.add(Mode::Score, 16, Logits::All);
        seq.add(Mode::Decode, 1, Logits::Last);
        const auto steps = seq.view();
        std::map<std::pair<bool, std::size_t>, std::vector<std::string>> calls;
        check_replay(s, steps, &calls);
        const std::vector<std::string> eager = step_device_calls(kDecodeRows, false);
        for (std::size_t i = 0; i < steps.size(); ++i) {
            CAPTURE(i);
            CHECK(calls[{false, i}] == eager);
            CHECK(calls[{true, i}].empty());
        }
    }

    TEST_CASE("No allocation in a traced Decode step; its graph peak allocates no buffer") {
        Shared& s = shared();
        Sequence seq(s.full->stack().position(0));
        for (int i = 0; i < 3; ++i) {
            seq.add(Mode::Decode, 1, Logits::Last);  // warm-up, expect_no_allocation, graph_peak
        }
        const auto steps = seq.view();
        run_step(s, steps[0])();
        ttiom::test::dense::expect_no_allocation(device(), run_step(s, steps[1]));
        const auto peak = ttiom::test::dense::graph_peak(device(), run_step(s, steps[2]));
        std::cout << "graph peak, decode: " << peak.buffer_allocations << " buffer allocations, dram peak "
                  << peak.dram_peak_bytes << " B, dram allocated " << peak.dram_allocated_bytes << " B, l1 peak "
                  << peak.l1_peak_bytes << " B\n";
        CHECK(peak.buffer_allocations == 0);
    }
}

TEST_SUITE("long") {
    TEST_CASE("Replay = eager over a 2,048-row chunk, a 100-row chunk, 3 decodes and Score 16") {
        Shared& s = shared();
        Sequence seq(0);
        seq.add(Mode::Prefill, kChunk, Logits::Last);
        seq.add(Mode::Prefill, 100, Logits::Last);
        for (int i = 0; i < 3; ++i) {
            seq.add(Mode::Decode, 1, Logits::Last);
        }
        seq.add(Mode::Score, 16, Logits::All);
        check_replay(s, seq.view(), nullptr);
    }

    TEST_CASE("No allocation in a Score Window; the chunks' graph peaks within the transient reserve") {
        Shared& s = shared();
        Sequence seq(s.full->stack().position(0));
        seq.add(Mode::Score, 16, Logits::All);  // warm-up
        seq.add(Mode::Score, 16, Logits::All);  // expect_no_allocation
        seq.add(Mode::Prefill, kChunk, Logits::Last);
        seq.add(Mode::Prefill, 100, Logits::Last);
        const auto steps = seq.view();
        run_step(s, steps[0])();
        ttiom::test::dense::expect_no_allocation(device(), run_step(s, steps[1]));
        const std::array<const char*, 2> names{"2048-row chunk", "100-row chunk"};
        for (std::size_t i = 2; i < 4; ++i) {
            CAPTURE(names[i - 2]);
            const auto peak = ttiom::test::dense::graph_peak(device(), run_step(s, steps[i]));
            std::cout << "graph peak, " << names[i - 2] << ": " << peak.buffer_allocations
                      << " buffer allocations, dram peak " << peak.dram_peak_bytes << " B, dram allocated "
                      << peak.dram_allocated_bytes << " B, l1 peak " << peak.l1_peak_bytes << " B\n";
            // max(600, R/8 + 88) MiB at R 2,048 (docs/architecture.md § 4.4)
            CHECK(peak.dram_peak_bytes < 629'145'600LL);
        }
    }
}
