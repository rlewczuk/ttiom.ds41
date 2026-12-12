// SPDX-License-Identifier: Apache-2.0

// dense_stack: STACK's default cases (002-ENGINE/DENSE/STACK spec § Default cases) on the fixture's stack opened at all
// 40 layers with Config{} (context 131,072), every stage real, on the golden set s2 (T 200, D 204). Expected values
// are the golden points and REF's reports (per-layer, forced), the trace contract (replayed = eager, bitwise) and the
// Epic's hook contract; the padding run is compared with its own zero-junk run. The stack opens on stack_weights(),
// which the sessions cases (test_stack_sessions.cpp, after these in file order) open their own stacks on.

#include <doctest/doctest.h>

#include <chrono>
#include <cstdint>
#include <vector>

#include "block_checks.hpp"
#include "models/deepseek/dense/testing.hpp"
#include "device_fixture.hpp"
#include "stack_cases.hpp"

using namespace ttiom::test::dense;
namespace testing = ttiom::models::deepseek::testing;

namespace {

constexpr std::int64_t kChunk = 150;  // the padded chunk of allocation and hooks and padding

[[maybe_unused]] const bool configured = [] {
    configure_blocks({.layers = stack_layers(), .config = ttiom::dense::Config{}, .weights = stack_weights});
    return true;
}();

}  // namespace

TEST_SUITE("stack") {
    // The entry's first open: the upload of stack_weights() (40 layers of dense weights, shared with the sessions
    // cases), the embedding, the chunk warm-up and the 81 captures with every stage real. 15.3 s quiet, 12.1 s of it
    // the upload (load 7.1-5.8, io full avg60 3.5-2.3, 2026-12-12); 43.0 s at load 9-15, io full avg60 1.2-5.9
    // (2026-12-11), 37.9 s of it the upload's Model Directory read (007-QWEN4-35B/QUICKCHECK-DEVICE-325S-AT-LOAD-15).
    // Earlier 243 s at io full avg60 40–48 during a 289 GB write to the Model Directory disk,
    // 004-IQUANTS/QUICKCHECK-SLOW-UNDER-CODED-PACK-IO; the entry's recorded exception at its registration.
    TEST_CASE("STACK: open") {
        const auto start = std::chrono::steady_clock::now();
        StackCase c;
        const std::chrono::duration<double> took = std::chrono::steady_clock::now() - start;
        check_open(*c, took.count());
        CHECK(&testing::weights(c->stack) == stack_weights().get());
    }

    // forced and per-layer at 0 and 20 run in dense_stack_full only (plan.md Decision 10).
    TEST_CASE("STACK: per-layer s2 at 2") {
        StackCase c;
        const Timed t("STACK: per-layer s2 at 2");
        check_per_layer(*c, c->s2, "s2", 2, schedules_of("s2"));
    }

    // From position 0: a Score Window and 8 Decode steps, no chunk (plan.md Decision 10). 30.9 s quiet: each of the 9
    // steps runs once eagerly at 40 layers (~3 s each); the traced run is ms.
    TEST_CASE("STACK: replay = eager") {
        StackCase c;
        const Timed t("STACK: replay = eager");
        check_replay_equals_eager(*c, c->s2, sequence(c->s2.tokens(), 0, 0, 8));
    }

    // The chunk [0,150) that hooks and padding runs too, a Score Window [150,166) and a Decode step at 166. 15.4 s
    // quiet: the eager chunk twice (warm-up, then measured under graph capture).
    TEST_CASE("STACK: allocation") {
        StackCase c;
        const Timed t("STACK: allocation");
        check_allocation(*c, c->s2, sequence(c->s2.tokens(), kChunk, 0, 1));
    }

    // docs/architecture.md § 4.3 item 5 after a prefill chunk with the real stages and the Padding hooks.
    TEST_CASE("STACK: transients") {
        StackCase c;
        const Timed t("STACK: transients");
        c->ref_moe.use(c->s2);
        c->ref_engram.use(c->s2);
        c->stack.run(golden_step(c->s2, ttiom::dense::Mode::Prefill, 0, 200));
        expect_no_buffer_in_transients(device(), c.log(), testing::trace_ids(c->stack));
    }

    // The allocation case's chunk [0,150), Prefill [150,175), Score Window [175,191), Decode at 191: all four kinds.
    // 28.5 s quiet: the four steps eagerly at 40 layers, twice (zero junk, then junk).
    TEST_CASE("STACK: hooks and padding") {
        StackCase c;
        const Timed t("STACK: hooks and padding");
        check_hooks_and_padding(*c, c->s2, sequence(c->s2.tokens(), kChunk, 25, 1));
    }
}
