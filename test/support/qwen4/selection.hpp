// SPDX-License-Identifier: Apache-2.0
//
// The Qwen golden selections qwen4-fast and qwen4-full: descriptors of what QWEN-STACK's tests run (sets, modes,
// layers, step schedules, the state they start from); nothing is run here. Include as "qwen4/selection.hpp".

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "qwen4/ceiling_report.hpp"

namespace ttiom::test::qwen4 {

// Step shapes: a prefill chunk (chunk_tokens rows), Prefill of 32 rows, Score of 16, Decode of 1.
enum class Shape : std::uint8_t { Chunk, Rows32, Score16, Decode };

// Positions [begin, end) run in steps of one shape.
struct Segment {
    Shape shape;
    std::int64_t begin, end;
};
struct PlannedStep {
    Shape shape;
    std::int64_t start, rows;
};
// from_state 0 starts a fresh Session; R > 0 restores state/{R} and the kv rows [0, R). The segments are contiguous
// from from_state to the set's end; every position they run is compared.
struct Schedule {
    std::int64_t from_state;
    std::vector<Segment> segments;
    std::vector<PlannedStep> steps(int chunk_tokens = 2048) const;
    // The shape of the segment holding `pos`; throws std::out_of_range outside [from_state, segments.back().end).
    Shape shape_at(std::int64_t pos) const;
};
// One golden set in one mode. A per-layer run compares in/out and every point the set holds at its layers; a free
// run compares the logits on the set's logits_rows and decode steps.
struct Run {
    std::string set;
    Mode mode;
    std::vector<int> layers;
    std::vector<Schedule> schedules;
};
// label: the ctest label of the tests that run it.
struct Selection {
    std::string name, label;
    std::vector<Run> runs;
};

const Selection& qwen4_fast();
const Selection& qwen4_full();
// "qwen4-fast" or "qwen4-full"; throws std::runtime_error otherwise.
const Selection& selection(std::string_view name);

}  // namespace ttiom::test::qwen4
