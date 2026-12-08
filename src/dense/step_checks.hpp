// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "ttiom/dense/step.hpp"

// The Runtime's checks and bookkeeping of a Step: what DENSE runs, its shape, its Prefill Sweep chunks and the
// Sessions' positions after it.
namespace ttiom::dense {

// The Sessions run() resets before the step's writes (docs/architecture.md § 8.2.2), in row order: each whose first
// row is at position 0; with empty per-row fields {0} iff start_pos is 0.
std::vector<int> restarted_sessions(const Step&);

// positions[s] after the step: each Session's last row's position + 1, Sessions without rows unchanged; with empty
// per-row fields positions[0] = start_pos + rows.
void advance_positions(const Step&, std::span<std::int64_t> positions);

// One chunk of a Prefill Sweep (docs/architecture.md § 3.2): the sweep's rows first_row .. first_row + rows − 1 as
// the Step of the chunk step that would run them, its spans views of the sweep's.
struct SweepChunk {
    Step step;
    int first_row = 0;
    int rows = 0;
};

// A Step cut into W = ⌈rows / R⌉ chunks of R rows, the last one possibly shorter. Each chunk's Step has the sweep's
// mode and per-row fields over its rows, start_pos its first row's position, and Logits::None but on the last chunk,
// which keeps the sweep's. std::invalid_argument for R < 1.
std::vector<SweepChunk> sweep_chunks(const Step&, int R);

// A step's shape R: 32 when rows <= 32, else chunk_tokens (docs/architecture.md § 3.1).
inline int step_shape(std::int64_t rows, int chunk_tokens) { return rows <= 32 ? 32 : chunk_tokens; }

// Returns step_shape(rows, config.chunk_tokens). positions[s] is Session s's next position; its size must be
// config.sessions. Throws std::invalid_argument for a step DENSE does not run: v1's checks with empty per-row
// fields (at Session 0's position), else the per-row rules of docs/architecture.md § 8.2.4.
int check_step(const Step&, std::span<const std::int64_t> positions, const Config&, int vocab_size);

// One Session at `position`.
inline int check_step(const Step& step, std::int64_t position, const Config& config, int vocab_size) {
    return check_step(step, std::span<const std::int64_t>(&position, 1), config, vocab_size);
}

}  // namespace ttiom::dense
