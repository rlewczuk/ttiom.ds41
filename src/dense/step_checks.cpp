// SPDX-License-Identifier: Apache-2.0

#include "dense/step_checks.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>

namespace ttiom::dense {

namespace {

[[noreturn]] void step_fail(const std::string& what) { throw std::invalid_argument("step: " + what); }

const char* mode_name(Mode mode) {
    switch (mode) {
        case Mode::Decode: return "decode";
        case Mode::Prefill: return "prefill";
        case Mode::Score: return "score";
    }
    return "?";
}

// v1's step: every row Session 0, at start_pos + i, in the step's mode.
void check_uniform_step(const Step& step, std::int64_t position, const Config& config) {
    const auto rows = static_cast<std::int64_t>(step.tokens.size());
    switch (step.mode) {
        case Mode::Decode:
            if (rows != 1) {
                step_fail("a decode step has 1 row, not " + std::to_string(rows));
            }
            break;
        case Mode::Score:
            if (rows > 16) {
                step_fail("a score window has at most 16 rows, not " + std::to_string(rows));
            }
            break;
        case Mode::Prefill:
            if (rows > sweep_rows(config)) {
                step_fail(
                    std::to_string(rows) + " rows exceed " +
                    (sweep_rows(config) > config.chunk_tokens ? "sweep_tokens" : "chunk_tokens"));
            }
            break;
    }
    if (step.start_pos != 0 && step.start_pos != position) {
        step_fail("start_pos " + std::to_string(step.start_pos) + " is neither 0 nor " + std::to_string(position));
    }
    if (step.start_pos + rows > config.context_length) {
        step_fail("rows past context_length");
    }
}

// The per-row rules 1-7 of docs/architecture.md § 8.2.4, in one pass over the rows and without allocation.
void check_row_step(const Step& step, std::span<const std::int64_t> session_positions, const Config& config) {
    const std::size_t rows = step.tokens.size();
    // Rule 1.
    if (step.sessions.size() != rows || step.positions.size() != rows || step.modes.size() != rows) {
        step_fail(
            "per-row fields sessions, positions and modes need " + std::to_string(rows) + " entries each, not " +
            std::to_string(step.sessions.size()) + ", " + std::to_string(step.positions.size()) + " and " +
            std::to_string(step.modes.size()));
    }
    if (!step.logit_rows.empty() && step.logit_rows.size() != rows) {
        step_fail(
            "per-row field logit_rows needs 0 or " + std::to_string(rows) + " entries, not " +
            std::to_string(step.logit_rows.size()));
    }
    for (std::uint8_t marked : step.logit_rows) {
        if (marked > 1) {
            step_fail("logit_rows entry " + std::to_string(marked) + " is neither 0 nor 1");
        }
    }

    std::array<std::int64_t, kMaxSessions> count{};
    std::array<std::size_t, kMaxSessions> last_row{};
    std::array<std::int64_t, kMaxSessions> last_pos{};
    std::array<Mode, kMaxSessions> mode{};
    int sessions = 0;
    for (std::size_t i = 0; i < rows; ++i) {
        const int s = step.sessions[i];
        const std::int64_t p = step.positions[i];
        const Mode m = step.modes[i];
        const auto row = [i] { return "row " + std::to_string(i); };  // built on failure only
        // Rule 2.
        if (s < 0 || s >= config.sessions) {
            step_fail(
                row() + "'s session " + std::to_string(s) + " is outside [0, " + std::to_string(config.sessions) + ")");
        }
        const auto u = static_cast<std::size_t>(s);
        // Rules 3 and 4 (the mode).
        if (count[u] == 0) {
            ++sessions;
            if (p != session_positions[u] && p != 0) {
                step_fail(
                    "session " + std::to_string(s) + " starts at " + std::to_string(p) + ", neither its position " +
                    std::to_string(session_positions[u]) + " nor 0");
            }
            mode[u] = m;
        } else {
            if (last_row[u] + 1 != i) {
                step_fail("session " + std::to_string(s) + "'s rows are not contiguous at " + row());
            }
            if (p != last_pos[u] + 1) {
                step_fail("session " + std::to_string(s) + "'s positions are not consecutive at " + row());
            }
            if (m != mode[u]) {
                step_fail(
                    "session " + std::to_string(s) + " has two modes, " + mode_name(mode[u]) + " and " + mode_name(m));
            }
        }
        // Rule 6.
        if (p < 0 || p + 1 > config.context_length) {
            step_fail(row() + " at position " + std::to_string(p) + " is past context_length");
        }
        ++count[u];
        last_row[u] = i;
        last_pos[u] = p;
    }
    // Rule 4 (the row counts).
    for (std::size_t s = 0; s < static_cast<std::size_t>(config.sessions); ++s) {
        const auto session = [s] { return "session " + std::to_string(s); };
        if (count[s] == 0) {
            continue;
        }
        if (mode[s] == Mode::Decode && count[s] != 1) {
            step_fail(session() + ": a decode part has 1 row, not " + std::to_string(count[s]));
        }
        if (mode[s] == Mode::Score && count[s] > 16) {
            step_fail(session() + ": a score window has at most 16 rows, not " + std::to_string(count[s]));
        }
        const std::int64_t prefill_max = sessions > 1 ? 32 : sweep_rows(config);
        if (mode[s] == Mode::Prefill && count[s] > prefill_max) {
            step_fail(
                session() + ": a prefill of " + std::to_string(count[s]) + " rows exceeds " +
                std::to_string(prefill_max));
        }
    }
    // Rule 5.
    if (rows > 32 && sessions > 1) {
        step_fail("more than 32 rows need one Session, not " + std::to_string(sessions));
    }
    // Rule 7.
    if (!step.logit_rows.empty() && step.logits != Logits::All) {
        step_fail("logit_rows need Logits::All");
    }
    if (step.logits == Logits::Last && sessions > 1) {
        step_fail("Logits::Last needs one Session, not " + std::to_string(sessions));
    }
    if (step.start_pos != step.positions[0]) {
        step_fail(
            "start_pos " + std::to_string(step.start_pos) + " is not row 0's position " +
            std::to_string(step.positions[0]));
    }
    if (step.mode != step.modes[0]) {
        step_fail(std::string("mode ") + mode_name(step.mode) + " is not row 0's mode " + mode_name(step.modes[0]));
    }
}

}  // namespace

int check_step(const Step& step, std::span<const std::int64_t> positions, const Config& config, int vocab_size) {
    if (config.sessions < 1 || config.sessions > kMaxSessions ||
        positions.size() != static_cast<std::size_t>(config.sessions)) {
        step_fail(
            std::to_string(positions.size()) + " Session positions for " + std::to_string(config.sessions) +
            " sessions");
    }
    const auto rows = static_cast<std::int64_t>(step.tokens.size());
    if (rows < 1) {
        step_fail("no rows");
    }
    if (step.sessions.empty() && step.positions.empty() && step.modes.empty() && step.logit_rows.empty()) {
        check_uniform_step(step, positions[0], config);
    } else {
        check_row_step(step, positions, config);
    }
    for (std::int32_t token : step.tokens) {
        if (token < 0 || token >= vocab_size) {
            step_fail("token " + std::to_string(token) + " outside the vocabulary");
        }
    }
    const int R = step_shape(rows, config.chunk_tokens);
    if (step.logits == Logits::All && R != 32) {
        step_fail("Logits::All needs the 32-row shape");
    }
    if (step.full_from != 0) {  // prefill.layer_skip's variant (a): a whole chunk before the prompt's tail
        const auto fail = [&](const std::string& why) {
            step_fail("full_from " + std::to_string(step.full_from) + " of " + std::to_string(rows) + " rows: " + why);
        };
        if (step.full_from != static_cast<std::size_t>(rows)) {
            fail("0 or the step's rows");
        }
        if (!config.layer_skip) {
            fail("needs Config::layer_skip");
        }
        const bool prefill =
            step.modes.empty()
                ? step.mode == Mode::Prefill
                : std::all_of(step.modes.begin(), step.modes.end(), [](Mode m) { return m == Mode::Prefill; });
        if (!prefill) {
            fail("needs Prefill rows only");
        }
        if (step.logits != Logits::None) {
            fail("needs Logits::None");
        }
        if (R == 32) {
            fail("needs a chunk step (over 32 rows)");
        }
        if (rows > R) {
            fail("not in a Prefill Sweep");
        }
    }
    return R;
}

std::vector<SweepChunk> sweep_chunks(const Step& step, int R) {
    if (R < 1) {
        throw std::invalid_argument("sweep_chunks: R must be at least 1");
    }
    const auto n = static_cast<int>(step.tokens.size());
    const auto sub = [](auto span, int first, int rows) {
        return span.empty() ? span : span.subspan(static_cast<std::size_t>(first), static_cast<std::size_t>(rows));
    };
    std::vector<SweepChunk> out;
    for (int first = 0; first < n; first += R) {
        const int rows = std::min(R, n - first);
        const bool last = first + rows == n;
        out.push_back(SweepChunk{
            .step =
                Step{
                    .mode = step.modes.empty() ? step.mode : step.modes[static_cast<std::size_t>(first)],
                    .tokens = sub(step.tokens, first, rows),
                    .start_pos = step.positions.empty() ? step.start_pos + first
                                                        : step.positions[static_cast<std::size_t>(first)],
                    .logits = last ? step.logits : Logits::None,
                    .sessions = sub(step.sessions, first, rows),
                    .positions = sub(step.positions, first, rows),
                    .modes = sub(step.modes, first, rows),
                    .logit_rows = sub(step.logit_rows, first, rows)},
            .first_row = first,
            .rows = rows});
    }
    return out;
}

std::vector<int> restarted_sessions(const Step& step) {
    if (step.sessions.empty()) {
        return step.start_pos == 0 ? std::vector<int>{0} : std::vector<int>{};
    }
    std::vector<int> out;
    std::vector<bool> seen;
    for (std::size_t i = 0; i < step.tokens.size(); ++i) {
        const auto s = static_cast<std::size_t>(step.sessions[i]);
        if (s >= seen.size()) {
            seen.resize(s + 1, false);
        }
        if (!seen[s]) {
            seen[s] = true;
            if (step.positions[i] == 0) {
                out.push_back(static_cast<int>(s));
            }
        }
    }
    return out;
}

void advance_positions(const Step& step, std::span<std::int64_t> positions) {
    if (step.sessions.empty()) {
        positions[0] = step.start_pos + static_cast<std::int64_t>(step.tokens.size());
        return;
    }
    for (std::size_t i = 0; i < step.tokens.size(); ++i) {
        positions[static_cast<std::size_t>(step.sessions[i])] = step.positions[i] + 1;
    }
}

}  // namespace ttiom::dense
