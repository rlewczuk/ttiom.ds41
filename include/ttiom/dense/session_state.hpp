// SPDX-License-Identifier: Apache-2.0

// A Model's per-Session device state behind the shared LayerStack Runtime (docs/MODELS.md § 6.5). The Runtime keeps
// the Sessions' positions, checks the Session and R, and says when a call starts and ends; the state owns its device
// layout, its KV I/O and what a call or a restore copies.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace ttiom::dense {

// Step Thread only, between steps but for begin_call and end_call. The Runtime has checked `session` against
// [0, sessions) and a restore's R against [0, context_length).
class SessionState {
public:
    virtual ~SessionState() = default;

    // The Session's empty sequence.
    virtual void reset(int session) = 0;
    // Around every call at the chunk shape (a chunk step, a Prefill Sweep, and capture's Session 0 at 0 with 0 rows):
    // begin_call after the call's tables and E0 are written, before its first segment, with the Session's position
    // before the call; end_call after its last segment.
    virtual void begin_call(int /*session*/, std::int64_t /*position*/, int /*rows*/) {}
    virtual void end_call(int /*session*/) {}
    // Once at open, after the Prefill Sweep's store and before the hooks' prepare: compiles what the first KV I/O
    // would, its transients freed before the hooks size their budgets.
    virtual void warm() {}
    // Rows were written (write_rows) since the Session's last restore or reset: the Runtime refuses a step with a row
    // of it (std::logic_error).
    virtual bool stale(int /*session*/) const { return false; }
    // One Session's device bytes (MemoryReport::kv_session).
    virtual std::size_t bytes_per_session() const = 0;

    // KV I/O in the Model's KvPolicy byte layout (docs/MODELS.md § 6.6); std::invalid_argument for rows or a buffer
    // of another size before any copy.
    virtual void read_rows(int session, std::int64_t first, std::int64_t end, std::span<std::byte> out) = 0;
    virtual void write_rows(int session, std::int64_t first, std::int64_t end, std::span<const std::byte> in) = 0;
    // `source`: the KvReachRule's choice of where R's state is held, the Model's own encoding.
    virtual void read_point(int session, std::int64_t R, std::span<std::byte> out, std::uint32_t source) = 0;
    // Resumes the Session at R from the point (point_bytes(R)), or in place from `source` when the point is empty;
    // `position` is the Session's before the restore, and R = 0 is reset. std::invalid_argument for a point of
    // another size before any change.
    virtual void restore(
        int session, std::int64_t R, std::int64_t position, std::span<const std::byte> point, std::uint32_t source) = 0;
};

}  // namespace ttiom::dense
