// SPDX-License-Identifier: Apache-2.0

// Qwen's per-Session device state (docs/MODELS.md § 6.5): one slot per state part, in the Restore Point's order
// (§ 6.6), each filled by its owner in Recipe::load. KV I/O is KV-POLICY's.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

#include "ttiom/dense/session_state.hpp"

namespace ttiom::models::qwen4 {

// One part's device state, sized for the Runtime's sets (the sessions plus the device Tier's).
class StatePart {
public:
    virtual ~StatePart() = default;
    virtual void reset(int session) = 0;  // the Session's empty sequence
    virtual std::size_t bytes_per_session() const = 0;
};

class SessionState final : public dense::SessionState {
public:
    // The parts, null until their owner fills them (Recipe::load), in the Restore Point's order.
    std::unique_ptr<StatePart> gdn;     // 007-QWEN4-35B/QWEN-STACK/GDN: the Recurrent State and the conv state
    std::unique_ptr<StatePart> engram;  // 007-QWEN4-35B/QWEN-STACK/ENGRAM: the conv history
    std::unique_ptr<StatePart> qsa;     // 007-QWEN4-35B/QWEN-STACK/QSA: K/V, pooled keys, index-key tails

    void reset(int session) override;                // each filled part's
    std::size_t bytes_per_session() const override;  // the filled parts' sum
    // begin_call, end_call: nothing (docs/MODELS.md § 6.5 item 3).

    // KV-POLICY's (007-QWEN4-35B/QWEN-STACK/KV-POLICY): each throws std::logic_error naming it.
    void read_rows(int session, std::int64_t first, std::int64_t end, std::span<std::byte> out) override;
    void write_rows(int session, std::int64_t first, std::int64_t end, std::span<const std::byte> in) override;
    void read_point(int session, std::int64_t R, std::span<std::byte> out, std::uint32_t source) override;
    void restore(
        int session,
        std::int64_t R,
        std::int64_t position,
        std::span<const std::byte> point,
        std::uint32_t source) override;

private:
    template <typename F>
    void each(F&& f) const;
};

}  // namespace ttiom::models::qwen4
