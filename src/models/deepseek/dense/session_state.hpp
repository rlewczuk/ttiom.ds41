// SPDX-License-Identifier: Apache-2.0

// DeepSeek's Session state (docs/MODELS.md § 6.5): every Session's KV state (docs/architecture.md § 8.2.2), its KV
// I/O, the chunk-ring copies at several Sessions (§ 8.2.1) and the stale TILE copy of the index keys.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include <ttnn/device.hpp>

#include "models/deepseek/dense/kv_state.hpp"
#include "models/deepseek/dense/layer_table.hpp"
#include "models/deepseek/dense/ring_copy.hpp"
#include "ttiom/dense/session_state.hpp"

namespace ttiom::models::deepseek {

class SessionState final : public dense::SessionState {
public:
    // Allocates every Session's KV state on the device (allocate_kv_state, bf16 KV); `layers` outlives the state.
    SessionState(ttnn::MeshDevice&, const dense::LayerTable& layers);
    SessionState(const SessionState&) = delete;
    SessionState& operator=(const SessionState&) = delete;

    void reset(int session) override;
    // At sessions > 1 the call's window KV moves into the chunk ring and back; the call's Session is the one
    // Program::tables writes relative to (its chunk Session).
    void begin_call(int session, std::int64_t position, int rows) override;
    void end_call(int session) override;
    void warm() override;
    bool stale(int session) const override { return stale_[static_cast<std::size_t>(session)]; }
    std::size_t bytes_per_session() const override { return dense::kv_session_bytes(layers_); }

    void read_rows(int session, std::int64_t first, std::int64_t end, std::span<std::byte> out) override;
    void write_rows(int session, std::int64_t first, std::int64_t end, std::span<const std::byte> in) override;
    // source: a dense::KvRingSel.
    void read_point(int session, std::int64_t R, std::span<std::byte> out, std::uint32_t source) override;
    void restore(
        int session,
        std::int64_t R,
        std::int64_t position,
        std::span<const std::byte> point,
        std::uint32_t source) override;

    dense::KvState& kv() { return kv_; }
    std::size_t tile_bytes() const { return tile_bytes_; }  // the allocator bytes of the index keys' TILE copies

private:
    void write_ring_tables(std::int64_t p, int rows);

    ttnn::MeshDevice& device_;
    const dense::LayerTable& layers_;
    std::size_t tile_bytes_ = 0;  // before kv_: its allocation fills it
    dense::KvState kv_;
    // The last chunk's or in-place restore's tables at sessions > 1, kept alive for their non-blocking writes.
    dense::RingCopyTables ring_tables_;
    std::vector<bool> stale_;      // per Session: write_rows since its last restore or reset
    bool slots_compiled_ = false;  // the other Sessions' state-slot slices, compiled at capture's end_call
};

}  // namespace ttiom::models::deepseek
