// SPDX-License-Identifier: Apache-2.0

#include "models/deepseek/dense/session_state.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>

#include "models/deepseek/dense/kv_io.hpp"
#include "models/deepseek/dense/kv_write.hpp"
#include "models/deepseek/dense/stages/attention/compressor.hpp"

namespace ttiom::models::deepseek {

namespace {

void check_stale(const std::vector<bool>& stale, int session, const char* what) {
    if (stale[static_cast<std::size_t>(session)]) {
        throw std::logic_error(
            std::string("LayerStack::") + what + ": Session " + std::to_string(session) +
            " was written by write_rows; only write_rows, restore or reset may follow");
    }
}

}  // namespace

SessionState::SessionState(ttnn::MeshDevice& device, const dense::LayerTable& layers) :
    device_(device),
    layers_(layers),
    kv_(dense::allocate_kv_state(device, layers, ttnn::DataType::BFLOAT16, &tile_bytes_)),
    stale_(static_cast<std::size_t>(layers.sessions()), false) {}

void SessionState::reset(int session) {
    dense::reset_session_state(kv_, session);
    stale_[static_cast<std::size_t>(session)] = false;
}

void SessionState::write_ring_tables(std::int64_t p, int rows) {
    ring_tables_ = dense::ring_copy_tables(p, rows, layers_.ring_slots());
    dense::write_ring_copy_tables(kv_, ring_tables_);
}

void SessionState::begin_call(int session, std::int64_t position, int rows) {
    if (layers_.sessions() == 1) {
        return;
    }
    write_ring_tables(position, rows);
    dense::copy_into_chunk_ring(layers_, kv_, session);
}

void SessionState::end_call(int session) {
    if (layers_.sessions() == 1) {
        return;
    }
    dense::copy_out_of_chunk_ring(layers_, kv_, session);
    // The first call is capture's at open (Session 0, 0 rows), after the hooks' prepare: the state slice's start is
    // in its program hash, so the other Sessions' slots compile here, and no Session compiles one at its first chunk.
    if (!slots_compiled_) {
        slots_compiled_ = true;
        if (!kv_.compressor_state.empty()) {
            for (int s = 1; s < layers_.sessions(); ++s) {
                dense::attn::state_slot_rows(kv_.compressor_state.begin()->second, dense::state_slot(s));
            }
        }
    }
}

// kv_io's programs compiled at open, so that the first restore pays none (006-CACHE/KV-ROUNDTRIP findings item 7):
// one 1-Block row read and its write-back, and a retile of Session 0's regions, at the Session's reset state. Direct
// kv_io calls, so no Session is marked stale.
void SessionState::warm() {
    const auto start = std::chrono::steady_clock::now();
    const std::int64_t end = std::min<std::int64_t>(512, layers_.context_length() / 2 * 2);
    std::vector<std::byte> rows(dense::kv_io::rows_bytes(layers_, 0, end));
    dense::kv_io::read_rows(layers_, kv_, 0, 0, end, rows);
    dense::kv_io::write_rows(layers_, kv_, 0, 0, end, rows);
    dense::kv_io::retile_region(layers_, kv_, 0);
    tt::tt_metal::distributed::Finish(device_.mesh_command_queue(0));
    const std::chrono::duration<double, std::milli> ms = std::chrono::steady_clock::now() - start;
    std::clog << "dense warm-up: kv_io " << std::lround(ms.count()) << " ms\n";
}

void SessionState::read_rows(int session, std::int64_t first, std::int64_t end, std::span<std::byte> out) {
    check_stale(stale_, session, "read_rows");
    dense::kv_io::read_rows(layers_, kv_, session, first, end, out);
}

void SessionState::write_rows(int session, std::int64_t first, std::int64_t end, std::span<const std::byte> in) {
    dense::kv_io::write_rows(layers_, kv_, session, first, end, in);
    stale_[static_cast<std::size_t>(session)] = true;
}

void SessionState::read_point(int session, std::int64_t R, std::span<std::byte> out, std::uint32_t source) {
    check_stale(stale_, session, "read_point");
    dense::kv_io::read_point(layers_, kv_, session, R, out, static_cast<dense::KvRingSel>(source));
}

// 006-CACHE/KV-IO/KV-DENSE § Restore. Enqueued; the Runtime finishes the queue.
void SessionState::restore(
    int session, std::int64_t R, std::int64_t position, std::span<const std::byte> point, std::uint32_t source) {
    if (!point.empty() && point.size() != dense::kv_io::point_bytes(layers_, R)) {
        throw std::invalid_argument(
            "LayerStack::restore: a point of " + std::to_string(point.size()) + " B, not 0 or " +
            std::to_string(dense::kv_io::point_bytes(layers_, R)) + " B");
    }
    if (R == 0) {
        reset(session);
        return;
    }
    const bool in_place = point.empty();
    if (in_place && source == dense::KvRingSel::chunk && layers_.sessions() > 1) {
        // The chunk ring's positions [R - 128, R) into the own ring of 160: the copy-out of a chunk ending at R, its
        // programs compiled at capture. The extra position R - 128 goes to slot (R + 32) mod 160, which no row reads
        // before position R + 32 rewrites it.
        write_ring_tables(R, 0);
        dense::copy_out_of_chunk_ring(layers_, kv_, session);
    }
    if (!(in_place && R % 2 == 1 && R == position)) {
        dense::reset_session_state(kv_, session);
    }
    if (!in_place) {
        dense::kv_io::write_point(layers_, kv_, session, R, point);
    }
    if (stale_[static_cast<std::size_t>(session)]) {
        dense::kv_io::retile_region(layers_, kv_, session);
        stale_[static_cast<std::size_t>(session)] = false;
    }
}

}  // namespace ttiom::models::deepseek
