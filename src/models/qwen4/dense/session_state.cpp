// SPDX-License-Identifier: Apache-2.0

#include "models/qwen4/dense/session_state.hpp"

#include <stdexcept>
#include <string>

#include "models/qwen4/dense/engram_history.hpp"
#include "models/qwen4/dense/gdn_state.hpp"
#include "models/qwen4/dense/kv_io.hpp"
#include "models/qwen4/dense/qsa_state.hpp"
#include "models/qwen4/kv_layout.hpp"

namespace ttiom::models::qwen4 {

namespace {

void check_source(std::uint32_t source, const char* what) {
    if (source != 0) {
        throw std::invalid_argument(
            std::string("qwen4 ") + what + ": source " + std::to_string(source) + "; Qwen's state has only 0");
    }
}

void check_R(const KvIo& io, std::int64_t R, const char* what) {
    if (R < 0 || R > io.context_length()) {
        throw std::invalid_argument(
            std::string("qwen4 ") + what + ": R " + std::to_string(R) + " outside [0, " +
            std::to_string(io.context_length()) + "]");
    }
}

template <typename Part>
Part& part(const std::unique_ptr<StatePart>& p, const char* missing) {
    auto* got = dynamic_cast<Part*>(p.get());
    if (got == nullptr) {
        throw std::logic_error(std::string("qwen4 SessionState: no KV I/O: ") + missing);
    }
    return *got;
}

}  // namespace

SessionState::SessionState() = default;
SessionState::~SessionState() = default;

template <typename F>
void SessionState::each(F&& f) const {
    for (StatePart* part : {gdn.get(), engram.get(), qsa.get()}) {
        if (part != nullptr) {
            f(*part);
        }
    }
}

void SessionState::reset(int session) {
    each([&](StatePart& p) { p.reset(session); });
}

std::size_t SessionState::bytes_per_session() const {
    std::size_t bytes = 0;
    each([&](const StatePart& p) { bytes += p.bytes_per_session(); });
    return bytes;
}

void SessionState::warm() {
    if (gdn && engram && qsa) {
        (void)kv_io();
    }
}

KvIo& SessionState::kv_io() {
    if (!io_) {
        auto& g = part<GdnState>(gdn, "the recipe loaded no GDN layer");
        auto& e = part<EngramHistory>(engram, "the recipe loaded no Engram hook");
        auto& q = part<QsaState>(qsa, "the recipe loaded no QSA layer");
        io_ = std::make_unique<KvIo>(g, e, q);
    }
    return *io_;
}

void SessionState::read_rows(int session, std::int64_t first, std::int64_t end, std::span<std::byte> out) {
    kv_io().read_rows(session, first, end, out);
}

void SessionState::write_rows(int session, std::int64_t first, std::int64_t end, std::span<const std::byte> in) {
    kv_io().write_rows(session, first, end, in);
}

void SessionState::read_point(int session, std::int64_t R, std::span<std::byte> out, std::uint32_t source) {
    KvIo& io = kv_io();
    check_source(source, "read_point");
    check_R(io, R, "read_point");
    io.read_point(session, out);
}

void SessionState::restore(
    int session, std::int64_t R, std::int64_t position, std::span<const std::byte> point, std::uint32_t source) {
    KvIo& io = kv_io();
    check_source(source, "restore");
    check_R(io, R, "restore");
    if (session < 0 || session >= io.sets()) {
        throw std::invalid_argument("qwen4 restore: Session " + std::to_string(session) + " outside the sets");
    }
    if (!point.empty() && point.size() != kv_layout::kPointBytes) {
        throw std::invalid_argument(
            "qwen4 restore: a point of " + std::to_string(point.size()) + " B, not 0 or " +
            std::to_string(kv_layout::kPointBytes) + " B");
    }
    if (R == 0) {
        reset(session);
        return;
    }
    if (point.empty()) {
        if (R != position) {
            throw std::invalid_argument(
                "qwen4 restore: in place at " + std::to_string(R) + ", position " + std::to_string(position) +
                "; Qwen's state is held only at the position");
        }
        return;
    }
    io.write_point(session, point);
}

}  // namespace ttiom::models::qwen4
