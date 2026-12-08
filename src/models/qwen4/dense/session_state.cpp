// SPDX-License-Identifier: Apache-2.0

#include "models/qwen4/dense/session_state.hpp"

#include <stdexcept>
#include <string>

namespace ttiom::models::qwen4 {

namespace {

[[noreturn]] void not_built(const char* what) {
    throw std::logic_error(
        std::string("qwen4: SessionState::") + what + " is not built yet (007-QWEN4-35B/QWEN-STACK/KV-POLICY)");
}

}  // namespace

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

void SessionState::read_rows(int, std::int64_t, std::int64_t, std::span<std::byte>) { not_built("read_rows"); }

void SessionState::write_rows(int, std::int64_t, std::int64_t, std::span<const std::byte>) { not_built("write_rows"); }

void SessionState::read_point(int, std::int64_t, std::span<std::byte>, std::uint32_t) { not_built("read_point"); }

void SessionState::restore(int, std::int64_t, std::int64_t, std::span<const std::byte>, std::uint32_t) {
    not_built("restore");
}

}  // namespace ttiom::models::qwen4
