// SPDX-License-Identifier: Apache-2.0

// Qwen's reach rule, the device's and --fake-backend's alike (docs/MODELS.md § 6.6): the state is the Session's at its
// position alone, so point_reach is the position and source 0.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "ttiom/engine/kv_policy.hpp"

namespace ttiom::models::qwen4 {

class QwenReach final : public engine::KvReachRule {
public:
    explicit QwenReach(std::int32_t sets);  // std::invalid_argument for sets < 1
    void reset(int session) override;
    // `skipped` is std::logic_error: Qwen has no layer skip.
    void fed(int session, std::int64_t rows, bool skipped) override;
    // In place only at the position (std::invalid_argument otherwise).
    void restored(int session, std::int64_t R, bool with_point) override;
    std::int64_t point_reach(int session) const override;
    std::uint32_t source(int session, std::int64_t R) const override;

private:
    std::size_t index(int session) const;  // std::invalid_argument outside the sets
    std::int64_t& at(int session);
    std::int64_t at(int session) const;
    std::vector<std::int64_t> positions_;
};

}  // namespace ttiom::models::qwen4
