// SPDX-License-Identifier: Apache-2.0

// A Session given golden state/{R} through the state parts' owners (KV-POLICY's golden restore, LAYERS' runs from a
// state): GDN's Recurrent State and conv state, the Engram conv history, QSA's K/V rows [0, R), pooled keys and tail.

#pragma once

#include <cstdint>
#include <vector>

#include "models/qwen4/dense/args.hpp"
#include "models/qwen4/dense/session_state.hpp"
#include "qwen4/golden.hpp"

namespace ttiom::test::qwen4 {

// Session `session` reset, then: GDN at each of `gdn` (GDN layers), the Engram history from kEngramLayer's
// engram.conv when `engram`, QSA at each of `qsa` (QSA layers). Throws as Golden does where the set holds no state at
// R. The Session's position is the caller's (a LayerStack restore at R).
void load_golden_state(
    models::qwen4::SessionState&,
    const models::qwen4::Qwen4Args&,
    const Golden&,
    std::int64_t R,
    int session,
    const std::vector<int>& gdn,
    const std::vector<int>& qsa,
    bool engram);

}  // namespace ttiom::test::qwen4
