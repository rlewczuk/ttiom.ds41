// SPDX-License-Identifier: Apache-2.0

// DeepSeek's KitForm for the MoE test kit (support/moe_stack.hpp): kDeepSeekShape at the Model Directory's Coded
// Pack's layers and experts, and the IQ2_XS Host Form.

#pragma once

#include "deepseek_shape.hpp"
#include "moe_stack.hpp"

namespace ttiom::test::moe {

inline KitForm deepseek_kit(const ModelDir& dir) {
    ttiom::moe::MoeShape s = ttiom::test::kDeepSeekShape;
    s.layers = dir.coded_pack().layers();
    s.experts = dir.coded_pack().experts();
    return {.shape = s, .kind = host::FormKind::iq2_xs};
}

}  // namespace ttiom::test::moe
