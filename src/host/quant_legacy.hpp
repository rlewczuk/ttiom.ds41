// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace ttiom::host {

class QuantRegistry;

namespace detail {

// Registers the Q4_0, Q4_1, Q5_0, Q5_1, and Q8_0 CPU kernels in reg.
void register_quant_legacy_kernels(QuantRegistry& reg);

}  // namespace detail
}  // namespace ttiom::host
