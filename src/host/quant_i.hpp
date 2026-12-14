// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace ttiom::host {

class QuantRegistry;

namespace detail {

// Registers the IQ1_S, IQ1_M, IQ3_S, IQ4_XS, and IQ4_NL CPU kernels in reg.
void register_quant_i_kernels(QuantRegistry& reg);

}  // namespace detail
}  // namespace ttiom::host
