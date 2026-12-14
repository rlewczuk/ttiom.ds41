// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace ttiom::host {

class QuantRegistry;

namespace detail {

// Registers CPU Cold Expert kernels for K-quants (Q2_K..Q6_K) in reg.
void register_k_quant_kernels(QuantRegistry& reg);

}  // namespace detail

}  // namespace ttiom::host
