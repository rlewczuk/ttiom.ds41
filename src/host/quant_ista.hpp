// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace ttiom::host {

class QuantRegistry;

namespace detail {

// Registers the four ISTA CPU kernels (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS) on reg.
// Compiled at baseline x86-64 (never with AVX-512 flags) so registration carries no ISA instructions.
void register_ista_kernels(QuantRegistry& reg);

}  // namespace detail
}  // namespace ttiom::host
