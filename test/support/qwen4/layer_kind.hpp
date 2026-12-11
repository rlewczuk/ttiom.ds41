// SPDX-License-Identifier: Apache-2.0

// Qwen's layer kinds in segment_profile's tables (docs/PERF.md § Segment profiles): host only, from the Model's
// layer lists (Qwen4Args::qsa_layers, engram_layers).

#pragma once

#include <span>
#include <string>

namespace ttiom::test::qwen4 {

// "qsa" for a layer in qsa_layers, else "gdn"; then "+engram" for a layer in engram_layers (its Engram add runs
// before the layer's attention).
std::string layer_kind(int layer, std::span<const int> qsa_layers, std::span<const int> engram_layers);

// segment_profile's default selection on Qwen: GDN (0), GDN + Engram (1) and QSA (3), with H.
inline constexpr const char* kProfileSegments = "layers=0,1,3";

}  // namespace ttiom::test::qwen4
