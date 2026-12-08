// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "ttiom/dense/layer_stack.hpp"

// Test-only access to DeepSeek's KV state through the LayerStack (src/dense/eager_mode.hpp's eager mode reads and
// overrides the points; this reads and writes the cache.* state).
namespace ttiom::models::deepseek::testing {

// The cache.* state by layer (PROBES spec § State access) of Session 0; between steps, blocking on CQ0, fp32 on the
// host. window: positions q in [max(0, position() - S), position()), at row ring_base + q mod S (S: Session 0's ring
// slots), width 512; compressed (512) and index_key (128): Session 0's region of the layer's KV source (its stride
// rows); compressor: slots 0-1 of a ratio-2
// KV source, width 1024 (kv ‖ score). std::invalid_argument for a layer without the state or a size that is
// not a multiple of the width; std::out_of_range for rows or positions outside it.
// NOLINTNEXTLINE(performance-enum-size): the Spec's declaration
enum class State { window, compressed, index_key, compressor };
std::vector<float> read_state(dense::LayerStack&, State, int layer, std::int64_t first, std::int64_t count);
void write_state(dense::LayerStack&, State, int layer, std::int64_t first, std::span<const float> rows);

}  // namespace ttiom::models::deepseek::testing
