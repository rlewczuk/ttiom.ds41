// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "dense/weights.hpp"

namespace ttiom::models::qwen4 {

// Qwen's dense weights (dense::Weights): every Device Pack tensor but embed.weight (the embedding table's);
// layers.L.* of each layer, its Engram projections layers.L.ple.* only when `engram` (a non-empty
// Context::engram_layers); hyper_connection_mixer.* and lm_head.weight on top. No tensor is split.
const dense::UploadRule& upload_rule(bool engram);

}  // namespace ttiom::models::qwen4
