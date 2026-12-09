// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <ttnn/types.hpp>

namespace ttiom::dense {
struct Config;
}  // namespace ttiom::dense

namespace ttiom::engine {
class Config;
}  // namespace ttiom::engine

namespace ttiom::models::qwen4 {

// qwen4.kv_format (docs/engine.md § Configuration keys): the dtype of QSA's K/V and pooled keys, and the Prompt Cache
// format that goes with it (docs/MODELS.md § 6.6 item 6), so the stage and the Prompt Cache never disagree.
struct KvFormat {
    ttnn::DataType dtype;  // BFLOAT8_B (bfp8_b) or BFLOAT16 (bf16)
    std::uint32_t format;  // the Prompt Cache format: 2 (bfp8_b) or 3 (bf16)
    bool operator==(const KvFormat&) const = default;
};

// The run's value: from the recipe's dense::Config (its model_keys entry; absent, as in a test fixture's Config: the
// registry's default bfp8_b), or from the engine's Config. Both parse the one value string; a value other than bfp8_b
// or bf16 throws std::invalid_argument naming the key.
KvFormat kv_format(const dense::Config&);
KvFormat kv_format(const engine::Config&);

}  // namespace ttiom::models::qwen4
