// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "models/qwen4/dense/precision.hpp"

namespace ttiom::dense {
struct Config;
}  // namespace ttiom::dense

namespace ttiom::models::qwen4 {

// qwen4.fp32 (docs/engine.md § Configuration keys): the stage parts that run in fp32, from the recipe's dense::Config
// (its model_keys entry; absent, as in a test fixture's Config: the registry's default hc,qsa,indexer,router). "" is
// Precision{}. A part other than hc, qsa, indexer or router, an empty part or a repeated one throws
// std::invalid_argument naming the key and the value.
Precision fp32(const dense::Config&);

}  // namespace ttiom::models::qwen4
