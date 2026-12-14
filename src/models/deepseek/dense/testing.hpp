// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <ttnn/device.hpp>

#include "dense/buffers.hpp"
#include "dense/embedding.hpp"
#include "models/deepseek/dense/kv_state.hpp"
#include "models/deepseek/dense/layer_table.hpp"
#include "models/deepseek/dense/model_args.hpp"
#include "dense/testing.hpp"
#include "dense/weights.hpp"
#include "ttiom/dense/layer_stack.hpp"

// The DeepSeek part of the LayerStack's test internals (src/dense/testing.hpp): open over DeepSeek's recipe (open,
// check_open and the accessors of its recipe and programs), defined in src/models/deepseek/dense/testing.cpp.
namespace ttiom::models::deepseek::testing {

using dense::testing::memory_report;
using dense::testing::set_breakdown;
using dense::testing::set_point_sink;
using dense::testing::set_replay;
using dense::testing::trace_ids;
using dense::testing::trace_stats;
using dense::testing::warm_kv_io;

// The recipe's Engram term at an Engram layer, for test Engram hooks: wkv the real add
// on EngramHook::rows; delta streams += rows, rows a [1,1,R,4*5120] fp32 TILE delta; none nothing (rows is still
// taken). delta and none load no wkv and allocate nothing.
enum class EngramChoice : std::uint8_t { wkv, delta, none };

struct OpenOptions {
    std::optional<std::vector<int>> weight_layers;  // default: all
    bool top_weights = true;                        // head.weight, norm.weight
    bool identity_stages = false;                   // true: every stage identity, weights or not
    EngramChoice engram = EngramChoice::wkv;
    std::shared_ptr<const dense::EmbeddingTable> embedding = nullptr;  // null: open reads embed.weight itself
    // Null: open uploads weight_layers and top_weights. Otherwise open uses these, uploaded on the same device and
    // released before it closes; weight_layers and top_weights are then unused, and MemoryReport::weights counts what
    // this open allocated (0).
    std::shared_ptr<const dense::Weights> weights = nullptr;
};

std::unique_ptr<dense::LayerStack> open(
    ttnn::MeshDevice&, const ModelDir&, const dense::Config&, dense::MoeHook&, dense::EngramHook*, const OpenOptions&);
std::unique_ptr<dense::LayerStack> open(
    ttnn::MeshDevice&, const GgufSet&, const dense::Config&, dense::MoeHook&, dense::EngramHook*, const OpenOptions&);
dense::Buffers& buffers(dense::LayerStack&, int R);  // std::out_of_range for a shape the stack lacks
const LayerTable& layer_table(const dense::LayerStack&);
KvState& kv_state(dense::LayerStack&);                                               // every Session's
const std::map<std::string, ttnn::Tensor, std::less<>>& shared(dense::LayerStack&);  // StageEnv::shared
const dense::Weights& weights(const dense::LayerStack&);

// open's first check: std::invalid_argument for a Config or model DENSE does not run (chunk_tokens: a multiple of 32
// of at least 32, and of 256 when over 256; sessions in [1, kMaxSessions]; sweep_tokens 0 or a multiple of
// chunk_tokens of at least it, and above it only with chunk_tokens over 32 and up to context_length).
void check_open(const dense::Config&, const ModelArgs&);

}  // namespace ttiom::models::deepseek::testing
