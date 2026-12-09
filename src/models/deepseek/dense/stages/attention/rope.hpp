// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "dense/rope.hpp"
#include "models/deepseek/dense/model_args.hpp"
#include "models/deepseek/dense/stages/stage.hpp"

// DeepSeek's part of RoPE: its two kinds of frequencies and its cached device tables and pair-swap matrices. The
// rotation itself is the shared dense::rope (dense/rope.hpp).
namespace ttiom::models::deepseek::attn {

// Window: rope_theta without YaRN (ratio-0 layers). Compressed: compress_rope_theta with YaRN (model.py 642-650).
// NOLINTNEXTLINE(performance-enum-size): the Spec's declaration
enum class RopeKind { Window, Compressed };

// precompute_freqs_cis's 32 frequencies in fp32, its order of fp32 operations (model.py 368-389).
dense::RopeFreqs rope_freqs(const ModelArgs&, RopeKind);

// dense::rope_table at the kind's frequencies: cos (or sin) of positions first_pos .. first_pos + count - 1,
// [count, 64] row-major, as precompute_freqs_cis forms the angles.
std::vector<bfloat16> rope_table(const ModelArgs&, RopeKind, bool sine, std::int64_t first_pos, std::int64_t count);

// One kind's tables on the device: [context_length, 64] bf16 ROW_MAJOR, in StageEnv::shared ("attn.rope.<kind>.cos",
// ".sin"), uploaded by the first call of either shape.
dense::RopeTables rope_tables(StageEnv&, RopeKind);

// dense::upload_trans_mat, in StageEnv::shared ("attn.rope.trans_mat", "attn.rope.trans_mat_inv").
ttnn::Tensor trans_mat(StageEnv&, bool inverse);

}  // namespace ttiom::models::deepseek::attn
