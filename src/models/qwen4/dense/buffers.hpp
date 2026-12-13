// SPDX-License-Identifier: Apache-2.0

// Qwen's role buffers of one shape (GR's spec § Recipe and program, buffer table) and its Prefill Sweep chunk sets
// (docs/architecture.md § 4.4). Width 2,048, 4 streams, 256 routed experts; fp32 TILE unless said, zero-filled.

#pragma once

#include <optional>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

namespace ttiom::models::qwen4 {

inline constexpr int kWidth = 2048, kStreams = 4, kExperts = 256;
inline constexpr int kPostWidth = 128;  // the posts: stream s's at column 32s

class Buffers {
public:
    Buffers(ttnn::MeshDevice&, int R);
    Buffers(const Buffers&) = delete;
    Buffers& operator=(const Buffers&) = delete;

    int R() const { return R_; }
    ttnn::Tensor e0;                   // [1,1,R,2,048] bf16 ROW_MAJOR: the embedding rows
    ttnn::Tensor streams;              // [1,1,R,8,192]: stream s in columns s·2,048 ..
    ttnn::Tensor attn_x, attn_x32;     // [1,1,R,2,048] bf16 TILE; the same in fp32
    ttnn::Tensor attn_post, ffn_post;  // [1,1,R,128]
    ttnn::Tensor attn_y;               // [1,1,R,2,048]
    ttnn::Tensor mid;                  // streams' shape
    ttnn::Tensor ffn_x, ffn_x32;       // as attn_x, attn_x32; ffn_x is the program's moe_x()
    ttnn::Tensor routed, ffn_y;        // [1,1,R,2,048]
    ttnn::Tensor shared_y;             // [1,1,R,2,048]: the Shared Expert's output, sigmoid-gated
    ttnn::Tensor staging;              // [1,1,R,1,280] fp32 ROW_MAJOR: x (bf16 bytes) ‖ 256 router scores
    // [1,1,R,1] fp32 TILE: the Shared Expert gate's logit g, when the router computes it in its own matmul (set by
    // make_router, ffn_stages.hpp); the Shared Expert then reads it. Absent otherwise. Not carried: it assumes one
    // chunk set (a sweep runs every chunk's segment A before any B, so a second set's router would overwrite g), which
    // holds at R 32, the only shape that sets it; add_chunk_sets refuses extra sets while it is set.
    std::optional<ttnn::Tensor> shared_gate;

    // A tensor a chunk carries across the layers of a Prefill Sweep: a member of every chunk set. Before
    // add_chunk_sets; std::logic_error after.
    void carry(ttnn::Tensor&);
    // `extra` more sets of the carried tensors, each of set 0's spec and contents (copied on CQ0). After the stages
    // are made, once; std::logic_error otherwise.
    void add_chunk_sets(int extra);
    int chunk_sets() const { return static_cast<int>(sets_.size()); }  // 1 + extra; 1 before add_chunk_sets
    // Assigns set c's tensors to the carried ones; bind_chunk(0) is them as allocated. std::out_of_range for c outside
    // [0, chunk_sets()).
    void bind_chunk(int c);

private:
    int R_;
    std::vector<ttnn::Tensor*> carried_;
    std::vector<std::vector<ttnn::Tensor>> sets_;  // sets_[c][i] binds to carried_[i]
    int bound_ = 0;
    bool added_ = false;
};

}  // namespace ttiom::models::qwen4
