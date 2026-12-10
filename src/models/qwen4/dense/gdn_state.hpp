// SPDX-License-Identifier: Apache-2.0

// Qwen's GDN state (docs/MODELS.md § 6.5): the 30 GDN layers' Recurrent State and conv state over N sets, in
// ops::gdn_step's `state` / `conv_state` layouts. The gdn part of Qwen's SessionState; Step Thread only.

#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "models/qwen4/dense/args.hpp"
#include "models/qwen4/dense/session_state.hpp"

namespace ttiom::models::qwen4 {

class GdnState final : public StatePart {
public:
    // Allocates once (DRAM interleaved) and zero-fills on the device. std::invalid_argument, before any allocation,
    // for sets < 1 or a GDN layout other than 30 layers of 16 key and 32 value heads of 128, conv kernel 4.
    GdnState(const Qwen4Args&, ttnn::MeshDevice&, int sets);

    int sets() const { return sets_; }
    // `layer` is the Backbone layer number; a QSA layer throws std::invalid_argument.
    // [N, 32, 128, 128] FLOAT32 TILE (gdn_step.hpp's `state`): set s is pages [512s, 512s + 512).
    const ttnn::Tensor& recurrent(int layer) const;
    // [1, 1, 3N, 8192] FLOAT32 ROW_MAJOR (gdn_step.hpp's `conv_state`): set s is rows 3s … 3s + 2.
    const ttnn::Tensor& conv(int layer) const;
    // Zeros in every layer (HF's start), enqueued on CQ0; allocates nothing.
    void reset(int set) override;
    std::size_t bytes_per_session() const override { return kBytesPerSet; }
    // Blocking host copies of one set and layer, HF's layouts: [32, 128, 128] (head, K, V); [3, 8192] oldest first.
    void read(int set, int layer, std::span<float> recurrent, std::span<float> conv) const;
    void write(int set, int layer, std::span<const float> recurrent, std::span<const float> conv);

    static constexpr std::size_t kBytesPerSet = 65'863'680;  // 30 × (2,097,152 + 98,304), MODELS.md § 6.5

private:
    int index(int layer) const;
    // The layer's GDN index, after checking the layer, the set and the span sizes (std::invalid_argument).
    std::size_t check(int set, int layer, std::size_t recurrent, std::size_t conv) const;

    ttnn::MeshDevice* device_;
    int sets_;
    std::vector<int> index_;  // per Backbone layer: its GDN index, −1 for QSA
    std::vector<ttnn::Tensor> recurrent_, conv_;
    std::vector<ttnn::Tensor> recurrent_rows_;  // recurrent_[i] as [1, 1, 512N, 1024] fp32 ROW_MAJOR: one row a page
    ttnn::Tensor zero512_, ids512_, zero3_, ids3_;  // reset's sources and row ids
};

// nullptr when `layers` is given and holds no linear_attention layer (as make_engram_history); else
// GdnState(args, device, sets), all 30 GDN layers.
std::unique_ptr<GdnState> make_gdn_state(
    const Qwen4Args&, ttnn::MeshDevice&, int sets, const std::optional<std::vector<int>>& layers);

}  // namespace ttiom::models::qwen4
