// SPDX-License-Identifier: Apache-2.0

// Qwen's Engram conv history (docs/MODELS.md § 6.12 item 3): per set the last 9 normed rows n (norm_conv's output, as
// HF caches it) of the Engram layer, the conv's taps before the step's rows. The engram part of Qwen's SessionState.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "models/qwen4/dense/session_state.hpp"

namespace ttiom::dense {
struct Context;
}  // namespace ttiom::dense

namespace ttiom::models::qwen4 {

class EngramHistory final : public StatePart {
public:
    static constexpr int kSlots = 9;     // (ple_conv_kernel_size − 1) · 3: the taps reach 9 positions back
    static constexpr int kWidth = 8192;  // 4 streams of 2,048
    // [1,1,sets·9,8192] fp32 ROW_MAJOR in DRAM, zero: position p of set s at row 9s + (p mod 9). std::invalid_argument
    // for sets < 1.
    EngramHistory(ttnn::MeshDevice&, int sets);

    ttnn::Tensor& tensor() { return history_; }  // restores write it
    const ttnn::Tensor& tensor() const { return history_; }
    int sets() const { return sets_; }
    static std::int64_t first_row(int set) { return std::int64_t{kSlots} * set; }
    // Host phase: the set's 9 rows to zero (HF's initial state), on CQ0; std::invalid_argument outside [0, sets).
    void reset(int set) override;
    // A set's rows: its Restore Point part as stored (slot order, never reordered).
    std::size_t bytes_per_session() const override { return std::size_t{kSlots} * kWidth * sizeof(float); }

private:
    int sets_;
    ttnn::Tensor history_;
    ttnn::Tensor zeros_;  // [1,1,9,8192] fp32 ROW_MAJOR: reset's source
    ttnn::Tensor slots_;  // [9] u32: 0 .. 8
};

// The history of ctx's recipe at `sets` sets, or nullptr when ctx loads no Engram (Context::engram_layers empty).
std::unique_ptr<EngramHistory> make_engram_history(const dense::Context&, int sets);

}  // namespace ttiom::models::qwen4
