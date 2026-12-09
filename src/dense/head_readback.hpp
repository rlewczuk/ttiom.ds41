// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include <ttnn/tensor/tensor.hpp>

#include "dense/sampling.hpp"
#include "ttiom/dense/layer_recipe.hpp"

// The host part of a Model's head (dense::HeadStage's logits, sample and warm; docs/architecture.md § 3.6), over the
// head's device buffers: logits_rm [1,1,32,vocab] fp32 ROW_MAJOR (32 rows at R = 32, row 0 the head row after a
// chunk), argmax_out [1,1,1,1] u32 ROW_MAJOR (the head row's argmax) and, at R = 32 only, argmax_rows [1,1,32,1] u32
// ROW_MAJOR. It reads rows back (no device allocation) and samples on the host (sampling.hpp) except an unconstrained
// greedy row; a constrained row (with a mask) reads its logits and is sampled or argmaxed on the host with its mask.
// An unconstrained greedy row other than the step's head row takes its id from the rows argmax over all 32 rows of
// logits_rm, an eager op outside segment H: it costs ≈ 1.5 ms against 50 µs for one row, which every one-session step
// would pay inside H.
namespace ttiom::dense {

class HeadReadback {
public:
    static constexpr int kRows = 32;  // the head path's rows in both shapes

    // The buffers outlive the readback; argmax_rows given exactly at R = 32 (else std::invalid_argument).
    HeadReadback(
        const ShapeEnv& shape,
        std::size_t vocab,
        const ttnn::Tensor& logits_rm,
        const ttnn::Tensor& argmax_out,
        const ttnn::Tensor* argmax_rows);

    std::span<const float> logits(const Step&);
    void sample(std::span<const RowSample> entries, const SampleReads& reads, std::span<std::int32_t> out);
    void warm();

private:
    void rows_argmax();
    std::span<const float> all_rows(int rows);
    std::span<const float> marked_rows(std::span<const std::uint8_t> marked);
    int last_row(int rows) const;
    void read_rows(int first, int n);

    const ShapeEnv& shape_;
    std::size_t vocab_;
    const ttnn::Tensor& logits_rm_;
    const ttnn::Tensor& argmax_out_;
    const ttnn::Tensor* argmax_rows_;
    std::array<std::uint32_t, kRows> ids_{};  // read-back ids
    std::vector<float> host_;                 // read-back rows, valid until the next run
    std::uint64_t read_step_ = 0;
    int read_first_ = 0, read_rows_ = 0;
};

}  // namespace ttiom::dense
