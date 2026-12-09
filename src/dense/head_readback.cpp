// SPDX-License-Identifier: Apache-2.0

#include "dense/head_readback.hpp"

#include <algorithm>
#include <cstring>
#include <optional>
#include <stdexcept>

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/reduction/argmax/argmax.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "ttiom/perf/breakdown.hpp"

namespace ttiom::dense {

HeadReadback::HeadReadback(
    const ShapeEnv& shape,
    std::size_t vocab,
    const ttnn::Tensor& logits_rm,
    const ttnn::Tensor& argmax_out,
    const ttnn::Tensor* argmax_rows) :
    shape_(shape),
    vocab_(vocab),
    logits_rm_(logits_rm),
    argmax_out_(argmax_out),
    argmax_rows_(argmax_rows),
    host_(static_cast<std::size_t>(shape.R == kRows ? kRows : 1) * vocab) {
    if ((shape.R == kRows) != (argmax_rows != nullptr)) {
        throw std::invalid_argument("dense::HeadReadback: argmax_rows must be given exactly when R is 32");
    }
}

std::span<const float> HeadReadback::logits(const Step& step) {
    const auto rows = static_cast<int>(step.tokens.size());
    switch (step.logits) {
        case Logits::None: return {};
        case Logits::Last: read_rows(last_row(rows), 1); return std::span<const float>(host_).first(vocab_);
        case Logits::All: return step.logit_rows.empty() ? all_rows(rows) : marked_rows(step.logit_rows);
    }
    return {};
}

void HeadReadback::sample(std::span<const RowSample> entries, const SampleReads& reads, std::span<std::int32_t> out) {
    if (reads.rows_argmax) {
        const perf::Scope dispatch(shape_.breakdown, perf::Part::dispatch);
        rows_argmax();
    }
    if (reads.ids_from != SampleReads::From::none) {
        const bool rows = reads.ids_from == SampleReads::From::argmax_rows;
        perf::count_readback(shape_.breakdown);
        const perf::Scope read(shape_.breakdown, perf::Part::sync);
        ttnn::copy_to_host(
            shape_.device.mesh_command_queue(0),
            rows ? *argmax_rows_ : argmax_out_,
            reinterpret_cast<std::byte*>(ids_.data()),
            tt::tt_metal::BufferRegion(
                rows ? static_cast<std::size_t>(reads.id_first) * sizeof(std::uint32_t) : 0, reads.id_bytes()));
    }
    std::span<const float> logits;
    if (reads.logit_count > 0) {
        const int first = reads.logit_first - reads.device_offset;  // device rows of logits_rm
        if (read_step_ != shape_.step || first < read_first_ || first + reads.logit_count > read_first_ + read_rows_) {
            read_rows(first, reads.logit_count);
        }
        logits = std::span<const float>(host_).subspan(
            static_cast<std::size_t>(first - read_first_) * vocab_,
            static_cast<std::size_t>(reads.logit_count) * vocab_);
    }
    const perf::Scope host(shape_.breakdown, perf::Part::sampling);
    sample_rows(
        entries,
        std::span<const std::uint32_t>(ids_).first(static_cast<std::size_t>(reads.id_count)),
        reads.id_first,
        logits,
        reads.logit_first,
        out,
        vocab_);
}

void HeadReadback::warm() {
    if (shape_.R == kRows) {
        rows_argmax();
    }
}

// The argmax of every row of logits_rm, ties to the lower id (the multicore reader's reduction).
void HeadReadback::rows_argmax() { ttnn::argmax(logits_rm_, -1, true, std::nullopt, std::nullopt, *argmax_rows_); }

std::span<const float> HeadReadback::all_rows(int rows) {
    read_rows(0, rows);
    return std::span<const float>(host_).first(rows * vocab_);
}

// One readback of the span from the first marked row to the last, then the marked rows moved to the front in row
// order; sample() must not reuse the compacted rows.
std::span<const float> HeadReadback::marked_rows(std::span<const std::uint8_t> marked) {
    const auto on = [](std::uint8_t m) { return m != 0; };
    const auto first = std::find_if(marked.begin(), marked.end(), on);
    if (first == marked.end()) {
        return {};
    }
    const auto last = std::find_if(marked.rbegin(), marked.rend(), on).base() - 1;
    const auto f = static_cast<int>(first - marked.begin());
    read_rows(f, static_cast<int>(last - first) + 1);
    std::size_t n = 0;
    for (auto it = first; it <= last; ++it) {
        if (*it != 0) {
            const auto row = static_cast<std::size_t>(it - first);
            if (row != n) {
                std::memmove(&host_[n * vocab_], &host_[row * vocab_], vocab_ * sizeof(float));
            }
            ++n;
        }
    }
    read_rows_ = 0;
    return std::span<const float>(host_).first(n * vocab_);
}

// R = 32: the step's last valid row; a chunk: row 0.
int HeadReadback::last_row(int rows) const { return shape_.R == kRows ? rows - 1 : 0; }

// Rows [first, first + n) of logits_rm into host_ from its start, remembered for this step.
void HeadReadback::read_rows(int first, int n) {
    perf::count_readback(shape_.breakdown);
    const perf::Scope read(shape_.breakdown, perf::Part::sync);
    const std::size_t row_bytes = vocab_ * sizeof(float);
    ttnn::copy_to_host(
        shape_.device.mesh_command_queue(0),
        logits_rm_,
        reinterpret_cast<std::byte*>(host_.data()),
        tt::tt_metal::BufferRegion(
            static_cast<std::size_t>(first) * row_bytes, static_cast<std::size_t>(n) * row_bytes));
    read_step_ = shape_.step;
    read_first_ = first;
    read_rows_ = n;
}

}  // namespace ttiom::dense
