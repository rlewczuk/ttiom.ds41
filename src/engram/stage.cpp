// SPDX-License-Identifier: Apache-2.0

#include "engram/stage.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/embedding.hpp"
#include "dense/step_checks.hpp"
#include "engram/lookup_source.hpp"

namespace ttiom::engram {

namespace detail {

Shape& State::shape(int R) { return const_cast<Shape&>(std::as_const(*this).shape(R)); }

const Shape& State::shape(int R) const {
    for (const auto& s : shapes) {
        if (s->R == R) {
            return *s;
        }
    }
    throw std::out_of_range("EngramStage: no buffers for a shape of " + std::to_string(R) + " rows");
}

}  // namespace detail

EngramStage::EngramStage(RowSource& source, int width) : source_(source), state_(std::make_unique<detail::State>()) {
    if (width < 1) {
        throw std::invalid_argument("EngramStage: a row width of " + std::to_string(width));
    }
    state_->width = static_cast<std::uint32_t>(width);
}

namespace {
template <class Source>
std::unique_ptr<detail::LookupSource> lookup_source(
    const Source& source, const HashPolicy& policy, const Config& config) {
    return std::make_unique<detail::LookupSource>(source, policy, config);
}
}  // namespace

EngramStage::EngramStage(const EngramFile& file, const HashPolicy& policy, const Config& config) :
    owned_(lookup_source(file, policy, config)),
    source_(*owned_),
    lookup_(&static_cast<detail::LookupSource&>(*owned_).lookup()),
    state_(std::make_unique<detail::State>()) {
    state_->width = static_cast<std::uint32_t>(kTokenValues);
    state_->breakdown = config.breakdown;
}

EngramStage::EngramStage(const GgufSet& set, const HashPolicy& policy, const Config& config) :
    owned_(lookup_source(set, policy, config)),
    source_(*owned_),
    lookup_(&static_cast<detail::LookupSource&>(*owned_).lookup()),
    state_(std::make_unique<detail::State>()) {
    state_->width = static_cast<std::uint32_t>(kTokenValues);
    state_->breakdown = config.breakdown;
}

const Timings& EngramStage::timings() const {
    static const Timings kZero{};
    return lookup_ != nullptr ? lookup_->timings() : kZero;
}

void EngramStage::reset(int session) {
    if (lookup_ != nullptr) {
        lookup_->reset(session);
    }
}

void EngramStage::seed(int session, std::int64_t R, std::span<const std::int32_t> tail) {
    if (lookup_ != nullptr) {
        lookup_->seed(session, R, tail);
    }
}

EngramStage::~EngramStage() = default;

void EngramStage::prepare(const ttiom::dense::Context& ctx) {
    detail::State& st = *state_;
    st.device = &ctx.device;
    st.chunk_tokens = ctx.chunk_tokens;
    for (const int R : {ctx.decode_rows, ctx.chunk_tokens}) {
        if (!st.shapes.empty() && st.shapes.back()->R == R) {
            continue;
        }
        auto s = std::make_unique<detail::Shape>();
        s->R = R;
        for (const int L : ctx.engram_layers) {
            s->staging.emplace(
                L,
                ttnn::zeros(
                    ttnn::Shape({1, 1, static_cast<std::uint32_t>(R), st.width}),
                    ttnn::DataType::BFLOAT16,
                    ttnn::Layout::ROW_MAJOR,
                    std::ref(ctx.device),
                    tt::tt_metal::MemoryConfig{}));
            s->staged_rows.emplace(L, 0);
        }
        st.shapes.push_back(std::move(s));
    }
    st.zeros.assign(
        static_cast<std::size_t>(std::max(ctx.decode_rows, ctx.chunk_tokens)) * st.width * sizeof(bfloat16),
        std::byte{0});
    if (lookup_ != nullptr) {
        lookup_->reserve(static_cast<std::size_t>(ctx.sweep_tokens));  // a sweep's begin hashes all its rows
    }
}

const ttnn::Tensor& EngramStage::rows(int layer, int R) { return state_->shape(R).staging.at(layer); }

void EngramStage::begin(const ttiom::dense::Step& step) {
    const perf::Scope s(state_->breakdown, perf::Part::engram);
    source_.begin(step);
}

void EngramStage::upload(const ttiom::dense::Step& step, int layer) {
    upload_rows(step, layer, 0, static_cast<int>(step.tokens.size()));
}

void EngramStage::upload_rows(const ttiom::dense::Step& step, int layer, int first_row, int rows) {
    detail::State& st = *state_;
    const std::size_t row_bytes = std::size_t{st.width} * sizeof(bfloat16);
    const int n = static_cast<int>(step.tokens.size());
    detail::Shape& s = st.shape(ttiom::dense::step_shape(n, st.chunk_tokens));  // the R rows() serves
    if (first_row < 0 || rows < 0 || first_row + rows > n || rows > s.R) {
        throw std::invalid_argument(
            "EngramStage::upload: rows " + std::to_string(first_row) + " + " + std::to_string(rows) + " of a " +
            std::to_string(n) + "-row step at " + std::to_string(s.R) + " rows");
    }
    ttnn::Tensor& staging = s.staging.at(layer);
    const std::span<const bfloat16> src = [&] {
        const perf::Scope wait(st.breakdown, perf::Part::engram);
        return source_.wait(layer);
    }();
    if (src.size() != static_cast<std::size_t>(n) * st.width) {
        throw std::invalid_argument(
            "EngramStage::upload: layer " + std::to_string(layer) + " rows hold " + std::to_string(src.size()) +
            " values, not " + std::to_string(n) + " × " + std::to_string(st.width));
    }
    // The writes copy their bytes into CQ0's issue queue; the stack's blocking staging readback after segment A_L
    // comes before the next begin in any case, so `src` outlives them.
    auto& queue = st.device->mesh_command_queue(0);
    const auto* bytes =
        reinterpret_cast<const std::byte*>(src.data()) + (static_cast<std::size_t>(first_row) * row_bytes);
    int& staged = s.staged_rows.at(layer);
    const perf::Scope write(st.breakdown, perf::Part::sync);
    const std::vector<ttiom::dense::E0Region> regions = ttiom::dense::e0_regions(staged, rows);
    perf::count_writes(st.breakdown, perf::Write::e, regions.size());
    for (const ttiom::dense::E0Region& r : regions) {
        const std::byte* from = r.zero ? st.zeros.data() : bytes + (static_cast<std::size_t>(r.first_row) * row_bytes);
        ttnn::copy_to_device(
            queue,
            from,
            staging,
            tt::tt_metal::BufferRegion(r.first_row * row_bytes, static_cast<std::size_t>(r.rows) * row_bytes));
    }
    staged = rows;
}

}  // namespace ttiom::engram
