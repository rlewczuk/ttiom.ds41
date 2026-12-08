// SPDX-License-Identifier: Apache-2.0

#include "models/deepseek/dense/eager_state.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "models/deepseek/dense/stages/attention/indexer.hpp"
#include "models/deepseek/dense/testing.hpp"

namespace ttiom::models::deepseek::testing {

namespace {

// Where a state's rows live: up to two runs of consecutive tensor rows (a window range may wrap the ring).
struct StateRows {
    ttnn::Tensor& tensor;
    std::size_t width, element;                               // values per row; bytes per value
    std::vector<std::pair<std::int64_t, std::int64_t>> runs;  // (first tensor row, rows)
};

const char* state_name(State s) {
    switch (s) {
        case State::window: return "window";
        case State::compressed: return "compressed";
        case State::index_key: return "index_key";
        default: return "compressor";
    }
}

StateRows locate(dense::LayerStack& stack, State state, int layer, std::int64_t first, std::int64_t count) {
    const LayerTable& table = layer_table(stack);
    KvState& kv = kv_state(stack);
    const std::string what = std::string("state ") + state_name(state) + " of layer " + std::to_string(layer);
    if (layer < 0 || layer >= table.num_layers()) {
        throw std::invalid_argument(what + ": no such layer");
    }
    const LayerInfo& info = table[layer];
    ttnn::Tensor* tensor = nullptr;
    std::int64_t base = 0;        // the tensor row of index 0
    std::int64_t lo = 0, hi = 0;  // the valid indices [lo, hi)
    if (state == State::window) {
        tensor = &kv.kv_group.at(info.kv_group);
        hi = stack.position();
        lo = std::max<std::int64_t>(0, hi - table.session_ring_slots());
    } else if (state == State::compressor) {
        const auto it = kv.compressor_state.find(layer);
        if (it == kv.compressor_state.end()) {
            throw std::invalid_argument(what + ": the layer is no ratio-2 KV source");
        }
        tensor = &it->second;
        hi = 2;  // Session 0's slots
    } else {
        if (info.kv_source < 0) {
            throw std::invalid_argument(what + ": the layer has no KV source");
        }
        const KvGroup& group = table.groups()[info.kv_group];
        hi = group.stride;  // Session 0's region
        if (state == State::compressed) {
            tensor = &kv.kv_group.at(info.kv_group);
            base = group.compressed_base;
        } else {
            tensor = &kv.index_keys.at(info.kv_source);
        }
    }
    if (count < 0 || (count > 0 && (first < lo || first + count > hi))) {
        throw std::out_of_range(
            what + ": [" + std::to_string(first) + ", " + std::to_string(first + count) + ") is outside [" +
            std::to_string(lo) + ", " + std::to_string(hi) + ")");
    }
    const ttnn::DataType dtype = tensor->dtype();
    if (dtype != ttnn::DataType::FLOAT32 && dtype != ttnn::DataType::BFLOAT16) {
        throw std::invalid_argument(what + ": a dtype other than fp32 or bf16");
    }
    StateRows rows{
        .tensor = *tensor,
        .width = tensor->logical_shape()[-1],
        .element = dtype == ttnn::DataType::FLOAT32 ? sizeof(float) : sizeof(bfloat16),
        .runs = {}};
    if (count == 0) {
        return rows;
    }
    if (state == State::window) {  // position q at row ring_base + q mod S, Session 0's ring
        const std::int64_t S = table.session_ring_slots();
        const std::int64_t slot = first % S;
        const std::int64_t head = std::min(count, S - slot);
        rows.runs.emplace_back(info.ring_base + slot, head);
        if (count > head) {
            rows.runs.emplace_back(info.ring_base, count - head);
        }
    } else {
        rows.runs.emplace_back(base + first, count);
    }
    return rows;
}

tt::tt_metal::BufferRegion region(const StateRows& r, std::int64_t row, std::int64_t rows) {
    const std::size_t row_bytes = r.width * r.element;  // a ROW_MAJOR page is one row
    return {static_cast<std::size_t>(row) * row_bytes, static_cast<std::size_t>(rows) * row_bytes};
}

}  // namespace

std::vector<float> read_state(
    dense::LayerStack& stack, State state, int layer, std::int64_t first, std::int64_t count) {
    const StateRows r = locate(stack, state, layer, first, count);
    const std::size_t n = static_cast<std::size_t>(count) * r.width;
    auto read = [&](std::byte* dst) {
        auto& queue = r.tensor.device()->mesh_command_queue(0);
        std::size_t at = 0;
        for (const auto& [row, rows] : r.runs) {
            const auto reg = region(r, row, rows);
            ttnn::copy_to_host(queue, r.tensor, dst + at, reg);
            at += reg.size;
        }
    };
    std::vector<float> out(n);
    if (r.element == sizeof(float)) {
        read(reinterpret_cast<std::byte*>(out.data()));
    } else {
        std::vector<bfloat16> bf(n);
        read(reinterpret_cast<std::byte*>(bf.data()));
        std::copy(bf.begin(), bf.end(), out.begin());
    }
    return out;
}

void write_state(dense::LayerStack& stack, State state, int layer, std::int64_t first, std::span<const float> values) {
    const auto width = static_cast<std::int64_t>(locate(stack, state, layer, 0, 0).width);
    if (values.size() % static_cast<std::size_t>(width) != 0) {
        throw std::invalid_argument(
            std::string("write_state: ") + std::to_string(values.size()) + " values are not rows of " +
            std::to_string(width));
    }
    const StateRows r = locate(stack, state, layer, first, static_cast<std::int64_t>(values.size()) / width);
    std::vector<bfloat16> bf;  // bfloat16(float) rounds to nearest even
    if (r.element != sizeof(float)) {
        bf.assign(values.begin(), values.end());
    }
    const auto* src = r.element == sizeof(float) ? reinterpret_cast<const std::byte*>(values.data())
                                                 : reinterpret_cast<const std::byte*>(bf.data());
    auto& queue = r.tensor.device()->mesh_command_queue(0);
    std::size_t at = 0;
    for (const auto& [row, rows] : r.runs) {
        const auto reg = region(r, row, rows);
        ttnn::copy_to_device(queue, src + at, r.tensor, reg);
        at += reg.size;
    }
    if (state == State::index_key) {  // keep the indexer's TILE copy equal to the keys
        const int source = layer_table(stack)[layer].kv_source;
        KvState& kv = kv_state(stack);
        attn::tile_index_keys(
            kv.index_keys.at(source), shared(stack).at("attn.indexer.zero_keys"), kv.index_key_tiles.at(source));
    }
    tt::tt_metal::distributed::Finish(queue);  // bf dies at return
}

}  // namespace ttiom::models::deepseek::testing
