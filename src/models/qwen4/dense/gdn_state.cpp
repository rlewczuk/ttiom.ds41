// SPDX-License-Identifier: Apache-2.0

#include "models/qwen4/dense/gdn_state.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/tensor_helpers.hpp"
#include "models/qwen4/dense/gdn_tables.hpp"
#include "ttiom/ops/gdn_step.hpp"
#include "ttiom/ops/row_write.hpp"

namespace ttiom::models::qwen4 {

namespace {

using tt::tt_metal::BufferRegion;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::PageConfig;
using tt::tt_metal::TensorLayout;
using tt::tt_metal::TensorSpec;

constexpr std::uint32_t kHeads = 32, kChannels = 8192;
// One set's Recurrent State: 32 heads × 16 fp32 tiles; one tile page (4,096 B) is one fp32 row of 1,024.
constexpr std::uint32_t kSetPages = kHeads * (ops::kGdnHeadDim / 32) * (ops::kGdnHeadDim / 32), kPageFloats = 1024;
constexpr std::size_t kRecurrentFloats = std::size_t{kHeads} * ops::kGdnHeadDim * ops::kGdnHeadDim;
constexpr std::size_t kConvFloats = std::size_t{ops::kGdnHistory} * kChannels;
constexpr std::size_t kConvRowBytes = std::size_t{kChannels} * sizeof(float);

static_assert(
    GdnState::kBytesPerSet == kGdnLayers * ((kRecurrentFloats + kConvFloats) * sizeof(float)),
    "kBytesPerSet is the 30 layers' Recurrent State and conv history of one set");

TensorSpec spec(ttnn::DataType dtype, ttnn::Layout layout, ttnn::Shape shape) {
    return {std::move(shape), TensorLayout(dtype, PageConfig(layout), MemoryConfig{})};
}

ttnn::Tensor zeros(ttnn::MeshDevice& device, std::uint32_t rows, std::uint32_t width) {
    return ttnn::zeros(
        ttnn::Shape({1, 1, rows, width}),
        ttnn::DataType::FLOAT32,
        ttnn::Layout::ROW_MAJOR,
        std::ref(device),
        MemoryConfig{});
}

ttnn::Tensor ids(ttnn::MeshDevice& device, std::uint32_t n) {
    std::vector<std::uint32_t> v(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        v[i] = i;
    }
    return ttnn::Tensor::from_vector(
        v, spec(ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR, ttnn::Shape({n})), &device);
}

void check_layout(const Qwen4Args& a, int sets) {
    const auto gdn = std::count(a.layer_types.begin(), a.layer_types.end(), "linear_attention");
    if (sets < 1 || a.linear_num_key_heads != 16 || a.linear_num_value_heads != static_cast<int>(kHeads) ||
        a.linear_key_head_dim != ops::kGdnHeadDim || a.linear_value_head_dim != ops::kGdnHeadDim ||
        a.linear_conv_kernel_dim != 4 || gdn != kGdnLayers) {
        throw std::invalid_argument(
            "qwen4 GdnState: " + std::to_string(sets) + " sets, " + std::to_string(gdn) +
            " linear_attention layers, key heads " + std::to_string(a.linear_num_key_heads) + ", value heads " +
            std::to_string(a.linear_num_value_heads) + ", head dims " + std::to_string(a.linear_key_head_dim) + "/" +
            std::to_string(a.linear_value_head_dim) + ", conv kernel " + std::to_string(a.linear_conv_kernel_dim) +
            ": the state is laid out for >= 1 set, 30 layers, 16/32 heads of 128, kernel 4");
    }
}

}  // namespace

GdnState::GdnState(const Qwen4Args& args, ttnn::MeshDevice& device, int sets) : device_(&device), sets_(sets) {
    check_layout(args, sets);
    for (std::size_t L = 0; L < args.layer_types.size(); ++L) {
        index_.push_back(args.layer_types[L] == "linear_attention" ? gdn_index(args, static_cast<int>(L)) : -1);
    }
    const auto n = static_cast<std::uint32_t>(sets);
    for (int i = 0; i < kGdnLayers; ++i) {
        recurrent_.push_back(ttnn::create_device_tensor(
            spec(
                ttnn::DataType::FLOAT32,
                ttnn::Layout::TILE,
                ttnn::Shape({n, kHeads, ops::kGdnHeadDim, ops::kGdnHeadDim})),
            &device));
        conv_.push_back(ttnn::create_device_tensor(
            spec(
                ttnn::DataType::FLOAT32, ttnn::Layout::ROW_MAJOR, ttnn::Shape({1, 1, ops::kGdnHistory * n, kChannels})),
            &device));
        recurrent_rows_.push_back(dense::page_view(
            recurrent_.back(), ttnn::Shape({1, 1, kSetPages * n, kPageFloats}), 0, ttnn::Layout::ROW_MAJOR));
    }
    zero512_ = zeros(device, kSetPages, kPageFloats);
    ids512_ = ids(device, kSetPages);
    zero3_ = zeros(device, ops::kGdnHistory, kChannels);
    ids3_ = ids(device, ops::kGdnHistory);
    // Zero-filled on the device: ttnn::zeros of the states would build host buffers of their size.
    for (int s = 0; s < sets; ++s) {
        reset(s);
    }
}

int GdnState::index(int layer) const {
    if (layer < 0 || static_cast<std::size_t>(layer) >= index_.size() || index_[static_cast<std::size_t>(layer)] < 0) {
        throw std::invalid_argument("qwen4 GdnState: layer " + std::to_string(layer) + " is not a GDN layer");
    }
    return index_[static_cast<std::size_t>(layer)];
}

const ttnn::Tensor& GdnState::recurrent(int layer) const { return recurrent_[static_cast<std::size_t>(index(layer))]; }

const ttnn::Tensor& GdnState::conv(int layer) const { return conv_[static_cast<std::size_t>(index(layer))]; }

void GdnState::reset(int set) {
    if (set < 0 || set >= sets_) {
        throw std::invalid_argument(
            "qwen4 GdnState::reset: set " + std::to_string(set) + " outside [0, " + std::to_string(sets_) + ")");
    }
    const auto s = static_cast<std::uint32_t>(set);
    for (int i = 0; i < kGdnLayers; ++i) {
        ops::write_rows(zero512_, ids512_, recurrent_rows_[static_cast<std::size_t>(i)], kSetPages * s);
        ops::write_rows(zero3_, ids3_, conv_[static_cast<std::size_t>(i)], ops::kGdnHistory * s);
    }
}

std::size_t GdnState::check(int set, int layer, std::size_t recurrent, std::size_t conv) const {
    const auto i = static_cast<std::size_t>(index(layer));
    if (set < 0 || set >= sets_) {
        throw std::invalid_argument(
            "qwen4 GdnState: set " + std::to_string(set) + " outside [0, " + std::to_string(sets_) + ")");
    }
    if (recurrent != kRecurrentFloats || conv != kConvFloats) {
        throw std::invalid_argument(
            "qwen4 GdnState: spans of " + std::to_string(recurrent) + " and " + std::to_string(conv) +
            " floats, not [32, 128, 128] and [3, 8192]");
    }
    return i;
}

void GdnState::read(int set, int layer, std::span<float> recurrent, std::span<float> conv) const {
    const std::size_t i = check(set, layer, recurrent.size(), conv.size());
    const ttnn::Tensor view = dense::page_view(
        recurrent_[i],
        ttnn::Shape({1, kHeads, ops::kGdnHeadDim, ops::kGdnHeadDim}),
        std::uint64_t{kSetPages} * static_cast<std::uint64_t>(set));
    const std::vector<float> host = view.to_vector<float>();
    std::copy(host.begin(), host.end(), recurrent.begin());
    auto& q = device_->mesh_command_queue(0);
    ttnn::copy_to_host(
        q,
        conv_[i],
        reinterpret_cast<std::byte*>(conv.data()),
        BufferRegion{
            ops::kGdnHistory * static_cast<std::size_t>(set) * kConvRowBytes, ops::kGdnHistory * kConvRowBytes},
        false);
    tt::tt_metal::distributed::Finish(q);
}

void GdnState::write(int set, int layer, std::span<const float> recurrent, std::span<const float> conv) {
    const std::size_t i = check(set, layer, recurrent.size(), conv.size());
    ttnn::Tensor view = dense::page_view(
        recurrent_[i],
        ttnn::Shape({1, kHeads, ops::kGdnHeadDim, ops::kGdnHeadDim}),
        std::uint64_t{kSetPages} * static_cast<std::uint64_t>(set));
    ttnn::copy_to_device(
        ttnn::Tensor::from_vector(std::vector<float>(recurrent.begin(), recurrent.end()), view.tensor_spec()),
        view,
        ttnn::QueueId(0));
    auto& q = device_->mesh_command_queue(0);
    ttnn::copy_to_device(
        q,
        reinterpret_cast<const std::byte*>(conv.data()),
        conv_[i],
        BufferRegion{
            ops::kGdnHistory * static_cast<std::size_t>(set) * kConvRowBytes, ops::kGdnHistory * kConvRowBytes});
    tt::tt_metal::distributed::Finish(q);
}

std::unique_ptr<GdnState> make_gdn_state(
    const Qwen4Args& args, ttnn::MeshDevice& device, int sets, const std::optional<std::vector<int>>& layers) {
    if (layers && std::none_of(layers->begin(), layers->end(), [&](int L) {
            return L >= 0 && static_cast<std::size_t>(L) < args.layer_types.size() &&
                   args.layer_types[static_cast<std::size_t>(L)] == "linear_attention";
        })) {
        return nullptr;
    }
    return std::make_unique<GdnState>(args, device, sets);
}

}  // namespace ttiom::models::qwen4
