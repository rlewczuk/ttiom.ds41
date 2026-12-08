// SPDX-License-Identifier: Apache-2.0

#include "dense/tensor_helpers.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/tensor/mesh_tensor.hpp>

namespace ttiom::dense {

namespace {

// fp32 → bf16 bits, round to nearest even; NaN stays a quiet NaN.
std::uint16_t to_bf16(float v) {
    const std::uint32_t b = std::bit_cast<std::uint32_t>(v);
    if (std::isnan(v)) {
        return static_cast<std::uint16_t>((b >> 16) | 0x40U);
    }
    return static_cast<std::uint16_t>((b + 0x7FFFU + ((b >> 16) & 1U)) >> 16);
}

float from_bf16(std::uint16_t h) { return std::bit_cast<float>(std::uint32_t{h} << 16); }

}  // namespace

void split_bf16(std::span<const float> v, std::span<std::uint16_t> hi, std::span<std::uint16_t> lo) {
    if (hi.size() != v.size() || lo.size() != v.size()) {
        throw std::invalid_argument("split_bf16: hi and lo must have v's size");
    }
    for (std::size_t i = 0; i < v.size(); ++i) {
        hi[i] = to_bf16(v[i]);
        lo[i] = to_bf16(v[i] - from_bf16(hi[i]));
    }
}

std::vector<float> to_columns(std::span<const float> v, int n) {
    const auto un = static_cast<std::size_t>(n);
    if (n <= 0 || v.size() % un != 0) {
        throw std::invalid_argument("to_columns: size is not a multiple of n");
    }
    std::vector<float> wide(v.size() * kColumnPitch, 0.0f);
    for (std::size_t i = 0; i < v.size(); ++i) {
        wide[i * kColumnPitch] = v[i];  // row r, column c: (r·n + c)·32 = r·32n + 32c
    }
    return wide;
}

std::vector<float> from_columns(std::span<const float> v, int n) {
    const auto un = static_cast<std::size_t>(n);
    if (n <= 0 || v.size() % (un * kColumnPitch) != 0) {
        throw std::invalid_argument("from_columns: size is not a multiple of 32n");
    }
    std::vector<float> mix(v.size() / kColumnPitch);
    for (std::size_t i = 0; i < mix.size(); ++i) {
        mix[i] = v[i * kColumnPitch];
    }
    return mix;
}

ttnn::Tensor page_view(
    const ttnn::Tensor& t,
    const ttnn::Shape& shape,
    std::uint64_t first_page,
    ttnn::Layout layout,
    std::optional<ttnn::DataType> dtype) {
    const tt::tt_metal::MemoryConfig& mc = t.memory_config();
    if ((mc != tt::tt_metal::MemoryConfig{} && mc != ttnn::L1_MEMORY_CONFIG) || shape.rank() != 4) {
        throw std::invalid_argument("page_view: not a DRAM- or L1-interleaved tensor, or not a 4-D shape");
    }
    const tt::tt_metal::TensorSpec spec(
        shape, tt::tt_metal::TensorLayout(dtype.value_or(t.dtype()), tt::tt_metal::PageConfig(layout), mc));
    const auto& buffer = t.device_storage().get_mesh_buffer();
    const std::uint64_t page = t.tensor_spec().compute_page_size_bytes();
    const std::uint64_t pages = t.tensor_spec().compute_packed_buffer_size_bytes() / page;
    const std::uint64_t n = spec.compute_packed_buffer_size_bytes() / page;
    const std::uint64_t banks = buffer.device()->allocator()->get_num_banks(mc.buffer_type());
    if (spec.compute_page_size_bytes() != page || first_page % banks != 0 || first_page + n > pages) {
        throw std::invalid_argument(
            "page_view: the shape's page size differs, or its pages [" + std::to_string(first_page) + ", " +
            std::to_string(first_page + n) + ") are not within the " + std::to_string(pages) +
            " pages from a bank-aligned start");
    }
    // An interleaved buffer's page i lies at (i / banks) · page in bank i mod banks.
    const tt::tt_metal::distributed::ReplicatedBufferConfig global{.size = n * page};
    auto view = tt::tt_metal::distributed::MeshBuffer::create(
        global, buffer.device_local_config(), buffer.device(), buffer.address() + ((first_page / banks) * page));
    return ttnn::Tensor(tt::tt_metal::MeshTensor::from_buffer(std::move(*view), spec));
}

}  // namespace ttiom::dense
