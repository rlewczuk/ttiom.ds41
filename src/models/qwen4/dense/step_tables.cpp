// SPDX-License-Identifier: Apache-2.0

#include "models/qwen4/dense/step_tables.hpp"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <utility>

#include <tt-metalium/mesh_device.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

namespace ttiom::models::qwen4 {

StepTables::StepTables(ttnn::MeshDevice& device, int R) : device_(&device), R_(R) {
    if (R < 1) {
        throw std::invalid_argument("qwen4 step tables: R must be positive");
    }
}

const ttnn::Tensor& StepTables::add(std::string name, std::vector<std::uint32_t> shape) {
    if (std::any_of(tables_.begin(), tables_.end(), [&](const Table& t) { return t.name == name; })) {
        throw std::invalid_argument("qwen4 step tables: " + name + " is taken");
    }
    const tt::tt_metal::TensorSpec spec(
        ttnn::Shape(shape),
        tt::tt_metal::TensorLayout(
            ttnn::DataType::UINT32, tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR), tt::tt_metal::MemoryConfig{}));
    std::vector<std::uint32_t> zeros(spec.logical_shape().volume(), 0);
    Table t{
        .name = std::move(name),
        .tensor = ttnn::Tensor::from_vector(zeros, spec, device_),
        .written = zeros,
        .hosts = std::vector<std::vector<std::uint32_t>>(static_cast<std::size_t>(chunks_), zeros)};
    tables_.push_back(std::move(t));
    return tables_.back().tensor;
}

StepTables::Table& StepTables::find(std::string_view name) {
    const auto it = std::find_if(tables_.begin(), tables_.end(), [&](const Table& t) { return t.name == name; });
    if (it == tables_.end()) {
        throw std::out_of_range("qwen4 step tables: no table " + std::string(name));
    }
    return *it;
}

const StepTables::Table& StepTables::find(std::string_view name) const {
    return const_cast<StepTables*>(this)->find(name);  // NOLINT(cppcoreguidelines-pro-type-const-cast)
}

const ttnn::Tensor& StepTables::tensor(std::string_view name) const { return find(name).tensor; }

bool StepTables::contains(std::string_view name) const {
    return std::any_of(tables_.begin(), tables_.end(), [&](const Table& t) { return t.name == name; });
}

void StepTables::chunks(int n) {
    if (n < 1) {
        throw std::invalid_argument("qwen4 step tables: a step of no chunks");
    }
    for (Table& t : tables_) {
        if (t.hosts.size() < static_cast<std::size_t>(n)) {
            t.hosts.resize(static_cast<std::size_t>(n), t.written);
        }
    }
    chunks_ = n;
}

std::vector<std::uint32_t>& StepTables::host(std::string_view name, int chunk) {
    if (chunk < 0 || chunk >= chunks_) {
        throw std::out_of_range("qwen4 step tables: chunk " + std::to_string(chunk) + " of " + std::to_string(chunks_));
    }
    return find(name).hosts[static_cast<std::size_t>(chunk)];
}

const std::vector<std::uint32_t>& StepTables::host(std::string_view name, int chunk) const {
    return const_cast<StepTables*>(this)->host(name, chunk);  // NOLINT(cppcoreguidelines-pro-type-const-cast)
}

std::size_t StepTables::write(int chunk) {
    if (chunk < 0 || chunk >= chunks_) {
        throw std::out_of_range("qwen4 step tables: chunk " + std::to_string(chunk) + " of " + std::to_string(chunks_));
    }
    std::size_t writes = 0;
    for (Table& t : tables_) {
        const std::vector<std::uint32_t>& host = t.hosts[static_cast<std::size_t>(chunk)];
        if (host == t.written) {
            continue;
        }
        if (host.size() != t.written.size()) {
            throw std::invalid_argument("qwen4 step tables: " + t.name + "'s host values changed size");
        }
        ttnn::copy_to_device(device_->mesh_command_queue(0), reinterpret_cast<const std::byte*>(host.data()), t.tensor);
        std::copy(host.begin(), host.end(), t.written.begin());
        ++writes;
    }
    return writes;
}

}  // namespace ttiom::models::qwen4
