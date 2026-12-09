// SPDX-License-Identifier: Apache-2.0

// Qwen's step tables (docs/MODELS.md § 6.3 item 7): named u32 ROW_MAJOR device tables, each added by its owner at
// stage construction (GR's positions and head_row by the program), with host values per chunk of a step that the
// owners fill in the host phase. A table is written only when its bytes changed.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

namespace ttiom::models::qwen4 {

class StepTables {
public:
    StepTables(ttnn::MeshDevice&, int R);
    StepTables(const StepTables&) = delete;
    StepTables& operator=(const StepTables&) = delete;

    int R() const { return R_; }

    // A table of `shape`, zero-filled on the device and in every chunk's host values; std::invalid_argument when the
    // name is taken. The tensor lives as long as the tables.
    const ttnn::Tensor& add(std::string name, std::vector<std::uint32_t> shape);
    const ttnn::Tensor& tensor(std::string_view name) const;  // std::out_of_range when absent
    bool contains(std::string_view name) const;

    // Host phase: host values for `n` chunks (allocating only when n grows), each as the last tables() left it.
    void chunks(int n);
    int chunks() const { return chunks_; }
    // Chunk c's host values of a table, its volume long; std::out_of_range for an absent name or chunk.
    std::vector<std::uint32_t>& host(std::string_view name, int chunk);
    const std::vector<std::uint32_t>& host(std::string_view name, int chunk) const;

    // Chunk c's tables whose host values differ from those last written to them (at first the zeros), each written
    // whole on CQ0, non-blocking (the host values stay until the next host phase); the number of writes.
    std::size_t write(int chunk);

private:
    struct Table {
        std::string name;
        ttnn::Tensor tensor;
        std::vector<std::uint32_t> written;             // what the tensor holds
        std::vector<std::vector<std::uint32_t>> hosts;  // by chunk
    };
    Table& find(std::string_view name);
    const Table& find(std::string_view name) const;

    ttnn::MeshDevice* device_;
    int R_;
    int chunks_ = 1;
    std::vector<Table> tables_;
};

}  // namespace ttiom::models::qwen4
