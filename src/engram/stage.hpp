// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <map>
#include <memory>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/engram/engram.hpp"
#include "ttiom/perf/breakdown.hpp"

namespace ttiom::engram::detail {

// One step shape's staging (R = decode_rows or chunk_tokens), allocated in prepare.
struct Shape {
    int R = 0;
    std::map<int, ttnn::Tensor> staging;  // by layer: [1,1,R,width] bf16 ROW_MAJOR, zero-filled; valid rows of the step
    std::map<int, int> staged_rows;       // by layer: the rows the last upload wrote, so rows turned padding are zeroed
};

struct State {
    std::uint32_t width = 0;  // the staging's values per token: the source's row width
    ttnn::MeshDevice* device = nullptr;
    int chunk_tokens = 0;
    std::vector<std::unique_ptr<Shape>> shapes;
    std::vector<std::byte> zeros;          // one chunk of staging rows of zeros, the source of padding writes
    perf::Breakdown* breakdown = nullptr;  // Config::breakdown

    Shape& shape(int R);  // std::out_of_range for a shape prepare did not allocate
    const Shape& shape(int R) const;
};

}  // namespace ttiom::engram::detail
