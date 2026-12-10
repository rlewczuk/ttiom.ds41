// SPDX-License-Identifier: Apache-2.0

#include "dense/rope.hpp"

#include <cmath>
#include <cstddef>
#include <algorithm>
#include <functional>
#include <thread>
#include <utility>
#include <vector>

#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/embedding/embedding.hpp>
#include <ttnn/operations/experimental/slice_write/slice_write.hpp>
#include <ttnn/operations/experimental/transformer/rotary_embedding_llama/rotary_embedding_llama.hpp>

#include "dense/compute_config.hpp"
#include "dense/tensor_helpers.hpp"

namespace ttiom::dense {

namespace {

// A DRAM-interleaved bf16 device tensor holding `host` (row-major values; tilized for TILE).
ttnn::Tensor from_vector(
    ttnn::MeshDevice& device, std::vector<bfloat16> host, const ttnn::Shape& shape, ttnn::Layout layout) {
    const tt::tt_metal::TensorSpec spec(
        shape,
        tt::tt_metal::TensorLayout(
            ttnn::DataType::BFLOAT16, tt::tt_metal::PageConfig(layout), tt::tt_metal::MemoryConfig{}));
    return ttnn::Tensor::from_vector(std::move(host), spec, &device);
}

// fn(begin, end) over [0, count) rows: on up to 8 threads for long tables (QSA's holder builds 131,072-row tables, ~0.3
// s on one thread), else inline. Each row is written by one call, so the result does not depend on the split.
void for_rows(std::int64_t count, const std::function<void(std::int64_t, std::int64_t)>& fn) {
    constexpr std::int64_t kMinRows = 4'096;  // per thread
    const auto hw = static_cast<std::int64_t>(std::max(1U, std::thread::hardware_concurrency()));
    const std::int64_t threads = std::clamp<std::int64_t>(count / kMinRows, 1, std::min<std::int64_t>(8, hw));
    if (threads == 1) {
        fn(0, count);
        return;
    }
    std::vector<std::jthread> pool;
    const std::int64_t per = (count + threads - 1) / threads;
    for (std::int64_t t = 0; t < threads; ++t) {
        const std::int64_t begin = t * per;
        const std::int64_t end = std::min(count, begin + per);
        if (begin < end) {
            pool.emplace_back(fn, begin, end);
        }
    }
}

}  // namespace

std::vector<float> rope_values(const RopeFreqs& freqs, bool sine, std::int64_t first_pos, std::int64_t count) {
    std::vector<float> table(static_cast<std::size_t>(count) * kRopeDim);
    for_rows(count, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t r = begin; r < end; ++r) {
            const auto pos = static_cast<float>(first_pos + r);  // exact below 2^24
            float* row = &table[static_cast<std::size_t>(r) * kRopeDim];
            for (std::size_t i = 0; i < kRopeDim / 2; ++i) {
                const auto angle = static_cast<double>(pos * freqs[i]);  // torch.outer in fp32
                row[2 * i] = row[(2 * i) + 1] = static_cast<float>(sine ? std::sin(angle) : std::cos(angle));
            }
        }
    });
    return table;
}

std::vector<bfloat16> rope_table(const RopeFreqs& freqs, bool sine, std::int64_t first_pos, std::int64_t count) {
    const std::vector<float> values = rope_values(freqs, sine, first_pos, count);
    std::vector<bfloat16> table(values.size());
    for_rows(count, [&](std::int64_t begin, std::int64_t end) {
        const auto b = static_cast<std::size_t>(begin) * kRopeDim, e = static_cast<std::size_t>(end) * kRopeDim;
        for (std::size_t k = b; k < e; ++k) {
            table[k] = bfloat16(values[k]);  // rounds to nearest even
        }
    });
    return table;
}

ttnn::Tensor upload_rope_table(ttnn::MeshDevice& device, const RopeFreqs& freqs, bool sine, std::int64_t n) {
    return from_vector(
        device,
        rope_table(freqs, sine, 0, n),
        ttnn::Shape({static_cast<std::uint32_t>(n), kRopeDim}),
        ttnn::Layout::ROW_MAJOR);
}

std::vector<bfloat16> trans_matrix(bool inverse) {
    constexpr int n = 32;
    std::vector<bfloat16> m(std::size_t{n} * n, bfloat16(0.0f));
    for (int i = 0; i < n; i += 2) {
        const float sign = inverse ? -1.0f : 1.0f;
        m[(static_cast<std::size_t>(i) * n) + i + 1] = bfloat16(sign);
        m[(static_cast<std::size_t>(i + 1) * n) + i] = bfloat16(-sign);
    }
    return m;
}

ttnn::Tensor upload_trans_mat(ttnn::MeshDevice& device, bool inverse) {
    return from_vector(device, trans_matrix(inverse), ttnn::Shape({1, 1, 32, 32}), ttnn::Layout::TILE);
}

void gather_cos_sin(const RopeTables& tables, const ttnn::Tensor& pos, ttnn::Tensor& cos, ttnn::Tensor& sin) {
    for (auto [table, out] : {std::pair{&tables.cos, &cos}, std::pair{&tables.sin, &sin}}) {
        ttnn::embedding(
            pos,
            *table,
            std::nullopt,
            ttnn::Layout::TILE,
            ttnn::prim::EmbeddingsType::GENERIC,
            std::nullopt,
            std::nullopt,
            *out);
    }
}

RopeScratch rope_scratch(ttnn::MeshDevice& device, std::uint32_t heads, std::uint32_t R) {
    if (R == 32) {
        return {};
    }
    return {
        .rot = ttnn::zeros(
            ttnn::Shape({1, heads, R, kRopeDim}),
            ttnn::DataType::BFLOAT16,
            ttnn::Layout::TILE,
            std::ref(device),
            tt::tt_metal::MemoryConfig{})};
}

void rope(
    const ttnn::Tensor& x,
    const ttnn::Tensor& cos,
    const ttnn::Tensor& sin,
    const ttnn::Tensor& trans_mat,
    const RopeScratch& scratch) {
    constexpr std::uint32_t kRow = 1024;  // bf16 values per 2,048-B page: one tile
    const auto& shape = x.logical_shape();
    const std::uint32_t groups = shape[1] * shape[2] / 32;  // tile rows
    const std::uint32_t tiles = shape[3] / 32;              // tile columns per head
    constexpr std::uint32_t rope_tiles = kRopeDim / 32;
    const auto rows = [&](const ttnn::Tensor& t, std::uint32_t n) {
        return page_view(t, ttnn::Shape({1, groups, n, kRow}), 0, ttnn::Layout::ROW_MAJOR);
    };
    const ttsl::SmallVector<std::uint32_t> begin{0, 0, tiles - rope_tiles, 0}, end{1, groups, tiles, kRow};
    const ttsl::SmallVector<std::uint32_t> step{1, 1, 1, 1};
    ttnn::Tensor rot, rot_rows;  // rot_rows: the transient slice, which rot views
    if (scratch.rot) {
        ttnn::slice(rows(x, tiles), begin, end, step, std::nullopt, rows(*scratch.rot, rope_tiles));
        rot = *scratch.rot;
    } else {  // a fresh interleaved tensor in x's memory (DRAM or L1): its page 0 is in bank 0, as page_view needs
        rot_rows = ttnn::slice(rows(x, tiles), begin, end, step);
        rot = page_view(rot_rows, ttnn::Shape({1, shape[1], shape[2], kRopeDim}));
    }
    const ttnn::Tensor rotated = ttnn::experimental::rotary_embedding_llama(
        rot, cos, sin, trans_mat, false, std::nullopt, matmul_config(tt::tt_metal::MathFidelity::HiFi4));
    ttnn::Tensor out = rows(x, tiles);
    ttnn::experimental::slice_write(rows(rotated, rope_tiles), out, begin, end, step);
}

}  // namespace ttiom::dense
