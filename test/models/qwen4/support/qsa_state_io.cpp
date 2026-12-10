// SPDX-License-Identifier: Apache-2.0

#include "qsa_state_io.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_buffer.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/tensor_helpers.hpp"
#include "rope_permutation.hpp"
#include "ttiom/ops/row_write.hpp"
#include "ttiom/ops/tile_row_write.hpp"

namespace ttiom::test::qwen4 {

namespace {

namespace q = models::qwen4;
using tt::tt_metal::BufferRegion;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::PageConfig;
using tt::tt_metal::TensorLayout;
using tt::tt_metal::TensorSpec;

constexpr std::int64_t kKvHeads = 2, kHeadDim = 256, kIndexDim = 128, kPool = 4, kSlots = 3, kRot = 64;

std::uint32_t u32(std::int64_t v) { return static_cast<std::uint32_t>(v); }
std::size_t sz(std::int64_t v) { return static_cast<std::size_t>(v); }
std::int64_t tile_rows(std::int64_t rows) { return (rows + 31) / 32; }

TensorSpec spec(ttnn::DataType dtype, ttnn::Layout layout, ttnn::Shape shape) {
    return {std::move(shape), TensorLayout(dtype, PageConfig(layout), MemoryConfig{})};
}

std::uint16_t bf16_bits(float x) {  // nearest even
    const auto b = std::bit_cast<std::uint32_t>(x);
    return static_cast<std::uint16_t>((b + 0x7FFF + ((b >> 16) & 1)) >> 16);
}

// [rows, width] floats → a [1, 1, rows, width] bf16 ROW_MAJOR device tensor, each value rounded to nearest even.
ttnn::Tensor bf16_rows(ttnn::MeshDevice& device, const std::vector<float>& v, std::int64_t width) {
    std::vector<bfloat16> b(v.size());
    for (std::size_t j = 0; j < v.size(); ++j) {
        const std::uint16_t bits = bf16_bits(v[j]);
        std::memcpy(&b[j], &bits, sizeof bits);
    }
    const auto rows = u32(static_cast<std::int64_t>(v.size()) / width);
    return ttnn::Tensor::from_vector(
        std::move(b),
        spec(ttnn::DataType::BFLOAT16, ttnn::Layout::ROW_MAJOR, ttnn::Shape({1, 1, rows, u32(width)})),
        &device);
}

ttnn::Tensor ids(ttnn::MeshDevice& device, std::vector<std::uint32_t> v) {
    const auto n = u32(static_cast<std::int64_t>(v.size()));
    return ttnn::Tensor::from_vector(
        std::move(v), spec(ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR, ttnn::Shape({n})), &device);
}

void check(const q::QsaState& s, int i, int set, std::int64_t R, const char* what) {
    (void)s.k(i);  // throws outside [0, 10)
    if (set < 0 || set >= s.sets() || R < 0 || R > s.S()) {
        throw std::invalid_argument(
            std::string(what) + ": set " + std::to_string(set) + " of " + std::to_string(s.sets()) + ", R " +
            std::to_string(R) + " of S " + std::to_string(s.S()));
    }
}

// The tile pages [first, first + n) of t as bytes.
std::vector<std::byte> pages(const ttnn::Tensor& t, std::int64_t first, std::int64_t n) {
    const std::size_t page = t.tensor_spec().compute_page_size_bytes();
    std::vector<std::byte> out(sz(n) * page);
    if (n > 0) {
        auto& queue = t.device()->mesh_command_queue(0);
        ttnn::copy_to_host(queue, t, out.data(), BufferRegion{sz(first) * page, out.size()}, false);
        tt::tt_metal::distributed::Finish(queue);
    }
    return out;
}

// Tile pages holding rows [0, 32·tr) of a [.., width] TILE tensor in `dtype` → those rows as floats.
std::vector<float> decode(const std::vector<std::byte>& bytes, ttnn::DataType dtype, std::int64_t width) {
    if (bytes.empty()) {
        return {};
    }
    const auto page = static_cast<std::int64_t>(tile_page_bytes(dtype));
    const std::int64_t tr = static_cast<std::int64_t>(bytes.size()) / page / (width / 32);
    const TensorSpec s = spec(dtype, ttnn::Layout::TILE, ttnn::Shape({1, 1, u32(tr * 32), u32(width)}));
    if (dtype == ttnn::DataType::BFLOAT16) {
        std::vector<bfloat16> v(bytes.size() / 2);
        std::memcpy(v.data(), bytes.data(), bytes.size());
        return ttnn::Tensor(tt::tt_metal::HostBuffer(std::move(v)), s).to_vector<float>();
    }
    std::vector<std::uint32_t> v(bytes.size() / 4);
    std::memcpy(v.data(), bytes.data(), bytes.size());
    return ttnn::Tensor(tt::tt_metal::HostBuffer(std::move(v)), s).to_vector<float>();
}

}  // namespace

std::size_t tile_page_bytes(ttnn::DataType dtype) {
    switch (dtype) {
        case ttnn::DataType::BFLOAT16: return 2048;
        case ttnn::DataType::BFLOAT8_B: return 1088;
        default: throw std::invalid_argument("tile_page_bytes: a dtype other than BFLOAT16 or BFLOAT8_B");
    }
}

std::vector<std::pair<std::size_t, std::size_t>> tile_row_bytes(ttnn::DataType dtype, int r) {
    if (r < 0 || r >= 32) {
        throw std::invalid_argument("tile_row_bytes: row " + std::to_string(r) + " outside [0, 32)");
    }
    const auto f0 = static_cast<std::size_t>(2 * (r / 16)), row = static_cast<std::size_t>(r % 16);
    std::vector<std::pair<std::size_t, std::size_t>> out;
    if (tile_page_bytes(dtype) == 2048) {
        for (const std::size_t f : {f0, f0 + 1}) {
            out.emplace_back((f * 512) + (row * 32), 32);
        }
        return out;
    }
    for (const std::size_t f : {f0, f0 + 1}) {
        out.emplace_back((f * 16) + row, 1);
    }
    for (const std::size_t f : {f0, f0 + 1}) {
        out.emplace_back(64 + (f * 256) + (row * 16), 16);
    }
    return out;
}

QsaRows golden_qsa_rows(const Golden& g, int layer, std::int64_t R) {
    QsaRows rows{.R = R};
    if (R > 0) {
        rows.k = g.kv(layer, "qsa.k", 0, R).data;
        rows.v = g.kv(layer, "qsa.v", 0, R).data;
    }
    const HostTensor<float> keys = g.state(R, layer, "indexer.keys");
    const auto pooled = sz(R / kPool * kIndexDim);
    if (keys.data.size() < pooled) {
        throw std::runtime_error(
            "golden_qsa_rows: indexer.keys holds " + std::to_string(keys.data.size()) + " values, not " +
            std::to_string(pooled));
    }
    rows.pooled.assign(keys.data.begin(), keys.data.begin() + static_cast<std::ptrdiff_t>(pooled));
    const HostTensor<float> tail = g.state(R, layer, "indexer.tail");
    const std::int64_t width = tail.shape.size() == 2 ? tail.shape[1] : 0;
    if (width < kIndexDim || tail.rows() < kPool) {
        throw std::runtime_error("golden_qsa_rows: indexer.tail is not [4, >= 128]");
    }
    for (std::int64_t j = 0; j < R % kPool; ++j) {
        const auto row = tail.data.begin() + static_cast<std::ptrdiff_t>(j * width);
        rows.tail.insert(rows.tail.end(), row, row + kIndexDim);
    }
    return rows;
}

void load_qsa_rows(q::QsaState& s, int i, int set, const QsaRows& rows) {
    const std::int64_t R = rows.R;
    check(s, i, set, R, "load_qsa_rows");
    const std::int64_t blocks = R / kPool, slots = R % kPool;
    if (rows.k.size() != sz(R * kKvHeads * kHeadDim) || rows.v.size() != rows.k.size() ||
        rows.pooled.size() != sz(blocks * kIndexDim) || rows.tail.size() != sz(slots * kIndexDim)) {
        throw std::invalid_argument("load_qsa_rows: spans not [R, 2, 256], [⌊R/4⌋, 128], [R mod 4, 128]");
    }
    ttnn::MeshDevice& device = *s.k(i).device();
    const std::int64_t S = s.S(), N = s.sets(), u = set;
    if (R > 0) {
        // [R, 2, 256] → head-major [2R, 256]: row g·R + p, at (2u + g)·S + p of the [1, 1, 2NS, 256] view.
        std::vector<float> k = rows.k;
        permute_rows(k, static_cast<int>(kHeadDim), static_cast<int>(kRot));
        std::vector<float> hk(k.size()), hv(k.size());
        std::vector<std::uint32_t> targets(sz(2 * R));
        for (std::int64_t g = 0; g < kKvHeads; ++g) {
            for (std::int64_t p = 0; p < R; ++p) {
                const auto from = k.begin() + static_cast<std::ptrdiff_t>(((p * kKvHeads) + g) * kHeadDim);
                const auto at = static_cast<std::ptrdiff_t>(((g * R) + p) * kHeadDim);
                std::copy_n(from, kHeadDim, hk.begin() + at);
                std::copy_n(
                    rows.v.begin() + static_cast<std::ptrdiff_t>(((p * kKvHeads) + g) * kHeadDim),
                    kHeadDim,
                    hv.begin() + at);
                targets[sz((g * R) + p)] = u32(((2 * u + g) * S) + p);
            }
        }
        const ttnn::Tensor rows_t = ids(device, targets);
        for (const auto& [host, dst] : {std::pair{&hk, &s.k(i)}, std::pair{&hv, &s.v(i)}}) {
            const ttnn::Tensor view =
                ::ttiom::dense::page_view(*dst, ttnn::Shape({1, 1, u32(2 * N * S), u32(kHeadDim)}));
            const ttnn::Tensor src = bf16_rows(device, *host, kHeadDim);
            ops::write_tile_rows(src, rows_t, view);
            tt::tt_metal::distributed::Finish(device.mesh_command_queue(0));
        }
    }
    if (blocks > 0) {
        std::vector<float> pooled = rows.pooled;
        permute_rows(pooled, static_cast<int>(kIndexDim), static_cast<int>(kRot));
        std::vector<std::uint32_t> targets(sz(blocks));
        std::iota(targets.begin(), targets.end(), u32(u * S / kPool));
        const ttnn::Tensor src = bf16_rows(device, pooled, kIndexDim);
        ops::write_tile_rows(src, ids(device, targets), s.pooled(i));
        tt::tt_metal::distributed::Finish(device.mesh_command_queue(0));
    }
    if (slots > 0) {
        std::vector<float> tail = rows.tail;
        permute_rows(tail, static_cast<int>(kIndexDim), static_cast<int>(kRot));
        std::vector<std::uint32_t> targets(sz(slots));
        std::iota(targets.begin(), targets.end(), 0U);
        const ttnn::Tensor src = ttnn::Tensor::from_vector(
            std::move(tail),
            spec(ttnn::DataType::FLOAT32, ttnn::Layout::ROW_MAJOR, ttnn::Shape({1, 1, u32(slots), u32(kIndexDim)})),
            &device);
        ops::write_rows(src, ids(device, targets), s.tail(i), u32(kSlots * u));
        tt::tt_metal::distributed::Finish(device.mesh_command_queue(0));
    }
}

QsaBytes read_qsa_bytes(const q::QsaState& s, int i, int set, std::int64_t R) {
    check(s, i, set, R, "read_qsa_bytes");
    const std::int64_t S = s.S(), u = set;
    const std::int64_t kv_tiles = kHeadDim / 32, index_tiles = kIndexDim / 32;
    QsaBytes b;
    const std::int64_t tr = tile_rows(R);
    for (std::int64_t g = 0; g < kKvHeads; ++g) {
        const std::int64_t first = ((2 * u) + g) * (S / 32) * kv_tiles;
        const std::vector<std::byte> k = pages(s.k(i), first, tr * kv_tiles);
        const std::vector<std::byte> v = pages(s.v(i), first, tr * kv_tiles);
        b.k.insert(b.k.end(), k.begin(), k.end());
        b.v.insert(b.v.end(), v.begin(), v.end());
    }
    b.pooled = pages(s.pooled(i), u * S / kPool / 32 * index_tiles, tile_rows(R / kPool) * index_tiles);
    constexpr std::size_t kRowBytes = kIndexDim * sizeof(float);
    b.tail.resize(kSlots * kRowBytes);
    auto& queue = s.tail(i).device()->mesh_command_queue(0);
    ttnn::copy_to_host(queue, s.tail(i), b.tail.data(), BufferRegion{sz(kSlots * u) * kRowBytes, b.tail.size()}, false);
    tt::tt_metal::distributed::Finish(queue);
    return b;
}

QsaRows read_qsa_rows(const q::QsaState& s, int i, int set, std::int64_t R) {
    const QsaBytes b = read_qsa_bytes(s, i, set, R);
    const ttnn::DataType dtype = s.format().dtype;
    QsaRows rows{.R = R};
    rows.k.resize(sz(R * kKvHeads * kHeadDim));
    rows.v.resize(rows.k.size());
    const std::size_t head = b.k.size() / 2;
    for (std::int64_t g = 0; g < kKvHeads; ++g) {
        const auto part = [&](const std::vector<std::byte>& all) {
            return decode(
                std::vector<std::byte>(
                    all.begin() + static_cast<std::ptrdiff_t>(sz(g) * head),
                    all.begin() + static_cast<std::ptrdiff_t>(sz(g + 1) * head)),
                dtype,
                kHeadDim);
        };
        const std::vector<float> k = part(b.k), v = part(b.v);
        for (std::int64_t p = 0; p < R; ++p) {
            const auto from = static_cast<std::ptrdiff_t>(p * kHeadDim);
            const auto at = static_cast<std::ptrdiff_t>(((p * kKvHeads) + g) * kHeadDim);
            std::copy_n(k.begin() + from, kHeadDim, rows.k.begin() + at);
            std::copy_n(v.begin() + from, kHeadDim, rows.v.begin() + at);
        }
    }
    unpermute_rows(rows.k, static_cast<int>(kHeadDim), static_cast<int>(kRot));
    const std::vector<float> pooled = decode(b.pooled, dtype, kIndexDim);
    rows.pooled.assign(pooled.begin(), pooled.begin() + static_cast<std::ptrdiff_t>(R / kPool * kIndexDim));
    unpermute_rows(rows.pooled, static_cast<int>(kIndexDim), static_cast<int>(kRot));
    rows.tail.resize(b.tail.size() / sizeof(float));
    std::memcpy(rows.tail.data(), b.tail.data(), b.tail.size());
    unpermute_rows(rows.tail, static_cast<int>(kIndexDim), static_cast<int>(kRot));
    return rows;
}

std::vector<float> tie_scores(const std::vector<std::uint32_t>& windows, std::uint32_t T) {
    const std::size_t rows = windows.size() / 2;
    std::vector<float> scores(rows * T, 8.0F);
    for (std::size_t r = 0; r < rows; ++r) {
        const std::uint32_t start = windows[2 * r], len = windows[(2 * r) + 1];
        const auto value = [len](std::uint32_t o) -> float {
            switch (len) {
                case 7: return o % 2 == 0 ? 2 : 1;
                case 512: return 1;
                case 513: return o % 3 == 0 ? 2 : 1;
                case 4096: return o % 64 == 0 ? 3 : (o % 5 == 1 ? 2 : 1);
                default: throw std::invalid_argument("tie_scores: window length " + std::to_string(len));
            }
        };
        if (len == 0) {
            continue;
        }
        if (start + len > T) {
            throw std::invalid_argument("tie_scores: a window past T");
        }
        for (std::uint32_t o = 0; o < len; ++o) {
            scores[(r * T) + start + o] = value(o);
        }
    }
    return scores;
}

std::vector<std::vector<float>> expected_top_values(
    const std::vector<float>& scores, const std::vector<std::uint32_t>& windows, std::uint32_t T, std::uint32_t k) {
    const std::size_t rows = windows.size() / 2;
    std::vector<std::vector<float>> top(rows);
    for (std::size_t r = 0; r < rows; ++r) {
        const std::uint32_t start = windows[2 * r], len = windows[(2 * r) + 1];
        const auto first = scores.begin() + static_cast<std::ptrdiff_t>((r * T) + start);
        std::vector<float> v(first, first + len);
        std::sort(v.begin(), v.end(), std::greater<>());
        v.resize(std::min<std::size_t>(k, v.size()));
        top[r] = std::move(v);
    }
    return top;
}

}  // namespace ttiom::test::qwen4
