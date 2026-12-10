// SPDX-License-Identifier: Apache-2.0

#include "sessions.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <format>

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/tensor_helpers.hpp"
#include "models/deepseek/dense/kv_state.hpp"
#include "models/deepseek/dense/layer_table.hpp"
#include "models/deepseek/dense/testing.hpp"

namespace ttiom::test::dense {

namespace {

namespace testing = ttiom::models::deepseek::testing;

// Rows [first, first + n) of a ROW_MAJOR tensor, raw.
std::vector<std::byte> rows_of(const ttnn::Tensor& t, std::int64_t first, std::int64_t n) {
    const std::size_t row = std::size_t{t.logical_shape()[-1]} * t.element_size();
    std::vector<std::byte> out(static_cast<std::size_t>(n) * row);
    if (n > 0) {
        ttnn::copy_to_host(
            t.device()->mesh_command_queue(0),
            t,
            out.data(),
            tt::tt_metal::BufferRegion(static_cast<std::size_t>(first) * row, out.size()));
    }
    return out;
}

}  // namespace

Snapshot session_state(ttiom::dense::LayerStack& stack, int slot, std::int64_t position) {
    using namespace ttiom::dense;             // NOLINT(google-build-using-namespace)
    using namespace ttiom::models::deepseek;  // NOLINT(google-build-using-namespace)
    tt::tt_metal::distributed::Finish(stack.device().mesh_command_queue(0));
    KvState& kv = testing::kv_state(stack);
    const LayerTable& table = testing::layer_table(stack);
    const std::int64_t ring = table.session_ring_slots();
    const std::int64_t window = std::min<std::int64_t>(position, kWindow);
    Snapshot out;
    for (int layer = 0; layer < table.num_layers(); ++layer) {
        const LayerInfo& info = table[layer];
        const ttnn::Tensor& group_kv = kv.kv_group.at(static_cast<std::size_t>(info.kv_group));
        {
            const std::vector<std::byte> all =
                rows_of(group_kv, info.ring_base + table.session_ring_offset(slot), ring);
            const std::size_t row = all.size() / static_cast<std::size_t>(ring);
            std::vector<std::byte> rows;
            for (std::int64_t q = position - window; q < position; ++q) {
                const auto* at = &all[static_cast<std::size_t>(q % ring) * row];
                rows.insert(rows.end(), at, at + row);
            }
            out.emplace_back(std::format("ring L{}", layer), std::move(rows));
        }
        if (!info.owns_kv) {
            continue;
        }
        const KvGroup& group = table.groups()[static_cast<std::size_t>(info.kv_group)];
        const std::int64_t n = (position + info.compress_ratio - 1) / info.compress_ratio;
        out.emplace_back(
            std::format("compressed L{}", layer), rows_of(group_kv, group.compressed_base + (slot * group.stride), n));
        const ttnn::Tensor& keys = kv.index_keys.at(layer);
        out.emplace_back(std::format("index_keys L{}", layer), rows_of(keys, slot * group.stride, n));
        // The region's tiles as a page view at the region's first page (8 pages per 64 rows), as a chunk reads them.
        const ttnn::Tensor view = ttiom::dense::page_view(
            kv.index_key_tiles.at(layer),
            ttnn::Shape({1, 1, static_cast<std::uint32_t>(group.stride + 32), 128}),
            static_cast<std::uint64_t>(slot * group.stride / 8));
        std::vector<std::byte> tile_rows =
            raw_bytes(ttnn::to_layout(ttnn::typecast(view, ttnn::DataType::BFLOAT16), ttnn::Layout::ROW_MAJOR));
        tile_rows.resize(static_cast<std::size_t>(n / 32 * 32) * 128 * 2);
        out.emplace_back(std::format("tile_copy L{}", layer), std::move(tile_rows));
        if (info.compress_ratio == 2) {
            out.emplace_back(
                std::format("compressor L{}", layer),
                rows_of(kv.compressor_state.at(layer), std::int64_t{2} * slot, 2));
        }
    }
    return out;
}

std::size_t bytes_of(const Snapshot& s) {
    std::size_t n = 0;
    for (const auto& [name, bytes] : s) {
        n += bytes.size();
    }
    return n;
}

void expect_equal(const Snapshot& a, const Snapshot& b) {
    REQUIRE(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        INFO(a[i].first);
        REQUIRE(a[i].first == b[i].first);
        REQUIRE(a[i].second.size() == b[i].second.size());
        const auto diff = std::mismatch(a[i].second.begin(), a[i].second.end(), b[i].second.begin());
        if (diff.first != a[i].second.end()) {
            FAIL_CHECK("state differs first at byte " << (diff.first - a[i].second.begin()));
        }
    }
}

}  // namespace ttiom::test::dense
