// SPDX-License-Identifier: Apache-2.0

// ttiom::ops::block_norm. The `partition: …` cases are host only (dense_op_block_norm_host): the partition and the
// reducer order of block_norm_partition on several grids. The `device: …` cases (dense_op_block_norm_long) run the op
// against a host fp64 evaluation of the formula with bf16 rounding to nearest even, and against the composite it
// replaces (deepseek::block_norm), on golden s2 rows of layer 1 and the Device Pack's layers.1.attn_norm.weight, and on
// random rows up to R = 8,192 (several launches) against fp64 and the hashes of the single-program op's outputs. The
// `rows: …` case (also in dense_op_block_norm_long) checks that a row's bits do not depend on its row index. The
// `group: …` case (dense_op_block_norm_device, default) runs a grouped, zero-centred call against fp64; the `device:`
// cases on groups (long) add the other shapes, a W = G call per group, every finite zero-centred weight, rows, replays.

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/program_cache.hpp>
#include <ttnn/device.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "models/deepseek/dense/model_args.hpp"
#include "models/deepseek/dense/stages/hc_shared.hpp"
#include "dense/weights.hpp"
#include "device_fixture.hpp"
#include "golden.hpp"
#include "ops/block_norm/block_norm_detail.hpp"
#include "ops/block_norm/partition.hpp"
#include "test_paths.hpp"
#include "ttiom/loader/device_pack.hpp"
#include "ttiom/ops/block_norm.hpp"

using ttiom::ops::detail::block_norm_l1_bytes;
using ttiom::ops::detail::block_norm_partition;
using ttiom::ops::detail::BlockNormLaunch;
using ttiom::ops::detail::BlockNormPartition;
using ttiom::ops::detail::kBlockNormChunksByWidth;
using ttiom::ops::detail::kBlockNormL1Budget;
using ttiom::ops::detail::kBlockNormMinChunkTiles;

namespace {

constexpr std::pair<std::uint32_t, std::uint32_t> kGrids[] = {{11, 10}, {13, 10}, {8, 8}, {7, 9}, {1, 1}};
constexpr std::uint32_t kWidths[] = {128, 512, 1280, 2048, 2560, 5120};  // 2560: no table entry

// The launches tile the (row tile, group) pairs [0, T · NG) in order, each of at most `grid` pairs, all full but the
// last. In each launch every local unit (pair, c) is run once, each core's units are contiguous, the cores' loads
// differ by at most one, and no core gets more units than it has scale slots (C).
void check_deal(const BlockNormPartition& p, std::uint32_t grid) {
    REQUIRE(!p.launches.empty());
    std::uint32_t row_tile = 0;
    for (std::size_t k = 0; k < p.launches.size(); ++k) {
        CAPTURE(k);
        const BlockNormLaunch& l = p.launches[k];
        CHECK(l.pair0 == row_tile);
        CHECK(l.pairs >= 1);
        CHECK(l.pairs <= grid);
        if (k + 1 < p.launches.size()) {
            CHECK(l.pairs == grid);
        }
        row_tile += l.pairs;
        REQUIRE(l.first.size() == l.cores);
        REQUIRE(l.count.size() == l.cores);
        CHECK(l.cores == std::min(grid, l.pairs * p.chunks));
        CHECK(l.pairs <= l.cores);  // reducer p is core p: the launch's pairs on distinct cores
        std::uint32_t next = 0;
        std::uint32_t lo = l.count.front(), hi = l.count.front();
        for (std::uint32_t i = 0; i < l.cores; ++i) {
            CHECK(l.first[i] == next);
            next += l.count[i];
            lo = std::min(lo, l.count[i]);
            hi = std::max(hi, l.count[i]);
        }
        CHECK(next == l.pairs * p.chunks);
        CHECK(hi - lo <= 1);
        CHECK(lo >= 1);
        CHECK(hi <= p.chunks);
    }
    CHECK(row_tile == p.row_tiles * p.groups);
}

}  // namespace

TEST_CASE("partition: every unit once, C fixed by (W, grid), L1 within budget") {
    for (const auto& [gx, gy] : kGrids) {
        for (const std::uint32_t width : kWidths) {
            CAPTURE(gx);
            CAPTURE(gy);
            CAPTURE(width);
            const std::uint32_t grid = gx * gy;
            const std::uint32_t wt = width / 32;
            const BlockNormPartition p32 = block_norm_partition(32, width, gx, gy);
            CHECK(p32.width_tiles == wt);
            CHECK(wt % p32.chunks == 0);
            CHECK(p32.chunk_tiles * p32.chunks == wt);
            CHECK(p32.chunks <= grid);
            CHECK(p32.l1_bytes == block_norm_l1_bytes(wt, p32.chunks));
            CHECK(p32.l1_bytes <= kBlockNormL1Budget);
            const auto* entry = std::find_if(
                std::begin(kBlockNormChunksByWidth), std::end(kBlockNormChunksByWidth), [&](const auto& e) {
                    return e.width_tiles == wt;
                });
            if (entry != std::end(kBlockNormChunksByWidth) && entry->chunks <= grid &&
                block_norm_l1_bytes(wt, entry->chunks) <= kBlockNormL1Budget) {
                CHECK(p32.chunks == entry->chunks);  // the tuned entry
            } else {
                // The fallback: the largest such divisor; every larger divisor of Wt breaks a rule.
                CHECK((p32.chunks == 1 || p32.chunk_tiles >= kBlockNormMinChunkTiles));
                for (std::uint32_t c = p32.chunks + 1; c <= wt; ++c) {
                    if (wt % c == 0) {
                        CHECK(
                            (c > grid || wt / c < kBlockNormMinChunkTiles ||
                             block_norm_l1_bytes(wt, c) > kBlockNormL1Budget));
                    }
                }
            }
            for (const std::uint32_t rows : {32U, 64U, 2048U, 32 * grid, 32 * (grid + 1), 4096U, 8192U}) {
                CAPTURE(rows);
                const BlockNormPartition p = block_norm_partition(rows, width, gx, gy);
                CHECK(p.chunks == p32.chunks);  // the same chunk boundaries and fold order at every R
                CHECK(p.row_tiles == rows / 32);
                CHECK(p.l1_bytes == p32.l1_bytes);
                check_deal(p, grid);
                CHECK(p.launches.size() == (p.row_tiles + grid - 1) / grid);
            }
        }
    }
}

TEST_CASE("partition: the defaults on the p150a's grid") {
    CHECK(block_norm_partition(32, 5120, 11, 10).chunks == 32);
    CHECK(block_norm_partition(32, 1280, 11, 10).chunks == 8);
    CHECK(block_norm_partition(32, 512, 11, 10).chunks == 8);
    CHECK(block_norm_partition(32, 128, 11, 10).chunks == 4);
    CHECK(block_norm_partition(32, 2048, 11, 10).chunks == 16);
    CHECK(block_norm_partition(32, 256, 11, 10).chunks == 4);
    CHECK(block_norm_partition(32, 8192, 11, 10, 0, 2048).chunks == 16);  // a group of 2048: the 2048 entry
    CHECK(block_norm_partition(32, 4096, 11, 10, 0, 256).chunks == 4);
    CHECK(block_norm_partition(32, 2560, 11, 10).chunks == 16);  // 80 tiles, no entry: the fallback rule
    CHECK(block_norm_partition(32, 512, 2, 2).chunks == 2);      // the entry exceeds the grid: the fallback rule
    const BlockNormPartition p = block_norm_partition(32, 5120, 11, 10);
    CHECK(p.chunk_tiles == 5);
    REQUIRE(p.launches.size() == 1);
    CHECK(p.launches[0].cores == 32);
    CHECK(p.launches[0].count == std::vector<std::uint32_t>(32, 1));
    for (const std::uint32_t rows : {2048U, 3520U}) {  // R <= 32 × 110: one launch, the single program's deal
        CAPTURE(rows);
        const BlockNormPartition big = block_norm_partition(rows, 5120, 11, 10);
        REQUIRE(big.launches.size() == 1);
        CHECK(big.launches[0].pair0 == 0);
        CHECK(big.launches[0].pairs == rows / 32);
        CHECK(big.launches[0].cores == 110);
    }
    const BlockNormLaunch big = block_norm_partition(2048, 5120, 11, 10).launches[0];
    CHECK(big.count.front() == 19);  // 2,048 units: 68 cores of 19, 42 of 18
    CHECK(big.count.back() == 18);
    // 8,192 rows: 256 row tiles in launches of 110, 110 and 36.
    const BlockNormPartition rows8k = block_norm_partition(8192, 5120, 11, 10);
    REQUIRE(rows8k.launches.size() == 3);
    CHECK(rows8k.launches[0].pairs == 110);
    CHECK(rows8k.launches[1].pair0 == 110);
    CHECK(rows8k.launches[1].pairs == 110);
    CHECK(rows8k.launches[2].pair0 == 220);
    CHECK(rows8k.launches[2].pairs == 36);
    CHECK(rows8k.launches[2].cores == 110);
    CHECK(rows8k.chunks == 32);
}

TEST_CASE("partition: overrides that divide Wt and fit the grid") {
    for (const std::uint32_t c : {10U, 16U, 20U, 32U, 40U}) {
        CAPTURE(c);
        const BlockNormPartition p = block_norm_partition(32, 5120, 11, 10, c);
        CHECK(p.chunks == c);
        CHECK(p.chunk_tiles == 160 / c);
        check_deal(p, 110);
        check_deal(block_norm_partition(2048, 5120, 11, 10, c), 110);
        check_deal(block_norm_partition(8192, 5120, 11, 10, c), 110);
    }
    for (const auto& [width, c] : {std::pair{512U, 8U}, std::pair{128U, 4U}}) {
        CAPTURE(width);
        const BlockNormPartition p = block_norm_partition(32, width, 11, 10, c);
        CHECK(p.chunks == c);
        CHECK(p.chunk_tiles == width / 32 / c);
        check_deal(p, 110);
        check_deal(block_norm_partition(2048, width, 11, 10, c), 110);
    }
}

TEST_CASE("partition: invalid inputs throw") {
    CHECK_THROWS_AS(block_norm_partition(0, 5120, 11, 10), std::invalid_argument);
    CHECK_THROWS_AS(block_norm_partition(48, 5120, 11, 10), std::invalid_argument);
    CHECK_THROWS_AS(block_norm_partition(32, 0, 11, 10), std::invalid_argument);
    CHECK_THROWS_AS(block_norm_partition(32, 5100, 11, 10), std::invalid_argument);
    CHECK_NOTHROW(block_norm_partition(32 * 110, 5120, 11, 10));
    CHECK_NOTHROW(block_norm_partition(32 * 111, 5120, 11, 10));                         // R / 32 > cores: two launches
    CHECK_THROWS_AS(block_norm_partition(32, 5120, 11, 10, 30), std::invalid_argument);  // does not divide 160
    CHECK_THROWS_AS(block_norm_partition(32, 5120, 11, 10, 160), std::invalid_argument);   // over the grid's cores
    CHECK_THROWS_AS(block_norm_partition(32, 20480, 13, 10, 128), std::invalid_argument);  // 2 × 128 slots of L1
    CHECK_THROWS_AS(block_norm_partition(32, 10240, 1, 1), std::invalid_argument);  // C = 1: Kc = 320 tiles of L1
}

namespace {

// block_norm_partition as it was before groups (commit 6319a689), frozen as the oracle of "group = W is today's
// partition"; it reads the live chunk table, whose entries are tuning, not the partition's logic.
struct TodayLaunch {
    std::uint32_t row_tile0, row_tiles, cores;
    std::vector<std::uint32_t> first, count;
};
struct TodayPartition {
    std::uint32_t width_tiles, chunks, chunk_tiles, row_tiles;
    std::vector<TodayLaunch> launches;
    std::size_t l1_bytes;
};

std::size_t today_l1_bytes(std::uint32_t width_tiles, std::uint32_t chunks) {
    const std::size_t kc = width_tiles / chunks;
    const std::size_t g = kc % 4 == 0 ? 4 : (kc % 2 == 0 ? 2 : 1);
    return (kc * 4096) + (g * 2048) + (2 * g * 4096) + (2 * g * 2048) + (2 * 4096) + (std::size_t{chunks} * 4096) +
           4096 + (std::size_t{chunks} * 4096);
}

TodayPartition today_partition(
    std::uint32_t rows, std::uint32_t width, std::uint32_t grid_x, std::uint32_t grid_y, std::uint32_t chunks = 0) {
    const std::uint32_t grid = grid_x * grid_y;
    const std::uint32_t wt = width / 32;
    const std::uint32_t row_tiles = rows / 32;
    if (chunks == 0) {
        chunks = 1;
        const auto* entry =
            std::find_if(std::begin(kBlockNormChunksByWidth), std::end(kBlockNormChunksByWidth), [&](const auto& e) {
                return e.width_tiles == wt;
            });
        if (entry != std::end(kBlockNormChunksByWidth) && entry->chunks <= grid &&
            today_l1_bytes(wt, entry->chunks) <= kBlockNormL1Budget) {
            chunks = entry->chunks;
        } else {
            for (std::uint32_t c = std::min(grid, wt); c > 1; --c) {
                if (wt % c == 0 && wt / c >= kBlockNormMinChunkTiles && today_l1_bytes(wt, c) <= kBlockNormL1Budget) {
                    chunks = c;
                    break;
                }
            }
        }
    }
    TodayPartition p{wt, chunks, wt / chunks, row_tiles, {}, today_l1_bytes(wt, chunks)};
    for (std::uint32_t t0 = 0; t0 < row_tiles; t0 += grid) {
        TodayLaunch& l = p.launches.emplace_back(TodayLaunch{t0, std::min(grid, row_tiles - t0), 0, {}, {}});
        const std::uint32_t units = l.row_tiles * chunks;
        l.cores = std::min(grid, units);
        const std::uint32_t base = units / l.cores;
        const std::uint32_t extra = units % l.cores;
        for (std::uint32_t i = 0; i < l.cores; ++i) {
            l.first.push_back((i * base) + std::min(i, extra));
            l.count.push_back(base + (i < extra ? 1 : 0));
        }
    }
    return p;
}

void check_today(const BlockNormPartition& p, const TodayPartition& t) {
    CHECK(p.width_tiles == t.width_tiles);
    CHECK(p.group_tiles == t.width_tiles);
    CHECK(p.groups == 1);
    CHECK(p.chunks == t.chunks);
    CHECK(p.chunk_tiles == t.chunk_tiles);
    CHECK(p.row_tiles == t.row_tiles);
    CHECK(p.l1_bytes == t.l1_bytes);
    REQUIRE(p.launches.size() == t.launches.size());
    for (std::size_t k = 0; k < t.launches.size(); ++k) {
        CAPTURE(k);
        CHECK(p.launches[k].pair0 == t.launches[k].row_tile0);
        CHECK(p.launches[k].pairs == t.launches[k].row_tiles);
        CHECK(p.launches[k].cores == t.launches[k].cores);
        CHECK(p.launches[k].first == t.launches[k].first);
        CHECK(p.launches[k].count == t.launches[k].count);
    }
}

}  // namespace

TEST_CASE("partition: group 0 and group = W are today's partition, field by field") {
    for (const auto& [gx, gy] : kGrids) {
        const std::uint32_t grid = gx * gy;
        for (const std::uint32_t width : kWidths) {
            for (const std::uint32_t rows : {32U, 64U, 2048U, 32 * grid, 32 * (grid + 1), 4096U, 8192U}) {
                CAPTURE(gx);
                CAPTURE(gy);
                CAPTURE(width);
                CAPTURE(rows);
                const TodayPartition t = today_partition(rows, width, gx, gy);
                check_today(block_norm_partition(rows, width, gx, gy), t);
                check_today(block_norm_partition(rows, width, gx, gy, 0, width), t);
            }
        }
    }
}

TEST_CASE("partition: groups, every (row tile, group, chunk) once, C of a W = G call") {
    for (const auto& [gx, gy] : kGrids) {
        const std::uint32_t grid = gx * gy;
        for (const auto& [width, group] :
             {std::pair{512U, 128U}, std::pair{4096U, 256U}, std::pair{8192U, 2048U}, std::pair{5120U, 5120U}}) {
            const std::uint32_t c = block_norm_partition(32, group, gx, gy).chunks;
            for (const std::uint32_t rows : {32U, 64U, 2048U, 32 * grid, 32 * (grid + 1), 4096U}) {
                CAPTURE(gx);
                CAPTURE(gy);
                CAPTURE(width);
                CAPTURE(group);
                CAPTURE(rows);
                const BlockNormPartition p = block_norm_partition(rows, width, gx, gy, 0, group);
                CHECK(p.width_tiles == width / 32);
                CHECK(p.group_tiles == group / 32);
                CHECK(p.groups == width / group);
                CHECK(p.chunks == c);
                CHECK(p.chunk_tiles * p.chunks == p.group_tiles);
                CHECK(p.l1_bytes == block_norm_l1_bytes(p.group_tiles, c));
                CHECK(p.l1_bytes <= kBlockNormL1Budget);
                check_deal(p, grid);
                // Every (row tile, group, chunk) once over the launches: pair P = t · NG + g, unit (P, c).
                std::vector<int> seen(std::size_t{p.row_tiles} * p.groups * p.chunks, 0);
                for (const BlockNormLaunch& l : p.launches) {
                    for (std::uint32_t i = 0; i < l.cores; ++i) {
                        for (std::uint32_t u = l.first[i]; u < l.first[i] + l.count[i]; ++u) {
                            ++seen[(std::size_t{l.pair0} * p.chunks) + u];
                        }
                    }
                }
                CHECK(std::count(seen.begin(), seen.end(), 1) == static_cast<std::ptrdiff_t>(seen.size()));
            }
        }
    }
    // An fp32 out counts its wider out tiles in L1, never in C.
    const BlockNormPartition bf = block_norm_partition(32, 8192, 11, 10, 0, 2048);
    const BlockNormPartition fp = block_norm_partition(32, 8192, 11, 10, 0, 2048, true);
    CHECK(fp.chunks == bf.chunks);
    CHECK(fp.l1_bytes == block_norm_l1_bytes(bf.group_tiles, bf.chunks, true));
    CHECK(fp.l1_bytes > bf.l1_bytes);
}

TEST_CASE("partition: invalid groups throw") {
    CHECK_THROWS_AS(block_norm_partition(32, 8192, 11, 10, 0, 100), std::invalid_argument);    // not a multiple of 32
    CHECK_THROWS_AS(block_norm_partition(32, 8192, 11, 10, 0, 96), std::invalid_argument);     // does not divide W
    CHECK_THROWS_AS(block_norm_partition(32, 8192, 11, 10, 0, 16384), std::invalid_argument);  // over W
    CHECK_THROWS_WITH_AS(
        block_norm_partition(32, 8192, 11, 10, 0, 96), doctest::Contains("group"), std::invalid_argument);
    CHECK_THROWS_AS(block_norm_partition(32, 8192, 11, 10, 3, 2048), std::invalid_argument);  // 3 does not divide 64
    CHECK_NOTHROW(block_norm_partition(32, 8192, 11, 10, 0, 32));
}

// ---- device -------------------------------------------------------------------------------------------------------

namespace {

using tt::tt_metal::BufferType;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::TensorMemoryLayout;
using tt::tt_metal::TensorSpec;
using ttiom::test::dense::device;
using ttnn::DataType;
using Floats = std::vector<float>;

constexpr std::uint32_t kW = 5120;

const MemoryConfig dram{};
const MemoryConfig l1{TensorMemoryLayout::INTERLEAVED, BufferType::L1};

TensorSpec spec(
    std::uint32_t rows,
    std::uint32_t width,
    DataType dtype = DataType::FLOAT32,
    const MemoryConfig& memory = dram,
    ttnn::Layout layout = ttnn::Layout::TILE) {
    return TensorSpec(
        ttnn::Shape({1, 1, rows, width}), tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout), memory));
}

ttnn::Tensor fp32(const Floats& v, std::uint32_t rows, std::uint32_t width, const MemoryConfig& memory = dram) {
    return ttnn::Tensor::from_vector(v, spec(rows, width, DataType::FLOAT32, memory), &device());
}

float bf16_rne(float f) {
    std::uint32_t b = std::bit_cast<std::uint32_t>(f);
    b += 0x7FFFU + ((b >> 16) & 1U);
    return std::bit_cast<float>(b & 0xFFFF0000U);
}

// A norm weight: bf16 [1, W] on the device and its values on the host.
struct Weight {
    ttnn::Tensor t;
    Floats v;
};

const ttiom::DevicePack& pack() {
    static const ttiom::DevicePack p =
        ttiom::DevicePack::open(ttiom::test::require_path("TTIOM_MODEL_DIR") / "device-pack.gguf");
    return p;
}

// The Device Pack's layers.1.attn_norm.weight, uploaded as Weights does.
Weight pack_weight(const MemoryConfig& memory = dram) {
    const ttiom::PackTensor* p = pack().find("layers.1.attn_norm.weight");
    REQUIRE(p != nullptr);
    ttnn::Tensor t = ttiom::dense::upload_pack_tensor(device(), pack(), *p);
    REQUIRE(t.dtype() == DataType::BFLOAT16);
    REQUIRE(t.logical_shape() == ttnn::Shape({1, kW}));
    Floats v = t.to_vector<float>();
    if (memory.buffer_type() != BufferType::DRAM) {
        t = ttnn::to_memory_config(t, memory);
    }
    return {std::move(t), std::move(v)};
}

// splitmix64
struct Random {
    std::uint64_t state;
    std::uint64_t next() {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * static_cast<float>(static_cast<double>(next() >> 11) * 0x1p-53);
    }
};

Floats random_values(std::size_t n, float lo, float hi, std::uint64_t seed) {
    Random rng{seed};
    Floats v(n);
    for (float& x : v) {
        x = rng.uniform(lo, hi);
    }
    return v;
}

// A random bf16 weight of width W (values near the Pack's, in [0.5, 1.5]).
Weight random_weight(std::uint32_t width, std::uint64_t seed) {
    Floats v = random_values(width, 0.5f, 1.5f, seed);
    std::transform(v.begin(), v.end(), v.begin(), bf16_rne);
    const ttnn::Tensor f = ttnn::Tensor::from_vector(
        v,
        TensorSpec(
            ttnn::Shape({1, width}),
            tt::tt_metal::TensorLayout(DataType::FLOAT32, tt::tt_metal::PageConfig(ttnn::Layout::TILE), dram)),
        &device());
    return {ttnn::typecast(f, DataType::BFLOAT16), std::move(v)};  // exact: bf16 values
}

// Golden s2 rows 0-31 of layer 1's `in` (stream 0's first W columns), every other value × √2 to fill all 24
// significand bits (as hc_checks.cpp's check_rms_scale).
Floats golden_rows(std::uint32_t width = kW) {
    static const ttiom::test::dense::Golden g = ttiom::test::dense::Golden::open("s2");
    const Floats src = g.rows(1, "in", 0, 32).data;
    const std::size_t src_width = src.size() / 32;
    REQUIRE(width <= src_width);
    Floats v(std::size_t{32} * width);
    for (std::size_t r = 0; r < 32; ++r) {
        for (std::size_t c = 0; c < width; ++c) {
            const float x = src[(r * src_width) + c];
            v[(r * width) + c] = c % 2 == 0 ? x * 1.4142135f : x;
        }
    }
    return v;
}

float norm_eps() {
    static const float eps = static_cast<float>(
        ttiom::models::deepseek::ModelArgs::parse(pack().metadata().get<std::string>("ttiom-pack.config.inference"))
            .norm_eps);
    return eps;
}

// The formula in fp64 on fp32 x and the weight: [rows × W], before the bf16 rounding. group 0: G = W; zero-centred:
// the weight 1 + w rounded to fp32 (HF's `1.0 + weight.float()`).
std::vector<double> reference(
    const Floats& x, const Floats& w, float eps, std::size_t group = 0, bool zero_centred = false) {
    const std::size_t width = w.size();
    const std::size_t rows = x.size() / width;
    group = group == 0 ? width : group;
    std::vector<double> out(x.size());
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t g0 = 0; g0 < width; g0 += group) {
            double ss = 0;
            for (std::size_t c = g0; c < g0 + group; ++c) {
                ss += double{x[(r * width) + c]} * x[(r * width) + c];
            }
            const double s = 1.0 / std::sqrt((ss / static_cast<double>(group)) + eps);
            for (std::size_t c = g0; c < g0 + group; ++c) {
                const float wc = zero_centred ? 1.0f + w[c] : w[c];
                out[(r * width) + c] = double{x[(r * width) + c]} * s * wc;
            }
        }
    }
    return out;
}

// x with the low 13 significand bits cleared: what a TF32 path would read.
Floats tf32(Floats x) {
    for (float& v : x) {
        v = std::bit_cast<float>(std::bit_cast<std::uint32_t>(v) & 0xFFFFE000U);
    }
    return x;
}

struct Matches {
    std::size_t mismatches = 0;  // values the rule rejects
    std::size_t boundary = 0;    // values that differ from bf16_rne(v) but lie at a rounding boundary
    std::size_t worst = 0;       // the first mismatch's index
};

// got == bf16_rne(v), or v lies within 2^-16 relative of the midpoint of its two bf16 neighbours and got is one of them
// (fp32 order and rsqrt noise, far below bf16's half ulp of 2^-9).
Matches matches(const Floats& got, const std::vector<double>& want) {
    REQUIRE(got.size() == want.size());
    Matches m;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double v = want[i];
        const float f = static_cast<float>(v);
        if (got[i] == bf16_rne(f)) {
            continue;
        }
        const std::uint32_t b = std::bit_cast<std::uint32_t>(f) & 0xFFFF0000U;
        const float a = std::bit_cast<float>(b), c = std::bit_cast<float>(b + 0x10000U);
        const double mid = (double{a} + double{c}) / 2;
        if (std::abs(v - mid) <= 0x1p-16 * std::abs(v) && (got[i] == a || got[i] == c)) {
            ++m.boundary;
        } else {
            m.worst = m.mismatches == 0 ? i : m.worst;
            ++m.mismatches;
        }
    }
    return m;
}

// On a miss: the first mismatch, and per row the spread of got / want, so that a wrong scale (a constant ratio per
// row) tells itself from a wrong weight (per column).
void diagnose(const std::string& what, const Floats& got, const std::vector<double>& want, std::size_t width) {
    const Matches m = matches(got, want);
    MESSAGE(
        what,
        ": first mismatch at row ",
        m.worst / width,
        " column ",
        m.worst % width,
        ": ",
        got[m.worst],
        " vs ",
        want[m.worst]);
    for (std::size_t r = 0; r < got.size() / width; r += 8) {
        double lo = std::numeric_limits<double>::infinity(), hi = -std::numeric_limits<double>::infinity();
        for (std::size_t c = 0; c < width; ++c) {
            if (want[(r * width) + c] != 0) {
                const double q = got[(r * width) + c] / want[(r * width) + c];
                lo = std::min(lo, q);
                hi = std::max(hi, q);
            }
        }
        MESSAGE(what, ": row ", r, " got / want in [", lo, ", ", hi, "]");
    }
}

Matches check_accuracy(const std::string& what, const Floats& got, const std::vector<double>& want, std::size_t width) {
    const Matches m = matches(got, want);
    MESSAGE(what, ": ", m.mismatches, " mismatches, ", m.boundary, " boundary values of ", got.size());
    CHECK_MESSAGE(m.mismatches == 0, what, ": ", m.mismatches, " values off the fp64 reference");
    if (m.mismatches != 0) {
        diagnose(what, got, want, width);
    }
    return m;
}

bool bitwise_equal(const Floats& a, const Floats& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// One call site: in and out on the device.
struct Site {
    std::uint32_t rows, width;
    ttnn::Tensor in, out;

    Site(
        const Floats& x,
        std::uint32_t w = kW,
        const MemoryConfig& memory = dram,
        DataType out_dtype = DataType::BFLOAT16) :
        rows(static_cast<std::uint32_t>(x.size() / w)),
        width(w),
        in(fp32(x, rows, w, memory)),
        out(ttnn::create_device_tensor(spec(rows, w, out_dtype, memory), &device())) {}

    Floats call(const Weight& w, float eps, std::uint32_t group = 0, bool zero_centred = false) const {
        ttiom::ops::block_norm(in, w.t, eps, out, group, zero_centred);
        return out.to_vector<float>();
    }
};

// A bf16 [1, W] weight from bf16 values, uploaded bit for bit (no device typecast, which could flush subnormals).
Weight bf16_weight(Floats v) {
    std::vector<bfloat16> b(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
        const auto bits = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(v[i]) >> 16);
        std::memcpy(&b[i], &bits, 2);
    }
    const ttnn::Tensor t = ttnn::Tensor::from_vector(
        b,
        TensorSpec(
            ttnn::Shape({1, static_cast<std::uint32_t>(v.size())}),
            tt::tt_metal::TensorLayout(DataType::BFLOAT16, tt::tt_metal::PageConfig(ttnn::Layout::TILE), dram)),
        &device());
    return {t, std::move(v)};
}

// Columns [c0, c0 + n) of each row of a [rows × width] matrix.
Floats columns(const Floats& v, std::size_t width, std::size_t c0, std::size_t n) {
    const std::size_t rows = v.size() / width;
    Floats out(rows * n);
    for (std::size_t r = 0; r < rows; ++r) {
        std::copy_n(&v[(r * width) + c0], n, &out[r * n]);
    }
    return out;
}

constexpr std::pair<std::uint32_t, std::uint32_t> kGroupShapes[] = {{8192, 2048}, {4096, 256}, {512, 128}, {128, 128}};

// A weight of each form: plain (near 1) or zero-centred (near 0).
Weight group_weight(std::uint32_t width, bool zero_centred, std::uint64_t seed) {
    Floats v = random_values(width, zero_centred ? -1.0f : 0.5f, zero_centred ? 1.0f : 1.5f, seed);
    std::transform(v.begin(), v.end(), v.begin(), bf16_rne);
    return bf16_weight(std::move(v));
}

// fp32 out: every value within 2^-19 relative of fp64 (fp32 order and rsqrt noise; a value off by a wrong weight form,
// group or bf16 rounding is far outside). Returns the count outside.
std::size_t fp32_off(const std::string& what, const Floats& got, const std::vector<double>& want) {
    REQUIRE(got.size() == want.size());
    std::size_t off = 0, first = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (std::abs(got[i] - want[i]) > 0x1p-19 * std::abs(want[i])) {
            first = off == 0 ? i : first;
            ++off;
        }
    }
    MESSAGE(what, ": ", off, " values over 2^-19 relative of ", got.size());
    if (off != 0) {
        MESSAGE(what, ": first at ", first, ": ", got[first], " vs ", want[first]);
    }
    return off;
}

void write_in(Site& s, const Floats& x) {
    ttnn::copy_to_device(ttnn::Tensor::from_vector(x, spec(s.rows, s.width)), s.in, ttnn::QueueId(0));
}

struct Differ {
    std::size_t differ = 0;  // values not bitwise equal to the composite's
    std::size_t far = 0;     // values more than one bf16 ulp from it (same sign)
};

// The composite deepseek::block_norm on the site's tensors against got, the op's output there.
Differ against_composite(const Site& site, const Weight& w, float eps, const Floats& got) {
    const ttnn::Tensor today = ttnn::create_device_tensor(spec(site.rows, site.width, DataType::BFLOAT16), &device());
    ttiom::models::deepseek::block_norm(site.in, w.t, eps, today);
    const Floats want = today.to_vector<float>();
    REQUIRE(want.size() == got.size());
    Differ d;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const auto a = static_cast<std::int64_t>(std::bit_cast<std::uint32_t>(got[i]));
        const auto b = static_cast<std::int64_t>(std::bit_cast<std::uint32_t>(want[i]));
        d.differ += static_cast<std::size_t>(a != b);
        d.far += static_cast<std::size_t>(std::abs(a - b) > 0x10000);
    }
    return d;
}

Floats repeat_rows(const Floats& x, std::size_t times) {
    Floats out;
    out.reserve(x.size() * times);
    for (std::size_t i = 0; i < times; ++i) {
        out.insert(out.end(), x.begin(), x.end());
    }
    return out;
}

}  // namespace

// The cheapest smoke test first.
TEST_CASE("device: random R = 32 against fp64") {
    const Floats x = random_values(std::size_t{32} * kW, -3.0f, 3.0f, 1);
    const Weight w = random_weight(kW, 2);
    check_accuracy("random", Site(x).call(w, 1e-6F), reference(x, w.v, 1e-6F), kW);
}

// The default device entry (dense_op_block_norm_device): Qwen's GR read shape, zero-centred.
TEST_CASE("group: R = 32, W = 8192, G = 2048, zero-centred, bf16 and fp32 out against fp64") {
    constexpr std::uint32_t width = 8192, group = 2048;
    const Floats x = random_values(std::size_t{32} * width, -3.0f, 3.0f, 31);
    const Weight w = group_weight(width, true, 32);
    const std::vector<double> want = reference(x, w.v, 1e-6F, group, true);
    check_accuracy("group bf16", Site(x, width).call(w, 1e-6F, group, true), want, width);
    const Floats got = Site(x, width, dram, DataType::FLOAT32).call(w, 1e-6F, group, true);
    CHECK(fp32_off("group fp32", got, want) == 0);
}

namespace {

// FNV-1a 64 over the values' bits.
std::uint64_t fnv1a(const Floats& v) {
    std::uint64_t h = 0xCBF29CE484222325ULL;
    for (const float f : v) {
        const std::uint32_t b = std::bit_cast<std::uint32_t>(f);
        for (int i = 0; i < 4; ++i) {
            h = (h ^ ((b >> (8 * i)) & 0xFFU)) * 0x100000001B3ULL;
        }
    }
    return h;
}

}  // namespace

// The outputs of the single-program op (one reducer core per row tile, R <= 32 × the grid's cores), recorded on the
// p150a before 005-SSD-STREAMING/OP-BLOCK-NORM-ROWS split R into launches, at commit 0c5b6ef: R <= 3,520 must keep
// them.
TEST_CASE("device: R <= 3,520 outputs are today's op's bits") {
    struct Case {
        std::uint32_t rows, width;
        std::uint64_t hash;
    };
    for (const Case& c :
         {Case{3520, 5120, 0xEE3A45AE332A6CF1ULL},
          Case{2048, 512, 0x63A7EF382E5BB4C6ULL},
          Case{32, 128, 0xA546BE5F39DE13ECULL}}) {
        CAPTURE(c.rows);
        CAPTURE(c.width);
        const Floats x = random_values(std::size_t{c.rows} * c.width, -3.0f, 3.0f, 100 + c.width);
        const Weight w = random_weight(c.width, 200 + c.width);
        const std::uint64_t h = fnv1a(Site(x, c.width).call(w, 1e-6F));
        CHECK(h == c.hash);
    }
}

TEST_CASE("device: golden s2 at R = 32 against fp64, the composite and a TF32 x") {
    const float eps = norm_eps();
    const Floats x = golden_rows();
    const Weight w = pack_weight();
    const Site site(x);
    const Floats got = site.call(w, eps);
    const Matches exact = check_accuracy("golden", got, reference(x, w.v, eps), kW);

    // The composite on the same tensors: equal, or one bf16 ulp apart.
    const Differ d = against_composite(site, w, eps, got);
    MESSAGE("golden: ", d.differ, " values differ from deepseek::block_norm, ", d.far, " by more than one bf16 ulp");
    CHECK(d.far == 0);

    // Not TF32: the op's output against a reference on x read at TF32 fails clearly more often.
    const Matches lost = matches(got, reference(tf32(x), w.v, eps));
    MESSAGE("golden: against a TF32 x, ", lost.mismatches, " mismatches (exact: ", exact.boundary, " boundary values)");
    CHECK(lost.mismatches >= got.size() / 100);
    CHECK(lost.mismatches >= 10 * exact.boundary);
}

TEST_CASE("device: R = 2048, L1 tensors and W = 128, 512, 1280") {
    const float eps = norm_eps();
    const Floats x = golden_rows();
    const Weight w = pack_weight();
    const Floats once = Site(x).call(w, eps);
    const Floats many = Site(repeat_rows(x, 64)).call(w, eps);
    REQUIRE(many.size() == once.size() * 64);
    std::size_t differ = 0;
    for (std::size_t i = 0; i < 64; ++i) {
        differ += static_cast<std::size_t>(
            std::memcmp(&many[i * once.size()], once.data(), once.size() * sizeof(float)) != 0);
    }
    CHECK_MESSAGE(differ == 0, differ, " of the 64 repeats differ from R = 32");
    CHECK(bitwise_equal(Site(x, kW, l1).call(pack_weight(l1), eps), once));

    // The attention stage's widths (indexer k_norm, kv_norm and the compressor's, q_norm): C = 4, 8, 8 on the p150a
    // (kBlockNormChunksByWidth); the output equals the composite's bitwise.
    for (const std::uint32_t width : {128U, 512U, 1280U}) {
        CAPTURE(width);
        const std::string what = "W = " + std::to_string(width);
        const Floats xw = golden_rows(width);
        const Weight ww = random_weight(width, width);
        const Site site(xw, width);
        const Floats got = site.call(ww, eps);
        check_accuracy(what, got, reference(xw, ww.v, eps), width);
        const Differ d = against_composite(site, ww, eps, got);
        MESSAGE(
            what, ": ", d.differ, " values differ from deepseek::block_norm, ", d.far, " by more than one bf16 ulp");
        CHECK(d.differ == 0);
    }
}

// kBlockNormChunksByWidth changed C at W = 128 (1 -> 4) and 512 (2 -> 8), which changes the fp32 order of the
// statistic: on many real rows both C round every value as fp64 does but for rounding-boundary ties, so neither is less
// exact.
TEST_CASE("device: W = 128, 512 on golden c1 rows, the tuned C and the earlier one against fp64") {
    static const ttiom::test::dense::Golden g = ttiom::test::dense::Golden::open("c1");
    const auto rows = static_cast<std::uint32_t>(std::min<std::int64_t>(2048, g.n_tokens() / 32 * 32));
    REQUIRE(rows >= 1024);
    const Floats src = g.rows(1, "in", 0, rows).data;
    const std::size_t src_width = src.size() / rows;
    const float eps = norm_eps();
    for (const auto& [width, earlier] : {std::pair{128U, 1U}, std::pair{512U, 2U}}) {
        CAPTURE(width);
        const std::string what = "c1 W = " + std::to_string(width);
        Floats x(std::size_t{rows} * width);
        for (std::size_t r = 0; r < rows; ++r) {
            std::copy_n(&src[r * src_width], width, &x[r * width]);
        }
        const Weight w = random_weight(width, width);
        const Site site(x, width);
        const Floats got = site.call(w, eps);
        REQUIRE(block_norm_partition(rows, width, 11, 10).chunks != earlier);
        ttiom::ops::detail::block_norm(site.in, w.t, eps, site.out, earlier);
        const Floats before = site.out.to_vector<float>();
        const std::vector<double> want = reference(x, w.v, eps);
        const Matches now = check_accuracy(what, got, want, width);
        const Matches then = check_accuracy(what + " earlier C", before, want, width);
        std::size_t differ = 0;
        for (std::size_t i = 0; i < got.size(); ++i) {
            differ += static_cast<std::size_t>(
                std::bit_cast<std::uint32_t>(got[i]) != std::bit_cast<std::uint32_t>(before[i]));
        }
        MESSAGE(what, ": ", differ, " values differ from the earlier C");
        CHECK(differ <= now.boundary + then.boundary);
    }
}

// Past 32 × 110 rows the op runs launches of up to 110 row tiles (8,192: 110, 110, 36). Distinct random rows, so that a
// wrong page offset in a later launch cannot read or write a copy of the right rows.
TEST_CASE("device: R = 4,096 and 8,192 against fp64, and the same bits as R <= 3,520") {
    constexpr float eps = 1e-6F;
    const Weight w = random_weight(kW, 21);
    {
        const Floats x = random_values(std::size_t{4096} * kW, -3.0f, 3.0f, 22);
        check_accuracy("R = 4096", Site(x).call(w, eps), reference(x, w.v, eps), kW);
    }
    {
        // A short width: C = 8, Kc = 2 on the p150a.
        const Weight w512 = random_weight(512, 23);
        const Floats x = random_values(std::size_t{4096} * 512, -3.0f, 3.0f, 24);
        check_accuracy("R = 4096 W = 512", Site(x, 512).call(w512, eps), reference(x, w512.v, eps), 512);
    }
    const Floats x = random_values(std::size_t{8192} * kW, -3.0f, 3.0f, 25);
    Floats got;
    {
        const Site site(x);
        got = site.call(w, eps);
        const std::size_t entries = device().get_program_cache().num_entries();
        CHECK(bitwise_equal(site.call(w, eps), got));
        CHECK(device().get_program_cache().num_entries() == entries);
    }
    check_accuracy("R = 8192", got, reference(x, w.v, eps), kW);
    // Each launch's rows as one R <= 3,520 call of their own.
    for (const auto& [row0, rows] : {std::pair{0U, 3520U}, std::pair{3520U, 3520U}, std::pair{7040U, 1152U}}) {
        CAPTURE(row0);
        const auto at = [&](const Floats& v, std::size_t row) {
            return v.begin() + static_cast<std::ptrdiff_t>(row * kW);
        };
        const Floats part = Site(Floats(at(x, row0), at(x, row0 + rows))).call(w, eps);
        CHECK(bitwise_equal(Floats(at(got, row0), at(got, row0 + rows)), part));
    }
}

TEST_CASE("device: repeated calls, a program-cache hit and a trace replay are bitwise equal") {
    const float eps = norm_eps();
    const Floats xa = golden_rows(), xb = random_values(std::size_t{32} * kW, -2.0f, 2.0f, 7);
    const Weight wa = pack_weight(), wb = random_weight(kW, 8);
    Site a(xa), b(xb);
    const Floats first = a.call(wa, eps);
    CHECK(bitwise_equal(a.call(wa, eps), first));
    const std::size_t entries = device().get_program_cache().num_entries();
    const Floats other = b.call(wb, eps);  // other buffers, the same program
    CHECK(device().get_program_cache().num_entries() == entries);
    CHECK(bitwise_equal(Site(xa).call(wa, eps), first));

    // Two sites in one trace, replayed after each site's input is swapped for the other's.
    ttnn::MeshDevice* mesh = &device();
    const auto trace = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
    ttiom::ops::block_norm(a.in, wa.t, eps, a.out);
    ttiom::ops::block_norm(b.in, wb.t, eps, b.out);
    ttnn::operations::trace::end_trace_capture(mesh, trace, ttnn::QueueId(0));
    write_in(a, xb);
    write_in(b, xa);
    ttnn::operations::trace::execute_trace(mesh, trace, ttnn::QueueId(0), true);
    const Floats ra = a.out.to_vector<float>(), rb = b.out.to_vector<float>();
    ttnn::operations::trace::release_trace(mesh, trace);
    CHECK(bitwise_equal(ra, Site(xb).call(wa, eps)));
    CHECK(bitwise_equal(rb, Site(xa).call(wb, eps)));
    CHECK(!bitwise_equal(rb, other));  // the replay read the new input
}

TEST_CASE("device: calls allocate no device memory") {
    const Weight w = random_weight(kW, 3);
    const Site site(random_values(std::size_t{2048} * kW, -1.0f, 1.0f, 4));
    ttiom::ops::block_norm(site.in, w.t, 1e-6F, site.out);  // compiled
    tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
    const auto& allocator = device().allocator();
    const std::size_t dram_bytes = allocator->get_statistics(BufferType::DRAM).total_allocated_bytes;
    const std::size_t l1_bytes = allocator->get_statistics(BufferType::L1).total_allocated_bytes;
    for (int i = 0; i < 3; ++i) {
        ttiom::ops::block_norm(site.in, w.t, 1e-6F, site.out);
    }
    tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
    CHECK(allocator->get_statistics(BufferType::DRAM).total_allocated_bytes == dram_bytes);
    CHECK(allocator->get_statistics(BufferType::L1).total_allocated_bytes == l1_bytes);
}

TEST_CASE("device: invalid calls throw std::invalid_argument naming the tensor") {
    using Catch = doctest::Contains;
    const Weight w = random_weight(kW, 5);
    const Site site(random_values(std::size_t{32} * kW, -1.0f, 1.0f, 6));
    CHECK_NOTHROW(ttiom::ops::block_norm(site.in, w.t, 1e-6F, site.out));
    const auto tensor =
        [](std::uint32_t rows, std::uint32_t width, DataType dtype, ttnn::Layout layout = ttnn::Layout::TILE) {
            return ttnn::create_device_tensor(spec(rows, width, dtype, dram, layout), &device());
        };
    const auto weight = [](std::uint32_t width, DataType dtype) {
        return ttnn::create_device_tensor(
            TensorSpec(
                ttnn::Shape({1, width}),
                tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(ttnn::Layout::TILE), dram)),
            &device());
    };
    const auto throws = [](const ttnn::Tensor& in, const ttnn::Tensor& wt, const ttnn::Tensor& out, const char* name) {
        CAPTURE(name);
        CHECK_THROWS_WITH_AS(ttiom::ops::block_norm(in, wt, 1e-6F, out), Catch(name), std::invalid_argument);
    };
    throws(
        tensor(32, 5100, DataType::FLOAT32),
        weight(5100, DataType::BFLOAT16),
        tensor(32, 5100, DataType::BFLOAT16),
        "in");                                                                                 // W % 32
    throws(tensor(48, kW, DataType::FLOAT32), w.t, tensor(48, kW, DataType::BFLOAT16), "in");  // R % 32
    throws(tensor(32, kW, DataType::BFLOAT16), w.t, site.out, "in");                           // bf16 in
    throws(site.in, weight(kW, DataType::FLOAT32), site.out, "weight");                        // fp32 weight
    throws(site.in, w.t, tensor(32, kW, DataType::BFLOAT8_B), "out");                          // bfp8 out
    throws(tensor(32, kW, DataType::FLOAT32, ttnn::Layout::ROW_MAJOR), w.t, site.out, "in");   // ROW_MAJOR
    throws(site.in, w.t, site.in, "out");                                                      // out aliases in
    throws(site.in, weight(1280, DataType::BFLOAT16), site.out, "weight");                     // another width
    for (const std::uint32_t group : {100U, 96U, 2 * kW}) {  // not a multiple of 32, not dividing W, over W
        CAPTURE(group);
        CHECK_THROWS_WITH_AS(
            ttiom::ops::block_norm(site.in, w.t, 1e-6F, site.out, group), Catch("group"), std::invalid_argument);
    }
}

// Row independence (docs/architecture.md § 8.2.7 row 4): a row's bits must not depend on where it sits in its tile.
// tt-metal's SFPU row SUM adds rows 0-3 and 4-7 of each 8-row group in different trees, which changed the last bit of
// Σ x² for some real rows. Each W = 5120 stream of the golden s2 rows (layers 0 and 1, `in` and the post-attention
// streams: the HC stages' block_norm reads their hc_pre mix) is copied into all 32 rows at R = 32, and into all 64 at
// R = 64: every output row must be bitwise row 0's at R = 32.
// The bf16 rounding of the output hides a last-bit change of the scale for most real rows, so crafted rows add values
// that land on a bf16 rounding midpoint: the first half of the row steps one fp32 ulp at a time across T, the second
// half is b, with T / rms(row) = 1 + 2^-8 (the midpoint above 1) and a weight of ones. Then the outputs near the
// midpoint round one way or the other with the scale's last bit.
Floats crafted_row(int k) {
    const double m = 1.0 + 0x1p-8;
    const double b = 1.0 + (k * 0x1p-6);
    const float t = static_cast<float>(m * b / std::sqrt(2.0 - (m * m)));  // T² = m² (T² + b²) / 2
    Floats row(kW, static_cast<float>(b));
    for (std::size_t j = 0; j < kW / 2; ++j) {
        row[j] = std::bit_cast<float>(std::bit_cast<std::uint32_t>(t) - (kW / 4) + static_cast<std::uint32_t>(j));
    }
    return row;
}

TEST_CASE("rows: a real row copied into 32 rows gives every row the same bits, and R = 64 the same") {
    static const ttiom::test::dense::Golden g = ttiom::test::dense::Golden::open("s2");
    const float eps = norm_eps();
    const Weight real = pack_weight();
    Weight ones{ttnn::Tensor(), Floats(kW, 1.0f)};
    ones.t = ttnn::typecast(
        ttnn::Tensor::from_vector(
            ones.v,
            TensorSpec(
                ttnn::Shape({1, kW}),
                tt::tt_metal::TensorLayout(DataType::FLOAT32, tt::tt_metal::PageConfig(ttnn::Layout::TILE), dram)),
            &device()),
        DataType::BFLOAT16);
    Site r32(Floats(std::size_t{32} * kW)), r64(Floats(std::size_t{64} * kW));
    std::size_t sources = 0, failing = 0;
    for (const int layer : {0, 1, -1}) {  // -1: the crafted rows
        for (const std::string point : {"in", "attn.stream"}) {
            if (layer == -1 && point != "in") {
                continue;
            }
            Floats x;
            if (layer == -1) {
                for (int k = 0; k < 32; ++k) {
                    const Floats row = crafted_row(k);
                    x.insert(x.end(), row.begin(), row.end());
                }
            } else {
                x = point == "in" ? g.rows(layer, point, 0, 32).data : g.post_attn_streams(layer, 0, 32).data;
                REQUIRE(x.size() == std::size_t{32} * 4 * kW);
            }
            const Weight& w = layer == -1 ? ones : real;
            const std::size_t streams = layer == -1 ? 1 : 4;
            for (std::size_t src = 0; src < x.size() / kW; ++src) {
                const auto first = x.begin() + static_cast<std::ptrdiff_t>(src * kW);
                const Floats row(first, first + kW);
                write_in(r32, repeat_rows(row, 32));
                const Floats got = r32.call(w, eps);
                write_in(r64, repeat_rows(row, 64));
                const Floats got64 = r64.call(w, eps);
                std::string differ;  // "5" is row 5 at R = 32, "R64:5" row 5 at R = 64
                for (std::size_t r = 1; r < 32; ++r) {
                    // NOLINTNEXTLINE(bugprone-suspicious-memory-comparison): bit-exact rows wanted
                    if (std::memcmp(&got[r * kW], got.data(), kW * sizeof(float)) != 0) {
                        differ += " " + std::to_string(r);
                    }
                }
                for (std::size_t r = 0; r < 64; ++r) {
                    // NOLINTNEXTLINE(bugprone-suspicious-memory-comparison): bit-exact rows wanted
                    if (std::memcmp(&got64[r * kW], got.data(), kW * sizeof(float)) != 0) {
                        differ += " R64:" + std::to_string(r);
                    }
                }
                ++sources;
                if (!differ.empty()) {
                    ++failing;
                    MESSAGE(
                        (layer == -1 ? std::string("crafted") : "layer " + std::to_string(layer) + " " + point),
                        " row ",
                        src / streams,
                        " stream ",
                        src % streams,
                        ": rows differing from row 0:",
                        differ);
                }
            }
        }
    }
    CHECK_MESSAGE(failing == 0, failing, " of ", sources, " source rows give row-dependent bits");
}

// ---- groups (long) ------------------------------------------------------------------------------------------------

TEST_CASE("device: groups against fp64, both weight forms and out dtypes, R = 32 and 2,048") {
    constexpr float eps = 1e-6F;
    for (const auto& [width, group] : kGroupShapes) {
        for (const std::uint32_t rows : {32U, 2048U}) {
            const Floats x = random_values(std::size_t{rows} * width, -3.0f, 3.0f, 40 + width + group + rows);
            for (const bool zc : {false, true}) {
                const Weight w = group_weight(width, zc, 50 + width + group);
                const std::vector<double> want = reference(x, w.v, eps, group, zc);
                const std::string what = "W " + std::to_string(width) + " G " + std::to_string(group) + " R " +
                                         std::to_string(rows) + (zc ? " zero-centred" : " plain");
                CAPTURE(what);
                check_accuracy(what + " bf16", Site(x, width).call(w, eps, group, zc), want, width);
                const Floats got = Site(x, width, dram, DataType::FLOAT32).call(w, eps, group, zc);
                CHECK(fp32_off(what + " fp32", got, want) == 0);
            }
        }
    }
}

TEST_CASE("device: each group's bits are a W = G call's on its columns") {
    constexpr float eps = 1e-6F;
    for (const auto& [width, group] : kGroupShapes) {
        const Floats x = random_values(std::size_t{64} * width, -3.0f, 3.0f, 60 + width + group);
        for (const bool zc : {false, true}) {
            const Weight w = group_weight(width, zc, 70 + width + group);
            for (const DataType dtype : {DataType::BFLOAT16, DataType::FLOAT32}) {
                CAPTURE(width);
                CAPTURE(group);
                CAPTURE(zc);
                CAPTURE(dtype);
                const Floats got = Site(x, width, dram, dtype).call(w, eps, group, zc);
                std::size_t differ = 0;
                for (std::uint32_t g0 = 0; g0 < width; g0 += group) {
                    const Weight wg = bf16_weight(Floats(w.v.begin() + g0, w.v.begin() + g0 + group));
                    const Floats alone = Site(columns(x, width, g0, group), group, dram, dtype).call(wg, eps, 0, zc);
                    differ += static_cast<std::size_t>(!bitwise_equal(columns(got, width, g0, group), alone));
                }
                CHECK_MESSAGE(differ == 0, differ, " of ", width / group, " groups differ from a W = G call");
            }
        }
    }
}

// With x = 1 and eps = 0 the statistic is G · fp32(1/G) = 1 and the scale rsqrt(1) = 1, so the fp32 out is w' itself:
// every finite bf16 weight bit pattern (65,280) must give IEEE fp32 1.0f + w, rounded to nearest even.
TEST_CASE("device: a zero-centred weight is IEEE fp32 1 + w for every finite bf16 w") {
    constexpr std::uint32_t width = 8192, group = 2048;
    Floats patterns;
    for (std::uint32_t b = 0; b < 0x10000U; ++b) {
        if (((b >> 7) & 0xFFU) != 0xFFU) {  // finite
            patterns.push_back(std::bit_cast<float>(b << 16));
        }
    }
    REQUIRE(patterns.size() == 65280);
    const Site site(Floats(std::size_t{32} * width, 1.0f), width, dram, DataType::FLOAT32);
    std::size_t off = 0, checked = 0;
    for (std::size_t p0 = 0; p0 < patterns.size(); p0 += width) {
        Floats v(width, 0.0f);
        std::copy(
            patterns.begin() + static_cast<std::ptrdiff_t>(p0),
            patterns.begin() + static_cast<std::ptrdiff_t>(std::min<std::size_t>(p0 + width, patterns.size())),
            v.begin());
        const Weight w = bf16_weight(v);
        const Floats got = site.call(w, 0.0f, group, true);
        for (std::size_t r = 0; r < 32; ++r) {
            for (std::size_t c = 0; c < width && p0 + c < patterns.size(); ++c) {
                const float want = 1.0f + v[c];
                ++checked;
                if (std::bit_cast<std::uint32_t>(got[(r * width) + c]) != std::bit_cast<std::uint32_t>(want)) {
                    if (off++ < 8) {
                        MESSAGE(
                            "w bits 0x",
                            std::hex,
                            std::bit_cast<std::uint32_t>(v[c]) >> 16,
                            ": got 0x",
                            std::bit_cast<std::uint32_t>(got[(r * width) + c]),
                            " want 0x",
                            std::bit_cast<std::uint32_t>(want));
                    }
                }
            }
        }
    }
    CHECK(checked == std::size_t{32} * 65280);
    CHECK_MESSAGE(off == 0, off, " values differ from IEEE 1.0f + w");
}

TEST_CASE("device: grouped rows, a row in all 32 rows and R = 64, 4,096 give R = 32's bits") {
    constexpr std::uint32_t width = 8192, group = 2048;
    constexpr float eps = 1e-6F;
    const Weight w = group_weight(width, true, 80);
    {
        const Floats row = random_values(width, -3.0f, 3.0f, 81);
        const Floats got = Site(repeat_rows(row, 32), width, dram, DataType::FLOAT32).call(w, eps, group, true);
        const Floats got64 = Site(repeat_rows(row, 64), width, dram, DataType::FLOAT32).call(w, eps, group, true);
        std::size_t differ = 0;
        for (std::size_t r = 0; r < 64; ++r) {
            // NOLINTNEXTLINE(bugprone-suspicious-memory-comparison): bit-exact rows wanted
            differ += static_cast<std::size_t>(r < 32 && std::memcmp(&got[r * width], got.data(), width * 4) != 0);
            // NOLINTNEXTLINE(bugprone-suspicious-memory-comparison): bit-exact rows wanted
            differ += static_cast<std::size_t>(std::memcmp(&got64[r * width], got.data(), width * 4) != 0);
        }
        CHECK_MESSAGE(differ == 0, differ, " rows differ from row 0");
    }
    // Distinct rows, so that a wrong page in a later launch cannot read or write a copy of the right rows. R = 4,096:
    // 512 pairs, launches of 110 on the p150a. Each 32-row block against an R = 32 call on it.
    for (const std::uint32_t rows : {64U, 4096U}) {
        CAPTURE(rows);
        const Floats x = random_values(std::size_t{rows} * width, -3.0f, 3.0f, 82);
        const Floats got = Site(x, width, dram, DataType::FLOAT32).call(w, eps, group, true);
        Site block(Floats(std::size_t{32} * width), width, dram, DataType::FLOAT32);
        std::size_t differ = 0;
        const std::size_t n = std::size_t{32} * width;
        for (std::size_t b = 0; b < rows / 32; ++b) {
            const auto at = [&](const Floats& v) { return v.begin() + static_cast<std::ptrdiff_t>(b * n); };
            write_in(block, Floats(at(x), at(x) + static_cast<std::ptrdiff_t>(n)));
            differ += static_cast<std::size_t>(!bitwise_equal(
                Floats(at(got), at(got) + static_cast<std::ptrdiff_t>(n)), block.call(w, eps, group, true)));
        }
        CHECK_MESSAGE(differ == 0, differ, " of ", rows / 32, " row tiles differ from an R = 32 call");
    }
}

TEST_CASE("device: grouped calls, repeated, cached, replayed and in L1, are bitwise equal") {
    constexpr std::uint32_t width = 8192, group = 2048;
    constexpr float eps = 1e-6F;
    const Floats xa = random_values(std::size_t{32} * width, -3.0f, 3.0f, 90);
    const Floats xb = random_values(std::size_t{32} * width, -2.0f, 2.0f, 91);
    const Weight wa = group_weight(width, true, 92), wb = group_weight(width, true, 93);
    Site a(xa, width, dram, DataType::FLOAT32), b(xb, width, dram, DataType::FLOAT32);
    const Floats first = a.call(wa, eps, group, true);
    CHECK(bitwise_equal(a.call(wa, eps, group, true), first));
    const std::size_t entries = device().get_program_cache().num_entries();
    const Floats other = b.call(wb, eps, group, true);  // other buffers, the same program
    CHECK(device().get_program_cache().num_entries() == entries);
    CHECK(bitwise_equal(Site(xa, width, dram, DataType::FLOAT32).call(wa, eps, group, true), first));
    {
        Weight wl1{ttnn::to_memory_config(wa.t, l1), wa.v};
        CHECK(bitwise_equal(Site(xa, width, l1, DataType::FLOAT32).call(wl1, eps, group, true), first));
    }

    ttnn::MeshDevice* mesh = &device();
    const auto trace = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
    ttiom::ops::block_norm(a.in, wa.t, eps, a.out, group, true);
    ttiom::ops::block_norm(b.in, wb.t, eps, b.out, group, true);
    ttnn::operations::trace::end_trace_capture(mesh, trace, ttnn::QueueId(0));
    write_in(a, xb);
    write_in(b, xa);
    ttnn::operations::trace::execute_trace(mesh, trace, ttnn::QueueId(0), true);
    const Floats ra = a.out.to_vector<float>(), rb = b.out.to_vector<float>();
    ttnn::operations::trace::release_trace(mesh, trace);
    CHECK(bitwise_equal(ra, Site(xb, width, dram, DataType::FLOAT32).call(wa, eps, group, true)));
    CHECK(bitwise_equal(rb, Site(xa, width, dram, DataType::FLOAT32).call(wb, eps, group, true)));
    CHECK(!bitwise_equal(rb, other));  // the replay read the new input
}

TEST_CASE("device: grouped calls allocate no device memory") {
    constexpr std::uint32_t width = 8192, group = 2048;
    const Weight w = group_weight(width, true, 94);
    const Site site(random_values(std::size_t{256} * width, -1.0f, 1.0f, 95), width, dram, DataType::FLOAT32);
    ttiom::ops::block_norm(site.in, w.t, 1e-6F, site.out, group, true);  // compiled
    tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
    const auto& allocator = device().allocator();
    const std::size_t dram_bytes = allocator->get_statistics(BufferType::DRAM).total_allocated_bytes;
    const std::size_t l1_bytes = allocator->get_statistics(BufferType::L1).total_allocated_bytes;
    for (int i = 0; i < 3; ++i) {
        ttiom::ops::block_norm(site.in, w.t, 1e-6F, site.out, group, true);
    }
    tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
    CHECK(allocator->get_statistics(BufferType::DRAM).total_allocated_bytes == dram_bytes);
    CHECK(allocator->get_statistics(BufferType::L1).total_allocated_bytes == l1_bytes);
}

// Under TT_METAL_MOCK_CLUSTER_DESC_PATH (no device): the program is built and its kernels JIT-compiled. Not registered;
// a kernel edit's compile check.
TEST_CASE("mock: the kernels compile") {
    auto& d = device();
    for (const std::uint32_t width : {kW, 512U}) {
        for (const std::uint32_t rows : {32U, 2048U, 4096U}) {
            const ttnn::Tensor in = ttnn::create_device_tensor(spec(rows, width), &d);
            const ttnn::Tensor out = ttnn::create_device_tensor(spec(rows, width, DataType::BFLOAT16), &d);
            const ttnn::Tensor w = ttnn::create_device_tensor(
                TensorSpec(
                    ttnn::Shape({1, width}),
                    tt::tt_metal::TensorLayout(DataType::BFLOAT16, tt::tt_metal::PageConfig(ttnn::Layout::TILE), dram)),
                &d);
            ttiom::ops::block_norm(in, w, 1e-6F, out);
        }
    }
}
