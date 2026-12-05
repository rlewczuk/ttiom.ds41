// SPDX-License-Identifier: Apache-2.0

// ttiom::ops::qsa_index_list. Suite `host` (op_qsa_index_list_host): the deal and the chunk bounds of
// qsa_index_list_partition on several grids and widths. Suite `device` (op_qsa_index_list_device): the decode shape
// against the host reference of the formula (qsa_index_list_reference.hpp). Suite `long` (op_qsa_index_list_long):
// the shapes, row independence, memory, the program cache and traces, allocation and invalid calls.

#include <doctest/doctest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/program_cache.hpp>
#include <ttnn/device.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "device_fixture.hpp"
#include "ops/qsa_index_list/partition.hpp"
#include "ops/qsa_index_list/qsa_index_list_detail.hpp"
#include "qsa_index_list_reference.hpp"
#include "ttiom/ops/qsa_index_list.hpp"

using ttiom::ops::detail::kQsaIndexListGranule;
using ttiom::ops::detail::kQsaIndexListMaxChunks;
using ttiom::ops::detail::qsa_index_list_partition;
using ttiom::ops::detail::QsaIndexListPartition;

namespace {

constexpr std::pair<std::uint32_t, std::uint32_t> kGrids[] = {{11, 10}, {8, 8}, {1, 1}};
// L = 4·K + 4 at K = 8 (36: a partial last granule of 4), K = 512 (2,052: 128 granules and one of 4) and K = 3 (16:
// one whole granule).
constexpr std::uint32_t kWidths[] = {36, 2'052, 16};

std::uint32_t granules(std::uint32_t width) { return (width + kQsaIndexListGranule - 1) / kQsaIndexListGranule; }

// Every unit (r, c) once, each core's units contiguous, the loads within one of each other; the bounds on granules,
// ascending, covering the row.
void check_partition(const QsaIndexListPartition& p, std::uint32_t rows, std::uint32_t width, std::uint32_t grid) {
    REQUIRE(p.bounds.size() == p.chunks + 1);
    CHECK(p.width == width);
    CHECK(p.bounds.front() == 0);
    CHECK(p.bounds.back() == granules(width));
    for (std::uint32_t c = 0; c < p.chunks; ++c) {
        CHECK(p.bounds[c] < p.bounds[c + 1]);
        CHECK(p.bounds[c + 1] - p.bounds[c] >= p.bounds.back() - p.bounds[p.chunks - 1]);  // the larger first
        CHECK(p.bounds[c + 1] - p.bounds[c] <= p.bounds[1] - p.bounds[0]);
    }
    REQUIRE(p.first.size() == p.cores);
    REQUIRE(p.count.size() == p.cores);
    CHECK(p.rows == rows);
    CHECK(p.cores == std::min(grid, rows * p.chunks));
    std::uint32_t next = 0, lo = p.count.front(), hi = p.count.front();
    for (std::uint32_t i = 0; i < p.cores; ++i) {
        CHECK(p.first[i] == next);
        next += p.count[i];
        lo = std::min(lo, p.count[i]);
        hi = std::max(hi, p.count[i]);
    }
    CHECK(next == rows * p.chunks);
    CHECK(hi - lo <= 1);
    CHECK(lo >= 1);
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("partition: every unit once, chunks on granules, the default C") {
        for (const auto& [gx, gy] : kGrids) {
            for (const std::uint32_t width : kWidths) {
                for (const std::uint32_t rows : {1U, 7U, 32U, 2048U}) {
                    CAPTURE(gx);
                    CAPTURE(gy);
                    CAPTURE(width);
                    CAPTURE(rows);
                    const std::uint32_t grid = gx * gy;
                    const QsaIndexListPartition p = qsa_index_list_partition(rows, width, gx, gy);
                    check_partition(p, rows, width, grid);
                    // The largest C <= the cap and the granules with R·C <= cores, else 1.
                    const std::uint32_t cap = std::min(kQsaIndexListMaxChunks, granules(width));
                    CHECK(p.chunks >= 1);
                    CHECK(p.chunks <= cap);
                    CHECK((p.chunks == 1 || rows * p.chunks <= grid));
                    CHECK((p.chunks == cap || rows * (p.chunks + 1) > grid));
                    for (std::uint32_t c = 1; c <= granules(width); ++c) {
                        check_partition(qsa_index_list_partition(rows, width, gx, gy, c), rows, width, grid);
                    }
                }
            }
        }
        // The p150a's 110 cores at K = 512.
        CHECK(qsa_index_list_partition(1, 2'052, 11, 10).chunks == kQsaIndexListMaxChunks);
        CHECK(qsa_index_list_partition(32, 2'052, 11, 10).chunks == std::min(3U, kQsaIndexListMaxChunks));
        CHECK(qsa_index_list_partition(32, 2'052, 11, 10, 3).bounds == std::vector<std::uint32_t>{0, 43, 86, 129});
        CHECK(qsa_index_list_partition(2048, 2'052, 11, 10).chunks == 1);
        CHECK(qsa_index_list_partition(2048, 2'052, 11, 10).count.front() == 19);  // 68 cores of 19 rows, 42 of 18
        CHECK(qsa_index_list_partition(2048, 2'052, 11, 10).count.back() == 18);
        CHECK(qsa_index_list_partition(32, 16, 11, 10).chunks == 1);  // one granule
    }

    TEST_CASE("partition: invalid inputs throw") {
        CHECK_THROWS_AS(qsa_index_list_partition(0, 2'052, 11, 10), std::invalid_argument);
        CHECK_THROWS_AS(qsa_index_list_partition(32, 0, 11, 10), std::invalid_argument);
        CHECK_THROWS_AS(qsa_index_list_partition(32, 2'052, 11, 10, 130), std::invalid_argument);
        CHECK_NOTHROW(qsa_index_list_partition(32, 2'052, 11, 10, 129));
        CHECK_THROWS_AS(qsa_index_list_partition(32, 36, 11, 10, 4), std::invalid_argument);
        CHECK_NOTHROW(qsa_index_list_partition(32, 36, 11, 10, 3));
    }
}

// ---- device -------------------------------------------------------------------------------------------------------

namespace {

using tt::tt_metal::BufferType;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::TensorMemoryLayout;
using tt::tt_metal::TensorSpec;
using ttiom::test::qsa_index_list_inputs;
using ttiom::test::qsa_index_list_reference;
using ttiom::test::QsaIndexListInputs;
using ttiom::test::dense::device;
using ttnn::DataType;
using Ids = std::vector<std::uint32_t>;

constexpr std::uint32_t kSkip = ttiom::ops::skip_row;
constexpr std::uint32_t kIdBound = (1U << 30) - 1;  // ids up to 2^30 - 2

const MemoryConfig dram{};
const MemoryConfig l1{TensorMemoryLayout::INTERLEAVED, BufferType::L1};

constexpr std::uint32_t list_width(std::uint32_t k) { return (4 * k) + 4; }

TensorSpec spec(
    std::uint32_t rows,
    std::uint32_t width,
    DataType dtype = DataType::UINT32,
    const MemoryConfig& memory = dram,
    ttnn::Layout layout = ttnn::Layout::ROW_MAJOR) {
    return TensorSpec(
        ttnn::Shape({1, 1, rows, width}), tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout), memory));
}

ttnn::Tensor u32(const Ids& v, std::uint32_t width, const MemoryConfig& memory = dram) {
    const auto rows = static_cast<std::uint32_t>(v.size() / width);
    return ttnn::Tensor::from_vector(v, spec(rows, width, DataType::UINT32, memory), &device());
}

ttnn::Tensor empty(std::uint32_t rows, std::uint32_t width, const MemoryConfig& memory = dram) {
    return ttnn::create_device_tensor(spec(rows, width, DataType::UINT32, memory), &device());
}

void write(const Ids& v, ttnn::Tensor& t) {
    ttnn::copy_to_device(ttnn::Tensor::from_vector(v, t.tensor_spec()), t, ttnn::QueueId(0));
}

std::size_t differing(const Ids& a, const Ids& b) {
    if (a.size() != b.size()) {
        return std::max(a.size(), b.size());
    }
    std::size_t n = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        n += static_cast<std::size_t>(a[i] != b[i]);
    }
    return n;
}

struct Memories {
    const MemoryConfig& picks = dram;
    const MemoryConfig& tails = dram;
    const MemoryConfig& list = dram;
};

// One call on fresh tensors; the list is pre-filled with `fill` (sentinel-free), chunks 0 the default.
Ids call(
    const QsaIndexListInputs& in,
    std::uint32_t k,
    const Memories& m = {},
    std::uint32_t chunks = 0,
    std::uint32_t fill = 0x5A5A'5A5A) {
    const auto rows = static_cast<std::uint32_t>(in.tails.size() / 2);
    const ttnn::Tensor picks = u32(in.picks, k, m.picks), tails = u32(in.tails, 2, m.tails);
    const ttnn::Tensor list = u32(Ids(std::size_t{rows} * list_width(k), fill), list_width(k), m.list);
    ttiom::ops::detail::qsa_index_list(picks, tails, list, chunks);
    return list.to_vector<std::uint32_t>();
}

Ids reference(const QsaIndexListInputs& in, std::uint32_t k) {
    return qsa_index_list_reference(in.picks, in.tails, static_cast<std::uint32_t>(in.tails.size() / 2), k);
}

// Valid counts for R rows at K: the given corners first (those <= K), then random counts in 0 .. K.
Ids valid_counts(
    std::uint32_t rows, std::uint32_t k, std::initializer_list<std::uint32_t> corners, std::uint32_t seed) {
    Ids v;
    for (const std::uint32_t c : corners) {
        if (c <= k && v.size() < rows) {
            v.push_back(c);
        }
    }
    std::mt19937 rng(seed);
    while (v.size() < rows) {
        v.push_back(rng() % (k + 1));
    }
    return v;
}

// The decode-step inputs: R = 32 at K, valid counts 0, 1, 37, 511, 512 among the rows and the rest random, tc
// 0 .. 3 across the rows, the full row 5 at tc = 3 (its tail fills the row up to one sentinel), and two padded rows
// (n = 0, tc = 0).
QsaIndexListInputs decode_inputs(std::uint32_t k, std::uint32_t seed, bool junk) {
    const Ids valid = valid_counts(32, k, {0, 1, 37, 511, 512, k, 0, 0}, seed);
    QsaIndexListInputs in = qsa_index_list_inputs(valid, k, kIdBound, junk, seed);
    for (std::uint32_t r = 0; r < 32; ++r) {
        in.tails[(2 * r) + 1] = r % 4;
    }
    in.tails[(2 * 5) + 1] = 3;
    for (const std::uint32_t r : {6U, 7U}) {  // padded
        std::fill_n(in.picks.begin() + (std::size_t{r} * k), k, kSkip);
        in.tails[(2 * r) + 1] = 0;
    }
    return in;
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("device: R = 32, K = 512 equals the reference") {
        const QsaIndexListInputs in = decode_inputs(512, 1, false);
        const Ids want = reference(in, 512);
        const Ids got = call(in, 512);
        CHECK(differing(got, want) == 0);
        // The corners, on the device's list: the full row 5 at tc = 3 ends in its tail and one sentinel, inside the
        // row's partial last granule; padded rows are all skip_row.
        const std::uint32_t L = list_width(512);
        REQUIRE(in.picks[(5 * 512) + 511] != kSkip);
        const std::uint32_t tb = in.tails[2 * 5];
        CHECK(got[(5 * L) + L - 5] != kSkip);
        for (std::uint32_t j = 0; j < 3; ++j) {
            CHECK(got[(5 * L) + L - 4 + j] == (4 * tb) + j);
        }
        CHECK(got[(5 * L) + L - 1] == kSkip);
        CHECK(std::count(got.begin() + (6 * L), got.begin() + (8 * L), kSkip) == 2 * L);
    }
}

TEST_SUITE("long") {
    TEST_CASE("long: R in {1, 32, 2,048} x K in {8, 512}, ids up to 2^30 - 2, junk after the first skip_row") {
        for (const std::uint32_t k : {8U, 512U}) {
            for (const std::uint32_t rows : {1U, 32U, 2'048U}) {
                CAPTURE(k);
                CAPTURE(rows);
                const Ids valid = valid_counts(rows, k, {k, 0, 1, k - 1, 37}, rows + k);
                QsaIndexListInputs in = qsa_index_list_inputs(valid, k, kIdBound, true, rows * k);
                if (valid[0] > 0) {
                    in.picks[0] = kIdBound - 1;  // the largest id
                }
                in.tails[0] = kIdBound - 1;
                CHECK(differing(call(in, k), reference(in, k)) == 0);
            }
        }
    }

    TEST_CASE("long: every chunk count gives the reference at R = 32") {
        for (const std::uint32_t k : {8U, 512U}) {
            const QsaIndexListInputs in = decode_inputs(k, 2, true);
            const Ids want = reference(in, k);
            const std::uint32_t granules = (list_width(k) + 15) / 16;
            for (std::uint32_t c = 1; c <= std::min(granules, 8U); ++c) {
                CAPTURE(k);
                CAPTURE(c);
                CHECK(differing(call(in, k, {}, c), want) == 0);
            }
        }
    }

    TEST_CASE("long: row independence, R = 32 against every row index of R = 2,048") {
        constexpr std::uint32_t k = 512, L = list_width(k);
        const QsaIndexListInputs base = decode_inputs(k, 3, true);
        const Ids want = call(base, k);
        REQUIRE(differing(want, reference(base, k)) == 0);
        // Layout 0: row i holds base row (7i + 3) % 32, so every row index holds one; layouts 1, 2: the base rows at
        // 32 random indices, the other rows from other seeds.
        for (std::uint32_t layout = 0; layout < 3; ++layout) {
            CAPTURE(layout);
            QsaIndexListInputs in =
                qsa_index_list_inputs(valid_counts(2'048, k, {}, 10 + layout), k, kIdBound, true, 20 + layout);
            Ids from(2'048, 32);  // the base row at each index, 32: none
            if (layout == 0) {
                for (std::uint32_t i = 0; i < 2'048; ++i) {
                    from[i] = ((7 * i) + 3) % 32;
                }
            } else {
                Ids idx(2'048);
                std::iota(idx.begin(), idx.end(), 0U);
                std::shuffle(idx.begin(), idx.end(), std::mt19937(layout));
                for (std::uint32_t b = 0; b < 32; ++b) {
                    from[idx[b]] = b;
                }
            }
            for (std::uint32_t i = 0; i < 2'048; ++i) {
                if (from[i] < 32) {
                    std::copy_n(base.picks.begin() + (from[i] * k), k, in.picks.begin() + (std::size_t{i} * k));
                    std::copy_n(base.tails.begin() + (from[i] * 2), 2, in.tails.begin() + (std::size_t{i} * 2));
                }
            }
            const Ids got = call(in, k);
            std::size_t bad = 0;
            for (std::uint32_t i = 0; i < 2'048; ++i) {
                if (from[i] < 32) {
                    bad += static_cast<std::size_t>(!std::equal(
                        got.begin() + (std::size_t{i} * L),
                        got.begin() + (std::size_t{i} * L) + L,
                        want.begin() + (std::size_t{from[i]} * L)));
                }
            }
            CHECK(bad == 0);
            CHECK(differing(got, reference(in, k)) == 0);
        }
    }

    TEST_CASE("long: entries past 4n + tc are skip_row over a pre-filled list") {
        constexpr std::uint32_t k = 512, L = list_width(k);
        const QsaIndexListInputs in = decode_inputs(k, 4, true);
        for (const std::uint32_t fill : {0x5A5A'5A5AU, 0U}) {
            CAPTURE(fill);
            const Ids got = call(in, k, {}, 0, fill);
            CHECK(differing(got, reference(in, k)) == 0);
            std::size_t bad = 0;
            for (std::uint32_t r = 0; r < 32; ++r) {
                const auto lanes = in.picks.begin() + (std::size_t{r} * k);
                const auto n = static_cast<std::uint32_t>(std::find(lanes, lanes + k, kSkip) - lanes);
                for (std::uint32_t x = (4 * n) + in.tails[(2 * r) + 1]; x < L; ++x) {
                    bad += static_cast<std::size_t>(got[(std::size_t{r} * L) + x] != kSkip);
                }
            }
            CHECK(bad == 0);
        }
    }

    TEST_CASE("long: inputs and list in L1 equal DRAM") {
        for (const std::uint32_t rows : {32U, 2'048U}) {
            CAPTURE(rows);
            constexpr std::uint32_t k = 512;
            const QsaIndexListInputs in =
                qsa_index_list_inputs(valid_counts(rows, k, {k, 0, 37}, 5), k, kIdBound, true, 5);
            const Ids want = call(in, k);
            CHECK(differing(want, reference(in, k)) == 0);
            CHECK(differing(call(in, k, {.picks = l1, .tails = l1, .list = l1}), want) == 0);
            CHECK(differing(call(in, k, {.picks = l1}), want) == 0);
            CHECK(differing(call(in, k, {.tails = l1}), want) == 0);
            CHECK(differing(call(in, k, {.list = l1}), want) == 0);
        }
    }

    TEST_CASE("long: other buffers hit the program cache; a trace replays new picks and tails") {
        constexpr std::uint32_t k = 512, L = list_width(k);
        auto& cache = device().get_program_cache();
        const QsaIndexListInputs a = decode_inputs(k, 6, true), b = decode_inputs(k, 7, false);
        CHECK(differing(call(a, k), reference(a, k)) == 0);
        const std::size_t entries = cache.num_entries();
        CHECK(differing(call(b, k), reference(b, k)) == 0);
        CHECK(cache.num_entries() == entries);

        ttnn::Tensor picks = u32(a.picks, k), tails = u32(a.tails, 2);
        const ttnn::Tensor list = empty(32, L);
        ttnn::MeshDevice* mesh = &device();
        const auto id = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
        ttiom::ops::qsa_index_list(picks, tails, list);
        ttnn::operations::trace::end_trace_capture(mesh, id, ttnn::QueueId(0));
        write(b.picks, picks);
        write(b.tails, tails);
        ttnn::operations::trace::execute_trace(mesh, id, ttnn::QueueId(0), true);
        const Ids replayed = list.to_vector<std::uint32_t>();
        ttnn::operations::trace::release_trace(mesh, id);
        const ttnn::Tensor eager = empty(32, L);
        ttiom::ops::qsa_index_list(picks, tails, eager);
        CHECK(differing(replayed, eager.to_vector<std::uint32_t>()) == 0);
        CHECK(differing(replayed, reference(b, k)) == 0);
        CHECK(cache.num_entries() == entries);
    }

    TEST_CASE("long: calls allocate no device memory") {
        constexpr std::uint32_t k = 512;
        const QsaIndexListInputs in = qsa_index_list_inputs(valid_counts(2'048, k, {k}, 8), k, kIdBound, true, 8);
        const ttnn::Tensor picks = u32(in.picks, k), tails = u32(in.tails, 2), list = empty(2'048, list_width(k));
        ttiom::ops::qsa_index_list(picks, tails, list);  // compiled
        tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
        const auto& allocator = device().allocator();
        const std::size_t dram_bytes = allocator->get_statistics(BufferType::DRAM).total_allocated_bytes;
        const std::size_t l1_bytes = allocator->get_statistics(BufferType::L1).total_allocated_bytes;
        for (int i = 0; i < 3; ++i) {
            ttiom::ops::qsa_index_list(picks, tails, list);
        }
        tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
        CHECK(allocator->get_statistics(BufferType::DRAM).total_allocated_bytes == dram_bytes);
        CHECK(allocator->get_statistics(BufferType::L1).total_allocated_bytes == l1_bytes);
    }

    TEST_CASE("long: invalid calls throw std::invalid_argument naming the tensor") {
        using Catch = doctest::Contains;
        const auto tensor = [](std::uint32_t rows,
                               std::uint32_t width,
                               DataType dtype = DataType::UINT32,
                               ttnn::Layout layout = ttnn::Layout::ROW_MAJOR) {
            return ttnn::create_device_tensor(spec(rows, width, dtype, dram, layout), &device());
        };
        const ttnn::Tensor p = tensor(32, 512), t = tensor(32, 2), l = tensor(32, 2'052);
        CHECK_NOTHROW(ttiom::ops::qsa_index_list(p, t, l));
        const auto throws =
            [](const ttnn::Tensor& pk, const ttnn::Tensor& tl, const ttnn::Tensor& ls, const char* name) {
                CAPTURE(name);
                CHECK_THROWS_WITH_AS(ttiom::ops::qsa_index_list(pk, tl, ls), Catch(name), std::invalid_argument);
            };
        throws(p, t, tensor(32, 2'048), "list");  // widths
        throws(p, t, tensor(32, 2'056), "list");
        throws(p, tensor(32, 3), l, "tails");
        throws(p, tensor(32, 1), l, "tails");
        throws(p, tensor(16, 2), l, "tails");  // R
        throws(p, t, tensor(16, 2'052), "list");
        throws(tensor(16, 512), t, l, "tails");
        throws(tensor(32, 512, DataType::INT32), t, l, "picks");  // dtype
        throws(p, tensor(32, 2, DataType::FLOAT32), l, "tails");
        throws(p, t, tensor(32, 2'052, DataType::INT32), "list");
        throws(tensor(32, 512, DataType::UINT32, ttnn::Layout::TILE), t, l, "picks");  // TILE
        throws(p, t, tensor(32, 2'052, DataType::UINT32, ttnn::Layout::TILE), "list");
        throws(p, t, p, "picks");  // list aliases an input
        throws(p, t, t, "tails");
        const std::uint32_t over = ttiom::ops::qsa_index_list_max_picks + 1;  // K over the cap
        throws(tensor(1, over), tensor(1, 2), tensor(1, list_width(over)), "picks");
    }
}

// Under TT_METAL_MOCK_CLUSTER_DESC_PATH (no device): the program is built and the kernel JIT-compiled. Not
// registered; a kernel edit's compile check.
TEST_CASE("mock: the kernel compiles") {
    for (const std::uint32_t k : {8U, 512U}) {
        for (const std::uint32_t rows : {32U, 2048U}) {
            ttiom::ops::qsa_index_list(empty(rows, k), empty(rows, 2), empty(rows, list_width(k)));
        }
    }
}
