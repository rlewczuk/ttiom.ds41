// SPDX-License-Identifier: Apache-2.0

// ttiom::ops::read_tile_rows on the device, against a host scatter of the src rows that tt-metal's host untilize
// gives (the src read back: Tensor::cpu, to_vector), compared bit for bit over all of dst, which starts with a random
// pattern so that every row the call must leave alone is checked too.

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <numeric>
#include <optional>
#include <set>
#include <string>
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
#include <ttnn/types.hpp>

#include "alloc_check.hpp"
#include "dense/tensor_helpers.hpp"
#include "device_fixture.hpp"
#include "ttiom/ops/tile_row_read.hpp"

using ttiom::ops::read_tile_rows;
using ttiom::ops::skip_row;
using ttiom::ops::tile_row_read_dense_rows;
using ttiom::test::dense::device;

namespace {

using Bits = std::vector<std::uint32_t>;  // fp32 bit patterns, row-major
using Ids = std::vector<std::uint32_t>;
using tt::tt_metal::BufferType;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::TensorMemoryLayout;
using tt::tt_metal::TensorSpec;
using ttnn::DataType;

constexpr std::uint32_t kVocab = 248'320;  // Qwen's vocabulary: the head's logits width

const MemoryConfig dram{};
const MemoryConfig l1{TensorMemoryLayout::INTERLEAVED, BufferType::L1};

TensorSpec spec(
    DataType dtype,
    const std::vector<std::uint32_t>& shape,
    ttnn::Layout layout = ttnn::Layout::ROW_MAJOR,
    const MemoryConfig& memory = dram) {
    return TensorSpec(ttnn::Shape(shape), tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout), memory));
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
    std::uint32_t below(std::uint64_t n) { return static_cast<std::uint32_t>(next() % n); }
};

// Random fp32 bit patterns, with -0, NaN payloads, infinities and denormals at the start of every row.
Bits matrix(std::uint32_t rows, std::uint32_t width, std::uint64_t seed) {
    Random rng{seed};
    Bits b(std::size_t{rows} * width);
    for (auto& v : b) {
        v = static_cast<std::uint32_t>(rng.next());
    }
    const std::uint32_t specials[] = {0x8000'0000, 0x7FC0'0001, 0xFF80'0123, 0x7F80'0000, 0x0000'0001, 0x807F'FFFF};
    for (std::uint32_t r = 0; r < rows; ++r) {
        std::copy_n(
            std::begin(specials),
            std::min<std::size_t>(std::size(specials), width),
            b.begin() + std::ptrdiff_t{r} * width);
    }
    return b;
}

std::vector<float> floats(const Bits& b) {
    std::vector<float> f(b.size());
    std::transform(b.begin(), b.end(), f.begin(), [](std::uint32_t v) { return std::bit_cast<float>(v); });
    return f;
}

Bits bits(const std::vector<float>& f) {
    Bits b(f.size());
    std::transform(f.begin(), f.end(), b.begin(), [](float v) { return std::bit_cast<std::uint32_t>(v); });
    return b;
}

ttnn::Tensor ids_tensor(const Ids& ids, ttnn::MeshDevice* dev = &device(), const MemoryConfig& memory = dram) {
    return ttnn::Tensor::from_vector(
        ids, spec(DataType::UINT32, {static_cast<std::uint32_t>(ids.size())}, ttnn::Layout::ROW_MAJOR, memory), dev);
}

// A TILE fp32 src [1, 1, R, W] on the device (or, dev == nullptr, on the host) and its rows as the host untilize
// reads them back.
struct Src {
    std::uint32_t num_rows, width;
    ttnn::Tensor tensor;
    Bits host;

    Src(std::uint32_t r, std::uint32_t w, std::uint64_t seed, ttnn::MeshDevice* dev = &device()) :
        num_rows(r),
        width(w),
        tensor(ttnn::Tensor::from_vector(
            floats(matrix(r, w, seed)), spec(DataType::FLOAT32, {1, 1, r, w}, ttnn::Layout::TILE), dev)),
        host(bits((dev == nullptr ? tensor : tensor.cpu()).to_vector<float>())) {}
};

// A ROW_MAJOR fp32 dst [1, 1, T, W] prefilled with a random pattern, and its expected rows.
struct Dst {
    std::uint32_t num_rows, width;
    Bits host;
    ttnn::Tensor tensor;

    Dst(std::uint32_t t, std::uint32_t w, std::uint64_t seed) :
        num_rows(t),
        width(w),
        host(matrix(t, w, seed)),
        tensor(ttnn::Tensor::from_vector(floats(host), spec(DataType::FLOAT32, {1, 1, t, w}), &device())) {}

    // The host scatter of one call.
    void apply(const Bits& src, const Ids& ids, std::uint32_t row_offset) {
        for (std::size_t r = 0; r < ids.size(); ++r) {
            if (row_offset < num_rows && ids[r] < num_rows - row_offset) {
                std::copy_n(
                    src.begin() + static_cast<std::ptrdiff_t>(r * width),
                    width,
                    host.begin() + static_cast<std::ptrdiff_t>(std::size_t{ids[r] + row_offset} * width));
            }
        }
    }

    // Compares every bit of the device dst with the expected rows; lists the first rows that differ.
    void check(const std::string& what) const {
        const Bits got = bits(tensor.to_vector<float>());
        REQUIRE(got.size() == host.size());
        std::set<std::uint32_t> wrong;
        for (std::size_t k = 0; k < got.size(); ++k) {
            if (got[k] != host[k]) {
                wrong.insert(static_cast<std::uint32_t>(k / width));
            }
        }
        if (wrong.empty()) {
            CHECK(true);
            return;
        }
        std::string first;
        int listed = 0;
        for (const std::uint32_t row : wrong) {
            if (++listed > 8) {
                break;
            }
            first += " " + std::to_string(row);
        }
        FAIL_CHECK(what, ": ", wrong.size(), " dst rows differ, the first:", first);
    }
};

void call_and_check(const Src& s, Dst& d, const Ids& ids, std::uint32_t row_offset, const std::string& what) {
    CAPTURE(what);
    read_tile_rows(s.tensor, ids_tensor(ids), d.tensor, row_offset);
    d.apply(s.host, ids, row_offset);
    d.check(what);
}

// H's head row table: 0 at `row`, skip_row elsewhere.
Ids head_row(std::uint32_t num_rows, std::uint32_t row) {
    Ids ids(num_rows, skip_row);
    ids[row] = 0;
    return ids;
}

// Rows [first, first + n) to themselves, skip_row elsewhere.
Ids identity(std::uint32_t num_rows, std::uint32_t first, std::uint32_t n) {
    Ids ids(num_rows, skip_row);
    std::iota(ids.begin() + first, ids.begin() + first + n, first);
    return ids;
}

}  // namespace

TEST_CASE("the host untilize gives back the src bits") {
    // The reference itself: tt-metal's host tilize and untilize keep every fp32 pattern.
    const Src s(32, 96, 1);
    CHECK(s.host == matrix(32, 96, 1));
}

TEST_CASE("width 248,320: the head row, every row and row ranges on both paths") {
    constexpr std::uint32_t k = tile_row_read_dense_rows;
    static_assert(k >= 2 && k <= 32);
    const Src s(32, kVocab, 11);
    Dst head(1, kVocab, 12);
    call_and_check(s, head, head_row(32, 31), 0, "head row 31 into [1, vocab]");
    call_and_check(s, head, head_row(32, 0), 0, "head row 0 into [1, vocab]");
    Dst all(32, kVocab, 13);
    call_and_check(s, all, identity(32, 0, 32), 0, "every row (dense)");
    Dst range(32, kVocab, 14);
    call_and_check(s, range, identity(32, 5, 11), 0, "rows [5, 16) (dense)");
    call_and_check(s, range, identity(32, 20, k), 3, "K rows at row_offset 3 (dense)");
    call_and_check(s, range, identity(32, 9, k - 1), 1, "K - 1 rows at row_offset 1 (row by row)");
}

TEST_CASE("small widths: uneven splits, two tile rows, skips, row_offset and a permuted table") {
    std::uint64_t seed = 21;
    for (const std::uint32_t width : {32U, 96U, 160U}) {
        for (const std::uint32_t num_rows : {32U, 64U}) {
            CAPTURE(width);
            CAPTURE(num_rows);
            const Src s(num_rows, width, seed++);
            constexpr std::uint32_t t = 80;
            constexpr std::uint32_t row_offset = 7;
            Random rng{seed++};
            // A permutation of [0, T): targets >= T - row_offset are skipped by the limit, then skips.
            Ids perm(t);
            std::iota(perm.begin(), perm.end(), 0U);
            for (std::size_t i = perm.size() - 1; i > 0; --i) {
                std::swap(perm[i], perm[rng.below(i + 1)]);
            }
            Ids ids(perm.begin(), perm.begin() + num_rows);
            for (std::uint32_t r = 0; r < num_rows; r += 5) {
                ids[r] = skip_row;
            }
            Dst d(t, width, seed++);
            call_and_check(s, d, ids, row_offset, "a permuted table at row_offset 7");
            call_and_check(s, d, ids, t, "row_offset T: nothing written");
            call_and_check(s, d, identity(num_rows, 0, num_rows), 0, "identity (dense)");
            if (num_rows == 64) {
                // Tile row 0 dense, tile row 1 row by row, at row_offset 2.
                Ids mixed = identity(64, 0, 32);
                mixed[40] = 41;
                mixed[57] = 58;
                call_and_check(s, d, mixed, 2, "tile row 0 dense, tile row 1 row by row");
                // Tile row 0 row by row, then tile row 1 dense (its tile reads reuse the row slots), into a fresh
                // random dst.
                Ids rd = identity(64, 32, 32);
                rd[3] = 3;
                Dst fresh(t, width, seed++);
                call_and_check(s, fresh, rd, 0, "tile row 0 row by row, tile row 1 dense");
            }
        }
    }
}

TEST_CASE("src as a page view of a wider padded TILE tensor, rows in L1") {
    // The head's logits: the vocabulary's tile columns are the first pages of a wider tensor.
    constexpr std::uint32_t width = 2'048;
    constexpr std::uint32_t padded = 2'560;
    const Src full(32, padded, 31);
    const ttnn::Tensor view = ttiom::dense::page_view(full.tensor, ttnn::Shape({1, 1, 32, width}));
    Bits expected(std::size_t{32} * width);
    for (std::uint32_t r = 0; r < 32; ++r) {
        std::copy_n(
            full.host.begin() + std::ptrdiff_t{r} * padded, width, expected.begin() + std::ptrdiff_t{r} * width);
    }
    Dst d(1, width, 32);
    const Ids ids = head_row(32, 19);
    read_tile_rows(view, ids_tensor(ids, &device(), l1), d.tensor);
    d.apply(expected, ids, 0);
    d.check("page view, head row 19");
}

TEST_CASE("validation: invalid calls throw") {
    const auto tensor = [](DataType dtype,
                           const std::vector<std::uint32_t>& shape,
                           ttnn::Layout layout = ttnn::Layout::ROW_MAJOR,
                           const MemoryConfig& memory = dram) {
        return ttnn::create_device_tensor(spec(dtype, shape, layout, memory), &device());
    };
    const auto tile = ttnn::Layout::TILE;
    const ttnn::Tensor src = tensor(DataType::FLOAT32, {1, 1, 32, 128}, tile);
    const ttnn::Tensor dst = tensor(DataType::FLOAT32, {1, 1, 4, 128});
    const ttnn::Tensor rows = ids_tensor(Ids(32, skip_row));
    CHECK_NOTHROW(read_tile_rows(src, rows, dst));

    // Built outside the checks, so that each throw comes from read_tile_rows's own validation.
    const ttnn::Tensor src_bf16 = tensor(DataType::BFLOAT16, {1, 1, 32, 128}, tile);
    const ttnn::Tensor src_rm = tensor(DataType::FLOAT32, {1, 1, 32, 128});
    const ttnn::Tensor src_l1 = tensor(DataType::FLOAT32, {1, 1, 32, 128}, tile, l1);
    const ttnn::Tensor src_short = tensor(DataType::FLOAT32, {1, 1, 16, 128}, tile);  // R not a multiple of 32
    const ttnn::Tensor src_narrow = tensor(DataType::FLOAT32, {1, 1, 32, 48}, tile);  // W not a multiple of 32
    const ttnn::Tensor dst_tile = tensor(DataType::FLOAT32, {1, 1, 32, 128}, tile);
    const ttnn::Tensor dst_bf16 = tensor(DataType::BFLOAT16, {1, 1, 4, 128});
    const ttnn::Tensor dst_wide = tensor(DataType::FLOAT32, {1, 1, 4, 256});
    const ttnn::Tensor dst_l1 = tensor(DataType::FLOAT32, {1, 1, 4, 128}, ttnn::Layout::ROW_MAJOR, l1);
    const ttnn::Tensor dst_narrow = tensor(DataType::FLOAT32, {1, 1, 4, 48});
    const ttnn::Tensor rows_long = ids_tensor(Ids(64, skip_row));
    const ttnn::Tensor rows_int32 = tensor(DataType::INT32, {32});
    CHECK_THROWS_WITH(read_tile_rows(src_bf16, rows, dst), doctest::Contains("not FLOAT32"));
    CHECK_THROWS_WITH(read_tile_rows(src_rm, rows, dst), doctest::Contains("src is not in TILE"));
    CHECK_THROWS_WITH(read_tile_rows(src_l1, rows, dst), doctest::Contains("src is not in DRAM"));
    CHECK_THROWS_WITH(
        read_tile_rows(src_short, ids_tensor(Ids(16, skip_row)), dst), doctest::Contains("src has shape"));
    CHECK_THROWS_WITH(read_tile_rows(src_narrow, rows, dst_narrow), doctest::Contains("src has shape"));
    CHECK_THROWS_WITH(read_tile_rows(src, rows, dst_tile), doctest::Contains("dst is not in ROW_MAJOR"));
    CHECK_THROWS_WITH(read_tile_rows(src, rows, dst_bf16), doctest::Contains("BFLOAT16, src is"));
    CHECK_THROWS_WITH(read_tile_rows(src, rows, dst_wide), doctest::Contains("dst has shape"));
    CHECK_THROWS_WITH(read_tile_rows(src, rows, dst_l1), doctest::Contains("dst is not in DRAM"));
    CHECK_THROWS_WITH(read_tile_rows(src, rows_long, dst), doctest::Contains("rows has shape"));
    CHECK_THROWS_WITH(read_tile_rows(src, rows_int32, dst), doctest::Contains("not UINT32"));
    // The L1 bound: 131,104 row ids alone take over 512 KiB.
    const ttnn::Tensor big_src = tensor(DataType::FLOAT32, {1, 1, 131'104, 32}, tile);
    const ttnn::Tensor big_rows = tensor(DataType::UINT32, {131'104});
    const ttnn::Tensor big_dst = tensor(DataType::FLOAT32, {1, 1, 1, 32});
    CHECK_THROWS_WITH(read_tile_rows(big_src, big_rows, big_dst), doctest::Contains("L1 scratch"));
}

TEST_CASE("calls on other tensors and at another row_offset reuse the cached program") {
    const Src first(32, 160, 41);
    Dst d1(40, 160, 42);
    call_and_check(first, d1, identity(32, 0, 32), 0, "first call");
    const std::size_t entries = device().get_program_cache().num_entries();
    const Src other(32, 160, 43);
    Dst d2(40, 160, 44);
    call_and_check(other, d2, identity(32, 0, 32), 8, "other tensors, row_offset 8");
    call_and_check(other, d1, head_row(32, 3), 39, "row_offset 39");
    CHECK(device().get_program_cache().num_entries() == entries);
}

TEST_CASE("a trace replays with new src bytes and tables, across the dense threshold, equal to eager") {
    ttnn::MeshDevice* mesh = &device();
    Src s(32, kVocab, 51);
    Dst d(32, kVocab, 52);
    Ids ids = head_row(32, 31);
    ttnn::Tensor rows = ids_tensor(ids);
    read_tile_rows(s.tensor, rows, d.tensor);  // compiled before the capture
    d.apply(s.host, ids, 0);
    const auto trace = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
    read_tile_rows(s.tensor, rows, d.tensor);
    ttnn::operations::trace::end_trace_capture(mesh, trace, ttnn::QueueId(0));
    std::uint64_t seed = 53;
    // One row, every row (dense), one row again.
    for (const std::uint32_t row : {0U, 32U, 17U}) {
        CAPTURE(row);
        ids = row == 32 ? identity(32, 0, 32) : head_row(32, row);
        const Src next(32, kVocab, seed++, nullptr);  // on the host: no allocation while the trace lives
        ttnn::copy_to_device(ids_tensor(ids, nullptr), rows, ttnn::QueueId(0));
        ttnn::copy_to_device(next.tensor, s.tensor, ttnn::QueueId(0));
        ttnn::operations::trace::execute_trace(mesh, trace, ttnn::QueueId(0), false);
        d.apply(next.host, ids, 0);
        d.check("trace replay at head row " + std::to_string(row));
    }
    ttnn::operations::trace::release_trace(mesh, trace);
}

TEST_CASE("calls allocate no device memory, on both paths") {
    const Src s(32, kVocab, 61);
    const Dst d(32, kVocab, 62);
    const ttnn::Tensor one = ids_tensor(head_row(32, 31));
    const ttnn::Tensor all = ids_tensor(identity(32, 0, 32));
    read_tile_rows(s.tensor, one, d.tensor);  // compiled outside the check
    ttiom::test::dense::expect_no_allocation(device(), [&] {
        for (int i = 0; i < 3; ++i) {
            read_tile_rows(s.tensor, one, d.tensor);
            read_tile_rows(s.tensor, all, d.tensor);
        }
    });
}

TEST_CASE("time per call, eager and replayed") {
    ttnn::MeshDevice* mesh = &device();
    const Src s(32, kVocab, 71);
    for (const std::uint32_t t : {1U, 32U}) {
        const Dst d(t, kVocab, 72);
        const ttnn::Tensor rows = ids_tensor(t == 1 ? head_row(32, 31) : identity(32, 0, 32));
        constexpr int kRepeats = 100;
        const auto mean_us = [&](const auto& call) {
            for (int i = 0; i < 10; ++i) {
                call();
            }
            tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < kRepeats; ++i) {
                call();
            }
            tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() /
                   kRepeats;
        };
        const double eager = mean_us([&] { read_tile_rows(s.tensor, rows, d.tensor); });
        const auto trace = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
        read_tile_rows(s.tensor, rows, d.tensor);
        ttnn::operations::trace::end_trace_capture(mesh, trace, ttnn::QueueId(0));
        const double replayed =
            mean_us([&] { ttnn::operations::trace::execute_trace(mesh, trace, ttnn::QueueId(0), false); });
        ttnn::operations::trace::release_trace(mesh, trace);
        MESSAGE(
            "fp32 [32, ",
            kVocab,
            "] -> T = ",
            t,
            ", ",
            t,
            " rows: ",
            eager,
            " us per call eager, ",
            replayed,
            " us replayed");
    }
}
