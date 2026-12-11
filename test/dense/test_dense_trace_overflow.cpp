// SPDX-License-Identifier: Apache-2.0

// Traces::capture past the trace region, on a device opened with a small region (kRegion): both ways tt-metal's
// end_trace_capture fails on a full region end in Traces' readable error (the segment, its size, the region,
// device.trace_region_mib), not tt-metal's raw TT_FATAL, and the device captures again afterwards. The segments are
// ttnn::adds on small preallocated tensors, so nothing is allocated inside a capture.

#include <doctest/doctest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

#include "dense/memory_report.hpp"
#include "dense/trace.hpp"
#include "device_fixture.hpp"

namespace {

using ttiom::dense::SegmentId;
using ttiom::dense::Traces;

constexpr std::size_t kRegion = std::size_t{1} << 20;

ttnn::MeshDevice& mesh() {
    ttiom::test::dense::set_trace_region_bytes(kRegion);  // the region again is a no-op
    return ttiom::test::dense::device();
}

// Two inputs and a preallocated output: one add() is one small program.
struct Adds {
    ttnn::Tensor a, b, out;

    Adds() {
        const tt::tt_metal::TensorSpec spec(
            ttnn::Shape(std::array<std::uint32_t, 2>{32, 64}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::BFLOAT16, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
        const std::vector<float> ones(std::size_t{32} * 64, 1.0f);
        a = ttnn::Tensor::from_vector(ones, spec, &mesh());
        b = ttnn::Tensor::from_vector(ones, spec, &mesh());
        out = ttnn::create_device_tensor(spec, &mesh());
    }

    void add(int n) {
        for (int i = 0; i < n; ++i) {
            ttnn::add(a, b, std::nullopt, std::nullopt, out);
        }
    }
};

struct Capture {
    std::size_t counted;    // the capture's size in get_trace_buffers_size()
    std::size_t allocated;  // the trace region it takes, over all banks
};

// One capture of `ops` adds (layers = 0: segment H only).
Capture measure(Adds& adds, int ops) {
    Traces traces(mesh(), 0);
    const std::size_t allocated_before = ttiom::dense::trace_allocated_bytes(mesh());
    traces.capture([&](SegmentId) { adds.add(ops); });
    return {
        .counted = traces.stats().total_bytes,
        .allocated = ttiom::dense::trace_allocated_bytes(mesh()) - allocated_before};
}

// The overflow's error is Traces' own, naming `segment` (any segment when empty), the capture's size and the region.
// The counted size is Traces' internal and released with the capture, so the check is that a positive size is there.
void check_overflow(const std::string& what, int layers, const std::string& segment) {
    MESSAGE(what);
    std::smatch size;
    CHECK(std::regex_search(what, size, std::regex(R"(segment \S+ \((\d+) B\) does not fit)")));
    CHECK((!size.empty() && std::stoull(size[1].str()) > 0));
    CHECK(what.find("device.trace_region_mib") != std::string::npos);
    CHECK(what.find(std::to_string(kRegion)) != std::string::npos);
    CHECK(what.rfind("TT_FATAL", 0) != 0);
    bool named = false;
    for (const SegmentId id : ttiom::dense::segment_order(layers)) {
        const std::string n = "segment " + ttiom::dense::name(id) + " ";
        named = named || ((segment.empty() || ttiom::dense::name(id) == segment) && what.find(n) != std::string::npos);
    }
    CHECK(named);
}

// After an overflow, nothing of it stays counted and a capture that fits succeeds.
void check_captures_again(Adds& adds) {
    CHECK(mesh().get_trace_buffers_size() == 0);
    const Capture one = measure(adds, 1);
    CHECK(one.counted > 0);
    CHECK(mesh().get_trace_buffers_size() == 0);
}

std::string overflow(Adds& adds, int layers, int ops) {
    Traces traces(mesh(), layers);
    try {
        traces.capture([&](SegmentId id) { adds.add(id.kind == SegmentId::Kind::H ? ops : 1); });
    } catch (const std::runtime_error& e) {
        CHECK(traces.ids().empty());  // every capture released
        return e.what();
    }
    FAIL("capture() did not throw");
    return {};
}

}  // namespace

// tt-metal counts a capture's pages, but each bank holds whole pages at one address, so a small capture takes a page
// in every bank: the region fills by its banks while the count is still within it (the evidence of the Issue:
// 4,931,584 B counted, 8 × 622,592 B needed).
TEST_CASE("captures that fill the region's banks while their count fits: Traces' error, then capture works again") {
    REQUIRE(mesh().get_trace_buffers_size() == 0);
    Adds adds;
    const Capture one = measure(adds, 1);
    MESSAGE("one add: counted ", one.counted, " B, allocated ", one.allocated, " B; region ", kRegion, " B");
    REQUIRE(ttiom::dense::trace_region_bytes(mesh()) == kRegion);
    REQUIRE(one.counted > 0);
    REQUIRE(one.allocated > one.counted);
    int layers = 0;
    while (((2 * std::size_t(layers)) + 1) * one.allocated <= kRegion) {
        ++layers;
    }
    REQUIRE(((2 * std::size_t(layers)) + 1) * one.counted <= kRegion);  // the count alone would never overflow

    check_overflow(overflow(adds, layers, 1), layers, "");
    check_captures_again(adds);
}

TEST_CASE("one capture past the region by its count: Traces' error naming H, then capture works again") {
    REQUIRE(mesh().get_trace_buffers_size() == 0);
    Adds adds;
    const Capture one = measure(adds, 1);
    const int ops = static_cast<int>((2 * kRegion / one.counted) + 1);
    MESSAGE("H with ", ops, " adds");

    check_overflow(overflow(adds, 0, ops), 0, "H");
    check_captures_again(adds);
}
