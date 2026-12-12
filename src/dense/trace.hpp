// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/operations/trace.hpp>

namespace ttiom::dense {

// One Traced Segment of the 32-row step (docs/architecture.md § 6.1): A_L and B_L per layer, then H. B_L has
// variants, one capture each (MoeHook::variants): 0 in the step order, the others beside it.
struct SegmentId {
    enum class Kind : std::uint8_t { A, B, H } kind;
    int layer;        // H: the layer count
    int variant = 0;  // B only
};

inline constexpr int kDecodeRows = 32;  // the step shape the segments are traced and replayed at

std::string name(SegmentId);  // "A_0", "B_0", …, "B_39", "H"; "B_3v1" for B_3's variant 1
// A_0, B_0, A_1, …, B_{layers−1}, H: the step order, 2 · layers + 1 segments (two per backbone layer, then H).
std::vector<SegmentId> segment_order(int layers);

// Whether a step of shape R replays its segments: R == 32, replay on and no eager mode set.
bool replays(int R, bool replay_on, bool eager_set);

struct TraceStats {
    // capture size per segment, in segment_order(layers), then the B variants above 0 by layer
    std::vector<std::pair<SegmentId, std::size_t>> bytes;
    std::size_t total_bytes = 0, region_bytes = 0;

    void add(SegmentId, std::size_t bytes);   // appends and adds to total_bytes
    void print(std::ostream&) const;          // one line per segment, then the total and the region
    void print_summary(std::ostream&) const;  // open's line: count, total, region, the largest segment
};

// The 2 · layers + 1 captures of a LayerStack, and B_L's other variants, made once by capture() and released by the
// destructor.
class Traces {
public:
    Traces(ttnn::MeshDevice& device, int layers) : device_(device), layers_(layers) {}
    Traces(const Traces&) = delete;
    Traces& operator=(const Traces&) = delete;
    ~Traces();  // waits for CQ0, then releases each capture

    // run(id) eagerly for every segment in segment_order(layers) and for B_L's variants 1 .. variants(L) − 1 (none
    // without `variants`), then again for each inside a capture on CQ0, the variants after the step order (all
    // warm-ups before the first capture: docs/architecture.md § 4.3 item 5). A capture past the trace region throws
    // std::runtime_error naming the segment, the sizes and device.trace_region_mib, after releasing every capture made.
    void capture(const std::function<void(SegmentId)>& run, const std::function<int(int layer)>& variants = {});
    // execute_trace on CQ0, non-blocking; throws std::out_of_range before capture() and for a variant not captured
    void replay(SegmentId);
    const TraceStats& stats() const { return stats_; }
    const std::vector<ttnn::MeshTraceId>& ids() const { return ids_; }  // in segment_order(layers)
    ttnn::MeshTraceId id(SegmentId) const;  // any segment's, variants included; std::out_of_range as replay

private:
    void release_all() noexcept;
    void keep(SegmentId, ttnn::MeshTraceId);  // into ids_ or variant_ids_
    std::vector<ttnn::MeshTraceId> all_ids() const;

    ttnn::MeshDevice& device_;
    int layers_;
    std::vector<ttnn::MeshTraceId> ids_;  // segment_order(layers_) index: A_L 2L, B_L 2L + 1, H 2 · layers
    std::vector<std::vector<ttnn::MeshTraceId>> variant_ids_;  // per layer, B_L's variants 1, 2, …
    TraceStats stats_;
};

}  // namespace ttiom::dense
