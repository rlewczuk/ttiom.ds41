// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vector>

#include <ttnn/device.hpp>

#include "dense/memory_report.hpp"
#include "dense/points.hpp"
#include "dense/trace.hpp"
#include "ttiom/dense/layer_stack.hpp"

// The LayerStack's internals for DENSE's tests and test-only modes, defined in layer_stack.cpp; a Model's own
// accessors are in its testing.hpp (DeepSeek's: src/models/deepseek/dense/testing.hpp).
namespace ttiom::dense::testing {

const MemoryReport& memory_report(const LayerStack&);
void set_point_sink(LayerStack&, PointSink*);       // null: no points
void set_breakdown(LayerStack&, perf::Breakdown*);  // Config::breakdown after open; null: none
void set_replay(LayerStack&, bool);  // on (the default): steps at R = 32 replay; off: every step runs eagerly
void warm_kv_io(LayerStack&);        // open's kv_io warm-up again: a row read and write-back, a retile of Session 0
const TraceStats& trace_stats(const LayerStack&);                    // the captures of open
const std::vector<ttnn::MeshTraceId>& trace_ids(const LayerStack&);  // theirs, in segment_order(layers)
ttnn::MeshTraceId trace_id(const LayerStack&, SegmentId);            // any segment's, B_L's variants included

}  // namespace ttiom::dense::testing
