// SPDX-License-Identifier: Apache-2.0

#include "alloc_check.hpp"

#include <doctest/doctest.h>

#include <format>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/buffer_types.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_command_queue.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/graph/graph_consts.hpp>
#include <ttnn/graph/graph_processor.hpp>
#include <ttnn/graph/graph_trace_utils.hpp>

#include "ttiom/dense/layer_stack.hpp"

namespace ttiom::test::dense {

namespace {

void finish(ttnn::MeshDevice& device) { tt::tt_metal::distributed::Finish(device.mesh_command_queue(0)); }

// A graph node's param as text: the trace's params are strings or numbers.
std::string param(const nlohmann::json& params, const char* key) {
    if (!params.contains(key)) {
        return "?";
    }
    const nlohmann::json& v = params[key];
    return v.is_string() ? v.get<std::string>() : v.dump();
}

}  // namespace

AllocTotals alloc_totals(ttnn::MeshDevice& device) {
    using tt::tt_metal::BufferType;
    const auto& allocator = device.allocator();
    return {
        .dram = allocator->get_statistics(BufferType::DRAM).total_allocated_bytes,
        .l1 = allocator->get_statistics(BufferType::L1).total_allocated_bytes};
}

std::pair<AllocTotals, AllocTotals> allocation_around(
    ttnn::MeshDevice& device, const std::function<void()>& step, std::string_view label) {
    const AllocTotals before = alloc_totals(device);
    step();
    finish(device);
    const AllocTotals after = alloc_totals(device);
    std::clog << "alloc check" << (label.empty() ? "" : ", ") << label << ": dram " << before.dram << " -> "
              << after.dram << " B, l1 " << before.l1 << " -> " << after.l1 << " B\n";
    return {before, after};
}

void expect_no_allocation(ttnn::MeshDevice& device, const std::function<void()>& step) {
    const auto [before, after] = allocation_around(device, step);
    CHECK(after.dram == before.dram);
    CHECK(after.l1 == before.l1);
}

GraphPeak graph_peak(ttnn::MeshDevice& device, const std::function<void()>& step) {
    namespace graph = ttnn::graph;
    nlohmann::json trace;
    {
        graph::ScopedGraphCapture capture(graph::GraphProcessor::RunMode::NORMAL);
        step();
        finish(device);
        trace = capture.end_graph_capture();
    }
    GraphPeak peak{};
    for (const auto& node : trace) {
        if (node.contains(graph::kNodeType) && node[graph::kNodeType] == graph::kNodeBufferAllocate) {
            ++peak.buffer_allocations;
        }
    }
    const graph::DRAMUsage dram = graph::extract_dram_usage(trace);
    peak.dram_peak_bytes = dram.peak;
    peak.dram_allocated_bytes = dram.total_allocations;
    peak.l1_peak_bytes = graph::extract_peak_L1_memory_usage(trace);
    return peak;
}

std::vector<AliveBuffer> graph_alive(ttnn::MeshDevice& device, const std::function<void()>& step) {
    namespace graph = ttnn::graph;
    nlohmann::json trace;
    {
        graph::ScopedGraphCapture capture(graph::GraphProcessor::RunMode::NORMAL);
        step();
        finish(device);
        trace = capture.end_graph_capture();
    }
    // Nodes are in their counter order; a buffer_allocate and its buffer_deallocate connect to one buffer node.
    std::vector<std::string> ops;
    std::map<long long, AliveBuffer> alive;  // by buffer node
    for (const auto& node : trace) {
        const std::string type = node.contains(graph::kNodeType) ? param(node, graph::kNodeType) : "";
        if (type == graph::kNodeFunctionStart) {
            ops.push_back(param(node[graph::kParams], graph::kName));
        } else if (type == graph::kNodeFunctionEnd) {
            if (!ops.empty()) {
                ops.pop_back();
            }
        } else if (type == graph::kNodeBufferAllocate || type == graph::kNodeBufferDeallocate) {
            const long long buffer = node[graph::kConnections].at(0).get<long long>();
            if (type == graph::kNodeBufferDeallocate) {
                alive.erase(buffer);
                continue;
            }
            std::string op;
            for (const std::string& name : ops) {
                op += (op.empty() ? "" : " > ") + name;
            }
            const auto& params = node[graph::kParams];
            alive[buffer] = AliveBuffer{
                .op = op.empty() ? "(no op)" : op,
                .type = param(params, graph::kType),
                .size = std::stoull(param(params, graph::kSize)),
                .address = std::stoull(param(params, graph::kAddress))};
        }
    }
    std::vector<AliveBuffer> out;
    out.reserve(alive.size());
    for (auto& [buffer, b] : alive) {
        std::clog << "graph alive: " << b.type << " " << b.size << " B at " << b.address << ", " << b.op << "\n";
        out.push_back(std::move(b));
    }
    return out;
}

bool capturing(ttnn::MeshDevice& device) { return device.mesh_command_queue(0).trace_id().has_value(); }

void check_steps_allocate_nothing(
    ttiom::dense::LayerStack& stack,
    const std::vector<ttiom::dense::Step>& steps,
    std::string_view label,
    const std::function<void()>& after_step) {
    ttnn::MeshDevice& dev = stack.device();
    const auto step = [&](const ttiom::dense::Step& s) {
        stack.run(s);
        stack.logits();
    };
    step(steps.at(0));
    for (std::size_t i = 1; i < steps.size(); ++i) {
        const bool chunk = steps[i].tokens.size() > 32;
        const std::string name = chunk ? "B3 chunk" : "B2 mixed";
        CAPTURE(name);
        GraphPeak peak{};
        const auto [before, after] =
            allocation_around(dev, [&] { peak = graph_peak(dev, [&] { step(steps[i]); }); }, name);
        std::cout << std::format(
            "{} graph peak, {}: {} buffer allocations, dram peak {} B, l1 peak {} B\n",
            label,
            name,
            peak.buffer_allocations,
            peak.dram_peak_bytes,
            peak.l1_peak_bytes);
        CHECK(after.dram == before.dram);
        CHECK(after.l1 == before.l1);
        if (chunk) {
            CHECK(peak.dram_peak_bytes < static_cast<long long>(transient_reserve_bytes));
        } else {
            CHECK(peak.buffer_allocations == 0);
        }
        after_step();
    }
}

}  // namespace ttiom::test::dense
