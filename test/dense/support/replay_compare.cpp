// SPDX-License-Identifier: Apache-2.0

#include "replay_compare.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cstring>
#include <format>

#include <tt-metalium/mesh_device.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/eager_mode.hpp"
#include "dense/testing.hpp"

namespace ttiom::test::dense {

namespace {

constexpr std::size_t kDecodeRows = 32;

ReplayEntries read_after(
    ttiom::dense::LayerStack& stack,
    std::span<const ttiom::dense::Step> steps,
    std::size_t i,
    const ReplayProbe& probe) {
    ReplayEntries out;
    const ttiom::dense::Step& step = steps[i];
    if (step.tokens.size() <= kDecodeRows && probe.after_rows32) {
        out = probe.after_rows32();
    }
    if (step.logits != ttiom::dense::Logits::None) {
        const auto logits = stack.logits();
        std::vector<std::byte> bytes(logits.size_bytes());
        std::memcpy(bytes.data(), logits.data(), bytes.size());
        out.push_back({.name = "logits", .bytes = std::move(bytes), .element_bytes = sizeof(float)});
    }
    if (i + 1 == steps.size() && probe.final_state) {
        for (ReplayEntry& e : probe.final_state()) {
            out.push_back(std::move(e));
        }
    }
    return out;
}

std::vector<ReplayEntries> run_all(
    ttiom::dense::LayerStack& stack,
    std::span<const ttiom::dense::Step> steps,
    const ReplayProbe& probe,
    bool replay,
    const std::function<void(bool, std::size_t)>& after_step,
    const std::function<void(bool, std::size_t)>& before_step) {
    ttiom::dense::testing::set_replay(stack, replay);
    std::vector<ReplayEntries> out;
    out.reserve(steps.size());
    for (std::size_t i = 0; i < steps.size(); ++i) {
        if (before_step) {
            before_step(replay, i);
        }
        stack.run(steps[i]);
        if (after_step) {
            after_step(replay, i);
        }
        out.push_back(read_after(stack, steps, i, probe));
    }
    return out;
}

}  // namespace

std::vector<std::byte> raw_bytes(const ttnn::Tensor& t) {
    std::vector<std::byte> bytes(t.tensor_spec().compute_packed_buffer_size_bytes());
    ttnn::copy_to_host(t.device()->mesh_command_queue(0), t, bytes.data());
    return bytes;
}

ReplayEntry read_entry(std::string name, const ttnn::Tensor& t) {
    return {.name = std::move(name), .bytes = raw_bytes(t), .element_bytes = t.element_size()};
}

std::vector<ReplayMismatch> compare_replay(
    ttiom::dense::LayerStack& stack,
    std::span<const ttiom::dense::Step> steps,
    const ReplayProbe& probe,
    ttiom::dense::EagerMode* untraced,
    const std::function<void(bool, std::size_t)>& after_step,
    const std::function<void(bool, std::size_t)>& before_step) {
    REQUIRE(!steps.empty());
    REQUIRE(steps.front().start_pos == 0);
    std::vector<ReplayEntries> eager;
    std::vector<ReplayEntries> replayed;
    try {
        if (untraced != nullptr) {
            ttiom::dense::testing::set_eager(stack, untraced);
        }
        eager = run_all(stack, steps, probe, false, after_step, before_step);
        ttiom::dense::testing::set_eager(stack, nullptr);
        replayed = run_all(stack, steps, probe, true, after_step, before_step);
    } catch (...) {
        ttiom::dense::testing::set_eager(stack, nullptr);
        ttiom::dense::testing::set_replay(stack, true);
        throw;
    }
    REQUIRE(eager.size() == replayed.size());
    std::vector<ReplayMismatch> out;
    for (std::size_t i = 0; i < eager.size(); ++i) {
        REQUIRE(eager[i].size() == replayed[i].size());
        for (std::size_t j = 0; j < eager[i].size(); ++j) {
            const ReplayEntry& e = eager[i][j];
            const ReplayEntry& r = replayed[i][j];
            INFO(std::format("step {}, {}", i, e.name));
            REQUIRE(e.name == r.name);
            REQUIRE(e.bytes.size() == r.bytes.size());
            const auto diff = std::mismatch(e.bytes.begin(), e.bytes.end(), r.bytes.begin());
            if (diff.first == e.bytes.end()) {
                continue;
            }
            const auto byte = static_cast<std::size_t>(diff.first - e.bytes.begin());
            out.push_back(
                {.step = i,
                 .name = e.name,
                 .where = e.element_bytes == 0 ? std::format("byte {}", byte)
                                               : std::format("element {} (byte {})", byte / e.element_bytes, byte)});
        }
    }
    return out;
}

}  // namespace ttiom::test::dense
