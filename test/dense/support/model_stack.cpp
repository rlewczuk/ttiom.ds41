// SPDX-License-Identifier: Apache-2.0

#include "model_stack.hpp"

#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <utility>

#include "device_fixture.hpp"
#include "test_paths.hpp"
#include "ttiom/engine/model.hpp"

namespace ttiom::test::dense {

const ttiom::ModelDir& model_dir() {
    static const ttiom::ModelDir dir = [] {
        const auto path = ttiom::test::require_path("TTIOM_MODEL_DIR");
        if (!std::filesystem::exists(path / "manifest.json")) {
            std::cerr << "skipped: no " << (path / "manifest.json").string() << "\n";
            std::exit(77);
        }
        return ttiom::ModelDir::open(path, ttiom::engine::model_by_id("deepseek").files());
    }();
    return dir;
}

std::string machine_state() {
    std::string load, io;
    std::ifstream("/proc/loadavg") >> load;
    std::ifstream pressure("/proc/pressure/io");
    for (std::string line; std::getline(pressure, line);) {
        if (line.starts_with("full")) {
            const auto at = line.find("avg60=");
            io = line.substr(at + 6, line.find(' ', at) - at - 6);
        }
    }
    return std::format("1-min load {}, io full avg60 {}", load, io);
}

namespace {

// The real Engram stage over DeepSeek's policy, opened into `engram` (the policy into `policy`), or the zero hook.
ttiom::dense::EngramHook* engram_hook(
    const ttiom::ModelDir& dir,
    bool zero,
    std::unique_ptr<ttiom::engram::HashPolicy>& policy,
    std::optional<ttiom::engram::EngramStage>& engram,
    ZeroEngramHook& zeros) {
    if (zero) {
        return &zeros;
    }
    policy = ttiom::engine::model_by_id("deepseek").engram_policy(dir);
    return &engram.emplace(dir.engram(), *policy, ttiom::engram::Config{});
}

}  // namespace

ModelStack::ModelStack(
    const ttiom::ModelDir& dir, std::unique_ptr<ZeroMoeHook> moe_, const ttiom::dense::Config& config, bool zero) :
    moe(std::move(moe_)),
    stack(ttiom::dense::LayerStack::open(
        device(), dir, config, *moe, engram_hook(dir, zero, engram_policy, engram, zero_engram))) {}

}  // namespace ttiom::test::dense
