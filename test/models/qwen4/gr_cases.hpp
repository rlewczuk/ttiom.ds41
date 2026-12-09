// SPDX-License-Identifier: Apache-2.0

// What test_qwen4_gr's sources share: the fixtures, qwen4-fast's and qwen4-full's runs, GR's points.

#pragma once

#include <algorithm>
#include <cstring>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "driver.hpp"

namespace ttiom::test::qwen4::gr {

inline const std::vector<std::string> kGrPoints = {
    "attn.x",
    "attn.post",
    "mid",
    "ffn.x",
    "ffn.post",
    "out",
    "attn.gr.norm",
    "attn.gr.down",
    "attn.gr.up",
    "attn.gr.inject",
    "ffn.gr.norm",
    "ffn.gr.down",
    "ffn.gr.up",
    "ffn.gr.inject"};

// The GR points a fast case compares at qwen4-fast's layers, fixed so that a point the golden data dropped is refused
// by the driver rather than skipped: every one in s1, those without `.gr.` in l1 (docs/REFDATA.md § Qwen golden data).
inline std::vector<std::string> fast_gr_points(const std::string& set) {
    if (set == "s1") {
        return kGrPoints;
    }
    std::vector<std::string> out;
    for (const std::string& p : kGrPoints) {
        if (p.find(".gr.") == std::string::npos) {
            out.push_back(p);
        }
    }
    return out;
}

// The GR points a set selects at a layer (its manifest's prefill or decode points): l1 holds no .gr. point, s1 holds
// them only at qwen4-fast's layers (docs/REFDATA.md § Qwen golden data). Suite `full` only, for the layers outside
// qwen4-fast; the fast cases use fast_gr_points.
inline std::vector<std::string> gr_points(const Golden& g, int layer) {
    std::vector<std::string> held = g.points(layer, false), decode = g.points(layer, true);
    held.insert(held.end(), decode.begin(), decode.end());
    std::vector<std::string> out;
    for (const std::string& p : kGrPoints) {
        if (std::find(held.begin(), held.end(), p) != held.end()) {
            out.push_back(p);
        }
    }
    return out;
}

// qwen4-fast's layers and the top at the ceiling precision: one upload per binary for every fast case.
inline Fixture& fast() { return Fixture::get({.layers = {0, 1, 2, 3, 39}, .precision = std::nullopt, .top = true}); }

// Every layer and the top, at the ceiling precision or, hc unset, with Precision::hc false (suite `full`).
inline Fixture& full(bool hc) {
    q::Precision p = ceiling_precision(CeilingReport::open("s1"));
    p.hc = hc;
    std::vector<int> layers;
    for (int l = 0; l < kLayers; ++l) {
        layers.push_back(l);
    }
    return Fixture::get({.layers = layers, .precision = p, .top = true});
}

inline const Run& fast_run(const std::string& set) {
    for (const Run& r : qwen4_fast().runs) {
        if (r.set == set) {
            return r;
        }
    }
    throw std::logic_error("qwen4-fast has no run of " + set);
}

// qwen4-full's per-layer runs.
inline std::vector<Run> full_per_layer_runs() {
    std::vector<Run> out;
    for (const Run& r : qwen4_full().runs) {
        if (r.mode == Mode::PerLayer) {
            out.push_back(r);
        }
    }
    return out;
}

inline bool bitwise_equal(std::span<const float> a, std::span<const float> b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

}  // namespace ttiom::test::qwen4::gr
