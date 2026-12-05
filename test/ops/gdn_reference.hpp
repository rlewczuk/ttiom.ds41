// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "ttiom/ops/gdn_step.hpp"

// The host fp64 model of gdn_step (007-QWEN4-35B/OP-GDN-STEP spec § Math) and the reader of its HF fixture
// (test/ops/gdn_step_fixture.py), for gdn_step's tests and opbench.
namespace ttiom::test {

struct GdnDims {
    int key_heads, value_heads, sets;  // H_k, H_v, N; conv channels C = (2·H_k + H_v)·128
};

// One gdn_step call in fp64. Host arrays in the logical (row-major, untiled) layouts of gdn_step's tensors:
// qkv [32, C], g and beta [32, H_v], conv_w [4, C], state [N, H_v, 128, 128] and conv_state [3N, C] (in/out, fp64,
// so a long run carries fp64 across calls), out [32, H_v·128]. Rows in no part get +0 and their inputs are not read;
// sets in no part are untouched; a part writes its state and history as they stand after `commit` rows (none for 0).
// The parts must pass gdn_step_table (std::invalid_argument otherwise), and the spans must have the sizes above.
void gdn_reference(
    const GdnDims& dims,
    std::span<const ttiom::ops::GdnPart> parts,
    std::span<const double> qkv,
    std::span<const double> g,
    std::span<const double> beta,
    std::span<const double> conv_w,
    std::span<double> state,
    std::span<double> conv_state,
    std::span<double> out);

// One fixture case: the inputs (float32 files, widened) and HF's float64 expected values. state0 and state hold
// only the value heads `state_heads`, [N, state_heads.size(), 128, 128]; the other heads start at S = 0.
struct GdnCase {
    std::string name;
    GdnDims dims;
    std::vector<ttiom::ops::GdnPart> parts;
    std::vector<int> state_heads;
    std::vector<double> qkv, g, beta, conv_w, history0, state0;  // inputs
    std::vector<double> out, history, state;                     // expected after the call
};

// The cases of a fixture directory (its cases.json); std::runtime_error on a missing or short file.
std::vector<GdnCase> read_gdn_cases(const std::filesystem::path& dir);

}  // namespace ttiom::test
