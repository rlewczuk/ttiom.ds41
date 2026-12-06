// SPDX-License-Identifier: Apache-2.0

#include "qwen4/selection.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "qwen4/golden.hpp"

namespace ttiom::test::qwen4 {

namespace {

// The sets' sizes (their manifests' `prompt`; the golden test checks them).
struct SetSize {
    const char* name;
    std::int64_t n_tokens, n_decode;
    std::int64_t end() const { return n_tokens + n_decode; }
};
constexpr SetSize kS1{"s1", 96, 8};
constexpr SetSize kL1{"l1", 2560, 8};
// s1's second shape: Rows32 over the first call, Score16 over the second.
constexpr std::int64_t kS1Score16From = 64;
// l1's states: the default chunk's boundary (QSA's layers hold every point from it) and the last call's start.
constexpr std::int64_t kL1Qsa = 2048;
constexpr std::int64_t kL1Every = 2496;

std::vector<int> every_layer() {
    std::vector<int> out(kLayers);
    for (int l = 0; l < kLayers; ++l) {
        out[static_cast<std::size_t>(l)] = l;
    }
    return out;
}

std::vector<int> qsa_layers() { return {kQsaLayers.begin(), kQsaLayers.end()}; }

// Chunk [from, n) + Decode [n, end).
Schedule chunk_decode(const SetSize& s, std::int64_t from = 0) {
    return {from, {{Shape::Chunk, from, s.n_tokens}, {Shape::Decode, s.n_tokens, s.end()}}};
}

// Rows32 [0, 64) + Score16 [64, n) + Decode [n, end).
Schedule s1_parts() {
    return {
        0,
        {{Shape::Rows32, 0, kS1Score16From},
         {Shape::Score16, kS1Score16From, kS1.n_tokens},
         {Shape::Decode, kS1.n_tokens, kS1.end()}}};
}

Selection make_fast() {
    return {
        "qwen4-fast",
        "device",
        {
            {kS1.name, Mode::PerLayer, {0, 1, 2, 3, 39}, {chunk_decode(kS1), s1_parts()}},
            {kL1.name, Mode::PerLayer, {3, 39}, {chunk_decode(kL1, kL1Qsa)}},
        },
    };
}

Selection make_full() {
    return {
        "qwen4-full",
        "model",
        {
            {kS1.name, Mode::PerLayer, every_layer(), {chunk_decode(kS1), s1_parts()}},
            {kL1.name, Mode::PerLayer, qsa_layers(), {chunk_decode(kL1, kL1Qsa)}},
            {kL1.name, Mode::PerLayer, every_layer(), {chunk_decode(kL1, kL1Every)}},
            {kS1.name, Mode::Free, every_layer(), {chunk_decode(kS1)}},
            {kL1.name, Mode::Free, every_layer(), {chunk_decode(kL1)}},
        },
    };
}

std::int64_t rows_per_step(Shape shape, int chunk_tokens) {
    switch (shape) {
        case Shape::Chunk: return chunk_tokens;
        case Shape::Rows32: return 32;
        case Shape::Score16: return 16;
        case Shape::Decode: return 1;
    }
    throw std::logic_error("rows_per_step: unknown Shape");
}

}  // namespace

std::vector<PlannedStep> Schedule::steps(int chunk_tokens) const {
    if (chunk_tokens <= 0) {
        throw std::invalid_argument("Schedule::steps: chunk_tokens " + std::to_string(chunk_tokens));
    }
    std::vector<PlannedStep> out;
    for (const Segment& s : segments) {
        const std::int64_t n = rows_per_step(s.shape, chunk_tokens);
        for (std::int64_t p = s.begin; p < s.end; p += n) {
            out.push_back({s.shape, p, std::min(n, s.end - p)});
        }
    }
    return out;
}

Shape Schedule::shape_at(std::int64_t pos) const {
    for (const Segment& s : segments) {
        if (s.begin <= pos && pos < s.end) {
            return s.shape;
        }
    }
    throw std::out_of_range(
        "Schedule::shape_at: position " + std::to_string(pos) + " outside [" + std::to_string(from_state) + ", " +
        std::to_string(segments.empty() ? from_state : segments.back().end) + ")");
}

const Selection& qwen4_fast() {
    static const Selection s = make_fast();
    return s;
}

const Selection& qwen4_full() {
    static const Selection s = make_full();
    return s;
}

const Selection& selection(std::string_view name) {
    for (const Selection* s : {&qwen4_fast(), &qwen4_full()}) {
        if (s->name == name) {
            return *s;
        }
    }
    throw std::runtime_error("no selection " + std::string(name) + "; qwen4-fast or qwen4-full");
}

}  // namespace ttiom::test::qwen4
