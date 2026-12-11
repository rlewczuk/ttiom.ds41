// SPDX-License-Identifier: Apache-2.0

// SWEEP for Qwen: its whole 40-layer program (dense stages real, the production EngramStage, Routed Experts zeroed) on
// LayerStack prefills the first 8,192 ids of TEXTS' long prompt as one Prefill Sweep (W = 4 at chunk 2,048) and chunk
// by chunk, each from a cleared Session 0. The last position's logits, the QSA K/V and pooled-key rows and the point
// at 8,192 must be bitwise equal (docs/architecture.md § 3.2: a sweep equals its chunk steps). Expected values come
// from the chunk-by-chunk run, never from the sweep. Suite host: the byte locator that names a difference's part.

#include <doctest/doctest.h>

#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "dense/memory_report.hpp"
#include "dense/testing.hpp"
#include "device_fixture.hpp"
#include "full_stack.hpp"
#include "models/qwen4/dense/kv_io.hpp"
#include "models/qwen4/dense/session_state.hpp"
#include "models/qwen4/kv_layout.hpp"
#include "subprocess.hpp"
#include "test_paths.hpp"

namespace {

namespace t = ttiom::test::qwen4;
namespace L = ttiom::models::qwen4::kv_layout;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::Step;

constexpr std::int64_t kTokens = 8'192;
constexpr int kChunk = 2'048;

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("kv_part: rows at bfp8_b, R 64 (two groups)") {
        // A head's span 2 × 8,704; K/V 4 spans = 69,632; 16 pooled keys × 136 = 2,176; a layer 71,808.
        CHECK(t::kv_part(L::kBfp8, 64, false, 0) == "QSA layer 3 K head 0, positions [0, 32)");
        CHECK(t::kv_part(L::kBfp8, 64, false, 8'703) == "QSA layer 3 K head 0, positions [0, 32)");
        CHECK(t::kv_part(L::kBfp8, 64, false, 8'704) == "QSA layer 3 K head 0, positions [32, 64)");
        CHECK(t::kv_part(L::kBfp8, 64, false, 17'407) == "QSA layer 3 K head 0, positions [32, 64)");
        CHECK(t::kv_part(L::kBfp8, 64, false, 17'408) == "QSA layer 3 K head 1, positions [0, 32)");
        CHECK(t::kv_part(L::kBfp8, 64, false, 34'816) == "QSA layer 3 V head 0, positions [0, 32)");
        CHECK(t::kv_part(L::kBfp8, 64, false, 69'631) == "QSA layer 3 V head 1, positions [32, 64)");
        CHECK(t::kv_part(L::kBfp8, 64, false, 69'632) == "QSA layer 3 pooled key 0, positions [0, 4)");
        CHECK(t::kv_part(L::kBfp8, 64, false, 69'768) == "QSA layer 3 pooled key 1, positions [4, 8)");
        CHECK(t::kv_part(L::kBfp8, 64, false, 71'807) == "QSA layer 3 pooled key 15, positions [60, 64)");
        CHECK(t::kv_part(L::kBfp8, 64, false, 71'808) == "QSA layer 7 K head 0, positions [0, 32)");
        CHECK(t::kv_part(L::kBfp8, 64, false, 718'079) == "QSA layer 39 pooled key 15, positions [60, 64)");
        CHECK_THROWS_AS((void)t::kv_part(L::kBfp8, 64, false, 718'080), std::out_of_range);
    }

    TEST_CASE("kv_part: rows at bf16, R 20 (one group)") {
        // K/V 4 × 16,384 = 65,536; 8 pooled keys × 256 = 2,048; a layer 67,584.
        CHECK(t::kv_part(L::kBf16, 20, false, 65'535) == "QSA layer 3 V head 1, positions [0, 32)");
        CHECK(t::kv_part(L::kBf16, 20, false, 65'536) == "QSA layer 3 pooled key 0, positions [0, 4)");
        CHECK(t::kv_part(L::kBf16, 20, false, 67'583) == "QSA layer 3 pooled key 7, positions [28, 32)");
        CHECK(t::kv_part(L::kBf16, 20, false, 67'584) == "QSA layer 7 K head 0, positions [0, 32)");
        CHECK(t::kv_part(L::kBf16, 20, false, 675'839) == "QSA layer 39 pooled key 7, positions [28, 32)");
        CHECK_THROWS_AS((void)t::kv_part(L::kBf16, 20, false, 675'840), std::out_of_range);
    }

    TEST_CASE("kv_part: the point") {
        for (const std::uint32_t f : {L::kBfp8, L::kBf16}) {
            CAPTURE(f);
            CHECK(t::kv_part(f, 64, true, 0) == "GDN layer 0 recurrent state");
            CHECK(t::kv_part(f, 64, true, 2'097'151) == "GDN layer 0 recurrent state");
            CHECK(t::kv_part(f, 64, true, 2'097'152) == "GDN layer 1 recurrent state");
            CHECK(t::kv_part(f, 64, true, 3 * 2'097'152) == "GDN layer 4 recurrent state");  // layer 3 is QSA
            CHECK(t::kv_part(f, 64, true, 62'914'559) == "GDN layer 38 recurrent state");
            CHECK(t::kv_part(f, 64, true, 62'914'560) == "GDN layer 0 conv rows");
            CHECK(t::kv_part(f, 64, true, 62'914'560 + 98'304) == "GDN layer 1 conv rows");
            CHECK(t::kv_part(f, 64, true, 65'863'679) == "GDN layer 38 conv rows");
            CHECK(t::kv_part(f, 64, true, 65'863'680) == "Engram conv history");
            CHECK(t::kv_part(f, 64, true, 66'158'591) == "Engram conv history");
            CHECK(t::kv_part(f, 64, true, 66'158'592) == "QSA layer 3 index-key tail");
            CHECK(t::kv_part(f, 64, true, 66'158'592 + 1'536) == "QSA layer 7 index-key tail");
            CHECK(t::kv_part(f, 64, true, 66'173'951) == "QSA layer 39 index-key tail");
            CHECK_THROWS_AS((void)t::kv_part(f, 64, true, 66'173'952), std::out_of_range);
        }
    }

    TEST_CASE("first_difference names the first differing byte and its part") {
        const t::SessionBytes a{
            .R = 32,
            .rows = std::vector<std::byte>(L::rows_bytes(L::kBf16, 0, 32)),
            .point = std::vector<std::byte>(L::kPointBytes)};
        CHECK(t::first_difference(a, a, L::kBf16) == std::nullopt);

        t::SessionBytes b = a;
        b.rows[65'536] = std::byte{1};
        b.rows[100'000] = std::byte{1};
        b.point[5] = std::byte{1};
        CHECK(
            t::first_difference(a, b, L::kBf16) ==
            "rows byte 65536 of 675840: QSA layer 3 pooled key 0, positions [0, 4)");

        b.rows = a.rows;
        CHECK(t::first_difference(a, b, L::kBf16) == "point byte 5 of 66173952: GDN layer 0 recurrent state");

        b = a;
        b.R = 64;
        CHECK(t::first_difference(a, b, L::kBf16) == "R 32 and 64");

        b = a;
        b.rows.pop_back();
        CHECK(t::first_difference(a, b, L::kBf16) == "rows sizes 675840 and 675839");
    }
}

namespace {

// TEXTS' long prompt's first kTokens ids: $TTIOM_DATA_DIR/teacher-qwen4/long/long.ids.json (ids format v1, one
// segment "long"), its sha256 equal to manifest.json's ids_sha256. A missing file is ctest's skip (exit 77).
std::vector<std::int32_t> long_ids() {
    const std::filesystem::path dir = ttiom::test::require_path("TTIOM_DATA_DIR") / "teacher-qwen4" / "long";
    const std::filesystem::path ids_path = dir / "long.ids.json", manifest_path = dir / "manifest.json";
    for (const auto& p : {ids_path, manifest_path}) {
        if (!std::filesystem::exists(p)) {
            std::cerr << "skipped: no " << p.string() << "; TEXTS' long prompt is built by 007-QWEN4-35B/TEXTS\n";
            std::exit(77);
        }
    }
    const nlohmann::json manifest = nlohmann::json::parse(std::ifstream(manifest_path));
    REQUIRE(ttiom::test::sha256_of(ids_path) == manifest.at("ids_sha256").get<std::string>());
    const nlohmann::json ids = nlohmann::json::parse(std::ifstream(ids_path));
    REQUIRE(ids.at("version") == "v1");
    const nlohmann::json& segment = ids.at("segments").at(0);
    REQUIRE(segment.at("name") == "long");
    const nlohmann::json& all = segment.at("ids");
    REQUIRE(all.size() >= static_cast<std::size_t>(kTokens));
    std::vector<std::int32_t> out;
    out.reserve(kTokens);
    for (std::int64_t i = 0; i < kTokens; ++i) {
        out.push_back(all[static_cast<std::size_t>(i)].get<std::int32_t>());
    }
    return out;
}

struct Result {
    std::vector<float> logits;
    t::SessionBytes bytes;
    std::vector<int> hot_layers;  // the layer of each moe.hot call, in call order
};

// From a cleared Session 0, Prefill steps of `rows` ids each over `ids`, logits of the last only.
Result prefill(t::FullStack& full, std::span<const std::int32_t> ids, int rows, const char* name) {
    t::clear_sessions(full);
    const auto t0 = std::chrono::steady_clock::now();
    for (std::int64_t at = 0; at < static_cast<std::int64_t>(ids.size()); at += rows) {
        const bool last = at + rows >= static_cast<std::int64_t>(ids.size());
        full.stack().run(Step{
            .mode = Mode::Prefill,
            .tokens = ids.subspan(static_cast<std::size_t>(at), static_cast<std::size_t>(rows)),
            .start_pos = at,
            .logits = last ? Logits::Last : Logits::None});
    }
    const std::span<const float> l = full.stack().logits();
    Result r{.logits = {l.begin(), l.end()}, .bytes = t::session_bytes(full.stack(), 0), .hot_layers = {}};
    for (const t::HookCall& c : full.calls()) {
        if (c.phase == "moe.hot") {
            r.hot_layers.push_back(c.layer);
        }
    }
    std::cout << "qwen4 sweep: " << name << " " << seconds_since(t0) << " s\n";
    full.calls().clear();
    return r;
}

}  // namespace

TEST_SUITE("sweep") {
    TEST_CASE("sweep: 8,192 ids swept (W = 4) equal 4 chunk steps bitwise") {
        const std::vector<std::int32_t> ids = long_ids();
        std::cout << "qwen4_sweep open: " << t::machine_state() << "\n";
        const auto t0 = std::chrono::steady_clock::now();
        auto full = std::make_unique<t::FullStack>(
            t::FullStackOptions{.context_length = kTokens, .chunk_tokens = kChunk, .sweep_tokens = kTokens});
        std::cout << "qwen4 sweep: open " << seconds_since(t0) << " s\n";
        t::FullStack* raw = full.get();
        static std::unique_ptr<t::FullStack> held;  // its traces go before the device
        held = std::move(full);
        ttiom::test::dense::before_device_close([] { held.reset(); });

        const Result chunks = prefill(*raw, ids, kChunk, "4 chunk steps");
        const Result sweep = prefill(*raw, ids, static_cast<int>(kTokens), "the sweep");

        // The sweep ran layer-major over 4 chunk sets (each layer's 4 chunks, then the next layer's), the chunk steps
        // step-major: the comparison is between the two paths.
        std::vector<int> layer_major, step_major;
        for (int l = 0; l < L::kLayers; ++l) {
            for (int c = 0; c < 4; ++c) {
                layer_major.push_back(l);
            }
        }
        for (int c = 0; c < 4; ++c) {
            for (int l = 0; l < L::kLayers; ++l) {
                step_major.push_back(l);
            }
        }
        CHECK(sweep.hot_layers == layer_major);
        CHECK(chunks.hot_layers == step_major);

        REQUIRE(chunks.bytes.R == kTokens);
        REQUIRE(sweep.bytes.R == kTokens);
        REQUIRE(chunks.logits.size() == sweep.logits.size());
        REQUIRE(!chunks.logits.empty());
        for (std::size_t i = 0; i < chunks.logits.size(); ++i) {
            const auto a = std::bit_cast<std::uint32_t>(chunks.logits[i]);
            const auto b = std::bit_cast<std::uint32_t>(sweep.logits[i]);
            if (a != b) {
                FAIL_CHECK("logits word " << i << ": chunks 0x" << std::hex << a << ", sweep 0x" << b << std::dec);
                break;
            }
        }
        const std::uint32_t format = raw->recipe().session_state().kv_io().format();
        if (const auto d = t::first_difference(chunks.bytes, sweep.bytes, format)) {
            FAIL_CHECK("Session 0 (chunks, sweep): " << *d);
        }

        const std::size_t store = ttiom::dense::testing::memory_report(raw->stack()).sweep_store;
        CHECK(store > 0);
        std::cout << "qwen4 sweep: store " << store << " B, " << store / static_cast<std::size_t>(kTokens - kChunk)
                  << " B a row past the first chunk\n";
    }
}
