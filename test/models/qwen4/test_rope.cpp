// SPDX-License-Identifier: Apache-2.0

// Qwen's RoPE on the host (007-QWEN4-35B/QWEN-STACK/QSA/ROPE): its 32 frequencies against torch's, its cos/sin rows
// through the shared dense::rope_table, and the refused configs. No device; reads nothing.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>

#include "dense/rope.hpp"
#include "models/qwen4/dense/args.hpp"
#include "models/qwen4/dense/rope.hpp"
#include "models/qwen4/real_config.hpp"

namespace {

namespace q = ttiom::models::qwen4;

q::Qwen4Args real_args() { return q::Qwen4Args::parse(ttiom::test::qwen4::kConfigJson); }

// HF's inv_freq at θ 10⁷, dim 64, from torch 2.15.0+cpu (fp32, CPU), 2026-12-09:
// uv run --project python --frozen python -c "import torch; print([float.hex(v) for v in (1.0 / (10000000.0 **
//     (torch.arange(0, 64, 2, dtype=torch.int64).float() / 64))).tolist()])"
constexpr std::array<float, 32> kTorchFreqs{
    0x1p+0f,         0x1.356656p-1f,  0x1.75f036p-2f,  0x1.c3f06ap-3f,  0x1.111aeep-3f,  0x1.4a12acp-4f,
    0x1.8eec7ep-5f,  0x1.e222eep-6f,  0x1.235a72p-6f,  0x1.6020a4p-7f,  0x1.a9942ap-8f,  0x1.012cfap-8f,
    0x1.36d21ap-9f,  0x1.77a7dap-10f, 0x1.c603c4p-11f, 0x1.125c04p-11f, 0x1.4b96cp-12f,  0x1.90c182p-13f,
    0x1.e459c4p-14f, 0x1.24b0fcp-14f, 0x1.61bea4p-15f, 0x1.ab8882p-16f, 0x1.025b56p-16f, 0x1.383f88p-17f,
    0x1.796182p-18f, 0x1.c8198cp-19f, 0x1.139e94p-19f, 0x1.4d1c98p-20f, 0x1.9298aep-21f, 0x1.e6933ap-22f,
    0x1.26091cp-22f, 0x1.635e88p-23f,
};

// |bits(a) - bits(b)| in bf16 ulps, for two values of one sign (test_attn_host.cpp's).
int ulps(float a, float b) {
    const auto bits = [](float f) {
        const auto u = static_cast<std::int32_t>(std::bit_cast<std::uint32_t>(f) >> 16);
        return f < 0 ? -(u & 0x7FFF) : u;
    };
    return std::abs(bits(a) - bits(b));
}

float to_bf16(long double v) {  // round to nearest even from long double, as a float
    return static_cast<float>(bfloat16(static_cast<float>(v)));
}

}  // namespace

TEST_CASE("Qwen rope: the 32 frequencies are torch's inv_freq bitwise") {
    const ttiom::dense::RopeFreqs freqs = q::rope_freqs(real_args());
    for (std::size_t i = 0; i < freqs.size(); ++i) {
        CAPTURE(i);
        CAPTURE(freqs[i]);
        CAPTURE(kTorchFreqs[i]);
        CHECK(std::bit_cast<std::uint32_t>(freqs[i]) == std::bit_cast<std::uint32_t>(kTorchFreqs[i]));
    }
}

TEST_CASE("Qwen rope: cos and sin rows within 1 bf16 ulp, each pair's value twice; rope_table = bf16(rope_values)") {
    const ttiom::dense::RopeFreqs freqs = q::rope_freqs(real_args());
    for (const std::int64_t pos : {0, 1, 127, 131'071}) {
        for (const bool sine : {false, true}) {
            CAPTURE(pos);
            CAPTURE(sine);
            const std::vector<bfloat16> row = ttiom::dense::rope_table(freqs, sine, pos, 1);
            REQUIRE(row.size() == 64);
            // rope_table is rope_values rounded (QSA's fp32 RoPE adds bf16(v − bf16(v)) of the same values).
            const std::vector<float> values = ttiom::dense::rope_values(freqs, sine, pos, 1);
            REQUIRE(values.size() == 64);
            for (std::size_t i = 0; i < 64; ++i) {
                CHECK(row[i] == bfloat16(values[i]));
            }
            int worst = 0;
            for (std::size_t i = 0; i < 32; ++i) {
                const float angle = static_cast<float>(pos) * kTorchFreqs[i];  // torch.outer in fp32
                const long double a = angle;
                const float expected = to_bf16(sine ? std::sin(a) : std::cos(a));
                CHECK(row[2 * i] == row[(2 * i) + 1]);
                worst = std::max(worst, ulps(static_cast<float>(row[2 * i]), expected));
            }
            CHECK(worst <= 1);
        }
    }
}

// rope_values and rope_table build long tables on several threads (QSA's holder at S 131,072, rebuilt whenever no stage
// holds it; 007-QWEN4-35B/QUICKCHECK-OPTIMIZE): bitwise this serial formula at every length and start, on both sides of
// the threading threshold.
TEST_CASE("Qwen rope: rope_values and rope_table at any length are bitwise the serial per-element formula") {
    const ttiom::dense::RopeFreqs freqs = q::rope_freqs(real_args());
    for (const auto& [first, n] :
         {std::pair<std::int64_t, std::int64_t>{0, 1}, {5, 4'095}, {0, 4'096}, {3, 70'001}, {0, 131'072}}) {
        for (const bool sine : {false, true}) {
            CAPTURE(first);
            CAPTURE(n);
            CAPTURE(sine);
            const std::vector<float> values = ttiom::dense::rope_values(freqs, sine, first, n);
            const std::vector<bfloat16> table = ttiom::dense::rope_table(freqs, sine, first, n);
            REQUIRE(values.size() == static_cast<std::size_t>(n) * 64);
            REQUIRE(table.size() == values.size());
            std::size_t differ = 0, table_differ = 0;
            for (std::int64_t r = 0; r < n; ++r) {
                const auto pos = static_cast<float>(first + r);
                for (std::size_t i = 0; i < 32; ++i) {
                    const auto angle = static_cast<double>(pos * freqs[i]);
                    const auto want = static_cast<float>(sine ? std::sin(angle) : std::cos(angle));
                    for (const std::size_t c : {2 * i, (2 * i) + 1}) {
                        const std::size_t k = (static_cast<std::size_t>(r) * 64) + c;
                        differ += std::bit_cast<std::uint32_t>(values[k]) != std::bit_cast<std::uint32_t>(want) ? 1 : 0;
                        table_differ += table[k] == bfloat16(want) ? 0 : 1;
                    }
                }
            }
            CHECK(differ == 0);
            CHECK(table_differ == 0);
        }
    }
}

TEST_CASE("Qwen rope: a rope_theta <= 0 or a rotary width other than 64 is refused, naming the value") {
    const auto refused = [](q::Qwen4Args args, const std::string& value) {
        CAPTURE(value);
        try {
            (void)q::rope_freqs(args);
            FAIL("not refused");
        } catch (const std::invalid_argument& e) {
            CHECK(std::string(e.what()).find(value) != std::string::npos);
        }
    };
    q::Qwen4Args args = real_args();
    args.rope_theta = 0;
    refused(args, "rope_theta 0");
    args.rope_theta = -1;
    refused(args, "rope_theta -1");
    args = real_args();
    args.partial_rotary_factor = 0.5;
    refused(args, "= 128");
}
