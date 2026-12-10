// SPDX-License-Identifier: Apache-2.0

// GDN/STATE's device half: GdnState (src/models/qwen4/dense/gdn_state.hpp) at 3 sets on the device and the real
// config (real_config.hpp) only: layout, zero-fill, write and read bitwise in HF's layouts, write isolation, reset's
// isolation and no allocation, refusals.

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

#include <tt-metalium/buffer.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "alloc_check.hpp"
#include "device_fixture.hpp"
#include "models/qwen4/dense/args.hpp"
#include "models/qwen4/dense/gdn_state.hpp"
#include "real_config.hpp"

namespace {

namespace q = ttiom::models::qwen4;
using ttiom::test::dense::device;

constexpr int kSets = 3;
constexpr std::size_t kRecurrent = std::size_t{32} * 128 * 128, kConv = std::size_t{3} * 8192;

const q::Qwen4Args& args() {
    static const q::Qwen4Args a = q::Qwen4Args::parse(ttiom::test::qwen4::kConfigJson);
    return a;
}

std::vector<int> gdn_layers() {
    std::vector<int> v;
    for (std::size_t L = 0; L < args().layer_types.size(); ++L) {
        if (args().layer_types[L] == "linear_attention") {
            v.push_back(static_cast<int>(L));
        }
    }
    return v;
}

// Seeded values of any finite bit pattern.
std::vector<float> random(std::size_t n, std::uint32_t seed) {
    std::mt19937 gen(seed);
    std::vector<float> v(n);
    for (float& x : v) {
        do {
            x = std::bit_cast<float>(static_cast<std::uint32_t>(gen()));
        } while (!std::isfinite(x));
    }
    return v;
}

bool bitwise(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](float x, float y) {
               return std::bit_cast<std::uint32_t>(x) == std::bit_cast<std::uint32_t>(y);
           });
}

bool zero(const std::vector<float>& a) {
    return std::all_of(a.begin(), a.end(), [](float x) { return std::bit_cast<std::uint32_t>(x) == 0; });
}

struct Values {
    std::vector<float> recurrent, conv;
};

Values values(int set, int layer) {
    const auto seed = static_cast<std::uint32_t>((1000 * set) + layer);
    return {random(kRecurrent, seed), random(kConv, seed + 500)};
}

Values read(const q::GdnState& st, int set, int layer) {
    Values v{std::vector<float>(kRecurrent, 1.0F), std::vector<float>(kConv, 1.0F)};
    st.read(set, layer, v.recurrent, v.conv);
    return v;
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE(
        "GdnState: layout, zero-fill, round trip, write isolation, reset isolation without allocation, refusals") {
        q::GdnState st(args(), device(), kSets);
        const std::vector<int> layers = gdn_layers();
        REQUIRE(layers.size() == 30);

        // Layout.
        CHECK(st.sets() == kSets);
        CHECK(st.bytes_per_session() == q::GdnState::kBytesPerSet);
        CHECK(q::GdnState::kBytesPerSet == 65'863'680);
        const ttnn::Tensor& r = st.recurrent(0);
        CHECK(r.logical_shape() == ttnn::Shape({kSets, 32, 128, 128}));
        CHECK(r.dtype() == ttnn::DataType::FLOAT32);
        CHECK(r.layout() == ttnn::Layout::TILE);
        CHECK(r.memory_config() == tt::tt_metal::MemoryConfig{});
        const ttnn::Tensor& c = st.conv(0);
        CHECK(c.logical_shape() == ttnn::Shape({1, 1, 3 * kSets, 8192}));
        CHECK(c.dtype() == ttnn::DataType::FLOAT32);
        CHECK(c.layout() == ttnn::Layout::ROW_MAJOR);
        CHECK(c.memory_config() == tt::tt_metal::MemoryConfig{});
        CHECK(&st.recurrent(38) != &st.recurrent(0));

        // Zero after construction.
        for (const int L : {0, 38}) {
            CAPTURE(L);
            const Values v = read(st, kSets - 1, L);
            CHECK(zero(v.recurrent));
            CHECK(zero(v.conv));
        }

        st.reset(0);  // warm-up: reset's programs (set 0 is zero already)

        // Distinct values in sets 1 and 2 of every layer. Write isolation: a write touches its own set only, in both
        // buffers (checked at the first and the last GDN layer: write runs the same code for every layer).
        const auto write_set = [&](int s) {
            for (const int L : layers) {
                const Values v = values(s, L);
                st.write(s, L, v.recurrent, v.conv);
            }
        };
        write_set(1);
        for (const int L : {layers.front(), layers.back()}) {
            CAPTURE(L);
            for (const int s : {0, 2}) {
                CAPTURE(s);
                const Values v = read(st, s, L);
                CHECK(zero(v.recurrent));
                CHECK(zero(v.conv));
            }
        }
        write_set(2);
        for (const int L : {layers.front(), layers.back()}) {
            CAPTURE(L);
            const Values one = read(st, 1, L);
            const Values want = values(1, L);
            CHECK(bitwise(one.recurrent, want.recurrent));
            CHECK(bitwise(one.conv, want.conv));
        }

        // reset(1) zeroes set 1 only, allocating nothing.
        ttiom::test::dense::expect_no_allocation(device(), [&] { st.reset(1); });
        for (const int L : layers) {
            CAPTURE(L);
            const Values one = read(st, 1, L);
            CHECK(zero(one.recurrent));
            CHECK(zero(one.conv));
            const Values two = read(st, 2, L);
            const Values want = values(2, L);
            CHECK(bitwise(two.recurrent, want.recurrent));
            CHECK(bitwise(two.conv, want.conv));
            const Values none = read(st, 0, L);
            CHECK(zero(none.recurrent));
            CHECK(zero(none.conv));
        }

        // Round trip at set 0.
        const Values v0 = values(0, 0);
        st.write(0, 0, v0.recurrent, v0.conv);
        const Values got = read(st, 0, 0);
        CHECK(bitwise(got.recurrent, v0.recurrent));
        CHECK(bitwise(got.conv, v0.conv));

        // Refusals.
        std::vector<float> rec(kRecurrent), conv(kConv), short_rec(kRecurrent - 1), short_conv(kConv - 1);
        CHECK_THROWS_AS(st.read(0, 0, short_rec, conv), std::invalid_argument);
        CHECK_THROWS_AS(st.write(0, 0, rec, short_conv), std::invalid_argument);
        for (const int s : {kSets, -1}) {
            CAPTURE(s);
            CHECK_THROWS_AS(st.read(s, 0, rec, conv), std::invalid_argument);
            CHECK_THROWS_AS(st.write(s, 0, rec, conv), std::invalid_argument);
            CHECK_THROWS_AS(st.reset(s), std::invalid_argument);
        }
        for (const int L : {3, 40}) {
            CAPTURE(L);
            CHECK_THROWS_AS(st.read(0, L, rec, conv), std::invalid_argument);
            CHECK_THROWS_AS(st.write(0, L, rec, conv), std::invalid_argument);
        }
        CHECK_THROWS_AS((void)st.recurrent(3), std::invalid_argument);
        CHECK_THROWS_AS((void)st.conv(39), std::invalid_argument);
        CHECK_THROWS_AS(q::GdnState(args(), device(), 0), std::invalid_argument);
        q::Qwen4Args other = args();
        other.linear_num_value_heads = 16;
        CHECK_THROWS_AS(q::GdnState(other, device(), 1), std::invalid_argument);
    }

}  // TEST_SUITE
