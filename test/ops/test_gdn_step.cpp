// SPDX-License-Identifier: Apache-2.0

// gdn_step's tests. host: gdn_step_table's rules and packing; gdn_reference (test/ops/gdn_reference.hpp) against
// HF's own functions run in float64 (test/ops/gdn_step_fixture.py, written to TTIOM_GDN_INPUTS).

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

#include <random>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/program_cache.hpp>
#include <tt-metalium/tensor/tensor_apis.hpp>
#include <ttnn/device.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "device_fixture.hpp"
#include "gdn_reference.hpp"
#include "ops/gdn_step/partition.hpp"
#include "ttiom/ops/gdn_step.hpp"

using ttiom::ops::gdn_step_table;
using ttiom::ops::GdnPart;

namespace {

using Table = std::array<std::uint32_t, 128>;
using ttiom::test::GdnCase;

const std::filesystem::path kInputs = TTIOM_GDN_INPUTS;
constexpr std::size_t kHead = 128;
constexpr std::size_t kHeadBlock = kHead * kHead;
constexpr double kSentinel = -1234.5;

// max |got - want| / max |want| over n values at stride 1: a normwise relative difference, meaningful where
// v − Sᵀk̂ cancels.
double rel_diff(const double* got, const double* want, std::size_t n) {
    double diff = 0;
    double scale = 0;
    for (std::size_t i = 0; i < n; ++i) {
        diff = std::max(diff, std::fabs(got[i] - want[i]));
        scale = std::max(scale, std::fabs(want[i]));
    }
    return diff / scale;
}

bool bitwise_equal(const std::vector<double>& a, const std::vector<double>& b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](double x, double y) {
               return std::bit_cast<std::uint64_t>(x) == std::bit_cast<std::uint64_t>(y);
           });
}

// The fixture case with one more state set, N, in no part: state and history all kSentinel.
struct Call {
    ttiom::test::GdnDims dims;
    std::vector<double> qkv, state, conv_state, out;
};

Call make_call(const GdnCase& c) {
    const auto n = static_cast<std::size_t>(c.dims.sets);
    const auto hv = static_cast<std::size_t>(c.dims.value_heads);
    const std::size_t channels = c.qkv.size() / 32;
    Call call{{c.dims.key_heads, c.dims.value_heads, c.dims.sets + 1}, c.qkv, {}, {}, {}};
    call.state.assign((n + 1) * hv * kHeadBlock, 0.0);
    for (std::size_t s = 0; s < n; ++s) {
        for (std::size_t i = 0; i < c.state_heads.size(); ++i) {
            const double* from = c.state0.data() + (s * c.state_heads.size() + i) * kHeadBlock;
            std::copy_n(from, kHeadBlock, call.state.data() + (s * hv + c.state_heads[i]) * kHeadBlock);
        }
    }
    std::fill(call.state.begin() + static_cast<std::ptrdiff_t>(n * hv * kHeadBlock), call.state.end(), kSentinel);
    call.conv_state = c.history0;
    call.conv_state.resize(3 * (n + 1) * channels, kSentinel);
    call.out.assign(32 * hv * kHead, kSentinel);
    // Rows in no part are never read: NaN there would show in out.
    std::vector<bool> in_part(32, false);
    for (const auto& p : c.parts) {
        std::fill_n(in_part.begin() + p.first_row, p.rows, true);
    }
    for (std::size_t r = 0; r < 32; ++r) {
        if (!in_part[r]) {
            std::fill_n(
                call.qkv.begin() + static_cast<std::ptrdiff_t>(r * channels),
                channels,
                std::numeric_limits<double>::quiet_NaN());
        }
    }
    return call;
}

void run(Call& call, const GdnCase& c, std::span<const ttiom::ops::GdnPart> parts) {
    ttiom::test::gdn_reference(
        call.dims, parts, call.qkv, c.g, c.beta, c.conv_w, call.state, call.conv_state, call.out);
}

// The opbench `mix` table: 8 × 1, 1 × 16, 1 × 8.
std::vector<GdnPart> mix_table() {
    std::vector<GdnPart> mix;
    for (std::uint32_t i = 0; i < 8; ++i) {
        mix.push_back({i, i, 1, 1});
    }
    mix.push_back({8, 8, 16, 16});
    mix.push_back({9, 24, 8, 8});
    return mix;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("gdn_step_table packs each part as set, first row, rows, commit, unused entries 0") {
        const std::vector<GdnPart> parts{{2, 0, 1, 1}, {0, 3, 5, 3}, {1, 12, 16, 16}, {5, 28, 4, 0}};
        Table want{};
        const std::uint32_t entries[] = {2, 0, 1, 1, 0, 3, 5, 3, 1, 12, 16, 16, 5, 28, 4, 0};
        for (int i = 0; i < 16; ++i) {
            want[i] = entries[i];
        }
        CHECK(gdn_step_table(parts, 6) == want);
    }

    TEST_CASE("gdn_step_table accepts an empty part list, one 32-row part and 32 one-row parts") {
        CHECK(gdn_step_table({}, 1) == Table{});

        const std::vector<GdnPart> whole{{3, 0, 32, 32}};
        Table want_whole{};
        want_whole[0] = 3;
        want_whole[2] = 32;
        want_whole[3] = 32;
        CHECK(gdn_step_table(whole, 4) == want_whole);

        std::vector<GdnPart> single;
        Table want_single{};
        for (std::uint32_t i = 0; i < 32; ++i) {
            single.push_back({31 - i, i, 1, i % 2});
            want_single[4 * i] = 31 - i;
            want_single[4 * i + 1] = i;
            want_single[4 * i + 2] = 1;
            want_single[4 * i + 3] = i % 2;
        }
        CHECK(gdn_step_table(single, 32) == want_single);
    }

    TEST_CASE("gdn_step_table rejects each broken rule") {
        auto rejects = [](const std::vector<GdnPart>& parts, int sets) {
            CHECK_THROWS_AS(gdn_step_table(parts, sets), std::invalid_argument);
        };
        SUBCASE("33 parts") {
            std::vector<GdnPart> parts;
            for (std::uint32_t i = 0; i < 33; ++i) {
                parts.push_back({i, i % 32, 1, 1});
            }
            rejects(parts, 64);
        }
        SUBCASE("rows 0") { rejects({{0, 0, 0, 0}}, 1); }
        SUBCASE("rows 33") { rejects({{0, 0, 33, 33}}, 1); }
        SUBCASE("a range past row 32") {
            rejects({{0, 30, 3, 3}}, 1);
            rejects({{0, 32, 1, 1}}, 1);
            rejects({{0, 0xFFFFFFFFu, 2, 2}}, 1);  // first_row + rows wraps in u32
        }
        SUBCASE("an overlap") { rejects({{0, 0, 5, 5}, {1, 4, 2, 2}}, 2); }
        SUBCASE("a repeated set") { rejects({{1, 0, 2, 2}, {1, 2, 2, 2}}, 2); }
        SUBCASE("set >= sets") {
            rejects({{2, 0, 1, 1}}, 2);
            rejects({{0, 0, 1, 1}}, 0);
        }
        SUBCASE("commit > rows") { rejects({{0, 0, 4, 5}}, 1); }
    }

    TEST_CASE("gdn_step_table names the offending part") {
        const std::vector<GdnPart> parts{{0, 0, 1, 1}, {1, 1, 1, 1}, {2, 2, 2, 3}};
        CHECK_THROWS_WITH_AS(gdn_step_table(parts, 3), doctest::Contains("part 2"), std::invalid_argument);
    }

    TEST_CASE("gdn_reference matches HF's float64 values on the fixture") {
        const auto cases = ttiom::test::read_gdn_cases(kInputs);
        REQUIRE(!cases.empty());
        for (const auto& c : cases) {
            CAPTURE(c.name);
            const auto n = static_cast<std::size_t>(c.dims.sets);
            const auto hv = static_cast<std::size_t>(c.dims.value_heads);
            const std::size_t channels = c.qkv.size() / 32;
            Call call = make_call(c);
            const Call before = call;
            run(call, c, c.parts);

            std::vector<bool> in_part(32, false);
            for (const auto& p : c.parts) {
                std::fill_n(in_part.begin() + p.first_row, p.rows, true);
            }
            std::size_t not_plus0 = 0;  // values of rows in no part that are not +0
            for (std::size_t r = 0; r < 32; ++r) {
                for (std::size_t e = 0; !in_part[r] && e < hv * kHead; ++e) {
                    not_plus0 += std::bit_cast<std::uint64_t>(call.out[r * hv * kHead + e]) != 0 ? 1 : 0;
                }
            }
            CHECK(not_plus0 == 0);
            for (const auto& p : c.parts) {  // per part and value head, over the part's rows
                for (std::size_t h = 0; h < hv; ++h) {
                    double worst = 0;
                    for (std::size_t r = p.first_row; r < p.first_row + p.rows; ++r) {
                        const std::size_t at = (r * hv + h) * kHead;
                        worst = std::max(worst, rel_diff(call.out.data() + at, c.out.data() + at, kHead));
                    }
                    CAPTURE(p.set);
                    CAPTURE(h);
                    CHECK(worst <= 1e-12);
                }
            }
            for (std::size_t s = 0; s < n; ++s) {
                CAPTURE(s);
                const std::size_t at = 3 * s * channels;
                CHECK(rel_diff(call.conv_state.data() + at, c.history.data() + at, 3 * channels) <= 1e-12);
                for (std::size_t i = 0; i < c.state_heads.size(); ++i) {
                    CAPTURE(c.state_heads[i]);
                    const double* got = call.state.data() + (s * hv + c.state_heads[i]) * kHeadBlock;
                    const double* want = c.state.data() + (s * c.state_heads.size() + i) * kHeadBlock;
                    CHECK(rel_diff(got, want, kHeadBlock) <= 1e-12);
                }
            }
            // set N, in no part: untouched
            CHECK(std::equal(
                call.state.begin() + static_cast<std::ptrdiff_t>(n * hv * kHeadBlock),
                call.state.end(),
                before.state.begin() + static_cast<std::ptrdiff_t>(n * hv * kHeadBlock)));
            CHECK(std::equal(
                call.conv_state.begin() + static_cast<std::ptrdiff_t>(3 * n * channels),
                call.conv_state.end(),
                before.conv_state.begin() + static_cast<std::ptrdiff_t>(3 * n * channels)));
        }
    }

    TEST_CASE("gdn planning: strips per table at H_v 32 on 110 cores") {
        using ttiom::ops::detail::gdn_strips;
        const auto strips = [](const std::vector<GdnPart>& parts) {
            const int sets = 64;
            return gdn_strips(gdn_step_table(parts, sets), 32, 110);
        };
        std::vector<GdnPart> singles;
        for (std::uint32_t i = 0; i < 32; ++i) {
            singles.push_back({i, i, 1, 1});
        }
        CHECK(strips({}) == 4);
        CHECK(strips({{0, 0, 1, 1}}) == 4);    // 1 × 1: 128 units of 1 row
        CHECK(strips({{0, 0, 32, 32}}) == 4);  // 1 × 32: 128 units of 32 rows
        CHECK(strips(singles) == 1);           // 32 × 1: 1,024 units of 1 row
        CHECK(strips(mix_table()) == 2);       // 8 × 1, 1 × 16, 1 × 8: 640 units
    }

    TEST_CASE("gdn planning: every unit is dealt once, in order, within gdn_max_units and the weight share") {
        using namespace ttiom::ops::detail;
        constexpr std::uint32_t kHv = 32;
        const auto check_deal = [](const std::vector<GdnPart>& parts, std::uint32_t hv, std::uint32_t cores) {
            const auto table = gdn_step_table(parts, 64);
            const std::uint32_t strips = gdn_strips(table, hv, cores);
            std::vector<GdnUnit> all;
            std::uint64_t total = 0;
            std::uint32_t most = 0;
            for (const auto& p : parts) {
                total += std::uint64_t{p.rows} * hv * strips;
                most = std::max(most, p.rows);
            }
            for (std::uint32_t c = 0; c < cores; ++c) {
                const auto units = gdn_units(table, hv, cores, c);
                CHECK(units.size() <= gdn_max_units(hv, cores));
                std::uint64_t weight = 0;
                for (const auto& u : units) {
                    weight += parts[u.part].rows;
                }
                CHECK(weight <= (total + cores - 1) / cores + most);
                all.insert(all.end(), units.begin(), units.end());
            }
            std::size_t i = 0;  // the cores' units, in core order, are every unit in (part, head, strip) order
            bool in_order = all.size() == parts.size() * hv * strips;
            for (std::uint32_t p = 0; in_order && p < parts.size(); ++p) {
                for (std::uint32_t h = 0; h < hv; ++h) {
                    for (std::uint32_t s = 0; s < strips; ++s, ++i) {
                        in_order = in_order && all[i].part == p && all[i].head == h && all[i].strip == s;
                    }
                }
            }
            CHECK(in_order);
        };
        std::vector<GdnPart> singles;
        for (std::uint32_t i = 0; i < 32; ++i) {
            singles.push_back({i, i, 1, 1});
        }
        check_deal({{0, 0, 1, 1}}, kHv, 110);
        check_deal({{0, 0, 32, 32}}, kHv, 110);
        check_deal(singles, kHv, 110);
        check_deal(mix_table(), kHv, 110);
        CHECK(gdn_units(gdn_step_table({}, 1), kHv, 110, 0).empty());

        std::mt19937 gen(17);
        for (int n = 0; n < 200; ++n) {
            std::vector<GdnPart> parts;
            std::uint32_t row = gen() % 4;
            while (row < 32) {
                const std::uint32_t rows = 1 + gen() % std::min<std::uint32_t>(32 - row, gen() % 2 == 0 ? 3 : 32);
                parts.push_back({static_cast<std::uint32_t>(parts.size()), row, rows, rows});
                row += rows + gen() % 3;
            }
            std::shuffle(parts.begin(), parts.end(), gen);
            for (std::size_t i = 0; i < parts.size(); ++i) {
                parts[i].set = static_cast<std::uint32_t>(i);
            }
            const std::uint32_t hv = std::array<std::uint32_t, 3>{32, 4, 1}[n % 3];
            const std::uint32_t cores = std::array<std::uint32_t, 4>{110, 1, 7, 130}[n % 4];
            CAPTURE(n);
            check_deal(parts, hv, cores);
        }
    }

    TEST_CASE("gdn_reference with commit 0 writes no state or history and gives the same out") {
        const auto cases = ttiom::test::read_gdn_cases(kInputs);
        REQUIRE(!cases.empty());
        const GdnCase& c = cases.front();
        Call committed = make_call(c);
        run(committed, c, c.parts);

        auto parts = c.parts;
        for (auto& p : parts) {
            p.commit = 0;
        }
        Call none = make_call(c);
        const Call before = none;
        run(none, c, parts);
        CHECK(bitwise_equal(none.state, before.state));
        CHECK(bitwise_equal(none.conv_state, before.conv_state));
        CHECK(bitwise_equal(none.out, committed.out));
    }
}

// ---------------------------------------------------------------------------------------------------------------
// device: ttiom::ops::gdn_step through its header, against gdn_reference and the HF fixture, and against itself.

namespace {

using tt::tt_metal::BufferType;
using tt::tt_metal::DataType;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::TensorMemoryLayout;
using ttiom::test::dense::device;
using Layout = ttnn::Layout;

constexpr int kHk = 16, kHv = 32, kSets = 32;
constexpr std::size_t kChannels = (2 * kHk + kHv) * kHead;
constexpr std::size_t kOutWidth = kHv * kHead;
constexpr std::size_t kStateSet = kHv * kHeadBlock;
const float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr float kSentinelF = -1234.5F;

std::uint32_t bits(float f) { return std::bit_cast<std::uint32_t>(f); }

float bf16_round(float x) { return std::bit_cast<float>(bits(x) & 0xFFFF0000U); }

// One call's host inputs, fp32, in the tensors' logical layouts (N = 32 sets, Qwen's dims).
struct Inputs {
    std::vector<GdnPart> parts;
    std::vector<float> qkv, g, beta, conv_w, state, conv_state;
};

std::vector<bool> rows_in_parts(std::span<const GdnPart> parts) {
    std::vector<bool> in(32, false);
    for (const auto& p : parts) {
        std::fill_n(in.begin() + p.first_row, p.rows, true);
    }
    return in;
}

// Seeded inputs: qkv and conv_w bf16-exact, β in (0, 1), g by decay class of the head (h % 3: 0, [−1e-3, 0),
// [−5, −1e-3)), NaN in the rows of no part; the named sets' state and history random, the others a sentinel.
Inputs make_inputs(std::vector<GdnPart> parts, std::uint32_t seed) {
    Inputs in{std::move(parts), {}, {}, {}, {}, {}, {}};
    std::mt19937 gen(seed);
    std::normal_distribution<float> nd(0.0F, 1.0F);
    std::uniform_real_distribution<float> uni(0.0F, 1.0F);
    const auto named = rows_in_parts(in.parts);
    in.qkv.resize(32 * kChannels);
    for (std::size_t r = 0; r < 32; ++r) {
        for (std::size_t c = 0; c < kChannels; ++c) {
            in.qkv[r * kChannels + c] = named[r] ? bf16_round(nd(gen)) : kNaN;
        }
    }
    in.g.resize(32 * kHv);
    in.beta.resize(32 * kHv);
    for (std::size_t r = 0; r < 32; ++r) {
        for (std::size_t h = 0; h < kHv; ++h) {
            const float u = uni(gen);
            const float g =
                h % 3 == 0 ? 0.0F : (h % 3 == 1 ? -1e-3F * (0.01F + 0.99F * u) : -1e-3F - (5.0F - 1e-3F) * u);
            in.g[r * kHv + h] = named[r] ? g : kNaN;
            in.beta[r * kHv + h] = named[r] ? 0.02F + 0.96F * uni(gen) : kNaN;
        }
    }
    in.conv_w.resize(4 * kChannels);
    for (auto& w : in.conv_w) {
        w = bf16_round(0.5F * nd(gen));
    }
    in.state.assign(kSets * kStateSet, kSentinelF);
    in.conv_state.assign(3 * kSets * kChannels, kSentinelF);
    for (const auto& p : in.parts) {
        for (std::size_t i = 0; i < kStateSet; ++i) {
            in.state[p.set * kStateSet + i] = 0.1F * nd(gen);
        }
        for (std::size_t i = 0; i < 3 * kChannels; ++i) {
            in.conv_state[3 * p.set * kChannels + i] = nd(gen);
        }
    }
    return in;
}

// gdn_reference on the inputs: out, state and history in fp64.
struct Expected {
    std::vector<double> out, state, conv_state;
};

Expected reference(const Inputs& in) {
    const auto wide = [](const std::vector<float>& v) { return std::vector<double>(v.begin(), v.end()); };
    Expected e{std::vector<double>(32 * kOutWidth), wide(in.state), wide(in.conv_state)};
    ttiom::test::gdn_reference(
        {kHk, kHv, kSets},
        in.parts,
        wide(in.qkv),
        wide(in.g),
        wide(in.beta),
        wide(in.conv_w),
        e.state,
        e.conv_state,
        e.out);
    return e;
}

tt::tt_metal::TensorSpec spec(DataType dtype, Layout layout, std::vector<std::uint32_t> shape, bool l1 = false) {
    const MemoryConfig mem = l1 ? MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::L1} : MemoryConfig{};
    return tt::tt_metal::TensorSpec(
        ttnn::Shape(shape), tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout), mem));
}

// The dtype combination of a call: qkv's and out's (conv_w follows qkv); fp32/fp32 puts qkv, g, beta, conv_w, parts and
// out in L1.
struct Combo {
    DataType qkv, out;
    bool l1() const { return qkv == DataType::FLOAT32 && out == DataType::FLOAT32; }
};
constexpr Combo kBitwise{DataType::BFLOAT16, DataType::FLOAT32};

// One call's device tensors.
struct DeviceCall {
    Combo combo;
    ttnn::Tensor qkv, g, beta, conv_w, parts, state, conv_state, out;

    explicit DeviceCall(Combo c) : combo(c) {
        const bool l1 = c.l1();
        qkv = filled(spec(c.qkv, Layout::TILE, {1, 1, 32, kChannels}, l1));
        g = filled(spec(DataType::FLOAT32, Layout::TILE, {1, 1, 32, kHv}, l1));
        beta = filled(spec(DataType::FLOAT32, Layout::TILE, {1, 1, 32, kHv}, l1));
        conv_w = filled(spec(c.qkv, Layout::ROW_MAJOR, {1, 1, 4, kChannels}, l1));
        parts = ttnn::Tensor::from_vector(
            std::vector<std::uint32_t>(128, 0),
            spec(DataType::UINT32, Layout::ROW_MAJOR, {1, 1, 1, 128}, l1),
            &device());
        state = filled(spec(DataType::FLOAT32, Layout::TILE, {kSets, kHv, 128, 128}));
        conv_state = filled(spec(DataType::FLOAT32, Layout::ROW_MAJOR, {1, 1, 3 * kSets, kChannels}));
        out = filled(spec(c.out, Layout::TILE, {1, 1, 32, kOutWidth}, l1));
    }

    static ttnn::Tensor filled(const tt::tt_metal::TensorSpec& s) {
        const std::size_t n = s.logical_shape().volume();
        return ttnn::Tensor::from_vector(std::vector<float>(n, 7.0F), s, &device());
    }

    static void write(const std::vector<float>& v, ttnn::Tensor& t) {
        ttnn::copy_to_device(ttnn::Tensor::from_vector(v, t.tensor_spec()), t, ttnn::QueueId(0));
    }

    // A step's inputs only: qkv, g, β and the part table (state, history, conv_w and out as the last call left them).
    void load_step(const Inputs& in) {
        write(in.qkv, qkv);
        write(in.g, g);
        write(in.beta, beta);
        const auto table = gdn_step_table(in.parts, kSets);
        ttnn::copy_to_device(
            ttnn::Tensor::from_vector(std::vector<std::uint32_t>(table.begin(), table.end()), parts.tensor_spec()),
            parts,
            ttnn::QueueId(0));
    }

    // Every input written again (state and history in place), out filled with a sentinel.
    void load(const Inputs& in) {
        load_step(in);
        write(in.conv_w, conv_w);
        write(in.state, state);
        write(in.conv_state, conv_state);
        write(std::vector<float>(32 * kOutWidth, kSentinelF), out);
    }

    void run() const { ttiom::ops::gdn_step(qkv, g, beta, conv_w, parts, state, conv_state, out, kHk); }
};

struct Got {
    std::vector<float> out, state, conv_state;
};

Got run_call(DeviceCall& call, const Inputs& in) {
    call.load(in);
    call.run();
    return {call.out.to_vector<float>(), call.state.to_vector<float>(), call.conv_state.to_vector<float>()};
}

double rel_l2(std::span<const float> got, std::span<const double> want) {
    double d = 0, w = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        d += (got[i] - want[i]) * (got[i] - want[i]);
        w += want[i] * want[i];
    }
    return std::sqrt(d / w);
}

// acceptance.md § Accuracy on one call: out over the parts' rows (rel L2, max |Δ| per value head), the named sets'
// state (rel L2), history bitwise; plus the rows in no part +0 and the other sets bitwise untouched.
void check_accuracy(const Got& got, const Expected& want, const Inputs& in, DataType out_dtype) {
    std::vector<float> o;
    std::vector<double> ow;
    const auto named = rows_in_parts(in.parts);
    std::size_t not_zero = 0;
    for (std::size_t r = 0; r < 32; ++r) {
        for (std::size_t e = 0; e < kOutWidth; ++e) {
            if (named[r]) {
                o.push_back(got.out[r * kOutWidth + e]);
                ow.push_back(want.out[r * kOutWidth + e]);
            } else {
                not_zero += bits(got.out[r * kOutWidth + e]) != 0 ? 1 : 0;
            }
        }
    }
    CHECK(not_zero == 0);
    const double out_l2 = rel_l2(o, ow);
    MESSAGE("out rel L2 " << out_l2);
    CHECK(out_l2 <= (out_dtype == DataType::FLOAT32 ? 2e-3 : 4e-3));
    double worst_head = 0;
    for (std::size_t h = 0; h < kHv; ++h) {
        double diff = 0, scale = 0;
        for (std::size_t r = 0; r < 32; ++r) {
            for (std::size_t c = 0; named[r] && c < kHead; ++c) {
                const std::size_t at = r * kOutWidth + h * kHead + c;
                diff = std::max(diff, std::fabs(got.out[at] - want.out[at]));
                scale = std::max(scale, std::fabs(want.out[at]));
            }
        }
        worst_head = std::max(worst_head, diff / scale);
    }
    MESSAGE("out max |Δ| / max |ref| over the heads " << worst_head);
    CHECK(worst_head <= 1e-2);
    std::vector<bool> named_set(kSets, false);
    for (const auto& p : in.parts) {
        named_set[p.set] = true;
    }
    std::vector<float> s;
    std::vector<double> sw;
    std::size_t history_bits = 0, untouched = 0;
    for (std::size_t n = 0; n < kSets; ++n) {
        if (named_set[n]) {
            s.insert(s.end(), got.state.begin() + n * kStateSet, got.state.begin() + (n + 1) * kStateSet);
            sw.insert(sw.end(), want.state.begin() + n * kStateSet, want.state.begin() + (n + 1) * kStateSet);
            for (std::size_t i = 3 * n * kChannels; i < 3 * (n + 1) * kChannels; ++i) {
                history_bits += bits(got.conv_state[i]) != bits(static_cast<float>(want.conv_state[i])) ? 1 : 0;
            }
        } else {
            for (std::size_t i = n * kStateSet; i < (n + 1) * kStateSet; ++i) {
                untouched += bits(got.state[i]) != bits(in.state[i]) ? 1 : 0;
            }
            for (std::size_t i = 3 * n * kChannels; i < 3 * (n + 1) * kChannels; ++i) {
                untouched += bits(got.conv_state[i]) != bits(in.conv_state[i]) ? 1 : 0;
            }
        }
    }
    const double state_l2 = rel_l2(s, sw);
    MESSAGE("state rel L2 " << state_l2);
    CHECK(state_l2 <= 1e-3);
    CHECK(history_bits == 0);
    CHECK(untouched == 0);
}

}  // namespace

namespace {

// The fixture case as device inputs: its sets 0-2 inside N = 32 (stored heads from state0, the others 0; sets 3-31
// a sentinel), NaN in the rows of no part.
Inputs fixture_inputs(const GdnCase& c) {
    Inputs in{c.parts, {}, {}, {}, {}, {}, {}};
    const auto named = rows_in_parts(c.parts);
    const auto narrow = [](const std::vector<double>& v) { return std::vector<float>(v.begin(), v.end()); };
    in.qkv = narrow(c.qkv);
    in.g = narrow(c.g);
    in.beta = narrow(c.beta);
    for (std::size_t r = 0; r < 32; ++r) {
        if (!named[r]) {
            std::fill_n(in.qkv.begin() + static_cast<std::ptrdiff_t>(r * kChannels), kChannels, kNaN);
            std::fill_n(in.g.begin() + static_cast<std::ptrdiff_t>(r * kHv), kHv, kNaN);
            std::fill_n(in.beta.begin() + static_cast<std::ptrdiff_t>(r * kHv), kHv, kNaN);
        }
    }
    in.conv_w = narrow(c.conv_w);
    in.state.assign(kSets * kStateSet, kSentinelF);
    in.conv_state.assign(3 * kSets * kChannels, kSentinelF);
    const auto n = static_cast<std::size_t>(c.dims.sets);
    for (std::size_t set = 0; set < n; ++set) {
        std::fill_n(in.state.begin() + static_cast<std::ptrdiff_t>(set * kStateSet), kStateSet, 0.0F);
        for (std::size_t i = 0; i < c.state_heads.size(); ++i) {
            const double* from = c.state0.data() + (set * c.state_heads.size() + i) * kHeadBlock;
            std::copy_n(
                from,
                kHeadBlock,
                in.state.begin() + static_cast<std::ptrdiff_t>(set * kStateSet + c.state_heads[i] * kHeadBlock));
        }
    }
    std::copy(c.history0.begin(), c.history0.end(), in.conv_state.begin());
    return in;
}

// HF's own values on the fixture: out over the parts' rows, the stored heads' state, history bitwise.
void check_against_hf(const Got& got, const GdnCase& c, DataType out_dtype) {
    const auto named = rows_in_parts(c.parts);
    std::vector<float> o;
    std::vector<double> ow;
    for (std::size_t r = 0; r < 32; ++r) {
        for (std::size_t e = 0; named[r] && e < kOutWidth; ++e) {
            o.push_back(got.out[r * kOutWidth + e]);
            ow.push_back(c.out[r * kOutWidth + e]);
        }
    }
    const double out_l2 = rel_l2(o, ow);
    MESSAGE("HF: out rel L2 " << out_l2);
    CHECK(out_l2 <= (out_dtype == DataType::FLOAT32 ? 2e-3 : 4e-3));
    std::vector<float> s;
    std::vector<double> sw;
    std::size_t history_bits = 0;
    for (std::size_t set = 0; set < static_cast<std::size_t>(c.dims.sets); ++set) {
        for (std::size_t i = 0; i < c.state_heads.size(); ++i) {
            const std::size_t at = set * kStateSet + c.state_heads[i] * kHeadBlock;
            s.insert(s.end(), got.state.begin() + at, got.state.begin() + at + kHeadBlock);
            const double* want = c.state.data() + (set * c.state_heads.size() + i) * kHeadBlock;
            sw.insert(sw.end(), want, want + kHeadBlock);
        }
        for (std::size_t i = 3 * set * kChannels; i < 3 * (set + 1) * kChannels; ++i) {
            history_bits += bits(got.conv_state[i]) != bits(static_cast<float>(c.history[i])) ? 1 : 0;
        }
    }
    const double state_l2 = rel_l2(s, sw);
    MESSAGE("HF: state rel L2 " << state_l2);
    CHECK(state_l2 <= 1e-3);
    CHECK(history_bits == 0);
}

// A part's bits: its out rows, its set's state block and history rows.
struct PartBits {
    std::vector<float> out, state, history;
};

PartBits part_bits(const Got& got, const GdnPart& p) {
    PartBits b;
    if (!got.out.empty()) {  // none for the inputs
        b.out.assign(
            got.out.begin() + static_cast<std::ptrdiff_t>(p.first_row * kOutWidth),
            got.out.begin() + static_cast<std::ptrdiff_t>((p.first_row + p.rows) * kOutWidth));
    }
    b.state.assign(
        got.state.begin() + static_cast<std::ptrdiff_t>(p.set * kStateSet),
        got.state.begin() + static_cast<std::ptrdiff_t>((p.set + 1) * kStateSet));
    b.history.assign(
        got.conv_state.begin() + static_cast<std::ptrdiff_t>(3 * p.set * kChannels),
        got.conv_state.begin() + static_cast<std::ptrdiff_t>(3 * (p.set + 1) * kChannels));
    return b;
}

std::size_t differing_bits(std::span<const float> a, std::span<const float> b) {
    REQUIRE(a.size() == b.size());
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        d += bits(a[i]) != bits(b[i]) ? 1 : 0;
    }
    return d;
}

void check_same(const PartBits& a, const PartBits& b) {
    CHECK(differing_bits(a.out, b.out) == 0);
    CHECK(differing_bits(a.state, b.state) == 0);
    CHECK(differing_bits(a.history, b.history) == 0);
}

// `to` with part `p` of `from` moved to (set, first_row): its qkv, g and β rows, its state block and history.
void place(const Inputs& from, const GdnPart& p, Inputs& to, std::uint32_t set, std::uint32_t first_row) {
    for (std::uint32_t r = 0; r < p.rows; ++r) {
        std::copy_n(
            from.qkv.begin() + static_cast<std::ptrdiff_t>((p.first_row + r) * kChannels),
            kChannels,
            to.qkv.begin() + static_cast<std::ptrdiff_t>((first_row + r) * kChannels));
        std::copy_n(
            from.g.begin() + static_cast<std::ptrdiff_t>((p.first_row + r) * kHv),
            kHv,
            to.g.begin() + static_cast<std::ptrdiff_t>((first_row + r) * kHv));
        std::copy_n(
            from.beta.begin() + static_cast<std::ptrdiff_t>((p.first_row + r) * kHv),
            kHv,
            to.beta.begin() + static_cast<std::ptrdiff_t>((first_row + r) * kHv));
    }
    std::copy_n(
        from.state.begin() + static_cast<std::ptrdiff_t>(p.set * kStateSet),
        kStateSet,
        to.state.begin() + static_cast<std::ptrdiff_t>(set * kStateSet));
    std::copy_n(
        from.conv_state.begin() + static_cast<std::ptrdiff_t>(3 * p.set * kChannels),
        3 * kChannels,
        to.conv_state.begin() + static_cast<std::ptrdiff_t>(3 * set * kChannels));
    to.conv_w = from.conv_w;
}

// The combos' calls, made once per binary (one program each).
DeviceCall& call_of(Combo c) {
    static std::vector<std::unique_ptr<DeviceCall>> calls;
    for (auto& call : calls) {
        if (call->combo.qkv == c.qkv && call->combo.out == c.out) {
            return *call;
        }
    }
    calls.push_back(std::make_unique<DeviceCall>(c));
    if (calls.size() == 1) {
        ttiom::test::dense::before_device_close([] { calls.clear(); });
    }
    return *calls.back();
}

constexpr Combo kCombos[] = {
    {DataType::BFLOAT16, DataType::FLOAT32},
    {DataType::BFLOAT16, DataType::BFLOAT16},
    {DataType::FLOAT32, DataType::BFLOAT16},
    {DataType::FLOAT32, DataType::FLOAT32},
};

// The seeded 3-part step: every head of every named set starts with a non-zero state.
const std::vector<GdnPart> kThreeParts{{7, 2, 1, 1}, {19, 4, 9, 9}, {0, 14, 16, 16}};

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("device: one row of one part, set 5, against gdn_reference") {
        const Inputs in = make_inputs({{5, 0, 1, 1}}, 3);
        DeviceCall call(kBitwise);
        const Got got = run_call(call, in);
        check_accuracy(got, reference(in), in, kBitwise.out);
    }

    TEST_CASE("device: accuracy on the fixture and a seeded 3-part step, each dtype combination") {
        const auto cases = ttiom::test::read_gdn_cases(kInputs);
        REQUIRE(!cases.empty());
        const Inputs fixture = fixture_inputs(cases.front());
        const Expected fixture_want = reference(fixture);
        const Inputs three = make_inputs(kThreeParts, 11);
        const Expected three_want = reference(three);
        for (const Combo& combo : kCombos) {
            CAPTURE(combo.qkv == DataType::FLOAT32);
            CAPTURE(combo.out == DataType::FLOAT32);
            DeviceCall& call = call_of(combo);
            const Got got = run_call(call, fixture);
            check_accuracy(got, fixture_want, fixture, combo.out);
            check_against_hf(got, cases.front(), combo.out);
            check_accuracy(run_call(call, three), three_want, three, combo.out);
        }
    }

    TEST_CASE("device: row independence") {
        // A 5-row part alone at row 0, set 0 (4 strips); at row 13, set 31, among 5 other parts (1 strip, other
        // cores); and there with the other parts' inputs changed.
        const GdnPart alone{0, 0, 5, 5};
        const Inputs base = make_inputs({alone}, 21);
        CHECK(ttiom::ops::detail::gdn_strips(gdn_step_table(base.parts, kSets), kHv, 110) == 4);
        DeviceCall& call = call_of(kBitwise);
        const PartBits want = part_bits(run_call(call, base), alone);
        const GdnPart moved{31, 13, 5, 5};
        for (const std::uint32_t seed : {22U, 23U}) {
            CAPTURE(seed);
            Inputs among =
                make_inputs({{1, 0, 5, 5}, {2, 5, 5, 5}, moved, {3, 18, 5, 5}, {4, 23, 5, 5}, {5, 28, 4, 4}}, seed);
            place(base, alone, among, moved.set, moved.first_row);
            CHECK(ttiom::ops::detail::gdn_strips(gdn_step_table(among.parts, kSets), kHv, 110) == 1);
            check_same(part_bits(run_call(call, among), moved), want);
        }
    }

    TEST_CASE("device: rows unrolled into one-row calls") {
        // A part of 16 rows (commit 16) against 16 one-row parts in 16 calls: out rows, final state, history. The
        // same for 5 rows from a non-zero history (make_inputs' named sets all have one).
        DeviceCall& call = call_of(kBitwise);
        for (const std::uint32_t rows : {16U, 5U}) {
            CAPTURE(rows);
            const GdnPart whole{9, 3, rows, rows};
            Inputs in = make_inputs({whole}, 31 + rows);
            const PartBits want = part_bits(run_call(call, in), whole);
            PartBits got;
            Inputs one = in;
            for (std::uint32_t r = 0; r < rows; ++r) {
                one.parts = {{whole.set, whole.first_row + r, 1, 1}};
                const auto table = gdn_step_table(one.parts, kSets);
                if (r == 0) {
                    call.load(one);
                } else {
                    ttnn::copy_to_device(
                        ttnn::Tensor::from_vector(
                            std::vector<std::uint32_t>(table.begin(), table.end()), call.parts.tensor_spec()),
                        call.parts,
                        ttnn::QueueId(0));
                }
                call.run();
                const auto out = call.out.to_vector<float>();
                got.out.insert(
                    got.out.end(),
                    out.begin() + static_cast<std::ptrdiff_t>((whole.first_row + r) * kOutWidth),
                    out.begin() + static_cast<std::ptrdiff_t>((whole.first_row + r + 1) * kOutWidth));
            }
            const PartBits tail =
                part_bits({{}, call.state.to_vector<float>(), call.conv_state.to_vector<float>()}, whole);
            got.state = tail.state;
            got.history = tail.history;
            check_same(got, want);
        }
    }

    TEST_CASE("device: commit") {
        DeviceCall& call = call_of(kBitwise);
        const GdnPart full{4, 6, 7, 7};
        const Inputs in = make_inputs({full, {12, 20, 3, 3}}, 41);
        const Got all = run_call(call, in);
        SUBCASE("commit 0 writes no state or history, and the same out") {
            Inputs none = in;
            none.parts[0].commit = 0;
            const Got got = run_call(call, none);
            const PartBits g = part_bits(got, full);
            CHECK(differing_bits(g.out, part_bits(all, full).out) == 0);
            CHECK(differing_bits(g.state, part_bits({{}, in.state, in.conv_state}, full).state) == 0);
            CHECK(differing_bits(g.history, part_bits({{}, in.state, in.conv_state}, full).history) == 0);
        }
        SUBCASE("commit 3 of 7: the state and history of 3 rows, the out of 7") {
            Inputs three = in;
            three.parts[0].commit = 3;
            const PartBits g = part_bits(run_call(call, three), full);
            Inputs short_part = in;
            short_part.parts[0].rows = 3;
            short_part.parts[0].commit = 3;
            const PartBits s = part_bits(run_call(call, short_part), short_part.parts[0]);
            CHECK(differing_bits(g.out, part_bits(all, full).out) == 0);
            CHECK(differing_bits(g.state, s.state) == 0);
            CHECK(differing_bits(g.history, s.history) == 0);
        }
    }

    TEST_CASE("device: trace replay with 3 tables, program cache, no allocation") {
        DeviceCall& call = call_of(kBitwise);
        ttnn::MeshDevice* mesh = &device();
        auto& cache = device().get_program_cache();
        const Inputs first = make_inputs({{3, 0, 2, 2}}, 51);
        call.load(first);
        call.run();
        const std::size_t entries = cache.num_entries();
        const auto id = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
        call.run();
        ttnn::operations::trace::end_trace_capture(mesh, id, ttnn::QueueId(0));
        // 32 rows; commit 0 and 11 of 20; 6 parts of 1 strip (the capture has 4)
        const std::vector<std::vector<GdnPart>> tables{
            {{0, 0, 32, 32}},
            {{5, 1, 1, 1}, {6, 2, 1, 0}, {7, 8, 20, 11}},
            {{1, 0, 5, 5}, {2, 5, 5, 5}, {31, 13, 5, 5}, {3, 18, 5, 5}, {4, 23, 5, 5}, {5, 28, 4, 4}}};
        CHECK(ttiom::ops::detail::gdn_strips(gdn_step_table(tables[2], kSets), kHv, 110) == 1);
        for (std::size_t t = 0; t < tables.size(); ++t) {
            CAPTURE(t);
            const Inputs in = make_inputs(tables[t], 52 + static_cast<std::uint32_t>(t));
            call.load(in);
            ttnn::operations::trace::execute_trace(mesh, id, ttnn::QueueId(0), true);
            const Got replayed{
                call.out.to_vector<float>(), call.state.to_vector<float>(), call.conv_state.to_vector<float>()};
            const Got eager = run_call(call, in);
            check_accuracy(eager, reference(in), in, kBitwise.out);
            CHECK(differing_bits(replayed.out, eager.out) == 0);
            CHECK(differing_bits(replayed.state, eager.state) == 0);
            CHECK(differing_bits(replayed.conv_state, eager.conv_state) == 0);
        }
        ttnn::operations::trace::release_trace(mesh, id);
        // another layer's tensors: the same program, run on its own buffers; then 3 calls of each allocate nothing
        DeviceCall other(kBitwise);
        other.load(first);
        other.run();
        CHECK(cache.num_entries() == entries);
        const Got hit{
            other.out.to_vector<float>(), other.state.to_vector<float>(), other.conv_state.to_vector<float>()};
        const Got eager = run_call(call, first);
        CHECK(differing_bits(hit.out, eager.out) == 0);
        CHECK(differing_bits(hit.state, eager.state) == 0);
        CHECK(differing_bits(hit.conv_state, eager.conv_state) == 0);
        tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
        const auto& allocator = device().allocator();
        const std::size_t dram = allocator->get_statistics(BufferType::DRAM).total_allocated_bytes;
        const std::size_t l1 = allocator->get_statistics(BufferType::L1).total_allocated_bytes;
        for (int i = 0; i < 3; ++i) {
            call.run();
            other.run();
        }
        tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
        CHECK(allocator->get_statistics(BufferType::DRAM).total_allocated_bytes == dram);
        CHECK(allocator->get_statistics(BufferType::L1).total_allocated_bytes == l1);
    }

    TEST_CASE("device: invalid calls throw std::invalid_argument naming the tensor") {
        using Has = doctest::Contains;
        DeviceCall& c = call_of(kBitwise);
        c.load(make_inputs({{0, 0, 1, 1}}, 61));
        const auto call = [&](const ttnn::Tensor& qkv,
                              const ttnn::Tensor& g,
                              const ttnn::Tensor& conv_w,
                              const ttnn::Tensor& state,
                              const ttnn::Tensor& out,
                              int hk) {
            ttiom::ops::gdn_step(qkv, g, c.beta, conv_w, c.parts, state, c.conv_state, out, hk);
        };
        call(c.qkv, c.g, c.conv_w, c.state, c.out, kHk);
        CHECK_THROWS_WITH_AS(
            call(
                DeviceCall::filled(spec(DataType::BFLOAT16, Layout::TILE, {1, 1, 32, kChannels - 128})),
                c.g,
                c.conv_w,
                c.state,
                c.out,
                kHk),
            Has("gdn_step: qkv [1, 1, 32, 8064] is not [1, 1, 32, 8192]"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            call(c.qkv, c.g, c.conv_w, c.state, c.out, 3),
            Has("is not a multiple of key_heads 3"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            call(
                c.qkv,
                DeviceCall::filled(spec(DataType::BFLOAT16, Layout::TILE, {1, 1, 32, kHv})),
                c.conv_w,
                c.state,
                c.out,
                kHk),
            Has("gdn_step: g is not FLOAT32"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            call(
                c.qkv,
                c.g,
                DeviceCall::filled(spec(DataType::BFLOAT16, Layout::TILE, {1, 1, 4, kChannels})),
                c.state,
                c.out,
                kHk),
            Has("gdn_step: conv_w is not in ROW_MAJOR layout"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            call(
                c.qkv,
                c.g,
                c.conv_w,
                DeviceCall::filled(spec(DataType::FLOAT32, Layout::TILE, {1, kHv, 128, 128}, true)),
                c.out,
                kHk),
            Has("gdn_step: state is not in DRAM"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            call(c.qkv, c.g, c.conv_w, c.state, c.qkv, kHk),
            Has("gdn_step: out and qkv are the same buffer"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            call(c.qkv.cpu(), c.g, c.conv_w, c.state, c.out, kHk),
            Has("gdn_step: qkv is not on the device"),
            std::invalid_argument);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// long (opt-in, op_gdn_step_long): a 4,096-row Session against gdn_reference, and 32 Sessions at full occupancy.

namespace {

// Rel L2 per decay class (value head h % 3) of set 0's state and of out's 32 rows.
struct ClassErrors {
    std::array<double, 3> state{}, out{};
};

ClassErrors class_errors(
    std::span<const float> state,
    std::span<const double> state_want,
    std::span<const float> out,
    std::span<const double> out_want) {
    ClassErrors e;
    for (std::size_t k = 0; k < 3; ++k) {
        std::vector<float> s, o;
        std::vector<double> sw, ow;
        for (std::size_t h = k; h < kHv; h += 3) {
            s.insert(s.end(), state.begin() + h * kHeadBlock, state.begin() + (h + 1) * kHeadBlock);
            sw.insert(sw.end(), state_want.begin() + h * kHeadBlock, state_want.begin() + (h + 1) * kHeadBlock);
            for (std::size_t r = 0; r < 32; ++r) {
                const std::size_t at = r * kOutWidth + h * kHead;
                o.insert(o.end(), out.begin() + at, out.begin() + at + kHead);
                ow.insert(ow.end(), out_want.begin() + at, out_want.begin() + at + kHead);
            }
        }
        e.state[k] = rel_l2(s, sw);
        e.out[k] = rel_l2(o, ow);
    }
    return e;
}

std::vector<float> row_of(const std::vector<float>& v, std::size_t row, std::size_t width) {
    return {
        v.begin() + static_cast<std::ptrdiff_t>(row * width),
        v.begin() + static_cast<std::ptrdiff_t>((row + 1) * width)};
}

void set_row(std::vector<float>& v, std::size_t row, std::span<const float> r) {
    std::copy(r.begin(), r.end(), v.begin() + static_cast<std::ptrdiff_t>(row * r.size()));
}

}  // namespace

TEST_SUITE("long") {
    TEST_CASE("long: 4,096 rows in 128 calls of a 32-row part, against gdn_reference") {
        const GdnPart part{0, 0, 32, 32};
        const Inputs first = make_inputs({part}, 1000);
        const auto wide = [](const std::vector<float>& v) { return std::vector<double>(v.begin(), v.end()); };
        const std::vector<double> conv_w = wide(first.conv_w);
        std::vector<double> state = wide(first.state), conv_state = wide(first.conv_state);
        std::vector<double> out(32 * kOutWidth);
        DeviceCall call(kBitwise);
        std::array<ClassErrors, 3> at{};
        int checkpoint = 0;
        for (int c = 0; c < 128; ++c) {
            const Inputs in = c == 0 ? first : make_inputs({part}, 1000 + static_cast<std::uint32_t>(c));
            if (c == 0) {
                call.load(in);
            } else {
                call.load_step(in);
            }
            call.run();
            ttiom::test::gdn_reference(
                {kHk, kHv, kSets}, in.parts, wide(in.qkv), wide(in.g), wide(in.beta), conv_w, state, conv_state, out);
            const int rows = 32 * (c + 1);
            if (rows == 256 || rows == 1024 || rows == 4096) {
                const auto got_state = call.state.to_vector<float>();
                const auto got_out = call.out.to_vector<float>();
                at[checkpoint] = class_errors(
                    std::span(got_state).first(kStateSet), std::span(state).first(kStateSet), got_out, out);
                for (std::size_t k = 0; k < 3; ++k) {
                    MESSAGE(
                        "rows " << rows << " class " << k << ": state rel L2 " << at[checkpoint].state[k]
                                << ", out rel L2 " << at[checkpoint].out[k]);
                    CHECK(at[checkpoint].state[k] <= 1e-3);
                    CHECK(at[checkpoint].out[k] <= 2e-3);
                }
                ++checkpoint;
            }
        }
        REQUIRE(checkpoint == 3);
        for (std::size_t k = 0; k < 3; ++k) {
            CAPTURE(k);
            CHECK((at[2].state[k] <= 1.5 * at[1].state[k] || at[2].state[k] <= 1e-5));
            CHECK((at[2].out[k] <= 1.5 * at[1].out[k] || at[2].out[k] <= 1e-5));
        }
    }

    TEST_CASE("long: 32 Sessions of 64 one-row steps match each Session alone") {
        // Session i starts from set 0 of make_inputs(seed 2000 + i); its step s row is row i of make_inputs(seed
        // 10000 + s, 32 rows); conv_w is Session 0's. The 32-set run puts Session i in set i at a row that a seeded
        // permutation per step picks.
        constexpr std::size_t kSessions = 32, kSteps = 64;
        const GdnPart at0{0, 0, 1, 1};
        Inputs base;                   // Session 0's, for conv_w
        std::vector<PartBits> starts;  // set 0's state and history only: make_inputs holds all 32 sets
        for (std::size_t i = 0; i < kSessions; ++i) {
            Inputs in = make_inputs({at0}, 2000 + static_cast<std::uint32_t>(i));
            starts.push_back(part_bits({{}, in.state, in.conv_state}, at0));
            if (i == 0) {
                base = std::move(in);
            }
        }
        std::vector<Inputs> steps;
        for (std::size_t s = 0; s < kSteps; ++s) {
            Inputs in = make_inputs({{0, 0, 32, 32}}, 10000 + static_cast<std::uint32_t>(s));
            in.state = {};
            in.conv_state = {};
            steps.push_back(std::move(in));
        }
        // Session i's step-s row, written at `row` of `to`.
        const auto put_row = [&](Inputs& to, std::size_t i, std::size_t s, std::size_t row) {
            set_row(to.qkv, row, row_of(steps[s].qkv, i, kChannels));
            set_row(to.g, row, row_of(steps[s].g, i, kHv));
            set_row(to.beta, row, row_of(steps[s].beta, i, kHv));
        };
        const auto blank = [&] {
            Inputs in = base;
            std::fill(in.qkv.begin(), in.qkv.end(), kNaN);
            std::fill(in.g.begin(), in.g.end(), kNaN);
            std::fill(in.beta.begin(), in.beta.end(), kNaN);
            std::fill(in.state.begin(), in.state.end(), kSentinelF);
            std::fill(in.conv_state.begin(), in.conv_state.end(), kSentinelF);
            return in;
        };
        DeviceCall call(kBitwise);

        // Each Session alone: set 0, first row 0.
        std::vector<std::vector<float>> alone_out(kSessions * kSteps);
        std::vector<PartBits> alone_end(kSessions);
        for (std::size_t i = 0; i < kSessions; ++i) {
            Inputs in = blank();
            in.parts = {at0};
            const PartBits& start = starts[i];
            std::copy(start.state.begin(), start.state.end(), in.state.begin());
            std::copy(start.history.begin(), start.history.end(), in.conv_state.begin());
            for (std::size_t s = 0; s < kSteps; ++s) {
                put_row(in, i, s, 0);
                if (s == 0) {
                    call.load(in);
                } else {
                    call.load_step(in);
                }
                call.run();
                alone_out[i * kSteps + s] = row_of(call.out.to_vector<float>(), 0, kOutWidth);
            }
            alone_end[i] = part_bits({{}, call.state.to_vector<float>(), call.conv_state.to_vector<float>()}, at0);
        }

        // All 32 Sessions in one call per step, set i at row row_s(i).
        Inputs in = blank();
        for (std::size_t i = 0; i < kSessions; ++i) {
            const PartBits& start = starts[i];
            std::copy(start.state.begin(), start.state.end(), in.state.begin() + i * kStateSet);
            std::copy(start.history.begin(), start.history.end(), in.conv_state.begin() + 3 * i * kChannels);
        }
        std::size_t out_bits = 0;
        for (std::size_t s = 0; s < kSteps; ++s) {
            std::vector<std::uint32_t> row(kSessions);
            std::iota(row.begin(), row.end(), 0U);
            std::shuffle(row.begin(), row.end(), std::mt19937(static_cast<std::uint32_t>(s)));
            in.parts.clear();
            for (std::size_t i = 0; i < kSessions; ++i) {
                in.parts.push_back({static_cast<std::uint32_t>(i), row[i], 1, 1});
                put_row(in, i, s, row[i]);
            }
            if (s == 0) {
                call.load(in);
            } else {
                call.load_step(in);
            }
            call.run();
            const auto out = call.out.to_vector<float>();
            for (std::size_t i = 0; i < kSessions; ++i) {
                out_bits += differing_bits(row_of(out, row[i], kOutWidth), alone_out[i * kSteps + s]);
            }
        }
        CHECK(out_bits == 0);
        const Got end{{}, call.state.to_vector<float>(), call.conv_state.to_vector<float>()};
        for (std::size_t i = 0; i < kSessions; ++i) {
            CAPTURE(i);
            const PartBits got = part_bits(end, {static_cast<std::uint32_t>(i), 0, 1, 1});
            CHECK(differing_bits(got.state, alone_end[i].state) == 0);
            CHECK(differing_bits(got.history, alone_end[i].history) == 0);
        }
    }
}
