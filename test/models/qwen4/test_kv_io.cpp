// SPDX-License-Identifier: Apache-2.0

// Qwen's Session state KV I/O (007-QWEN4-35B/QWEN-STACK/KV-POLICY spec § Session state KV I/O, § Tests 2; plan
// Decisions 1, 2): suite copy on a loaded Recipe of layers {1, 3} with the Engram (all three state parts), C 8,192, at
// 4 and 1 Sessions, through qwen4::SessionState: byte round trips, neighbouring groups and tile rows untouched, every
// other Session untouched (also by the GDN owner's writes), bounds, no allocation, the open check.

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "alloc_check.hpp"
#include "conv_history.hpp"
#include "dense/runtime.hpp"
#include "golden_engram_source.hpp"
#include "models/qwen4/dense/program.hpp"
#include "models/qwen4/dense/qsa_tables.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/engram/engram.hpp"
#include "ttiom/engram/lookup.hpp"
#include "ttiom/loader/model_dir.hpp"
#include "test_paths.hpp"
#include "models/qwen4/dense/recipe.hpp"
#include "models/qwen4/model.hpp"
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include "device_fixture.hpp"
#include "driver.hpp"
#include "models/qwen4/dense/engram_history.hpp"
#include "models/qwen4/dense/gdn_state.hpp"
#include "models/qwen4/dense/kv_io.hpp"
#include "models/qwen4/dense/qsa_state.hpp"
#include "models/qwen4/dense/session_state.hpp"
#include "models/qwen4/kv_policy.hpp"
#include "qsa_state_io.hpp"
#include "rope_permutation.hpp"
#include "stage_calls.hpp"

namespace {

namespace q = ttiom::models::qwen4;
using ttiom::test::dense::device;
using ttiom::test::qwen4::Fixture;
using ttiom::test::qwen4::FixtureOptions;
using Bytes = std::vector<std::byte>;

constexpr std::int64_t kC = 8'192;
constexpr std::size_t kPoint = 66'173'952;

Fixture& copy_fixture(int sessions, const std::string& kv_format = {}) {
    return Fixture::get(FixtureOptions{
        .layers = {1, 3},
        .precision = q::Precision{},
        .engram = true,
        .sessions = sessions,
        .context_length = kC,
        .kv_format = kv_format});
}

q::SessionState& state(Fixture& f) { return f.recipe().session_state(); }

q::Qwen4KvPolicy policy(Fixture& f) { return q::Qwen4KvPolicy(state(f).kv_io().format()); }

Bytes random_bytes(std::size_t n, std::uint32_t seed) {
    std::mt19937_64 gen(seed);
    Bytes v(n);
    for (std::size_t i = 0; i < n; i += 8) {
        const std::uint64_t x = gen();
        for (std::size_t k = 0; k < 8 && i + k < n; ++k) {
            v[i + k] = static_cast<std::byte>(x >> (8 * k));
        }
    }
    return v;
}

Bytes rows(Fixture& f, int s, std::int64_t first, std::int64_t end) {
    Bytes out(policy(f).rows_bytes(first, end));
    state(f).read_rows(s, first, end, out);
    return out;
}

Bytes point(Fixture& f, int s) {
    Bytes out(kPoint);
    state(f).read_point(s, 0, out, 0);
    return out;
}

struct Held {
    Bytes rows, point;
    bool operator==(const Held&) const = default;
};

// Every Session's rows [0, C) and point.
std::vector<Held> held(Fixture& f) {
    std::vector<Held> all;
    for (int s = 0; s < state(f).kv_io().sets(); ++s) {
        all.push_back({rows(f, s, 0, kC), point(f, s)});
    }
    return all;
}

// The Sessions other than `s` hold what `before` holds.
void others_unchanged(Fixture& f, int s, const std::vector<Held>& before) {
    for (int o = 0; o < static_cast<int>(before.size()); ++o) {
        if (o != s) {
            CAPTURE(o);
            CHECK((rows(f, o, 0, kC) == before[static_cast<std::size_t>(o)].rows));
            CHECK((point(f, o) == before[static_cast<std::size_t>(o)].point));
        }
    }
}

// The spec's rows layout, independent of kv_layout.hpp: per QSA layer K0, K1, V0, V1 (a head's group of 8 tiles:
// 8,704 / 16,384 B), then 8 pooled rows a group (4 slices of 34 / 64 B). `big` holds [b0, b1), `small` [s0, s1),
// both group-aligned with s inside b: big with small's groups put in.
Bytes splice(
    std::uint32_t format,
    Bytes big,
    std::int64_t b0,
    std::int64_t b1,
    const Bytes& small,
    std::int64_t s0,
    std::int64_t s1) {
    const std::size_t kv = format == 2 ? 8'704 : 16'384, row = format == 2 ? 136 : 256;
    const auto groups = [](std::int64_t a, std::int64_t b) {
        return static_cast<std::size_t>(((b + 31) / 32) - (a / 32));
    };
    const std::size_t nb = groups(b0, b1), ns = groups(s0, s1), skip = groups(b0, s0);
    const std::size_t big_layer = nb * ((4 * kv) + (8 * row)), small_layer = ns * ((4 * kv) + (8 * row));
    for (std::size_t l = 0; l < 10; ++l) {
        for (std::size_t part = 0; part < 4; ++part) {
            std::copy_n(
                small.begin() + static_cast<std::ptrdiff_t>((l * small_layer) + (part * ns * kv)),
                ns * kv,
                big.begin() + static_cast<std::ptrdiff_t>((l * big_layer) + (part * nb * kv) + (skip * kv)));
        }
        std::copy_n(
            small.begin() + static_cast<std::ptrdiff_t>((l * small_layer) + (4 * ns * kv)),
            8 * ns * row,
            big.begin() + static_cast<std::ptrdiff_t>((l * big_layer) + (4 * nb * kv) + (8 * skip * row)));
    }
    return big;
}

void bytes_case(Fixture& f, int s, std::uint32_t seed) {
    const std::vector<Held> before = held(f);
    const auto p = policy(f);
    const Bytes r = random_bytes(p.rows_bytes(0, 4'096), seed);
    const Bytes pt = random_bytes(kPoint, seed + 1);
    state(f).write_rows(s, 0, 4'096, r);
    state(f).restore(s, 4'096, 0, pt, 0);
    CHECK((rows(f, s, 0, 4'096) == r));
    CHECK((point(f, s) == pt));
    // Rows past the payload are left as they were.
    CHECK((rows(f, s, 4'096, kC) == p.slice_rows(0, kC, 4'096, before[static_cast<std::size_t>(s)].rows)));
    others_unchanged(f, s, before);
}

// Pooled keys of known values through QSA's own write path (load_qsa_rows: RoPE-permuted, packed by the device), read
// through the KV I/O, each slice decoded here from the spec's text: bfp8_b 2 exponent bytes (left and right face rows)
// then 32 sign-magnitude mantissas of 7 bits (value m · 2^(e − 133)), bf16 32 values. Values n/64, n in [64, 128),
// are exact in both. Catches a slice order that round-trips but is not the tile's row.
void slice_order_case(Fixture& f, int set) {
    const std::uint32_t format = state(f).kv_io().format();
    auto& qsa = dynamic_cast<q::QsaState&>(*state(f).qsa);
    constexpr std::int64_t R = 256, blocks = R / 4;
    ttiom::test::qwen4::QsaRows in{.R = R};
    in.k.assign(static_cast<std::size_t>(R * 2 * 256), 0.0F);
    in.v = in.k;
    for (std::int64_t r = 0; r < blocks; ++r) {
        for (std::int64_t c = 0; c < 128; ++c) {
            const float x = static_cast<float>(64 + ((r * 13) + (c * 7)) % 64) / 64.0F;
            in.pooled.push_back((r + c) % 2 == 0 ? x : -x);
        }
    }
    ttiom::test::qwen4::load_qsa_rows(qsa, 0, set, in);
    std::vector<float> want = in.pooled;
    ttiom::test::qwen4::permute_rows(want, 128, 64);  // the device's column order
    const Bytes payload = rows(f, set, 0, R);
    const std::size_t kv = format == 2 ? 8'704 : 16'384, row = format == 2 ? 136 : 256;
    const std::size_t pooled_at = 4 * (R / 32) * kv;  // layer 3's pooled rows follow its K and V
    std::size_t wrong = 0;
    for (std::int64_t r = 0; r < blocks; ++r) {
        const std::byte* b = payload.data() + pooled_at + (static_cast<std::size_t>(r) * row);
        std::vector<float> got;
        for (int slice = 0; slice < 4; ++slice) {
            if (format == 2) {
                const std::byte* sl = b + (34 * slice);
                for (int k = 0; k < 32; ++k) {
                    const auto e = std::to_integer<int>(sl[k / 16]);
                    const auto m = std::to_integer<int>(sl[2 + k]);
                    const float v = std::ldexp(static_cast<float>(m & 0x7F), e - 133);
                    got.push_back((m & 0x80) != 0 ? -v : v);
                }
            } else {
                for (int k = 0; k < 32; ++k) {
                    std::uint16_t h = 0;
                    std::memcpy(&h, b + (64 * slice) + (2 * k), 2);
                    got.push_back(std::bit_cast<float>(static_cast<std::uint32_t>(h) << 16));
                }
            }
        }
        for (std::size_t c = 0; c < 128; ++c) {
            wrong += got[c] == want[(static_cast<std::size_t>(r) * 128) + c] ? 0 : 1;
        }
    }
    CHECK(wrong == 0);
}

// Writes into Session s of [1,024, 1,031), [1,056, 1,100) and [1,088, 1,184) leave every other row of a read of
// [896, 1,280) bitwise, the point and every other Session unchanged.
void neighbours_case(Fixture& f, int s) {
    const std::uint32_t format = state(f).kv_io().format();
    const std::vector<Held> before = held(f);
    Bytes window = rows(f, s, 896, 1'280);
    std::uint32_t seed = 100;
    // Pooled rows 256–263 (tile row 8's head), 264–279 (inside it), 272–295 (across tile rows 8 and 9).
    for (const auto& [first, end] :
         std::vector<std::pair<std::int64_t, std::int64_t>>{{1'024, 1'031}, {1'056, 1'100}, {1'088, 1'184}}) {
        CAPTURE(first);
        CAPTURE(end);
        const Bytes w = random_bytes(policy(f).rows_bytes(first, end), ++seed);
        state(f).write_rows(s, first, end, w);
        window = splice(format, window, 896, 1'280, w, first, end);
        CHECK((rows(f, s, 896, 1'280) == window));
    }
    CHECK((point(f, s) == before[static_cast<std::size_t>(s)].point));
    others_unchanged(f, s, before);
}

// Each bounds error of spec § Session state KV I/O on Session s, every Session unchanged.
void bounds_case(Fixture& f, int s) {
    q::SessionState& st = state(f);
    const auto p = policy(f);
    const int sets = st.kv_io().sets();
    const std::vector<Held> before = held(f);
    Bytes r(p.rows_bytes(0, 64)), pt(kPoint);
    const auto refused = [&](const std::function<void()>& call) { CHECK_THROWS_AS(call(), std::invalid_argument); };
    for (const int o : {-1, sets}) {
        CAPTURE(o);
        refused([&] { st.read_rows(o, 0, 64, r); });
        refused([&] { st.write_rows(o, 0, 64, r); });
        refused([&] { st.read_point(o, 0, pt, 0); });
        refused([&] { st.restore(o, 64, 0, pt, 0); });
    }
    Bytes r16(p.rows_bytes(0, 80));
    refused([&] { st.write_rows(s, 16, 80, r); });   // first % 32
    refused([&] { st.write_rows(s, 64, 32, r); });   // end < first
    refused([&] { st.write_rows(s, -32, 32, r); });  // first < 0
    Bytes tail(p.rows_bytes(kC - 32, kC + 1));
    refused([&] { st.write_rows(s, kC - 32, kC + 1, tail); });  // end > C
    refused([&] { st.read_rows(s, kC - 32, kC + 1, tail); });
    refused([&] { st.write_rows(s, 0, 64, r16); });  // another size
    refused([&] { st.read_rows(s, 0, 64, r16); });
    Bytes small(kPoint - 1);
    refused([&] { st.read_point(s, 0, small, 0); });
    refused([&] { st.read_point(s, -1, pt, 0); });
    refused([&] { st.read_point(s, kC + 1, pt, 0); });
    refused([&] { st.read_point(s, 0, pt, 1); });
    refused([&] { st.restore(s, 64, 0, small, 0); });
    refused([&] { st.restore(s, 0, 0, small, 0); });  // the size is checked before R = 0's reset
    refused([&] { st.restore(s, 64, 0, pt, 1); });
    refused([&] { st.restore(s, kC + 1, 0, pt, 0); });
    refused([&] { st.restore(s, 64, 32, {}, 0); });  // in place off the position
    CHECK((held(f) == before));
}

}  // namespace

TEST_SUITE("copy") {
    TEST_CASE("Qwen KV I/O, 4 Sessions: rows [0, 4,096) and a point restored into Session 2 read back bitwise") {
        bytes_case(copy_fixture(4), 2, 11);
    }

    TEST_CASE("Qwen KV I/O, 4 Sessions: writes leave the neighbouring groups and pooled tile rows bitwise") {
        neighbours_case(copy_fixture(4), 2);
    }

    TEST_CASE(
        "Qwen KV I/O, 4 Sessions: in place at R = position keeps the point; R = 0 resets, with or without a point") {
        Fixture& f = copy_fixture(4);
        const std::vector<Held> before = held(f);
        state(f).restore(1, 777, 777, {}, 0);
        CHECK((point(f, 1) == before[1].point));
        CHECK((rows(f, 1, 0, kC) == before[1].rows));
        // R = 0 is the Session's reset, with or without a point: GDN and Engram parts zeros; the QSA tails are never
        // cleared (any bits).
        const std::size_t gdn_engram = (30 * (2'097'152 + 98'304)) + 294'912;
        const Bytes pt = random_bytes(kPoint, 5);
        for (const bool with_point : {false, true}) {
            CAPTURE(with_point);
            state(f).restore(1, 4'096, 0, pt, 0);  // a non-zero point first
            state(f).restore(1, 0, 777, with_point ? std::span<const std::byte>(pt) : std::span<const std::byte>{}, 0);
            const Bytes z = point(f, 1);
            CHECK(std::all_of(z.begin(), z.begin() + static_cast<std::ptrdiff_t>(gdn_engram), [](std::byte b) {
                return b == std::byte{0};
            }));
        }
        others_unchanged(f, 1, before);
    }

    TEST_CASE("Qwen KV I/O, 4 Sessions: the GDN owner's writes into set 2 stay in its layers' state") {
        Fixture& f = copy_fixture(4);
        auto& gdn = dynamic_cast<q::GdnState&>(*state(f).gdn);
        const std::vector<Held> before = held(f);
        std::mt19937 gen(7);
        std::uniform_real_distribution<float> u(-1.0F, 1.0F);
        std::vector<float> rec(std::size_t{32} * 128 * 128), conv(std::size_t{3} * 8192);
        for (float& x : rec) {
            x = u(gen);
        }
        for (float& x : conv) {
            x = u(gen);
        }
        // GDN index of layer L: the GDN layers before it.
        const auto gdn_index = [](int L) { return static_cast<std::size_t>(L - ((L + 1) / 4)); };
        for (const int L : {1, 38}) {
            gdn.write(2, L, rec, conv);
        }
        const Bytes after = point(f, 2);
        const Bytes& was = before[2].point;
        std::vector<bool> inside(kPoint, false);
        for (const int L : {1, 38}) {
            const std::size_t r = gdn_index(L) * 2'097'152, c = (30 * 2'097'152) + (gdn_index(L) * 98'304);
            std::fill_n(inside.begin() + static_cast<std::ptrdiff_t>(r), 2'097'152, true);
            std::fill_n(inside.begin() + static_cast<std::ptrdiff_t>(c), 98'304, true);
            CHECK_FALSE(std::equal(
                after.begin() + static_cast<std::ptrdiff_t>(r),
                after.begin() + static_cast<std::ptrdiff_t>(r + 2'097'152),
                was.begin() + static_cast<std::ptrdiff_t>(r)));
            CHECK_FALSE(std::equal(
                after.begin() + static_cast<std::ptrdiff_t>(c),
                after.begin() + static_cast<std::ptrdiff_t>(c + 98'304),
                was.begin() + static_cast<std::ptrdiff_t>(c)));
        }
        std::size_t outside_changed = 0;
        for (std::size_t i = 0; i < kPoint; ++i) {
            outside_changed += !inside[i] && after[i] != was[i] ? 1 : 0;
        }
        CHECK(outside_changed == 0);
        CHECK((rows(f, 2, 0, kC) == before[2].rows));
        others_unchanged(f, 2, before);
    }

    TEST_CASE("Qwen KV I/O, 4 Sessions: each bounds error changes no Session") { bounds_case(copy_fixture(4), 1); }

    TEST_CASE("Qwen KV I/O, 4 Sessions: rows, restore and both reads allocate nothing on the device") {
        Fixture& f = copy_fixture(4);
        const auto p = policy(f);
        Bytes r = random_bytes(p.rows_bytes(0, 4'096), 3), pt = random_bytes(kPoint, 4);
        Bytes rr(r.size()), pp(kPoint);
        (void)state(f).kv_io();
        ttiom::test::dense::expect_no_allocation(device(), [&] {
            state(f).write_rows(3, 0, 4'096, r);
            state(f).restore(3, 4'096, 0, pt, 0);
            state(f).read_rows(3, 0, 4'096, rr);
            state(f).read_point(3, 4'096, pp, 0);
        });
        CHECK((rr == r));
        CHECK((pp == pt));
    }

    TEST_CASE("Qwen KV I/O: the open names parts of other sets and a part tensor of another form; a missing part") {
        Fixture& f = copy_fixture(4);
        q::SessionState& st = state(f);
        auto& gdn = dynamic_cast<q::GdnState&>(*st.gdn);
        auto& qsa = dynamic_cast<q::QsaState&>(*st.qsa);
        const auto open_error = [&](q::EngramHistory& engram) -> std::string {
            try {
                q::KvIo io(gdn, engram, qsa);
            } catch (const std::logic_error& e) {
                return e.what();
            }
            return "no logic_error";
        };
        q::EngramHistory two(device(), 2);
        CHECK(open_error(two) == "qwen4 KvIo: the parts' sets differ: GDN 4, Engram 2, QSA 4");
        // 4 sets, its tensor bf16 rows (16,384-B pages) in place of fp32 (32,768 B): check_tensor names the part.
        q::EngramHistory bf16(device(), 4);
        bf16.tensor() = ttnn::zeros(
            bf16.tensor().logical_shape(),
            ttnn::DataType::BFLOAT16,
            ttnn::Layout::ROW_MAJOR,
            std::ref(device()),
            tt::tt_metal::MemoryConfig{});
        const std::string form = open_error(bf16);
        CAPTURE(form);
        CHECK(form.find("the Engram history tensor has 36 pages of 16384 B, not 36 of 32768 B") != std::string::npos);
        q::SessionState empty;
        try {
            (void)empty.kv_io();
            FAIL("no logic_error");
        } catch (const std::logic_error& e) {
            CHECK(std::string(e.what()).find("GDN") != std::string::npos);
        }
        empty.warm();  // partial parts: nothing to check, no error
    }

    TEST_CASE("Qwen KV I/O, 4 Sessions: pooled-key slices hold the tile's rows (bfp8_b, decoded by hand)") {
        slice_order_case(copy_fixture(4), 1);
    }

    TEST_CASE("Qwen KV I/O, 1 Session (bfp8_b): rows and a point read back bitwise; neighbours; bounds") {
        Fixture& f = copy_fixture(1);
        CHECK(state(f).kv_io().format() == 2);
        bytes_case(f, 0, 21);
        neighbours_case(f, 0);
        bounds_case(f, 0);
    }
}

// ---- Golden restore (spec § Tests 4; plan step 5): a Session given golden state/{R} through the owners' loaders,
// its rows and point read and restored into another Session through the KV I/O; both run the same stage schedule
// (Driver::session), each within the per-layer bounds (c printed by the driver), the restored one bitwise equal to its
// source.

namespace {

namespace t = ttiom::test::qwen4;

// The copy fixture's layers and Engram at the default (ceiling) precision, 2 sets; `layers` for l1.
Fixture& golden_fixture(std::vector<int> layers) {
    return Fixture::get(
        FixtureOptions{.layers = std::move(layers), .engram = true, .sessions = 2, .context_length = kC});
}

// Session 0 at golden state/{R}: GDN at the GDN layers given, the Engram history (from layer 1's engram.conv, when
// held), QSA K/V [0, R), pooled keys and tail at the QSA layers given.
void load_source(
    Fixture& f, const t::Golden& g, std::int64_t R, const std::vector<int>& gdn, const std::vector<int>& qsa) {
    q::SessionState& st = state(f);
    st.reset(0);
    for (const int L : gdn) {
        dynamic_cast<q::GdnState&>(*st.gdn).write(
            0, L, g.state(R, L, "gdn.state").data, t::gdn_hf_history(g.state(R, L, "gdn.conv").data));
    }
    if (!gdn.empty()) {  // the s1 case: layer 1's Engram history too
        auto& h = dynamic_cast<q::EngramHistory&>(*st.engram);
        const std::vector<float> slots =
            t::hf_to_slots(g.state(R, t::kEngramLayer, "engram.conv").data, R, q::EngramHistory::kWidth);
        auto& queue = device().mesh_command_queue(0);
        ttnn::copy_to_device(
            queue,
            reinterpret_cast<const std::byte*>(slots.data()),
            h.tensor(),
            tt::tt_metal::BufferRegion{0, slots.size() * sizeof(float)});
        tt::tt_metal::distributed::Finish(queue);
    }
    for (const int L : qsa) {
        t::load_qsa_rows(
            dynamic_cast<q::QsaState&>(*st.qsa), q::qsa_index(f.recipe().args(), L), 0, t::golden_qsa_rows(g, L, R));
    }
}

// Session 0's rows [0, R) and point restored into Session 1 through the KV I/O.
void copy_source(Fixture& f, std::int64_t R) {
    const Bytes r = rows(f, 0, 0, R), pt = point(f, 0);
    state(f).reset(1);
    state(f).write_rows(1, 0, R, r);
    state(f).restore(1, R, 0, pt, 0);
}

enum class Part : std::uint8_t { engram, gdn, qsa };

std::string part_name(Part p) { return p == Part::engram ? "Engram" : p == Part::gdn ? "GDN" : "QSA"; }

// One part's run of `s` at `layer` on Session `session` of f's golden set, through the stage tests' calls
// (support/stage_calls.hpp); the driver compares every point it emits on every step within bounds. Returns the
// captured points.
std::map<std::string, t::Captured> part_run(
    Fixture& f, const std::string& set, int layer, Part part, const t::Schedule& s, int session) {
    t::Driver d(f, set, layer);
    d.session = session;
    if (part == Part::engram) {
        t::GoldenEngramSource source;
        t::EngramHook hook(f, t::golden_engram_stage(source, d.golden()));
        return d.run(
            s,
            {"engram.key", "engram.query", "engram.value", "engram.gated", "engram.conv_in", "engram.out"},
            [&](t::StepContext& c) { t::engram_call(hook, c); });
    }
    if (part == Part::qsa) {
        t::use_golden_picks(d, layer);
        return d.run(s, {"qsa.gate", "qsa.attn", "qsa.gated", "attn.y"}, [&](t::StepContext& c) { t::qsa_call(d, c); });
    }
    return t::run_segments(
        d,
        s,
        {"gdn.qkv", "gdn.z", "gdn.a", "gdn.b", "gdn.g", "gdn.beta", "gdn.core", "gdn.normed", "attn.y"},
        [&](t::StepContext& c) { t::gdn_call(c); });
}

// The source (Session 0, golden-loaded) and the restored Session 1 on the same schedule, the latter bitwise equal.
void golden_restore_case(
    Fixture& f,
    const std::string& set,
    std::int64_t R,
    const std::vector<std::pair<int, Part>>& runs,
    const std::vector<int>& gdn,
    const std::vector<int>& qsa,
    const std::vector<t::Schedule>& schedules) {
    for (const t::Schedule& s : schedules) {
        for (const auto& [layer, part] : runs) {
            const std::string what = set + " L" + std::to_string(layer) + " " + part_name(part) + " from " +
                                     std::to_string(R) +
                                     (s.segments.front().shape == t::Shape::Chunk ? " Chunk" : " Score16");
            CAPTURE(what);
            const t::Driver loader(f, set, layer);
            load_source(f, loader.golden(), R, gdn, qsa);
            copy_source(f, R);
            MESSAGE(what << ": the source Session 0");
            const auto source = part_run(f, set, layer, part, s, 0);
            MESSAGE(what << ": Session 1, restored from Session 0's rows and point");
            const auto restored = part_run(f, set, layer, part, s, 1);
            REQUIRE(restored.size() == source.size());
            for (const auto& [name, c] : source) {
                CAPTURE(name);
                const t::Captured& r = restored.at(name);
                CHECK(r.positions == c.positions);
                CHECK(std::memcmp(r.values.data(), c.values.data(), c.values.size() * sizeof(float)) == 0);
                CHECK(r.values.size() == c.values.size());
            }
        }
    }
}

}  // namespace

TEST_SUITE("golden") {
    TEST_CASE("Qwen KV I/O golden: s1 from state/64 restored into Session 1, layers 1 (Engram, GDN) and 3 (QSA)") {
        Fixture& f = golden_fixture({1, 3});
        golden_restore_case(
            f,
            "s1",
            64,
            {{1, Part::engram}, {1, Part::gdn}, {3, Part::qsa}},
            {1},
            {3},
            {{64, {{t::Shape::Chunk, 64, 96}, {t::Shape::Decode, 96, 104}}},
             {64, {{t::Shape::Score16, 64, 96}, {t::Shape::Decode, 96, 104}}}});
    }
}

TEST_SUITE("golden_l1") {
    TEST_CASE("Qwen KV I/O golden: l1 from state/2048 restored into Session 1, layers 3 and 39 (sparse QSA)") {
        Fixture& f = golden_fixture({1, 3, 39});
        golden_restore_case(
            f,
            "l1",
            2'048,
            {{3, Part::qsa}, {39, Part::qsa}},
            {},
            {3, 39},
            {{2'048, {{t::Shape::Chunk, 2'048, 2'560}, {t::Shape::Decode, 2'560, 2'568}}}});
    }
}

// ---- Restore exactness on LayerStack (spec § Tests 3; plan step 6, Decision 2): all 40 layers' dense stages real,
// the Engram on the production EngramStage over the Model Directory's Engram File (so the tail ids matter), Routed
// Experts zeroed, chunk 1,024.

namespace {

using ttiom::dense::LayerStack;
using ttiom::dense::Mode;
using Bits = std::vector<std::uint32_t>;
using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

// Routed Experts zeroed: combine writes [1, 1, R, 2048] fp32 TILE zeros (Qwen's width; DeepSeek's ZeroMoeHook is
// 5,120 wide).
class ZeroMoe final : public ttiom::dense::MoeHook {
public:
    void prepare(const ttiom::dense::Context& ctx) override {
        for (const int R : {ctx.decode_rows, ctx.chunk_tokens}) {
            zeros_[static_cast<std::uint32_t>(R)] = ttnn::zeros(
                ttnn::Shape({1, 1, static_cast<std::uint32_t>(R), static_cast<std::uint32_t>(t::kDim)}),
                ttnn::DataType::FLOAT32,
                ttnn::Layout::TILE,
                std::ref(ctx.device),
                tt::tt_metal::MemoryConfig{});
        }
    }
    void route(const ttiom::dense::MoeInput&) override {}
    void hot(const ttiom::dense::MoeDeviceInput&) override {}
    void cold(const ttiom::dense::MoeInput&) override {}
    void combine(const ttiom::dense::MoeDeviceInput&, ttnn::Tensor& out) override {
        ttnn::copy(zeros_.at(out.logical_shape()[-2]), out);
    }

private:
    std::map<std::uint32_t, ttnn::Tensor> zeros_;
};

std::int32_t token(int stream, std::int64_t p) {
    std::uint64_t x = (static_cast<std::uint64_t>(stream) << 32) ^ static_cast<std::uint64_t>(p);
    x = (x ^ (x >> 31)) * 0x9E3779B97F4A7C15ULL;
    return 1'000 + static_cast<std::int32_t>((x >> 17) % 100'000);
}

// The stack, its Engram hook and its policy, opened per case and closed before the next opens.
struct Stack {
    std::unique_ptr<ttiom::ModelDir> dir;
    std::unique_ptr<ttiom::engram::HashPolicy> policy;
    std::unique_ptr<ttiom::engram::EngramStage> engram;
    ZeroMoe moe;
    std::unique_ptr<LayerStack> st;
    int sessions;

    explicit Stack(int N) : sessions(N) {
        const auto t0 = Clock::now();
        dir = std::make_unique<ttiom::ModelDir>(
            ttiom::ModelDir::open(ttiom::test::require_path("TTIOM_QWEN4_MODEL_DIR"), q::model().files()));
        policy = q::model().engram_policy(*dir);
        engram = std::make_unique<ttiom::engram::EngramStage>(dir->engram(), *policy, ttiom::engram::Config{});
        const ttiom::dense::Config config{.context_length = kC, .chunk_tokens = 1'024, .sessions = N};
        st = LayerStack::open(
            device(), *dir, config, std::make_unique<q::Recipe>(*dir, config, q::Precision{}), moe, engram.get());
        std::cout << "qwen4 kv_io full: LayerStack open at " << N << " Sessions " << seconds_since(t0) << " s\n";
    }
    ~Stack() {
        st.reset();
        engram.reset();
    }

    // Session s's rows [first, first + n) of `stream`, one step; the last row's logits bits.
    Bits feed(int s, std::int64_t first, std::int64_t n, Mode mode, int stream) {
        std::vector<std::int32_t> tokens, ss;
        std::vector<std::int64_t> positions;
        std::vector<Mode> modes;
        for (std::int64_t i = 0; i < n; ++i) {
            tokens.push_back(token(stream, first + i));
            ss.push_back(s);
            positions.push_back(first + i);
            modes.push_back(mode);
        }
        const bool per_row = sessions > 1;
        st->run(ttiom::dense::Step{
            .mode = mode,
            .tokens = tokens,
            .start_pos = first,
            .logits = ttiom::dense::Logits::Last,
            .sessions = per_row ? std::span<const std::int32_t>(ss) : std::span<const std::int32_t>{},
            .positions = per_row ? std::span<const std::int64_t>(positions) : std::span<const std::int64_t>{},
            .modes = per_row ? std::span<const Mode>(modes) : std::span<const Mode>{}});
        const std::span<const float> l = st->logits();
        Bits bits(l.size());
        std::transform(l.begin(), l.end(), bits.begin(), [](float v) { return std::bit_cast<std::uint32_t>(v); });
        return bits;
    }
    // From the Session's position: a prefill to `to` (if past it), then `decodes` one-row steps; every step's logits.
    std::vector<Bits> go(int s, std::int64_t to, int decodes, int stream = 0) {
        std::vector<Bits> out;
        if (to > st->position(s)) {
            out.push_back(feed(s, st->position(s), to - st->position(s), Mode::Prefill, stream));
        }
        for (int i = 0; i < decodes; ++i) {
            out.push_back(feed(s, st->position(s), 1, Mode::Decode, stream));
        }
        return out;
    }
};

struct Snapshot {
    std::int64_t R;
    Bytes rows, point;
    std::vector<std::int32_t> tail;  // the 2 ids before R
};

Snapshot snapshot(Stack& k, int s) {
    Snapshot n{.R = k.st->position(s)};
    n.rows.resize(q::Qwen4KvPolicy(2).rows_bytes(0, n.R));
    k.st->read_rows(s, 0, n.R, n.rows);
    n.point.resize(kPoint);
    k.st->read_point(s, n.R, n.point, 0);
    n.tail = {token(0, n.R - 2), token(0, n.R - 1)};
    return n;
}

// As DeviceBackend::restore: the Engram's hash history seeded with the tail ids, then the stack's restore.
void restore_from(Stack& k, int s, const Snapshot& n, std::vector<std::int32_t> tail = {}) {
    k.st->write_rows(s, 0, n.R, n.rows);
    k.engram->seed(s, n.R, tail.empty() ? n.tail : tail);
    k.st->restore(s, n.R, n.point, 0);
}

std::vector<Bits> tail_of(const std::vector<Bits>& v, std::size_t n) {
    return {v.end() - static_cast<std::ptrdiff_t>(n), v.end()};
}

void restore_exactness(int N) {
    Stack k(N);
    for (int s = 0; s < N; ++s) {
        k.st->reset(s);
        k.engram->reset(s);
    }
    auto t0 = Clock::now();
    (void)k.go(0, 1'024, 0);
    const Snapshot E = snapshot(k, 0);
    std::vector<Bits> ref = k.go(0, 2'047, 0);  // O: odd, a tail of 3, a partial group
    const Snapshot O = snapshot(k, 0);
    k.st->restore(0, 2'047, {}, 0);  // in place at the position: the state stays
    for (Bits& b : k.go(0, 0, 4)) {  // D at 2,051, the state from gdn_step
        ref.push_back(std::move(b));
    }
    const Snapshot D = snapshot(k, 0);
    for (Bits& b : k.go(0, 3'000, 8)) {
        ref.push_back(std::move(b));
    }
    REQUIRE(ref.size() == 1 + 4 + 1 + 8);
    REQUIRE(ref.back().size() == 248'320);
    std::cout << "qwen4 kv_io full N=" << N << ": reference " << seconds_since(t0) << " s\n";

    const int target = N == 1 ? 0 : 2;
    // The target's rows and state cleared by an unrelated stream past the reference's end (3,008): each restore must
    // bring every row [0, R) and the point itself (review R1-7).
    const auto clobber = [&] {
        k.st->reset(target);
        k.engram->reset(target);
        for (const std::int64_t to : {1'024, 2'048, 3'008}) {  // steps of at most chunk_tokens
            (void)k.go(target, to, 0, 9);
        }
        (void)k.go(target, 0, 1, 9);
    };
    const auto from = [&](const Snapshot& n, std::vector<std::int32_t> tail = {}) {
        clobber();
        restore_from(k, target, n, std::move(tail));
        return k.go(target, 0, 0);
    };
    t0 = Clock::now();
    (void)from(E);
    std::vector<Bits> got = k.go(target, 2'047, 0);
    for (Bits& b : k.go(target, 0, 4)) {
        got.push_back(std::move(b));
    }
    for (Bits& b : k.go(target, 3'000, 8)) {
        got.push_back(std::move(b));
    }
    CHECK(got == ref);
    std::cout << "qwen4 kv_io full N=" << N << ": from E (R 1024) " << seconds_since(t0) << " s\n";

    t0 = Clock::now();
    (void)from(O);
    got = k.go(target, 0, 4);
    for (Bits& b : k.go(target, 3'000, 8)) {
        got.push_back(std::move(b));
    }
    CHECK(got == tail_of(ref, 13));
    std::cout << "qwen4 kv_io full N=" << N << ": from O (R 2047) " << seconds_since(t0) << " s\n";

    t0 = Clock::now();
    (void)from(D);
    got = k.go(target, 3'000, 8);
    CHECK(got == tail_of(ref, 9));
    std::cout << "qwen4 kv_io full N=" << N << ": from D (R 2051) " << seconds_since(t0) << " s\n";

    t0 = Clock::now();
    (void)from(O, {token(5, 1), token(5, 2)});
    got = k.go(target, 0, 4);
    CHECK(got != std::vector<Bits>(ref.begin() + 1, ref.begin() + 5));
    std::cout << "qwen4 kv_io full N=" << N << ": from O, other tail ids (differ) " << seconds_since(t0) << " s\n";
}

}  // namespace

TEST_SUITE("full") {
    TEST_CASE(
        "Qwen KV I/O on LayerStack, 1 Session: restored from E, O and D continues bitwise; other tail ids differ") {
        restore_exactness(1);
    }

    TEST_CASE("Qwen KV I/O on LayerStack, 4 Sessions: Session 2 restored from E, O and D continues bitwise") {
        restore_exactness(4);
    }

    TEST_CASE("Qwen KV I/O, 1 Session (bf16): rows and a point read back bitwise; pooled-key slices") {
        Fixture& f = copy_fixture(1, "bf16");
        CHECK(state(f).kv_io().format() == 3);
        bytes_case(f, 0, 31);
        slice_order_case(f, 0);
    }
}

// ---- Rates (spec § Tests 5): no stage runs, 1 Session, C 131,072.

TEST_SUITE("rates") {
    TEST_CASE("Qwen KV I/O rates: rows [0, 131,072) and a point, read and written") {
        Fixture& f = Fixture::get(FixtureOptions{
            .layers = {1, 3}, .precision = q::Precision{}, .engram = true, .sessions = 1, .context_length = 131'072});
        q::SessionState& st = state(f);
        const auto p = policy(f);
        Bytes r = random_bytes(p.rows_bytes(0, 131'072), 41), pt = random_bytes(kPoint, 42);
        Bytes back(r.size()), pback(kPoint);
        const auto rate = [](const char* what, std::size_t bytes, const std::function<void()>& call) {
            const auto t0 = Clock::now();
            call();
            const double s = seconds_since(t0);
            std::cout << "qwen4 kv_io rates: " << what << " " << bytes << " B in " << s * 1e3 << " ms, "
                      << static_cast<double>(bytes) / s / 1e9 << " GB/s\n";
        };
        rate("write_rows [0, 131072)", r.size(), [&] { st.write_rows(0, 0, 131'072, r); });
        rate("read_rows [0, 131072)", r.size(), [&] { st.read_rows(0, 0, 131'072, back); });
        rate("restore (write the point)", kPoint, [&] { st.restore(0, 131'072, 0, pt, 0); });
        rate("read_point", kPoint, [&] { st.read_point(0, 131'072, pback, 0); });
        CHECK((back == r));
        CHECK((pback == pt));
    }
}
