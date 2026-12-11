// SPDX-License-Identifier: Apache-2.0
//
// TESTKIT on the committed golden-tiny fixture (test/data/qwen4/golden-tiny). Expected values come from direct
// RefDump reads of its files, the JSON parsed here, equalities in the data and hand-set numbers, never from the kit.

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "qwen4/bounds.hpp"
#include "qwen4/ceiling_report.hpp"
#include "qwen4/golden.hpp"
#include "qwen4/layer_kind.hpp"
#include "qwen4/selection.hpp"
#include "ref_dump.hpp"
#include "testkit_checks.hpp"

using namespace ttiom::test::qwen4;
using ttiom::test::RefDump;
namespace dense = ttiom::test::dense;

namespace {

const std::filesystem::path kRoot = TTIOM_QWEN4_GOLDEN_TINY;
const std::filesystem::path kSet = kRoot / "model" / "tiny";

const Golden& tiny() {
    static const Golden g = Golden::open("tiny", kRoot);
    return g;
}

nlohmann::json json_file(const std::filesystem::path& path) {
    std::ifstream in(path);
    return nlohmann::json::parse(in);
}

const nlohmann::json& manifest() {
    static const nlohmann::json j = json_file(kSet / "manifest.json");
    return j;
}

std::string layer_file(int layer) {
    if (layer == kTop) {
        return "top.safetensors";
    }
    char buf[32];
    std::snprintf(buf, sizeof buf, "L%02d.safetensors", layer);
    return buf;
}

RefDump prefill_file(int layer) { return RefDump::open(kSet / "prefill" / layer_file(layer)); }

RefDump decode_file(int step, int layer) {
    char sub[8];
    std::snprintf(sub, sizeof sub, "%02d", step);
    return RefDump::open(kSet / "decode" / sub / layer_file(layer));
}

const CeilingReport& report() {
    static const CeilingReport r = CeilingReport::open("tiny", kRoot);
    return r;
}

const nlohmann::json& report_json() {
    static const nlohmann::json j = json_file(kRoot / "reports" / "ceiling" / "tiny.json");
    return j;
}

// report_json()'s modes.<mode>.points.<phase>.<layer>.<point>
const nlohmann::json& entry(const char* mode, const char* phase, const char* layer, const char* point) {
    return report_json().at("modes").at(mode).at("points").at(phase).at(layer).at(point);
}

std::vector<std::uint32_t> bits(std::span<const float> v) {
    std::vector<std::uint32_t> out;
    for (float x : v) {
        out.push_back(std::bit_cast<std::uint32_t>(x));
    }
    return out;
}

// A point's rows from position `from` to the set's end, stitched by hand: the prefill file's rows (it starts at
// `from`), then row 0 of each decode step.
std::vector<std::uint32_t> stitched_bits(int layer, const std::string& point) {
    std::vector<std::uint32_t> out = bits(prefill_file(layer).data<float>(point));
    for (int k = 0; k < 3; ++k) {
        const auto d = bits(decode_file(k, layer).data<float>(point));
        out.insert(out.end(), d.begin(), d.end());
    }
    return out;
}

std::string message_of(auto&& f) {
    try {
        f();
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    return "(no exception)";
}

}  // namespace

TEST_SUITE("golden") {
    TEST_CASE("rows by absolute position equal the files' rows bitwise, across prefill and decode") {
        CHECK(bits(tiny().rows(0, "in", 0, 51).data) == stitched_bits(0, "in"));
        CHECK(tiny().rows(0, "in", 0, 51).shape == std::vector<std::int64_t>{51, 256});
        // first_pos.gdn.core = 40: prefill rows 0..7 are positions 40..47
        CHECK(prefill_file(1).metadata("first_pos.gdn.core") == "40");
        const auto core = tiny().rows(1, "gdn.core", 40, 11);
        CHECK(core.shape == std::vector<std::int64_t>{11, 4, 8});
        CHECK(bits(core.data) == stitched_bits(1, "gdn.core"));
        CHECK(
            bits(tiny().rows(1, "gdn.core", 45, 1).data) ==
            bits(prefill_file(1).data<float>("gdn.core").subspan(5 * 32, 32)));
        // I32 indexer.topk from 40, as int64
        std::vector<std::int64_t> topk;
        const RefDump l3 = prefill_file(3);
        for (std::int32_t x : l3.data<std::int32_t>("indexer.topk")) {
            topk.push_back(x);
        }
        for (int k = 0; k < 3; ++k) {
            const RefDump step = decode_file(k, 3);
            for (std::int32_t x : step.data<std::int32_t>("indexer.topk")) {
                topk.push_back(x);
            }
        }
        CHECK(tiny().index_rows(3, "indexer.topk", 40, 11).data == topk);
        // I64 top ids
        const RefDump top = prefill_file(kTop);
        const auto top_ids = top.data<std::int64_t>("ids");
        const std::vector<std::int64_t> ids(top_ids.begin(), top_ids.end());
        CHECK(tiny().index_rows(kTop, "ids", 0, 48).data == ids);
        CHECK(
            tiny().index_rows(kTop, "ids", 49, 1).data ==
            std::vector<std::int64_t>{decode_file(1, kTop).data<std::int64_t>("ids")[0]});
    }

    TEST_CASE("out of layer L is in of layer L + 1") {
        for (int layer = 0; layer < 3; ++layer) {
            CAPTURE(layer);
            CHECK(bits(tiny().rows(layer, "out", 0, 51).data) == bits(tiny().rows(layer + 1, "in", 0, 51).data));
        }
    }

    TEST_CASE("holds") {
        CHECK(tiny().holds(0, "in", 0, 51));
        CHECK_FALSE(tiny().holds(0, "in", 0, 52));
        CHECK_FALSE(tiny().holds(0, "in", -1, 2));
        CHECK(tiny().holds(1, "gdn.core", 40, 11));
        CHECK_FALSE(tiny().holds(1, "gdn.core", 39, 2));
        CHECK_FALSE(tiny().holds(0, "gdn.core", 48, 1));
        CHECK_FALSE(tiny().holds(0, "qsa.k", 0, 1));
        CHECK(tiny().holds(3, "qsa.k", 0, 51));
        CHECK(tiny().holds(kTop, "logits", 0, 51));
    }

    TEST_CASE("tokens, calls, state_at and points match ids.json and the manifest") {
        const auto ids = json_file(kSet / "ids.json");
        auto want = ids.at("prompt").get<std::vector<std::int32_t>>();
        const auto decode = ids.at("decode").get<std::vector<std::int32_t>>();
        want.insert(want.end(), decode.begin(), decode.begin() + 3);
        CHECK(tiny().set() == "tiny");
        CHECK(tiny().n_tokens() == 48);
        CHECK(tiny().n_decode() == 3);
        CHECK(tiny().end() == 51);
        CHECK(tiny().tokens() == want);
        std::vector<std::pair<std::int64_t, std::int64_t>> calls;
        for (const auto& c : manifest().at("calls")) {
            calls.emplace_back(c.at(0).get<std::int64_t>(), c.at(1).get<std::int64_t>());
        }
        CHECK(tiny().calls() == calls);
        CHECK(tiny().state_at() == manifest().at("state_at").get<std::vector<std::int64_t>>());
        for (const char* phase : {"prefill", "decode"}) {
            for (const auto& [layer, points] : manifest().at("select").at(phase).items()) {
                std::vector<std::string> want_points;
                for (const auto& [p, first_pos] : points.items()) {
                    want_points.push_back(p);
                }
                const int l = layer == "top" ? kTop : std::stoi(layer.substr(1));
                CHECK(tiny().points(l, std::string(phase) == "decode") == want_points);
            }
        }
        CHECK(tiny().points(4, false).empty());
    }

    TEST_CASE("errors name the set, file, layer and point") {
        const std::string missing = message_of([] { tiny().rows(0, "gdn.nope", 3, 1); });
        CHECK(missing.find("tiny prefill L0 gdn.nope position 3") != std::string::npos);
        CHECK(missing.find((kSet / "prefill" / "L00.safetensors").string()) != std::string::npos);
        const std::string outside = message_of([] { tiny().rows(2, "out", 50, 2); });
        CHECK(outside.find("tiny decode/03 L2 out position 51") != std::string::npos);
        CHECK(outside.find("outside") != std::string::npos);
        CHECK(outside.find("L02.safetensors") != std::string::npos);
        const std::string before = message_of([] { tiny().rows(1, "gdn.core", 39, 1); });
        CHECK(before.find("tiny prefill L1 gdn.core position 39: not held") != std::string::npos);
        CHECK(before.find("L01.safetensors") != std::string::npos);
        const std::string state = message_of([] { tiny().state(16, 0, "engram.conv"); });
        CHECK(state.find("tiny state/00016 L0 engram.conv") != std::string::npos);
        CHECK(state.find((kSet / "state" / "00016" / "L00.safetensors").string()) != std::string::npos);
        CHECK(message_of([] {
                  tiny().state(17, 0, "gdn.conv");
              }).find("tiny state/00017 L0 gdn.conv") != std::string::npos);
        CHECK(message_of([] { tiny().kv(3, "qsa.q", 0, 1); }).find("tiny prefill L3 qsa.q") != std::string::npos);
        CHECK(message_of([] { tiny().index_rows(0, "in", 0, 1); }).find("not I32 or I64") != std::string::npos);
        CHECK(message_of([] { Golden::open("nope", kRoot); }).find("no golden set nope") != std::string::npos);
    }

    TEST_CASE("golden_listed: SHA256SUMS lists the set's manifest.json") {
        CHECK(golden_listed(kRoot, "tiny"));
        CHECK_FALSE(golden_listed(kRoot, "l1"));
        CHECK_FALSE(golden_listed(kRoot, "tin"));
        CHECK_FALSE(golden_listed(kRoot / "absent", "tiny"));
        CHECK_FALSE(golden_listed(kRoot / "model", "tiny"));
    }

    TEST_CASE("state and state_index return every state point at every R") {
        int checked = 0;
        for (const auto& [point, layout] : manifest().at("cache_layout").items()) {
            if (point == "kv" || point == "from_R") {
                continue;
            }
            for (int layer : layout.at("layers").get<std::vector<int>>()) {
                for (std::int64_t R : tiny().state_at()) {
                    CAPTURE(point);
                    CAPTURE(layer);
                    CAPTURE(R);
                    char sub[8];
                    std::snprintf(sub, sizeof sub, "%05lld", static_cast<long long>(R));
                    const auto f = RefDump::open(kSet / "state" / sub / layer_file(layer));
                    if (layout.at("dtype") == "I64") {
                        const auto t = tiny().state_index(R, layer, point);
                        CHECK(t.shape == f.shape(point));
                        const auto d = f.data<std::int64_t>(point);
                        CHECK(t.data == std::vector<std::int64_t>(d.begin(), d.end()));
                    } else {
                        const auto t = tiny().state(R, layer, point);
                        CHECK(t.shape == f.shape(point));
                        CHECK(bits(t.data) == bits(f.data<float>(point)));
                    }
                    ++checked;
                }
            }
        }
        // gdn.conv, gdn.state at 3 layers, engram.conv, engram.history, indexer.keys, indexer.tail at 1; 3 R each
        CHECK(checked == (2 * 3 + 4) * 3);
    }

    TEST_CASE("kv rows [0, R) are the stitched qsa.k and qsa.v rows") {
        for (const char* point : {"qsa.k", "qsa.v"}) {
            const auto all = stitched_bits(3, point);  // positions 0..50, 32 values each
            for (std::int64_t R : tiny().state_at()) {
                CAPTURE(point);
                CAPTURE(R);
                const auto kv = tiny().kv(3, point, 0, R);
                CHECK(kv.shape == std::vector<std::int64_t>{R, 2, 16});
                CHECK(bits(kv.data) == std::vector<std::uint32_t>(all.begin(), all.begin() + R * 32));
            }
        }
    }

    TEST_CASE("router_probs is a float64 softmax of router.logits") {
        for (int layer = 0; layer < 4; ++layer) {
            const auto probs = tiny().router_probs(layer, 0, 51);
            const auto logits = tiny().rows(layer, "router.logits", 0, 51);
            REQUIRE(probs.shape == logits.shape);
            for (std::int64_t r = 0; r < logits.rows(); ++r) {
                const auto row = logits.row(r);
                double sum = 0;
                for (float x : row) {
                    sum += std::exp(static_cast<double>(x));
                }
                for (std::size_t i = 0; i < row.size(); ++i) {
                    const double want = std::exp(static_cast<double>(row[i])) / sum;
                    CHECK(probs.row(r)[i] == doctest::Approx(want).epsilon(1e-6).scale(0));
                }
            }
        }
    }
}

TEST_SUITE("ceiling_report") {
    TEST_CASE("spec and mode names") {
        CHECK(report().spec() == "bf16");
        CHECK(report().set() == "tiny");
        CHECK(name(Mode::PerLayer) == "per-layer");
        CHECK(name(Mode::Free) == "free");
        CHECK_THROWS_AS(CeilingReport::open("nope", kRoot), std::runtime_error);
    }

    TEST_CASE("float points in each mode, at the prefill and a decode step") {
        for (auto [mode, key] : {std::pair{Mode::PerLayer, "per-layer"}, std::pair{Mode::Free, "free"}}) {
            CAPTURE(key);
            const auto out = report().point(mode, std::nullopt, 2, "out");
            REQUIRE(out);
            CHECK(out->rel_l2 == entry(key, "prefill", "2", "out").at("rel_l2").get<double>());
            CHECK(out->max_abs == entry(key, "prefill", "2", "out").at("max_abs").get<double>());
            const auto core = report().point(mode, 1, 1, "gdn.core");
            REQUIRE(core);
            CHECK(core->rel_l2 == entry(key, "decode/01", "1", "gdn.core").at("rel_l2").get<double>());
            const auto fx = report().point(mode, std::nullopt, kTop, "final.x");
            REQUIRE(fx);
            CHECK(fx->rel_l2 == entry(key, "prefill", "top", "final.x").at("rel_l2").get<double>());
        }
        // in is compared in free only; a set point is not a float point; absent entries
        CHECK_FALSE(report().point(Mode::PerLayer, std::nullopt, 0, "in"));
        CHECK(report().point(Mode::Free, std::nullopt, 0, "in"));
        CHECK_FALSE(report().point(Mode::PerLayer, std::nullopt, 0, "router.picks"));
        CHECK_FALSE(report().point(Mode::PerLayer, std::nullopt, 0, "gdn.core"));
        CHECK_FALSE(report().point(Mode::PerLayer, 7, 0, "out"));
    }

    TEST_CASE("decode_max is the step with the largest rel_l2") {
        for (const char* point : {"out", "mid", "qsa.k", "router.logits"}) {
            for (auto [mode, key] : {std::pair{Mode::PerLayer, "per-layer"}, std::pair{Mode::Free, "free"}}) {
                CAPTURE(point);
                CAPTURE(key);
                double worst = -1, worst_abs = 0;
                for (const char* phase : {"decode/00", "decode/01", "decode/02"}) {
                    const double v = entry(key, phase, "3", point).at("rel_l2").get<double>();
                    if (v > worst) {
                        worst = v;
                        worst_abs = entry(key, phase, "3", point).at("max_abs").get<double>();
                    }
                }
                const auto got = report().decode_max(mode, 3, point);
                REQUIRE(got);
                CHECK(got->rel_l2 == worst);
                CHECK(got->max_abs == worst_abs);
            }
        }
        CHECK_FALSE(report().decode_max(Mode::PerLayer, 0, "qsa.k"));
    }

    TEST_CASE("sets of router.picks and indexer.topk") {
        for (auto [mode, key] : {std::pair{Mode::PerLayer, "per-layer"}, std::pair{Mode::Free, "free"}}) {
            for (auto [layer, lkey, point] :
                 {std::tuple{0, "0", "router.picks"},
                  std::tuple{3, "3", "indexer.topk"},
                  std::tuple{1, "1", "router.picks"}}) {
                CAPTURE(key);
                CAPTURE(point);
                const auto& e = entry(key, "prefill", lkey, point);
                const auto s = report().sets(mode, std::nullopt, layer, point);
                REQUIRE(s);
                CHECK(s->rows == e.at("rows").get<std::int64_t>());
                CHECK(s->unequal == e.at("unequal").get<std::int64_t>());
                CHECK(s->untied == e.at("untied").get<std::int64_t>());
                CHECK(s->gap == e.at("gap").get<double>());
                double worst = -1;
                std::int64_t worst_rows = -1;
                for (const char* phase : {"decode/00", "decode/01", "decode/02"}) {
                    const auto& d = entry(key, phase, lkey, point);
                    const double f =
                        static_cast<double>(d.at("untied").get<std::int64_t>()) / d.at("rows").get<double>();
                    if (f > worst) {
                        worst = f;
                        worst_rows = d.at("rows").get<std::int64_t>();
                    }
                }
                const auto dm = report().sets_decode_max(mode, layer, point);
                REQUIRE(dm);
                CHECK(dm->rows == worst_rows);
                CHECK(static_cast<double>(dm->untied) / static_cast<double>(dm->rows) == worst);
            }
        }
        // the fixture's own numbers: free L3's indexer.topk has 2 untied prefill rows
        CHECK(report().sets(Mode::Free, std::nullopt, 3, "indexer.topk")->untied == 2);
        CHECK_FALSE(report().sets(Mode::PerLayer, std::nullopt, 0, "out"));
        CHECK_FALSE(report().sets(Mode::PerLayer, std::nullopt, 0, "indexer.topk"));
    }

    TEST_CASE("logits for both modes and phases") {
        for (auto [mode, key] : {std::pair{Mode::PerLayer, "per-layer"}, std::pair{Mode::Free, "free"}}) {
            for (auto [phase, pkey] : {std::pair{Phase::Prefill, "prefill"}, std::pair{Phase::Decode, "decode"}}) {
                CAPTURE(key);
                CAPTURE(pkey);
                const auto& e = report_json().at("modes").at(key).at("logits").at(pkey);
                const auto got = report().logits(mode, phase);
                REQUIRE(got);
                CHECK(got->positions == e.at("positions").get<std::vector<std::int64_t>>());
                CHECK(got->margin == e.at("margin").get<std::vector<double>>());
                CHECK(got->mean_kl == e.at("mean_kl").get<double>());
                CHECK(got->max_kl == e.at("max_kl").get<double>());
                CHECK(got->top1 == e.at("top1_agreement").get<double>());
                CHECK(got->confident == e.at("confident").get<std::int64_t>());
                if (e.at("confident_top1_agreement").is_string()) {
                    CHECK(e.at("confident_top1_agreement") == "nan");
                    CHECK(got->confident == 0);
                    CHECK(std::isnan(got->confident_top1));
                } else {
                    CHECK(got->confident_top1 == e.at("confident_top1_agreement").get<double>());
                }
            }
        }
        CHECK(report().logits(Mode::Free, Phase::Decode)->positions == std::vector<std::int64_t>{48, 49, 50});
        CHECK(std::isnan(report().logits(Mode::Free, Phase::Decode)->confident_top1));
    }
}

namespace {

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

// Hand-set logits: n positions 100.., margins alternating 2 and 0.5 nats (so n / 2 rounded up confident).
CeilingLogits logits_c(int n, double mean_kl, std::int64_t confident, double confident_top1) {
    CeilingLogits c{{}, {}, mean_kl, mean_kl, 1.0, confident, confident_top1};
    for (int i = 0; i < n; ++i) {
        c.positions.push_back(100 + i);
        c.margin.push_back(i % 2 == 0 ? 2.0 : 0.5);
    }
    return c;
}

}  // namespace

TEST_SUITE("bounds") {
    TEST_CASE("per-layer float points: max(8.8e-2, 4c) for out and mid, max(5e-2, 4c) otherwise") {
        for (const char* point : {"out", "mid"}) {
            CHECK(*point_bound(point, 1e-2) == 8.8e-2);
            CHECK(*point_bound(point, 3e-2) == doctest::Approx(1.2e-1));
            CHECK(*point_bound(point, 0) == 8.8e-2);
        }
        for (const char* point : {"attn.y", "gdn.core", "qsa.k", "router.logits", "final.x", "in"}) {
            CHECK(*point_bound(point, 1e-2) == 5e-2);
            CHECK(*point_bound(point, 2e-2) == doctest::Approx(8e-2));
        }
        CHECK_FALSE(point_bound("routed.out", 1e-2));
        CHECK_FALSE(point_bound("ffn.y", 1e-2));
        CHECK(std::isnan(*point_bound("out", kNan)));
        CHECK(std::isnan(*point_bound("attn.y", kNan)));
        CHECK(*point_bound("out", kInf) == kInf);
    }

    TEST_CASE("untied rows: max(1 %, 2c)") {
        CHECK(untied_bound(dense::SetStats{100, 3, 0, 0}) == 0.01);
        CHECK(untied_bound(dense::SetStats{1000, 9, 4, 0.1}) == 0.01);
        CHECK(untied_bound(dense::SetStats{100, 5, 3, 0.1}) == doctest::Approx(0.06));
        CHECK(untied_bound(dense::SetStats{0, 0, 0, 0}) == 0.01);
    }

    TEST_CASE("chained: mean KL max(0.05, 2c) over all positions, top-1 max(15 %, 2c) on the confident ones") {
        const auto low = chained_bound(logits_c(10, 0.01, 5, 0.95));
        CHECK(low.mean_kl == 0.05);
        CHECK(low.top1_disagreement == 0.15);
        CHECK(low.top1_positions == std::vector<std::int64_t>{100, 102, 104, 106, 108});
        const auto high = chained_bound(logits_c(10, 0.1, 5, 0.8));
        CHECK(high.mean_kl == doctest::Approx(0.2));
        CHECK(high.top1_disagreement == doctest::Approx(0.4));
        // no confident position: the floor alone, though confident_top1 is NaN
        const auto none = chained_bound(logits_c(3, 0.01, 0, kNan));
        CHECK(none.top1_disagreement == 0.15);
        CHECK(chained_bound(logits_c(0, 0.01, 0, kNan)).top1_positions.empty());
        CHECK(std::isnan(chained_bound(logits_c(4, kNan, 2, 0.9)).mean_kl));
        CHECK(std::isnan(chained_bound(logits_c(4, 0.01, 2, kNan)).top1_disagreement));
    }

    TEST_CASE("the report overloads apply the bounds to the tiny report's c") {
        const char* pl = "per-layer";
        auto worst = [&](const char* layer, const char* point) {
            double w = -1;
            for (const char* phase : {"decode/00", "decode/01", "decode/02"}) {
                w = std::max(w, entry(pl, phase, layer, point).at("rel_l2").get<double>());
            }
            return w;
        };
        for (auto [layer, lkey, point] :
             {std::tuple{2, "2", "out"}, std::tuple{3, "3", "qsa.attn"}, std::tuple{1, "1", "engram.out"}}) {
            CAPTURE(point);
            CHECK(
                *point_bound(report(), Phase::Prefill, layer, point) ==
                *point_bound(point, entry(pl, "prefill", lkey, point).at("rel_l2").get<double>()));
            CHECK(*point_bound(report(), Phase::Decode, layer, point) == *point_bound(point, worst(lkey, point)));
        }
        CHECK_FALSE(point_bound(report(), Phase::Prefill, 0, "routed.out"));
        CHECK_FALSE(point_bound(report(), Phase::Decode, 9, "ffn.y"));
        const auto& picks = entry(pl, "prefill", "3", "indexer.topk");
        CHECK(
            untied_bound(report(), Phase::Prefill, 3, "indexer.topk") ==
            untied_bound(
                dense::SetStats{picks.at("rows").get<std::int64_t>(), 0, picks.at("untied").get<std::int64_t>(), 0}));
        CHECK(untied_bound(report(), Phase::Decode, 0, "router.picks") == 0.01);
        for (auto [phase, pkey] : {std::pair{Phase::Prefill, "prefill"}, std::pair{Phase::Decode, "decode"}}) {
            CAPTURE(pkey);
            const auto& e = report_json().at("modes").at("free").at("logits").at(pkey);
            const auto b = chained_bound(report(), phase);
            CHECK(b.mean_kl == std::max(0.05, 2 * e.at("mean_kl").get<double>()));
            CHECK(static_cast<std::int64_t>(b.top1_positions.size()) == e.at("confident").get<std::int64_t>());
            if (e.at("confident").get<std::int64_t>() == 0) {
                CHECK(b.top1_disagreement == 0.15);
            } else {
                CHECK(b.top1_disagreement == std::max(0.15, 2 * (1 - e.at("confident_top1_agreement").get<double>())));
            }
        }
    }

    TEST_CASE("a missing c throws naming the set, mode, phase, layer and point") {
        CHECK(message_of([] {
                  point_bound(report(), Phase::Prefill, 0, "gdn.core");
              }) == "ceiling report tiny per-layer prefill L0 gdn.core: no c for the bound");
        CHECK(message_of([] {
                  point_bound(report(), Phase::Decode, 0, "in");
              }) == "ceiling report tiny per-layer decode L0 in: no c for the bound");
        CHECK(message_of([] {
                  untied_bound(report(), Phase::Decode, 0, "indexer.topk");
              }) == "ceiling report tiny per-layer decode L0 indexer.topk: no c for the bound");
    }

    TEST_CASE("report_line") {
        const dense::Metrics m{1.5e-2, 0.25, 0.999876, true};
        CHECK(
            report_line("s1 L3 out", m, CeilingPoint{3e-3, 0.0625}, 8.8e-2) ==
            "s1 L3 out: rel_l2 1.500e-02 max_abs 2.500e-01 pcc 0.999876 | ceiling rel_l2 3.000e-03 max_abs "
            "6.250e-02 | bound 8.800e-02");
        CHECK(
            report_line("s1 L3 ffn.y", m, CeilingPoint{3e-3, 0.0625}, std::nullopt) ==
            "s1 L3 ffn.y: rel_l2 1.500e-02 max_abs 2.500e-01 pcc 0.999876 | ceiling rel_l2 3.000e-03 max_abs "
            "6.250e-02 | reported only");
        CHECK(
            report_line("x", m, std::nullopt, 5e-2) ==
            "x: rel_l2 1.500e-02 max_abs 2.500e-01 pcc 0.999876 | ceiling — | bound 5.000e-02");
    }
}

namespace {

std::vector<int> range(int n) {
    std::vector<int> out;
    for (int i = 0; i < n; ++i) {
        out.push_back(i);
    }
    return out;
}

// [(shape, begin, end)] of a schedule
using Segs = std::vector<std::tuple<Shape, std::int64_t, std::int64_t>>;
Segs segs(const Schedule& s) {
    Segs out;
    for (const Segment& g : s.segments) {
        out.emplace_back(g.shape, g.begin, g.end);
    }
    return out;
}

const Segs kS1Chunk{{Shape::Chunk, 0, 96}, {Shape::Decode, 96, 104}};
const Segs kS1Parts{{Shape::Rows32, 0, 64}, {Shape::Score16, 64, 96}, {Shape::Decode, 96, 104}};

}  // namespace

TEST_SUITE("selection") {
    TEST_CASE("qwen4-fast and qwen4-full hold the runs, layers and labels of the spec's table") {
        const Selection& fast = selection("qwen4-fast");
        CHECK(&fast == &qwen4_fast());
        CHECK(fast.label == "device");
        REQUIRE(fast.runs.size() == 2);
        CHECK(fast.runs[0].set == "s1");
        CHECK(fast.runs[0].mode == Mode::PerLayer);
        CHECK(fast.runs[0].layers == std::vector<int>{0, 1, 2, 3, 39});
        REQUIRE(fast.runs[0].schedules.size() == 2);
        CHECK(fast.runs[0].schedules[0].from_state == 0);
        CHECK(segs(fast.runs[0].schedules[0]) == kS1Chunk);
        CHECK(segs(fast.runs[0].schedules[1]) == kS1Parts);
        CHECK(fast.runs[1].set == "l1");
        CHECK(fast.runs[1].mode == Mode::PerLayer);
        CHECK(fast.runs[1].layers == std::vector<int>{3, 39});
        REQUIRE(fast.runs[1].schedules.size() == 1);
        CHECK(fast.runs[1].schedules[0].from_state == 2048);
        CHECK(segs(fast.runs[1].schedules[0]) == Segs{{Shape::Chunk, 2048, 2560}, {Shape::Decode, 2560, 2568}});

        const Selection& full = selection("qwen4-full");
        CHECK(&full == &qwen4_full());
        CHECK(full.label == "model");
        REQUIRE(full.runs.size() == 5);
        const std::vector<int> qsa{3, 7, 11, 15, 19, 23, 27, 31, 35, 39};
        CHECK(full.runs[0].set == "s1");
        CHECK(full.runs[0].mode == Mode::PerLayer);
        CHECK(full.runs[0].layers == range(40));
        REQUIRE(full.runs[0].schedules.size() == 2);
        CHECK(segs(full.runs[0].schedules[0]) == kS1Chunk);
        CHECK(segs(full.runs[0].schedules[1]) == kS1Parts);
        CHECK(full.runs[1].set == "l1");
        CHECK(full.runs[1].mode == Mode::PerLayer);
        CHECK(full.runs[1].layers == qsa);
        CHECK(full.runs[1].schedules.size() == 1);
        CHECK(full.runs[1].schedules[0].from_state == 2048);
        CHECK(segs(full.runs[1].schedules[0]) == Segs{{Shape::Chunk, 2048, 2560}, {Shape::Decode, 2560, 2568}});
        CHECK(full.runs[2].set == "l1");
        CHECK(full.runs[2].mode == Mode::PerLayer);
        CHECK(full.runs[2].layers == range(40));
        CHECK(full.runs[2].schedules.size() == 1);
        CHECK(full.runs[2].schedules[0].from_state == 2496);
        CHECK(segs(full.runs[2].schedules[0]) == Segs{{Shape::Chunk, 2496, 2560}, {Shape::Decode, 2560, 2568}});
        for (std::size_t i : {3, 4}) {
            CHECK(full.runs[i].mode == Mode::Free);
            CHECK(full.runs[i].layers == range(40));
            REQUIRE(full.runs[i].schedules.size() == 1);
            CHECK(full.runs[i].schedules[0].from_state == 0);
        }
        CHECK(full.runs[3].set == "s1");
        CHECK(segs(full.runs[3].schedules[0]) == kS1Chunk);
        CHECK(full.runs[4].set == "l1");
        CHECK(segs(full.runs[4].schedules[0]) == Segs{{Shape::Chunk, 0, 2560}, {Shape::Decode, 2560, 2568}});
        CHECK_THROWS_AS(selection("x"), std::runtime_error);
    }

    TEST_CASE("every schedule is contiguous from from_state to its set's end") {
        for (const Selection* sel : {&qwen4_fast(), &qwen4_full()}) {
            for (const Run& run : sel->runs) {
                const std::int64_t end = run.set == "s1" ? 104 : 2568;
                for (const Schedule& s : run.schedules) {
                    CAPTURE(sel->name);
                    CAPTURE(run.set);
                    REQUIRE_FALSE(s.segments.empty());
                    CHECK(s.segments.front().begin == s.from_state);
                    CHECK(s.segments.back().end == end);
                    for (std::size_t i = 0; i < s.segments.size(); ++i) {
                        CHECK(s.segments[i].begin < s.segments[i].end);
                        if (i > 0) {
                            CHECK(s.segments[i].begin == s.segments[i - 1].end);
                        }
                    }
                }
            }
        }
    }

    TEST_CASE("steps and shape_at") {
        const auto steps = qwen4_fast().runs[1].schedules[0].steps(2048);
        REQUIRE(steps.size() == 9);
        CHECK(steps[0].shape == Shape::Chunk);
        CHECK(steps[0].start == 2048);
        CHECK(steps[0].rows == 512);
        for (std::size_t i = 1; i < 9; ++i) {
            CHECK(steps[i].shape == Shape::Decode);
            CHECK(steps[i].start == 2559 + static_cast<std::int64_t>(i));
            CHECK(steps[i].rows == 1);
        }
        const auto parts = qwen4_fast().runs[0].schedules[1].steps();
        REQUIRE(parts.size() == 2 + 2 + 8);
        CHECK(parts[1].start == 32);
        CHECK(parts[2].shape == Shape::Score16);
        CHECK(parts[3].start == 80);
        const Schedule& from = qwen4_fast().runs[1].schedules[0];
        CHECK(from.shape_at(2048) == Shape::Chunk);
        CHECK(from.shape_at(2567) == Shape::Decode);
        CHECK_THROWS_AS(from.shape_at(2047), std::out_of_range);
        CHECK_THROWS_AS(from.shape_at(2568), std::out_of_range);
        CHECK_THROWS_AS(from.steps(0), std::invalid_argument);
    }
}

TEST_SUITE("checks") {
    TEST_CASE("the golden test's checks pass on tiny: a per-layer and a free run, sparse indexer.topk") {
        const Run per_layer{
            "tiny",
            Mode::PerLayer,
            {0, 1, 2, 3},
            {{0, {{Shape::Chunk, 0, 48}, {Shape::Decode, 48, 51}}},
             {16, {{Shape::Rows32, 16, 48}, {Shape::Decode, 48, 51}}}}};
        checks::check_run(tiny(), report(), per_layer);
        const Run free{"tiny", Mode::Free, {0, 1, 2, 3}, {{0, {{Shape::Chunk, 0, 48}, {Shape::Decode, 48, 51}}}}};
        checks::check_run(tiny(), report(), free);
        // the tiny config's budget 16 (4 blocks of 4): sparse past position 19; the set holds L3's rows from 40
        checks::check_sparse_topk(tiny(), 3, 40, 16, 4);
    }

    TEST_CASE("compared_points leaves out the fed in and engram.ids") {
        const auto l1 = checks::compared_points(tiny(), 1, false);
        CHECK(std::find(l1.begin(), l1.end(), "in") == l1.end());
        CHECK(std::find(l1.begin(), l1.end(), "engram.ids") == l1.end());
        CHECK(std::find(l1.begin(), l1.end(), "engram.out") != l1.end());
        CHECK(l1.size() == tiny().points(1, false).size() - 2);
    }
}

TEST_SUITE("layer_kind") {
    TEST_CASE("segment_profile's kinds: gdn and qsa by layer_types, +engram on the Engram layer") {
        // Qwen4-35B-A3B's lists (config.json): full_attention at every fourth layer from 3, ple_layer_ids [2].
        std::vector<int> qsa;
        for (int L = 3; L < 40; L += 4) {
            qsa.push_back(L);
        }
        const std::vector<int> engram = {1};
        std::vector<std::string> kinds;
        for (int L = 0; L < 40; ++L) {
            kinds.push_back(ttiom::test::qwen4::layer_kind(L, qsa, engram));
        }
        CHECK(kinds[0] == "gdn");
        CHECK(kinds[1] == "gdn+engram");
        CHECK(kinds[2] == "gdn");
        CHECK(kinds[3] == "qsa");
        CHECK(kinds[39] == "qsa");
        CHECK(std::count(kinds.begin(), kinds.end(), "qsa") == 10);
        CHECK(std::count(kinds.begin(), kinds.end(), "gdn") == 29);
        CHECK(std::string(ttiom::test::qwen4::kProfileSegments) == "layers=0,1,3");
    }
}
