// SPDX-License-Identifier: Apache-2.0

// RUNTIME/ENGINE: the engine on Qwen's Model Directory. engine: build/ttiom through Subprocess (test/engine's
// spawn_engine), one 32-token greedy request at Qwen's defaults; the protocol, the startup lines and a decode step's
// transfer counts. engine_repro: ttiom-eval repro's method in process (support/engine_run.hpp; build/ttiom emits no
// logits): Reproducible Mode, two generates on engine A and one on a fresh engine B, the ids and the 16 fixed ids'
// score logits bitwise equal. engine_bfp8: build/ttiom at host.form bfp8_b (QWEN-RUNS/8BIT). Run: see the entries'
// registrations (CMakeLists.txt).

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <vector>

#include "support/engine_run.hpp"
#include "support/model_run.hpp"
#include "support/passage.hpp"
#include "ttiom/engine/backend.hpp"

using nlohmann::json;
namespace eng = ttiom::test::engine;
namespace q = ttiom::test::qwen4;

namespace {

void check_no_failure(const eng::EngineRun& r) {
    CHECK(r.of("error").empty());
    CHECK(r.of("fatal").empty());
    for (const auto& j : r.err) {
        CHECK_MESSAGE(j.value("code", "") != "startup_failed", j.dump());
    }
}

// The diags of `r` with key `key` (and, for a per-phase diag, `phase`).
std::vector<json> diags(const eng::EngineRun& r, const char* key, const char* phase = nullptr) {
    std::vector<json> d;
    for (const json& j : r.of("diag")) {
        if (j.contains(key) && (phase == nullptr || j.at(key).value("phase", "") == phase)) {
            d.push_back(j.at(key));
        }
    }
    return d;
}

// The engine's run, below qwen4_engine's ctest TIMEOUT (130 s), so a hang reports its own message and keeps the
// run dir.
constexpr auto kEngineDeadline = std::chrono::seconds(120);

}  // namespace

TEST_CASE("engine") {
    const std::filesystem::path model = eng::model_dir_or_skip("TTIOM_QWEN4_MODEL_DIR");
    const auto t0 = std::filesystem::file_time_type::clock::now();
    const eng::KeptRunDir kept("qwen4-engine");
    const json request{
        {"type", "generate"},
        {"id", "p"},
        {"text", "The capital of France is"},
        {"max_tokens", 32},
        {"temperature", 0},
        {"ignore_eos", true}};
    const eng::EngineRun r = eng::spawn_engine(
        {"--model-dir", model.string(), "--set", "memory.cap_mib=131072", "--set", "moe.host_fill=false"},
        {request},
        kept.dir,
        kEngineDeadline);
    CHECK(r.exit_code == 0);
    check_no_failure(r);
    for (const std::string& p : r.strict_problems) {
        FAIL_CHECK(p);
    }

    const auto configs = r.of("config");
    REQUIRE(configs.size() == 1);
    CHECK(configs[0].at("hardware").at("model") == "qwen4");
    CHECK(diags(r, "usage_profile").empty());  // the directory's shipped profile loaded: no fallback, no diag

    const auto ledger = r.of("memory_ledger");
    REQUIRE(ledger.size() == 1);
    for (const json& e : ledger[0].at("entries")) {
        MESSAGE("memory_ledger ", e.at("name").get<std::string>(), ": ", e.at("bytes").get<std::uint64_t>(), " B");
    }
    const std::int64_t chunk = configs[0].at("config").at("prefill.chunk_tokens").get<std::int64_t>();
    MESSAGE("sweep_tokens ", ledger[0].at("sweep_tokens"), ", prefill.chunk_tokens ", chunk);
    CHECK(ledger[0].at("sweep_tokens").get<std::int64_t>() == chunk);  // ../plan.md deviation 1's premise

    const auto ready = r.of("ready");
    REQUIRE(ready.size() == 1);
    CHECK(ready[0].at("model") == "qwen4-35b-a3b");
    CHECK(ready[0].at("context_length") == 131072);
    MESSAGE("ready: cache_slots ", ready[0].at("cache_slots"), ", kv_mib ", ready[0].at("kv_mib"));

    const json f = r.final_of("p");
    REQUIRE(f.is_object());
    const std::string text = r.text("p");
    MESSAGE("\"", text, "\" in ", r.seconds, " s");
    CHECK(text.find("Paris") != std::string::npos);
    const auto completion = f.at("completion_tokens").get<std::uint64_t>();
    CHECK(completion == 32);
    const json& stats = f.at("stats");
    MESSAGE(
        "hot_picks ",
        stats.at("hot_picks"),
        ", host_picks ",
        stats.at("host_picks"),
        ", offline_picks ",
        stats.at("offline_picks"),
        ", decode_tok_s ",
        f.at("timings").at("decode_tok_s"));

    // A decode step: 2 x 40 + 1 replays, 40 L1 readbacks + T, at most 16 P + 1 E0 + 1 E + 40 x (2 L2 + 1 L3) writes;
    // the first sample's T counts in decode (docs/PERF.md § Breakdown).
    const json& dec = f.at("timings").at("breakdown").at("decode");
    MESSAGE("decode breakdown: ", dec.dump());
    const std::uint64_t steps = completion - 1;
    CHECK(dec.at("steps").get<std::uint64_t>() == steps);
    CHECK(dec.at("replays").get<std::uint64_t>() == 81 * steps);
    CHECK(dec.at("readbacks").get<std::uint64_t>() == (41 * steps) + 1);
    CHECK(dec.at("writes").get<std::uint64_t>() <= 138 * steps);
    const auto writes = diags(r, "perf_writes", "decode");
    REQUIRE(writes.size() == 1);
    const json& w = writes[0];
    MESSAGE("decode perf_writes: ", w.dump());
    CHECK(w.at("p").get<double>() <= 16);
    // E0 and E: one region a step, and one more on the first decode step: the zero region over the prompt tail's
    // rows of the same 32-row shape that turned into padding (dense::e0_regions, docs/architecture.md § 3.7).
    const auto total = [&](const char* c) { return std::llround(w.at(c).get<double>() * static_cast<double>(steps)); };
    CHECK(total("e0") == static_cast<long long>(steps) + 1);
    CHECK(total("e") == static_cast<long long>(steps) + 1);
    CHECK(w.at("l2").get<double>() <= 80);
    // L3: one region a layer, and on the first decode step one more in its first layer with Cold picks: the zero
    // region over the prefill's rows of the same shape (moe_step's write_cold_rows). With the shipped profile every
    // layer has Cold picks at nearly every step, so the extra region shows.
    CHECK(total("l3") <= (40 * static_cast<long long>(steps)) + 1);

    eng::check_unchanged_since(model, t0);
}

namespace {

// qwen4_engine_bfp8's run, below its ctest TIMEOUT (180 s), so a hang reports its own message and keeps the run dir.
constexpr auto kBfp8Deadline = std::chrono::seconds(165);

}  // namespace

// QWEN-RUNS/8BIT: host.form bfp8_b, Qwen's defaults otherwise (memory.cap_mib 131,072): to ready on
// coded-pack-bfp8.gguf, one Host Cache class of the BFP8_b record's slot (3,342,336 B), and both Hot and Cold picks in
// a 32-token greedy.
TEST_CASE("engine_bfp8") {
    const std::filesystem::path model = eng::model_dir_or_skip("TTIOM_QWEN4_MODEL_DIR");
    const auto t0 = std::filesystem::file_time_type::clock::now();
    const eng::KeptRunDir kept("qwen4-engine-bfp8");
    const json request{
        {"type", "generate"},
        {"id", "p"},
        {"text", "The capital of France is"},
        {"max_tokens", 32},
        {"temperature", 0},
        {"ignore_eos", true}};
    const auto started = std::chrono::steady_clock::now();
    const eng::EngineRun r = eng::spawn_engine(
        {"--model-dir", model.string(), "--set", "memory.cap_mib=131072", "--set", "host.form=bfp8_b"},
        {request},
        kept.dir,
        kBfp8Deadline);
    CHECK(r.exit_code == 0);
    check_no_failure(r);
    for (const std::string& p : r.strict_problems) {
        FAIL_CHECK(p);
    }
    const auto configs = r.of("config");
    REQUIRE(configs.size() == 1);
    CHECK(configs[0].at("config").at("host.form") == "bfp8_b");

    const auto ledger = r.of("memory_ledger");
    REQUIRE(ledger.size() == 1);
    const json& host_cache = ledger[0].at("host_cache");
    MESSAGE("memory_ledger host_cache: ", host_cache.dump(), ", anonymous ", ledger[0].at("anonymous"));
    for (const json& e : ledger[0].at("entries")) {
        MESSAGE("memory_ledger ", e.at("name").get<std::string>(), ": ", e.at("bytes").get<std::uint64_t>(), " B");
    }
    REQUIRE(host_cache.at("classes").size() == 1);
    CHECK(host_cache.at("classes")[0].at("slot_bytes") == 3342336);

    const auto ready = r.of("ready");
    REQUIRE(ready.size() == 1);
    CHECK(ready[0].at("context_length") == 131072);
    MESSAGE(
        "ready: cache_slots ",
        ready[0].at("cache_slots"),
        ", kv_mib ",
        ready[0].at("kv_mib"),
        "; cache_loaded ",
        r.of("cache_loaded").empty() ? json() : r.of("cache_loaded")[0]);

    const json f = r.final_of("p");
    REQUIRE(f.is_object());
    CHECK(f.at("completion_tokens") == 32);
    const json& stats = f.at("stats");
    const auto hot = stats.at("hot_picks").get<std::uint64_t>();
    const auto cold = stats.at("host_picks").get<std::uint64_t>() + stats.at("offline_picks").get<std::uint64_t>();
    MESSAGE(
        "\"",
        r.text("p"),
        "\" in ",
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(),
        " s; hot_picks ",
        hot,
        ", host_picks ",
        stats.at("host_picks"),
        ", offline_picks ",
        stats.at("offline_picks"),
        ", decode_tok_s ",
        f.at("timings").at("decode_tok_s"),
        ", prefill_tok_s ",
        f.at("timings").value("prefill_tok_s", json()));
    CHECK(hot > 0);
    CHECK(cold > 0);

    eng::check_unchanged_since(model, t0);
}

namespace {

constexpr std::int64_t kReproTokens = 256;
// The whole case's wait for finals, below qwen4_engine_repro's ctest TIMEOUT (450 s), so a hang reports its own
// message and the case's checks run.
constexpr auto kReproDeadline = std::chrono::seconds(400);

json passage_request(const std::string& id) {
    return {
        {"type", "generate"},
        {"id", id},
        {"text", eng::passage_text(TTIOM_SOURCE_DIR)},
        {"max_tokens", kReproTokens},
        {"temperature", 0},
        {"ignore_eos", true}};
}

struct Probe {
    std::int64_t position = -1;  // Session 0's, before the score
    std::vector<float> logits;
};

}  // namespace

TEST_CASE("engine_repro") {
    std::cout << std::unitbuf;
    const ttiom::engine::Config config = q::qwen4_engine_config(q::kReproSets);
    q::pin_step_thread(config);
    const auto deadline = std::chrono::steady_clock::now() + kReproDeadline;
    const auto probe = [](Probe& p) {
        return [&p](ttiom::engine::Backend& b) {
            p.position = b.position(0);
            const q::Ids ids = q::fixed_ids(b.codec());
            p.logits = q::score_logits(b, 0, ids);
        };
    };
    const auto generate = [&](q::Driver& d, const std::string& name, const std::string& id) {
        const auto t = std::chrono::steady_clock::now();
        d.send(passage_request(id));
        const auto left = std::chrono::duration_cast<std::chrono::seconds>(deadline - std::chrono::steady_clock::now());
        const bool done = d.wait_final(id, std::max(left, std::chrono::seconds(1)));
        CHECK_MESSAGE(done, "no final for " << id);
        std::cout << name << ": " << id << " "
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count() << " s\n";
        return done;
    };

    Probe pa, pb;
    const q::EngineRun a = q::run_engine(
        config,
        "engine A",
        [&](q::Driver& d) {
            if (generate(d, "engine A", "a1")) {
                generate(d, "engine A", "a2");
            }
        },
        probe(pa));
    REQUIRE(a.code == 0);
    const q::EngineRun b =
        q::run_engine(config, "engine B", [&](q::Driver& d) { generate(d, "engine B", "b1"); }, probe(pb));
    REQUIRE(b.code == 0);

    const std::vector<std::pair<const q::Lines*, std::string>> runs{{&a.out, "a1"}, {&a.out, "a2"}, {&b.out, "b1"}};
    std::vector<q::Ids> ids;
    for (const auto& [out, id] : runs) {
        CAPTURE(id);
        const json f = q::final_of(*out, id);
        REQUIRE(f.is_object());
        CHECK(f.at("reproducible") == true);
        CHECK(f.at("completion_tokens") == kReproTokens);
        ids.push_back(q::token_ids(*out, id));
        CHECK(ids.back().size() == static_cast<std::size_t>(kReproTokens));
    }
    const q::Ids first16(ids[0].begin(), ids[0].begin() + std::min<std::ptrdiff_t>(16, std::ssize(ids[0])));
    std::cout << "first 16 ids: " << json(first16).dump() << "\n";
    for (std::size_t k = 1; k < ids.size(); ++k) {
        CAPTURE(runs[k].second);
        const auto diff = std::mismatch(ids[0].begin(), ids[0].end(), ids[k].begin(), ids[k].end());
        CHECK_MESSAGE(ids[k] == ids[0], "first difference from a1 at index " << (diff.first - ids[0].begin()));
    }
    CHECK(pa.position == pb.position);
    REQUIRE(pa.logits.size() == pb.logits.size());
    CHECK(pa.logits.size() == 16 * static_cast<std::size_t>(248320));
    const bool same = std::memcmp(pa.logits.data(), pb.logits.data(), pa.logits.size() * sizeof(float)) == 0;
    CHECK(same);
    std::cout << "engine_repro: opens " << a.open_s << " / " << b.open_s << " s, runs " << a.run_s << " / " << b.run_s
              << " s, position " << pa.position << ", logits " << (same ? "bitwise" : "DIFFERENT") << "\n";
}

namespace {

// The whole case's wait for finals, below qwen4_engine_repro_tier's ctest TIMEOUT.
constexpr auto kTierDeadline = std::chrono::seconds(360);

json ready_of(const q::Lines& err) {
    for (const json& j : err) {
        if (j.value("type", "") == "ready") {
            return j;
        }
    }
    return nullptr;
}

}  // namespace

// QWEN-RUNS/REPRO: moe.reproducible_tier host runs every routed pick on the Cold Expert pool, so the Expert Cache's
// size does not change the output: engines at cache.budget_mib "auto" and 4,096 give the same 256 ids and bitwise
// equal score logits, with 0 Hot picks; a frozen engine at "auto" has Hot picks.
TEST_CASE("engine_repro_tier") {
    std::cout << std::unitbuf;
    std::vector<std::string> host_sets = q::kReproSets;
    host_sets.emplace_back("moe.reproducible_tier=host");
    std::vector<std::string> small_sets = host_sets;
    small_sets.emplace_back("cache.budget_mib=4096");
    const ttiom::engine::Config host_auto = q::qwen4_engine_config(host_sets);
    const ttiom::engine::Config host_small = q::qwen4_engine_config(small_sets);
    const ttiom::engine::Config frozen = q::qwen4_engine_config(q::kReproSets);
    q::pin_step_thread(host_auto);
    const auto deadline = std::chrono::steady_clock::now() + kTierDeadline;
    const auto probe = [](Probe& p) {
        return [&p](ttiom::engine::Backend& b) {
            p.position = b.position(0);
            const q::Ids ids = q::fixed_ids(b.codec());
            p.logits = q::score_logits(b, 0, ids);
        };
    };
    const auto generate = [&](q::Driver& d, const std::string& name, json request) {
        const std::string id = request.at("id");
        const auto t = std::chrono::steady_clock::now();
        d.send(request);
        const auto left = std::chrono::duration_cast<std::chrono::seconds>(deadline - std::chrono::steady_clock::now());
        const bool done = d.wait_final(id, std::max(left, std::chrono::seconds(1)));
        CHECK_MESSAGE(done, "no final for " << id);
        std::cout << name << ": " << id << " "
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count() << " s\n";
    };

    Probe p1, p2;
    const q::EngineRun h1 = q::run_engine(
        host_auto, "host auto", [&](q::Driver& d) { generate(d, "host auto", passage_request("h1")); }, probe(p1));
    REQUIRE(h1.code == 0);
    const q::EngineRun h2 = q::run_engine(
        host_small, "host 4096", [&](q::Driver& d) { generate(d, "host 4096", passage_request("h2")); }, probe(p2));
    REQUIRE(h2.code == 0);
    json short_request = passage_request("f");
    short_request["max_tokens"] = 16;
    const q::EngineRun f =
        q::run_engine(frozen, "frozen auto", [&](q::Driver& d) { generate(d, "frozen auto", short_request); });
    REQUIRE(f.code == 0);

    // The two host engines really differ in their Expert Cache.
    const json r1 = ready_of(h1.err), r2 = ready_of(h2.err);
    REQUIRE(r1.is_object());
    REQUIRE(r2.is_object());
    CHECK(r1.at("cache_slots") != r2.at("cache_slots"));

    std::vector<q::Ids> ids;
    std::vector<json> finals;
    for (const auto& [out, id] : {std::pair{&h1.out, "h1"}, std::pair{&h2.out, "h2"}}) {
        CAPTURE(id);
        const json fin = q::final_of(*out, id);
        REQUIRE(fin.is_object());
        CHECK(fin.at("reproducible") == true);
        CHECK(fin.at("completion_tokens") == kReproTokens);
        const json& s = fin.at("stats");
        CHECK(s.at("hot_picks") == 0);
        CHECK(s.at("routed_picks").get<std::uint64_t>() > 0);
        CHECK(
            s.at("host_picks").get<std::uint64_t>() + s.at("offline_picks").get<std::uint64_t>() ==
            s.at("routed_picks").get<std::uint64_t>());
        finals.push_back(fin);
        ids.push_back(q::token_ids(*out, id));
        CHECK(ids.back().size() == static_cast<std::size_t>(kReproTokens));
    }
    const auto diff = std::mismatch(ids[0].begin(), ids[0].end(), ids[1].begin(), ids[1].end());
    CHECK_MESSAGE(ids[1] == ids[0], "first difference at index " << (diff.first - ids[0].begin()));
    CHECK(p1.position == p2.position);
    REQUIRE(p1.logits.size() == p2.logits.size());
    CHECK(p1.logits.size() == 16 * static_cast<std::size_t>(248320));
    const bool same = std::memcmp(p1.logits.data(), p2.logits.data(), p1.logits.size() * sizeof(float)) == 0;
    CHECK(same);

    const json ff = q::final_of(f.out, "f");
    REQUIRE(ff.is_object());
    CHECK(ff.at("stats").at("hot_picks").get<std::uint64_t>() > 0);

    std::cout << "engine_repro_tier: cache_slots " << r1.at("cache_slots") << " / " << r2.at("cache_slots")
              << ", opens " << h1.open_s << " / " << h2.open_s << " / " << f.open_s << " s, runs " << h1.run_s << " / "
              << h2.run_s << " / " << f.run_s << " s, position " << p1.position << ", logits "
              << (same ? "bitwise" : "DIFFERENT") << ", frozen hot picks " << ff.at("stats").at("hot_picks") << "\n";
    for (std::size_t k = 0; k < finals.size(); ++k) {
        const json& t = finals[k].at("timings");
        const double tok_s = t.at("decode_tok_s").get<double>();
        std::cout << "engine_repro_tier: " << (k == 0 ? "h1" : "h2") << " host decode "
                  << (tok_s > 0 ? 1000.0 / tok_s : 0.0) << " ms/token, prefill " << t.at("prefill_ms")
                  << " ms, decode breakdown " << t.at("breakdown").at("decode").dump() << "\n";
    }
    std::cout << "engine_repro_tier: frozen decode " << 1000.0 / ff.at("timings").at("decode_tok_s").get<double>()
              << " ms/token\n";
}
