// SPDX-License-Identifier: Apache-2.0

// device_params against 002-ENGINE/ENGINE/DEVICE spec § Key mapping and acceptance.md (host items), and
// moe::make_backend on the loader fixtures' Model Directory.

#include <doctest/doctest.h>
#include <pthread.h>
#include <sched.h>

#include <stdlib.h>  // mkdtemp

#include <cstdint>
#include <fstream>
#include <nlohmann/json.hpp>
#include <filesystem>
#include <initializer_list>
#include <optional>
#include <utility>
#include <string>
#include <thread>
#include <vector>

#include "deepseek_shape.hpp"
#include "ttiom/engine/hardware_defaults.hpp"
#include "engine/memory_ledger.hpp"
#include "engine/prompt_cache.hpp"
#include "loader_test.hpp"
#include "host/bfp8_form.hpp"
#include "moe/adapters.hpp"
#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/engine/model.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/device_backend.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/hostcache/host_cache.hpp"
#include "ttiom/loader/model_dir.hpp"
#include "ttiom/moe/device_form.hpp"
#include "ttiom/ops/bfp8_slot_matmul.hpp"
#include "ttiom/ops/mxfp4_matmul.hpp"
#include "reader/calibration.hpp"
#include "temp_dir.hpp"
#include "ttiom/reader/reader.hpp"
#include "ttiom/reader/replicas.hpp"

using ttiom::ExpertCacheConfig;
using ttiom::ModelDir;
using ttiom::ModelFiles;
using ttiom::engine::Config;
using ttiom::engine::ConfigOptions;
using ttiom::engine::CpuTopology;
using ttiom::engine::device_params;
using ttiom::engine::DeviceParams;
using ttiom::engine::make_cold_pool;
using ttiom::engine::slot_floor_failure;
using ttiom::engine::sweeps_run;
using ttiom::test::loader::fixture;
using ttiom::test::loader::record;

namespace {

CpuTopology smt16() {  // this machine: CPU n and n + 16 siblings
    CpuTopology t;
    for (int c = 0; c < 16; ++c) {
        t.cores.push_back({c, c + 16});
    }
    return t;
}

// The built-in defaults, without the hardware table's row (test_config.cpp covers the table).
Config with_sets(std::initializer_list<const char*> sets) {
    static const std::vector<ttiom::engine::HardwareRow> no_rows;
    ConfigOptions o;
    o.topology = smt16();
    o.model_dir_env = "/env/model";
    o.model = &ttiom::engine::model_by_id("deepseek");  // model_dir is a placeholder: no manifest to read
    o.hardware_rows = &no_rows;
    Config c(o);
    for (const char* s : sets) {
        c.apply_set(s);
    }
    c.finish();
    return c;
}

constexpr std::size_t kMiB = std::size_t{1} << 20;

// The loader fixtures' Model Directories (loader_fixtures), for make_backend: nothing is bound, so no device opens.
ModelDir open_fixture(const char* name) {
    const auto& s = record()["modeldir"]["shape"];
    ModelFiles files = ttiom::engine::model_by_id("deepseek").files();
    files.shape = {
        .layers = s["layers"].get<int>(),
        .experts = s["experts"].get<int>(),
        .hidden = s["hidden"].get<std::uint32_t>(),
        .intermediate = s["intermediate"].get<std::uint32_t>(),
        .ista_tensors = s["ista_tensors"].get<std::uint32_t>()};
    return ModelDir::open(fixture(name), files);
}

// The converter's mini Qwen Model Directories (record.json's qwen4): "qwen4-model" with both Coded Packs,
// "qwen4-model-bf16" without the BFP8_b pack.
ModelDir open_qwen_fixture(const char* name) {
    const auto& s = record()["qwen4"]["shape"];
    return ModelDir::open(
        fixture(name),
        ttiom::test::loader::qwen4_files(
            {.layers = s["layers"].get<int>(),
             .experts = s["experts"].get<int>(),
             .hidden = s["hidden"].get<std::uint32_t>(),
             .intermediate = s["intermediate"].get<std::uint32_t>(),
             .ista_tensors = 0}));
}

// The mini Qwen's MoeShape: 4 layers of 4 experts, k 2, dim and inter 64.
constexpr ttiom::moe::MoeShape kMiniQwen{4, 4, 2, 64, 64, 0.0F, false};

// One unpinned worker on the process's first CPU: the Backend only keeps the pool.
ttiom::host::ThreadPool& fixture_pool() {
    static ttiom::host::ThreadPool p = [] {
        cpu_set_t set;
        CPU_ZERO(&set);
        REQUIRE(sched_getaffinity(0, sizeof set, &set) == 0);
        int cpu = 0;
        while (!CPU_ISSET(cpu, &set)) {
            ++cpu;
        }
        return ttiom::host::ThreadPool({.cpus = {cpu}, .unpinned = 1});
    }();
    return p;
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("device_params: CONFIG's defaults") {
        const Config c = with_sets({"model_dir=/nonexistent/m"});
        const DeviceParams p = device_params(c);
        CHECK(p.model_dir == std::filesystem::path("/nonexistent/m"));
        CHECK(p.dense.context_length == 131072);
        CHECK(p.dense.chunk_tokens == 2048);
        CHECK(p.device.device_id == 0);
        CHECK(p.device.trace_region_bytes == 160 * kMiB);
        CHECK(p.device.command_queues == 2);
        CHECK(p.device.metal_thread_cpus == c.get_cpus("threads.aux_cpus"));
        CHECK(p.step_cpu == c.get_int("threads.step_cpu"));
        CHECK(p.pool.cpus == c.get_cpus("host.cpus"));
        CHECK(p.pool.spin_us == 2000);
        CHECK(p.moe.decode_spin_us == 10000);
        CHECK(p.host_form == ttiom::host::FormKind::iq2_xs);
        CHECK(p.pool.test_jitter_us == 0);
        CHECK(p.engram.decode_readers == 4);
        CHECK(p.engram.batch_readers == 16);
        CHECK(p.engram.cpus == c.get_cpus("engram.cpus"));
        CHECK(p.host_cache.lock);
        CHECK(p.host_cache.fill_cpus == p.reader.cpus);
        CHECK_FALSE(p.host_cache.fill_cpus.empty());
        CHECK_FALSE(p.cap_mib.has_value());
        CHECK_FALSE(p.cache.budget_mib.has_value());
        CHECK(p.cache.reserve_mib == 600);
        CHECK(p.cache.part_bytes == 4 * kMiB);
        CHECK_FALSE(p.cache.verify_checksums);
        CHECK(p.cache.write_bytes == 256 * 1024);
        CHECK(p.cache.cpus == c.get_cpus("reader.cpus"));
        CHECK_FALSE(p.cache.warn);
        CHECK(p.reader.cpus == c.get_cpus("reader.cpus"));
        CHECK(p.reader.depth.empty());
        CHECK(p.reader.part_bytes == 4 * kMiB);
        CHECK(p.reader.engram_drive_depth == 0);
        CHECK(p.reader.replica_dirs.empty());
        CHECK_FALSE(p.reader.round_robin);
        CHECK(p.reader.cards == std::vector<int>{0});
        CHECK_FALSE(p.reader.warn);
        CHECK(p.placement.policy == "tiered");
        CHECK(p.placement.profile.shipped.empty());  // step usage profile resolves it from the manifest
        CHECK(p.placement.profile.learned == std::filesystem::path("/nonexistent/m/usage-profile.learned"));
        CHECK(p.placement.trace.empty());
        CHECK(p.profile.shipped == p.placement.profile.shipped);
        CHECK(p.profile.learned == p.placement.profile.learned);
        CHECK_FALSE(p.profile.read_only);
        CHECK_FALSE(p.profile.shipped_only);
        CHECK_FALSE(p.moe.reproducible);
        CHECK(p.moe.overlap);
        CHECK(p.moe.host_fill);
        CHECK_FALSE(p.moe.forced.has_value());
        CHECK_FALSE(p.debug);
        CHECK(p.breakdown);
        CHECK_FALSE(p.sync_segments);
        CHECK(p.dense.breakdown == nullptr);
        CHECK(p.moe.breakdown == nullptr);
        CHECK(p.engram.breakdown == nullptr);
    }

    TEST_CASE("device_params: every key set") {
        const Config c = with_sets({
            "model_dir=/m",
            "context_length=4096",
            "prefill.chunk_tokens=512",
            "reproducible=true",
            "device.id=1",
            "device.trace_region_mib=176",
            "threads.step_cpu=3",
            "threads.aux_cpus=20-23",
            "host.cpus=4-6",
            "host.spin_us=100",
            "host.decode_spin_us=300",
            "engram.decode_readers=2",
            "engram.batch_readers=8",
            "engram.cpus=24-25",
            "memory.lock_host_variants=false",
            "memory.cap_mib=2048",
            "moe.host_fill=false",
            "cache.budget_mib=0",
            "cache.reserve_mib=100",
            "cache.verify_checksums=true",
            "cache.write_kib=128",
            "reader.cpus=9",
            "reader.depth=nvme0n1=3,nvme2n1=8",
            "reader.part_kib=68",
            "reader.engram_drive_depth=2",
            R"(reader.replica_dirs=["/r1","/r2"])",
            "reader.replica_choice=round_robin",
            "placement.policy=static",
            "placement.strata.margin=2.0",
            "placement.profile.shipped=",
            "placement.profile.learned=/tmp/l",
            "placement.profile.read_only=true",
            "placement.trace=/tmp/t",
            "log.level=debug",
            "host.form=mxfp4",
            "perf.breakdown=false",
            "perf.sync_segments=true",
        });
        const DeviceParams p = device_params(c);
        CHECK(p.host_form == ttiom::host::FormKind::mxfp4);
        CHECK(p.model_dir == std::filesystem::path("/m"));
        CHECK(p.dense.context_length == 4096);
        CHECK(p.dense.chunk_tokens == 512);
        CHECK(p.device.device_id == 1);
        CHECK(p.reader.cards == std::vector<int>{1});
        CHECK(p.device.trace_region_bytes == 176 * kMiB);
        CHECK(p.device.command_queues == 2);
        CHECK(p.device.metal_thread_cpus == std::vector<int>{20, 21, 22, 23});
        CHECK(p.step_cpu == 3);
        CHECK(p.pool.cpus == std::vector<int>{4, 5, 6});
        CHECK(p.pool.spin_us == 100);
        CHECK(p.moe.decode_spin_us == 300);
        CHECK(p.engram.decode_readers == 2);
        CHECK(p.engram.batch_readers == 8);
        CHECK(p.engram.cpus == std::vector<int>{24, 25});
        CHECK_FALSE(p.host_cache.lock);
        CHECK(p.host_cache.fill_cpus == std::vector<int>{9});
        CHECK(p.cap_mib == std::optional<std::uint64_t>(2048));
        CHECK(p.cache.budget_mib == std::optional<std::uint64_t>(0));
        CHECK(p.cache.reserve_mib == 100);
        CHECK(p.cache.part_bytes == 69632);
        CHECK(p.cache.verify_checksums);
        CHECK(p.cache.write_bytes == 131072);
        CHECK(p.cache.cpus == std::vector<int>{9});
        CHECK(p.reader.cpus == std::vector<int>{9});
        CHECK(p.reader.depth == std::vector<std::pair<std::string, int>>{{"nvme0n1", 3}, {"nvme2n1", 8}});
        CHECK(p.reader.part_bytes == 69632);
        CHECK(p.reader.engram_drive_depth == 2);
        CHECK(p.reader.replica_dirs == std::vector<std::filesystem::path>{"/r1", "/r2"});
        CHECK(p.reader.round_robin);
        CHECK(p.placement.policy == "static");
        CHECK(p.placement.strata.margin == doctest::Approx(2.0));
        CHECK(p.placement.profile.shipped.empty());
        CHECK(p.placement.profile.learned == std::filesystem::path("/tmp/l"));
        CHECK(p.placement.trace == std::filesystem::path("/tmp/t"));
        CHECK(p.profile.shipped.empty());
        CHECK(p.profile.learned == std::filesystem::path("/tmp/l"));
        CHECK(p.profile.read_only);
        CHECK(p.profile.shipped_only);  // forced by reproducible
        CHECK(p.moe.reproducible);
        CHECK(p.moe.overlap);
        CHECK_FALSE(p.moe.host_fill);
        CHECK(p.debug);
        CHECK_FALSE(p.breakdown);
        CHECK(p.sync_segments);
    }

    TEST_CASE("device_params: a budget in MiB and a shipped profile path") {
        const Config c = with_sets({"model_dir=/m", "cache.budget_mib=5000", "placement.profile.shipped=/s/p"});
        const DeviceParams p = device_params(c);
        CHECK(p.cache.budget_mib == std::optional<std::uint64_t>(5000));
        CHECK(p.profile.shipped == std::filesystem::path("/s/p"));
        CHECK(p.placement.profile.shipped == std::filesystem::path("/s/p"));
        CHECK(!device_params(with_sets({"model_dir=/m", "cache.budget_mib=5000", "cache.budget_mib=auto"}))
                   .cache.budget_mib.has_value());
    }

    TEST_CASE("device_params: sessions and the per-session context_length") {
        const DeviceParams p = device_params(with_sets({"model_dir=/m", "sessions=4", "context_length=16384"}));
        CHECK(p.dense.sessions == 4);
        CHECK(p.dense.context_length == 16384);
        CHECK(device_params(with_sets({"model_dir=/m"})).dense.sessions == 1);
        CHECK(p.sessions == 4);
        CHECK(device_params(with_sets({"model_dir=/m"})).sessions == 1);
    }

    TEST_CASE("device_params: the KV sets are sessions + prompt_cache.device.sessions while the cache is on") {
        const auto check = [](const DeviceParams& p, int running, int kv) {
            CHECK(p.sessions == running);
            CHECK(p.dense.sessions == kv);
        };
        check(device_params(with_sets({"model_dir=/m"})), 1, 1);
        check(device_params(with_sets({"model_dir=/m", "prompt_cache.device.sessions=2"})), 1, 3);
        check(device_params(with_sets({"model_dir=/m", "sessions=4", "prompt_cache.device.sessions=2"})), 4, 6);
        // The cache off: Reproducible Mode without prompt_cache.reproducible, or no host Tier.
        check(device_params(with_sets({"model_dir=/m", "prompt_cache.device.sessions=2", "reproducible=true"})), 1, 1);
        check(
            device_params(
                with_sets({"model_dir=/m", "sessions=2", "prompt_cache.device.sessions=2", "prompt_cache.host.mib=0"})),
            2,
            2);
        check(
            device_params(with_sets(
                {"model_dir=/m",
                 "prompt_cache.device.sessions=2",
                 "reproducible=true",
                 "prompt_cache.reproducible=true"})),
            1,
            3);
    }

    TEST_CASE("sweeps_run: off only in Reproducible Mode at more than one running session; extra sets do not count") {
        const auto run = [](std::initializer_list<const char*> sets) {
            return sweeps_run(device_params(with_sets(sets)));
        };
        CHECK(run({"model_dir=/m"}));
        CHECK(run({"model_dir=/m", "sessions=2"}));
        CHECK(run({"model_dir=/m", "reproducible=true"}));
        CHECK(run(
            {"model_dir=/m", "reproducible=true", "prompt_cache.reproducible=true", "prompt_cache.device.sessions=1"}));
        CHECK_FALSE(run({"model_dir=/m", "reproducible=true", "sessions=2"}));
        CHECK_FALSE(run(
            {"model_dir=/m",
             "reproducible=true",
             "prompt_cache.reproducible=true",
             "sessions=2",
             "prompt_cache.device.sessions=1"}));
    }

    // docs/architecture.md § 8.2.1: under "auto", a smallest layer below 2 slots fails startup.
    TEST_CASE("slot_floor_failure: the floor of 2 slots in every layer, under the \"auto\" budget only") {
        const std::optional<std::uint64_t> automatic;
        std::vector<std::uint32_t> layers(40, 2);
        CHECK_FALSE(slot_floor_failure(automatic, 4, 0, 16384, 331.75, layers).has_value());
        std::vector<std::uint32_t> high(40, 15);
        CHECK_FALSE(slot_floor_failure(automatic, 1, 0, 131072, 527.6, high).has_value());

        layers[7] = 1;
        const std::optional<std::string> one = slot_floor_failure(automatic, 30, 0, 131072, 13500.4, layers);
        REQUIRE(one.has_value());
        const std::string& m = *one;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
        CHECK(m.rfind("cache: ", 0) == 0);
        CHECK(m.find("sessions=30") != std::string::npos);
        CHECK(m.find("context_length=131072") != std::string::npos);
        CHECK(m.find("13500 MiB") != std::string::npos);
        CHECK(m.find("79 Expert Cache slots") != std::string::npos);
        CHECK(m.find("(1 in layer 7)") != std::string::npos);
        CHECK(m.find("below the floor of 2 in every layer (80)") != std::string::npos);
        CHECK(m.find("lower sessions or context_length") != std::string::npos);

        std::vector<std::uint32_t> zero(40, 1);
        zero[0] = 0;
        const std::optional<std::string> z = slot_floor_failure(automatic, 32, 0, 131072, 14446.0, zero);
        REQUIRE(z.has_value());
        const std::string& zm = *z;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
        CHECK(zm.find("39 Expert Cache slots (0 in layer 0)") != std::string::npos);

        const std::vector<std::uint32_t> none(40, 0);
        CHECK_FALSE(slot_floor_failure(std::optional<std::uint64_t>(0), 32, 0, 131072, 14446.0, none).has_value());
        CHECK_FALSE(slot_floor_failure(std::optional<std::uint64_t>(5000), 4, 0, 16384, 331.75, none).has_value());

        // Extra KV sets name both keys; their KV is in kv_mib (2 sets at 16K, § 8.2.1: 208.56 MiB).
        const std::optional<std::string> e = slot_floor_failure(automatic, 1, 1, 16384, 208.56, layers);
        REQUIRE(e.has_value());
        const std::string& em = *e;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
        CHECK(
            em.rfind(
                "cache: sessions=1 + prompt_cache.device.sessions=1 KV sets × context_length=16384 take 209 MiB", 0) ==
            0);
        CHECK(em.find("lower sessions, prompt_cache.device.sessions or context_length") != std::string::npos);
        CHECK_FALSE(slot_floor_failure(automatic, 1, 1, 16384, 208.56, high).has_value());
    }

    // engine_startup's first run: "thread pool: ThreadPool: CPU 2 is outside the process's CPU affinity", the Step
    // Thread being pinned to CPU 0 when it built the pool.
    TEST_CASE("make_cold_pool: from a thread pinned to another CPU, which keeps its mask") {
        cpu_set_t allowed;
        REQUIRE(sched_getaffinity(0, sizeof allowed, &allowed) == 0);
        std::vector<int> cpus;
        for (int c = 0; c < CPU_SETSIZE && cpus.size() < 2; ++c) {
            if (CPU_ISSET(c, &allowed)) {
                cpus.push_back(c);
            }
        }
        if (cpus.size() < 2) {
            MESSAGE("skipped: needs two CPUs in the affinity");
            return;
        }
        bool built = false, restored = false;
        int pool_cpu = -1;
        std::thread([&] {
            cpu_set_t one;
            CPU_ZERO(&one);
            CPU_SET(cpus[0], &one);
            REQUIRE(pthread_setaffinity_np(pthread_self(), sizeof one, &one) == 0);
            const auto pool = make_cold_pool({.cpus = {cpus[1]}, .spin_us = 0});
            built = pool != nullptr;
            pool_cpu = pool->cpu_of(0);
            cpu_set_t now;
            REQUIRE(pthread_getaffinity_np(pthread_self(), sizeof now, &now) == 0);
            restored = CPU_EQUAL(&now, &one);
        }).join();
        CHECK(built);
        CHECK(pool_cpu == cpus[1]);
        CHECK(restored);
    }

    TEST_CASE("ledger_inputs: the Promotion staging is CACHE's ExpertCache::staging_bytes") {
        const ModelDir dir = open_fixture("model");
        const auto form =
            ttiom::engine::open_host_form(dir, ttiom::host::FormKind::iq2_xs, ttiom::test::kDeepSeekShape);
        const ttiom::reader::Reader reader(dir, {});
        for (const char* part : {"reader.part_kib=4096", "reader.part_kib=68", "reader.part_kib=204"}) {
            CAPTURE(part);
            const DeviceParams p = device_params(with_sets({"model_dir=/m", part}));
            CHECK(
                ttiom::engine::ledger_inputs(p, 0, ttiom::engine::CapSource::set, dir, *form, reader)
                    .promotion_staging_bytes == ttiom::ExpertCache::staging_bytes(p.cache));
        }
    }

    TEST_CASE("ledger_inputs: the Host Form's slot bytes and scratch, floor = the Host Pack's lanes + host.cpus") {
        const ModelDir dir = open_fixture("model");
        const auto form =
            ttiom::engine::open_host_form(dir, ttiom::host::FormKind::iq2_xs, ttiom::test::kDeepSeekShape);
        const ttiom::reader::Reader reader(dir, {});
        for (const char* cpus : {"host.cpus=4-6", "host.cpus=4-11"}) {
            CAPTURE(cpus);
            const DeviceParams p = device_params(with_sets({"model_dir=/m", cpus, "prefill.chunk_tokens=512"}));
            const ttiom::engine::LedgerInputs in =
                ttiom::engine::ledger_inputs(p, 0, ttiom::engine::CapSource::set, dir, *form, reader);
            const int layers = dir.coded_pack().layers(), experts = dir.coded_pack().experts();
            REQUIRE(in.slot_bytes.size() == static_cast<std::size_t>(layers) * static_cast<std::size_t>(experts));
            for (int l = 0; l < layers; ++l) {
                for (int e = 0; e < experts; ++e) {
                    CHECK(in.slot_bytes[(static_cast<std::size_t>(l) * experts) + e] == form->slot_bytes(l, e));
                }
            }
            CHECK(in.host_form_scratch == form->scratch_bytes(512));
            CHECK(reader.lanes(ttiom::reader::Pack::host) > 0);
            CHECK(in.reserve_floor == reader.lanes(ttiom::reader::Pack::host) + p.pool.cpus.size());
            CHECK_FALSE(in.copies_feed_promotions);  // IQ2_XS slots hold the Host Form, not the Coded Form
        }
        // An explicit prefill.stream_slots above lanes + workers raises the floor; one below leaves it.
        for (const auto& [slots, raised] :
             {std::pair{"prefill.stream_slots=40", true}, {"prefill.stream_slots=2", false}}) {
            CAPTURE(slots);
            const DeviceParams p = device_params(with_sets({"model_dir=/m", "host.cpus=4-6", slots}));
            const ttiom::engine::LedgerInputs in =
                ttiom::engine::ledger_inputs(p, 0, ttiom::engine::CapSource::set, dir, *form, reader);
            CHECK(in.reserve_floor == (raised ? 40u : reader.lanes(ttiom::reader::Pack::host) + 3u));
        }
    }

    TEST_CASE("ledger_inputs: S is the KV sets, sessions + prompt_cache.device.sessions") {
        const ModelDir dir = open_fixture("model");
        const auto form =
            ttiom::engine::open_host_form(dir, ttiom::host::FormKind::iq2_xs, ttiom::test::kDeepSeekShape);
        const ttiom::reader::Reader reader(dir, {});
        const auto S = [&](std::initializer_list<const char*> sets) {
            return ttiom::engine::ledger_inputs(
                       device_params(with_sets(sets)), 0, ttiom::engine::CapSource::set, dir, *form, reader)
                .sessions;
        };
        CHECK(S({"model_dir=/m"}) == 1);
        CHECK(S({"model_dir=/m", "prompt_cache.device.sessions=2"}) == 3);
        CHECK(S({"model_dir=/m", "prompt_cache.device.sessions=2", "reproducible=true"}) == 1);
    }

    TEST_CASE("ledger_inputs: the per-row sweep scratch by host.form, IQ2_XS 21,912 B, MXFP4 0 (in scratch_bytes)") {
        const ModelDir dir = open_fixture("model");
        const auto form = ttiom::engine::open_host_form(
            dir, ttiom::host::FormKind::iq2_xs, ttiom::test::kDeepSeekShape);  // the fixture's form
        const ttiom::reader::Reader reader(dir, {});
        for (const auto& [form_key, row] :
             {std::pair{"host.form=iq2_xs", std::uint64_t{21'912}}, std::pair{"host.form=mxfp4", std::uint64_t{0}}}) {
            CAPTURE(form_key);
            const DeviceParams p = device_params(with_sets({"model_dir=/m", form_key}));
            CHECK(
                ttiom::engine::ledger_inputs(p, 0, ttiom::engine::CapSource::set, dir, *form, reader)
                    .sweep_row_scratch == row);
        }
        CHECK_FALSE(device_params(with_sets({"model_dir=/m"})).sweep_tokens.has_value());
        CHECK(device_params(with_sets({"model_dir=/m", "prefill.sweep_tokens=8192"})).sweep_tokens == 8192);
    }

    TEST_CASE("resolve_stream_slots: \"auto\" is reader lanes + Cold Expert workers; an explicit value as it is") {
        using ttiom::engine::resolve_stream_slots;
        CHECK(resolve_stream_slots(std::nullopt, 1, 6) == 7);  // one drive of depth 1 (the 660p), 6 workers
        CHECK(resolve_stream_slots(std::nullopt, 1, 14) == 15);
        CHECK(resolve_stream_slots(std::nullopt, 9, 6) == 15);  // three Replicas: 1 + 4 + 4 lanes
        CHECK(resolve_stream_slots(std::nullopt, 9, 14) == 23);
        CHECK(resolve_stream_slots(std::nullopt, 1, 0) == 2);  // never below 2
        CHECK(resolve_stream_slots(5, 9, 14) == 5);
        // PREFILL-MEASURE findings § E: "auto" covers the largest need, 23 (MXFP4, three Replicas, 8 cores, chunk
        // 3,328), as 12 lanes + 12 workers.
        CHECK(resolve_stream_slots(std::nullopt, 12, 12) == 24);
        CHECK(resolve_stream_slots(std::nullopt, 12, 12) >= 23);
    }

    TEST_CASE("open_host_form: a Model Directory without the Host Pack names the file and the converter step") {
        const ModelDir dir = open_fixture("model-no-host");
        try {
            (void)ttiom::engine::open_host_form(dir, ttiom::host::FormKind::iq2_xs, ttiom::test::kDeepSeekShape);
            FAIL("open_host_form did not throw");
        } catch (const ttiom::engine::DeviceError& e) {
            const std::string what = e.what();
            CAPTURE(what);
            CHECK(what.rfind("host_form: ", 0) == 0);
            CHECK(what.find("host_form", 1) == std::string::npos);  // the step's name once: open_host_form's
            CHECK(what.find("host-pack.gguf") != std::string::npos);
            CHECK(what.find("ttiom-convert host-pack") != std::string::npos);
        }
    }

    // 005-SSD-STREAMING/HOST-TIER/REPLICAS/COPIES: a Replica of symlinks on a fake, calibrated disk (disk_of).
    TEST_CASE(
        "reader_diag: the choice and each drive's disk, model, depth, rate_bps, card_links, packs, engram, copies") {
        namespace fs = std::filesystem;
        using nlohmann::json;
        const ModelDir dir = open_fixture("model");
        REQUIRE(dir.has_host_pack());
        std::string tmpl = (fs::temp_directory_path() / "ttiom-reader-diag-XXXXXX").string();
        REQUIRE(mkdtemp(tmpl.data()) != nullptr);
        const fs::path tmp = tmpl;
        const fs::path rep = tmp / "replica", sysfs = tmp / "sys";
        fs::create_directories(rep);
        const fs::path coded = dir.coded_pack().reader(0).path(), host = dir.host_pack().reader(0).path();
        fs::create_symlink(fs::absolute(coded), rep / "coded-pack.gguf");
        fs::create_symlink(fs::absolute(host), rep / "host-pack.gguf");
        fs::create_directories(sysfs / "block/fake1n1/device");
        std::ofstream(sysfs / "block/fake1n1/device/model") << "FAKE SSD\n";
        std::ofstream(sysfs / "block/fake1n1/device/serial") << "S1\n";
        ttiom::reader::calibration::write_entry(
            rep,
            {.model = "FAKE SSD",
             .serial = "S1",
             .disk = "fake1n1",
             .depth = 3,
             .rate_bps = 2.5e9,
             .latency = {{9'125'888, 8}},
             .points = {},
             .seconds = 5,
             .time = "2026-11-22T12:00:00Z",
             .ttiom = "ttiom test"});
        {
            const std::vector<fs::path> dirs{rep};
            const auto reps = ttiom::reader::Replicas::open(dir, dir.coded_pack(), dirs, sysfs, [&](const fs::path& p) {
                return p.parent_path() == rep ? "fake1n1" : "fake0n1";
            });
            const ttiom::reader::Reader r(reps.files(), {});
            const json d = ttiom::engine::reader_diag(r, reps, false);
            REQUIRE(d.size() == 1);
            CHECK(d["reader"]["choice"] == "expected");
            const json want = json::array(
                {{{"disk", "fake0n1"},
                  {"model", nullptr},
                  {"depth", 1},  // the Engram drive: 2 - 1
                  {"rate_bps", nullptr},
                  {"card_links", 0},
                  {"packs", {"coded", "host"}},
                  {"engram", true},
                  {"copies",
                   {{{"pack", "coded"}, {"path", coded.string()}}, {{"pack", "host"}, {"path", host.string()}}}},
                  {"cache", json::array()}},
                 {{"disk", "fake1n1"},
                  {"model", "FAKE SSD"},
                  {"depth", 3},
                  {"rate_bps", 2.5e9},
                  {"card_links", 0},
                  {"packs", {"coded", "host"}},
                  {"engram", false},
                  {"copies",
                   {{{"pack", "coded"}, {"path", (rep / "coded-pack.gguf").string()}},
                    {{"pack", "host"}, {"path", (rep / "host-pack.gguf").string()}}}},
                  {"cache", json::array()}}});
            CHECK(d["reader"]["drives"] == want);
            CHECK(ttiom::engine::reader_diag(r, reps, true)["reader"]["choice"] == "round_robin");

            // SSD-READS: a cache dir on a pack drive is listed there; one on a disk with no pack gets its own drive.
            const fs::path own = tmp / "pc-own", shared = tmp / "pc-shared";
            fs::create_directories(own);
            fs::create_directories(shared);
            ttiom::reader::ReaderFiles files = reps.files();
            files.disk_of = [&](const fs::path& p) {
                return p == own ? "fake2n1" : p.parent_path() == rep ? "fake1n1" : "fake0n1";
            };
            ttiom::reader::ReaderConfig cfg;
            cfg.cache_dirs = {own, shared};
            const ttiom::reader::Reader rc(files, cfg);
            json with = want;
            with[0]["cache"] = {shared.string()};
            with.push_back(
                {{"disk", "fake2n1"},
                 {"model", nullptr},
                 {"depth", 2},
                 {"rate_bps", nullptr},
                 {"card_links", 0},
                 {"packs", json::array()},
                 {"engram", false},
                 {"copies", json::array()},
                 {"cache", {own.string()}}});
            CHECK(ttiom::engine::reader_diag(rc, reps, false, cfg.cache_dirs)["reader"]["drives"] == with);
        }
        fs::remove_all(tmp);
    }

    TEST_CASE("kv_identity: the KV's files' checksums in manifest order, then host.form; ns from it and the salt") {
        const ModelDir dir = open_fixture("model");
        const auto line_of = [&](const char* role) {
            for (const auto& f : dir.manifest()["files"]) {
                if (f["role"] == role) {
                    return f["name"].get<std::string>() + ":" + f["checksum"].get<std::string>();
                }
            }
            FAIL("no ", role, " in the fixture's manifest");
            return std::string();
        };
        const ttiom::engine::Model& deepseek = ttiom::engine::model_by_id("deepseek");
        const auto identity = [&](const std::string& form) {
            return ttiom::engine::kv_identity(dir.manifest(), deepseek.kv_files(form), form);
        };
        const std::string iq2 = identity("iq2_xs");
        const std::string mx = identity("mxfp4");
        CHECK(
            iq2 == line_of("device-pack") + "\n" + line_of("engram") + "\n" + line_of("coded-pack") + "\n" +
                       line_of("host-pack") + "\nhost.form=iq2_xs");
        CHECK(
            mx ==
            line_of("device-pack") + "\n" + line_of("engram") + "\n" + line_of("coded-pack") + "\nhost.form=mxfp4");
        const auto ns = [&](const char* set, const char* salt) {
            const DeviceParams p = device_params(with_sets({"model_dir=/m", set}));
            return ttiom::engine::detail::prompt_cache_ns(
                identity(p.host_form == ttiom::host::FormKind::mxfp4 ? "mxfp4" : "iq2_xs"), salt, 1);
        };
        const auto base = ns("sessions=1", "");
        CHECK(base.hex().size() == 32);
        CHECK(ns("sessions=4", "") == base);
        CHECK(ns("context_length=4096", "") == base);
        CHECK(ns("prefill.chunk_tokens=1024", "") == base);
        CHECK(ns("sessions=1", "x") != base);
        CHECK(ns("host.form=mxfp4", "") != base);
        CHECK(ttiom::engine::detail::prompt_cache_ns(iq2, "", 2) != base);  // kv_format
    }

    TEST_CASE("kv_identity: Qwen's at mxfp4 and at bfp8_b differ, each naming its Coded Pack; device_params' form") {
        const ModelDir dir = open_qwen_fixture("qwen4-model");
        const ttiom::engine::Model& qwen = ttiom::engine::model_by_id("qwen4");
        const auto identity = [&](const std::string& form) {
            return ttiom::engine::kv_identity(dir.manifest(), qwen.kv_files(form), form);
        };
        const std::string mx = identity("mxfp4"), b8 = identity("bfp8_b");
        CAPTURE(mx);
        CAPTURE(b8);
        CHECK(mx != b8);
        CHECK(mx.find("coded-pack.gguf:") != std::string::npos);
        CHECK(mx.find("coded-pack-bfp8.gguf:") == std::string::npos);
        CHECK(b8.find("coded-pack-bfp8.gguf:") != std::string::npos);
        CHECK(b8.ends_with("host.form=bfp8_b"));
        static const std::vector<ttiom::engine::HardwareRow> no_rows;
        ConfigOptions o;
        o.topology = smt16();
        o.model_dir_env = "/env/model";
        o.model = &qwen;
        o.hardware_rows = &no_rows;
        Config c(o);
        c.apply_set("host.form=bfp8_b");
        c.finish();
        CHECK(device_params(c).host_form == ttiom::host::FormKind::bfp8_b);
    }

    TEST_CASE("make_host_form bfp8_b: the BFP8_b pack's regions, one 24,576-B slot size, coded slots, its scratch") {
        const ModelDir dir = open_qwen_fixture("qwen4-model");
        const auto form = ttiom::engine::open_host_form(dir, ttiom::host::FormKind::bfp8_b, kMiniQwen);
        CHECK(form->kind() == ttiom::host::FormKind::bfp8_b);
        CHECK(form->slots_hold_coded_form());
        const ttiom::CodedPack& pack = dir.coded_pack_bfp8();
        for (int l = 0; l < pack.layers(); ++l) {
            for (int e = 0; e < pack.experts(); ++e) {
                const ttiom::FileRange r = form->locate(l, e);
                CHECK(r.file == static_cast<std::uint32_t>(ttiom::reader::Pack::coded));
                CHECK(r.offset == pack.expert(l, e).bytes.offset);
                CHECK(r.size == pack.expert(l, e).bytes.size);
                CHECK(r.size == 2 * 8192 + 4352);  // gate and up at the 4 KiB stride, then down's pages
                CHECK(form->slot_bytes(l, e) == 24576);
            }
        }
        CHECK(form->scratch_bytes(32) == ttiom::host::detail::bfp8_scratch_bytes(kMiniQwen, 32));
        CHECK(form->make_kernel(fixture_pool(), 32) != nullptr);
        // A MoeShape of other dims than the pack's matrices.
        ttiom::moe::MoeShape wide = kMiniQwen;
        wide.inter = 128;
        const auto other = ttiom::engine::open_host_form(dir, ttiom::host::FormKind::bfp8_b, wide);
        CHECK_THROWS_WITH_AS(
            (void)other->make_kernel(fixture_pool(), 32),
            doctest::Contains("layer 0 expert 0's gate is [64, 64]"),
            std::invalid_argument);
    }

    TEST_CASE("make_host_form bfp8_b: a Model Directory without coded-pack-bfp8.gguf names the converter step") {
        const ModelDir dir = open_qwen_fixture("qwen4-model-bf16");
        CHECK_THROWS_WITH_AS(
            (void)ttiom::engine::open_host_form(dir, ttiom::host::FormKind::bfp8_b, kMiniQwen),
            doctest::Contains("ttiom-convert coded-pack-bfp8"),
            ttiom::engine::DeviceError);
    }

    TEST_CASE("make_device_form: the pack and Hot kernel of each host.form on the mini Qwen and DeepSeek") {
        using ttiom::host::FormKind;
        const ModelDir qwen = open_qwen_fixture("qwen4-model");
        const ModelDir deepseek = open_fixture("model");
        for (const ModelDir* dir : {&qwen, &deepseek}) {
            for (const FormKind kind : {FormKind::iq2_xs, FormKind::mxfp4}) {
                const ttiom::moe::DeviceForm f = ttiom::moe::make_device_form(kind, *dir);
                CHECK(f.pack == &dir->coded_pack());
                CHECK(f.hot == &ttiom::ops::mxfp4_matmul);
            }
        }
        const ttiom::moe::DeviceForm f = ttiom::moe::make_device_form(FormKind::bfp8_b, qwen);
        CHECK(f.pack == &qwen.coded_pack_bfp8());
        CHECK(f.hot == &ttiom::ops::bfp8_slot_matmul);
        CHECK_THROWS_WITH(
            (void)ttiom::moe::make_device_form(FormKind::bfp8_b, deepseek),
            doctest::Contains("ttiom-convert coded-pack-bfp8"));
        CHECK_THROWS_WITH(
            (void)ttiom::moe::make_device_form(FormKind::bfp8_b, open_qwen_fixture("qwen4-model-bf16")),
            doctest::Contains("ttiom-convert coded-pack-bfp8"));
    }

    TEST_CASE("Replicas::open at bfp8_b: Pack::coded is coded-pack-bfp8.gguf, in the directory and in a Replica") {
        namespace fs = std::filesystem;
        const ModelDir dir = open_qwen_fixture("qwen4-model");
        const ttiom::CodedPack& bfp8 = dir.coded_pack_bfp8();
        const ttiom::test::TempDir tmp;
        const fs::path with = tmp.path("with"), without = tmp.path("without"), sys = tmp.path("sys");
        fs::create_directories(with);
        fs::create_directories(without);
        fs::create_symlink(fs::absolute(bfp8.reader(0).path()), with / "coded-pack-bfp8.gguf");
        fs::create_symlink(fs::absolute(dir.coded_pack().reader(0).path()), without / "coded-pack.gguf");
        const auto disk_of = [&](const fs::path& p) { return p.parent_path() == with ? "fake1n1" : "fake0n1"; };
        {
            const std::vector<fs::path> dirs{with};
            const auto reps = ttiom::reader::Replicas::open(dir, bfp8, dirs, sys, disk_of);
            const auto copies = reps.copies(ttiom::reader::Pack::coded);
            REQUIRE(copies.size() == 2);
            CHECK(copies[0].path == bfp8.reader(0).path());
            CHECK(copies[1].path == with / "coded-pack-bfp8.gguf");
        }
        const std::vector<fs::path> dirs{without};
        CHECK_THROWS_WITH(
            (void)ttiom::reader::Replicas::open(dir, bfp8, dirs, sys, disk_of),
            ("replica " + without.string() + ": holds no pack the manifest lists (coded-pack-bfp8.gguf)").c_str());
    }

    TEST_CASE("make_backend: constructs") {
        const ModelDir dir = open_fixture("model");
        const auto form =
            ttiom::engine::open_host_form(dir, ttiom::host::FormKind::iq2_xs, ttiom::test::kDeepSeekShape);
        const ttiom::moe::DeviceForm device_form = ttiom::moe::make_device_form(ttiom::host::FormKind::iq2_xs, dir);
        ttiom::reader::Reader reader(dir, {});
        const ttiom::HostCacheConfig host_config;
        CHECK(
            ttiom::moe::make_backend(
                ttiom::test::kDeepSeekShape,
                *form,
                device_form,
                fixture_pool(),
                ExpertCacheConfig{},
                reader,
                host_config) != nullptr);
    }
}
