// SPDX-License-Identifier: Apache-2.0

// device_params against docs/engine.md, ledger_inputs, open_host_form, reader_diag, kv_identity, and
// moe::make_backend on portable GGUF fixtures (convert_portable_gguf) and synthetic ISTA overlays.

#include <doctest/doctest.h>
#include <pthread.h>
#include <sched.h>
#include <stdlib.h>  // mkdtemp

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "engine/memory_ledger.hpp"
#include "engine/prompt_cache.hpp"
#include "gguf_writer.hpp"
#include "models/deepseek/model.hpp"
#include "moe/adapters.hpp"
#include "reader/calibration.hpp"
#include "temp_dir.hpp"
#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/engine/device_backend.hpp"
#include "ttiom/engine/hardware_defaults.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/hostcache/host_cache.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/moe/moe_shape.hpp"
#include "ttiom/reader/reader.hpp"
#include "ttiom/reader/replicas.hpp"

using ttiom::ExpertCacheConfig;
using ttiom::GgufSet;
using ttiom::engine::Config;
using ttiom::engine::ConfigOptions;
using ttiom::engine::CpuTopology;
using ttiom::engine::device_params;
using ttiom::engine::DeviceParams;
using ttiom::engine::make_cold_pool;
using ttiom::engine::slot_floor_failure;
using ttiom::engine::sweeps_run;

namespace {

const std::filesystem::path portable_dir{TTIOM_CONVERT_PORTABLE_DIR};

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
    o.model_env = "/env/model.gguf";
    o.host_model_env = "";
    o.hardware_rows = &no_rows;
    Config c(o);
    for (const char* s : sets) {
        c.apply_set(s);
    }
    c.finish();
    return c;
}

constexpr std::size_t kMiB = std::size_t{1} << 20;

GgufSet open_portable_single() { return GgufSet(portable_dir / "single.gguf"); }

ttiom::moe::MoeShape shape_of(const GgufSet& set) {
    return {
        .layers = set.layers(),
        .experts = set.experts(),
        .k = 2,
        .dim = static_cast<int>(set.hidden_size()),
        .inter = static_cast<int>(set.intermediate_size()),
        .swiglu_limit = 7.0f};
}

// Writes a minimal synthetic overlay GGUF matching (layers, experts, dim, inter) with the given GGML quant type.
std::filesystem::path write_overlay(
    const std::filesystem::path& path,
    int layers,
    int experts,
    std::uint64_t dim,
    std::uint64_t inter,
    ttiom::gguf::Type type = ttiom::gguf::Type::IQ2_XS,
    std::string_view arch = "deepseek41") {
    ttiom::test::GgufWriter w;
    w.set_alignment(32);
    w.add_string("general.architecture", std::string(arch));
    w.add_u32(std::string(arch) + ".block_count", static_cast<std::uint32_t>(layers));
    w.add_u32(std::string(arch) + ".expert_count", static_cast<std::uint32_t>(experts));
    w.add_u32(std::string(arch) + ".embedding_length", static_cast<std::uint32_t>(dim));
    w.add_u32(std::string(arch) + ".expert_feed_forward_length", static_cast<std::uint32_t>(inter));
    const ttiom::gguf::TypeTraits tr = ttiom::gguf::traits(type);
    const auto tensor_bytes = [&](std::uint64_t ne0, std::uint64_t ne1, std::uint64_t ne2) {
        return (ne0 / tr.block_elems) * tr.block_bytes * ne1 * ne2;
    };
    const std::uint64_t gate_bytes = tensor_bytes(dim, inter, static_cast<std::uint64_t>(experts));
    const std::uint64_t down_bytes = tensor_bytes(inter, dim, static_cast<std::uint64_t>(experts));
    const std::vector<std::byte> gate_data(gate_bytes, std::byte{0});
    const std::vector<std::byte> down_data(down_bytes, std::byte{0});
    for (int l = 0; l < layers; ++l) {
        const std::string pfx = "blk." + std::to_string(l) + ".";
        w.add_tensor(pfx + "ffn_gate_exps.weight", type, {dim, inter, static_cast<std::uint64_t>(experts)}, gate_data);
        w.add_tensor(pfx + "ffn_up_exps.weight", type, {dim, inter, static_cast<std::uint64_t>(experts)}, gate_data);
        w.add_tensor(pfx + "ffn_down_exps.weight", type, {inter, dim, static_cast<std::uint64_t>(experts)}, down_data);
    }
    w.write(path);
    return path;
}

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
        const Config c = with_sets({"model=/nonexistent/deepseek-v41-00001-of-00004.gguf"});
        const DeviceParams p = device_params(c);
        CHECK(p.model == std::filesystem::path("/nonexistent/deepseek-v41-00001-of-00004.gguf"));
        CHECK(p.host_model.empty());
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
        CHECK(p.reader.calibration_file.string().ends_with("/.cache/ttiom/reader-calibration.json"));
        CHECK_FALSE(p.reader.warn);
        CHECK(p.placement.policy == "tiered");
        CHECK(p.placement.profile.shipped.empty());
        CHECK(p.placement.profile.learned.string().ends_with("/.cache/ttiom/deepseek-v41.usage-profile.learned"));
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
            "model=/m.gguf",
            "host_model=/h.gguf",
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
            "reader.calibration_file=/tmp/cal.json",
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
            "perf.breakdown=false",
            "perf.sync_segments=true",
        });
        const DeviceParams p = device_params(c);
        CHECK(p.model == std::filesystem::path("/m.gguf"));
        CHECK(p.host_model == std::filesystem::path("/h.gguf"));
        CHECK(p.dense.context_length == 4096);
        CHECK(p.dense.chunk_tokens == 512);
        CHECK(p.device.device_id == 1);
        CHECK(p.reader.cards == std::vector<int>{1});
        CHECK(p.reader.calibration_file == std::filesystem::path("/tmp/cal.json"));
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
        const Config c = with_sets({"model=/m.gguf", "cache.budget_mib=5000", "placement.profile.shipped=/s/p"});
        const DeviceParams p = device_params(c);
        CHECK(p.cache.budget_mib == std::optional<std::uint64_t>(5000));
        CHECK(p.profile.shipped == std::filesystem::path("/s/p"));
        CHECK(p.placement.profile.shipped == std::filesystem::path("/s/p"));
        CHECK(!device_params(with_sets({"model=/m.gguf", "cache.budget_mib=5000", "cache.budget_mib=auto"}))
                   .cache.budget_mib.has_value());
    }

    TEST_CASE("device_params: sessions and the per-session context_length") {
        const DeviceParams p = device_params(with_sets({"model=/m.gguf", "sessions=4", "context_length=16384"}));
        CHECK(p.dense.sessions == 4);
        CHECK(p.dense.context_length == 16384);
        CHECK(device_params(with_sets({"model=/m.gguf"})).dense.sessions == 1);
        CHECK(p.sessions == 4);
        CHECK(device_params(with_sets({"model=/m.gguf"})).sessions == 1);
    }

    TEST_CASE("device_params: the KV sets are sessions + prompt_cache.device.sessions while the cache is on") {
        const auto check = [](const DeviceParams& p, int running, int kv) {
            CHECK(p.sessions == running);
            CHECK(p.dense.sessions == kv);
        };
        check(device_params(with_sets({"model=/m.gguf"})), 1, 1);
        check(device_params(with_sets({"model=/m.gguf", "prompt_cache.device.sessions=2"})), 1, 3);
        check(device_params(with_sets({"model=/m.gguf", "sessions=4", "prompt_cache.device.sessions=2"})), 4, 6);
        check(device_params(with_sets({"model=/m.gguf", "prompt_cache.device.sessions=2", "reproducible=true"})), 1, 1);
        check(
            device_params(with_sets(
                {"model=/m.gguf", "sessions=2", "prompt_cache.device.sessions=2", "prompt_cache.host.mib=0"})),
            2,
            2);
        check(
            device_params(with_sets(
                {"model=/m.gguf",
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
        CHECK(run({"model=/m.gguf"}));
        CHECK(run({"model=/m.gguf", "sessions=2"}));
        CHECK(run({"model=/m.gguf", "reproducible=true"}));
        CHECK(run(
            {"model=/m.gguf",
             "reproducible=true",
             "prompt_cache.reproducible=true",
             "prompt_cache.device.sessions=1"}));
        CHECK_FALSE(run({"model=/m.gguf", "reproducible=true", "sessions=2"}));
        CHECK_FALSE(run(
            {"model=/m.gguf",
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

    TEST_CASE("ledger_inputs: Promotion staging, lossless MXFP4 vs ISTA overlay flags, scratch, and floor") {
        const GgufSet main = open_portable_single();
        const ttiom::moe::MoeShape shape = shape_of(main);
        ttiom::test::TempDir tmp;
        const GgufSet overlay(write_overlay(
            tmp.path("ista.gguf"), main.layers(), main.experts(), main.hidden_size(), main.intermediate_size()));
        const ttiom::reader::Reader reader(main, &overlay, {});

        // Lossless MXFP4 from main: copies_feed_promotions = true, Pack::coded lanes.
        const auto main_form = ttiom::engine::open_host_form(main, nullptr, shape);
        CHECK(main_form->copies_feed_promotions());
        for (const char* part : {"reader.part_kib=4096", "reader.part_kib=68", "reader.part_kib=204"}) {
            CAPTURE(part);
            const DeviceParams p = device_params(with_sets({"model=/m.gguf", part}));
            CHECK(
                ttiom::engine::ledger_inputs(p, 0, ttiom::engine::CapSource::set, main, *main_form, reader)
                    .promotion_staging_bytes == ttiom::ExpertCache::staging_bytes(p.cache));
        }
        {
            const DeviceParams p =
                device_params(with_sets({"model=/m.gguf", "host.cpus=4-6", "prefill.chunk_tokens=512"}));
            const ttiom::engine::LedgerInputs in =
                ttiom::engine::ledger_inputs(p, 0, ttiom::engine::CapSource::set, main, *main_form, reader);
            CHECK(in.copies_feed_promotions);
            CHECK(in.sweep_row_scratch == main_form->sweep_row_scratch());
            CHECK(in.host_form_scratch == main_form->scratch_bytes(512));
            CHECK(in.reserve_floor == reader.lanes(ttiom::reader::Pack::coded) + p.pool.cpus.size());
        }

        // Overlay ISTA from host_model: copies_feed_promotions = false, Pack::host lanes.
        const auto overlay_form = ttiom::engine::open_host_form(main, &overlay, shape);
        CHECK_FALSE(overlay_form->copies_feed_promotions());
        for (const char* cpus : {"host.cpus=4-6", "host.cpus=4-11"}) {
            CAPTURE(cpus);
            const DeviceParams p =
                device_params(with_sets({"model=/m.gguf", "host_model=/h.gguf", cpus, "prefill.chunk_tokens=512"}));
            const ttiom::engine::LedgerInputs in =
                ttiom::engine::ledger_inputs(p, 0, ttiom::engine::CapSource::set, main, *overlay_form, reader);
            REQUIRE(
                in.slot_bytes.size() ==
                static_cast<std::size_t>(main.layers()) * static_cast<std::size_t>(main.experts()));
            for (int l = 0; l < main.layers(); ++l) {
                for (int e = 0; e < main.experts(); ++e) {
                    CHECK(
                        in.slot_bytes[(static_cast<std::size_t>(l) * main.experts()) + e] ==
                        overlay_form->slot_bytes(l, e));
                }
            }
            CHECK(in.host_form_scratch == overlay_form->scratch_bytes(512));
            CHECK(in.sweep_row_scratch == overlay_form->sweep_row_scratch());
            CHECK(reader.lanes(ttiom::reader::Pack::host) > 0);
            CHECK(in.reserve_floor == reader.lanes(ttiom::reader::Pack::host) + p.pool.cpus.size());
            CHECK_FALSE(in.copies_feed_promotions);
        }
        // An explicit prefill.stream_slots above lanes + workers raises the floor; one below leaves it.
        for (const auto& [slots, raised] :
             {std::pair{"prefill.stream_slots=40", true}, {"prefill.stream_slots=2", false}}) {
            CAPTURE(slots);
            const DeviceParams p = device_params(with_sets({"model=/m.gguf", "host.cpus=4-6", slots}));
            const ttiom::engine::LedgerInputs in =
                ttiom::engine::ledger_inputs(p, 0, ttiom::engine::CapSource::set, main, *overlay_form, reader);
            CHECK(in.reserve_floor == (raised ? 40u : reader.lanes(ttiom::reader::Pack::host) + 3u));
        }

        // S is sessions + prompt_cache.device.sessions while cache is wanted.
        const auto S = [&](std::initializer_list<const char*> sets) {
            return ttiom::engine::ledger_inputs(
                       device_params(with_sets(sets)), 0, ttiom::engine::CapSource::set, main, *main_form, reader)
                .sessions;
        };
        CHECK(S({"model=/m.gguf"}) == 1);
        CHECK(S({"model=/m.gguf", "prompt_cache.device.sessions=2"}) == 3);
        CHECK(S({"model=/m.gguf", "prompt_cache.device.sessions=2", "reproducible=true"}) == 1);
    }

    TEST_CASE("resolve_stream_slots: \"auto\" is reader lanes + Cold Expert workers; an explicit value as it is") {
        using ttiom::engine::resolve_stream_slots;
        CHECK(resolve_stream_slots(std::nullopt, 1, 6) == 7);
        CHECK(resolve_stream_slots(std::nullopt, 1, 14) == 15);
        CHECK(resolve_stream_slots(std::nullopt, 9, 6) == 15);
        CHECK(resolve_stream_slots(std::nullopt, 9, 14) == 23);
        CHECK(resolve_stream_slots(std::nullopt, 1, 0) == 2);
        CHECK(resolve_stream_slots(5, 9, 14) == 5);
        CHECK(resolve_stream_slots(std::nullopt, 12, 12) == 24);
    }

    TEST_CASE("open_host_form: incompatible overlay and unregistered quant fail fast with host_form DeviceError") {
        const GgufSet main = open_portable_single();
        const ttiom::moe::MoeShape shape = shape_of(main);
        ttiom::test::TempDir tmp;

        // Wrong expert count fails validate_overlay.
        const GgufSet wrong_experts(write_overlay(
            tmp.path("wrong-experts.gguf"),
            main.layers(),
            main.experts() + 1,
            main.hidden_size(),
            main.intermediate_size()));
        try {
            (void)ttiom::engine::open_host_form(main, &wrong_experts, shape);
            FAIL("open_host_form did not throw for wrong experts");
        } catch (const ttiom::engine::DeviceError& e) {
            const std::string what = e.what();
            CAPTURE(what);
            CHECK(what.rfind("host_form: ", 0) == 0);
            CHECK(what.find("expert") != std::string::npos);
        }

        // Unregistered quant type (F16) fails QuantRegistry lookup.
        const GgufSet bad_quant(write_overlay(
            tmp.path("bad-quant.gguf"),
            main.layers(),
            main.experts(),
            main.hidden_size(),
            main.intermediate_size(),
            ttiom::gguf::Type::F16));
        try {
            (void)ttiom::engine::open_host_form(main, &bad_quant, shape);
            FAIL("open_host_form did not throw for unregistered quant");
        } catch (const ttiom::engine::DeviceError& e) {
            const std::string what = e.what();
            CAPTURE(what);
            CHECK(what.rfind("host_form: ", 0) == 0);
        }
    }

    TEST_CASE(
        "reader_diag: the choice and each drive's disk, model, depth, rate_bps, card_links, packs, engram, copies") {
        namespace fs = std::filesystem;
        using nlohmann::json;
        const GgufSet main = open_portable_single();
        ttiom::test::TempDir tmp_holder;
        const fs::path tmp(tmp_holder.path(""));
        const GgufSet host(write_overlay(
            tmp / "host.gguf", main.layers(), main.experts(), main.hidden_size(), main.intermediate_size()));
        const fs::path rep = tmp / "replica", sysfs = tmp / "sys";
        fs::create_directories(rep);
        const fs::path main_path = main.shard_paths()[0];
        const fs::path host_path = host.shard_paths()[0];
        fs::create_symlink(fs::absolute(main_path), rep / main_path.filename());
        fs::create_symlink(fs::absolute(host_path), rep / host_path.filename());
        fs::create_directories(sysfs / "block/fake1n1/device");
        std::ofstream(sysfs / "block/fake1n1/device/model") << "FAKE SSD\n";
        std::ofstream(sysfs / "block/fake1n1/device/serial") << "S1\n";
        const fs::path cal_file = tmp / "reader-calibration.json";
        ttiom::reader::calibration::write_entry(
            cal_file,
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
        const std::vector<fs::path> dirs{rep};
        const auto reps = ttiom::reader::Replicas::open(main, &host, dirs, sysfs, [&](const fs::path& p) {
            return p.parent_path() == rep ? "fake1n1" : "fake0n1";
        });
        ttiom::reader::ReaderConfig base_cfg;
        base_cfg.calibration_file = cal_file;
        const ttiom::reader::Reader r(reps.files(), base_cfg);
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
               {{{"pack", "coded"}, {"path", main_path.string()}}, {{"pack", "host"}, {"path", host_path.string()}}}},
              {"cache", json::array()}},
             {{"disk", "fake1n1"},
              {"model", "FAKE SSD"},
              {"depth", 3},
              {"rate_bps", 2.5e9},
              {"card_links", 0},
              {"packs", {"coded", "host"}},
              {"engram", false},
              {"copies",
               {{{"pack", "coded"}, {"path", (rep / main_path.filename()).string()}},
                {{"pack", "host"}, {"path", (rep / host_path.filename()).string()}}}},
              {"cache", json::array()}}});
        CHECK(d["reader"]["drives"] == want);
        CHECK(ttiom::engine::reader_diag(r, reps, true)["reader"]["choice"] == "round_robin");

        const fs::path own = tmp / "pc-own", shared = tmp / "pc-shared";
        fs::create_directories(own);
        fs::create_directories(shared);
        ttiom::reader::ReaderFiles files = reps.files();
        files.disk_of = [&](const fs::path& p) {
            return p == own ? "fake2n1" : p.parent_path() == rep ? "fake1n1" : "fake0n1";
        };
        ttiom::reader::ReaderConfig cfg = base_cfg;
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

    TEST_CASE("kv_identity: sorted shard fingerprints of main and optional host_model; prompt_cache_ns sensitivity") {
        const GgufSet main = open_portable_single();
        ttiom::test::TempDir tmp;
        const GgufSet host(write_overlay(
            tmp.path("host.gguf"), main.layers(), main.experts(), main.hidden_size(), main.intermediate_size()));
        const GgufSet host2(write_overlay(
            tmp.path("host2.gguf"),
            main.layers(),
            main.experts(),
            main.hidden_size(),
            main.intermediate_size(),
            ttiom::gguf::Type::IQ2_S));

        const std::string id_main = ttiom::engine::kv_identity(main);
        const std::string id_overlay = ttiom::engine::kv_identity(main, &host);
        const std::string id_overlay2 = ttiom::engine::kv_identity(main, &host2);
        CHECK(id_main.rfind("main:single.gguf:", 0) == 0);
        CHECK(id_main.find("host.form") == std::string::npos);
        CHECK(id_overlay.rfind(id_main + "\nhost:host.gguf:", 0) == 0);
        CHECK(id_overlay != id_main);
        CHECK(id_overlay2 != id_overlay);

        const auto ns_main = ttiom::engine::detail::prompt_cache_ns(id_main, "", 1);
        CHECK(ns_main.hex().size() == 32);
        CHECK(ttiom::engine::detail::prompt_cache_ns(id_main, "x", 1) != ns_main);
        CHECK(ttiom::engine::detail::prompt_cache_ns(id_overlay, "", 1) != ns_main);
        CHECK(
            ttiom::engine::detail::prompt_cache_ns(id_overlay2, "", 1) !=
            ttiom::engine::detail::prompt_cache_ns(id_overlay, "", 1));
        CHECK(ttiom::engine::detail::prompt_cache_ns(id_main, "", 2) != ns_main);
    }

    TEST_CASE("make_backend: constructs with GgufSet") {
        const GgufSet main = open_portable_single();
        const ttiom::moe::MoeShape shape = shape_of(main);
        const auto form = ttiom::engine::open_host_form(main, nullptr, shape);
        ttiom::reader::Reader reader(main, nullptr, {});
        const ttiom::HostCacheConfig host_config;
        CHECK(
            ttiom::moe::make_backend(shape, *form, main, fixture_pool(), ExpertCacheConfig{}, reader, host_config) !=
            nullptr);
    }

    TEST_CASE("open_usage_profile: optional default shipped fallback to uniform, present default, explicit missing") {
        namespace fs = std::filesystem;
        const GgufSet base = open_portable_single();
        const ttiom::moe::MoeShape shape = shape_of(base);
        ttiom::test::TempDir tmp;
        const fs::path model_path = tmp.path("model.gguf");
        fs::create_symlink(fs::absolute(base.shard_paths()[0]), model_path);
        const GgufSet main(model_path);

        // 1. Default (shipped empty) with no usage-profile.shipped next to model: uniform heat + diag.
        std::vector<nlohmann::json> diags;
        ttiom::placement::ProfileOptions opts;
        opts.learned = tmp.path("learned");
        const auto uniform =
            ttiom::engine::open_usage_profile(opts, main, shape, [&](const nlohmann::json& j) { diags.push_back(j); });
        REQUIRE(uniform != nullptr);
        CHECK(uniform->layers() == main.layers());
        CHECK(uniform->experts() == main.experts());
        CHECK(uniform->k() == static_cast<std::uint32_t>(shape.k));
        for (const std::uint64_t c : uniform->counts(0)) {
            CHECK(c == 1);
        }
        REQUIRE(diags.size() == 1);
        CHECK(diags[0].at("usage_profile").at("shipped") == "uniform");
        CHECK(diags[0].at("usage_profile").at("missing") == tmp.path("usage-profile.shipped"));

        // 2. Default (shipped empty) with usage-profile.shipped next to model: loads shipped counts, no uniform diag.
        const fs::path shipped_path = tmp.path("usage-profile.shipped");
        {
            ttiom::placement::ProfileOptions seed;
            seed.learned = shipped_path;
            seed.layers = static_cast<std::uint16_t>(main.layers());
            seed.experts = static_cast<std::uint16_t>(main.experts());
            seed.k = static_cast<std::uint32_t>(shape.k);
            auto prof = ttiom::placement::UsageProfile::load(seed);
            const std::vector<ttiom::placement::Expert> picks(static_cast<std::size_t>(shape.k), 0);
            prof.count({.tokens = 1, .layer = 0, .experts = picks});
            REQUIRE(prof.save());
        }
        diags.clear();
        const auto shipped =
            ttiom::engine::open_usage_profile(opts, main, shape, [&](const nlohmann::json& j) { diags.push_back(j); });
        REQUIRE(shipped != nullptr);
        CHECK(diags.empty());
        CHECK(shipped->counts(0)[0] == static_cast<std::uint64_t>(shape.k));
        CHECK(shipped->counts(0)[1] == 0);

        // 3. Explicit missing placement.profile.shipped fails fast with DeviceError naming the path.
        opts.shipped = tmp.path("does-not-exist.shipped");
        try {
            (void)ttiom::engine::open_usage_profile(opts, main, shape);
            FAIL("open_usage_profile did not throw for explicit missing shipped path");
        } catch (const ttiom::engine::DeviceError& e) {
            const std::string what = e.what();
            CAPTURE(what);
            CHECK(what.rfind("usage profile: ", 0) == 0);
            CHECK(what.find("does-not-exist.shipped") != std::string::npos);
        }
    }
}
