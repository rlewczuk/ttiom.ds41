// SPDX-License-Identifier: Apache-2.0

// Regression tests for 3-slice stacked-tensor HostCache wiring in src/moe/ (FIX-MOE-STACKED-HOST-CACHE):
// multi-shard RealHost via make_host_seam, 3-slice DemandReads aggregation, 3-slice wave_reads (success,
// single-slice failure, partial submit refusal without hang), and prefill streaming ordered issue.

#include <doctest/doctest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../hostcache/host_cache_test.hpp"
#include "fakes.hpp"
#include "moe/adapters.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/perf/breakdown.hpp"
#include "ttiom/reader/reader.hpp"

namespace {

namespace hc = ::ttiom::test::hostcache;
using namespace ::ttiom::test::moe;
using Mode = ::ttiom::dense::Mode;
using ttiom::FileRange;
using ttiom::HostCacheConfig;
using ttiom::HostReads;
using ttiom::HostSlot;
using ttiom::reader::ByteClass;
using ttiom::reader::Pack;
using ttiom::reader::Priority;
using ttiom::reader::ReadRequest;
using ttiom::reader::ReadResult;

// Minimal HostForm whose experts span 4 shards of `pack` with 3 independent slices (gate, up, down) per expert.
class MultiShardForm final : public ttiom::host::HostForm {
public:
    MultiShardForm(Pack pack, int experts) : pack_(pack), experts_(experts) {}

    FileRange locate(int layer, int expert) const override { return locate_slices(layer, expert)[0]; }

    std::array<FileRange, 3> locate_slices(int layer, int expert) const override {
        const auto idx = static_cast<std::uint64_t>((layer * experts_) + expert);
        const auto base_shard = static_cast<std::uint32_t>(idx % 4);
        const auto next_shard = (base_shard + 1U) % 4U;
        const std::uint64_t off = (idx * 4096) + 128;  // intentionally non-4KiB-aligned
        return {
            FileRange{ttiom::reader::file_id(pack_, base_shard), off, 1024},
            FileRange{ttiom::reader::file_id(pack_, base_shard), off + 1024, 1536},
            FileRange{ttiom::reader::file_id(pack_, next_shard), off + 2560, 1280},
        };
    }

    std::uint64_t slot_bytes(int, int) const override { return 4096; }
    std::uint64_t scratch_bytes(int) const override { return 0; }
    std::unique_ptr<ttiom::host::HostKernel> make_kernel(ttiom::host::ThreadPool&, int) const override {
        throw std::logic_error("MultiShardForm: make_kernel unused");
    }

private:
    Pack pack_;
    int experts_;
};

// 40 * 384 stacked 3-slice records spanning 4 shards of `pack`, each expert 3 * 1024 = 3072 B (< 4096 B).
std::vector<std::array<FileRange, 3>> make_stacked_records(Pack pack) {
    const std::size_t n = std::size_t{kLayers} * 384;
    std::vector<std::array<FileRange, 3>> out;
    out.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        const auto shard = static_cast<std::uint32_t>(i % 4);
        const auto file = ttiom::reader::file_id(pack, shard);
        const std::uint64_t base = (i * 4096) + 64;
        out.push_back({
            FileRange{file, base, 1024},
            FileRange{file, base + 1024, 1024},
            FileRange{file, base + 2048, 1024},
        });
    }
    return out;
}

}  // namespace

TEST_CASE("MOE stacked: make_host_seam handles multi-shard slices, size sum, demand_result, and wave_reads") {
    constexpr int kTestLayers = 2;
    constexpr int kTestExperts = 8;

    auto run_for_pack = [](Pack pack) {
        MultiShardForm form(pack, kTestExperts);
        hc::FakeReads raw;
        ttiom::moe::DemandReads demand(raw, 3);

        ttiom::placement::HostBudget budget;
        budget.classes.push_back({.slot_bytes = 4096, .slots = 4, .reserve_floor = 2});
        budget.record_class.assign(static_cast<std::size_t>(kTestLayers * kTestExperts), 0);

        HostCacheConfig cfg;
        cfg.layers = kTestLayers;
        cfg.experts = kTestExperts;
        cfg.lock = false;

        auto seam = ttiom::moe::make_host_seam(budget, form, kTestLayers, kTestExperts, demand, cfg);

        // Expert (1, 3) has slices spanning shards 3 and 0: size() is sum of all 3, offset() is slice 0's.
        const auto want = form.locate_slices(1, 3);
        CHECK(seam->offset(1, 3) == want[0].offset);
        CHECK(seam->size(1, 3) == 1024 + 1536 + 1280);

        // Lease + demand submits all 3 slices contiguously and aggregates demand_result.
        const std::optional<HostSlot> slot_opt = seam->lease(1, 3);
        REQUIRE(slot_opt.has_value());
        const HostSlot slot = *slot_opt;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
        seam->demand(slot);

        const auto subs = raw.submitted();
        REQUIRE(subs.size() == 3);
        CHECK(subs[0].range == want[0]);
        CHECK(subs[1].range == want[1]);
        CHECK(subs[2].range == want[2]);
        CHECK(subs[0].dst.data() == slot.data);
        CHECK(subs[1].dst.data() == slot.data + 1024);
        CHECK(subs[2].dst.data() == slot.data + 1024 + 1536);

        raw.complete(subs[0].ticket, ReadResult::Status::done, 1024, 0.5, 1.0);
        CHECK_FALSE(seam->landed(slot).load());
        CHECK_FALSE(seam->demand_result(slot).has_value());
        raw.complete(subs[1].ticket, ReadResult::Status::done, 1536, 2.0, 1.5);
        CHECK_FALSE(seam->landed(slot).load());
        raw.complete(subs[2].ticket, ReadResult::Status::done, 1280, 1.0, 3.0);

        CHECK(seam->landed(slot).load());
        const auto res = seam->demand_result(slot);
        REQUIRE(res.has_value());
        CHECK(res->status == ReadResult::Status::done);  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
        CHECK(res->bytes == 1024 + 1536 + 1280);         // NOLINT(bugprone-unchecked-optional-access): REQUIREd
        CHECK(res->queue_ms == 2.0);                     // NOLINT(bugprone-unchecked-optional-access): REQUIREd
        CHECK(res->read_ms == 3.0);                      // NOLINT(bugprone-unchecked-optional-access): REQUIREd

        // wave_reads returns 3 coordinated requests that set landed only after all 3 finish.
        const auto wwant = form.locate_slices(0, 5);
        auto reqs = seam->wave_reads(slot, 0, 5);
        CHECK_FALSE(seam->landed(slot).load());
        for (std::size_t i = 0; i < 3; ++i) {
            CHECK(reqs[i].range == wwant[i]);
        }
        CHECK(reqs[0].dst.data() == slot.data);
        CHECK(reqs[1].dst.data() == slot.data + 1024);
        CHECK(reqs[2].dst.data() == slot.data + 1024 + 1536);

        reqs[0].done({0, ReadResult::Status::done, 1024, 0.1, 0.2});
        reqs[1].done({0, ReadResult::Status::done, 1536, 0.2, 0.3});
        CHECK_FALSE(seam->landed(slot).load());
        reqs[2].done({0, ReadResult::Status::done, 1280, 0.3, 0.4});
        CHECK(seam->landed(slot).load());
    };

    SUBCASE("Pack::coded (portable multi-shard GGUF)") { run_for_pack(Pack::coded); }
    SUBCASE("Pack::host (multi-shard host overlay)") { run_for_pack(Pack::host); }
}

TEST_CASE("MOE stacked: MoeStep 3-slice demand reads, wave reads, failure propagation, and streaming") {
    SUBCASE("leased demand reads and multi-wave 3-slice reads succeed across shards") {
        ttiom::perf::Breakdown bd;
        HostRig::Setup setup{
            .budget = hand_budget({{2, 2}, {12, 2}}, [](std::uint32_t i) { return static_cast<std::uint8_t>(i % 2); }),
            .records = {},
            .stacked_records = make_stacked_records(Pack::coded),
        };
        setup.options.breakdown = &bd;
        HostRig rig(std::move(setup));
        rig.world.on_cold_wait = [&rig](int) { rig.complete_demands(); };
        rig.prepare();

        Driver d = rig.driver();
        d.picks = [](int, std::int64_t, int j) { return 60 - (2 * j); };  // 50, 52, 54, 56, 58, 60 (class 0)
        d.run(Mode::Decode, 0, 1);

        // 2 leased + 4 wave experts per layer, 3 slices each.
        CHECK(rig.submits(ByteClass::demand) == 6 * 3 * kLayers);
        CHECK(rig.step->counters().offline_picks == kK * kLayers);
    }

    SUBCASE("single-slice wave failure propagates as demand read failure") {
        HostRig::Setup setup{
            .budget = hand_budget({{2, 2}, {12, 2}}, [](std::uint32_t i) { return static_cast<std::uint8_t>(i % 2); }),
            .records = {},
            .stacked_records = make_stacked_records(Pack::coded),
        };
        HostRig rig(std::move(setup));
        bool failed_one_wave_slice = false;
        rig.world.on_arrival = [&rig, &failed_one_wave_slice](int, int expert) {
            for (const auto& q : rig.reads.submitted()) {
                if (q.cls == ByteClass::fill) {
                    continue;
                }
                // Fail slice 1 (the middle slice) of wave expert 54 at layer 0; complete all other slices done.
                const std::uint64_t target_off = (std::uint64_t{54} * 4096) + 64 + 1024;
                if (!failed_one_wave_slice && expert == 54 && q.range.offset == target_off) {
                    if (rig.reads.try_complete(q.ticket, ReadResult::Status::failed, 0, 0.2, 0.3)) {
                        failed_one_wave_slice = true;
                    }
                } else {
                    rig.reads.try_complete(q.ticket, ReadResult::Status::done, q.range.size, 0.2, 0.3);
                }
            }
        };
        rig.world.on_cold_wait = [&rig](int) { rig.complete_demands(); };
        rig.prepare();

        Driver d = rig.driver();
        d.layers = 1;
        d.picks = [](int, std::int64_t, int j) { return 60 - (2 * j); };  // 50, 52 leased; 54..60 in waves
        CHECK_THROWS_WITH_AS(
            d.run(Mode::Decode, 0, 1), doctest::Contains("demand read failed (failed)"), std::runtime_error);
        CHECK(failed_one_wave_slice);
    }

    SUBCASE("partial wave_reader submit throw settles remaining slices without hanging") {
        // Throws on submit #8 (slice 1 of the first wave read, after 2 leased * 3 slices + wave slice 0).
        class ThrowOnNthSubmit final : public HostReads {
        public:
            ThrowOnNthSubmit(hc::FakeReads& inner, std::size_t fail_at) : inner_(inner), fail_at_(fail_at) {}
            ttiom::reader::Ticket submit(ReadRequest q) override {
                if (++count_ == fail_at_) {
                    throw std::runtime_error("simulated partial wave submit refusal");
                }
                return inner_.submit(std::move(q));
            }
            void raise(ttiom::reader::Ticket t, Priority p) override { inner_.raise(t, p); }
            bool cancel(ttiom::reader::Ticket t) override { return inner_.cancel(t); }
            int lanes(Pack p) const override { return inner_.lanes(p); }

        private:
            hc::FakeReads& inner_;
            std::size_t fail_at_;
            std::size_t count_ = 0;
        };

        hc::FakeReads backing;
        backing.set_lanes(64);
        ThrowOnNthSubmit flaky(backing, 8);

        HostRig::Setup setup{
            .budget = hand_budget({{2, 2}, {12, 2}}, [](std::uint32_t i) { return static_cast<std::uint8_t>(i % 2); }),
            .records = {},
            .stacked_records = make_stacked_records(Pack::host),
            .reads = &flaky,
        };
        HostRig rig(std::move(setup));
        const auto complete_all = [&backing] {
            for (const auto& q : backing.submitted()) {
                if (q.cls != ByteClass::fill) {
                    backing.try_complete(q.ticket, ReadResult::Status::done, q.range.size, 0.1, 0.2);
                }
            }
        };
        rig.world.on_arrival = [&](int, int) { complete_all(); };
        rig.world.on_cold_wait = [&](int) { complete_all(); };
        rig.prepare();

        Driver d = rig.driver();
        d.layers = 1;
        d.picks = [](int, std::int64_t, int j) { return 60 - (2 * j); };
        CHECK_THROWS_WITH_AS(
            d.run(Mode::Decode, 0, 1), doctest::Contains("demand read failed (failed)"), std::runtime_error);
    }

    SUBCASE("prefill streaming ordered issue submits 3 slices per expert in ascending expert order") {
        HostRig::Setup setup{
            .budget = hand_budget({{4, 4}, {4, 4}}, [](std::uint32_t i) { return static_cast<std::uint8_t>(i % 2); }),
            .records = {},
            .stacked_records = make_stacked_records(Pack::coded),
        };
        setup.options.stream_slots = 2;
        HostRig rig(std::move(setup));
        rig.world.cold_waves_held = true;
        rig.world.on_cold_wait = [&rig](int) { rig.complete_demands(); };
        rig.prepare();

        Driver d = rig.driver();
        d.layers = 1;
        d.picks = [](int, std::int64_t, int j) { return 60 - (2 * j); };  // 50, 52, 54, 56, 58, 60 (class 0)
        d.run(Mode::Prefill, 0, kChunk);

        CHECK(rig.submits(ByteClass::demand) == 6 * 3);
        std::vector<int> submitted_experts;
        for (const std::string& e : rig.world.log) {
            if (e.rfind("reader_submit 0 ", 0) == 0) {
                submitted_experts.push_back(std::stoi(e.substr(16)));
            }
        }
        const std::vector<int> want = {50, 50, 50, 52, 52, 52, 54, 54, 54, 56, 56, 56, 58, 58, 58, 60, 60, 60};
        CHECK(submitted_experts == want);
    }
}
