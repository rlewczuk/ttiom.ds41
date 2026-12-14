// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "gguf_writer.hpp"
#include "host_cache_test.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/hostcache/host_cache.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/moe/moe_shape.hpp"
#include "ttiom/reader/reader.hpp"

namespace {

namespace fs = std::filesystem;
namespace hc = ttiom::test::hostcache;
using namespace ttiom;
using ttiom::test::GgufWriter;

struct TempDir {
    fs::path path;
    explicit TempDir(const char* name) {
        static std::atomic<int> seq{0};
        path = fs::temp_directory_path() /
               ("ttiom-hostcache-stacked-" + std::string(name) + "-" + std::to_string(seq.fetch_add(1)));
        fs::remove_all(path);
        fs::create_directories(path);
    }
    ~TempDir() { fs::remove_all(path); }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

// Lightweight fake HostReads for stacked-slice unit tests (supports manual out-of-order completion,
// partial failure, raise/cancel tracking, and mid-group submit refusal with auto-cancel completion).
class StackedFakeReads final : public HostReads {
public:
    struct Entry {
        reader::Ticket ticket;
        reader::ReadRequest req;
        bool completed = false;
    };

    reader::Ticket submit(reader::ReadRequest q) override {
        const std::lock_guard lock(m_);
        ++submit_calls_;
        if (fail_on_call_ > 0 && submit_calls_ == fail_on_call_) {
            throw std::invalid_argument("synthetic mid-group submit refusal");
        }
        const reader::Ticket t = next_++;
        submitted_.push_back({t, q.range, q.dst, q.priority, q.cls});
        entries_.push_back({t, std::move(q), false});
        return t;
    }

    void raise(reader::Ticket t, reader::Priority p) override {
        const std::lock_guard lock(m_);
        raised_.emplace_back(t, p);
    }

    bool cancel(reader::Ticket t) override {
        std::function<void(const reader::ReadResult&)> cb;
        {
            const std::lock_guard lock(m_);
            cancelled_.push_back(t);
            if (complete_on_cancel_) {
                for (Entry& e : entries_) {
                    if (e.ticket == t && !e.completed) {
                        e.completed = true;
                        cb = e.req.done;
                        break;
                    }
                }
            }
        }
        if (cb) {
            cb({t, reader::ReadResult::Status::cancelled, 0, 0.0, 0.0});
        }
        return true;
    }

    int lanes(reader::Pack) const override { return 4; }

    void complete(
        reader::Ticket t,
        reader::ReadResult::Status status = reader::ReadResult::Status::done,
        std::byte fill_byte = std::byte{0}) {
        std::function<void(const reader::ReadResult&)> cb;
        std::uint64_t bytes = 0;
        {
            const std::lock_guard lock(m_);
            for (Entry& e : entries_) {
                if (e.ticket == t && !e.completed) {
                    e.completed = true;
                    if (status == reader::ReadResult::Status::done) {
                        std::fill(e.req.dst.begin(), e.req.dst.end(), fill_byte);
                        bytes = e.req.dst.size();
                    }
                    cb = e.req.done;
                    break;
                }
            }
        }
        REQUIRE(cb != nullptr);
        cb({t, status, bytes, 0.5, 1.5});
    }

    void complete_all_open(std::byte fill_byte = std::byte{0x5A}) {
        std::vector<reader::Ticket> open;
        {
            const std::lock_guard lock(m_);
            for (const Entry& e : entries_) {
                if (!e.completed) {
                    open.push_back(e.ticket);
                }
            }
        }
        for (reader::Ticket t : open) {
            complete(t, reader::ReadResult::Status::done, fill_byte);
        }
    }

    void fail_on_submit_call(int call_number) {
        const std::lock_guard lock(m_);
        fail_on_call_ = call_number;
        complete_on_cancel_ = true;
    }

    struct Rec {
        reader::Ticket ticket;
        FileRange range;
        std::span<std::byte> dst;
        reader::Priority priority;
        reader::ByteClass cls;
    };
    std::vector<Rec> submitted() const {
        const std::lock_guard lock(m_);
        return submitted_;
    }
    std::vector<std::pair<reader::Ticket, reader::Priority>> raised() const {
        const std::lock_guard lock(m_);
        return raised_;
    }
    std::vector<reader::Ticket> cancelled() const {
        const std::lock_guard lock(m_);
        return cancelled_;
    }

private:
    mutable std::mutex m_;
    reader::Ticket next_ = 1;
    int submit_calls_ = 0;
    int fail_on_call_ = 0;
    bool complete_on_cancel_ = false;
    std::vector<Entry> entries_;
    std::vector<Rec> submitted_;
    std::vector<std::pair<reader::Ticket, reader::Priority>> raised_;
    std::vector<reader::Ticket> cancelled_;
};

std::vector<std::array<FileRange, 3>> make_slices(std::uint16_t layers, std::uint16_t experts) {
    std::vector<std::array<FileRange, 3>> out;
    out.reserve(static_cast<std::size_t>(layers) * experts);
    for (std::uint32_t e = 0; e < static_cast<std::uint32_t>(layers) * experts; ++e) {
        // Unaligned 32 B offsets and non-4 KiB sizes across shards 0 and 1 of Pack::coded.
        const std::uint64_t base = 64 + static_cast<std::uint64_t>(e) * 4096;
        out.push_back({
            FileRange{reader::file_id(reader::Pack::coded, 0), base, 1024},
            FileRange{reader::file_id(reader::Pack::coded, 0), base + 1056, 1024},
            FileRange{reader::file_id(reader::Pack::coded, 1), base + 2112, 1536},
        });
    }
    return out;
}

placement::HostBudget make_budget(std::uint16_t layers, std::uint16_t experts, std::uint32_t slots = 6) {
    placement::HostBudget b;
    b.classes = {{.slot_bytes = 4096, .slots = slots, .reserve_floor = 2}};
    b.record_class.assign(static_cast<std::size_t>(layers) * experts, 0);
    return b;
}

TEST_SUITE("hostcache_stacked_slices") {
    TEST_CASE("out-of-order completion sets landed only after all 3 slices finish") {
        StackedFakeReads reads;
        const auto slices = make_slices(1, 4);
        const auto budget = make_budget(1, 4);
        const HostCacheConfig cfg{.layers = 1, .experts = 4, .lock = false};
        HostCache cache(budget, slices, reads, cfg);

        const auto slot = cache.lease(0, 1);
        REQUIRE(slot.has_value());
        CHECK(!cache.landed(*slot).load(std::memory_order_acquire));

        cache.demand(*slot);
        const auto sub = reads.submitted();
        REQUIRE(sub.size() == 3);
        CHECK(sub[0].dst.data() == slot->data);
        CHECK(sub[0].dst.size() == 1024);
        CHECK(sub[1].dst.data() == slot->data + 1024);
        CHECK(sub[1].dst.size() == 1024);
        CHECK(sub[2].dst.data() == slot->data + 2048);
        CHECK(sub[2].dst.size() == 1536);

        // Complete out of order: slice 2, then slice 0, then slice 1
        reads.complete(sub[2].ticket, reader::ReadResult::Status::done, std::byte{0x33});
        CHECK(!cache.landed(*slot).load(std::memory_order_acquire));
        reads.complete(sub[0].ticket, reader::ReadResult::Status::done, std::byte{0x11});
        CHECK(!cache.landed(*slot).load(std::memory_order_acquire));
        reads.complete(sub[1].ticket, reader::ReadResult::Status::done, std::byte{0x22});
        CHECK(cache.landed(*slot).load(std::memory_order_acquire));
        CHECK(!cache.failed(*slot));

        // Verify contiguous assembly [gate | up | down]
        CHECK(slot->data[0] == std::byte{0x11});
        CHECK(slot->data[1023] == std::byte{0x11});
        CHECK(slot->data[1024] == std::byte{0x22});
        CHECK(slot->data[2047] == std::byte{0x22});
        CHECK(slot->data[2048] == std::byte{0x33});
        CHECK(slot->data[3583] == std::byte{0x33});
    }

    TEST_CASE("partial slice failure marks slot failed and commit warns and frees it") {
        StackedFakeReads reads;
        const auto slices = make_slices(1, 4);
        const auto budget = make_budget(1, 4);
        int warns = 0;
        HostCacheConfig cfg{.layers = 1, .experts = 4, .lock = false};
        cfg.warn = [&](std::string_view code, std::string_view) {
            if (code == "host_load_failed") {
                ++warns;
            }
        };
        HostCache cache(budget, slices, reads, cfg);

        const auto slot = cache.lease(0, 2);
        REQUIRE(slot.has_value());
        cache.demand(*slot);
        const auto sub = reads.submitted();
        REQUIRE(sub.size() == 3);

        reads.complete(sub[0].ticket, reader::ReadResult::Status::done, std::byte{0x11});
        reads.complete(sub[1].ticket, reader::ReadResult::Status::failed);
        CHECK(!cache.landed(*slot).load(std::memory_order_acquire));
        reads.complete(sub[2].ticket, reader::ReadResult::Status::done, std::byte{0x33});
        CHECK(cache.landed(*slot).load(std::memory_order_acquire));
        CHECK(cache.failed(*slot));

        (void)cache.commit();
        CHECK(warns == 1);
        CHECK(!cache.find(0, 2).has_value());
    }

    TEST_CASE("raise and cancel fan out to all 3 slice tickets") {
        StackedFakeReads reads;
        const auto slices = make_slices(1, 4);
        const auto budget = make_budget(1, 4);
        const HostCacheConfig cfg{.layers = 1, .experts = 4, .lock = false};
        HostCache cache(budget, slices, reads, cfg);

        // Prefetch expert 0, then demand-join it (raise) and cancel it
        placement::Decisions d;
        d.prefetch = {{.id = 42, .layer = 0, .expert = 0}};
        cache.apply(d);
        const auto sub = reads.submitted();
        REQUIRE(sub.size() == 3);

        const auto slot = cache.find(0, 0);
        REQUIRE(slot.has_value());
        cache.demand(*slot);
        CHECK(reads.raised().size() == 3);

        placement::Decisions dc;
        dc.cancel = {42};
        cache.apply(dc);
        CHECK(reads.cancelled().size() == 3);

        for (const auto& r : sub) {
            reads.complete(r.ticket, reader::ReadResult::Status::cancelled);
        }
        const auto results = cache.commit();
        REQUIRE(results.size() == 1);
        CHECK(results[0].id == 42);
        CHECK(results[0].status == placement::Result::Status::cancelled);
    }

    TEST_CASE("wave_reads submits 3 coordinated requests and sets landed after all 3 finish") {
        StackedFakeReads reads;
        const auto slices = make_slices(1, 4);
        const auto budget = make_budget(1, 4);
        const HostCacheConfig cfg{.layers = 1, .experts = 4, .lock = false};
        HostCache cache(budget, slices, reads, cfg);

        const auto slot = cache.lease(0, 0);
        REQUIRE(slot.has_value());
        auto reqs = cache.wave_reads(*slot, 0, 1);
        CHECK(!cache.landed(*slot).load(std::memory_order_acquire));
        std::array<reader::Ticket, 3> ts{};
        for (std::size_t i = 0; i < 3; ++i) {
            ts[i] = reads.submit(std::move(reqs[i]));
        }
        reads.complete(ts[1], reader::ReadResult::Status::done, std::byte{0xBB});
        reads.complete(ts[2], reader::ReadResult::Status::done, std::byte{0xCC});
        CHECK(!cache.landed(*slot).load(std::memory_order_acquire));
        reads.complete(ts[0], reader::ReadResult::Status::done, std::byte{0xAA});
        CHECK(cache.landed(*slot).load(std::memory_order_acquire));
        CHECK(slot->data[0] == std::byte{0xAA});
        CHECK(slot->data[1024] == std::byte{0xBB});
        CHECK(slot->data[2048] == std::byte{0xCC});
    }

    TEST_CASE("wave_read on a stacked-slice HostCache throws std::logic_error") {
        StackedFakeReads reads;
        const auto slices = make_slices(1, 4);
        const auto budget = make_budget(1, 4);
        const HostCacheConfig cfg{.layers = 1, .experts = 4, .lock = false};
        HostCache cache(budget, slices, reads, cfg);

        const auto slot = cache.lease(0, 0);
        REQUIRE(slot.has_value());
        CHECK_THROWS_AS((void)cache.wave_read(*slot, 0, 1), std::logic_error);
    }

    TEST_CASE("start_fill and wait_fill aggregate 3-slice loads cleanly") {
        StackedFakeReads reads;
        const auto slices = make_slices(1, 4);
        const auto budget = make_budget(1, 4, /*slots=*/6);
        const HostCacheConfig cfg{.layers = 1, .experts = 4, .lock = false};
        HostCache cache(budget, slices, reads, cfg);

        std::atomic<bool> done_called{false};
        HostCacheLoadReport report{};
        const std::vector<placement::Prefetch> loads = {
            {.id = 1, .layer = 0, .expert = 0}, {.id = 2, .layer = 0, .expert = 1}};
        cache.start_fill(loads, [&](const HostCacheLoadReport& r) {
            report = r;
            done_called.store(true, std::memory_order_release);
        });

        // Wait until all 6 slice reads are submitted, then complete them
        while (reads.submitted().size() < 6) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        reads.complete_all_open(std::byte{0x77});
        cache.wait_fill();

        CHECK(done_called.load(std::memory_order_acquire));
        CHECK(report.experts == 2);
        CHECK(report.failed == 0);
        CHECK(report.bytes == 2 * (1024 + 1024 + 1536));
        const auto s0 = cache.find(0, 0);
        REQUIRE(s0.has_value());
        CHECK(cache.state(*s0) == HostCache::State::resident);
    }

    TEST_CASE("mid-group submit throw cancels earlier slices and fails prefetch cleanly") {
        StackedFakeReads reads;
        reads.fail_on_submit_call(2);  // slice 0 succeeds, slice 1 throws
        const auto slices = make_slices(1, 4);
        const auto budget = make_budget(1, 4);
        int warns = 0;
        HostCacheConfig cfg{.layers = 1, .experts = 4, .lock = false};
        cfg.warn = [&](std::string_view code, std::string_view) {
            if (code == "host_load_failed") {
                ++warns;
            }
        };
        HostCache cache(budget, slices, reads, cfg);

        placement::Decisions d;
        d.prefetch = {{.id = 9, .layer = 0, .expert = 0}};
        cache.apply(d);
        CHECK(reads.cancelled().size() == 1);
        CHECK(warns == 1);
        const auto results = cache.commit();
        REQUIRE(results.size() == 1);
        CHECK(results[0].id == 9);
        CHECK(results[0].status == placement::Result::Status::failed);
    }

    TEST_CASE("real reader::Reader assembles 32 B-aligned multi-shard GGUF slices via widened O_DIRECT") {
        TempDir dir("real-reader");
        constexpr int layers = 1;
        constexpr int experts = 2;
        constexpr int dim = 128;
        constexpr int inter = 64;
        const moe::MoeShape shape{
            .layers = layers, .experts = experts, .k = 1, .dim = dim, .inter = inter, .swiglu_limit = 10.0F};

        const std::size_t gate_slice_bytes = static_cast<std::size_t>(inter) * (dim / 32) * 17;  // 4352 B (not 4 KiB!)
        const std::size_t up_slice_bytes = gate_slice_bytes;                                     // 4352 B
        const std::size_t down_slice_bytes = static_cast<std::size_t>(dim) * (inter / 32) * 17;  // 4352 B
        std::vector<std::byte> gate_all(experts * gate_slice_bytes);
        std::vector<std::byte> up_all(experts * up_slice_bytes);
        std::vector<std::byte> down_all(experts * down_slice_bytes);
        for (int e = 0; e < experts; ++e) {
            for (std::size_t i = 0; i < gate_slice_bytes; ++i) {
                gate_all[static_cast<std::size_t>(e) * gate_slice_bytes + i] =
                    static_cast<std::byte>((e * 53 + i * 7 + 1) & 0xFF);
                up_all[static_cast<std::size_t>(e) * up_slice_bytes + i] =
                    static_cast<std::byte>((e * 59 + i * 11 + 2) & 0xFF);
                down_all[static_cast<std::size_t>(e) * down_slice_bytes + i] =
                    static_cast<std::byte>((e * 61 + i * 13 + 3) & 0xFF);
            }
        }

        const fs::path s0 = dir.path / "m-00001-of-00002.gguf";
        const fs::path s1 = dir.path / "m-00002-of-00002.gguf";
        {
            GgufWriter w;
            w.set_alignment(32);  // < 4 KiB -> forces widened O_DIRECT!
            w.add_string("general.architecture", "deepseek41");
            w.add_u32("deepseek41.block_count", layers);
            w.add_u32("deepseek41.expert_count", experts);
            w.add_u32("deepseek41.embedding_length", dim);
            w.add_u32("deepseek41.expert_feed_forward_length", inter);
            w.add_u16("split.no", 0);
            w.add_u16("split.count", 2);
            w.add_i32("split.tensors.count", 3);
            w.add_tensor("blk.0.ffn_gate_exps.weight", gguf::Type::MXFP4, {dim, inter, experts}, gate_all);
            w.add_tensor("blk.0.ffn_up_exps.weight", gguf::Type::MXFP4, {dim, inter, experts}, up_all);
            w.write(s0);
        }
        {
            GgufWriter w;
            w.set_alignment(32);
            w.add_u16("split.no", 1);
            w.add_u16("split.count", 2);
            w.add_i32("split.tensors.count", 3);
            w.add_tensor("blk.0.ffn_down_exps.weight", gguf::Type::MXFP4, {inter, dim, experts}, down_all);
            w.write(s1);
        }

        GgufSet gs(s0);
        auto form = host::make_host_form(gs, shape, /*is_lossless_main=*/true);
        std::vector<std::array<FileRange, 3>> records;
        for (int e = 0; e < experts; ++e) {
            records.push_back(form->locate_slices(0, e));
        }

        reader::ReaderConfig rcfg;
        reader::Reader rdr(gs, nullptr, rcfg);

        placement::HostBudget budget;
        budget.classes = {{.slot_bytes = form->slot_bytes(0, 0), .slots = 4, .reserve_floor = 2}};
        budget.record_class.assign(experts, 0);
        HostCache cache(budget, records, rdr, {.layers = layers, .experts = experts, .lock = false});

        // Demand expert 1 (non-zero offset, 32 B-aligned, spanning shards 0 and 1)
        const auto slot = cache.lease(0, 1);
        REQUIRE(slot.has_value());
        cache.demand(*slot);
        while (!cache.landed(*slot).load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        REQUIRE(!cache.failed(*slot));

        CHECK(std::memcmp(slot->data, gate_all.data() + gate_slice_bytes, gate_slice_bytes) == 0);
        CHECK(std::memcmp(slot->data + gate_slice_bytes, up_all.data() + up_slice_bytes, up_slice_bytes) == 0);
        CHECK(
            std::memcmp(
                slot->data + gate_slice_bytes + up_slice_bytes, down_all.data() + down_slice_bytes, down_slice_bytes) ==
            0);

        // Also verify wave_reads with real reader::Reader into the same slot for expert 0
        auto wreqs = cache.wave_reads(*slot, 0, 0);
        for (auto& wr : wreqs) {
            (void)rdr.submit(std::move(wr));
        }
        while (!cache.landed(*slot).load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        REQUIRE(!cache.failed(*slot));
        CHECK(std::memcmp(slot->data, gate_all.data(), gate_slice_bytes) == 0);
        CHECK(std::memcmp(slot->data + gate_slice_bytes, up_all.data(), up_slice_bytes) == 0);
        CHECK(std::memcmp(slot->data + gate_slice_bytes + up_slice_bytes, down_all.data(), down_slice_bytes) == 0);
    }
}

}  // namespace
