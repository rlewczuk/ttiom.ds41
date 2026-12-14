// SPDX-License-Identifier: Apache-2.0

// ExpertTable and ExpertCache over synthetic multi-shard GgufSet: SSD Promotion path,
// Host Cache RAM (HostCopy) Promotion path, cancellations, read/scale failures, and
// staging accounting (011-PORTABLE-GGUF/PROMOTE-MXFP4).

#include <doctest/doctest.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cache/expert_table.hpp"
#include "cache/mxfp4_coded.hpp"
#include "cache/pipeline.hpp"
#include "cache_test.hpp"
#include "coded.hpp"
#include "gguf_writer.hpp"
#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/loader/gguf_set.hpp"

using namespace ttiom;
using namespace ttiom::cache::detail;
using namespace ttiom::test::cache;
using Status = placement::Result::Status;

namespace {

struct ScopedDir {
    std::filesystem::path path;
    explicit ScopedDir(const std::string& name) : path(std::filesystem::path(TTIOM_PLACEMENT_SCRATCH) / name) {
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
    }
    ~ScopedDir() { std::filesystem::remove_all(path); }
};

std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

std::vector<std::byte> make_valid_mxfp4(std::uint32_t rows, std::uint32_t cols, std::uint64_t seed) {
    const std::size_t blocks = static_cast<std::size_t>(rows) * (cols / kMxfp4BlockElems);
    std::vector<std::byte> out(blocks * kMxfp4BlockBytes);
    std::uint64_t state = seed;
    for (std::size_t b = 0; b < blocks; ++b) {
        std::byte* blk = out.data() + b * kMxfp4BlockBytes;
        blk[0] = static_cast<std::byte>(kMinValidScale + (splitmix64(state) % (kMaxValidScale - kMinValidScale + 1)));
        const std::uint64_t w0 = splitmix64(state);
        const std::uint64_t w1 = splitmix64(state);
        for (std::size_t j = 0; j < 8; ++j) {
            blk[1 + j] = static_cast<std::byte>((w0 >> (8U * j)) & 0xFFU);
            blk[9 + j] = static_cast<std::byte>((w1 >> (8U * j)) & 0xFFU);
        }
    }
    return out;
}

std::vector<std::byte> reference_coded(std::span<const std::byte> mxfp4, std::uint32_t cols) {
    std::vector<std::byte> out(mxfp4.size());
    const auto err = mxfp4_strips_to_coded_scalar(mxfp4, out, cols);
    REQUIRE(!err.has_value());
    return out;
}

std::filesystem::path write_single_gguf(
    const std::filesystem::path& path,
    std::uint32_t layers,
    std::uint32_t experts,
    std::uint32_t hidden,
    std::uint32_t inter,
    gguf::Type type = gguf::Type::MXFP4) {
    ttiom::test::GgufWriter w;
    w.set_alignment(4096);
    w.add_string("general.architecture", "deepseek41");
    w.add_u32("deepseek41.block_count", layers);
    w.add_u32("deepseek41.expert_count", experts);
    w.add_u32("deepseek41.embedding_length", hidden);
    w.add_u32("deepseek41.expert_feed_forward_length", inter);
    for (std::uint32_t l = 0; l < layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        w.add_tensor(p + "ffn_gate_exps.weight", type, {hidden, inter, experts});
        w.add_tensor(p + "ffn_up_exps.weight", type, {hidden, inter, experts});
        w.add_tensor(p + "ffn_down_exps.weight", type, {inter, hidden, experts});
    }
    w.write(path, true);
    return path;
}

// Synthetic 3-shard MXFP4 GgufSet: shard 0 holds gate, shard 1 holds up, shard 2 holds down.
// Keeps total disk writes ~0.9 MiB (well under the 8 MiB/case limit).
struct MultiShardFixture {
    static constexpr std::uint32_t kLayers = 2;
    static constexpr std::uint32_t kExperts = 3;
    static constexpr std::uint32_t kHidden = 256;
    static constexpr std::uint32_t kInter = 320;  // gate/up: 320 * 8 * 17 = 43,520 B; down: 256 * 10 * 17 = 43,520 B

    ScopedDir dir;
    // raw[layer][matrix][expert]
    std::array<std::array<std::array<std::vector<std::byte>, kExperts>, 3>, kLayers> raw;
    std::filesystem::path shard0;

    explicit MultiShardFixture(const std::string& name, bool corrupt_l1_e2_up = false) : dir(name) {
        static constexpr std::array<const char*, 3> kMatNames = {"gate", "up", "down"};
        std::array<ttiom::test::GgufWriter, 3> writers;
        for (std::uint16_t s = 0; s < 3; ++s) {
            writers[s].set_alignment(4096);
            writers[s].add_u16("split.no", s);
            writers[s].add_u16("split.count", 3);
            writers[s].add_i32("split.tensors.count", static_cast<std::int32_t>(kLayers * 3));
        }
        writers[0].add_string("general.architecture", "deepseek41");
        writers[0].add_u32("deepseek41.block_count", kLayers);
        writers[0].add_u32("deepseek41.expert_count", kExperts);
        writers[0].add_u32("deepseek41.embedding_length", kHidden);
        writers[0].add_u32("deepseek41.expert_feed_forward_length", kInter);

        for (std::uint32_t l = 0; l < kLayers; ++l) {
            for (std::uint32_t m = 0; m < 3; ++m) {
                const std::uint32_t rows = (m == 2 ? kHidden : kInter);
                const std::uint32_t cols = (m == 2 ? kInter : kHidden);
                std::vector<std::byte> stacked;
                for (std::uint32_t e = 0; e < kExperts; ++e) {
                    const std::uint64_t seed = 1000ULL * l + 100ULL * m + e + 1;
                    raw[l][m][e] = make_valid_mxfp4(rows, cols, seed);
                    if (corrupt_l1_e2_up && l == 1 && m == 1 && e == 2) {
                        // Put an out-of-range scale (254) in row 7, block 2.
                        raw[l][m][e][(7 * (cols / 32) + 2) * kMxfp4BlockBytes] = std::byte{254};
                    }
                    stacked.insert(stacked.end(), raw[l][m][e].begin(), raw[l][m][e].end());
                }
                const std::string tname = "blk." + std::to_string(l) + ".ffn_" + kMatNames[m] + "_exps.weight";
                writers[m].add_tensor(tname, gguf::Type::MXFP4, {cols, rows, kExperts}, std::move(stacked));
            }
        }
        for (std::uint16_t s = 0; s < 3; ++s) {
            const auto p = dir.path / ("model-0000" + std::to_string(s + 1) + "-of-00003.gguf");
            writers[s].write(p, true);
            if (s == 0) {
                shard0 = p;
            }
        }
    }

    std::vector<std::byte> expected_coded(std::uint32_t layer, std::uint32_t matrix, std::uint32_t expert) const {
        const std::uint32_t cols = (matrix == 2 ? kInter : kHidden);
        return reference_coded(raw[layer][matrix][expert], cols);
    }

    std::vector<std::byte> host_copy_bytes(std::uint32_t layer, std::uint32_t expert) const {
        std::vector<std::byte> out;
        for (std::uint32_t m = 0; m < 3; ++m) {
            const auto& slice = raw[layer][m][expert];
            out.insert(out.end(), slice.begin(), slice.end());
        }
        return out;
    }
};

// Wraps an ExpertReader to count calls, inject read errors, or pause on a given shard.
class InstrumentedReader final : public ttiom::cache::ExpertReader {
public:
    explicit InstrumentedReader(ttiom::cache::ExpertReader& inner) : inner_(inner) {}

    ttiom::cache::Ticket submit(std::uint64_t offset, std::span<std::byte> dst) override {
        ++submit_count;
        return inner_.submit(offset, dst);
    }

    ttiom::cache::Ticket submit(FileRange range, std::span<std::byte> dst) override {
        ++submit_count;
        if (fail_shard.load() >= 0 && static_cast<int>(range.file) == fail_shard.load()) {
            throw std::runtime_error("injected read failure on shard " + std::to_string(range.file));
        }
        if (hold_shard.load() >= 0 && static_cast<int>(range.file) == hold_shard.load()) {
            std::unique_lock lock(mu_);
            held_ = true;
            cv_.notify_all();
            cv_.wait(lock, [&] { return released_; });
        }
        return inner_.submit(range, dst);
    }

    ttiom::cache::PartRead wait(ttiom::cache::Ticket t) override { return inner_.wait(t); }
    void cancel(ttiom::cache::Ticket t) override { inner_.cancel(t); }

    void wait_held() {
        std::unique_lock lock(mu_);
        cv_.wait(lock, [&] { return held_; });
    }
    void release() {
        {
            std::lock_guard lock(mu_);
            released_ = true;
        }
        cv_.notify_all();
    }

    std::atomic<int> submit_count{0};
    std::atomic<int> fail_shard{-1};
    std::atomic<int> hold_shard{-1};

private:
    ttiom::cache::ExpertReader& inner_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool held_ = false;
    bool released_ = false;
};

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("gguf_cache: slot_bytes and make_table validate MXFP4 type and shape alignment") {
        ScopedDir dir("gguf-table-validate");

        const GgufSet valid(write_single_gguf(dir.path / "valid.gguf", 2, 3, 128, 192));
        const auto slots = ExpertCache::slot_bytes(valid);
        REQUIRE(slots.size() == 2);
        const std::uint64_t expected_slot = 3ULL * 192 * (128 / 32) * 17;
        CHECK(slots[0] == expected_slot);
        CHECK(slots[1] == expected_slot);

        const auto table = make_table(valid);
        CHECK(table.raw_mxfp4);
        CHECK(table.layers == 2);
        CHECK(table.experts == 3);
        CHECK(table.kinds[0][0].rows == 192);
        CHECK(table.kinds[0][0].cols == 128);
        CHECK(table.kinds[0][2].rows == 128);
        CHECK(table.kinds[0][2].cols == 192);
        CHECK(table.expert(0, 0).copy_bytes == expected_slot);
        CHECK(table.expert(0, 0).matrices[0].copy_offset == 0);
        CHECK(table.expert(0, 0).matrices[1].copy_offset == expected_slot / 3);
        CHECK(table.expert(0, 0).matrices[2].copy_offset == 2 * (expected_slot / 3));

        // Non-MXFP4 tensor rejected.
        const GgufSet wrong_type(write_single_gguf(dir.path / "q4_0.gguf", 1, 2, 128, 128, gguf::Type::Q4_0));
        CHECK_THROWS_AS(ExpertCache::slot_bytes(wrong_type), std::runtime_error);

        // K % 64 != 0 rejected on gate/up.
        const GgufSet bad_gate_k(write_single_gguf(dir.path / "bad_gate_k.gguf", 1, 2, 96, 128));
        CHECK_THROWS_AS(ExpertCache::slot_bytes(bad_gate_k), std::runtime_error);

        // K % 64 != 0 rejected on down.
        const GgufSet bad_down_k(write_single_gguf(dir.path / "bad_down_k.gguf", 1, 2, 128, 96));
        CHECK_THROWS_AS(ExpertCache::slot_bytes(bad_down_k), std::runtime_error);
    }

    TEST_CASE("gguf_cache: SSD path converts multi-shard MXFP4 on initial loads, promotions, cancels, and errors") {
        MultiShardFixture fix("gguf-ssd-path", /*corrupt_l1_e2_up=*/true);
        const GgufSet set(fix.shard0);
        REQUIRE(set.shard_count() == 3);

        reader::Reader disk_reader(set, nullptr, reader::ReaderConfig{});
        auto base_reader = ttiom::cache::make_reader_expert_reader(disk_reader);
        InstrumentedReader reader(*base_reader);
        FakeWriter writer;

        std::vector<std::pair<std::string, std::string>> warnings;
        auto config = host_config();
        config.verify_checksums = true;  // must be skipped cleanly for raw MXFP4
        config.warn = [&](std::string_view code, std::string_view msg) { warnings.emplace_back(code, msg); };

        // Initial load of (layer 0, expert 0) and (layer 1, expert 1).
        const auto placement = make_placement({2, 2}, {{0, 0}, {1, 1}});
        ExpertCache cache(set, placement, config, writer, reader);
        cache.start_initial_load();
        cache.wait_initial_load();
        const auto init_results = cache.commit();
        REQUIRE(init_results.size() == 2);
        for (const auto& r : init_results) {
            CHECK(r.status == Status::done);
        }

        CHECK(cache.slot(0, 0) == 0);
        CHECK(cache.slot(1, 1) == 0);
        CHECK(warnings.empty());
        for (std::uint32_t m = 0; m < 3; ++m) {
            CHECK(writer.slot_bytes(0, m, 0) == fix.expected_coded(0, m, 0));
            CHECK(writer.slot_bytes(1, m, 0) == fix.expected_coded(1, m, 1));
        }

        // Online promotion of (layer 0, expert 2) from SSD.
        cache.apply(promote({promotion(10, 0, 2)}));
        auto results = commit_until(cache, 1);
        REQUIRE(results.size() == 1);
        CHECK(results[0].id == 10);
        CHECK(results[0].status == Status::done);
        CHECK(cache.slot(0, 2) == 1);
        for (std::uint32_t m = 0; m < 3; ++m) {
            CHECK(writer.slot_bytes(0, m, 1) == fix.expected_coded(0, m, 2));
        }
        CHECK(cache.stats().from_host == 0);

        // Out-of-range scale error on (layer 1, expert 2) fails with message naming the matrix.
        cache.apply(promote({promotion(11, 1, 2)}));
        results = commit_until(cache, 1);
        REQUIRE(results.size() == 1);
        CHECK(results[0].id == 11);
        CHECK(results[0].status == Status::failed);
        CHECK(cache.slot(1, 2) == -1);
        REQUIRE(warnings.size() == 1);
        CHECK(warnings[0].first == "promotion_failed");
        CHECK(warnings[0].second.find("ffn_up_exps.weight") != std::string::npos);
        CHECK(warnings[0].second.find("254") != std::string::npos);

        // Injected read error on shard 2 fails cleanly.
        reader.fail_shard.store(2);
        cache.apply(promote({promotion(12, 1, 0)}));
        results = commit_until(cache, 1);
        REQUIRE(results.size() == 1);
        CHECK(results[0].status == Status::failed);
        CHECK(cache.slot(1, 0) == -1);
        REQUIRE(warnings.size() == 2);
        CHECK(warnings[1].second.find("ffn_down_exps.weight") != std::string::npos);
        reader.fail_shard.store(-1);

        // Cancellation mid-promotion while blocked on shard 1.
        reader.hold_shard.store(1);
        cache.apply(promote({promotion(13, 1, 0)}));
        reader.wait_held();
        cache.apply({{}, {}, {}, {13}});
        reader.release();
        results = commit_until(cache, 1);
        REQUIRE(results.size() == 1);
        CHECK(results[0].id == 13);
        CHECK(results[0].status == Status::cancelled);
        CHECK(cache.slot(1, 0) == -1);
    }

    TEST_CASE("gguf_cache: HostCopy RAM path converts without SSD reads, preserves input, and cancels mid-copy") {
        MultiShardFixture fix("gguf-ram-path");
        const GgufSet set(fix.shard0);

        reader::Reader disk_reader(set, nullptr, reader::ReaderConfig{});
        auto base_reader = ttiom::cache::make_reader_expert_reader(disk_reader);
        InstrumentedReader reader(*base_reader);
        FakeWriter writer;

        std::vector<std::pair<std::string, std::string>> warnings;
        auto config = host_config();
        config.write_bytes = 4 * kCodedPageBytes;  // multiple write calls per matrix to test mid-copy cancel
        config.warn = [&](std::string_view code, std::string_view msg) { warnings.emplace_back(code, msg); };

        ExpertCache cache(set, make_placement({2, 2}), config, writer, reader);

        // Verify staging accounting matches Pipeline::allocated_staging_bytes().
        const Pipeline probe_pipeline(config, writer, reader);
        CHECK(ExpertCache::staging_bytes(config) == probe_pipeline.allocated_staging_bytes());

        // Promote (layer 0, expert 1) from raw MXFP4 HostCopy.
        const std::vector<std::byte> copy_bytes = fix.host_copy_bytes(0, 1);
        const std::vector<std::byte> copy_snapshot = copy_bytes;
        const std::array<ttiom::cache::HostCopy, 1> copies = {{{20, copy_bytes}}};
        cache.apply(promote({promotion(20, 0, 1)}), copies);

        auto results = commit_until(cache, 1);
        REQUIRE(results.size() == 1);
        CHECK(results[0].id == 20);
        CHECK(results[0].status == Status::done);
        CHECK(results[0].read_ms == 0.0F);
        CHECK(reader.submit_count.load() == 0);
        CHECK(cache.stats().from_host == 1);
        CHECK(cache.slot(0, 1) == 0);
        CHECK(copy_bytes == copy_snapshot);  // HostCopy never mutated
        for (std::uint32_t m = 0; m < 3; ++m) {
            CHECK(writer.slot_bytes(0, m, 0) == fix.expected_coded(0, m, 1));
        }

        // Wrong HostCopy size is rejected before any change.
        std::vector<std::byte> bad_size(copy_bytes.size() - 1);
        const std::array<ttiom::cache::HostCopy, 1> bad_copies = {{{21, bad_size}}};
        CHECK_THROWS_AS(cache.apply(promote({promotion(21, 0, 2)}), bad_copies), std::invalid_argument);

        // Out-of-range scale inside HostCopy fails cleanly with zero reader calls.
        std::vector<std::byte> bad_scale_copy = fix.host_copy_bytes(1, 0);
        bad_scale_copy[0] = std::byte{1};  // scale 1 < 3 in gate row 0 block 0
        const std::array<ttiom::cache::HostCopy, 1> bad_scale = {{{22, bad_scale_copy}}};
        cache.apply(promote({promotion(22, 1, 0)}), bad_scale);
        results = commit_until(cache, 1);
        REQUIRE(results.size() == 1);
        CHECK(results[0].status == Status::failed);
        CHECK(reader.submit_count.load() == 0);
        REQUIRE(warnings.size() == 1);
        CHECK(warnings[0].second.find("ffn_gate_exps.weight") != std::string::npos);

        // Mid-copy cancellation: block on the first write call of (layer 1, expert 2), cancel, release.
        std::mutex mu;
        std::condition_variable cv;
        bool in_write = false;
        bool release_write = false;
        std::atomic<int> write_calls{0};
        writer.before_write = [&](int layer, int /*slot*/) {
            if (layer != 1) {
                return;
            }
            if (++write_calls == 1) {
                std::unique_lock lock(mu);
                in_write = true;
                cv.notify_all();
                cv.wait(lock, [&] { return release_write; });
            }
        };

        const std::vector<std::byte> cancel_copy = fix.host_copy_bytes(1, 2);
        const std::array<ttiom::cache::HostCopy, 1> cancel_copies = {{{23, cancel_copy}}};
        cache.apply(promote({promotion(23, 1, 2)}), cancel_copies);
        {
            std::unique_lock lock(mu);
            cv.wait(lock, [&] { return in_write; });
        }
        cache.apply({{}, {}, {}, {23}});
        {
            std::lock_guard lock(mu);
            release_write = true;
        }
        cv.notify_all();

        results = commit_until(cache, 1);
        REQUIRE(results.size() == 1);
        CHECK(results[0].id == 23);
        CHECK(results[0].status == Status::cancelled);
        CHECK(cache.slot(1, 2) == -1);
        CHECK(reader.submit_count.load() == 0);
        CHECK(write_calls.load() == 1);  // stopped at the very next write-call boundary
    }
}
