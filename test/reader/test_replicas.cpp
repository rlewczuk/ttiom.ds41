// SPDX-License-Identifier: Apache-2.0

// reader::Replicas and its copy check (005-SSD-STREAMING/HOST-TIER/REPLICAS/COPIES acceptance "Any Replica layout",
// "Check failures"). Suite reader: the detail check over synthetic files of ≈ 1 MiB. Suite replicas: Replicas::open on
// the portable GGUF outputs (ctest fixture convert_portable_gguf) with Replicas of symlinks on fake disks (disk_of),
// and a Reader over its files().

#include <doctest/doctest.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gguf_writer.hpp"
#include "reader/replica_check.hpp"
#include "reader_test.hpp"
#include "ttiom/loader/checksum.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/loader/io.hpp"
#include "ttiom/reader/reader.hpp"
#include "ttiom/reader/replicas.hpp"

namespace fs = std::filesystem;
using namespace ttiom::reader;
using ttiom::test::reader::TempDir;

namespace {

constexpr std::uint64_t KiB = 1024, MiB = 1024 * KiB;

// The message of the runtime_error f throws; FAILs without one.
template <class F>
std::string thrown(F&& f) {
    try {
        f();
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    FAIL("no throw");
    return {};
}

bool starts(const std::string& s, const std::string& prefix) { return s.rfind(prefix, 0) == 0; }

// A file of 1 MiB + 64 KiB of a byte pattern and its entry: the checksum covers the first MiB.
struct Synthetic {
    TempDir tmp;
    fs::path file = tmp.path / "model-00001-of-00002.gguf";
    std::vector<std::byte> bytes;
    detail::CopyEntry entry;
    Synthetic() : bytes(MiB + 64 * KiB) {
        for (std::size_t i = 0; i < bytes.size(); ++i) {
            bytes[i] = static_cast<std::byte>((i * 131 + i / 4096) & 0xFF);
        }
        write();
        entry = {
            .name = "model-00001-of-00002.gguf",
            .size = bytes.size(),
            .checksum = ttiom::checksum(std::span(bytes).first(MiB)),
            .header_bytes = MiB};
    }
    void write() const {
        std::ofstream(file, std::ios::binary | std::ios::trunc)
            .write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
    void flip(std::size_t at) {
        bytes[at] ^= std::byte{0x01};
        write();
    }
};

}  // namespace

TEST_SUITE("reader") {
    TEST_CASE("replica check: size, then the header checksum; a byte past the header passes") {
        Synthetic s;
        CHECK_NOTHROW(detail::check_copy(s.file, s.entry));

        detail::CopyEntry bigger = s.entry;
        bigger.size += 4096;
        const std::string size = thrown([&] { detail::check_copy(s.file, bigger); });
        CHECK(
            size == "replica " + s.file.string() + ": size " + std::to_string(s.entry.size) + " B, manifest " +
                        std::to_string(bigger.size) + " B");

        for (const std::size_t at : {std::size_t{0}, std::size_t{MiB - 1}}) {
            CAPTURE(at);
            s.flip(at);
            const std::string header = thrown([&] { detail::check_copy(s.file, s.entry); });
            CHECK(starts(header, "replica " + s.file.string() + ": header [0, 1048576) checksum "));
            CHECK(header.find("does not match the manifest's " + s.entry.checksum.hex()) != std::string::npos);
            s.flip(at);
        }
        s.flip(MiB);
        CHECK_NOTHROW(detail::check_copy(s.file, s.entry));

        const fs::path missing = s.tmp.path / "missing.gguf";
        CHECK(starts(
            thrown([&] { detail::check_copy(missing, s.entry); }), "replica " + missing.string() + ": cannot open: "));
    }

    TEST_CASE(
        "replica gguf_set: matches shard replicas, deduplicates per disk, detects Engram shards, rejects mismatches") {
        TempDir tmp;
        const fs::path primary = tmp.path / "primary";
        const fs::path r1 = tmp.path / "r1";
        const fs::path r2 = tmp.path / "r2";
        fs::create_directories(primary);
        fs::create_directories(r1);
        fs::create_directories(r2);

        // Write a 2-shard main GGUF set (shard 0: experts + dense engram_q, shard 1: Engram table)
        const fs::path m0 = primary / "main-00001-of-00002.gguf";
        const fs::path m1 = primary / "main-00002-of-00002.gguf";
        {
            ttiom::test::GgufWriter w;
            w.set_alignment(4096);
            w.add_string("general.architecture", "deepseek41");
            w.add_u32("deepseek41.block_count", 1);
            w.add_u32("deepseek41.expert_count", 2);
            w.add_u32("deepseek41.embedding_length", 64);
            w.add_u32("deepseek41.expert_feed_forward_length", 64);
            w.add_u16("split.no", 0);
            w.add_u16("split.count", 2);
            w.add_i32("split.tensors.count", 5);
            w.add_tensor("blk.0.engram_q.weight", ttiom::gguf::Type::BF16, {64, 4});
            w.add_tensor("blk.0.ffn_gate_exps.weight", ttiom::gguf::Type::MXFP4, {64, 64, 2});
            w.add_tensor("blk.0.ffn_up_exps.weight", ttiom::gguf::Type::MXFP4, {64, 64, 2});
            w.add_tensor("blk.0.ffn_down_exps.weight", ttiom::gguf::Type::MXFP4, {64, 64, 2});
            w.write(m0);
        }
        {
            ttiom::test::GgufWriter w;
            w.set_alignment(4096);
            w.add_u16("split.no", 1);
            w.add_u16("split.count", 2);
            w.add_i32("split.tensors.count", 5);
            w.add_tensor("blk.1.engram_embed.weight", ttiom::gguf::Type::I8, {264, 2});
            w.write(m1);
        }

        // Write a 1-shard host overlay GGUF
        const fs::path h0 = primary / "host-iq2.gguf";
        {
            ttiom::test::GgufWriter w;
            w.add_string("general.architecture", "deepseek41");
            w.add_u32("deepseek41.block_count", 1);
            w.add_u32("deepseek41.expert_count", 2);
            w.add_u32("deepseek41.embedding_length", 64);
            w.add_u32("deepseek41.expert_feed_forward_length", 64);
            w.add_tensor("blk.0.ffn_gate_exps.weight", ttiom::gguf::Type::Q4_0, {64, 64, 2});
            w.add_tensor("blk.0.ffn_up_exps.weight", ttiom::gguf::Type::Q4_0, {64, 64, 2});
            w.add_tensor("blk.0.ffn_down_exps.weight", ttiom::gguf::Type::Q4_0, {64, 64, 2});
            w.write(h0);
        }

        const ttiom::GgufSet main_set(m0);
        const ttiom::GgufSet host_set(h0);

        // r1 on fake1n1 holds main shard 0 + host shard 0; r2 on fake0n1 (same disk as primary) holds main shard 0
        fs::copy_file(m0, r1 / m0.filename());
        fs::copy_file(h0, r1 / h0.filename());
        fs::copy_file(m0, r2 / m0.filename());

        const auto disk_of = [&](const fs::path& p) -> std::string {
            if (p.parent_path() == r1) {
                return "fake1n1";
            }
            return "fake0n1";
        };

        const std::vector<fs::path> dirs{r1, r2};
        const Replicas reps = Replicas::open(main_set, &host_set, dirs, tmp.path / "sys", disk_of);
        const ReaderFiles rf = reps.files();
        REQUIRE(rf.coded_shards.size() == 2);
        CHECK(rf.coded_shards[0] == std::vector<fs::path>{m0, r1 / m0.filename()});  // r2 deduped on fake0n1
        CHECK(rf.coded_shards[1] == std::vector<fs::path>{m1});
        REQUIRE(rf.host_shards.size() == 1);
        CHECK(rf.host_shards[0] == std::vector<fs::path>{h0, r1 / h0.filename()});
        CHECK(rf.engram_shards == std::vector<fs::path>{m1});  // only shard 1, not shard 0's engram_q

        // Size mismatch rejected
        {
            const fs::path bad_dir = tmp.path / "bad_size";
            fs::create_directories(bad_dir);
            fs::copy_file(m0, bad_dir / m0.filename());
            fs::resize_file(bad_dir / m0.filename(), fs::file_size(m0) - 16);
            const std::vector<fs::path> bad_dirs{bad_dir};
            const std::string what =
                thrown([&] { (void)Replicas::open(main_set, nullptr, bad_dirs, tmp.path / "sys", disk_of); });
            CHECK(what.find("size") != std::string::npos);
        }

        // Corrupted GGUF header rejected (same size, bad magic)
        {
            const fs::path bad_dir = tmp.path / "bad_hdr";
            fs::create_directories(bad_dir);
            const fs::path bad_file = bad_dir / m0.filename();
            fs::copy_file(m0, bad_file);
            std::fstream f(bad_file, std::ios::binary | std::ios::in | std::ios::out);
            f.seekp(0);
            f.write("XXXX", 4);
            f.close();
            const std::vector<fs::path> bad_dirs{bad_dir};
            const std::string what =
                thrown([&] { (void)Replicas::open(main_set, nullptr, bad_dirs, tmp.path / "sys", disk_of); });
            CHECK(what.find("invalid GGUF header") != std::string::npos);
        }

        // Empty replica dir rejected
        {
            const fs::path empty_dir = tmp.path / "empty_rep";
            fs::create_directories(empty_dir);
            const std::vector<fs::path> empty_dirs{empty_dir};
            const std::string what =
                thrown([&] { (void)Replicas::open(main_set, nullptr, empty_dirs, tmp.path / "sys", disk_of); });
            CHECK(what.find("holds no shard") != std::string::npos);
        }
    }
}

namespace {

const fs::path portable_dir{TTIOM_CONVERT_PORTABLE_DIR};

nlohmann::json read_expected() {
    std::ifstream f(portable_dir / "expected.json");
    REQUIRE(f.good());
    return nlohmann::json::parse(f);
}

// Replica directories under TMPDIR of symlinks to GgufSet shards; disk_of maps a file's directory to its fake disk
// (the primary model's: fake0n1).
struct Layout {
    TempDir tmp;
    std::map<fs::path, std::string> disk{};
    std::vector<fs::path> dirs{};

    // A Replica directory <tmp>/<name> on `on`, with symlinks to the given source shard paths.
    fs::path add(const std::string& name, const std::string& on, std::initializer_list<fs::path> sources) {
        const fs::path d = tmp.path / name;
        fs::create_directories(d);
        for (const fs::path& src : sources) {
            fs::create_symlink(fs::absolute(src), d / src.filename());
        }
        disk[d] = on;
        dirs.push_back(d);
        return d;
    }
    fs::path add(const std::string& name, const std::string& on, std::span<const fs::path> sources) {
        const fs::path d = tmp.path / name;
        fs::create_directories(d);
        for (const fs::path& src : sources) {
            fs::create_symlink(fs::absolute(src), d / src.filename());
        }
        disk[d] = on;
        dirs.push_back(d);
        return d;
    }
    std::function<std::string(const fs::path&)> disk_of() const {
        return [m = disk](const fs::path& p) {
            const auto it = m.find(p.parent_path());
            return it == m.end() ? std::string("fake0n1") : it->second;
        };
    }
    Replicas open(const ttiom::GgufSet& main, const ttiom::GgufSet* host) const {
        return Replicas::open(main, host, dirs, tmp.path / "sys", disk_of());
    }
};

std::vector<fs::path> paths(std::span<const Copy> copies) {
    std::vector<fs::path> out;
    for (const Copy& c : copies) {
        out.push_back(c.path);
    }
    return out;
}

// A Reader over the Replicas' files, round robin: a prefetch of min(8 MiB, file_size & ~4095) of every shard in 4 KiB-
// aligned parts, every part read through the hook, which records its copy's path. Each shard's bytes must equal its
// primary file, every used copy must serve a part, and lanes(pack) is Σ depth over the drives holding a used copy.
void read_through(const Replicas& reps, const ttiom::GgufSet& main, const ttiom::GgufSet* host) {
    struct Target {
        Pack pack;
        std::uint32_t shard;
        fs::path primary;
        std::uint64_t read_size;
        std::vector<fs::path> used;
        ttiom::io::AlignedBuffer got;
    };
    const ReaderFiles rf = reps.files();
    std::vector<Target> targets;
    std::uint64_t min_read = 8 * MiB;
    const auto add_set = [&](Pack p, const ttiom::GgufSet& set, const std::vector<std::vector<fs::path>>& shards) {
        REQUIRE(shards.size() == set.shard_count());
        for (std::uint32_t s = 0; s < set.shard_count(); ++s) {
            const fs::path& primary = set.shard_paths()[s];
            const std::uint64_t fsize = fs::file_size(primary);
            const std::uint64_t rsize = std::min<std::uint64_t>(8 * MiB, fsize & ~std::uint64_t{4095});
            REQUIRE(rsize >= 16 * KiB);
            min_read = std::min(min_read, rsize);
            targets.push_back({p, s, primary, rsize, shards[s], ttiom::io::AlignedBuffer(rsize)});
        }
    };
    add_set(Pack::coded, main, rf.coded_shards);
    if (host != nullptr) {
        add_set(Pack::host, *host, rf.host_shards);
    }

    std::mutex mu;
    std::map<std::pair<Pack, std::uint32_t>, std::set<fs::path>> served;
    ReaderFiles f = rf;
    f.part_io = [&](const PartRead& p) {
        {
            const std::lock_guard lk(mu);
            served[{p.pack, p.shard}].insert(p.file.path());
        }
        p.file.read(p.offset, p.dst);
    };
    ReaderConfig c;
    c.part_bytes = std::max<std::uint64_t>(4 * KiB, (min_read / 8) & ~std::uint64_t{4095});
    c.round_robin = true;  // every holder gets a part whatever the measured rates (the choice: test_choice.cpp)
    {
        Reader r(f, c);
        for (const Pack p : {Pack::coded, Pack::host}) {
            const auto copies = reps.copies(p);
            int lanes = 0;
            for (int d = 0; d < static_cast<int>(r.drives().size()); ++d) {
                const bool holds =
                    std::any_of(copies.begin(), copies.end(), [&](const Copy& x) { return x.disk == r.disk(d); });
                CHECK(r.holds(d, p) == holds);
                lanes += holds ? r.drives()[static_cast<std::size_t>(d)].depth : 0;
            }
            CHECK(r.lanes(p) == lanes);
        }
        std::mutex dm;
        std::condition_variable cv;
        std::size_t done = 0;
        for (Target& t : targets) {
            (void)r.submit(
                {.range = {file_id(t.pack, t.shard), 0, t.read_size},
                 .dst = t.got.span(),
                 .priority = Priority::prefetch,
                 .cls = ByteClass::prefetch,
                 .done = [&](const ReadResult& res) {
                     CHECK(res.status == ReadResult::Status::done);
                     const std::lock_guard lk(dm);
                     ++done;
                     cv.notify_all();
                 }});
        }
        std::unique_lock lk(dm);
        REQUIRE(cv.wait_for(lk, std::chrono::seconds(10), [&] { return done == targets.size(); }));
    }
    for (const Target& t : targets) {
        CAPTURE(static_cast<int>(t.pack));
        CAPTURE(t.shard);
        CHECK(served[{t.pack, t.shard}] == std::set<fs::path>(t.used.begin(), t.used.end()));
        ttiom::io::AlignedBuffer want(t.read_size);
        ttiom::io::DirectReader(t.primary).read(0, want.span());
        CHECK(std::equal(want.span().begin(), want.span().end(), t.got.span().begin()));
    }
}

}  // namespace

TEST_SUITE("replicas") {
    TEST_CASE("replicas: single-file and overlay layouts list used copies, primary first, and serve reads from each") {
        const fs::path main_path = portable_dir / "single.gguf";
        Layout l;
        const fs::path host_dir = l.tmp.path / "primary_host";
        fs::create_directories(host_dir);
        const fs::path host_path = host_dir / "host-overlay.gguf";
        fs::create_symlink(fs::absolute(main_path), host_path);

        const ttiom::GgufSet main_set(main_path);
        const ttiom::GgufSet host_set(host_path);

        std::vector<fs::path> coded{main_path}, host{host_path};
        SUBCASE("no Replica") {}
        SUBCASE("main model only") { coded.push_back(l.add("r1", "fake1n1", {main_path}) / main_path.filename()); }
        SUBCASE("host overlay only") { host.push_back(l.add("r1", "fake1n1", {host_path}) / host_path.filename()); }
        SUBCASE("both") {
            const fs::path d = l.add("r1", "fake1n1", {main_path, host_path});
            coded.push_back(d / main_path.filename());
            host.push_back(d / host_path.filename());
        }
        SUBCASE("mixed: main model, then both") {
            coded.push_back(l.add("r1", "fake1n1", {main_path}) / main_path.filename());
            const fs::path d = l.add("r2", "fake2n1", {main_path, host_path});
            coded.push_back(d / main_path.filename());
            host.push_back(d / host_path.filename());
        }
        SUBCASE("a directory on the primary model's disk: checked, not used") {
            (void)l.add("same", "fake0n1", {main_path, host_path});
        }
        const Replicas reps = l.open(main_set, &host_set);
        CHECK(paths(reps.copies(Pack::coded)) == coded);
        CHECK(paths(reps.copies(Pack::host)) == host);
        CHECK(reps.copies(Pack::coded)[0].disk == "fake0n1");
        const ReaderFiles f = reps.files();
        REQUIRE(f.coded_shards.size() == 1);
        CHECK(f.coded_shards[0] == coded);
        REQUIRE(f.host_shards.size() == 1);
        CHECK(f.host_shards[0] == host);
        CHECK(f.engram_shards == std::vector<fs::path>{main_path});
        read_through(reps, main_set, &host_set);
    }

    TEST_CASE("replicas: multi-shard layout replicates per shard and serves reads from each copy") {
        const nlohmann::json exp = read_expected();
        const ttiom::GgufSet multi(portable_dir / exp["multi_last_shard"].get<std::string>());
        REQUIRE(multi.shard_count() > 1);

        Layout l;
        const auto shards = multi.shard_paths();
        const fs::path r1 = l.add("r1", "fake1n1", {shards[0]});
        const fs::path r2 = l.add("r2", "fake2n1", shards);
        (void)l.add("same", "fake0n1", {shards[0]});  // deduplicated on fake0n1

        const Replicas reps = l.open(multi, nullptr);
        const ReaderFiles f = reps.files();
        REQUIRE(f.coded_shards.size() == multi.shard_count());
        CHECK(
            f.coded_shards[0] ==
            std::vector<fs::path>{shards[0], r1 / shards[0].filename(), r2 / shards[0].filename()});
        for (std::uint32_t s = 1; s < multi.shard_count(); ++s) {
            CHECK(f.coded_shards[s] == std::vector<fs::path>{shards[s], r2 / shards[s].filename()});
        }
        CHECK(f.host_shards.empty());
        CHECK_FALSE(f.engram_shards.empty());
        read_through(reps, multi, nullptr);
    }

    TEST_CASE("replicas: an unreferenced file in a Replica is ignored when host overlay is absent") {
        const fs::path main_path = portable_dir / "single.gguf";
        const ttiom::GgufSet main_set(main_path);

        Layout l;
        const fs::path extra = l.tmp.path / "host-overlay.gguf";
        fs::create_symlink(fs::absolute(main_path), extra);
        const fs::path d = l.add("r1", "fake1n1", {main_path, extra});
        const Replicas reps = l.open(main_set, nullptr);
        CHECK(paths(reps.copies(Pack::coded)) == std::vector<fs::path>{main_path, d / main_path.filename()});
        CHECK(reps.copies(Pack::host).empty());
        CHECK(reps.files().host_shards.empty());

        // Only the unreferenced file in a Replica: it holds no shard of the model.
        Layout only_extra;
        const fs::path h = only_extra.add("r1", "fake1n1", {extra});
        CHECK(thrown([&] {
                  (void)only_extra.open(main_set, nullptr);
              }) == "replica " + h.string() + ": holds no shard of the model (single.gguf)");
    }

    TEST_CASE("replicas: a check failure names the file or directory; the first in list order throws") {
        const fs::path main_path = portable_dir / "single.gguf";
        Layout l;
        const fs::path host_dir = l.tmp.path / "primary_host";
        fs::create_directories(host_dir);
        const fs::path host_path = host_dir / "host-overlay.gguf";
        fs::create_symlink(fs::absolute(main_path), host_path);

        const ttiom::GgufSet main_set(main_path);
        const ttiom::GgufSet host_set(host_path);

        // A symlink to a sparse file of another size.
        const auto wrong_size = [&](const fs::path& d) {
            const fs::path other = l.tmp.path / ("other-" + d.filename().string() + ".bin");
            const int fd = ::open(other.c_str(), O_CREAT | O_WRONLY | O_TRUNC | O_CLOEXEC, 0644);
            REQUIRE(fd >= 0);
            REQUIRE(::ftruncate(fd, 4 * MiB) == 0);
            ::close(fd);
            fs::remove(d / main_path.filename());
            fs::create_symlink(other, d / main_path.filename());
        };
        SUBCASE("a wrong-size copy") {
            const fs::path d = l.add("r1", "fake1n1", {main_path, host_path});
            wrong_size(d);
            const std::string what = thrown([&] { (void)l.open(main_set, &host_set); });
            CHECK(starts(what, "replica " + (d / main_path.filename()).string() + ": size 4194304 B, primary "));
        }
        SUBCASE("a wrong-size copy on the primary model's disk") {
            const fs::path d = l.add("same", "fake0n1", {main_path});
            wrong_size(d);
            CHECK(starts(
                thrown([&] { (void)l.open(main_set, &host_set); }),
                "replica " + (d / main_path.filename()).string() + ": size "));
        }
        SUBCASE("a missing directory, listed before a bad one") {
            const fs::path missing = l.tmp.path / "missing";
            l.dirs.push_back(missing);
            wrong_size(l.add("r1", "fake1n1", {main_path}));
            CHECK(thrown([&] {
                      (void)l.open(main_set, &host_set);
                  }) == "replica " + missing.string() + ": cannot open the directory: No such file or directory");
        }
        SUBCASE("a directory holding no listed shard") {
            const fs::path d = l.add("r1", "fake1n1", std::initializer_list<fs::path>{});
            std::ofstream(d / "notes.txt") << "x";
            CHECK(thrown([&] {
                      (void)l.open(main_set, &host_set);
                  }) == "replica " + d.string() + ": holds no shard of the model (single.gguf, host-overlay.gguf)");
        }
        SUBCASE("a corrupted GGUF header") {
            const fs::path d = l.tmp.path / "bad_hdr";
            fs::create_directories(d);
            const fs::path bad_file = d / main_path.filename();
            const int fd = ::open(bad_file.c_str(), O_CREAT | O_WRONLY | O_TRUNC | O_CLOEXEC, 0644);
            REQUIRE(fd >= 0);
            REQUIRE(::pwrite(fd, "XXXX", 4, 0) == 4);
            REQUIRE(::ftruncate(fd, static_cast<off_t>(fs::file_size(main_path))) == 0);
            ::close(fd);
            l.disk[d] = "fake1n1";
            l.dirs.push_back(d);
            const std::string what = thrown([&] { (void)l.open(main_set, &host_set); });
            CHECK(what.find("invalid GGUF header") != std::string::npos);
        }
    }
}
