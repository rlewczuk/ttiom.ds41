// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>
#include <linux/magic.h>
#include <sys/vfs.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <map>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "bfp8.hpp"
#include "loader_test.hpp"
#include "ref_dump.hpp"
#include "test_paths.hpp"
#include "ttiom/loader/checksum.hpp"
#include "ttiom/loader/error.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/io.hpp"
#include "ttiom/engine/model.hpp"
#include "ttiom/loader/model_dir.hpp"

using ttiom::FileRole;
using ttiom::LoadError;
using ttiom::Matrix;
using ttiom::ModelDir;
using ttiom::ModelFiles;
using ttiom::ModelShape;
using ttiom::test::RefDump;
using ttiom::test::loader::deepseek_files;
using ttiom::test::loader::fixture;
using ttiom::test::loader::qwen4_files;
using ttiom::test::loader::record;
using ttiom::test::loader::restore;
using ttiom::test::loader::scratch_base;
using ttiom::test::loader::scratch_dir;
using ttiom::test::loader::scratch_file;
using json = nlohmann::json;

namespace {

const std::string pack_name = "device-pack.gguf";
const std::string engram_name = "engram.gguf";
const std::string profile_name = "usage-profile.shipped";
const std::string coded_name = "coded-pack.gguf";
const std::string host_name = "host-pack.gguf";
const std::string coded_bfp8_name = "coded-pack-bfp8.gguf";
constexpr std::uint64_t pack_d = std::uint64_t{16} * 1024 * 1024;
constexpr std::uint64_t engram_d = std::uint64_t{64} * 1024;

const json& modeldir_record() { return record()["modeldir"]; }

std::string shard_name(std::uint32_t file) { return ttiom::IstaGguf::shard_name(file).string(); }

ModelShape shape_from_record() {
    const json& s = modeldir_record()["shape"];
    return {
        .layers = s["layers"].get<int>(),
        .experts = s["experts"].get<int>(),
        .hidden = s["hidden"].get<std::uint32_t>(),
        .intermediate = s["intermediate"].get<std::uint32_t>(),
        .ista_tensors = s["ista_tensors"].get<std::uint32_t>()};
}

// The mini Qwen shape of record["qwen4_coded"].
ModelShape qwen4_coded_shape() {
    const json& s = record()["qwen4_coded"]["shape"];
    return {
        .layers = s["layers"].get<int>(),
        .experts = s["experts"].get<int>(),
        .hidden = s["hidden"].get<std::uint32_t>(),
        .intermediate = s["intermediate"].get<std::uint32_t>(),
        .ista_tensors = 0};
}

std::filesystem::path next_copy_dir() {
    static std::atomic<int> next{0};
    return scratch_dir() / ("modeldir-" + std::to_string(next++));
}

// Files over this size are hard links in a ModelCopy: the Pack, the Engram File, the shards.
constexpr std::uintmax_t linked_size = 64U << 10;

// A copy of the synthetic Model Directory under scratch_dir() (tmpfs when TTIOM_TEST_TMP_DIR is set: its writes and
// O_DIRECT reads never wait on the disk), removed at construction and destruction: the small files copied, the large
// ones hard links to the process's writable copies (scratch_file), which a test may change in place and the destructor
// restores to the fixture's bytes. A full copy wrote ~33 MB per case (subcase), a private
// copy of a changed Pack ~30 MB (docs/TESTING_MANUAL.md § Test disk writes). One at a
// time; the shared fixture is never written.
struct ModelCopy {
    std::filesystem::path dir;
    std::vector<std::string> linked;
    inline static int alive = 0;
    ModelCopy() : dir(next_copy_dir()) {
        REQUIRE(alive == 0);  // they share the linked files
        ++alive;
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        for (const auto& file : std::filesystem::directory_iterator(fixture("model"))) {
            const auto name = file.path().filename().string();
            if (name == coded_name || name == host_name) {
                // The Coded and the Host Pack: a link to the read-only fixture, which a test replaces
                // (sparse_*_pack) rather than writes; a symlink, as the fixture is on another file system.
                std::filesystem::create_symlink(file.path(), dir / name);
            } else if (file.file_size() > linked_size) {
                std::filesystem::create_hard_link(scratch_file(name), dir / name);
                linked.push_back(name);
            } else {
                std::filesystem::copy_file(file.path(), dir / name);
                std::filesystem::permissions(
                    dir / name, std::filesystem::perms::owner_write, std::filesystem::perm_options::add);
            }
        }
    }
    ModelCopy(const ModelCopy&) = delete;
    ModelCopy& operator=(const ModelCopy&) = delete;
    ~ModelCopy() {
        std::error_code ignored;
        std::filesystem::remove_all(dir, ignored);
        for (const auto& name : linked) {
            restore(scratch_file(name), fixture("model") / name);
        }
        --alive;
    }
    std::filesystem::path operator/(const std::string& name) const { return dir / name; }
    ModelDir open() const { return ModelDir::open(dir, deepseek_files(shape_from_record())); }
};

std::uint8_t get_byte(const std::filesystem::path& path, std::uint64_t offset) {
    std::ifstream f(path, std::ios::binary);
    REQUIRE(f);
    f.seekg(static_cast<std::streamoff>(offset));
    char c = 0;
    REQUIRE(f.get(c));
    return static_cast<std::uint8_t>(c);
}

void set_byte(const std::filesystem::path& path, std::uint64_t offset, std::uint8_t value) {
    std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
    REQUIRE(f);
    f.seekp(static_cast<std::streamoff>(offset));
    f.put(static_cast<char>(value));
    REQUIRE(f);
}

// Changes one bit of the byte at offset.
void flip(const std::filesystem::path& path, std::uint64_t offset) {
    set_byte(path, offset, get_byte(path, offset) ^ 0x01);
}

void edit_manifest(const ModelCopy& copy, const std::function<void(json&)>& edit) {
    const auto path = copy / "manifest.json";
    json manifest;
    {
        std::ifstream f(path);
        REQUIRE(f);
        manifest = json::parse(f);
    }
    edit(manifest);
    std::ofstream(path) << manifest.dump(2) << "\n";
}

json& entry(json& manifest, const std::string& name) {
    for (json& e : manifest["files"]) {
        if (e["name"] == name) {
            return e;
        }
    }
    FAIL("no manifest entry " << name);
    throw std::logic_error("unreachable");
}

std::string entry_checksum(const ModelCopy& copy, const std::string& name) {
    std::ifstream f(copy / "manifest.json");
    json manifest = json::parse(f);
    return entry(manifest, name)["checksum"].get<std::string>();
}

// Sets the entry's size and checksum to the file's, through PACK's checksum, so a
// deliberate change reaches the check behind the manifest's.
void refresh_entry(const ModelCopy& copy, const std::string& name) {
    edit_manifest(copy, [&](json& manifest) {
        json& e = entry(manifest, name);
        const ttiom::io::DirectReader reader(copy / name);
        const std::uint64_t covered = e["covers"] == "header" ? e["header_bytes"].get<std::uint64_t>() : reader.size();
        ttiom::io::AlignedBuffer buf;
        e["size"] = reader.size();
        e["checksum"] = ttiom::checksum(reader, 0, covered, buf).hex();
    });
}

// A byte inside the <arch>.header_pad spaces of a ttiom GGUF: the string value
// starts after the key, its u32 type and its u64 length.
std::uint64_t filler_offset(
    const std::filesystem::path& path, const std::string& key, std::uint64_t d, std::uint8_t filler = 0x20) {
    std::ifstream f(path, std::ios::binary);
    REQUIRE(f);
    std::string header(d, '\0');
    REQUIRE(f.read(header.data(), static_cast<std::streamsize>(d)));
    const auto at = header.find(key);
    REQUIRE(at != std::string::npos);
    const std::uint64_t offset = at + key.size() + 4 + 8 + 100;
    REQUIRE(get_byte(path, offset) == filler);
    return offset;
}

// Replaces the copy's Coded Pack by a sparse file of the fixture's size, so that a case can change it within
// 8 MiB of writes (docs/TESTING_MANUAL.md § Test disk writes): the fixture's header with its header_pad
// filler left a hole (zeros: still a valid STRING, but another header checksum, which the manifest entry
// then gets), and the payloads written only with_payloads (~6.4 MiB; the quick check reads none). Writes
// ~10 KiB, or ~6.4 MiB with the payloads.
void sparse_coded_pack(const ModelCopy& copy, bool with_payloads);
// The same for the Host Pack, its records written only with_records (~3.5 MiB).
void sparse_host_pack(const ModelCopy& copy, bool with_records);

// fn throws LoadError whose message holds every one of parts.
void require_throws_naming(const std::function<void()>& fn, std::initializer_list<std::string> parts) {
    try {
        fn();
    } catch (const LoadError& e) {
        const std::string what = e.what();
        INFO(what);
        for (const auto& part : parts) {
            CHECK_MESSAGE(what.find(part) != std::string::npos, "missing: " << part);
        }
        return;
    }
    FAIL("no LoadError; expected one naming " << *parts.begin());
}

std::vector<std::string> listed_names() {
    std::vector<std::string> names;
    for (const json& f : modeldir_record()["files"]) {
        names.push_back(f["name"].get<std::string>());
    }
    return names;
}

// The progress calls of one verify_full, by file.
using Progress = std::map<std::string, std::vector<double>>;

Progress verify(const ModelDir& model, unsigned threads) {
    Progress calls;
    model.verify_full(threads, [&](std::string_view file, double done) { calls[std::string(file)].push_back(done); });
    return calls;
}

// Every listed file reported, in [0, 1], never decreasing, ending with its only 1.0.
void check_progress(const Progress& calls, const std::vector<std::string>& listed) {
    std::vector<std::string> reported;
    for (const auto& [file, values] : calls) {
        CAPTURE(file);
        reported.push_back(file);
        REQUIRE(!values.empty());
        CHECK(std::is_sorted(values.begin(), values.end()));
        CHECK(values.front() >= 0.0);
        CHECK(values.back() == 1.0);
        CHECK(std::count(values.begin(), values.end(), 1.0) == 1);
    }
    std::vector<std::string> expected = listed;
    std::sort(expected.begin(), expected.end());
    CHECK(reported == expected);
}

// copy's manifest without the entries of names; the files stay.
void drop_entries(const ModelCopy& copy, const std::vector<std::string>& names) {
    edit_manifest(copy, [&](json& m) {
        json& files = m["files"];
        files.erase(
            std::remove_if(
                files.begin(),
                files.end(),
                [&](const json& f) {
                    return std::find(names.begin(), names.end(), f["name"].get<std::string>()) != names.end();
                }),
            files.end());
    });
}

// The listed names but names.
std::vector<std::string> listed_names_but(const std::vector<std::string>& names) {
    std::vector<std::string> left;
    for (const auto& name : listed_names()) {
        if (std::find(names.begin(), names.end(), name) == names.end()) {
            left.push_back(name);
        }
    }
    return left;
}

std::vector<std::string> shard_names() {
    std::vector<std::string> names;
    for (std::uint32_t i = 0; i < ttiom::IstaGguf::shard_count; ++i) {
        names.push_back(shard_name(i));
    }
    return names;
}

// A Model with the Device Pack, the Coded Pack and the Engram File, and the Usage Profile optional:
// no ISTA shards, no Host Pack.
ModelFiles without_shards() {
    return {
        .required = {FileRole::device_pack, FileRole::coded_pack, FileRole::engram},
        .optional = {FileRole::usage_profile},
        .shape = shape_from_record()};
}

// fn throws std::invalid_argument whose message holds part.
void require_invalid_naming(const std::function<void()>& fn, const std::string& part) {
    try {
        fn();
    } catch (const std::invalid_argument& e) {
        INFO(e.what());
        CHECK(std::string(e.what()).find(part) != std::string::npos);
        return;
    }
    FAIL("no std::invalid_argument; expected one naming " << part);
}

std::uint64_t record_offset(const json& tensors, const std::string& name) {
    for (const json& t : tensors) {
        if (t["name"] == name) {
            return t["offset"].get<std::uint64_t>();
        }
    }
    FAIL("no tensor " << name << " in the record");
    return 0;
}

std::string record_checksum(const std::string& name, const json& described = modeldir_record()) {
    for (const json& f : described["files"]) {
        if (f["name"] == name) {
            return f["checksum"].get<std::string>();
        }
    }
    FAIL("no file " << name << " in the record");
    return {};
}

// $TTIOM_MODEL_DIR, or exit 77 (ctest's skip) while it holds no manifest.json:
// 002-ENGINE/CONVERT builds the real Model Directory.
std::filesystem::path real_dir_or_skip() {
    const auto dir = ttiom::test::require_path("TTIOM_MODEL_DIR");
    if (!std::filesystem::exists(dir / "manifest.json")) {
        std::cerr << "skipped: no " << (dir / "manifest.json").string()
                  << "; the Model Directory is built by 002-ENGINE/CONVERT\n";
        std::exit(77);
    }
    return dir;
}

// VmRSS of /proc/self/status, in bytes.
std::uint64_t vm_rss() {
    std::ifstream status("/proc/self/status");
    for (std::string line; std::getline(status, line);) {
        if (line.starts_with("VmRSS:")) {
            return std::stoull(line.substr(6)) * 1024;  // "VmRSS:     123 kB"
        }
    }
    FAIL("no VmRSS in /proc/self/status");
    return 0;
}

// A tensor's bytes from a GGUF file, through gguf::Reader and a buffered DirectReader.
std::vector<std::byte> gguf_tensor_bytes(const std::filesystem::path& path, const std::string& name) {
    const ttiom::gguf::Reader header(path);
    const auto* info = header.find(name);
    REQUIRE_MESSAGE(info != nullptr, path.string() << ": no " << name);
    std::vector<std::byte> bytes(info->size);
    ttiom::io::DirectReader(path, false).read(info->offset, bytes);
    return bytes;
}

template <class T>
std::vector<std::byte> as_bytes_vector(std::span<const T> values) {
    const auto bytes = std::as_bytes(values);
    return {bytes.begin(), bytes.end()};
}

// copy/name a sparse copy of the fixture's ttiom GGUF: its header with the <arch>.header_pad filler a hole, and the
// given payload ranges; its manifest entry refreshed.
void sparse_pack(const ModelCopy& copy, const std::string& name, const std::string& arch, const json* payloads) {
    const auto original = fixture("model") / name;
    const auto path = copy / name;
    std::string header(pack_d, '\0');
    {
        std::ifstream f(original, std::ios::binary);
        REQUIRE(f.read(header.data(), static_cast<std::streamsize>(pack_d)));
    }
    const std::string key = arch + ".header_pad";
    const auto at = header.find(key);
    REQUIRE(at != std::string::npos);
    std::uint64_t length = 0;
    std::memcpy(&length, header.data() + at + key.size() + 4, sizeof length);  // after the key and its u32 type
    const std::uint64_t fill = at + key.size() + 4 + 8, fill_end = fill + length;
    REQUIRE(fill_end < pack_d);
    std::filesystem::remove(path);
    {
        std::ofstream f(path, std::ios::binary);
        f.write(header.data(), static_cast<std::streamsize>(fill));
        f.seekp(static_cast<std::streamoff>(fill_end));
        f.write(header.data() + fill_end, static_cast<std::streamsize>(pack_d - fill_end));
        if (payloads != nullptr) {
            std::ifstream from(original, std::ios::binary);
            for (const json& t : *payloads) {
                std::vector<char> bytes(t["size"].get<std::size_t>());
                from.seekg(t["offset"].get<std::streamoff>());
                REQUIRE(from.read(bytes.data(), static_cast<std::streamsize>(bytes.size())));
                f.seekp(t["offset"].get<std::streamoff>());
                f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
            }
        }
        REQUIRE(f);
    }
    std::filesystem::resize_file(path, std::filesystem::file_size(original));
    refresh_entry(copy, name);
}

void sparse_coded_pack(const ModelCopy& copy, const bool with_payloads) {
    sparse_pack(copy, coded_name, "ttiom-coded", with_payloads ? &record()["coded"]["tensors"] : nullptr);
}

void sparse_host_pack(const ModelCopy& copy, const bool with_records) {
    sparse_pack(copy, host_name, "ttiom-host", with_records ? &record()["host"]["records"] : nullptr);
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("loader scratch: on TTIOM_TEST_TMP_DIR when set") {
        const std::string src = std::filesystem::canonical(TTIOM_SOURCE_DIR).generic_string();
        std::string expected = std::filesystem::path(src).filename().string();
        const auto cswtmp = src.rfind("/.cswtmp/");
        const auto work = src.rfind("/.cswd/work/");
        std::string_view rest;
        if (cswtmp != std::string::npos && (work == std::string::npos || cswtmp > work)) {
            const auto after_proj = src.find('/', cswtmp + std::string_view("/.cswtmp/").size());
            if (after_proj != std::string::npos) {
                rest = std::string_view(src).substr(after_proj + 1);
            }
        } else if (work != std::string::npos) {
            rest = std::string_view(src).substr(work + std::string_view("/.cswd/work/").size());
        }
        if (!rest.empty()) {
            expected.assign(rest);
            for (size_t i = 0; (i = expected.find('/', i)) != std::string::npos; i += 2) {
                expected.replace(i, 1, "--");
            }
        }
        CHECK(std::string(TTIOM_CHECKOUT_NAME) == expected);

        const std::string pid = std::to_string(::getpid());
        const std::filesystem::path old = std::filesystem::path(TTIOM_LOADER_FIXTURES "-scratch") / pid;
        CHECK(scratch_base(nullptr) == old);
        CHECK(scratch_base("") == old);
        CHECK(scratch_base("/fast") == std::filesystem::path("/fast") / expected / ("loader-" + pid));

        const char* fast = std::getenv("TTIOM_TEST_TMP_DIR");
        CHECK(scratch_dir() == scratch_base(fast));
        const auto file = scratch_file(engram_name);
        CHECK(file.parent_path().parent_path() == scratch_dir());
        if (fast != nullptr && *fast != '\0') {
            MESSAGE("TTIOM_TEST_TMP_DIR=" << std::string(fast));
            struct statfs fs{};
            REQUIRE(::statfs(file.c_str(), &fs) == 0);
            CHECK(fs.f_type == TMPFS_MAGIC);
        }
    }

    TEST_CASE("modeldir: the synthetic directory opens") {
        const ModelShape shape = shape_from_record();
        {
            const ModelDir model = ModelDir::open(fixture("model"), deepseek_files(shape));
            CHECK(model.manifest()["format"] == "ttiom-manifest");
            CHECK(model.manifest()["files"].size() == 9);
            CHECK(model.shipped_profile() == fixture("model") / profile_name);
            CHECK(model.learned_profile() == fixture("model") / "usage-profile.learned");

            const ttiom::PackTensor& embedding = model.embedding();
            CHECK(embedding.name == "embed.weight");
            CHECK(embedding.format == ttiom::TensixFormat::bf16);
            CHECK(embedding.layout.row_major());
            CHECK(embedding.shape[2] == shape.hidden);

            CHECK(model.device_pack().layers() == shape.layers);
            CHECK(model.device_pack().experts() == shape.experts);
            const auto& gate = model.ista().experts(shape.layers - 1, Matrix::gate);
            CHECK(
                gate.ne == std::array<std::uint64_t, 3>{
                               shape.hidden, shape.intermediate, static_cast<std::uint64_t>(shape.experts)});
            CHECK(model.engram().path() == fixture("model") / engram_name);
            CHECK(model.engram().token_map().size() == record()["engram"]["token_map"].size());
        }
    }

    TEST_CASE("modeldir: open lists and checks the four ISTA shards but maps none of them") {
        const ModelDir model = ModelDir::open(fixture("model"), deepseek_files(shape_from_record()));
        std::vector<std::string> shards;
        for (std::uint32_t file = 0; file < ttiom::IstaGguf::shard_count; ++file) {
            const std::filesystem::path path = fixture("model") / ttiom::IstaGguf::shard_name(file);
            REQUIRE(std::filesystem::exists(path));
            CHECK(model.ista().reader(file).size() == std::filesystem::file_size(path));
            shards.push_back(path.string());
            shards.push_back(std::filesystem::canonical(path).string());
        }
        std::ifstream maps("/proc/self/maps");
        REQUIRE(maps);
        for (std::string line; std::getline(maps, line);) {
            for (const std::string& shard : shards) {
                CHECK_MESSAGE(line.find(shard) == std::string::npos, line);
            }
        }
    }

    TEST_CASE("modeldir: a moved ModelDir keeps its readers") {
        ModelDir a = ModelDir::open(fixture("model"), deepseek_files(shape_from_record()));
        const ttiom::DevicePack* pack = &a.device_pack();
        const ttiom::PackTensor* embedding = &a.embedding();
        const ModelDir b = std::move(a);
        CHECK(&b.device_pack() == pack);
        CHECK(&b.embedding() == embedding);
    }

    TEST_CASE("modeldir: learned_profile is the same with no usage-profile.learned") {
        const ModelCopy copy;
        std::filesystem::remove(copy / "usage-profile.learned");
        CHECK(copy.open().learned_profile() == copy / "usage-profile.learned");
    }

    TEST_CASE("modeldir: a missing or wrong manifest throws naming manifest.json") {
        const ModelCopy copy;
        SUBCASE("missing") {
            std::filesystem::remove(copy / "manifest.json");
            require_throws_naming([&] { copy.open(); }, {"manifest.json"});
        }
        SUBCASE("not JSON") {
            std::ofstream(copy / "manifest.json") << "{nope";
            require_throws_naming([&] { copy.open(); }, {"manifest.json"});
        }
        SUBCASE("format") {
            edit_manifest(copy, [](json& m) { m["format"] = "ttiom-other"; });
            require_throws_naming([&] { copy.open(); }, {"manifest.json", "format", "ttiom-other", "ttiom-manifest"});
        }
        SUBCASE("version [2, 0]") {
            edit_manifest(copy, [](json& m) { m["version"] = {2, 0}; });
            require_throws_naming([&] { copy.open(); }, {"manifest.json", "version", "2", "1"});
        }
        SUBCASE("checksum algorithm") {
            edit_manifest(copy, [](json& m) { m["checksum"]["algorithm"] = "sha256"; });
            require_throws_naming([&] { copy.open(); }, {"manifest.json", "sha256", "xxh3-128"});
        }
        SUBCASE("piece_bytes") {
            edit_manifest(copy, [](json& m) { m["checksum"]["piece_bytes"] = 1024; });
            require_throws_naming([&] { copy.open(); }, {"manifest.json", "1024", "268435456"});
        }
    }

    TEST_CASE("modeldir: an entry of an unknown major throws naming the file and both majors") {
        // (file, major in the entry, the majors this reader knows); a Pack entry [1, 0] is an old Pack.
        for (const auto& [name, major, known] :
             {std::tuple{pack_name, 1, "2–3"},
              std::tuple{pack_name, 4, "2–3"},
              std::tuple{engram_name, 3, "1–2"},
              std::tuple{coded_name, 3, "1–2"},
              std::tuple{profile_name, 2, "1"}}) {
            CAPTURE(name);
            CAPTURE(major);
            const ModelCopy copy;
            edit_manifest(copy, [&](json& m) { entry(m, name)["version"] = {major, 0}; });
            require_throws_naming(
                [&] { copy.open(); },
                {"manifest.json", name, "version major " + std::to_string(major) + ", this reader knows " + known});
        }
    }

    TEST_CASE("modeldir: an old Pack header behind a [2, 0] entry throws naming the file and both majors") {
        const ModelCopy copy;
        // ttiom-pack.version_major's UINT32 value follows the key and its u32 type.
        const std::string key = "ttiom-pack.version_major";
        std::string header(4096, '\0');
        {
            std::ifstream f(copy / pack_name, std::ios::binary);
            REQUIRE(f.read(header.data(), static_cast<std::streamsize>(header.size())));
        }
        const auto at = header.find(key);
        REQUIRE(at != std::string::npos);
        const std::uint64_t value = at + key.size() + 4;
        REQUIRE(get_byte(copy / pack_name, value) == 2);
        set_byte(copy / pack_name, value, 1);
        refresh_entry(copy, pack_name);  // the header checksum passes: the GGUF major check is the one reached
        require_throws_naming([&] { copy.open(); }, {pack_name, "ttiom-pack.version_major: 1, this reader knows 2–3"});
    }

    TEST_CASE("modeldir: each fixed file missing from the manifest throws naming it") {
        for (const std::string& name : listed_names()) {
            if (name == host_name) {
                continue;  // optional: "modeldir: host ..." below
            }
            CAPTURE(name);
            const ModelCopy copy;
            edit_manifest(copy, [&](json& m) {
                json& files = m["files"];
                for (auto it = files.begin(); it != files.end(); ++it) {
                    if ((*it)["name"] == name) {
                        files.erase(it);
                        break;
                    }
                }
            });
            require_throws_naming([&] { copy.open(); }, {"manifest.json", name});
        }
    }

    TEST_CASE("modeldir: a malformed entry throws naming manifest.json, the entry and the key") {
        const ModelCopy copy;
        SUBCASE("size a string") {
            edit_manifest(copy, [](json& m) { entry(m, engram_name)["size"] = "12"; });
            require_throws_naming([&] { copy.open(); }, {"manifest.json", engram_name, "size", "string"});
        }
        SUBCASE("checksum not hex") {
            edit_manifest(copy, [](json& m) { entry(m, engram_name)["checksum"] = "xyz"; });
            require_throws_naming([&] { copy.open(); }, {"manifest.json", engram_name, "checksum", "xyz"});
        }
        SUBCASE("covers unknown") {
            edit_manifest(copy, [](json& m) { entry(m, profile_name)["covers"] = "half"; });
            require_throws_naming([&] { copy.open(); }, {"manifest.json", profile_name, "covers", "half"});
        }
        SUBCASE("the Pack covering the file") {
            edit_manifest(copy, [](json& m) {
                entry(m, pack_name)["covers"] = "file";
                entry(m, pack_name).erase("header_bytes");
            });
            require_throws_naming([&] { copy.open(); }, {"manifest.json", pack_name, "covers", "header"});
        }
        SUBCASE("the Engram File's header_bytes") {
            edit_manifest(copy, [](json& m) { entry(m, engram_name)["header_bytes"] = 4096; });
            require_throws_naming([&] { copy.open(); }, {"manifest.json", engram_name, "4096", "65536"});
        }
        SUBCASE("a role on a fixed name") {
            edit_manifest(copy, [](json& m) { entry(m, shard_name(1))["role"] = "engram"; });
            require_throws_naming([&] { copy.open(); }, {"manifest.json", shard_name(1), "engram", "ista-shard"});
        }
        SUBCASE("a name listed twice") {
            edit_manifest(copy, [](json& m) { m["files"].push_back(entry(m, profile_name)); });
            require_throws_naming([&] { copy.open(); }, {"manifest.json", profile_name, "twice"});
        }
        SUBCASE("a path, not a plain name") {
            edit_manifest(copy, [](json& m) {
                json extra = entry(m, profile_name);
                extra["name"] = "sub/x";
                extra["role"] = "extra";
                m["files"].push_back(extra);
            });
            require_throws_naming([&] { copy.open(); }, {"manifest.json", "sub/x"});
        }
        SUBCASE("a reserved name") {
            edit_manifest(copy, [](json& m) {
                json extra = entry(m, profile_name);
                extra["name"] = "usage-profile.learned";
                extra["role"] = "extra";
                m["files"].push_back(extra);
            });
            require_throws_naming([&] { copy.open(); }, {"manifest.json", "usage-profile.learned"});
        }
    }

    TEST_CASE("modeldir: each listed file deleted throws naming it") {
        for (const std::string& name : listed_names()) {
            CAPTURE(name);
            const ModelCopy copy;
            std::filesystem::remove(copy / name);
            require_throws_naming([&] { copy.open(); }, {name});
        }
    }

    TEST_CASE("modeldir: a listed file replaced by a directory throws naming it") {
        const ModelCopy copy;
        std::filesystem::remove(copy / profile_name);
        std::filesystem::create_directory(copy / profile_name);
        require_throws_naming([&] { copy.open(); }, {profile_name, "regular"});
    }

    TEST_CASE("modeldir: a file of another size throws naming it and both sizes") {
        const ModelCopy copy;
        SUBCASE("one byte appended to a shard") {
            const auto path = copy / shard_name(2);
            const auto size = std::filesystem::file_size(path);
            std::ofstream(path, std::ios::binary | std::ios::app).put('\0');
            require_throws_naming(
                [&] { copy.open(); }, {shard_name(2), std::to_string(size + 1), std::to_string(size)});
        }
        SUBCASE("the profile truncated by one byte") {
            const auto path = copy / profile_name;
            const auto size = std::filesystem::file_size(path);
            std::filesystem::resize_file(path, size - 1);
            require_throws_naming([&] { copy.open(); }, {profile_name, std::to_string(size - 1), std::to_string(size)});
        }
    }

    TEST_CASE("modeldir: a covers header file shorter than header_bytes throws naming it") {
        const ModelCopy copy;
        std::filesystem::resize_file(copy / engram_name, engram_d - 1);
        edit_manifest(copy, [](json& m) { entry(m, engram_name)["size"] = engram_d - 1; });
        require_throws_naming([&] { copy.open(); }, {engram_name, std::to_string(engram_d - 1), "65536"});
    }

    TEST_CASE("modeldir: a flipped header filler byte throws naming the file and the manifest checksum") {
        for (const auto& [name, arch, d] :
             {std::tuple{pack_name, std::string("ttiom-pack"), pack_d},
              std::tuple{engram_name, std::string("ttiom-engram"), engram_d}}) {
            CAPTURE(name);
            const ModelCopy copy;
            flip(copy / name, filler_offset(copy / name, arch + ".header_pad", d));
            std::string expected;
            for (const json& f : modeldir_record()["files"]) {
                if (f["name"] == name) {
                    expected = f["checksum"].get<std::string>();
                }
            }
            require_throws_naming([&] { copy.open(); }, {name, expected, "checksum"});
        }
    }

    TEST_CASE("modeldir: a wrong Usage Profile header throws naming the profile and both values") {
        const ModelCopy copy;
        const auto path = copy / profile_name;
        const ModelShape shape = shape_from_record();
        SUBCASE("magic") {
            set_byte(path, 7, 'X');
            refresh_entry(copy, profile_name);
            require_throws_naming([&] { copy.open(); }, {profile_name, "TTIOM-UX", "TTIOM-UP"});
        }
        SUBCASE("layers") {
            set_byte(path, 16, static_cast<std::uint8_t>(shape.layers + 1));
            refresh_entry(copy, profile_name);
            require_throws_naming(
                [&] { copy.open(); },
                {profile_name, "layers", std::to_string(shape.layers + 1), std::to_string(shape.layers)});
        }
        SUBCASE("count type") {
            set_byte(path, 24, 2);
            refresh_entry(copy, profile_name);
            require_throws_naming([&] { copy.open(); }, {profile_name, "count type", "2", "1"});
        }
        SUBCASE("experts") {
            set_byte(path, 20, static_cast<std::uint8_t>(shape.experts + 1));
            refresh_entry(copy, profile_name);
            require_throws_naming(
                [&] { copy.open(); },
                {profile_name, "experts", std::to_string(shape.experts + 1), std::to_string(shape.experts)});
        }
        SUBCASE("major") {
            set_byte(path, 8, 2);
            refresh_entry(copy, profile_name);
            require_throws_naming([&] { copy.open(); }, {profile_name, "major", "2", "1"});
        }
        SUBCASE("a count missing") {
            std::filesystem::resize_file(path, std::filesystem::file_size(path) - 8);
            refresh_entry(copy, profile_name);
            require_throws_naming([&] { copy.open(); }, {profile_name, "size"});
        }
        SUBCASE("header_bytes below 128") {
            set_byte(path, 12, 64);
            refresh_entry(copy, profile_name);
            require_throws_naming([&] { copy.open(); }, {profile_name, "header_bytes", "64", "128"});
        }
    }

    TEST_CASE("modeldir: the 40-layer shape throws naming the Pack and both layer counts") {
        const int layers = shape_from_record().layers;
        require_throws_naming(
            [] { (void)ModelDir::open(fixture("model"), deepseek_files()); },
            {pack_name, std::to_string(layers), "40"});
    }

    TEST_CASE("modeldir: one ModelShape field changed throws naming the first file holding it") {
        const ModelShape good = shape_from_record();
        auto check = [](ModelShape shape, const std::string& file, std::uint64_t found, std::uint64_t expected) {
            require_throws_naming(
                [&] { (void)ModelDir::open(fixture("model"), deepseek_files(shape)); },
                {file, std::to_string(found), std::to_string(expected)});
        };
        SUBCASE("layers") {
            ModelShape s = good;
            s.layers += 1;
            check(s, pack_name, good.layers, s.layers);
        }
        SUBCASE("experts") {
            ModelShape s = good;
            s.experts += 1;
            check(s, pack_name, good.experts, s.experts);
        }
        SUBCASE("hidden") {
            ModelShape s = good;
            s.hidden += 256;
            check(s, pack_name, good.hidden, s.hidden);
        }
        SUBCASE("ista_tensors") {
            ModelShape s = good;
            s.ista_tensors += 1;
            check(s, shard_name(0), good.ista_tensors, s.ista_tensors);
        }
    }

    // ModelShape::intermediate is checked on the Coded Pack's [N, K] only.
    TEST_CASE("modeldir: a Coded Pack matrix of another [N, K] throws naming it and both shapes") {
        const ModelShape good = shape_from_record();
        const auto nk = [](std::uint64_t n, std::uint64_t k) {
            return "[" + std::to_string(n) + ", " + std::to_string(k) + "]";
        };
        ModelShape s = good;
        s.intermediate += 256;
        require_throws_naming(
            [&] { (void)ModelDir::open(fixture("model"), deepseek_files(s)); },
            {coded_name,
             "layers.0.ffn.experts.0.w1.weight",
             nk(good.intermediate, good.hidden),
             nk(s.intermediate, good.hidden)});
    }

    TEST_CASE("modeldir: open never looks at ignored or unlisted files") {
        const ModelCopy copy;
        std::ofstream(copy / "notes.txt") << "not listed";
        SUBCASE("as written") { CHECK_NOTHROW(copy.open()); }
        SUBCASE("replaced by directories") {
            for (const json& name : modeldir_record()["ignored"]) {
                std::filesystem::remove(copy / name.get<std::string>());
                std::filesystem::create_directory(copy / name.get<std::string>());
            }
            CHECK_NOTHROW(copy.open());
        }
        SUBCASE("replaced by empty files") {
            for (const json& name : modeldir_record()["ignored"]) {
                std::filesystem::resize_file(copy / name.get<std::string>(), 0);
            }
            CHECK_NOTHROW(copy.open());
        }
    }

    TEST_CASE("modeldir: verify_full passes with 1 and 8 threads, reporting every listed file") {
        const ModelDir model = ModelDir::open(fixture("model"), deepseek_files(shape_from_record()));
        for (const unsigned threads : {1u, 8u}) {
            CAPTURE(threads);
            check_progress(verify(model, threads), listed_names());
        }
    }

    TEST_CASE("modeldir: verify_full throws at a flipped payload byte naming the file and the tensor") {
        const json& pack_tensors = record()["pack"]["tensors"];
        const json& engram_tensors = record()["engram"]["tensors"];
        const std::string first = pack_tensors[0]["name"].get<std::string>();
        for (const auto& [file, tensor, offset] :
             {std::tuple{pack_name, first, record_offset(pack_tensors, first) + 77},
              std::tuple{pack_name, std::string("embed.weight"), record_offset(pack_tensors, "embed.weight") + 3},
              std::tuple{
                  engram_name,
                  std::string("layers.14.engram.rows"),
                  record_offset(engram_tensors, "layers.14.engram.rows") + 1000},
              std::tuple{
                  engram_name,
                  std::string("engram_token_map.weight"),
                  record_offset(engram_tensors, "engram_token_map.weight") + 5}}) {
            CAPTURE(tensor);
            const ModelCopy copy;
            const ModelDir model = copy.open();
            flip(copy / file, offset);
            require_throws_naming([&] { model.verify_full(4); }, {file, tensor});
        }
    }

    TEST_CASE("modeldir: verify_full throws at a header filler byte flipped after open") {
        for (const auto& [name, arch, d] :
             {std::tuple{pack_name, std::string("ttiom-pack"), pack_d},
              std::tuple{engram_name, std::string("ttiom-engram"), engram_d}}) {
            CAPTURE(name);
            const ModelCopy copy;
            const ModelDir model = copy.open();
            flip(copy / name, filler_offset(copy / name, arch + ".header_pad", d));
            require_throws_naming([&] { model.verify_full(4); }, {name, record_checksum(name)});
        }
    }

    TEST_CASE("modeldir: verify_full throws at a flipped byte of a whole-file entry naming it") {
        std::vector<std::pair<std::string, std::uint64_t>> flips;
        for (std::uint32_t i = 0; i < ttiom::IstaGguf::shard_count; ++i) {
            const json& t = record()["ista"]["shards"][i]["tensors"][0];
            flips.emplace_back(shard_name(i), t["offset"].get<std::uint64_t>() + t["size"].get<std::uint64_t>() / 2);
        }
        flips.emplace_back(profile_name, 128 + 8 * 3);
        for (const auto& [name, offset] : flips) {
            CAPTURE(name);
            const ModelCopy copy;
            const ModelDir model = copy.open();
            flip(copy / name, offset);
            require_throws_naming([&] { model.verify_full(8); }, {name, record_checksum(name)});
        }
    }

    TEST_CASE("modeldir: verify_full throws at a listed file resized after open") {
        const ModelCopy copy;
        const ModelDir model = copy.open();
        std::ofstream(copy / shard_name(3), std::ios::binary | std::ios::app).put('\0');
        require_throws_naming([&] { model.verify_full(2); }, {shard_name(3), "size"});
    }

    TEST_CASE("modeldir: verify_full combines the pieces of an extra file of 2^28 + 1 bytes") {
        const ModelCopy copy;
        const std::string name = "extra.bin";
        constexpr std::uint64_t size = (std::uint64_t{1} << 28) + 1;
        std::ofstream(copy / name).close();
        std::filesystem::resize_file(copy / name, size);  // sparse: zeros never written
        edit_manifest(copy, [&](json& m) {
            m["files"].push_back(
                {{"name", name},
                 {"role", "extra"},
                 {"format", "raw"},
                 {"version", {1, 0}},
                 {"size", size},
                 {"checksum", "ab48184653c398f724ecb9e333a6902c"},
                 {"covers", "file"}});
        });
        const ModelDir model = copy.open();
        auto listed = listed_names();
        listed.push_back(name);
        check_progress(verify(model, 8), listed);

        set_byte(copy / name, size - 1, 1);
        require_throws_naming([&] { model.verify_full(8); }, {name, "ab48184653c398f724ecb9e333a6902c"});
    }

    TEST_CASE("modeldir: verify_full never looks at ignored or unlisted files") {
        const ModelCopy copy;
        std::ofstream(copy / "notes.txt") << "not listed";
        const ModelDir model = copy.open();
        SUBCASE("as written") { check_progress(verify(model, 4), listed_names()); }
        SUBCASE("replaced by directories") {
            for (const json& name : modeldir_record()["ignored"]) {
                std::filesystem::remove(copy / name.get<std::string>());
                std::filesystem::create_directory(copy / name.get<std::string>());
            }
            check_progress(verify(model, 4), listed_names());
        }
        SUBCASE("replaced by empty files") {
            for (const json& name : modeldir_record()["ignored"]) {
                std::filesystem::resize_file(copy / name.get<std::string>(), 0);
            }
            check_progress(verify(model, 4), listed_names());
        }
    }

    TEST_CASE("modeldir: the directory gives the Coded Pack") {
        const ModelDir model = ModelDir::open(fixture("model"), deepseek_files(shape_from_record()));
        CHECK(model.manifest()["version"] == json::array({1, 2}));
        CHECK(model.manifest()["files"].size() == 9);
        const ttiom::CodedPack& coded = model.coded_pack();
        CHECK(coded.metadata().path() == fixture("model") / coded_name);
        CHECK(coded.layers() == shape_from_record().layers);
        CHECK(coded.experts() == shape_from_record().experts);
        REQUIRE(coded.tensors().size() == record()["coded"]["tensors"].size());
        CHECK(coded.tensors()[0].checksum.hex() == record()["coded"]["tensors"][0]["checksum"].get<std::string>());
    }

    TEST_CASE("modeldir: coded header byte flipped, deleted or of another size throws naming it") {
        {
            const ModelCopy copy;
            sparse_coded_pack(copy, false);
            REQUIRE_NOTHROW(copy.open());  // the manifest pins the sparse header
            const std::string pinned = entry_checksum(copy, coded_name);
            flip(copy / coded_name, filler_offset(copy / coded_name, "ttiom-coded.header_pad", pack_d, 0x00));
            require_throws_naming([&] { copy.open(); }, {coded_name, pinned});
        }
        {
            const ModelCopy copy;
            std::filesystem::remove(copy / coded_name);
            require_throws_naming([&] { copy.open(); }, {coded_name, "missing"});
        }
        {
            const ModelCopy copy;
            const auto size = std::filesystem::file_size(copy / coded_name);
            std::filesystem::remove(copy / coded_name);
            std::ofstream(copy / coded_name).close();
            std::filesystem::resize_file(copy / coded_name, size + 1);  // a hole: nothing written
            require_throws_naming([&] { copy.open(); }, {coded_name, "size", std::to_string(size + 1)});
        }
    }

    TEST_CASE("modeldir: a coded source the Device Pack lists must have its size") {
        SUBCASE("a source only the Coded Pack lists opens") {
            const ModelCopy copy;
            const json source = {{"name", "model-00099-of-00099.safetensors"}, {"size", 1}, {"checksum", nullptr}};
            edit_manifest(copy, [&](json& m) { entry(m, coded_name)["sources"].push_back(source); });
            CHECK_NOTHROW(copy.open());
        }
        SUBCASE("a shared source of another size throws") {
            const ModelCopy copy;
            const std::string name = "model-00001-of-00002.safetensors";
            const json source = {{"name", name}, {"size", 123}, {"checksum", nullptr}};
            edit_manifest(copy, [&](json& m) {
                entry(m, pack_name)["sources"].push_back(source);
                entry(m, coded_name)["sources"].push_back({{"name", name}, {"size", 124}, {"checksum", nullptr}});
            });
            require_throws_naming(
                [&] { copy.open(); },
                {"manifest.json", coded_name, name, "of size 124", "lists it at size 123", "another model"});
            // The Device Pack's entry also listing it at the Coded Pack's size: one of its sizes matches.
            edit_manifest(copy, [&](json& m) {
                entry(m, pack_name)["sources"].push_back({{"name", name}, {"size", 124}, {"checksum", nullptr}});
            });
            CHECK_NOTHROW(copy.open());
        }
    }

    TEST_CASE("modeldir: coded verify_full throws at a flipped payload byte naming the file and the tensor") {
        const json& t = record()["coded"]["tensors"][7];
        const auto tensor = t["name"].get<std::string>();
        const ModelCopy copy;
        sparse_coded_pack(copy, true);
        const ModelDir model = copy.open();
        check_progress(verify(model, 4), listed_names());  // every payload as the fixture's
        flip(copy / coded_name, t["offset"].get<std::uint64_t>() + 1000);
        require_throws_naming([&] { model.verify_full(4); }, {coded_name, tensor});
    }

    TEST_CASE("modeldir: host the directory gives the Host Pack, and verify_full hashes each record once") {
        const ModelDir model = ModelDir::open(fixture("model"), deepseek_files(shape_from_record()));
        REQUIRE(model.has_host_pack());
        const ttiom::HostPack& h = model.host_pack();
        CHECK(h.metadata().path() == fixture("model") / host_name);
        CHECK(h.layers() == shape_from_record().layers);
        CHECK(h.checksum(0, 1).hex() == record()["host"]["records"][1]["checksum"].get<std::string>());
        const Progress calls = verify(model, 4);
        check_progress(calls, listed_names());
        // The header's report, then one per record: every record hashed once (each is one piece).
        CHECK(calls.at(host_name).size() == 1 + record()["host"]["records"].size());
    }

    TEST_CASE("modeldir: host a directory without its entry passes both checks, and host_pack() names the step") {
        const auto check = [](const std::filesystem::path& dir) {
            const ModelDir model = ModelDir::open(dir, deepseek_files(shape_from_record()));
            CHECK_FALSE(model.has_host_pack());
            CHECK(model.manifest()["files"].size() == 8);
            CHECK_THROWS_WITH_AS(
                (void)model.host_pack(),
                ((dir / host_name).string() + ": not in manifest.json; run ttiom-convert host-pack").c_str(),
                LoadError);
            model.verify_full(4);
        };
        SUBCASE("[1, 1]") { check(fixture(modeldir_record()["no_host"].get<std::string>())); }
        SUBCASE("[1, 2]") {
            const ModelCopy copy;
            edit_manifest(copy, [&](json& m) {
                json& files = m["files"];
                files.erase(
                    std::remove_if(files.begin(), files.end(), [](const json& f) { return f["name"] == host_name; }),
                    files.end());
            });
            std::filesystem::remove(copy / host_name);
            check(copy.dir);
        }
    }

    TEST_CASE("modeldir: host a wrong size, a flipped header byte or other shards throw naming host-pack.gguf") {
        {
            const ModelCopy copy;
            edit_manifest(
                copy, [&](json& m) { entry(m, host_name)["size"] = entry(m, host_name)["size"].get<int>() + 4096; });
            require_throws_naming([&] { copy.open(); }, {host_name, "size"});
        }
        {
            const ModelCopy copy;
            sparse_host_pack(copy, false);
            REQUIRE_NOTHROW(copy.open());  // the manifest pins the sparse header
            const std::string pinned = entry_checksum(copy, host_name);
            flip(copy / host_name, filler_offset(copy / host_name, "ttiom-host.header_pad", pack_d, 0x00));
            require_throws_naming([&] { copy.open(); }, {host_name, pinned});
        }
        {
            const ModelCopy copy;
            const std::string shard = shard_name(2);
            edit_manifest(copy, [&](json& m) { entry(m, shard)["checksum"] = std::string(32, '0'); });
            require_throws_naming([&] { copy.open(); }, {host_name, "ttiom-host.source.checksum[2]", shard});
        }
    }

    TEST_CASE("modeldir: host verify_full names a flipped record byte and passes a flipped padding byte") {
        const json& records = record()["host"]["records"];
        const json& first = records[0];
        const json& other = records[3];
        const ModelCopy copy;
        sparse_host_pack(copy, true);
        const ModelDir model = copy.open();
        REQUIRE(first["size"].get<std::uint64_t>() % 4096 != 0);
        flip(copy / host_name, first["offset"].get<std::uint64_t>() + first["size"].get<std::uint64_t>() + 7);
        model.verify_full(4);  // the padding is not covered
        flip(copy / host_name, other["offset"].get<std::uint64_t>() + 1000);
        require_throws_naming([&] { model.verify_full(4); }, {host_name, other["name"].get<std::string>()});
    }

    // After the ModelCopy cases above, which pay for the process's scratch copy (scratch_file).
    TEST_CASE(
        "modeldir: files a directory without ISTA shards or Usage Profile opens under a Model without them, not with a "
        "Host Pack") {
        std::vector<std::string> dropped = shard_names();
        dropped.push_back(profile_name);
        const ModelCopy copy;
        drop_entries(copy, dropped);
        {
            const ModelDir model = ModelDir::open(copy.dir, without_shards());
            check_progress(verify(model, 4), listed_names_but(dropped));  // host-pack.gguf a plain entry
            CHECK_THROWS_WITH_AS(
                (void)model.ista(), ((copy / shard_name(0)).string() + ": not in manifest.json").c_str(), LoadError);
        }
        require_throws_naming(
            [&] { (void)ModelDir::open(copy.dir, deepseek_files(shape_from_record())); },
            {"manifest.json", "no entry for " + shard_name(0)});
        // The Host Pack listed, its sources' ISTA shards optional and not held.
        const ModelFiles host_without_shards{
            .required = {FileRole::device_pack, FileRole::coded_pack, FileRole::engram},
            .optional = {FileRole::ista_shards, FileRole::host_pack, FileRole::usage_profile},
            .shape = shape_from_record()};
        require_throws_naming(
            [&] { (void)ModelDir::open(copy.dir, host_without_shards); }, {host_name, "no ISTA shards"});
    }

    TEST_CASE("modeldir: files an optional Usage Profile that is listed is checked") {
        const ModelCopy copy;
        drop_entries(copy, shard_names());
        set_byte(copy / profile_name, 7, 'X');
        refresh_entry(copy, profile_name);
        require_throws_naming(
            [&] { (void)ModelDir::open(copy.dir, without_shards()); }, {profile_name, "TTIOM-UX", "TTIOM-UP"});
    }

    TEST_CASE("modeldir: files open refuses a file set it cannot check") {
        const ModelShape shape = shape_from_record();
        SUBCASE("no Device Pack required") {
            require_invalid_naming(
                [&] {
                    (void)ModelDir::open(
                        fixture("model"),
                        ModelFiles{
                            .required = {FileRole::engram}, .optional = {FileRole::device_pack}, .shape = shape});
                },
                "device_pack");
        }
        SUBCASE("a role in both lists") {
            require_invalid_naming(
                [&] {
                    (void)ModelDir::open(
                        fixture("model"),
                        ModelFiles{
                            .required = {FileRole::device_pack, FileRole::engram},
                            .optional = {FileRole::engram},
                            .shape = shape});
                },
                "engram");
        }
        SUBCASE("the Host Pack without the ISTA shards") {
            require_invalid_naming(
                [&] {
                    (void)ModelDir::open(
                        fixture("model"),
                        ModelFiles{
                            .required = {FileRole::device_pack}, .optional = {FileRole::host_pack}, .shape = shape});
                },
                "host_pack");
        }
    }

    TEST_CASE("modeldir: the converter's mini Qwen directories open with the roles of Qwen's rules") {
        const json& q = record()["qwen4"];
        const json& s = q["shape"];
        const ModelFiles files = qwen4_files(
            {.layers = s["layers"].get<int>(),
             .experts = s["experts"].get<int>(),
             .hidden = s["hidden"].get<std::uint32_t>(),
             .intermediate = s["intermediate"].get<std::uint32_t>(),
             .ista_tensors = 0});
        const ModelDir dir = ModelDir::open(fixture(q["dir"].get<std::string>()), files);
        const ttiom::DevicePack& pack = dir.device_pack();
        CHECK(pack.version_major() == 3);
        CHECK(dir.engram().version() == 2);
        const ttiom::PackTensor* t = pack.find(q["bfp8"]["tensor"].get<std::string>());
        REQUIRE(t != nullptr);
        CHECK(t->format == ttiom::TensixFormat::bfp8_b);
        CHECK(t->bytes.size == 4 * 1088);
        CHECK(pack.find("embed.weight")->format == ttiom::TensixFormat::bf16);
        CHECK(pack.verify(*t));

        // --dense-bf16: version 2, every tensor bf16
        const ModelDir bf16 = ModelDir::open(fixture(q["dense_bf16_dir"].get<std::string>()), files);
        CHECK(bf16.device_pack().version_major() == 2);
        for (const ttiom::PackTensor& u : bf16.device_pack().tensors()) {
            CAPTURE(u.name);
            CHECK(u.format == ttiom::TensixFormat::bf16);
        }
        CHECK(bf16.device_pack().find(q["bfp8"]["tensor"].get<std::string>())->bytes.size == 4 * 2048);

        // Both Coded Packs, written by the converter; the BFP8_b pack only in qwen4-model.
        for (const ttiom::CodedPack* coded : {&dir.coded_pack(), &bf16.coded_pack()}) {
            CHECK(coded->form() == ttiom::CodedForm::mxfp4);
            CHECK(coded->metadata().get<std::uint32_t>("ttiom-coded.version_major") == 2);
        }
        CHECK_FALSE(bf16.has_coded_pack_bfp8());
        REQUIRE(dir.has_coded_pack_bfp8());
        const ttiom::CodedPack& bfp8 = dir.coded_pack_bfp8();
        CHECK(bfp8.form() == ttiom::CodedForm::bfp8_b);
        CHECK(bfp8.metadata().get<std::uint32_t>("ttiom-coded.version_major") == 2);
        CHECK(bfp8.tensors().size() == 48);  // 4 layers x 4 experts x w1, w3, w2

        // One matrix read through the ModelDir against rtn's bfp8 of the checkpoint's values.
        const json& m = q["coded_bfp8"];
        const ttiom::CodedMatrix* t8 = bfp8.find(m["tensor"].get<std::string>());
        REQUIRE(t8 != nullptr);
        const int n = m["rows"].get<int>();
        const int k = m["cols"].get<int>();
        CHECK(t8->n == static_cast<std::uint32_t>(n));
        CHECK(t8->k == static_cast<std::uint32_t>(k));
        std::vector<char> expected;
        {
            std::ifstream f(fixture(m["decode"].get<std::string>()), std::ios::binary);
            REQUIRE(f);
            expected.assign(std::istreambuf_iterator<char>(f), {});
        }
        ttiom::io::AlignedBuffer buf;
        const auto decoded = ttiom::test::devexp::decode_bfp8_pages(bfp8.read(t8->bytes, buf), n, k);
        REQUIRE(decoded.data->size() * sizeof(float) == expected.size());
        CHECK(std::memcmp(decoded.data->data(), expected.data(), expected.size()) == 0);
    }

    TEST_CASE("modeldir: qwen4 coded the mini Qwen directory with both packs opens, and every BFP8_b matrix decodes") {
        const json& q = record()["qwen4_coded"];
        const auto dir = fixture(q["dir"].get<std::string>());
        const ModelDir model = ModelDir::open(dir, qwen4_files(qwen4_coded_shape()));
        CHECK(model.coded_pack().form() == ttiom::CodedForm::mxfp4);
        REQUIRE(model.has_coded_pack_bfp8());
        CHECK(model.coded_pack_bfp8().form() == ttiom::CodedForm::bfp8_b);
        for (const auto& [name, coded] :
             {std::pair{coded_name, &model.coded_pack()}, std::pair{coded_bfp8_name, &model.coded_pack_bfp8()}}) {
            CAPTURE(name);
            CHECK(coded->metadata().path() == dir / name);
            CHECK(coded->metadata().get<std::uint32_t>("ttiom-coded.version_major") == 2);
            const json& tensors = q["packs"][name]["tensors"];
            REQUIRE(coded->tensors().size() == tensors.size());
            for (std::size_t i = 0; i < tensors.size(); ++i) {
                const ttiom::CodedMatrix& t = coded->tensors()[i];
                CAPTURE(t.name);
                CHECK(t.name == tensors[i]["name"].get<std::string>());
                CHECK(t.n == tensors[i]["n"].get<std::uint32_t>());
                CHECK(t.k == tensors[i]["k"].get<std::uint32_t>());
                CHECK(t.pages == tensors[i]["pages"].get<std::uint64_t>());
                CHECK(t.bytes.offset == tensors[i]["offset"].get<std::uint64_t>());
                CHECK(t.bytes.size == tensors[i]["size"].get<std::uint64_t>());
                CHECK(t.bytes.size == t.pages * ttiom::CodedPack::page_bytes);
                CHECK(t.checksum.hex() == tensors[i]["checksum"].get<std::string>());
            }
        }

        // Every BFP8_b matrix, read through the ModelDir, against the generator's values from its draws.
        std::vector<char> expected;
        {
            std::ifstream f(fixture(q["bfp8_decode"].get<std::string>()), std::ios::binary);
            REQUIRE(f);
            expected.assign(std::istreambuf_iterator<char>(f), {});
        }
        std::size_t at = 0;
        ttiom::io::AlignedBuffer buf;
        for (const ttiom::CodedMatrix& t : model.coded_pack_bfp8().tensors()) {
            CAPTURE(t.name);
            const auto decoded = ttiom::test::devexp::decode_bfp8_pages(
                model.coded_pack_bfp8().read(t.bytes, buf), static_cast<int>(t.n), static_cast<int>(t.k));
            const std::size_t bytes = decoded.data->size() * sizeof(float);
            REQUIRE(at + bytes <= expected.size());
            CHECK(std::memcmp(decoded.data->data(), expected.data() + at, bytes) == 0);
            at += bytes;
        }
        CHECK(at == expected.size());

        const Progress calls = verify(model, 4);
        std::vector<std::string> listed;
        for (const json& f : model.manifest()["files"]) {
            listed.push_back(f["name"].get<std::string>());
        }
        CHECK(listed.size() == 5);
        check_progress(calls, listed);
    }

    TEST_CASE("modeldir: qwen4 coded a directory without the BFP8_b pack opens, and coded_pack_bfp8() names the step") {
        const auto dir = fixture(record()["qwen4_coded"]["no_bfp8_dir"].get<std::string>());
        const ModelDir model = ModelDir::open(dir, qwen4_files(qwen4_coded_shape()));
        CHECK(model.coded_pack().form() == ttiom::CodedForm::mxfp4);
        CHECK_FALSE(model.has_coded_pack_bfp8());
        CHECK_THROWS_WITH_AS(
            (void)model.coded_pack_bfp8(),
            ((dir / coded_bfp8_name).string() + ": not in manifest.json; run ttiom-convert coded-pack-bfp8").c_str(),
            LoadError);
        check_progress(verify(model, 4), {pack_name, engram_name, coded_name, profile_name});
    }

    TEST_CASE("modeldir: qwen4 coded packs under each other's names throw naming coded-pack.gguf and the form") {
        const auto dir = fixture(record()["qwen4_coded"]["swapped_dir"].get<std::string>());
        require_throws_naming(
            [&] { (void)ModelDir::open(dir, qwen4_files(qwen4_coded_shape())); },
            {(dir / coded_name).string(), "ttiom-coded.form bfp8_b, but the manifest role coded-pack holds mxfp4"});
    }

    TEST_CASE("modeldir: qwen4 coded a BFP8_b entry of major 1 throws naming the file and major 2") {
        // Symlinks to the fixture's files and an edited manifest: no pack copied.
        const auto from = fixture(record()["qwen4_coded"]["dir"].get<std::string>());
        const auto dir = scratch_dir() / "qwen4-coded-major";
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        json manifest;
        for (const auto& file : std::filesystem::directory_iterator(from)) {
            if (file.path().filename() == "manifest.json") {
                std::ifstream f(file.path());
                manifest = json::parse(f);
            } else {
                std::filesystem::create_symlink(file.path(), dir / file.path().filename());
            }
        }
        for (json& e : manifest["files"]) {
            if (e["name"] == coded_bfp8_name) {
                e["version"] = {1, 0};
            }
        }
        std::ofstream(dir / "manifest.json") << manifest.dump(2) << "\n";
        require_throws_naming(
            [&] { (void)ModelDir::open(dir, qwen4_files(qwen4_coded_shape())); },
            {"manifest.json", coded_bfp8_name, "version major 1, this reader knows 2 for ttiom-coded"});
        std::filesystem::remove_all(dir);
    }

    TEST_CASE("modeldir: qwen4 Qwen's files require the Usage Profile: none, or one of another shape, is refused") {
        // Qwen's own roles (models::qwen4's files()) at the mini shape; symlinks to the fixture's files.
        ModelFiles files = ttiom::engine::model_by_id("qwen4").files();
        files.shape = qwen4_coded_shape();
        const auto from = fixture(record()["qwen4_coded"]["dir"].get<std::string>());
        const auto dir = scratch_dir() / "qwen4-profile";
        const auto linked = [&](bool with_profile) {
            std::filesystem::remove_all(dir);
            std::filesystem::create_directories(dir);
            json manifest;
            for (const auto& file : std::filesystem::directory_iterator(from)) {
                if (file.path().filename() == "manifest.json") {
                    std::ifstream f(file.path());
                    manifest = json::parse(f);
                } else if (file.path().filename() != profile_name) {
                    std::filesystem::create_symlink(file.path(), dir / file.path().filename());
                }
            }
            json kept = json::array();
            for (const json& e : manifest["files"]) {
                if (e["name"] != profile_name || with_profile) {
                    kept.push_back(e);
                }
            }
            manifest["files"] = kept;
            std::ofstream(dir / "manifest.json") << manifest.dump(2) << "\n";
        };
        CHECK_NOTHROW((void)ModelDir::open(from, files));

        linked(false);
        require_throws_naming(
            [&] { (void)ModelDir::open(dir, files); }, {"manifest.json", "no entry for " + profile_name});

        // A profile of 8 experts a layer where the shape has 4: its entry's size matches, the shape does not.
        linked(true);
        const ModelShape shape = qwen4_coded_shape();
        std::vector<char> bytes(128 + 8 * static_cast<std::size_t>(shape.layers) * 8, 0);
        std::memcpy(bytes.data(), "TTIOM-UP", 8);
        const auto put32 = [&](std::size_t at, std::uint32_t v) { std::memcpy(bytes.data() + at, &v, 4); };
        put32(8, 1);  // major 1, minor 0
        put32(12, 128);
        put32(16, static_cast<std::uint32_t>(shape.layers));
        put32(20, 8);
        put32(24, 1);  // u64 counts
        std::ofstream(dir / profile_name, std::ios::binary)
            .write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        json manifest;
        {
            std::ifstream f(dir / "manifest.json");
            manifest = json::parse(f);
        }
        for (json& e : manifest["files"]) {
            if (e["name"] == profile_name) {
                e["size"] = bytes.size();
            }
        }
        std::ofstream(dir / "manifest.json") << manifest.dump(2) << "\n";
        require_throws_naming([&] { (void)ModelDir::open(dir, files); }, {profile_name, "experts 8, expected 4"});
        std::filesystem::remove_all(dir);
    }

    // Last host case of the last test_loader file: no case wrote under the fixture.
    TEST_CASE("modeldir: the shared fixture is unchanged") {
        ttiom::io::AlignedBuffer buf;
        for (const json& f : modeldir_record()["files"]) {
            const auto name = f["name"].get<std::string>();
            CAPTURE(name);
            const ttiom::io::DirectReader reader(fixture("model") / name);
            REQUIRE(reader.size() == f["size"].get<std::uint64_t>());
            const std::uint64_t covered =
                f["covers"] == "header" ? f["header_bytes"].get<std::uint64_t>() : reader.size();
            CHECK(ttiom::checksum(reader, 0, covered, buf).hex() == f["checksum"].get<std::string>());
        }
    }
}

// On the real Model Directory: everything but the full check, then the full check.
TEST_SUITE("model") {
    TEST_CASE("modeldir: real directory opens a second time within 2 s and 256 MB of VmRSS") {
        const auto dir = real_dir_or_skip();
        {
            const ModelDir warm = ModelDir::open(dir, ttiom::engine::model_by_id("deepseek").files());
        }
        const std::uint64_t before = vm_rss();
        const auto start = std::chrono::steady_clock::now();
        const ModelDir model = ModelDir::open(dir, ttiom::engine::model_by_id("deepseek").files());
        const std::chrono::duration<double> took = std::chrono::steady_clock::now() - start;
        const std::uint64_t after = vm_rss();
        MESSAGE("second open: " << took.count() << " s, VmRSS +" << (after - std::min(after, before)) << " B");
        CHECK(took.count() <= 2.0);
        CHECK(after <= before + 256'000'000);
    }

    TEST_CASE("modeldir: real Pack verifies 64 random tensors") {
        const ModelDir model = ModelDir::open(real_dir_or_skip(), ttiom::engine::model_by_id("deepseek").files());
        const auto& pack = model.device_pack();
        const auto tensors = pack.tensors();
        std::mt19937_64 rng(0x6D6F646C);
        std::uniform_int_distribution<std::size_t> tensor_of(0, tensors.size() - 1);
        for (int i = 0; i < 64; ++i) {
            const auto& t = tensors[tensor_of(rng)];
            CAPTURE(t.name);
            CHECK(pack.verify(t));
        }
    }

    TEST_CASE("modeldir: real Engram hash tables equal ISTA shard 1's") {
        const ModelDir model = ModelDir::open(real_dir_or_skip(), ttiom::engine::model_by_id("deepseek").files());
        const auto shard1 = ttiom::test::require_path("TTIOM_ISTA_DIR") / ttiom::IstaGguf::shard_name(0);
        const auto& engram = model.engram();
        CHECK(as_bytes_vector(engram.token_map()) == gguf_tensor_bytes(shard1, "engram_token_map.weight"));
        const auto primes = gguf_tensor_bytes(shard1, "engram_primes.weight");
        const auto offsets = gguf_tensor_bytes(shard1, "engram_offsets.weight");
        const auto multipliers = gguf_tensor_bytes(shard1, "engram_multipliers.weight");
        std::vector<std::byte> ours_primes, ours_offsets, ours_multipliers;
        for (const int layer : engram.layers()) {  // row i of a table is table i
            for (const auto& [ours, part] :
                 {std::pair{&ours_primes, engram.primes(layer)},
                  std::pair{&ours_offsets, engram.offsets(layer)},
                  std::pair{&ours_multipliers, engram.multipliers(layer)}}) {
                const auto bytes = std::as_bytes(part);
                ours->insert(ours->end(), bytes.begin(), bytes.end());
            }
        }
        CHECK(ours_primes == primes);
        CHECK(ours_offsets == offsets);
        CHECK(ours_multipliers == multipliers);
    }

    TEST_CASE("modeldir: real Engram rows equal the checkpoint's FP8 and E8M0 bytes for 1,000 rows per layer") {
        const ModelDir model = ModelDir::open(real_dir_or_skip(), ttiom::engine::model_by_id("deepseek").files());
        const auto checkpoint = ttiom::test::require_path("TTIOM_CHECKPOINT_DIR");
        std::vector<RefDump> shards;
        for (const char* name : {"model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors"}) {
            shards.push_back(RefDump::open(checkpoint / name));
        }
        // The shard holding a tensor, found by its header.
        const auto holding = [&](const std::string& tensor) -> const RefDump& {
            for (const RefDump& shard : shards) {
                const auto names = shard.names();
                if (std::find(names.begin(), names.end(), tensor) != names.end()) {
                    return shard;
                }
            }
            FAIL("no checkpoint shard holds " << tensor);
            throw std::logic_error("unreachable");
        };
        const auto& engram = model.engram();
        std::mt19937_64 rng(0xE6A3);
        for (const int layer : engram.layers()) {
            CAPTURE(layer);
            const std::string prefix = "layers." + std::to_string(layer) + ".engram.embed.";
            const auto weight = holding(prefix + "weight").data<std::uint8_t>(prefix + "weight");
            const auto scale = holding(prefix + "scale").data<std::uint8_t>(prefix + "scale");
            REQUIRE(weight.size() == engram.rows(layer) * 256);
            REQUIRE(scale.size() == engram.rows(layer) * 8);
            std::uniform_int_distribution<std::uint64_t> row_of(0, engram.rows(layer) - 1);
            std::array<std::byte, ttiom::engram_row_bytes> row{};
            for (int i = 0; i < 1000; ++i) {
                const std::uint64_t r = row_of(rng);
                engram.read_row(layer, r, row);
                const auto* w = reinterpret_cast<const std::byte*>(weight.data() + r * 256);
                const auto* c = reinterpret_cast<const std::byte*>(scale.data() + r * 8);
                if (!std::equal(w, w + 256, row.begin()) || !std::equal(c, c + 8, row.begin() + 256)) {
                    FAIL_CHECK("layer " << layer << " row " << r << " differs from the checkpoint");
                }
            }
        }
    }

    TEST_CASE("modeldir: real directory passes verify_full(16) [full]") {
        const ModelDir model = ModelDir::open(real_dir_or_skip(), ttiom::engine::model_by_id("deepseek").files());
        const auto start = std::chrono::steady_clock::now();
        const Progress calls = verify(model, 16);
        const std::chrono::duration<double> took = std::chrono::steady_clock::now() - start;
        MESSAGE("verify_full(16): " << took.count() << " s");
        std::vector<std::string> listed;
        for (const json& f : model.manifest()["files"]) {
            listed.push_back(f["name"].get<std::string>());
        }
        check_progress(calls, listed);
    }
}

// On Qwen's real Model Directory ($TTIOM_QWEN4_MODEL_DIR, ttiom-convert build of $TTIOM_QWEN4_CHECKPOINT_DIR).
TEST_SUITE("model") {
    TEST_CASE("qwen4dir: the real Qwen directory opens with its rules' roles, and 64 matrices of each pack verify") {
        const auto dir = ttiom::test::require_path("TTIOM_QWEN4_MODEL_DIR");
        if (!std::filesystem::exists(dir / "manifest.json")) {
            std::cerr << "skipped: no " << (dir / "manifest.json").string()
                      << "; ttiom-convert build writes it (python/tests/qwen4/convert/test_model.py)\n";
            std::exit(77);
        }
        const ModelDir model = ModelDir::open(dir, ttiom::engine::model_by_id("qwen4").files());
        CHECK(model.engram().version() == 2);
        const auto& pack = model.device_pack();
        CHECK(pack.version_major() == 3);
        const auto tensors = pack.tensors();
        std::mt19937_64 rng(0x7177656E);
        std::uniform_int_distribution<std::size_t> tensor_of(0, tensors.size() - 1);
        for (int i = 0; i < 64; ++i) {
            const auto& t = tensors[tensor_of(rng)];
            CAPTURE(t.name);
            CHECK(pack.verify(t));
        }
        REQUIRE(model.has_coded_pack_bfp8());
        for (const auto& [coded, form] :
             {std::pair{&model.coded_pack(), ttiom::CodedForm::mxfp4},
              std::pair{&model.coded_pack_bfp8(), ttiom::CodedForm::bfp8_b}}) {
            CAPTURE(coded->metadata().path());
            CHECK(coded->form() == form);
            CHECK(coded->metadata().get<std::uint32_t>("ttiom-coded.version_major") == 2);
            const auto matrices = coded->tensors();
            CHECK(matrices.size() == 40 * 256 * 3);
            std::uniform_int_distribution<std::size_t> matrix_of(0, matrices.size() - 1);
            for (int i = 0; i < 64; ++i) {
                const auto& t = matrices[matrix_of(rng)];
                CAPTURE(t.name);
                CHECK(coded->verify(t));
            }
        }
    }
}
