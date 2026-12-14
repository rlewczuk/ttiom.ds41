// SPDX-License-Identifier: Apache-2.0

#include "ttiom/reader/replicas.hpp"

#include <dirent.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <system_error>
#include <utility>

#include "reader/disks.hpp"
#include "reader/replica_check.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/loader/io.hpp"
#include "ttiom/loader/model_dir.hpp"

namespace ttiom::reader {

namespace fs = std::filesystem;

namespace detail {

void check_copy(const fs::path& file, const CopyEntry& e) {
    const auto fail = [&](const std::string& why) {
        return std::runtime_error("replica " + file.string() + ": " + why);
    };
    std::error_code ec;
    const std::uint64_t size = fs::file_size(file, ec);
    if (ec) {
        throw fail("cannot open: " + ec.message());
    }
    if (size != e.size) {
        throw fail("size " + std::to_string(size) + " B, manifest " + std::to_string(e.size) + " B");
    }
    Checksum found;
    try {
        const io::DirectReader reader(file);
        io::AlignedBuffer buf;
        found = checksum(reader, 0, e.header_bytes, buf);
    } catch (const std::exception& x) {
        throw fail(std::string("cannot open: ") + x.what());
    }
    if (found != e.checksum) {
        throw fail(
            "header [0, " + std::to_string(e.header_bytes) + ") checksum " + found.hex() +
            " does not match the manifest's " + e.checksum.hex());
    }
}

}  // namespace detail

namespace {

// The manifest's entry of each pack it lists, by file name (Pack::coded's, Pack::host's); an entry's checksum covers
// the header, or the whole file.
std::array<std::optional<detail::CopyEntry>, 2> pack_entries(
    const nlohmann::json& manifest, const std::array<std::string, 2>& names) {
    std::array<std::optional<detail::CopyEntry>, 2> out;
    for (const auto& f : manifest.at("files")) {
        for (std::size_t p = 0; p < names.size(); ++p) {
            if (f.at("name") == names[p]) {
                const auto size = f.at("size").get<std::uint64_t>();
                out[p] = detail::CopyEntry{
                    .name = names[p],
                    .size = size,
                    .checksum = Checksum::from_hex(f.at("checksum").get<std::string>()),
                    .header_bytes =
                        f.value("covers", "file") == "header" ? f.at("header_bytes").get<std::uint64_t>() : size};
            }
        }
    }
    return out;
}

void check_directory(const fs::path& dir) {
    DIR* d = ::opendir(dir.c_str());
    if (d == nullptr) {
        throw std::runtime_error("replica " + dir.string() + ": cannot open the directory: " + std::strerror(errno));
    }
    ::closedir(d);
}

bool is_engram_shard(const gguf::Reader& header) {
    for (const auto& t : header.tensors()) {
        if (t.name.ends_with(".engram_embed.weight") || t.name.starts_with("engram.")) {
            return true;
        }
    }
    return false;
}

struct ShardCheckEntry {
    Pack pack;
    std::uint32_t shard;
    std::string name;
    std::uint64_t size;
    std::uint64_t header_bytes;
    Checksum header_checksum;
};

void check_gguf_shard_copy(const fs::path& file, const ShardCheckEntry& e, io::AlignedBuffer& buf) {
    const auto fail = [&](const std::string& why) {
        return std::runtime_error("replica " + file.string() + ": " + why);
    };
    std::error_code ec;
    const std::uint64_t size = fs::file_size(file, ec);
    if (ec) {
        throw fail("cannot open: " + ec.message());
    }
    if (size != e.size) {
        throw fail("size " + std::to_string(size) + " B, primary " + std::to_string(e.size) + " B");
    }
    Checksum found;
    try {
        const io::DirectReader reader(file);
        found = checksum(reader, 0, e.header_bytes, buf);
    } catch (const std::exception& x) {
        throw fail(std::string("cannot open: ") + x.what());
    }
    if (found != e.header_checksum) {
        try {
            (void)gguf::Reader(file);
        } catch (const gguf::Error& ge) {
            throw fail(std::string("invalid GGUF header: ") + ge.what());
        }
        throw fail(
            "header [0, " + std::to_string(e.header_bytes) + ") checksum " + found.hex() +
            " does not match primary's " + e.header_checksum.hex());
    }
}

}  // namespace

Replicas Replicas::open(
    const ModelDir& dir,
    const CodedPack& coded,
    std::span<const fs::path> dirs,
    const fs::path& sysfs,
    std::function<std::string(const fs::path&)> disk_of) {
    Replicas r;
    r.sysfs_ = sysfs;
    r.disk_of_ = std::move(disk_of);
    r.engram_ = dir.engram().path();
    const auto add = [&](Pack p, const fs::path& path) {
        std::string disk = detail::disk_for(path, r.sysfs_, r.disk_of_).name;
        auto& list = r.copies_[static_cast<std::size_t>(p)];
        if (std::none_of(list.begin(), list.end(), [&](const Copy& c) { return c.disk == disk; })) {
            list.push_back({.pack = p, .path = path, .disk = std::move(disk)});
        }
    };
    // The Model Directory's copies passed ModelDir::open's quick check.
    const fs::path coded_path = coded.reader(0).path();
    add(Pack::coded, coded_path);
    if (dir.has_host_pack()) {
        add(Pack::host, dir.host_pack().reader(0).path());
    }
    const auto entries = pack_entries(dir.manifest(), {coded_path.filename().string(), "host-pack.gguf"});
    for (const fs::path& d : dirs) {
        check_directory(d);
        std::string listed;
        bool any = false;
        for (std::size_t p = 0; p < entries.size(); ++p) {
            const auto& entry = entries[p];
            if (!entry) {
                continue;  // not in the manifest: a file of that name in a Replica is ignored
            }
            listed += listed.empty() ? "" : ", ";
            listed += entry->name;
            const fs::path file = d / entry->name;
            std::error_code ec;
            if (!fs::exists(fs::symlink_status(file, ec))) {
                continue;
            }
            any = true;
            detail::check_copy(file, *entry);
            add(static_cast<Pack>(p), file);
        }
        if (!any) {
            throw std::runtime_error("replica " + d.string() + ": holds no pack the manifest lists (" + listed + ")");
        }
    }
    return r;
}

Replicas Replicas::open(
    const GgufSet& main,
    const GgufSet* host,
    std::span<const fs::path> dirs,
    const fs::path& sysfs,
    std::function<std::string(const fs::path&)> disk_of) {
    Replicas r;
    r.sysfs_ = sysfs;
    r.disk_of_ = std::move(disk_of);
    r.sharded_ = true;
    r.shard_counts_[0] = main.shard_count();
    r.shard_counts_[1] = host != nullptr ? host->shard_count() : 0;

    const auto add = [&](Pack p, std::uint32_t shard, const fs::path& path) {
        std::string disk = detail::disk_for(path, r.sysfs_, r.disk_of_).name;
        auto& list = r.copies_[static_cast<std::size_t>(p)];
        const bool dup =
            std::any_of(list.begin(), list.end(), [&](const Copy& c) { return c.shard == shard && c.disk == disk; });
        if (!dup) {
            list.push_back({.pack = p, .path = path, .disk = std::move(disk), .shard = shard});
        }
    };

    io::AlignedBuffer buf;
    std::vector<ShardCheckEntry> entries;
    const auto register_set = [&](Pack p, const GgufSet& set, bool detect_engram) {
        const auto paths = set.shard_paths();
        for (std::uint32_t s = 0; s < set.shard_count(); ++s) {
            const gguf::Reader& hdr = set.shard_header(s);
            add(p, s, paths[s]);
            if (detect_engram && is_engram_shard(hdr)) {
                r.engram_shards_.push_back(paths[s]);
            }
            if (!dirs.empty()) {
                entries.push_back(
                    {.pack = p,
                     .shard = s,
                     .name = paths[s].filename().string(),
                     .size = hdr.file_size(),
                     .header_bytes = hdr.data_offset(),
                     .header_checksum = checksum(set.reader(s), 0, hdr.data_offset(), buf)});
            }
        }
    };

    register_set(Pack::coded, main, true);
    if (host != nullptr) {
        register_set(Pack::host, *host, false);
    }

    for (const fs::path& d : dirs) {
        check_directory(d);
        std::string listed;
        bool any = false;
        for (const auto& entry : entries) {
            listed += listed.empty() ? "" : ", ";
            listed += entry.name;
            const fs::path file = d / entry.name;
            std::error_code ec;
            if (!fs::exists(fs::symlink_status(file, ec))) {
                continue;
            }
            any = true;
            check_gguf_shard_copy(file, entry, buf);
            add(entry.pack, entry.shard, file);
        }
        if (!any) {
            throw std::runtime_error("replica " + d.string() + ": holds no shard of the model (" + listed + ")");
        }
    }
    return r;
}

std::span<const Copy> Replicas::copies(Pack p) const { return copies_[static_cast<std::size_t>(p)]; }

ReaderFiles Replicas::files() const {
    ReaderFiles f;
    if (sharded_) {
        f.coded_shards.resize(shard_counts_[0]);
        for (const Copy& c : copies_[0]) {
            f.coded_shards[c.shard].push_back(c.path);
        }
        f.host_shards.resize(shard_counts_[1]);
        for (const Copy& c : copies_[1]) {
            f.host_shards[c.shard].push_back(c.path);
        }
        f.engram_shards = engram_shards_;
    } else {
        for (const Copy& c : copies_[0]) {
            f.coded.push_back(c.path);
        }
        for (const Copy& c : copies_[1]) {
            f.host.push_back(c.path);
        }
        f.engram = engram_;
    }
    f.sysfs = sysfs_;
    f.disk_of = disk_of_;
    return f;
}

}  // namespace ttiom::reader
