// SPDX-License-Identifier: Apache-2.0

// The reader (docs/architecture.md § 10.4). One mutex guards the tickets and every drive's FIFOs; a pool thread holds
// it only to pick a part and to settle it, never across the pread or a done callback. A read's parts are placed on the
// drives holding a copy of its pack at submit, one by one (detail::choose), and stay on their drive; a cache read's
// parts all go to its dir's drive. The drives holding a pack come first; cache-only drives follow.

#include "ttiom/reader/reader.hpp"

#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/loader/model_dir.hpp"
#include "ttiom/reader/replicas.hpp"

#include <format>
#include <pthread.h>
#include <sched.h>
#include <sys/stat.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <unordered_map>

#include "reader/calibration.hpp"
#include "reader/choice.hpp"
#include "reader/disks.hpp"

namespace ttiom::reader {

namespace {

constexpr std::uint64_t kPage = 4096;
constexpr std::uint64_t kScratchChunk = 8 << 20;

double steady_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool valid_pair(Priority p, ByteClass c) {
    switch (p) {
        case Priority::demand: return c == ByteClass::demand;
        case Priority::cache: return c == ByteClass::cache;
        case Priority::promotion: return c == ByteClass::promotion;
        case Priority::prefetch: return c == ByteClass::prefetch || c == ByteClass::fill;
    }
    return false;
}

}  // namespace

std::vector<std::pair<std::string, int>> parse_depth(std::string_view text) {
    if (text == "auto") {
        return {};
    }
    std::vector<std::pair<std::string, int>> out;
    const auto bad = [&](const std::string& why) {
        return std::invalid_argument("must be \"auto\" or \"<disk>=<n>,…\" with n >= 1: " + why);
    };
    std::size_t at = 0;
    while (true) {
        const std::size_t comma = std::min(text.find(',', at), text.size());
        const std::string_view item = text.substr(at, comma - at);
        const std::size_t eq = item.find('=');
        if (eq == std::string_view::npos || eq == 0) {
            throw bad("'" + std::string(item) + "'");
        }
        const std::string name(item.substr(0, eq));
        const std::string_view number = item.substr(eq + 1);
        int n = 0;
        const auto [end, ec] = std::from_chars(number.data(), number.data() + number.size(), n);
        if (ec != std::errc{} || end != number.data() + number.size() || n < 1) {
            throw bad("'" + std::string(item) + "'");
        }
        for (const auto& [seen, d] : out) {
            if (seen == name) {
                throw bad("disk '" + name + "' twice");
            }
        }
        out.emplace_back(name, n);
        if (comma == text.size()) {
            return out;
        }
        at = comma + 1;
    }
}

struct Reader::Impl {
    struct QueuedPart {
        Ticket ticket;
        std::uint64_t offset, size, dst_offset;
    };
    struct Drive {
        std::string disk;
        std::filesystem::path sysfs_dir;
        std::vector<calibration::Latency> latency;  // empty: uncalibrated
        int depth = 2;
        std::array<bool, 2> packs{};
        std::array<std::vector<int>, 2> copy;  // copy[pack][shard]: index into files[pack][shard]; -1 if absent
        bool engram = false;
        std::string model;           // sysfs device/model; "" without
        double calibrated_rate = 0;  // 0: uncalibrated
        std::array<std::deque<QueuedPart>, kPriorities> fifo;
        std::array<std::uint64_t, kPriorities> queued{};  // the FIFOs' bytes per priority
        std::deque<Ticket> notify;  // tickets to settle with no part in flight (cancelled before a start)
        std::condition_variable cv;
        std::vector<std::thread> threads;
        bool rated = false, ended = false;
        double rate = 0, last_end = 0;
        std::array<std::uint64_t, kByteClasses> bytes{};
    };
    struct TicketState {
        std::span<std::byte> dst;
        std::function<void(const ReadResult&)> done;
        ByteClass cls;
        Priority priority;
        Pack pack;
        std::uint32_t shard = 0;
        const io::DirectReader* cache_file = nullptr;  // a cache read's file; null for a pack read
        std::vector<int> drives;  // holding its parts, in placement order; settled through drives[0]'s notify
        std::uint32_t unstarted = 0, in_flight = 0, started = 0;
        std::uint64_t bytes = 0;
        bool cancelled = false, failed = false, during_upload = false;
        double submit_t = 0, first_start = -1, last_end = 0;
    };

    // files[pack][shard]: the used copies (one per drive holding that shard)
    std::array<std::vector<std::vector<io::DirectReader>>, 2> files;
    std::function<void(const PartRead&)> part_io;
    std::function<double()> now;
    std::uint64_t part_bytes = 0;
    bool round_robin = false;
    std::size_t cards = 0;
    std::array<std::atomic<int>, 32> uploads{};  // per card: uploads in progress (several jobs interleave)

    mutable std::mutex mu;
    std::deque<Drive> drives;  // stable addresses; the first pack_drives hold a pack
    std::size_t pack_drives = 0;
    std::vector<int> cache_drive;              // per cache dir
    std::vector<placement::Drive> drive_info;  // every drive
    mutable std::vector<double> rate_buf;
    std::unordered_map<Ticket, TicketState> tickets;
    Ticket next = 1;
    std::array<std::uint64_t, kPriorities> queued{};  // Σ over the drives' queued
    std::array<std::vector<std::uint64_t>, 2> rr{};   // round robin's counter per (pack, shard)
    std::vector<detail::Candidate> candidates;
    std::array<std::uint64_t, kByteClasses> bytes{};
    std::uint64_t demand_reads = 0;
    double demand_ms_sum = 0, demand_ms_max = 0;
    bool stopping = false;

    // The queued bytes, reader-wide and per drive, change only here; under mu.
    void count_queued(Drive& d, Priority p, std::uint64_t n, bool add) {
        const auto i = static_cast<std::size_t>(p);
        if (add) {
            queued[i] += n;
            d.queued[i] += n;
        } else {
            queued[i] -= n;
            d.queued[i] -= n;
        }
    }

    // Moves t's unstarted parts at ts.priority, on every drive of the ticket, to `to` (nullopt: drops them); under mu.
    void move_unstarted(TicketState& ts, Ticket t, std::optional<Priority> to) {
        for (const int di : ts.drives) {
            Drive& d = drives[static_cast<std::size_t>(di)];
            auto& q = d.fifo[static_cast<std::size_t>(ts.priority)];
            for (auto it = q.begin(); it != q.end();) {
                if (it->ticket == t) {
                    count_queued(d, ts.priority, it->size, false);
                    if (to) {
                        count_queued(d, *to, it->size, true);
                        d.fifo[static_cast<std::size_t>(*to)].push_back(*it);
                    }
                    it = q.erase(it);
                } else {
                    ++it;
                }
            }
        }
    }

    // Removes t's unstarted parts from its drives' FIFOs; under mu.
    void drop_unstarted(TicketState& ts, Ticket t) {
        move_unstarted(ts, t, std::nullopt);
        ts.unstarted = 0;
    }

    // Queues a ticket with nothing in flight for settling on its first drive; under mu.
    void notify(const TicketState& ts, Ticket t) {
        Drive& d = drives[static_cast<std::size_t>(ts.drives.front())];
        d.notify.push_back(t);
        d.cv.notify_one();
    }

    // Settles a ticket with no part in flight and none unstarted: removes it, counts it, runs done unlocked.
    void settle(std::unique_lock<std::mutex>& lk, Ticket t) {
        auto node = tickets.extract(t);
        TicketState& ts = node.mapped();
        const double end = now();
        ReadResult r{
            .ticket = t,
            .status = ts.failed      ? ReadResult::Status::failed
                      : ts.cancelled ? ReadResult::Status::cancelled
                                     : ReadResult::Status::done,
            .bytes = ts.bytes,
            .queue_ms = ts.started > 0 ? (ts.first_start - ts.submit_t) * 1e3 : 0.0,
            .read_ms = ts.started > 0 ? (ts.last_end - ts.first_start) * 1e3 : 0.0,
            .during_upload = ts.during_upload};
        if (ts.cls == ByteClass::demand && r.status == ReadResult::Status::done) {
            const double ms = (end - ts.submit_t) * 1e3;
            ++demand_reads;
            demand_ms_sum += ms;
            demand_ms_max = std::max(demand_ms_max, ms);
        }
        lk.unlock();
        if (ts.done) {
            ts.done(r);
        }
        lk.lock();
    }

    void run(Drive& d, int index) {
        io::AlignedBuffer scratch;
        std::unique_lock lk(mu);
        while (true) {
            d.cv.wait(lk, [&] {
                return stopping || !d.notify.empty() ||
                       std::any_of(d.fifo.begin(), d.fifo.end(), [](const auto& q) { return !q.empty(); });
            });
            if (!d.notify.empty()) {
                const Ticket t = d.notify.front();
                d.notify.pop_front();
                settle(lk, t);
                continue;
            }
            const auto q = std::find_if(d.fifo.begin(), d.fifo.end(), [](const auto& f) { return !f.empty(); });
            if (q == d.fifo.end()) {
                return;  // stopping, nothing left
            }
            const QueuedPart part = q->front();
            q->pop_front();
            count_queued(d, static_cast<Priority>(q - d.fifo.begin()), part.size, false);
            TicketState& ts = tickets.at(part.ticket);
            --ts.unstarted;
            ++ts.in_flight;
            ++ts.started;
            const auto p_idx = static_cast<std::size_t>(ts.pack);
            const PartRead read{
                .ticket = part.ticket,
                .pack = ts.pack,
                .cache = ts.cache_file != nullptr,
                .drive = index,
                .file = ts.cache_file != nullptr
                            ? *ts.cache_file
                            : files[p_idx][ts.shard][static_cast<std::size_t>(d.copy[p_idx][ts.shard])],
                .offset = part.offset,
                .dst = ts.dst.subspan(part.dst_offset, part.size),
                .shard = ts.cache_file != nullptr ? 0U : ts.shard};
            lk.unlock();
            const double start = now();
            bool ok = true;
            try {
                if (part_io) {
                    part_io(read);
                } else {
                    const std::uint64_t a = read.file.alignment();
                    const bool aligned = (read.offset % a == 0) && (read.dst.size() % a == 0) &&
                                         (reinterpret_cast<std::uintptr_t>(read.dst.data()) % a == 0);
                    if (aligned) {
                        read.file.read(read.offset, read.dst);
                    } else {
                        for (std::uint64_t done = 0; done < read.dst.size();) {
                            const auto n = static_cast<std::size_t>(
                                std::min<std::uint64_t>(kScratchChunk, read.dst.size() - done));
                            const auto got = read.file.read_into(read.offset + done, n, scratch);
                            std::memcpy(read.dst.data() + done, got.data(), n);
                            done += n;
                        }
                    }
                }
            } catch (...) {
                ok = false;
            }
            const double end = now();
            lk.lock();
            --ts.in_flight;
            if (ts.first_start < 0 || start < ts.first_start) {
                ts.first_start = start;
            }
            ts.last_end = std::max(ts.last_end, end);
            if (ok) {
                ts.bytes += part.size;
                bytes[static_cast<std::size_t>(ts.cls)] += part.size;
                d.bytes[static_cast<std::size_t>(ts.cls)] += part.size;
                record_rate(d, part.size, start, end);
            } else if (!ts.failed) {
                ts.failed = true;
                drop_unstarted(ts, part.ticket);
            }
            if (ts.in_flight == 0 && ts.unstarted == 0) {
                settle(lk, part.ticket);
            }
        }
    }

    // Spec § Measured rate: sample = bytes ÷ (end − max(start, previous end)), weight 1 − e^(−Δt / 1 s).
    static void record_rate(Drive& d, std::uint64_t n, double start, double end) {
        const double dt = end - (d.ended ? std::max(start, d.last_end) : start);
        d.last_end = end;
        d.ended = true;
        if (dt <= 0) {
            return;
        }
        const double sample = static_cast<double>(n) / dt;
        if (!d.rated) {
            d.rate = sample;
            d.rated = true;
            return;
        }
        const double w = 1.0 - std::exp(-dt);
        d.rate += w * (sample - d.rate);
    }
};

Reader::Reader(const ModelDir& dir, const ReaderConfig& cfg) :
    Reader(Replicas::open(dir, dir.coded_pack(), cfg.replica_dirs).files(), cfg) {}

Reader::Reader(const GgufSet& main, const GgufSet* host, const ReaderConfig& cfg) :
    Reader(Replicas::open(main, host, cfg.replica_dirs).files(), cfg) {}

Reader::Reader(const ReaderFiles& f, const ReaderConfig& cfg) : impl_(std::make_unique<Impl>()) {
    if (cfg.cards.size() > 32) {
        throw std::invalid_argument(std::format("reader: {} cards, at most 32", cfg.cards.size()));
    }
    Impl& m = *impl_;
    m.part_io = f.part_io;
    m.now = f.now ? f.now : steady_seconds;
    m.part_bytes = std::max<std::uint64_t>(cfg.part_bytes / kPage * kPage, kPage);
    m.round_robin = cfg.round_robin;
    m.cards = cfg.cards.size();

    const bool use_shards = !f.coded_shards.empty() || !f.host_shards.empty();
    std::array<std::vector<std::vector<std::filesystem::path>>, 2> shard_lists;
    if (use_shards) {
        shard_lists[0] = f.coded_shards;
        shard_lists[1] = f.host_shards;
    } else {
        if (!f.coded.empty()) {
            shard_lists[0].push_back(f.coded);
        }
        if (!f.host.empty()) {
            shard_lists[1].push_back(f.host);
        }
    }
    for (std::size_t p = 0; p < 2; ++p) {
        m.files[p].resize(shard_lists[p].size());
        m.rr[p].assign(shard_lists[p].size(), 0);
    }

    const auto drive_of = [&](const std::filesystem::path& path) {
        detail::WholeDisk whole = detail::disk_for(path, f.sysfs, f.disk_of);
        for (std::size_t i = 0; i < m.drives.size(); ++i) {
            if (m.drives[i].disk == whole.name) {
                return static_cast<int>(i);
            }
        }
        Impl::Drive& d = m.drives.emplace_back();
        d.disk = std::move(whole.name);
        d.sysfs_dir = std::move(whole.sysfs_dir);
        d.copy[0].assign(shard_lists[0].size(), -1);
        d.copy[1].assign(shard_lists[1].size(), -1);
        return static_cast<int>(m.drives.size() - 1);
    };
    // The calibration files beside the pack copies, coded then host order (docs/engine.md § Reader calibration).
    std::vector<calibration::Entry> entries;
    std::vector<std::filesystem::path> dirs;
    for (const Pack p : {Pack::coded, Pack::host}) {
        const auto p_idx = static_cast<std::size_t>(p);
        for (std::size_t s = 0; s < shard_lists[p_idx].size(); ++s) {
            for (const auto& path : shard_lists[p_idx][s]) {
                Impl::Drive& d = m.drives[static_cast<std::size_t>(drive_of(path))];
                auto& files = m.files[p_idx][s];
                if (d.copy[p_idx][s] < 0) {  // a drive's first copy of the shard is the one it reads
                    d.copy[p_idx][s] = static_cast<int>(files.size());
                    d.packs[p_idx] = true;
                    files.emplace_back(path);
                }
                const std::filesystem::path dir = path.parent_path();
                if (std::find(dirs.begin(), dirs.end(), dir) == dirs.end()) {
                    dirs.push_back(dir);
                    for (auto& e : calibration::read_file(dir)) {
                        entries.push_back(std::move(e));
                    }
                }
            }
        }
    }
    m.pack_drives = m.drives.size();
    for (const auto& dir : cfg.cache_dirs) {
        m.cache_drive.push_back(drive_of(dir));
    }
    for (const auto& [name, n] : cfg.depth) {
        const bool known = std::any_of(m.drives.begin(), m.drives.end(), [&](const auto& d) { return d.disk == name; });
        if (!known) {
            std::string list;
            for (const auto& d : m.drives) {
                list += (list.empty() ? "" : ", ") + d.disk;
            }
            throw std::runtime_error(std::format("reader.depth: no drive '{}'; drives: {}", name, list));
        }
    }
    std::vector<std::string> engram_disks;
    if (!f.engram_shards.empty()) {
        for (const auto& ep : f.engram_shards) {
            engram_disks.push_back(detail::disk_for(ep, f.sysfs, f.disk_of).name);
        }
    } else if (!f.engram.empty()) {
        engram_disks.push_back(detail::disk_for(f.engram, f.sysfs, f.disk_of).name);
    }
    // Each card's and drive's PCI device, resolved in sysfs (decision 10); empty where it does not resolve.
    const auto resolved = [](const std::filesystem::path& p) {
        std::error_code ec;
        std::filesystem::path out = std::filesystem::canonical(p, ec);
        return ec ? std::filesystem::path{} : out;
    };
    std::vector<std::filesystem::path> cards;
    cards.reserve(cfg.cards.size());
    for (const int id : cfg.cards) {
        cards.push_back(resolved(f.sysfs / "class/tenstorrent" / ("tenstorrent!" + std::to_string(id)) / "device"));
    }
    std::string uncalibrated;
    for (std::size_t i = 0; i < m.drives.size(); ++i) {
        Impl::Drive& d = m.drives[i];
        const std::optional<calibration::Key> key = calibration::drive_key(d.sysfs_dir);
        const calibration::Entry* entry = key ? calibration::find(entries, *key) : nullptr;
        d.model = key ? key->model : "";
        int base = 2;
        if (entry != nullptr) {
            base = entry->depth;
            d.latency = entry->latency;
            d.rate = entry->rate_bps;  // seeds the measured mean
            d.calibrated_rate = entry->rate_bps;
            d.rated = true;
        }
        for (const auto& [name, n] : cfg.depth) {
            if (name == d.disk) {
                base = n;
            }
        }
        d.engram = std::find(engram_disks.begin(), engram_disks.end(), d.disk) != engram_disks.end();
        d.depth = !d.engram ? base : cfg.engram_drive_depth > 0 ? cfg.engram_drive_depth : std::max(1, base - 1);
        if (entry == nullptr && i < m.pack_drives) {  // reader_uncalibrated is about the pack drives
            uncalibrated += (uncalibrated.empty() ? "" : ", ") + d.disk + " (depth " + std::to_string(d.depth) + ")";
        }
        m.drive_info.push_back(
            {.rate_bps = d.rate,
             .depth = static_cast<std::uint16_t>(d.depth),
             .card_links = detail::card_links(resolved(f.sysfs / "block" / d.disk / "device"), cards)});
    }
    m.rate_buf.assign(m.pack_drives, 0.0);
    m.candidates.resize(m.drives.size());
    if (!uncalibrated.empty() && cfg.warn) {
        cfg.warn(
            "reader_uncalibrated",
            "no calibration for " + uncalibrated + "; run ttiom --calibrate-reader (docs/engine.md)");
    }

    cpu_set_t set;
    CPU_ZERO(&set);
    bool settable = !cfg.cpus.empty();
    for (const int c : cfg.cpus) {
        if (c < 0 || c >= CPU_SETSIZE) {
            settable = false;
        } else {
            CPU_SET(c, &set);
        }
    }
    bool pin_failed = !cfg.cpus.empty() && !settable;
    for (std::size_t i = 0; i < m.drives.size(); ++i) {
        Impl::Drive& d = m.drives[i];
        for (int k = 0; k < d.depth; ++k) {
            d.threads.emplace_back([&m, &d, i] { m.run(d, static_cast<int>(i)); });
            if (settable && pthread_setaffinity_np(d.threads.back().native_handle(), sizeof set, &set) != 0) {
                pin_failed = true;
            }
        }
    }
    if (pin_failed && cfg.warn) {
        std::string list;
        for (const int c : cfg.cpus) {
            list += (list.empty() ? "" : ",") + std::to_string(c);
        }
        cfg.warn("reader_cpus_ignored", "reader.cpus " + list + " cannot be set; the reader's threads run unpinned");
    }
}

Reader::~Reader() {
    Impl& m = *impl_;
    {
        const std::lock_guard lk(m.mu);
        m.stopping = true;
        for (auto& [t, ts] : m.tickets) {
            // A cancelled ticket is already queued in notify or has a part in flight that settles it: queueing it
            // again would settle it twice.
            if (!ts.cancelled && (ts.unstarted > 0 || ts.in_flight == 0)) {
                m.drop_unstarted(ts, t);
                ts.cancelled = true;
                if (ts.in_flight == 0) {
                    m.drives[static_cast<std::size_t>(ts.drives.front())].notify.push_back(t);
                }
            }
        }
        for (auto& d : m.drives) {
            d.cv.notify_all();
        }
    }
    for (auto& d : m.drives) {
        for (auto& t : d.threads) {
            t.join();
        }
    }
}

Ticket Reader::submit(ReadRequest r) {
    Impl& m = *impl_;
    const auto bad = [](const std::string& why) { return std::invalid_argument("reader submit: " + why); };
    const Pack pack = file_pack(r.range.file);
    const std::uint32_t shard = file_shard(r.range.file);
    const auto p_idx = static_cast<std::size_t>(pack);
    if (shard >= m.files[p_idx].size() || m.files[p_idx][shard].empty()) {
        throw bad("no pack " + std::to_string(r.range.file));
    }
    if (r.range.size == 0) {
        throw bad("size must be > 0");
    }
    if (r.dst.size() != r.range.size) {
        throw bad("dst must hold range.size bytes");
    }
    const std::uint64_t file_size = m.files[p_idx][shard][0].size();
    if (r.range.offset > file_size || r.range.size > file_size - r.range.offset) {
        throw bad("range past the file end (" + std::to_string(file_size) + " bytes)");
    }
    if (!valid_pair(r.priority, r.cls)) {
        throw bad("priority and byte class do not match");
    }
    const double t0 = m.now();
    const std::lock_guard lk(m.mu);
    const Ticket t = m.next++;
    Impl::TicketState& ts = m.tickets[t];
    ts.dst = r.dst;
    ts.done = std::move(r.done);
    ts.cls = r.cls;
    ts.priority = r.priority;
    ts.pack = pack;
    ts.shard = shard;
    ts.submit_t = t0;
    for (std::size_t c = 0; c < m.cards; ++c) {
        ts.during_upload = ts.during_upload || m.uploads[c].load(std::memory_order_relaxed) > 0;
    }
    // Each part goes to its chosen drive's FIFO, and counts in that drive's queued bytes before the next is placed.
    const std::uint64_t step = r.priority == Priority::demand ? r.range.size : m.part_bytes;
    for (std::uint64_t at = 0; at < r.range.size; at += step) {
        const std::uint64_t n = std::min(step, r.range.size - at);
        for (std::size_t i = 0; i < m.drives.size(); ++i) {
            const Impl::Drive& d = m.drives[i];
            m.candidates[i] = {
                .holds = d.copy[p_idx][shard] >= 0, .avoid = false, .queued = d.queued, .rate_bps = d.rate};
        }
        const int di = detail::choose(m.candidates, m.round_robin, r.priority, n, m.rr[p_idx][shard]);
        Impl::Drive& d = m.drives[static_cast<std::size_t>(di)];
        d.fifo[static_cast<std::size_t>(r.priority)].push_back({t, r.range.offset + at, n, at});
        m.count_queued(d, r.priority, n, true);
        ++ts.unstarted;
        if (std::find(ts.drives.begin(), ts.drives.end(), di) == ts.drives.end()) {
            ts.drives.push_back(di);
        }
    }
    for (const int di : ts.drives) {
        m.drives[static_cast<std::size_t>(di)].cv.notify_all();
    }
    return t;
}

Ticket Reader::submit(CacheRead r) {
    Impl& m = *impl_;
    const auto bad = [](const std::string& why) { return std::invalid_argument("reader cache submit: " + why); };
    if (r.dir >= m.cache_drive.size()) {
        throw bad(std::format("no cache dir {} ({} dirs)", r.dir, m.cache_drive.size()));
    }
    if (r.offset % kPage != 0) {
        throw bad("offset must be a whole 4 KiB page");
    }
    if (r.dst.empty() || reinterpret_cast<std::uintptr_t>(r.dst.data()) % kPage != 0) {
        throw bad("dst must be non-empty and 4 KiB-aligned");
    }
    const std::uint64_t file_size = r.file.size();
    if (r.offset > file_size || r.dst.size() > file_size - r.offset) {
        throw bad("range past the file end (" + std::to_string(file_size) + " bytes)");
    }
    const double t0 = m.now();
    const std::lock_guard lk(m.mu);
    const Ticket t = m.next++;
    Impl::TicketState& ts = m.tickets[t];
    ts.dst = r.dst;
    ts.done = std::move(r.done);
    ts.cls = ByteClass::cache;
    ts.priority = Priority::cache;
    ts.pack = Pack::coded;
    ts.cache_file = &r.file;
    ts.submit_t = t0;
    for (std::size_t c = 0; c < m.cards; ++c) {
        ts.during_upload = ts.during_upload || m.uploads[c].load(std::memory_order_relaxed) > 0;
    }
    const int di = m.cache_drive[r.dir];
    Impl::Drive& d = m.drives[static_cast<std::size_t>(di)];
    for (std::uint64_t at = 0; at < r.dst.size(); at += m.part_bytes) {
        const std::uint64_t n = std::min<std::uint64_t>(m.part_bytes, r.dst.size() - at);
        d.fifo[static_cast<std::size_t>(Priority::cache)].push_back({t, r.offset + at, n, at});
        m.count_queued(d, Priority::cache, n, true);
        ++ts.unstarted;
    }
    ts.drives.push_back(di);
    d.cv.notify_all();
    return t;
}

void Reader::raise(Ticket t, Priority p) {
    Impl& m = *impl_;
    const std::lock_guard lk(m.mu);
    const auto it = m.tickets.find(t);
    if (it == m.tickets.end()) {
        return;
    }
    Impl::TicketState& ts = it->second;
    if (p >= ts.priority || ts.cancelled || ts.failed) {
        return;
    }
    m.move_unstarted(ts, t, p);  // where they are queued: never chosen again
    ts.priority = p;
}

bool Reader::cancel(Ticket t) {
    Impl& m = *impl_;
    const std::lock_guard lk(m.mu);
    const auto it = m.tickets.find(t);
    if (it == m.tickets.end() || it->second.cancelled) {
        return false;
    }
    Impl::TicketState& ts = it->second;
    m.drop_unstarted(ts, t);
    ts.cancelled = true;
    if (ts.in_flight == 0) {
        m.notify(ts, t);
    }
    return ts.started > 0;
}

void Reader::uploading(int card, bool on) {
    Impl& m = *impl_;
    if (card < 0 || static_cast<std::size_t>(card) >= m.cards) {
        throw std::out_of_range(std::format("reader uploading: card {}, {} cards", card, m.cards));
    }
    m.uploads[static_cast<std::size_t>(card)].fetch_add(on ? 1 : -1, std::memory_order_relaxed);
}

placement::IoSnapshot Reader::snapshot() const {
    const Impl& m = *impl_;
    const std::lock_guard lk(m.mu);
    for (std::size_t i = 0; i < m.pack_drives; ++i) {
        m.rate_buf[i] = m.drives[i].rate;
    }
    const auto q = [&](Priority p) { return m.queued[static_cast<std::size_t>(p)]; };
    return {
        .queued = {q(Priority::demand), q(Priority::promotion), q(Priority::prefetch)}, .drive_rate_bps = m.rate_buf};
}

std::span<const placement::Drive> Reader::drives() const {
    return std::span<const placement::Drive>(impl_->drive_info).first(impl_->pack_drives);
}

std::span<const placement::Drive> Reader::all_drives() const { return impl_->drive_info; }

int Reader::cache_drive(std::size_t dir) const { return impl_->cache_drive.at(dir); }

int Reader::lanes(Pack p) const {
    int n = 0;
    for (const auto& d : impl_->drives) {
        n += d.packs[static_cast<std::size_t>(p)] ? d.depth : 0;
    }
    return n;
}

double Reader::record_latency_ms(int drive, std::uint64_t bytes) const {
    return calibration::interpolate(impl_->drives.at(static_cast<std::size_t>(drive)).latency, bytes);
}

const std::string& Reader::disk(int drive) const { return impl_->drives.at(static_cast<std::size_t>(drive)).disk; }

bool Reader::holds(int drive, Pack p) const {
    return impl_->drives.at(static_cast<std::size_t>(drive)).packs[static_cast<std::size_t>(p)];
}

const std::string& Reader::model(int drive) const { return impl_->drives.at(static_cast<std::size_t>(drive)).model; }

double Reader::calibrated_rate_bps(int drive) const {
    return impl_->drives.at(static_cast<std::size_t>(drive)).calibrated_rate;
}

int Reader::engram_drive() const {
    for (std::size_t i = 0; i < impl_->drives.size(); ++i) {
        if (impl_->drives[i].engram) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

ReaderStats Reader::stats() const {
    const Impl& m = *impl_;
    const std::lock_guard lk(m.mu);
    ReaderStats s;
    s.bytes = m.bytes;
    for (const auto& d : m.drives) {
        s.drive_bytes.push_back(d.bytes);
        s.drive_rate_bps.push_back(d.rate);
    }
    s.demand_reads = m.demand_reads;
    s.demand_ms_sum = m.demand_ms_sum;
    s.demand_ms_max = m.demand_ms_max;
    return s;
}

}  // namespace ttiom::reader
