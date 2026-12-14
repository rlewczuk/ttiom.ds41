// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <sched.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <variant>
#include <vector>

#include <tt-metalium/bfloat16.hpp>

#include "ttiom/dense/step.hpp"
#include "ttiom/engram/policy.hpp"
#include "ttiom/loader/engram_file.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/perf/breakdown.hpp"

namespace ttiom::engram {

struct Config {
    int decode_readers = 4;  // persistent threads for decode steps
    int batch_readers = 16;  // threads for prefill chunks and score windows
    std::vector<int> cpus;   // reader threads' CPUs; ENGINE maps engram.cpus ("18-31", docs/architecture.md § 2)
    perf::Breakdown* breakdown = nullptr;  // EngramStage's begin and upload time and count into it (Step Thread)
};

struct Timings {  // the last step
    double hash_ms = 0;
    std::vector<double> read_ms;       // by Engram layer index: reads issued → rows dequantized
    std::vector<double> wait_ms;       // by Engram layer index: time upload() waited for those rows
    size_t rows = 0, unique_rows = 0;  // row reads requested, and distinct rows actually read
};

inline constexpr int kChunkRows = 2048;  // dense::Config::chunk_tokens' default: buffers' initial size

// One sequence's n-gram hashing through the policy, with its last history() ids kept across steps, so any split of a
// sequence into steps gives the ids of one pass. Borrows the policy, which must outlive it.
class Hasher {
public:
    explicit Hasher(const HashPolicy&);

    // Row ids [tokens, layers(), columns()] into ids (exactly that size). start_pos 0 resets the history; another
    // start_pos than the end of the last step throws std::invalid_argument (v1 never rewinds), a token outside
    // 0 .. vocab() − 1 std::out_of_range; both before any change.
    void hash(const dense::Step&, std::span<std::uint32_t> ids);
    std::vector<std::uint32_t> hash(const dense::Step&);

    // A fresh sequence: the next row must be at position 0.
    void reset();
    // A sequence resumed at R (a Prompt Cache restore): the next row must be at R (or 0), with `tail` the ids at
    // max(0, R − history()) .. R − 1 as its lookbacks. R < 0 or a tail of another length than min(history(), R)
    // throws std::invalid_argument, an id outside the vocabulary std::out_of_range; both before any change.
    void seed(std::int64_t R, std::span<const std::int32_t> tail);
    std::int64_t next_position() const { return next_pos_; }

private:
    friend class SessionHashers;

    // hash's checks of tokens at start_pos, changing nothing.
    void check(std::int64_t start_pos, std::span<const std::int32_t> tokens) const;
    // hash without the checks (precondition: check passed): tokens at start_pos (0 resets the history) into ids
    // [tokens, layers(), columns()].
    void run(std::int64_t start_pos, std::span<const std::int32_t> tokens, std::span<std::uint32_t> ids);

    const HashPolicy* policy_;
    std::size_t token_ids_;             // layers() · columns()
    std::vector<std::int32_t> recent_;  // the last ids, oldest first: history() allocated, filled_ of them valid
    std::size_t filled_ = 0;
    std::int64_t next_pos_ = 0;
};

inline constexpr int kSessions = 32;  // Sessions a step's rows may name (docs/architecture.md § 8.2.4)

// One Hasher per Session over the same policy, for steps whose rows belong to several Sessions. Borrows the policy.
class SessionHashers {
public:
    explicit SessionHashers(const HashPolicy&);

    // Row ids [tokens, layers(), columns()] into ids (exactly that size). A step with empty per-row fields is Session
    // 0's v1 step (Hasher::hash). Otherwise each Session's rows must be one contiguous run at consecutive positions,
    // the first at the Session's next position or at 0 (which starts it over), and each run is one Hasher pass.
    // Before any change: per-row spans of another size than tokens, rows of a Session not contiguous and a wrong
    // position throw std::invalid_argument (naming the Session), a session outside 0 .. kSessions-1 and an unknown
    // token std::out_of_range.
    void hash(const dense::Step&, std::span<std::uint32_t> ids);
    std::vector<std::uint32_t> hash(const dense::Step&);
    // That Session starts over: its next row must be at position 0. A session outside 0 .. kSessions-1 throws
    // std::out_of_range.
    void reset(int session);
    // Hasher::seed of that Session (its errors), a session outside 0 .. kSessions-1 std::out_of_range.
    void seed(int session, std::int64_t R, std::span<const std::int32_t> tail);

private:
    std::vector<Hasher> hashers_;  // kSessions
    std::size_t token_ids_;        // layers() · columns()
};

// Which reader pool reads a job: the persistent decode readers or the batch readers.
enum class Path : std::uint8_t { Decode, Batch };

// Row reads from the Engram File: its own fd (POSIX_FADV_RANDOM, no mmap, no O_DIRECT), one pread of
// engram_row_bytes (264 B) per distinct row id, each task's rows first hinted with POSIX_FADV_WILLNEED so that its
// uncached rows are read from the SSD at once, on two persistent pools of blocking threads (Config::decode_readers,
// batch_readers), each thread on all of Config::cpus when not empty. Borrows the file, which must outlive it.
class RowReader {
public:
    // Raw rows (engram_row_bytes per id) or dequantized ones (kRowValues bf16 per id), in the ids' order.
    using Sink = std::variant<std::span<std::byte>, std::span<bfloat16>>;
    static constexpr int kSlots = 2;  // jobs in flight at once

    // Throws std::invalid_argument for a file whose version is not 1, a bad CPU or a pool size < 1,
    // std::system_error when a thread cannot start or be pinned.
    RowReader(const EngramFile&, const Config&);
    RowReader(const GgufSet&, const Config&);
    ~RowReader();
    RowReader(const RowReader&) = delete;
    RowReader& operator=(const RowReader&) = delete;

    // Sorts and deduplicates ids, then reads them on the path's pool into sink and returns the distinct count at
    // once. The sink must stay valid until wait(slot); ids are copied. slot must be idle (never issued, or waited).
    // An id >= rows(layer) throws std::out_of_range, a sink of the wrong size std::invalid_argument; both before any
    // read.
    std::size_t issue(int slot, int layer, std::span<const std::uint32_t> ids, Path, Sink sink);
    // Blocks until the slot's job is done; returns its distinct ids. A short read or a pread error throws
    // std::runtime_error "<path>: layer L row R: …". The slot is idle afterwards.
    std::size_t wait(int slot);
    // When the slot's last job finished (steady_clock), valid after wait(slot).
    std::int64_t finished_ns(int slot) const;
    // When the slot's last job's reads were queued (steady_clock), valid once issue returns.
    std::int64_t issued_ns(int slot) const;

    // Room for jobs of up to `ids` ids, so issue allocates nothing below it (Lookup: kChunkRows · columns()). Only
    // while no job is in flight (std::logic_error).
    void reserve(std::size_t ids);

    // issue + wait, raw rows.
    std::size_t read(int layer, std::span<const std::uint32_t> ids, Path, std::span<std::byte> out);

    // The mask sched_getaffinity gave each thread after pinning: decode readers, then batch readers.
    std::vector<cpu_set_t> masks() const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

namespace detail {
struct LookupAccess;  // src/engram/testing_lookup.hpp
}  // namespace detail

// The CPU half of Engram, per Session (SessionHashers): begin hashes a step and issues every Engram layer's reads,
// wait(layer) returns that layer's dequantized rows. Borrows the file and the policy, which must outlive it.
class Lookup {
public:
    // std::invalid_argument when the policy's layers() is not the file's layer count or exceeds RowReader::kSlots, or
    // when the file is not version 1 (RowReader's check).
    Lookup(const EngramFile&, const HashPolicy&, const Config&);
    Lookup(const GgufSet&, const HashPolicy&, const Config&);
    ~Lookup();
    Lookup(const Lookup&) = delete;
    Lookup& operator=(const Lookup&) = delete;

    // Drains the last step's reads (their errors dropped), hashes (SessionHashers' errors) and issues every layer's
    // reads at once: a one-row Decode step on the decode readers, every other step on the batch readers. Returns
    // before any read is done.
    void begin(const dense::Step&);
    // bf16 [rows, columns() · values()] in token order for model layer id `layer` (another throws std::out_of_range),
    // valid until the next begin; rethrows the layer's read error (std::runtime_error naming the file, layer and row).
    std::span<const bfloat16> wait(int layer);
    const Timings& timings() const;
    // SessionHashers::reset; between steps only.
    void reset(int session);
    // SessionHashers::seed; between steps only.
    void seed(int session, std::int64_t R, std::span<const std::int32_t> tail);
    // Buffers for steps of up to `rows` rows (at first kChunkRows), so begin allocates nothing below them; they only
    // grow. Between steps only.
    void reserve(std::size_t rows);

private:
    friend struct detail::LookupAccess;
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace ttiom::engram
