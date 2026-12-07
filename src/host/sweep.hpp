// SPDX-License-Identifier: Apache-2.0

#pragma once

// The ordered sweep (docs/architecture.md § 10.5, decision 12), form-independent: one pool job of a prologue phase and
// pool.size() claim loops over the form's units, gate + up per (active expert, unit) and down per (active expert,
// block). Gate + up of an active expert a waits for its landed mark (and, for a wave's expert, the wave's submit);
// down (a, c) for gate + up of a and down (a − 1, c). So every block adds the experts in ascending id, whatever the
// arrival order. A worker claims only claimable units and spins (pause) when none is, so nothing waits behind a
// missing record but the units that need it.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>

#include "ttiom/host/host_form.hpp"
#include "ttiom/host/thread_pool.hpp"

namespace ttiom::host::detail {

// 64-byte aligned, zeroed scratch, from aligned operator new (so allocation counters see it).
class Scratch {
public:
    Scratch() = default;
    explicit Scratch(std::size_t bytes);
    Scratch(Scratch&& o) noexcept : p_(o.p_) { o.p_ = nullptr; }
    Scratch& operator=(Scratch&& o) noexcept {
        std::swap(p_, o.p_);
        return *this;
    }
    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;
    ~Scratch();

    template <class T>
    T* as() const {
        return static_cast<T*>(p_);
    }

private:
    void* p_ = nullptr;
};

// The form's units. Each function must not throw; a and the units of one expert are claimed once each.
struct SweepUnits {
    int gate_up_units = 0;                  // per active expert
    int down_blocks = 0;                    // per active expert: the output blocks
    ThreadPool::TaskFn prologue = nullptr;  // (ctx, task, worker): before any unit
    void (*gate_up)(void* ctx, int a, int unit, int worker) = nullptr;
    void (*down)(void* ctx, int a, int block, int worker) = nullptr;  // a == 0: the block's first, it zeroes y first
    void* ctx = nullptr;
};

// One wave read, by active index: after_a < expert_a.
struct SweepWave {
    int after_a;
    int expert_a;
    const WaveRead* read;
};

struct SweepJob {
    std::size_t prologue_tasks = 0;
    int n_active = 0;
    std::span<const std::atomic<bool>* const> landed;  // n_active entries; null: resident
    std::span<const SweepWave> waves;                  // validated by the caller: each after_a and expert_a once
    WaveReads hook;                                    // submit and ctx
    int spin_us = -1;
};

// A job's picks, validated and counting-sorted by (expert, row) into slots, with each expert's record and landed, the
// active experts (those with picks, ascending) and the wave reads by active index. Form-independent; allocates all of
// its arrays in the constructor, nothing after. Refusals are std::invalid_argument("<who>: ...").
class PickTable {
public:
    PickTable(std::string who, int max_rows, int max_picks, int max_experts);

    // Validates layer (of n_layers), n_rows, x and y (n_rows × hidden values) and the picks, then sorts them. Returns
    // the number of picks.
    int prepare(
        int layer,
        int n_layers,
        std::span<const float> x,
        int n_rows,
        std::span<const ColdPick> picks,
        std::span<float> y,
        int hidden);
    // Checks waves against the prepared picks and fills waves() by active index. Returns their number.
    int prepare_waves(const WaveReads& waves);

    [[noreturn]] void invalid(const std::string& what) const;

    int max_rows() const { return max_rows_; }
    int max_picks() const { return max_picks_; }
    int max_experts() const { return max_experts_; }
    std::size_t bytes() const { return bytes_; }  // of its arrays, as allocated (64-B rounded)
    static std::size_t bytes_for(int max_rows, int max_picks, int max_experts);
    // max(max_rows, 1) × max(expert_used_count, 1); throws std::invalid_argument("<who>: ...") past int.
    static int max_picks_for(const std::string& who, int max_rows, int expert_used_count);

    // The prepared job.
    int n_active() const { return n_active_; }
    const int* exp_start() const { return exp_start_.as<int>(); }  // max_experts + 1: slot ranges per expert
    const int* active() const { return active_.as<int>(); }        // n_active: the experts with picks
    const std::int32_t* slot_row() const { return slot_row_.as<std::int32_t>(); }
    const float* slot_weight() const { return slot_weight_.as<float>(); }
    const std::byte* record(int expert) const { return exp_record_.as<const std::byte*>()[expert]; }
    std::span<const std::atomic<bool>* const> active_landed() const {
        return {active_landed_.as<const std::atomic<bool>*>(), static_cast<std::size_t>(n_active_)};
    }
    std::span<const SweepWave> waves(int n) const { return {waves_.as<SweepWave>(), static_cast<std::size_t>(n)}; }

private:
    std::string who_;
    int max_rows_;
    int max_picks_;
    int max_experts_;
    int n_active_ = 0;
    std::size_t bytes_ = 0;
    Scratch row_start_;      // int, max_rows + 1
    Scratch row_group_;      // int32, max_rows: each row's group, −1 before its first pick
    Scratch by_row_;         // int, max_picks: pick indices sorted by row
    Scratch exp_start_;      // int, max_experts + 1
    Scratch exp_fill_;       // int, max_experts
    Scratch exp_record_;     // const std::byte*, max_experts
    Scratch exp_landed_;     // const std::atomic<bool>*, max_experts
    Scratch exp_active_;     // int, max_experts: the expert's active index, −1 without picks
    Scratch exp_wave_;       // uint8, max_experts: prepare_waves' marks
    Scratch active_;         // int, max_experts: experts with picks, ascending
    Scratch active_landed_;  // const std::atomic<bool>*, max_experts
    Scratch waves_;          // SweepWave, max_experts
    Scratch slot_row_;       // int32, max_picks: picks sorted by (expert, row)
    Scratch slot_weight_;    // float, max_picks
};

// The all-idle time of a Sweep job: the time all of its claim loops found nothing claimable. A loop enters when a scan
// finds nothing and leaves before it tries a claim or at its end. The loop whose entry makes the count full (enter
// returns the interval's tag) stamps the interval with the clock; the first that leaves it (leave returns the same tag)
// closes it. The caller reads the clock only for stamp and close.
//
// The stamp is a separate store after the fill, so its loop can be descheduled between them while the interval closes
// unstamped (counting nothing) and the count fills again. So a stamp carries its interval: the tag is the filler's
// entry number (the count word's high 32 bits; no loop enters while the count is full, so the first leave reads the
// same), and close counts a stamp only when it carries its own tag, else just clears it. The closer reads its clock
// before its exchange, so its own interval's stamp can be later than that clock: close counts only a forward
// difference (under 2^39 ns, 9 min), else nothing, as for a close before the stamp. The miscount left in practice is
// an under-count: a stamper late past its interval's close and the next fill overwrites that next interval's fresh
// stamp, which then counts nothing. Tags compare mod 2^24: a stamper late across 2^24 idle entries of the other loops
// could still be counted from its stale time (and a stamp packing to 0, at a tag ≡ 0 mod 2^24 and a clock ≡ 0 mod
// 2^40, is not counted); neither happens within a job. Tag 0 is "none": the entry counter would wrap to it only after
// 2^32 idle entries in one job.
class AllIdle {
public:
    // Before the job's loops start.
    void reset(int loops) {
        loops_ = static_cast<std::uint32_t>(loops);
        count_.store(0, std::memory_order_relaxed);
        since_.store(0, std::memory_order_relaxed);
        starved_.store(0, std::memory_order_relaxed);
    }
    // The tag when this entry made the count full, else 0.
    std::uint32_t enter() {
        const std::uint64_t old = count_.fetch_add(entry, std::memory_order_acq_rel);
        return static_cast<std::uint32_t>(old) + 1 == loops_ ? static_cast<std::uint32_t>(old >> 32) + 1 : 0;
    }
    void stamp(std::uint32_t tag, std::int64_t now) {
        since_.store(stamp_tag(tag) | (static_cast<std::uint64_t>(now) & time_mask), std::memory_order_relaxed);
    }
    // The tag when this leave closed an interval, else 0.
    std::uint32_t leave() {
        const std::uint64_t old = count_.fetch_sub(1, std::memory_order_acq_rel);
        return static_cast<std::uint32_t>(old) == loops_ ? static_cast<std::uint32_t>(old >> 32) : 0;
    }
    // 0: not stamped yet, the interval is that short; another tag: a late stamp of an earlier interval; a stamp later
    // than now: stamped after the closer's clock read, the interval is that short too.
    void close(std::uint32_t tag, std::int64_t now) {
        const std::uint64_t s = since_.exchange(0, std::memory_order_relaxed);
        if (s != 0 && (s & ~time_mask) == stamp_tag(tag)) {
            const std::uint64_t d = (static_cast<std::uint64_t>(now) - s) & time_mask;
            if (d < forward) {
                starved_.fetch_add(static_cast<std::int64_t>(d), std::memory_order_relaxed);
            }
        }
    }
    // After the job's loops end.
    std::int64_t starved_ns() const { return starved_.load(std::memory_order_relaxed); }

private:
    static constexpr std::uint64_t entry = (std::uint64_t{1} << 32) + 1;  // one idle loop, one entry
    // A stamp: the tag's low 24 bits, then the clock modulo 2^40 ns. A difference from it under 2^39 ns (9 min, an
    // interval's exact limit) is forward, the rest is a stamp later than the closer's clock.
    static constexpr int time_bits = 40;
    static constexpr std::uint64_t time_mask = (std::uint64_t{1} << time_bits) - 1;
    static constexpr std::uint64_t forward = std::uint64_t{1} << (time_bits - 1);
    static std::uint64_t stamp_tag(std::uint32_t tag) {
        return static_cast<std::uint64_t>(tag & 0xFFFFFFU) << time_bits;
    }

    alignas(64) std::atomic<std::uint64_t> count_{0};  // low 32 bits: idle loops; high 32: idle entries of the job
    std::uint32_t loops_ = 0;
    std::atomic<std::uint64_t> since_{0};
    std::atomic<std::int64_t> starved_{0};
};

class Sweep {
public:
    // max_active: the most active experts a job has. Allocates all of its state here.
    Sweep(ThreadPool& pool, const SweepUnits& units, int max_active);
    ~Sweep();  // waits for a job in flight
    Sweep(const Sweep&) = delete;
    Sweep& operator=(const Sweep&) = delete;

    // n_active ≥ 1. Allocates nothing.
    void start(const SweepJob& job);
    // Returns the job's times (resident_done = done without marks); at once with no job in flight.
    JobTimes wait();
    bool in_flight() const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace ttiom::host::detail
