// SPDX-License-Identifier: Apache-2.0

// A Model's Prompt Cache layout and ring reach (docs/MODELS.md § 6.6): the shared engine sizes, slices and cuts
// through a KvPolicy and asks a KvReachRule which R a Session still reaches; each Model makes both
// (engine::Model::kv_policy, reach_rule, fake_kv_policy).

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ttiom::engine {

// The bytes of a Session's KV as the Prompt Cache stores them: rows payloads and the point at R.
class KvPolicy {
public:
    virtual ~KvPolicy() = default;
    virtual std::uint32_t format() const = 0;    // kv_format, part of the namespace key
    virtual std::int64_t row_align() const = 0;  // a rows payload starts at a multiple of it
    // Rows [first, end), first aligned; std::invalid_argument for first < 0 or first > end.
    virtual std::size_t rows_bytes(std::int64_t first, std::int64_t end) const = 0;
    // Rows [first, end) out of `rows`, rows [begin, end) (begin and first aligned, begin <= first <= end);
    // std::invalid_argument otherwise or for `rows` of other than rows_bytes(begin, end).
    virtual std::vector<std::byte> slice_rows(
        std::int64_t begin, std::int64_t end, std::int64_t first, std::span<const std::byte> rows) const = 0;
    // The point at R: the state at R the rows do not hold; std::invalid_argument for R < 0.
    virtual std::size_t point_bytes(std::int64_t R) const = 0;
    // Whether a Session at `position` can give the point at R (the cut rule's question, docs/architecture.md § 8.2.5
    // rule 7); the reach rule further bounds it from below.
    virtual bool readable(std::int64_t R, std::int64_t position) const = 0;
};

// Which R a Session's device state still reaches, driven by a backend from its own calls. One entry per KV set;
// Step Thread only. A session outside the sets is std::invalid_argument.
class KvReachRule {
public:
    virtual ~KvReachRule() = default;
    virtual void reset(int session) = 0;
    // One call of `rows` from the Session's position; `skipped`: its full_from = rows (prefill.layer_skip).
    virtual void fed(int session, std::int64_t rows, bool skipped) = 0;
    // The Session resumed at R, from a point (with_point) or in place (R readable now, else std::invalid_argument).
    virtual void restored(int session, std::int64_t R, bool with_point) = 0;
    // The lowest R from which every R the policy finds readable up to the position is reachable.
    virtual std::int64_t point_reach(int session) const = 0;
    // Where the state at R is held, a value the Model's device code reads; std::invalid_argument unless R is readable
    // from the Session now.
    virtual std::uint32_t source(int session, std::int64_t R) const = 0;
};

struct FakeCell {  // one 16-B row of the fake's payloads
    std::uint64_t tag;
    std::int64_t position;  // the digest's position; < 0: a row of zeros
};

// A policy at the fake's sizes, every payload a run of 16-B FakeCells (FakeBackend's KV I/O).
class FakeKvPolicy : public KvPolicy {
public:
    static constexpr std::size_t kCellBytes = 16;
    virtual std::vector<FakeCell> row_cells(std::int64_t first, std::int64_t end) const = 0;  // rows_bytes / 16
    virtual std::vector<FakeCell> point_cells(std::int64_t R) const = 0;                      // point_bytes / 16
};

}  // namespace ttiom::engine
