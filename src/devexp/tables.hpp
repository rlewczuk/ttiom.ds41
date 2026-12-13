// SPDX-License-Identifier: Apache-2.0

// The host side of HotExpertFfn's pick tables: checks and table contents, without the device.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "ttiom/devexp/hot_expert_ffn.hpp"

namespace ttiom::devexp {

inline constexpr int kScanRows = 32;

// Throws std::invalid_argument unless every pick has 0 <= row < R and 0 <= slot < slots, a finite weight, and each
// (row, slot) appears once.
void check_picks(int slots, int R, std::span<const HotPick> picks);

// The 32-row shape's tables of a layer with `slots` slots (ARCH § 3.4): the slot mask, 1 where a pick uses the slot,
// else 0, and per (slot, row) the weight of the row's pick in the slot, else 0, as [slots, 32] (the weight tensor
// [1, slots, 32, 1] broadcasts it over the columns). Checks the picks first.
struct ScanTables {
    std::vector<float> mask;     // [slots]
    std::vector<float> weights;  // [slots, 32]
};
ScanTables scan_tables(int slots, std::span<const HotPick> picks);

// One layer's scan tables as the device holds them, for HotExpertFfn's writes: the mask as bf16 bits, the weights as
// the bytes of the [1, slots, 32, 1] fp32 TILE tensor (per slot one 32 x 32 tile of 16 x 16 faces, the rows'
// weights in column 0, the rest 0). They start as the zero-filled allocation. update() stages the picks' tables and
// says which of the two differ, bit for bit, from what was staged before: only those need a write.
class ScanStage {
public:
    struct Changed {
        bool mask = false, weights = false;
        bool operator==(const Changed&) const = default;
    };
    explicit ScanStage(int slots);
    Changed update(std::span<const HotPick> picks);  // checks the picks first (scan_tables)
    const std::vector<std::uint16_t>& mask_bits() const { return mask_bits_; }
    const std::vector<float>& weight_tiles() const { return tiles_; }

private:
    ScanTables last_;
    std::vector<std::uint16_t> mask_bits_;
    std::vector<float> tiles_;
};

// The 32-row shape's compact variant (ARCH § 5.4): the Hot kernel's grouped mode over G = kCompactGroups groups, group
// g on the g-th picked slot in ascending order, padding groups at weight 0 (mxfp4_matmul: the padding index, which
// reads no W and gives +0; bfp8_slot_matmul: the last picked slot repeated), so the slot sum adds the scan's non-zero
// terms in the scan's order: the same bits. One G: a larger G's B_L captures overflow
// Qwen's trace region (ARCH § 6.3), and more distinct slots take the scan.
inline constexpr int kCompactGroups = 8;
inline constexpr std::uint16_t kCompactPad = 0xFFFF;  // mxfp4_matmul's padding index (ops::kMxfp4Pad)

// The groups of the compact variant for a 32-row call that picks `distinct` slots of a layer with `slots`:
// kCompactGroups when the layer has the variant (more than kCompactGroups slots, and dim / 32 pages whole DRAM bank
// rows, dim_pages_aligned: the x and y group views) and 1 <= distinct <= kCompactGroups (a padding group repeats a
// picked slot: with none, there is no loaded slot to read); else 0, the scan. The layer has the variant iff
// compact_groups(kCompactGroups, slots, aligned) > 0.
int compact_groups(int distinct, int slots, bool dim_pages_aligned);
int distinct_slots(std::span<const HotPick> picks);  // the distinct pick slots, counted up to kCompactGroups + 1

// One layer's compact tables as the device holds them, as ScanStage: the kCompactGroups slot indices (u16, [1, 1, 1,
// G] ROW_MAJOR) and the bytes of the [1, G, 32, 1] fp32 TILE weights (per group the rows' weights in its slot, 0 for
// rows without a pick there and in padding groups). Padding groups take kCompactPad when pad_index, else the last
// picked slot. They start as the allocation: weights 0, idx kCompactPad (pad_index) or 0, so before any pick the
// variant reads no W under pad_index. update() stages picks
// of 1 to kCompactGroups distinct slots and says which of the two differ, bit for bit, from what was staged before.
class CompactStage {
public:
    struct Changed {
        bool idx = false, weights = false;
        bool operator==(const Changed&) const = default;
    };
    explicit CompactStage(int slots, bool pad_index = false);
    // Checks the picks (check_picks) and their distinct slots (1 to kCompactGroups; std::invalid_argument) first.
    Changed update(std::span<const HotPick> picks);
    const std::vector<std::uint16_t>& idx() const { return idx_; }
    const std::vector<float>& weight_tiles() const { return tiles_; }

private:
    int slots_;
    bool pad_index_;
    std::vector<std::uint16_t> idx_;
    std::vector<float> tiles_;
};

// The prefill shape's grouped rows (ARCH § 5.2), in groups of Mg ∈ {32, 64, 128} rows:
// - Pieces: a slot's c picks, rows ascending, give c / 128 groups of 128, then the remainder r > 0 one group of its
//   size class: r <= 32 a 32, r <= 64 a 64, 64 < r <= 96 a 64 and a 32, else a 128. So each slot pads < 32 rows.
// - Buckets: the groups by Mg, 128 first, each in ascending slot order (the order is free: see targets below).
// - Passes, per bucket: full passes of cap = min(slots, 2R / Mg) groups, then the tail of t < cap groups: one pass of
//   n' = min(pow2_ceil(t), cap) when its padding groups cost less than one more pass, else the largest power of two
//   <= t split off as a pass of its own, and again (the costs in tables.cpp, kRowUs and kPassUs). So a pass holds at
//   most ARCH's 2R grouped rows, n' is a power of two <= cap or cap itself, and the distinct pass shapes [n', Mg] per
//   (slots, R) are at most 3 × (log2(cap) + 2), the programs compiled on first use.
// mxfp4_matmul's grouped mode takes any group count but reads group g from slot select[g], which must be below
// `slots` (higher indices read outside the slot range): padding groups repeat the pass's first group's slot, with
// zero rows and weights. The n' <= slots bound is kept as the grouping rule, not required by the op.
inline constexpr int kMaxGroupRows = 128;

struct PrefillPass {
    int groups = 0;      // n', padding groups included
    int group_rows = 0;  // Mg
    // Per grouped row (n' x Mg, group by group): the x row it gathers (0 for padding rows) and its routing weight
    // (0 for padding rows, so their outputs are exactly 0).
    std::vector<std::uint32_t> gather;
    std::vector<float> weights;
    std::vector<std::uint16_t> slots;  // per group; padding groups repeat group 0's slot
    // Per grouped row, its row of the [k·R, dim] combine buffer: q·R + r for a pick of row r at rank q, its index
    // among r's picks by ascending slot over the whole call (not this pass), else ops::skip_row. The planes depend on
    // the picks only, so passes may be regrouped or reordered; adding planes 0, 1, ... adds each row's picks in
    // ascending slot order, as the 32-row path does.
    std::vector<std::uint32_t> targets;

    int rows() const { return groups * group_rows; }
};
// Checks the picks first, and throws std::invalid_argument for a row with more than k picks (MoeShape::k: the most
// picks per row in the prefill shape, which the tables hold).
std::vector<PrefillPass> prefill_passes(int slots, int R, int k, std::span<const HotPick> picks);

// prefill_passes() for a layer loop: the same passes, by counting sorts over scratch and into pass storage that it
// keeps, so a call allocates nothing once its storage has grown to the largest call's. It runs on the prefill's
// critical path, between A_L's readback and B_L's enqueue, where the device idles. The passes stay valid until the
// next plan().
class PrefillPlanner {
public:
    std::span<const PrefillPass> plan(int slots, int R, int k, std::span<const HotPick> picks);

private:
    struct Piece {
        std::uint16_t slot;
        std::uint32_t first, count;  // in by_slot_
    };
    std::vector<std::uint32_t> row_start_, slot_start_;  // counting sorts' offsets: R + 1, slots + 1
    std::vector<std::uint32_t> by_row_;                  // pick indices by row, each row's by ascending slot
    std::vector<std::uint32_t> by_slot_;                 // pick indices by slot, each slot's by ascending row
    std::vector<std::uint32_t> rank_;                    // per pick: its index among its row's picks
    std::vector<std::uint32_t> next_;                    // a counting sort's next place per row or slot
    std::array<std::vector<Piece>, 3> buckets_;          // Mg 128, 64, 32
    std::vector<int> sizes_;
    std::vector<PrefillPass> passes_;  // the first used_ are this call's
    std::size_t used_ = 0;
};
// The most grouped rows prefill_passes() returns over all passes for R rows of at most k picks each: the table
// capacity (the pieces pad < 32 rows a slot, and a pass's n' < 2n for its n real groups: 2 * (kR + 32 * slots)).
std::size_t max_prefill_rows(int slots, int R, int k);
// The most passes prefill_passes() returns for R rows of at most k picks each: every pass holds a real group, and a
// slot of c rows gives at most c / 128 + 2 groups.
std::size_t max_prefill_passes(int slots, int R, int k);

}  // namespace ttiom::devexp
