// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <span>
#include <vector>

// The split of qsa_attention's rows over the cores.
//
// Numerics (a function of a row's n alone): a (row r, KV head g) with n valid entries has m = ⌈n / P⌉ pieces of P
// entries, the last shorter (qsa_row_pieces); each piece gives a partial (m, l, o). The combine is a tree of fan-in
// F over them: level 0 are the pieces, node i of level ℓ + 1 folds the existing level-ℓ nodes iF .. iF + F − 1 in
// ascending order (the first copied in as the accumulator, then fold(acc, child)), a node with one child is that
// child, and the root is node 0 of level D(m), the least D with F^D >= m (qsa_tree_depth).
//
// Scheduling (a function of (R, L, P, F, grid) alone, never of the numerics): a unit is (r, g, node i of level u),
// the F^u consecutive pieces iF^u .. under it, so a (row, KV head) has U = ⌈J / F^u⌉ unit slots (J = ⌈L / P⌉);
// slot s = r·2U + 2i + g is run by core s mod C, C = min(grid cores, R·2U). A core runs its unit's pieces one after
// another and folds them as they finish into a stack of u accumulators (the same folds as the tree, so the same
// bits). u is 0 at decode sizes, so a lone row's units sit on consecutive, hence distinct, cores; it is the root's
// level D(J) once there are at least as many (row, KV head) pairs as cores, so prefill needs no cross-core combine.
// A combine node above u runs on the core of its first unit, so its first child is local; the chain of nodes whose
// first unit is slot s ends at s's root (i = 0) or at the level e(s) = u + (the times F divides i), where its record
// is published for the parent on another core.
//
// Records: a unit's or node's partial sits in the pool slot (s / C) mod Q of its core until the end of its chain;
// a core's tasks run row by row (units, then the combine levels ascending, slots ascending in each), and
// Q = ⌈2U / C⌉ + 1 puts a pool slot's previous record in an earlier row, so every wait is on an earlier task in that
// order and none can deadlock. Every slot with i >= 1 publishes once at e(s), a placeholder when its unit is empty,
// so a core's publications follow a static order (row, then (e(s), s)) and a node waits for "the k-th publication of
// core X" (qsa_publication) without knowing any other row's n.
//
// Staging (QsaStage, below): at u > 0 each call first copies the K/V rows its lists name into the cores' L1, where
// the gather reads them; which source a row is read from never changes its bytes.
namespace ttiom::ops::detail {

// P, the entries of a piece: a multiple of 32 (one K chunk is one tile row of 32 entries), at most
// kQsaMaxPieceEntries (a piece's scores stay in Dest). Chosen by decode-1 (R = 32, one row n = 2,051, BFP8_b K/V,
// bf16 q): see docs/PERF.md § Op microbenchmarks § qsa_attention, record of 007-QWEN4-35B/OP-QSA-ATTENTION-SPEED.
inline constexpr std::uint32_t kQsaPieceEntries = 128;
inline constexpr std::uint32_t kQsaMaxPieceEntries = 256;

// No cap on the stage's slots beyond the L1 budget (detail::qsa_attention's default).
inline constexpr std::uint32_t kQsaStageAuto = 0xFFFF'FFFFU;

// F, the combine tree's fan-in (the same record as kQsaPieceEntries).
inline constexpr std::uint32_t kQsaCombineFanIn = 3;

// List entries [first, first + count).
struct QsaPiece {
    std::uint32_t first, count;
    bool operator==(const QsaPiece&) const = default;
};

// The pieces of a row with n valid entries, in order: ⌈n / P⌉ pieces of P entries, the last shorter; none for
// n = 0. Throws std::invalid_argument on P = 0.
std::vector<QsaPiece> qsa_row_pieces(std::uint32_t n, std::uint32_t piece_entries);

// D(m): the least D with F^D >= m (0 for m <= 1). Throws std::invalid_argument on F < 2.
std::uint32_t qsa_tree_depth(std::uint32_t pieces, std::uint32_t fan_in);

// The deal of one call (see the top of this file). Core i is logical (i / grid_y, i % grid_y), i < cores.
struct QsaPartition {
    std::uint32_t rows;            // R
    std::uint32_t list_len;        // L
    std::uint32_t piece_entries;   // P
    std::uint32_t fan_in;          // F
    std::uint32_t pieces_per_row;  // J = ⌈L / P⌉
    std::uint32_t unit_level;      // u
    std::uint32_t unit_pieces;     // F^u
    std::uint32_t slots_per_row;   // 2U, U = ⌈J / F^u⌉
    std::uint32_t cores;           // C = min(grid cores, R·2U)
    std::uint32_t grid_y;
    std::uint32_t pool_depth;  // Q = ⌈2U / C⌉ + 1

    std::uint32_t slots() const { return rows * slots_per_row; }
    std::uint32_t slot_core(std::uint32_t slot) const { return slot % cores; }
    std::uint32_t pool_slot(std::uint32_t slot) const { return (slot / cores) % pool_depth; }
    std::uint32_t core_x(std::uint32_t core) const { return core / grid_y; }
    std::uint32_t core_y(std::uint32_t core) const { return core % grid_y; }
    // e(s): the level where the chain of a slot whose unit index is i >= 1 ends.
    std::uint32_t chain_end(std::uint32_t unit_index) const;
};

// Throws std::invalid_argument naming the bad value: R not a positive multiple of 32, L = 0, P = 0, F < 2, an empty
// grid, or R·2U over the u32 slot index.
QsaPartition qsa_partition(
    std::uint32_t rows,
    std::uint32_t list_len,
    std::uint32_t piece_entries,
    std::uint32_t fan_in,
    std::uint32_t grid_x,
    std::uint32_t grid_y);

// The 1-based index of slot s's publication (unit index >= 1) among those of its core: the count a node on another
// core waits for. Static: every slot with unit index >= 1 publishes once.
std::uint32_t qsa_publication(const QsaPartition& partition, std::uint32_t slot);

// A record of a core: its pool slot q, or level ℓ < u of its accumulator stack.
struct QsaRecord {
    bool stack;
    std::uint32_t index;
    bool operator==(const QsaRecord&) const = default;
};

// An input of a node: the record on `core`; publication 0 when local, else the count of the core's publications
// to wait for.
struct QsaInput {
    std::uint32_t core;
    QsaRecord record;
    std::uint32_t publication;
    bool operator==(const QsaInput&) const = default;
};

// One task of a core, in the order the kernels run them.
//   piece:   the partial of piece `piece` (entries) into dst.
//   copy:    src into dst (a stack level's first child).
//   node:    folds inputs in order into dst, or, when finish, into out(row, head); index is the tree node's index
//            at its level.
//   publish: makes the pool record of slot `slot` available to its parent (real), or counts a placeholder.
//   zero:    out(row, head) = +0 (n = 0).
// fresh: the write starts a pool slot's new record (waits until the slot's last record was taken).
struct QsaTask {
    enum class Kind : std::uint8_t { piece, copy, node, publish, zero };
    Kind kind;
    std::uint32_t row, head;
    std::uint32_t piece = 0;
    QsaRecord src{}, dst{};
    std::vector<QsaInput> inputs;
    bool finish = false;
    bool fresh = false;
    std::uint32_t index = 0;
    std::uint32_t slot = 0;
    bool real = false;
};

// The host model of core `core`'s task list, with n_per_row[r] the valid entries of row r (the kernels read them
// from the list). Throws std::invalid_argument when n_per_row's size is not R, an n is over L, or core >= C.
std::vector<QsaTask> qsa_core_tasks(
    const QsaPartition& partition, std::uint32_t core, std::span<const std::uint32_t> n_per_row);

// Staging (scheduling only, never the numerics). At u > 0 every call first copies the window of K/V rows its lists
// name into the L1 of its C cores, and the gather reads an entry from there when it is staged, else from DRAM; both
// put the same bytes at the same chunk positions. Entries are flattened, e = u·S + s; the window [lo, end) is the
// valid entries' tile-row-aligned min and max, found on the device from the lists alone (so a trace replays it).
//   Planes p = 2·kv + g (K head 0, K head 1, V head 0, V head 1). Staged tile row w (32 entries from the staged
//   range's first) sits on core w mod C in slot w / C of each plane: its 8 d tiles as native pages at byte
//   ((p·slots + slot)·8 + t)·tile of the stage, and for BFP8_b an exponent plane after the 4·slots·8 pages, 64 B per
//   block j of 4 rows at ((p·slots + slot)·8 + j)·64: [t][h] 4 B each, the tile's bytes 16·(2⌊j/4⌋ + h) + 4(j mod 4).
//   The stage holds capacity = slots·C·32 entries; a window over it stages its last capacity entries, and the
//   entries below them (and any outside the window) come from DRAM.
struct QsaStageRange {
    std::uint32_t first, end;  // entries, multiples of 32
    bool operator==(const QsaStageRange&) const = default;
};

struct QsaStagePlace {
    std::uint32_t core, slot;
    bool operator==(const QsaStagePlace&) const = default;
};

struct QsaStage {
    std::uint32_t cores;       // C
    std::uint32_t slots;       // tile rows a plane holds per core; 0: unstaged
    std::uint32_t tile_bytes;  // 1,088 (BFP8_b) or 2,048 (bf16)
    bool exp_plane;            // BFP8_b

    bool enabled() const { return slots > 0; }
    std::uint64_t capacity() const { return std::uint64_t{slots} * cores * 32; }
    // The 4 planes of one slot.
    std::uint32_t slot_bytes() const { return 4 * 8 * (tile_bytes + (exp_plane ? 64 : 0)); }
    std::uint32_t bytes() const { return slots * slot_bytes(); }
    std::uint32_t page_offset(std::uint32_t plane, std::uint32_t slot, std::uint32_t t) const {
        return (((plane * slots) + slot) * 8 + t) * tile_bytes;
    }
    std::uint32_t exp_offset(std::uint32_t plane, std::uint32_t slot, std::uint32_t block) const {
        return (4 * slots * 8 * tile_bytes) + ((((plane * slots) + slot) * 8 + block) * 64);
    }
    // The staged entries of the window [lo, end): its last capacity() entries.
    QsaStageRange range(std::uint32_t lo, std::uint32_t end) const;
    // Where entry e's tile row is staged, or false (DRAM).
    bool place(const QsaStageRange& range, std::uint32_t e, QsaStagePlace& at) const;
};

// The staging of a call: enabled iff u > 0; slots = the fewest that hold all `entries` (U·S) rows, at most
// budget_bytes / slot_bytes() and at most max_slots (the tests' and opbench's override). A function of the shapes and
// the budget (the L1 free at the call), never of the lists.
QsaStage qsa_stage(
    const QsaPartition& partition,
    std::uint64_t entries,
    bool kv_bfp8,
    std::uint64_t budget_bytes,
    std::uint32_t max_slots = kQsaStageAuto);

}  // namespace ttiom::ops::detail
