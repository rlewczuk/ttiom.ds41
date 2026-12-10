// SPDX-License-Identifier: Apache-2.0

// QSA's state I/O for tests (QSA/STATE): golden rows in HF's layout, loaded into one set of a QsaState through the
// device's own write path and read back, and the tie-order harness of topk_large_indices as QSA calls it. For QSA's
// stage cases (state at call ends, restores before a run) and KV-POLICY's golden restore.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "models/qwen4/dense/qsa_state.hpp"
#include "qwen4/golden.hpp"

namespace ttiom::test::qwen4 {

// One set's QSA state at position R, one layer, in HF's layout and order (golden's: q/k not RoPE-permuted).
struct QsaRows {
    std::int64_t R = 0;
    std::vector<float> k, v;    // [R, 2, 256]
    std::vector<float> pooled;  // [⌊R/4⌋, 128]
    std::vector<float> tail;    // [slots, 128]: the raw keys of positions 4⌊R/4⌋ … (loaded: R mod 4 slots; read: 3)
};

// kv(layer, "qsa.k"/"qsa.v", 0, R), state(R, layer, "indexer.keys"), and indexer.tail's columns 0–127 of its first
// R mod 4 rows (HF's cos/sin columns dropped). Throws as Golden does where the set holds no state at R.
QsaRows golden_qsa_rows(const Golden&, int layer, std::int64_t R);

// Writes rows into set `set` of QSA layer i (a QSA index): K, pooled keys and tail RoPE-permuted (d 256 / 128 / 128,
// r 64), K, V and pooled keys rounded to bf16 (nearest even) and written by ops::write_tile_rows (so packed to the
// state's dtype as the stage packs them), the tail slots in fp32 by ops::write_rows. Finished on return. Rows of other
// sets, K/V rows ≥ R, pooled rows ≥ ⌊R/4⌋ and tail slots ≥ R mod 4 are untouched. std::invalid_argument for a set
// or index outside the state, R outside [0, S], or spans of the wrong sizes.
void load_qsa_rows(models::qwen4::QsaState&, int i, int set, const QsaRows&);

// Set `set`'s K/V rows [0, R), pooled keys [0, ⌊R/4⌋) and all 3 tail slots of QSA layer i, as host floats in HF's
// layout and order (inverse permutation). Reads only the pages covering those rows.
QsaRows read_qsa_rows(const models::qwen4::QsaState&, int i, int set, std::int64_t R);

// The raw device bytes covering set `set`'s rows [0, R) of QSA layer i: K's and V's tile pages (head 0 then head 1),
// the pooled keys' tile rows covering [0, ⌊R/4⌋), the 3 tail rows. R = S: the set's whole region.
struct QsaBytes {
    std::vector<std::byte> k, v, pooled, tail;
    bool operator==(const QsaBytes&) const = default;
};
QsaBytes read_qsa_bytes(const models::qwen4::QsaState&, int i, int set, std::int64_t R);

// The tie-order harness (topk_large_indices with QSA's row_range_tensor). windows [rows, 2] as qsa_tables gives them
// (start, length). tie_scores: [rows, T] bf16-exact scores; inside a window a pattern by its length, relative to its
// start (identical for every start): 7: 2 at even offsets, else 1; 512: all 1; 513: 2 at offsets ≡ 0 mod 3, else 1
// (the 1-group straddles pick 512); 4,096: 3 at ≡ 0 mod 64, else 2 at ≡ 1 mod 5, else 1 (the 2-group straddles pick
// 512); outside windows 8. Another length throws std::invalid_argument.
std::vector<float> tie_scores(const std::vector<std::uint32_t>& windows, std::uint32_t T);
// Per row, the values of its window's top min(k, length) scores, descending: what the device's picks must score.
// topk_large_indices' order among tied scores is unspecified (docs/architecture.md § 11.1 row 22), so the harness
// gives no expected ids.
std::vector<std::vector<float>> expected_top_values(
    const std::vector<float>& scores, const std::vector<std::uint32_t>& windows, std::uint32_t T, std::uint32_t k);

}  // namespace ttiom::test::qwen4
