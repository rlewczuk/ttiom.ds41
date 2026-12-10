// SPDX-License-Identifier: Apache-2.0

// Qwen's QSA state (docs/MODELS.md § 6.5): the 10 QSA layers' K, V, pooled index keys and raw index-key tails over N
// sets, the layout QSA's stage writes and reads and KV-POLICY copies. The qsa part of Qwen's SessionState; Step
// Thread only. Allocated, never filled: K/V rows past a set's position, pooled rows past ⌊P/4⌋, tail slots past
// P mod 4 and the 32 pooled pad rows past the last set are never written here and may hold any bits, non-finite
// included. A reader that touches them masks them by selection (the scorer, by kv_len and row_kv_len) or copies them
// raw (KV-POLICY); a stage that needs zeros there writes them.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "models/qwen4/dense/args.hpp"
#include "models/qwen4/dense/session_state.hpp"
#include "models/qwen4/kv_format.hpp"

namespace ttiom::models::qwen4 {

struct QsaShape {                 // what sizes a QsaState besides its sets
    std::int64_t context_length;  // dense::Config::context_length (C)
    KvFormat format;              // kv_format(config)
};

class QsaState final : public StatePart {
public:
    // Allocates the 40 tensors (DRAM interleaved), no upload, no fill. std::invalid_argument, before any allocation,
    // for sets < 1, C < 1, a dtype other than BFLOAT8_B/BFLOAT16, or args other than 10 QSA layers, 2 KV heads of
    // 256, indexer head dim 128, ratio 4.
    QsaState(const Qwen4Args&, ttnn::MeshDevice&, const QsaShape&, int sets);

    // By QSA index i in [0, 10) (qsa_index), std::invalid_argument outside. S = ⌈C/128⌉·128, N = sets().
    // The ops write the state in place through these (ops::write_tile_rows, ops::write_rows take const&).
    // [N, 2, S, 256] TILE, the format's dtype; set u, head g, position p at row p of [u, g]
    const ttnn::Tensor& k(int i) const;
    const ttnn::Tensor& v(int i) const;  // [N, 2, S, 256] TILE, as k
    // [1, 1, N·S/4 + 32, 128] TILE, the format's dtype; set u's block b at row u·S/4 + b; 32 pad rows past the last set
    const ttnn::Tensor& pooled(int i) const;
    const ttnn::Tensor& tail(int i) const;  // [1, 1, 3N, 128] FLOAT32 ROW_MAJOR; set u's slot j at row 3u + j
    std::int64_t S() const { return S_; }
    std::int64_t context_length() const { return shape_.context_length; }  // C
    int sets() const { return sets_; }
    const KvFormat& format() const { return shape_.format; }

    void reset(int set) override;  // std::invalid_argument outside [0, sets); clears nothing
    std::size_t bytes_per_session() const override { return bytes_for(shape_); }
    // Host: 10 · (4·S·256·b + S/4·128·b + 1,536), b = 17/16 (bfp8_b) or 2. No N: the 32 pad rows of each pooled
    // tensor are shared, not per set.
    static std::size_t bytes_for(const QsaShape&);

private:
    std::size_t at(int i) const;

    QsaShape shape_;
    std::int64_t S_;
    int sets_;
    std::vector<ttnn::Tensor> k_, v_, pooled_, tail_;
};

// nullptr when `layers` is given and holds no QSA layer (as make_gdn_state); else QsaState(args, device, shape, sets),
// all 10 QSA layers.
std::unique_ptr<QsaState> make_qsa_state(
    const Qwen4Args&, ttnn::MeshDevice&, const QsaShape&, int sets, const std::optional<std::vector<int>>& layers);

}  // namespace ttiom::models::qwen4
