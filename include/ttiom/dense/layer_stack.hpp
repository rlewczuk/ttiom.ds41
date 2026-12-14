// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/dense/device.hpp"
#include "ttiom/dense/memory_report.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/loader/model_dir.hpp"

namespace ttiom::models::deepseek {
class Recipe;
}

namespace ttiom::dense {

namespace ds {
struct Entry;  // src/dense/dram_sharded.hpp
}  // namespace ds

struct Context {  // given to hooks once, after the dense weights are uploaded
    ttnn::MeshDevice& device;
    const ttiom::ModelDir* model_dir = nullptr;
    const ttiom::GgufSet* gguf = nullptr;
    int decode_rows;                                            // 32
    int chunk_tokens;                                           // Config::chunk_tokens
    std::function<ttnn::Tensor(std::string_view name)> upload;  // a Device Pack tensor, pages unchanged
    // A Device Pack tensor of the given width-sharded table (src/dense/dram_sharded.hpp), as Weights loads one: its
    // chunk tensors. std::invalid_argument for any other tensor.
    std::function<std::vector<ttnn::Tensor>(std::span<const ds::Entry> table, std::string_view name)> upload_sharded;
    // The most rows of a run(): Config::sweep_tokens resolved, chunk_tokens without sweeps (docs/architecture.md
    // § 3.2 Prefill Sweep). A sweep has up to sweep_tokens / chunk_tokens chunks.
    int sweep_tokens = chunk_tokens;
    // The recipe's engram_layers() when the stack has an Engram hook, else empty: where the hook stages rows and the
    // recipe adds its Engram term.
    std::vector<int> engram_layers = {};
};

class Hook {
public:
    virtual ~Hook() = default;
    virtual void prepare(const Context&) {}  // allocate every device buffer here
    virtual void begin(const Step&) {}       // before the embedding upload
    virtual void end(const Step&) {}         // after segment H is enqueued
};

struct MoeInput {  // host phases: one layer of one step
    const Step& step;
    int layer;                       // 0..39
    int rows;                        // valid rows
    int k;                           // experts per row, from the model (6)
    std::span<const int32_t> picks;  // rows×k expert ids, biased score descending, ties to the lower id
    std::span<const float> weights;  // rows×k gate weights (unbiased, normalized, ×1.5)
    std::function<std::span<const bfloat16>()> x_host;  // rows×5120, from the staging readback
    // The router's alternates for the skip rule's stand-ins (OFFLINE-SKIP), rows × (M − k): ranks k+1 … M in
    // biased-score order (ties to the lower id), and their unbiased scores over the picks' sum, ×1.5. Empty unless
    // Config::alternates > 0.
    std::span<const int32_t> alternates{};
    std::span<const float> alternate_weights{};
    // A Prefill Sweep's chunk (docs/architecture.md § 3.2): chunk c of `chunks`, its rows the Step's rows first_row ..
    // first_row + rows − 1. A chunk step is chunk 0 of 1. In a sweep `cold` gets the last chunk's input, and
    // `cold_sum` gets step, layer, rows, k and the chunk with empty picks, weights, x_host and alternates.
    int chunk = 0;
    int chunks = 1;
    int first_row = 0;
};

struct MoeDeviceInput {  // device phases: device tensors only
    int layer;
    // [1,1,R,dim] bf16 TILE: the MoE input as the recipe made it (DeepSeek's: the ffn_norm output after FP8 rounding)
    const ttnn::Tensor& x;
    int chunk = 0;  // a Prefill Sweep's chunk (MoeInput::chunk); 0 in a chunk step
    // The variant of segment B_L being run or captured (MoeHook::route's; docs/architecture.md § 6.1); 0 at the chunk
    // shape.
    int variant = 0;
};

class MoeHook : public Hook {
public:
    // host: Hot/Cold split, write the Hot pick tables. Returns the variant of segment B_L the tables are for, which
    // DENSE replays (or runs) next and passes to hot: below variants(layer), 0 at the chunk shape.
    [[nodiscard]] virtual int route(const MoeInput&) = 0;
    // The 32-row shape's variants of segment B_L (docs/architecture.md § 6.1), after prepare: DENSE captures each. A
    // wrapper forwards it with route; one that does not has no capture for a variant its inner route returns, and the
    // replay throws std::out_of_range.
    virtual int variants(int /*layer*/) const { return 1; }
    virtual void hot(const MoeDeviceInput&) = 0;  // device: the Hot Experts into the hook's Hot sum
    // host: the Cold Experts, write their sum; in a Prefill Sweep (chunks > 1) once per layer, after every chunk's
    // `hot`, and it writes no sum
    virtual void cold(const MoeInput&) = 0;
    // host, Prefill Sweeps only: chunk `chunk`'s rows of the layer's Cold sum into the sum `combine` adds, before that
    // chunk's segment A of the next layer (or segment H after layer 39). The default throws std::logic_error: a hook
    // that never sweeps need not override it.
    virtual void cold_sum(const MoeInput&);
    // device: out = Hot + Cold ([1,1,R,5120] fp32 TILE, DENSE's buffer); padding rows ignored
    virtual void combine(const MoeDeviceInput&, ttnn::Tensor& out) = 0;
};

class EngramHook : public Hook {
public:
    virtual void upload(const Step&, int layer) = 0;  // host: wait for the layer's rows, write them
    // host: the Step's rows first_row .. first_row + rows − 1 into the staging's rows 0 .. rows − 1, a Prefill
    // Sweep's chunk (docs/architecture.md § 3.2); upload_rows. Not virtual, so a hook overriding only
    // upload(step, layer) hides no overload.
    void upload(const Step& step, int layer, int first_row, int rows) { upload_rows(step, layer, first_row, rows); }
    // Device phase, before block `layer` (one of Context::engram_layers): the layer's staging for the R-row shape,
    // the tensor upload last wrote ([1,1,R,width] bf16 ROW_MAJOR for EngramStage), which the recipe's Engram term
    // reads. The same tensor at every call for a (layer, R): traces bake its address.
    virtual const ttnn::Tensor& rows(int layer, int R) = 0;

protected:
    // The default: upload(step, layer) for the whole Step, std::logic_error for any other range.
    virtual void upload_rows(const Step&, int layer, int first_row, int rows);
};

struct Sampling {  // temperature 0: greedy; top_k 0: off
    float temperature = 1.0f;
    float top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 0;
};

struct TokenCount {  // a generated id and how often it was sampled, count >= 1
    int32_t id, count;
};

// Presence and frequency penalties (docs/ENGINE-JSONL.md § generate): a row has one iff presence != 0 || frequency
// != 0. Each listed id's logit is lowered by frequency · count + presence before the mask's draw.
struct Penalties {
    float presence = 0, frequency = 0;        // each in [-2, 2]
    std::span<const TokenCount> counts = {};  // ascending by id, each id once; valid during sample
};

struct RowSample {  // one row of the last step to sample
    int row;        // 0 .. rows-1 of that step; after a prefill chunk (> 32 rows) only rows-1
    Sampling sampling;
    int64_t position;  // the sampled token's position: the draw's key with sampling.seed
    // Vocab bits as engine::SampleRow::allowed (id i allowed iff bit i % 64 of word i / 64), empty = unconstrained;
    // valid during sample. A masked row reads its logits back and is sampled (or argmaxed) on the host.
    std::span<const uint64_t> allowed = {};
    // A penalized row reads its logits back and is sampled on the host, greedy or not.
    Penalties penalties = {};
};

namespace detail {
struct Runtime;
struct Access;  // src/dense/testing.hpp
}  // namespace detail

class LayerStack {
public:
    // Loads DeepSeek's recipe, then shapes, hooks and traces (docs/architecture.md § 4.3). Owns the
    // recipe; its traces go first at close, its recipe last.
    static std::unique_ptr<LayerStack> open(
        ttnn::MeshDevice&,
        const ttiom::ModelDir&,
        const Config&,
        std::unique_ptr<models::deepseek::Recipe>,
        MoeHook&,
        EngramHook*);
    // Opens DeepSeek's recipe from the Model Directory.
    static std::unique_ptr<LayerStack> open(
        ttnn::MeshDevice&, const ttiom::ModelDir&, const Config&, MoeHook&, EngramHook*);
    // Portable GGUF overloads: load dense weights and embeddings on the fly from GgufSet.
    static std::unique_ptr<LayerStack> open(
        ttnn::MeshDevice&,
        const ttiom::GgufSet&,
        const Config&,
        std::unique_ptr<models::deepseek::Recipe>,
        MoeHook&,
        EngramHook*);
    static std::unique_ptr<LayerStack> open(
        ttnn::MeshDevice&, const ttiom::GgufSet&, const Config&, MoeHook&, EngramHook*);
    ~LayerStack();  // clears the device's program cache: no other LayerStack or trace may be alive on the device
    LayerStack(const LayerStack&) = delete;
    LayerStack& operator=(const LayerStack&) = delete;

    // embedding, blocks 0..39, head.
    void run(const Step&);
    // host fp32, 1 or rows × 129280, as Step::logits asked; with Logits::All and logit_rows the marked rows only, in
    // row order
    std::span<const float> logits();
    // One id per entry, in order, each as if sampled alone (docs/architecture.md § 3.6). std::logic_error before any
    // step; std::invalid_argument, before any readback, for a mask of other than ⌈vocab / 64⌉ words, a row outside
    // [0, rows), a chunk's row other than rows-1, or invalid settings or penalties (dense::check_penalties).
    std::vector<int32_t> sample(std::span<const RowSample>);
    // sample({{rows-1, s, position(the last row's Session), allowed, penalties}})[0]
    int32_t sample(const Sampling&, std::span<const uint64_t> allowed = {}, const Penalties& penalties = {});
    // Session `session`'s empty sequence: its compressor state and position (its KV rows are hidden by the counts).
    // std::invalid_argument for a session outside [0, sessions).
    void reset(int session);
    void reset();                         // reset(0)
    int64_t position(int session) const;  // the Session's next start_pos; std::invalid_argument as reset
    int64_t position() const;             // position(0)

    // A Session's KV as raw host bytes in DeepSeek's Format1Policy layout, between steps,
    // through the recipe's SessionState. Each throws std::invalid_argument for a session outside
    // [0, sessions), rows or R past context_length, or a buffer of another size, before any copy. The caller checks
    // reach (KvReach): which rows and points are exact. Rows [first, end) of the Session's KV; std::logic_error
    // while the state is stale (write_rows since the Session's last restore or reset).
    void read_rows(int session, int64_t first, int64_t end, std::span<std::byte> out);
    // Marks the Session stale (SessionState::stale): until restore or reset, a step with a row of it throws
    // std::logic_error, and so may read_rows and read_point.
    void write_rows(int session, int64_t first, int64_t end, std::span<const std::byte> in);
    // The point at R (0 <= R <= context_length), from where KvReach's `source` says it is held.
    // std::logic_error while stale, as read_rows.
    void read_point(int session, int64_t R, std::span<std::byte> out, std::uint32_t source);
    // Resumes the Session at R (0 <= R < context_length): position(session) = R and no last step (sample throws until
    // a row is fed). A non-empty point (point_bytes(R)) is the Session's state at R; an empty one restores in place,
    // from where `source` says. R = 0 is reset(session).
    void restore(int session, int64_t R, std::span<const std::byte> point, std::uint32_t source = 0);
    const MemoryReport& memory() const;  // what open allocated; the KV per Session and in all
    ttnn::MeshDevice& device();

private:
    explicit LayerStack(std::unique_ptr<detail::Runtime>);
    friend struct detail::Access;
    std::unique_ptr<detail::Runtime> runtime_;
};

}  // namespace ttiom::dense
