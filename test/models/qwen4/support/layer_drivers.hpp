// SPDX-License-Identifier: Apache-2.0

// Qwen's per-layer and free drivers over the 40-layer LayerStack (007-QWEN4-35B/QWEN-STACK/RUNTIME/LAYERS): a
// selection.hpp Run on FullStack with replay off and a dense::EagerMode installed. per-layer feeds each Run layer
// golden `in`, golden indexer.topk (QSA layers, where held) and golden router.picks (weights: the step's own
// router.probs at them, renormalized), with routed = zero also golden routed.out; it compares every float point the
// golden set holds and the program emits per shape bucket (compare_buckets), and the own router.picks and
// indexer.topk as sets modulo ties, reported only (user, LAYERS round 1 Q1 a, round 3 Q2 a: near-ties flip on the
// device's own inputs). free feeds only the ids and compares the logits at the ceiling report's positions
// (confident top-1 bounded on c; mean KL on max(c, h) with real Routed Experts, free_kl_bound). Every number is
// printed beside its c and bound (bounds.hpp); no bound is loosened here.
// The host pieces (step plans, pick weights, set comparison, the worst table) have their own host entry.

#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "dense/eager_mode.hpp"
#include "driver.hpp"
#include "full_stack.hpp"
#include "qwen4/bounds.hpp"
#include "qwen4/ceiling_report.hpp"
#include "qwen4/golden.hpp"
#include "qwen4/selection.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/dense/step.hpp"

namespace ttiom::test {
class TempDir;  // test/support/temp_dir.hpp
}
namespace ttiom::test::moe {
class MoeStepKit;  // test/moe/support/moe_stack.hpp
}

namespace ttiom::test::qwen4 {

// ---- host pieces

// One step of a plan: its shape (the bucket it is compared in) and the Step (tokens point into the ids given).
struct PlanStep {
    Shape shape;
    ttiom::dense::Step step;
};

// DeepSeek's rule (test/models/deepseek/support/drivers.cpp to_steps): Chunk and Rows32 → Prefill, Score16 → Score
// with Logits::All, Decode → Decode; outside Score, Logits::Last on a step reaching n_tokens − 1 or later, else None.
// std::out_of_range for positions past the ids.
std::vector<PlanStep> to_steps(
    std::span<const std::int32_t> ids, std::int64_t n_tokens, const Schedule&, int chunk_tokens);

// The free schedule (RUNTIME/plan.md § Decisions): a Qwen chunk step reads back only its last row and Logits::All
// needs the 32-row shape, so the prefill [from_state, n_tokens) runs as Chunk steps (cut at chunk_tokens, Logits::None)
// up to first_report, then Rows32 steps with Logits::All to n_tokens; then the schedule's Decode steps (Logits::Last).
// std::invalid_argument for first_report outside [from_state, n_tokens].
std::vector<PlanStep> free_steps(
    std::span<const std::int32_t> ids,
    std::int64_t n_tokens,
    const Schedule&,
    std::int64_t first_report,
    int chunk_tokens);

// The weights the inner hook gets with golden picks: the own router.probs at the picks, p / (Σ p + 1e-20), as
// models::qwen4::pick_rows renormalizes (route_scale 1, no bias). std::invalid_argument for a pick outside the row.
std::vector<float> golden_pick_weights(std::span<const float> probs_row, std::span<const std::int32_t> picks);

// One row of a set point (router.picks, indexer.topk): golden's ids, the own ids (< 0 dropped) and the own scores the
// ties are judged on (a row shorter than its bucket's widest is padded with −inf).
struct SetRow {
    std::int64_t position;
    std::vector<std::int64_t> golden, own;
    std::vector<float> scores;
};
struct SetResult {
    Shape shape;
    Phase phase;
    dense::SetStats stats;
    double fraction, bound;
    std::string line;  // the numbers beside c and the bound; the caller says what the bound means
};
// Per Schedule::shape_at bucket: dense::compare_topk_sets(golden, own, scores, tie_tol), the untied fraction beside
// untied_bound(report, phase, layer, point) (Decode: the worst decode step's c). A missing c gives a NaN bound.
std::vector<SetResult> compare_set_buckets(
    const CeilingReport&,
    const Schedule&,
    int layer,
    const std::string& point,
    const std::vector<SetRow>& rows,
    double tie_tol);

// The worst ratio number / bound per bound kind, with where it occurred.
class WorstTable {
public:
    static constexpr const char* kOutMid = "per-layer out/mid";
    static constexpr const char* kOther = "per-layer other points";
    static constexpr const char* kUntiedTopk = "untied indexer.topk (reported only)";
    static constexpr const char* kUntiedRouter = "untied router.picks (reported only)";
    static constexpr const char* kFreeKl = "free KL";
    static constexpr const char* kFreeTop1 = "free top-1";

    struct Entry {
        double ratio, number, bound;
        std::string where;
    };
    // A NaN ratio counts as the worst.
    void add(const std::string& kind, double number, double bound, const std::string& where);
    void merge(const WorstTable&);
    const std::map<std::string, Entry>& entries() const { return worst_; }
    std::string str() const;  // one line per kind: "kind: ratio R (number N / bound B) at where"

private:
    std::map<std::string, Entry> worst_;
};

// The free mean KL with real Routed Experts (007-QWEN4-35B/QWEN-STACK/FREE-KL-GAP findings.md): c has no MXFP4
// experts, so its bound is the chained one with h, the host reference of the same Coded Pack, in c's place where h is
// larger. h is the ceiling's free mode on the pack's decoded checkpoint with the device's dense, KV and Engram mix
// (test/models/qwen4/free_mxfp4_ref.py --quant device). kFreeRefPack is the pack's ttiom-coded.quant it holds for.
inline constexpr const char* kFreeRefPack =
    "m2 damp=1.0 stats=42db3b4667f16c3637dea923b7aeb1e52a9a4c8eb7989ab3d7789a2b6ac5a80b";
// h of a set's phase (bound by free_kl_bound, bounds.hpp); std::runtime_error naming them when there is none.
double free_ref_kl(std::string_view set, Phase phase);
// nullopt when `c` is the ceiling report's c that h was measured beside (h depends on the golden set too); else the
// miss naming the set, phase, both c and the generator to rerun. std::runtime_error as free_ref_kl.
std::optional<std::string> free_ref_c_miss(std::string_view set, Phase phase, double c);
// nullopt when `quant` is kFreeRefPack; else the miss naming both and the generator to rerun.
std::optional<std::string> free_ref_pack_miss(std::string_view quant);

// ---- the stack and the drivers

// routed = zero: a ZeroMoe hook and golden routed.out fed; real: a MoeStepKit MXFP4 MoeStep (uniform Usage Profile in
// test temp, initial experts loaded).
enum class Routed : std::uint8_t { zero, real };

struct LayersOptions {
    std::optional<std::string> fp32;       // qwen4.fp32; nullopt: the registry default
    std::optional<std::string> kv_format;  // qwen4.kv_format; nullopt: the default
    Routed routed = Routed::zero;
};

// The MoE hook decorator per_layer feeds through: at a Run layer it records the own picks of each MoeInput and, where
// golden holds router.picks at the step's positions, hands the inner hook golden picks with golden_pick_weights of
// the step's probed router.probs (cold gets the same). Other layers pass unchanged. A fed layer takes plain steps only:
// std::logic_error for a Prefill Sweep chunk or a step with positions.
class PicksHook final : public ttiom::dense::MoeHook {
public:
    PicksHook(ttiom::dense::MoeHook& inner, const ttiom::dense::EagerMode& eager);
    // Golden picks from `golden` at `layers` from the next step; null: none fed, none recorded.
    void feed(const Golden* golden, std::set<int> layers);
    // The own picks [rows, k] of the last step at a Run layer; empty where none was recorded.
    const std::vector<std::int32_t>& own(int layer) const;

    void prepare(const ttiom::dense::Context&) override;
    void begin(const ttiom::dense::Step&) override;
    void end(const ttiom::dense::Step&) override;
    int route(const ttiom::dense::MoeInput&) override;
    int variants(int layer) const override { return inner_.variants(layer); }
    void hot(const ttiom::dense::MoeDeviceInput&) override;
    void cold(const ttiom::dense::MoeInput&) override;
    void cold_sum(const ttiom::dense::MoeInput&) override;
    void combine(const ttiom::dense::MoeDeviceInput&, ttnn::Tensor& out) override;

private:
    struct Fed {
        std::vector<std::int32_t> picks;
        std::vector<float> weights;
    };
    ttiom::dense::MoeHook& inner_;
    const ttiom::dense::EagerMode& eager_;
    const Golden* golden_ = nullptr;
    std::set<int> layers_;
    std::map<int, std::vector<std::int32_t>> own_;
    std::map<int, Fed> fed_;
};

class LayersStack {
public:
    // Opens Qwen's stack on FullStack (replay off, an EagerMode installed for its life); prints the open time and
    // the machine state in one line.
    static std::unique_ptr<LayersStack> open(const LayersOptions& = {});
    ~LayersStack();
    LayersStack(const LayersStack&) = delete;
    LayersStack& operator=(const LayersStack&) = delete;

    FullStack& full() { return *full_; }
    ttiom::dense::LayerStack& stack() { return full_->stack(); }
    models::qwen4::Recipe& recipe() { return full_->recipe(); }
    ttiom::dense::EagerMode& eager() { return eager_; }
    PicksHook& picks() { return *picks_; }
    Routed routed() const { return options_.routed; }

    // Session 0 from empty (R 0) or at golden state/{R}: every GDN and QSA layer and the Engram history through the
    // owners' loaders, then a read_point/restore at R (position R), the Engram's hash history seeded with
    // engram.history. The MoeStep's Session reset too.
    void start_at(const Golden&, std::int64_t R);
    // After a prompt's last prefill step: the MoeStep's end_prompt(0), as DeviceBackend does; nothing with zero.
    void end_prompt();

private:
    explicit LayersStack(const LayersOptions&);

    LayersOptions options_;
    std::unique_ptr<TempDir> tmp_;          // the Usage Profile's
    std::unique_ptr<moe::MoeStepKit> kit_;  // destroyed after the stack
    ZeroMoe zero_;
    ttiom::dense::EagerMode eager_;
    std::unique_ptr<PicksHook> picks_;
    std::unique_ptr<FullStack> full_;
};

// A float point's bucket of one schedule (from its state) at a layer, as printed.
struct LayerBucket {
    std::int64_t from_state;
    int layer;
    BucketResult result;
};
// A set point's bucket (router.picks, indexer.topk), reported only.
struct LayerSet {
    std::int64_t from_state;
    int layer;
    std::string point;
    SetResult result;
};
struct PerLayerResult {
    std::vector<LayerBucket> buckets;
    std::vector<LayerSet> sets;
    std::vector<std::string> misses;  // the MISS lines
    WorstTable worst;
};
// One phase of one free schedule, as printed. top1_disagreement is nullopt with no confident position.
struct FreePhase {
    std::int64_t from_state;
    Phase phase;
    std::int64_t positions;  // compared for the mean KL
    double mean_kl, c_mean_kl, h_mean_kl, kl_bound;
    std::int64_t confident, report_confident;
    std::optional<double> top1_disagreement;
    double c_top1_disagreement, top1_bound;
};
struct FreeResult {
    std::vector<FreePhase> phases;
    std::vector<std::string> misses;
    WorstTable worst;
};

// One per-layer Run (each schedule from its state) on Session 0; prints every compared number (report_line) and the
// golden points never emitted, one line per layer. The fed points (`in`; `routed.out` with Routed::zero) are not
// compared.
PerLayerResult per_layer(LayersStack&, const Run&);
// One free Run on Session 0 (free_steps over the ceiling report's first prefill logits position); per phase the mean
// KL over the report's positions (against free_kl_bound, h with Routed::real, else c alone) and the top-1
// disagreement over its confident ones (against chained_bound), printed with c, h, the position count and the
// confident count. With Routed::real a Coded Pack other than kFreeRefPack is a miss.
FreeResult free(LayersStack&, const Run&);

}  // namespace ttiom::test::qwen4
