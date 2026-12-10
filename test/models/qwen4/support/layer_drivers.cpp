// SPDX-License-Identifier: Apache-2.0

#include "layer_drivers.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <utility>

#include "direct_call.hpp"
#include "driver.hpp"
#include "golden_state.hpp"
#include "models/qwen4/dense/kv_io.hpp"
#include "models/qwen4/dense/qsa.hpp"
#include "models/qwen4/dense/qsa_state.hpp"
#include "models/qwen4/dense/recipe.hpp"
#include "models/qwen4/kv_policy.hpp"
#include "moe_stack.hpp"
#include "qsa_picks.hpp"
#include "rope_permutation.hpp"
#include "temp_dir.hpp"
#include "ttiom/host/host_form.hpp"

namespace ttiom::test::qwen4 {

namespace {

namespace q = ttiom::models::qwen4;
using ttiom::dense::Logits;
using ttiom::dense::Step;

std::string_view shape_name(Shape shape) {
    switch (shape) {
        case Shape::Chunk: return "Chunk";
        case Shape::Rows32: return "Rows32";
        case Shape::Score16: return "Score16";
        case Shape::Decode: return "Decode";
    }
    return "?";
}

ttiom::dense::Mode mode_of(Shape shape) {
    switch (shape) {
        case Shape::Score16: return ttiom::dense::Mode::Score;
        case Shape::Decode: return ttiom::dense::Mode::Decode;
        default: return ttiom::dense::Mode::Prefill;
    }
}

Phase phase_of(Shape shape) { return shape == Shape::Decode ? Phase::Decode : Phase::Prefill; }

bool is_qsa(int layer) { return std::find(kQsaLayers.begin(), kQsaLayers.end(), layer) != kQsaLayers.end(); }

// Points whose golden q/k columns are in HF's order: compared with golden RoPE-permuted per head of d (as
// test_qsa_stage.cpp check_permuted).
const std::map<std::string, int, std::less<>> kPermuted = {
    {"qsa.q_normed", 256}, {"qsa.k_normed", 256}, {"qsa.q", 256}, {"indexer.qk", 128}, {"indexer.q_normed", 128}};
constexpr int kRot = 64;

PlanStep plan_step(
    std::span<const std::int32_t> ids, Shape shape, std::int64_t start, std::int64_t rows, Logits logits) {
    if (start < 0 || rows <= 0 || start + rows > static_cast<std::int64_t>(ids.size())) {
        throw std::out_of_range(
            "layer drivers: positions [" + std::to_string(start) + ", " + std::to_string(start + rows) + ") past the " +
            std::to_string(ids.size()) + " ids");
    }
    return {
        .shape = shape,
        .step = Step{
            .mode = mode_of(shape),
            .tokens = ids.subspan(static_cast<std::size_t>(start), static_cast<std::size_t>(rows)),
            .start_pos = start,
            .logits = logits}};
}

std::string fmt(double v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.3e", v);
    return buf;
}

// [first, first + n) of `positions` contiguous and held at the layer, in order: (index, count).
std::vector<std::pair<std::size_t, std::size_t>> held_runs(
    const Golden& g, int layer, std::string_view point, std::span<const std::int64_t> positions) {
    std::vector<std::pair<std::size_t, std::size_t>> out;
    for (std::size_t i = 0; i < positions.size(); ++i) {
        if (!g.holds(layer, point, positions[i], 1)) {
            continue;
        }
        if (!out.empty() && out.back().first + out.back().second == i && positions[i - 1] + 1 == positions[i]) {
            ++out.back().second;
        } else {
            out.emplace_back(i, 1);
        }
    }
    return out;
}

void append(Captured& into, std::span<const std::int64_t> positions, std::span<const float> values, std::int64_t w) {
    into.width = w;
    into.positions.insert(into.positions.end(), positions.begin(), positions.end());
    into.values.insert(into.values.end(), values.begin(), values.end());
}

}  // namespace

// ---- host pieces

std::vector<PlanStep> to_steps(
    std::span<const std::int32_t> ids, std::int64_t n_tokens, const Schedule& schedule, int chunk_tokens) {
    std::vector<PlanStep> out;
    for (const PlannedStep& p : schedule.steps(chunk_tokens)) {
        const Logits logits = p.shape == Shape::Score16              ? Logits::All
                              : p.start + p.rows - 1 >= n_tokens - 1 ? Logits::Last
                                                                     : Logits::None;
        out.push_back(plan_step(ids, p.shape, p.start, p.rows, logits));
    }
    return out;
}

std::vector<PlanStep> free_steps(
    std::span<const std::int32_t> ids,
    std::int64_t n_tokens,
    const Schedule& schedule,
    std::int64_t first_report,
    int chunk_tokens) {
    if (first_report < schedule.from_state || first_report > n_tokens) {
        throw std::invalid_argument(
            "free_steps: first report position " + std::to_string(first_report) + " outside [" +
            std::to_string(schedule.from_state) + ", " + std::to_string(n_tokens) + "]");
    }
    std::vector<PlanStep> out;
    for (std::int64_t p = schedule.from_state; p < first_report; p += chunk_tokens) {
        out.push_back(
            plan_step(ids, Shape::Chunk, p, std::min<std::int64_t>(chunk_tokens, first_report - p), Logits::None));
    }
    for (std::int64_t p = first_report; p < n_tokens; p += 32) {
        out.push_back(plan_step(ids, Shape::Rows32, p, std::min<std::int64_t>(32, n_tokens - p), Logits::All));
    }
    for (const Segment& s : schedule.segments) {
        if (s.shape != Shape::Decode) {
            continue;
        }
        for (std::int64_t p = s.begin; p < s.end; ++p) {
            out.push_back(plan_step(ids, Shape::Decode, p, 1, Logits::Last));
        }
    }
    return out;
}

std::vector<float> golden_pick_weights(std::span<const float> probs_row, std::span<const std::int32_t> picks) {
    std::vector<float> w;
    float sum = 0.0F;
    for (const std::int32_t e : picks) {
        if (e < 0 || static_cast<std::size_t>(e) >= probs_row.size()) {
            throw std::invalid_argument(
                "golden_pick_weights: expert " + std::to_string(e) + " outside a row of " +
                std::to_string(probs_row.size()));
        }
        w.push_back(probs_row[static_cast<std::size_t>(e)]);
        sum += w.back();
    }
    for (float& x : w) {
        x /= sum + 1e-20F;
    }
    return w;
}

std::vector<SetResult> compare_set_buckets(
    const CeilingReport& report,
    const Schedule& schedule,
    int layer,
    const std::string& point,
    const std::vector<SetRow>& rows,
    double tie_tol) {
    std::vector<Shape> order;
    std::map<Shape, std::vector<const SetRow*>> buckets;
    for (const SetRow& r : rows) {
        const Shape s = schedule.shape_at(r.position);
        if (!buckets.contains(s)) {
            order.push_back(s);
        }
        buckets[s].push_back(&r);
    }
    std::vector<SetResult> out;
    for (const Shape shape : order) {
        const std::vector<const SetRow*>& at = buckets[shape];
        const auto n = static_cast<std::int64_t>(at.size());
        std::int64_t k = 1, width = 1;
        for (const SetRow* r : at) {
            k = std::max({k, static_cast<std::int64_t>(r->golden.size()), static_cast<std::int64_t>(r->own.size())});
            width = std::max(width, static_cast<std::int64_t>(r->scores.size()));
        }
        dense::HostTensor<std::int64_t> golden{.shape = {n, k}, .data = {}}, own = golden;
        dense::HostTensor<float> scores{.shape = {n, width}, .data = {}};
        for (const SetRow* r : at) {
            for (const auto& [from, into] : {std::pair{&r->golden, &golden}, std::pair{&r->own, &own}}) {
                into->data.insert(into->data.end(), from->begin(), from->end());
                into->data.resize(into->data.size() + static_cast<std::size_t>(k) - from->size(), -1);
            }
            scores.data.insert(scores.data.end(), r->scores.begin(), r->scores.end());
            scores.data.resize(
                scores.data.size() + static_cast<std::size_t>(width) - r->scores.size(),
                -std::numeric_limits<float>::infinity());
        }
        const dense::SetStats stats = dense::compare_topk_sets(golden, own, scores, tie_tol).stats();
        const Phase phase = phase_of(shape);
        const double fraction = static_cast<double>(stats.untied) / static_cast<double>(stats.rows);
        std::string line = report.set() + " L" + std::to_string(layer) + " own " + point + " " +
                           std::string(shape_name(shape)) + " (" + std::to_string(stats.rows) + " rows): unequal " +
                           std::to_string(stats.unequal) + " untied " + std::to_string(stats.untied) + " fraction " +
                           std::to_string(fraction) + " gap " + std::to_string(stats.gap);
        double bound = std::numeric_limits<double>::quiet_NaN();
        try {
            const auto c = phase == Phase::Prefill ? report.sets(Mode::PerLayer, std::nullopt, layer, point)
                                                   : report.sets_decode_max(Mode::PerLayer, layer, point);
            line += c ? " | ceiling untied " + std::to_string(c->untied) + " of " + std::to_string(c->rows)
                      : std::string(" | ceiling —");
            bound = untied_bound(report, phase, layer, point);
        } catch (const std::runtime_error& e) {
            line += " [" + std::string(e.what()) + "]";
        }
        line += " | bound " + std::to_string(bound);
        out.push_back(SetResult{
            .shape = shape, .phase = phase, .stats = stats, .fraction = fraction, .bound = bound, .line = line});
    }
    return out;
}

// ---- the free KL's host reference

namespace {

struct FreeRef {
    std::string_view set;
    Phase phase;
    double c, h;
};
// FREE-KL-GAP findings.md § Host reference: h is Hmix, free_mxfp4_ref.py --quant device on the decoded kFreeRefPack;
// c is the ceiling report's free mean KL it was measured beside (R0, --quant none on the original checkpoint, equal).
constexpr FreeRef kFreeRefs[] = {
    {"s1", Phase::Prefill, 0.16559826272005362, 0.4573048682352831},
    {"s1", Phase::Decode, 0.15301463360292353, 0.1602321698888523},
    {"l1", Phase::Prefill, 0.5967668569529209, 0.779647361955694},
    {"l1", Phase::Decode, 0.4183915071644124, 0.7403567596554312},
};

const FreeRef& free_ref(std::string_view set, Phase phase) {
    for (const FreeRef& r : kFreeRefs) {
        if (r.set == set && r.phase == phase) {
            return r;
        }
    }
    throw std::runtime_error(
        "free KL: no host reference h for " + std::string(set) + " " + std::string(name(phase)) +
        " (rerun test/models/qwen4/free_mxfp4_ref.py, FREE-KL-GAP findings.md)");
}

}  // namespace

double free_ref_kl(std::string_view set, Phase phase) { return free_ref(set, phase).h; }

std::optional<std::string> free_ref_c_miss(std::string_view set, Phase phase, double c) {
    const FreeRef& r = free_ref(set, phase);
    if (std::abs(c - r.c) <= 1e-9 * r.c) {
        return std::nullopt;
    }
    char got[64];
    std::snprintf(got, sizeof got, "%.17g, the host reference h was measured beside c %.17g", c, r.c);
    return "free KL: " + std::string(set) + " " + std::string(name(phase)) + "'s ceiling c is " + got +
           " (a regenerated golden set or ceiling report): rerun test/models/qwen4/free_mxfp4_ref.py";
}

std::optional<std::string> free_ref_pack_miss(std::string_view quant) {
    if (quant == kFreeRefPack) {
        return std::nullopt;
    }
    return "free KL: the Coded Pack's ttiom-coded.quant is \"" + std::string(quant) +
           "\", the host reference h is of \"" + kFreeRefPack +
           "\": rerun test/models/qwen4/free_mxfp4_ref.py on its decoded checkpoint";
}

void WorstTable::add(const std::string& kind, double number, double bound, const std::string& where) {
    const double ratio = number / bound;
    const auto it = worst_.find(kind);
    if (it == worst_.end() || std::isnan(ratio) || (!std::isnan(it->second.ratio) && ratio > it->second.ratio)) {
        worst_[kind] = {.ratio = ratio, .number = number, .bound = bound, .where = where};
    }
}

void WorstTable::merge(const WorstTable& other) {
    for (const auto& [kind, e] : other.worst_) {
        add(kind, e.number, e.bound, e.where);
    }
}

std::string WorstTable::str() const {
    std::string out;
    for (const auto& [kind, e] : worst_) {
        char buf[96];
        std::snprintf(buf, sizeof buf, ": ratio %.3f (%.3e / bound %.3e) at ", e.ratio, e.number, e.bound);
        out += kind + buf + e.where + "\n";
    }
    return out;
}

// ---- PicksHook

PicksHook::PicksHook(ttiom::dense::MoeHook& inner, const ttiom::dense::EagerMode& eager) :
    inner_(inner), eager_(eager) {}

void PicksHook::feed(const Golden* golden, std::set<int> layers) {
    golden_ = golden;
    layers_ = std::move(layers);
}

const std::vector<std::int32_t>& PicksHook::own(int layer) const {
    static const std::vector<std::int32_t> none;
    const auto it = own_.find(layer);
    return it == own_.end() ? none : it->second;
}

void PicksHook::prepare(const ttiom::dense::Context& ctx) { inner_.prepare(ctx); }

void PicksHook::begin(const ttiom::dense::Step& step) {
    own_.clear();
    fed_.clear();
    inner_.begin(step);
}

void PicksHook::end(const ttiom::dense::Step& step) { inner_.end(step); }

void PicksHook::route(const ttiom::dense::MoeInput& in) {
    if (golden_ == nullptr || !layers_.contains(in.layer)) {
        inner_.route(in);
        return;
    }
    // The weights index the step's router.probs by the chunk's rows, and golden's rows by contiguous positions: a
    // Prefill Sweep chunk or a step with explicit positions would feed the wrong rows.
    if (in.chunks != 1 || !in.step.positions.empty()) {
        throw std::logic_error(
            "PicksHook: layer " + std::to_string(in.layer) + " fed in a Prefill Sweep chunk or a positions step");
    }
    own_[in.layer].assign(in.picks.begin(), in.picks.end());
    const std::int64_t first = in.step.start_pos + in.first_row;
    if (!golden_->holds(in.layer, "router.picks", first, in.rows)) {
        inner_.route(in);
        return;
    }
    const std::span<const float> probs = eager_.probed("router.probs", in.layer);
    const std::size_t width = probs.size() / static_cast<std::size_t>(in.rows);
    const HostTensor<std::int64_t> g = golden_->index_rows(in.layer, "router.picks", first, in.rows);
    Fed f;
    f.picks.assign(g.data.begin(), g.data.end());
    const auto k = static_cast<std::size_t>(in.k);
    if (f.picks.size() != static_cast<std::size_t>(in.rows) * k) {
        throw std::logic_error("PicksHook: golden router.picks rows are not k " + std::to_string(in.k) + " wide");
    }
    for (std::size_t r = 0; r < static_cast<std::size_t>(in.rows); ++r) {
        const std::vector<float> w =
            golden_pick_weights(probs.subspan(r * width, width), std::span(f.picks).subspan(r * k, k));
        f.weights.insert(f.weights.end(), w.begin(), w.end());
    }
    const Fed& kept = fed_[in.layer] = std::move(f);
    ttiom::dense::MoeInput with = in;
    with.picks = kept.picks;
    with.weights = kept.weights;
    inner_.route(with);
}

void PicksHook::hot(const ttiom::dense::MoeDeviceInput& in) { inner_.hot(in); }

void PicksHook::cold(const ttiom::dense::MoeInput& in) {
    const auto it = fed_.find(in.layer);
    if (it == fed_.end()) {
        inner_.cold(in);
        return;
    }
    ttiom::dense::MoeInput with = in;
    with.picks = it->second.picks;
    with.weights = it->second.weights;
    inner_.cold(with);
}

void PicksHook::cold_sum(const ttiom::dense::MoeInput& in) { inner_.cold_sum(in); }

void PicksHook::combine(const ttiom::dense::MoeDeviceInput& in, ttnn::Tensor& out) { inner_.combine(in, out); }

// ---- LayersStack

std::unique_ptr<LayersStack> LayersStack::open(const LayersOptions& o) {
    return std::unique_ptr<LayersStack>(new LayersStack(o));
}

LayersStack::LayersStack(const LayersOptions& o) : options_(o) {
    const auto t0 = std::chrono::steady_clock::now();
    FullStackOptions fo{.fp32 = o.fp32, .kv_format = o.kv_format, .replay = false};
    fo.moe = [this](const ModelDir& dir) -> ttiom::dense::MoeHook& {
        ttiom::dense::MoeHook* inner = &zero_;
        if (options_.routed == Routed::real) {
            // GR's shape().moe from a host-only Recipe (no load), as test_moe_all_hot.cpp.
            const ttiom::moe::MoeShape shape = q::Recipe(dir, ttiom::dense::Config{}, q::Precision{}).shape().moe;
            tmp_ = std::make_unique<TempDir>();
            moe::MoeStepOptions mo;
            mo.placement.profile.shipped =
                moe::write_uniform_profile(tmp_->path("LAYERS-uniform.profile"), shape.layers, shape.experts, shape.k);
            kit_ = moe::kit_or_skip(dir, {.shape = shape, .kind = ttiom::host::FormKind::mxfp4}, mo);
            inner = &kit_->step();
        }
        picks_ = std::make_unique<PicksHook>(*inner, eager_);
        return *picks_;
    };
    full_ = std::make_unique<FullStack>(fo);
    ttiom::dense::testing::set_eager(full_->stack(), &eager_);
    double load = 0;
    if (kit_) {
        const auto t1 = std::chrono::steady_clock::now();
        kit_->step().load_initial_experts(true);
        load = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "qwen4 layers stack: fp32 " << (o.fp32 ? "\"" + *o.fp32 + "\"" : std::string("default")) << " ("
              << recipe().precision().str() << "), kv_format " << (o.kv_format ? *o.kv_format : std::string("default"))
              << " (format " << recipe().session_state().kv_io().format() << "), routed "
              << (o.routed == Routed::real ? "real (MXFP4 MoeStep, initial load " + std::to_string(load) + " s)"
                                           : std::string("zero"))
              << ", open " << s << " s; " << machine_state() << std::endl;
}

LayersStack::~LayersStack() {
    if (full_) {
        ttiom::dense::testing::set_eager(full_->stack(), nullptr);
    }
    full_.reset();
    picks_.reset();
    kit_.reset();
}

void LayersStack::start_at(const Golden& g, std::int64_t R) {
    full_->reset(0);
    if (kit_) {
        kit_->step().reset(0);
    }
    if (R == 0) {
        return;
    }
    std::vector<int> gdn, qsa;
    for (int L = 0; L < kLayers; ++L) {
        (is_qsa(L) ? qsa : gdn).push_back(L);
    }
    q::SessionState& st = recipe().session_state();
    load_golden_state(st, recipe().args(), g, R, 0, gdn, qsa, true);
    // Qwen's point is the whole non-row state, so the round trip rewrites the same bytes and sets the position to R.
    std::vector<std::byte> point(q::Qwen4KvPolicy(st.kv_io().format()).point_bytes(R));
    stack().read_point(0, R, point, 0);
    stack().restore(0, R, point, 0);
    const HostTensor<std::int64_t> history = g.state_index(R, kEngramLayer, "engram.history");
    const std::vector<std::int32_t> tail(history.data.begin(), history.data.end());
    full_->engram().seed(0, R, tail);
}

void LayersStack::end_prompt() {
    if (kit_) {
        kit_->step().end_prompt(0);
    }
}

// ---- per-layer

namespace {

// The width of a float point's golden rows at a layer (the first position held), nullopt for an index point or one
// the set holds nowhere.
class Widths {
public:
    explicit Widths(const Golden& g) : g_(g) {}
    std::optional<std::int64_t> at(int layer, const std::string& point) {
        const auto key = std::pair{layer, point};
        if (const auto it = cache_.find(key); it != cache_.end()) {
            return it->second;
        }
        std::optional<std::int64_t> w;
        for (std::int64_t p = 0; p < g_.end() && !w; ++p) {
            if (g_.holds(layer, point, p, 1)) {
                try {
                    w = g_.rows(layer, point, p, 1).row_size();
                } catch (const std::runtime_error&) {
                    g_.index_rows(layer, point, p, 1);  // a real read error rethrows here
                    break;                              // an I32 / I64 point
                }
            }
        }
        return cache_.emplace(key, w).first->second;
    }

private:
    const Golden& g_;
    std::map<std::pair<int, std::string>, std::optional<std::int64_t>> cache_;
};

std::string where(const Golden& g, int layer, Shape s) {
    return g.set() + " L" + std::to_string(layer) + " " + std::string(shape_name(s));
}

}  // namespace

PerLayerResult per_layer(LayersStack& ls, const Run& run) {
    if (run.mode != Mode::PerLayer) {
        throw std::invalid_argument("per_layer: a free Run");
    }
    PerLayerResult res;
    const Golden g = Golden::open(run.set);
    const CeilingReport report = CeilingReport::open(run.set);
    ttiom::dense::EagerMode& m = ls.eager();
    const std::int64_t S = dynamic_cast<q::QsaState&>(*ls.recipe().session_state().qsa).S();
    const int chunk = ls.full().config().chunk_tokens;
    Widths widths(g);
    std::map<int, std::vector<std::string>> points;
    for (const int L : run.layers) {
        std::set<std::string> all;
        for (const bool decode : {false, true}) {
            for (const std::string& p : g.points(L, decode)) {
                all.insert(p);
            }
        }
        points[L].assign(all.begin(), all.end());
    }
    std::map<int, std::set<std::string>> emitted;
    const auto miss = [&](const std::string& line) {
        std::cout << line << "\n";
        res.misses.push_back(line);
    };
    for (const Schedule& s : run.schedules) {
        const auto t0 = std::chrono::steady_clock::now();
        ls.start_at(g, s.from_state);
        ls.picks().feed(&g, {run.layers.begin(), run.layers.end()});
        const std::vector<PlanStep> steps = to_steps(g.tokens(), g.n_tokens(), s, chunk);
        std::map<std::pair<int, std::string>, Captured> got;
        std::map<int, std::vector<SetRow>> router_rows, topk_rows;
        std::set<int> own_only;  // QSA layers run on their own picks somewhere (no golden indexer.topk)
        bool prompt_ended = false;
        for (const PlanStep& ps : steps) {
            const Step& step = ps.step;
            if (ps.shape == Shape::Decode && !prompt_ended) {
                ls.end_prompt();
                prompt_ended = true;
            }
            const auto rows = static_cast<std::int64_t>(step.tokens.size());
            const std::int64_t first = step.start_pos;
            std::vector<std::int64_t> positions(static_cast<std::size_t>(rows));
            std::iota(positions.begin(), positions.end(), first);
            m.clear();
            for (const int L : run.layers) {
                for (const std::string& p : points[L]) {
                    m.probe(p, L);
                }
                m.probe("router.probs", L);
                m.override("in", L, g.rows(L, "in", first, rows).data);
                if (ls.routed() == Routed::zero) {
                    m.override("routed.out", L, g.rows(L, "routed.out", first, rows).data);
                }
                if (is_qsa(L)) {
                    m.probe(q::kQsaOwnPicks, L);
                    m.probe(q::kQsaOwnScores, L);
                    if (g.holds(L, "indexer.topk", first, rows)) {
                        m.override(q::kQsaOwnPicks, L, golden_picks(g, L, positions, {}, S));
                    } else {
                        own_only.insert(L);
                    }
                }
            }
            ls.stack().run(step);
            for (const int L : run.layers) {
                for (const std::string& p : points[L]) {
                    std::span<const float> v;
                    try {
                        v = m.probed(p, L);
                    } catch (const std::out_of_range&) {
                        continue;
                    }
                    emitted[L].insert(p);
                    const std::optional<std::int64_t> w = widths.at(L, p);
                    if (p == "in" || (p == "routed.out" && ls.routed() == Routed::zero) || !w) {
                        continue;  // fed, or not a float point
                    }
                    const auto n = static_cast<std::int64_t>(v.size()) / *w;
                    if (static_cast<std::int64_t>(v.size()) % *w != 0 || (n != rows && n != 1)) {
                        miss(
                            g.set() + " L" + std::to_string(L) + " " + p + ": " + std::to_string(v.size()) +
                            " values at the step at " + std::to_string(first) + ", neither its " +
                            std::to_string(rows) + " rows nor 1 of golden's width " + std::to_string(*w) + "  MISS");
                        continue;
                    }
                    append(got[{L, p}], n == 1 ? std::span(positions).last(1) : std::span(positions), v, *w);
                }
                // The own router.picks, scored on the step's router.probs (ties exact).
                const std::vector<std::int32_t>& own = ls.picks().own(L);
                const std::span<const float> probs = m.probed("router.probs", L);
                if (own.empty() || probs.size() % static_cast<std::size_t>(rows) != 0) {
                    miss(
                        g.set() + " L" + std::to_string(L) + ": no own router picks or probs at the step at " +
                        std::to_string(first) + "  MISS");
                } else {
                    const std::size_t k = own.size() / static_cast<std::size_t>(rows),
                                      pw = probs.size() / static_cast<std::size_t>(rows);
                    for (std::size_t r = 0; r < static_cast<std::size_t>(rows); ++r) {
                        if (!g.holds(L, "router.picks", positions[r], 1)) {
                            continue;
                        }
                        const HostTensor<std::int64_t> gp = g.index_rows(L, "router.picks", positions[r], 1);
                        router_rows[L].push_back(SetRow{
                            .position = positions[r],
                            .golden = gp.data,
                            .own =
                                {own.begin() + static_cast<std::ptrdiff_t>(r * k),
                                 own.begin() + static_cast<std::ptrdiff_t>((r + 1) * k)},
                            .scores = {
                                probs.begin() + static_cast<std::ptrdiff_t>(r * pw),
                                probs.begin() + static_cast<std::ptrdiff_t>((r + 1) * pw)}});
                    }
                }
                // The own indexer.topk where golden holds it, scored on indexer.own_scores (ties within kTieTol).
                if (is_qsa(L) && g.holds(L, "indexer.topk", first, rows)) {
                    const std::span<const std::int32_t> picks = m.probed_indices(q::kQsaOwnPicks, L);
                    const std::span<const float> scores = m.probed(q::kQsaOwnScores, L);
                    const std::size_t sw = scores.size() / static_cast<std::size_t>(rows);
                    for (std::size_t r = 0; r < static_cast<std::size_t>(rows); ++r) {
                        const std::int64_t visible = (positions[r] + 1) / kBlock;
                        if (static_cast<std::int64_t>(sw) < visible) {
                            throw std::logic_error("per_layer: indexer.own_scores narrower than the visible blocks");
                        }
                        const std::vector<std::int32_t> gb =
                            golden_block_picks(g.index_rows(L, "indexer.topk", positions[r], 1).data, 0);
                        SetRow row{.position = positions[r], .golden = {gb.begin(), gb.end()}, .own = {}, .scores = {}};
                        const auto at = picks.begin() + static_cast<std::ptrdiff_t>(r * kQsaPicks);
                        row.own.assign(at, at + kQsaPicks);
                        const auto sc = scores.begin() + static_cast<std::ptrdiff_t>(r * sw);
                        row.scores.assign(sc, sc + visible);
                        topk_rows[L].push_back(std::move(row));
                    }
                }
            }
        }
        m.clear();
        // Compare per layer and point on the positions the set holds.
        for (const auto& [key, all] : got) {
            const auto& [L, p] = key;
            const auto w = static_cast<std::size_t>(all.width);
            Captured dev{.positions = {}, .values = {}, .width = all.width}, want = dev;
            const auto permuted = kPermuted.find(p);
            for (const auto& [i, n] : held_runs(g, L, p, all.positions)) {
                const auto from = all.values.begin() + static_cast<std::ptrdiff_t>(i * w);
                dev.positions.insert(
                    dev.positions.end(),
                    all.positions.begin() + static_cast<std::ptrdiff_t>(i),
                    all.positions.begin() + static_cast<std::ptrdiff_t>(i + n));
                dev.values.insert(dev.values.end(), from, from + static_cast<std::ptrdiff_t>(n * w));
                HostTensor<float> gr = g.rows(L, p, all.positions[i], static_cast<std::int64_t>(n));
                if (permuted != kPermuted.end()) {
                    for (std::size_t r = 0; r < n; ++r) {
                        permute_rows(std::span(gr.data).subspan(r * w, w), permuted->second, kRot);
                    }
                }
                want.values.insert(want.values.end(), gr.data.begin(), gr.data.end());
            }
            want.positions = dev.positions;
            if (dev.positions.empty()) {
                continue;
            }
            for (const BucketResult& b : compare_buckets(report, s, L, p, dev, want)) {
                std::cout << b.line << (permuted != kPermuted.end() ? " (golden permuted)" : "") << "\n";
                res.buckets.push_back(LayerBucket{.from_state = s.from_state, .layer = L, .result = b});
                if (b.miss) {
                    res.misses.push_back(b.line);
                }
                if (b.bound) {
                    res.worst.add(
                        p == "out" || p == "mid" ? WorstTable::kOutMid : WorstTable::kOther,
                        b.metrics.rel_l2,
                        *b.bound,
                        where(g, L, b.shape) + " " + p);
                }
            }
        }
        for (const auto& [rows_of, point, tol] :
             {std::tuple{&router_rows, std::string("router.picks"), 0.0},
              std::tuple{&topk_rows, std::string("indexer.topk"), dense::kTieTol}}) {
            for (const auto& [L, rows] : *rows_of) {
                // The own router.picks and indexer.topk untied fractions are reported only on whole-stack per-layer
                // runs (user, LAYERS round 1 Q1 a and round 3 Q2 a): the stages see the device's own inputs, so
                // near-ties of their scores flip; golden picks still feed what follows, and the stage tests bound the
                // picks on golden input.
                for (const SetResult& r : compare_set_buckets(report, s, L, point, rows, tol)) {
                    std::cout << r.line << " (reported only; gap: the largest relative score gap of a flipped pick)\n";
                    res.sets.push_back(LayerSet{.from_state = s.from_state, .layer = L, .point = point, .result = r});
                    res.worst.add(
                        point == "router.picks" ? WorstTable::kUntiedRouter : WorstTable::kUntiedTopk,
                        r.fraction,
                        r.bound,
                        where(g, L, r.shape) + " " + point);
                }
            }
        }
        for (const int L : own_only) {
            std::cout << g.set() << " L" << L << ": QSA ran on its own picks at the steps where golden holds no "
                      << "indexer.topk (not compared there)\n";
        }
        std::cout << g.set() << " per-layer from " << s.from_state << " (" << shape_name(s.segments.front().shape)
                  << " first): " << steps.size() << " steps, "
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << " s\n";
    }
    for (const int L : run.layers) {
        std::string never;
        for (const std::string& p : points[L]) {
            if (!emitted[L].contains(p)) {
                never += " " + p;
            }
        }
        std::cout << g.set() << " L" << L << " golden points never emitted:" << (never.empty() ? " none" : never)
                  << "\n";
    }
    std::cout << std::flush;
    return res;
}

// ---- free

FreeResult free(LayersStack& ls, const Run& run) {
    if (run.mode != Mode::Free) {
        throw std::invalid_argument("free: a per-layer Run");
    }
    FreeResult res;
    const Golden g = Golden::open(run.set);
    const CeilingReport report = CeilingReport::open(run.set);
    const auto vocab = static_cast<std::size_t>(kVocab);
    const std::optional<CeilingLogits> prefill = report.logits(Mode::Free, Phase::Prefill);
    if (!prefill || prefill->positions.empty()) {
        throw std::runtime_error("free: " + g.set() + "'s ceiling report has no free prefill logits");
    }
    const std::int64_t first_report = *std::min_element(prefill->positions.begin(), prefill->positions.end());
    // The mean KL's host reference h is of one Coded Pack; with Routed Experts zeroed there is none (c alone).
    const bool real = ls.routed() == Routed::real;
    if (real) {
        if (const std::optional<std::string> miss =
                free_ref_pack_miss(ls.full().dir().coded_pack().metadata().get<std::string>("ttiom-coded.quant"))) {
            const std::string line = *miss + "  MISS";
            std::cout << line << "\n";
            res.misses.push_back(line);
        }
    }
    for (const Schedule& s : run.schedules) {
        const auto t0 = std::chrono::steady_clock::now();
        ls.start_at(g, s.from_state);
        ls.picks().feed(nullptr, {});
        ls.eager().clear();
        const std::vector<PlanStep> steps =
            free_steps(g.tokens(), g.n_tokens(), s, first_report, ls.full().config().chunk_tokens);
        std::map<std::int64_t, std::vector<float>> logits;  // by position
        bool prompt_ended = false;
        for (const PlanStep& ps : steps) {
            if (ps.shape == Shape::Decode && !prompt_ended) {
                ls.end_prompt();
                prompt_ended = true;
            }
            ls.stack().run(ps.step);
            const auto rows = static_cast<std::int64_t>(ps.step.tokens.size());
            if (ps.step.logits == Logits::None) {
                continue;
            }
            const std::span<const float> l = ls.stack().logits();
            const std::int64_t n = ps.step.logits == Logits::All ? rows : 1;
            if (l.size() != static_cast<std::size_t>(n) * vocab) {
                throw std::logic_error(
                    "free: logits() gave " + std::to_string(l.size()) + " values for " + std::to_string(n) + " rows");
            }
            for (std::int64_t r = 0; r < n; ++r) {
                const std::int64_t p = ps.step.start_pos + (n == 1 ? rows - 1 : r);
                const auto at = l.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(r) * vocab);
                logits[p].assign(at, at + static_cast<std::ptrdiff_t>(vocab));
            }
        }
        if (!prompt_ended) {
            ls.end_prompt();
        }
        for (const Phase phase : {Phase::Prefill, Phase::Decode}) {
            const std::optional<CeilingLogits> c = report.logits(Mode::Free, phase);
            const std::string what = g.set() + " free " + std::string(name(phase));
            if (!c) {
                std::cout << what << ": no ceiling logits entry (not compared)\n";
                continue;
            }
            const ChainedBound bound = chained_bound(*c);
            std::vector<float> dev, want, dev_top, want_top;
            for (const std::int64_t p : c->positions) {
                const auto it = logits.find(p);
                if (it == logits.end()) {
                    const std::string line = what + ": no device logits at position " + std::to_string(p) + "  MISS";
                    std::cout << line << "\n";
                    res.misses.push_back(line);
                    continue;
                }
                const HostTensor<float> w = g.rows(kTop, "logits", p, 1);
                dev.insert(dev.end(), it->second.begin(), it->second.end());
                want.insert(want.end(), w.data.begin(), w.data.end());
                if (std::find(bound.top1_positions.begin(), bound.top1_positions.end(), p) !=
                    bound.top1_positions.end()) {
                    dev_top.insert(dev_top.end(), it->second.begin(), it->second.end());
                    want_top.insert(want_top.end(), w.data.begin(), w.data.end());
                }
            }
            if (dev.empty()) {
                continue;
            }
            const std::vector<double> kl = dense::kl_full_vocab(want, dev, kVocab);
            const double mean_kl = std::accumulate(kl.begin(), kl.end(), 0.0) / static_cast<double>(kl.size());
            // c has no MXFP4 Routed Experts: with real ones the bound takes h, the same pack's host reference.
            const double h = real ? free_ref_kl(g.set(), phase) : 0.0;
            if (real) {
                if (const std::optional<std::string> miss = free_ref_c_miss(g.set(), phase, c->mean_kl)) {
                    const std::string line = *miss + "  MISS";
                    std::cout << line << "\n";
                    res.misses.push_back(line);
                }
            }
            const double kl_bound = free_kl_bound(c->mean_kl, h);
            const bool kl_miss = !(mean_kl <= kl_bound);
            std::string line = what + " mean KL over " + std::to_string(kl.size()) + " positions: " + fmt(mean_kl) +
                               " | ceiling " + fmt(c->mean_kl) + (real ? " | host MXFP4 " + fmt(h) : std::string()) +
                               " | bound " + fmt(kl_bound) + (kl_miss ? "  MISS" : "");
            std::cout << line << "\n";
            if (kl_miss) {
                res.misses.push_back(line);
            }
            res.worst.add(WorstTable::kFreeKl, mean_kl, kl_bound, what);
            FreePhase& fp = res.phases.emplace_back(FreePhase{
                .from_state = s.from_state,
                .phase = phase,
                .positions = static_cast<std::int64_t>(kl.size()),
                .mean_kl = mean_kl,
                .c_mean_kl = c->mean_kl,
                .h_mean_kl = h,
                .kl_bound = kl_bound,
                .confident = static_cast<std::int64_t>(dev_top.size() / vocab),
                .report_confident = c->confident,
                .top1_disagreement = std::nullopt,
                .c_top1_disagreement = 1 - c->confident_top1,
                .top1_bound = bound.top1_disagreement});
            if (dev_top.empty()) {
                std::cout << what << " top-1: no confident position (report confident " << c->confident
                          << "), not checked\n";
                continue;
            }
            const double dis = 1 - dense::top1_agreement(want_top, dev_top, kVocab);
            fp.top1_disagreement = dis;
            const bool top_miss = !(dis <= bound.top1_disagreement);
            line = what + " top-1 disagreement on " + std::to_string(dev_top.size() / vocab) +
                   " confident positions (report confident " + std::to_string(c->confident) + "): " + fmt(dis) +
                   " | ceiling " + fmt(1 - c->confident_top1) + " | bound " + fmt(bound.top1_disagreement) +
                   (top_miss ? "  MISS" : "");
            std::cout << line << "\n";
            if (top_miss) {
                res.misses.push_back(line);
            }
            res.worst.add(WorstTable::kFreeTop1, dis, bound.top1_disagreement, what);
        }
        std::cout << g.set() << " free: " << steps.size() << " steps, "
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << " s\n"
                  << std::flush;
    }
    return res;
}

}  // namespace ttiom::test::qwen4
