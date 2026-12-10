// SPDX-License-Identifier: Apache-2.0

#include "driver.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/tensor_helpers.hpp"
#include "device_fixture.hpp"
#include "models/qwen4/dense/testing.hpp"
#include "models/qwen4/model.hpp"
#include "test_paths.hpp"

namespace ttiom::test::qwen4 {

namespace {

using ttiom::test::dense::before_device_close;
using ttiom::test::dense::device;

constexpr std::string_view kBf16 = "bf16";
constexpr std::string_view kMixed = "bf16+fp32:";

std::string fixture_key(const FixtureOptions& o, const q::Precision& p) {
    std::string key = p.str() + (o.top ? "|top|" : "|") + (o.engram ? "engram|" : "") + "sessions " +
                      std::to_string(o.sessions) + "|C " + std::to_string(o.context_length) + "|" + o.kv_format + "|";
    for (const int l : o.layers) {
        key += std::to_string(l) + ",";
    }
    return key;
}

ttiom::dense::Mode mode_of(Shape shape) {
    switch (shape) {
        case Shape::Score16: return ttiom::dense::Mode::Score;
        case Shape::Decode: return ttiom::dense::Mode::Decode;
        default: return ttiom::dense::Mode::Prefill;
    }
}

std::string_view shape_name(Shape shape) {
    switch (shape) {
        case Shape::Chunk: return "Chunk";
        case Shape::Rows32: return "Rows32";
        case Shape::Score16: return "Score16";
        case Shape::Decode: return "Decode";
    }
    return "?";
}

void finish(const ttnn::Tensor& t) { tt::tt_metal::distributed::Finish(t.device()->mesh_command_queue(0)); }

void append(Captured& into, std::span<const std::int64_t> positions, std::span<const float> values) {
    const std::size_t n = positions.size();
    if (n == 0 || values.size() % n != 0) {
        throw std::logic_error(
            "driver: " + std::to_string(values.size()) + " values of " + std::to_string(n) + " rows");
    }
    const auto width = static_cast<std::int64_t>(values.size() / n);
    if (into.width != 0 && into.width != width) {
        throw std::logic_error("driver: a point's width changed within a run");
    }
    into.width = width;
    into.positions.insert(into.positions.end(), positions.begin(), positions.end());
    into.values.insert(into.values.end(), values.begin(), values.end());
}

// [first, first + n) of `positions` contiguous and held, in order: (index, count).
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

class GoldenMoe final : public ttiom::dense::MoeHook {
public:
    explicit GoldenMoe(Driver& d) : d_(d) {}
    void route(const ttiom::dense::MoeInput&) override {}
    void hot(const ttiom::dense::MoeDeviceInput&) override {}
    void cold(const ttiom::dense::MoeInput&) override {}
    void combine(const ttiom::dense::MoeDeviceInput& in, ttnn::Tensor& out) override {
        const StepContext& c = d_.current();
        c.write(out, c.golden_at(in.layer, "routed.out"));
    }

private:
    Driver& d_;
};

// The hook every ShapeRun binds: Driver::moe_hook when set at the call, else the golden one.
class SwitchMoe final : public ttiom::dense::MoeHook {
public:
    SwitchMoe(ttiom::dense::MoeHook* const& chosen, ttiom::dense::MoeHook& fallback) :
        chosen_(chosen), fallback_(fallback) {}
    void route(const ttiom::dense::MoeInput& in) override { at().route(in); }
    void hot(const ttiom::dense::MoeDeviceInput& in) override { at().hot(in); }
    void cold(const ttiom::dense::MoeInput& in) override { at().cold(in); }
    void cold_sum(const ttiom::dense::MoeInput& in) override { at().cold_sum(in); }
    void combine(const ttiom::dense::MoeDeviceInput& in, ttnn::Tensor& out) override { at().combine(in, out); }

private:
    ttiom::dense::MoeHook& at() const { return chosen_ != nullptr ? *chosen_ : fallback_; }
    ttiom::dense::MoeHook* const& chosen_;
    ttiom::dense::MoeHook& fallback_;
};

class GoldenStage final : public q::Stage {
public:
    GoldenStage(Driver& d, std::string point, ttnn::Tensor& out, const ttiom::dense::PointMap* map) :
        d_(d), point_(std::move(point)), out_(out), map_(map) {}
    void run(int layer) override {
        const StepContext& c = d_.current();
        c.write(out_, c.golden_at(layer, point_), map_);
    }

private:
    Driver& d_;
    std::string point_;
    ttnn::Tensor& out_;
    const ttiom::dense::PointMap* map_;
};

class NoopStage final : public q::Stage {
public:
    void run(int) override {}
};

class NoopRouter final : public ttiom::dense::RouterStage {
public:
    void run(int) override {}
    void pick(
        int,
        std::span<const float>,
        int,
        std::span<std::int32_t>,
        std::span<float>,
        std::span<std::int32_t>,
        std::span<float>) override {}
};

class NoopEngram final : public q::EngramStage {
public:
    void run(int, const ttnn::Tensor&) override {}
};

}  // namespace

q::Precision ceiling_precision(std::string_view spec) {
    if (spec == kBf16) {
        return q::Precision{};
    }
    if (spec.starts_with(kMixed)) {
        return q::Precision::parse(spec.substr(kMixed.size()));
    }
    throw std::invalid_argument("ceiling_precision: " + std::string(spec) + " is neither bf16 nor bf16+fp32:<parts>");
}

q::Precision ceiling_precision(const CeilingReport& report) { return ceiling_precision(report.spec()); }

const ttiom::dense::PointMap* post_map() {
    static const ttiom::dense::PointMap map{
        .golden_width = kHc, .to_golden = {}, .from_golden = {}, .column_pitch = ttiom::dense::kColumnPitch};
    return &map;
}

// ---- Fixture

Fixture::Fixture(const FixtureOptions& o) {
    const q::Precision precision = o.precision ? *o.precision : ceiling_precision(CeilingReport::open("s1"));
    dir_ = std::make_unique<ModelDir>(
        ModelDir::open(ttiom::test::require_path("TTIOM_QWEN4_MODEL_DIR"), q::model().files()));
    config_.chunk_tokens = kChunkR;
    config_.sessions = o.sessions;
    config_.context_length = o.context_length;
    if (!o.kv_format.empty()) {
        config_.model_keys.emplace("qwen4.kv_format", o.kv_format);
    }
    recipe_ =
        std::make_unique<q::Recipe>(*dir_, config_, precision, q::RecipeOptions{.layers = o.layers, .top = o.top});
    const ttiom::dense::Context ctx{
        .device = device(),
        .model_dir = *dir_,
        .decode_rows = kDecodeR,
        .chunk_tokens = kChunkR,
        .upload = {},
        .upload_sharded = {},
        .engram_layers = o.engram ? recipe_->engram_layers() : std::vector<int>{}};
    recipe_->load(ctx, load_report_);
    engram_layers_ = recipe_->engram_layers();
}

Fixture::~Fixture() = default;

Fixture& Fixture::get(const FixtureOptions& o) {
    using Map = std::map<std::string, std::unique_ptr<Fixture>>;
    static Map* fixtures = [] {
        auto* m = new Map;
        before_device_close([m] { delete m; });
        return m;
    }();
    const q::Precision precision = o.precision ? *o.precision : ceiling_precision(CeilingReport::open("s1"));
    const std::string key = fixture_key(o, precision);
    auto it = fixtures->find(key);
    if (it == fixtures->end()) {
        FixtureOptions with = o;
        with.precision = precision;
        it = fixtures->emplace(key, std::unique_ptr<Fixture>(new Fixture(with))).first;
    }
    return *it->second;
}

const ttiom::dense::EmbeddingTable& Fixture::embedding() {
    if (!embedding_) {
        embedding_ = std::make_unique<ttiom::dense::EmbeddingTable>(dir_->device_pack(), dir_->embedding());
    }
    return *embedding_;
}

// ---- StepContext

HostTensor<float> StepContext::golden(std::string_view point) const { return golden_at(layer, point); }

HostTensor<float> StepContext::golden_at(int at, std::string_view point) const {
    if (!step.positions.empty()) {
        // A hand-made step of per-row positions: row by row.
        HostTensor<float> out;
        for (int r = 0; r < rows; ++r) {
            const HostTensor<float> one =
                driver.golden().rows(at, point, step.positions[static_cast<std::size_t>(r)], 1);
            out.shape = one.shape;
            out.data.insert(out.data.end(), one.data.begin(), one.data.end());
        }
        out.shape[0] = rows;
        return out;
    }
    return driver.golden().rows(at, point, first, rows);
}

HostTensor<float> StepContext::golden_padded(std::string_view point) const {
    HostTensor<float> out = golden(point);
    const int R = program.env().R;
    const auto width = static_cast<std::size_t>(out.row_size());
    if (padding == Padding::golden_rows && R > rows) {
        const std::int64_t after = step.positions.empty() ? first + rows : step.positions.back() + 1;
        const HostTensor<float> more = driver.golden().rows(layer, point, after, R - rows);
        out.data.insert(out.data.end(), more.data.begin(), more.data.end());
    } else {
        out.data.resize(static_cast<std::size_t>(R) * width, 0.0f);
    }
    out.shape[0] = R;
    return out;
}

void StepContext::write(ttnn::Tensor& t, const HostTensor<float>& values, const ttiom::dense::PointMap* map) const {
    const auto& shape = t.logical_shape();
    const auto R = static_cast<std::size_t>(shape[-2]), wide = static_cast<std::size_t>(shape[-1]);
    const auto width = static_cast<std::size_t>(values.row_size());
    const auto n = static_cast<std::size_t>(values.rows());
    const bool pitched = map != nullptr && map->column_pitch > 0;
    if (n > R || (pitched ? width * ttiom::dense::kColumnPitch : width) != wide) {
        throw std::invalid_argument(
            "StepContext::write: " + std::to_string(n) + " rows of " + std::to_string(width) + " into [" +
            std::to_string(R) + ", " + std::to_string(wide) + "]");
    }
    std::vector<float> host(R * wide, 0.0f);
    if (pitched) {
        const std::vector<float> cols = ttiom::dense::to_columns(values.data, static_cast<int>(width));
        std::copy(cols.begin(), cols.end(), host.begin());
    } else {
        std::copy(values.data.begin(), values.data.end(), host.begin());
    }
    ttnn::Tensor h;
    switch (t.dtype()) {
        case ttnn::DataType::FLOAT32: h = ttnn::Tensor::from_vector(std::move(host), t.tensor_spec()); break;
        case ttnn::DataType::BFLOAT16: {
            std::vector<bfloat16> v(host.begin(), host.end());  // round to nearest even
            h = ttnn::Tensor::from_vector(std::move(v), t.tensor_spec());
            break;
        }
        default: throw std::invalid_argument("StepContext::write: a tensor of a dtype other than fp32 or bf16");
    }
    ttnn::copy_to_device(h, t);
    finish(t);
}

void StepContext::write_e0() const {
    ttnn::Tensor& e0 = program.e0();
    const ttiom::dense::EmbeddingTable& table = driver.fixture().embedding();
    const auto R = static_cast<std::size_t>(e0.logical_shape()[-2]);
    const std::size_t row_bytes = table.row_bytes();
    std::vector<std::byte> bytes(R * row_bytes, std::byte{0});
    table.gather(step.tokens, std::span(bytes).first(step.tokens.size() * row_bytes));
    std::vector<bfloat16> v(bytes.size() / sizeof(bfloat16));
    std::memcpy(v.data(), bytes.data(), bytes.size());
    ttnn::copy_to_device(ttnn::Tensor::from_vector(std::move(v), e0.tensor_spec()), e0);
    finish(e0);
}

void StepContext::point(std::string_view name, ttnn::Tensor& t, const ttiom::dense::PointMap* map) const {
    program.env().point(name, layer, t, map);
}

// ---- comparison

std::vector<BucketResult> compare_buckets(
    const CeilingReport& report,
    const Schedule& schedule,
    int layer,
    std::string_view point,
    const Captured& device,
    const Captured& golden) {
    if (device.positions != golden.positions || device.width != golden.width ||
        device.values.size() != golden.values.size()) {
        throw std::invalid_argument(
            "compare_buckets: " + std::string(point) + "'s device and golden rows differ in shape");
    }
    std::vector<Shape> order;
    std::map<Shape, std::pair<std::vector<float>, std::vector<float>>> buckets;
    const auto w = static_cast<std::size_t>(device.width);
    for (std::size_t i = 0; i < device.positions.size(); ++i) {
        const Shape s = schedule.shape_at(device.positions[i]);
        if (!buckets.contains(s)) {
            order.push_back(s);
        }
        auto& [d, g] = buckets[s];
        d.insert(
            d.end(),
            device.values.begin() + static_cast<std::ptrdiff_t>(i * w),
            device.values.begin() + static_cast<std::ptrdiff_t>((i + 1) * w));
        g.insert(
            g.end(),
            golden.values.begin() + static_cast<std::ptrdiff_t>(i * w),
            golden.values.begin() + static_cast<std::ptrdiff_t>((i + 1) * w));
    }
    std::vector<BucketResult> out;
    for (const Shape s : order) {
        const auto& [d, g] = buckets[s];
        const Phase phase = s == Shape::Decode ? Phase::Decode : Phase::Prefill;
        const dense::Metrics m = dense::compare(d, g);
        const std::optional<CeilingPoint> c = phase == Phase::Prefill
                                                  ? report.point(Mode::PerLayer, std::nullopt, layer, point)
                                                  : report.decode_max(Mode::PerLayer, layer, point);
        std::optional<double> bound;
        std::string what = report.set() + " L" + std::to_string(layer) + " " + std::string(point) + " " +
                           std::string(shape_name(s)) + " (" + std::to_string(d.size() / w) + " rows)";
        try {
            bound = point_bound(report, phase, layer, point);
        } catch (const std::runtime_error& e) {
            bound = std::numeric_limits<double>::quiet_NaN();  // no c: a miss, reported with its numbers
            what += " [" + std::string(e.what()) + "]";
        }
        const bool miss = bound.has_value() && (!(m.rel_l2 <= *bound) || !m.nonfinite_equal);
        out.push_back(BucketResult{
            .point = std::string(point),
            .shape = s,
            .phase = phase,
            .metrics = m,
            .c = c,
            .bound = bound,
            .miss = miss,
            .line = report_line(what, m, c, bound) + (miss ? "  MISS" : "")});
    }
    return out;
}

// ---- Driver

struct Driver::ShapeRun {
    ttiom::dense::ShapeEnv env;
    std::unique_ptr<ttiom::dense::LayerProgram> program;
    std::unique_ptr<ttiom::dense::SegmentHooks> hooks;

    ShapeRun(Driver& d, int R) :
        env{.device = device(), .R = R, .config = d.fixture_.config(), .points = &d.eager_},
        program(d.fixture_.recipe().program(env)),
        hooks(std::make_unique<ttiom::dense::SegmentHooks>(
            *d.forward_, nullptr, env, *program, d.fixture_.engram_layers())) {}
    q::Program& qwen() { return static_cast<q::Program&>(*program); }
};

Driver::Driver(Fixture& f, std::string_view set, int layer) :
    fixture_(f),
    golden_(Golden::open(set)),
    report_(CeilingReport::open(set)),
    layer_(layer),
    moe_(std::make_unique<GoldenMoe>(*this)),
    forward_(std::make_unique<SwitchMoe>(moe_hook, *moe_)) {}

Driver::~Driver() = default;

Driver::ShapeRun& Driver::shape(int R) {
    auto it = shapes_.find(R);
    if (it == shapes_.end()) {
        it = shapes_.emplace(R, std::make_unique<ShapeRun>(*this, R)).first;
    }
    return *it->second;
}

q::Program& Driver::program(int R) { return shape(R).qwen(); }
ttiom::dense::ShapeEnv& Driver::env(int R) { return shape(R).env; }
ttiom::dense::SegmentHooks& Driver::hooks(int R) { return *shape(R).hooks; }
ttiom::dense::MoeHook& Driver::test_hooks() { return *moe_; }

const StepContext& Driver::current() const {
    if (current_ == nullptr) {
        throw std::logic_error("Driver::current: no step is running (golden_stage and TestHooks run in eager steps)");
    }
    return *current_;
}

std::optional<std::int64_t> Driver::golden_width(int layer, const std::string& point) {
    const auto key = std::pair{layer, point};
    if (const auto it = widths_.find(key); it != widths_.end()) {
        return it->second;
    }
    std::optional<std::int64_t> width;
    for (std::int64_t p = 0; p < golden_.end(); ++p) {
        if (golden_.holds(layer, point, p, 1)) {
            width = golden_.rows(layer, point, p, 1).row_size();
            break;
        }
    }
    return widths_.emplace(key, width).first->second;
}

std::map<std::string, Captured> Driver::step_run(
    const ttiom::dense::Step& step, int R, const std::vector<std::string>& points, const Call& call, Padding padding) {
    ShapeRun& s = shape(R);
    q::Program& program = s.qwen();
    const auto rows = static_cast<int>(step.tokens.size());
    std::vector<std::int64_t> positions(step.positions.begin(), step.positions.end());
    if (positions.empty()) {
        for (int r = 0; r < rows; ++r) {
            positions.push_back(step.start_pos + r);
        }
    }
    program.tables({&step, 1});
    program.write_tables(0);
    s.env.rows = rows;
    ++s.env.step;
    eager_.clear();
    for (const std::string& p : points) {
        eager_.probe(p, layer_);
    }
    for (const auto& [point, layer] : golden_overrides) {
        const auto width = golden_width(layer, point);
        if (!width) {
            throw std::invalid_argument(
                "driver: an override of " + point + " at layer " + std::to_string(layer) + ", which " + golden_.set() +
                " holds nowhere");
        }
        std::vector<float> values(static_cast<std::size_t>(rows * *width), 0.0f);
        for (const auto& [i, n] : held_runs(golden_, layer, point, positions)) {
            const HostTensor<float> g = golden_.rows(layer, point, positions[i], static_cast<std::int64_t>(n));
            std::copy(g.data.begin(), g.data.end(), values.begin() + static_cast<std::ptrdiff_t>(i * *width));
        }
        eager_.override(point, layer, std::move(values));
    }
    for (const IndexOverride& o : index_overrides) {
        eager_.override(o.point, o.layer, o.rows(step, positions));
    }
    eager_.step_begin(step);
    StepContext ctx{
        .driver = *this,
        .program = program,
        .step = step,
        .layer = layer_,
        .first = positions.empty() ? step.start_pos : positions.front(),
        .rows = rows,
        .padding = padding};
    current_ = &ctx;
    try {
        if (before_step) {
            before_step(step);
        }
        call(ctx);
    } catch (...) {
        current_ = nullptr;
        throw;
    }
    current_ = nullptr;
    eager_.step_end();
    std::map<std::string, Captured> out;
    for (const std::string& p : points) {
        std::span<const float> v;
        try {
            v = eager_.probed(p, layer_);
        } catch (const std::out_of_range&) {
            throw std::logic_error(
                "driver: no stage emitted " + p + " at layer " + std::to_string(layer_) + " in the step at " +
                std::to_string(ctx.first));
        }
        const std::optional<std::int64_t> width = golden_width(layer_, p);
        const auto w =
            static_cast<std::size_t>(width.value_or(rows > 0 ? static_cast<std::int64_t>(v.size()) / rows : 0));
        const std::size_t n = w > 0 && v.size() % w == 0 ? v.size() / w : 0;
        if (rows == 0 || (n != static_cast<std::size_t>(rows) && n != 1)) {
            throw std::logic_error(
                "driver: " + p + " at layer " + std::to_string(layer_) + " emitted " + std::to_string(v.size()) +
                " values, neither the step's " + std::to_string(rows) + " rows nor 1 of width " + std::to_string(w));
        }
        append(out[p], n == 1 ? std::span(positions).last(1) : std::span(positions), v);
    }
    return out;
}

std::map<std::string, Captured> Driver::run_step(
    const ttiom::dense::Step& step, int R, const std::vector<std::string>& capture, const Call& call, Padding padding) {
    return step_run(step, R, capture, call, padding);
}

std::map<std::string, Captured> Driver::run(
    const Schedule& schedule,
    const std::vector<std::string>& compare,
    const Call& call,
    const std::vector<std::string>& capture) {
    const std::span<const std::int32_t> tokens(golden_.tokens());
    const std::vector<PlannedStep> planned = schedule.steps(chunk_R);
    if (planned.empty()) {
        return {};
    }
    const std::int64_t begin = planned.front().start, end = planned.back().start + planned.back().rows;
    std::vector<std::string> points = capture;
    for (const std::string& p : compare) {
        bool held = false;
        for (std::int64_t pos = begin; pos < end && !held; ++pos) {
            held = golden_.holds(layer_, p, pos, 1);
        }
        if (!held) {
            throw std::invalid_argument(
                "Driver::run: compare point " + p + " is held at no position of layer " + std::to_string(layer_) +
                " in " + golden_.set() + " [" + std::to_string(begin) + ", " + std::to_string(end) + ")");
        }
        if (std::find(points.begin(), points.end(), p) == points.end()) {
            points.push_back(p);
        }
    }
    if (schedule.from_state > 0 && on_start_state) {
        on_start_state(schedule.from_state);
    }
    std::map<std::string, Captured> got;
    for (const PlannedStep& p : planned) {
        if (p.start + p.rows > static_cast<std::int64_t>(tokens.size())) {
            throw std::out_of_range("Driver::run: positions past the set " + golden_.set() + "'s ids");
        }
        const ttiom::dense::Mode mode = mode_of(p.shape);
        std::vector<std::int32_t> sessions;
        std::vector<std::int64_t> positions;
        std::vector<ttiom::dense::Mode> modes;
        if (session != 0) {
            for (std::int64_t r = 0; r < p.rows; ++r) {
                sessions.push_back(session);
                positions.push_back(p.start + r);
                modes.push_back(mode);
            }
        }
        const ttiom::dense::Step step{
            .mode = mode,
            .tokens = tokens.subspan(static_cast<std::size_t>(p.start), static_cast<std::size_t>(p.rows)),
            .start_pos = p.start,
            .logits = mode == ttiom::dense::Mode::Score ? ttiom::dense::Logits::All : ttiom::dense::Logits::Last,
            .sessions = sessions,
            .positions = positions,
            .modes = modes};
        const int R = p.shape == Shape::Chunk ? chunk_R : kDecodeR;
        for (auto& [name, c] : step_run(step, R, points, call, Padding::zeros)) {
            append(got[name], c.positions, c.values);
        }
    }
    std::string misses;
    for (const std::string& name : compare) {
        // The captured rows the set holds, and their golden, read per contiguous held run.
        const Captured& all = got.at(name);
        const auto w = static_cast<std::size_t>(all.width);
        Captured device{.positions = {}, .values = {}, .width = all.width}, want = device;
        for (const auto& [i, n] : held_runs(golden_, layer_, name, all.positions)) {
            const auto from = all.values.begin() + static_cast<std::ptrdiff_t>(i * w);
            device.positions.insert(
                device.positions.end(),
                all.positions.begin() + static_cast<std::ptrdiff_t>(i),
                all.positions.begin() + static_cast<std::ptrdiff_t>(i + n));
            device.values.insert(device.values.end(), from, from + static_cast<std::ptrdiff_t>(n * w));
            const HostTensor<float> g = golden_.rows(layer_, name, all.positions[i], static_cast<std::int64_t>(n));
            want.values.insert(want.values.end(), g.data.begin(), g.data.end());
        }
        want.positions = device.positions;
        if (const std::size_t skipped = all.positions.size() - device.positions.size(); skipped > 0) {
            MESSAGE(
                golden_.set() << " L" << layer_ << " " << name << ": " << skipped << " captured rows the set does not "
                              << "hold were not compared");
        }
        for (const BucketResult& b : compare_buckets(report_, schedule, layer_, name, device, want)) {
            MESSAGE(b.line);
            if (b.miss) {
                misses += "\n  " + b.line;
            }
        }
    }
    if (!misses.empty()) {
        FAIL("bounds missed (no bound is loosened; QWEN-GOLDEN owns them):" << misses);
    }
    return got;
}

void expect_compared(
    const Driver& d,
    const std::map<std::string, Captured>& got,
    const Schedule& s,
    const std::vector<std::string>& points) {
    const std::int64_t first = s.from_state, end = s.segments.back().end;
    std::vector<std::int64_t> want;
    for (std::int64_t p = first; p < end; ++p) {
        want.push_back(p);
    }
    for (const std::string& p : points) {
        CAPTURE(p);
        CHECK(d.golden().holds(d.layer(), p, first, end - first));
        REQUIRE(got.contains(p));
        CHECK(got.at(p).positions == want);
    }
}

// ---- stand-ins

std::unique_ptr<q::Stage> golden_stage(
    Driver& d, std::string point, ttnn::Tensor& out, const ttiom::dense::PointMap* map) {
    return std::make_unique<GoldenStage>(d, std::move(point), out, map);
}
std::unique_ptr<q::Stage> noop_stage() { return std::make_unique<NoopStage>(); }
std::unique_ptr<ttiom::dense::RouterStage> noop_router() { return std::make_unique<NoopRouter>(); }
std::unique_ptr<q::EngramStage> noop_engram() { return std::make_unique<NoopEngram>(); }

void stand_ins(Driver& d, int R) {
    q::Program& p = d.program(R);
    q::Buffers& b = p.buffers();
    q::testing::set_slot(p, "gdn", golden_stage(d, "attn.y", b.attn_y));
    q::testing::set_slot(p, "qsa", golden_stage(d, "attn.y", b.attn_y));
    q::testing::set_slot(p, "ffn_combine", golden_stage(d, "ffn.y", b.ffn_y));
    q::testing::set_slot(p, "shared_expert", noop_stage());
    q::testing::set_slot(p, "router", noop_router());
    q::testing::set_slot(p, "engram", noop_engram());
}

std::vector<float> read_floats(const ttnn::Tensor& t) {
    switch (t.dtype()) {
        case ttnn::DataType::FLOAT32: return t.to_vector<float>();
        case ttnn::DataType::BFLOAT16: {
            const std::vector<bfloat16> v = t.to_vector<bfloat16>();
            return {v.begin(), v.end()};
        }
        default: throw std::invalid_argument("read_floats: a tensor of a dtype other than fp32 or bf16");
    }
}

}  // namespace ttiom::test::qwen4
