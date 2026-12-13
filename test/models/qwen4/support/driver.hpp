// SPDX-License-Identifier: Apache-2.0

// Qwen's stage-test driver (GR's spec § Stage-test driver): the one driver every Qwen stage leaf adds its cases to.
// It drives a Program directly, without LayerStack: per step of a QWEN-GOLDEN schedule it writes the program's
// tables, lets the case write golden inputs and run stages or segments, captures points through a
// ttiom::dense::EagerMode (pitch-32 points mapped to HF's [T, 4]), and compares them per shape bucket against
// bounds.hpp, printing each number beside c. A missed bound fails the case; no bound is loosened here.

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ttnn/tensor/tensor.hpp>

#include "dense/eager_mode.hpp"
#include "dense/embedding.hpp"
#include "models/qwen4/dense/gr.hpp"
#include "models/qwen4/dense/program.hpp"
#include "models/qwen4/dense/recipe.hpp"
#include "qwen4/bounds.hpp"
#include "qwen4/ceiling_report.hpp"
#include "qwen4/golden.hpp"
#include "qwen4/selection.hpp"
#include "ttiom/dense/layer_recipe.hpp"
#include "ttiom/dense/memory_report.hpp"
#include "ttiom/loader/model_dir.hpp"

namespace ttiom::test::qwen4 {

namespace q = ttiom::models::qwen4;

// The driver's shapes: Chunk steps at R kChunkR (Config::chunk_tokens), Rows32, Score16 and Decode at kDecodeR.
inline constexpr int kChunkR = 512;
inline constexpr int kDecodeR = 32;

// "bf16" → Precision{}; "bf16+fp32:<parts>" → Precision::parse(<parts>); anything else std::invalid_argument.
q::Precision ceiling_precision(std::string_view spec);
q::Precision ceiling_precision(const CeilingReport&);

struct FixtureOptions {
    std::vector<int> layers;
    std::optional<q::Precision> precision;  // default: the ceiling precision of s1's report
    bool top = false;
    bool engram = false;  // load the Engram weights and history (Context::engram_layers = the recipe's)
    int sessions = 1;     // dense::Config::sessions: the Session state's sets
    std::int64_t context_length = 131'072;  // dense::Config::context_length (C): 4,096 for small multi-set fixtures
    std::string kv_format;                  // model_keys["qwen4.kv_format"]; empty: the default (bfp8_b)
};

// The device, $TTIOM_QWEN4_MODEL_DIR and a loaded Recipe of the chosen layers: one per distinct options per binary,
// opened on first use and released before the device closes.
class Fixture {
public:
    static Fixture& get(const FixtureOptions&);

    const ModelDir& dir() const { return *dir_; }
    const ttiom::dense::Config& config() const { return config_; }
    q::Recipe& recipe() { return *recipe_; }
    const std::vector<int>& engram_layers() const { return engram_layers_; }
    const ttiom::dense::MemoryReport& load_report() const { return load_report_; }  // Recipe::load's
    const ttiom::dense::EmbeddingTable& embedding();  // embed.weight in RAM (1 GB), read on first use

    Fixture(const Fixture&) = delete;
    Fixture& operator=(const Fixture&) = delete;
    ~Fixture();

private:
    explicit Fixture(const FixtureOptions&);

    std::unique_ptr<ModelDir> dir_;
    ttiom::dense::Config config_;
    std::unique_ptr<q::Recipe> recipe_;
    std::vector<int> engram_layers_;
    ttiom::dense::MemoryReport load_report_;
    std::unique_ptr<ttiom::dense::EmbeddingTable> embedding_;
};

// The padded rows of a write: zeros, or the same point's golden rows at the positions after the step's.
enum class Padding : std::uint8_t { zeros, golden_rows };

class Driver;

// One step of a run, given to the case's call.
struct StepContext {
    Driver& driver;
    q::Program& program;
    const ttiom::dense::Step& step;
    int layer;           // the driver's
    std::int64_t first;  // the step's first position
    int rows;            // valid rows
    Padding padding = Padding::zeros;

    // The step's golden rows of a point at the driver's layer (or `layer`): [rows, ...].
    HostTensor<float> golden(std::string_view point) const;
    HostTensor<float> golden_at(int layer, std::string_view point) const;
    // R rows: the step's, then the padding (per `padding`, at the same layer).
    HostTensor<float> golden_padded(std::string_view point) const;
    HostTensor<float> golden_padded(int layer, std::string_view point) const;
    // values ([rows, W] or [R, W], W the golden width; fewer than R rows are zero-padded) into a [1,1,R,W'] fp32 or
    // bf16 TILE tensor, W' = W or, with a pitch map, 32·W (ttiom::dense::to_columns); on CQ0, finished at return.
    void write(ttnn::Tensor& t, const HostTensor<float>& values, const ttiom::dense::PointMap* map = nullptr) const;
    void write(ttnn::Tensor& t, std::string_view point, const ttiom::dense::PointMap* map = nullptr) const {
        write(t, golden_padded(point), map);
    }
    // The step's ids gathered from embed.weight into program.e0(), the padded rows zero (as Runtime::write_e0).
    void write_e0() const;
    // A point the stages do not emit (a buffer read after a stage), through the program's PointSink.
    void point(std::string_view name, ttnn::Tensor& t, const ttiom::dense::PointMap* map = nullptr) const;
};

// A point's captured rows of a run, by position.
struct Captured {
    std::vector<std::int64_t> positions;
    std::vector<float> values;  // positions.size() rows of `width`
    std::int64_t width = 0;
};

// One shape bucket's comparison of a point.
struct BucketResult {
    std::string point;
    Shape shape;
    Phase phase;
    dense::Metrics metrics;
    std::optional<CeilingPoint> c;
    std::optional<double> bound;  // nullopt: reported only
    bool miss;
    std::string line;  // report_line's
};
// Host: device rows against golden rows (the same positions, in order) per Schedule::shape_at bucket, bounded by
// point_bound(report, phase, layer, point) (Decode: Phase::Decode, else Prefill). A NaN number misses.
std::vector<BucketResult> compare_buckets(
    const CeilingReport& report,
    const Schedule& schedule,
    int layer,
    std::string_view point,
    const Captured& device,
    const Captured& golden);

using q::post_map;  // the posts' pitch-32 map (gr.hpp)

class Driver {
public:
    // Fresh programs (made on first use per R) over the fixture's recipe; the set's Golden and CeilingReport.
    Driver(Fixture&, std::string_view set, int layer);
    Driver(const Driver&) = delete;
    Driver& operator=(const Driver&) = delete;
    ~Driver();

    Fixture& fixture() { return fixture_; }
    const Golden& golden() const { return golden_; }
    const CeilingReport& report() const { return report_; }
    int layer() const { return layer_; }
    q::Program& program(int R);
    ttiom::dense::ShapeEnv& env(int R);
    ttiom::dense::EagerMode& eager() { return eager_; }
    // The step being run (golden_stage and TestHooks read it); std::logic_error outside a step.
    const StepContext& current() const;

    // For siblings: called before each step's call, and once before a run whose schedule starts at state R > 0.
    std::function<void(const ttiom::dense::Step&)> before_step;
    std::function<void(std::int64_t R)> on_start_state;
    // The R of run()'s Chunk steps, and the chunk size its schedule is cut by: kChunkR unless a case sets another
    // multiple of 32 above 32 before its first run (GDN/BREADTH: 1,024 and 2,048).
    int chunk_R = kChunkR;
    // (point, layer): each step's valid rows of the point's golden at that layer override the point when a stage
    // emits it (after a probe of the same point reads it); rows the set does not hold are 0.
    std::vector<std::pair<std::string, int>> golden_overrides;
    // An integer point's override per step (QSA/STAGE: the golden picks fed to the list), taken where
    // golden_overrides are: rows(step, the step's valid positions) gives its [rows, W] int32 values.
    struct IndexOverride {
        std::string point;
        int layer;
        std::function<std::vector<std::int32_t>(const ttiom::dense::Step&, std::span<const std::int64_t>)> rows;
    };
    std::vector<IndexOverride> index_overrides;
    // A floating point's hand-made override per step, taken where golden_overrides are (HEAD-ROW-READ: the head's
    // logits): rows(step) gives its [rows, W] values.
    struct ValueOverride {
        std::string point;
        int layer;
        std::function<std::vector<float>(const ttiom::dense::Step&)> rows;
    };
    std::vector<ValueOverride> value_overrides;
    // The Session (state set) run() runs its steps on (KV-POLICY: a restored Session against its source); other than
    // 0, each step carries per-row sessions, positions and modes.
    int session = 0;
    // The MoE hook hooks(R) calls (hot, combine), read at each call: null means test_hooks(). A case may make its
    // programs before the hook exists (a MoeStep's prepare allocates its Expert Cache last), then set it; it
    // outlives its use.
    ttiom::dense::MoeHook* moe_hook = nullptr;

    using Call = std::function<void(StepContext&)>;
    // The schedule's steps (Chunk at chunk_R, the rest at kDecodeR; ids from golden().tokens()). `compare`'s points
    // are captured and compared per bucket after the run on the captured positions the set holds (lines printed, and
    // the count of unheld rows skipped; a miss fails the case); `capture`'s are only captured. A compare point the
    // set holds at no position of the schedule at the layer is std::invalid_argument before any step. A point's
    // captured rows are the step's, or 1, the step's last (a head's row in a chunk); its width is the golden row's,
    // or for a point no position holds the width EagerMode read (EagerMode::probed_width). Returns every captured
    // point.
    std::map<std::string, Captured> run(
        const Schedule&,
        const std::vector<std::string>& compare,
        const Call& call,
        const std::vector<std::string>& capture = {});
    // One hand-made step at R: the points captured, nothing compared.
    std::map<std::string, Captured> run_step(
        const ttiom::dense::Step&,
        int R,
        const std::vector<std::string>& capture,
        const Call& call,
        Padding padding = Padding::zeros);

    // A ttiom::dense::SegmentHooks of shape R over moe_hook (else test_hooks()) and no Engram hook.
    ttiom::dense::SegmentHooks& hooks(int R);
    ttiom::dense::MoeHook& test_hooks();  // combine writes golden routed.out of its layer, padded; the rest do nothing

private:
    struct ShapeRun;
    ShapeRun& shape(int R);
    // The golden row width of a point at a layer (the first position the set holds), nullopt when none holds it.
    std::optional<std::int64_t> golden_width(int layer, const std::string& point);
    std::map<std::string, Captured> step_run(
        const ttiom::dense::Step&, int R, const std::vector<std::string>& points, const Call& call, Padding padding);

    Fixture& fixture_;
    Golden golden_;
    CeilingReport report_;
    int layer_;
    ttiom::dense::EagerMode eager_;
    std::unique_ptr<ttiom::dense::MoeHook> moe_;
    std::unique_ptr<ttiom::dense::MoeHook> forward_;  // to moe_hook or moe_, what every ShapeRun's hooks hold
    std::map<int, std::unique_ptr<ShapeRun>> shapes_;
    std::map<std::pair<int, std::string>, std::optional<std::int64_t>> widths_;
    const StepContext* current_ = nullptr;
};

// GR/STAGES review R1-1 (Driver::run refuses a point held nowhere in its range, but compares only the rows held):
// CHECKs that each named point was captured at every position of the schedule's range [from_state, end) and that the
// golden set holds it there at the driver's layer, so run compared it.
void expect_compared(
    const Driver&, const std::map<std::string, Captured>& got, const Schedule&, const std::vector<std::string>& points);

// A stand-in (eager runs only): a stage writing the current step's golden rows of `point` at the layer it runs at into
// `out`, padded as the step's Padding says (golden_padded).
std::unique_ptr<q::Stage> golden_stage(
    Driver&, std::string point, ttnn::Tensor& out, const ttiom::dense::PointMap* map = nullptr);
// The program of shape R with every sibling slot a stand-in: gdn, qsa = golden attn.y; ffn_combine = golden ffn.y;
// shared_expert, router, engram do nothing. GR's own slots are left as built.
void stand_ins(Driver&, int R);

// A device tensor's values as floats (fp32 or bf16), row-major.
std::vector<float> read_floats(const ttnn::Tensor&);

}  // namespace ttiom::test::qwen4
