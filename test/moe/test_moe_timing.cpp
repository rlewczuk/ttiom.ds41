// SPDX-License-Identifier: Apache-2.0

// moe_overlap and moe_initial_load (002-ENGINE/MOE/TIMING, the Epic's acceptance items 6 and 7), both on a 40-layer
// MoeStack with the "auto" budget and no Engram hook.
// - overlap: the same Reproducible Mode decode after s2 with overlap = false, then with overlap; over the decode layer
//   steps whose picks are both Hot and Cold (from the routing trace), the median layer_ms with overlap must save at
//   least 0.7 × the median of min(device_ms, cpu_ms) of the run without. Both stacks run on the full Host Cache
//   (KitHost::full): every Cold pick resident, so the Cold job is compute-bound, as when the bound was measured.
//   Each stack times kOverlapReps reps of the request; the bound comes from the fastest overlap = false rep that ran
//   beside < kLoadedCpus busy CPUs of other processes and is compared with the fastest overlap rep, so load during a
//   baseline rep cannot loosen it; when no baseline rep is under the gate, the test fails as loaded.
// - overlap_miss: the same on the miss path (KitHost::small: 8 GiB Host Cache, no fill), one rep per stack. The Cold
//   job is bound by demand reads there and overlap saves nothing, so its bound is: no loss (median layer_ms with
//   overlap ≤ without + kMissLoss × device_ms) and the device time still hidden (median layer_ms − cpu_ms with overlap
//   ≤ without − kMissHide × device_ms) (MOE-OVERLAP-MISS-PATH).
// - initial_load: requests (s2's prompt + 256 greedy decodes) while load_initial_experts(wait = false) is filling the
//   Expert Cache: ≥ 32 decode steps start before its done, every step completes, the load fails nothing, and the
//   residency map changes only inside begin.

#include <doctest/doctest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

#include "device_fixture.hpp"
#include "golden.hpp"
#include "deepseek_kit.hpp"
#include "moe_stack.hpp"

namespace moe = ttiom::test::moe;
namespace placement = ttiom::placement;
using ttiom::test::dense::device;
using ttiom::test::dense::Golden;

namespace {

using Clock = std::chrono::steady_clock;
constexpr int kLayers = 40;
constexpr int kContext = 1'024;
constexpr int kChunk = 256;  // s2's 200-token prompt is one chunk
// Decode steps per overlap run: ≥ 500 qualifying layer steps each (~10 % Hot picks: most decode layer steps mix).
constexpr int kOverlapDecodes = 128;
// Timed repetitions of reset, prefill and kOverlapDecodes decodes per overlap stack; the fastest counts.
constexpr int kOverlapReps = 3;
// Other processes' busy CPUs during an overlap = false rep's decodes from which the rep cannot set the bound: quiet
// reps measured ≤ 0.43; 1.39 slowed the median ≈ 0.035 ms, 2.29 ≈ 0.08 ms (16 cores / 32 threads;
// MOE-OVERLAP-BASELINE-LOAD runs-001.md).
constexpr double kLoadedCpus = 1.5;
// overlap_miss's bounds, in units of the overlap = false rep's median device_ms (≈ 0.80 ms). No loss: measured on − off
// median layer_ms −0.08..+0.25 ms quiet (2026-12-10, 6 runs; MOE-OVERLAP-LAYER-BOUND research/cause.md's +0.02..+0.17),
// bound ≈ +0.40 ms, worst margin 0.15 ms; the one-rep baseline median varies ≈ 0.27 ms run to run (15.51-15.78 ms).
constexpr double kMissLoss = 0.5;
// Device hidden: median layer_ms − cpu_ms ≈ 2.08 ms without overlap, ≈ 1.21 ms with (the same runs; serial would stay
// ≈ 2.08), bound ≈ 1.68 ms, margin 0.47 ms.
constexpr double kMissHide = 0.5;
constexpr int kLoadDecodes = 256;    // per initial_load request
constexpr double kHangMs = 30'000;   // a hang guard, not a speed bound
constexpr int kMinLoadDecodes = 32;  // decode steps that must start during the initial load
constexpr std::size_t kMinQualifying = 500;
// initial_load's pool: at the kit's 8, s2's all-Cold prefill takes ~11 s of the ~16 s load (TIMING plan, Round 0).
constexpr int kLoadPool = 24;

double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

// The 1-minute load and /proc/pressure/io's full avg60 (AGENTS.md: quiet below 16 and 5).
std::string machine_state() {
    std::string load, io;
    std::ifstream("/proc/loadavg") >> load;
    std::ifstream pressure("/proc/pressure/io");
    for (std::string line; std::getline(pressure, line);) {
        if (line.starts_with("full")) {
            const auto at = line.find("avg60=");
            io = line.substr(at + 6, line.find(' ', at) - at - 6);
        }
    }
    return std::format("1-min load {}, io full avg60 {}", load, io);
}

const Golden& s2() {
    static const Golden g = Golden::open("s2");
    return g;
}

std::vector<std::int32_t> s2_prompt() {
    const std::vector<std::int32_t>& t = s2().tokens();
    return {t.begin(), t.begin() + s2().n_tokens()};
}

std::unique_ptr<moe::MoeStepKit> kit_or_skip(const moe::MoeStepOptions& o) {
    try {
        return moe::make_moe_step(moe::model_dir(), moe::deepseek_kit(moe::model_dir()), o);
    } catch (const std::invalid_argument& e) {
        std::cerr << "skipped: " << e.what() << "\n";
        std::exit(77);
    }
}

// initial_load's Promotion pipeline: valid but slower than the defaults (69,632-byte parts, 64 KiB writes), same
// budget and code path, so the load spans enough decode steps (TIMING plan, Round 0; PROMOTION-READS).
ttiom::ExpertCacheConfig load_cache() {
    ttiom::ExpertCacheConfig c;
    c.part_bytes = 69'632;
    c.write_bytes = std::size_t{64} << 10;
    return c;
}

double median(std::vector<double> v) {
    if (v.empty()) {
        return 0;
    }
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return n % 2 == 1 ? v[n / 2] : (v[(n / 2) - 1] + v[n / 2]) / 2;
}

// ---- overlap

struct LayerSample {
    double cpu_ms, device_ms, layer_ms;
};

struct OverlapRep {
    std::vector<std::int32_t> tokens;
    std::map<std::pair<std::uint64_t, int>, LayerSample> qualifying;  // (pos, layer) → timings
    std::size_t decode_records = 0;
    double decode_s = 0;
    double other_cpus = 0;  // other processes' busy CPUs during the rep's decodes
    std::string state_end;  // machine_state() after the rep's decodes
};

struct OverlapRun {
    double open_s = 0;
    std::vector<OverlapRep> reps;
};

bool mixes(const std::vector<std::uint8_t>& on_device) {
    const bool hot = std::find(on_device.begin(), on_device.end(), 1) != on_device.end();
    const bool cold = std::find(on_device.begin(), on_device.end(), 0) != on_device.end();
    return hot && cold;
}

// Busy jiffies of the whole machine (/proc/stat: user + nice + system + irq + softirq + steal; guest is inside user)
// and of this process (/proc/self/stat utime + stime, all its threads).
struct CpuSample {
    std::uint64_t busy = 0, own = 0;
    Clock::time_point t;
};

CpuSample cpu_sample() {
    CpuSample c;
    {
        std::ifstream stat("/proc/stat");
        std::string cpu;
        std::uint64_t user = 0, nice = 0, system = 0, idle = 0, iowait = 0, irq = 0, softirq = 0, steal = 0;
        stat >> cpu >> user >> nice >> system >> idle >> iowait >> irq >> softirq >> steal;
        c.busy = user + nice + system + irq + softirq + steal;
    }
    {
        std::ifstream self("/proc/self/stat");
        std::string line;
        std::getline(self, line);
        std::istringstream rest(line.substr(line.rfind(')') + 1));
        std::string field;
        std::uint64_t utime = 0, stime = 0;
        for (int i = 3; i <= 13; ++i) {  // fields 3 (state) .. 13 (cmajflt)
            rest >> field;
        }
        rest >> utime >> stime;  // fields 14, 15
        c.own = utime + stime;
    }
    c.t = Clock::now();
    return c;
}

double other_cpus(const CpuSample& a, const CpuSample& b) {
    const double s = std::chrono::duration<double>(b.t - a.t).count();
    const double others = static_cast<double>(b.busy - a.busy) - static_cast<double>(b.own - a.own);
    return std::max(0.0, others) / (s * static_cast<double>(::sysconf(_SC_CLK_TCK)));
}

struct Medians {
    double cpu, device, layer, min_device_cpu;
};

Medians medians(const OverlapRep& rep, std::optional<int> layer = std::nullopt) {
    std::vector<double> cpu, dev, lay, mn;
    for (const auto& [key, s] : rep.qualifying) {
        if (layer && key.second != *layer) {
            continue;
        }
        cpu.push_back(s.cpu_ms);
        dev.push_back(s.device_ms);
        lay.push_back(s.layer_ms);
        mn.push_back(std::min(s.cpu_ms, s.device_ms));
    }
    return {median(cpu), median(dev), median(lay), median(mn)};
}

// What a timing case varies: the Host Cache, the reps per stack and the name its log lines start with.
struct OverlapCase {
    moe::KitHost host = moe::KitHost::full;
    int reps = kOverlapReps;
    const char* tag = "moe_overlap";
};

// One stack: c.reps repetitions ("reps") of reset, s2's prefill and kOverlapDecodes decodes, each timed on its own, so
// one quiet rep is enough for a clean median (load only slows a rep).
OverlapRun run_overlap(bool overlap, const std::filesystem::path& trace_path, const OverlapCase& c = {}) {
    const char* name = overlap ? "overlap" : "overlap = false";
    const char* tag = c.tag;
    std::cout << tag << ": " << name << " start: " << machine_state() << "\n";
    OverlapRun run;
    run.reps.resize(c.reps);
    {
        placement::Config cfg;
        cfg.trace = trace_path;
        std::unique_ptr<placement::TraceRecorder> rec = placement::open_trace(cfg, {40, 384, 6});
        REQUIRE(rec != nullptr);
        {
            const auto t0 = Clock::now();
            moe::MoeStack stack(
                device(),
                moe::model_dir(),
                kit_or_skip({.moe = {.reproducible = true, .overlap = overlap}, .trace = rec.get(), .host = c.host}),
                {.config = {.context_length = kContext, .chunk_tokens = kChunk}});
            run.open_s = std::chrono::duration<double>(Clock::now() - t0).count();
            std::cout << tag << ": " << name << ": open + initial load " << std::fixed << std::setprecision(1)
                      << run.open_s << " s" << std::defaultfloat << std::endl;
            for (int r = 0; r < c.reps; ++r) {
                OverlapRep& rep = run.reps[r];
                if (r > 0) {
                    stack.reset();
                }
                std::int32_t t = stack.prefill(s2_prompt());
                rep.tokens.push_back(t);
                // flushed: a watcher can time a load against it (MOE-OVERLAP-BASELINE-LOAD)
                std::cout << tag << ": " << name << " rep " << r + 1 << "/" << c.reps << " decodes start" << std::endl;
                const CpuSample s0 = cpu_sample();
                for (int i = 0; i < kOverlapDecodes; ++i) {
                    t = stack.decode(t);
                    rep.tokens.push_back(t);
                }
                const CpuSample s1 = cpu_sample();
                rep.decode_s = std::chrono::duration<double>(s1.t - s0.t).count();
                rep.other_cpus = other_cpus(s0, s1);
                rep.state_end = machine_state();
            }
        }
        rec->flush();
    }
    // One trace per stack: a prefill record after decode records starts the next rep.
    placement::TraceReader reader(trace_path);
    int cur = -1;
    bool in_decode = false;
    while (const std::optional<placement::TraceRecord> r = reader.next()) {
        const auto* s = std::get_if<placement::StepRecord>(&*r);
        if (s == nullptr) {
            continue;
        }
        if (s->phase == placement::Phase::prefill) {
            if (cur < 0 || in_decode) {
                ++cur;
                in_decode = false;
            }
            continue;
        }
        if (s->phase != placement::Phase::decode || cur < 0 || cur >= c.reps) {
            continue;
        }
        in_decode = true;
        OverlapRep& rep = run.reps[cur];
        ++rep.decode_records;
        if ((s->flags & 3U) == 3U && mixes(s->on_device)) {
            rep.qualifying[{s->pos, s->layer}] = {s->timing.cpu_ms, s->timing.device_ms, s->timing.layer_ms};
        }
    }
    CHECK_FALSE(reader.truncated());
    REQUIRE_MESSAGE(cur + 1 == c.reps, name << ": " << cur + 1 << " reps in the trace");
    for (int r = 0; r < c.reps; ++r) {
        const OverlapRep& rep = run.reps[r];
        CHECK_MESSAGE(
            rep.decode_records == std::size_t{kOverlapDecodes} * kLayers,
            name << " rep " << r + 1 << ": " << rep.decode_records << " decode layer steps");
        const Medians m = medians(rep);
        std::cout << tag << ": " << name << " rep " << r + 1 << "/" << c.reps << ": median layer_ms " << std::fixed
                  << std::setprecision(3) << m.layer << ", min(device_ms, cpu_ms) " << m.min_device_cpu << "; "
                  << kOverlapDecodes << " decodes " << std::setprecision(1) << rep.decode_s << " s, "
                  << rep.decode_records << " decode layer steps, " << rep.qualifying.size()
                  << " qualifying; other processes' busy CPUs " << std::setprecision(2) << rep.other_cpus << "; "
                  << rep.state_end << std::defaultfloat << "\n";
    }
    std::cout << tag << ": " << name << " end: " << machine_state() << "\n";
    return run;
}

// The rep with the lowest median layer_ms, of those with other_cpus < max_other; -1 when there is none.
int fastest(const OverlapRun& run, double max_other = std::numeric_limits<double>::infinity()) {
    int best = -1;
    for (int r = 0; r < static_cast<int>(run.reps.size()); ++r) {
        if (run.reps[r].other_cpus < max_other &&
            (best < 0 || medians(run.reps[r]).layer < medians(run.reps[best]).layer)) {
            best = r;
        }
    }
    return best;
}

// The reps a case compares: the fastest overlap = false rep under the other-process CPU gate (gated; -1 when there is
// none, and off is then the fastest of all, for the log) and the fastest overlap rep.
struct Chosen {
    int gated, off, on;
};

Chosen choose(const OverlapRun& off_run, const OverlapRun& on_run, const char* tag) {
    const int gated = fastest(off_run, kLoadedCpus);
    const Chosen c{gated, gated >= 0 ? gated : fastest(off_run), fastest(on_run)};
    std::cout << tag << ": bound from overlap = false rep " << c.off + 1
              << (gated >= 0 ? std::format(" (fastest of those under {} other busy CPUs)", kLoadedCpus)
                             : std::string(" (fastest; none under the gate)"))
              << ", compared with overlap rep " << c.on + 1 << " (fastest)\n";
    return c;
}

void print_layers(const char* tag, const OverlapRep& off, const OverlapRep& on) {
    std::cout << tag
              << ": per layer: qualifying, median cpu/device/layer ms (overlap = false) | cpu/layer ms "
                 "(overlap)\n"
              << std::fixed << std::setprecision(3);
    for (int l = 0; l < kLayers; ++l) {
        const Medians a = medians(off, l);
        const Medians b = medians(on, l);
        const auto n = std::count_if(
            off.qualifying.begin(), off.qualifying.end(), [&](const auto& kv) { return kv.first.second == l; });
        std::cout << tag << ": L" << std::setw(2) << l << " " << std::setw(4) << n << "  " << a.cpu << " " << a.device
                  << " " << a.layer << " | " << b.cpu << " " << b.layer << "\n";
    }
    std::cout << std::defaultfloat;
}

// Preconditions: Reproducible Mode gives every rep of both runs the same tokens and the same qualifying layer steps
// (those of overlap = false rep 1), each with ≥ kMinQualifying, all measured. False when one fails (each is a CHECK).
bool reproducible(const OverlapRun& off_run, const OverlapRun& on_run) {
    bool ok = true;
    const auto expect = [&](bool c) {
        ok = ok && c;
        return c;
    };
    const OverlapRep& ref = off_run.reps[0];
    std::vector<std::pair<std::uint64_t, int>> keys_ref;
    for (const auto& kv : ref.qualifying) {
        keys_ref.push_back(kv.first);
    }
    for (const OverlapRun* run : {&off_run, &on_run}) {
        const char* name = run == &off_run ? "overlap = false" : "overlap";
        for (std::size_t r = 0; r < run->reps.size(); ++r) {
            const OverlapRep& rep = run->reps[r];
            if (!expect(rep.tokens == ref.tokens)) {
                std::size_t k = 0;
                while (k < rep.tokens.size() && k < ref.tokens.size() && rep.tokens[k] == ref.tokens[k]) {
                    ++k;
                }
                FAIL_CHECK(
                    "Reproducible Mode defect: " << name << " rep " << r + 1 << ": greedy tokens differ first at token "
                                                 << k);
            }
            std::vector<std::pair<std::uint64_t, int>> keys;
            for (const auto& kv : rep.qualifying) {
                keys.push_back(kv.first);
            }
            if (!expect(keys == keys_ref)) {
                FAIL_CHECK(
                    "Reproducible Mode defect: " << name << " rep " << r + 1 << ": qualifying layer steps differ ("
                                                 << keys_ref.size() << " in overlap = false rep 1, " << keys.size()
                                                 << ")");
            }
            CHECK_MESSAGE(
                expect(rep.qualifying.size() >= kMinQualifying),
                name << " rep " << r + 1 << ": " << rep.qualifying.size() << " qualifying");
        }
    }
    int unmeasured = 0;
    for (const OverlapRep& rep : off_run.reps) {
        for (const auto& [key, s] : rep.qualifying) {
            if (!(s.device_ms > 0 && s.cpu_ms > 0)) {
                if (unmeasured++ == 0) {
                    FAIL_CHECK(
                        "overlap = false: pos " << key.first << " layer " << key.second << ": device_ms " << s.device_ms
                                                << ", cpu_ms " << s.cpu_ms);
                }
            }
        }
    }
    CHECK(expect(unmeasured == 0));
    return ok;
}

// The load gate: fails as loaded when no overlap = false rep ran under kLoadedCpus other busy CPUs (gated < 0).
bool baseline_quiet(const OverlapRun& off_run, int gated) {
    if (gated >= 0) {
        return true;
    }
    std::ostringstream reps;
    for (std::size_t r = 0; r < off_run.reps.size(); ++r) {
        reps << (r > 0 ? "; " : "") << "rep " << r + 1 << " " << std::fixed << std::setprecision(2)
             << off_run.reps[r].other_cpus << " (" << off_run.reps[r].state_end << ")";
    }
    FAIL_CHECK(
        "overlap = false baseline loaded: no rep under " << kLoadedCpus << " other processes' busy CPUs (" << reps.str()
                                                         << "); rerun quiet");
    return false;
}

// The median over a rep's qualifying layer steps of layer_ms − cpu_ms: the layer's time beyond its Cold job.
double median_gap(const OverlapRep& rep) {
    std::vector<double> gap;
    for (const auto& [key, s] : rep.qualifying) {
        gap.push_back(s.layer_ms - s.cpu_ms);
    }
    return median(gap);
}

// ---- initial_load

using Snapshot = std::vector<std::vector<int>>;

// Forwards every call to the MoeStep and checks that the residency map changes only across a begin: every snapshot
// from after a begin up to the next begin's "before" equals the one taken after that begin.
class ObservingHook final : public ttiom::dense::MoeHook {
public:
    ObservingHook(ttiom::MoeStep& moe, const std::atomic<bool>& done) : moe_(moe), done_(done) {}

    int steps = 0;               // begins seen
    int changing_begins = 0;     // begins whose before ≠ after
    int changing_in_load = 0;    // of them, started before done
    int mismatches = 0;          // snapshots outside begin unequal to the one after the last begin
    std::string first_mismatch;  // "step n, <phase>"

    void prepare(const ttiom::dense::Context& c) override { moe_.prepare(c); }
    void begin(const ttiom::dense::Step& s) override {
        const bool in_load = !done_.load();
        if (current_) {
            check("before begin");
        }
        Snapshot before = snapshot();
        moe_.begin(s);
        current_ = snapshot();
        ++steps;
        if (before != *current_) {
            ++changing_begins;
            changing_in_load += in_load ? 1 : 0;
        }
    }
    void route(const ttiom::dense::MoeInput& in) override {
        check("before route");
        moe_.route(in);
        check("after route");
    }
    void hot(const ttiom::dense::MoeDeviceInput& in) override { moe_.hot(in); }
    void cold(const ttiom::dense::MoeInput& in) override {
        check("before cold");
        moe_.cold(in);
        check("after cold");
    }
    void combine(const ttiom::dense::MoeDeviceInput& in, ttnn::Tensor& out) override { moe_.combine(in, out); }
    void end(const ttiom::dense::Step& s) override {
        check("before end");
        moe_.end(s);
        check("after end");
    }

private:
    Snapshot snapshot() {
        Snapshot out(kLayers);
        for (int l = 0; l < kLayers; ++l) {
            const std::span<const int> r = moe_.cache().residency(l);
            out[l].assign(r.begin(), r.end());
        }
        return out;
    }
    void check(const char* where) {
        if (!current_) {
            return;
        }
        for (int l = 0; l < kLayers; ++l) {
            const std::span<const int> r = moe_.cache().residency(l);
            if (!std::equal(r.begin(), r.end(), (*current_)[l].begin(), (*current_)[l].end())) {
                if (mismatches++ == 0) {
                    first_mismatch = std::format("step {}, {}, layer {}", steps - 1, where, l);
                }
                return;
            }
        }
    }

    ttiom::MoeStep& moe_;
    const std::atomic<bool>& done_;
    std::optional<Snapshot> current_;
};

}  // namespace

// Two 40-layer stacks, one at a time, each with the full Host Cache's ≈ 2-min fill, the "auto" initial load, then
// kOverlapReps × (s2's prefill and kOverlapDecodes decodes): minutes, the opt-in `model` entry moe_overlap. On the
// 8 GiB Host Cache with no fill the qualifying steps are bound by demand reads and overlap saves nothing
// (MOE-OVERLAP-LAYER-BOUND). The bound uses the fastest overlap = false rep under the other-process CPU gate, since
// load only slows a rep; a baseline loaded in all its reps fails as loaded (MOE-OVERLAP-BASELINE-LOAD).
TEST_CASE("overlap") {
    (void)moe::model_dir();  // the exit 77 before the device opens
    const std::filesystem::path dir = std::filesystem::temp_directory_path();
    const std::filesystem::path off_path = dir / std::format("moe_overlap_{}_off.trace", ::getpid());
    const std::filesystem::path on_path = dir / std::format("moe_overlap_{}_on.trace", ::getpid());
    const OverlapRun off_run = run_overlap(false, off_path);
    const OverlapRun on_run = run_overlap(true, on_path);
    const Chosen c = choose(off_run, on_run, "moe_overlap");
    const OverlapRep& off = off_run.reps[c.off];
    const OverlapRep& on = on_run.reps[c.on];
    print_layers("moe_overlap", off, on);
    bool ok = reproducible(off_run, on_run);
    const auto expect = [&](bool v) {
        ok = ok && v;
        return v;
    };

    const Medians a = medians(off);
    const Medians b = medians(on);
    const double bound = a.layer - (0.7 * a.min_device_cpu);
    std::cout << std::fixed << std::setprecision(3) << "moe_overlap: median layer_ms overlap " << b.layer
              << ", overlap = false " << a.layer << ", min(device_ms, cpu_ms) " << a.min_device_cpu << " (cpu " << a.cpu
              << ", device " << a.device << "); bound " << bound << ", margin " << bound - b.layer << std::defaultfloat
              << "\n";
    expect(baseline_quiet(off_run, c.gated));
    CHECK_MESSAGE(
        expect(b.layer <= bound),
        "median layer_ms with overlap " << b.layer << " > " << bound << " (" << machine_state() << ")");
    if (ok) {
        std::filesystem::remove(off_path);
        std::filesystem::remove(on_path);
    }
}

// overlap on the miss path (KitHost::small: 8 GiB Host Cache, no fill, every non-Hot expert Offline until a step reads
// it): two 40-layer stacks, one at a time, each with one rep (a second would read through the Host Cache the first
// warmed), ≈ 6 min, the opt-in `model` entry moe_overlap_miss. The qualifying steps are bound by demand reads from the
// Model Directory and the overlapped Cold job is ≈ 0.9 ms slower (cause open: MOE-OVERLAP-MISS-PATH findings.md), so
// overlap saves nothing here; the bounds catch a loss beyond kMissLoss and overlap no longer hiding the device time.
TEST_CASE("overlap_miss") {
    (void)moe::model_dir();  // the exit 77 before the device opens
    constexpr const char* tag = "moe_overlap_miss";
    const OverlapCase miss{.host = moe::KitHost::small, .reps = 1, .tag = tag};
    const std::filesystem::path dir = std::filesystem::temp_directory_path();
    const std::filesystem::path off_path = dir / std::format("moe_overlap_miss_{}_off.trace", ::getpid());
    const std::filesystem::path on_path = dir / std::format("moe_overlap_miss_{}_on.trace", ::getpid());
    const OverlapRun off_run = run_overlap(false, off_path, miss);
    const OverlapRun on_run = run_overlap(true, on_path, miss);
    const Chosen c = choose(off_run, on_run, tag);
    const OverlapRep& off = off_run.reps[c.off];
    const OverlapRep& on = on_run.reps[c.on];
    print_layers(tag, off, on);
    bool ok = reproducible(off_run, on_run);
    const auto expect = [&](bool v) {
        ok = ok && v;
        return v;
    };

    const Medians a = medians(off);
    const Medians b = medians(on);
    const double gap_off = median_gap(off), gap_on = median_gap(on);
    const double loss_bound = a.layer + (kMissLoss * a.device);
    const double hide_bound = gap_off - (kMissHide * a.device);
    std::cout << std::fixed << std::setprecision(3) << tag << ": median layer_ms overlap " << b.layer
              << ", overlap = false " << a.layer << ", device " << a.device << " (cpu " << a.cpu << " | " << b.cpu
              << "); no loss: bound " << loss_bound << ", margin " << loss_bound - b.layer << "; layer − cpu overlap "
              << gap_on << ", overlap = false " << gap_off << ", hidden: bound " << hide_bound << ", margin "
              << hide_bound - gap_on << std::defaultfloat << "\n";
    expect(baseline_quiet(off_run, c.gated));
    // One overlap rep, so no fastest-of-reps protects it: load during it slows the Cold job's demand reads (2.55 other
    // busy CPUs gave +0.76 ms, MOE-OVERLAP-MISS-PATH) and would read as a loss.
    CHECK_MESSAGE(
        expect(on.other_cpus < kLoadedCpus),
        "overlap rep loaded: other processes' busy CPUs " << on.other_cpus << " (" << on.state_end << "); rerun quiet");
    CHECK_MESSAGE(
        expect(b.layer <= loss_bound),
        "median layer_ms with overlap " << b.layer << " > " << loss_bound << " (overlap = false " << a.layer << " + "
                                        << kMissLoss << " × device " << a.device << "; " << machine_state() << ")");
    CHECK_MESSAGE(
        expect(gap_on <= hide_bound),
        "median layer_ms − cpu_ms with overlap "
            << gap_on << " > " << hide_bound << " (overlap = false " << gap_off << " − " << kMissHide << " × device "
            << a.device << "): overlap no longer hides the device time (" << machine_state() << ")");
    if (ok) {
        std::filesystem::remove(off_path);
        std::filesystem::remove(on_path);
    }
}

// One 40-layer stack and requests until the "auto" initial load has ended, then one more: minutes, the opt-in
// `model` entry moe_initial_load.
TEST_CASE("initial_load") {
    (void)moe::model_dir();  // the exit 77 before the device opens
    std::vector<std::string> notes;
    const std::vector<int> pools = moe::clamp_pools({kLoadPool}, moe::pool_cpus_available(), &notes);
    for (const std::string& note : notes) {
        std::cout << "moe_initial_load: " << note << '\n';
    }
    if (pools.empty()) {
        std::cerr << "skipped: no pool fits the affinity\n";
        std::exit(77);
    }
    const int load_pool = pools.front();
    std::cout << "moe_initial_load: start: " << machine_state() << "; pool " << load_pool << ", parts of "
              << load_cache().part_bytes << " B, writes " << (load_cache().write_bytes >> 10) << " KiB\n";
    std::atomic<bool> done{false};
    std::mutex mu;
    std::optional<ttiom::InitialLoadReport> report;

    // KitHost::full: on the small Host Cache every step's demand reads go before the load's Promotion reads on the one
    // drive, so the load never ended within the entry's timeout (OFFLINE-MISS/ENGINE-CAPS).
    auto kit = kit_or_skip(
        {.moe = {.reproducible = false, .overlap = true},
         .cache = load_cache(),
         .pool_size = load_pool,
         .host = moe::KitHost::full});
    ObservingHook obs(kit->step(), done);
    const auto t_open = Clock::now();
    moe::MoeStack stack(
        device(),
        moe::model_dir(),
        std::move(kit),
        {.config = {.context_length = kContext, .chunk_tokens = kChunk},
         .hook = &obs,
         .initial_load = moe::InitialLoad::None});
    const double open_s = std::chrono::duration<double>(Clock::now() - t_open).count();
    const auto t_load = Clock::now();
    stack.moe().load_initial_experts(false, [&](const ttiom::InitialLoadReport& r) {
        {
            const std::lock_guard lock(mu);
            report = r;
        }
        done.store(true);
    });

    int decodes_in_load = 0, requests = 0;
    double longest = 0;
    std::vector<double> prefill_in, prefill_after, decode_in, decode_after;
    const std::vector<std::int32_t> prompt = s2_prompt();
    const auto timed = [&](auto&& step, std::vector<double>& in, std::vector<double>& after, bool is_decode) {
        const bool in_load = !done.load();
        const auto t0 = Clock::now();
        const std::int32_t t = step();
        const double ms = ms_since(t0);
        longest = std::max(longest, ms);
        CHECK_MESSAGE(ms < kHangMs, "a step took " << ms << " ms");
        (in_load ? in : after).push_back(ms);
        decodes_in_load += (in_load && is_decode) ? 1 : 0;
        return t;
    };
    bool last = false;
    while (true) {
        last = done.load();  // the request after the one during which done ran is the last
        stack.reset();
        std::int32_t t = timed([&] { return stack.prefill(prompt); }, prefill_in, prefill_after, false);
        for (int i = 0; i < kLoadDecodes; ++i) {
            t = timed([&] { return stack.decode(t); }, decode_in, decode_after, true);
        }
        ++requests;
        if (last) {
            break;
        }
    }

    REQUIRE(done.load());
    const ttiom::InitialLoadReport r = [&] {
        const std::lock_guard lock(mu);
        return *report;
    }();
    std::cout << std::fixed << std::setprecision(1) << "moe_initial_load: open " << open_s << " s; initial load "
              << r.ms << " ms, " << r.experts << " experts, " << r.failed << " failed (wall from start "
              << ms_since(t_load) << " ms at the end)\n"
              << "moe_initial_load: " << requests << " requests; decode steps during the load " << decodes_in_load
              << "; prefill ms during/after " << median(prefill_in) << " / " << median(prefill_after)
              << ", median decode ms during/after " << median(decode_in) << " / " << median(decode_after)
              << "; longest step " << longest << " ms\n"
              << "moe_initial_load: " << obs.steps << " begins, " << obs.changing_begins << " changed residency ("
              << obs.changing_in_load << " during the load), " << obs.mismatches << " snapshots outside begin changed"
              << std::defaultfloat << "\n"
              << "moe_initial_load: end: " << machine_state() << "\n";
    CHECK(r.failed == 0);
    CHECK_MESSAGE(
        decodes_in_load >= kMinLoadDecodes,
        decodes_in_load << " decode steps during the load (" << machine_state() << ")");
    CHECK_MESSAGE(obs.mismatches == 0, "residency changed outside begin, first at " << obs.first_mismatch);
    CHECK(obs.changing_in_load > 0);
}
