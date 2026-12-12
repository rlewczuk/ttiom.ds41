// SPDX-License-Identifier: Apache-2.0

// segment_profile (docs/PERF.md § Segment profiles): runs the Traced Segments of the Model Directory's 40-layer stack
// (Config{} or the options' sessions and context; the Model's target, profile_target.hpp: DeepSeek with a zero MoE
// hook, Qwen with every Routed Expert Hot), one Session decoding alone at a chosen slot and position, or prefilling
// eager chunks, under tt-metal's device profiler and writes a run directory for python -m ttiom.perf.segment_report.
// It records what the profiler measures and does no timing analysis of its own.
// Its own main: it strips the runner's options, sets the profiler's environment and runs itself again (tt-metal reads
// TT_METAL_PROFILER_DIR in static initializers), then doctest runs the one case, so dense::device() and its
// close-at-run-end listener work as in every DENSE binary.

#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest/doctest.h>

#include <fcntl.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>
#include <tools/profiler/op_profiler_serialize.hpp>
#include <tracy/Tracy.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/experimental/profiler.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/profiler_optional_metadata.hpp>
#include <tt-metalium/tt_metal.hpp>
#include <ttnn/core.hpp>
#include <ttnn/operations/trace.hpp>

#include "dense/testing.hpp"
#include "dense/trace.hpp"
#include "model_stack.hpp"
#include "profile_target.hpp"
#include "test_paths.hpp"
#include "test_times.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/engine/model.hpp"
#include "ttiom/perf/breakdown.hpp"

extern char** environ;  // NOLINT(readability-redundant-declaration): posix_spawn's envp

namespace {

namespace dense = ttiom::test::dense;
namespace tp = ttiom::test::perf;
using ttiom::dense::SegmentId;
using json = nlohmann::json;
using clock_type = std::chrono::steady_clock;

// all: both, then prefill.
enum class RunMode : std::uint8_t { replay, step, both, prefill, all };
constexpr std::array<const char*, 5> kModeNames = {"replay", "step", "both", "prefill", "all"};

struct Options {
    RunMode mode = RunMode::both;
    int replays = 5, steps = 8, warmup = 3, chunks = 1;
    std::optional<std::string> segments;  // nullopt: the target's default
    bool profiler = true, tracy = false, list = false;
    std::optional<std::filesystem::path> out, model_dir;
    int program_support =
        20000;  // TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT: programs per core between reads (a step: 13,143)
    int sessions = 1, slot = 0, position = 0;  // the measured Session: its slot and its first Decode position
    std::int64_t context = ttiom::dense::Config{}.context_length;
    bool zero_engram = false, jump = false;  // jump: --position-fill jump
};

Options options;
// The two-process fill (docs/PERF.md § Options --position): a profiled run at P > 0 whose target hands a Session
// over (handover) has its fill run first by this program again with --profiler off (the fill child, marked by the
// internal TTIOM_SEGMENT_PROFILE_FILL), which saves the Session at P into <out>/fill/state.bin; the profiled process
// loads it instead of filling, so no fill program reaches the profiler.
bool handover = false, fill_child = false;
std::vector<std::string> args_seen;  // the runner's options as given, for config.json
std::unique_ptr<tp::ProfileTarget> target;
int n_layers = 0;  // target->layers()

bool decodes() { return options.mode != RunMode::prefill; }
bool prefills() { return options.mode == RunMode::prefill || options.mode == RunMode::all; }

int to_int(const std::string& option, const std::string& value, int min = 1) {
    std::size_t used = 0;
    int n = 0;
    try {
        n = std::stoi(value, &used);
    } catch (const std::exception&) {
        used = 0;
    }
    if (used != value.size() || n < min) {
        throw std::invalid_argument(
            option + " needs " + (min == 0 ? "a non-negative" : "a positive") + " integer, not '" + value + "'");
    }
    return n;
}

// Takes the runner's options out of `args`; what is left goes to doctest.
std::vector<std::string> parse_options(const std::vector<std::string>& args) {
    std::vector<std::string> rest;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        const auto value = [&]() -> std::string {
            if (i + 1 >= args.size()) {
                throw std::invalid_argument(a + " needs a value");
            }
            args_seen.push_back(a + " " + args[i + 1]);
            return args[++i];
        };
        if (a == "--mode") {
            const std::string v = value();
            const auto* it = std::find(kModeNames.begin(), kModeNames.end(), v);
            if (it == kModeNames.end()) {
                throw std::invalid_argument("--mode is replay, step, both, prefill or all, not '" + v + "'");
            }
            options.mode = static_cast<RunMode>(it - kModeNames.begin());
        } else if (a == "--replays") {
            options.replays = to_int(a, value());
        } else if (a == "--steps") {
            options.steps = to_int(a, value());
        } else if (a == "--warmup") {
            options.warmup = to_int(a, value());
        } else if (a == "--chunks") {
            options.chunks = to_int(a, value());
        } else if (a == "--position-fill") {
            const std::string v = value();
            if (v != "prefill" && v != "jump") {
                throw std::invalid_argument("--position-fill is prefill or jump, not '" + v + "'");
            }
            options.jump = v == "jump";
        } else if (a == "--model-dir") {
            options.model_dir = value();
        } else if (a == "--segments") {
            options.segments = value();
        } else if (a == "--profiler") {
            const std::string v = value();
            if (v != "on" && v != "off") {
                throw std::invalid_argument("--profiler is on or off, not '" + v + "'");
            }
            options.profiler = v == "on";
        } else if (a == "--program-support") {
            options.program_support = to_int(a, value());
        } else if (a == "--sessions") {
            options.sessions = to_int(a, value());
        } else if (a == "--context") {
            options.context = to_int(a, value());
        } else if (a == "--slot") {
            options.slot = to_int(a, value(), 0);
        } else if (a == "--position") {
            options.position = to_int(a, value(), 0);
        } else if (a == "--engram") {
            const std::string v = value();
            if (v != "real" && v != "zero") {
                throw std::invalid_argument("--engram is real or zero, not '" + v + "'");
            }
            options.zero_engram = v == "zero";
        } else if (a == "--out") {
            options.out = value();
        } else if (a == "--tracy") {
            options.tracy = true;
            args_seen.push_back(a);
        } else if (a == "--list") {
            options.list = true;
            args_seen.push_back(a);
        } else {
            rest.push_back(a);
        }
    }
    return rest;
}

// --segments: "all"; "layers=0,2,20" (A_L and B_L of those layers, then H); or a list of A_<L>, B_<L>, H, A_*, B_*.
// In segment_order(n_layers), each once.
std::vector<SegmentId> parse_segments(std::string_view text) {
    const auto layer_of = [&](std::string_view s) {
        int L = -1;
        try {
            std::size_t used = 0;
            L = std::stoi(std::string(s), &used);
            if (used != s.size()) {
                L = -1;
            }
        } catch (const std::exception&) {
            L = -1;
        }
        if (L < 0 || L >= n_layers) {
            throw std::invalid_argument(
                "--segments: '" + std::string(s) + "' is not a layer in 0.." + std::to_string(n_layers - 1));
        }
        return L;
    };
    const auto split = [](std::string_view s) {
        std::vector<std::string_view> parts;
        while (true) {
            const auto comma = s.find(',');
            parts.push_back(s.substr(0, comma));
            if (comma == std::string_view::npos) {
                return parts;
            }
            s.remove_prefix(comma + 1);
        }
    };
    std::set<std::pair<int, int>> chosen;  // (layer, kind): segment_order(n_layers)'s order
    const auto add = [&](SegmentId id) { chosen.emplace(id.layer, static_cast<int>(id.kind)); };
    if (text == "all") {
        for (const SegmentId id : ttiom::dense::segment_order(n_layers)) {
            add(id);
        }
    } else if (text.starts_with("layers=")) {
        for (const std::string_view s : split(text.substr(7))) {
            const int L = layer_of(s);
            add({.kind = SegmentId::Kind::A, .layer = L});
            add({.kind = SegmentId::Kind::B, .layer = L});
        }
        add({.kind = SegmentId::Kind::H, .layer = n_layers});
    } else {
        for (const std::string_view s : split(text)) {
            if (s == "H") {
                add({.kind = SegmentId::Kind::H, .layer = n_layers});
            } else if (s.size() > 2 && (s[0] == 'A' || s[0] == 'B') && s[1] == '_') {
                const auto kind = s[0] == 'A' ? SegmentId::Kind::A : SegmentId::Kind::B;
                if (s.substr(2) == "*") {
                    for (int L = 0; L < n_layers; ++L) {
                        add({.kind = kind, .layer = L});
                    }
                } else {
                    add({.kind = kind, .layer = layer_of(s.substr(2))});
                }
            } else {
                throw std::invalid_argument(
                    "--segments: '" + std::string(s) + "' is none of A_<layer>, B_<layer>, H, A_*, B_*, all, layers=…");
            }
        }
    }
    std::vector<SegmentId> out;
    out.reserve(chosen.size());
    for (const auto& [L, kind] : chosen) {
        out.push_back({.kind = static_cast<SegmentId::Kind>(kind), .layer = L});
    }
    return out;
}

// The target's kind; "head" for H.
std::string layer_kind(SegmentId id) { return id.kind == SegmentId::Kind::H ? "head" : target->layer_kind(id.layer); }

ttiom::dense::Config stack_config() { return {.context_length = options.context, .sessions = options.sessions}; }

int n_steps() { return options.mode == RunMode::replay || !decodes() ? 0 : options.steps; }
int n_replays() { return options.mode == RunMode::step || !decodes() ? 0 : options.replays; }

// The Decode positions a run takes from --position: the warm-ups, the steps and the replays' base step.
std::int64_t decode_positions() {
    if (!decodes()) {
        return 0;
    }
    return options.warmup + n_steps() + (n_replays() > 0 ? 1 : 0);
}

// The positions the prefill mode takes from --position: its chunks (a warm-up chunk runs at --position too).
std::int64_t prefill_positions() {
    return prefills() ? static_cast<std::int64_t>(options.chunks) * stack_config().chunk_tokens : 0;
}

tp::TargetOptions target_options() {
    return {
        .sessions = options.sessions,
        .context = options.context,
        .zero_engram = options.zero_engram,
        .jump = options.jump};
}

void check_session_options() {
    if (options.sessions > ttiom::dense::kMaxSessions) {
        throw std::invalid_argument("--sessions is at most " + std::to_string(ttiom::dense::kMaxSessions));
    }
    if (options.slot >= options.sessions) {
        throw std::invalid_argument(
            "--slot " + std::to_string(options.slot) + " is not below --sessions " + std::to_string(options.sessions));
    }
    if (options.position + decode_positions() > options.context) {
        throw std::invalid_argument(
            "--position " + std::to_string(options.position) + " + " + std::to_string(decode_positions()) +
            " Decode positions exceed --context " + std::to_string(options.context));
    }
    if (options.position + prefill_positions() > options.context) {
        throw std::invalid_argument(
            "--position " + std::to_string(options.position) + " + " + std::to_string(prefill_positions()) +
            " prefill positions exceed --context " + std::to_string(options.context));
    }
    target->check(target_options());
}

// The Model Directory's target, by its manifest's Model: the only place the runner names a Model. Exit 77 (ctest's
// skip) while the directory holds no manifest.json, as dense::model_dir().
std::unique_ptr<tp::ProfileTarget> make_target(const std::filesystem::path& dir) {
    if (!std::filesystem::exists(dir / "manifest.json")) {
        std::cerr << "skipped: no " << (dir / "manifest.json").string() << "\n";
        std::exit(77);
    }
    const std::string name = json::parse(std::ifstream(dir / "manifest.json")).at("model").get<std::string>();
    const std::string_view id = ttiom::engine::model_for_manifest(name).id();
    using Factory = std::unique_ptr<tp::ProfileTarget> (*)(const std::filesystem::path&, const tp::TargetOptions&);
    constexpr std::array<std::pair<std::string_view, Factory>, 2> kTargets = {{
        {"deepseek", &tp::make_deepseek_target},
        {"qwen4", &tp::make_qwen4_target},
    }};
    for (const auto& [model, make] : kTargets) {
        if (model == id) {
            return make(dir, target_options());
        }
    }
    throw std::invalid_argument("segment_profile: no target for the Model " + std::string(id));
}

std::string command_output(const std::string& command) {
    std::string out;
    if (FILE* pipe = ::popen(command.c_str(), "r")) {  // NOLINT(cert-env33-c): fixed commands, no user input
        std::array<char, 256> buffer{};
        while (std::fgets(buffer.data(), buffer.size(), pipe) != nullptr) {
            out += buffer.data();
        }
        ::pclose(pipe);
    }
    while (!out.empty() && (out.back() == '\n' || out.back() == ' ')) {
        out.pop_back();
    }
    return out;
}

std::string ttiom_commit() {
    const std::string git = "git -C '" TTIOM_SOURCE_DIR "' ";
    std::string commit = command_output(git + "rev-parse HEAD 2>/dev/null");
    if (!command_output(git + "status --porcelain --untracked-files=no 2>/dev/null").empty()) {
        commit += "-dirty";
    }
    return commit;
}

// The profiler's environment: set (on) or unset (off), before the first tt-metal call.
json set_profiler_env(const std::filesystem::path& out) {
    const std::vector<std::pair<std::string, std::string>> vars = {
        {"TT_METAL_DEVICE_PROFILER", "1"},
        {"TT_METAL_PROFILER_TRACE_TRACKING", "1"},
        {"TT_METAL_PROFILER_CPP_POST_PROCESS", "1"},
        // Each read appends its programs to cpp_device_perf_report.csv and to GetLatestProgramsPerfData(); without it
        // a read only collects, and the report is written once when the device closes.
        {"TT_METAL_PROFILER_MID_RUN_DUMP", "1"},
        {"TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT", std::to_string(options.program_support)},
        {"TT_METAL_PROFILER_DIR", (out / "profiler").string()},
        // The device zones are in the report; pushed to Tracy as well they would only grow the capture.
        {"TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY", "1"},
        // profile_log_device.csv, every marker of every core: 22.7 GB for the default selection. The report comes
        // from the C++ post-processing, which this does not turn off.
        {"TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES", "1"},
        {"TTNN_OP_PROFILER", "1"},  // op names (the report's OP NAME) and, under Tracy, the ops' attributes
        // One full op message per call, so each call's attributes are its own: a cached message names only the op's
        // hash, which leaves the shapes out.
        {"TT_METAL_PROFILER_NO_CACHE_OP_INFO", "1"},
    };
    json env = json::object();
    for (const auto& [name, value] : vars) {
        if (options.profiler) {
            ::setenv(name.c_str(), value.c_str(), 1);
            env[name] = value;
        } else {
            ::unsetenv(name.c_str());
        }
    }
    for (const char* name : {"TRACY_PORT", "TRACY_SYMBOL_OFFLINE_RESOLVE"}) {
        if (const char* v = std::getenv(name)) {
            env[name] = v;
        }
    }
    return env;
}

// tracy-capture on $TRACY_PORT into <out>/run.tracy, its output in <out>/tracy-capture.log; it ends after this
// process exits (the summarizer waits for it). It keeps no descriptor of ours, so no lock outlives the runner.
pid_t spawn_tracy_capture(const std::filesystem::path& out) {
    const char* bin = std::getenv("TRACY_BIN_DIR");
    const char* port = std::getenv("TRACY_PORT");
    if (bin == nullptr || port == nullptr) {
        throw std::runtime_error("--tracy needs TRACY_BIN_DIR (machine.env) and TRACY_PORT (set at process start)");
    }
    const std::string exe = (std::filesystem::path(bin) / "tracy-capture").string();
    const std::string file = (out / "run.tracy").string(), log = (out / "tracy-capture.log").string();
    std::vector<std::string> argv_s = {exe, "-o", file, "-f", "-p", port};
    std::vector<char*> argv;
    argv.reserve(argv_s.size() + 1);
    for (std::string& s : argv_s) {
        argv.push_back(s.data());
    }
    argv.push_back(nullptr);
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addopen(&actions, 0, "/dev/null", O_RDONLY, 0);
    posix_spawn_file_actions_addopen(&actions, 1, log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    posix_spawn_file_actions_adddup2(&actions, 1, 2);
    posix_spawn_file_actions_addclosefrom_np(&actions, 3);
    pid_t pid = 0;
    const int rc = posix_spawn(&pid, exe.c_str(), &actions, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    if (rc != 0) {
        throw std::runtime_error("cannot start " + exe + ": " + std::strerror(rc));
    }
    return pid;
}

// This process's Tracy client already listens on TRACY_PORT: its socket must not outlive the exec, or tracy-capture
// connects to it instead of the new process's client.
void close_sockets_on_exec() {
    for (const auto& entry : std::filesystem::directory_iterator("/proc/self/fd")) {
        const int fd = std::stoi(entry.path().filename().string());
        struct stat st{};
        if (fd > 2 && ::fstat(fd, &st) == 0 && S_ISSOCK(st.st_mode)) {
            ::fcntl(fd, F_SETFD, ::fcntl(fd, F_GETFD) | FD_CLOEXEC);
        }
    }
}

// The fill child: this program with `args` and --profiler off into <out>/fill, waited for; std::runtime_error when it
// fails. Before the re-exec, so the device is not open here; the child opens it and closes it before it exits.
void run_fill_child(const std::vector<std::string>& args, const std::filesystem::path& out) {
    std::vector<std::string> child = args;
    child.insert(child.end(), {"--profiler", "off", "--out", (out / "fill").string()});  // last wins
    std::vector<char*> argv = {const_cast<char*>("/proc/self/exe")};
    for (std::string& s : child) {
        argv.push_back(s.data());
    }
    argv.push_back(nullptr);
    ::unsetenv("TTIOM_SEGMENT_PROFILE_ARGS");  // in args already
    ::setenv("TTIOM_SEGMENT_PROFILE_FILL", "1", 1);
    close_sockets_on_exec();
    pid_t pid = 0;
    const int rc = posix_spawn(&pid, "/proc/self/exe", nullptr, nullptr, argv.data(), environ);
    ::unsetenv("TTIOM_SEGMENT_PROFILE_FILL");
    if (rc != 0) {
        throw std::runtime_error(std::string("cannot start the fill process: ") + std::strerror(rc));
    }
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            throw std::runtime_error(std::string("waitpid on the fill process: ") + std::strerror(errno));
        }
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        throw std::runtime_error(
            "the fill process failed (" +
            (WIFEXITED(status) ? "exit " + std::to_string(WEXITSTATUS(status))
                               : "signal " + std::to_string(WTERMSIG(status))) +
            ")");
    }
}

struct Run {
    std::filesystem::path out;
    json config;
    pid_t tracy_pid = 0;
};

Run run_setup;

// The runner's MoE hook over the target's (DeepSeek's zero hook, Qwen's MoeStep). It reads the profiler after every
// second B_L that runs eagerly while `reading` (open's warm-ups and the prefill warm-up chunk; a fill chunk is drained
// once after it instead), so their thousands of eager programs never fill the profiler's buffers; never inside a
// capture, and never in a replay, which calls no hook. While recording a profiled prefill chunk it notes the next
// program's runtime id at the run call (run_start, before LayerStack::run: a Session restarted at position 0 is reset
// inside it) and at each boundary hook call (begin, route, cold, end), which bracket the segments, and opens a Tracy
// zone ttiom.hook.<name> ("chunk:<c> layer:<L>") around each.
class ProfileMoe final : public tp::ForwardingMoe {
public:
    struct Mark {
        std::string hook;
        int layer;
        std::int64_t id;  // ttnn's next device operation id: the next program's base runtime id
    };

    void prepare(const ttiom::dense::Context& ctx) override {
        device_ = &ctx.device;
        ForwardingMoe::prepare(ctx);
    }
    void run_start() {
        ZoneNamedN(zone, "ttiom.hook.run", chunk_ >= 0);
        const std::string text = mark("run", -1);
        ZoneTextV(zone, text.c_str(), text.size());
    }
    void begin(const ttiom::dense::Step& s) override {
        ZoneNamedN(zone, "ttiom.hook.begin", chunk_ >= 0);
        const std::string text = mark("begin", -1);
        ZoneTextV(zone, text.c_str(), text.size());
        ForwardingMoe::begin(s);
    }
    void end(const ttiom::dense::Step& s) override {
        ZoneNamedN(zone, "ttiom.hook.end", chunk_ >= 0);
        const std::string text = mark("end", -1);
        ZoneTextV(zone, text.c_str(), text.size());
        ForwardingMoe::end(s);
    }
    int route(const ttiom::dense::MoeInput& in) override {
        ZoneNamedN(zone, "ttiom.hook.route", chunk_ >= 0);
        const std::string text = mark("route", in.layer);
        ZoneTextV(zone, text.c_str(), text.size());
        const int variant = ForwardingMoe::route(in);
        routed[in.layer] = variant;
        return variant;
    }
    void cold(const ttiom::dense::MoeInput& in) override {
        ZoneNamedN(zone, "ttiom.hook.cold", chunk_ >= 0);
        const std::string text = mark("cold", in.layer);
        ZoneTextV(zone, text.c_str(), text.size());
        ForwardingMoe::cold(in);
    }
    void hot(const ttiom::dense::MoeDeviceInput& in) override {
        ForwardingMoe::hot(in);
        if (reading && in.layer % 2 == 1 && !device_->mesh_command_queue(0).trace_id().has_value()) {
            tt::tt_metal::ReadMeshDeviceProfilerResults(
                *device_,
                tt::tt_metal::ProfilerReadState::NORMAL,
                ProfilerOptionalMetadata(tt::tt_metal::op_profiler::runtime_id_to_opname_.export_map()));
        }
    }

    void record(int chunk) {
        chunk_ = chunk;
        marks_.clear();
    }
    std::vector<Mark> stop() {
        chunk_ = -1;
        return std::exchange(marks_, {});
    }

    bool reading = false;
    std::map<int, int> routed;  // per layer, the variant of segment B_L its last route returned

private:
    // The zone's text while recording; empty, and nothing noted, otherwise.
    std::string mark(const char* hook, int layer) {
        if (chunk_ < 0) {
            return {};
        }
        marks_.push_back({hook, layer, ttnn::CoreIDs::instance().get_device_operation_id()});
        return "chunk:" + std::to_string(chunk_) + " layer:" + std::to_string(layer);
    }

    ttnn::MeshDevice* device_ = nullptr;
    int chunk_ = -1;
    std::vector<Mark> marks_;
};

// The segments of a recorded chunk as [first, end) report ids (GLOBAL CALL COUNT: the runtime id encoded with the
// device id): A_0 from the run call (the step's head: a restarted Session's reset, the P tables, E0) to route(0), B_L
// from route(L) to cold(L), A_{L+1} from cold(L) to route(L + 1), H from cold(last) to end. Readbacks and writes are no
// programs, so every program of the chunk falls in one range.
json segment_ops(const std::vector<ProfileMoe::Mark>& marks, std::uint32_t device_id) {
    const auto at = [&](const std::string& hook, int layer) {
        const auto it = std::find_if(
            marks.begin(), marks.end(), [&](const ProfileMoe::Mark& m) { return m.hook == hook && m.layer == layer; });
        if (it == marks.end()) {
            throw std::runtime_error("segment_profile: no " + hook + " hook call for layer " + std::to_string(layer));
        }
        return tt::tt_metal::detail::EncodePerDeviceProgramID(static_cast<std::uint32_t>(it->id), device_id);
    };
    const int last = n_layers - 1;
    json ops = json::object();
    ops["A_0"] = {at("run", -1), at("route", 0)};
    for (int L = 0; L < n_layers; ++L) {
        ops["B_" + std::to_string(L)] = {at("route", L), at("cold", L)};
        if (L < last) {
            ops["A_" + std::to_string(L + 1)] = {at("cold", L), at("route", L + 1)};
        }
    }
    ops["H"] = {at("cold", last), at("end", -1)};
    return ops;
}

// The Breakdown's totals between two points, by component name.
json breakdown_delta(const ttiom::perf::Totals& after, const ttiom::perf::Totals& before) {
    const ttiom::perf::Totals d = after - before;
    json j = json::object();
    for (std::size_t i = 0; i < ttiom::perf::kParts; ++i) {
        j[std::string(ttiom::perf::kPartNames[i])] = d.ms[i];
    }
    j["writes"] = d.writes;
    j["readbacks"] = d.readbacks;
    return j;
}

// layer_events of the chunk's one step: per Event, its ms after each layer's L1 readback returned (null: not reached).
json layer_events(std::vector<ttiom::perf::SegmentTimes> steps) {
    if (steps.size() != 1) {
        throw std::runtime_error("segment_profile: a chunk made " + std::to_string(steps.size()) + " Breakdown steps");
    }
    json j = json::object();
    for (std::size_t e = 0; e < ttiom::perf::kEvents; ++e) {
        json per_layer = json::array();
        for (const auto& layer : steps.front().events) {
            const float ms = layer[e];
            per_layer.push_back(std::isnan(ms) ? json(nullptr) : json(ms));
        }
        j[std::string(ttiom::perf::kEventNames[e])] = per_layer;
    }
    return j;
}

std::size_t report_rows(const std::filesystem::path& out) {
    std::ifstream in(out / "profiler" / ".logs" / "cpp_device_perf_report.csv");
    std::size_t lines = 0;
    for (std::string line; std::getline(in, line);) {
        ++lines;
    }
    return lines == 0 ? 0 : lines - 1;  // the header
}

// One read of the profiler: the report's rows it appended, the (trace, session) pairs of its traced programs and the
// count of its untraced ones.
json read_profiler(ttnn::MeshDevice& device, const std::filesystem::path& out, std::size_t& rows_before) {
    if (!options.profiler) {
        return {{"rows", nullptr}, {"sessions", json::array()}, {"untraced", 0}};
    }
    tt::tt_metal::ReadMeshDeviceProfilerResults(
        device,
        tt::tt_metal::ProfilerReadState::NORMAL,
        ProfilerOptionalMetadata(tt::tt_metal::op_profiler::runtime_id_to_opname_.export_map()));
    std::set<std::pair<std::uint64_t, std::uint64_t>> sessions;
    std::size_t untraced = 0;
    for (const auto& [chip, programs] : tt::tt_metal::experimental::GetLatestProgramsPerfData()) {
        for (const auto& p : programs) {
            const auto& uid = p.program_execution_uid;
            if (uid.trace_id == tt::tt_metal::experimental::INVALID_NUM_PROGRAM_EXECUTION_UID) {
                ++untraced;
            } else {
                sessions.emplace(uid.trace_id, uid.trace_id_counter);
            }
        }
    }
    const std::size_t rows_after = report_rows(out);
    json j = {{"rows", {rows_before, rows_after}}, {"sessions", sessions}, {"untraced", untraced}};
    rows_before = rows_after;
    return j;
}

// A --position-fill prefill fill in this process (--profiler off, the fill child, a target without a handover), not
// recorded under the profiler. Each drained marker still costs tt-metal's processing and a Tracy zone (≈ 15 s and
// ≈ 1.1 GB of capture per Qwen chunk), so a target that can hand its Session over runs the fill in a child. Under the
// profiler, while it lives, ttnn's op messages are off (no
// TT_DNN_DEVICE_OP zones and no op-name map inserts, so the map stops growing) and the report is moved aside, so the
// fill's drains append to a report of their own, removed at the end with the earlier report put back; the `rows`
// counts of the phases before and after stay valid. Each drain is a read without op names and without a recount.
// tt-metal opens the report at every write and closes it after (profiler_analysis.cpp), and every drain is
// synchronous, so nothing is written into the moved file.
class UnrecordedFill {
public:
    UnrecordedFill(const std::filesystem::path& out, std::uintmax_t& bytes) :
        report_(out / "profiler" / ".logs" / "cpp_device_perf_report.csv"), bytes_(bytes) {
        if (!options.profiler) {
            return;
        }
        active_ = true;
        set_op_messages(false);
        kept_ = std::filesystem::exists(report_);
        if (kept_) {
            std::filesystem::rename(report_, kept());
        }
    }
    UnrecordedFill(const UnrecordedFill&) = delete;
    UnrecordedFill& operator=(const UnrecordedFill&) = delete;
    ~UnrecordedFill() {
        if (!active_) {
            return;
        }
        std::error_code ec;
        const std::uintmax_t size = std::filesystem::file_size(report_, ec);
        bytes_ += ec ? 0 : size;
        std::filesystem::remove(report_, ec);
        if (kept_) {
            std::filesystem::rename(kept(), report_, ec);
        }
        set_op_messages(true);
    }

    // One drain of the profiler's buffers after a chunk's Finish; its host ms (0 with the profiler off).
    [[nodiscard]] double drain(ttnn::MeshDevice& device) const {
        if (!active_) {
            return 0;
        }
        const auto start = clock_type::now();
        tt::tt_metal::ReadMeshDeviceProfilerResults(device, tt::tt_metal::ProfilerReadState::NORMAL);
        return std::chrono::duration<double, std::milli>(clock_type::now() - start).count();
    }

private:
    // ttnn re-reads TTNN_OP_PROFILER at every op and only ever sets its flag (op_profiler_serialize.hpp), so off needs
    // both; the variable is overwritten, never unset, so environ is not reshuffled. Called between chunks only.
    static void set_op_messages(bool on) {
        ::setenv("TTNN_OP_PROFILER", on ? "1" : "0", 1);
#if defined(TRACY_ENABLE)
        tt::tt_metal::op_profiler::op_profiler_is_enabled = on;
#endif
    }
    [[nodiscard]] std::filesystem::path kept() const {
        std::filesystem::path p = report_;
        return p += ".keep";
    }

    std::filesystem::path report_;
    std::uintmax_t& bytes_;
    bool active_ = false;
    bool kept_ = false;
};

double ms_since(clock_type::time_point start) {
    return std::chrono::duration<double, std::milli>(clock_type::now() - start).count();
}

void write_json(const std::filesystem::path& path, const json& j) { std::ofstream(path) << j.dump(1) << "\n"; }

int list_segments() {
    for (const SegmentId id : parse_segments(*options.segments)) {
        std::cout << ttiom::dense::name(id) << "\t" << layer_kind(id) << "\n";
    }
    return 0;
}

}  // namespace

// Its failures are exceptions, not doctest assertions: doctest's implementation is in this file, where clang-analyzer
// follows the assertion macros into false leaks.
TEST_CASE("segment_profile") {
    const Run& r = run_setup;
    const std::vector<SegmentId> selected = parse_segments(*options.segments);
    const int steps = n_steps(), replays = n_replays();
    const std::int64_t first = options.position, n_positions = decode_positions();
    const int chunk_tokens = stack_config().chunk_tokens;
    const std::vector<std::int32_t> tokens =
        target->tokens(static_cast<std::size_t>(first + std::max(n_positions, prefill_positions())));
    json config = r.config;
    config["load_start"] = dense::machine_state();
    if (decodes()) {
        config["decode_positions"] = {first, first + n_positions - 1};
    }
    config["fill"] = nullptr;
    write_json(r.out / "config.json", config);

    // The Breakdown of the prefill chunks: the stack's only around a measured chunk; a target's MoE hook may time
    // into it throughout (Qwen's MoeStep, as the engine's).
    ttiom::perf::Breakdown breakdown(ttiom::perf::Breakdown::Options{.layer_events = true, .layers = n_layers});
    ProfileMoe hook;
    struct Close {  // the target's stack before the hook and the Breakdown it refers to, before the device closes
        ~Close() { target.reset(); }
    } close;
    tp::TargetOptions target_opts = target_options();
    target_opts.out = r.out;
    target_opts.breakdown = &breakdown;

    const auto open_start = clock_type::now();
    hook.reading = options.profiler;
    ttiom::dense::LayerStack& stack = target->open(target_opts, hook);
    hook.reading = false;
    ttnn::MeshDevice& device = stack.device();
    auto& queue = device.mesh_command_queue(0);
    const double open_ms = ms_since(open_start);
    const auto& ids = ttiom::dense::testing::trace_ids(stack);
    if (ids.size() != static_cast<std::size_t>((2 * n_layers) + 1)) {
        throw std::runtime_error(
            "the stack holds " + std::to_string(ids.size()) + " traces, not " + std::to_string((2 * n_layers) + 1));
    }

    json segments = json::array();
    const auto order = ttiom::dense::segment_order(n_layers);
    for (std::size_t i = 0; i < order.size(); ++i) {
        const SegmentId id = order[i];
        const bool is_selected = std::any_of(
            selected.begin(), selected.end(), [&](SegmentId s) { return s.kind == id.kind && s.layer == id.layer; });
        segments.push_back(
            {{"name", ttiom::dense::name(id)},
             {"class",
              id.kind == SegmentId::Kind::A   ? "A"
              : id.kind == SegmentId::Kind::B ? "B"
                                              : "H"},
             {"layer", id.layer},
             {"layer_kind", layer_kind(id)},
             {"trace_id", *ids[i]},
             {"selected", is_selected}});
    }
    // B_L's variant captures (docs/architecture.md § 6.1): a step replays one of B_L's captures, the one route chose.
    json variants = json::array();
    for (const SegmentId id : order) {
        for (int v = 1; id.kind == SegmentId::Kind::B && v < hook.variants(id.layer); ++v) {
            const SegmentId at{.kind = id.kind, .layer = id.layer, .variant = v};
            variants.push_back(
                {{"name", ttiom::dense::name(at)},
                 {"segment", ttiom::dense::name(id)},
                 {"variant", v},
                 {"trace_id", *ttiom::dense::testing::trace_id(stack, at)}});
        }
    }

    std::size_t rows = 0;
    json phases = json::array();
    {
        json p = read_profiler(device, r.out, rows);
        p["name"] = "open";
        p["mode"] = "warmup";
        p["wall_ms"] = open_ms;
        phases.push_back(p);
    }
    bool chunk_ran = false;  // a full chunk ran since open: the chunk shape's programs are compiled
    // Rows [p, p + n) of the measured Session in one step: per-row fields at --sessions over 1, else v1's step.
    const auto run_rows = [&](ttiom::dense::Mode mode, std::int64_t p, int n) {
        const std::vector<std::int32_t> row_sessions(static_cast<std::size_t>(n), options.slot);
        std::vector<std::int64_t> row_positions(static_cast<std::size_t>(n));
        std::iota(row_positions.begin(), row_positions.end(), p);
        const std::vector<ttiom::dense::Mode> row_modes(static_cast<std::size_t>(n), mode);
        ttiom::dense::Step step{
            mode,
            std::span<const std::int32_t>(tokens).subspan(static_cast<std::size_t>(p), static_cast<std::size_t>(n)),
            p,
            ttiom::dense::Logits::None};
        if (options.sessions > 1) {
            step.sessions = row_sessions;
            step.positions = row_positions;
            step.modes = row_modes;
        }
        hook.run_start();
        stack.run(step);
        tt::tt_metal::distributed::Finish(queue);
        chunk_ran = chunk_ran || n == chunk_tokens;
    };
    // The Session at --position: its first P tokens in chunks, as alone (§ 8.2.5 rule 5: a tail of ≤ 32 rows is one
    // short-prompt part), never recorded: with a handover, loaded from the fill child's file (the fill ran there with
    // the profiler off); else in this process (UnrecordedFill: the profiler, if on, drained once after each chunk,
    // none inside it); or, with --position-fill jump, the target's jump. `again`: the Session starts over first.
    struct {
        int chunks = 0;
        double wall_ms = 0, drain_ms = 0;
        std::vector<double> chunk_wall_ms;
        std::uintmax_t report_bytes = 0;  // the unrecorded report's
        int loads = 0;                    // handover: the Session loaded from the fill child's file
        double load_ms = 0;
    } filled;
    const std::filesystem::path state_file = r.out / (fill_child ? "" : "fill") / "state.bin";
    const auto fill = [&](bool again) {
        if (again) {
            target->reset(options.slot);
        }
        if (options.jump) {
            target->jump(options.slot, first, tokens);
            return;
        }
        if (handover) {
            const auto start = clock_type::now();
            target->load(options.slot, first, state_file, tokens);
            filled.load_ms += ms_since(start);
            ++filled.loads;
            return;
        }
        const UnrecordedFill unrecorded(r.out, filled.report_bytes);
        std::int64_t pos = 0;
        for (int k = 0; pos < first; ++k) {
            const auto start = clock_type::now();
            const int n = static_cast<int>(std::min<std::int64_t>(chunk_tokens, first - pos));
            run_rows(ttiom::dense::Mode::Prefill, pos, n);
            const double drain_ms = unrecorded.drain(device);
            const double wall_ms = ms_since(start);
            phases.push_back(
                {{"name", "prefill chunk " + std::to_string(k)},
                 {"mode", "warmup"},
                 {"rows", options.profiler ? json{rows, rows} : json(nullptr)},
                 {"sessions", json::array()},
                 {"untraced", 0},
                 {"position", pos},
                 {"wall_ms", wall_ms},
                 {"drain_ms", drain_ms}});
            ++filled.chunks;
            filled.chunk_wall_ms.push_back(wall_ms);
            filled.wall_ms += wall_ms;
            filled.drain_ms += drain_ms;
            pos += n;
        }
    };

    if (fill_child) {  // the fill, then the Session at --position saved for the profiled process; nothing else
        fill(false);
        const auto save_start = clock_type::now();
        const std::uint64_t state_bytes = target->save(options.slot, first, state_file);
        const double save_ms = ms_since(save_start);
        write_json(
            r.out / "fill.json",
            {{"chunks", filled.chunks},
             {"wall_ms", filled.wall_ms},
             {"chunk_wall_ms", filled.chunk_wall_ms},
             {"open_ms", open_ms},
             {"save_ms", save_ms},
             {"state_bytes", state_bytes},
             {"load_start", config["load_start"]},
             {"load_end", dense::machine_state()}});
        std::cout << "segment_profile: fill process: " << filled.chunks << " chunks, " << filled.wall_ms
                  << " ms, saved " << state_bytes << " bytes in " << save_ms << " ms\n";
        return;
    }

    if (decodes()) {
        fill(false);
        std::int64_t pos = first;
        const auto decode = [&](std::int64_t p) { run_rows(ttiom::dense::Mode::Decode, p, 1); };
        for (int k = 0; k < options.warmup; ++k) {
            decode(pos++);
            json p = read_profiler(device, r.out, rows);
            p["name"] = "warmup step " + std::to_string(k);
            p["mode"] = "warmup";
            phases.push_back(p);
        }
        for (int k = 0; k < steps; ++k) {
            const auto start = clock_type::now();
            decode(pos++);
            const double wall = ms_since(start);
            json p = read_profiler(device, r.out, rows);
            p["name"] = "step " + std::to_string(k);
            p["mode"] = "step";
            p["step"] = k;
            p["position"] = pos - 1;
            p["wall_ms"] = wall;
            phases.push_back(p);
        }
        if (replays > 0) {
            decode(pos++);  // the state every replay starts from, as dense_stack_full's bandwidth case
            json p = read_profiler(device, r.out, rows);
            p["name"] = "replay base step";
            p["mode"] = "warmup";
            phases.push_back(p);
            for (const SegmentId id : selected) {
                const std::size_t i =
                    std::distance(order.begin(), std::find_if(order.begin(), order.end(), [&](SegmentId s) {
                                      return s.kind == id.kind && s.layer == id.layer;
                                  }));
                // B_L at the variant the base step's route chose (its tables hold that step's picks).
                const auto routed = hook.routed.find(id.layer);
                const SegmentId at{
                    .kind = id.kind,
                    .layer = id.layer,
                    .variant = id.kind == SegmentId::Kind::B && routed != hook.routed.end() ? routed->second : 0};
                const ttnn::MeshTraceId trace = at.variant == 0 ? ids[i] : ttiom::dense::testing::trace_id(stack, at);
                std::vector<double> walls;
                for (int k = 0; k < replays; ++k) {
                    const auto start = clock_type::now();
                    ttnn::operations::trace::execute_trace(&device, trace, ttnn::QueueId{0}, false);
                    tt::tt_metal::distributed::Finish(queue);
                    walls.push_back(ms_since(start));
                }
                json q = read_profiler(device, r.out, rows);
                q["name"] = "replay " + ttiom::dense::name(id);
                q["mode"] = "replay";
                q["segment"] = ttiom::dense::name(id);
                q["variant"] = at.variant;
                q["wall_ms"] = walls;
                phases.push_back(q);
            }
        }
    }

    if (prefills()) {
        fill(decodes());
        if (!chunk_ran) {
            // One unmeasured chunk at --position first, so the measured ones compile nothing; then back to it.
            hook.reading = options.profiler;
            const auto start = clock_type::now();
            run_rows(ttiom::dense::Mode::Prefill, first, chunk_tokens);
            json p = read_profiler(device, r.out, rows);
            p["name"] = "prefill warm-up chunk";
            p["mode"] = "warmup";
            p["position"] = first;
            p["wall_ms"] = ms_since(start);
            phases.push_back(p);
            hook.reading = false;
            fill(true);
        }
        {
            // The reset's state writes (row_write programs) and a jump's are no chunk's: a read of their own (after a
            // prefill fill, the fill's last drain took them, so it holds the programs since).
            tt::tt_metal::distributed::Finish(queue);
            json p = read_profiler(device, r.out, rows);
            p["name"] = "before the measured chunks";
            p["mode"] = "warmup";
            phases.push_back(p);
        }
        const std::uint32_t device_id = device.get_devices().front()->id();
        breakdown.take_segments();
        for (int c = 0; c < options.chunks; ++c) {
            const std::int64_t at = first + (static_cast<std::int64_t>(c) * chunk_tokens);
            const ttiom::perf::Totals before = breakdown.totals();
            ttiom::dense::testing::set_breakdown(stack, &breakdown);
            hook.record(c);
            const auto start = clock_type::now();
            run_rows(ttiom::dense::Mode::Prefill, at, chunk_tokens);  // its Finish: no profiler read inside
            const double wall = ms_since(start);
            const std::vector<ProfileMoe::Mark> marks = hook.stop();
            ttiom::dense::testing::set_breakdown(stack, nullptr);
            json p = read_profiler(device, r.out, rows);
            p["name"] = "prefill chunk " + std::to_string(c) + " (measured)";
            p["mode"] = "prefill";
            p["chunk"] = c;
            p["position"] = at;
            p["tokens"] = chunk_tokens;
            p["wall_ms"] = wall;
            p["ops"] = segment_ops(marks, device_id);
            p["programs"] = marks.back().id - marks.front().id;
            p["breakdown"] = breakdown_delta(breakdown.totals(), before);
            p["layer_events"] = layer_events(breakdown.take_segments());
            phases.push_back(p);
        }
    }
    if (filled.loads > 0) {
        std::filesystem::remove(state_file);
        std::ifstream child_file(r.out / "fill" / "fill.json");
        const json child = json::parse(child_file);
        config["fill"] = {
            {"process", "child"},
            {"chunks", child["chunks"]},
            {"wall_ms", child["wall_ms"]},
            {"chunk_wall_ms", child["chunk_wall_ms"]},
            {"open_ms", child["open_ms"]},
            {"save_ms", child["save_ms"]},
            {"state_bytes", child["state_bytes"]},
            {"load_ms", filled.load_ms},
            {"loads", filled.loads},
            {"recorded", false}};
        std::cout << "segment_profile: fill handed over: " << child["chunks"] << " chunks, " << filled.loads
                  << " loads in " << filled.load_ms << " ms\n";
    } else if (filled.chunks > 0) {
        config["fill"] = {
            {"process", "same"},
            {"chunks", filled.chunks},
            {"wall_ms", filled.wall_ms},
            {"drain_ms", filled.drain_ms},
            {"recorded", false}};
    }
    if (filled.chunks > 0 && options.profiler) {
        std::cout << "segment_profile: fill " << filled.chunks << " chunks, " << filled.wall_ms << " ms, drains "
                  << filled.drain_ms << " ms, " << filled.report_bytes << " report bytes not recorded\n";
    }
    config["moe"] = target->moe_record();
    config["load_end"] = dense::machine_state();
    write_json(r.out / "config.json", config);
    write_json(r.out / "segments.json", {{"segments", segments}, {"variants", variants}, {"phases", phases}});
    std::cout << "segment_profile: " << r.out.string() << " (" << rows << " profiled programs)\n";
}

int main(int argc, char** argv) {
    std::vector<std::string> args(argv + 1, argv + argc);
    if (const char* extra = std::getenv("TTIOM_SEGMENT_PROFILE_ARGS")) {
        std::istringstream words(extra);
        args.insert(args.end(), std::istream_iterator<std::string>(words), std::istream_iterator<std::string>());
    }
    std::vector<std::string> rest;
    try {
        rest = parse_options(args);
        if (!options.model_dir) {
            options.model_dir = ttiom::test::require_path("TTIOM_MODEL_DIR");
        }
        target = make_target(*options.model_dir);
        n_layers = target->layers();
        if (!options.segments) {
            options.segments = target->default_segments();
        }
        parse_segments(*options.segments);
        check_session_options();
        if (options.list) {
            return list_segments();
        }
        if (std::string_view(TTIOM_BUILD_TYPE) != "RelWithDebInfo") {
            std::cerr << "segment_profile: a " << TTIOM_BUILD_TYPE
                      << " build; configure from the default preset (RelWithDebInfo) to measure\n";
            return 2;
        }
        options.tracy = options.tracy && options.profiler;  // --profiler off: the walls alone, nothing else running
        Run& r = run_setup;
        if (options.out) {
            r.out = *options.out;
        } else {
            const char* tmp = std::getenv("TTIOM_TMP_DIR");
            if (tmp == nullptr || *tmp == '\0') {
                throw std::runtime_error("no --out and no TTIOM_TMP_DIR (machine.env)");
            }
            const std::time_t now = std::time(nullptr);
            std::array<char, 32> stamp{};
            std::strftime(stamp.data(), stamp.size(), "%Y%m%d-%H%M%S", std::localtime(&now));
            r.out = std::filesystem::path(tmp) / "segment-profile" / stamp.data();
        }
        std::filesystem::create_directories(r.out);
        fill_child = std::getenv("TTIOM_SEGMENT_PROFILE_FILL") != nullptr;
        handover = options.profiler && !options.jump && options.position > 0 && target->hands_over();
        if (handover && std::getenv("TTIOM_SEGMENT_PROFILE_REEXEC") == nullptr) {
            run_fill_child(args, r.out);
        }
        r.config = {
            {"ttiom_commit", ttiom_commit()},
            {"tt_metal_version", command_output("dpkg-query -W -f '${Version}' tt-metalium 2>/dev/null")},
            {"build_type", TTIOM_BUILD_TYPE},
            {"args", args_seen},
            {"model", target->model()},
            {"model_dir", options.model_dir->string()},
            {"mode", kModeNames[static_cast<std::size_t>(options.mode)]},
            {"replays", options.replays},
            {"steps", options.steps},
            {"warmup", options.warmup},
            {"chunks", options.chunks},
            {"segments", *options.segments},
            {"sessions", options.sessions},
            {"context_length", options.context},
            {"slot", options.slot},
            {"position", options.position},
            {"position_fill", options.jump ? "jump" : "prefill"},
            {"engram", options.zero_engram ? "zero" : "real"},
            {"profiler", options.profiler},
            {"tracy", options.tracy},
            {"env", set_profiler_env(r.out)},
        };
        if (std::getenv("TTIOM_SEGMENT_PROFILE_REEXEC") == nullptr) {
            // tt-metal reads TT_METAL_PROFILER_DIR in static initializers, before main: run again with the environment
            // set from the start, every option on the command line and the run directory fixed.
            ::setenv("TTIOM_SEGMENT_PROFILE_REEXEC", "1", 1);
            ::unsetenv("TTIOM_SEGMENT_PROFILE_ARGS");
            std::vector<std::string> again = args;
            again.insert(again.end(), {"--out", r.out.string()});
            std::vector<char*> argv2 = {argv[0]};
            for (std::string& s : again) {
                argv2.push_back(s.data());
            }
            argv2.push_back(nullptr);
            close_sockets_on_exec();
            ::execv("/proc/self/exe", argv2.data());
            throw std::runtime_error(std::string("cannot run again: ") + std::strerror(errno));
        }
        if (options.tracy) {
            r.tracy_pid = spawn_tracy_capture(r.out);
            r.config["tracy_capture_pid"] = r.tracy_pid;
        }
    } catch (const std::exception& e) {
        std::cerr << "segment_profile: " << e.what() << "\n";
        return 2;
    }
    std::vector<char*> doctest_argv = {argv[0]};
    for (std::string& s : rest) {
        doctest_argv.push_back(s.data());
    }
    doctest::Context context(static_cast<int>(doctest_argv.size()), doctest_argv.data());
    return context.run();
}
