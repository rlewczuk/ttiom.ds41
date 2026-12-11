// SPDX-License-Identifier: Apache-2.0

#include "engine_run.hpp"

#include <sched.h>

#include <cerrno>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <istream>
#include <memory>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <system_error>
#include <thread>

#include "dense/cpu_mask.hpp"
#include "support/engine_harness.hpp"
#include "support/passage.hpp"
#include "ttiom/dense/device.hpp"
#include "ttiom/engine/engine.hpp"

namespace ttiom::test::qwen4 {

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

Lines of(const Lines& lines, std::string_view type, std::string_view id) {
    Lines r;
    for (const nlohmann::json& l : lines) {
        if (l.value("type", "") == type && l.value("id", "") == id) {
            r.push_back(l);
        }
    }
    return r;
}

}  // namespace

std::filesystem::path qwen4_model_dir_or_skip() {
    const char* dir = std::getenv("TTIOM_QWEN4_MODEL_DIR");  // NOLINT(concurrency-mt-unsafe): before any thread
    if (dir == nullptr || !std::filesystem::exists(std::filesystem::path(dir) / "manifest.json")) {
        std::cerr << "skipped: no TTIOM_QWEN4_MODEL_DIR with a manifest.json\n";
        std::exit(77);  // NOLINT(concurrency-mt-unsafe): before any thread
    }
    return dir;
}

ttiom::engine::Config qwen4_engine_config(const std::vector<std::string>& sets) {
    ttiom::engine::ConfigOptions o;
    o.model_dir_env = qwen4_model_dir_or_skip().string();
    ttiom::engine::Config c(o);
    for (const std::string& s : sets) {
        c.apply_set(s);
    }
    c.finish();
    return c;
}

void pin_step_thread(const ttiom::engine::Config& c) {
    ttiom::dense::move_other_threads(c.get_cpus("threads.aux_cpus"));
    const std::vector<int> step{static_cast<int>(c.get_int("threads.step_cpu"))};
    const cpu_set_t set = ttiom::dense::detail::cpu_set_from(step, false);
    if (sched_setaffinity(0, sizeof set, &set) != 0) {
        throw std::system_error(errno, std::generic_category(), "sched_setaffinity");
    }
}

void Driver::send(const nlohmann::json& request) { in_.write(request.dump() + "\n"); }

bool Driver::wait_final(std::string_view id, std::chrono::seconds timeout) {
    return out_.wait_for([&](const Lines& o) { return !of(o, "final", id).empty(); }, timeout);
}

Lines Driver::out() const { return out_.lines(); }

EngineRun run_engine(
    const ttiom::engine::Config& config,
    std::string_view name,
    const std::function<void(Driver&)>& drive,
    const std::function<void(ttiom::engine::Backend&)>& after,
    const Wrap& wrap) {
    ttiom::test::engine::PipeBuf pipe;
    std::istream in(&pipe);
    ttiom::test::engine::LineSink out_sink(std::nullopt, ttiom::protocol::Stream::out);
    ttiom::test::engine::LineSink err_sink(std::nullopt, ttiom::protocol::Stream::err);
    std::ostream out(&out_sink), err(&err_sink);
    ttiom::engine::Engine engine(config, in, out, err);
    const auto t_open = Clock::now();
    const std::unique_ptr<ttiom::engine::Backend> device = ttiom::engine::make_device_backend(config, engine);
    const std::unique_ptr<ttiom::engine::Backend> wrapped = wrap ? wrap(*device) : nullptr;
    ttiom::engine::Backend* const backend = wrapped ? wrapped.get() : device.get();
    EngineRun r{.code = -1, .out = {}, .err = {}, .open_s = seconds_since(t_open), .run_s = 0};
    std::cout << name << ": open " << r.open_s << " s\n";
    Driver driver(backend->codec(), pipe, out_sink);
    std::thread thread([&] {
        drive(driver);
        pipe.close();
    });
    const auto t_run = Clock::now();
    r.code = engine.run(*backend, backend->codec());
    r.run_s = seconds_since(t_run);
    thread.join();
    if (after) {
        after(*backend);
    }
    r.out = out_sink.lines();
    r.err = err_sink.lines();
    return r;
}

std::vector<float> score_logits(ttiom::engine::Backend& b, std::int32_t session, std::span<const std::int32_t> ids) {
    std::vector<float> logits(ids.size() * static_cast<std::size_t>(b.info().vocab));
    const ttiom::engine::Part part{
        .session = session, .kind = ttiom::engine::PartKind::score, .ids = ids, .logits = logits};
    b.window(std::span(&part, 1));
    return logits;
}

Ids token_ids(const Lines& out, std::string_view id) {
    Ids ids;
    for (const nlohmann::json& t : of(out, "token", id)) {
        ids.push_back(t.at("token").get<std::int32_t>());
    }
    return ids;
}

nlohmann::json final_of(const Lines& out, std::string_view id) {
    const Lines f = of(out, "final", id);
    return f.empty() ? nlohmann::json() : f.front();
}

Ids fixed_ids(const ttiom::engine::Codec& codec) {
    const Ids body = codec.encode_plain(ttiom::test::engine::passage_text(TTIOM_SOURCE_DIR));
    if (body.size() < 116) {
        throw std::runtime_error("fixed_ids: the passage has fewer than 116 ids");
    }
    return {body.begin() + 100, body.begin() + 116};
}

}  // namespace ttiom::test::qwen4
