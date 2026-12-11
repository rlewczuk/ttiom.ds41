// SPDX-License-Identifier: Apache-2.0

// The in-process engine harness on Qwen (RUNTIME/ENGINE § Harness; reused by QWEN-STACK/ASSEMBLY): Engine over
// make_device_backend on $TTIOM_QWEN4_MODEL_DIR, requests from a driver thread, score logits after run(), as
// test/engine/test_engine_cache_ssd_model.cpp's run_engine does on DeepSeek.

#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <nlohmann/json.hpp>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/engine/config.hpp"

namespace ttiom::test::engine {
class PipeBuf;
class LineSink;
}  // namespace ttiom::test::engine

namespace ttiom::test::qwen4 {

using Ids = std::vector<std::int32_t>;
using Lines = std::vector<nlohmann::json>;

// $TTIOM_QWEN4_MODEL_DIR; std::exit(77) (ctest's skip) without its manifest.json.
std::filesystem::path qwen4_model_dir_or_skip();

// A finished Config on this machine's hardware table and topology (ConfigOptions{}), model_dir from
// $TTIOM_QWEN4_MODEL_DIR, then `sets` in order.
ttiom::engine::Config qwen4_engine_config(const std::vector<std::string>& sets);

// qwen4_engine_repro's sets, and ASSEMBLY's base for its Prompt Cache runs.
inline const std::vector<std::string> kReproSets{
    "reproducible=true", "context_length=8192", "memory.cap_mib=32768", "moe.host_fill=false"};

// app/main.cpp's step 2 on the calling thread (the Step Thread on threads.step_cpu, the others on threads.aux_cpus);
// once, before the first engine.
void pin_step_thread(const ttiom::engine::Config&);

// The requests' side of one run, handed to drive() on its own thread.
struct Driver {
    Driver(const ttiom::engine::Codec& codec, ttiom::test::engine::PipeBuf& in, ttiom::test::engine::LineSink& out) :
        codec(codec), in_(in), out_(out) {}

    const ttiom::engine::Codec& codec;
    void send(const nlohmann::json& request);                            // one line on the engine's stdin
    bool wait_final(std::string_view id, std::chrono::seconds timeout);  // false after the timeout
    Lines out() const;

private:
    ttiom::test::engine::PipeBuf& in_;
    ttiom::test::engine::LineSink& out_;
};

struct EngineRun {
    int code;
    Lines out, err;
    double open_s, run_s;
};

// A fresh Engine over make_device_backend(config) in process; prints "<name>: open <s> s". drive() runs on its own
// thread from before run() (requests may queue before ready); stdin closes when it returns; Engine::run on the calling
// (Step) thread; then after(backend) on that thread, before the backend closes. `wrap`, when given, makes the backend
// the engine and after() see from the device backend (e.g. a ForwardBackend, test/engine/support/forward_backend.hpp).
using Wrap = std::function<std::unique_ptr<ttiom::engine::Backend>(ttiom::engine::Backend&)>;
EngineRun run_engine(
    const ttiom::engine::Config&,
    std::string_view name,
    const std::function<void(Driver&)>& drive,
    const std::function<void(ttiom::engine::Backend&)>& after = {},
    const Wrap& wrap = {});

// One PartKind::score part (1-16 ids) at the session's position: ids.size() x vocab fp32.
std::vector<float> score_logits(ttiom::engine::Backend&, std::int32_t session, std::span<const std::int32_t> ids);

Ids token_ids(const Lines& out, std::string_view id);
nlohmann::json final_of(const Lines& out, std::string_view id);  // null when absent
// codec.encode_plain(test/data/engine/passage.txt)[100, 116): the 16 fixed ids.
Ids fixed_ids(const ttiom::engine::Codec&);

}  // namespace ttiom::test::qwen4
