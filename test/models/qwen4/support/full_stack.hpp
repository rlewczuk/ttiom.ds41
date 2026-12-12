// SPDX-License-Identifier: Apache-2.0

// Qwen's 40-layer LayerStack on the device fixture: $TTIOM_QWEN4_MODEL_DIR, the production EngramStage over its Engram
// File, the recipe from models::qwen4::model().open_recipe, so qwen4.fp32 and qwen4.kv_format reach the stages through
// Config::model_keys. Routed Experts zeroed (ZeroMoe) unless the caller gives its own hook. The one 40-layer open of
// the support library. Both hooks reach the stack through forwarders that log every call (calls()).

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <ttnn/tensor/tensor.hpp>

#include "dense/trace.hpp"
#include "models/qwen4/dense/recipe.hpp"
#include "replay_compare.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/engram/engram.hpp"
#include "ttiom/loader/model_dir.hpp"

namespace ttiom::test::qwen4 {

// Routed Experts zeroed: combine writes [1, 1, R, 2048] fp32 TILE zeros (Qwen's width; DeepSeek's ZeroMoeHook is
// 5,120 wide); cold_sum does nothing, so a Prefill Sweep runs.
class ZeroMoe final : public ttiom::dense::MoeHook {
public:
    void prepare(const ttiom::dense::Context&) override;
    int route(const ttiom::dense::MoeInput&) override { return 0; }
    void hot(const ttiom::dense::MoeDeviceInput&) override {}
    void cold(const ttiom::dense::MoeInput&) override {}
    void cold_sum(const ttiom::dense::MoeInput&) override {}
    void combine(const ttiom::dense::MoeDeviceInput&, ttnn::Tensor& out) override;

private:
    std::map<std::uint32_t, ttnn::Tensor> zeros_;
};

// One hook call: phase "moe.<virtual>" or "engram.<virtual>" (upload_rows: "engram.upload_rows"), layer −1 for a
// call without one; R the device tensor's rows for a device phase (moe.hot, moe.combine, engram.rows), else 32 for a
// step of at most 32 rows and the chunk for a longer one, 0 for prepare; capturing: a capture was open on CQ0.
struct HookCall {
    std::string phase;
    int layer;
    int R;
    bool capturing;
};

// Session s's rows [0, R) (read_rows) and point (read_point at R, source 0), R its position; sizes from Qwen's
// KvPolicy at the stack's qwen4.kv_format.
struct SessionBytes {
    std::int64_t R;
    std::vector<std::byte> rows, point;
};

class LoggingMoe;
class LoggingEngram;

struct FullStackOptions {
    int sessions = 1;
    std::int64_t context_length = 8'192;
    int chunk_tokens = 2'048;
    int sweep_tokens = 0;                  // dense::Config::sweep_tokens; 0: the chunk (no sweep)
    std::optional<std::string> fp32;       // qwen4.fp32 in Config::model_keys; nullopt: the registry default
    std::optional<std::string> kv_format;  // qwen4.kv_format likewise
    bool replay = true;                    // dense::testing::set_replay after open
    // The stack's MoE hook, made after the directory opens and before LayerStack::open (it outlives the stack); empty:
    // the stack's own ZeroMoe.
    std::function<ttiom::dense::MoeHook&(const ModelDir&)> moe;
};

class FullStack {
public:
    explicit FullStack(const FullStackOptions& = {});  // opens on device(); prints the open line
    ~FullStack();                                      // the stack before its hooks
    FullStack(const FullStack&) = delete;
    FullStack& operator=(const FullStack&) = delete;

    ttiom::dense::LayerStack& stack() { return *stack_; }
    ttiom::engram::EngramStage& engram() { return *engram_; }
    const ttiom::dense::TraceStats& traces() const;
    const ModelDir& dir() const { return *dir_; }
    models::qwen4::Recipe& recipe() { return *recipe_; }  // owned by the stack
    const ttiom::dense::Config& config() const { return config_; }
    std::vector<HookCall>& calls() { return calls_; }  // every hook call since open began; the test clears it
    void reset(int session);                           // stack().reset(s) and the Engram's per-Session reset

private:
    std::unique_ptr<ModelDir> dir_;
    std::unique_ptr<ttiom::engram::HashPolicy> policy_;
    std::unique_ptr<ttiom::engram::EngramStage> engram_;
    ZeroMoe zero_;
    std::vector<HookCall> calls_;
    std::unique_ptr<LoggingMoe> moe_log_;
    std::unique_ptr<LoggingEngram> engram_log_;
    ttiom::dense::Config config_;
    models::qwen4::Recipe* recipe_ = nullptr;
    std::unique_ptr<ttiom::dense::LayerStack> stack_;
};

SessionBytes session_bytes(ttiom::dense::LayerStack&, int session);

// The part of a Session's KV that byte `offset` of SessionBytes::rows (point false; rows [0, R)) or ::point (point
// true; R unused) belongs to, in src/models/qwen4/kv_layout.hpp's order at Prompt Cache format 2 or 3: rows per QSA
// layer "QSA layer L K head h, positions [a, b)", "… V head h, …", "… pooled key k, positions [a, b)"; the point
// "GDN layer L recurrent state", "GDN layer L conv rows", "Engram conv history", "QSA layer L index-key tail".
// std::out_of_range past the end.
std::string kv_part(std::uint32_t format, std::int64_t R, bool point, std::size_t offset);

// nullopt when a and b are equal; else the first difference: R, a size, or "rows byte i of N: <kv_part>" (the point
// likewise), the rows first.
std::optional<std::string> first_difference(const SessionBytes& a, const SessionBytes& b, std::uint32_t format);

// Session s reset (FullStack::reset), its rows [0, context_length) and point zeroed, and reset again.
void zero_session(FullStack&, int session);

// The same device state before each run of a replay = eager check, or before a run that is compared bitwise with
// another: the bytes a step leaves past its rows (the rest of the last 32-row group, the QSA tail rows past R mod 4)
// and the 32-row shape's scratch rows that only padding rows read (a decode's rows 1-31 follow what the last step of
// up to 32 rows left there) would otherwise hold the other run's. Every Session zeroed, a full 32-row Prefill of
// Session 0 (stream 1) to set the scratch, every Session zeroed again; the hook calls cleared. Blind spot: both runs
// start from the same zeroed Sessions and scratch, so a valid row that reads bytes left before the run (scratch, or
// its own Session's rows past R) is not detected by comparing them.
void clear_sessions(FullStack&);

// Qwen's 32-row role buffers, then "session s rows" and "session s point" (session_bytes) for every s < the stack's
// Sessions.
ttiom::test::dense::ReplayProbe replay_probe(FullStack&);

// Token of `stream` at `position`: a hash into [1,000, 101,000), the same at every call.
std::int32_t token(int stream, std::int64_t position);

// "1-min load L, io full avg60 P" from /proc (test/models/deepseek/support/model_stack.cpp's helper, a copy).
std::string machine_state();

}  // namespace ttiom::test::qwen4
