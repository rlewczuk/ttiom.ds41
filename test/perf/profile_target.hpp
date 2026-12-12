// SPDX-License-Identifier: Apache-2.0

// segment_profile's Model seam (docs/PERF.md § Segment profiles): what the runner needs of a Model's stack, each Model
// implementing it in its own test support (test/models/<model>/support/profile_target.*). The runner names a Model
// only in its table of these targets, keyed by the Model Directory's manifest (docs/MODELS.md R1).

#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "ttiom/dense/layer_stack.hpp"

namespace ttiom::perf {
class Breakdown;
}

namespace ttiom::test::perf {

// The runner's MoE hook: forwards every MoeHook call to the target's own hook, given by wrap() in open.
class ForwardingMoe : public ttiom::dense::MoeHook {
public:
    void wrap(ttiom::dense::MoeHook& inner) { inner_ = &inner; }

    void prepare(const ttiom::dense::Context& ctx) override { inner().prepare(ctx); }
    void begin(const ttiom::dense::Step& s) override { inner().begin(s); }
    void end(const ttiom::dense::Step& s) override { inner().end(s); }
    int route(const ttiom::dense::MoeInput& in) override { return inner().route(in); }
    int variants(int layer) const override { return inner().variants(layer); }
    void hot(const ttiom::dense::MoeDeviceInput& in) override { inner().hot(in); }
    void cold(const ttiom::dense::MoeInput& in) override { inner().cold(in); }
    void cold_sum(const ttiom::dense::MoeInput& in) override { inner().cold_sum(in); }
    void combine(const ttiom::dense::MoeDeviceInput& in, ttnn::Tensor& out) override { inner().combine(in, out); }

private:
    ttiom::dense::MoeHook& inner() const {
        if (inner_ == nullptr) {
            throw std::logic_error("segment_profile: the MoE hook was used before the target wrapped its own");
        }
        return *inner_;
    }
    ttiom::dense::MoeHook* inner_ = nullptr;
};

struct TargetOptions {
    int sessions = 1;
    std::int64_t context = 0;
    bool zero_engram = false;
    bool jump = false;                            // --position-fill jump
    std::filesystem::path out;                    // the run directory, for a target's own files
    ttiom::perf::Breakdown* breakdown = nullptr;  // for a target's MoE hook that times itself (null: none)
};

class ProfileTarget {
public:
    virtual ~ProfileTarget() = default;

    virtual std::string model() const = 0;  // the Model's id (config.json's model)
    virtual int layers() const = 0;
    // The layer's kind in segments.json and the tables: the kind of attention, then +<feature>s.
    virtual std::string layer_kind(int layer) const = 0;
    virtual std::string default_segments() const = 0;  // the --segments default
    // n prompt ids of real text, cyclically.
    virtual std::vector<std::int32_t> tokens(std::size_t n) const = 0;
    // std::invalid_argument for options the target does not run.
    virtual void check(const TargetOptions&) const {}
    // Opens the stack on the device fixture, its MoE hook `moe` after `moe.wrap(<the target's hook>)`; the target
    // owns the stack and closes it before `moe`, which outlives the target.
    virtual ttiom::dense::LayerStack& open(const TargetOptions&, ForwardingMoe& moe) = 0;
    // The Session starts over at position 0 (the stack's, the Engram's and the MoE hook's state).
    virtual void reset(int session) = 0;
    // The Session at position P without computing rows 0 .. P − 1 (the rows keep what they hold, the rest of the
    // state is zeros), its Engram history the ids before P. A target that cannot refuses TargetOptions::jump in
    // check.
    virtual void jump(int session, std::int64_t P, std::span<const std::int32_t> ids) = 0;
    // The Session handed over between processes (segment_profile's unprofiled fill): save writes the Session at P,
    // computed, to `file` and returns its bytes; load resumes the Session at P from such a file, as the engine's
    // restore does, its Engram history the ids before P. Only where hands_over(); the defaults throw std::logic_error.
    virtual bool hands_over() const { return false; }
    virtual std::uint64_t save(int /*session*/, std::int64_t /*P*/, const std::filesystem::path& /*file*/) {
        throw std::logic_error("segment_profile: " + model() + " cannot hand a Session over");
    }
    virtual void load(
        int /*session*/,
        std::int64_t /*P*/,
        const std::filesystem::path& /*file*/,
        std::span<const std::int32_t> /*ids*/) {
        throw std::logic_error("segment_profile: " + model() + " cannot hand a Session over");
    }
    // config.json's moe after the run: the MoE hook's counters, null for a hook without; std::runtime_error when a
    // check on them fails.
    virtual nlohmann::json moe_record() = 0;
};

// The Model Directory's target (the factories below); std::invalid_argument for a Model without one.
std::unique_ptr<ProfileTarget> make_deepseek_target(const std::filesystem::path& model_dir, const TargetOptions&);
std::unique_ptr<ProfileTarget> make_qwen4_target(const std::filesystem::path& model_dir, const TargetOptions&);

}  // namespace ttiom::test::perf
