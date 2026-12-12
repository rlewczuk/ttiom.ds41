// SPDX-License-Identifier: Apache-2.0

// segment_profile's Qwen target (test/perf/profile_target.hpp): FullStack at the registry defaults (qwen4.fp32,
// qwen4.kv_format) with the real Engram and the MoE kit's MXFP4 MoeStep, every Routed Expert Hot (the uniform Usage
// Profile, the Expert Cache's "auto" budget, as qwen4_moe_all_hot): checked at open (every (layer, expert) has a
// slot) and after the run (no Cold pick). Prompt ids: data/teacher/qwen4.ids.json's segments, real Qwen text.

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <stdexcept>

#include <nlohmann/json.hpp>

#include "full_stack.hpp"
#include "models/qwen4/dense/args.hpp"
#include "models/qwen4/dense/kv_io.hpp"
#include "models/qwen4/dense/recipe.hpp"
#include "models/qwen4/kv_policy.hpp"
#include "models/qwen4/model.hpp"
#include "moe_stack.hpp"
#include "profile_target.hpp"
#include "qwen4/layer_kind.hpp"
#include "ttiom/host/host_form.hpp"

namespace ttiom::test::perf {

namespace {

namespace q = ttiom::models::qwen4;
namespace moe = ttiom::test::moe;

class Qwen4Target final : public ProfileTarget {
public:
    Qwen4Target(const std::filesystem::path& dir, const TargetOptions&) {
        ::setenv("TTIOM_QWEN4_MODEL_DIR", dir.c_str(), 1);  // FullStack's
        const ModelDir model_dir = ModelDir::open(dir, q::model().files());
        args_ = q::Qwen4Args::read(model_dir.device_pack());
    }
    ~Qwen4Target() override {
        full_.reset();  // the stack before the kit
        kit_.reset();
    }
    Qwen4Target(const Qwen4Target&) = delete;
    Qwen4Target& operator=(const Qwen4Target&) = delete;

    std::string model() const override { return "qwen4"; }
    int layers() const override { return args_.num_hidden_layers; }
    std::string layer_kind(int layer) const override {
        return qwen4::layer_kind(layer, args_.qsa_layers, args_.engram_layers);
    }
    std::string default_segments() const override { return qwen4::kProfileSegments; }

    std::vector<std::int32_t> tokens(std::size_t n) const override {
        const auto path = std::filesystem::path(TTIOM_SOURCE_DIR) / "data" / "teacher" / "qwen4.ids.json";
        std::ifstream in(path);
        if (!in) {
            throw std::runtime_error("cannot read " + path.string());
        }
        std::vector<std::int32_t> text;
        const nlohmann::json ids = nlohmann::json::parse(in);
        for (const auto& segment : ids.at("segments")) {
            for (const auto& id : segment.at("ids")) {
                text.push_back(id.get<std::int32_t>());
            }
        }
        if (text.empty()) {
            throw std::runtime_error(path.string() + " holds no ids");
        }
        std::vector<std::int32_t> out(n);
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = text[i % text.size()];
        }
        return out;
    }

    void check(const TargetOptions& o) const override {
        if (o.zero_engram) {
            throw std::invalid_argument("--engram zero: Qwen runs the real Engram only");
        }
    }

    ttiom::dense::LayerStack& open(const TargetOptions& o, ForwardingMoe& hook) override {
        qwen4::FullStackOptions fo{.sessions = o.sessions, .context_length = o.context};
        fo.moe = [&](const ModelDir& dir) -> ttiom::dense::MoeHook& {
            // GR's shape().moe from a host-only Recipe (no load), as qwen4_moe_all_hot.
            const ttiom::moe::MoeShape shape = q::Recipe(dir, ttiom::dense::Config{}, q::Precision{}).shape().moe;
            moe::MoeStepOptions mo;
            mo.placement.profile.shipped =
                moe::write_uniform_profile(o.out / "qwen4-uniform.profile", shape.layers, shape.experts, shape.k);
            mo.moe.breakdown = o.breakdown;
            kit_ = moe::kit_or_skip(dir, {.shape = shape, .kind = ttiom::host::FormKind::mxfp4}, mo);
            experts_ = shape.experts;
            hook.wrap(kit_->step());
            return hook;
        };
        full_ = std::make_unique<qwen4::FullStack>(fo);
        const auto t0 = std::chrono::steady_clock::now();
        kit_->step().load_initial_experts(true);
        load_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        int missing = 0;
        for (int l = 0; l < layers(); ++l) {
            s_max_ = std::max<int>(s_max_, kit_->step().cache().slots(l).count);
            for (int e = 0; e < experts_; ++e) {
                missing += kit_->step().cache().slot(l, e) >= 0 ? 0 : 1;
            }
        }
        if (missing != 0) {
            throw std::runtime_error(
                "qwen4: " + std::to_string(missing) + " (layer, expert) without an Expert Cache slot: not all Hot");
        }
        before_ = kit_->step().counters();
        history_ = q::model().engram_policy(full_->dir())->history();
        return full_->stack();
    }

    void reset(int session) override {
        full_->reset(session);
        kit_->step().reset(session);
    }

    // A zero point at P: the GDN states, conv rows, Engram conv history and QSA index-key tails are zeros; the QSA
    // rows below P keep what they hold.
    void jump(int session, std::int64_t P, std::span<const std::int32_t> ids) override {
        reset(session);
        if (P == 0) {
            return;
        }
        const q::Qwen4KvPolicy policy(full_->recipe().session_state().kv_io().format());
        full_->stack().restore(session, P, std::vector<std::byte>(policy.point_bytes(P)));
        const std::int64_t h = std::min<std::int64_t>(history_, P);
        full_->engram().seed(session, P, ids.subspan(static_cast<std::size_t>(P - h), static_cast<std::size_t>(h)));
    }

    // The file: rows [0, P) in the KvPolicy's layout, then the point at P (source 0, Qwen's only one); P in whole
    // 32-row groups.
    bool hands_over() const override { return true; }

    std::uint64_t save(int session, std::int64_t P, const std::filesystem::path& file) override {
        const q::Qwen4KvPolicy policy = kv_policy(P);
        std::vector<std::byte> rows(policy.rows_bytes(0, P)), point(policy.point_bytes(P));
        full_->stack().read_rows(session, 0, P, rows);
        full_->stack().read_point(session, P, point, 0);
        std::ofstream out(file, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(rows.data()), static_cast<std::streamsize>(rows.size()));
        out.write(reinterpret_cast<const char*>(point.data()), static_cast<std::streamsize>(point.size()));
        out.close();
        if (!out) {
            throw std::runtime_error("qwen4: cannot write " + file.string());
        }
        return rows.size() + point.size();
    }

    // The engine's restore order (DeviceBackend::restore, after the Prompt Cache's row writes): the Session and the
    // MoE hook reset, the rows written (the Session stale), the point restored, the Engram history seeded.
    void load(
        int session, std::int64_t P, const std::filesystem::path& file, std::span<const std::int32_t> ids) override {
        const q::Qwen4KvPolicy policy = kv_policy(P);
        std::vector<std::byte> rows(policy.rows_bytes(0, P)), point(policy.point_bytes(P));
        if (std::filesystem::file_size(file) != rows.size() + point.size()) {
            throw std::runtime_error(
                "qwen4: " + file.string() + " holds " + std::to_string(std::filesystem::file_size(file)) +
                " bytes, not the " + std::to_string(rows.size() + point.size()) + " of a Session at " +
                std::to_string(P));
        }
        std::ifstream in(file, std::ios::binary);
        in.read(reinterpret_cast<char*>(rows.data()), static_cast<std::streamsize>(rows.size()));
        in.read(reinterpret_cast<char*>(point.data()), static_cast<std::streamsize>(point.size()));
        if (!in) {
            throw std::runtime_error("qwen4: cannot read " + file.string());
        }
        reset(session);
        full_->stack().write_rows(session, 0, P, rows);
        full_->stack().restore(session, P, point);
        const std::int64_t h = std::min<std::int64_t>(history_, P);
        full_->engram().seed(session, P, ids.subspan(static_cast<std::size_t>(P - h), static_cast<std::size_t>(h)));
    }

    nlohmann::json moe_record() override {
        const ttiom::MoeCounters c = kit_->step().counters();
        const nlohmann::json j = {
            {"hook", "MoeStep (MoE kit, MXFP4, uniform Usage Profile, Expert Cache budget auto)"},
            {"experts_hot", layers() * experts_},
            {"largest_slots", s_max_},
            {"initial_load_s", load_s_},
            {"routed_picks", c.routed_picks - before_.routed_picks},
            {"hot_picks", c.hot_picks - before_.hot_picks},
            {"host_picks", c.host_picks - before_.host_picks},
            {"offline_picks", c.offline_picks - before_.offline_picks},
        };
        if (j["host_picks"] != 0 || j["offline_picks"] != 0) {
            throw std::runtime_error("qwen4: Cold picks in an all-Hot run: " + j.dump());
        }
        return j;
    }

private:
    q::Qwen4KvPolicy kv_policy(std::int64_t P) const {
        if (P <= 0 || P % 32 != 0) {
            throw std::invalid_argument(
                "qwen4: a Session is handed over at a position in whole 32-row groups, not " + std::to_string(P));
        }
        return q::Qwen4KvPolicy(full_->recipe().session_state().kv_io().format());
    }

    q::Qwen4Args args_;
    std::unique_ptr<moe::MoeStepKit> kit_;
    std::unique_ptr<qwen4::FullStack> full_;
    int experts_ = 0, s_max_ = 0, history_ = 0;
    double load_s_ = 0;
    ttiom::MoeCounters before_;
};

}  // namespace

std::unique_ptr<ProfileTarget> make_qwen4_target(const std::filesystem::path& dir, const TargetOptions& o) {
    return std::make_unique<Qwen4Target>(dir, o);
}

}  // namespace ttiom::test::perf
