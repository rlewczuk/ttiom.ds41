// SPDX-License-Identifier: Apache-2.0

// segment_profile's DeepSeek target (test/perf/profile_target.hpp): the model benchmarks' 40-layer stack (ModelStack)
// with the runner's hook over a zero MoE hook (no Routed Experts), l1-inject's prompt ids, kinds from the LayerTable.

#include <algorithm>
#include <cstdlib>
#include <optional>

#include "golden.hpp"
#include "model_stack.hpp"
#include "models/deepseek/dense/layer_table.hpp"
#include "models/deepseek/dense/model_args.hpp"
#include "profile_target.hpp"

namespace ttiom::test::perf {

namespace {

namespace ds = ttiom::models::deepseek;

class DeepSeekTarget final : public ProfileTarget {
public:
    DeepSeekTarget(const std::filesystem::path& dir, const TargetOptions& o) {
        ::setenv("TTIOM_MODEL_DIR", dir.c_str(), 1);  // dense::model_dir()'s
        const ttiom::dense::Config config{.context_length = o.context, .sessions = o.sessions};
        const auto args = ds::ModelArgs::parse(
            dense::model_dir().device_pack().metadata().get<std::string>("ttiom-pack.config.inference"));
        table_.emplace(ds::LayerTable::build(args, config.context_length, config.chunk_tokens));
    }

    std::string model() const override { return "deepseek"; }
    int layers() const override { return 40; }

    // window / ratio<r>, then +kv_src (owns a compressed KV), +idx_src (computes the top-k), +engram.
    std::string layer_kind(int layer) const override {
        const ds::LayerInfo& info = (*table_)[layer];
        std::string kind = info.compress_ratio == 0 ? "window" : "ratio" + std::to_string(info.compress_ratio);
        if (info.owns_kv) {
            kind += "+kv_src";
        }
        if (info.computes_topk) {
            kind += "+idx_src";
        }
        const auto& engram = table_->args().engram_layer_ids;
        if (std::find(engram.begin(), engram.end(), layer) != engram.end()) {
            kind += "+engram";
        }
        return kind;
    }

    // One layer per compress ratio: window, ratio 2, ratio 1.
    std::string default_segments() const override { return "layers=0,2,20"; }

    // l1-inject's prompt ids: no score or replay depends on the token values.
    std::vector<std::int32_t> tokens(std::size_t n) const override {
        const dense::Golden g = dense::Golden::open("l1-inject");
        std::vector<std::int32_t> out(n);
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = g.tokens()[i % static_cast<std::size_t>(g.n_tokens())];
        }
        return out;
    }

    void check(const TargetOptions& o) const override {
        if (o.jump) {
            throw std::invalid_argument("--position-fill jump: not on DeepSeek (its prefill fill fits a job)");
        }
        if (o.sessions > 1 && !o.zero_engram) {
            throw std::invalid_argument(
                "--sessions over 1 needs --engram zero (the real Engram takes no per-row steps)");
        }
    }

    ttiom::dense::LayerStack& open(const TargetOptions& o, ForwardingMoe& moe) override {
        moe.wrap(zero_);
        model_.emplace(
            dense::model_dir(),
            &moe,
            ttiom::dense::Config{.context_length = o.context, .sessions = o.sessions},
            o.zero_engram);
        return *model_->stack;
    }

    void reset(int session) override {
        model_->stack->reset(session);
        if (model_->engram) {
            model_->engram->reset(session);
        }
    }

    void jump(int, std::int64_t, std::span<const std::int32_t>) override {
        throw std::logic_error("segment_profile: DeepSeek's jump after check refused --position-fill jump");
    }

    nlohmann::json moe_record() override { return nullptr; }

private:
    std::optional<ds::LayerTable> table_;
    dense::ZeroMoeHook zero_;
    std::optional<dense::ModelStack> model_;  // after zero_: closed first
};

}  // namespace

std::unique_ptr<ProfileTarget> make_deepseek_target(const std::filesystem::path& dir, const TargetOptions& o) {
    return std::make_unique<DeepSeekTarget>(dir, o);
}

}  // namespace ttiom::test::perf
