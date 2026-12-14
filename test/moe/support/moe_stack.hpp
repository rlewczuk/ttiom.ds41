// SPDX-License-Identifier: Apache-2.0

// MOE's test kit (002-ENGINE/MOE/DEVICE): a MoeStep built from a GgufSet (plus optional host overlay GgufSet) at the
// caller's MoeShape, and (DeepSeek's) a LayerStack opened on it with real stages at a few layers. Everything runs on
// the thread that opened the device.

#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <ttnn/device.hpp>

#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/hostcache/host_cache.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/loader/io.hpp"
#include "ttiom/moe/moe_shape.hpp"
#include "ttiom/moe/moe_step.hpp"
#include "ttiom/placement/config.hpp"
#include "ttiom/placement/policy.hpp"
#include "ttiom/placement/trace.hpp"
#include "ttiom/placement/usage_profile.hpp"
#include "ttiom/reader/reader.hpp"

namespace ttiom::dense {
class EmbeddingTable;  // src/dense/embedding.hpp
}
namespace ttiom::test::dense {
class RefMoeHook;  // test/models/deepseek/support/ref_hooks.hpp
}

namespace ttiom::test::moe {

namespace placement = ::ttiom::placement;  // not ttiom::test::placement

// $TTIOM_MODEL, opened once; std::exit(77) (ctest's skip) when unset/missing or under valgrind.
const GgufSet& model();
// Optional $TTIOM_HOST_MODEL overlay; nullptr when unset/empty; std::exit(77) if missing.
const GgufSet* host_model();
// Resolves <main_dir>/usage-profile.shipped, falling back to TTIOM_SOURCE_DIR/data/usage-profile/usage-profile.shipped.
std::filesystem::path default_shipped_profile(const GgufSet& main);

// The kit's Host Cache: small, 8 GiB with no fill (the model tests' miss path); full, every record plus the floors
// with the fill on (≈ 150 GB of anonymous region, unlocked: only for tests with the ram lock), and MoeStack waits for
// host_cache_loaded before its initial load.
enum class KitHost : std::uint8_t { small, full };

struct MoeStepOptions {
    placement::Config
        placement{};   // profile.shipped_only and read_only are forced on; empty shipped: default_shipped_profile()
    MoeOptions moe{};  // STEP; host_fill is forced false
    ExpertCacheConfig cache{};  // empty cpus: CPU 1, as ENGINE's
    int pool_size = 8;          // the pool's CPUs: the first pool_size CPUs of the affinity other than 0 and 1
    placement::TraceRecorder* trace = nullptr;  // outlives the kit
    KitHost host = KitHost::small;
};

// A MoeStep and what it refers to (members in this order): the pool, the shipped Usage Profile, the Reader of the
// Expert Cache's Promotions and the Host Cache's reads (on CPU 1, ENGINE's service CPU), the GgufHostForm and a real
// Host Cache of 8 GiB (unlocked, fill thread on CPU 1) with no fill (MoeOptions::host_fill forced false), so every
// non-Hot expert is Offline until a step reads it. Not opened on a stack.
class MoeStepKit {
public:
    MoeStepKit(const MoeStepKit&) = delete;
    MoeStepKit& operator=(const MoeStepKit&) = delete;
    ~MoeStepKit();

    MoeStep& step();
    host::ThreadPool& pool();
    placement::UsageProfile& profile();
    const host::HostForm& form();
    KitHost host() const;
    void wait_host_cache_loaded();  // MoeOptions::host_cache_loaded's call, once prepare() started the fill
    // The expert's 3 stacked slices concatenated into a cached 4 KiB-aligned buffer matching HostCache slot layout.
    const std::byte* record(int layer, int expert);

private:
    friend std::unique_ptr<MoeStepKit> make_moe_step(
        const GgufSet&, const ttiom::moe::MoeShape&, const MoeStepOptions&, const GgufSet*);
    MoeStepKit(
        const GgufSet&, const ttiom::moe::MoeShape&, const MoeStepOptions&, std::vector<int> cpus, const GgufSet* host);

    const GgufSet& model_;
    const GgufSet* host_model_;
    ttiom::moe::MoeShape shape_;
    // MoeStep keeps references to both configs (src/moe/adapters.cpp), so the kit owns copies.
    ExpertCacheConfig cache_;
    placement::Config placement_;
    std::unique_ptr<host::ThreadPool> pool_;
    placement::UsageProfile profile_;
    reader::Reader reader_;
    HostCacheConfig host_config_;
    std::unique_ptr<host::HostForm> form_;
    KitHost host_;
    std::shared_ptr<std::promise<void>> loaded_ = std::make_shared<std::promise<void>>();
    std::shared_future<void> loaded_future_ = loaded_->get_future().share();
    placement::HostBudget host_budget_;
    std::map<std::pair<int, int>, io::AlignedBuffer> records_;  // record()'s lazy cache
    std::unique_ptr<MoeStep> step_;
};
// The CPUs of the process's affinity besides 0 and 1: the most a pool of the kit can have.
int pool_cpus_available();

// The wanted pool sizes, in order, each clamped to `available`; a size the clamp makes a duplicate, or any size at
// available 0, is dropped. Each change appends a line to notes ("pool 16 clamped to 14: …", "pool 16 skipped: …").
std::vector<int> clamp_pools(const std::vector<int>& wanted, int available, std::vector<std::string>* notes);

// std::invalid_argument when the affinity, without CPUs 0 and 1, has fewer than pool_size CPUs (callers skip with a
// message); std::logic_error when shape's layers or experts are not main's (a caller's mistake, never a skip).
std::unique_ptr<MoeStepKit> make_moe_step(
    const GgufSet& main,
    const ttiom::moe::MoeShape& shape,
    const MoeStepOptions& options,
    const GgufSet* host = nullptr);
// make_moe_step, with std::invalid_argument (too few CPUs) turned into ctest's skip: a message and std::exit(77).
std::unique_ptr<MoeStepKit> kit_or_skip(
    const GgufSet& main, const ttiom::moe::MoeShape& shape, const MoeStepOptions& o, const GgufSet* host = nullptr);

// For MoeOptions::forced: layer l's slots hold hot[l] in load order (load i → slot i), no spare, Promotion ids from 1.
// std::invalid_argument unless hot has shape.layers entries, each of distinct experts in 0..shape.experts-1.
placement::CardPlacement forced_placement(const ttiom::moe::MoeShape& shape, const std::vector<std::vector<int>>& hot);

// A uniform Usage Profile (every count 1) of layers × experts at k written to `path` (source "uniform", model
// "synthetic"), loadable as placement::Config's profile.shipped; returns path. A few KiB at 40 × 256.
std::filesystem::path write_uniform_profile(const std::filesystem::path& path, int layers, int experts, int k);

// Wait: load_initial_experts(true) ends the constructor; None: the caller loads.
enum class InitialLoad : std::uint8_t { Wait, None };

struct StackOptions {
    ttiom::dense::Config config{};                    // context_length, chunk_tokens
    std::optional<std::vector<int>> weight_layers{};  // OpenOptions::weight_layers; nullopt: all 40
    bool top_weights = true;
    ttiom::dense::MoeHook* hook = nullptr;  // null: the stack's hook is the MoeStep; else the caller's, which
                                            // forwards to it (LAYERS, moe_device's recorder); outlives the stack
    InitialLoad initial_load = InitialLoad::Wait;
    std::shared_ptr<const ttiom::dense::EmbeddingTable> embedding{};  // null: open reads embed.weight itself
};

// The MoE hook of a per-layer run (LAYERS, REPRO): `layer`'s route/hot/cold/combine go to `moe`, every other layer's
// to `ref`; prepare, begin and end to both, `ref` first, so the MoeStep's cache stays the last device allocation.
// on_route, if set, sees each MoeInput at `layer` after forwarding (the MoeStep's split is then readable via
// cache().slot).
class LayerForwardHook : public ttiom::dense::MoeHook {
public:
    LayerForwardHook(
        MoeStep& moe,
        test::dense::RefMoeHook& ref,
        int layer,
        std::function<void(const ttiom::dense::MoeInput&)> on_route = {});
    void prepare(const ttiom::dense::Context&) override;
    void begin(const ttiom::dense::Step&) override;
    void end(const ttiom::dense::Step&) override;
    int route(const ttiom::dense::MoeInput&) override;
    int variants(int layer) const override;  // the MoeStep's at every layer: its captures cover the layer under test
    void hot(const ttiom::dense::MoeDeviceInput&) override;
    void cold(const ttiom::dense::MoeInput&) override;
    void combine(const ttiom::dense::MoeDeviceInput&, ttnn::Tensor& out) override;

private:
    ttiom::dense::MoeHook& at(int layer);

    MoeStep& moe_;
    test::dense::RefMoeHook& ref_;
    int layer_;
    std::function<void(const ttiom::dense::MoeInput&)> on_route_;
};

struct Generated {
    std::vector<int32_t> tokens;
    std::vector<float> logits;  // tokens.size() × vocab when asked (row i produced token i), else empty
};

class MoeStack {
public:
    // testing::open, Engram null
    MoeStack(ttnn::MeshDevice&, const GgufSet&, std::unique_ptr<MoeStepKit>, const StackOptions&);
    MoeStack(const MoeStack&) = delete;
    MoeStack& operator=(const MoeStack&) = delete;
    ~MoeStack();  // the LayerStack first, then the kit

    // `tail` > 0 (prefill.layer_skip's T, or a test's other value): each chunk's Step::full_from by the engine's rule
    // (engine::detail::full_from); needs the stack opened with Config::layer_skip.
    int32_t prefill(std::span<const int32_t> tokens, std::vector<float>* last_logits = nullptr, std::int64_t tail = 0);
    int32_t decode(int32_t token, std::vector<float>* logits = nullptr);
    std::span<const float> score(std::span<const int32_t> tokens);  // one Score Window, ≤ 16 rows, Logits::All
    Generated generate_greedy(std::span<const int32_t> prompt, int n, bool logits = false, std::int64_t tail = 0);
    void reset();  // LayerStack::reset: the next prefill starts at 0, a new session
    ttiom::dense::LayerStack& stack();
    MoeStep& moe();
    MoeStepKit& kit();
    ttnn::MeshDevice& device();

private:
    ttnn::MeshDevice& device_;
    int chunk_tokens_;
    std::unique_ptr<MoeStepKit> kit_;
    std::unique_ptr<ttiom::dense::LayerStack> stack_;
};

}  // namespace ttiom::test::moe
