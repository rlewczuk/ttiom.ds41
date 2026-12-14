// SPDX-License-Identifier: Apache-2.0

#include "moe_stack.hpp"

#include <sched.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "../../placement/placement_test.hpp"
#include "engine/scheduler.hpp"
#include "models/deepseek/dense/testing.hpp"
#include "moe/adapters.hpp"
#include "moe/testing.hpp"
#include "ref_hooks.hpp"
#include "ttiom/reader/replicas.hpp"

namespace ttiom::test::moe {

namespace testing = ::ttiom::models::deepseek::testing;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::Step;

namespace {

constexpr int kScoreRows = 16;

// The first n CPUs of the affinity other than 0 and 1 (the step thread's and the Expert Cache's I/O CPU).
std::vector<int> pool_cpus(int n) {
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) != 0) {
        throw std::runtime_error("make_moe_step: sched_getaffinity failed");
    }
    std::vector<int> cpus;
    for (int c = 2; c < CPU_SETSIZE && static_cast<int>(cpus.size()) < n; ++c) {
        if (CPU_ISSET(c, &set)) {
            cpus.push_back(c);
        }
    }
    if (static_cast<int>(cpus.size()) < n) {
        throw std::invalid_argument(
            "make_moe_step: the affinity has " + std::to_string(cpus.size()) + " CPUs besides 0 and 1, not " +
            std::to_string(n));
    }
    return cpus;
}

// Valgrind preloads its core into the client (no valgrind.h needed).
bool under_valgrind() {
    const char* preload = std::getenv("LD_PRELOAD");
    return preload != nullptr && std::string_view(preload).find("vgpreload") != std::string_view::npos;
}

placement::Config forced_profile(const GgufSet& main, placement::Config c) {
    c.profile.shipped_only = true;
    c.profile.read_only = true;
    if (c.profile.shipped.empty()) {
        c.profile.shipped = default_shipped_profile(main);
    }
    return c;
}

}  // namespace

std::filesystem::path default_shipped_profile(const GgufSet& main) {
    if (!main.shard_paths().empty()) {
        const std::filesystem::path beside = main.shard_paths()[0].parent_path() / "usage-profile.shipped";
        if (std::filesystem::exists(beside)) {
            return beside;
        }
    }
    return std::filesystem::path(TTIOM_SOURCE_DIR) / "data/usage-profile/usage-profile.shipped";
}

const GgufSet& model() {
    static const GgufSet set = [] {
        const char* env = std::getenv("TTIOM_MODEL");
        if (env == nullptr || *env == '\0' || !std::filesystem::exists(env)) {
            std::cerr << "skipped: TTIOM_MODEL is unset or missing\n";
            std::exit(77);
        }
        if (under_valgrind()) {
            std::cerr << "skipped: valgrind cannot run the full model tests\n";
            std::exit(77);
        }
        return GgufSet(std::filesystem::path(env));
    }();
    return set;
}

const GgufSet* host_model() {
    static const std::unique_ptr<GgufSet> set = []() -> std::unique_ptr<GgufSet> {
        const char* env = std::getenv("TTIOM_HOST_MODEL");
        if (env == nullptr || *env == '\0') {
            return nullptr;
        }
        if (!std::filesystem::exists(env)) {
            std::cerr << "skipped: TTIOM_HOST_MODEL does not exist: " << env << "\n";
            std::exit(77);
        }
        auto g = std::make_unique<GgufSet>(std::filesystem::path(env));
        g->validate_overlay(model());
        return g;
    }();
    return set.get();
}

namespace {

ExpertCacheConfig kit_cache(ExpertCacheConfig c) {
    if (c.cpus.empty()) {
        c.cpus = {1};
    }
    return c;
}

constexpr std::uint64_t kSmallHostBytes = std::uint64_t{8} << 30;  // KitHost::small: 8 GiB

// The kit's Host Cache classes over the form's slot bytes, floor = the host form's reader lanes + the pool's CPUs (as
// ENGINE's ledger_inputs): 8 GiB, or (full) every record plus each class's floor. Any size above the floors gives the
// same outputs; only the test time depends on it.
placement::HostBudget kit_budget(
    KitHost host,
    const GgufSet& main,
    const host::HostForm& form,
    const reader::Reader& reader,
    std::size_t pool_size,
    const placement::UsageProfile& profile) {
    const int layers = main.layers(), experts = main.experts();
    std::vector<std::uint64_t> slot_bytes;
    slot_bytes.reserve(static_cast<std::size_t>(layers) * static_cast<std::size_t>(experts));
    for (int l = 0; l < layers; ++l) {
        for (int e = 0; e < experts; ++e) {
            slot_bytes.push_back(form.slot_bytes(l, e));
        }
    }
    const reader::Pack pack = reader::file_pack(form.locate(0, 0).file);
    const auto floor = static_cast<std::uint32_t>(reader.lanes(pack)) + static_cast<std::uint32_t>(pool_size);
    std::uint64_t bytes = kSmallHostBytes;
    if (host == KitHost::full) {
        const std::set<std::uint64_t> sizes(slot_bytes.begin(), slot_bytes.end());
        bytes = 0;
        for (const std::uint64_t b : slot_bytes) {
            bytes += b;
        }
        for (const std::uint64_t b : sizes) {
            bytes += std::uint64_t{floor} * b;
        }
    }
    return placement::host_classes(bytes, slot_bytes, floor, profile);
}

HostCacheConfig kit_host_config(const GgufSet& main) {
    return {
        .layers = static_cast<std::uint16_t>(main.layers()),
        .experts = static_cast<std::uint16_t>(main.experts()),
        .lock = false,
        .fill_cpus = {1}};
}

// KitHost::small runs the miss path (HOST-TIER § Tests and runs): no fill, so every non-Hot expert starts Offline.
// The caller's host_cache_loaded runs, then `loaded` is set.
MoeOptions kit_moe(MoeOptions o, KitHost host, const std::shared_ptr<std::promise<void>>& loaded) {
    o.host_fill = host == KitHost::full;
    o.host_cache_loaded = [inner = std::move(o.host_cache_loaded), loaded](const HostCacheLoadReport& r) {
        if (inner) {
            inner(r);
        }
        loaded->set_value();
    };
    return o;
}

// The caller's shape, checked against the GgufSet the backend and the Host Cache are sized from.
const ttiom::moe::MoeShape& checked_shape(const GgufSet& main, const ttiom::moe::MoeShape& s) {
    if (s.layers != main.layers() || s.experts != main.experts()) {
        throw std::logic_error(
            "make_moe_step: the shape has " + std::to_string(s.layers) + " layers × " + std::to_string(s.experts) +
            " experts, the GgufSet " + std::to_string(main.layers()) + " × " + std::to_string(main.experts()));
    }
    return s;
}

}  // namespace

MoeStepKit::MoeStepKit(
    const GgufSet& main,
    const ttiom::moe::MoeShape& shape,
    const MoeStepOptions& o,
    std::vector<int> cpus,
    const GgufSet* host) :
    model_(main),
    host_model_(host),
    shape_(checked_shape(main, shape)),
    cache_(kit_cache(o.cache)),
    placement_(forced_profile(main, o.placement)),
    pool_(std::make_unique<host::ThreadPool>(host::ThreadPoolOptions{.cpus = std::move(cpus)})),
    profile_(placement::UsageProfile::load(
        {.shipped = placement_.profile.shipped,
         .learned = placement_.profile.learned,
         .read_only = true,
         .shipped_only = true})),
    reader_(reader::Replicas::open(main, host, {}).files(), reader::ReaderConfig{.cpus = {1}}),
    host_config_(kit_host_config(main)),
    form_(host::make_host_form(host != nullptr ? *host : main, shape_, host == nullptr)),
    host_(o.host),
    host_budget_(kit_budget(o.host, main, *form_, reader_, static_cast<std::size_t>(pool_->size()), profile_)),
    step_(ttiom::moe::testing::make(
        ttiom::moe::make_backend(shape_, *form_, main, *pool_, cache_, reader_, host_config_),
        shape_,
        ttiom::moe::make_policy(placement_, o.moe),
        profile_,
        o.trace,
        kit_moe(o.moe, o.host, loaded_),
        host_budget_)) {}

MoeStepKit::~MoeStepKit() = default;

MoeStep& MoeStepKit::step() { return *step_; }
host::ThreadPool& MoeStepKit::pool() { return *pool_; }
placement::UsageProfile& MoeStepKit::profile() { return profile_; }
const host::HostForm& MoeStepKit::form() { return *form_; }
KitHost MoeStepKit::host() const { return host_; }
void MoeStepKit::wait_host_cache_loaded() { loaded_future_.wait(); }
const std::byte* MoeStepKit::record(int layer, int expert) {
    const auto key = std::make_pair(layer, expert);
    const auto it = records_.find(key);
    if (it != records_.end()) {
        return it->second.data();
    }
    const GgufSet& src = host_model_ != nullptr ? *host_model_ : model_;
    const auto slices = form_->locate_slices(layer, expert);
    const std::uint64_t total = form_->slot_bytes(layer, expert);
    io::AlignedBuffer buf(static_cast<std::size_t>(total));
    std::memset(buf.data(), 0, buf.size());
    io::AlignedBuffer tmp;
    std::size_t dst_off = 0;
    for (const FileRange& s : slices) {
        if (s.size == 0) {
            continue;
        }
        const auto bytes = src.read(FileRange{reader::file_shard(s.file), s.offset, s.size}, tmp);
        std::memcpy(buf.data() + dst_off, bytes.data(), bytes.size());
        dst_off += bytes.size();
    }
    const auto [inserted, _] = records_.emplace(key, std::move(buf));
    return inserted->second.data();
}

int pool_cpus_available() {
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) != 0) {
        throw std::runtime_error("pool_cpus_available: sched_getaffinity failed");
    }
    int n = 0;
    for (int c = 2; c < CPU_SETSIZE; ++c) {
        n += CPU_ISSET(c, &set) ? 1 : 0;
    }
    return n;
}

std::vector<int> clamp_pools(const std::vector<int>& wanted, int available, std::vector<std::string>* notes) {
    const std::string why = ": the affinity has " + std::to_string(available) + " CPUs besides 0 and 1";
    std::vector<int> out;
    for (const int w : wanted) {
        const int n = std::min(w, available);
        if (n <= 0 || std::find(out.begin(), out.end(), n) != out.end()) {
            if (notes != nullptr) {
                notes->push_back("pool " + std::to_string(w) + " skipped" + why);
            }
            continue;
        }
        if (n != w && notes != nullptr) {
            notes->push_back("pool " + std::to_string(w) + " clamped to " + std::to_string(n) + why);
        }
        out.push_back(n);
    }
    return out;
}

std::unique_ptr<MoeStepKit> make_moe_step(
    const GgufSet& main, const ttiom::moe::MoeShape& shape, const MoeStepOptions& options, const GgufSet* host) {
    (void)checked_shape(main, shape);  // the logic_error before the pool's invalid_argument
    return std::unique_ptr<MoeStepKit>(new MoeStepKit(main, shape, options, pool_cpus(options.pool_size), host));
}

std::unique_ptr<MoeStepKit> kit_or_skip(
    const GgufSet& main, const ttiom::moe::MoeShape& shape, const MoeStepOptions& o, const GgufSet* host) {
    try {
        return make_moe_step(main, shape, o, host);
    } catch (const std::invalid_argument& e) {
        std::cerr << "skipped: " << e.what() << "\n";
        std::exit(77);
    }
}

placement::CardPlacement forced_placement(const ttiom::moe::MoeShape& shape, const std::vector<std::vector<int>>& hot) {
    const int layers = shape.layers;
    if (std::cmp_not_equal(hot.size(), layers)) {
        throw std::invalid_argument(
            "forced_placement: " + std::to_string(hot.size()) + " layers, not " + std::to_string(layers));
    }
    placement::CardPlacement p;
    p.spare.assign(static_cast<std::size_t>(layers), 0);
    std::uint32_t id = 1;
    for (int l = 0; l < layers; ++l) {
        const std::vector<int>& experts = hot[l];
        if (std::set<int>(experts.begin(), experts.end()).size() != experts.size()) {
            throw std::invalid_argument("forced_placement: layer " + std::to_string(l) + " repeats an expert");
        }
        p.slots.push_back(static_cast<std::uint16_t>(experts.size()));
        for (const int e : experts) {
            if (e < 0 || e >= shape.experts) {
                throw std::invalid_argument(
                    "forced_placement: expert " + std::to_string(e) + " at layer " + std::to_string(l));
            }
            p.loads.push_back(
                {.id = id++,
                 .layer = static_cast<std::uint16_t>(l),
                 .expert = static_cast<placement::Expert>(e),
                 .replaces = -1});
        }
    }
    return p;
}

std::filesystem::path write_uniform_profile(const std::filesystem::path& path, int layers, int experts, int k) {
    if (layers <= 0 || experts <= 0 || k <= 0 || k > experts) {
        throw std::invalid_argument(
            "write_uniform_profile: " + std::to_string(layers) + " layers × " + std::to_string(experts) +
            " experts at k " + std::to_string(k));
    }
    const ttiom::test::placement::ProfileFile f{
        .layers = static_cast<std::uint32_t>(layers),
        .experts = static_cast<std::uint32_t>(experts),
        .k = static_cast<std::uint32_t>(k),
        .tokens = 0,
        .source = "uniform",
        .model = "synthetic",
        .counts = std::vector<std::uint64_t>(static_cast<std::size_t>(layers) * static_cast<std::size_t>(experts), 1)};
    ttiom::test::placement::write_file(path, f.bytes());
    return path;
}

LayerForwardHook::LayerForwardHook(
    MoeStep& moe,
    test::dense::RefMoeHook& ref,
    int layer,
    std::function<void(const ttiom::dense::MoeInput&)> on_route) :
    moe_(moe), ref_(ref), layer_(layer), on_route_(std::move(on_route)) {}

ttiom::dense::MoeHook& LayerForwardHook::at(int layer) {
    if (layer == layer_) {
        return moe_;
    }
    return ref_;
}

void LayerForwardHook::prepare(const ttiom::dense::Context& c) {
    ref_.prepare(c);
    moe_.prepare(c);
}
void LayerForwardHook::begin(const Step& s) {
    ref_.begin(s);
    moe_.begin(s);
}
void LayerForwardHook::end(const Step& s) {
    ref_.end(s);
    moe_.end(s);
}
int LayerForwardHook::route(const ttiom::dense::MoeInput& in) {
    const int variant = at(in.layer).route(in);
    if (in.layer == layer_ && on_route_) {
        on_route_(in);
    }
    return variant;
}
int LayerForwardHook::variants(int layer) const { return moe_.variants(layer); }
void LayerForwardHook::hot(const ttiom::dense::MoeDeviceInput& in) { at(in.layer).hot(in); }
void LayerForwardHook::cold(const ttiom::dense::MoeInput& in) { at(in.layer).cold(in); }
void LayerForwardHook::combine(const ttiom::dense::MoeDeviceInput& in, ttnn::Tensor& out) {
    at(in.layer).combine(in, out);
}

MoeStack::MoeStack(
    ttnn::MeshDevice& device, const GgufSet& main, std::unique_ptr<MoeStepKit> kit, const StackOptions& options) :
    device_(device), chunk_tokens_(options.config.chunk_tokens), kit_(std::move(kit)) {
    ttiom::dense::MoeHook& hook =
        options.hook != nullptr ? *options.hook : static_cast<ttiom::dense::MoeHook&>(kit_->step());
    stack_ = testing::open(
        device,
        main,
        options.config,
        hook,
        nullptr,
        testing::OpenOptions{
            .weight_layers = options.weight_layers,
            .top_weights = options.top_weights,
            .embedding = options.embedding});
    if (kit_->host() == KitHost::full) {
        kit_->wait_host_cache_loaded();  // every record resident before the first step
    }
    if (options.initial_load == InitialLoad::Wait) {
        kit_->step().load_initial_experts(true);
    }
}

MoeStack::~MoeStack() { stack_.reset(); }

int32_t MoeStack::prefill(std::span<const int32_t> tokens, std::vector<float>* last_logits, std::int64_t tail) {
    if (tokens.empty()) {
        throw std::invalid_argument("MoeStack::prefill: no tokens");
    }
    for (std::size_t at = 0; at < tokens.size(); at += static_cast<std::size_t>(chunk_tokens_)) {
        const std::span<const int32_t> chunk =
            tokens.subspan(at, std::min(tokens.size() - at, static_cast<std::size_t>(chunk_tokens_)));
        const bool last = at + chunk.size() == tokens.size();
        const std::int64_t from = ::ttiom::engine::detail::full_from(
            static_cast<std::int64_t>(tokens.size() - at),
            static_cast<std::int64_t>(chunk.size()),
            chunk_tokens_,
            tail);
        stack_->run(Step{
            .mode = Mode::Prefill,
            .tokens = chunk,
            .start_pos = stack_->position(),
            .logits = last && last_logits != nullptr ? Logits::Last : Logits::None,
            .full_from = static_cast<std::size_t>(from)});
        if (last && last_logits != nullptr) {
            const std::span<const float> l = stack_->logits();
            last_logits->assign(l.begin(), l.end());
        }
    }
    moe().end_prompt(0);
    return stack_->sample(ttiom::dense::Sampling{.temperature = 0});
}

int32_t MoeStack::decode(int32_t token, std::vector<float>* logits) {
    stack_->run(Step{
        .mode = Mode::Decode,
        .tokens = std::span(&token, 1),
        .start_pos = stack_->position(),
        .logits = logits != nullptr ? Logits::Last : Logits::None});
    if (logits != nullptr) {
        const std::span<const float> l = stack_->logits();
        logits->assign(l.begin(), l.end());
    }
    return stack_->sample(ttiom::dense::Sampling{.temperature = 0});
}

std::span<const float> MoeStack::score(std::span<const int32_t> tokens) {
    if (tokens.empty() || tokens.size() > kScoreRows) {
        throw std::invalid_argument("MoeStack::score: a Score Window has 1 to 16 rows");
    }
    stack_->run(Step{.mode = Mode::Score, .tokens = tokens, .start_pos = stack_->position(), .logits = Logits::All});
    return stack_->logits();
}

Generated MoeStack::generate_greedy(std::span<const int32_t> prompt, int n, bool logits, std::int64_t tail) {
    Generated g;
    if (n <= 0) {
        return g;
    }
    std::vector<float> row;
    std::vector<float>* want = logits ? &row : nullptr;
    reset();
    int32_t t = prefill(prompt, want, tail);
    for (int i = 0;; ++i) {
        g.tokens.push_back(t);
        g.logits.insert(g.logits.end(), row.begin(), row.end());
        if (i + 1 == n) {
            return g;
        }
        t = decode(t, want);
    }
}

void MoeStack::reset() { stack_->reset(); }
ttiom::dense::LayerStack& MoeStack::stack() { return *stack_; }
MoeStep& MoeStack::moe() { return kit_->step(); }
MoeStepKit& MoeStack::kit() { return *kit_; }
ttnn::MeshDevice& MoeStack::device() { return device_; }

}  // namespace ttiom::test::moe
