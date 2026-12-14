// SPDX-License-Identifier: Apache-2.0

// The device backend (002-ENGINE/ENGINE/DEVICE spec): the whole model behind Backend.

#include "ttiom/engine/device_backend.hpp"

#include <pthread.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/buffer_types.hpp>
#include <tt-metalium/mesh_device.hpp>

#include "dense/cpu_mask.hpp"
#include "engine/cache_reads.hpp"
#include "engine/events.hpp"
#include "memory_ledger.hpp"
#include "models/deepseek/dense/recipe.hpp"
#include "models/deepseek/kv_policy.hpp"
#include "models/deepseek/kv_reach.hpp"
#include "models/deepseek/model.hpp"
#include "moe/adapters.hpp"
#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/dense/stage.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/engram/engram.hpp"
#include "ttiom/loader/checksum.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/placement/trace.hpp"
#include "ttiom/tokenizer.hpp"

namespace ttiom::engine {

DeviceParams device_params(const Config& c) {
    DeviceParams p;
    p.model = c.get_string("model");
    p.host_model = c.get_string("host_model");
    p.sessions = static_cast<int>(c.get_int("sessions"));
    p.dense.sessions = kv_sets(c);
    p.dense.context_length = c.get_int("context_length");
    p.dense.chunk_tokens = static_cast<int>(c.get_int("prefill.chunk_tokens"));
    p.dense.layer_skip = c.get_bool("prefill.layer_skip");
    p.device.device_id = static_cast<int>(c.get_int("device.id"));
    p.device.trace_region_bytes = static_cast<std::size_t>(c.get_int("device.trace_region_mib")) << 20;
    p.device.command_queues = 2;
    p.device.metal_thread_cpus = c.get_cpus("threads.aux_cpus");
    p.step_cpu = static_cast<int>(c.get_int("threads.step_cpu"));
    p.pool.cpus = c.get_cpus("host.cpus");
    p.pool.spin_us = static_cast<int>(c.get_int("host.spin_us"));
    p.engram.decode_readers = static_cast<int>(c.get_int("engram.decode_readers"));
    p.engram.batch_readers = static_cast<int>(c.get_int("engram.batch_readers"));
    p.engram.cpus = c.get_cpus("engram.cpus");
    p.host_cache.lock = c.get_bool("memory.lock_host_variants");
    p.cap_mib = c.memory_cap_mib();
    if (const auto& s = c.value("prefill.stream_slots"); !s.is_string()) {
        p.stream_slots = s.get<int>();
    }
    if (const auto& s = c.value("prefill.sweep_tokens"); !s.is_string()) {
        p.sweep_tokens = s.get<int>();
    }
    p.cache.budget_mib = c.cache_budget_mib();
    p.cache.reserve_mib = static_cast<std::uint64_t>(c.get_int("cache.reserve_mib"));
    p.cache.verify_checksums = c.get_bool("cache.verify_checksums");
    p.cache.write_bytes = static_cast<std::size_t>(c.get_int("cache.write_kib")) << 10;
    p.reader.cpus = c.get_cpus("reader.cpus");
    p.reader.depth = reader::parse_depth(c.get_string("reader.depth"));
    p.reader.part_bytes = static_cast<std::uint64_t>(c.get_int("reader.part_kib")) << 10;
    p.reader.replica_dirs = c.get_paths("reader.replica_dirs");
    p.reader.round_robin = c.get_string("reader.replica_choice") == "round_robin";
    p.reader.cards = {p.device.device_id};  // card index 0 is the one card (§ 8.3 decision 21)
    p.reader.calibration_file = c.get_string("reader.calibration_file");
    p.cache.part_bytes = p.reader.part_bytes;
    p.cache.cpus = p.reader.cpus;
    p.host_cache.fill_cpus = p.reader.cpus;
    const auto& engram_depth = c.value("reader.engram_drive_depth");
    p.reader.engram_drive_depth = engram_depth.is_string() ? 0 : engram_depth.get<int>();
    p.placement = c.placement();
    p.placement.profile.learned = placement::learned_profile_path(p.placement, p.model);
    p.profile = {
        .shipped = p.placement.profile.shipped,  // empty: step usage profile checks next to model, else uniform
        .learned = p.placement.profile.learned,
        .read_only = p.placement.profile.read_only,
        .shipped_only = p.placement.profile.shipped_only};
    p.moe.reproducible = c.get_bool("reproducible");
    p.moe.all_cold = p.moe.reproducible && c.get_string("moe.reproducible_tier") == "host";
    p.moe.overlap = true;
    p.moe.decode_spin_us = static_cast<int>(c.get_int("host.decode_spin_us"));
    p.moe.host_fill = c.get_bool("moe.host_fill");
    const std::string candidates = c.get_string("moe.skip.candidates");
    SkipConfig& skip = p.moe.skip;
    skip.candidates = candidates == "cold"      ? SkipCandidates::cold
                      : candidates == "offline" ? SkipCandidates::offline
                                                : SkipCandidates::off;
    const ModelConstants& constants = models::deepseek::kConstants;
    skip.threshold.assign(
        static_cast<std::size_t>(constants.layers), static_cast<float>(c.get_number("moe.skip.threshold")));
    for (const auto& [layer, v] : parse_layer_thresholds(c.get_string("moe.skip.layer_thresholds"), constants.layers)) {
        skip.threshold.at(static_cast<std::size_t>(layer)) = static_cast<float>(v);
    }
    skip.mass_budget = c.get_number("moe.skip.mass_budget");
    skip.min_keep = static_cast<int>(c.get_int("moe.skip.min_keep"));
    skip.renormalize = c.get_bool("moe.skip.renormalize");
    skip.substitute = c.get_bool("moe.skip.substitute");
    // The router sorts to substitute_top only when stand-ins can run (Spec: off computes no alternates);
    // substitute_top counts the k picks among them.
    p.dense.alternates = skip.candidates != SkipCandidates::off && skip.substitute
                             ? static_cast<int>(c.get_int("moe.skip.substitute_top")) - constants.k
                             : 0;
    p.debug = c.get_string("log.level") == "debug";
    p.breakdown = c.get_bool("perf.breakdown");
    p.sync_segments = c.get_bool("perf.sync_segments");
    p.layer_events = c.get_bool("perf.layer_events");
    p.prompt_cache = prompt_cache_wanted(c);
    p.prompt_cache_mib = c.prompt_cache_host_mib();
    if (p.prompt_cache) {
        p.prompt_cache_ssd_dirs = c.prompt_cache_ssd_dirs();
    }
    return p;
}

std::string kv_identity(const GgufSet& main, const GgufSet* host) {
    io::AlignedBuffer buf(std::size_t{1} << 20);
    std::vector<std::string> lines;
    const auto append = [&](std::string_view tag, const GgufSet& set) {
        std::vector<std::string> set_lines;
        set_lines.reserve(set.shard_count());
        const auto paths = set.shard_paths();
        for (std::uint32_t s = 0; s < set.shard_count(); ++s) {
            const Checksum fp = checksum(set.reader(s), 0, set.shard_header(s).data_offset(), buf);
            set_lines.push_back(
                std::string(tag) + ":" + paths[s].filename().string() + ":" + std::to_string(set.reader(s).size()) +
                ":" + fp.hex());
        }
        std::sort(set_lines.begin(), set_lines.end());
        lines.insert(lines.end(), set_lines.begin(), set_lines.end());
    };
    append("main", main);
    if (host != nullptr) {
        append("host", *host);
    }
    std::string out;
    for (std::size_t i = 0; i < lines.size(); ++i) {
        if (i > 0) {
            out += '\n';
        }
        out += lines[i];
    }
    return out;
}

int resolve_stream_slots(std::optional<int> explicit_slots, int lanes, int workers) {
    return explicit_slots ? *explicit_slots : std::max(2, lanes + workers);
}

LedgerInputs ledger_inputs(
    const DeviceParams& p,
    std::uint64_t cap,
    CapSource source,
    const GgufSet& main,
    const host::HostForm& form,
    const reader::Reader& reader) {
    const int layers = main.layers(), experts = main.experts();
    std::vector<std::uint64_t> slot_bytes;
    slot_bytes.reserve(static_cast<std::size_t>(layers) * static_cast<std::size_t>(experts));
    for (int l = 0; l < layers; ++l) {
        for (int e = 0; e < experts; ++e) {
            slot_bytes.push_back(form.slot_bytes(l, e));
        }
    }
    const reader::Pack pack = reader::file_pack(form.locate(0, 0).file);
    const int lanes = reader.lanes(pack), workers = static_cast<int>(p.pool.cpus.size());
    const int floor = std::max(lanes + workers, resolve_stream_slots(p.stream_slots, lanes, workers));
    return LedgerInputs{
        .cap = cap,
        .cap_source = source,
        .sessions = p.dense.sessions,
        .context_length = p.dense.context_length,
        .chunk_tokens = p.dense.chunk_tokens,
        .promotion_staging_bytes = ExpertCache::staging_bytes(p.cache),
        .layers = static_cast<std::uint16_t>(layers),
        .experts = static_cast<std::uint16_t>(experts),
        .model = models::deepseek::ledger(),
        .slot_bytes = std::move(slot_bytes),
        .host_form_scratch = form.scratch_bytes(p.dense.chunk_tokens),
        .sweep_row_scratch = form.sweep_row_scratch(),
        .reserve_floor = static_cast<std::uint32_t>(floor),
        .copies_feed_promotions = form.copies_feed_promotions()};
}

namespace {
// f() inside step host_form: its errors as DeviceError "host_form: …" (host:: and Model messages carry no step name).
template <typename F>
auto at_host_form(F&& f) {
    try {
        return f();
    } catch (const std::exception& e) {
        throw DeviceError(std::string("host_form: ") + e.what());
    }
}
}  // namespace

std::unique_ptr<host::HostForm> open_host_form(const GgufSet& main, const GgufSet* host, const moe::MoeShape& shape) {
    return at_host_form([&] {
        if (host != nullptr) {
            host->validate_overlay(main);
        }
        return host::make_host_form(host != nullptr ? *host : main, shape, host == nullptr);
    });
}

bool sweeps_run(const DeviceParams& p) { return !(p.moe.reproducible && p.sessions > 1); }

std::optional<std::string> slot_floor_failure(
    const std::optional<std::uint64_t>& budget_mib,
    int sessions,
    int extra_sets,
    std::int64_t context_length,
    double kv_mib,
    std::span<const std::uint32_t> slots_per_layer) {
    if (budget_mib || slots_per_layer.empty()) {
        return std::nullopt;
    }
    const auto smallest = std::min_element(slots_per_layer.begin(), slots_per_layer.end());
    if (*smallest >= kSlotFloorPerLayer) {
        return std::nullopt;
    }
    std::uint64_t total = 0;
    for (const std::uint32_t n : slots_per_layer) {
        total += n;
    }
    const std::string sets = extra_sets == 0
                                 ? "sessions=" + std::to_string(sessions)
                                 : "sessions=" + std::to_string(sessions) +
                                       " + prompt_cache.device.sessions=" + std::to_string(extra_sets) + " KV sets";
    return "cache: " + sets + " × context_length=" + std::to_string(context_length) + " take " +
           std::to_string(std::llround(kv_mib)) + " MiB of KV and leave " + std::to_string(total) +
           " Expert Cache slots (" + std::to_string(*smallest) + " in layer " +
           std::to_string(smallest - slots_per_layer.begin()) + "), below the floor of " +
           std::to_string(kSlotFloorPerLayer) + " in every layer (" +
           std::to_string(kSlotFloorPerLayer * slots_per_layer.size()) + "); lower sessions" +
           (extra_sets == 0 ? "" : ", prompt_cache.device.sessions") + " or context_length";
}

std::unique_ptr<host::ThreadPool> make_cold_pool(const host::ThreadPoolOptions& options) {
    const dense::detail::ScopedCallerCpus caller(options.cpus);
    return std::make_unique<host::ThreadPool>(options);
}

namespace {

constexpr std::size_t kStepRows = 32;

// DRAM allocated on the device: interleaved buffers spread evenly over the banks.
std::uint64_t dram_bytes(ttnn::MeshDevice& device) {
    using tt::tt_metal::BufferType;
    const auto& allocator = device.allocator();
    return std::uint64_t{allocator->get_num_banks(BufferType::DRAM)} *
           allocator->get_statistics(BufferType::DRAM).total_allocated_bytes;
}

// Runs one startup step; any exception becomes DeviceError("<step>: <what>").
template <class F>
auto at_step(std::string_view step, F&& f) {
    try {
        return f();
    } catch (const std::exception& e) {
        throw DeviceError(std::string(step) + ": " + e.what());
    }
}

}  // namespace

nlohmann::json reader_diag(
    const reader::Reader& r,
    const reader::Replicas& replicas,
    bool round_robin,
    std::span<const std::filesystem::path> cache_dirs) {
    nlohmann::json drives = nlohmann::json::array();
    const std::span<const placement::Drive> all = r.all_drives();
    for (int d = 0; d < static_cast<int>(all.size()); ++d) {
        nlohmann::json packs = nlohmann::json::array();
        nlohmann::json copies = nlohmann::json::array();
        for (const reader::Pack p : {reader::Pack::coded, reader::Pack::host}) {
            const char* name = p == reader::Pack::coded ? "coded" : "host";
            if (r.holds(d, p)) {
                packs.push_back(name);
            }
            for (const reader::Copy& c : replicas.copies(p)) {
                if (c.disk == r.disk(d)) {
                    copies.push_back({{"pack", name}, {"path", c.path.string()}});
                }
            }
        }
        nlohmann::json cache = nlohmann::json::array();
        for (std::size_t k = 0; k < cache_dirs.size(); ++k) {
            if (r.cache_drive(k) == d) {
                cache.push_back(cache_dirs[k].string());
            }
        }
        const double rate = r.calibrated_rate_bps(d);
        drives.push_back(
            {{"disk", r.disk(d)},
             {"model", r.model(d).empty() ? nlohmann::json(nullptr) : nlohmann::json(r.model(d))},
             {"depth", all[static_cast<std::size_t>(d)].depth},
             {"rate_bps", rate > 0 ? nlohmann::json(rate) : nlohmann::json(nullptr)},
             {"card_links", all[static_cast<std::size_t>(d)].card_links},
             {"packs", std::move(packs)},
             {"engram", r.engram_drive() == d},
             {"copies", std::move(copies)},
             {"cache", std::move(cache)}});
    }
    return {{"reader", {{"choice", round_robin ? "round_robin" : "expected"}, {"drives", std::move(drives)}}}};
}

std::unique_ptr<placement::UsageProfile> open_usage_profile(
    placement::ProfileOptions opts,
    const GgufSet& main,
    const moe::MoeShape& shape,
    const std::function<void(const nlohmann::json&)>& on_diag) {
    return at_step("usage profile", [&] {
        opts.layers = static_cast<std::uint16_t>(main.layers());
        opts.experts = static_cast<std::uint16_t>(main.experts());
        opts.k = static_cast<std::uint32_t>(shape.k);
        // placement.profile.shipped empty: optional <model-dir>/usage-profile.shipped, else uniform heat.
        if (opts.shipped.empty()) {
            const std::filesystem::path candidate = main.shard_paths()[0].parent_path() / "usage-profile.shipped";
            std::error_code ec;
            if (std::filesystem::exists(candidate, ec)) {
                opts.shipped = candidate;
            } else if (on_diag) {
                on_diag({{"usage_profile", {{"shipped", "uniform"}, {"missing", candidate.string()}}}});
            }
        }
        auto profile = std::make_unique<placement::UsageProfile>(placement::UsageProfile::load(opts));
        // The file's k counts its picks; Placement weighs them as the Model's k per token, so they must agree.
        if (profile->k() != static_cast<std::uint32_t>(shape.k)) {
            throw std::runtime_error(
                opts.shipped.string() + ": k " + std::to_string(profile->k()) + ", but the Model routes " +
                std::to_string(shape.k) + " experts per token");
        }
        return profile;
    });
}

namespace {

class DeviceBackend final : public Backend {
public:
    // The Config only for the Model's KV factories at open; the rest through device_params.
    DeviceBackend(const Config& config, Notices& notices) :
        p_(device_params(config)),
        notices_(notices),
        breakdown_(perf::Breakdown::Options{
            .timed = p_.breakdown,
            .sync_segments = p_.sync_segments,
            .layer_events = p_.layer_events,
            .layers = models::deepseek::kConstants.layers}) {
        p_.dense.breakdown = &breakdown_;
        p_.engram.breakdown = &breakdown_;
        p_.moe.breakdown = &breakdown_;
        try {
            open(config);
        } catch (...) {
            close();  // in the shutdown order, not the members' reverse order
            throw;
        }
    }
    ~DeviceBackend() override { close(); }
    DeviceBackend(const DeviceBackend&) = delete;
    DeviceBackend& operator=(const DeviceBackend&) = delete;

    ModelInfo info() const override { return info_; }
    const Codec& codec() const override { return *codec_; }

    void load_initial_experts(bool wait) override {
        loads_started_ = true;
        moe_->load_initial_experts(wait, [this](const InitialLoadReport& r) {
            loads_reported_ = true;
            notices_.cache_loaded(r.ms, r.experts, r.failed);
        });
    }

    using Backend::prefill;
    using Backend::reset;
    using Backend::sample;
    using Backend::window;

    void reset(std::int32_t session) override {
        check_session(session);
        reset_host(session);
        stack_->reset(session);
        if (engram_) {
            engram_->reset(session);  // at sessions = 1 what start_pos 0 does anyway
        }
        reach_->reset(session);
        written_[static_cast<std::size_t>(session)] = false;
    }

    std::int64_t position(std::int32_t session) const override {
        check_session(session);
        return stack_->position(session);
    }

    void prefill(std::int32_t session, std::span<const std::int32_t> ids, std::size_t full_from) override {
        check_session(session);
        check_feed(session, ids, "prefill");
        check_written(session, "prefill");
        if (ids.size() > static_cast<std::size_t>(dense::sweep_rows(p_.dense))) {
            throw std::invalid_argument(
                "prefill: a chunk of " + std::to_string(ids.size()) + " ids, more than prefill.sweep_tokens " +
                std::to_string(dense::sweep_rows(p_.dense)));
        }
        if (full_from != 0 && (layer_skip_tail_ == 0 || full_from != ids.size())) {
            throw std::invalid_argument(
                "prefill: full_from " + std::to_string(full_from) + " of " + std::to_string(ids.size()) +
                " ids, with layer_skip_tail " + std::to_string(layer_skip_tail_));
        }
        if (!rows_) {
            stack_->run(dense::Step{
                .mode = dense::Mode::Prefill,
                .tokens = ids,
                .start_pos = stack_->position(),
                .logits = dense::Logits::None,
                .full_from = full_from});
            reach_->fed(session, static_cast<std::int64_t>(ids.size()), full_from != 0);
            return;
        }
        const std::int64_t start = stack_->position(session);
        const std::size_t n = ids.size();
        for (std::size_t i = 0; i < n; ++i) {
            row_sessions_[i] = session;
            row_positions_[i] = start + static_cast<std::int64_t>(i);
            row_modes_[i] = dense::Mode::Prefill;
        }
        stack_->run(dense::Step{
            .mode = dense::Mode::Prefill,
            .tokens = ids,
            .start_pos = start,
            .logits = dense::Logits::None,
            .sessions = std::span<const std::int32_t>(row_sessions_).first(n),
            .positions = std::span<const std::int64_t>(row_positions_).first(n),
            .modes = std::span<const dense::Mode>(row_modes_).first(n),
            .full_from = full_from});
        reach_->fed(session, static_cast<std::int64_t>(n), full_from != 0);
        last_row_.fill(-1);
        last_row_[static_cast<std::size_t>(session)] = static_cast<int>(n) - 1;
    }

    // Also on a cancel: MoeStep counts the prompt's rows until it (DEVICE plan decision 2).
    void end_prompt(std::int32_t session, bool /*completed*/, std::int64_t /*prompt_tokens*/) override {
        check_session(session);
        moe_->end_prompt(session);
    }

    void window(std::span<const Part> parts) override {
        if (rows_) {
            window_rows(parts);
            return;
        }
        // One session: SCHEDULER sends one decode or score part (prompts go in chunks), v1's step.
        if (parts.size() != 1 || parts[0].kind == PartKind::prompt) {
            throw std::invalid_argument("window: one decode or score part at sessions = 1");
        }
        const Part& part = parts[0];
        check_session(part.session);
        const std::span<const std::int32_t> ids = part.ids;
        const std::span<float> logits = part.logits;
        check_part(part);
        check_written(part.session, "window");
        if (part.kind == PartKind::decode) {
            stack_->run(dense::Step{
                .mode = dense::Mode::Decode,
                .tokens = ids,
                .start_pos = stack_->position(),
                .logits = dense::Logits::None});
            reach_->fed(part.session, static_cast<std::int64_t>(ids.size()), false);
            return;
        }
        stack_->run(dense::Step{
            .mode = dense::Mode::Score, .tokens = ids, .start_pos = stack_->position(), .logits = dense::Logits::All});
        reach_->fed(part.session, static_cast<std::int64_t>(ids.size()), false);
        const std::span<const float> rows = stack_->logits();
        check_read_back(rows.size(), logits.size());
        std::copy(rows.begin(), rows.end(), logits.begin());
    }

    // The seed passes unchanged: DENSE keys each draw on (seed, position), and position = prompt + step.
    void sample(std::span<const SampleRow> rows, std::span<std::int32_t> out) override {
        if (rows.size() != out.size()) {
            throw std::invalid_argument(
                "sample: " + std::to_string(out.size()) + " outputs for " + std::to_string(rows.size()) + " rows");
        }
        if (!rows_) {
            if (rows.size() != 1) {
                throw std::invalid_argument("sample: one row at sessions = 1");
            }
            check_session(rows[0].session);
            check_written(rows[0].session, "sample");
            out[0] = stack_->sample(
                dense_sampling(rows[0].sampling),
                rows[0].allowed,
                dense_penalties(rows[0].penalties, sample_counts_[0]));
            return;
        }
        if (rows.empty() || rows.size() > samples_.size()) {
            throw std::invalid_argument("sample: " + std::to_string(rows.size()) + " rows, 1 to 32");
        }
        std::uint32_t seen = 0;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const std::int32_t s = rows[i].session;
            check_session(s);
            if ((seen >> s & 1U) != 0) {
                throw std::invalid_argument("sample: two rows of session " + std::to_string(s));
            }
            seen |= 1U << s;
            check_written(s, "sample");
            const int row = last_row_[static_cast<std::size_t>(s)];
            if (row < 0) {
                throw std::logic_error("sample: session " + std::to_string(s) + " has no row in the last step");
            }
            samples_[i] = dense::RowSample{
                .row = row,
                .sampling = dense_sampling(rows[i].sampling),
                .position = stack_->position(s),
                .allowed = rows[i].allowed,
                .penalties = dense_penalties(rows[i].penalties, sample_counts_[i])};
        }
        const std::vector<std::int32_t> ids =
            stack_->sample(std::span<const dense::RowSample>(samples_).first(rows.size()));
        std::copy(ids.begin(), ids.end(), out.begin());
    }

    Picks session_picks(std::int32_t session) const override {
        check_session(session);
        const MoeCounters m = moe_->counters(session);
        return {
            .routed_picks = m.routed_picks,
            .hot_picks = m.hot_picks,
            .host_picks = m.host_picks,
            .offline_picks = m.offline_picks,
            .skipped_picks = m.skipped_picks,
            .substituted_picks = m.substituted_picks,
            .stall_ms = m.stall_ms};
    }

    Counters counters() const override {
        const MoeCounters m = moe_->counters();
        const ExpertCacheStats c = moe_->cache().stats();
        const reader::ReaderStats r = reader_->stats();
        const auto bytes = [&r](reader::ByteClass k) { return r.bytes.at(static_cast<std::size_t>(k)); };
        std::vector<DriveCounters> drives;
        for (std::size_t d = 0; d < r.drive_bytes.size(); ++d) {
            const auto& b = r.drive_bytes[d];
            drives.push_back(
                {.disk = reader_->disk(static_cast<int>(d)),
                 .demand = b[static_cast<std::size_t>(reader::ByteClass::demand)],
                 .promotion = b[static_cast<std::size_t>(reader::ByteClass::promotion)],
                 .prefetch = b[static_cast<std::size_t>(reader::ByteClass::prefetch)],
                 .fill = b[static_cast<std::size_t>(reader::ByteClass::fill)],
                 .cache = b[static_cast<std::size_t>(reader::ByteClass::cache)],
                 .rate_bps = r.drive_rate_bps.at(d)});
        }
        return {
            .routed_picks = m.routed_picks,
            .hot_picks = m.hot_picks,
            .promotions = c.done,
            .promotion_failures = c.failed,
            .evictions = c.evictions,
            .host_picks = m.host_picks,
            .offline_picks = m.offline_picks,
            .ssd_demand_bytes = bytes(reader::ByteClass::demand),
            .ssd_promotion_bytes = bytes(reader::ByteClass::promotion),
            .ssd_prefetch_bytes = bytes(reader::ByteClass::prefetch),
            .ssd_fill_bytes = bytes(reader::ByteClass::fill),
            .ssd_cache_bytes = bytes(reader::ByteClass::cache),
            .promotions_from_host = c.from_host,
            .promotion_bytes = c.bytes,
            .promotion_upload_ms = c.upload_ms,
            .skipped_picks = m.skipped_picks,
            .substituted_picks = m.substituted_picks,
            .drives = std::move(drives)};
    }

    const models::deepseek::Format1Policy* kv_policy() const override { return kv_policy_.get(); }

    std::int64_t point_reach(std::int32_t s) const override {
        check_session(s);
        return reach_->point_reach(s);
    }

    void read_rows(std::int32_t s, std::int64_t first, std::int64_t end, std::span<std::byte> out) override {
        check_session(s);
        check_rows("read_rows", first, end, stack_->position(s), out.size());
        check_written(s, "read_rows");
        stack_->read_rows(s, first, end, out);
    }

    void write_rows(std::int32_t s, std::int64_t first, std::int64_t end, std::span<const std::byte> in) override {
        check_session(s);
        check_rows("write_rows", first, end, p_.dense.context_length, in.size());
        stack_->write_rows(s, first, end, in);
        written_[static_cast<std::size_t>(s)] = true;
    }

    void read_point(std::int32_t s, std::int64_t R, std::span<std::byte> out) override {
        check_session(s);
        const std::uint32_t source = reach_->source(s, R);
        const std::size_t want = kv_policy_->point_bytes(R);
        if (out.size() != want) {
            throw std::invalid_argument(
                "DeviceBackend::read_point: " + std::to_string(out.size()) + " bytes, not " + std::to_string(want));
        }
        check_written(s, "read_point");
        stack_->read_point(s, R, out, source);
    }

    // docs/architecture.md § 8.2.10 Restore: every check before any change; EngramStage::seed first among the effects,
    // as the only one that can throw (std::out_of_range), then the Epic's steps 1, 2 and 4.
    void restore(
        std::int32_t s, std::int64_t R, std::span<const std::int32_t> tail, std::span<const std::byte> point) override {
        check_session(s);
        if (R < 0 || R >= p_.dense.context_length) {
            throw std::invalid_argument(
                "DeviceBackend::restore: R " + std::to_string(R) + " outside [0, " +
                std::to_string(p_.dense.context_length) + ")");
        }
        if (static_cast<std::int64_t>(tail.size()) != std::min<std::int64_t>(info_.restore_ids, R)) {
            throw std::invalid_argument(
                "DeviceBackend::restore: " + std::to_string(tail.size()) + " tail ids at R " + std::to_string(R));
        }
        if (!point.empty() && point.size() != kv_policy_->point_bytes(R)) {
            throw std::invalid_argument(
                "DeviceBackend::restore: a point of " + std::to_string(point.size()) + " bytes, not " +
                std::to_string(kv_policy_->point_bytes(R)));
        }
        const std::uint32_t source = point.empty() && R != 0 ? reach_->source(s, R) : 0;
        last_row_.fill(-1);  // a restore ends the last step for every Session (backend.hpp)
        if (R == 0) {
            reset(s);
            return;
        }
        if (engram_) {
            engram_->seed(s, R, tail);
        }
        reset_host(s);
        stack_->restore(s, R, point, source);
        reach_->restored(s, R, !point.empty());
        written_[static_cast<std::size_t>(s)] = false;
    }

    bool save_profile() override {
        if (trace_) {
            trace_->flush();
        }
        return profile_->save();
    }

    perf::Totals breakdown() const override { return breakdown_.totals(); }
    std::vector<perf::SegmentTimes> take_segments() override { return breakdown_.take_segments(); }
    reader::Reader* reader() override { return reader_.get(); }

private:
    // Spec § Startup, steps 2-9 (PROCESS pinned this thread, step 1); docs/engine.md § Startup gives the order.
    void open(const Config& config) {
        main_ = at_step("model", [&] { return GgufSet(p_.model); });
        if (!p_.host_model.empty()) {
            host_model_ = at_step("host_model", [&] {
                GgufSet h(p_.host_model);
                h.validate_overlay(*main_);
                return h;
            });
        }
        // Before the device opens: a GGUF unlike DeepSeek's constants, or a layout that does not qualify
        // for prefill.layer_skip, refuses.
        recipe_ = at_step("recipe", [&] { return models::deepseek::open_recipe(*main_, p_.dense); });
        layer_skip_tail_ = recipe_->layer_skip_tail();
        logit_columns_ = recipe_->logits_width();
        moe_shape_ = recipe_->moe_shape();
        form_ = open_host_form(*main_, host_model_ ? &*host_model_ : nullptr, moe_shape_);
        at_step("reader", [&] { open_reader(); });
        profile_ =
            open_usage_profile(p_.profile, *main_, moe_shape_, [this](const nlohmann::json& j) { notices_.diag(j); });
        open_memory();
        at_step("tokenizer", [&] { codec_ = models::deepseek::open_codec(*main_); });
        at_step("thread pool", [&] { pool_ = make_cold_pool(p_.pool); });
        at_step("trace", [&] { trace_ = placement::open_trace(p_.placement, moe::pack_dims(*main_, moe_shape_)); });
        const auto warn = [this](std::string_view code, std::string_view message) { notices_.warning(code, message); };
        p_.cache.warn = warn;
        // CACHE's I/O thread: card 0's uploads, for the reader's shared-link flag (SHARED-LINK); reader_ outlives the
        // cache.
        p_.cache.upload = [r = reader_.get()](bool on) { r->uploading(0, on); };
        p_.host_cache.warn = warn;
        p_.host_cache.layers = static_cast<std::uint16_t>(main_->layers());
        p_.host_cache.experts = static_cast<std::uint16_t>(main_->experts());
        // On the fill thread, also before ready; dropped once close() has begun.
        p_.moe.host_cache_loaded = [this](const HostCacheLoadReport& r) {
            if (!closing_.load()) {
                notices_.host_cache_loaded(r);
            }
        };
        // On the Step Thread inside a timed call: a layer's joined fill reads landed (STEP-WATCHDOG-FILL-JOINS).
        p_.moe.step_progress = [this] { notices_.step_progress(); };
        if (p_.debug) {  // On the Step Thread in begin: the Promotion-from-RAM run's record (PROMOTE-FROM-RAM).
            p_.moe.promotion_result = [this](const PromotionReport& r) { notices_.diag(detail::promotion_diag(r)); };
            // At every step's begin (PREFILL-STREAM's model test): the resident set, map entries only.
            p_.moe.host_residents = [this](const HostCache::Digest& d) {
                notices_.diag(nlohmann::json{{"host_residents", {{"count", d.count}, {"hash", d.hash}}}});
            };
        }
        // MoeStep keeps references to form_, p_.placement, p_.cache, reader_, ledger_.host and p_.host_cache, which
        // outlive it; its prepare() in layer_stack builds the Host Cache.
        at_step("moe", [&] {
            moe_ = std::make_unique<MoeStep>(
                moe_shape_,
                *form_,
                *main_,
                *pool_,
                p_.placement,
                *profile_,
                trace_.get(),
                p_.cache,
                *reader_,
                ledger_.host,
                p_.host_cache,
                p_.moe);
        });
        at_step("engram", [&] {
            engram_policy_ = models::deepseek::engram_policy(*main_);
            if (!engram_policy_ || engram_policy_->history() != models::deepseek::kConstants.restore_ids) {
                throw std::invalid_argument(
                    "deepseek: Engram policy history is " +
                    std::to_string(engram_policy_ ? engram_policy_->history() : 0) + ", expected " +
                    std::to_string(models::deepseek::kConstants.restore_ids));
            }
            if (engram_policy_) {
                engram_ = std::make_unique<engram::EngramStage>(*main_, *engram_policy_, p_.engram);
            }
        });
        at_step("device", [&] {
            device_ = dense::open_device(p_.device);
            dram_after_open_ = dram_bytes(*device_);
        });
        rows_ = p_.dense.sessions > 1;
        const std::string stack_step = rows_ ? "layer_stack (sessions=" + std::to_string(p_.dense.sessions) +
                                                   ", context_length=" + std::to_string(p_.dense.context_length) + ")"
                                             : std::string("layer_stack");
        at_step(stack_step, [&] {
            stack_ = dense::LayerStack::open(*device_, *main_, p_.dense, std::move(recipe_), *moe_, engram_.get());
        });
        at_step("kv_io", [&] {
            kv_policy_ = models::deepseek::kv_policy();
            reach_ = models::deepseek::reach_rule(config, p_.dense.sessions, layer_skip_tail_);
        });
        const double kv_mib = static_cast<double>(stack_->memory().kv_all()) / static_cast<double>(1 << 20);
        std::vector<std::uint32_t> slots(static_cast<std::size_t>(models::deepseek::kConstants.layers));
        for (std::size_t l = 0; l < slots.size(); ++l) {
            slots[l] = moe_->cache().slots(static_cast<int>(l)).count;
        }
        if (const auto failure = slot_floor_failure(
                p_.cache.budget_mib,
                p_.sessions,
                p_.dense.sessions - p_.sessions,
                p_.dense.context_length,
                kv_mib,
                slots)) {
            throw DeviceError(*failure);
        }
        const std::size_t step_rows =
            std::max<std::size_t>(static_cast<std::size_t>(dense::sweep_rows(p_.dense)), kStepRows);
        if (rows_) {
            row_tokens_.resize(kStepRows);
            row_sessions_.resize(step_rows);
            row_positions_.resize(step_rows);
            row_modes_.resize(step_rows);
            logit_rows_.resize(kStepRows);
            samples_.resize(kStepRows);
        }
        sample_counts_.resize(rows_ ? kStepRows : 1);
        last_row_.fill(-1);
        at_step("info", [&] {
            if (codec_->vocab() != logit_columns_) {
                throw DeviceError(
                    "the tokenizer has " + std::to_string(codec_->vocab()) + " tokens, the model " +
                    std::to_string(logit_columns_) + " logit columns");
            }
            std::uint32_t total = 0;
            for (const std::uint32_t n : slots) {
                total += n;
            }
            info_ = ModelInfo{
                .vocab = logit_columns_,
                .end_ids = models::deepseek::end_ids(*codec_),
                .max_context = p_.dense.context_length,
                .kv_mib = kv_mib,
                .cache_slots = total,
                .sessions = p_.sessions,
                .chunk_tokens = p_.dense.chunk_tokens,
                .sweep_tokens = dense::sweep_rows(p_.dense),
                .layer_skip_tail = layer_skip_tail_,
                .kv_identity = kv_identity(*main_, host_model_ ? &*host_model_ : nullptr),
                .prompt_cache_host_bytes = prompt_cache_host_.bytes,
                .prompt_cache_host_source =
                    prompt_cache_host_.bytes == 0 ? "" : prompt_cache_source_name(prompt_cache_host_.source),
                .kv_sets = p_.dense.sessions,
                // One set's own KV per extra set (§ 8.2.1); the shared chunk ring is the running Sessions' anyway.
                .prompt_cache_device_bytes =
                    prompt_cache_host_.bytes == 0
                        ? 0
                        : static_cast<std::uint64_t>(p_.dense.sessions - p_.sessions) * stack_->memory().kv_session,
                .prompt_cache_ssd_dirs =
                    prompt_cache_host_.bytes == 0 ? std::vector<PromptCacheDir>{} : prompt_cache_dirs_,
                .model = std::string(models::deepseek::kServedName),
                .restore_ids = models::deepseek::kConstants.restore_ids};
        });
    }

    // Step reader (docs/architecture.md § 10.4): the drive pools, before the device opens; one diag of the drives.
    // The Replica check (reader.replica_dirs) runs first.
    void open_reader() {
        p_.reader.warn = [this](std::string_view code, std::string_view message) { notices_.warning(code, message); };
        prompt_cache_dirs_ = prepare_cache_dirs(p_.prompt_cache_ssd_dirs, p_.reader.warn);
        p_.reader.cache_dirs.clear();
        for (const PromptCacheDir& d : prompt_cache_dirs_) {
            p_.reader.cache_dirs.push_back(d.path);
        }
        replicas_.emplace(
            reader::Replicas::open(*main_, host_model_ ? &*host_model_ : nullptr, p_.reader.replica_dirs));
        reader_ = std::make_unique<reader::Reader>(replicas_->files(), p_.reader);
        notices_.diag(reader_diag(*reader_, *replicas_, p_.reader.round_robin, p_.reader.cache_dirs));
    }

    // Step memory (docs/architecture.md § 10.8): the cap split once, before the device. The event comes first also on
    // a failure, so the split shows why.
    void open_memory() {
        const auto [cap, source] = at_step("memory", [&] { return resolve_cap(p_.cap_mib, read_memory_limits()); });
        try {
            ledger_ = resolve_sweep(
                p_.sweep_tokens,
                ledger_inputs(p_, cap, source, *main_, *form_, *reader_),
                [&](int rows) { return form_->scratch_bytes(rows); },
                *profile_,
                sweeps_run(p_));
            p_.dense.sweep_tokens = ledger_.sweep_tokens;
            p_.moe.stream_slots = resolve_stream_slots(
                p_.stream_slots,
                reader_->lanes(reader::file_pack(form_->locate(0, 0).file)),
                static_cast<int>(p_.pool.cpus.size()));
            if (p_.prompt_cache) {  // after the sweep, whose "auto" decision is made without the entry
                LedgerInputs in = ledger_inputs(p_, cap, source, *main_, *form_, *reader_);
                in.sweep_tokens = ledger_.sweep_tokens;
                in.host_form_scratch = form_->scratch_bytes(std::max(in.chunk_tokens, ledger_.sweep_tokens));
                auto [l, host] = resolve_prompt_cache(p_.prompt_cache_mib, in, *profile_, ledger_);
                ledger_ = std::move(l);
                prompt_cache_host_ = host;
                if (host.bytes == 0) {  // "auto" did not fit: the cache is off, so no extra sets; the ledger keeps them
                    p_.dense.sessions = p_.sessions;
                }
            }
        } catch (const LedgerFailure& f) {
            notices_.memory_ledger(f.ledger.event());
            throw DeviceError(f.what());  // already "memory: cap …"
        } catch (const std::exception& e) {
            throw DeviceError(std::string("memory: ") + e.what());
        }
        notices_.memory_ledger(ledger_.event());
    }

    // ARCH § 1.2: the stack, the MoE stage (the Expert Cache), the Engram stage, the device, then the host parts.
    // Idempotent; also the cleanup of a failed open.
    void close() noexcept {
        closing_.store(true);
        const auto closed = [this](const char* name) {
            if (p_.debug) {
                notices_.diag({{"close", name}});
            }
        };
        // cache_loaded comes exactly once, also when the input ends before the initial load does: cancel the rest
        // and wait for the report here, so it comes before the close diags and a wait failure gives the diag.
        if (moe_ && loads_started_ && !loads_reported_) {
            try {
                moe_->cache().freeze();
                moe_->cache().wait_initial_load();
            } catch (const std::exception& e) {
                notices_.diag({{"initial_load_not_reported", e.what()}});
            }
        }
        if (stack_) {
            stack_.reset();
            closed("layer_stack");
        }
        if (moe_) {
            moe_.reset();
            closed("moe");
        }
        if (engram_) {
            engram_.reset();
            closed("engram");
        }
        if (reader_) {
            reader_.reset();
            closed("reader");
        }
        form_.reset();
        if (device_) {
            if (p_.debug) {
                notices_.diag({{"dram_after_open", dram_after_open_}, {"dram_before_close", dram_bytes(*device_)}});
            }
            device_.reset();
            closed("device");
        }
        pool_.reset();
        profile_.reset();
        trace_.reset();
        codec_.reset();
        host_model_.reset();
        main_.reset();
    }

    // sessions > 1: one 32-row step of the parts' rows in their order (SCHEDULER's: score, prompt, decode), each row
    // at its Session's position (docs/architecture.md § 8.2.4); the score parts' logits copied from one readback.
    void window_rows(std::span<const Part> parts) {
        if (parts.empty()) {
            throw std::invalid_argument("window: no parts");
        }
        std::size_t n = 0;
        std::uint32_t seen = 0;
        bool score = false;
        for (const Part& part : parts) {
            check_session(part.session);
            if ((seen >> part.session & 1U) != 0) {
                throw std::invalid_argument("window: two parts of session " + std::to_string(part.session));
            }
            seen |= 1U << part.session;
            check_part(part);
            check_written(part.session, "window");
            n += part.ids.size();
            score = score || part.kind == PartKind::score;
        }
        if (n > kStepRows) {
            throw std::invalid_argument("window: " + std::to_string(n) + " rows, more than 32");
        }
        std::size_t r = 0;
        last_row_.fill(-1);
        for (const Part& part : parts) {
            const std::int64_t start = stack_->position(part.session);
            const dense::Mode mode = part.kind == PartKind::decode  ? dense::Mode::Decode
                                     : part.kind == PartKind::score ? dense::Mode::Score
                                                                    : dense::Mode::Prefill;
            for (std::size_t i = 0; i < part.ids.size(); ++i, ++r) {
                row_tokens_[r] = part.ids[i];
                row_sessions_[r] = part.session;
                row_positions_[r] = start + static_cast<std::int64_t>(i);
                row_modes_[r] = mode;
                logit_rows_[r] = part.kind == PartKind::score ? 1 : 0;
            }
            last_row_[static_cast<std::size_t>(part.session)] = static_cast<int>(r) - 1;
        }
        stack_->run(dense::Step{
            .mode = row_modes_[0],
            .tokens = std::span<const std::int32_t>(row_tokens_).first(n),
            .start_pos = row_positions_[0],
            .logits = score ? dense::Logits::All : dense::Logits::None,
            .sessions = std::span<const std::int32_t>(row_sessions_).first(n),
            .positions = std::span<const std::int64_t>(row_positions_).first(n),
            .modes = std::span<const dense::Mode>(row_modes_).first(n),
            .logit_rows =
                score ? std::span<const std::uint8_t>(logit_rows_).first(n) : std::span<const std::uint8_t>{}});
        for (const Part& part : parts) {
            reach_->fed(part.session, static_cast<std::int64_t>(part.ids.size()), false);
        }
        if (!score) {
            return;
        }
        const std::span<const float> rows = stack_->logits();
        std::size_t want = 0;
        for (const Part& part : parts) {
            want += part.logits.size();
        }
        check_read_back(rows.size(), want);
        std::size_t at = 0;
        for (const Part& part : parts) {
            std::copy_n(rows.begin() + static_cast<std::ptrdiff_t>(at), part.logits.size(), part.logits.begin());
            at += part.logits.size();
        }
    }

    // reset's host side, also a restore's (006-CACHE/KV-IO spec § Restore step 1).
    void reset_host(std::int32_t session) {
        if (trace_ && (p_.profile.read_only || p_.profile.shipped_only)) {
            trace_->flush();  // REQUESTS calls no save_profile() then, which flushes it otherwise
        }
        moe_->reset(session);
        last_row_[static_cast<std::size_t>(session)] = -1;
    }

    // The write-then-restore rule (KV-BACKEND decision 3): after write_rows only write_rows, restore and reset.
    void check_written(std::int32_t session, const char* call) const {
        if (written_[static_cast<std::size_t>(session)]) {
            throw std::logic_error(
                std::string("DeviceBackend::") + call + ": session " + std::to_string(session) +
                " has rows written since its last restore or reset");
        }
    }

    void check_rows(
        const char* call, std::int64_t first, std::int64_t end, std::int64_t limit, std::size_t bytes) const {
        const std::int64_t align = kv_policy_->row_align();
        if (first < 0 || first % align != 0 || first >= end || end > limit) {
            throw std::invalid_argument(
                std::string("DeviceBackend::") + call + ": rows [" + std::to_string(first) + ", " +
                std::to_string(end) + ") need a first aligned to " + std::to_string(align) +
                " and first < end <= " + std::to_string(limit));
        }
        const std::size_t want = kv_policy_->rows_bytes(first, end);
        if (bytes != want) {
            throw std::invalid_argument(
                std::string("DeviceBackend::") + call + ": " + std::to_string(bytes) + " bytes, not " +
                std::to_string(want));
        }
    }

    void check_session(std::int32_t session) const {
        if (session < 0 || session >= p_.dense.sessions) {
            throw std::invalid_argument(
                "session " + std::to_string(session) + " outside 0 .. " + std::to_string(p_.dense.sessions - 1));
        }
    }

    // A part's limits: score 1-16 ids with ids × vocab logits, decode and prompt parts without; a decode part 1 id
    // and a prompt part 1-32 at sessions > 1 (docs/architecture.md § 8.2.4 rule 4), 1-16 ids at sessions = 1 (v1).
    void check_part(const Part& part) const {
        check_feed(part.session, part.ids, "window");
        const std::size_t limit = !rows_                          ? 16
                                  : part.kind == PartKind::decode ? 1
                                  : part.kind == PartKind::score  ? 16
                                                                  : kStepRows;
        if (part.ids.size() > limit) {
            throw std::invalid_argument(
                "window: a part of " + std::to_string(part.ids.size()) + " ids, more than " + std::to_string(limit));
        }
        const std::size_t want =
            part.kind == PartKind::score ? part.ids.size() * static_cast<std::size_t>(logit_columns_) : 0;
        if (part.logits.size() != want) {
            throw std::invalid_argument(
                "window: logits hold " + std::to_string(part.logits.size()) + " values, not " + std::to_string(want));
        }
    }

    static void check_read_back(std::size_t got, std::size_t want) {
        if (got != want) {
            throw std::invalid_argument(
                "window: the stack read back " + std::to_string(got) + " values, not " + std::to_string(want));
        }
    }

    void check_feed(std::int32_t session, std::span<const std::int32_t> ids, const char* what) const {
        if (ids.empty()) {
            throw std::invalid_argument(std::string(what) + ": no ids");
        }
        const std::int64_t at = stack_->position(session);
        if (at + static_cast<std::int64_t>(ids.size()) > p_.dense.context_length) {
            throw std::invalid_argument(
                std::string(what) + ": position " + std::to_string(at) + " + " + std::to_string(ids.size()) +
                " ids exceeds context_length " + std::to_string(p_.dense.context_length));
        }
    }

    static dense::Sampling dense_sampling(const Sampling& s) {
        return {.temperature = s.temperature, .top_p = s.top_p, .top_k = s.top_k, .seed = s.seed};
    }

    // The counts copied into `store` (the two TokenCount types are kept apart, as the two Sampling types).
    static dense::Penalties dense_penalties(const Penalties& p, std::vector<dense::TokenCount>& store) {
        store.clear();
        for (const TokenCount& c : p.counts) {
            store.push_back({.id = c.id, .count = c.count});
        }
        return {.presence = p.presence, .frequency = p.frequency, .counts = store};
    }

    DeviceParams p_;  // MoeStep refers to its placement and cache members
    Notices& notices_;
    perf::Breakdown breakdown_;  // the stages' timers; before them, so it outlives them
    std::optional<GgufSet> main_;
    std::optional<GgufSet> host_model_;
    std::unique_ptr<models::deepseek::Recipe> recipe_;  // from step recipe until step layer_stack takes it
    moe::MoeShape moe_shape_{};                         // the recipe's, at step recipe
    std::unique_ptr<host::HostForm> form_;              // refers into main_ or host_model_
    MemoryLedger ledger_;                               // MoeStep's Host Cache takes its classes from ledger_.host
    PromptCacheHost prompt_cache_host_;                 // bytes 0: the Prompt Cache is off
    std::vector<PromptCacheDir> prompt_cache_dirs_;     // the usable prompt_cache.ssd.dirs, the reader's cache_dirs
    std::atomic<bool> closing_{false};                  // set first in close(): a late host_cache_loaded is dropped
    std::unique_ptr<Codec> codec_;
    std::unique_ptr<host::ThreadPool> pool_;
    std::unique_ptr<placement::UsageProfile> profile_;
    std::unique_ptr<placement::TraceRecorder> trace_;
    std::optional<reader::Replicas> replicas_;  // the reader's copies, for its diag
    std::unique_ptr<reader::Reader> reader_;    // the Expert Cache's Promotions read through it; closed after moe_
    std::unique_ptr<MoeStep> moe_;
    std::unique_ptr<engram::HashPolicy> engram_policy_;  // before engram_, which borrows it
    std::unique_ptr<engram::EngramStage> engram_;
    std::shared_ptr<ttnn::MeshDevice> device_;
    std::unique_ptr<dense::LayerStack> stack_;
    std::uint64_t dram_after_open_ = 0;
    bool loads_started_ = false;
    std::atomic<bool> loads_reported_{false};  // set on CACHE's thread
    ModelInfo info_{};
    std::int32_t logit_columns_ = 0;  // the recipe's vocab, set at open (recipe)
    std::int64_t layer_skip_tail_ = 0;
    // sessions > 1 (picked once at open): the per-row fields of a step, allocated at open (no allocation in a step).
    bool rows_ = false;
    std::vector<std::int32_t> row_tokens_, row_sessions_;
    std::vector<std::int64_t> row_positions_;
    std::vector<dense::Mode> row_modes_;
    std::vector<std::uint8_t> logit_rows_;
    std::vector<dense::RowSample> samples_;
    std::vector<std::vector<dense::TokenCount>> sample_counts_;   // samples_[i]'s penalty counts
    std::array<int, dense::kMaxSessions> last_row_{};             // each Session's row in the last step, -1 if none
    std::unique_ptr<models::deepseek::Format1Policy> kv_policy_;  // DeepSeek's, from step kv_io
    std::unique_ptr<models::deepseek::KvReach> reach_;            // fed by every reset, prefill, window and restore
    std::array<bool, dense::kMaxSessions> written_{};  // write_rows since the Session's last restore or reset
};

}  // namespace

std::unique_ptr<Backend> make_device_backend(const Config& c, Notices& notices) {
    return std::make_unique<DeviceBackend>(c, notices);
}

}  // namespace ttiom::engine
