// SPDX-License-Identifier: Apache-2.0

#include "ttiom/engine/fake_backend.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "dense/cpu_mask.hpp"
#include "dense/sampling.hpp"
#include "engine/cache_reads.hpp"
#include "models/deepseek/kv_policy.hpp"
#include "models/deepseek/kv_reach.hpp"
#include "models/deepseek/model.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/hostcache/host_cache.hpp"

namespace ttiom::engine {

namespace {

// The first output of the standard splitmix64 generator seeded with x (as src/dense/sampling.cpp's).
std::uint64_t splitmix64(std::uint64_t x) {
    std::uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Per row fed and per tick (spec § FakeBackend, Counters).
constexpr std::uint64_t routed_per_row = 240;
constexpr std::uint64_t hot_per_row = 120;
constexpr std::size_t max_part = 16;    // decode and score parts
constexpr std::size_t max_prompt = 32;  // a short prompt's part
constexpr std::size_t max_rows = 32;    // a window's rows

void check_layout(const FakeLogitLayout& l) {
    const auto check = [&](std::int32_t id, const char* what) {
        if (id < 0 || id >= l.vocab) {
            throw std::invalid_argument(
                std::string("FakeLogitLayout: ") + what + " id " + std::to_string(id) + " is outside the vocabulary " +
                std::to_string(l.vocab));
        }
    };
    check(l.end, "end");
    for (const std::int32_t id : l.held_ids) {
        check(id, "held");
    }
    for (const std::int32_t id : l.markup_ids) {
        check(id, "markup");
    }
}

std::optional<float> read_markup_logit(const Config& config) {
    const auto& v = config.value("fake.markup_logit");
    if (v.is_null()) {
        return std::nullopt;
    }
    return static_cast<float>(v.get<double>());
}

constexpr std::size_t kRow = models::deepseek::FakeFormat1Policy::kCellBytes;

// A row [d, splitmix64(d ⊕ tag)].
void put_row(std::span<std::byte> out, std::uint64_t d, std::uint64_t t) {
    const std::uint64_t mac = splitmix64(d ^ t);
    std::memcpy(out.data(), &d, 8);
    std::memcpy(out.data() + 8, &mac, 8);
}

// The row's d when it has the form of a row of tag t.
std::optional<std::uint64_t> get_row(std::span<const std::byte> in, std::uint64_t t) {
    std::uint64_t d = 0;
    std::uint64_t mac = 0;
    std::memcpy(&d, in.data(), 8);
    std::memcpy(&mac, in.data() + 8, 8);
    if (mac != splitmix64(d ^ t)) {
        return std::nullopt;
    }
    return d;
}

std::size_t read_sweep_tokens(const Config& config, std::size_t chunk) {
    const auto& v = config.value("prefill.sweep_tokens");
    return v.is_string() ? chunk : v.get<std::size_t>();
}

}  // namespace

FakeBackend::FakeBackend(const Config& config, Notices& notices) :
    notices_(notices),
    codec_(models::deepseek::fake_codec()),
    end_ids_(models::deepseek::end_ids(codec_)),
    layout_(fake_logit_layout()),
    model_(models::deepseek::kServedName),
    restore_ids_(models::deepseek::kConstants.restore_ids),
    kv_policy_(models::deepseek::fake_kv_policy()),
    salt_(static_cast<std::uint64_t>(config.get_int("fake.salt"))),
    eos_after_(config.get_int("fake.eos_after")),
    tie_(config.get_bool("fake.tie_logits")),
    kv_logits_(config.get_bool("fake.kv_logits")),
    special_logit_(static_cast<float>(config.get_number("fake.special_logit"))),
    markup_logit_(read_markup_logit(config)),
    step_ms_(config.get_int("fake.step_ms")),
    hang_at_(config.get_int("fake.hang_at_step")),
    throw_at_(config.get_int("fake.throw_at_step")),
    warn_at_(config.get_int("fake.warn_at_step")),
    join_at_(config.get_int("fake.join_at_step")),
    join_marks_(config.get_int("fake.join_marks")),
    join_every_ms_(config.get_int("fake.join_every_ms")),
    join_stall_(config.get_bool("fake.join_stall")),
    chunk_(static_cast<std::size_t>(config.get_int("prefill.chunk_tokens"))),
    sweep_(read_sweep_tokens(config, chunk_)),
    max_context_(config.get_int("context_length")),
    sessions_(kv_sets(config)),
    running_(static_cast<std::int32_t>(config.get_int("sessions"))),
    profile_writes_(!config.placement().profile.read_only && !config.placement().profile.shipped_only),
    prompt_cache_bytes_(!prompt_cache_wanted(config) ? 0 : config.prompt_cache_host_mib().value_or(4096) << 20),
    prompt_cache_source_(config.prompt_cache_host_mib() ? "set" : "host_cache"),
    prompt_cache_dirs_(
        prompt_cache_wanted(config)
            ? prepare_cache_dirs(
                  config.prompt_cache_ssd_dirs(),
                  [&notices](std::string_view code, std::string_view message) { notices.warning(code, message); })
            : std::vector<PromptCacheDir>{}),
    aux_cpus_(config.get_cpus("threads.aux_cpus")),
    seqs_(static_cast<std::size_t>(sessions_)),
    breakdown_(perf::Breakdown::Options{
        .timed = config.get_bool("perf.breakdown"),
        .sync_segments = config.get_bool("perf.sync_segments"),
        .layer_events = config.get_bool("perf.layer_events"),
        .layers = models::deepseek::kConstants.layers}),
    picks_(static_cast<std::size_t>(sessions_)) {
    for (Sequence& s : seqs_) {
        s.last_row.resize(static_cast<std::size_t>(layout_.vocab));
    }
    reach_ = models::deepseek::reach_rule(config, sessions_, 0);
}

FakeBackend::~FakeBackend() {
    std::vector<std::thread> loaders;
    {
        const std::lock_guard lock(mutex_);
        loaders.swap(loaders_);
    }
    for (auto& t : loaders) {
        t.join();
    }
}

FakeLogitLayout fake_logit_layout() {
    const FakeCodec& fake = models::deepseek::fake_codec();
    const ByteCodec codec(fake);
    FakeLogitLayout l{
        .vocab = codec.vocab(),
        .end = models::deepseek::end_ids(codec).front(),
        .held_ids = fake.held_ids,
        .markup_ids = fake.markup_ids};
    check_layout(l);
    return l;
}

void FakeBackend::logits(
    const FakeLogitLayout& layout,
    std::uint64_t salt,
    std::int64_t eos_after,
    bool tie,
    std::int64_t p,
    std::int32_t x,
    std::uint64_t g,
    std::span<float> row,
    float special_logit,
    std::optional<float> markup_logit) {
    if (row.size() != static_cast<std::size_t>(layout.vocab)) {
        throw std::invalid_argument(
            "FakeBackend::logits: the row has " + std::to_string(row.size()) + " values, not " +
            std::to_string(layout.vocab));
    }
    check_layout(layout);
    const std::uint64_t base =
        splitmix64(splitmix64(splitmix64(salt) ^ static_cast<std::uint64_t>(p)) ^ static_cast<std::uint64_t>(x));
    constexpr std::int32_t first_byte = 3;
    constexpr std::int32_t end_byte = first_byte + 256;
    for (std::int32_t id = first_byte; id < end_byte; ++id) {
        const std::uint64_t h = splitmix64(base ^ static_cast<std::uint64_t>(id));
        // 24 bits times 2^-20 minus 8: exact in fp32.
        const float v = static_cast<float>(static_cast<double>(h >> 40) * 0x1p-24 * 16 - 8);
        row[static_cast<std::size_t>(id)] = tie ? std::round(v) : v;
    }
    std::fill(row.begin(), row.begin() + first_byte, special_logit);
    std::fill(row.begin() + end_byte, row.end(), special_logit);
    for (const std::int32_t id : layout.held_ids) {
        row[static_cast<std::size_t>(id)] = -30.0f;
    }
    row[static_cast<std::size_t>(layout.end)] =
        eos_after >= 0 && g >= static_cast<std::uint64_t>(eos_after) ? 30.0f : -30.0f;
    if (markup_logit) {
        for (const std::int32_t id : layout.markup_ids) {
            row[static_cast<std::size_t>(id)] = tie ? std::round(*markup_logit) : *markup_logit;
        }
    }
}

ModelInfo FakeBackend::info() const {
    return {
        .vocab = codec_.vocab(),
        .end_ids = end_ids_,
        .max_context = max_context_,
        .kv_mib = 0,
        .cache_slots = 0,
        .sessions = running_,
        .chunk_tokens = static_cast<std::int64_t>(chunk_),
        .sweep_tokens = static_cast<std::int64_t>(sweep_),
        .kv_identity = "fake\nfake.salt=" + std::to_string(salt_),
        .prompt_cache_host_bytes = prompt_cache_bytes_,
        .prompt_cache_host_source = prompt_cache_bytes_ == 0 ? "" : prompt_cache_source_,
        .kv_sets = sessions_,
        .prompt_cache_ssd_dirs = prompt_cache_dirs_,
        .model = model_,
        .restore_ids = restore_ids_};
}

void FakeBackend::load_initial_experts(bool wait) {
    {
        const std::lock_guard lock(mutex_);
        record_.initial_loads.push_back(wait);
        if (!wait) {
            loaders_.emplace_back([this] {
                notices_.cache_loaded(0, 0, 0);
                notices_.host_cache_loaded({.ms = 0, .experts = 0, .failed = 0, .bytes = 0});
            });
            // Started on the Step Thread (Engine::run): pinned from here, so it never runs on threads.step_cpu.
            dense::detail::name_and_pin(loaders_.back(), "fake_loads", aux_cpus_);
            return;
        }
    }
    notices_.cache_loaded(0, 0, 0);
    notices_.host_cache_loaded({.ms = 0, .experts = 0, .failed = 0, .bytes = 0});
}

FakeBackend::Sequence& FakeBackend::seq(std::int32_t session) {
    return const_cast<Sequence&>(std::as_const(*this).seq(session));  // NOLINT(cppcoreguidelines-pro-type-const-cast)
}

const FakeBackend::Sequence& FakeBackend::seq(std::int32_t session) const {
    if (session < 0 || session >= sessions_) {
        throw std::invalid_argument(
            "FakeBackend: session " + std::to_string(session) + " outside [0, " + std::to_string(sessions_) + ")");
    }
    return seqs_[static_cast<std::size_t>(session)];
}

void FakeBackend::reset(std::int32_t session) {
    Sequence& s = seq(session);
    s.position = 0;
    s.generated = 0;
    s.has_row = false;
    s.prompt_open = false;
    s.prompt_chunks = 0;
    s.digests.clear();
    s.write_pending = false;
    s.written.clear();
    reach_->reset(session);
    const std::lock_guard lock(mutex_);
    ++record_.resets;
    record_.reset_log.push_back({.session = session, .after_step = next_step_});
    picks_[static_cast<std::size_t>(session)] = {};
}

std::int64_t FakeBackend::position(std::int32_t session) const { return seq(session).position; }

void FakeBackend::check_feed(const Sequence& s, std::span<const std::int32_t> ids) const {
    if (ids.empty()) {
        throw std::invalid_argument("FakeBackend: no ids to feed");
    }
    if (s.position + static_cast<std::int64_t>(ids.size()) > max_context_) {
        throw std::invalid_argument(
            "FakeBackend: feeding " + std::to_string(ids.size()) + " ids at position " + std::to_string(s.position) +
            " passes context_length " + std::to_string(max_context_));
    }
}

// Decision 4: the step number is taken when the step starts, so each *_at_step fires once.
std::uint64_t FakeBackend::begin_step() {
    const std::uint64_t step = next_step_++;
    const auto n = static_cast<std::int64_t>(step);
    if (n == hang_at_) {
        std::unique_lock lock(mutex_);
        hang_cv_.wait(lock, [this] { return hang_released_; });
    }
    if (n == join_at_) {  // joined reads landing every join_every_ms, each a progress mark; then a stall, if asked
        for (std::int64_t k = 0; k < join_marks_; ++k) {
            std::this_thread::sleep_for(std::chrono::milliseconds(join_every_ms_));
            notices_.step_progress();
        }
        if (join_stall_) {
            std::unique_lock lock(mutex_);
            hang_cv_.wait(lock, [this] { return hang_released_; });
        }
    }
    if (n == throw_at_) {
        throw DeviceError("fake.throw_at_step " + std::to_string(n));
    }
    if (n == warn_at_) {
        {
            const std::lock_guard lock(mutex_);
            ++counters_.promotion_failures;
        }
        notices_.warning("promotion_failed", "fake.warn_at_step " + std::to_string(n));
    }
    {
        const std::lock_guard lock(mutex_);
        ++record_.steps;
    }
    breakdown_.step();
    breakdown_.writes(perf::Write::p, 1);
    if (step_ms_ > 0) {
        const auto t0 = breakdown_.now();
        {
            const perf::Scope s(&breakdown_, perf::Part::device_a);
            std::this_thread::sleep_for(std::chrono::milliseconds(step_ms_));
        }
        if (breakdown_.sync_segments()) {
            perf::SegmentTimes& seg = breakdown_.segments();
            const auto layers = static_cast<double>(seg.a_ms.size());
            const double each =
                std::chrono::duration<double, std::milli>(breakdown_.now() - t0).count() / ((2 * layers) + 1);
            std::ranges::fill(seg.a_ms, each);
            std::ranges::fill(seg.b_ms, each);
            seg.h_ms = each;
        }
    }
    if (breakdown_.layer_events()) {
        // Event e of layer L at e + L / 100 ms: increasing in the order of perf::Event, one value per layer.
        auto& events = breakdown_.segments().events;
        for (std::size_t l = 0; l < events.size(); ++l) {
            for (std::size_t e = 0; e < perf::kEvents; ++e) {
                events[l][e] = static_cast<float>(e) + (static_cast<float>(l) / 100.0F);
            }
        }
    }
    return step;
}

void FakeBackend::row(const Sequence& s, std::int64_t p, std::int32_t x, std::span<float> out) const {
    const std::uint64_t salt = kv_logits_ ? salt_ ^ s.digests[static_cast<std::size_t>(p)] : salt_;
    logits(layout_, salt, eos_after_, tie_, p, x, s.generated, out, special_logit_, markup_logit_);
}

void FakeBackend::extend(Sequence& s, std::span<const std::int32_t> ids) const {
    std::uint64_t d = s.digests.empty() ? splitmix64(salt_) : s.digests.back();
    auto q = static_cast<std::uint64_t>(s.digests.size());
    for (const std::int32_t x : ids) {
        d = splitmix64(d + static_cast<std::uint64_t>(x) * 0x9E3779B97F4A7C15ULL + q++);
        s.digests.push_back(d);
    }
}

void FakeBackend::count_rows(std::int32_t session, std::size_t rows) {
    const std::lock_guard lock(mutex_);
    counters_.routed_picks += routed_per_row * rows;
    counters_.hot_picks += hot_per_row * rows;
    Picks& p = picks_[static_cast<std::size_t>(session)];
    p.routed_picks += routed_per_row * rows;
    p.hot_picks += hot_per_row * rows;
}

void FakeBackend::tick() {
    const std::lock_guard lock(mutex_);
    ++record_.ticks;
    ++counters_.promotions;
    ++counters_.evictions;
}

// The prompt opens at its first chunk or part.
void FakeBackend::feed_prompt(Sequence& s, std::uint64_t step) {
    if (!s.prompt_open) {
        s.prompt_open = true;
        s.prompt_start = s.position;
        s.prompt_chunks = 0;
    }
    s.prompt_step = step;
}

void FakeBackend::prefill(std::int32_t session, std::span<const std::int32_t> ids, std::size_t full_from) {
    Sequence& s = seq(session);
    check_feed(s, ids);
    if (full_from != 0) {  // it reports layer_skip_tail 0
        throw std::invalid_argument("FakeBackend::prefill: full_from " + std::to_string(full_from) + ", not 0");
    }
    if (ids.size() > sweep_) {
        throw std::invalid_argument(
            "FakeBackend::prefill: a chunk of " + std::to_string(ids.size()) + " ids, more than " +
            std::to_string(sweep_));
    }
    check_not_written(s, "prefill");
    const std::uint64_t step = begin_step();
    feed_prompt(s, step);
    ++s.prompt_chunks;
    extend(s, ids);
    reach_->fed(session, static_cast<std::int64_t>(ids.size()), false);
    s.position += static_cast<std::int64_t>(ids.size());
    count_rows(session, ids.size());
    // Only the last fed row is ever read (by sample): the inner rows are not computed.
    {
        const perf::Scope d(&breakdown_, perf::Part::dispatch);
        row(s, s.position - 1, ids.back(), s.last_row);
    }
    s.has_row = true;
    const std::lock_guard lock(mutex_);
    record_.chunks.push_back({.session = session, .step = step, .length = ids.size()});
}

void FakeBackend::end_prompt(std::int32_t session, bool completed, std::int64_t prompt_tokens) {
    Sequence& s = seq(session);
    if (completed) {
        tick();
    }
    const FakePrefill p{
        .start = s.prompt_open ? s.prompt_start : s.position,
        .tokens = static_cast<std::size_t>(prompt_tokens),
        .chunks = s.prompt_open ? s.prompt_chunks : 0,
        .completed = completed,
        .session = session,
        .step = s.prompt_step};
    s.prompt_open = false;
    s.prompt_chunks = 0;
    const std::lock_guard lock(mutex_);
    record_.prefills.push_back(p);
}

void FakeBackend::window(std::span<const Part> parts) {
    if (parts.empty()) {
        throw std::invalid_argument("FakeBackend::window: no parts");
    }
    const auto v = static_cast<std::size_t>(layout_.vocab);
    std::size_t rows = 0;
    bool ticks = false;
    std::vector<bool> seen(static_cast<std::size_t>(sessions_));
    for (const Part& p : parts) {
        const Sequence& s = seq(p.session);
        if (seen[static_cast<std::size_t>(p.session)]) {
            throw std::invalid_argument("FakeBackend::window: two parts of session " + std::to_string(p.session));
        }
        seen[static_cast<std::size_t>(p.session)] = true;
        check_feed(s, p.ids);
        check_not_written(s, "window");
        const std::size_t limit = p.kind == PartKind::prompt ? max_prompt : max_part;
        if (p.ids.size() > limit) {
            throw std::invalid_argument(
                "FakeBackend::window: a part of " + std::to_string(p.ids.size()) + " ids, more than " +
                std::to_string(limit));
        }
        const std::size_t want = p.kind == PartKind::score ? p.ids.size() * v : 0;
        if (p.logits.size() != want) {
            throw std::invalid_argument(
                "FakeBackend::window: " + std::to_string(p.logits.size()) + " logits for " +
                std::to_string(p.ids.size()) + " ids");
        }
        rows += p.ids.size();
        ticks = ticks || p.kind != PartKind::prompt;
    }
    if (rows > max_rows) {
        throw std::invalid_argument("FakeBackend::window: " + std::to_string(rows) + " rows, more than 32");
    }
    const std::uint64_t step = begin_step();
    std::vector<FakeWindow> records;
    {
        const perf::Scope dispatch(&breakdown_, perf::Part::dispatch);
        for (const Part& p : parts) {
            Sequence& s = seq(p.session);
            const std::int64_t start = s.position;
            extend(s, p.ids);
            if (p.kind == PartKind::score) {
                for (std::size_t i = 0; i < p.ids.size(); ++i) {
                    row(s, start + static_cast<std::int64_t>(i), p.ids[i], p.logits.subspan(i * v, v));
                }
                const auto last = p.logits.subspan((p.ids.size() - 1) * v, v);
                s.last_row.assign(last.begin(), last.end());
            } else {
                row(s, start + static_cast<std::int64_t>(p.ids.size()) - 1, p.ids.back(), s.last_row);
            }
            if (p.kind == PartKind::prompt) {
                feed_prompt(s, step);
            }
            s.has_row = true;
            reach_->fed(p.session, static_cast<std::int64_t>(p.ids.size()), false);
            s.position += static_cast<std::int64_t>(p.ids.size());
            count_rows(p.session, p.ids.size());
            records.push_back(
                {.start = start,
                 .length = p.ids.size(),
                 .all_logits = p.kind == PartKind::score,
                 .session = p.session,
                 .step = step});
        }
    }
    if (ticks) {
        tick();
    }
    const std::lock_guard lock(mutex_);
    record_.windows.insert(record_.windows.end(), records.begin(), records.end());
}

void FakeBackend::sample(std::span<const SampleRow> rows, std::span<std::int32_t> out) {
    if (out.size() != rows.size()) {
        throw std::invalid_argument(
            "FakeBackend::sample: " + std::to_string(out.size()) + " outputs for " + std::to_string(rows.size()) +
            " rows");
    }
    std::vector<bool> seen(static_cast<std::size_t>(sessions_));
    for (const SampleRow& r : rows) {
        const Sequence& s = seq(r.session);
        if (seen[static_cast<std::size_t>(r.session)]) {
            throw std::invalid_argument("FakeBackend::sample: two rows of session " + std::to_string(r.session));
        }
        seen[static_cast<std::size_t>(r.session)] = true;
        check_not_written(s, "sample");
        if (!s.has_row) {
            throw std::logic_error("FakeBackend::sample: no row fed since the last reset or restore");
        }
    }
    const perf::Scope sampling(&breakdown_, perf::Part::sampling);
    breakdown_.readback();
    const std::uint64_t last_step = next_step_ > 0 ? next_step_ - 1 : 0;
    std::vector<dense::TokenCount> counts;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const SampleRow& r = rows[i];
        Sequence& s = seq(r.session);
        const dense::Sampling d{
            .temperature = r.sampling.temperature,
            .top_p = r.sampling.top_p,
            .top_k = r.sampling.top_k,
            .seed = r.sampling.seed};
        counts.clear();
        for (const TokenCount& c : r.penalties.counts) {
            counts.push_back({.id = c.id, .count = c.count});
        }
        const dense::Penalties p{
            .presence = r.penalties.presence, .frequency = r.penalties.frequency, .counts = counts};
        out[i] = dense::sample_logits(s.last_row, d, static_cast<std::int64_t>(r.step), r.allowed, p);
        ++s.generated;
    }
    const std::lock_guard lock(mutex_);
    for (const SampleRow& r : rows) {
        record_.samples.push_back({.session = r.session, .step = last_step});
    }
}

void FakeBackend::check_not_written(const Sequence& s, const char* call) const {
    if (s.write_pending) {
        throw std::logic_error(
            std::string("FakeBackend::") + call + ": session " + std::to_string(&s - seqs_.data()) +
            " has rows written since its last restore or reset");
    }
}

const models::deepseek::Format1Policy* FakeBackend::kv_policy() const { return kv_policy_.get(); }

std::int64_t FakeBackend::point_reach(std::int32_t session) const {
    (void)seq(session);
    return reach_->point_reach(session);
}

namespace {

void check_rows(
    const char* call,
    std::int64_t first,
    std::int64_t end,
    std::int64_t limit,
    std::int64_t align,
    std::size_t bytes,
    std::size_t want) {
    if (first < 0 || first % align != 0 || first >= end || end > limit) {
        throw std::invalid_argument(
            std::string("FakeBackend::") + call + ": rows [" + std::to_string(first) + ", " + std::to_string(end) +
            ") need a first aligned to " + std::to_string(align) + " and first < end <= " + std::to_string(limit));
    }
    if (bytes != want) {
        throw std::invalid_argument(
            std::string("FakeBackend::") + call + ": " + std::to_string(bytes) + " bytes, not " + std::to_string(want));
    }
}

std::string cell_name(const models::deepseek::FakeCell& c) {
    return "tag " + std::to_string(c.tag >> 32) + ":" + std::to_string(c.tag & 0xFFFFFFFFULL) + " position " +
           std::to_string(c.position);
}

}  // namespace

void FakeBackend::put_cells(
    const Sequence& s, std::span<const models::deepseek::FakeCell> cells, std::span<std::byte> out) const {
    std::size_t at = 0;
    for (const models::deepseek::FakeCell& c : cells) {
        if (c.position < 0) {
            std::fill_n(out.begin() + static_cast<std::ptrdiff_t>(at), kRow, std::byte{0});
        } else {
            put_row(out.subspan(at, kRow), s.digests[static_cast<std::size_t>(c.position)], c.tag);
        }
        at += kRow;
    }
}

void FakeBackend::read_rows(std::int32_t session, std::int64_t first, std::int64_t end, std::span<std::byte> out) {
    const Sequence& s = seq(session);
    check_rows(
        "read_rows",
        first,
        end,
        s.position,
        kv_policy_->row_align(),
        out.size(),
        first < end ? kv_policy_->rows_bytes(first, end) : 0);
    check_not_written(s, "read_rows");
    {
        const std::lock_guard lock(mutex_);
        ++record_.kv_reads;
    }
    put_cells(s, kv_policy_->row_cells(first, end), out);
}

void FakeBackend::write_rows(
    std::int32_t session, std::int64_t first, std::int64_t end, std::span<const std::byte> in) {
    Sequence& s = seq(session);
    check_rows(
        "write_rows",
        first,
        end,
        max_context_,
        kv_policy_->row_align(),
        in.size(),
        first < end && first >= 0 ? kv_policy_->rows_bytes(first, end) : 0);
    // Every row's form before any change; a zero cell (past `end` in its row group) holds zeros and is not stored.
    const std::vector<models::deepseek::FakeCell> cells = kv_policy_->row_cells(first, end);
    std::vector<std::uint64_t> ds;
    ds.reserve(cells.size());
    for (std::size_t i = 0; i < cells.size(); ++i) {
        const auto bytes = in.subspan(i * kRow, kRow);
        if (cells[i].position < 0) {
            if (std::any_of(bytes.begin(), bytes.end(), [](std::byte b) { return b != std::byte{0}; })) {
                throw std::logic_error("FakeBackend::write_rows: the row of " + cell_name(cells[i]) + " is not zero");
            }
            ds.push_back(0);
            continue;
        }
        const auto d = get_row(bytes, cells[i].tag);
        if (!d) {
            throw std::logic_error("FakeBackend::write_rows: the row of " + cell_name(cells[i]) + " is not a row");
        }
        ds.push_back(*d);
    }
    for (std::size_t i = 0; i < cells.size(); ++i) {
        if (cells[i].position < 0) {
            continue;
        }
        auto& rows = s.written[cells[i].tag];
        rows.resize(static_cast<std::size_t>(max_context_));
        rows[static_cast<std::size_t>(cells[i].position)] = ds[i];
    }
    s.write_pending = true;
}

void FakeBackend::read_point(std::int32_t session, std::int64_t R, std::span<std::byte> out) {
    const Sequence& s = seq(session);
    (void)reach_->source(session, R);
    const std::size_t want = kv_policy_->point_bytes(R);
    if (out.size() != want) {
        throw std::invalid_argument(
            "FakeBackend::read_point: " + std::to_string(out.size()) + " bytes, not " + std::to_string(want));
    }
    check_not_written(s, "read_point");
    {
        const std::lock_guard lock(mutex_);
        ++record_.kv_reads;
    }
    put_cells(s, kv_policy_->point_cells(R), out);
}

void FakeBackend::restore(
    std::int32_t session, std::int64_t R, std::span<const std::int32_t> tail, std::span<const std::byte> point) {
    Sequence& s = seq(session);
    if (R < 0 || R >= max_context_) {
        throw std::invalid_argument(
            "FakeBackend::restore: R " + std::to_string(R) + " outside [0, " + std::to_string(max_context_) + ")");
    }
    if (static_cast<std::int64_t>(tail.size()) != std::min<std::int64_t>(restore_ids_, R)) {
        throw std::invalid_argument(
            "FakeBackend::restore: " + std::to_string(tail.size()) + " tail ids at R " + std::to_string(R));
    }
    if (!point.empty() && point.size() != kv_policy_->point_bytes(R)) {
        throw std::invalid_argument(
            "FakeBackend::restore: a point of " + std::to_string(point.size()) + " bytes, not " +
            std::to_string(kv_policy_->point_bytes(R)));
    }
    if (point.empty() && R != 0) {
        (void)reach_->source(session, R);
    }
    const auto fail = [](const std::string& what) { throw std::logic_error("FakeBackend::restore: " + what); };
    // The rows [0, R): each cell the written one, else the Session's own; every position named, its cells agreeing.
    std::vector<std::optional<std::uint64_t>> found(static_cast<std::size_t>(R));
    for (const models::deepseek::FakeCell& c : kv_policy_->row_cells(0, R)) {
        if (c.position < 0) {
            continue;  // a zero cell past R in its row group
        }
        std::optional<std::uint64_t> d;
        if (const auto w = s.written.find(c.tag); w != s.written.end()) {
            d = w->second[static_cast<std::size_t>(c.position)];
        }
        if (!d && c.position < s.position) {
            d = s.digests[static_cast<std::size_t>(c.position)];
        }
        if (!d) {
            fail("the row of " + cell_name(c) + " is missing");
        }
        auto& digest = found[static_cast<std::size_t>(c.position)];
        if (digest && *digest != *d) {
            fail("the row of " + cell_name(c) + " disagrees with the other rows of its position");
        }
        digest = d;
    }
    std::vector<std::uint64_t> digests(static_cast<std::size_t>(R));
    for (std::int64_t q = 0; q < R; ++q) {
        const auto& d = found[static_cast<std::size_t>(q)];
        if (!d) {
            fail("position " + std::to_string(q) + "'s rows are missing");
        }
        digests[static_cast<std::size_t>(q)] = *d;
    }
    // The point's cells, or (in place) the Session's own digests, agree with the rows.
    const std::vector<models::deepseek::FakeCell> cells = kv_policy_->point_cells(R);
    for (std::size_t i = 0; i < cells.size(); ++i) {
        const models::deepseek::FakeCell& c = cells[i];
        if (point.empty()) {
            if (c.position >= 0 &&
                s.digests[static_cast<std::size_t>(c.position)] != digests[static_cast<std::size_t>(c.position)]) {
                fail("the Session's own " + cell_name(c) + " disagrees with the rows");
            }
            continue;
        }
        const auto bytes = point.subspan(i * kRow, kRow);
        if (c.position < 0) {
            if (std::any_of(bytes.begin(), bytes.end(), [](std::byte b) { return b != std::byte{0}; })) {
                fail("the point's " + cell_name(c) + " is not zero");
            }
            continue;
        }
        const auto d = get_row(bytes, c.tag);
        if (!d || *d != digests[static_cast<std::size_t>(c.position)]) {
            fail("the point's " + cell_name(c) + (d ? " disagrees with the rows" : " is not a row"));
        }
    }
    const std::uint64_t after = next_step_;
    for (Sequence& other : seqs_) {  // a restore ends the last step for every Session (backend.hpp)
        other.has_row = false;
    }
    if (R == 0) {
        reset(session);
    } else {
        s.digests = std::move(digests);
        s.position = R;
        s.generated = 0;
        s.has_row = false;
        s.prompt_open = false;
        s.prompt_chunks = 0;
        s.write_pending = false;
        s.written.clear();
        reach_->restored(session, R, !point.empty());
    }
    const std::lock_guard lock(mutex_);
    picks_[static_cast<std::size_t>(session)] = {};
    record_.restore_log.push_back({.session = session, .R = R, .in_place = point.empty(), .after_step = after});
}

Counters FakeBackend::counters() const {
    const std::lock_guard lock(mutex_);
    return counters_;
}

Picks FakeBackend::session_picks(std::int32_t session) const {
    (void)seq(session);
    const std::lock_guard lock(mutex_);
    return picks_[static_cast<std::size_t>(session)];
}

bool FakeBackend::save_profile() {
    const std::lock_guard lock(mutex_);
    ++record_.save_calls;
    if (profile_writes_) {
        ++record_.saves;
    }
    return true;
}

FakeRecord FakeBackend::record() const {
    const std::lock_guard lock(mutex_);
    return record_;
}

void FakeBackend::release_hang() {
    {
        const std::lock_guard lock(mutex_);
        hang_released_ = true;
    }
    hang_cv_.notify_all();
}

std::unique_ptr<Backend> make_fake_backend(const Config& config, Notices& notices) {
    return std::make_unique<FakeBackend>(config, notices);
}

}  // namespace ttiom::engine
