// SPDX-License-Identifier: Apache-2.0

// Qwen's Prompt Cache through the engine on the device (QWEN-STACK/ASSEMBLY; DeepSeek's test/engine/
// test_engine_cache_exact.cpp and test_engine_cache_ssd_model.cpp on Qwen), in process on RUNTIME's harness
// (support/engine_run.hpp), Reproducible Mode with prompt_cache.reproducible. A ForwardBackend over the device backend
// reads a Session's state as the engine saves each point and right after each restore, and records the prompt calls.
//
// cache_exact: three engines with one config (sessions 2, prompt_cache.device.sessions 1). A is the passage (no BOS)
// with a mark M = 777 (odd, past a Block, not group-aligned, inside A's one chunk) and history_end n, 32 greedy ids.
//   E1: A, then B_dev and B_host (A + A's ids + 16 fixed ids) in one write: B_dev continues A's parked set in place
//       (tier device), B_host restores A's end point from host into another set; its state right after the restore
//       is A's saved end state, and both B sets' ids, rows, points and 16-id score logits are bitwise equal.
//   E2: A, then C = A[0, M) + other ids: restored at M from host, not in place (a non-empty point), its state right
//       after the restore A's state at M.
//   E3: C with cache.marks [M] on a fresh engine (a miss cut where the hit is): ids and score logits bitwise E2's C.
// cache_ssd: two engines over one temp SSD dir (sessions 1): engine 1 runs A and B (in place, no side Request);
// engine 2 runs B, queued before ready, restored from SSD: the same ids, bitwise rows, point and score logits after
// run(), and ssd_cache_bytes the restored files' sizes. Run: see the entries' registrations (CMakeLists.txt).

#include <doctest/doctest.h>
#include <stdlib.h>  // mkdtemp

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <string>
#include <system_error>
#include <vector>

#include "models/qwen4/kv_layout.hpp"
#include "support/engine_run.hpp"
#include "support/forward_backend.hpp"
#include "support/passage.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/codec.hpp"

using nlohmann::json;
namespace eng = ttiom::test::engine;
namespace q = ttiom::test::qwen4;
namespace kvl = ttiom::models::qwen4::kv_layout;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using Bytes = std::vector<std::byte>;

namespace {

constexpr std::int64_t kTokens = 32;
constexpr std::int64_t kMark = 777;

double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

json gen(const std::string& id, const q::Ids& tokens, const json& cache = nullptr) {
    json r{
        {"type", "generate"},
        {"id", id},
        {"tokens", tokens},
        {"max_tokens", kTokens},
        {"ignore_eos", true},
        {"temperature", 0}};
    if (!cache.is_null()) {
        r["cache"] = cache;
    }
    return r;
}

q::Lines of(const q::Lines& lines, std::string_view type, std::string_view id) {
    q::Lines r;
    for (const json& l : lines) {
        if (l.value("type", "") == type && l.value("id", "") == id) {
            r.push_back(l);
        }
    }
    return r;
}

// The admission progress' `cache`; an empty object when absent.
json progress_cache(const q::Lines& out, std::string_view id) {
    for (const json& p : of(out, "progress", id)) {
        if (p.contains("cache")) {
            return p.at("cache");
        }
    }
    return json::object();
}

// A Session's state: rows [0, R) as read_rows gives them (whole 32-row groups) and the point at R.
struct State {
    std::int32_t s = -1;
    std::int64_t R = -1;
    Bytes rows, point;
};

State read_state(ttiom::engine::Backend& b, std::int32_t s, std::int64_t R) {
    const ttiom::engine::KvPolicy& p = *b.kv_policy();
    State st{.s = s, .R = R, .rows = Bytes(p.rows_bytes(0, R)), .point = Bytes(p.point_bytes(R))};
    b.read_rows(s, 0, R, st.rows);
    b.read_point(s, R, st.point);
    return st;
}

// The first difference between rows [0, R) of two read_rows payloads from row 0 (any lengths covering R), as "QSA
// layer l, <part> group g, row r"; empty: none. The payload is layer-major (docs/MODELS.md § 6.6): per QSA layer K
// head 0, K head 1, V head 0, V head 1, each its groups' tiles, then its pooled key rows. A row's bytes in a tile are
// kv_layout::slice_runs'; a pooled key k counts once whole (4k + 4 <= R; the unfinished one is the point's). The last
// group's rows at and past R are left out: they are not part of the state at R.
std::string rows_difference(std::uint32_t format, std::int64_t R, const Bytes& a, const Bytes& b) {
    const auto groups_of = [&](const Bytes& x) {
        return static_cast<std::int64_t>(x.size() / kvl::group_bytes(format));
    };
    const std::int64_t ga = groups_of(a), gb = groups_of(b), need = (R + kvl::kGroup - 1) / kvl::kGroup;
    if (ga < need || gb < need) {
        return "a payload holds fewer than " + std::to_string(need) + " groups";
    }
    const std::size_t kv = kvl::kv_group_bytes(format), tile = kvl::tile_bytes(format);
    const std::size_t pooled = kvl::pooled_row_bytes(format);
    // The offset of (layer, part, group) in a payload of G groups; part 4 is the pooled rows (group = key).
    const auto at = [&](std::int64_t G, int layer, int part, std::int64_t group) {
        const auto g = static_cast<std::size_t>(G);
        const std::size_t layer_bytes = (4 * kv * g) + (static_cast<std::size_t>(kvl::kPooledPerGroup) * pooled * g);
        const std::size_t base = static_cast<std::size_t>(layer) * layer_bytes;
        return part < 4 ? base + (static_cast<std::size_t>(part) * kv * g) + (static_cast<std::size_t>(group) * kv)
                        : base + (4 * kv * g) + (static_cast<std::size_t>(group) * pooled);
    };
    const std::array<const char*, 4> parts{"K0", "K1", "V0", "V1"};
    for (int l = 0; l < kvl::kQsaLayers; ++l) {
        for (int part = 0; part < 4; ++part) {
            for (std::int64_t g = 0; g < need; ++g) {
                const std::int64_t rows = std::min<std::int64_t>(kvl::kGroup, R - (g * kvl::kGroup));
                const std::size_t oa = at(ga, l, part, g), ob = at(gb, l, part, g);
                for (std::int64_t t = 0; t < kvl::kGroupTiles; ++t) {
                    for (std::int64_t j = 0; j < rows; ++j) {
                        for (const kvl::Run& run : kvl::slice_runs(format, j)) {
                            const std::size_t off = (static_cast<std::size_t>(t) * tile) + run.at;
                            if (run.bytes > 0 && std::memcmp(&a[oa + off], &b[ob + off], run.bytes) != 0) {
                                return "QSA layer " + std::to_string(l) + ", " + parts[static_cast<std::size_t>(part)] +
                                       " group " + std::to_string(g) + ", row " + std::to_string((g * kvl::kGroup) + j);
                            }
                        }
                    }
                }
            }
        }
        for (std::int64_t k = 0; (4 * k) + 4 <= R; ++k) {
            if (std::memcmp(&a[at(ga, l, 4, k)], &b[at(gb, l, 4, k)], pooled) != 0) {
                return "QSA layer " + std::to_string(l) + ", pooled key " + std::to_string(k);
            }
        }
    }
    return {};
}

// What a Recorder saw, owned by the test, so it outlives the engine: the prompt calls (prefill chunks and window prompt
// parts), the state at each point R as the engine first read it to save it, and the state right after each restore.
// Written on the Step Thread; `phase` is set by the driver thread before it sends the next requests.
struct Log {
    struct Call {
        int phase;
        std::int32_t s;
        std::int64_t first, rows;
    };
    struct Restore {
        int phase;
        bool with_point;
        State state;
    };

    std::atomic<int> phase{0};
    std::uint32_t format = 0;  // the KvPolicy's
    std::vector<Call> calls;
    std::vector<State> saved;
    std::vector<Restore> restores;

    const State* saved_at(std::int64_t R) const {
        const auto it = std::find_if(saved.begin(), saved.end(), [&](const State& st) { return st.R == R; });
        return it == saved.end() ? nullptr : &*it;
    }
    std::vector<std::int64_t> ends(int ph) const {
        std::vector<std::int64_t> e;
        for (const Call& c : calls) {
            if (c.phase == ph) {
                e.push_back(c.first + c.rows);
            }
        }
        return e;
    }
    std::int32_t session_of(int ph) const {  // the set of the phase's first prompt call
        for (const Call& c : calls) {
            if (c.phase == ph) {
                return c.s;
            }
        }
        return -1;
    }
};

class Recorder final : public eng::ForwardBackend {
public:
    Recorder(ttiom::engine::Backend& inner, Log& log) : ForwardBackend(inner), log_(log) {
        log_.format = inner.kv_policy()->format();
    }

    void prefill(std::int32_t s, std::span<const std::int32_t> ids, std::size_t full_from) override {
        log_.calls.push_back({log_.phase.load(), s, position(s), std::ssize(ids)});
        ForwardBackend::prefill(s, ids, full_from);
    }
    void window(std::span<const ttiom::engine::Part> parts) override {
        for (const ttiom::engine::Part& p : parts) {
            if (p.kind == ttiom::engine::PartKind::prompt) {
                log_.calls.push_back({log_.phase.load(), p.session, position(p.session), std::ssize(p.ids)});
            }
        }
        ForwardBackend::window(parts);
    }
    void read_point(std::int32_t s, std::int64_t R, std::span<std::byte> out) override {
        ForwardBackend::read_point(s, R, out);
        if (log_.saved_at(R) == nullptr) {
            State st{
                .s = s, .R = R, .rows = Bytes(kv_policy()->rows_bytes(0, R)), .point = Bytes(out.begin(), out.end())};
            ForwardBackend::read_rows(s, 0, R, st.rows);
            log_.saved.push_back(std::move(st));
        }
    }
    void restore(
        std::int32_t s, std::int64_t R, std::span<const std::int32_t> tail, std::span<const std::byte> point) override {
        ForwardBackend::restore(s, R, tail, point);
        if (R > 0) {
            log_.restores.push_back({log_.phase.load(), !point.empty(), read_state(inner(), s, R)});
        }
    }

private:
    Log& log_;
};

// run_engine's wrap: a Recorder writing into this log.
struct Watched {
    Log log;
    q::Wrap wrap() {
        return [this](ttiom::engine::Backend& inner) {
            return std::unique_ptr<ttiom::engine::Backend>(std::make_unique<Recorder>(inner, log));
        };
    }
};

// A set after run(): its position, state, and the 16 fixed ids' score logits.
struct After {
    std::int64_t position = -1;
    State state;
    std::vector<float> logits;
};

After after_of(ttiom::engine::Backend& b, std::int32_t s, const q::Ids& fixed) {
    After a;
    a.position = b.position(s);
    a.state = read_state(b, s, a.position);
    a.logits = q::score_logits(b, s, fixed);
    return a;
}

bool same_logits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && !a.empty() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

const char* verdict(bool same) { return same ? "equal" : "DIFFERENT"; }

// The waits for finals end this long after the case starts, below the entries' ctest TIMEOUTs, so a hang reports its
// own message and the case's checks run.
constexpr auto kExactDeadline = std::chrono::seconds(270);  // TIMEOUT 300
constexpr auto kSsdDeadline = std::chrono::seconds(160);    // TIMEOUT 180

class Waits {
public:
    explicit Waits(std::chrono::seconds total) : deadline_(Clock::now() + total) {}
    bool final(q::Driver& d, const std::string& id) const {
        const auto left = std::chrono::duration_cast<std::chrono::seconds>(deadline_ - Clock::now());
        const bool done = d.wait_final(id, std::max(left, std::chrono::seconds(1)));
        CHECK_MESSAGE(done, "no final for " << id);
        return done;
    }

private:
    Clock::time_point deadline_;
};

std::vector<std::string> exact_sets() {
    std::vector<std::string> sets = q::kReproSets;
    sets.insert(
        sets.end(),
        {"prompt_cache.reproducible=true",
         "sessions=2",
         "prompt_cache.device.sessions=1",
         "prompt_cache.host.mib=1024"});
    return sets;
}

}  // namespace

TEST_CASE("cache_exact") {
    const auto t_all = Clock::now();
    std::cout << std::unitbuf;
    const ttiom::engine::Config config = q::qwen4_engine_config(exact_sets());
    q::pin_step_thread(config);
    const Waits waits(kExactDeadline);

    q::Ids A, C, fixed;
    std::int64_t n = 0;
    const auto make_ids = [&](const ttiom::engine::Codec& codec) {
        if (!A.empty()) {
            return;
        }
        A = codec.encode_plain(eng::passage_text(TTIOM_SOURCE_DIR));  // no BOS: Qwen has none
        n = std::ssize(A);
        fixed = q::fixed_ids(codec);
        C.assign(A.begin(), A.begin() + kMark);  // A's first M ids, then other ids
        C.insert(C.end(), A.begin() + 400, A.end());
    };
    // A: the passage with the mark M and history_end n, 32 greedy ids; true once its final came.
    const auto send_a = [&](q::Driver& d, const char* engine) {
        make_ids(d.codec);
        const auto t = Clock::now();
        d.send(gen("a", A, {{"entry", "a"}, {"history_end", n}, {"marks", json::array({kMark})}}));
        const bool done = waits.final(d, "a");
        std::cout << engine << ": A " << n << " ids, " << seconds_since(t) << " s\n";
        return done;
    };

    // E1: A, then B_dev and B_host in one write.
    Watched w1;
    q::Ids B;
    After b_dev, b_host;
    const q::EngineRun e1 = q::run_engine(
        config,
        "E1",
        [&](q::Driver& d) {
            if (!send_a(d, "E1")) {
                return;
            }
            B = A;
            const q::Ids a_ids = q::token_ids(d.out(), "a");
            B.insert(B.end(), a_ids.begin(), a_ids.end());
            B.insert(B.end(), fixed.begin(), fixed.end());
            w1.log.phase = 1;
            const auto t = Clock::now();
            d.send(gen("b_dev", B));
            d.send(gen("b_host", B));
            if (waits.final(d, "b_dev")) {
                waits.final(d, "b_host");
            }
            std::cout << "E1: B_dev and B_host " << seconds_since(t) << " s\n";
        },
        [&](ttiom::engine::Backend& b) {
            std::int32_t s_dev = -1, s_host = -1;
            for (const Log::Restore& r : w1.log.restores) {
                (r.with_point ? s_host : s_dev) = r.state.s;
            }
            if (s_dev >= 0 && s_host >= 0 && s_dev != s_host) {
                b_dev = after_of(b, s_dev, fixed);
                b_host = after_of(b, s_host, fixed);
            }
        },
        w1.wrap());
    REQUIRE(e1.code == 0);
    const Log& r1 = w1.log;
    const std::uint32_t format = r1.format;
    const std::int64_t R = n + kTokens - 1;  // A's end-of-generation point
    std::cout << "E1: open " << e1.open_s << " s, run " << e1.run_s << " s; A's calls end at "
              << json(r1.ends(0)).dump() << "; R " << R << "\n";
    CHECK(r1.ends(0) == std::vector<std::int64_t>{kMark, n});  // the cuts: the mark and the prompt end
    CHECK(q::token_ids(e1.out, "a").size() == static_cast<std::size_t>(kTokens));
    const json c_dev = progress_cache(e1.out, "b_dev"), c_host = progress_cache(e1.out, "b_host");
    std::cout << "E1: b_dev " << c_dev.dump() << "; b_host " << c_host.dump() << "\n";
    REQUIRE(c_dev.contains("cached_tokens"));
    REQUIRE(c_host.contains("cached_tokens"));
    CHECK(c_dev.value("tier", "") == "device");
    CHECK(c_host.value("tier", "") == "host");
    CHECK(c_dev.at("cached_tokens") == R);
    CHECK(c_host.at("cached_tokens") == R);
    // One restore each, in place (no point) and from host (a point), both at R, after A.
    REQUIRE(r1.restores.size() == 2);
    for (const Log::Restore& r : r1.restores) {
        CHECK(r.phase == 1);
        CHECK(r.state.R == R);
    }
    CHECK(r1.restores[0].with_point != r1.restores[1].with_point);
    // B_host's state right after its restore is A's end state as the engine read it to save the point at R (the first
    // read at R: A's generation-end save; B's points are past R).
    const State* a_end = r1.saved_at(R);
    REQUIRE(a_end != nullptr);
    for (const Log::Restore& r : r1.restores) {
        CAPTURE(r.with_point);
        CHECK(rows_difference(format, R, a_end->rows, r.state.rows) == "");
        CHECK(a_end->point == r.state.point);
    }
    const q::Ids ids_dev = q::token_ids(e1.out, "b_dev"), ids_host = q::token_ids(e1.out, "b_host");
    CHECK(ids_dev.size() == static_cast<std::size_t>(kTokens));
    CHECK(ids_dev == ids_host);
    REQUIRE(b_dev.position > R);
    CHECK(b_dev.position == b_host.position);
    // Each B set's rows below R after run() are still A's end state; the two sets' rows below their position agree.
    CHECK(rows_difference(format, R, a_end->rows, b_dev.state.rows) == "");
    CHECK(rows_difference(format, R, a_end->rows, b_host.state.rows) == "");
    const std::string b_diff = rows_difference(format, b_dev.position, b_dev.state.rows, b_host.state.rows);
    const bool b_rows = b_diff.empty();
    CHECK_MESSAGE(b_rows, "first difference: " << b_diff);
    CHECK(b_dev.state.point == b_host.state.point);
    const bool b_same = same_logits(b_dev.logits, b_host.logits);
    CHECK(b_same);
    std::cout << "E1: ids " << verdict(ids_dev == ids_host) << ", rows " << verdict(b_rows) << " (whole groups "
              << verdict(b_dev.state.rows == b_host.state.rows) << "), point "
              << verdict(b_dev.state.point == b_host.state.point) << ", logits " << verdict(b_same) << "\n";

    // E2: A, then C, restored at M from host on a set parked above M: not in place.
    Watched w2;
    After c2;
    const q::EngineRun e2 = q::run_engine(
        config,
        "E2",
        [&](q::Driver& d) {
            if (!send_a(d, "E2")) {
                return;
            }
            w2.log.phase = 1;
            const auto t = Clock::now();
            d.send(gen("c", C, {{"marks", json::array({kMark})}}));
            waits.final(d, "c");
            std::cout << "E2: C " << std::ssize(C) << " ids, " << seconds_since(t) << " s\n";
        },
        [&](ttiom::engine::Backend& b) {
            if (w2.log.restores.size() == 1) {
                c2 = after_of(b, w2.log.restores[0].state.s, fixed);
            }
        },
        w2.wrap());
    REQUIRE(e2.code == 0);
    const Log& r2 = w2.log;
    const json c_c = progress_cache(e2.out, "c");
    std::cout << "E2: open " << e2.open_s << " s, run " << e2.run_s << " s; c " << c_c.dump() << "\n";
    REQUIRE(c_c.contains("cached_tokens"));
    CHECK(c_c.value("tier", "") == "host");
    CHECK(c_c.at("cached_tokens") == kMark);
    CHECK(q::final_of(e2.out, "c").at("cached_tokens") == kMark);
    const q::Lines breaks = of(e2.err, "cache_break", "c");
    if (!breaks.empty()) {
        std::cout << "E2: cache_break point " << breaks[0].value("point", json()).dump() << "\n";
        CHECK(breaks[0].at("point").at("kind") == "mark");
    }
    REQUIRE(r2.restores.size() == 1);
    const Log::Restore& rc = r2.restores[0];
    CHECK(rc.with_point);  // not in place
    CHECK(rc.state.R == kMark);
    const State* a_mark = r2.saved_at(kMark);
    REQUIRE(a_mark != nullptr);
    CHECK(a_mark->s == rc.state.s);  // C landed on A's parked set, whose rows hold A's prefix
    const std::string m_diff = rows_difference(format, kMark, a_mark->rows, rc.state.rows);
    const bool rows_m = m_diff.empty();
    CHECK_MESSAGE(rows_m, "first difference: " << m_diff);
    CHECK(a_mark->point == rc.state.point);
    std::cout << "E2: state after the restore at M: rows " << verdict(rows_m) << " (the last group's rows < M), point "
              << verdict(a_mark->point == rc.state.point) << "; whole groups " << verdict(a_mark->rows == rc.state.rows)
              << "\n";

    // E3: C with the mark M on a fresh engine: a miss cut where E2's hit is.
    Watched w3;
    After c3;
    const q::EngineRun e3 = q::run_engine(
        config,
        "E3",
        [&](q::Driver& d) {
            make_ids(d.codec);
            const auto t = Clock::now();
            d.send(gen("c", C, {{"marks", json::array({kMark})}}));
            waits.final(d, "c");
            std::cout << "E3: C " << seconds_since(t) << " s\n";
        },
        [&](ttiom::engine::Backend& b) {
            const std::int32_t s = w3.log.session_of(0);
            if (s >= 0) {
                c3 = after_of(b, s, fixed);
            }
        },
        w3.wrap());
    REQUIRE(e3.code == 0);
    std::cout << "E3: open " << e3.open_s << " s, run " << e3.run_s << " s; C's calls end at "
              << json(w3.log.ends(0)).dump() << "\n";
    CHECK(w3.log.ends(0) == std::vector<std::int64_t>{kMark, std::ssize(C)});
    CHECK_FALSE(progress_cache(e3.out, "c").contains("tier"));  // a miss
    const q::Ids ids2 = q::token_ids(e2.out, "c"), ids3 = q::token_ids(e3.out, "c");
    CHECK(ids2.size() == static_cast<std::size_t>(kTokens));
    CHECK(ids2 == ids3);
    CHECK(c2.position == c3.position);
    const bool c_same = same_logits(c2.logits, c3.logits);
    CHECK(c_same);
    std::cout << "cache_exact: C ids " << verdict(ids2 == ids3) << ", logits " << verdict(c_same) << "; total "
              << seconds_since(t_all) << " s\n";
}

TEST_CASE("cache_ssd") {
    const auto t_all = Clock::now();
    std::cout << std::unitbuf;
    std::string tmpl = (fs::temp_directory_path() / "ttiom-qwen4-cache-ssd-XXXXXX").string();
    REQUIRE(mkdtemp(tmpl.data()) != nullptr);
    const fs::path root = tmpl, dir = root / "pc";
    // Removes the temp dir however the case ends (a failed REQUIRE or an exception included).
    struct RemoveDir {
        fs::path path;
        ~RemoveDir() {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    } const remove_root{root};
    std::vector<std::string> sets = q::kReproSets;
    sets.insert(
        sets.end(),
        {"prompt_cache.reproducible=true",
         "sessions=1",
         "prompt_cache.host.mib=1024",
         "prompt_cache.ssd.dirs=" + json::array({{{"path", dir.string()}, {"max_gib", 1}}}).dump()});
    const ttiom::engine::Config config = q::qwen4_engine_config(sets);
    q::pin_step_thread(config);
    const Waits waits(kSsdDeadline);

    q::Ids A, B, fixed;
    std::uint32_t format = 0;
    const auto probe = [&](After& after) {
        return [&](ttiom::engine::Backend& b) {
            format = b.kv_policy()->format();
            after = after_of(b, 0, fixed);
        };
    };
    // Engine 1: A (the passage, 32 ids), then B = A + its ids + 16 fixed ids, in place.
    After b1, b2;
    const q::EngineRun e1 = q::run_engine(
        config,
        "engine 1",
        [&](q::Driver& d) {
            A = d.codec.encode_plain(eng::passage_text(TTIOM_SOURCE_DIR));
            fixed = q::fixed_ids(d.codec);
            const auto t_a = Clock::now();
            d.send(gen("a", A));
            if (!waits.final(d, "a")) {
                return;
            }
            std::cout << "engine 1: A " << A.size() << " ids, " << seconds_since(t_a) << " s\n";
            B = A;
            const q::Ids a_ids = q::token_ids(d.out(), "a");
            B.insert(B.end(), a_ids.begin(), a_ids.end());
            B.insert(B.end(), fixed.begin(), fixed.end());
            const auto t_b = Clock::now();
            d.send(gen("b", B));
            waits.final(d, "b");
            std::cout << "engine 1: B " << seconds_since(t_b) << " s\n";
        },
        probe(b1));
    REQUIRE(e1.code == 0);
    const std::int64_t R = std::ssize(A) + kTokens - 1;  // A's end-of-generation point
    const json p1 = progress_cache(e1.out, "b");
    std::cout << "engine 1: open " << e1.open_s << " s; b " << p1.dump() << "\n";
    REQUIRE(p1.contains("cached_tokens"));
    CHECK(p1.value("tier", "") == "device");
    CHECK(p1.at("cached_tokens") == R);

    // The files engine 2 restores, before it writes its own: A's Blocks (at <= R) and the point at R. Their payloads
    // are Qwen's Cache Block (5,744,640 B at bfp8_b) and point (66,173,952 B) plus the point's rows from its Block
    // start.
    std::uint64_t want_bytes = 0, blocks = 0, points = 0;
    for (const auto& e : fs::recursive_directory_iterator(dir)) {
        const std::string ext = e.path().extension().string(), name = e.path().stem().string();
        if (ext != ".blk" && ext != ".pt") {
            continue;
        }
        const std::size_t a = name.find('-'), b = name.find('-', a + 1);
        const std::int64_t at = std::stoll(name.substr(a + 1, b - a - 1));
        const std::uint64_t payload = std::stoull(name.substr(b + 1));
        if (ext == ".blk" && at <= R) {
            CHECK(payload == 5'744'640);
            want_bytes += fs::file_size(e.path());
            ++blocks;
        } else if (ext == ".pt" && at == R) {
            CHECK(payload == kvl::kPointBytes + kvl::rows_bytes(kvl::kBfp8, R / 512 * 512, R));
            want_bytes += fs::file_size(e.path());
            ++points;
        }
    }
    CHECK(blocks == static_cast<std::uint64_t>(R / 512));
    CHECK(points == 1);

    // Engine 2 on the same dir: B queued before ready, so the whole read is at its admission.
    const q::EngineRun e2 = q::run_engine(
        config,
        "engine 2",
        [&](q::Driver& d) {
            d.send(gen("b", B));
            const auto t_b = Clock::now();
            waits.final(d, "b");
            std::cout << "engine 2: B " << seconds_since(t_b) << " s\n";
        },
        probe(b2));
    REQUIRE(e2.code == 0);
    const json p2 = progress_cache(e2.out, "b");
    std::cout << "engine 2: open " << e2.open_s << " s; b " << p2.dump() << "\n";
    REQUIRE(p2.contains("cached_tokens"));
    CHECK(p2.value("tier", "") == "ssd");
    CHECK(p2.at("cached_tokens") == R);
    const q::Ids ids1 = q::token_ids(e1.out, "b"), ids2 = q::token_ids(e2.out, "b");
    CHECK(ids1.size() == static_cast<std::size_t>(kTokens));
    CHECK(ids1 == ids2);
    const bool same = same_logits(b1.logits, b2.logits);
    CHECK(same);
    // The Session's state after run(): rows below its position and the point, bitwise.
    REQUIRE(b1.position > R);
    CHECK(b1.position == b2.position);
    const std::string rows_diff = rows_difference(format, b1.position, b1.state.rows, b2.state.rows);
    const bool rows_same = rows_diff.empty();
    CHECK_MESSAGE(rows_same, "first difference: " << rows_diff);
    CHECK(b1.state.point == b2.state.point);
    const json f2 = q::final_of(e2.out, "b");
    REQUIRE(f2.is_object());
    const auto ssd_bytes = f2.at("stats").at("ssd_cache_bytes").get<std::uint64_t>();
    std::cout << "engine 2: ssd_cache_bytes " << ssd_bytes << ", files " << want_bytes << " (" << blocks << " Blocks, "
              << points << " point)\n";
    CHECK(ssd_bytes > 0);
    CHECK(ssd_bytes == want_bytes);
    std::cout << "cache_ssd: ids " << verdict(ids1 == ids2) << ", rows " << verdict(rows_same) << ", point "
              << verdict(b1.state.point == b2.state.point) << ", logits " << verdict(same) << "; total "
              << seconds_since(t_all) << " s\n";
}
