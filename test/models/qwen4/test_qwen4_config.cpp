// SPDX-License-Identifier: Apache-2.0

// 007-QWEN4-35B/QWEN-STACK/RUNTIME/KEYS. Suite qwen4-config (host_qwen4_config, < 1 s, writes only temp manifests):
// qwen4.fp32's grammar and canonical form, its reader models::qwen4::fp32 tied to the registry, the owner errors of
// Qwen's and DeepSeek's keys, and build/ttiom --print-config's exit 2.

#include <doctest/doctest.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "engine/support/strict.hpp"
#include "models/qwen4/dense/precision.hpp"
#include "models/qwen4/fp32.hpp"
#include "models/qwen4/model.hpp"
#include "support/subprocess.hpp"
#include "support/temp_dir.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/protocol/event.hpp"

namespace {

namespace qwen4 = ttiom::models::qwen4;
using nlohmann::json;
using ttiom::engine::Config;
using ttiom::engine::ConfigError;
using ttiom::engine::Source;
using ttiom::test::Subprocess;
using ttiom::test::TempDir;

constexpr const char* kParts[] = {"hc", "qsa", "indexer", "router"};

// A finished fake Qwen Config after the given --set values, without hardware rows (the machine's do not apply).
Config qwen_config(const std::vector<std::string>& sets) {
    static const std::vector<ttiom::engine::HardwareRow> no_rows;
    Config c(ttiom::engine::ConfigOptions{.fake = true, .hardware_rows = &no_rows, .model = &qwen4::model()});
    for (const auto& s : sets) {
        c.apply_set(s);
    }
    c.finish();
    return c;
}

json event_of(const Config& c) {
    std::ostringstream os;
    c.write_config_event(os, 0.0);
    return json::parse(os.str());
}

template <class F>
ConfigError error_of(F f) {
    try {
        f();
    } catch (const ConfigError& e) {
        return e;
    }
    FAIL("no ConfigError");
    return ConfigError("(none)", "(none)");
}

// The recipe's view of c: device_params' copy of its Model's keys.
ttiom::dense::Config dense_of(const Config& c) {
    ttiom::dense::Config d;
    d.model_keys = c.model_keys();
    return d;
}

// The parts of subset `mask` (bit i: kParts[i]) in canonical order.
std::vector<std::string> parts_of(unsigned mask) {
    std::vector<std::string> out;
    for (unsigned i = 0; i < 4; ++i) {
        if ((mask & (1U << i)) != 0) {
            out.emplace_back(kParts[i]);
        }
    }
    return out;
}

std::string join(const std::vector<std::string>& parts) {
    std::string out;
    for (const auto& p : parts) {
        out += (out.empty() ? "" : ",") + p;
    }
    return out;
}

// A finished Config of the Model named by the manifest-only directory `dir` (manifest.json alone), after `sets`.
Config dir_config(const TempDir& dir, std::initializer_list<const char*> sets) {
    static const std::vector<ttiom::engine::HardwareRow> no_rows;
    Config c(ttiom::engine::ConfigOptions{.hardware_rows = &no_rows});  // .model unset: from the manifest
    c.apply_model_dir(dir.path(""));
    for (const char* s : sets) {
        c.apply_set(s);
    }
    c.finish();
    return c;
}

// The same under --fake-backend, the Model from fake.model.
Config fake_config(const char* model, std::initializer_list<const char*> sets) {
    static const std::vector<ttiom::engine::HardwareRow> no_rows;
    Config c(ttiom::engine::ConfigOptions{.fake = true, .hardware_rows = &no_rows});
    c.apply_set(std::string("fake.model=") + model);
    for (const char* s : sets) {
        c.apply_set(s);
    }
    c.finish();
    return c;
}

// build/ttiom on `model_dir` at memory.cap_mib=1024 (no case reaches the device), host_engine_startup's form, plus
// `sets`; its stderr lines parsed, each strict, warnings reader_uncalibrated dropped (the machine's reader
// calibration need not cover Qwen's drive), and its exit code.
struct Startup {
    int exit_code = 0;
    std::vector<json> err;
};

// The argv of one start; started together (each start costs ~0.3 s, most of it waiting), then collected.
std::vector<std::string> start_argv(const std::string& model_dir, const std::vector<std::string>& sets) {
    std::vector<std::string> argv{
        TTIOM_BIN,
        "--model-dir",
        model_dir,
        "--set",
        "memory.cap_mib=1024",
        "--set",
        "memory.lock_host_variants=false",
        "--set",
        "placement.profile.read_only=true",
        "--set",
        "prefill.sweep_tokens=auto"};
    for (const auto& s : sets) {
        argv.emplace_back("--set");
        argv.push_back(s);
    }
    return argv;
}

Startup collect(Subprocess& p) {
    const Subprocess::Finished f = p.finish(Subprocess::Clock::now() + 3 * Subprocess::default_timeout());
    CHECK_FALSE(f.killed);
    CHECK(f.out.empty());
    Startup r{.exit_code = f.exit_code};
    for (const auto& l : f.err) {
        ttiom::test::engine::check_strict(l.text, ttiom::protocol::Stream::err);
        json j = json::parse(l.text);
        if (j.value("type", "") == "warning" && j.value("code", "") == "reader_uncalibrated") {
            continue;
        }
        r.err.push_back(std::move(j));
    }
    return r;
}

std::string env_dir(const char* name) {
    const char* v = std::getenv(name);  // NOLINT(concurrency-mt-unsafe): read only
    REQUIRE(v != nullptr);
    return v;
}

}  // namespace

TEST_SUITE("qwen4-config") {
    TEST_CASE("qwen4.fp32: default hc,qsa,indexer,router (CEILING's Ceiling precision), source default") {
        const Config c = qwen_config({});
        CHECK(c.get_string("qwen4.fp32") == "hc,qsa,indexer,router");
        CHECK(c.source("qwen4.fp32") == Source::default_value);
        CHECK(c.model_keys().at("qwen4.fp32") == "hc,qsa,indexer,router");
        const json e = event_of(c);
        CHECK(e["config"]["qwen4.fp32"] == "hc,qsa,indexer,router");
        CHECK(e["source"]["qwen4.fp32"] == "default");
    }

    TEST_CASE("qwen4.fp32: all 16 subsets, in their own order and reversed, are stored in canonical order") {
        for (unsigned mask = 0; mask < 16; ++mask) {
            std::vector<std::string> parts = parts_of(mask);
            const std::string canonical = join(parts);
            std::vector<std::string> reversed(parts.rbegin(), parts.rend());
            for (const std::string& given : {canonical, join(reversed)}) {
                CAPTURE(given);
                const Config c = qwen_config({"qwen4.fp32=" + given});
                CHECK(c.get_string("qwen4.fp32") == canonical);
                CHECK(c.source("qwen4.fp32") == Source::set);
                CHECK(c.model_keys().at("qwen4.fp32") == canonical);
                const json e = event_of(c);
                CHECK(e["config"]["qwen4.fp32"] == canonical);
                CHECK(e["source"]["qwen4.fp32"] == "set");
            }
        }
    }

    TEST_CASE("qwen4.fp32: an empty value and \"\" are the empty set") {
        for (const char* set : {"qwen4.fp32=", "qwen4.fp32=\"\""}) {
            CAPTURE(set);
            const Config c = qwen_config({set});
            CHECK(c.get_string("qwen4.fp32").empty());
            CHECK(c.source("qwen4.fp32") == Source::set);
            CHECK(c.model_keys().at("qwen4.fp32").empty());
        }
    }

    TEST_CASE("qwen4.fp32: an unknown, empty or repeated part is a ConfigError naming the key and the four parts") {
        for (const char* value : {"bogus", "HC", "hc,", ",hc", "gdn", "hc,hc", "qsa,router,qsa"}) {
            CAPTURE(value);
            const ConfigError e = error_of([&] { (void)qwen_config({std::string("qwen4.fp32=") + value}); });
            CHECK(e.key() == "qwen4.fp32");
            CHECK(
                std::string(e.what()) ==
                "qwen4.fp32: must be a comma list of distinct parts of hc, qsa, indexer, router");
        }
    }

    TEST_CASE("qwen4.fp32: Reproducible Mode forces nothing on it") {
        const Config d = qwen_config({"reproducible=true"});
        CHECK(d.get_string("qwen4.fp32") == "hc,qsa,indexer,router");
        CHECK(d.source("qwen4.fp32") == Source::default_value);
        const Config s = qwen_config({"reproducible=true", "qwen4.fp32=router,qsa"});
        CHECK(s.get_string("qwen4.fp32") == "qsa,router");
        CHECK(s.source("qwen4.fp32") == Source::set);
    }

    TEST_CASE("fp32: an absent entry is the registry's default; each canonical value parses as itself") {
        const Config d = qwen_config({});
        CHECK(qwen4::fp32(ttiom::dense::Config{}) == qwen4::Precision::parse(d.get_string("qwen4.fp32")));
        CHECK(qwen4::fp32(ttiom::dense::Config{}) == qwen4::Precision{true, true, true, true});
        for (unsigned mask = 0; mask < 16; ++mask) {
            const std::string v = join(parts_of(mask));
            CAPTURE(v);
            CHECK(qwen4::fp32(dense_of(qwen_config({"qwen4.fp32=" + v}))) == qwen4::Precision::parse(v));
        }
        ttiom::dense::Config none;
        none.model_keys.emplace("qwen4.fp32", "");
        CHECK(qwen4::fp32(none) == qwen4::Precision{});
    }

    TEST_CASE("fp32: a repeated or unknown part throws invalid_argument naming the key and the value") {
        for (const char* value : {"hc,hc", "fp8"}) {
            CAPTURE(value);
            ttiom::dense::Config d;
            d.model_keys.emplace("qwen4.fp32", value);
            try {
                (void)qwen4::fp32(d);
                FAIL("no invalid_argument");
            } catch (const std::invalid_argument& e) {
                const std::string what = e.what();
                CHECK(what.find("qwen4.fp32") != std::string::npos);
                CHECK(what.find(value) != std::string::npos);
            }
        }
    }

    TEST_CASE("owner errors: Qwen's keys under DeepSeek, DeepSeek's under Qwen, from the manifest or fake.model") {
        TempDir deepseek;
        deepseek.write("manifest.json", R"({"model": "DeepSeek-V4.1-Flash-1017"})");
        TempDir qwen;
        qwen.write("manifest.json", R"({"model": "Qwen4-35B-A3B"})");
        struct Case {
            const TempDir* dir;
            const char* fake_model;
            const char* set;
            const char* key;
            const char* owner;
            const char* holder;
        };
        for (const Case& k : {
                 Case{&deepseek, "deepseek", "qwen4.fp32=hc", "qwen4.fp32", "qwen4", "deepseek"},
                 Case{&deepseek, "deepseek", "qwen4.kv_format=bf16", "qwen4.kv_format", "qwen4", "deepseek"},
                 Case{&qwen, "qwen4", "prefill.layer_skip=true", "prefill.layer_skip", "deepseek", "qwen4"},
             }) {
            CAPTURE(k.set);
            const ConfigError dir_e = error_of([&] { (void)dir_config(*k.dir, {k.set}); });
            CHECK(dir_e.key() == k.key);
            CHECK(
                std::string(dir_e.what()) ==
                std::string(k.key) + ": a " + k.owner + " key; the Model Directory holds " + k.holder);
            const ConfigError fake_e = error_of([&] { (void)fake_config(k.fake_model, {k.set}); });
            CHECK(fake_e.key() == k.key);
            CHECK(
                std::string(fake_e.what()) ==
                std::string(k.key) + ": a " + k.owner + " key; fake.model is " + k.holder);
        }
        const json e = event_of(dir_config(deepseek, {}));
        CHECK_FALSE(e["config"].contains("qwen4.fp32"));
        CHECK_FALSE(e["source"].contains("qwen4.fp32"));
        CHECK(event_of(dir_config(qwen, {}))["config"]["qwen4.fp32"] == "hc,qsa,indexer,router");
    }

    TEST_CASE(
        "build/ttiom --print-config --fake-backend: a bad qwen4.fp32 or another Model's host.form is one fatal "
        "bad_config, exit 2") {
        // The last set names the key the message names.
        const std::vector<std::vector<std::string>> cases{
            {"fake.model=qwen4", "qwen4.fp32=gdn"},
            {"fake.model=qwen4", "qwen4.fp32=hc,hc"},
            {"qwen4.fp32=hc"},  // under DeepSeek, fake.model's default
            {"fake.model=qwen4", "host.form=iq2_xs"},
            {"host.form=bfp8_b"},  // under DeepSeek
        };
        std::vector<std::unique_ptr<Subprocess>> runs;  // started together, then collected
        for (const auto& sets : cases) {
            std::vector<std::string> argv{TTIOM_BIN, "--print-config", "--fake-backend"};
            for (const auto& s : sets) {
                argv.emplace_back("--set");
                argv.push_back(s);
            }
            runs.push_back(std::make_unique<Subprocess>(argv));
            runs.back()->close_stdin();
        }
        for (std::size_t i = 0; i < cases.size(); ++i) {
            CAPTURE(cases[i].back());
            const Subprocess::Finished f = runs[i]->finish(Subprocess::Clock::now() + Subprocess::default_timeout());
            CHECK_FALSE(f.killed);
            CHECK(f.exit_code == 2);
            CHECK(f.out.empty());
            REQUIRE(f.err.size() == 1);
            ttiom::test::engine::check_strict(f.err[0].text, ttiom::protocol::Stream::err);
            const json fatal = json::parse(f.err[0].text);
            CHECK(fatal["type"] == "fatal");
            CHECK(fatal["code"] == "bad_config");
            const std::string key = cases[i].back().substr(0, cases[i].back().find('='));
            CHECK(fatal.value("message", "").find(key) != std::string::npos);
        }
    }
}

TEST_SUITE("qwen4-startup") {
    TEST_CASE("build/ttiom: an explicit missing shipped profile is startup_failed at step usage profile, both Models") {
        const TempDir tmp;
        const std::string missing = tmp.path("missing.shipped");
        const std::vector<const char*> envs{"TTIOM_QWEN4_MODEL_DIR", "TTIOM_MODEL_DIR"};
        std::vector<std::unique_ptr<Subprocess>> runs;
        for (const char* env : envs) {
            runs.push_back(
                std::make_unique<Subprocess>(start_argv(env_dir(env), {"placement.profile.shipped=" + missing})));
            runs.back()->close_stdin();
        }
        for (std::size_t i = 0; i < envs.size(); ++i) {
            CAPTURE(envs[i]);
            const Startup r = collect(*runs[i]);
            CHECK(r.exit_code == 3);
            REQUIRE_FALSE(r.err.empty());
            for (const json& j : r.err) {
                CHECK_FALSE(j.contains("usage_profile"));
                CHECK(j["type"] != "memory_ledger");
            }
            const json& fatal = r.err.back();
            CHECK(fatal["type"] == "fatal");
            CHECK(fatal["code"] == "startup_failed");
            const std::string message = fatal.value("message", "");
            CAPTURE(message);
            CHECK(message.rfind("usage profile: ", 0) == 0);
            CHECK(message.find(missing) != std::string::npos);
        }
    }

    TEST_CASE("build/ttiom: a shipped profile whose k is not the Model's is startup_failed naming both, both Models") {
        // The Model Directory's own profile with its k (header offset 28, docs/formats.md § Usage Profile) one more.
        const TempDir tmp;
        const std::vector<const char*> envs{"TTIOM_QWEN4_MODEL_DIR", "TTIOM_MODEL_DIR"};
        std::vector<std::string> paths;
        std::vector<std::uint32_t> ks;
        std::vector<std::unique_ptr<Subprocess>> runs;
        for (const char* env : envs) {
            const std::string path = tmp.path(std::string(env) + ".shipped");
            std::filesystem::copy_file(std::filesystem::path(env_dir(env)) / "usage-profile.shipped", path);
            std::filesystem::permissions(  // the Model Directory's file may be read-only
                path,
                std::filesystem::perms::owner_write,
                std::filesystem::perm_options::add);
            std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
            std::uint32_t k = 0;
            f.seekg(28);
            f.read(reinterpret_cast<char*>(&k), sizeof k);  // little-endian, as the host
            const std::uint32_t wrong = k + 1;
            f.seekp(28);
            f.write(reinterpret_cast<const char*>(&wrong), sizeof wrong);
            REQUIRE(f.good());
            f.close();
            paths.push_back(path);
            ks.push_back(k);
            runs.push_back(
                std::make_unique<Subprocess>(start_argv(env_dir(env), {"placement.profile.shipped=" + path})));
            runs.back()->close_stdin();
        }
        for (std::size_t i = 0; i < envs.size(); ++i) {
            CAPTURE(envs[i]);
            const Startup r = collect(*runs[i]);
            CHECK(r.exit_code == 3);
            REQUIRE_FALSE(r.err.empty());
            const json& fatal = r.err.back();
            CHECK(fatal["code"] == "startup_failed");
            const std::string message = fatal.value("message", "");
            CAPTURE(message);
            CHECK(
                message == "usage profile: " + paths[i] + ": k " + std::to_string(ks[i] + 1) +
                               ", but the Model routes " + std::to_string(ks[i]) + " experts per token");
        }
    }
}
