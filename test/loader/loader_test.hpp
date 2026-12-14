// SPDX-License-Identifier: Apache-2.0

// What every test_loader source shares: the files make_fixtures.py wrote (the
// loader_fixtures setup) and their record.json.

#pragma once

#include <unistd.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

namespace ttiom::test::loader {

// A path under the fixture directory.
inline std::filesystem::path fixture(const std::filesystem::path& relative) {
    return std::filesystem::path(TTIOM_LOADER_FIXTURES) / relative;
}

// record.json, parsed once.
inline const nlohmann::json& record() {
    static const nlohmann::json parsed = [] {
        std::ifstream f(fixture("record.json"));
        if (!f) {
            throw std::runtime_error(fixture("record.json").string() + ": cannot open; run the loader_fixtures test");
        }
        return nlohmann::json::parse(f);
    }();
    return parsed;
}

// The scratch directory for a TTIOM_TEST_TMP_DIR value: <it>/<checkout dir name>/loader-<pid> when set and
// non-empty, the checkout's tmpfs dir that scripts/clean-tmp removes; else <fixtures>-scratch/<pid>, on the build
// tree's disk. Either is outside the fixture directory, which loader_fixtures_deterministic compares while test_loader
// may be running.
inline std::filesystem::path scratch_base(const char* test_tmp_dir) {
    const auto pid = std::to_string(::getpid());
    if (test_tmp_dir != nullptr && *test_tmp_dir != '\0') {
        return std::filesystem::path(test_tmp_dir) / TTIOM_CHECKOUT_NAME / ("loader-" + pid);
    }
    return std::filesystem::path(TTIOM_LOADER_FIXTURES "-scratch") / pid;
}

// scratch_base($TTIOM_TEST_TMP_DIR), made on first use and removed when the process exits. On tmpfs (machine.env),
// because the cases write their scratch files and then read them back with O_DIRECT, and on the shared disk such a
// read of dirty pages waits for their writeback behind other jobs' writes: seconds a case under a concurrent build or
// Quickcheck (007-QWEN4-35B/QWEN-PERF/FIXES/HOST-LOADER-MODELDIR-13S-AT-LOAD-5).
inline const std::filesystem::path& scratch_dir() {
    struct Dir {
        std::filesystem::path path = scratch_base(std::getenv("TTIOM_TEST_TMP_DIR"));
        Dir() { std::filesystem::create_directories(path); }
        Dir(const Dir&) = delete;
        Dir& operator=(const Dir&) = delete;
        ~Dir() {
            std::error_code ignored;
            std::filesystem::remove_all(path, ignored);
        }
    };
    static const Dir dir;
    return dir.path;
}

// /dev/shm/ttiom-loader-<pid>-<name>, a copy of fixture(relative) made on first use and removed when the process
// exits: for the cases whose thousands of O_DIRECT reads would otherwise wait on the fixtures' disk, shared by every
// checkout (002-ENGINE/TESTS-SLOW-UNDER-DATA2-IO). tmpfs takes O_DIRECT but not its alignment rule, so the grid case
// "with direct I/O" keeps alignment covered on the disk. ~8.6 MiB of RAM while test_loader runs.
inline const std::filesystem::path& shm_copy(const std::filesystem::path& relative) {
    struct Copy {
        std::filesystem::path path;
        Copy(std::filesystem::path to, const std::filesystem::path& from) : path(std::move(to)) {
            // An earlier process's copy, read-only like the fixture: copy_file cannot overwrite it.
            std::filesystem::remove(path);
            std::filesystem::copy_file(from, path);
        }
        Copy(const Copy&) = delete;
        Copy& operator=(const Copy&) = delete;
        ~Copy() {
            std::error_code ignored;
            std::filesystem::remove(path, ignored);
        }
    };
    static std::mutex mutex;
    static std::map<std::filesystem::path, Copy> copies;
    const std::lock_guard lock(mutex);
    auto it = copies.find(relative);
    if (it == copies.end()) {
        auto name = relative.generic_string();
        std::replace(name.begin(), name.end(), '/', '-');
        it = copies
                 .try_emplace(
                     relative, "/dev/shm/ttiom-loader-" + std::to_string(::getpid()) + "-" + name, fixture(relative))
                 .first;
    }
    return it->second.path;
}

}  // namespace ttiom::test::loader
