// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <cctype>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include "git_commit.hpp"
#include "subprocess.hpp"
#include "temp_dir.hpp"

namespace {

using ttiom::test::Subprocess;
using ttiom::test::TempDir;
using ttiom::test::perf::command_output;
using ttiom::test::perf::ttiom_commit;

bool is_hex_hash(std::string_view value, std::size_t min_len, std::size_t max_len) {
    if (value.size() < min_len || value.size() > max_len) {
        return false;
    }
    for (const char ch : value) {
        if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'))) {
            return false;
        }
    }
    return true;
}

std::string strip_dirty(std::string_view value) {
    constexpr std::string_view kDirty = "-dirty";
    if (value.ends_with(kDirty)) {
        value.remove_suffix(kDirty.size());
    }
    return std::string(value);
}

void run_git(const std::filesystem::path& dir, const std::vector<std::string>& args) {
    std::vector<std::string> argv{
        "/usr/bin/env", "git", "-C", dir.string(), "-c", "user.name=t", "-c", "user.email=t@t"};
    argv.insert(argv.end(), args.begin(), args.end());
    Subprocess proc(argv);
    proc.close_stdin();
    const auto finished = proc.finish(Subprocess::Clock::now() + Subprocess::default_timeout());
    REQUIRE_FALSE(finished.killed);
    REQUIRE(finished.exit_code == 0);
}

void write_text(const std::filesystem::path& path, std::string_view text) {
    std::ofstream out(path);
    REQUIRE(out.good());
    out << text;
    REQUIRE(out.good());
}

TEST_CASE("ttiom_commit matches checkout HEAD or returns unknown outside git") {
    const std::filesystem::path source_dir = TTIOM_SOURCE_DIR;
    if (std::filesystem::exists(source_dir / ".git")) {
        const std::string full = ttiom_commit(source_dir, false);
        const std::string short_hash = ttiom_commit(source_dir, true);
        const std::string full_hex = strip_dirty(full);
        const std::string short_hex = strip_dirty(short_hash);
        CHECK(is_hex_hash(full_hex, 40, 40));
        CHECK(is_hex_hash(short_hex, 10, 40));
        CHECK(full_hex.starts_with(short_hex));
        CHECK(full.ends_with("-dirty") == short_hash.ends_with("-dirty"));
    } else {
        CHECK(ttiom_commit(source_dir, false) == "unknown");
        CHECK(ttiom_commit(source_dir, true) == "unknown");
    }
}

TEST_CASE("ttiom_commit ignores an enclosing git repo and handles clean, dirty, quoted, and unborn repos") {
    const TempDir tmp;
    const std::filesystem::path root = tmp.path("");
    write_text(root / "outer.txt", "outer\n");
    run_git(root, {"init", "-q"});
    run_git(root, {"add", "outer.txt"});
    run_git(root, {"commit", "-qm", "outer"});

    const std::filesystem::path mirror = root / "mirror";
    std::filesystem::create_directories(mirror);
    CHECK(ttiom_commit(mirror, false) == "unknown");
    CHECK(ttiom_commit(mirror, true) == "unknown");

    const std::filesystem::path unborn = root / "unborn";
    std::filesystem::create_directories(unborn);
    run_git(unborn, {"init", "-q"});
    CHECK(ttiom_commit(unborn, false) == "unknown");
    CHECK(ttiom_commit(unborn, true) == "unknown");

    const std::filesystem::path repo = root / "repo's dir";
    std::filesystem::create_directories(repo);
    write_text(repo / "f.txt", "clean\n");
    run_git(repo, {"init", "-q"});
    run_git(repo, {"add", "f.txt"});
    run_git(repo, {"commit", "-qm", "init"});

    const std::string full = ttiom_commit(repo, false);
    const std::string short_hash = ttiom_commit(repo, true);
    CHECK(is_hex_hash(full, 40, 40));
    CHECK(is_hex_hash(short_hash, 10, 40));
    CHECK(full.starts_with(short_hash));

    write_text(repo / "f.txt", "dirty\n");
    CHECK(ttiom_commit(repo, false) == full + "-dirty");
    CHECK(ttiom_commit(repo, true) == short_hash + "-dirty");
}

TEST_CASE("command_output trims trailing whitespace and returns empty on failure") {
    CHECK(command_output("printf 'hello \\n '") == "hello");
    CHECK(command_output("false") == "");
}

}  // namespace
