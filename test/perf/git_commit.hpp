// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdio>
#include <filesystem>
#include <string>
#include <string_view>
#include <system_error>

namespace ttiom::test::perf {

namespace detail {

inline std::string shell_quote(std::string_view arg) {
    std::string quoted = "'";
    for (const char ch : arg) {
        if (ch == '\'') {
            quoted += "'\\''";
        } else {
            quoted += ch;
        }
    }
    quoted += '\'';
    return quoted;
}

}  // namespace detail

inline std::string command_output(const std::string& command) {
    std::string out;
    if (FILE* pipe = ::popen(command.c_str(), "r")) {  // NOLINT(cert-env33-c): fixed or shell-quoted commands only
        std::array<char, 256> buffer{};
        while (std::fgets(buffer.data(), buffer.size(), pipe) != nullptr) {
            out += buffer.data();
        }
        if (::pclose(pipe) != 0) {
            return {};
        }
    }
    while (!out.empty() && (out.back() == '\n' || out.back() == ' ')) {
        out.pop_back();
    }
    return out;
}

inline std::string ttiom_commit(const std::filesystem::path& source_dir, bool short_hash = false) {
    std::error_code ec;
    if (!std::filesystem::exists(source_dir / ".git", ec)) {
        return "unknown";
    }
    const std::string git = "git -C " + detail::shell_quote(source_dir.string()) + " ";
    std::string commit =
        command_output(git + (short_hash ? "rev-parse --short=10 HEAD 2>/dev/null" : "rev-parse HEAD 2>/dev/null"));
    if (commit.empty()) {
        return "unknown";
    }
    if (!command_output(git + "status --porcelain --untracked-files=no 2>/dev/null").empty()) {
        commit += "-dirty";
    }
    return commit;
}

}  // namespace ttiom::test::perf
