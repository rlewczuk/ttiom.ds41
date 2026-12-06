// SPDX-License-Identifier: Apache-2.0
//
// Internal helpers of ttiom_qwen4_testkit's .cpp files; not for tests.

#pragma once

#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

#include "qwen4/golden.hpp"

namespace ttiom::test::qwen4::detail {

// A JSON file; errors name the path.
inline nlohmann::json read_json(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error(path.string() + ": cannot open");
    }
    try {
        return nlohmann::json::parse(in);
    } catch (const nlohmann::json::exception& e) {
        throw std::runtime_error(path.string() + ": " + e.what());
    }
}

// A layer as error messages name it: "top" for kTop, else "L<n>".
inline std::string layer_label(int layer) { return layer == kTop ? std::string("top") : "L" + std::to_string(layer); }

}  // namespace ttiom::test::qwen4::detail
