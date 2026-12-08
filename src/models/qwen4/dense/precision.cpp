// SPDX-License-Identifier: Apache-2.0

#include "models/qwen4/dense/precision.hpp"

#include <array>
#include <stdexcept>
#include <utility>

namespace ttiom::models::qwen4 {

namespace {

constexpr std::array<std::pair<std::string_view, bool Precision::*>, 4> kParts{{
    {"hc", &Precision::hc},
    {"qsa", &Precision::qsa},
    {"indexer", &Precision::indexer},
    {"router", &Precision::router},
}};

}  // namespace

Precision Precision::parse(std::string_view text) {
    Precision p;
    if (text.empty()) {
        return p;
    }
    while (true) {
        const std::size_t comma = text.find(',');
        const std::string_view part = text.substr(0, comma);
        bool found = false;
        for (const auto& [name, member] : kParts) {
            if (part == name) {
                p.*member = true;
                found = true;
            }
        }
        if (!found) {
            throw std::invalid_argument("qwen4 precision: unknown part \"" + std::string(part) + "\"");
        }
        if (comma == std::string_view::npos) {
            return p;
        }
        text.remove_prefix(comma + 1);
    }
}

std::string Precision::str() const {
    std::string out;
    for (const auto& [name, member] : kParts) {
        if (this->*member) {
            if (!out.empty()) {
                out += ',';
            }
            out += name;
        }
    }
    return out;
}

}  // namespace ttiom::models::qwen4
