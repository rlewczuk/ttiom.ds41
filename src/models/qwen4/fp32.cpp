// SPDX-License-Identifier: Apache-2.0

#include "models/qwen4/fp32.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <string_view>

#include "ttiom/dense/step.hpp"

namespace ttiom::models::qwen4 {

namespace {

constexpr std::string_view kKey = "qwen4.fp32";
// The registry's default (src/engine/config.cpp), for a dense::Config without the entry; a host test ties the two.
constexpr std::string_view kDefault = "hc,qsa,indexer,router";
constexpr std::array<std::string_view, 4> kParts = {"hc", "qsa", "indexer", "router"};

// The key's own grammar (Precision::parse allows repeats): distinct parts of kParts, "" none.
void check(std::string_view value) {
    std::array<bool, kParts.size()> seen{};
    for (std::size_t at = 0; !value.empty();) {
        const std::size_t comma = std::min(value.find(',', at), value.size());
        const auto it = std::find(kParts.begin(), kParts.end(), value.substr(at, comma - at));
        if (it == kParts.end() || seen.at(it - kParts.begin())) {
            throw std::invalid_argument(
                std::string(kKey) + ": \"" + std::string(value) +
                "\" is not a comma list of distinct parts of hc, qsa, indexer, router");
        }
        seen.at(it - kParts.begin()) = true;
        if (comma == value.size()) {
            break;
        }
        at = comma + 1;
    }
}

}  // namespace

Precision fp32(const dense::Config& config) {
    const auto it = config.model_keys.find(kKey);
    const std::string_view value = it == config.model_keys.end() ? kDefault : std::string_view(it->second);
    check(value);
    return Precision::parse(value);
}

}  // namespace ttiom::models::qwen4
