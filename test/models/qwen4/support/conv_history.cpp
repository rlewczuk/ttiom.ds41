// SPDX-License-Identifier: Apache-2.0

#include "conv_history.hpp"

#include <cstddef>
#include <stdexcept>
#include <string>

namespace ttiom::test::qwen4 {

namespace {

std::size_t slot_of(std::int64_t R, int i) { return static_cast<std::size_t>((R + i) % kConvSlots); }

void check(std::size_t size, std::int64_t R, int width, const char* what) {
    if (R < 0 || width <= 0 || size != static_cast<std::size_t>(kConvSlots) * static_cast<std::size_t>(width)) {
        throw std::invalid_argument(
            std::string(what) + ": " + std::to_string(size) + " values at R " + std::to_string(R) + ", width " +
            std::to_string(width));
    }
}

}  // namespace

std::vector<float> slots_to_hf(std::span<const float> slots, std::int64_t R, int width) {
    check(slots.size(), R, width, "slots_to_hf");
    const auto w = static_cast<std::size_t>(width);
    std::vector<float> hf(slots.size());
    for (int i = 0; i < kConvSlots; ++i) {
        const std::size_t s = slot_of(R, i);
        for (std::size_t c = 0; c < w; ++c) {
            hf[(c * kConvSlots) + static_cast<std::size_t>(i)] = slots[(s * w) + c];
        }
    }
    return hf;
}

std::vector<float> hf_to_slots(std::span<const float> hf, std::int64_t R, int width) {
    check(hf.size(), R, width, "hf_to_slots");
    const auto w = static_cast<std::size_t>(width);
    std::vector<float> slots(hf.size());
    for (int i = 0; i < kConvSlots; ++i) {
        const std::size_t s = slot_of(R, i);
        for (std::size_t c = 0; c < w; ++c) {
            slots[(s * w) + c] = hf[(c * kConvSlots) + static_cast<std::size_t>(i)];
        }
    }
    return slots;
}

std::vector<float> gdn_hf_history(std::span<const float> hf) {
    constexpr std::size_t kChannels = 8192;
    if (hf.size() != kChannels * 4) {
        throw std::invalid_argument("gdn_hf_history: " + std::to_string(hf.size()) + " values, not 8192 · 4");
    }
    std::vector<float> h(3 * kChannels);
    for (std::size_t j = 0; j < 3; ++j) {
        for (std::size_t c = 0; c < kChannels; ++c) {
            h[(j * kChannels) + c] = hf[(c * 4) + 1 + j];
        }
    }
    return h;
}

}  // namespace ttiom::test::qwen4
