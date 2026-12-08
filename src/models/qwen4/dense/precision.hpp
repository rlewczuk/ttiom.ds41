// SPDX-License-Identifier: Apache-2.0

// Qwen's stage precision (GR's spec § Precision): each part set runs its stages with fp32 activations (HiFi4 where it
// applies); none set is bf16 activations with fp32 accumulation. Each stage reads its part at construction.

#pragma once

#include <string>
#include <string_view>

namespace ttiom::models::qwen4 {

struct Precision {
    bool hc = false;       // GR's reads, writes and the final mix
    bool qsa = false;      // QSA's attention
    bool indexer = false;  // QSA's indexer
    bool router = false;   // MOE's router

    // A comma-separated list of the parts set, e.g. "hc,router"; "" sets none; repeats are allowed. An unknown (or
    // empty) part: std::invalid_argument naming it.
    static Precision parse(std::string_view text);
    // The parts set, comma-joined in the order hc, qsa, indexer, router; "" for none. parse(str()) == *this.
    std::string str() const;

    bool operator==(const Precision&) const = default;
};

}  // namespace ttiom::models::qwen4
