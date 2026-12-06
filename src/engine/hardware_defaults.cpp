// SPDX-License-Identifier: Apache-2.0

#include "ttiom/engine/hardware_defaults.hpp"

#include <algorithm>
#include <optional>
#include <string>

namespace ttiom::engine {

const HardwareRow* hardware_row(const std::vector<HardwareRow>& rows, int cores, std::uint64_t cap_mib) {
    if (rows.empty()) {
        return nullptr;
    }
    // The largest key ≤ x among `keys`, else the smallest.
    const auto pick = [](const auto& keys, auto x) {
        std::optional<std::decay_t<decltype(x)>> below, smallest;
        for (const auto k : keys) {
            if (k <= x && (!below || k > *below)) {
                below = k;
            }
            if (!smallest || k < *smallest) {
                smallest = k;
            }
        }
        return below ? *below : *smallest;
    };
    std::vector<int> core_keys;
    for (const HardwareRow& r : rows) {
        core_keys.push_back(r.cores);
    }
    const int c = pick(core_keys, cores);
    std::vector<std::uint64_t> cap_keys;
    for (const HardwareRow& r : rows) {
        if (r.cores == c) {
            cap_keys.push_back(r.cap_mib);
        }
    }
    const std::uint64_t cap = pick(cap_keys, cap_mib);
    const auto it =
        std::find_if(rows.begin(), rows.end(), [&](const HardwareRow& r) { return r.cores == c && r.cap_mib == cap; });
    return &*it;
}

const HardwareForm* hardware_form(const HardwareRow& row, const std::string& form) {
    const auto it = std::find_if(row.forms.begin(), row.forms.end(), [&](const auto& f) { return f.form == form; });
    return it == row.forms.end() ? nullptr : &*it;
}

}  // namespace ttiom::engine
