// SPDX-License-Identifier: Apache-2.0

// The hardware-defaults table (docs/engine.md § Hardware defaults): one row per measured (cores, cap) of DeepSeek,
// holding per-mode ("mxfp4" vs "quantized") tuning values. A row's values replace only built-in defaults
// (Config::finish).

#pragma once

#include <cstdint>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <vector>

namespace ttiom::engine {

struct HardwareForm {
    std::string form;                                            // "mxfp4" (no host_model) or "quantized" (host_model)
    std::vector<std::pair<std::string, nlohmann::json>> values;  // key, value
};

struct HardwareRow {
    int cores;              // physical cores of the affinity mask
    std::uint64_t cap_mib;  // the resolved memory.cap_mib
    std::string name;       // the config event's hardware.row
    std::vector<HardwareForm> forms;
};

// The row of (cores, cap_mib): the largest core count of `rows` ≤ cores (below every row's: the smallest), then
// among its rows the largest cap ≤ cap_mib (below every row's: the smallest). nullptr when `rows` is empty.
const HardwareRow* hardware_row(const std::vector<HardwareRow>& rows, int cores, std::uint64_t cap_mib);

// The values of `form` in `row`; nullptr when the row has none for it.
const HardwareForm* hardware_form(const HardwareRow& row, const std::string& form);

}  // namespace ttiom::engine
