// SPDX-License-Identifier: Apache-2.0

#include "test_paths.hpp"

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace ttiom::test {

std::filesystem::path require_path(std::string_view name) {
    const std::string option{name};
    const char* value = std::getenv(option.c_str());
    if (value == nullptr || *value == '\0') {
        throw std::runtime_error(option + " is not set; see README \"Path options\"");
    }
    return value;
}

std::filesystem::path ista_shard0() {
    return require_path("TTIOM_ISTA_DIR") / "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf";
}

}  // namespace ttiom::test
