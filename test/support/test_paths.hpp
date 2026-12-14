// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <string_view>

namespace ttiom::test {

// The path option `name` (e.g. "TTIOM_MODEL") from the environment, which
// ctest fills from the CMake cache. Throws std::runtime_error naming the option
// when it is unset or empty. The path is not checked to exist.
std::filesystem::path require_path(std::string_view name);

// Shard 0 of the ISTA IQ2_XS GGUF set under TTIOM_ISTA_DIR (for tokenizer and hash-table tests).
std::filesystem::path ista_shard0();

}  // namespace ttiom::test
