// SPDX-License-Identifier: Apache-2.0

#include "models/qwen4/kv_format.hpp"

#include <stdexcept>
#include <string>
#include <string_view>

#include "ttiom/dense/step.hpp"
#include "ttiom/engine/config.hpp"

namespace ttiom::models::qwen4 {

namespace {

constexpr std::string_view kKey = "qwen4.kv_format";
// The registry's default (src/engine/config.cpp), for a dense::Config without the entry; a host test ties the two.
constexpr std::string_view kDefault = "bfp8_b";

KvFormat parse(std::string_view value) {
    if (value == "bfp8_b") {
        return {.dtype = ttnn::DataType::BFLOAT8_B, .format = 2};
    }
    if (value == "bf16") {
        return {.dtype = ttnn::DataType::BFLOAT16, .format = 3};
    }
    throw std::invalid_argument(std::string(kKey) + ": \"" + std::string(value) + "\" is not bfp8_b or bf16");
}

}  // namespace

KvFormat kv_format(const dense::Config& config) {
    const auto it = config.model_keys.find(kKey);
    return parse(it == config.model_keys.end() ? kDefault : std::string_view(it->second));
}

KvFormat kv_format(const engine::Config& config) { return parse(config.get_string(kKey)); }

}  // namespace ttiom::models::qwen4
