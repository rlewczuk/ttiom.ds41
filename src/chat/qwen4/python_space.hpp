// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string_view>

// Python's str.isspace() whitespace on UTF-8 text: the one rule the template's trims and the output parser's name
// strip both follow, as the vendored encoding_qwen4.py and qwen4_detector.py use str.strip.
namespace ttiom::chat::qwen4 {

std::string_view py_lstrip(std::string_view s);  // str.lstrip()
std::string_view py_rstrip(std::string_view s);  // str.rstrip()
std::string_view py_strip(std::string_view s);   // str.strip()

}  // namespace ttiom::chat::qwen4
