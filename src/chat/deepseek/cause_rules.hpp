// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>
#include <string_view>
#include <vector>

// DeepSeek's marker reads for the cause classifiers (cache_cause.cpp): every argument is UTF-8 text around B (before:
// the shared text up to B; old_after, new_after: each side's text from B).
namespace ttiom::chat::deepseek {

const std::vector<std::string_view>& specials();
bool effort_line(std::string_view before);
bool in_reasoning(std::string_view before, std::string_view old_after);
bool args_equal(std::string_view before, std::string_view old_after, std::string_view new_after);
bool args_reordered(std::string_view before, std::string_view old_after, std::string_view new_after);
std::string open_argument(std::string_view before);

}  // namespace ttiom::chat::deepseek
