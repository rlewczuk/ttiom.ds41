// SPDX-License-Identifier: Apache-2.0

#include "chat/qwen4/python_space.hpp"

#include <cstddef>
#include <string_view>

namespace ttiom::chat::qwen4 {
namespace {

// The code point of the UTF-8 sequence s[i..] of exactly n bytes, or -1 (enough for the spaces below).
long code_point(std::string_view s, std::size_t i, std::size_t n) {
    const auto b = [&](std::size_t k) { return static_cast<unsigned char>(s[i + k]); };
    if (n == 1 && b(0) < 0x80) {
        return b(0);
    }
    if (n == 2 && b(0) >= 0xC2 && b(0) <= 0xDF && (b(1) & 0xC0) == 0x80) {
        return ((b(0) & 0x1FL) << 6) | (b(1) & 0x3F);
    }
    if (n == 3 && (b(0) & 0xF0) == 0xE0 && (b(1) & 0xC0) == 0x80 && (b(2) & 0xC0) == 0x80) {
        return ((b(0) & 0x0FL) << 12) | ((b(1) & 0x3FL) << 6) | (b(2) & 0x3F);
    }
    return -1;
}
std::size_t utf8_len(unsigned char c) { return c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4; }

// Python's str.isspace.
bool py_space(long c) {
    return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

}  // namespace

std::string_view py_lstrip(std::string_view s) {
    while (!s.empty()) {
        const std::size_t n = utf8_len(static_cast<unsigned char>(s.front()));
        if (n > s.size() || !py_space(code_point(s, 0, n))) {
            break;
        }
        s.remove_prefix(n);
    }
    return s;
}

std::string_view py_rstrip(std::string_view s) {
    while (!s.empty()) {
        std::size_t j = s.size() - 1;
        while (j > 0 && s.size() - j < 4 && (static_cast<unsigned char>(s[j]) & 0xC0) == 0x80) {
            --j;
        }
        if (!py_space(code_point(s, j, s.size() - j))) {
            break;
        }
        s.remove_suffix(s.size() - j);
    }
    return s;
}

std::string_view py_strip(std::string_view s) { return py_rstrip(py_lstrip(s)); }

}  // namespace ttiom::chat::qwen4
