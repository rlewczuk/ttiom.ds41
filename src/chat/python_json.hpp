// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "ttiom/chat/chat.hpp"

namespace ttiom::chat::detail {

// Python's json.dumps(v, ensure_ascii=False), encoding.py's to_json: separators ", " and ": ", key order kept,
// non-ASCII raw (invalid UTF-8 passed through), Python's escapes, floats as Python repr.
std::string to_json(const ordered_json& v);

// The Python type of a json.loads result.
enum class PyType : std::uint8_t { none, boolean, integer, floating, string, list, dict };
struct PyValue {
    PyType type = PyType::none;
    std::string json;  // json.dumps(value, ensure_ascii=False)
    double real = 0;   // floating: the value
};
// Python's json.loads(text), nullopt where it raises: outer whitespace ` \t\n\r`; NaN, Infinity, -Infinity; integers
// of any size up to 4,300 digits (Python's int limit) keep their digits; floats round to nearest, overflow gives
// Infinity; a duplicate key keeps its first position with the last value; strict strings. Unlike Python, nesting
// deeper than max_json_depth raises (the top level is depth 0) and so does a lone-surrogate escape (its result
// could not be sent as UTF-8). Bytes that are not UTF-8 pass through strings.
std::optional<PyValue> json_loads(std::string_view text);

}  // namespace ttiom::chat::detail
