// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <string>
#include <string_view>

#include "ttiom/chat/chat.hpp"

// How Qwen's vendored detector (python/src/ttiom/qwen4/qwen4_detector.py) types a call argument by its parameter's
// JSON Schema: the output parser types values with it, the output grammar constrains them with it.
namespace ttiom::chat::qwen4 {

// _schema_type: the schema's kind ("string", "integer", "number", "boolean", "object", "array", "null" or any other
// lowered type text); nullopt: Python's None.
std::optional<std::string> schema_type(const ordered_json& schema);

// _decode_value of a parameter's raw text, as json.dumps(value, ensure_ascii=False): "string" keeps the raw text;
// any other kind loads it with json.loads and keeps it when its type fits the kind, else the raw text.
std::string decode_value(const std::optional<std::string>& kind, std::string_view raw);

}  // namespace ttiom::chat::qwen4
