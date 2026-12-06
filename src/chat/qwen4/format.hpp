// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>

#include "ttiom/chat/format.hpp"

// Qwen4-35B-A3B's chat format (docs/MODELS.md § 6.8): its template, tool-call output parser, calls grammar and cause
// rules.
namespace ttiom::chat::qwen4 {

// Reasoning, content and the <tool_call> blocks of qwen4_detector.py, call arguments typed by options.tools.
std::unique_ptr<OutputParser> make_parser(ParserOptions options);

}  // namespace ttiom::chat::qwen4
