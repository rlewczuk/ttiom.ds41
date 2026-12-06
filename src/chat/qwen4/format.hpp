// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <string>

#include "ttiom/chat/format.hpp"
#include "ttiom/chat/output_constraint.hpp"

// Qwen4-35B-A3B's chat format (docs/MODELS.md § 6.8): its template, tool-call output parser, calls grammar and cause
// rules.
namespace ttiom::chat::qwen4 {

// Reasoning, content and the <tool_call> blocks of qwen4_detector.py, call arguments typed by options.tools.
std::unique_ptr<OutputParser> make_parser(ParserOptions options);

// The constraint's output grammar (protocol 3, docs/ENGINE-JSONL.md § Grammars) with Qwen's <tool_call> blocks: every
// call reads back through qwen4_detector.py's _CALL_RE and _ARG_RE. Throws std::invalid_argument for an inconsistent
// constraint or a client string that is not valid UTF-8 (chat::detail::output_grammar).
std::string output_grammar(const OutputConstraint& constraint);

}  // namespace ttiom::chat::qwen4
