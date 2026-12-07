// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "ttiom/chat/cache_cause.hpp"
#include "ttiom/chat/format.hpp"
#include "ttiom/chat/output_constraint.hpp"

// Qwen4-35B-A3B's chat format (docs/MODELS.md § 6.8): its template (a port of the vendored encoding_qwen4.py),
// tool-call output parser, sampling defaults and tool texts, as free functions, and format(), their ChatFormat.
namespace ttiom::chat::qwen4 {

const ChatFormat& format();

Rendered render(const Chat& chat);  // throws RenderError
const FormatDefaults& defaults();
ordered_json tool(ordered_json function, bool custom);  // returns function unchanged

// Reasoning, content and the <tool_call> blocks of qwen4_detector.py, call arguments typed by options.tools.
std::unique_ptr<OutputParser> make_parser(ParserOptions options);

// The constraint's output grammar (protocol 3, docs/ENGINE-JSONL.md § Grammars) with Qwen's <tool_call> blocks: every
// call reads back through qwen4_detector.py's _CALL_RE and _ARG_RE. Throws std::invalid_argument for an inconsistent
// constraint or a client string that is not valid UTF-8 (chat::detail::output_grammar).
std::string output_grammar(const OutputConstraint& constraint);

// The marker reads of the cause classifiers (classify_break, classify_render) on Qwen's render: the effort turn,
// <think>, and the <function=…> and <parameter=…> texts of a call body.
const CauseRules& cause_rules();

namespace detail {
// The template's special texts: <|endoftext|> <|im_end|> <|im_start|> <think> </think> <tool_call> </tool_call>
// (the fake Qwen's specials, src/models/qwen4/model.cpp).
const std::vector<std::string_view>& special_tokens();
}  // namespace detail

}  // namespace ttiom::chat::qwen4
