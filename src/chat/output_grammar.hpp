// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>

#include "chat/grammar_writer.hpp"
#include "ttiom/chat/output_constraint.hpp"

// The output grammar's shared composition (the reasoning before `</think>`, free or JSON content, where the calls
// block goes, the constraint's checks and the loose fallback), around a format's calls block.
namespace ttiom::chat::detail {

// A format's calls block: the opener, the invokes of constraint.tools (first_tool, single_invoke) with their
// arguments, and the close.
struct CallsBlock {
    virtual ~CallsBlock() = default;
    // Defines the whole block in w and returns its rule name; called once per grammar. loose: every schema becomes
    // any JSON value.
    virtual std::string define(GrammarWriter& w, const OutputConstraint& constraint, bool loose) const = 0;
};

// The grammar text (protocol 3, docs/ENGINE-JSONL.md); the same constraint gives the same text, byte for byte.
// Throws std::invalid_argument for an inconsistent constraint (calls without tools, first_tool not in tools) and for
// a client string that is not valid UTF-8. A grammar over the protocol's limits is loosened (every schema becomes any
// JSON value); one still over them is returned as built, for the engine to refuse.
std::string output_grammar(const OutputConstraint& constraint, const CallsBlock& calls);

}  // namespace ttiom::chat::detail
