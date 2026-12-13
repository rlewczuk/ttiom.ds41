// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>

#include "chat/grammar_writer.hpp"
#include "ttiom/chat/output_constraint.hpp"

// The output grammar's composition (the reasoning before `</think>`, free or JSON content, where the DSML calls
// block goes, the constraint's checks and the loose fallback).
namespace ttiom::chat::detail {

// Defines the DSML calls block in w and returns its rule name; called once per grammar. loose: every schema becomes
// any JSON value.
std::string define_calls_block(GrammarWriter& w, const OutputConstraint& constraint, bool loose);

}  // namespace ttiom::chat::detail
