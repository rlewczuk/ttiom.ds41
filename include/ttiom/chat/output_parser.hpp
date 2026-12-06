// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <set>
#include <string>
#include <variant>
#include <vector>

#include "ttiom/chat/output_constraint.hpp"
#include "ttiom/chat/start.hpp"
#include "ttiom/protocol/event.hpp"

// The incremental output parser (003-SERVER/OUTPUT-PARSER): one Request's engine `token` events in, reasoning,
// content and tool-call events out as they arrive. A format's markers are read from flagged tokens only
// (docs/adr/003-server.md, "Prompts are sent as parts"); each format has its own (ChatFormat::parser).
namespace ttiom::chat {

struct ParserOptions {
    Start start;
    std::optional<std::set<std::string>> allowed_tools;  // qualified names; nullopt: every call allowed
    bool single_call = false;                            // parallel_tool_calls false
    std::vector<ConstraintTool> tools{};  // the Rendered's tools; a format may type call arguments by their parameters
};

struct ReasoningDelta {
    std::string text;
    bool operator==(const ReasoningDelta&) const = default;
};
struct ContentDelta {
    std::string text;
    bool operator==(const ContentDelta&) const = default;
};
struct CallStart {
    int index;
    std::string name, ns;  // ns "" when the name has no "::"
    bool operator==(const CallStart&) const = default;
};
struct ArgsDelta {
    int index;
    std::string text;  // concatenation = the call's arguments
    bool operator==(const ArgsDelta&) const = default;
};
struct CallDone {
    int index;
    std::string arguments;
    bool complete;
    bool operator==(const CallDone&) const = default;
};
struct Warning {
    std::string code, detail;  // GENERATION logs it at `warning`
    bool operator==(const Warning&) const = default;
};
using OutputEvent = std::variant<ReasoningDelta, ContentDelta, CallStart, ArgsDelta, CallDone, Warning>;

struct ParseSummary {
    int reasoning_tokens = 0;
    int complete_calls = 0;
    bool malformed = false;
};

// `index` counts returned calls only, from 0, without gaps; every CallStart is followed by its CallDone. No event
// carries empty text; adjacent deltas of one push or finish are merged.
class OutputParser {
public:
    virtual ~OutputParser() = default;

    virtual void push(const protocol::TokenEvent&, std::vector<OutputEvent>& out) = 0;  // one token event, in order
    // After the `final` (length: its finish_reason); flushes held text, closes an open call.
    virtual void finish(bool length, std::vector<OutputEvent>& out) = 0;
    virtual const ParseSummary& summary() const = 0;
};

}  // namespace ttiom::chat
