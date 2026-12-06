// SPDX-License-Identifier: Apache-2.0

#include "chat/parts.hpp"

#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace ttiom::chat {
namespace detail {

void PartsBuilder::plain(std::string_view text) {
    if (text.empty()) {
        return;
    }
    if (!std::exchange(cut_, false) && !parts_.parts.empty()) {
        if (auto* s = std::get_if<std::string>(&parts_.parts.back())) {
            *s += text;
            return;
        }
    }
    parts_.parts.emplace_back(std::string(text));
}

void PartsBuilder::special(std::string_view token) {
    cut_ = false;
    parts_.parts.emplace_back(protocol::Special{std::string(token)});
}

void PartsBuilder::tmpl(std::string_view text) {
    while (!text.empty()) {
        std::size_t best = std::string_view::npos;
        std::string_view match;
        for (const std::string_view t : specials_) {
            const std::size_t pos = text.find(t);
            if (pos < best || (pos == best && pos != std::string_view::npos && t.size() > match.size())) {
                best = pos;
                match = t;
            }
        }
        if (best == std::string_view::npos) {
            plain(text);
            return;
        }
        plain(text.substr(0, best));
        special(match);
        text.remove_prefix(best + match.size());
    }
}

void Recorder::begin(Segment::Kind kind, int message, std::string tool) {
    out.cut();
    starts.push_back(Start{kind, static_cast<std::int64_t>(out.parts().parts.size()), message, std::move(tool)});
}

void marks(Rendered& r, const std::vector<Recorder::Start>& starts, std::size_t n_messages) {
    using K = Segment::Kind;
    const auto& parts = std::get<protocol::Parts>(r.prompt).parts;
    const auto n = static_cast<std::int64_t>(parts.size());
    // Every message records a start, an empty one where it renders nothing; -1 would mean one did not.
    r.message_ends.assign(n_messages, -1);
    std::optional<std::int64_t> trailer;  // the start of the first turn_instruction or generation_prompt
    for (std::size_t k = 0; k < starts.size(); ++k) {
        const Recorder::Start& s = starts[k];
        const std::int64_t end = k + 1 < starts.size() ? starts[k + 1].start : n;
        if (s.message >= 0) {
            r.message_ends.at(static_cast<std::size_t>(s.message)) = end;
        }
        if (!trailer && (s.kind == K::turn_instruction || s.kind == K::generation_prompt)) {
            trailer = s.start;
        }
        if (end > s.start) {
            r.segments.push_back(Segment{s.kind, end, s.message, s.tool});
        }
    }

    // The engine's kept_points (src/engine/prompt_cache.cpp) reads the same kinds for the Anchor's Restore Point.
    bool lead_other = false;  // the leading run holds a segment other than the header
    for (const Segment& s : r.segments) {
        if (s.kind != K::header && s.kind != K::system && s.kind != K::tools && s.kind != K::tool_schema) {
            break;
        }
        lead_other = lead_other || s.kind != K::header;
        if (lead_other) {
            r.anchor = s.end;
        }
    }

    // From the first special item of the trailer, so a slice from history_end tokenizes as in the whole prompt.
    r.history_end = n;
    if (trailer) {
        for (std::int64_t k = *trailer; k < n; ++k) {
            if (std::holds_alternative<protocol::Special>(parts[static_cast<std::size_t>(k)])) {
                r.history_end = k;
                break;
            }
        }
    }
}

}  // namespace detail

std::string_view name(Segment::Kind kind) {
    using K = Segment::Kind;
    switch (kind) {
        case K::header: return "header";
        case K::system: return "system";
        case K::tools: return "tools";
        case K::tool_schema: return "tool_schema";
        case K::user: return "user";
        case K::tool_result: return "tool_result";
        case K::latest_reminder: return "latest_reminder";
        case K::reasoning: return "reasoning";
        case K::content: return "content";
        case K::tool_call: return "tool_call";
        case K::eos: return "eos";
        case K::turn_instruction: return "turn_instruction";
        case K::generation_prompt: return "generation_prompt";
    }
    return "";
}

}  // namespace ttiom::chat
