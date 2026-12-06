// SPDX-License-Identifier: Apache-2.0

// classify_break: 006-CACHE/BREAK-LOG § Cause classifier's rules in order, as BREAK-CAUSE's plan reads them. Texts
// are compared as UTF-8 bytes; char_offset (code points) is converted where a position in a text is needed.
// side_request (006-CACHE/BREAK-CAUSE-SIDE-REQUEST) follows system_edited; token_merge
// (006-CACHE/FORK-USER-JOIN-TOKEN-MERGE) is the last rule before unknown.
// read_render_check and classify_render (006-CACHE/RENDER-CHECK/CHECK-CAUSE) share its excerpt helpers.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <nlohmann/json.hpp>

#include "ttiom/chat/cache_cause.hpp"

namespace ttiom::chat {
namespace {

using protocol::BreakSide;
using protocol::CacheBreakEvent;
using protocol::SegmentAt;
using C = CauseKind;

constexpr std::size_t common_run = 8;  // "differing runs" end at the first common run of this many bytes
constexpr std::int64_t head_points = 32;

bool continuation(char c) { return (static_cast<unsigned char>(c) & 0xC0) == 0x80; }

// The byte length of the first n code points of s; nullopt when s has fewer.
std::optional<std::size_t> prefix_bytes(std::string_view s, std::int64_t n) {
    std::size_t i = 0;
    for (; n > 0; --n) {
        if (i >= s.size()) {
            return std::nullopt;
        }
        for (++i; i < s.size() && continuation(s[i]); ++i) {
        }
    }
    return i;
}

// The last n code points of s; nullopt when s has fewer.
std::optional<std::string_view> suffix(std::string_view s, std::int64_t n) {
    std::size_t i = s.size();
    for (; n > 0; --n) {
        if (i == 0) {
            return std::nullopt;
        }
        for (--i; i > 0 && continuation(s[i]); --i) {
        }
    }
    return s.substr(i);
}

// The first head_points code points of s, or all of it.
std::string_view head(std::string_view s) { return s.substr(0, prefix_bytes(s, head_points).value_or(s.size())); }

bool only_specials(std::string_view s, const std::vector<std::string_view>& tokens) {
    while (!s.empty()) {
        const auto it =
            std::find_if(tokens.begin(), tokens.end(), [&](std::string_view t) { return s.starts_with(t); });
        if (it == tokens.end()) {
            return false;
        }
        s.remove_prefix(it->size());
    }
    return true;
}

// The old and new excerpts from B up to their first common run (smallest i + j, ties smaller i); the whole texts
// when there is none.
std::pair<std::string_view, std::string_view> differing_runs(std::string_view a, std::string_view b) {
    if (a.size() >= common_run && b.size() >= common_run) {
        const std::size_t ai = a.size() - common_run, bj = b.size() - common_run;
        for (std::size_t s = 0; s <= ai + bj; ++s) {
            for (std::size_t i = s > bj ? s - bj : 0; i <= std::min(s, ai); ++i) {
                if (a.compare(i, common_run, b, s - i, common_run) == 0) {
                    return {a.substr(0, i), b.substr(0, s - i)};
                }
            }
        }
    }
    return {a, b};
}

bool all_of(std::string_view s, std::string_view allowed) {
    return std::all_of(s.begin(), s.end(), [&](char c) { return allowed.find(c) != std::string_view::npos; });
}

bool has_tool(const std::vector<SegmentAt>& segments, const std::optional<std::string>& tool) {
    return std::any_of(segments.begin(), segments.end(), [&](const SegmentAt& s) {
        return s.kind == "tool_schema" && s.tool == tool;
    });
}

// The new render's parts, joined, with the joined position of each segment's start.
struct NewText {
    std::string joined;
    std::vector<std::size_t> segment_starts;                         // one per segment
    std::vector<std::pair<std::size_t, std::size_t>> segment_parts;  // [first, last) part of each segment
};

NewText new_text(const Rendered& r) {
    NewText t;
    const auto* parts = std::get_if<protocol::Parts>(&r.prompt);
    std::vector<std::size_t> part_starts;
    if (parts) {
        for (const protocol::Part& p : parts->parts) {
            part_starts.push_back(t.joined.size());
            if (const auto* s = std::get_if<std::string>(&p)) {
                t.joined += *s;
            } else {
                t.joined += std::get<protocol::Special>(p).name;
            }
        }
    }
    part_starts.push_back(t.joined.size());
    std::size_t first = 0;
    for (const Segment& s : r.segments) {
        const std::size_t last =
            std::min(static_cast<std::size_t>(std::max<std::int64_t>(s.end, 0)), part_starts.size() - 1);
        t.segment_starts.push_back(part_starts[std::min(first, last)]);
        t.segment_parts.emplace_back(std::min(first, last), last);
        first = last;
    }
    return t;
}

struct Facts {
    const CauseRules& rules;
    const CacheBreakEvent& e;
    const Rendered& render;
    const BreakSide& o;
    const BreakSide& n;
    const SegmentAt& os;  // the old side's segment at B
    const SegmentAt& ns;  // the new side's
    std::pair<std::string_view, std::string_view> runs;
};

std::optional<BreakCause> tools(const Facts& f) {
    const bool ot = f.os.kind == "tool_schema", nt = f.ns.kind == "tool_schema";
    if (!ot && !nt) {
        return std::nullopt;
    }
    if (ot && nt && f.os.tool == f.ns.tool) {
        return BreakCause{C::tools_edited, ""};
    }
    if (nt && !has_tool(f.o.segments, f.ns.tool)) {
        return BreakCause{C::tools_added, ""};
    }
    if (ot && !has_tool(f.n.segments, f.os.tool)) {
        return BreakCause{C::tools_removed, ""};
    }
    return BreakCause{C::tools_reordered, ""};
}

// The differing runs at B are only date or time characters, the same length on both sides.
bool timestamp_runs(std::pair<std::string_view, std::string_view> runs) {
    const auto [a, b] = runs;
    return !a.empty() && a.size() == b.size() && all_of(a, "0123456789-:./TZ ") && all_of(b, "0123456789-:./TZ ");
}

// The effort prompt is the header's, so a header break is a system edit too.
std::optional<BreakCause> system(const Facts& f) {
    const bool both_system = f.os.kind == "system" && f.ns.kind == "system" && f.os.message == f.ns.message;
    if (!both_system && !(f.os.kind == "header" && f.ns.kind == "header")) {
        return std::nullopt;
    }
    if (f.rules.effort_line(f.e.before)) {
        return BreakCause{C::system_edited, "effort"};
    }
    if (timestamp_runs(f.runs)) {
        return BreakCause{C::system_edited, "timestamp"};
    }
    return BreakCause{C::system_edited, ""};
}

// The entry of side.segments after seg's message (the event holds that message's entries, then the next one).
const SegmentAt* after_message(const BreakSide& side, const SegmentAt& seg) {
    if (!seg.message) {
        return nullptr;
    }
    const auto last = std::find_if(
        side.segments.rbegin(), side.segments.rend(), [&](const SegmentAt& s) { return s.message == seg.message; });
    return last == side.segments.rend() || last.base() == side.segments.end() ? nullptr : &*last.base();
}

bool assistant_kind(std::string_view kind) { return kind == "reasoning" || kind == "content" || kind == "tool_call"; }

// B is at a message start on this side: its segment is its message's first entry, with only template special
// tokens before B.
bool at_message_start(
    const BreakSide& side,
    const SegmentAt& seg,
    std::string_view before,
    const std::vector<std::string_view>& specials) {
    if (seg.message) {
        const auto first = std::find_if(
            side.segments.begin(), side.segments.end(), [&](const SegmentAt& s) { return s.message == seg.message; });
        if (first == side.segments.end() || first->index != seg.index) {
            return false;
        }
    }
    const auto text = suffix(before, side.char_offset);
    return text && only_specials(*text, specials);
}

// The new text from B holds a copy of the old excerpt's head, past B: the old text moved later.
bool copied_later(const Facts& f, const NewText& text) {
    const auto at = static_cast<std::size_t>(f.ns.index);
    const auto into = prefix_bytes(std::string_view(text.joined).substr(text.segment_starts[at]), f.n.char_offset);
    return into && text.joined.find(head(f.o.after), text.segment_starts[at] + *into + 1) != std::string::npos;
}

// A side Request (a summary or handoff) carries the Entry's own key, so it and the turn after it break the Entry's
// head; a fork's first Request is a branch event.
std::optional<BreakCause> side_request(const Facts& f, const NewText& text) {
    if (f.e.kind != "break") {
        return std::nullopt;
    }
    // The turn after it: B in the reference's last prompt message, after which the reference generated, and the new
    // prompt does not carry that message on.
    if (f.os.kind == "user") {
        const SegmentAt* next = after_message(f.o, f.os);
        if (next && next->kind == "generation_prompt" && f.o.tokens > next->end && !copied_later(f, text)) {
            return BreakCause{C::side_request, "branch"};
        }
    }
    // The side Request itself: the new tail is one user message where the reference's assistant turn was, or, a
    // join's merged token earlier, at the last token of the message before that turn.
    const SegmentAt* tail = after_message(f.n, f.ns);
    const auto& specials = f.rules.specials();
    if (f.ns.kind != "user" || !at_message_start(f.n, f.ns, f.e.before, specials) || !tail ||
        tail->kind != "generation_prompt") {
        return std::nullopt;
    }
    if (assistant_kind(f.os.kind) && at_message_start(f.o, f.os, f.e.before, specials)) {
        return BreakCause{C::side_request, ""};
    }
    const auto next = std::find_if(
        f.o.segments.begin(), f.o.segments.end(), [&](const SegmentAt& s) { return s.index == f.os.index + 1; });
    if (f.os.start + f.o.token_offset + 1 == f.os.end && next != f.o.segments.end() && next->start == f.os.end &&
        next->message && next->message != f.os.message && assistant_kind(next->kind)) {
        return BreakCause{C::side_request, ""};
    }
    return std::nullopt;
}

bool old_in_reasoning(const Facts& f) {
    if (f.os.kind == "reasoning") {
        return true;
    }
    return f.os.kind == "generated" && f.rules.in_reasoning(f.e.before, f.o.after);
}

std::optional<BreakCause> reasoning(const Facts& f, const NewText& text) {
    if (!old_in_reasoning(f) || !f.ns.message) {
        return std::nullopt;
    }
    const auto& segments = f.render.segments;
    const auto it = std::find_if(segments.begin(), segments.end(), [&](const Segment& s) {
        return s.kind == Segment::Kind::reasoning && s.message == *f.ns.message;
    });
    bool has_text = false;
    if (it != segments.end()) {
        const auto [first, last] = text.segment_parts[static_cast<std::size_t>(it - segments.begin())];
        const auto& parts = std::get<protocol::Parts>(f.render.prompt).parts;
        // A string counts only where in_reasoning holds within the segment's own text, so not in a role frame the
        // segment opens with (a role name after a special).
        const auto part_text = [&](std::size_t k) -> std::string_view {
            const auto* s = std::get_if<std::string>(&parts[k]);
            return s ? std::string_view(*s) : std::string_view(std::get<protocol::Special>(parts[k]).name);
        };
        std::string segment;
        for (std::size_t k = first; k < last; ++k) {
            segment += part_text(k);
        }
        const std::string_view seg = segment;
        std::size_t at = 0;  // the part's position in segment
        for (std::size_t k = first; k < last; ++k) {
            const bool text_part = std::holds_alternative<std::string>(parts[k]) && !part_text(k).empty();
            has_text = has_text || (text_part && f.rules.in_reasoning(seg.substr(0, at), seg.substr(at)));
            at += part_text(k).size();
        }
    }
    if (!has_text) {
        return BreakCause{C::reasoning_dropped, ""};
    }
    if (f.ns.index == it - segments.begin()) {
        return BreakCause{C::reasoning_changed, ""};
    }
    return std::nullopt;
}

std::optional<BreakCause> tool_args(const Facts& f) {
    if (f.ns.kind != "tool_call") {
        return std::nullopt;
    }
    if (f.rules.args_equal(f.e.before, f.o.after, f.n.after)) {
        return BreakCause{C::tool_args_reserialized, ""};
    }
    const auto [a, b] = f.runs;
    if ((!a.empty() || !b.empty()) && all_of(a, " \t\n\r") && all_of(b, " \t\n\r")) {
        return BreakCause{C::tool_args_reserialized, ""};
    }
    // The same parameters and values in another order: the client re-sent the arguments with its keys reordered.
    if (f.rules.args_reordered(f.e.before, f.o.after, f.n.after)) {
        return BreakCause{C::tool_args_reserialized, ""};
    }
    return std::nullopt;
}

std::optional<BreakCause> tool_result(const Facts& f) {
    if (f.os.kind != "tool_result" || f.ns.kind != "tool_result" || f.os.message != f.ns.message ||
        f.os.tool != f.ns.tool) {
        return std::nullopt;
    }
    const bool pruned = 2 * (f.ns.end - f.ns.start) < f.os.end - f.os.start;
    return BreakCause{C::tool_result_edited, pruned ? "pruned" : ""};
}

std::optional<BreakCause> history(const Facts& f) {
    if (2 * (f.n.tokens - f.e.offset) >= f.o.tokens - f.e.offset) {
        return std::nullopt;
    }
    if (timestamp_runs(f.runs)) {
        return BreakCause{C::history_compacted, "timestamp"};
    }
    const bool truncated = f.o.after.find(head(f.n.after), 1) != std::string::npos;
    return BreakCause{C::history_compacted, truncated ? "truncated" : ""};
}

// B lies in the new render's first message after the system part, on both sides: a summary there can move B a few
// tokens in (a date line before it).
bool in_first_message(const Facts& f) {
    const auto& segments = f.render.segments;
    const auto first = std::find_if(segments.begin(), segments.end(), [](const Segment& s) {
        using K = Segment::Kind;
        return s.message >= 0 && s.kind != K::header && s.kind != K::system && s.kind != K::tools &&
               s.kind != K::tool_schema;
    });
    return first != segments.end() && f.os.message == first->message && f.ns.message == first->message;
}

std::optional<BreakCause> messages(const Facts& f, const NewText& text) {
    if (copied_later(f, text)) {
        return BreakCause{C::message_inserted, ""};
    }
    if (f.o.after.find(head(f.n.after), 1) != std::string::npos) {
        return BreakCause{C::message_removed, ""};
    }
    return std::nullopt;
}

// The render keeps the template's text and its canonical tokens, so a join's merged token puts B inside the earlier
// message: the texts agree from B (c bytes) past a message join of the new render, whose earlier message holds the old
// side's B.
std::optional<BreakCause> token_merge(const Facts& f, const NewText& text) {
    std::size_t c = 0;
    while (c < f.o.after.size() && c < f.n.after.size() && f.o.after[c] == f.n.after[c]) {
        ++c;
    }
    while (c > 0 && c < f.n.after.size() && continuation(f.n.after[c])) {
        --c;
    }
    if (c == 0 || !f.os.message) {
        return std::nullopt;
    }
    // B's position in the joined text: the token at B can start in the segment before ns, a token being far shorter
    // than 256 bytes.
    const std::string_view tail = suffix(f.e.before, head_points).value_or(f.e.before);
    const std::string key = std::string(tail) + std::string(head(f.n.after));
    const std::size_t start = text.segment_starts[static_cast<std::size_t>(f.ns.index)];
    const auto match = text.joined.find(key, start > 256 ? start - 256 : 0);
    if (match == std::string::npos) {
        return std::nullopt;
    }
    const std::size_t p = match + tail.size();
    const auto& segments = f.render.segments;
    for (std::size_t j = 1; j < segments.size() && text.segment_starts[j] <= p + c; ++j) {
        if (text.segment_starts[j] > p && segments[j].message >= 0 && segments[j].message != segments[j - 1].message &&
            segments[j - 1].message == *f.os.message) {
            return BreakCause{C::token_merge, ""};
        }
    }
    return std::nullopt;
}

// classify_render's segment (spec § Segment). The segment holding parts index x: the first whose end is past x.
const Segment* holding(const Rendered& r, std::int64_t x) {
    if (x < 0) {
        return nullptr;
    }
    const auto it = std::find_if(r.segments.begin(), r.segments.end(), [&](const Segment& s) { return s.end > x; });
    return it == r.segments.end() ? nullptr : &*it;
}

RenderSegment render_segment(
    const RenderCheck& c, const Rendered& next, std::int64_t sent_from, std::int64_t P, const CauseRules& rules) {
    RenderSegment out;
    const std::int64_t k = *c.offset, d = c.start + k;
    const Segment* seg = holding(next, sent_from + c.part);
    if (seg) {
        out.message = seg->message;
        out.tool = seg->tool;
    }
    if (k >= c.new_side.tokens - 1 || k >= c.old_side.tokens - 1) {
        out.kind = "eos";
    } else if (d < P) {
        out.kind = "trailer";
    } else if (seg) {
        out.kind = std::string(name(seg->kind));
        if (seg->kind == Segment::Kind::tool_call) {
            out.argument = rules.open_argument(c.before);
        }
    }
    return out;
}

// read_render_check: a null field reads as an absent one; a present one is always type-checked.
using nlohmann::json;

[[noreturn]] void bad(const std::string& path, std::string_view what) {
    throw std::invalid_argument(path + ": " + std::string(what));
}

const json* field(const json& obj, const char* key) {
    const auto it = obj.find(key);
    return it == obj.end() || it->is_null() ? nullptr : &*it;
}

const json* object_field(const json& obj, const char* key) {
    const json* f = field(obj, key);
    if (f && !f->is_object()) {
        bad(key, "not an object");
    }
    return f;
}

std::optional<std::string> string_field(const json* obj, const std::string& prefix, const char* key, bool required) {
    const json* f = obj ? field(*obj, key) : nullptr;
    if (!f) {
        if (required) {
            bad(prefix + key, "missing");
        }
        return std::nullopt;
    }
    if (!f->is_string()) {
        bad(prefix + key, "not a string");
    }
    return f->get<std::string>();
}

std::optional<std::int64_t> int_field(const json* obj, const std::string& prefix, const char* key, bool required) {
    const json* f = obj ? field(*obj, key) : nullptr;
    if (!f) {
        if (required) {
            bad(prefix + key, "missing");
        }
        return std::nullopt;
    }
    if (!f->is_number_integer()) {
        bad(prefix + key, "not an integer");
    }
    return f->get<std::int64_t>();
}

}  // namespace

std::string_view name(CauseKind kind) {
    switch (kind) {
        case C::tools_added: return "tools_added";
        case C::tools_removed: return "tools_removed";
        case C::tools_reordered: return "tools_reordered";
        case C::tools_edited: return "tools_edited";
        case C::system_edited: return "system_edited";
        case C::reasoning_dropped: return "reasoning_dropped";
        case C::reasoning_changed: return "reasoning_changed";
        case C::tool_args_reserialized: return "tool_args_reserialized";
        case C::tool_result_edited: return "tool_result_edited";
        case C::instruction_moved: return "instruction_moved";
        case C::history_compacted: return "history_compacted";
        case C::message_inserted: return "message_inserted";
        case C::message_removed: return "message_removed";
        case C::side_request: return "side_request";
        case C::token_merge: return "token_merge";
        case C::unknown: return "unknown";
    }
    return "";
}

BreakCause classify_break(const CacheBreakEvent& event, const Rendered& new_render, const CauseRules& rules) {
    const BreakSide& o = event.old_side;
    const BreakSide& n = event.new_side;
    if (!o.segment || !n.segment || n.segment->index < 0 ||
        n.segment->index >= static_cast<std::int64_t>(new_render.segments.size()) ||
        !std::holds_alternative<protocol::Parts>(new_render.prompt)) {
        return {C::unknown, ""};
    }
    const Facts f{rules, event, new_render, o, n, *o.segment, *n.segment, differing_runs(o.after, n.after)};
    const NewText text = new_text(new_render);
    if (auto c = tools(f)) {
        return *c;
    }
    if (auto c = system(f)) {
        return *c;
    }
    if (auto c = side_request(f, text)) {
        return *c;
    }
    if (auto c = reasoning(f, text)) {
        return *c;
    }
    if (auto c = tool_args(f)) {
        return *c;
    }
    if (auto c = tool_result(f)) {
        return *c;
    }
    if (f.os.kind == "turn_instruction") {
        return {C::instruction_moved, ""};
    }
    if (at_message_start(o, f.os, event.before, rules.specials()) &&
        at_message_start(n, f.ns, event.before, rules.specials())) {
        if (auto c = history(f)) {
            return *c;
        }
        if (auto c = messages(f, text)) {
            return *c;
        }
    } else if (in_first_message(f)) {
        if (auto c = history(f)) {
            return *c;
        }
    }
    if (auto c = token_merge(f, text)) {
        return *c;
    }
    return {C::unknown, ""};
}

std::string_view name(RenderCauseKind kind) {
    switch (kind) {
        case RenderCauseKind::eos: return "eos";
        case RenderCauseKind::reasoning_dropped: return "reasoning_dropped";
        case RenderCauseKind::args_reserialized: return "args_reserialized";
        case RenderCauseKind::whitespace: return "whitespace";
        case RenderCauseKind::other: return "other";
    }
    return "";
}

RenderCause classify_render(
    const RenderCheck& check,
    const Rendered& next,
    std::int64_t sent_from,
    std::int64_t P,
    const Message& turn,
    const CauseRules& rules) {
    using K = RenderCauseKind;
    if (!check.offset) {
        return {{}, K::other};
    }
    const RenderSegment seg = render_segment(check, next, sent_from, P, rules);
    if (seg.kind == "eos") {
        return {seg, K::eos};
    }
    // The turn is the message before the placeholder user message.
    if (turn.reasoning && !turn.reasoning->empty() && next.message_ends.size() >= 2) {
        const auto m = static_cast<int>(next.message_ends.size() - 2);
        if (std::none_of(next.segments.begin(), next.segments.end(), [&](const Segment& s) {
                return s.kind == Segment::Kind::reasoning && s.message == m;
            })) {
            return {seg, K::reasoning_dropped};
        }
    }
    if (seg.kind == "tool_call" && rules.args_equal(check.before, check.old_side.after, check.new_side.after)) {
        return {seg, K::args_reserialized};
    }
    const auto [a, b] = differing_runs(check.old_side.after, check.new_side.after);
    if ((!a.empty() || !b.empty()) && all_of(a, " \t\n\r") && all_of(b, " \t\n\r")) {
        return {seg, K::whitespace};
    }
    return {seg, K::other};
}

RenderCheck read_render_check(const json& result) {
    if (!result.is_object()) {
        bad("(result)", "not an object");
    }
    RenderCheck c;
    const std::string value = string_field(&result, "", "result", true).value();
    if (value == "match") {
        c.result = RenderCheck::Result::match;
    } else if (value == "mismatch") {
        c.result = RenderCheck::Result::mismatch;
    } else if (value == "stale") {
        c.result = RenderCheck::Result::stale;
    } else {
        bad("result", "unknown value \"" + value + "\"");
    }
    const bool counted = c.result != RenderCheck::Result::stale;  // match and mismatch
    const bool mismatch = c.result == RenderCheck::Result::mismatch;
    c.entry = string_field(&result, "", "entry", true).value();
    c.start = int_field(&result, "", "start", counted).value_or(0);
    c.offset = int_field(&result, "", "offset", mismatch);
    c.before = string_field(&result, "", "before", mismatch).value_or("");
    const json* old_obj = object_field(result, "old");
    const json* new_obj = object_field(result, "new");
    c.old_side.tokens = int_field(old_obj, "old.", "tokens", counted).value_or(0);
    c.old_side.after = string_field(old_obj, "old.", "after", mismatch).value_or("");
    c.new_side.tokens = int_field(new_obj, "new.", "tokens", counted).value_or(0);
    c.new_side.after = string_field(new_obj, "new.", "after", mismatch).value_or("");
    c.part = int_field(new_obj, "new.", "part", mismatch).value_or(0);
    c.char_offset = int_field(new_obj, "new.", "char_offset", mismatch).value_or(0);
    c.point = int_field(&result, "", "point", false);
    c.point_status = string_field(&result, "", "point_status", mismatch).value_or("");
    if (const json* dumps = object_field(result, "dumps")) {
        c.dumps = std::array<std::string, 3>{
            string_field(dumps, "dumps.", "old", true).value(),
            string_field(dumps, "dumps.", "new", true).value(),
            string_field(dumps, "dumps.", "diff", true).value()};
    }
    return c;
}

}  // namespace ttiom::chat
