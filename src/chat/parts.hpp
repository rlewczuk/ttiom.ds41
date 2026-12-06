// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ttiom/chat/chat.hpp"
#include "ttiom/protocol/request.hpp"

// The parts-building pieces every format's render shares: template text split on the format's special texts, client
// text kept plain, and the segment recording with the marks derived from it.
namespace ttiom::chat::detail {

// Builds parts coalesced unless cut: adjacent plain strings merged, empty ones dropped.
class PartsBuilder {
public:
    // specials: the format's special-token texts, which must outlive the builder.
    explicit PartsBuilder(const std::vector<std::string_view>& specials) : specials_(specials) {}

    void tmpl(std::string_view text);   // template text: split on the specials, the longest at a position wins
    void plain(std::string_view text);  // client text: one plain string, never split
    void special(std::string_view token);
    void cut() { cut_ = true; }  // the next plain text starts a new string item
    const protocol::Parts& parts() const { return parts_; }
    protocol::Parts take() { return std::move(parts_); }

private:
    const std::vector<std::string_view>& specials_;
    protocol::Parts parts_;
    bool cut_ = false;
};

// A render's segment recording: begin() cuts the parts and notes where the next segment starts. A segment ends where
// the next one starts; empty ones are dropped afterwards.
struct Recorder {
    struct Start {
        Segment::Kind kind;
        std::int64_t start;
        int message;
        std::string tool;
    };
    explicit Recorder(PartsBuilder& out) : out(out) {}
    void begin(Segment::Kind kind, int message, std::string tool = {});
    bool in(Segment::Kind kind, int message) const {  // the current segment is this one
        return !starts.empty() && starts.back().kind == kind && starts.back().message == message;
    }

    PartsBuilder& out;
    std::vector<Start> starts;
    std::vector<std::pair<std::string, std::string>> calls;  // the latest assistant turn's calls: id, qualified name
};

// The segments, Anchor, end of history and message ends of r's parts, from the recorded starts.
void marks(Rendered& r, const std::vector<Recorder::Start>& starts, std::size_t n_messages);

}  // namespace ttiom::chat::detail
