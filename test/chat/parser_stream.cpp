// SPDX-License-Identifier: Apache-2.0

#include "parser_stream.hpp"

#include <algorithm>
#include <type_traits>
#include <utility>
#include <variant>

namespace ttiom::test::chat {

using namespace ttiom::chat;

ttiom::protocol::TokenEvent tok(std::string text) {
    ttiom::protocol::TokenEvent t;
    t.text = std::move(text);
    return t;
}

ttiom::protocol::TokenEvent flag(std::string text) {
    auto t = tok(std::move(text));
    t.special = true;
    return t;
}

Run run(OutputParser& parser, const std::vector<ttiom::protocol::TokenEvent>& tokens, bool length) {
    Run r;
    for (const auto& t : tokens) {
        parser.push(t, r.events);
        r.after.push_back(r.events.size());
    }
    parser.finish(length, r.events);
    r.after.push_back(r.events.size());
    r.summary = parser.summary();
    return r;
}

namespace {
std::string visible(const std::string& t) {  // a newline as ↵, so that one event stays one line
    std::string s;
    for (const char c : t) {
        if (c == '\n') {
            s += "↵";
        } else {
            s += c;
        }
    }
    return s;
}
}  // namespace

std::string show(const std::vector<OutputEvent>& events) {
    std::string s;
    for (const auto& e : events) {
        std::visit(
            [&](const auto& v) {
                using T = std::decay_t<decltype(v)>;
                if constexpr (std::is_same_v<T, ReasoningDelta>) {
                    s += "R\"" + visible(v.text) + "\"";
                } else if constexpr (std::is_same_v<T, ContentDelta>) {
                    s += "C\"" + visible(v.text) + "\"";
                } else if constexpr (std::is_same_v<T, CallStart>) {
                    s += "S" + std::to_string(v.index) + ":" + v.name + ":" + v.ns;
                } else if constexpr (std::is_same_v<T, ArgsDelta>) {
                    s += "A" + std::to_string(v.index) + "\"" + visible(v.text) + "\"";
                } else if constexpr (std::is_same_v<T, CallDone>) {
                    s += "D" + std::to_string(v.index) + (v.complete ? "+" : "-") + "\"" + visible(v.arguments) + "\"";
                } else {
                    s += "W:" + v.code + ":" + v.detail;
                }
            },
            e);
        s += "\n";
    }
    return s;
}

ParserOptions chat_mode() { return ParserOptions{Start{Start::Kind::content, {}}, std::nullopt, false}; }
ParserOptions thinking_mode() { return ParserOptions{Start{Start::Kind::reasoning, {}}, std::nullopt, false}; }

std::vector<Segment> segments(const std::string& text, const std::vector<std::string>& specials) {
    std::vector<Segment> out;
    std::size_t i = 0, run = 0;
    while (i < text.size()) {
        bool hit = false;
        for (const auto& s : specials) {
            if (text.compare(i, s.size(), s) == 0) {
                if (i > run) {
                    out.push_back({text.substr(run, i - run), false});
                }
                out.push_back({s, true});
                i += s.size();
                run = i;
                hit = true;
                break;
            }
        }
        if (!hit) {
            ++i;
        }
    }
    if (run < text.size()) {
        out.push_back({text.substr(run), false});
    }
    return out;
}

std::vector<std::string> utf8_chars(const std::string& s) {
    std::vector<std::string> out;
    for (std::size_t i = 0; i < s.size();) {
        const auto c = static_cast<unsigned char>(s[i]);
        const std::size_t n = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
        out.push_back(s.substr(i, n));
        i += n;
    }
    return out;
}

Stream cut(const std::vector<Segment>& segs, std::size_t n, Fuse fuse) {
    Stream st;
    std::size_t pos = 0;
    std::string carry;  // fused into the next flagged token
    for (std::size_t k = 0; k < segs.size(); ++k) {
        const auto& seg = segs[k];
        if (seg.flagged) {
            pos += seg.text.size();
            st.tokens.push_back(flag(carry + seg.text));
            st.ends.push_back(pos);
            carry.clear();
            continue;
        }
        std::vector<std::string> units;
        for (auto& c : utf8_chars(seg.text)) {
            const bool lt = c == "<" || (c == "/" && !units.empty() && units.back().back() == '<');
            if (fuse != Fuse::none && lt && !units.empty()) {
                units.back() += c;
            } else {
                units.push_back(c);
            }
        }
        if (fuse == Fuse::into_flag && k + 1 < segs.size() && !units.empty()) {
            carry = units.back();
            units.pop_back();
        }
        for (std::size_t i = 0; i < units.size(); i += n) {
            std::string t;
            for (std::size_t j = i; j < std::min(units.size(), i + n); ++j) {
                t += units[j];
            }
            pos += t.size();
            st.tokens.push_back(tok(t));
            st.ends.push_back(pos);
        }
        pos += carry.size();  // the carried unit ends with the flagged token
    }
    return st;
}

}  // namespace ttiom::test::chat
