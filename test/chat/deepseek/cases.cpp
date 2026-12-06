// SPDX-License-Identifier: Apache-2.0

#include "cases.hpp"

#include <doctest/doctest.h>

#include <string_view>
#include <variant>

namespace ttiom::test::chat {

using namespace ttiom::chat;

Case load_case(const ordered_json& j) {
    Case c;
    c.messages = load_messages(j);
    if (j.is_object()) {
        if (j.contains("tools")) {
            c.messages.at(0).tools = j["tools"];
        }
        if (j.value("thinking_mode", "chat") == "thinking") {
            c.mode = Mode::thinking;
        }
        if (j.contains("reasoning_effort") && !j["reasoning_effort"].is_null()) {
            const ordered_json& e = j["reasoning_effort"];
            if (e.is_number_integer()) {
                c.effort = e.get<int>();
            } else {
                const std::string name = e.get<std::string>();
                c.effort = name == "low" ? 50 : name == "high" ? 75 : name == "max" ? 100 : 0;
            }
        }
        c.drop_thinking = j.value("drop_thinking", true);
    }
    return c;
}

protocol::Parts split(const std::string& text) {
    static const std::string_view specials[] = {
        "<｜begin▁of▁sentence｜>",
        "<｜end▁of▁sentence｜>",
        "<｜User｜>",
        "<｜Assistant｜>",
        "<｜System｜>",
        "<｜latest_reminder｜>",
        "<think>",
        "</think>",
        "｜DSML｜",
        "<｜deepseek_image｜>",
        "<｜action｜>",
        "<｜query｜>",
        "<｜authority｜>",
        "<｜domain｜>",
        "<｜title｜>",
        "<｜read_url｜>",
    };
    protocol::Parts out;
    std::string run;
    std::size_t i = 0;
    while (i < text.size()) {
        std::string_view hit;
        for (const std::string_view s : specials) {
            if (std::string_view(text).substr(i).starts_with(s) && s.size() > hit.size()) {
                hit = s;
            }
        }
        if (hit.empty()) {
            run += text[i++];
            continue;
        }
        if (!run.empty()) {
            out.parts.emplace_back(std::move(run));
        }
        run.clear();
        out.parts.emplace_back(protocol::Special{std::string(hit)});
        i += hit.size();
    }
    if (!run.empty()) {
        out.parts.emplace_back(std::move(run));
    }
    return out;
}

protocol::Parts coalesced(protocol::Parts parts) {
    protocol::Parts out;
    for (protocol::Part& p : parts.parts) {
        if (auto* s = std::get_if<std::string>(&p)) {
            if (s->empty()) {
                continue;
            }
            if (!out.parts.empty()) {
                if (auto* last = std::get_if<std::string>(&out.parts.back())) {
                    *last += *s;
                    continue;
                }
            }
        }
        out.parts.push_back(std::move(p));
    }
    return out;
}

void check_case(const protocol::Parts& parts, const std::string& expected) {
    CHECK(protocol::joined(parts) == expected);
    CHECK(parts == split(expected));
}

}  // namespace ttiom::test::chat
