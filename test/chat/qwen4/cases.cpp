// SPDX-License-Identifier: Apache-2.0

#include "cases.hpp"

#include <array>
#include <stdexcept>

#include "chat/case_json.hpp"
#include "chat/grammar_check.hpp"

namespace ttiom::test::chat::qwen4 {
namespace {

using namespace ttiom::chat;

const std::string data_dir = TTIOM_SOURCE_DIR "/test/data/chat/qwen4/";

// The Effort wire names (src/server/generation.cpp keeps its table private).
constexpr std::array<std::pair<std::string_view, Effort>, 8> effort_names{{
    {"none", Effort::none},
    {"minimal", Effort::minimal},
    {"low", Effort::low},
    {"medium", Effort::medium},
    {"high", Effort::high},
    {"xhigh", Effort::xhigh},
    {"max", Effort::max},
    {"ultra", Effort::ultra},
}};

Effort effort_of(const std::string& name) {
    for (const auto& [n, e] : effort_names) {
        if (n == name) {
            return e;
        }
    }
    throw std::invalid_argument("unknown effort " + name);
}

Chat chat_of(const ordered_json& c) {
    Chat chat;
    chat.messages = load_messages(c);
    chat.mode = c.at("mode").get<std::string>() == "chat" ? Mode::chat : Mode::thinking;
    if (c.contains("effort")) {
        chat.effort = effort_of(c["effort"].get<std::string>());
    } else if (chat.mode == Mode::chat) {
        chat.effort = Effort::none;
    }
    if (c.contains("tools")) {
        chat.tools = c["tools"];
    }
    if (c.contains("tool_choice")) {
        const ordered_json& t = c["tool_choice"];
        if (t.is_object()) {
            chat.tool_choice = {ToolChoice::Kind::named, t.at("name").get<std::string>()};
        } else if (t == "none") {
            chat.tool_choice.kind = ToolChoice::Kind::none;
        } else if (t == "required") {
            chat.tool_choice.kind = ToolChoice::Kind::required;
        } else {
            throw std::invalid_argument("unknown tool_choice " + t.dump());
        }
    }
    if (c.contains("response_format")) {
        const ordered_json& r = c["response_format"];
        const std::string type = r.at("type").get<std::string>();
        if (type == "json_schema") {
            chat.response_format = {ResponseFormat::Kind::json_schema, r.at("json_schema").at("schema")};
        } else if (type == "json_object") {
            chat.response_format.kind = ResponseFormat::Kind::json_object;
        } else if (type != "text") {
            throw std::invalid_argument("unknown response_format " + type);
        }
    }
    if (c.contains("drop_thinking")) {
        chat.drop_thinking = c["drop_thinking"].get<bool>();
    }
    return chat;
}

protocol::Parts parts_of(const ordered_json& j) {
    protocol::Parts out;
    for (const auto& p : j) {
        if (p.is_string()) {
            out.parts.emplace_back(p.get<std::string>());
        } else {
            out.parts.emplace_back(protocol::Special{p.at("special").get<std::string>()});
        }
    }
    return out;
}

Start start_of(const ordered_json& j) {
    const std::string kind = j.at("kind").get<std::string>();
    if (kind == "reasoning") {
        return {Start::Kind::reasoning, {}};
    }
    if (kind == "content") {
        return {Start::Kind::content, {}};
    }
    if (kind == "calls") {
        return {Start::Kind::calls, {}};
    }
    if (kind == "invoke") {
        return {Start::Kind::invoke, j.at("tool").get<std::string>()};
    }
    throw std::invalid_argument("unknown start " + kind);
}

}  // namespace

const std::vector<std::string>& specials() {
    static const std::vector<std::string> s{
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
        "<think>",
        "</think>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
        "<|audio_start|>",
        "<|audio_end|>",
        "<|audio_pad|>",
    };
    return s;
}

protocol::Parts split(const std::string& text) {
    protocol::Parts out;
    std::string run;
    std::size_t i = 0;
    while (i < text.size()) {
        std::string_view hit;
        for (const std::string& s : specials()) {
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

bool holds_special(std::string_view text) {
    for (const std::string& s : specials()) {
        if (text.find(s) != std::string_view::npos) {
            return true;
        }
    }
    return false;
}

std::vector<EncodingCase> encoding_cases() {
    std::vector<EncodingCase> out;
    for (const std::string& line : read_lines(data_dir + "encoding_cases.jsonl")) {
        EncodingCase c;
        c.json = ordered_json::parse(line);
        c.name = c.json.at("name").get<std::string>();
        c.chat = chat_of(c.json.at("case"));
        if (c.json.contains("error")) {
            c.error = c.json["error"].get<std::string>();
        } else {
            c.parts = parts_of(c.json.at("parts"));
            for (const auto& s : c.json.at("segments")) {
                c.segments.push_back(
                    {s.at("tag").get<std::string>(),
                     s.at("special").get<bool>(),
                     s.at("begin").get<std::int64_t>(),
                     s.at("end").get<std::int64_t>(),
                     s.at("message").get<int>()});
            }
            if (c.json.contains("ids")) {
                c.ids = c.json["ids"].get<std::vector<std::int32_t>>();
            }
        }
        out.push_back(std::move(c));
    }
    return out;
}

std::vector<ParserCase> parser_cases() {
    std::vector<ParserCase> out;
    for (const std::string& line : read_lines(data_dir + "parser_cases.jsonl")) {
        const auto j = ordered_json::parse(line);
        ParserCase c{j.at("name").get<std::string>(), start_of(j.at("start"))};
        for (const auto& t : j.at("tools")) {
            const ordered_json& f = t.at("function");
            c.tools.push_back({f.at("name").get<std::string>(), f.value("parameters", ordered_json())});
        }
        c.completion = j.at("completion").get<std::string>();
        const ordered_json& e = j.at("expected");
        c.reasoning = e.at("reasoning").get<std::string>();
        c.content = e.at("content").get<std::string>();
        for (const auto& call : e.at("tool_calls")) {
            c.calls.emplace_back(call.at("name").get<std::string>(), call.at("arguments").get<std::string>());
        }
        out.push_back(std::move(c));
    }
    return out;
}

std::vector<GrammarCase> grammar_cases() {
    std::vector<GrammarCase> out;
    for (const std::string& line : read_lines(data_dir + "grammar_cases.jsonl")) {
        const auto j = ordered_json::parse(line);
        out.push_back(
            {j.at("name").get<std::string>(),
             constraint_of(j.at("constraint")),
             j.at("output").get<std::string>(),
             j.at("accept").get<bool>()});
    }
    return out;
}

}  // namespace ttiom::test::chat::qwen4
