// SPDX-License-Identifier: Apache-2.0

// A C++ port of Qwen4ChatEncoder.encode (the vendored python/src/ttiom/qwen4/encoding_qwen4.py; THIRD_PARTY_NOTICES.md
// § Qwen) with add_generation_prompt and preserve_thinking true, rendering parts instead of segments, plus render()'s
// server additions (007-QWEN4-35B/QWEN-CHAT-FORMAT spec § Render).

#include <algorithm>
#include <cstddef>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "chat/parts.hpp"
#include "chat/python_json.hpp"
#include "chat/qwen4/format.hpp"
#include "chat/qwen4/python_space.hpp"
#include "ttiom/chat/client_json.hpp"

namespace ttiom::chat::qwen4 {

namespace detail {

const std::vector<std::string_view>& special_tokens() {
    static const std::vector<std::string_view> tokens{
        "<|endoftext|>", "<|im_end|>", "<|im_start|>", "<think>", "</think>", "<tool_call>", "</tool_call>"};
    return tokens;
}

}  // namespace detail

namespace {

using chat::detail::PartsBuilder;
using chat::detail::Recorder;
using chat::detail::to_json;
using K = Segment::Kind;

std::string message_param(std::size_t i) { return "messages[" + std::to_string(i) + "]"; }
std::string call_param(std::size_t i, std::size_t j) {
    return message_param(i) + ".tool_calls[" + std::to_string(j) + "]";
}

// The thinking-mode effort as the encoder's reasoning_effort (the Spec's mapping); chat mode is off.
std::string_view effort_line(const Chat& chat, bool forced_chat) {
    if (chat.mode == Mode::chat || forced_chat) {
        return "off";
    }
    switch (chat.effort) {
        case Effort::none:
        case Effort::minimal: return "off";
        case Effort::low: return "low";
        case Effort::medium: return "high";
        case Effort::high:
        case Effort::xhigh:
        case Effort::max:
        case Effort::ultra: return "xhigh";
    }
    return "xhigh";
}

// _sp and _dt: every encoder segment starts a new string item, empty ones are skipped. A segment of the map starts at
// a change of kind, message or tool, or where the caller forces one.
struct Emitter {
    PartsBuilder out{detail::special_tokens()};
    Recorder rec{out};

    void open(K kind, int message, const std::string& tool, bool fresh) {
        if (fresh || rec.starts.empty() || rec.starts.back().kind != kind || rec.starts.back().message != message ||
            rec.starts.back().tool != tool) {
            rec.begin(kind, message, tool);
        }
    }
    void sp(K kind, int message, std::string_view text, const std::string& tool = {}, bool fresh = false) {
        if (!text.empty()) {
            open(kind, message, tool, fresh);
            out.cut();
            out.tmpl(text);
        }
    }
    void dt(K kind, int message, std::string_view text, const std::string& tool = {}, bool fresh = false) {
        if (!text.empty()) {
            open(kind, message, tool, fresh);
            out.cut();
            out.plain(text);
        }
    }
    // A closing role frame: the kind and tool of the segment before it.
    void close(int message, std::string_view text) {
        const Recorder::Start& s = rec.starts.back();
        sp(s.kind, message, text, std::string(s.tool));
    }
};

struct Tool {
    ordered_json normalized;  // _normalize_tools' form, rendered by to_json
    std::string name;
    ordered_json parameters;
};

// _normalize_tools, keeping its three shapes, with the function's name and parameters.
std::vector<Tool> normalize_tools(const ordered_json& tools) {
    std::vector<Tool> out;
    if (tools.is_null()) {
        return out;
    }
    if (!tools.is_array()) {
        throw RenderError("tools", "tools must be an array");
    }
    for (std::size_t j = 0; j < tools.size(); ++j) {
        const std::string param = "tools[" + std::to_string(j) + "]";
        const ordered_json& t = tools[j];
        if (!t.is_object()) {
            throw RenderError(param, "a tool must be an object");
        }
        Tool tool;
        if (t.contains("type") && t["type"] == "function" && t.contains("function")) {
            tool.normalized = t;
        } else if (t.contains("function")) {
            tool.normalized = ordered_json{{"type", "function"}, {"function", t["function"]}};
        } else {
            tool.normalized = ordered_json{{"type", "function"}, {"function", t}};
        }
        const ordered_json& f = tool.normalized["function"];
        if ((t.contains("namespace") && !t["namespace"].is_null()) ||
            (f.is_object() && f.contains("namespace") && !f["namespace"].is_null())) {
            throw RenderError(param, "Qwen's tools have no namespace");
        }
        if (!f.is_object() || !f.contains("name") || !f["name"].is_string()) {
            throw RenderError(param, "a tool's function needs a name");
        }
        tool.name = f["name"].get<std::string>();
        if (f.contains("parameters")) {
            tool.parameters = f["parameters"];
        }
        out.push_back(std::move(tool));
    }
    return out;
}

// The checks of the inputs Qwen's template has no text for, in message order.
void validate(const Chat& chat) {
    for (std::size_t i = 0; i < chat.messages.size(); ++i) {
        const Message& m = chat.messages[i];
        if (m.role == Role::latest_reminder) {
            throw RenderError(message_param(i) + ".role", "Qwen has no latest_reminder role");
        }
        if (m.task) {
            throw RenderError(message_param(i) + ".task", "Qwen has no tasks");
        }
        if (m.prefix) {
            throw RenderError(message_param(i) + ".prefix", "Qwen has no prefix completion");
        }
        for (std::size_t k = 0; k < m.content.size(); ++k) {
            if (m.content[k].kind == Block::Kind::image) {
                throw RenderError(
                    message_param(i) + ".content[" + std::to_string(k) + "]", "Qwen's render takes text only");
            }
        }
        for (std::size_t j = 0; j < m.tool_calls.size(); ++j) {
            if (!m.tool_calls[j].ns.empty()) {
                throw RenderError(call_param(i, j), "Qwen's tool calls have no namespace");
            }
        }
    }
}

// _normalize_arguments in strict mode, then the call body's parameters. Accepted divergences from json.loads: NaN,
// Infinity and lone surrogate escapes are refused, integers beyond 64 bits become floats; too deep is an error, as
// to_json recurses once per level. A duplicate key keeps the last value at the first position, as a Python dict.
std::string call_body(const ToolCall& call, const std::string& param) {
    std::string body = "<function=" + call.name + ">\n";
    const std::string text(py_strip(call.arguments));
    if (!text.empty()) {
        const std::string arg_param = param + ".function.arguments";
        ParsedJson parsed = parse_json(text);
        if (parsed.too_deep) {
            throw RenderError(
                arg_param, "arguments are nested deeper than " + std::to_string(max_json_depth) + " levels");
        }
        if (parsed.value.is_discarded()) {
            throw RenderError(arg_param, "tool arguments not valid JSON");
        }
        std::vector<const ordered_json*> objects;
        if (parsed.value.is_object()) {
            objects.push_back(&parsed.value);
        } else if (parsed.value.is_array()) {
            for (const ordered_json& item : parsed.value) {
                if (!item.is_object()) {
                    throw RenderError(arg_param, "list argument element must be an object");
                }
                objects.push_back(&item);
            }
        } else {
            throw RenderError(arg_param, "arguments must be an object or a list of objects");
        }
        for (const ordered_json* o : objects) {
            for (const auto& [k, v] : o->items()) {
                body += "<parameter=" + k + ">\n" + (v.is_string() ? v.get<std::string>() : to_json(v)) +
                        "\n</parameter>\n";
            }
        }
    }
    return body + "</function>\n";
}

void render_tools_block(Emitter& e, const std::vector<Tool>& tools) {
    e.sp(
        K::tools,
        -1,
        "# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>\n");
    for (const Tool& t : tools) {
        e.dt(K::tool_schema, -1, to_json(t.normalized), t.name, true);
        e.sp(K::tools, -1, "\n");
    }
    e.sp(K::tools, -1, "</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    e.sp(K::tools, -1, "<tool_call>\n");
    e.dt(
        K::tools,
        -1,
        "<function={function-name}>\n"
        "<parameter={parameter-name}>\n"
        "{parameter-value}\n"
        "</parameter>\n"
        "</function>\n");
    e.sp(K::tools, -1, "</tool_call>");
}

void render_content(Emitter& e, K kind, int message, const std::vector<Block>& content, const std::string& tool = {}) {
    for (const Block& b : content) {
        e.dt(kind, message, b.text, tool);
    }
}

void render_assistant(Emitter& e, const Message& m, std::size_t i) {
    const int index = static_cast<int>(i);
    e.sp(K::reasoning, index, "<|im_start|>assistant\n");

    // The content's outer trim: from each end, up to the first block not empty after trimming.
    std::vector<std::string_view> content;
    for (const Block& b : m.content) {
        content.emplace_back(b.text);
    }
    for (std::string_view& s : content) {
        if (!s.empty() && !(s = py_lstrip(s)).empty()) {
            break;
        }
    }
    for (auto it = content.rbegin(); it != content.rend(); ++it) {
        if (!it->empty() && !(*it = py_rstrip(*it)).empty()) {
            break;
        }
    }

    e.sp(K::reasoning, index, "<think>");
    e.dt(K::reasoning, index, py_strip(m.reasoning.value_or("")));
    e.sp(K::reasoning, index, "</think>");
    for (const std::string_view s : content) {
        e.dt(K::content, index, s);
    }
    for (std::size_t j = 0; j < m.tool_calls.size(); ++j) {
        const ToolCall& c = m.tool_calls[j];
        const std::string body = call_body(c, call_param(i, j));
        e.sp(K::tool_call, index, "<tool_call>\n", c.name, true);
        e.dt(K::tool_call, index, body, c.name);
        e.sp(K::tool_call, index, "</tool_call>", c.name);
    }
    e.sp(K::eos, index, "<|im_end|>");
    e.sp(K::eos, index, "\n");
}

// _reorder_tool_results as an order of message indexes, with each tool result's answered call: the name of the first
// call with its id in the last assistant message before it, or "". An empty id counts as missing.
struct Order {
    std::vector<std::size_t> messages;
    std::vector<std::string> answered;  // by message index
};

Order reorder_tool_results(const std::vector<Message>& messages) {
    Order o;
    o.answered.resize(messages.size());
    std::map<std::string, std::pair<std::size_t, std::string>, std::less<>> ids;  // id: 1-based position, name
    std::size_t i = 0;
    while (i < messages.size()) {
        const Message& m = messages[i];
        if (m.role == Role::assistant) {
            ids.clear();
            for (std::size_t j = 0; j < m.tool_calls.size(); ++j) {
                const ToolCall& c = m.tool_calls[j];
                if (!c.id.empty()) {
                    ids.try_emplace(c.id, j + 1, c.name);
                }
            }
        }
        if (m.role != Role::tool) {
            o.messages.push_back(i++);
            continue;
        }
        std::vector<std::pair<std::size_t, std::size_t>> run;  // position, message
        bool unresolved = false;
        for (; i < messages.size() && messages[i].role == Role::tool; ++i) {
            const auto it = messages[i].tool_call_id.empty() ? ids.end() : ids.find(messages[i].tool_call_id);
            if (it == ids.end()) {
                unresolved = true;
                run.emplace_back(0, i);
            } else {
                o.answered[i] = it->second.second;
                run.emplace_back(it->second.first, i);
            }
        }
        if (!unresolved) {
            std::stable_sort(run.begin(), run.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        }
        for (const auto& [position, message] : run) {
            o.messages.push_back(message);
        }
    }
    return o;
}

}  // namespace

Rendered render(const Chat& chat) {
    std::vector<Tool> tools = normalize_tools(chat.tools);
    validate(chat);

    const ToolChoice& choice = chat.tool_choice;
    if (choice.kind == ToolChoice::Kind::required && tools.empty()) {
        throw RenderError("tool_choice", "tool_choice required needs tools");
    }
    if (choice.kind == ToolChoice::Kind::named &&
        std::none_of(tools.begin(), tools.end(), [&](const Tool& t) { return t.name == choice.name; })) {
        throw RenderError("tool_choice", "tool_choice names an undeclared tool: " + choice.name);
    }
    // Forced calls without the call constraint: chat mode (off) and the calls opener, as DeepSeek's render.
    const bool forced = choice.kind == ToolChoice::Kind::required || choice.kind == ToolChoice::Kind::named;
    const bool opener = forced && !chat.constrain_calls;
    const std::string_view effort = effort_line(chat, opener);

    Emitter e;
    // The encoder's inserted effort turn, which always takes the tools block.
    e.sp(K::system, -1, "<|im_start|>system\n");
    e.dt(K::system, -1, "Reasoning effort is set to " + std::string(effort) + ".");
    if (!tools.empty()) {
        e.sp(K::system, -1, "\n\n");
        render_tools_block(e, tools);
    }
    e.close(-1, "<|im_end|>\n");

    const Order order = reorder_tool_results(chat.messages);
    for (const std::size_t i : order.messages) {
        const Message& m = chat.messages[i];
        const int index = static_cast<int>(i);
        switch (m.role) {
            case Role::system:
            case Role::developer:
                e.sp(K::system, index, "<|im_start|>system\n");
                render_content(e, K::system, index, m.content);
                e.close(index, "<|im_end|>\n");
                break;
            case Role::user:
                e.sp(K::user, index, "<|im_start|>user\n");
                render_content(e, K::user, index, m.content);
                e.close(index, "<|im_end|>\n");
                break;
            case Role::tool:
                e.sp(K::tool_result, index, "<|im_start|>tool\n", order.answered[i]);
                render_content(e, K::tool_result, index, m.content, order.answered[i]);
                e.close(index, "\n<|im_end|>\n");
                break;
            case Role::assistant: render_assistant(e, m, i); break;
            case Role::latest_reminder: break;  // refused by validate
        }
    }

    e.sp(K::generation_prompt, -1, "<|im_start|>assistant\n");
    e.sp(K::generation_prompt, -1, "<think>");
    Start start{effort == "off" ? Start::Kind::content : Start::Kind::reasoning, {}};
    if (effort == "off") {
        e.sp(K::generation_prompt, -1, "</think>");
    }
    if (opener) {
        e.sp(K::generation_prompt, -1, "<tool_call>\n");
        start.kind = Start::Kind::calls;
        if (choice.kind == ToolChoice::Kind::named) {
            e.dt(K::generation_prompt, -1, "<function=" + choice.name + ">\n");
            start = Start{Start::Kind::invoke, choice.name};
        }
    }

    Rendered r;
    r.prompt = e.out.take();
    r.start = std::move(start);
    for (Tool& t : tools) {
        r.tools.push_back(ConstraintTool{std::move(t.name), std::move(t.parameters)});
    }
    chat::detail::marks(r, e.rec.starts, chat.messages.size());
    return r;
}

}  // namespace ttiom::chat::qwen4
