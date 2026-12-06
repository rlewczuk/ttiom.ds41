// SPDX-License-Identifier: Apache-2.0

// DeepSeek's marker reads for the cause classifiers (cache_cause.cpp): the effort line, <think>, and the DSML
// parameter and invoke texts.

#include <algorithm>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "chat/deepseek/encode.hpp"
#include "chat/deepseek/format.hpp"

namespace ttiom::chat::deepseek {

namespace {

constexpr std::string_view think_start = "<think>";
constexpr std::string_view think_end = "</think>";
constexpr std::string_view effort_text = "Reasoning Effort: ";
constexpr std::string_view false_value = "string=\"false\">";
constexpr std::string_view param_end = "</｜DSML｜ parameter>";
constexpr std::string_view invoke_start = "<｜DSML｜ invoke name=\"";
constexpr std::string_view invoke_end = "</｜DSML｜ invoke>";
constexpr std::string_view param_start = "<｜DSML｜ parameter name=\"";

// The DSML parameter value around B on one side: from the last string="false"> before B to the next parameter end.
std::optional<std::string> param_value(std::string_view before, std::string_view after) {
    const std::string text = std::string(before) + std::string(after);
    const auto open = std::string_view(before).rfind(false_value);
    if (open == std::string_view::npos) {
        return std::nullopt;
    }
    const std::size_t start = open + false_value.size();
    const auto end = text.find(param_end, start);
    if (end == std::string::npos || end < before.size()) {
        return std::nullopt;
    }
    return text.substr(start, end - start);
}

// The DSML invoke holding B on one side: its tool name, then its parameters sorted, a string="false" value as its
// parsed JSON's dump; from the last invoke start before B to its end. nullopt when the invoke is not whole in before +
// after, or ends before B (an earlier, shared invoke says nothing about the edit at B).
std::optional<std::vector<std::pair<std::string, std::string>>> invoke_params(
    std::string_view before, std::string_view after) {
    const auto open = before.rfind(invoke_start);
    if (open == std::string_view::npos) {
        return std::nullopt;
    }
    const std::string text = std::string(before.substr(open)) + std::string(after);
    const auto end = text.find(invoke_end);
    const std::size_t at_b = before.size() - open;
    if (end == std::string::npos || end + invoke_end.size() <= at_b) {
        return std::nullopt;
    }
    const auto name_end = text.find('"', invoke_start.size());
    if (name_end == std::string::npos || name_end > end) {
        return std::nullopt;
    }
    std::vector<std::pair<std::string, std::string>> params;
    for (std::size_t at = text.find(param_start); at < end; at = text.find(param_start, at)) {
        const std::size_t name = at + param_start.size();
        const auto value = text.find("\">", name);
        const auto close = text.find(param_end, name);
        if (value == std::string::npos || close == std::string::npos || close > end || value > close) {
            return std::nullopt;
        }
        std::string head = text.substr(name, value + 2 - name);  // name" string="…">
        std::string v = text.substr(value + 2, close - value - 2);
        if (std::string_view(head).ends_with(false_value)) {
            const auto j = nlohmann::json::parse(v, nullptr, false);
            if (j.is_discarded()) {
                return std::nullopt;
            }
            v = j.dump();
        }
        params.emplace_back(std::move(head), std::move(v));
        at = close + param_end.size();
    }
    std::sort(params.begin(), params.end());
    params.insert(params.begin(), {text.substr(invoke_start.size(), name_end - invoke_start.size()), ""});
    return params;
}

// The name of the DSML parameter whose element holds the end of before: the last opening not closed in before. ""
// when there is none, or its name is cut at the end.
std::string open_parameter(std::string_view before) {
    const auto open = before.rfind(param_start);
    if (open == std::string_view::npos || before.find(param_end, open) != std::string_view::npos) {
        return "";
    }
    const std::size_t name = open + param_start.size();
    const auto quote = before.find('"', name);
    return quote == std::string_view::npos ? "" : std::string(before.substr(name, quote - name));
}

class Rules final : public CauseRules {
public:
    const std::vector<std::string_view>& specials() const override { return detail::special_tokens(); }

    bool effort_line(std::string_view before) const override {
        const auto pos = before.rfind(effort_text);
        if (pos == std::string_view::npos) {
            return false;
        }
        const std::string_view rest = before.substr(pos + effort_text.size());
        return std::all_of(rest.begin(), rest.end(), [](char c) { return c >= '0' && c <= '9'; });
    }

    bool in_reasoning(std::string_view before, std::string_view old_after) const override {
        const auto open = before.rfind(think_start), close = before.rfind(think_end);
        if (open != std::string_view::npos && (close == std::string_view::npos || open > close)) {
            return true;
        }
        const auto after_close = old_after.find(think_end);
        return after_close != std::string_view::npos &&
               old_after.substr(0, after_close).find(think_start) == std::string_view::npos;
    }

    bool args_equal(std::string_view before, std::string_view old_after, std::string_view new_after) const override {
        const auto ov = param_value(before, old_after), nv = param_value(before, new_after);
        if (!ov || !nv) {
            return false;
        }
        const auto a = nlohmann::json::parse(*ov, nullptr, false), b = nlohmann::json::parse(*nv, nullptr, false);
        return !a.is_discarded() && !b.is_discarded() && a == b;
    }

    bool args_reordered(
        std::string_view before, std::string_view old_after, std::string_view new_after) const override {
        const auto op = invoke_params(before, old_after), np = invoke_params(before, new_after);
        return op && np && op->size() > 1 && *op == *np;
    }

    std::string open_argument(std::string_view before) const override { return open_parameter(before); }
};

}  // namespace

const CauseRules& cause_rules() {
    static const Rules rules;
    return rules;
}

}  // namespace ttiom::chat::deepseek
