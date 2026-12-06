// SPDX-License-Identifier: Apache-2.0

// Qwen's marker reads for the cause classifiers (cache_cause.cpp): the effort turn, <think>, and the <function=…> and
// <parameter=…> texts of a call body (template.cpp call_body).

#include <algorithm>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "chat/qwen4/format.hpp"

namespace ttiom::chat::qwen4 {

namespace {

constexpr std::string_view think_start = "<think>";
constexpr std::string_view think_end = "</think>";
constexpr std::string_view effort_text = "Reasoning effort is set to ";
constexpr std::string_view function_start = "<function=";
constexpr std::string_view function_end = "</function>";
constexpr std::string_view param_start = "<parameter=";
constexpr std::string_view param_end = "\n</parameter>";
constexpr std::string_view header_end = ">\n";

// The parameter value around B on one side: from the end of the last <parameter=KEY>\n header in before to the next
// \n</parameter>, which must not start before B. nullopt when B is not inside one value.
std::optional<std::string> param_value(std::string_view before, std::string_view after) {
    const auto open = before.rfind(param_start);
    if (open == std::string_view::npos) {
        return std::nullopt;
    }
    const auto header = before.find(header_end, open + param_start.size());
    if (header == std::string_view::npos || header + header_end.size() > before.size()) {
        return std::nullopt;
    }
    const std::size_t start = header + header_end.size();
    const std::string text = std::string(before) + std::string(after);
    const auto end = text.find(param_end, start);
    if (end == std::string::npos || end < before.size()) {
        return std::nullopt;
    }
    return text.substr(start, end - start);
}

struct Call {
    std::string name;
    std::vector<std::pair<std::string, std::string>> params;  // (KEY, raw value), sorted
};

// The call holding B on one side: from the last <function= before B to its </function>, which must end after B (an
// earlier, shared call says nothing about the edit at B). nullopt when the call is not whole in before + after, or a
// parameter in it is malformed.
std::optional<Call> call_at(std::string_view before, std::string_view after) {
    const auto open = before.rfind(function_start);
    if (open == std::string_view::npos) {
        return std::nullopt;
    }
    const std::string text = std::string(before.substr(open)) + std::string(after);
    const auto end = text.find(function_end);
    const std::size_t at_b = before.size() - open;
    if (end == std::string::npos || end + function_end.size() <= at_b) {
        return std::nullopt;
    }
    const auto name_end = text.find(header_end, function_start.size());
    if (name_end == std::string::npos || name_end > end) {
        return std::nullopt;
    }
    Call call{text.substr(function_start.size(), name_end - function_start.size()), {}};
    for (std::size_t at = text.find(param_start, name_end); at < end; at = text.find(param_start, at)) {
        const std::size_t key = at + param_start.size();
        const auto value = text.find(header_end, key);
        if (value == std::string::npos || value > end) {
            return std::nullopt;
        }
        const std::size_t start = value + header_end.size();
        const auto close = text.find(param_end, start);
        if (close == std::string::npos || close > end) {
            return std::nullopt;
        }
        call.params.emplace_back(text.substr(key, value - key), text.substr(start, close - start));
        at = close + param_end.size();
    }
    std::sort(call.params.begin(), call.params.end());
    return call;
}

// The KEY of the parameter whose element holds the end of before: the last opening not closed in before. "" when
// there is none, or its key is cut at the end.
std::string open_parameter(std::string_view before) {
    const auto open = before.rfind(param_start);
    if (open == std::string_view::npos || before.find("</parameter>", open) != std::string_view::npos) {
        return "";
    }
    const std::size_t key = open + param_start.size();
    const auto close = before.find('>', key);
    return close == std::string_view::npos ? "" : std::string(before.substr(key, close - key));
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
        return std::all_of(rest.begin(), rest.end(), [](char c) { return c >= 'a' && c <= 'z'; });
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

    // Qwen's text has no type marker: a string value that looks like JSON counts too (Spec, accepted).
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
        const auto oc = call_at(before, old_after), nc = call_at(before, new_after);
        return oc && nc && oc->name == nc->name && oc->params.size() > 1 && oc->params == nc->params;
    }

    std::string open_argument(std::string_view before) const override { return open_parameter(before); }
};

}  // namespace

const CauseRules& cause_rules() {
    static const Rules rules;
    return rules;
}

}  // namespace ttiom::chat::qwen4
