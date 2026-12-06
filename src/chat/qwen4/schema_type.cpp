// SPDX-License-Identifier: Apache-2.0

#include "chat/qwen4/schema_type.hpp"

#include <cmath>
#include <cstdio>

#include "chat/python_json.hpp"

namespace ttiom::chat::qwen4 {
namespace {

// str.lower() as far as a kind can tell: no non-ASCII capital lowers to one of the kinds' ASCII letters.
std::string lower(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    return s;
}

// Python's str(item) of a JSON value: True/False, None, digits, float repr; containers as their JSON (never a kind).
std::string py_str(const ordered_json& v) {
    if (v.is_string()) {
        return v.get<std::string>();
    }
    if (v.is_boolean()) {
        return v.get<bool>() ? "True" : "False";
    }
    if (v.is_null()) {
        return "None";
    }
    return detail::to_json(v);
}

bool is_int(const ordered_json& v) { return v.is_number_integer(); }  // nlohmann: never a bool

}  // namespace

std::optional<std::string> schema_type(const ordered_json& schema) {
    if (!schema.is_object()) {
        return std::nullopt;
    }
    if (const auto t = schema.find("type"); t != schema.end()) {
        if (t->is_string()) {
            return lower(t->get<std::string>());
        }
        if (t->is_array()) {
            for (const auto& item : *t) {
                if (!(item.is_string() && item.get<std::string>() == "null")) {
                    return lower(py_str(item));
                }
            }
            return "null";
        }
    }
    for (const char* union_key : {"anyOf", "oneOf"}) {
        const auto choices = schema.find(union_key);
        if (choices != schema.end() && choices->is_array()) {
            for (const auto& choice : *choices) {
                if (auto t = schema_type(choice); t && !t->empty() && *t != "null") {
                    return t;
                }
            }
            return std::nullopt;
        }
    }
    if (schema.contains("properties")) {
        return "object";
    }
    if (schema.contains("items")) {
        return "array";
    }
    if (const auto e = schema.find("enum"); e != schema.end() && e->is_array()) {
        bool any = false, all_str = true, all_bool = true, all_int = true, all_num = true;
        for (const auto& item : *e) {
            if (item.is_null()) {
                continue;
            }
            any = true;
            all_str = all_str && item.is_string();
            all_bool = all_bool && item.is_boolean();
            all_int = all_int && is_int(item);
            all_num = all_num && item.is_number();
        }
        if (!any) {
            return "null";
        }
        if (all_str) {
            return "string";
        }
        if (all_bool) {
            return "boolean";
        }
        if (all_int) {
            return "integer";
        }
        if (all_num) {
            return "number";
        }
    }
    return std::nullopt;
}

std::string decode_value(const std::optional<std::string>& kind, std::string_view raw) {
    const std::string as_raw = detail::to_json(ordered_json(std::string(raw)));
    if (kind == "string") {
        return as_raw;
    }
    const auto v = detail::json_loads(raw);
    if (!v) {
        return as_raw;
    }
    using T = detail::PyType;
    const auto fits = [&](T t) { return v->type == t ? v->json : as_raw; };
    if (!kind) {
        return v->json;
    }
    if (*kind == "integer") {
        if (v->type == T::floating && std::isfinite(v->real) && v->real == std::trunc(v->real)) {
            char buf[400];  // int(value): the exact digits of an integral double (at most 309)
            std::snprintf(buf, sizeof buf, "%.0f", v->real == 0 ? 0.0 : v->real);
            return buf;
        }
        return fits(T::integer);
    }
    if (*kind == "number") {
        return v->type == T::integer || v->type == T::floating ? v->json : as_raw;
    }
    if (*kind == "boolean") {
        return fits(T::boolean);
    }
    if (*kind == "object") {
        return fits(T::dict);
    }
    if (*kind == "array") {
        return fits(T::list);
    }
    if (*kind == "null") {
        return fits(T::none);
    }
    return v->json;
}

}  // namespace ttiom::chat::qwen4
