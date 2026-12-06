// SPDX-License-Identifier: Apache-2.0

#include "chat/python_json.hpp"

#include <charconv>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

#include "ttiom/chat/client_json.hpp"

namespace ttiom::chat::detail {
namespace {

void put_string(std::string& out, std::string_view s) {
    out += '"';
    for (const char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    out += '"';
}

// Python's float repr: the shortest round-trip digits, fixed when the decimal exponent is in [-4, 16), else
// d[.ddd]e±XX.
void put_float(std::string& out, double d) {
    if (std::isnan(d)) {
        out += "NaN";
        return;
    }
    if (std::isinf(d)) {
        out += d < 0 ? "-Infinity" : "Infinity";
        return;
    }
    char buf[64];
    const auto res = std::to_chars(buf, buf + sizeof buf, d, std::chars_format::scientific);
    std::string_view sci(buf, static_cast<std::size_t>(res.ptr - buf));
    const std::size_t e_pos = sci.find('e');
    std::string_view mant = sci.substr(0, e_pos);
    const int exp = std::stoi(std::string(sci.substr(e_pos + 1)));
    if (mant.front() == '-') {
        out += '-';
        mant.remove_prefix(1);
    }
    std::string digits;  // the significant digits, without the point
    for (const char c : mant) {
        if (c != '.') {
            digits += c;
        }
    }
    const int n = static_cast<int>(digits.size());
    if (exp >= -4 && exp < 16) {
        if (exp < 0) {
            out += "0.";
            out.append(static_cast<std::size_t>(-exp - 1), '0');
            out += digits;
        } else if (exp + 1 >= n) {
            out += digits;
            out.append(static_cast<std::size_t>(exp + 1 - n), '0');
            out += ".0";
        } else {
            const int point = exp + 1;  // digits before the decimal point
            out += digits.substr(0, static_cast<std::size_t>(point));
            out += '.';
            out += digits.substr(static_cast<std::size_t>(point));
        }
        return;
    }
    out += digits[0];
    if (n > 1) {
        out += '.';
        out += digits.substr(1);
    }
    char ebuf[16];
    std::snprintf(ebuf, sizeof ebuf, "e%c%02d", exp < 0 ? '-' : '+', exp < 0 ? -exp : exp);
    out += ebuf;
}

void put(std::string& out, const ordered_json& v) {
    switch (v.type()) {
        case ordered_json::value_t::null: out += "null"; break;
        case ordered_json::value_t::boolean: out += v.get<bool>() ? "true" : "false"; break;
        case ordered_json::value_t::number_integer: out += std::to_string(v.get<std::int64_t>()); break;
        case ordered_json::value_t::number_unsigned: out += std::to_string(v.get<std::uint64_t>()); break;
        case ordered_json::value_t::number_float: put_float(out, v.get<double>()); break;
        case ordered_json::value_t::string: put_string(out, v.get_ref<const std::string&>()); break;
        case ordered_json::value_t::array: {
            out += '[';
            bool first = true;
            for (const auto& e : v) {
                if (!first) {
                    out += ", ";
                }
                first = false;
                put(out, e);
            }
            out += ']';
            break;
        }
        case ordered_json::value_t::object: {
            out += '{';
            bool first = true;
            for (const auto& [k, e] : v.items()) {
                if (!first) {
                    out += ", ";
                }
                first = false;
                put_string(out, k);
                out += ": ";
                put(out, e);
            }
            out += '}';
            break;
        }
        default: out += "null"; break;  // binary and discarded never come from JSON text
    }
}

constexpr std::size_t k_max_int_digits = 4300;  // Python 3.12's sys.get_int_max_str_digits()

bool is_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }
bool is_digit(char c) { return c >= '0' && c <= '9'; }

void put_utf8(std::string& out, std::uint32_t cp) {
    if (cp < 0x80) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800) {
        out += static_cast<char>(0xC0 | (cp >> 6));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += static_cast<char>(0xE0 | (cp >> 12));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (cp >> 18));
        out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    }
}

// A recursive-descent json.loads (Python's json.scanner and json.decoder) that writes the json.dumps text as it reads.
struct Loader {
    std::string_view s;
    std::size_t i = 0;

    void ws() {
        while (i < s.size() && is_ws(s[i])) {
            ++i;
        }
    }
    bool lit(std::string_view w) {
        if (s.substr(i, w.size()) != w) {
            return false;
        }
        i += w.size();
        return true;
    }
    bool peek(char c) const { return i < s.size() && s[i] == c; }

    bool value(PyValue& v, int depth) {
        if (i >= s.size()) {
            return false;
        }
        switch (s[i]) {
            case '"': {
                std::string str;
                if (!string(str)) {
                    return false;
                }
                v = {PyType::string, {}, 0};
                put_string(v.json, str);
                return true;
            }
            case '{': return object(v, depth);
            case '[': return array(v, depth);
            default: break;
        }
        if (lit("null")) {
            v = {PyType::none, "null", 0};
            return true;
        }
        if (lit("true")) {
            v = {PyType::boolean, "true", 0};
            return true;
        }
        if (lit("false")) {
            v = {PyType::boolean, "false", 0};
            return true;
        }
        if (number(v)) {
            return true;
        }
        constexpr double inf = std::numeric_limits<double>::infinity();
        if (lit("NaN")) {
            v = {PyType::floating, "NaN", std::numeric_limits<double>::quiet_NaN()};
            return true;
        }
        if (lit("Infinity")) {
            v = {PyType::floating, "Infinity", inf};
            return true;
        }
        if (lit("-Infinity")) {
            v = {PyType::floating, "-Infinity", -inf};
            return true;
        }
        return false;
    }

    // NUMBER_RE: (-?(?:0|[1-9]\d*))(\.\d+)?([eE][-+]?\d+)?
    bool number(PyValue& v) {
        const std::size_t start = i;
        std::size_t j = i;
        if (j < s.size() && s[j] == '-') {
            ++j;
        }
        const std::size_t int_start = j;
        if (j < s.size() && s[j] == '0') {
            ++j;
        } else if (j < s.size() && is_digit(s[j])) {
            while (j < s.size() && is_digit(s[j])) {
                ++j;
            }
        } else {
            return false;
        }
        const std::size_t int_end = j;
        bool real = false;
        if (j + 1 < s.size() && s[j] == '.' && is_digit(s[j + 1])) {
            j += 2;
            while (j < s.size() && is_digit(s[j])) {
                ++j;
            }
            real = true;
        }
        if (j < s.size() && (s[j] == 'e' || s[j] == 'E')) {
            std::size_t k = j + 1;
            if (k < s.size() && (s[k] == '-' || s[k] == '+')) {
                ++k;
            }
            if (k < s.size() && is_digit(s[k])) {
                while (k < s.size() && is_digit(s[k])) {
                    ++k;
                }
                j = k;
                real = true;
            }
        }
        i = j;
        const std::string_view text = s.substr(start, j - start);
        if (!real) {
            if (int_end - int_start > k_max_int_digits) {
                return false;  // Python's int() raises ValueError
            }
            v = {PyType::integer, text == "-0" ? std::string("0") : std::string(text), 0};
            return true;
        }
        double d = 0;
        const auto res = std::from_chars(text.data(), text.data() + text.size(), d);
        if (res.ec == std::errc::result_out_of_range) {
            d = out_of_range(text);
        } else if (res.ec != std::errc() || res.ptr != text.data() + text.size()) {
            return false;
        }
        v = {PyType::floating, {}, d};
        put_float(v.json, d);
        return true;
    }

    // A float text that does not fit a double: overflow gives ±inf, underflow ±0.0, by its decimal magnitude.
    static double out_of_range(std::string_view t) {
        const bool neg = t.front() == '-';
        const std::size_t e = t.find_first_of("eE");
        const std::string_view mant = t.substr(0, e);
        long exp = 0;
        if (e != std::string_view::npos) {
            std::string_view ex = t.substr(e + 1);
            if (!ex.empty() && ex.front() == '+') {
                ex.remove_prefix(1);
            }
            const auto r = std::from_chars(ex.data(), ex.data() + ex.size(), exp);
            if (r.ec == std::errc::result_out_of_range) {
                exp = ex.front() == '-' ? -1000000 : 1000000;
            }
        }
        // The position of the first non-zero digit relative to the point: 1 for 1.x, 0 for 0.1, -1 for 0.01.
        long magnitude = 0;
        const std::size_t point = mant.find('.');
        const std::size_t first = mant.find_first_of("123456789");
        if (first != std::string_view::npos) {
            const std::size_t p = point == std::string_view::npos ? mant.size() : point;
            magnitude = first < p ? static_cast<long>(p - first) : -static_cast<long>(first - p - 1);
        }
        const double mag = magnitude + exp > 0 ? std::numeric_limits<double>::infinity() : 0.0;
        return neg ? -mag : mag;
    }

    bool hex4(std::uint32_t& cp) {
        if (i + 4 > s.size()) {
            return false;
        }
        cp = 0;
        for (std::size_t k = 0; k < 4; ++k) {
            const char c = s[i + k];
            std::uint32_t d = 0;
            if (c >= '0' && c <= '9') {
                d = static_cast<std::uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                d = static_cast<std::uint32_t>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                d = static_cast<std::uint32_t>(c - 'A' + 10);
            } else {
                return false;
            }
            cp = cp * 16 + d;
        }
        i += 4;
        return true;
    }

    // A string at s[i] == '"', decoded into out.
    bool string(std::string& out) {
        ++i;
        while (i < s.size()) {
            const char c = s[i++];
            if (c == '"') {
                return true;
            }
            if (static_cast<unsigned char>(c) < 0x20) {
                return false;  // strict
            }
            if (c != '\\') {
                out += c;
                continue;
            }
            if (i >= s.size()) {
                return false;
            }
            switch (s[i++]) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    std::uint32_t cp = 0;
                    if (!hex4(cp) || (cp >= 0xDC00 && cp <= 0xDFFF)) {
                        return false;
                    }
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        std::uint32_t lo = 0;
                        if (!lit("\\u") || !hex4(lo) || lo < 0xDC00 || lo > 0xDFFF) {
                            return false;  // a lone surrogate
                        }
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    put_utf8(out, cp);
                    break;
                }
                default: return false;
            }
        }
        return false;
    }

    bool array(PyValue& v, int depth) {
        if (depth >= max_json_depth) {
            return false;  // Python's RecursionError, much deeper
        }
        ++i;
        ws();
        v = {PyType::list, "[", 0};
        if (lit("]")) {
            v.json += ']';
            return true;
        }
        for (bool first = true;; first = false) {
            PyValue e;
            if (!value(e, depth + 1)) {
                return false;
            }
            if (!first) {
                v.json += ", ";
            }
            v.json += e.json;
            ws();
            if (lit("]")) {
                v.json += ']';
                return true;
            }
            if (!lit(",")) {
                return false;
            }
            ws();
        }
    }

    bool object(PyValue& v, int depth) {
        if (depth >= max_json_depth) {
            return false;
        }
        ++i;
        ws();
        std::vector<std::pair<std::string, std::string>> items;  // key, dumped value
        std::unordered_map<std::string, std::size_t> at;
        if (!lit("}")) {
            for (;;) {
                std::string key;
                if (!peek('"') || !string(key)) {
                    return false;
                }
                ws();
                if (!lit(":")) {
                    return false;
                }
                ws();
                PyValue e;
                if (!value(e, depth + 1)) {
                    return false;
                }
                if (const auto it = at.find(key); it != at.end()) {
                    items[it->second].second = std::move(e.json);
                } else {
                    at.emplace(key, items.size());
                    items.emplace_back(std::move(key), std::move(e.json));
                }
                ws();
                if (lit("}")) {
                    break;
                }
                if (!lit(",")) {
                    return false;
                }
                ws();
            }
        }
        v = {PyType::dict, "{", 0};
        for (std::size_t k = 0; k < items.size(); ++k) {
            if (k > 0) {
                v.json += ", ";
            }
            put_string(v.json, items[k].first);
            v.json += ": ";
            v.json += items[k].second;
        }
        v.json += '}';
        return true;
    }
};

}  // namespace

std::string to_json(const ordered_json& v) {
    std::string out;
    put(out, v);
    return out;
}

std::optional<PyValue> json_loads(std::string_view text) {
    Loader l{text};
    l.ws();
    PyValue v;
    if (!l.value(v, 0)) {
        return std::nullopt;
    }
    l.ws();
    if (l.i != text.size()) {
        return std::nullopt;
    }
    return v;
}

}  // namespace ttiom::chat::detail
