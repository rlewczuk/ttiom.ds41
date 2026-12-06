// SPDX-License-Identifier: Apache-2.0

// to_json, encoding.py's json.dumps(v, ensure_ascii=False), and json_loads, Python's json.loads. Expected strings are
// Python 3's output for the same values, pasted in.

#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>

#include "chat/python_json.hpp"

namespace {

using ttiom::chat::ordered_json;
using ttiom::chat::detail::json_loads;
using ttiom::chat::detail::PyType;
using ttiom::chat::detail::to_json;

// json.dumps(json.loads(text)), or "!" where json.loads raises.
std::string loads(const std::string& text) {
    const auto v = json_loads(text);
    return v ? v->json : "!";
}
PyType type_of(const std::string& text) { return json_loads(text).value().type; }

}  // namespace

// The suites stand outside the anonymous namespace: cppcheck 2.13 fails to parse a TEST_SUITE inside one.
TEST_SUITE("python_json") {
    TEST_CASE("separators and key order") {
        const ordered_json v = ordered_json::parse(R"({"b":1,"a":[1,2,{"z":null,"y":true}]})");
        CHECK(to_json(v) == R"({"b": 1, "a": [1, 2, {"z": null, "y": true}]})");
        CHECK(to_json(ordered_json::parse(R"({"":""})")) == R"({"": ""})");
        CHECK(to_json(ordered_json::parse("[true, false, null, [], {}]")) == "[true, false, null, [], {}]");
    }

    TEST_CASE("string escapes") {
        CHECK(to_json("q\"b\\n\nr\rt\tb\bf\f\x01\x1f\x7f") == "\"q\\\"b\\\\n\\nr\\rt\\tb\\bf\\f\\u0001\\u001f\x7f\"");
        CHECK(to_json("\x1b") == "\"\\u001b\"");
        CHECK(to_json("中文😀") == "\"中文😀\"");
        CHECK(to_json("/<>&'") == "\"/<>&'\"");
    }

    TEST_CASE("integers") {
        CHECK(to_json(-5) == "-5");
        CHECK(to_json(std::uint64_t{1} << 63) == "9223372036854775808");
        CHECK(to_json(std::numeric_limits<std::uint64_t>::max()) == "18446744073709551615");
        CHECK(to_json(std::numeric_limits<std::int64_t>::min()) == "-9223372036854775808");
    }

    TEST_CASE("floats as Python repr") {
        CHECK(to_json(0.1) == "0.1");
        CHECK(to_json(1e-05) == "1e-05");
        CHECK(to_json(0.0001) == "0.0001");
        CHECK(to_json(1e15) == "1000000000000000.0");
        CHECK(to_json(1e16) == "1e+16");
        CHECK(to_json(1.5e16) == "1.5e+16");
        CHECK(to_json(1.2345678901234568e+17) == "1.2345678901234568e+17");
        CHECK(to_json(-0.0) == "-0.0");
        CHECK(to_json(3.0) == "3.0");
        CHECK(to_json(5e-324) == "5e-324");
        CHECK(to_json(1.7976931348623157e+308) == "1.7976931348623157e+308");
        CHECK(to_json(123456.789) == "123456.789");
        CHECK(to_json(1e-7) == "1e-07");
        CHECK(to_json(2.5e-300) == "2.5e-300");
        CHECK(to_json(std::numeric_limits<double>::quiet_NaN()) == "NaN");
        CHECK(to_json(std::numeric_limits<double>::infinity()) == "Infinity");
        CHECK(to_json(-std::numeric_limits<double>::infinity()) == "-Infinity");
    }

    TEST_CASE("json_loads: scalars and their Python types") {
        CHECK(loads("null") == "null");
        CHECK(loads("true") == "true");
        CHECK(loads("false") == "false");
        CHECK(type_of("null") == PyType::none);
        CHECK(type_of("true") == PyType::boolean);
        CHECK(type_of("7") == PyType::integer);
        CHECK(type_of("7.0") == PyType::floating);
        CHECK(type_of("NaN") == PyType::floating);
        CHECK(type_of("\"x\"") == PyType::string);
        CHECK(type_of("[]") == PyType::list);
        CHECK(type_of("{}") == PyType::dict);
        CHECK(loads("\r\n\t 7 \t") == "7");
        CHECK(loads(" 1 ") == "1");
    }

    TEST_CASE("json_loads: integers keep their digits") {
        CHECK(loads("-0") == "0");
        CHECK(loads("1180591620717411303424") == "1180591620717411303424");  // 2**70
        CHECK(loads("-123456789012345678901234567890") == "-123456789012345678901234567890");
        // Python 3.12's int digit limit: 4,300 digits load, 4,301 raise (the sign not counted).
        CHECK(loads(std::string(4300, '1')) == std::string(4300, '1'));
        CHECK(loads("-" + std::string(4300, '1')) == "-" + std::string(4300, '1'));
        CHECK(loads(std::string(4301, '1')) == "!");
        CHECK(loads("-" + std::string(4301, '1')) == "!");
    }

    TEST_CASE("json_loads: floats as Python repr") {
        CHECK(loads("1e400") == "Infinity");
        CHECK(loads("-1e400") == "-Infinity");
        CHECK(loads("1e-400") == "0.0");
        CHECK(loads("1e20") == "1e+20");
        CHECK(json_loads("1e20")->real == 1e20);
        CHECK(loads("-0.0") == "-0.0");
        CHECK(std::signbit(json_loads("-0.0")->real));
        CHECK(loads("1.0") == "1.0");
        CHECK(loads("1e-5") == "1e-05");
        CHECK(loads("1E+2") == "100.0");
        CHECK(loads("0.1e1") == "1.0");
        CHECK(loads("2.5e-300") == "2.5e-300");
        CHECK(loads("123456789.123456789") == "123456789.12345679");
        CHECK(loads("5e-324") == "5e-324");
        CHECK(loads("1.7976931348623157e308") == "1.7976931348623157e+308");
        CHECK(loads("NaN") == "NaN");
        CHECK(std::isnan(json_loads("NaN")->real));
        CHECK(loads("Infinity") == "Infinity");
        CHECK(loads("-Infinity") == "-Infinity");
        CHECK(json_loads("-Infinity")->real == -std::numeric_limits<double>::infinity());
    }

    TEST_CASE("json_loads: strings") {
        CHECK(loads(R"("😀 é\/\b\f\n\r\t\"\\")") == R"("😀 é/\b\f\n\r\t\"\\")");
        CHECK(loads(R"("😀")") == "\"😀\"");
        CHECK(loads(R"("\u0000\u001f")") == R"("\u0000\u001f")");
        CHECK(loads("\"é😀\"") == "\"é😀\"");
        CHECK(loads("\"a\x01b\"") == "!");  // strict: a raw control character
        CHECK(loads("\"a\nb\"") == "!");
        CHECK(loads(R"("\u12G4")") == "!");
        CHECK(loads(R"("\x")") == "!");
        CHECK(loads("\"abc") == "!");
        // A lone surrogate raises (Python loads it, but its result cannot be sent as UTF-8).
        CHECK(loads(R"("\ud800")") == "!");
        CHECK(loads(R"("\udc00")") == "!");
        CHECK(loads(R"("\ud800A")") == "!");
        CHECK(loads("\"\xff\"") == "\"\xff\"");  // bytes that are not UTF-8 pass through, as to_json passes them
    }

    TEST_CASE("json_loads: arrays and objects") {
        CHECK(
            loads(R"([1, 2.50, -3e2, "x", null, true, false, {}])") ==
            R"([1, 2.5, -300.0, "x", null, true, false, {}])");
        CHECK(loads("[1 , 2]") == "[1, 2]");
        CHECK(loads(R"({"x" : [ ] })") == R"({"x": []})");
        // A duplicate key keeps its first position with the last value.
        CHECK(loads(R"({"z": 1, "a": {"k": [ ]}, "z": 2})") == R"({"z": 2, "a": {"k": []}})");
        CHECK(loads("[1,]") == "!");
        CHECK(loads(R"({"a":1,})") == "!");
        CHECK(loads("{1: 2}") == "!");
        CHECK(loads(R"({"a" 1})") == "!");
        CHECK(loads("[1 2]") == "!");
        CHECK(loads("[") == "!");
    }

    TEST_CASE("json_loads: what Python raises on") {
        for (const char* s :
             {"",
              " ",
              "1 x",
              "01",
              "-01",
              "1.",
              "1e",
              "-",
              "nul",
              "+1",
              ".5",
              "\xef\xbb\xbf"
              "1",
              "Nan"}) {
            CAPTURE(s);
            CHECK(loads(s) == "!");
        }
    }

    TEST_CASE("json_loads: nesting deeper than max_json_depth raises") {
        CHECK(loads(std::string(256, '[') + std::string(256, ']')) == std::string(256, '[') + std::string(256, ']'));
        CHECK(loads(std::string(257, '[') + std::string(257, ']')) == "!");
        std::string objects;
        for (int i = 0; i < 257; ++i) {
            objects += "{\"a\": ";
        }
        objects += "1" + std::string(257, '}');
        CHECK(loads(objects) == "!");
    }
}
