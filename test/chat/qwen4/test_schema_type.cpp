// SPDX-License-Identifier: Apache-2.0

// schema_type and decode_value against qwen4_detector.py's _schema_type and _decode_value: each branch, the expected
// values being Python's output for the same schemas and texts, pasted in.

#include <doctest/doctest.h>

#include <optional>
#include <string>

#include "chat/qwen4/schema_type.hpp"

namespace {

using ttiom::chat::ordered_json;
using ttiom::chat::qwen4::decode_value;
using ttiom::chat::qwen4::schema_type;

// The kind of a schema given as JSON text, "None" for nullopt.
std::string kind(const char* schema) { return schema_type(ordered_json::parse(schema)).value_or("None"); }

std::string decode(const char* k, const char* raw) {
    return decode_value(k ? std::optional<std::string>(k) : std::nullopt, raw);
}

}  // namespace

TEST_SUITE("qwen4_schema_type") {
    TEST_CASE("type: a string lowered, a list's first item that is not \"null\"") {
        CHECK(kind(R"({"type": "INTEGER"})") == "integer");
        CHECK(kind(R"({"type": ["null", "Number"]})") == "number");
        CHECK(kind(R"({"type": ["null"]})") == "null");
        CHECK(kind(R"({"type": []})") == "null");
        CHECK(kind(R"({"type": [true, "x"]})") == "true");  // str(True).lower()
        CHECK(kind(R"({"type": [null, 1]})") == "none");
        CHECK(kind(R"({"type": [1.5]})") == "1.5");
        CHECK(kind(R"({"type": 5, "properties": {}})") == "object");  // neither: the next branches
    }

    TEST_CASE("anyOf and oneOf: the first choice that is not null; a non-list falls through") {
        CHECK(kind(R"({"anyOf": [{"type": "null"}, {"type": "string"}]})") == "string");
        CHECK(kind(R"({"anyOf": [{"type": "null"}], "items": {}})") == "None");
        CHECK(kind(R"({"anyOf": "x", "items": {}})") == "array");
        CHECK(kind(R"({"oneOf": [{}, {"enum": [1, 2]}]})") == "integer");
    }

    TEST_CASE("properties, items") {
        CHECK(kind(R"({"properties": 5})") == "object");
        CHECK(kind(R"({"items": []})") == "array");
    }

    TEST_CASE("enum, with Python's bool-is-int rules") {
        CHECK(kind(R"({"enum": [null]})") == "null");
        CHECK(kind(R"({"enum": []})") == "null");
        CHECK(kind(R"({"enum": ["a", null]})") == "string");
        CHECK(kind(R"({"enum": [true, false]})") == "boolean");
        CHECK(kind(R"({"enum": [1, 2]})") == "integer");
        CHECK(kind(R"({"enum": [1, 2.5]})") == "number");
        CHECK(kind(R"({"enum": [true, 1]})") == "None");
        CHECK(kind(R"({"enum": ["a", 1]})") == "None");
        CHECK(kind(R"({"enum": "a"})") == "None");
    }

    TEST_CASE("not a dict, or nothing known") {
        CHECK(kind("[]") == "None");
        CHECK(kind(R"("string")") == "None");
        CHECK(kind("{}") == "None");
        CHECK(kind("null") == "None");
    }

    TEST_CASE("decode_value: string keeps the raw text") {
        CHECK(decode("string", "42") == R"("42")");
        CHECK(decode("string", " 7 ") == R"(" 7 ")");
        CHECK(decode("string", "a\"b\n") == R"("a\"b\n")");
    }

    TEST_CASE("decode_value: integer") {
        CHECK(decode("integer", "42") == "42");
        CHECK(decode("integer", " 7 ") == "7");
        CHECK(decode("integer", "3.0") == "3");
        CHECK(decode("integer", "-0.0") == "0");
        CHECK(decode("integer", "-3.0") == "-3");
        CHECK(decode("integer", "1e20") == "100000000000000000000");
        CHECK(decode("integer", "1e300").size() == 301);
        CHECK(decode("integer", "2.5") == R"("2.5")");
        CHECK(decode("integer", "true") == R"("true")");
        CHECK(decode("integer", "NaN") == R"("NaN")");
        CHECK(decode("integer", "Infinity") == R"("Infinity")");
        CHECK(decode("integer", "abc") == R"("abc")");
        CHECK(decode("integer", R"("s")") == R"("\"s\"")");
    }

    TEST_CASE("decode_value: number") {
        CHECK(decode("number", "42") == "42");
        CHECK(decode("number", "3.0") == "3.0");
        CHECK(decode("number", "-0.0") == "-0.0");
        CHECK(decode("number", "1e20") == "1e+20");
        CHECK(decode("number", "NaN") == "NaN");
        CHECK(decode("number", "Infinity") == "Infinity");
        CHECK(decode("number", "true") == R"("true")");
        CHECK(decode("number", "[1]") == R"("[1]")");
    }

    TEST_CASE("decode_value: boolean, object, array, null") {
        CHECK(decode("boolean", "true") == "true");
        CHECK(decode("boolean", "42") == R"("42")");
        CHECK(decode("object", R"({"a": 1})") == R"({"a": 1})");
        CHECK(decode("object", "[1]") == R"("[1]")");
        CHECK(decode("array", "[1]") == "[1]");
        CHECK(decode("array", R"({"a": 1})") == R"("{\"a\": 1}")");
        CHECK(decode("null", "null") == "null");
        CHECK(decode("null", "0") == R"("0")");
        CHECK(decode("null", "abc") == R"("abc")");
    }

    TEST_CASE("decode_value: None or an unknown kind keeps the loaded value") {
        for (const char* k : {static_cast<const char*>(nullptr), "weird"}) {
            CHECK(decode(k, "42") == "42");
            CHECK(decode(k, "-0.0") == "-0.0");
            CHECK(decode(k, "1e20") == "1e+20");
            CHECK(decode(k, R"({"a": 1})") == R"({"a": 1})");
            CHECK(decode(k, "null") == "null");
            CHECK(decode(k, "NaN") == "NaN");
            CHECK(decode(k, R"("s")") == R"("s")");
            CHECK(decode(k, " 7 ") == "7");
            CHECK(decode(k, "abc") == R"("abc")");
            CHECK(decode(k, "") == R"("")");
        }
    }
}
