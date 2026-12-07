// SPDX-License-Identifier: Apache-2.0

// parse() and parse_event() never throw: on every prefix of every golden and doc line, on random strings, and on
// deeply nested JSON.

#include <algorithm>
#include <cstddef>
#include <nlohmann/json.hpp>
#include <random>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "protocol_test.hpp"
#include "ttiom/protocol/event.hpp"
#include "ttiom/protocol/request.hpp"

namespace {

using namespace ttiom::protocol;

void parse_all_ways(std::string_view s) {
    CHECK_NOTHROW(parse(s, Limits{.context_length = 16}));
    CHECK_NOTHROW(parse_event(s));
    CHECK_NOTHROW(parse_event(s, Mode::strict));
    CHECK_NOTHROW(parse_event(s, Mode::strict, Stream::out));
}

std::vector<std::string> sample_lines() {
    std::vector<std::string> lines = test::fenced_lines();
    for (const std::string& l :
         test::lines_of(test::read_file(TTIOM_SOURCE_DIR "/test/data/protocol/requests.jsonl"))) {
        lines.push_back(nlohmann::json::parse(l).at("line").get<std::string>());
    }
    return lines;
}

// The every-prefix sweep is quadratic in line length (3 s quiet, 16.5 s at load 73; 98% on the few doc lines over
// 1 KiB), so it runs as four cases: the lines sorted by length, dealt round-robin, so the parts cost about the same.
constexpr std::size_t prefix_parts = 4;

void check_every_prefix(std::size_t part) {
    std::vector<std::string> lines = sample_lines();
    std::stable_sort(
        lines.begin(), lines.end(), [](const std::string& a, const std::string& b) { return a.size() > b.size(); });
    for (std::size_t i = part; i < lines.size(); i += prefix_parts) {
        const std::string& line = lines[i];
        for (std::size_t n = 0; n <= line.size(); ++n) {
            parse_all_ways(std::string_view(line).substr(0, n));
        }
    }
}

}  // namespace

TEST_CASE("no exception on any prefix of a golden or doc line (part 1 of 4)") { check_every_prefix(0); }
TEST_CASE("no exception on any prefix of a golden or doc line (part 2 of 4)") { check_every_prefix(1); }
TEST_CASE("no exception on any prefix of a golden or doc line (part 3 of 4)") { check_every_prefix(2); }
TEST_CASE("no exception on any prefix of a golden or doc line (part 4 of 4)") { check_every_prefix(3); }

TEST_CASE("no exception on 10,000 random strings") {
    std::mt19937 rng(20261120);
    const std::string alphabet = R"({}[]:,"\ 0123456789.-+eEtrufalsn)"
                                 "\xc3\xa9\xff\x80";
    const std::vector<std::string> words{
        R"("type")",
        R"("id")",
        R"("generate")",
        R"("score")",
        R"("count")",
        R"("cancel")",
        R"("token")",
        R"("final")",
        R"("timings")",
        R"("parts")",
        R"("special")",
        R"("tokens")",
        R"("text")",
        R"("diag")",
        R"("error")",
        R"("config")",
        R"("top")",
        R"("\ud800")"};
    std::uniform_int_distribution<std::size_t> length(0, 256), pick(0, 1 << 20);
    for (int i = 0; i < 10000; ++i) {
        std::string s;
        const std::size_t n = length(rng);
        while (s.size() < n) {
            const std::size_t r = pick(rng);
            if (r % 2 == 0) {
                s += static_cast<char>(r >> 1);  // any byte
            } else if (r % 8 == 1) {
                s += words[(r >> 3) % words.size()];
            } else {
                s += alphabet[(r >> 1) % alphabet.size()];
            }
        }
        parse_all_ways(s);
    }
}

TEST_CASE("deeply nested JSON in an opaque body is a BadLine, not a crash") {
    const std::size_t depth = 100000;
    const std::string nested = std::string(depth, '[') + std::string(depth, ']');
    for (const std::string& line : {
             R"({"type":"diag","t":0,"x":)" + nested + "}",
             R"({"type":"final","id":"a","finish_reason":"stop","stats":{"x":)" + nested + "}}",
             R"({"type":"generate","id":"a","text":"","x":)" + nested + "}",
         }) {
        CAPTURE(line.substr(0, 40));
        parse_all_ways(line);
        for (const Mode mode : {Mode::tolerant, Mode::strict}) {
            const auto r = parse_event(line, mode);
            REQUIRE(std::holds_alternative<BadLine>(r));
            CHECK(std::get<BadLine>(r).field == "");
        }
    }
}

TEST_CASE("JSON nested 256 levels deep is parsed, 257 is a BadLine") {
    const auto diag = [](std::size_t depth) {  // the line's object is the first level
        return R"({"type":"diag","t":0,"x":)" + std::string(depth - 1, '[') + std::string(depth - 1, ']') + "}";
    };
    CHECK(std::holds_alternative<Event>(parse_event(diag(256))));
    CHECK(std::holds_alternative<BadLine>(parse_event(diag(257))));
}
