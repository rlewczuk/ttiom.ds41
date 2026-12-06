// SPDX-License-Identifier: Apache-2.0

// The cases of test/chat/qwen4/*_oracle.py load through cases.hpp in the shapes RENDER, PARSER and GRAMMAR test
// against: their counts, no special text in client text, and the encoding cases' segments over their parts.

#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <variant>
#include <vector>

#include "cases.hpp"
#include "chat/case_json.hpp"

namespace {

using namespace ttiom::chat;
namespace qwen4 = ttiom::test::chat::qwen4;

// Every string of the JSON value, keys included, that holds a special text.
void specials_in(const ordered_json& j, std::vector<std::string>& found) {
    if (j.is_string()) {
        if (qwen4::holds_special(j.get_ref<const std::string&>())) {
            found.push_back(j.get<std::string>());
        }
    } else if (j.is_object()) {
        for (const auto& [k, v] : j.items()) {
            if (qwen4::holds_special(k)) {
                found.push_back(k);
            }
            specials_in(v, found);
        }
    } else if (j.is_array()) {
        for (const auto& v : j) {
            specials_in(v, found);
        }
    }
}

// The client-text fields of each line of a case file.
std::vector<std::string> client_specials(const std::string& file, const std::vector<std::string>& fields) {
    std::vector<std::string> found;
    for (const std::string& line : ttiom::test::chat::read_lines(TTIOM_SOURCE_DIR "/test/data/chat/qwen4/" + file)) {
        const auto j = ordered_json::parse(line);
        for (const std::string& f : fields) {
            specials_in(j.at(f), found);
        }
    }
    return found;
}

}  // namespace

TEST_SUITE("qwen4_cases") {
    TEST_CASE("split and holds_special use Qwen's special texts") {
        CHECK(qwen4::specials().size() == 16);
        CHECK(qwen4::holds_special("a<|endoftext|>"));
        CHECK(!qwen4::holds_special("<tools></tools> <function=f>"));
        const ttiom::protocol::Parts expected{
            {ttiom::protocol::Special{"<|im_start|>"},
             std::string("user\n"),
             ttiom::protocol::Special{"</tool_call>"},
             ttiom::protocol::Special{"<|audio_pad|>"},
             std::string("x")}};
        CHECK(qwen4::split("<|im_start|>user\n</tool_call><|audio_pad|>x") == expected);
    }

    TEST_CASE("the encoding cases load, their segments cover their parts") {
        const auto cases = qwen4::encoding_cases();
        int rendered = 0, refused = 0;
        for (const auto& c : cases) {
            CAPTURE(c.name);
            if (c.error) {
                ++refused;
                CHECK(c.parts.parts.empty());
                CHECK(c.segments.empty());
                CHECK(!c.ids);
                continue;
            }
            ++rendered;
            CHECK(c.ids);
            std::int64_t at = 0;
            for (const auto& s : c.segments) {
                CAPTURE(s.tag);
                CHECK(s.begin == at);
                CHECK(s.end >= s.begin);
                if (!s.special) {
                    CHECK(s.end - s.begin <= 1);
                }
                CHECK(s.message >= -1);
                CHECK(s.message < static_cast<int>(c.chat.messages.size()));
                at = s.end;
            }
            CHECK(at == static_cast<std::int64_t>(c.parts.parts.size()));
            for (const auto& p : c.parts.parts) {
                if (const auto* special = std::get_if<ttiom::protocol::Special>(&p)) {
                    CHECK(
                        std::find(qwen4::specials().begin(), qwen4::specials().end(), special->name) !=
                        qwen4::specials().end());
                } else {
                    CHECK(!qwen4::holds_special(std::get<std::string>(p)));
                }
            }
        }
        CHECK(rendered >= 30);
        CHECK(refused >= 4);
        CHECK(client_specials("encoding_cases.jsonl", {"case"}).empty());
    }

    TEST_CASE("the parser cases load") {
        const auto cases = qwen4::parser_cases();
        CHECK(cases.size() >= 20);
        int invokes = 0;
        for (const auto& c : cases) {
            CAPTURE(c.name);
            CHECK(!c.completion.empty());
            if (c.start.kind == Start::Kind::invoke) {
                ++invokes;
                CHECK(!c.start.tool.empty());
            }
        }
        CHECK(invokes > 0);
        CHECK(client_specials("parser_cases.jsonl", {"tools", "expected"}).empty());
    }

    TEST_CASE("the grammar cases load") {
        int accepted = 0, refused = 0;
        for (const auto& c : qwen4::grammar_cases()) {
            ++(c.accept ? accepted : refused);
        }
        CHECK(accepted >= 16);
        CHECK(refused >= 15);
        CHECK(client_specials("grammar_cases.jsonl", {"constraint"}).empty());
    }
}
