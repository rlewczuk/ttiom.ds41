// SPDX-License-Identifier: Apache-2.0

// The cases of test/chat/deepseek/grammar_oracle.py (test/data/chat/deepseek/grammar_cases.jsonl): encoding.py's
// renders of assistant turns, each accepted by its constraint's grammar item by item, and edits of them refused.

#include <doctest/doctest.h>

#include <sstream>
#include <string>

#include "cases.hpp"
#include "grammar_check.hpp"
#include "ttiom/chat/output_constraint.hpp"

using namespace ttiom::chat;
using ttiom::test::chat::constraint_of;

TEST_SUITE("output_grammar_oracle") {
    TEST_CASE("encoding.py's renders are accepted, their edits refused") {
        std::istringstream in(
            ttiom::test::chat::read_file(TTIOM_SOURCE_DIR "/test/data/chat/deepseek/grammar_cases.jsonl"));
        int accepted = 0, refused = 0;
        for (std::string line; std::getline(in, line);) {
            const auto j = ordered_json::parse(line);
            const std::string name = j.at("name").get<std::string>();
            CAPTURE(name);
            const std::string why = ttiom::test::chat::refusal(
                ttiom::test::chat::matcher_for(constraint_of(j.at("constraint"))), j.at("output").get<std::string>());
            if (j.at("accept").get<bool>()) {
                CHECK(why == "");
                ++accepted;
            } else {
                CHECK(why != "");
                ++refused;
            }
        }
        CHECK(accepted >= 16);
        CHECK(refused >= 15);
    }
}
