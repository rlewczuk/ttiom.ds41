// SPDX-License-Identifier: Apache-2.0

// The cases of test/chat/qwen4/grammar_oracle.py (test/data/chat/qwen4/grammar_cases.jsonl): encoding_qwen4.py's
// renders of assistant turns, each accepted by its constraint's grammar item by item, and edits of them refused.

#include <doctest/doctest.h>

#include <sstream>
#include <string>

#include "cases.hpp"
#include "chat/case_json.hpp"
#include "grammar_check.hpp"

namespace qwen4 = ttiom::test::chat::qwen4;

TEST_SUITE("qwen4_output_grammar_oracle") {
    TEST_CASE("encoding_qwen4.py's renders are accepted, their edits refused") {
        int accepted = 0, refused = 0;
        for (const qwen4::GrammarCase& c : qwen4::grammar_cases()) {
            CAPTURE(c.name);
            const std::string why = qwen4::refusal(qwen4::matcher_for(c.constraint), c.output);
            if (c.accept) {
                CHECK(why == "");
                ++accepted;
            } else {
                CHECK(why != "");
                ++refused;
            }
        }
        // Every line was checked: the counts of the raw lines, read apart from the loader.
        std::istringstream in(
            ttiom::test::chat::read_file(TTIOM_SOURCE_DIR "/test/data/chat/qwen4/grammar_cases.jsonl"));
        int accept_lines = 0, refuse_lines = 0;
        for (std::string line; std::getline(in, line);) {
            accept_lines += line.find("\"accept\": true") != std::string::npos ? 1 : 0;
            refuse_lines += line.find("\"accept\": false") != std::string::npos ? 1 : 0;
        }
        CHECK(accepted == accept_lines);
        CHECK(refused == refuse_lines);
        CHECK(accepted >= 19);
        CHECK(refused >= 20);
    }
}
