// SPDX-License-Identifier: Apache-2.0

// DeepSeek's ChatFormat beyond its template, parser, grammar and causes (007-QWEN4-35B/SEAMS/CHAT-FORMAT): its sampling
// defaults and the deepseek-recipe tool texts.

#include <doctest/doctest.h>

#include <optional>
#include <string>

#include "chat/deepseek/format.hpp"

// The suites stand outside the anonymous namespace: cppcheck 2.13 fails to parse a TEST_SUITE inside one.
TEST_SUITE("deepseek_format") {
    TEST_CASE("defaults: the server's built-in sampling values, no top_k") {
        const ttiom::chat::FormatDefaults& d = ttiom::chat::deepseek::format().defaults();
        CHECK(d.thinking.temperature == 1.0);
        CHECK(d.thinking.top_p == 0.95);
        CHECK(d.thinking.top_k == std::nullopt);
        CHECK(d.thinking.presence_penalty == 0.0);
        CHECK(d.chat.temperature == 1.0);
        CHECK(d.chat.top_p == 1.0);
        CHECK(d.chat.top_k == std::nullopt);
        CHECK(d.chat.presence_penalty == 0.0);
    }

    TEST_CASE("tool: a custom apply_patch gets deepseek-recipe's texts, every other tool stays as given") {
        using ttiom::chat::ordered_json;
        const auto& f = ttiom::chat::deepseek::format();
        const ordered_json patch{{"name", "apply_patch"}, {"parameters", {{"type", "object"}}}};
        const ordered_json custom = f.tool(patch, true);
        CHECK(custom.at("name") == "apply_patch");
        CHECK(custom.at("description").get<std::string>().starts_with("Use the `apply_patch` tool to edit files.\n"));
        CHECK(custom.at("parameters").at("additionalProperties") == false);
        CHECK(f.tool(patch, false) == patch);
        const ordered_json other{{"name", "shell"}, {"description", "d"}};
        CHECK(f.tool(other, true) == other);
    }
}
