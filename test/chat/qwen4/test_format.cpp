// SPDX-License-Identifier: Apache-2.0

// Qwen's sampling defaults and tool texts (007-QWEN4-35B/QWEN-CHAT-FORMAT/RENDER). The expected values are the model
// card's (Qwen4-35B-A3B README.md, thinking and non-thinking sampling) and generation_config.json.

#include <doctest/doctest.h>

#include <cstdint>
#include <optional>

#include "chat/qwen4/format.hpp"

// The suites stand outside the anonymous namespace: cppcheck 2.13 fails to parse a TEST_SUITE inside one.
TEST_SUITE("qwen4_format") {
    TEST_CASE("defaults: the model card's thinking and non-thinking sampling") {
        const ttiom::chat::FormatDefaults& d = ttiom::chat::qwen4::defaults();
        CHECK(d.thinking.temperature == 1.0);
        CHECK(d.thinking.top_p == 0.95);
        CHECK(d.thinking.top_k == std::optional<std::int32_t>(20));
        CHECK(d.thinking.presence_penalty == 0.0);
        CHECK(d.chat.temperature == 0.7);
        CHECK(d.chat.top_p == 0.8);
        CHECK(d.chat.top_k == std::optional<std::int32_t>(20));
        CHECK(d.chat.presence_penalty == 1.5);
    }

    TEST_CASE("tool: every tool stays as given, custom or not") {
        using ttiom::chat::ordered_json;
        const ordered_json f{{"name", "apply_patch"}, {"description", "d"}, {"parameters", {{"type", "object"}}}};
        CHECK(ttiom::chat::qwen4::tool(f, true) == f);
        CHECK(ttiom::chat::qwen4::tool(f, false) == f);
    }
}
