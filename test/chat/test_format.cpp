// SPDX-License-Identifier: Apache-2.0

// The Model-free side of the chat format (007-QWEN4-35B/SEAMS/CHAT-FORMAT): format_for's table and PartsBuilder's
// split on the special texts it is given.

#include <doctest/doctest.h>

#include <string>
#include <string_view>
#include <vector>

#include "chat/parts.hpp"
#include "ttiom/chat/format.hpp"

namespace {

using ttiom::chat::detail::PartsBuilder;
using ttiom::protocol::Part;
using ttiom::protocol::Parts;
using ttiom::protocol::Special;

}  // namespace

// The suites stand outside the anonymous namespace: cppcheck 2.13 fails to parse a TEST_SUITE inside one.
TEST_SUITE("chat_format") {
    TEST_CASE("format_for: DeepSeek's served name has a format, an unknown name none") {
        const ttiom::chat::ChatFormat* f = ttiom::chat::format_for("deepseek-v4.1-flash");
        REQUIRE(f != nullptr);
        CHECK(f == ttiom::chat::format_for("deepseek-v4.1-flash"));
        CHECK(ttiom::chat::format_for("other-name") == nullptr);
        CHECK(ttiom::chat::format_for("") == nullptr);
    }

    TEST_CASE("format_for: Qwen's served name has its own format") {
        const ttiom::chat::ChatFormat* f = ttiom::chat::format_for("qwen4-35b-a3b");
        REQUIRE(f != nullptr);
        CHECK(f == ttiom::chat::format_for("qwen4-35b-a3b"));
        CHECK(f != ttiom::chat::format_for("deepseek-v4.1-flash"));
        CHECK(f->defaults().chat.presence_penalty == 1.5);  // Qwen's model card; DeepSeek's is 0
    }

    TEST_CASE("PartsBuilder splits template text on the specials it is given, the longest at a position") {
        const std::vector<std::string_view> specials{"<|a|>", "<|a|>x", "[S]"};
        PartsBuilder out(specials);
        out.tmpl("one<|a|>two<|a|>x[S]");
        out.plain("<|a|>client[S]");  // client text: never split
        out.tmpl("<|im_end|>");       // not one of the given specials: plain
        out.cut();
        out.plain("cut");
        CHECK(
            out.parts() ==
            Parts{std::vector<Part>{
                "one", Special{"<|a|>"}, "two", Special{"<|a|>x"}, Special{"[S]"}, "<|a|>client[S]<|im_end|>", "cut"}});
    }
}
