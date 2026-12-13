// SPDX-License-Identifier: Apache-2.0

// The chat format's served model name and PartsBuilder's split on the special texts it is given.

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
    TEST_CASE("served_model is DeepSeek-V4.1-Flash") { CHECK(ttiom::chat::served_model == "deepseek-v4.1-flash"); }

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
