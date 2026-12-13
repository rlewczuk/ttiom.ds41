// SPDX-License-Identifier: Apache-2.0

// Every encoding case's render, encoded as the engine encodes a parts prompt with Qwen's codec on the shipped
// tokenizer (qwen4_tokenizer_fixture), gives exactly the vendored encoder's ids (encoding_oracle.py's `ids`).

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

#include "cases.hpp"
#include "chat/qwen4/format.hpp"
#include "engine/prompt_check.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/tokenizer.hpp"

TEST_SUITE("qwen4_ids") {
    TEST_CASE("every encoding case's render tokenizes to the encoder's ids") {
        const ttiom::gguf::Reader header(std::filesystem::path(TTIOM_QWEN4_TOKENIZER_GGUF));
        const auto codec = std::make_unique<ttiom::engine::TokenizerCodec>(ttiom::Tokenizer(header), false);
        ttiom::engine::ModelInfo info{};
        info.vocab = codec->vocab();
        int checked = 0;
        for (const auto& c : ttiom::test::chat::qwen4::encoding_cases()) {
            if (c.error) {
                continue;
            }
            CAPTURE(c.name);
            REQUIRE_MESSAGE(c.ids, "a rendered case without ids: rewrite the cases with --write");
            const auto check =
                ttiom::engine::detail::check_prompt(ttiom::chat::qwen4::render(c.chat).prompt, *codec, info, 1 << 20);
            REQUIRE_MESSAGE(!check.rejection, (check.rejection ? check.rejection->message : ""));
            const std::vector<std::int32_t>& want = *c.ids;
            std::size_t first = 0;
            while (first < check.ids.size() && first < want.size() && check.ids[first] == want[first]) {
                ++first;
            }
            CAPTURE(first);
            CHECK(check.ids.size() == want.size());
            CHECK(first == want.size());
            ++checked;
        }
        CHECK(checked > 0);
    }
}
