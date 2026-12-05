// SPDX-License-Identifier: Apache-2.0

// The JoyAI splitter against HF's pre_tokenize_str (cases.jsonl): every case's
// pieces and the codepoint sweep; Qwen4's splitter against hand cases from
// tiktoken; join_start of both, the safe bound of a join.

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "cases.hpp"
#include "tiny_gguf.hpp"
#include "tokenizer/unicode.h"
#include "ttiom/tokenizer.hpp"

namespace {

using ttiom::test::tokenizer::cases;
using ttiom::test::tokenizer::escape;
using ttiom::tokenizer_detail::split_joyai;
using ttiom::tokenizer_detail::split_qwen4;

std::string show(const std::vector<std::size_t>& v) {
    std::ostringstream out;
    out << '[';
    for (std::size_t i = 0; i < v.size(); ++i) {
        out << (i ? "," : "") << v[i];
    }
    out << ']';
    return out.str();
}

// The codepoint length of each piece of `text` cut at the byte lengths `bytes`.
std::vector<std::size_t> codepoint_lengths(const std::string& text, const std::vector<std::size_t>& bytes) {
    std::vector<std::size_t> out;
    std::size_t start = 0;
    for (const std::size_t n : bytes) {
        std::size_t count = 0;
        for (std::size_t i = start; i < start + n; ++i) {
            count += (static_cast<unsigned char>(text[i]) & 0xc0) != 0x80 ? 1 : 0;
        }
        out.push_back(count);
        start += n;
    }
    return out;
}

using Split = std::vector<std::size_t> (*)(std::string_view);

// The piece boundaries of `text` (byte offsets, 0 and the end included) up to `limit`.
std::set<std::size_t> boundaries(const std::string& text, std::size_t limit, Split split = split_joyai) {
    std::set<std::size_t> out{0};
    std::size_t at = 0;
    for (const std::size_t n : split(text)) {
        at += n;
        if (at <= limit) {
            out.insert(at);
        }
    }
    return out;
}

// Over every text of up to 4 codepoints of `alphabet` and every suffix of up to 2: the texts whose pieces before
// join_start, or the boundary at it, change when the suffix is appended (the first 20 are reported).
template <class JoinStart>
int append_failures(const std::vector<std::string>& alphabet, Split split, JoinStart join_start) {
    std::vector<std::string> texts{""}, suffixes;
    for (std::size_t from = 0, length = 1; length <= 4; ++length) {
        const std::size_t to = texts.size();
        for (std::size_t i = from; i < to; ++i) {
            for (const std::string& c : alphabet) {
                texts.push_back(texts[i] + c);
                if (length <= 2) {
                    suffixes.push_back(texts.back());
                }
            }
        }
        from = to;
    }
    int failed = 0;
    for (const std::string& t : texts) {
        const std::size_t s = join_start(t);
        const std::set<std::size_t> before = boundaries(t, s, split);
        REQUIRE(before.contains(s));
        for (const std::string& x : suffixes) {
            if (boundaries(t + x, s, split) != before && failed++ < 20) {
                FAIL_CHECK('"' << escape(t) << "\" + \"" << escape(x) << "\": join_start " << s);
            }
        }
    }
    return failed;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("split: every case's pieces equal HF's") {
        const auto& all = cases().encode;
        REQUIRE(all.size() > 6000);
        int failed = 0;
        for (const auto& c : all) {
            const auto got = split_joyai(c.text);
            if (got == c.pieces) {
                continue;
            }
            std::size_t i = 0;
            std::size_t offset = 0;
            while (i < got.size() && i < c.pieces.size() && got[i] == c.pieces[i]) {
                offset += got[i++];
            }
            FAIL_CHECK(
                c.name << ": piece " << i << " at byte " << offset << " is "
                       << (i < got.size() ? std::to_string(got[i]) : "missing") << " bytes, HF has "
                       << (i < c.pieces.size() ? std::to_string(c.pieces[i]) : "none") << ": \""
                       << escape(std::string_view(c.text).substr(offset), 40) << '"');
            if (++failed == 20) {
                break;
            }
        }
    }

    TEST_CASE("split: the codepoint sweep matches HF for every scalar value") {
        const auto& probes = cases().probes;
        const auto& ranges = cases().sweep;
        REQUIRE(probes.size() == 4);
        std::uint64_t covered = 0;
        int failed = 0;
        for (const auto& r : ranges) {
            covered += r.last - r.first + 1;
            for (std::uint32_t cpt = r.first; cpt <= r.last; ++cpt) {
                const std::string c = ttiom::tokenizer_detail::unicode_cpt_to_utf8(cpt);
                for (std::size_t p = 0; p < probes.size(); ++p) {
                    std::string text = probes[p].prefix;
                    for (int k = 0; k < probes[p].copies; ++k) {
                        text += c;
                    }
                    text += probes[p].suffix;
                    const auto got = codepoint_lengths(text, split_joyai(text));
                    if (got != r.lengths[p] && failed++ < 40) {
                        std::ostringstream where;
                        where << "U+" << std::hex << std::uppercase << cpt << " probe " << std::dec << p;
                        FAIL_CHECK(where.str() << ": " << show(got) << ", HF " << show(r.lengths[p]));
                    }
                }
            }
        }
        CHECK(failed == 0);
        CHECK(covered == 1'112'064);
    }

    TEST_CASE("split: invalid UTF-8 throws") {
        for (const std::string bad : {"\x80", "a\xc3", "\xc0\xaf", "\xed\xa0\x80", "\xf4\x90\x80\x80", "\xff"}) {
            CAPTURE(escape(bad));
            CHECK_THROWS_AS(split_joyai(bad), std::invalid_argument);
        }
    }

    TEST_CASE("split_qwen4: the pieces of tiktoken's pattern") {
        // Expected pieces from tiktoken 0.14.0 with Qwen4's pat_str (UTF-8 byte lengths).
        const std::vector<std::pair<std::string, std::vector<std::size_t>>> cases = {
            {"don't stop", {3, 2, 5}},
            {"DON'T", {3, 2}},
            {"we're WE'RE We'Re", {2, 3, 3, 3, 3, 3}},
            {"I'll I'LL", {1, 3, 2, 3}},
            {"a'Sa'ſa'LLa'Ve'D'M", {1, 2, 1, 3, 1, 3, 1, 3, 2, 2}},
            {"'s 'S 'ſ ’s", {2, 2, 1, 2, 2, 4, 1}},
            {"'sam", {2, 2}},
            {"'tis", {2, 2}},
            {"'ve've", {3, 3}},
            {"x'", {1, 1}},
            {"12345", {1, 1, 1, 1, 1}},
            {"x١٢٣ ²³ ①② １２", {1, 2, 2, 2, 1, 2, 2, 1, 3, 3, 1, 3, 3}},
            {".abc", {4}},
            {"..abc", {2, 3}},
            {"a.b (abc)", {1, 2, 2, 3, 1}},
            {"a\xcc\x81"
             "b",
             {4}},
            {" \xcc\x81"
             "a",
             {4}},
            {".\xcc\x81", {3}},
            {"7\xcc\x81", {1, 2}},
            {"\xcc\x81"
             "a",
             {3}},
            {"\xcc\x81", {2}},
            {"a\xf3\xa0\x82\x80"
             "b",
             {1, 5}},
            {"a\xf4\x8f\xbf\xbf b", {1, 4, 2}},
            {"a  b", {1, 1, 2}},
            {"a \n b", {1, 2, 2}},
            {"a\r\nb", {1, 2, 1}},
            {"a\t\tb", {1, 1, 2}},
            {"a  ", {1, 2}},
            {"x\xc2\xa0y", {1, 3}},
            {"\xc2\xa0\xc2\xa0y", {2, 3}},
            {"a\xe3\x80\x80"
             "b",
             {1, 4}},
            {"a\xe2\x80\xa8\xe2\x80\xa8"
             "b",
             {1, 3, 4}},
            {"a\xc2\x85"
             "b",
             {1, 3}},
            {"a\rb", {1, 1, 1}},
            {" +=", {3}},
            {"x \n", {1, 2}},
            {"a.\n\nb", {1, 3, 1}},
            {"x+\r\n\r\ny", {1, 5, 1}},
            {"\x01\x02"
             "a",
             {2, 1}},
            {"\n\na", {2, 1}},
        };
        for (const auto& [text, pieces] : cases) {
            CAPTURE(escape(text));
            CHECK(show(split_qwen4(text)) == show(pieces));
        }
        CHECK(split_qwen4("").empty());
        for (const std::string bad : {"\x80", "a\xc3", "\xed\xa0\x80"}) {
            CHECK_THROWS_AS(split_qwen4(bad), std::invalid_argument);
        }
    }

    TEST_CASE("qwen4_join_start: the start of the last pre-token, or of the trailing whitespace pieces") {
        using ttiom::tokenizer_detail::qwen4_join_start;
        CHECK(qwen4_join_start("") == 0);
        CHECK(qwen4_join_start("Read what it stores.") == 19);
        CHECK(qwen4_join_start("12345") == 4);  // single digits
        CHECK(qwen4_join_start("don't") == 3);  // "'t"
        CHECK(qwen4_join_start("x abc") == 1);
        CHECK(qwen4_join_start("word.\n\n") == 4);
        CHECK(qwen4_join_start("a\n ") == 1);
        CHECK(qwen4_join_start("a  ") == 1);
        CHECK(qwen4_join_start("a.\xcc\x81") == 1);         // ".\u0301": a mark after punctuation
        CHECK(qwen4_join_start("a\xc2\xa0\xc2\xa0") == 1);  // U+00A0 is \s
        CHECK_THROWS_AS(qwen4_join_start("a\xc3"), std::invalid_argument);
    }

    TEST_CASE("join_start: the start of the last pre-token, or of the trailing whitespace pieces") {
        const ttiom::Tokenizer tokenizer = ttiom::test::tokenizer::tiny_vocab().tokenizer();
        const auto join_start = [&](std::string_view text) { return tokenizer.join_start(text); };
        CHECK(join_start("") == 0);
        CHECK(join_start("Read what it stores.") == 19);  // the '.'
        CHECK(join_start(" stores.") == 7);
        CHECK(join_start("x abc") == 1);      // " abc"
        CHECK(join_start("word.\n\n") == 4);  // ".\n\n"
        CHECK(join_start("a\n ") == 1);       // "\n", " ": the "\n", not the space
        CHECK(join_start("12345") == 3);      // "123", "45"
        CHECK_THROWS_AS(join_start("a\xc3"), std::invalid_argument);
    }

    TEST_CASE("join_start: the last piece's start is not a safe bound after whitespace") {
        // "a\n " is "a", "\n", " "; with "\n" appended, "\n \n" is one piece.
        CHECK(boundaries("a\n ", 3).contains(2));
        CHECK_FALSE(boundaries("a\n \n", 4).contains(2));
    }

    TEST_CASE("join_start: appending any text keeps every piece before it and a boundary at it") {
        // A letter, a combining mark, a digit, a CJK char, punctuation, a symbol, a space, a tab, \n, \r and a
        // Cf char (U+200D): every class of the three Splits. Texts up to 4 codepoints, suffixes up to 2.
        const ttiom::Tokenizer tokenizer = ttiom::test::tokenizer::tiny_vocab().tokenizer();
        CHECK(
            append_failures(
                {"a", "\xcc\x81", "7", "\xe4\xb8\x80", ".", "+", " ", "\t", "\n", "\r", "\xe2\x80\x8d"},
                split_joyai,
                [&](std::string_view t) { return tokenizer.join_start(t); }) == 0);
    }

    TEST_CASE("qwen4_join_start: appending any text keeps every piece before it and a boundary at it") {
        // A letter, a combining mark, a digit, the contraction's ', s and ſ, punctuation, a symbol, a space, a tab,
        // \n, \r, U+00A0 and U+200D (no class): every alternative of Qwen's pattern. Texts up to 4 codepoints,
        // suffixes up to 2.
        CHECK(
            append_failures(
                {"a",
                 "\xcc\x81",
                 "7",
                 "'",
                 "s",
                 "\xc5\xbf",
                 ".",
                 "+",
                 " ",
                 "\t",
                 "\n",
                 "\r",
                 "\xc2\xa0",
                 "\xe2\x80\x8d"},
                split_qwen4,
                ttiom::tokenizer_detail::qwen4_join_start) == 0);
    }
}
