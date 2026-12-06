// SPDX-License-Identifier: Apache-2.0

#include "ttiom/engine/codec.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "tokenizer/bpe.hpp"
#include "tokenizer/unicode.h"
#include "tokenizer/utf8.hpp"

namespace ttiom::engine {

namespace {

constexpr std::int32_t byte_offset = 3;
constexpr std::int32_t first_template_id = byte_offset + 256;

bool is_byte_id(std::int32_t id) { return id >= byte_offset && id < first_template_id; }

// The same steps as Tokenizer::Decoder: append the token's bytes, emit what is final.
class BytePieceDecoder final : public PieceDecoder {
public:
    explicit BytePieceDecoder(ByteCodec codec) : codec_(std::move(codec)) {}  // a copy: ten short texts

    std::string push(std::int32_t id) override {
        pending_ += codec_.token_bytes(id);
        std::string out;
        pending_.erase(0, tokenizer_detail::append_lossy_utf8(pending_, out, false));
        return out;
    }

    std::string flush() override {
        std::string out;
        tokenizer_detail::append_lossy_utf8(pending_, out, true);
        pending_.clear();
        return out;
    }

private:
    ByteCodec codec_;
    std::string pending_;
};

class TokenizerPieceDecoder final : public PieceDecoder {
public:
    explicit TokenizerPieceDecoder(const Tokenizer& tokenizer) : decoder_(tokenizer) {}
    std::string push(std::int32_t id) override { return decoder_.push(id); }
    std::string flush() override { return decoder_.flush(); }

private:
    Tokenizer::Decoder decoder_;
};

}  // namespace

ByteCodec::ByteCodec(const FakeCodec& fake) : specials_(fake.specials), joins_strings_(fake.joins_strings) {
    const auto fail = [](const std::string& why) { throw std::invalid_argument("ByteCodec: " + why); };
    const tokenizer_detail::PreTokenizer* pre = tokenizer_detail::find_pre_tokenizer(fake.pre);
    if (pre == nullptr) {
        fail("unknown pre-tokenizer \"" + fake.pre + "\" (known: " + tokenizer_detail::pre_tokenizer_names() + ")");
    }
    join_start_ = pre->join_start;
    // With every id in range and none twice, the count fixes the set: exactly 0-2 and 259 .. vocab − 1.
    if (specials_.size() < byte_offset) {
        fail("fewer than the three specials 0-2");
    }
    vocab_ = first_template_id + static_cast<std::int32_t>(specials_.size()) - byte_offset;
    std::vector<bool> seen(static_cast<std::size_t>(vocab_), false);
    for (const auto& [text, id] : specials_) {
        if (id < 0 || id >= vocab_ || is_byte_id(id)) {
            fail("special id " + std::to_string(id) + " is not one of 0-2 and 259 .. vocab - 1");
        }
        if (seen[static_cast<std::size_t>(id)]) {
            fail("special id " + std::to_string(id) + " given twice");
        }
        seen[static_cast<std::size_t>(id)] = true;
        if (text.empty()) {
            fail("special " + std::to_string(id) + " has empty text");
        }
        for (const auto& [other, other_id] : specials_) {
            if (other_id != id && other == text) {
                fail("specials " + std::to_string(id) + " and " + std::to_string(other_id) + " have the same text");
            }
            if (other_id != id && other.starts_with(text)) {
                fail("special text of " + std::to_string(id) + " is a prefix of " + std::to_string(other_id) + "'s");
            }
        }
    }
}

std::vector<std::int32_t> ByteCodec::encode(std::string_view text) const {
    tokenizer_detail::check_utf8(text, "ByteCodec::encode");
    std::vector<std::int32_t> ids;
    for (std::size_t i = 0; i < text.size();) {
        bool special = false;
        for (const auto& [s, id] : specials_) {
            if (text.substr(i).starts_with(s)) {
                ids.push_back(id);
                i += s.size();
                special = true;
                break;
            }
        }
        if (!special) {
            ids.push_back(byte_offset + static_cast<unsigned char>(text[i]));
            ++i;
        }
    }
    return ids;
}

std::vector<std::int32_t> ByteCodec::encode_plain(std::string_view text) const {
    tokenizer_detail::check_utf8(text, "ByteCodec::encode_plain");
    std::vector<std::int32_t> ids;
    ids.reserve(text.size());
    for (const char c : text) {
        ids.push_back(byte_offset + static_cast<unsigned char>(c));
    }
    return ids;
}

std::optional<std::int32_t> ByteCodec::special(std::string_view text) const {
    for (const auto& [s, id] : specials_) {
        if (s == text) {
            return id;
        }
    }
    return std::nullopt;
}

bool ByteCodec::is_special(std::int32_t id) const {
    if (id < 0 || id >= vocab_) {
        throw std::out_of_range("ByteCodec: token ID " + std::to_string(id) + " is outside the vocabulary");
    }
    return !is_byte_id(id);
}

std::string ByteCodec::token_bytes(std::int32_t id) const {
    if (!is_special(id)) {
        return std::string(1, static_cast<char>(id - byte_offset));
    }
    for (const auto& [s, special_id] : specials_) {
        if (special_id == id) {
            return s;
        }
    }
    throw std::logic_error("ByteCodec: no special text for id " + std::to_string(id));  // the constructor's checks
}

std::unique_ptr<PieceDecoder> ByteCodec::decoder() const { return std::make_unique<BytePieceDecoder>(*this); }

std::size_t ByteCodec::join_start(std::string_view text) const { return join_start_(text); }

TokenizerCodec::TokenizerCodec(Tokenizer tokenizer, bool joins_strings) :
    tokenizer_(std::move(tokenizer)), joins_strings_(joins_strings) {}

std::vector<std::int32_t> TokenizerCodec::encode(std::string_view text) const { return tokenizer_.encode(text); }

std::vector<std::int32_t> TokenizerCodec::encode_plain(std::string_view text) const {
    return tokenizer_.encode_plain(text);
}

std::optional<std::int32_t> TokenizerCodec::special(std::string_view text) const {
    const auto id = tokenizer_.find(text);
    return id && tokenizer_.is_added(*id) ? id : std::nullopt;
}

bool TokenizerCodec::is_special(std::int32_t id) const { return tokenizer_.is_added(id); }

std::string TokenizerCodec::token_bytes(std::int32_t id) const { return tokenizer_.token_bytes(id); }

std::unique_ptr<PieceDecoder> TokenizerCodec::decoder() const {
    return std::make_unique<TokenizerPieceDecoder>(tokenizer_);
}

std::size_t TokenizerCodec::join_start(std::string_view text) const { return tokenizer_.join_start(text); }

std::int32_t TokenizerCodec::vocab() const { return static_cast<std::int32_t>(tokenizer_.vocab_size()); }

}  // namespace ttiom::engine
