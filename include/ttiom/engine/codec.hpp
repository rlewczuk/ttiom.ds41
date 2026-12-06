// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ttiom/tokenizer.hpp"

// Text to ids and ids to text pieces, as Tokenizer and Tokenizer::Decoder do.
namespace ttiom::engine {

// push returns the newly final text: complete UTF-8 characters, U+FFFD for bytes that can no longer form one, ""
// while a character is incomplete (at most 3 bytes held back); flush the rest, as U+FFFD. A special token renders
// as its text. push throws std::out_of_range on an id outside the vocabulary.
struct PieceDecoder {
    virtual ~PieceDecoder() = default;
    virtual std::string push(std::int32_t id) = 0;
    virtual std::string flush() = 0;
};

class Codec {  // const members thread-safe; a decoder must not outlive its codec
public:
    virtual ~Codec() = default;
    // Special texts become their ids; no BOS. std::invalid_argument on invalid UTF-8.
    virtual std::vector<std::int32_t> encode(std::string_view text) const = 0;
    // No special text is matched; no BOS. std::invalid_argument on invalid UTF-8.
    virtual std::vector<std::int32_t> encode_plain(std::string_view text) const = 0;
    // The id of the special token whose text is exactly `text`.
    virtual std::optional<std::int32_t> special(std::string_view text) const = 0;
    // std::out_of_range outside the vocabulary.
    virtual bool is_special(std::int32_t id) const = 0;
    // The bytes the id stands for (possibly partial UTF-8), a special token's text; std::out_of_range outside the
    // vocabulary.
    virtual std::string token_bytes(std::int32_t id) const = 0;
    virtual std::unique_ptr<PieceDecoder> decoder() const = 0;
    // The byte offset of plain `text` from which appending text can change its encoding (Tokenizer::join_start of
    // the codec's pre-tokenizer). std::invalid_argument on invalid UTF-8.
    virtual std::size_t join_start(std::string_view text) const = 0;
    virtual std::int32_t vocab() const = 0;  // ids 0 .. vocab − 1
    // How a `parts` prompt's plain strings are encoded (docs/ENGINE-JSONL.md § Prompts): true, each run of adjacent
    // strings as one text; false, each string alone (a tokenizer whose chat template encodes its segments apart).
    virtual bool joins_strings() const = 0;
};

// The fake Model's description (Model::fake_codec, docs/MODELS.md § 6.1): its ByteCodec's special tokens and the
// ids of the fake's logit rows. Byte b is id 3 + b, so the specials are exactly ids 0-2 and 259 .. vocab − 1.
struct FakeCodec {
    std::vector<std::pair<std::string, std::int32_t>> specials;  // text, id
    std::string pre;                                             // join_start's rule, a tokenizer.ggml.pre value
    bool joins_strings;                                          // Codec::joins_strings
    std::vector<std::int32_t> held_ids;                          // always −30
    std::vector<std::int32_t> markup_ids;                        // at fake.markup_logit when it is set
};

// FakeBackend's codec: id 3 + b is byte b, the description's specials the other ids; join_start and joins_strings
// as the description says.
class ByteCodec final : public Codec {
public:
    // std::invalid_argument unless the specials' ids are exactly 0-2 and 259 .. vocab − 1 and their texts are
    // unique, non-empty and none a prefix of another (encode takes the first that matches), and unless `pre` is a
    // known pre-tokenizer (naming the known ones).
    explicit ByteCodec(const FakeCodec& fake);
    std::vector<std::int32_t> encode(std::string_view text) const override;
    std::vector<std::int32_t> encode_plain(std::string_view text) const override;
    std::optional<std::int32_t> special(std::string_view text) const override;
    bool is_special(std::int32_t id) const override;
    std::string token_bytes(std::int32_t id) const override;
    std::unique_ptr<PieceDecoder> decoder() const override;
    std::size_t join_start(std::string_view text) const override;
    std::int32_t vocab() const override { return vocab_; }
    bool joins_strings() const override { return joins_strings_; }

private:
    std::vector<std::pair<std::string, std::int32_t>> specials_;
    std::int32_t vocab_;
    std::size_t (*join_start_)(std::string_view);
    bool joins_strings_;
};

class TokenizerCodec final : public Codec {
public:
    // joins_strings: the Model's run rule (Codec::joins_strings).
    TokenizerCodec(Tokenizer, bool joins_strings);
    const Tokenizer& tokenizer() const { return tokenizer_; }
    std::vector<std::int32_t> encode(std::string_view text) const override;
    std::vector<std::int32_t> encode_plain(std::string_view text) const override;
    std::optional<std::int32_t> special(std::string_view text) const override;  // an added token of either type
    bool is_special(std::int32_t id) const override;                            // Tokenizer::is_added
    std::string token_bytes(std::int32_t id) const override;                    // Tokenizer::token_bytes
    std::unique_ptr<PieceDecoder> decoder() const override;
    std::size_t join_start(std::string_view text) const override;  // Tokenizer::join_start
    std::int32_t vocab() const override;                           // Tokenizer::vocab_size
    bool joins_strings() const override { return joins_strings_; }

private:
    Tokenizer tokenizer_;
    bool joins_strings_;
};

}  // namespace ttiom::engine
