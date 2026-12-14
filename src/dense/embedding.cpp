// SPDX-License-Identifier: Apache-2.0

#include "dense/embedding.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/data_movement/concat/concat.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp>

namespace ttiom::dense {

EmbeddingTable::EmbeddingTable(const GgufSet& gguf) {
    const auto loc = gguf.find("token_embd.weight");
    if (!loc) {
        throw std::invalid_argument("embedding: missing token_embd.weight in GGUF");
    }
    const gguf::TensorInfo& t = *loc->info;
    if (t.type != gguf::Type::BF16 || t.ne.size() != 2) {
        throw std::invalid_argument("embedding: token_embd.weight is not a 2-D BF16 tensor");
    }
    const auto max_int = static_cast<std::uint64_t>(std::numeric_limits<int>::max());
    if (t.ne[0] == 0 || t.ne[1] == 0 || t.ne[0] > max_int || t.ne[1] > max_int) {
        throw std::invalid_argument("embedding: token_embd.weight has invalid dimensions");
    }
    width_ = static_cast<int>(t.ne[0]);
    vocab_ = static_cast<int>(t.ne[1]);
    if (t.size != static_cast<std::uint64_t>(vocab_) * row_bytes()) {
        throw std::invalid_argument("embedding: token_embd.weight has a payload of another size than its shape");
    }
    rows_ = gguf.read({.file = loc->shard, .offset = t.offset, .size = t.size}, buf_);
}

void EmbeddingTable::gather(std::span<const std::int32_t> tokens, std::span<std::byte> out) const {
    const std::size_t row = row_bytes();
    if (out.size() != tokens.size() * row) {
        throw std::out_of_range("embedding: the output holds another number of rows than the tokens");
    }
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const std::int32_t token = tokens[i];
        if (token < 0 || token >= vocab_) {
            throw std::out_of_range("embedding: token " + std::to_string(token) + " outside the table");
        }
        std::memcpy(out.data() + i * row, rows_.data() + static_cast<std::size_t>(token) * row, row);
    }
}

std::vector<E0Region> e0_regions(int prev_rows, int rows) {
    std::vector<E0Region> regions{{.first_row = 0, .rows = rows, .zero = false}};
    if (prev_rows > rows) {
        regions.push_back({.first_row = rows, .rows = prev_rows - rows, .zero = true});
    }
    return regions;
}

void expand_embedding(const ttnn::Tensor& embed_rows, ttnn::Tensor& streams) {
    const ttnn::Tensor x = ttnn::typecast(ttnn::tilize_with_zero_padding(embed_rows), ttnn::DataType::FLOAT32);
    ttnn::copy(ttnn::concat({x, x, x, x}, -1), streams);  // concat takes no output tensor
}

}  // namespace ttiom::dense
