// SPDX-License-Identifier: Apache-2.0

// A Model's Engram hashing and stored row (docs/MODELS.md § 6.12): the shared machinery (Hasher, Lookup, RowReader,
// EngramStage) takes every size from these.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

#include <tt-metalium/bfloat16.hpp>

namespace ttiom::engram {

class RowFormat {  // a Model's stored Engram row; const, thread-safe
public:
    virtual ~RowFormat() = default;
    virtual std::string_view name() const = 0;  // the Engram File's row format name: DeepSeek "e4m3"
    virtual int values() const = 0;             // bf16 values per row: DeepSeek 256
    virtual std::size_t bytes() const = 0;      // stored bytes per row: DeepSeek 264
    // One stored row (bytes()) → values() bf16; spans of other sizes throw std::invalid_argument.
    virtual void dequantize(std::span<const std::byte> row, std::span<bfloat16> out) const = 0;
};

class HashPolicy {  // a Model's n-gram hashing; const, thread-safe, allocates nothing after construction
public:
    virtual ~HashPolicy() = default;
    virtual int history() const = 0;         // ids a Session keeps: DeepSeek 3
    virtual int layers() const = 0;          // Engram layers (tables), in EngramFile::layers()' order: DeepSeek 2
    virtual int columns() const = 0;         // row ids per token and Engram layer: DeepSeek 24
    virtual std::int32_t vocab() const = 0;  // ids 0 .. vocab − 1 hash: DeepSeek the token map's size
    // The row ids of `id` at Engram layer `layer` (0 .. layers() − 1) after `previous`: the Session's last ids,
    // oldest first, at most history() of them (fewer near the sequence start; the policy pads).
    virtual void rows(
        int layer, std::span<const std::int32_t> previous, std::int32_t id, std::span<std::uint32_t> out) const = 0;
    virtual const RowFormat& row_format() const = 0;
};

// E4M3fn values then one E8M0 scale per 32 → bf16 (value × scale in fp32, RNE; NaN codes and scale give NaN);
// out.size() a multiple of 32, row.size() = out.size() · 33 / 32, else std::invalid_argument.
void dequantize_e4m3(std::span<const std::byte> row, std::span<bfloat16> out);
// GGUF Q8_0 blocks, each an fp16 scale d then 32 int8 → bf16 (int8 × d in fp32, d exact, subnormals included; RNE);
// out.size() a multiple of 32, row.size() = out.size() · 34 / 32, else std::invalid_argument.
void dequantize_q8_0(std::span<const std::byte> row, std::span<bfloat16> out);

}  // namespace ttiom::engram
