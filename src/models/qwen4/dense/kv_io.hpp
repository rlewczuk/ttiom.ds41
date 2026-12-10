// SPDX-License-Identifier: Apache-2.0

// Qwen's KV I/O (docs/MODELS.md § 6.6): a Session's rows and point as raw device bytes in kv_layout.hpp's layout,
// over the state parts GDN, ENGRAM and QSA own. Every copy is ttnn::copy_to_host / copy_to_device on CQ0 with
// BufferRegions of whole pages, ended by Finish; nothing is allocated on the device and no program is compiled.
// Step Thread only, between steps.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "models/qwen4/dense/engram_history.hpp"
#include "models/qwen4/dense/gdn_state.hpp"
#include "models/qwen4/dense/qsa_state.hpp"

namespace ttiom::models::qwen4 {

class KvIo {
public:
    // The open: the parts' sets agree, and each part's tensors (dtype, page size, pages per set) are
    // kv_layout.hpp's; std::logic_error naming the part otherwise.
    KvIo(GdnState&, EngramHistory&, QsaState&);

    int sets() const { return sets_; }
    std::int64_t context_length() const { return qsa_->context_length(); }
    std::uint32_t format() const { return format_; }
    std::size_t rows_bytes(std::int64_t first, std::int64_t end) const;

    // Rows [first, end) of set s, whole groups: std::invalid_argument before any copy for s outside [0, sets),
    // first % 32 ≠ 0, first < 0, end < first, end > context_length, or a buffer of other than rows_bytes.
    void read_rows(int s, std::int64_t first, std::int64_t end, std::span<std::byte> out) const;
    // Changes exactly the payload's groups of set s: the pooled keys' partial head and tail tile rows are read
    // first and written back merged.
    void write_rows(int s, std::int64_t first, std::int64_t end, std::span<const std::byte> in);
    // Set s's point (kv_layout::kPointBytes); std::invalid_argument for s outside the sets or another size.
    void read_point(int s, std::span<std::byte> out) const;
    void write_point(int s, std::span<const std::byte> in);

private:
    void check_rows(int s, std::int64_t first, std::int64_t end, std::size_t bytes, const char* what) const;
    void check_point(int s, std::size_t bytes, const char* what) const;

    GdnState* gdn_;
    EngramHistory* engram_;
    QsaState* qsa_;
    int sets_;
    std::uint32_t format_;
};

}  // namespace ttiom::models::qwen4
