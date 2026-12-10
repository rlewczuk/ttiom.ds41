// SPDX-License-Identifier: Apache-2.0

#include "models/qwen4/kv_policy.hpp"

#include <stdexcept>
#include <string>

#include "models/qwen4/kv_layout.hpp"

namespace ttiom::models::qwen4 {

namespace {

namespace L = kv_layout;

std::int64_t groups_to(std::int64_t end) { return (end + L::kGroup - 1) / L::kGroup; }

void check_range(const char* what, std::int64_t first, std::int64_t end) {
    if (first < 0 || end < first || first % L::kGroup != 0) {
        throw std::invalid_argument(
            std::string("qwen4 ") + what + ": rows [" + std::to_string(first) + ", " + std::to_string(end) +
            ") are not a range from a multiple of 32");
    }
}

}  // namespace

Qwen4KvPolicy::Qwen4KvPolicy(std::uint32_t format) : format_(format) { L::check_format(format); }

std::int64_t Qwen4KvPolicy::row_align() const { return L::kGroup; }

std::size_t Qwen4KvPolicy::rows_bytes(std::int64_t first, std::int64_t end) const {
    check_range("rows_bytes", first, end);
    return L::rows_bytes(format_, first, end);
}

std::vector<std::byte> Qwen4KvPolicy::slice_rows(
    std::int64_t begin, std::int64_t end, std::int64_t first, std::span<const std::byte> rows) const {
    check_range("slice_rows", begin, end);
    check_range("slice_rows", first, end);
    if (first < begin || rows.size() != rows_bytes(begin, end)) {
        throw std::invalid_argument(
            "qwen4 slice_rows: rows [" + std::to_string(first) + ", " + std::to_string(end) + ") of [" +
            std::to_string(begin) + ", " + std::to_string(end) + ") in " + std::to_string(rows.size()) + " bytes");
    }
    const auto all = static_cast<std::size_t>(groups_to(end) - (begin / L::kGroup));
    const auto skip = static_cast<std::size_t>((first - begin) / L::kGroup);
    const std::size_t kv = L::kv_group_bytes(format_), pooled = L::pooled_row_bytes(format_);
    std::vector<std::byte> out;
    out.reserve(rows_bytes(first, end));
    const std::byte* p = rows.data();
    const auto take = [&](std::size_t unit, std::size_t count, std::size_t dropped) {
        out.insert(out.end(), p + (dropped * unit), p + (count * unit));
        p += count * unit;
    };
    for (int l = 0; l < L::kQsaLayers; ++l) {
        for (int part = 0; part < 2 * L::kKvHeads; ++part) {
            take(kv, all, skip);
        }
        const auto per = static_cast<std::size_t>(L::kPooledPerGroup);
        take(pooled, all * per, skip * per);
    }
    return out;
}

std::size_t Qwen4KvPolicy::point_bytes(std::int64_t R) const {
    if (R < 0) {
        throw std::invalid_argument("qwen4 point_bytes: R " + std::to_string(R) + " < 0");
    }
    return L::kPointBytes;
}

}  // namespace ttiom::models::qwen4
