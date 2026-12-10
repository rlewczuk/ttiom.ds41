// SPDX-License-Identifier: Apache-2.0

#include "models/qwen4/dense/kv_io.hpp"

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "models/qwen4/kv_layout.hpp"

namespace ttiom::models::qwen4 {

namespace {

namespace L = kv_layout;
using tt::tt_metal::BufferRegion;

std::size_t sz(std::int64_t v) { return static_cast<std::size_t>(v); }

tt::tt_metal::distributed::MeshCommandQueue& queue(const ttnn::Tensor& t) { return t.device()->mesh_command_queue(0); }

// Pages [first, first + n) of t, page `page` bytes, to or from host bytes at `at`.
struct Run {
    const ttnn::Tensor* t;
    std::size_t first, n, page;
    std::byte* at;
};

void read(const std::vector<Run>& runs) {
    if (runs.empty()) {
        return;
    }
    auto& q = queue(*runs.front().t);
    for (const Run& r : runs) {
        if (r.n > 0) {
            ttnn::copy_to_host(q, *r.t, r.at, BufferRegion{r.first * r.page, r.n * r.page}, false);
        }
    }
    tt::tt_metal::distributed::Finish(q);
}

void write(const std::vector<Run>& runs) {
    if (runs.empty()) {
        return;
    }
    auto& q = queue(*runs.front().t);
    for (const Run& r : runs) {
        if (r.n > 0) {
            ttnn::copy_to_device(
                q, r.at, const_cast<ttnn::Tensor&>(*r.t), BufferRegion{r.first * r.page, r.n * r.page});
        }
    }
    tt::tt_metal::distributed::Finish(q);
}

void check_tensor(
    const char* part,
    const ttnn::Tensor& t,
    ttnn::DataType dtype,
    std::size_t page,
    std::size_t pages,
    bool at_least = false) {
    const auto& b = *t.buffer();
    const bool pages_ok = at_least ? b.num_pages() >= pages : b.num_pages() == pages;
    if (t.dtype() != dtype || b.page_size() != page || !pages_ok) {
        throw std::logic_error(
            std::string("qwen4 KvIo: the ") + part + " tensor has " + std::to_string(b.num_pages()) + " pages of " +
            std::to_string(b.page_size()) + " B, not " + std::to_string(pages) + " of " + std::to_string(page) +
            " B in the layout's dtype (kv_layout.hpp)");
    }
}

std::vector<int> gdn_layers() {
    std::vector<int> v;
    for (int l = 0; l < L::kLayers; ++l) {
        if (!L::is_qsa(l)) {
            v.push_back(l);
        }
    }
    return v;
}

// One QSA layer's share of a rows payload [g0, g1) and where its pooled keys' tile rows are.
struct LayerRows {
    std::int64_t g0, g1;        // the set's groups
    std::size_t kv, row, tile;  // a head's group, a pooled row, a tile page
    std::int64_t tr0, tr1;      // the pooled keys' covering tile rows (absolute)
    std::int64_t r0, a0;        // the first pooled row, set-relative and absolute
    std::size_t layer_bytes() const {
        const auto n = sz(g1 - g0);
        return (n * 2 * L::kKvHeads * kv) + (n * sz(L::kPooledPerGroup) * row);
    }
};

LayerRows layer_rows(std::uint32_t format, std::int64_t S, int s, std::int64_t first, std::int64_t end) {
    LayerRows lr{};
    lr.g0 = first / L::kGroup;
    lr.g1 = (end + L::kGroup - 1) / L::kGroup;
    lr.kv = L::kv_group_bytes(format);
    lr.row = L::pooled_row_bytes(format);
    lr.tile = L::tile_bytes(format);
    lr.r0 = lr.g0 * L::kPooledPerGroup;
    lr.a0 = (std::int64_t{s} * S / L::kPool) + lr.r0;  // S a multiple of 128: a set starts on a tile row
    const std::int64_t a1 = (std::int64_t{s} * S / L::kPool) + (lr.g1 * L::kPooledPerGroup);
    lr.tr0 = lr.a0 / 32;
    lr.tr1 = (a1 + 31) / 32;
    return lr;
}

// The K/V runs of QSA layer i: K head 0, K head 1, V head 0, V head 1.
void kv_runs(std::vector<Run>& runs, const QsaState& qsa, int i, int s, const LayerRows& lr, std::byte* at) {
    const std::int64_t S = qsa.S();
    const std::size_t n = sz(lr.g1 - lr.g0) * sz(L::kGroupTiles);
    for (int part = 0; part < 2 * L::kKvHeads; ++part) {
        const ttnn::Tensor& t = part < L::kKvHeads ? qsa.k(i) : qsa.v(i);
        const std::int64_t head = part % L::kKvHeads;
        const auto first = sz((((2 * std::int64_t{s}) + head) * (S / L::kGroup) + lr.g0) * L::kGroupTiles);
        runs.push_back({&t, first, n, lr.tile, at});
        at += n * lr.tile;
    }
}

// Each pooled row's 4 slices between the payload (`rows`, row r0 first) and the staged tile rows from tr0.
template <bool ToPayload>
void move_slices(std::uint32_t format, const LayerRows& lr, std::byte* rows, std::byte* staged) {
    const std::int64_t n = (lr.g1 - lr.g0) * L::kPooledPerGroup;
    for (std::int64_t r = 0; r < n; ++r) {
        const std::int64_t a = lr.a0 + r;
        const std::int64_t j = a % 32;
        std::byte* dst = rows + (sz(r) * lr.row);
        for (std::int64_t c = 0; c < L::kPooledTiles; ++c) {
            std::byte* tile = staged + (sz((((a / 32) - lr.tr0) * L::kPooledTiles) + c) * lr.tile);
            for (const L::Run& run : L::slice_runs(format, j)) {
                if constexpr (ToPayload) {
                    std::memcpy(dst, tile + run.at, run.bytes);
                } else {
                    std::memcpy(tile + run.at, dst, run.bytes);
                }
                dst += run.bytes;
            }
        }
    }
}

}  // namespace

KvIo::KvIo(GdnState& gdn, EngramHistory& engram, QsaState& qsa) :
    gdn_(&gdn), engram_(&engram), qsa_(&qsa), sets_(qsa.sets()), format_(qsa.format().format) {
    if (gdn.sets() != sets_ || engram.sets() != sets_) {
        throw std::logic_error(
            "qwen4 KvIo: the parts' sets differ: GDN " + std::to_string(gdn.sets()) + ", Engram " +
            std::to_string(engram.sets()) + ", QSA " + std::to_string(sets_));
    }
    try {
        L::check_format(format_);
    } catch (const std::invalid_argument& e) {
        throw std::logic_error(std::string("qwen4 KvIo: the QSA part's ") + e.what());
    }
    const auto n = sz(sets_);
    const auto f32 = ttnn::DataType::FLOAT32;
    for (const int l : gdn_layers()) {
        check_tensor("GDN recurrent", gdn.recurrent(l), f32, L::kRecurrentPageBytes, n * L::kRecurrentPages);
        check_tensor("GDN conv", gdn.conv(l), f32, L::kConvRowBytes, n * L::kConvRows);
    }
    check_tensor("Engram history", engram.tensor(), f32, L::kEngramRowBytes, n * L::kEngramRows);
    const auto S = qsa.S();
    if (S % (L::kPool * 32) != 0 || S < qsa.context_length()) {
        throw std::logic_error(
            "qwen4 KvIo: the QSA part's S " + std::to_string(S) + " is not a multiple of 128 at least C " +
            std::to_string(qsa.context_length()) + " (a set's pooled keys must start on a tile row)");
    }
    const ttnn::DataType kv = format_ == L::kBfp8 ? ttnn::DataType::BFLOAT8_B : ttnn::DataType::BFLOAT16;
    const std::size_t tile = L::tile_bytes(format_);
    for (int i = 0; i < L::kQsaLayers; ++i) {
        const std::size_t kv_pages = n * L::kKvHeads * sz(S / L::kGroup) * sz(L::kGroupTiles);
        check_tensor("QSA K", qsa.k(i), kv, tile, kv_pages);
        check_tensor("QSA V", qsa.v(i), kv, tile, kv_pages);
        check_tensor("QSA pooled", qsa.pooled(i), kv, tile, n * sz(S / L::kPool / 32) * sz(L::kPooledTiles), true);
        check_tensor("QSA tail", qsa.tail(i), f32, L::kTailRowBytes, n * L::kTailRows);
    }
}

std::size_t KvIo::rows_bytes(std::int64_t first, std::int64_t end) const { return L::rows_bytes(format_, first, end); }

void KvIo::check_rows(int s, std::int64_t first, std::int64_t end, std::size_t bytes, const char* what) const {
    if (s < 0 || s >= sets_) {
        throw std::invalid_argument(
            std::string("qwen4 ") + what + ": Session " + std::to_string(s) + " outside [0, " + std::to_string(sets_) +
            ")");
    }
    if (first < 0 || first % L::kGroup != 0 || end < first || end > context_length()) {
        throw std::invalid_argument(
            std::string("qwen4 ") + what + ": rows [" + std::to_string(first) + ", " + std::to_string(end) +
            ") are not a range from a multiple of 32 within [0, " + std::to_string(context_length()) + "]");
    }
    if (bytes != rows_bytes(first, end)) {
        throw std::invalid_argument(
            std::string("qwen4 ") + what + ": a buffer of " + std::to_string(bytes) + " B, not " +
            std::to_string(rows_bytes(first, end)) + " B");
    }
}

void KvIo::check_point(int s, std::size_t bytes, const char* what) const {
    if (s < 0 || s >= sets_) {
        throw std::invalid_argument(
            std::string("qwen4 ") + what + ": Session " + std::to_string(s) + " outside [0, " + std::to_string(sets_) +
            ")");
    }
    if (bytes != L::kPointBytes) {
        throw std::invalid_argument(
            std::string("qwen4 ") + what + ": a point of " + std::to_string(bytes) + " B, not " +
            std::to_string(L::kPointBytes) + " B");
    }
}

void KvIo::read_rows(int s, std::int64_t first, std::int64_t end, std::span<std::byte> out) const {
    check_rows(s, first, end, out.size(), "read_rows");
    const LayerRows lr = layer_rows(format_, qsa_->S(), s, first, end);
    if (lr.g1 == lr.g0) {
        return;
    }
    std::vector<std::byte> staged(sz(lr.tr1 - lr.tr0) * sz(L::kPooledTiles) * lr.tile * L::kQsaLayers);
    const std::size_t per_layer_staged = staged.size() / L::kQsaLayers;
    std::vector<Run> runs;
    std::byte* at = out.data();
    for (int i = 0; i < L::kQsaLayers; ++i) {
        kv_runs(runs, *qsa_, i, s, lr, at);
        runs.push_back(
            {&qsa_->pooled(i),
             sz(lr.tr0 * L::kPooledTiles),
             sz(lr.tr1 - lr.tr0) * sz(L::kPooledTiles),
             lr.tile,
             staged.data() + (sz(i) * per_layer_staged)});
        at += lr.layer_bytes();
    }
    read(runs);
    const std::size_t kv_bytes = sz(lr.g1 - lr.g0) * 2 * L::kKvHeads * lr.kv;
    for (int i = 0; i < L::kQsaLayers; ++i) {
        move_slices<true>(
            format_,
            lr,
            out.data() + (sz(i) * lr.layer_bytes()) + kv_bytes,
            staged.data() + (sz(i) * per_layer_staged));
    }
}

void KvIo::write_rows(int s, std::int64_t first, std::int64_t end, std::span<const std::byte> in) {
    check_rows(s, first, end, in.size(), "write_rows");
    const LayerRows lr = layer_rows(format_, qsa_->S(), s, first, end);
    if (lr.g1 == lr.g0) {
        return;
    }
    const std::size_t row_pages = sz(L::kPooledTiles), tiles = sz(lr.tr1 - lr.tr0) * row_pages;
    const std::size_t per_layer_staged = tiles * lr.tile;
    std::vector<std::byte> staged(per_layer_staged * L::kQsaLayers);
    // The partial head and tail tile rows hold rows outside the payload: read them first.
    std::vector<Run> partial;
    const bool head = lr.a0 % 32 != 0;
    const bool tail = (lr.a0 + ((lr.g1 - lr.g0) * L::kPooledPerGroup)) % 32 != 0 && (!head || lr.tr1 - lr.tr0 > 1);
    for (int i = 0; i < L::kQsaLayers; ++i) {
        std::byte* base = staged.data() + (sz(i) * per_layer_staged);
        if (head) {
            partial.push_back({&qsa_->pooled(i), sz(lr.tr0) * row_pages, row_pages, lr.tile, base});
        }
        if (tail) {
            partial.push_back(
                {&qsa_->pooled(i),
                 sz(lr.tr1 - 1) * row_pages,
                 row_pages,
                 lr.tile,
                 base + ((tiles - row_pages) * lr.tile)});
        }
    }
    read(partial);
    auto* bytes = const_cast<std::byte*>(in.data());  // the runs only read it
    const std::size_t kv_bytes = sz(lr.g1 - lr.g0) * 2 * L::kKvHeads * lr.kv;
    std::vector<Run> runs;
    for (int i = 0; i < L::kQsaLayers; ++i) {
        std::byte* layer = bytes + (sz(i) * lr.layer_bytes());
        std::byte* base = staged.data() + (sz(i) * per_layer_staged);
        kv_runs(runs, *qsa_, i, s, lr, layer);
        move_slices<false>(format_, lr, layer + kv_bytes, base);
        runs.push_back({&qsa_->pooled(i), sz(lr.tr0) * row_pages, tiles, lr.tile, base});
    }
    write(runs);
}

namespace {

std::vector<Run> point_runs(GdnState& gdn, EngramHistory& engram, QsaState& qsa, int s, std::byte* at) {
    std::vector<Run> runs;
    const auto u = sz(s);
    const std::vector<int> layers = gdn_layers();
    for (const int l : layers) {
        runs.push_back({&gdn.recurrent(l), u * L::kRecurrentPages, L::kRecurrentPages, L::kRecurrentPageBytes, at});
        at += L::kRecurrentBytes;
    }
    for (const int l : layers) {
        runs.push_back({&gdn.conv(l), u * L::kConvRows, L::kConvRows, L::kConvRowBytes, at});
        at += L::kConvBytes;
    }
    runs.push_back({&engram.tensor(), sz(EngramHistory::first_row(s)), L::kEngramRows, L::kEngramRowBytes, at});
    at += L::kEngramBytes;
    for (int i = 0; i < L::kQsaLayers; ++i) {
        runs.push_back({&qsa.tail(i), u * L::kTailRows, L::kTailRows, L::kTailRowBytes, at});
        at += L::kTailBytes;
    }
    return runs;
}

}  // namespace

void KvIo::read_point(int s, std::span<std::byte> out) const {
    check_point(s, out.size(), "read_point");
    read(point_runs(*gdn_, *engram_, *qsa_, s, out.data()));
}

void KvIo::write_point(int s, std::span<const std::byte> in) {
    check_point(s, in.size(), "restore");
    write(point_runs(*gdn_, *engram_, *qsa_, s, const_cast<std::byte*>(in.data())));
}

}  // namespace ttiom::models::qwen4
