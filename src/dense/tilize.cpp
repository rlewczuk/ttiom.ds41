// SPDX-License-Identifier: Apache-2.0

#include "dense/tilize.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

#include "dense/tensor_helpers.hpp"

namespace ttiom::dense {

namespace {

constexpr std::size_t kParallelThresholdBytes = std::size_t{4} << 20;
constexpr std::uint32_t kMaxWorkers = 8;

constexpr std::uint32_t ceil_tiles(std::uint32_t n) { return (n + kTileDim - 1U) / kTileDim; }

template <typename Fn>
void parallel_tile_rows(std::uint32_t rt, std::size_t out_bytes, Fn&& fn) {
    if (out_bytes < kParallelThresholdBytes || rt < 4U) {
        fn(0U, rt);
        return;
    }
    const std::uint32_t hw = std::max(1U, std::thread::hardware_concurrency());
    const std::uint32_t workers = std::min({rt, kMaxWorkers, hw});
    if (workers <= 1U) {
        fn(0U, rt);
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve(workers - 1U);
    const auto row_begin = [&](std::uint32_t w) { return (rt * w) / workers; };
    for (std::uint32_t w = 1U; w < workers; ++w) {
        threads.emplace_back([&, b = row_begin(w), e = row_begin(w + 1U)] { fn(b, e); });
    }
    fn(row_begin(0U), row_begin(1U));
    for (std::thread& t : threads) {
        t.join();
    }
}

template <typename SrcT, typename DstT, typename Convert>
void tilize_nk_impl(
    std::span<const std::byte> src, std::uint32_t R, std::uint32_t C, std::vector<std::byte>& out, Convert convert) {
    if (R == 0U || C == 0U) {
        throw std::invalid_argument("tilize_nk: dimensions must be non-zero");
    }
    const std::size_t expected = std::size_t{R} * C * sizeof(SrcT);
    if (src.size() != expected) {
        throw std::invalid_argument("tilize_nk: source byte size does not match R * C");
    }
    const std::uint32_t rt = ceil_tiles(R);
    const std::uint32_t ct = ceil_tiles(C);
    const std::size_t tile_bytes = std::size_t{kTileDim} * kTileDim * sizeof(DstT);
    const std::size_t face_bytes = std::size_t{kFaceDim} * kFaceDim * sizeof(DstT);
    const std::size_t out_bytes = std::size_t{rt} * ct * tile_bytes;
    out.resize(out_bytes);

    const std::byte* src_base = src.data();
    std::byte* dst_base = out.data();

    parallel_tile_rows(rt, out_bytes, [&](std::uint32_t tr_begin, std::uint32_t tr_end) {
        for (std::uint32_t tr = tr_begin; tr < tr_end; ++tr) {
            for (std::uint32_t tc = 0U; tc < ct; ++tc) {
                std::byte* tile_dst = dst_base + (((std::size_t{tr} * ct) + tc) * tile_bytes);
                for (std::uint32_t fy = 0U; fy < 2U; ++fy) {
                    const std::uint32_t r0 = (tr * kTileDim) + (fy * kFaceDim);
                    for (std::uint32_t fx = 0U; fx < 2U; ++fx) {
                        const std::uint32_t c0 = (tc * kTileDim) + (fx * kFaceDim);
                        const std::uint32_t f = (2U * fy) + fx;
                        std::byte* face_dst = tile_dst + (std::size_t{f} * face_bytes);
                        if (r0 >= R || c0 >= C) {
                            std::memset(face_dst, 0, face_bytes);
                            continue;
                        }
                        const std::uint32_t rmax = std::min(kFaceDim, R - r0);
                        const std::uint32_t cmax = std::min(kFaceDim, C - c0);
                        DstT face[kFaceDim][kFaceDim]{};
                        for (std::uint32_t fr = 0U; fr < rmax; ++fr) {
                            const std::byte* row_src = src_base + ((((std::size_t{r0 + fr} * C) + c0)) * sizeof(SrcT));
                            if constexpr (std::is_same_v<SrcT, DstT>) {
                                std::memcpy(face[fr], row_src, std::size_t{cmax} * sizeof(DstT));
                            } else {
                                SrcT tmp[kFaceDim];
                                std::memcpy(tmp, row_src, std::size_t{cmax} * sizeof(SrcT));
                                for (std::uint32_t fc = 0U; fc < cmax; ++fc) {
                                    face[fr][fc] = convert(tmp[fc]);
                                }
                            }
                        }
                        std::memcpy(face_dst, face, face_bytes);
                    }
                }
            }
        }
    });
}

template <typename T>
void tilize_kn_into(
    std::span<const std::byte> src,
    std::uint32_t K,
    std::uint32_t valid_n,
    std::uint32_t padded_n,
    std::span<std::byte> out) {
    if (K == 0U || padded_n == 0U || valid_n > padded_n) {
        throw std::invalid_argument("tilize_kn: invalid dimensions");
    }
    const std::size_t expected = std::size_t{valid_n} * K * sizeof(T);
    if (src.size() != expected) {
        throw std::invalid_argument("tilize_kn: source byte size does not match valid_n * K");
    }
    const std::uint32_t rt = ceil_tiles(K);
    const std::uint32_t ct = ceil_tiles(padded_n);
    const std::size_t tile_bytes = std::size_t{kTileDim} * kTileDim * sizeof(T);
    const std::size_t face_bytes = std::size_t{kFaceDim} * kFaceDim * sizeof(T);
    const std::size_t out_bytes = std::size_t{rt} * ct * tile_bytes;
    if (out.size() != out_bytes) {
        throw std::invalid_argument("tilize_kn: output buffer size mismatch");
    }

    const std::byte* src_base = src.data();
    std::byte* dst_base = out.data();

    parallel_tile_rows(rt, out_bytes, [&](std::uint32_t tr_begin, std::uint32_t tr_end) {
        for (std::uint32_t tr = tr_begin; tr < tr_end; ++tr) {
            for (std::uint32_t tc = 0U; tc < ct; ++tc) {
                std::byte* tile_dst = dst_base + (((std::size_t{tr} * ct) + tc) * tile_bytes);
                for (std::uint32_t fy = 0U; fy < 2U; ++fy) {
                    const std::uint32_t r0 = (tr * kTileDim) + (fy * kFaceDim);
                    for (std::uint32_t fx = 0U; fx < 2U; ++fx) {
                        const std::uint32_t c0 = (tc * kTileDim) + (fx * kFaceDim);
                        const std::uint32_t f = (2U * fy) + fx;
                        std::byte* face_dst = tile_dst + (std::size_t{f} * face_bytes);
                        if (r0 >= K || c0 >= valid_n) {
                            std::memset(face_dst, 0, face_bytes);
                            continue;
                        }
                        const std::uint32_t rmax = std::min(kFaceDim, K - r0);
                        const std::uint32_t cmax = std::min(kFaceDim, valid_n - c0);
                        T face[kFaceDim][kFaceDim]{};
                        for (std::uint32_t fc = 0U; fc < cmax; ++fc) {
                            const std::byte* col_src = src_base + ((((std::size_t{c0 + fc} * K) + r0)) * sizeof(T));
                            T tmp[kFaceDim];
                            std::memcpy(tmp, col_src, std::size_t{rmax} * sizeof(T));
                            for (std::uint32_t fr = 0U; fr < rmax; ++fr) {
                                face[fr][fc] = tmp[fr];
                            }
                        }
                        std::memcpy(face_dst, face, face_bytes);
                    }
                }
            }
        }
    });
}

}  // namespace

void tilize_nk_bf16(std::span<const std::byte> src, std::uint32_t R, std::uint32_t C, std::vector<std::byte>& out) {
    tilize_nk_impl<std::uint16_t, std::uint16_t>(src, R, C, out, [](std::uint16_t v) { return v; });
}

void tilize_nk_f32(std::span<const std::byte> src, std::uint32_t R, std::uint32_t C, std::vector<std::byte>& out) {
    tilize_nk_impl<float, float>(src, R, C, out, [](float v) { return v; });
}

void tilize_nk_f32_to_bf16(
    std::span<const std::byte> src, std::uint32_t R, std::uint32_t C, std::vector<std::byte>& out) {
    tilize_nk_impl<float, std::uint16_t>(src, R, C, out, to_bf16);
}

void tilize_kn_bf16(
    std::span<const std::byte> src,
    std::uint32_t K,
    std::uint32_t valid_n,
    std::uint32_t padded_n,
    std::vector<std::byte>& out) {
    const std::size_t out_bytes = std::size_t{ceil_tiles(K)} * ceil_tiles(padded_n) * kBf16TileBytes;
    out.resize(out_bytes);
    tilize_kn_into<std::uint16_t>(src, K, valid_n, padded_n, out);
}

void tilize_kn_f32(std::span<const std::byte> src, std::uint32_t K, std::uint32_t N, std::vector<std::byte>& out) {
    const std::size_t out_bytes = std::size_t{ceil_tiles(K)} * ceil_tiles(N) * kFp32TileBytes;
    out.resize(out_bytes);
    tilize_kn_into<float>(src, K, N, N, out);
}

void tilize_kn_f32_split_bf16(
    std::span<const std::byte> src,
    std::uint32_t K,
    std::uint32_t N,
    std::vector<std::byte>& hi_out,
    std::vector<std::byte>& lo_out) {
    std::vector<std::byte> tiled_f32;
    tilize_kn_f32(src, K, N, tiled_f32);
    const std::size_t elems = tiled_f32.size() / sizeof(float);
    std::vector<float> values(elems);
    std::memcpy(values.data(), tiled_f32.data(), tiled_f32.size());
    std::vector<std::uint16_t> hi(elems), lo(elems);
    split_bf16(values, hi, lo);
    const std::size_t half_bytes = elems * sizeof(std::uint16_t);
    hi_out.resize(half_bytes);
    lo_out.resize(half_bytes);
    std::memcpy(hi_out.data(), hi.data(), half_bytes);
    std::memcpy(lo_out.data(), lo.data(), half_bytes);
}

void tilize_wo_a_bf16(
    std::span<const std::byte> src,
    std::uint32_t K,
    std::uint32_t N,
    std::uint32_t o_groups,
    std::vector<std::byte>& out) {
    if (K == 0U || N == 0U || o_groups == 0U || N % o_groups != 0U) {
        throw std::invalid_argument("tilize_wo_a_bf16: o_groups must be positive and divide N");
    }
    const std::size_t expected = std::size_t{N} * K * sizeof(std::uint16_t);
    if (src.size() != expected) {
        throw std::invalid_argument("tilize_wo_a_bf16: source byte size does not match N * K");
    }
    const std::uint32_t ng = N / o_groups;
    const std::size_t group_src_bytes = std::size_t{ng} * K * sizeof(std::uint16_t);
    const std::size_t group_out_bytes = std::size_t{ceil_tiles(K)} * ceil_tiles(ng) * kBf16TileBytes;
    out.resize(std::size_t{o_groups} * group_out_bytes);
    for (std::uint32_t g = 0U; g < o_groups; ++g) {
        tilize_kn_into<std::uint16_t>(
            src.subspan(std::size_t{g} * group_src_bytes, group_src_bytes),
            K,
            ng,
            ng,
            std::span(out).subspan(std::size_t{g} * group_out_bytes, group_out_bytes));
    }
}

}  // namespace ttiom::dense
