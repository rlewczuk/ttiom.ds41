// SPDX-License-Identifier: Apache-2.0

// Throughput micro-benchmark for block_mxfp4 -> Coded Form conversion of one full
// DeepSeek-V4.1-Flash Routed Expert (gate [2304, 5120], up [2304, 5120], down [5120, 2304],
// 18,800,640 B total). Built executable, not registered as a ctest.

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "cache/mxfp4_coded.hpp"
#include "host/cpu_features.hpp"
#include "ttiom/loader/io.hpp"

using namespace ttiom::cache::detail;

namespace {

std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

void fill_mxfp4(std::span<std::byte> dst, std::uint64_t seed) {
    const std::size_t blocks = dst.size() / kMxfp4BlockBytes;
    std::uint64_t state = seed;
    for (std::size_t b = 0; b < blocks; ++b) {
        std::byte* blk = dst.data() + b * kMxfp4BlockBytes;
        blk[0] = static_cast<std::byte>(kMinValidScale + (splitmix64(state) % (kMaxValidScale - kMinValidScale + 1)));
        const std::uint64_t w0 = splitmix64(state);
        const std::uint64_t w1 = splitmix64(state);
        for (std::size_t j = 0; j < 8; ++j) {
            blk[1 + j] = static_cast<std::byte>((w0 >> (8U * j)) & 0xFFU);
            blk[9 + j] = static_cast<std::byte>((w1 >> (8U * j)) & 0xFFU);
        }
    }
}

template <typename Fn>
double bench_ms(Fn&& fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) {
        fn();
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        fn();
    }
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(iters);
}

}  // namespace

int main() {
    constexpr std::size_t kHidden = 5120;
    constexpr std::size_t kInter = 2304;
    constexpr std::size_t kMatBytes = kInter * (kHidden / kMxfp4BlockElems) * kMxfp4BlockBytes;  // 6,266,880 B
    constexpr std::size_t kExpertBytes = 3 * kMatBytes;                                          // 18,800,640 B

    ttiom::io::AlignedBuffer gate_in(kMatBytes), up_in(kMatBytes), down_in(kMatBytes);
    ttiom::io::AlignedBuffer gate_s(kMatBytes), up_s(kMatBytes), down_s(kMatBytes);
    ttiom::io::AlignedBuffer gate_a(kMatBytes), up_a(kMatBytes), down_a(kMatBytes);

    fill_mxfp4(gate_in.span().first(kMatBytes), 1);
    fill_mxfp4(up_in.span().first(kMatBytes), 2);
    fill_mxfp4(down_in.span().first(kMatBytes), 3);

    auto run_scalar = [&] {
        if (mxfp4_strips_to_coded_scalar(gate_in.span().first(kMatBytes), gate_s.span().first(kMatBytes), kHidden) ||
            mxfp4_strips_to_coded_scalar(up_in.span().first(kMatBytes), up_s.span().first(kMatBytes), kHidden) ||
            mxfp4_strips_to_coded_scalar(down_in.span().first(kMatBytes), down_s.span().first(kMatBytes), kInter)) {
            std::fprintf(stderr, "scalar conversion unexpectedly reported scale error\n");
            std::exit(1);
        }
    };

    const double scalar_ms = bench_ms(run_scalar, 2, 10);
    const double scalar_gbs = (static_cast<double>(kExpertBytes) / 1e9) / (scalar_ms / 1e3);
    std::printf("scalar: %.3f ms/expert  (%.2f GB/s input, %zu B)\n", scalar_ms, scalar_gbs, kExpertBytes);

    const auto f = ttiom::host::detail::cpu_features();
    if (!f.avx512f || !f.avx512bw || !f.avx512vl) {
        std::printf("avx512: skipped (CPU lacks AVX-512 F/BW/VL)\n");
        return 0;
    }

    auto run_avx512 = [&] {
        if (mxfp4_strips_to_coded_avx512(gate_in.span().first(kMatBytes), gate_a.span().first(kMatBytes), kHidden) ||
            mxfp4_strips_to_coded_avx512(up_in.span().first(kMatBytes), up_a.span().first(kMatBytes), kHidden) ||
            mxfp4_strips_to_coded_avx512(down_in.span().first(kMatBytes), down_a.span().first(kMatBytes), kInter)) {
            std::fprintf(stderr, "avx512 conversion unexpectedly reported scale error\n");
            std::exit(1);
        }
    };

    const double avx_ms = bench_ms(run_avx512, 5, 50);
    const double avx_gbs = (static_cast<double>(kExpertBytes) / 1e9) / (avx_ms / 1e3);
    std::printf("avx512: %.3f ms/expert  (%.2f GB/s input, %.2fx speedup)\n", avx_ms, avx_gbs, scalar_ms / avx_ms);

    const auto eq = [](std::span<const std::byte> a, std::span<const std::byte> b) {
        return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin());
    };
    if (!eq(gate_s.span().first(kMatBytes), gate_a.span().first(kMatBytes)) ||
        !eq(up_s.span().first(kMatBytes), up_a.span().first(kMatBytes)) ||
        !eq(down_s.span().first(kMatBytes), down_a.span().first(kMatBytes))) {
        std::fprintf(stderr, "ERROR: avx512 output differs from scalar!\n");
        return 1;
    }
    std::printf("verify: bitwise identical across all %zu bytes\n", kExpertBytes);
    return 0;
}
