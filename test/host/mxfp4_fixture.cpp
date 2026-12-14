// SPDX-License-Identifier: Apache-2.0

#include "mxfp4_fixture.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

#include "coded.hpp"
#include "ggml/ref_mxfp4.h"
#include "host/mxfp4_kernels.hpp"
#include "synthetic.hpp"
#include "ttiom/host/quant_registry.hpp"

namespace ttiom::test::host {

namespace devexp = ttiom::test::devexp;
namespace mx = ttiom::host::detail::mxfp4;

namespace {

constexpr std::array<float, 16> kE2m1 = {
    0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F, -0.0F, -0.5F, -1.0F, -1.5F, -2.0F, -3.0F, -4.0F, -6.0F};

float e8m0_to_float(std::uint8_t e) { return e == 0 ? 0.0F : std::ldexp(1.0F, static_cast<int>(e) - 127); }

std::size_t coded_matrix_bytes(int n, int k) {
    return static_cast<std::size_t>(n) * static_cast<std::size_t>(k) * 17 / 32;
}
std::size_t coded_matrix_stride(int n, int k) { return (coded_matrix_bytes(n, k) + 4095) / 4096 * 4096; }
std::size_t coded_record_bytes(int dim, int inter) {
    return (2 * coded_matrix_stride(inter, dim)) + coded_matrix_bytes(inter, dim);
}

std::vector<std::byte> make_random_block_mxfp4(int n, int k, std::uint64_t seed) {
    Rng rng(seed);
    const std::size_t row_bytes = static_cast<std::size_t>(k / 32) * 17;
    std::vector<std::byte> buf(static_cast<std::size_t>(n) * row_bytes);
    for (int r = 0; r < n; ++r) {
        for (int b = 0; b < k / 32; ++b) {
            auto* blk = reinterpret_cast<std::uint8_t*>(
                buf.data() + static_cast<std::size_t>(r) * row_bytes + static_cast<std::size_t>(b) * 17);
            blk[0] = static_cast<std::uint8_t>(117 + rng.below(11));
            for (int j = 0; j < 16; ++j) {
                blk[1 + j] = static_cast<std::uint8_t>(rng.below(256));
            }
        }
    }
    return buf;
}

float bf16r(float v) {
    std::uint32_t b = 0;
    std::memcpy(&b, &v, 4);
    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000U;
    std::memcpy(&v, &b, 4);
    return v;
}

double fp16_value(std::uint16_t h) {
    const int ex = (h >> 10) & 31, mant = h & 1023;
    const double v = ex == 0 ? std::ldexp(mant, -24) : std::ldexp(1024 + mant, ex - 25);
    return (h & 0x8000) != 0 ? -v : v;
}

template <class F>
void on_threads(int n, F&& f) {
    std::atomic<int> next{0};
    std::vector<std::thread> threads;
    threads.reserve(16);
    for (int t = 0; t < 16; ++t) {
        threads.emplace_back([&] {
            for (int i; (i = next.fetch_add(1)) < n;) {
                f(i);
            }
        });
    }
    for (auto& t : threads) {
        t.join();
    }
}

}  // namespace

devexp::Matrix decode_block_mxfp4(std::span<const std::byte> mat, int N, int K) {
    const std::size_t row_bytes = static_cast<std::size_t>(K / 32) * 17;
    if (mat.size() < static_cast<std::size_t>(N) * row_bytes) {
        throw std::invalid_argument("decode_block_mxfp4: buffer too short");
    }
    auto data = std::make_shared<std::vector<float>>(static_cast<std::size_t>(N) * static_cast<std::size_t>(K));
    on_threads(N, [&](int r) {
        float* dst = data->data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(K);
        const std::byte* src = mat.data() + static_cast<std::size_t>(r) * row_bytes;
        for (int b = 0; b < K / 32; ++b) {
            const auto* blk = reinterpret_cast<const std::uint8_t*>(src + static_cast<std::size_t>(b) * 17);
            const float s = e8m0_to_float(blk[0]);
            for (int j = 0; j < 16; ++j) {
                const std::uint8_t byte = blk[1 + j];
                dst[32 * b + j] = kE2m1[byte & 0x0FU] * s;
                dst[32 * b + 16 + j] = kE2m1[byte >> 4U] * s;
            }
        }
    });
    return {std::move(data), N, K, 0};
}

const BlockMxfp4Records& BlockMxfp4Records::get() {
    static const BlockMxfp4Records records;
    return records;
}

BlockMxfp4Records::BlockMxfp4Records() : BlockMxfp4RecordSet(mxfp4_layers, mxfp4_experts, 5120, 2304) {}

BlockMxfp4RecordSet::BlockMxfp4RecordSet(int layers, int experts, int dim, int inter) :
    experts_per_layer_(experts),
    dim_(dim),
    inter_(inter),
    up_offset_(block_mxfp4_matrix_bytes(inter, dim)),
    down_offset_(2 * block_mxfp4_matrix_bytes(inter, dim)),
    record_bytes_(block_mxfp4_record_bytes(dim, inter)),
    slot_bytes_(block_mxfp4_slot_bytes(dim, inter)),
    records_(std::make_unique<AlignedBytes>(slot_bytes_ * static_cast<std::size_t>(layers * experts))),
    experts_(static_cast<std::size_t>(layers * experts)) {
    const int dims[3][2] = {{inter, dim}, {inter, dim}, {dim, inter}};
    const std::size_t offsets[3] = {0, up_offset_, down_offset_};
    std::vector<std::thread> threads;
    for (int l = 0; l < layers; ++l) {
        for (int m = 0; m < 3; ++m) {
            threads.emplace_back([this, l, m, &dims, &offsets] {
                const int N = dims[m][0], K = dims[m][1];
                const auto raw = make_random_block_mxfp4(N, K, 0x3F40000ULL + static_cast<std::uint64_t>(l * 3 + m));
                const devexp::Matrix w = decode_block_mxfp4(raw, N, K);
                const int rt = N / 32;
                const std::size_t tile_row_bytes = std::size_t{32} * static_cast<std::size_t>(K / 32) * 17;
                for (int e = 0; e < experts_per_layer_; ++e) {
                    const int by = 3 * e % rt;
                    auto* dst = const_cast<std::byte*>(record(l, e)) + offsets[m];
                    const std::size_t head = static_cast<std::size_t>(rt - by) * tile_row_bytes;
                    std::memcpy(dst, raw.data() + static_cast<std::size_t>(by) * tile_row_bytes, head);
                    std::memcpy(dst + head, raw.data(), static_cast<std::size_t>(by) * tile_row_bytes);
                    devexp::Expert& x =
                        experts_[static_cast<std::size_t>(l) * experts_per_layer_ + static_cast<std::size_t>(e)];
                    (m == 0 ? x.gate : m == 1 ? x.up : x.down) = w.shifted(32 * by);
                }
            });
        }
    }
    for (auto& t : threads) {
        t.join();
    }
}

const std::byte* BlockMxfp4RecordSet::record(int layer, int expert) const {
    return records_->data() + static_cast<std::size_t>(layer * experts_per_layer_ + expert) * slot_bytes_;
}

const devexp::Expert& BlockMxfp4RecordSet::expert(int layer, int e) const {
    return experts_.at(static_cast<std::size_t>(layer) * experts_per_layer_ + static_cast<std::size_t>(e));
}

const Mxfp4Records& Mxfp4Records::get() {
    static const Mxfp4Records records;
    return records;
}

Mxfp4Records::Mxfp4Records() : Mxfp4RecordSet(mxfp4_layers, mxfp4_experts, 5120, 2304) {}

Mxfp4RecordSet::Mxfp4RecordSet(int layers, int experts, int dim, int inter) :
    experts_per_layer_(experts),
    dim_(dim),
    inter_(inter),
    record_bytes_(coded_record_bytes(dim, inter)),
    records_(std::make_unique<AlignedBytes>(record_bytes_ * static_cast<std::size_t>(layers * experts))),
    experts_(static_cast<std::size_t>(layers * experts)) {
    const std::size_t matrix_bytes = coded_matrix_stride(inter, dim);
    const int dims[3][2] = {{inter, dim}, {inter, dim}, {dim, inter}};  // N, K of gate, up, down
    std::vector<std::thread> threads;
    for (int l = 0; l < layers; ++l) {
        for (int m = 0; m < 3; ++m) {
            threads.emplace_back([this, l, m, &dims, matrix_bytes] {
                const int N = dims[m][0], K = dims[m][1];
                const auto pages = devexp::make_coded_pages(N, K, 0x3F40000ULL + static_cast<std::uint64_t>(l * 3 + m));
                const devexp::Matrix w = devexp::decode_coded(pages, N, K);
                const int rt = N / 32;
                const std::size_t row_bytes = static_cast<std::size_t>(K / 64) * mx::page_bytes;  // one tile row
                for (int e = 0; e < experts_per_layer_; ++e) {
                    const int by = 3 * e % rt;
                    auto* dst = const_cast<std::byte*>(record(l, e)) + static_cast<std::size_t>(m) * matrix_bytes;
                    const std::size_t head = static_cast<std::size_t>(rt - by) * row_bytes;
                    std::memcpy(dst, pages.data() + static_cast<std::size_t>(by) * row_bytes, head);
                    std::memcpy(dst + head, pages.data(), static_cast<std::size_t>(by) * row_bytes);
                    devexp::Expert& x =
                        experts_[static_cast<std::size_t>(l) * experts_per_layer_ + static_cast<std::size_t>(e)];
                    (m == 0 ? x.gate : m == 1 ? x.up : x.down) = w.shifted(32 * by);
                }
            });
        }
    }
    for (auto& t : threads) {
        t.join();
    }
}

const std::byte* Mxfp4RecordSet::record(int layer, int expert) const {
    return records_->data() + static_cast<std::size_t>(layer * experts_per_layer_ + expert) * record_bytes_;
}

const devexp::Expert& Mxfp4RecordSet::expert(int layer, int e) const {
    return experts_.at(static_cast<std::size_t>(layer) * experts_per_layer_ + static_cast<std::size_t>(e));
}

std::vector<float> mxfp4_rows(int n_rows, int K, double scale, std::uint64_t seed) {
    Rng rng(seed);
    std::vector<float> x(static_cast<std::size_t>(n_rows) * K);
    for (std::size_t i = 0; i < x.size(); ++i) {
        const int b = static_cast<int>(i % static_cast<std::size_t>(K)) / 32;
        x[i] = bf16r(static_cast<float>(scale * rng.normal() * std::ldexp(1.0, b % 13 - 6)));
    }
    return x;
}

GgmlCheck raw_ggml_check(
    const std::byte* mat, const devexp::Matrix& w, std::span<const float> x, int n_rows, bool edge_only) {
    const int N = w.rows, K = w.cols, nb = K / 32;
    if (x.size() < static_cast<std::size_t>(n_rows) * K) {
        throw std::invalid_argument("raw_ggml_check: x too short");
    }
    const std::size_t row_bytes = static_cast<std::size_t>(nb) * 17;
    const std::size_t ab = mx::act_bytes(K);
    std::vector<std::byte> acts(ab * static_cast<std::size_t>(n_rows));
    std::vector<const void*> ap(static_cast<std::size_t>(n_rows));
    std::vector<float> y(static_cast<std::size_t>(n_rows) * N, std::nanf(""));
    std::vector<float*> yp(static_cast<std::size_t>(n_rows));
    for (int r = 0; r < n_rows; ++r) {
        ap[r] = acts.data() + ab * r;
        yp[r] = y.data() + static_cast<std::size_t>(r) * N;
    }
    on_threads(
        n_rows, [&](int r) { mx::quantize_row(x.data() + static_cast<std::size_t>(r) * K, K, acts.data() + ab * r); });
    std::vector<int> tile_rows;
    if (edge_only) {
        tile_rows = {0, N / 32 - 1};
        std::vector<float*> op(static_cast<std::size_t>(n_rows));
        for (const int tr : tile_rows) {
            for (int r = 0; r < n_rows; ++r) {
                op[r] = yp[r] + std::ptrdiff_t{32} * tr;
            }
            mx::block_matmul_rows(
                {mat, row_bytes, K, 32 * tr, 32 * tr + 32, n_rows, ap.data(), op.data(), false, nullptr});
        }
    } else {
        for (int tr = 0; tr < N / 32; ++tr) {
            tile_rows.push_back(tr);
        }
        mx::block_matmul_rows({mat, row_bytes, K, 0, N, n_rows, ap.data(), yp.data(), false, nullptr});
    }
    std::vector<int> outs;
    for (const int tr : tile_rows) {
        for (int i = 0; i < 32; ++i) {
            outs.push_back(32 * tr + i);
        }
    }
    std::vector<double> l1(outs.size() * nb);
    on_threads(static_cast<int>(outs.size()), [&](int o) {
        const float* wr = w.row(outs[o]);
        for (int b = 0; b < nb; ++b) {
            double s = 0;
            for (int j = 0; j < 32; ++j) {
                s += std::fabs(static_cast<double>(wr[32 * b + j]));
            }
            l1[static_cast<std::size_t>(o) * nb + b] = s;
        }
    });
    std::vector<double> worst(static_cast<std::size_t>(n_rows), 0.0);
    std::vector<long> over(static_cast<std::size_t>(n_rows), 0);
    on_threads(n_rows, [&](int r) {
        const float* xr = x.data() + static_cast<std::size_t>(r) * K;
        std::vector<std::uint8_t> q8(static_cast<std::size_t>(nb) * 34);
        quantize_row_q8_0_ref(xr, q8.data(), K);
        std::vector<float> a(static_cast<std::size_t>(K));
        mx::act_values(acts.data() + ab * r, K, a.data());
        std::vector<double> eps(static_cast<std::size_t>(nb));
        for (int b = 0; b < nb; ++b) {
            double e = 0, amax = 0;
            for (int j = 0; j < 32; ++j) {
                e = std::max(e, std::fabs(static_cast<double>(xr[32 * b + j]) - a[32 * b + j]));
                amax = std::max(amax, std::fabs(static_cast<double>(xr[32 * b + j])));
            }
            std::uint16_t dh = 0;
            std::memcpy(&dh, q8.data() + std::size_t{34} * b, 2);
            const auto d = static_cast<double>(static_cast<float>(amax) / 127.0F);
            eps[static_cast<std::size_t>(b)] = e + 0.5 * d + std::fabs(d - fp16_value(dh)) * 127;
        }
        for (std::size_t o = 0; o < outs.size(); ++o) {
            float yg = 0;
            ggml_vec_dot_mxfp4_q8_0_generic(
                K, &yg, 0, mat + static_cast<std::size_t>(outs[o]) * row_bytes, 0, q8.data(), 0, 1);
            const float* wr = w.row(outs[o]);
            double bound = 0, wx = 0;
            for (int k = 0; k < K; ++k) {
                wx += std::fabs(static_cast<double>(wr[k]) * xr[k]);
            }
            for (int b = 0; b < nb; ++b) {
                bound += eps[static_cast<std::size_t>(b)] * l1[o * nb + b];
            }
            bound += 2.0 * K * std::ldexp(1.0, -24) * wx;
            const double err = std::fabs(static_cast<double>(y[static_cast<std::size_t>(r) * N + outs[o]]) - yg);
            const double ratio = bound > 0 ? err / bound : (err == 0 ? 0 : 1e30);
            worst[static_cast<std::size_t>(r)] =
                std::max(worst[static_cast<std::size_t>(r)], std::isnan(ratio) ? 1e30 : ratio);
            over[static_cast<std::size_t>(r)] += ratio > 1 || std::isnan(ratio) ? 1 : 0;
        }
    });
    GgmlCheck c;
    for (int r = 0; r < n_rows; ++r) {
        c.worst = std::max(c.worst, worst[static_cast<std::size_t>(r)]);
        c.over += over[static_cast<std::size_t>(r)];
    }
    c.outputs = static_cast<long>(outs.size()) * n_rows;
    return c;
}

}  // namespace ttiom::test::host
