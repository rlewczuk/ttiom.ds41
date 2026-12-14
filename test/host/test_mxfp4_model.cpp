// SPDX-License-Identifier: Apache-2.0

// GgufHostForm on the real portable MXFP4 GGUF ($TTIOM_MODEL): 24 expert records (layers 0, 19 and 39, experts
// 0, 48, ..., 336) read from the GGUF shards; the ggml check of each matrix at 1, 8 and 32 rows and the FFN rows
// against devexp's emulation. Nothing is written.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <span>
#include <thread>
#include <vector>

#include "act_quant.hpp"
#include "emulation.hpp"
#include "host_test.hpp"
#include "models/deepseek/model.hpp"
#include "mxfp4_fixture.hpp"
#include "test_paths.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/reader/reader.hpp"

using ttiom::FileRange;
using ttiom::GgufSet;
using ttiom::Matrix;
using ttiom::host::ColdPick;
using ttiom::host::ThreadPool;
namespace th = ttiom::test::host;
namespace devexp = ttiom::test::devexp;

namespace {

constexpr int kDim = 5120;
constexpr int kInter = 2304;
constexpr int kLayers[] = {0, 19, 39};
constexpr int kExperts = 8;  // 0, 48, ..., 336

const GgufSet& model_gguf() {
    static const GgufSet gs = [] {
        const auto p = ttiom::test::require_path("TTIOM_MODEL");
        if (!std::filesystem::exists(p)) {
            std::cerr << "skipped: no " << p.string() << "\n";
            std::exit(77);
        }
        return GgufSet(p);
    }();
    return gs;
}

}  // namespace

TEST_SUITE("mxfp4_model") {
    TEST_CASE("the MXFP4 kernel on real GGUF records: the ggml check at 1, 8 and 32 rows and the FFN rows") {
        const GgufSet& gs = model_gguf();
        const auto shape = ttiom::models::deepseek::moe_shape(gs);
        const auto form = ttiom::host::make_host_form(gs, shape, /*is_lossless_main=*/true);
        CHECK(form->copies_feed_promotions());
        ThreadPool pool(th::pool_options(16));
        const auto kernel = form->make_kernel(pool, 32);
        double worst = 0;
        double worst_l2 = 0;
        constexpr std::array<Matrix, 3> kMats = {Matrix::gate, Matrix::up, Matrix::down};
        for (const int layer : kLayers) {
            CAPTURE(layer);
            const std::uint64_t slot_sz = form->slot_bytes(layer, 0);
            std::vector<ttiom::io::AlignedBuffer> bufs;
            bufs.reserve(static_cast<std::size_t>(kExperts));
            for (int i = 0; i < kExperts; ++i) {
                bufs.emplace_back(slot_sz);
            }
            std::vector<std::array<FileRange, 3>> raw_slices(kExperts);
            std::vector<std::array<std::size_t, 3>> offsets(kExperts);
            for (int i = 0; i < kExperts; ++i) {
                CAPTURE(i);
                const int expert = 48 * i;
                const auto located = form->locate_slices(layer, expert);
                std::size_t off = 0;
                for (std::size_t m = 0; m < 3; ++m) {
                    const FileRange raw = gs.expert_slice(layer, kMats[m], expert);
                    REQUIRE(located[m].offset == raw.offset);
                    REQUIRE(located[m].size == raw.size);
                    REQUIRE(located[m].file == ttiom::reader::file_id(ttiom::reader::Pack::coded, raw.file));
                    raw_slices[static_cast<std::size_t>(i)][m] = raw;
                    offsets[static_cast<std::size_t>(i)][m] = off;
                    off += raw.size;
                }
            }
            std::vector<const std::byte*> rec(kExperts);
            std::vector<std::thread> threads;
            threads.reserve(static_cast<std::size_t>(kExperts));
            for (int i = 0; i < kExperts; ++i) {
                threads.emplace_back([&, i] {
                    const auto idx = static_cast<std::size_t>(i);
                    ttiom::io::AlignedBuffer tmp(4096);
                    std::byte* dst = bufs[idx].data();
                    for (std::size_t m = 0; m < 3; ++m) {
                        const auto bytes = gs.read(raw_slices[idx][m], tmp);
                        std::memcpy(dst + offsets[idx][m], bytes.data(), bytes.size());
                    }
                    rec[idx] = dst;
                });
            }
            for (auto& t : threads) {
                t.join();
            }
            std::vector<devexp::Expert> w(kExperts);
            for (int i = 0; i < kExperts; ++i) {
                const auto idx = static_cast<std::size_t>(i);
                const auto slice_span = [&](std::size_t m) {
                    return std::span<const std::byte>(rec[idx] + offsets[idx][m], raw_slices[idx][m].size);
                };
                w[idx] = {
                    th::decode_block_mxfp4(slice_span(0), kInter, kDim),
                    th::decode_block_mxfp4(slice_span(1), kInter, kDim),
                    th::decode_block_mxfp4(slice_span(2), kDim, kInter),
                };
            }
            for (int i = 0; i < kExperts; ++i) {
                CAPTURE(i);
                const ttiom::test::devexp::Matrix* mats[3] = {&w[i].gate, &w[i].up, &w[i].down};
                for (const int n : {1, 8, 32}) {
                    const auto x = th::mxfp4_rows(n, kDim, 1.0, 1000 + layer * 64 + i * 4 + n);
                    const auto h = th::mxfp4_rows(n, kInter, 0.5, 2000 + layer * 64 + i * 4 + n);
                    for (int m = 0; m < 3; ++m) {
                        CAPTURE(m);
                        const auto c = th::raw_ggml_check(
                            rec[static_cast<std::size_t>(i)] +
                                offsets[static_cast<std::size_t>(i)][static_cast<std::size_t>(m)],
                            *mats[m],
                            m == 2 ? h : x,
                            n,
                            false);
                        CHECK(c.over == 0);
                        worst = std::max(worst, c.worst);
                    }
                }
            }
            // FFN: 1 row with 6 of the 8 experts.
            const auto x = th::mxfp4_rows(1, kDim, 1.0, 3000 + layer);
            std::vector<ColdPick> picks;
            std::vector<devexp::Pick> emu;
            for (int i = 1; i < 7; ++i) {
                const float weight = 0.1F + 0.05F * static_cast<float>(i);
                picks.push_back({0, 48 * i, weight, 0, rec[static_cast<std::size_t>(i)], nullptr});
                emu.push_back({0, 48 * i, weight, &w[static_cast<std::size_t>(i)]});
            }
            const auto want =
                devexp::row_sums(1, emu, devexp::pick_outputs(devexp::act_quant_fp8(std::span<const float>(x)), emu));
            std::vector<float> y(kDim);
            kernel->start(layer, x, 1, picks, y, -1, {});
            kernel->wait();
            double num = 0, den = 0;
            for (int j = 0; j < kDim; ++j) {
                num += (static_cast<double>(y[j]) - want[j]) * (static_cast<double>(y[j]) - want[j]);
                den += static_cast<double>(want[j]) * want[j];
            }
            const double l2 = std::sqrt(num / den);
            CHECK(l2 <= 0.01);
            worst_l2 = std::max(worst_l2, l2);
        }
        std::printf("real records: ggml check worst err / bound %.4f; FFN row worst rel L2 %.5f\n", worst, worst_l2);
        CHECK(worst <= 1.0);
    }
}
