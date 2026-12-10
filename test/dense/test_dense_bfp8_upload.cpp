// SPDX-License-Identifier: Apache-2.0

// A bfp8_b Device Pack tensor (format code 2, 1,088-B tiles) uploaded by dense::upload_pack_tensor reads back as the
// converter's Python decode (ttiom.convert.tiles.from_bfp8), bit for bit: the device reads the bytes as the
// converter means them. On the loader fixtures' mini Qwen directory (test/loader/fixtures/qwen4.py). And ds::Linear
// takes a bfp8_b weight DRAM-sharded at a head chunk's width (Qwen's lm_head, GR/SKELETON's first step).

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/dram_sharded.hpp"
#include "dense/weights.hpp"
#include "device_fixture.hpp"
#include "loader_test.hpp"
#include "ttiom/loader/device_pack.hpp"

using ttiom::test::dense::device;
using ttiom::test::loader::fixture;
using ttiom::test::loader::record;

TEST_CASE("upload_pack_tensor: a bfp8_b tensor reads back as the converter's decode, bit for bit") {
    const nlohmann::json& q = record()["qwen4"];
    const nlohmann::json& b = q["bfp8"];
    const ttiom::DevicePack pack = ttiom::DevicePack::open(fixture(q["dir"].get<std::string>()) / "device-pack.gguf");
    const ttiom::PackTensor* t = pack.find(b["tensor"].get<std::string>());
    REQUIRE(t != nullptr);
    REQUIRE(t->format == ttiom::TensixFormat::bfp8_b);

    const auto rows = b["rows"].get<std::size_t>(), cols = b["cols"].get<std::size_t>();
    std::vector<float> want(rows * cols);
    std::ifstream f(fixture(b["decode"].get<std::string>()), std::ios::binary);
    REQUIRE(f.read(reinterpret_cast<char*>(want.data()), static_cast<std::streamsize>(want.size() * sizeof(float))));

    const ttnn::Tensor d = ttiom::dense::upload_pack_tensor(device(), pack, *t);
    CHECK(d.dtype() == ttnn::DataType::BFLOAT8_B);
    const std::vector<float> got = d.to_vector<float>();
    REQUIRE(got.size() == want.size());
    std::size_t differ = 0, first = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        std::uint32_t a = 0, w = 0;
        std::memcpy(&a, &got[i], 4);
        std::memcpy(&w, &want[i], 4);
        if (a != w && differ++ == 0) {
            first = i;
        }
    }
    CAPTURE(first);
    CAPTURE(got[first]);
    CAPTURE(want[first]);
    CHECK(differ == 0);
}

TEST_CASE("ds::Linear: a bfp8_b (5 chunks) and a bf16 (7 chunks) head chunk with an fp32 out match the host product") {
    // Qwen's lm_head (src/models/qwen4/dense/dram_sharded_table.hpp): [2,048, 248,320], 2 readers, fp32 out; bfp8_b
    // in 5 chunks, bf16 (the full-16-bit dense option) in 7. One chunk of each, at DeepSeek's head fidelity (HiFi4).
    // A format check: the real values are GR/HEAD's.
    namespace ds = ttiom::dense::ds;
    constexpr std::uint32_t kK = 2048, kVocab = 248320, kRows = 32;
    ttnn::MeshDevice& dev = device();
    for (const auto [dtype, chunks] :
         {std::pair{ttnn::DataType::BFLOAT8_B, 5U}, std::pair{ttnn::DataType::BFLOAT16, 7U}}) {
        CAPTURE(chunks);
        const ds::Plan p = ds::plan(kK, kVocab, 2, chunks, ds::device_facts(dev), ttnn::DataType::FLOAT32, dtype);
        const std::uint32_t n = p.chunk_tiles * 32;

        // w: ~N(0, 0.02²) from four uniforms of a 64-bit LCG each (Irwin-Hall); its ~100 M values took ~1 s from
        // std::normal_distribution (007-QWEN4-35B/QUICKCHECK-OPTIMIZE). Any spread checks the format.
        std::mt19937 rng(7);
        std::normal_distribution<float> normal(0.0F, 1.0F);
        std::vector<float> w(std::size_t{kK} * n);
        std::uint64_t z = 7;
        for (float& v : w) {
            float sum = 0.0F;
            for (int u = 0; u < 4; ++u) {
                z = (z * 6'364'136'223'846'793'005ULL) + 1'442'695'040'888'963'407ULL;
                sum += static_cast<float>(z >> 40) * 0x1.0p-24F;
            }
            v = 0.02F * 1.7320508F * (sum - 2.0F);
        }
        const auto tile_spec =
            [](ttnn::DataType dtype, const ttnn::Shape& shape, const tt::tt_metal::MemoryConfig& mc) {
                return tt::tt_metal::TensorSpec(
                    shape, tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(ttnn::Layout::TILE), mc));
            };
        const tt::tt_metal::MemoryConfig sharded = ds::weight_memory_config(p, dev);
        const ttnn::Tensor host_w = ttnn::Tensor::from_vector(w, tile_spec(dtype, ttnn::Shape({kK, n}), sharded));
        w = host_w.to_vector<float>();  // the values the device multiplies (bfp8_b decoded, bf16 rounded)
        const ttnn::Tensor wd = host_w.to_device(&dev, sharded);

        // x: random bf16 values (exact in the host product).
        std::vector<float> x(std::size_t{kRows} * kK);
        for (float& v : x) {
            const float f = normal(rng);
            std::uint32_t bits = 0;
            std::memcpy(&bits, &f, 4);
            bits &= 0xffff0000U;
            std::memcpy(&v, &bits, 4);
        }
        const ttnn::Tensor xd =
            ttnn::Tensor::from_vector(x, tile_spec(ttnn::DataType::BFLOAT16, ttnn::Shape({1, 1, kRows, kK}), {}), &dev);
        const ttnn::Tensor out =
            ttnn::create_device_tensor(tile_spec(ttnn::DataType::FLOAT32, ttnn::Shape({1, 1, kRows, n}), {}), &dev);
        const ds::Linear linear(dev, p, kRows, tt::tt_metal::MathFidelity::HiFi4, ttnn::DataType::FLOAT32);
        linear.run(xd, wd, out);
        const std::vector<float> got = out.to_vector<float>();

        // The host product by rows on 8 threads (~1.5 s on one); each row's sums in the same order as alone.
        std::vector<float> want(std::size_t{kRows} * n, 0.0F);
        {
            constexpr std::uint32_t kThreads = 8;
            std::vector<std::jthread> threads;
            for (std::uint32_t t = 0; t < kThreads; ++t) {
                threads.emplace_back([&, t] {
                    for (std::uint32_t r = t; r < kRows; r += kThreads) {
                        float* o = want.data() + (std::size_t{r} * n);
                        for (std::uint32_t k = 0; k < kK; ++k) {
                            const float xv = x[(std::size_t{r} * kK) + k];
                            const float* wr = w.data() + (std::size_t{k} * n);
                            for (std::uint32_t c = 0; c < n; ++c) {
                                o[c] += xv * wr[c];
                            }
                        }
                    }
                });
            }
        }
        REQUIRE(got.size() == want.size());
        double err = 0, ref = 0;
        for (std::size_t i = 0; i < got.size(); ++i) {
            err += (double(got[i]) - want[i]) * (double(got[i]) - want[i]);
            ref += double(want[i]) * want[i];
        }
        const double rel = std::sqrt(err / ref);
        CAPTURE(rel);
        CHECK(rel <= 1e-2);
        std::uint32_t argmax_differ = 0;
        for (std::uint32_t r = 0; r < kRows; ++r) {
            const auto row = [&](const std::vector<float>& v) { return v.begin() + (std::ptrdiff_t{r} * n); };
            if (std::max_element(row(got), row(got) + n) - row(got) !=
                std::max_element(row(want), row(want) + n) - row(want)) {
                ++argmax_differ;
            }
        }
        CHECK(argmax_differ == 0);
    }
}
