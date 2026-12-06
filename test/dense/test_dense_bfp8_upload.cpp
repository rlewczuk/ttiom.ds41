// SPDX-License-Identifier: Apache-2.0

// A bfp8_b Device Pack tensor (format code 2, 1,088-B tiles) uploaded by dense::upload_pack_tensor reads back as the
// converter's Python decode (ttiom.convert.tiles.from_bfp8), bit for bit: the device reads the bytes as the
// converter means them. On the loader fixtures' mini Qwen directory (test/loader/fixtures/qwen4.py).

#include <doctest/doctest.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <ttnn/tensor/tensor.hpp>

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
