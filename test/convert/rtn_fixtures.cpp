// SPDX-License-Identifier: Apache-2.0

// The BFP8_b fixtures of python/tests/convert/test_rtn.py: test/data/rtn's inputs (written by
// python/tests/convert/rtn_fixtures.py: [256, 32] fp32, 8 row-major 32 × 32 tiles) packed by the installed tt-metal,
// written as raw little-endian tile words (272 a tile: 64 exponent bytes, then 1024 sign|magnitude bytes by face).
//
//   cmake --build build --target rtn_fixtures
//   scripts/device-run --device --timeout 300 -- build/test/convert/rtn_fixtures host test/data/rtn
//                                                           pack_as_bfp8_tiles (tt-metal's host packer; its L1
//                                                           alignment query opens the cluster, hence the lock)
//                                                           -> bfp8_host_f32.bin, bfp8_host_bf16.bin
//   scripts/device-run --device --timeout 300 -- build/test/convert/rtn_fixtures device test/data/rtn
//                                                           ttnn::typecast to BFLOAT8_B of a FLOAT32 and a BFLOAT16
//                                                           TILE tensor -> bfp8tc_f32.bin, bfp8tc_bf16.bin

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/bfloat8.hpp>
#include <tt-metalium/host_buffer.hpp>
#include <tt-metalium/tensor/tensor_apis.hpp>
#include <tt_stl/span.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

#include "ttiom/ttiom.hpp"

namespace {

namespace fs = std::filesystem;
constexpr std::uint32_t kRows = 256, kCols = 32;

std::vector<float> read_floats(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (bytes.size() != std::size_t{kRows} * kCols * 4) {
        throw std::runtime_error(path.string() + ": not [256, 32] fp32");
    }
    std::vector<float> v(bytes.size() / 4);
    std::memcpy(v.data(), bytes.data(), bytes.size());
    return v;
}

void write_words(const fs::path& path, const std::vector<std::uint32_t>& words) {
    if (words.size() != std::size_t{kRows / 32} * 272) {
        throw std::runtime_error(path.string() + ": " + std::to_string(words.size()) + " words, not 8 tiles of 272");
    }
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(words.data()), static_cast<std::streamsize>(words.size() * 4));
    std::cout << "wrote " << path.string() << "\n";
}

tt::tt_metal::TensorSpec spec(ttnn::DataType dtype) {
    return tt::tt_metal::TensorSpec(
        ttnn::Shape({1, 1, kRows, kCols}),
        tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
}

std::vector<std::uint32_t> words(const ttnn::Tensor& host) {
    const auto w = tt::tt_metal::host_buffer::get_as<std::uint32_t>(host.host_tensor());
    return {w.begin(), w.end()};
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3 || (std::string(argv[1]) != "host" && std::string(argv[1]) != "device")) {
        std::cerr << "usage: rtn_fixtures host|device DIR\n";
        return 2;
    }
    const fs::path dir = argv[2];
    const std::vector<float> f32 = read_floats(dir / "inputs_f32.bin");
    const std::vector<float> bf = read_floats(dir / "inputs_bf16.bin");  // bf16 values: the conversion is exact
    if (std::string(argv[1]) == "host") {
        write_words(dir / "bfp8_host_f32.bin", pack_as_bfp8_tiles<float>(ttsl::make_const_span(f32), true, false));
        write_words(dir / "bfp8_host_bf16.bin", pack_as_bfp8_tiles<float>(ttsl::make_const_span(bf), true, false));
        return 0;
    }
    ttiom::Device device(0);
    const ttnn::Tensor a = ttnn::Tensor::from_vector(f32, spec(ttnn::DataType::FLOAT32), &device.get());
    std::vector<bfloat16> b16(bf.begin(), bf.end());
    const ttnn::Tensor b = ttnn::Tensor::from_vector(b16, spec(ttnn::DataType::BFLOAT16), &device.get());
    write_words(dir / "bfp8tc_f32.bin", words(ttnn::typecast(a, ttnn::DataType::BFLOAT8_B).cpu()));
    write_words(dir / "bfp8tc_bf16.bin", words(ttnn::typecast(b, ttnn::DataType::BFLOAT8_B).cpu()));
    return 0;
}
