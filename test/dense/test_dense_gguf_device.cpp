// SPDX-License-Identifier: Apache-2.0

// Device bitwise-equivalence test: builds a synthetic GgufSet and a matching pre-tilized DevicePack from the
// exact same row-major matrices (covering interleaved nk F32/F32->BF16/BF16, interleaved kn BF16, width-sharded
// unpadded and padded, multi-chunk head.weight (8 chunks) and engram.wkv.weight (2 chunks), height-sharded and
// interleaved wo_a, and split_bf16 hc_attn_fn), uploads both via dense::Weights / dense::upload_sharded, and
// asserts bitwise-identical raw device buffer pages.

#include <doctest/doctest.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

#include "dense/dram_sharded.hpp"
#include "dense/tensor_helpers.hpp"
#include "dense/tilize.hpp"
#include "dense/weights.hpp"
#include "device_fixture.hpp"
#include "gguf_writer.hpp"
#include "models/deepseek/dense/dram_sharded_table.hpp"
#include "models/deepseek/dense/upload_rule.hpp"
#include "ttiom/loader/device_pack.hpp"
#include "ttiom/loader/gguf_set.hpp"

namespace {

namespace fs = std::filesystem;
using ttiom::DevicePack;
using ttiom::GgufSet;
using ttiom::TensixFormat;
using ttiom::dense::Orientation;
using ttiom::dense::Weights;
using ttiom::models::deepseek::gguf_upload_rule;
using ttiom::models::deepseek::kDramShardedTable;
using ttiom::models::deepseek::resolve_gguf_tensor;
using ttiom::models::deepseek::upload_rule;
using ttiom::test::GgufWriter;
using ttiom::test::dense::device;

struct TempDir {
    fs::path path;
    TempDir() {
        const char* env = std::getenv("TTIOM_TEST_TMP_DIR");
        const fs::path base = (env != nullptr && *env != '\0') ? fs::path(env) : fs::path("/dev/shm");
        path = base / ("ttiom-dense-gguf-dev-" + std::to_string(::getpid()));
        fs::create_directories(path);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

std::vector<std::byte> raw_device_bytes(const ttnn::Tensor& t) {
    std::vector<std::byte> bytes(t.tensor_spec().compute_packed_buffer_size_bytes());
    ttnn::copy_to_host(t.device()->mesh_command_queue(0), t, bytes.data());
    return bytes;
}

void check_tensors_bitwise_equal(const ttnn::Tensor& got, const ttnn::Tensor& want, const std::string& label) {
    CAPTURE(label);
    CHECK(got.dtype() == want.dtype());
    CHECK(got.layout() == want.layout());
    CHECK(got.logical_shape() == want.logical_shape());
    CHECK(got.memory_config() == want.memory_config());
    CHECK(raw_device_bytes(got) == raw_device_bytes(want));
}

template <typename T>
std::vector<std::byte> to_bytes(const std::vector<T>& v) {
    std::vector<std::byte> out(v.size() * sizeof(T));
    std::memcpy(out.data(), v.data(), out.size());
    return out;
}

std::vector<std::uint16_t> make_bf16(std::size_t n, std::uint32_t seed) {
    std::vector<std::uint16_t> v(n);
    std::uint32_t s = seed;
    for (std::size_t i = 0; i < n; ++i) {
        s = (s * 1'664'525U) + 1'013'904'223U;
        v[i] = static_cast<std::uint16_t>(0x0080U + ((s >> 16) % 32'507U));
    }
    return v;
}

std::vector<float> make_f32(std::size_t n, std::uint32_t seed) {
    std::vector<float> v(n);
    std::uint32_t s = seed;
    for (std::size_t i = 0; i < n; ++i) {
        s = (s * 1'664'525U) + 1'013'904'223U;
        v[i] = (static_cast<float>(s >> 8) / 8'388'608.0f) - 1.0f;
    }
    return v;
}

// Writes a minimal sparse DevicePack v2 file (data_offset = 16 MiB via a sparse file hole so actual disk/tmpfs
// writes are < 2 MiB) holding pre-tilized payloads built from an independent element-by-element TILED_NFACES pack.
class SparseDevicePackWriter {
public:
    struct Entry {
        std::string name;
        TensixFormat format;
        std::uint8_t orientation;  // 0 = nk, 1 = kn
        std::array<std::uint32_t, 3> shape;
        std::vector<std::byte> tiled_payload;
    };

    void add(Entry e) { entries_.push_back(std::move(e)); }

    void write(const fs::path& path) const {
        constexpr std::uint32_t kAlign = 4096;
        constexpr std::uint64_t kDataOffset = 16'777'216;  // 16 MiB (DevicePack D)

        auto append_val = [](std::vector<std::byte>& out, auto v) {
            const std::size_t old = out.size();
            out.resize(old + sizeof(v));
            std::memcpy(out.data() + old, &v, sizeof(v));
        };
        auto append_bytes = [](std::vector<std::byte>& out, const void* p, std::size_t n) {
            const std::size_t old = out.size();
            out.resize(old + n);
            std::memcpy(out.data() + old, p, n);
        };
        auto append_str = [&](std::vector<std::byte>& out, std::string_view s) {
            append_val(out, static_cast<std::uint64_t>(s.size()));
            append_bytes(out, s.data(), s.size());
        };
        auto append_kv_u32 = [&](std::vector<std::byte>& out, std::string_view k, std::uint32_t v) {
            append_str(out, k);
            append_val(out, static_cast<std::uint32_t>(ttiom::gguf::ValueType::UINT32));
            append_val(out, v);
        };
        auto append_kv_str = [&](std::vector<std::byte>& out, std::string_view k, std::string_view v) {
            append_str(out, k);
            append_val(out, static_cast<std::uint32_t>(ttiom::gguf::ValueType::STRING));
            append_str(out, v);
        };

        const auto round_up_32 = [](std::uint32_t x) { return (x + 31U) / 32U * 32U; };
        const auto round_up = [](std::uint64_t x, std::uint64_t a) { return (x + a - 1U) / a * a; };

        // Build all KVs except ttiom-pack.header_pad, plus tensor info table, to compute exact header_pad length.
        std::vector<std::byte> kvs;
        append_kv_u32(kvs, "general.alignment", kAlign);
        append_kv_str(kvs, "general.architecture", "ttiom-pack");
        append_kv_u32(kvs, "ttiom-pack.version_major", 2);
        append_kv_u32(kvs, "ttiom-pack.expert.layers", 2);
        append_kv_u32(kvs, "ttiom-pack.expert.count", 1);

        // ttiom-pack.source.files = ["synthetic"]
        append_str(kvs, "ttiom-pack.source.files");
        append_val(kvs, static_cast<std::uint32_t>(ttiom::gguf::ValueType::ARRAY));
        append_val(kvs, static_cast<std::uint32_t>(ttiom::gguf::ValueType::STRING));
        append_val(kvs, std::uint64_t{1});
        append_str(kvs, "synthetic");

        const std::uint64_t n = entries_.size();
        // Per-tensor arrays
        append_str(kvs, "ttiom-pack.tensor.format");
        append_val(kvs, static_cast<std::uint32_t>(ttiom::gguf::ValueType::ARRAY));
        append_val(kvs, static_cast<std::uint32_t>(ttiom::gguf::ValueType::UINT8));
        append_val(kvs, n);
        for (const auto& e : entries_) {
            append_val(kvs, static_cast<std::uint8_t>(e.format));
        }

        append_str(kvs, "ttiom-pack.tensor.orientation");
        append_val(kvs, static_cast<std::uint32_t>(ttiom::gguf::ValueType::ARRAY));
        append_val(kvs, static_cast<std::uint32_t>(ttiom::gguf::ValueType::UINT8));
        append_val(kvs, n);
        for (const auto& e : entries_) {
            append_val(kvs, e.orientation);
        }

        append_str(kvs, "ttiom-pack.tensor.tile");
        append_val(kvs, static_cast<std::uint32_t>(ttiom::gguf::ValueType::ARRAY));
        append_val(kvs, static_cast<std::uint32_t>(ttiom::gguf::ValueType::UINT8));
        append_val(kvs, n * 4U);
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            append_val(kvs, std::uint8_t{32});
            append_val(kvs, std::uint8_t{32});
            append_val(kvs, std::uint8_t{16});
            append_val(kvs, std::uint8_t{16});
        }

        append_str(kvs, "ttiom-pack.tensor.shape");
        append_val(kvs, static_cast<std::uint32_t>(ttiom::gguf::ValueType::ARRAY));
        append_val(kvs, static_cast<std::uint32_t>(ttiom::gguf::ValueType::UINT32));
        append_val(kvs, n * 3U);
        for (const auto& e : entries_) {
            for (std::uint32_t d : e.shape) {
                append_val(kvs, d);
            }
        }

        append_str(kvs, "ttiom-pack.tensor.padded_shape");
        append_val(kvs, static_cast<std::uint32_t>(ttiom::gguf::ValueType::ARRAY));
        append_val(kvs, static_cast<std::uint32_t>(ttiom::gguf::ValueType::UINT32));
        append_val(kvs, n * 3U);
        for (const auto& e : entries_) {
            append_val(kvs, e.shape[0]);
            append_val(kvs, round_up_32(e.shape[1]));
            append_val(kvs, round_up_32(e.shape[2]));
        }

        append_str(kvs, "ttiom-pack.tensor.source");
        append_val(kvs, static_cast<std::uint32_t>(ttiom::gguf::ValueType::ARRAY));
        append_val(kvs, static_cast<std::uint32_t>(ttiom::gguf::ValueType::STRING));
        append_val(kvs, n);
        for (const auto& e : entries_) {
            append_str(kvs, e.name);
        }

        append_str(kvs, "ttiom-pack.tensor.source_file");
        append_val(kvs, static_cast<std::uint32_t>(ttiom::gguf::ValueType::ARRAY));
        append_val(kvs, static_cast<std::uint32_t>(ttiom::gguf::ValueType::UINT16));
        append_val(kvs, n);
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            append_val(kvs, std::uint16_t{0});
        }

        append_str(kvs, "ttiom-pack.tensor.checksum");
        append_val(kvs, static_cast<std::uint32_t>(ttiom::gguf::ValueType::ARRAY));
        append_val(kvs, static_cast<std::uint32_t>(ttiom::gguf::ValueType::UINT64));
        append_val(kvs, n * 2U);
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            append_val(kvs, std::uint64_t{0});
            append_val(kvs, std::uint64_t{0});
        }

        std::vector<std::byte> tinfos;
        std::uint64_t rel = 0;
        std::vector<std::uint64_t> offsets;
        for (const auto& e : entries_) {
            const std::uint64_t tile_b = e.format == TensixFormat::bf16 ? 2048U : 4096U;
            const std::uint64_t tiles = e.tiled_payload.size() / tile_b;
            append_str(tinfos, e.name);
            append_val(tinfos, std::uint32_t{2});
            append_val(tinfos, tile_b);
            append_val(tinfos, tiles);
            append_val(tinfos, static_cast<std::uint32_t>(ttiom::gguf::Type::I8));
            append_val(tinfos, rel);
            offsets.push_back(rel);
            rel += round_up(e.tiled_payload.size(), kAlign);
        }

        // Fixed GGUF preamble (24 B) + kvs + header_pad KV header + pad_bytes + tinfos == kDataOffset.
        // header_pad KV: string("ttiom-pack.header_pad") + u32(ARRAY) + u32(UINT8) + u64(pad_bytes) + pad_bytes
        std::vector<std::byte> pad_kv_hdr;
        append_str(pad_kv_hdr, "ttiom-pack.header_pad");
        append_val(pad_kv_hdr, static_cast<std::uint32_t>(ttiom::gguf::ValueType::ARRAY));
        append_val(pad_kv_hdr, static_cast<std::uint32_t>(ttiom::gguf::ValueType::UINT8));
        const std::uint64_t fixed = 24U + kvs.size() + pad_kv_hdr.size() + sizeof(std::uint64_t) + tinfos.size();
        REQUIRE(fixed < kDataOffset);
        const std::uint64_t pad_bytes = kDataOffset - fixed;
        append_val(pad_kv_hdr, pad_bytes);

        std::vector<std::byte> preamble;
        append_bytes(preamble, "GGUF", 4);
        append_val(preamble, std::uint32_t{3});
        append_val(preamble, n);
        append_val(preamble, std::uint64_t{15});  // 6 scalar/source KVs + 8 per-tensor arrays + 1 header_pad

        fs::create_directories(path.parent_path());
        const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        REQUIRE(fd >= 0);
        const auto pwrite_all = [&](std::uint64_t off, const void* data, std::size_t len) {
            const auto* p = static_cast<const std::byte*>(data);
            std::size_t done = 0;
            while (done < len) {
                const ssize_t w = ::pwrite(fd, p + done, len - done, static_cast<off_t>(off + done));
                REQUIRE(w > 0);
                done += static_cast<std::size_t>(w);
            }
        };

        std::uint64_t pos = 0;
        pwrite_all(pos, preamble.data(), preamble.size());
        pos += preamble.size();
        pwrite_all(pos, kvs.data(), kvs.size());
        pos += kvs.size();
        pwrite_all(pos, pad_kv_hdr.data(), pad_kv_hdr.size());
        pos += pad_kv_hdr.size();
        // Skip pad_bytes as a sparse hole!
        pos += pad_bytes;
        pwrite_all(pos, tinfos.data(), tinfos.size());
        pos += tinfos.size();
        REQUIRE(pos == kDataOffset);

        for (std::size_t i = 0; i < entries_.size(); ++i) {
            pwrite_all(kDataOffset + offsets[i], entries_[i].tiled_payload.data(), entries_[i].tiled_payload.size());
        }
        const std::uint64_t final_size = kDataOffset + rel;
        REQUIRE(::ftruncate(fd, static_cast<off_t>(final_size)) == 0);
        ::close(fd);
    }

private:
    std::vector<Entry> entries_;
};

// Independent element-by-element TILED_NFACES packer for the synthetic DevicePack side.
template <typename T>
std::vector<std::byte> ref_tilize(std::span<const T> mat, std::uint32_t B, std::uint32_t R, std::uint32_t C) {
    const std::uint32_t rt = (R + 31U) / 32U;
    const std::uint32_t ct = (C + 31U) / 32U;
    const std::size_t tiles_per_b = std::size_t{rt} * ct;
    std::vector<T> dst(std::size_t{B} * tiles_per_b * 1024U, T{});
    for (std::uint32_t b = 0; b < B; ++b) {
        for (std::uint32_t r = 0; r < R; ++r) {
            for (std::uint32_t c = 0; c < C; ++c) {
                const std::size_t t = (std::size_t{b} * tiles_per_b) + (std::size_t{r / 32U} * ct) + (c / 32U);
                const std::uint32_t i = r % 32U;
                const std::uint32_t j = c % 32U;
                const std::uint32_t f = (2U * (i / 16U)) + (j / 16U);
                const std::size_t m = (std::size_t{256U} * f) + (std::size_t{16U} * (i % 16U)) + (j % 16U);
                dst[(t * 1024U) + m] = mat[(((std::size_t{b} * R) + r) * C) + c];
            }
        }
    }
    return to_bytes(dst);
}

template <typename T>
std::vector<T> transpose_2d(const std::vector<T>& src, std::uint32_t N, std::uint32_t K) {
    std::vector<T> out(std::size_t{K} * N);
    for (std::uint32_t n = 0; n < N; ++n) {
        for (std::uint32_t k = 0; k < K; ++k) {
            out[(std::size_t{k} * N) + n] = src[(std::size_t{n} * K) + k];
        }
    }
    return out;
}

}  // namespace

TEST_CASE("GgufSet Weights, upload_sharded, and upload_gguf_tensor match DevicePack bitwise on Blackhole") {
    TempDir tmp;
    constexpr std::uint32_t kDim = 256;
    constexpr std::uint32_t kInter = 32;

    GgufWriter gw;
    gw.set_alignment(4096);
    gw.add_string("general.architecture", "deepseek41");
    gw.add_u32("deepseek41.block_count", 2);
    gw.add_u32("deepseek41.expert_count", 1);
    gw.add_u32("deepseek41.embedding_length", kDim);
    gw.add_u32("deepseek41.expert_feed_forward_length", kInter);
    // Minimal stacked routed experts required by GgufSet validation (not uploaded by Weights)
    for (int l = 0; l < 2; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        gw.add_tensor(p + "ffn_gate_exps.weight", ttiom::gguf::Type::MXFP4, {kDim, kInter, 1});
        gw.add_tensor(p + "ffn_up_exps.weight", ttiom::gguf::Type::MXFP4, {kDim, kInter, 1});
        gw.add_tensor(p + "ffn_down_exps.weight", ttiom::gguf::Type::MXFP4, {kInter, kDim, 1});
    }

    SparseDevicePackWriter pw;

    // 1. Interleaved nk F32->BF16 norm (top: output_norm.weight -> norm.weight)
    {
        const auto f32 = make_f32(kDim, 10);
        gw.add_tensor("output_norm.weight", ttiom::gguf::Type::F32, {kDim}, to_bytes(f32));
        std::vector<std::uint16_t> bf16(kDim);
        for (std::size_t i = 0; i < kDim; ++i) {
            bf16[i] = ttiom::dense::to_bf16(f32[i]);
        }
        pw.add({"norm.weight", TensixFormat::bf16, 0, {1, 1, kDim}, ref_tilize<std::uint16_t>(bf16, 1, 1, kDim)});
    }

    // 2. Interleaved nk F32 (blk.0.attn_sinks.weight -> layers.0.attn.attn_sink, 1-D [64])
    {
        const auto f32 = make_f32(64, 20);
        gw.add_tensor("blk.0.attn_sinks.weight", ttiom::gguf::Type::F32, {64}, to_bytes(f32));
        pw.add({"layers.0.attn.attn_sink", TensixFormat::fp32, 0, {1, 1, 64}, ref_tilize<float>(f32, 1, 1, 64)});
    }

    // 3. Interleaved kn BF16 (blk.0.indexer.attn_k.weight -> layers.0.attn.indexer.wk.weight, [256, 128])
    {
        constexpr std::uint32_t K = 256, N = 128;
        const auto bf16 = make_bf16(std::size_t{N} * K, 30);
        gw.add_tensor("blk.0.indexer.attn_k.weight", ttiom::gguf::Type::BF16, {K, N}, to_bytes(bf16));
        const auto t = transpose_2d(bf16, N, K);
        pw.add(
            {"layers.0.attn.indexer.wk.weight",
             TensixFormat::bf16,
             1,
             {1, K, N},
             ref_tilize<std::uint16_t>(t, 1, K, N)});
    }

    // 4. Width-sharded unpadded (blk.0.attn_q_a.weight -> layers.0.attn.wq_a.weight, [256, 256], readers=1)
    {
        constexpr std::uint32_t K = 256, N = 256;
        const auto bf16 = make_bf16(std::size_t{N} * K, 40);
        gw.add_tensor("blk.0.attn_q_a.weight", ttiom::gguf::Type::BF16, {K, N}, to_bytes(bf16));
        const auto t = transpose_2d(bf16, N, K);
        pw.add({"layers.0.attn.wq_a.weight", TensixFormat::bf16, 1, {1, K, N}, ref_tilize<std::uint16_t>(t, 1, K, N)});
    }

    // 5. Width-sharded padded (blk.0.ffn_gate_inp.weight -> layers.0.ffn.gate.weight, [256, 384] -> padded to 512)
    {
        constexpr std::uint32_t K = 256, N = 384;
        const auto bf16 = make_bf16(std::size_t{N} * K, 50);
        gw.add_tensor("blk.0.ffn_gate_inp.weight", ttiom::gguf::Type::BF16, {K, N}, to_bytes(bf16));
        const auto t = transpose_2d(bf16, N, K);
        pw.add({"layers.0.ffn.gate.weight", TensixFormat::bf16, 1, {1, K, N}, ref_tilize<std::uint16_t>(t, 1, K, N)});
    }

    // 6. Multi-chunk head.weight (output.weight -> head.weight, 8 chunks; N=544 exercises full, partial, and zero
    // chunks)
    {
        constexpr std::uint32_t K = 256, N = 544;
        const auto bf16 = make_bf16(std::size_t{N} * K, 60);
        gw.add_tensor("output.weight", ttiom::gguf::Type::BF16, {K, N}, to_bytes(bf16));
        const auto t = transpose_2d(bf16, N, K);
        pw.add({"head.weight", TensixFormat::bf16, 1, {1, K, N}, ref_tilize<std::uint16_t>(t, 1, K, N)});
    }

    // 7. Height-sharded wo_a (blk.0.attn_output_a.weight -> layers.0.attn.wo_a.weight, o_groups=8, [8, 256, 64])
    {
        constexpr std::uint32_t K = 256, N = 512, G = 8, ng = N / G;
        const auto bf16 = make_bf16(std::size_t{N} * K, 70);
        gw.add_tensor("blk.0.attn_output_a.weight", ttiom::gguf::Type::BF16, {K, N}, to_bytes(bf16));
        std::vector<std::uint16_t> grouped(std::size_t{G} * K * ng);
        for (std::uint32_t g = 0; g < G; ++g) {
            for (std::uint32_t n = 0; n < ng; ++n) {
                for (std::uint32_t k = 0; k < K; ++k) {
                    grouped[(((std::size_t{g} * K) + k) * ng) + n] = bf16[(std::size_t{g * ng + n} * K) + k];
                }
            }
        }
        pw.add(
            {"layers.0.attn.wo_a.weight",
             TensixFormat::bf16,
             1,
             {G, K, ng},
             ref_tilize<std::uint16_t>(grouped, G, K, ng)});
    }

    // 8. split_bf16 (blk.0.hc_attn_fn.weight -> layers.0.hc_attn_fn.{hi,lo}, F32 [256, 24])
    {
        constexpr std::uint32_t K = 256, N = 24;
        const auto f32 = make_f32(std::size_t{N} * K, 80);
        gw.add_tensor("blk.0.hc_attn_fn.weight", ttiom::gguf::Type::F32, {K, N}, to_bytes(f32));
        const auto t = transpose_2d(f32, N, K);
        pw.add({"layers.0.hc_attn_fn", TensixFormat::fp32, 1, {1, K, N}, ref_tilize<float>(t, 1, K, N)});
    }

    // 9. Engram tensors (excluded from Weights; uploaded via upload_sharded and upload_gguf_tensor)
    {
        // Multi-chunk engram.wkv.weight (2 chunks of 16 tiles = 512 cols each)
        constexpr std::uint32_t K = 256, N = 1024;
        const auto bf16 = make_bf16(std::size_t{N} * K, 90);
        gw.add_tensor("blk.1.engram_wkv.weight", ttiom::gguf::Type::BF16, {K, N}, to_bytes(bf16));
        const auto t = transpose_2d(bf16, N, K);
        pw.add({"layers.1.engram.wkv.weight", TensixFormat::bf16, 1, {1, K, N}, ref_tilize<std::uint16_t>(t, 1, K, N)});
    }
    {
        // Interleaved nk BF16 engram.q_weight ([4, 256])
        constexpr std::uint32_t R = 4, C = 256;
        const auto bf16 = make_bf16(std::size_t{R} * C, 100);
        gw.add_tensor("blk.1.engram_q.weight", ttiom::gguf::Type::BF16, {C, R}, to_bytes(bf16));
        pw.add(
            {"layers.1.engram.q_weight", TensixFormat::bf16, 0, {1, R, C}, ref_tilize<std::uint16_t>(bf16, 1, R, C)});
    }

    const fs::path gguf_path = tmp.path / "synthetic.gguf";
    const fs::path pack_path = tmp.path / "synthetic-pack.gguf";
    gw.write(gguf_path);
    pw.write(pack_path);

    const GgufSet gguf(gguf_path);
    const DevicePack pack = DevicePack::open(pack_path);

    // Upload both via Weights (layer 0 + top)
    const Weights w_gguf(device(), gguf, kDramShardedTable, gguf_upload_rule(8), std::vector<int>{0}, true);
    const Weights w_pack(device(), pack, kDramShardedTable, upload_rule(), std::vector<int>{0}, true);

    CHECK(w_gguf.size() == w_pack.size());
    CHECK(w_gguf.has_layer(0));
    CHECK(!w_gguf.has_layer(1));
    CHECK(w_gguf.has_top());

    check_tensors_bitwise_equal(w_gguf.top("norm.weight"), w_pack.top("norm.weight"), "norm.weight");
    const auto g_head = w_gguf.top_chunks("head.weight");
    const auto p_head = w_pack.top_chunks("head.weight");
    REQUIRE(g_head.size() == 8);
    REQUIRE(g_head.size() == p_head.size());
    for (std::size_t c = 0; c < g_head.size(); ++c) {
        check_tensors_bitwise_equal(g_head[c], p_head[c], "head.weight chunk " + std::to_string(c));
    }

    for (const char* name :
         {"attn.attn_sink",
          "attn.indexer.wk.weight",
          "attn.wq_a.weight",
          "ffn.gate.weight",
          "attn.wo_a.weight",
          "hc_attn_fn.hi",
          "hc_attn_fn.lo"}) {
        check_tensors_bitwise_equal(w_gguf.at(0, name), w_pack.at(0, name), name);
    }

    // Interleaved wo_a fallback when o_groups does not divide banks (o_groups = 4 on 8-bank Blackhole)
    {
        const Weights w_interleaved(device(), gguf, kDramShardedTable, gguf_upload_rule(4), std::vector<int>{0}, false);
        const ttnn::Tensor& wo_a = w_interleaved.at(0, "attn.wo_a.weight");
        CHECK(wo_a.logical_shape() == ttnn::Shape({4, 256, 128}));
        CHECK(wo_a.memory_config().memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED);
    }

    // upload_sharded: engram.wkv.weight (2 chunks)
    {
        const auto rule = resolve_gguf_tensor("blk.1.engram_wkv.weight", 8);
        REQUIRE(rule.has_value());
        const auto g_wkv =
            ttiom::dense::upload_sharded(device(), gguf, kDramShardedTable, "blk.1.engram_wkv.weight", *rule);
        const auto p_wkv =
            ttiom::dense::upload_sharded(device(), pack, kDramShardedTable, *pack.find("layers.1.engram.wkv.weight"));
        REQUIRE(g_wkv.size() == 2);
        REQUIRE(g_wkv.size() == p_wkv.size());
        for (std::size_t c = 0; c < g_wkv.size(); ++c) {
            check_tensors_bitwise_equal(g_wkv[c], p_wkv[c], "engram.wkv.weight chunk " + std::to_string(c));
        }
    }

    // upload_gguf_tensor: engram.q_weight (2-D nk BF16)
    {
        const auto rule = resolve_gguf_tensor("blk.1.engram_q.weight", 8);
        REQUIRE(rule.has_value());
        const auto g_q = ttiom::dense::upload_gguf_tensor(device(), gguf, "blk.1.engram_q.weight", *rule);
        const auto p_q = ttiom::dense::upload_pack_tensor(device(), pack, *pack.find("layers.1.engram.q_weight"));
        check_tensors_bitwise_equal(g_q, p_q, "engram.q_weight");
    }

    // Error paths: missing tensor, non-table tensor in upload_sharded
    {
        const auto q_rule = resolve_gguf_tensor("blk.1.engram_q.weight", 8);
        REQUIRE(q_rule.has_value());
        CHECK_THROWS_AS(
            ttiom::dense::upload_gguf_tensor(device(), gguf, "blk.99.missing.weight", *q_rule), std::out_of_range);
        CHECK_THROWS_AS(
            ttiom::dense::upload_sharded(device(), gguf, kDramShardedTable, "blk.1.engram_q.weight", *q_rule),
            std::invalid_argument);
    }
}
