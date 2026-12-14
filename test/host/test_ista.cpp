// SPDX-License-Identifier: Apache-2.0

// REF-ISTA's Host Variant dumps ($TTIOM_DATA_DIR/ref/ista/experts/) against GgufHostForm on upstream ISTA GGUF
// shards ($TTIOM_HOST_MODEL), every pick taken as Cold.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "host_test.hpp"
#include "ref_dump.hpp"
#include "test_paths.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/moe/moe_shape.hpp"
#include "ttiom/reader/reader.hpp"

using ttiom::FileRange;
using ttiom::GgufSet;
using ttiom::Matrix;
using ttiom::host::ColdPick;
using ttiom::host::ThreadPool;
namespace th = ttiom::test::host;

namespace {

constexpr int hidden = 5120;
constexpr int max_rows = 1024;

ttiom::moe::MoeShape moe_shape_from_gguf(const GgufSet& gs) {
    const auto& meta = gs.metadata();
    int k = 6;
    if (const auto info = meta.value_info("deepseek41.expert_used_count"); info && !info->array) {
        if (info->type == ttiom::gguf::ValueType::UINT32) {
            k = static_cast<int>(meta.get<std::uint32_t>("deepseek41.expert_used_count"));
        } else if (info->type == ttiom::gguf::ValueType::INT32) {
            k = static_cast<int>(meta.get<std::int32_t>("deepseek41.expert_used_count"));
        }
    }
    float swiglu_limit = 10.0F;
    if (const auto info = meta.value_info("deepseek41.swiglu_clamp_exp");
        info && !info->array && info->type == ttiom::gguf::ValueType::FLOAT32) {
        swiglu_limit = meta.get<float>("deepseek41.swiglu_clamp_exp");
    }
    return ttiom::moe::MoeShape{
        .layers = gs.layers(),
        .experts = gs.experts(),
        .k = k,
        .dim = static_cast<int>(gs.hidden_size()),
        .inter = static_cast<int>(gs.intermediate_size()),
        .swiglu_limit = swiglu_limit,
    };
}

struct Fixture {
    GgufSet gs{ttiom::test::require_path("TTIOM_HOST_MODEL")};
    ttiom::moe::MoeShape shape = moe_shape_from_gguf(gs);
    std::unique_ptr<ttiom::host::HostForm> form = ttiom::host::make_host_form(gs, shape, /*is_lossless_main=*/false);
    ThreadPool pool{th::pool_options(16)};
    std::unique_ptr<ttiom::host::HostKernel> kernel = form->make_kernel(pool, max_rows);

    void run(int layer, std::span<const float> x, int rows, std::span<const ColdPick> picks, std::span<float> y) {
        kernel->start(layer, x, rows, picks, y, -1, ttiom::host::WaveReads{});
        kernel->wait();
    }
};

double rel_l2(std::span<const float> got, std::span<const float> want) {
    double num = 0;
    double den = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double e = static_cast<double>(got[i]) - want[i];
        num += e * e;
        den += static_cast<double>(want[i]) * want[i];
    }
    return std::sqrt(num / den);
}

double pcc(std::span<const float> a, std::span<const float> b) {
    const auto n = static_cast<double>(a.size());
    double ma = 0;
    double mb = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        ma += a[i];
        mb += b[i];
    }
    ma /= n;
    mb /= n;
    double sab = 0;
    double saa = 0;
    double sbb = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double da = a[i] - ma;
        const double db = b[i] - mb;
        sab += da * db;
        saa += da * da;
        sbb += db * db;
    }
    return sab / std::sqrt(saa * sbb);
}

// Every row's relative L2 against want: mean and max.
std::pair<double, double> row_errors(std::span<const float> got, std::span<const float> want, int rows) {
    double mean = 0;
    double max = 0;
    for (int r = 0; r < rows; ++r) {
        const auto off = static_cast<std::size_t>(r) * hidden;
        const double e = rel_l2(got.subspan(off, hidden), want.subspan(off, hidden));
        mean += e;
        max = std::max(max, e);
    }
    return {mean / rows, max};
}

void check_layer(Fixture& f, int layer, const std::filesystem::path& file) {
    CAPTURE(layer);
    const auto dump = ttiom::test::RefDump::open(file);
    const int rows = static_cast<int>(dump.shape("x").at(0));
    REQUIRE(rows <= max_rows);
    const auto xb = dump.data<std::uint16_t>("x");
    std::vector<float> x(xb.size());
    std::transform(xb.begin(), xb.end(), x.begin(), ttiom::test::bf16_to_float);
    const auto ids = dump.data<std::int32_t>("picks");
    const auto gw = dump.data<float>("weights");
    const auto routed = dump.data<float>("routed");
    const auto routed_q8k = dump.data<float>("routed_q8k");
    const std::size_t k = dump.shape("picks").at(1);

    constexpr std::array<Matrix, 3> kMats = {Matrix::gate, Matrix::up, Matrix::down};
    const std::uint64_t slot_sz = f.form->slot_bytes(layer, 0);
    std::unordered_map<int, std::vector<std::byte>> records;
    ttiom::io::AlignedBuffer tmp(4096);
    for (const std::int32_t e : ids) {
        if (records.contains(e)) {
            continue;
        }
        const auto located = f.form->locate_slices(layer, e);
        std::vector<std::byte> buf(slot_sz);
        std::size_t off = 0;
        for (std::size_t m = 0; m < 3; ++m) {
            const FileRange raw = f.gs.expert_slice(layer, kMats[m], e);
            REQUIRE(located[m].offset == raw.offset);
            REQUIRE(located[m].size == raw.size);
            REQUIRE(located[m].file == ttiom::reader::file_id(ttiom::reader::Pack::host, raw.file));
            const auto bytes = f.gs.read(raw, tmp);
            std::memcpy(buf.data() + off, bytes.data(), bytes.size());
            off += bytes.size();
        }
        records.emplace(e, std::move(buf));
    }

    std::vector<ColdPick> picks;
    picks.reserve(static_cast<std::size_t>(rows) * k);
    for (int r = 0; r < rows; ++r) {
        for (std::size_t j = 0; j < k; ++j) {
            const std::size_t i = static_cast<std::size_t>(r) * k + j;
            picks.push_back({.row = r, .expert = ids[i], .weight = gw[i], .record = records.at(ids[i]).data()});
        }
    }

    std::vector<float> batched(x.size());
    f.run(layer, x, rows, picks, batched);
    std::vector<float> decode(x.size());
    for (int r = 0; r < rows; ++r) {
        std::vector<ColdPick> one(
            picks.begin() + static_cast<std::ptrdiff_t>(r * k),
            picks.begin() + static_cast<std::ptrdiff_t>((r + 1) * k));
        for (auto& p : one) {
            p.row = 0;
        }
        const auto off = static_cast<std::size_t>(r) * hidden;
        f.run(
            layer,
            std::span<const float>(x).subspan(off, hidden),
            1,
            one,
            std::span<float>(decode).subspan(off, hidden));
    }

    for (const auto& [mode, y] :
         {std::pair{std::string("batched"), &batched}, std::pair{std::string("decode"), &decode}}) {
        CAPTURE(mode);
        const double l2 = rel_l2(*y, routed);
        const double corr = pcc(*y, routed);
        const auto [mean, max] = row_errors(*y, routed_q8k, rows);
        MESSAGE(
            "layer " << layer << " " << mode << " (" << rows << " rows): rel L2 " << l2 << ", PCC " << corr
                     << " against routed; per-row rel L2 against routed_q8k mean " << mean << ", max " << max);
        CHECK(l2 <= 0.10);
        CHECK(corr >= 0.995);
        CHECK(mean <= 1e-4);
        CHECK(max <= 1e-2);
    }
}

std::filesystem::path experts_dir() { return ttiom::test::require_path("TTIOM_DATA_DIR") / "ref/ista/experts"; }

std::string layer_file(int layer) {
    char name[16];
    std::snprintf(name, sizeof name, "L%02d.safetensors", layer);
    return name;
}

}  // namespace

TEST_SUITE("ista") {
    TEST_CASE("ista: the fast layers 0, 17, 23 and 25 match REF-ISTA's dumps") {
        Fixture f;
        for (const int layer : {0, 17, 23, 25}) {
            check_layer(f, layer, experts_dir() / layer_file(layer));
        }
    }

    TEST_CASE("ista: all 40 layers match REF-ISTA's full dumps") {
        Fixture f;
        for (int layer = 0; layer < 40; ++layer) {
            check_layer(f, layer, experts_dir() / "full" / layer_file(layer));
        }
    }
}
