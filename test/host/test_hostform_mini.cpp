// SPDX-License-Identifier: Apache-2.0

// GgufHostForm on the portable GGUF fixture (ctest fixture convert_portable_gguf): single-file and multi-shard
// locate_slices, slot_bytes, copies_feed_promotions, scratch_bytes, shape refusals, and CPU feature gating.

#include <doctest/doctest.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>

#include "host/cpu_features.hpp"
#include "host_test.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/moe/moe_shape.hpp"
#include "ttiom/reader/reader.hpp"

namespace fs = std::filesystem;
using ttiom::FileRange;
using ttiom::GgufSet;
using ttiom::Matrix;
using ttiom::host::ThreadPool;
namespace hd = ttiom::host::detail;
namespace th = ttiom::test::host;

namespace {

const fs::path portable_dir{TTIOM_CONVERT_PORTABLE_DIR};

std::uint64_t pad4k(std::uint64_t x) { return (x + 4095) / 4096 * 4096; }

ttiom::moe::MoeShape shape_of(const GgufSet& gs) {
    return {
        .layers = gs.layers(),
        .experts = gs.experts(),
        .k = 2,
        .dim = static_cast<int>(gs.hidden_size()),
        .inter = static_cast<int>(gs.intermediate_size()),
        .swiglu_limit = 10.0F,
    };
}

fs::path find_multi_shard_0() {
    for (const auto& entry : fs::directory_iterator(portable_dir)) {
        const std::string name = entry.path().filename().string();
        if (name.starts_with("multi-00001-of-") && entry.path().extension() == ".gguf") {
            return entry.path();
        }
    }
    throw std::runtime_error("multi-00001-of-*.gguf not found in " + portable_dir.string());
}

void check_form_slices(const GgufSet& gs, const ttiom::host::HostForm& form, ttiom::reader::Pack expected_pack) {
    constexpr std::array<Matrix, 3> kMats = {Matrix::gate, Matrix::up, Matrix::down};
    int checked = 0;
    for (int l = 0; l < gs.layers(); ++l) {
        for (int e = 0; e < gs.experts(); ++e) {
            CAPTURE(l);
            CAPTURE(e);
            const auto slices = form.locate_slices(l, e);
            std::uint64_t payload = 0;
            for (std::size_t m = 0; m < 3; ++m) {
                FileRange want = gs.expert_slice(l, kMats[m], e);
                want.file = ttiom::reader::file_id(expected_pack, want.file);
                CHECK(slices[m] == want);
                payload += want.size;
            }
            CHECK(form.slot_bytes(l, e) == pad4k(payload));
            ++checked;
        }
    }
    CHECK(checked == gs.layers() * gs.experts());
    CHECK(checked > 0);
}

}  // namespace

TEST_SUITE("hostform_mini") {
    TEST_CASE("single-file portable GGUF: locate_slices, slot_bytes, copies_feed_promotions, and make_kernel") {
        const GgufSet gs(portable_dir / "single.gguf");
        REQUIRE(gs.shard_count() == 1);
        const auto shape = shape_of(gs);

        const auto main_form = ttiom::host::make_host_form(gs, shape, /*is_lossless_main=*/true);
        const auto overlay_form = ttiom::host::make_host_form(gs, shape, /*is_lossless_main=*/false);

        CHECK(main_form->copies_feed_promotions() == true);
        CHECK(overlay_form->copies_feed_promotions() == false);
        CHECK(main_form->scratch_bytes(32) > 0);
        CHECK(main_form->sweep_row_scratch() > 0);

        check_form_slices(gs, *main_form, ttiom::reader::Pack::coded);
        check_form_slices(gs, *overlay_form, ttiom::reader::Pack::host);

        ThreadPool pool(th::pool_options(1));
        CHECK(main_form->make_kernel(pool, 32) != nullptr);
        CHECK_THROWS_AS((void)main_form->make_kernel(pool, 0), std::invalid_argument);
    }

    TEST_CASE("multi-shard portable GGUF: locate_slices encodes shard indices across shards") {
        const GgufSet gs(find_multi_shard_0());
        REQUIRE(gs.shard_count() > 1);
        const auto shape = shape_of(gs);

        const auto main_form = ttiom::host::make_host_form(gs, shape, /*is_lossless_main=*/true);
        const auto overlay_form = ttiom::host::make_host_form(gs, shape, /*is_lossless_main=*/false);

        CHECK(main_form->copies_feed_promotions() == true);
        CHECK(overlay_form->copies_feed_promotions() == false);

        check_form_slices(gs, *main_form, ttiom::reader::Pack::coded);
        check_form_slices(gs, *overlay_form, ttiom::reader::Pack::host);
    }

    TEST_CASE("make_host_form refuses mismatched shapes and missing MXFP4 CPU features") {
        const GgufSet gs(portable_dir / "single.gguf");
        const auto ok = shape_of(gs);

        auto bad = ok;
        bad.dim = ok.dim * 2;
        CHECK_THROWS_AS((void)ttiom::host::make_host_form(gs, bad, true), std::invalid_argument);

        bad = ok;
        bad.inter = ok.inter * 2;
        CHECK_THROWS_AS((void)ttiom::host::make_host_form(gs, bad, true), std::invalid_argument);

        bad = ok;
        bad.layers = ok.layers + 1;
        CHECK_THROWS_AS((void)ttiom::host::make_host_form(gs, bad, true), std::invalid_argument);

        bad = ok;
        bad.experts = ok.experts + 1;
        CHECK_THROWS_AS((void)ttiom::host::make_host_form(gs, bad, true), std::invalid_argument);

        bad = ok;
        bad.swiglu_limit = 0.0F;
        CHECK_THROWS_AS((void)ttiom::host::make_host_form(gs, bad, true), std::invalid_argument);

        for (const char* feature : {"AVX512_BF16", "AVX512DQ"}) {
            CAPTURE(feature);
            hd::CpuFeatures fake = hd::detect_cpu_features();
            (std::string(feature) == "AVX512_BF16" ? fake.avx512bf16 : fake.avx512dq) = false;
            const hd::ScopedCpuFeatures scoped(fake);
            CHECK_THROWS_WITH_AS(
                (void)ttiom::host::make_host_form(gs, ok, true), doctest::Contains(feature), std::runtime_error);
        }
    }
}
