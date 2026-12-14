// SPDX-License-Identifier: Apache-2.0

// The engine's step host_form and its ledger inputs in lossless MXFP4 and overlay modes on convert_portable_gguf.

#include <doctest/doctest.h>

#include <cstdint>
#include <filesystem>
#include <set>
#include <string>

#include "engine/memory_ledger.hpp"
#include "gguf_writer.hpp"
#include "host/cpu_features.hpp"
#include "temp_dir.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/engine/device_backend.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/moe/moe_shape.hpp"
#include "ttiom/reader/reader.hpp"

namespace engine = ttiom::engine;

namespace {

const std::filesystem::path portable_dir{TTIOM_CONVERT_PORTABLE_DIR};

engine::DeviceParams params(const char* host_model, const char* cpus, const char* chunk = "prefill.chunk_tokens=512") {
    engine::ConfigOptions o;
    o.model_env = "/env/model.gguf";
    o.host_model_env = host_model;
    engine::Config c(o);
    c.apply_set(cpus);
    c.apply_set(chunk);
    c.finish();
    return engine::device_params(c);
}

ttiom::moe::MoeShape shape_of(const ttiom::GgufSet& set) {
    return {
        .layers = set.layers(),
        .experts = set.experts(),
        .k = 2,
        .dim = static_cast<int>(set.hidden_size()),
        .inter = static_cast<int>(set.intermediate_size()),
        .swiglu_limit = 7.0f};
}

}  // namespace

TEST_SUITE("form_mini") {
    TEST_CASE("lossless MXFP4 from portable GGUF: one slot size, scratch, coded floor, copies_feed_promotions") {
        const ttiom::GgufSet main(portable_dir / "single.gguf");
        const ttiom::moe::MoeShape shape = shape_of(main);
        const ttiom::reader::Reader reader(main, nullptr, {});
        for (const char* cpus : {"host.cpus=4-6", "host.cpus=4-11"}) {
            CAPTURE(cpus);
            const engine::DeviceParams p = params("", cpus);
            REQUIRE(p.host_model.empty());
            const auto form = engine::open_host_form(main, nullptr, shape);
            CHECK(form->copies_feed_promotions());
            const engine::LedgerInputs in = engine::ledger_inputs(p, 0, engine::CapSource::set, main, *form, reader);
            const std::set<std::uint64_t> sizes(in.slot_bytes.begin(), in.slot_bytes.end());
            CHECK(in.slot_bytes.size() == std::size_t(main.layers()) * main.experts());
            CHECK(sizes == std::set<std::uint64_t>{form->slot_bytes(0, 0)});
            CHECK(in.host_form_scratch == form->scratch_bytes(512));
            CHECK(in.host_form_scratch > 0);
            CHECK(reader.lanes(ttiom::reader::Pack::coded) > 0);
            CHECK(in.reserve_floor == reader.lanes(ttiom::reader::Pack::coded) + p.pool.cpus.size());
            CHECK(in.copies_feed_promotions);
        }
    }

    TEST_CASE("lossless MXFP4 at a grown chunk: R and the Host Form's scratch at the resolved R") {
        const ttiom::GgufSet main(portable_dir / "single.gguf");
        const ttiom::moe::MoeShape shape = shape_of(main);
        const ttiom::reader::Reader reader(main, nullptr, {});
        const engine::DeviceParams p = params("", "host.cpus=4-6", "prefill.chunk_tokens=8192");
        const auto form = engine::open_host_form(main, nullptr, shape);
        const engine::LedgerInputs in = engine::ledger_inputs(p, 0, engine::CapSource::set, main, *form, reader);
        CHECK(in.chunk_tokens == 8192);
        CHECK(in.host_form_scratch == form->scratch_bytes(8192));
        CHECK(in.host_form_scratch > form->scratch_bytes(2048));
    }

    TEST_CASE("lossless MXFP4: the CPU check fails the step, naming the missing feature under host_form") {
        namespace hd = ttiom::host::detail;
        const ttiom::GgufSet main(portable_dir / "single.gguf");
        const ttiom::moe::MoeShape shape = shape_of(main);
        CHECK_NOTHROW((void)engine::open_host_form(main, nullptr, shape));
        hd::CpuFeatures fake = hd::detect_cpu_features();
        fake.avx512bf16 = false;
        const hd::ScopedCpuFeatures scoped(fake);
        try {
            (void)engine::open_host_form(main, nullptr, shape);
            FAIL("open_host_form did not throw");
        } catch (const engine::DeviceError& e) {
            const std::string what = e.what();
            CAPTURE(what);
            CHECK(what.rfind("host_form: ", 0) == 0);
            CHECK(what.find("AVX512_BF16") != std::string::npos);
        }
    }
}
