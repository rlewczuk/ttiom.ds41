// SPDX-License-Identifier: Apache-2.0

// The registry and DeepSeek's description against docs/MODELS.md § 6.1 and the SEAMS/MODEL-IDENTITY Spec's table.

#include <doctest/doctest.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "support/deepseek/dense_model_config.hpp"
#include "models/deepseek/dense/layer_table.hpp"
#include "models/deepseek/dense/model_args.hpp"
#include "models/deepseek/dense/recipe.hpp"
#include "models/deepseek/model.hpp"
#include "ttiom/chat/format.hpp"
#include "ttiom/dense/layer_recipe.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/engine/model.hpp"
#include "ttiom/loader/model_dir.hpp"

namespace {

using ttiom::engine::Model;
using ttiom::engine::model_by_id;
using ttiom::engine::model_for_manifest;
namespace deepseek = ttiom::models::deepseek;

template <class F>
std::string error_of(F f) {
    try {
        f();
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return "";
}

}  // namespace

TEST_CASE("registry: both lookups find DeepSeek") {
    CHECK(&model_for_manifest("DeepSeek-V4.1-Flash-1017") == &deepseek::model());
    CHECK(&model_by_id("deepseek") == &deepseek::model());
}

TEST_CASE("registry: an unknown name or id throws naming it and the known ones") {
    for (const std::string_view unknown : {"Llama-9", "Qwen4-35B-A3B"}) {
        CAPTURE(unknown);
        const std::string what = error_of([&] { (void)model_for_manifest(unknown); });
        CHECK(what.find(unknown) != std::string::npos);
        CHECK(what.find("(known: DeepSeek-V4.1-Flash-1017)") != std::string::npos);
    }
    for (const std::string_view unknown : {"llama", "qwen4"}) {
        CAPTURE(unknown);
        const std::string what = error_of([&] { (void)model_by_id(unknown); });
        CHECK(what.find(unknown) != std::string::npos);
        CHECK(what.find("(known: deepseek)") != std::string::npos);
    }
}

// docs/MODELS.md § 6.1 item 3. Here, not in test_server: the server never links libttiom.
TEST_CASE("registry: every Model's served name has a chat format") {
    for (const char* id : {"deepseek"}) {
        CAPTURE(id);
        CHECK(ttiom::chat::format_for(model_by_id(id).served_name()) != nullptr);
    }
}

TEST_CASE("DeepSeek: names, limits and constants") {
    const deepseek::Model& m = deepseek::model();
    CHECK(m.id() == "deepseek");
    CHECK(m.served_name() == "deepseek-v4.1-flash");
    CHECK(m.manifest_name() == "DeepSeek-V4.1-Flash-1017");
    CHECK(m.limits().max_context == 131072);
    CHECK(m.limits().chunk_granule == 32);
    CHECK(m.limits().chunk_granule_above == 256);
    CHECK(m.limits().host_forms == std::vector<std::string>{"iq2_xs", "mxfp4"});
    CHECK(m.constants().layers == 40);
    CHECK(m.constants().experts == 384);
    CHECK(m.constants().k == 6);
    CHECK(m.constants().restore_ids == 3);
}

TEST_CASE("DeepSeek: the MoeShape of its ModelArgs and fixed values") {
    const auto args = ttiom::models::deepseek::ModelArgs::parse(ttiom::test::dense::kModelConfigJson);
    const ttiom::moe::MoeShape s = deepseek::moe_shape_of(args, deepseek::model().constants());
    CHECK(s.layers == 40);
    CHECK(s.experts == 384);
    CHECK(s.k == 6);
    CHECK(s.dim == 5120);
    CHECK(s.inter == 2304);
    CHECK(s.swiglu_limit == 10.0F);
    CHECK(s.round_fp8);
}

TEST_CASE("DeepSeek: a ModelArgs value unequal to its fixed value is an invalid_argument naming both") {
    const auto args = ttiom::models::deepseek::ModelArgs::parse(ttiom::test::dense::kModelConfigJson);
    const auto refused =
        [&](void (*edit)(ttiom::models::deepseek::ModelArgs&), const char* key, const char* fixed, const char* pack) {
            CAPTURE(key);
            ttiom::models::deepseek::ModelArgs a = args;
            edit(a);
            try {
                (void)deepseek::moe_shape_of(a, deepseek::model().constants());
                FAIL("no throw");
            } catch (const std::invalid_argument& e) {
                const std::string what = e.what();
                CHECK(what.find(key) != std::string::npos);
                CHECK(what.find(fixed) != std::string::npos);
                CHECK(what.find(pack) != std::string::npos);
            }
        };
    refused([](ttiom::models::deepseek::ModelArgs& a) { a.n_routed_experts = 256; }, "n_routed_experts", "384", "256");
    refused([](ttiom::models::deepseek::ModelArgs& a) { a.n_layers = 43; }, "n_layers", "40", "43");
    refused([](ttiom::models::deepseek::ModelArgs& a) { a.n_activated_experts = 8; }, "n_activated_experts", "6", "8");
}

TEST_CASE("DeepSeek's recipe: the RecipeShape of its ModelArgs, with and without prefill.layer_skip") {
    const auto args = ttiom::models::deepseek::ModelArgs::parse(ttiom::test::dense::kModelConfigJson);
    const deepseek::Recipe plain(args, ttiom::dense::Config{}, deepseek::model(), {});
    const ttiom::dense::RecipeShape& s = plain.shape();
    CHECK(s.moe.layers == 40);
    CHECK(s.moe.experts == 384);
    CHECK(s.moe.k == 6);
    CHECK(s.moe.dim == 5120);
    CHECK(s.moe.inter == 2304);
    CHECK(s.vocab == 129280);
    CHECK(s.skip_source == -1);
    CHECK(s.skip_tail == 0);
    CHECK(plain.engram_layers() == std::vector<int>{1, 14});

    const deepseek::Recipe skipping(args, ttiom::dense::Config{.layer_skip = true}, deepseek::model(), {});
    const ttiom::models::deepseek::SkipLayout layout = ttiom::models::deepseek::skip_layout(args);
    CHECK(skipping.shape().skip_source == layout.source);
    CHECK(skipping.shape().skip_tail == layout.tail);
}

TEST_CASE("DeepSeek's recipe check: experts, k or a KV source unlike the Model's is an invalid_argument naming both") {
    const auto args = ttiom::models::deepseek::ModelArgs::parse(ttiom::test::dense::kModelConfigJson);
    const auto refused = [&](void (*edit)(ttiom::models::deepseek::ModelArgs&), std::vector<std::string> named) {
        ttiom::models::deepseek::ModelArgs a = args;
        edit(a);
        try {
            deepseek::check_recipe(ttiom::dense::Config{}, a, deepseek::model());
            FAIL("no throw");
        } catch (const std::invalid_argument& e) {
            const std::string what = e.what();
            for (const std::string& n : named) {
                CAPTURE(what);
                CHECK(what.find(n) != std::string::npos);
            }
        }
    };
    refused(
        [](ttiom::models::deepseek::ModelArgs& a) { a.n_routed_experts = 256; }, {"n_routed_experts", "256", "384"});
    refused(
        [](ttiom::models::deepseek::ModelArgs& a) { a.n_activated_experts = 8; }, {"n_activated_experts", "8", "6"});
    // A source moved to another layer of the same ratio, and one re-ratioed: LayerTable::build would take both.
    refused(
        [](ttiom::models::deepseek::ModelArgs& a) { a.kv_source_layers[0] = 3; }, {"KV source 0", "(3, 2)", "(2, 2)"});
    refused(
        [](ttiom::models::deepseek::ModelArgs& a) { a.compress_ratios[20] = 4; },
        {"KV source 3", "(20, 4)", "(20, 1)"});
    CHECK_NOTHROW(deepseek::check_recipe(ttiom::dense::Config{}, args, deepseek::model()));
}

TEST_CASE("DeepSeek's recipe check: context_length over the Model's max_context") {
    const auto args = ttiom::models::deepseek::ModelArgs::parse(ttiom::test::dense::kModelConfigJson);
    try {
        deepseek::check_recipe(ttiom::dense::Config{.context_length = 131'073}, args, deepseek::model());
        FAIL("no throw");
    } catch (const std::invalid_argument& e) {
        const std::string what = e.what();
        CHECK(what.find("131073") != std::string::npos);
        CHECK(what.find("131072") != std::string::npos);
    }
}

TEST_CASE("DeepSeek: KV sources and the window ring") {
    const deepseek::KvSources& kv = deepseek::model().kv_sources();
    CHECK(kv.sources == std::vector<std::pair<int, int>>{{2, 2}, {8, 2}, {14, 2}, {20, 1}});
    CHECK(kv.ring_layers == 40);
    CHECK(kv.ring_positions == 127);
}

TEST_CASE("DeepSeek: the four hardware rows") {
    const auto& rows = deepseek::model().hardware_rows();
    REQUIRE(rows.size() == 4);
    struct Want {
        int cores, cap_gib;
        const char *name, *form;
        int mx_chunk, mx_sweep;
        bool mx_skip;
        int iq_chunk, iq_sweep;
        bool iq_skip;
    };
    const Want want[] = {
        {8, 128, "8c-128", "mxfp4", 2048, 8192, false, 2048, 8192, false},
        {8, 160, "8c-top", "iq2_xs", 2048, 8192, false, 2048, 2048, true},
        {16, 128, "16c-128", "mxfp4", 2048, 8192, false, 2048, 8192, false},
        {16, 160, "16c-top", "mxfp4", 2048, 8192, false, 4096, 4096, true}};
    for (std::size_t i = 0; i < 4; ++i) {
        const auto& r = rows[i];
        const Want& w = want[i];
        CAPTURE(w.name);
        CHECK(r.cores == w.cores);
        CHECK(r.cap_mib == static_cast<std::uint64_t>(w.cap_gib) * 1024);
        CHECK(r.name == w.name);
        CHECK(r.form == w.form);
        REQUIRE(r.forms.size() == 2);
        const auto check_form =
            [](const ttiom::engine::HardwareForm& f, const char* form, int chunk, int sweep, bool skip) {
                CHECK(f.form == form);
                REQUIRE(f.values.size() == 3);
                CHECK(f.values[0] == std::pair<std::string, nlohmann::json>{"prefill.chunk_tokens", chunk});
                CHECK(f.values[1] == std::pair<std::string, nlohmann::json>{"prefill.sweep_tokens", sweep});
                CHECK(f.values[2] == std::pair<std::string, nlohmann::json>{"prefill.layer_skip", skip});
            };
        check_form(r.forms[0], "mxfp4", w.mx_chunk, w.mx_sweep, w.mx_skip);
        check_form(r.forms[1], "iq2_xs", w.iq_chunk, w.iq_sweep, w.iq_skip);
    }
}

TEST_CASE("DeepSeek: the fake's description and the end ids on its ByteCodec") {
    const deepseek::Model& m = deepseek::model();
    using Specials = std::vector<std::pair<std::string, std::int32_t>>;
    CHECK(
        m.fake_codec().specials == Specials{
                                       {"<｜begin▁of▁sentence｜>", 0},
                                       {"<｜end▁of▁sentence｜>", 1},
                                       {"<｜▁pad▁｜>", 2},
                                       {"<｜User｜>", 259},
                                       {"<｜Assistant｜>", 260},
                                       {"<｜System｜>", 261},
                                       {"<｜latest_reminder｜>", 262},
                                       {"<think>", 263},
                                       {"</think>", 264},
                                       {"｜DSML｜", 265}});
    CHECK(m.fake_codec().held_ids == std::vector<std::int32_t>{0, 2});
    CHECK(m.fake_codec().markup_ids == std::vector<std::int32_t>{63, 50, 37, 265});  // '<', '/', '"' at 3 + b
    const ttiom::engine::ByteCodec codec(m.fake_codec());
    CHECK(codec.vocab() == 266);
    CHECK(m.end_ids(codec) == std::vector<std::int32_t>{1});
}

TEST_CASE("DeepSeek: a codec without its end text is a runtime_error naming it") {
    ttiom::engine::FakeCodec fake = deepseek::model().fake_codec();
    fake.specials[1].first = "<eos>";
    const ttiom::engine::ByteCodec codec(fake);
    try {
        (void)deepseek::model().end_ids(codec);
        FAIL("no throw");
    } catch (const std::runtime_error& e) {
        CHECK(std::string(e.what()).find("<｜end▁of▁sentence｜>") != std::string::npos);
    }
}

// SEAMS/MODEL-FILES' table: DeepSeek's file roles, shape, Prompt Cache files and ledger constants.
TEST_CASE("DeepSeek: the Model Directory's roles and shape") {
    using ttiom::FileRole;
    const ttiom::ModelFiles f = deepseek::model().files();
    CHECK(
        f.required == std::vector<FileRole>{
                          FileRole::device_pack,
                          FileRole::coded_pack,
                          FileRole::engram,
                          FileRole::ista_shards,
                          FileRole::usage_profile});
    CHECK(f.optional == std::vector<FileRole>{FileRole::host_pack});
    CHECK(f.shape.layers == 40);
    CHECK(f.shape.experts == 384);
    CHECK(f.shape.hidden == 5120);
    CHECK(f.shape.intermediate == 2304);
    CHECK(f.shape.ista_tensors == 1008);
}

TEST_CASE("DeepSeek: the Prompt Cache's files per host.form") {
    const Model& m = deepseek::model();
    CHECK(m.kv_files("iq2_xs") == std::vector<std::string>{"device-pack", "coded-pack", "engram", "host-pack"});
    CHECK(m.kv_files("mxfp4") == std::vector<std::string>{"device-pack", "coded-pack", "engram"});
    try {
        (void)m.kv_files("bfp8_b");
        FAIL("no throw");
    } catch (const std::invalid_argument& e) {
        CHECK(std::string(e.what()).find("bfp8_b") != std::string::npos);
        CHECK(std::string(e.what()).find("deepseek") != std::string::npos);
    }
}

TEST_CASE("DeepSeek: the memory ledger's constants") {
    const ttiom::engine::LedgerModel l = deepseek::model().ledger();
    CHECK(l.engram_allowance == 1'000'000'000);
    CHECK(l.fixed_buffers == 1'760'305'696);  // 1,764,500,000 - 4 MiB
    CHECK(l.prefill_per_row == 170'514);
    CHECK(l.sweep_per_row == 76'485);
    CHECK(l.session_token_bytes == 239);
}
