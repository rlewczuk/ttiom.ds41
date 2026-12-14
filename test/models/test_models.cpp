// SPDX-License-Identifier: Apache-2.0

// DeepSeek's constants, recipe checks, hardware rows, fake codec, model files, KV files, and memory ledger.

#include <doctest/doctest.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "models/deepseek/dense/layer_table.hpp"
#include "models/deepseek/dense/model_args.hpp"
#include "models/deepseek/dense/recipe.hpp"
#include "models/deepseek/model.hpp"
#include "support/deepseek/dense_model_config.hpp"
#include "ttiom/chat/format.hpp"
#include "ttiom/dense/stage.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/loader/model_dir.hpp"

namespace {

namespace deepseek = ttiom::models::deepseek;

}  // namespace

// Model identity checks. Here, not in test_server: the server never links libttiom.
TEST_CASE("DeepSeek: served name matches the chat format") {
    CHECK(deepseek::kServedName == ttiom::chat::served_model);
}

TEST_CASE("DeepSeek: names, limits and constants") {
    CHECK(deepseek::kModelId == "deepseek");
    CHECK(deepseek::kServedName == "deepseek-v4.1-flash");
    CHECK(deepseek::kManifestName == "DeepSeek-V4.1-Flash-1017");
    CHECK(deepseek::kMaxContext == 131072);
    CHECK(deepseek::kChunkGranule == 32);
    CHECK(deepseek::kChunkGranuleAbove == 256);
    CHECK(deepseek::kConstants.layers == 40);
    CHECK(deepseek::kConstants.experts == 384);
    CHECK(deepseek::kConstants.k == 6);
    CHECK(deepseek::kConstants.restore_ids == 3);
}

TEST_CASE("DeepSeek: the MoeShape of its ModelArgs and fixed values") {
    const auto args = ttiom::models::deepseek::ModelArgs::parse(ttiom::test::dense::kModelConfigJson);
    const ttiom::moe::MoeShape s = deepseek::moe_shape_of(args);
    CHECK(s.layers == 40);
    CHECK(s.experts == 384);
    CHECK(s.k == 6);
    CHECK(s.dim == 5120);
    CHECK(s.inter == 2304);
    CHECK(s.swiglu_limit == 10.0F);
}

TEST_CASE("DeepSeek: a ModelArgs value unequal to its fixed value is an invalid_argument naming both") {
    const auto args = ttiom::models::deepseek::ModelArgs::parse(ttiom::test::dense::kModelConfigJson);
    const auto refused =
        [&](void (*edit)(ttiom::models::deepseek::ModelArgs&), const char* key, const char* fixed, const char* pack) {
            CAPTURE(key);
            ttiom::models::deepseek::ModelArgs a = args;
            edit(a);
            try {
                (void)deepseek::moe_shape_of(a);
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

TEST_CASE("DeepSeek's recipe: the shape of its ModelArgs, with and without prefill.layer_skip") {
    const auto args = ttiom::models::deepseek::ModelArgs::parse(ttiom::test::dense::kModelConfigJson);
    const deepseek::Recipe plain(args, ttiom::dense::Config{}, {});
    const ttiom::moe::MoeShape& moe = plain.moe_shape();
    CHECK(moe.layers == 40);
    CHECK(moe.experts == 384);
    CHECK(moe.k == 6);
    CHECK(moe.dim == 5120);
    CHECK(moe.inter == 2304);
    CHECK(plain.logits_width() == 129280);
    CHECK(plain.skip_source() == -1);
    CHECK(plain.layer_skip_tail() == 0);
    CHECK(plain.engram_layers() == std::vector<int>{1, 14});

    const deepseek::Recipe skipping(args, ttiom::dense::Config{.layer_skip = true}, {});
    const ttiom::models::deepseek::SkipLayout layout = ttiom::models::deepseek::skip_layout(args);
    CHECK(skipping.skip_source() == layout.source);
    CHECK(skipping.layer_skip_tail() == layout.tail);
}

TEST_CASE("DeepSeek's recipe check: experts, k or a KV source unlike DeepSeek's is an invalid_argument naming both") {
    const auto args = ttiom::models::deepseek::ModelArgs::parse(ttiom::test::dense::kModelConfigJson);
    const auto refused = [&](void (*edit)(ttiom::models::deepseek::ModelArgs&), std::vector<std::string> named) {
        ttiom::models::deepseek::ModelArgs a = args;
        edit(a);
        try {
            deepseek::check_recipe(ttiom::dense::Config{}, a);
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
    CHECK_NOTHROW(deepseek::check_recipe(ttiom::dense::Config{}, args));
}

TEST_CASE("DeepSeek's recipe check: context_length over max_context") {
    const auto args = ttiom::models::deepseek::ModelArgs::parse(ttiom::test::dense::kModelConfigJson);
    try {
        deepseek::check_recipe(ttiom::dense::Config{.context_length = 131'073}, args);
        FAIL("no throw");
    } catch (const std::invalid_argument& e) {
        const std::string what = e.what();
        CHECK(what.find("131073") != std::string::npos);
        CHECK(what.find("131072") != std::string::npos);
    }
}

TEST_CASE("DeepSeek: KV sources and the window ring") {
    const deepseek::KvSources& kv = deepseek::kv_sources();
    CHECK(kv.sources == std::vector<std::pair<int, int>>{{2, 2}, {8, 2}, {14, 2}, {20, 1}});
    CHECK(kv.ring_layers == 40);
    CHECK(kv.ring_positions == 127);
}

TEST_CASE("DeepSeek: the four hardware rows") {
    const auto& rows = deepseek::hardware_rows();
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
    using Specials = std::vector<std::pair<std::string, std::int32_t>>;
    CHECK(
        deepseek::fake_codec().specials == Specials{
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
    CHECK(deepseek::fake_codec().held_ids == std::vector<std::int32_t>{0, 2});
    CHECK(deepseek::fake_codec().markup_ids == std::vector<std::int32_t>{63, 50, 37, 265});  // '<', '/', '"' at 3 + b
    const ttiom::engine::ByteCodec codec(deepseek::fake_codec());
    CHECK(codec.vocab() == 266);
    CHECK(deepseek::end_ids(codec) == std::vector<std::int32_t>{1});
}

TEST_CASE("DeepSeek: a codec without its end text is a runtime_error naming it") {
    ttiom::engine::FakeCodec fake = deepseek::fake_codec();
    fake.specials[1].first = "<eos>";
    const ttiom::engine::ByteCodec codec(fake);
    try {
        (void)deepseek::end_ids(codec);
        FAIL("no throw");
    } catch (const std::runtime_error& e) {
        CHECK(std::string(e.what()).find("<｜end▁of▁sentence｜>") != std::string::npos);
    }
}

// SEAMS/MODEL-FILES' table: DeepSeek's file roles, shape, Prompt Cache files and ledger constants.
TEST_CASE("DeepSeek: the Model Directory's roles and shape") {
    using ttiom::FileRole;
    const ttiom::ModelFiles f = deepseek::model_files();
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
    CHECK(deepseek::kv_files("iq2_xs") == std::vector<std::string>{"device-pack", "coded-pack", "engram", "host-pack"});
    CHECK(deepseek::kv_files("mxfp4") == std::vector<std::string>{"device-pack", "coded-pack", "engram"});
    try {
        (void)deepseek::kv_files("unknown_form");
        FAIL("no throw");
    } catch (const std::invalid_argument& e) {
        CHECK(std::string(e.what()).find("unknown_form") != std::string::npos);
        CHECK(std::string(e.what()).find("deepseek") != std::string::npos);
    }
}

TEST_CASE("DeepSeek: the memory ledger's constants") {
    const ttiom::engine::LedgerModel l = deepseek::ledger();
    CHECK(l.engram_allowance == 1'000'000'000);
    CHECK(l.fixed_buffers == 1'760'305'696);  // 1,764,500,000 - 4 MiB
    CHECK(l.prefill_per_row == 170'514);
    CHECK(l.sweep_per_row == 76'485);
    CHECK(l.session_token_bytes == 239);
}
