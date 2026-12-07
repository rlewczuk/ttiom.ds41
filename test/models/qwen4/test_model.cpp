// SPDX-License-Identifier: Apache-2.0

// Qwen's description against 007-QWEN4-35B/QWEN-CODEC's Spec (§ Model description, § Codec and end tokens, § Fake
// Qwen) and docs/MODELS.md § 6.1.

#include <doctest/doctest.h>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "models/qwen4/model.hpp"
#include "tokenizer/tiny_gguf.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/engine/kv_policy.hpp"
#include "ttiom/engine/model.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/model_dir.hpp"

namespace {

namespace qwen4 = ttiom::models::qwen4;
using ttiom::engine::Model;

std::string runtime_error_of(auto f) {
    try {
        f();
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    return "";
}

}  // namespace

TEST_CASE("Qwen: both registry lookups find it") {
    CHECK(&ttiom::engine::model_for_manifest("Qwen4-35B-A3B") == &qwen4::model());
    CHECK(&ttiom::engine::model_by_id("qwen4") == &qwen4::model());
}

TEST_CASE("Qwen: names, limits and constants") {
    const Model& m = qwen4::model();
    CHECK(m.id() == "qwen4");
    CHECK(m.served_name() == "qwen4-35b-a3b");
    CHECK(m.manifest_name() == "Qwen4-35B-A3B");
    CHECK(m.limits().max_context == 1'048'576);
    CHECK(m.limits().chunk_granule == 32);
    CHECK(m.limits().chunk_granule_above == 256);
    CHECK(m.limits().host_forms == std::vector<std::string>{"mxfp4", "bfp8_b"});
    CHECK(m.constants().layers == 40);
    CHECK(m.constants().experts == 256);
    CHECK(m.constants().k == 8);
    CHECK(m.constants().restore_ids == 2);
}

TEST_CASE("Qwen: the Model Directory's roles and shape") {
    using ttiom::FileRole;
    const ttiom::ModelFiles f = qwen4::model().files();
    CHECK(f.required == std::vector<FileRole>{FileRole::device_pack, FileRole::coded_pack, FileRole::engram});
    CHECK(f.optional == std::vector<FileRole>{FileRole::usage_profile, FileRole::coded_pack_bfp8});
    CHECK(f.shape.layers == 40);
    CHECK(f.shape.experts == 256);
    CHECK(f.shape.hidden == 2048);
    CHECK(f.shape.intermediate == 512);
    CHECK(f.shape.ista_tensors == 0);
}

TEST_CASE("Qwen: the Prompt Cache's files per host.form") {
    const Model& m = qwen4::model();
    CHECK(m.kv_files("mxfp4") == std::vector<std::string>{"device-pack", "coded-pack", "engram"});
    CHECK(m.kv_files("bfp8_b") == std::vector<std::string>{"device-pack", "coded-pack-bfp8", "engram"});
    try {
        (void)m.kv_files("iq2_xs");
        FAIL("no throw");
    } catch (const std::invalid_argument& e) {
        CHECK(std::string(e.what()).find("iq2_xs") != std::string::npos);
        CHECK(std::string(e.what()).find("qwen4") != std::string::npos);
    }
}

TEST_CASE("Qwen: the four hardware rows, MXFP4, chunk 2,048 and sweep auto in both forms") {
    const auto& rows = qwen4::model().hardware_rows();
    REQUIRE(rows.size() == 4);
    const std::vector<std::tuple<int, int, std::string>> want{
        {8, 128, "8c-128"}, {8, 160, "8c-top"}, {16, 128, "16c-128"}, {16, 160, "16c-top"}};
    using Values = std::vector<std::pair<std::string, nlohmann::json>>;
    const Values values{{"prefill.chunk_tokens", 2048}, {"prefill.sweep_tokens", "auto"}};
    for (std::size_t i = 0; i < 4; ++i) {
        const auto& [cores, gib, name] = want[i];
        CAPTURE(name);
        CHECK(rows[i].cores == cores);
        CHECK(rows[i].cap_mib == static_cast<std::uint64_t>(gib) * 1024);
        CHECK(rows[i].name == name);
        CHECK(rows[i].form == "mxfp4");
        REQUIRE(rows[i].forms.size() == 2);
        CHECK(rows[i].forms[0].form == "mxfp4");
        CHECK(rows[i].forms[1].form == "bfp8_b");
        CHECK(rows[i].forms[0].values == values);
        CHECK(rows[i].forms[1].values == values);
    }
}

TEST_CASE("Qwen: the memory ledger's estimates") {
    const ttiom::engine::LedgerModel l = qwen4::model().ledger();
    CHECK(l.engram_allowance == 1'000'000'000);
    CHECK(l.fixed_buffers == 729'288'103);
    CHECK(l.prefill_per_row == 62'382);
    CHECK(l.sweep_per_row == 24'770);
    CHECK(l.session_token_bytes == 239);
}

TEST_CASE("Qwen: the fake's description and the end ids on its ByteCodec") {
    const Model& m = qwen4::model();
    using Specials = std::vector<std::pair<std::string, std::int32_t>>;
    CHECK(
        m.fake_codec().specials == Specials{
                                       {"<|endoftext|>", 0},
                                       {"<|im_end|>", 1},
                                       {"<|im_start|>", 2},
                                       {"<think>", 259},
                                       {"</think>", 260},
                                       {"<tool_call>", 261},
                                       {"</tool_call>", 262}});
    CHECK(m.fake_codec().held_ids == std::vector<std::int32_t>{0});
    CHECK(m.fake_codec().markup_ids == std::vector<std::int32_t>{63, 50, 37, 261, 262});  // '<', '/', '"' at 3 + b
    const ttiom::engine::ByteCodec codec(m.fake_codec());
    CHECK(codec.vocab() == 263);
    CHECK_FALSE(codec.joins_strings());
    CHECK(codec.join_start("x 12345") == 6);  // qwen4's rule: each digit a pre-token
    CHECK(m.end_ids(codec) == std::vector<std::int32_t>{1, 0});
}

TEST_CASE("Qwen: a codec without an end text is a runtime_error naming it") {
    ttiom::engine::FakeCodec fake = qwen4::model().fake_codec();
    fake.specials[0].first = "<eot>";
    const ttiom::engine::ByteCodec codec(fake);
    CHECK(runtime_error_of([&] { (void)qwen4::model().end_ids(codec); }).find("<|endoftext|>") != std::string::npos);
}

TEST_CASE("Qwen: the device factories name themselves and QWEN-STACK until it builds them") {
    const Model& m = qwen4::model();
    ttiom::engine::Config device(ttiom::engine::ConfigOptions{.model = &m});
    device.finish();
    for (const auto& [factory, call] : std::vector<std::pair<std::string, std::function<void()>>>{
             {"kv_policy", [&] { (void)m.kv_policy(device); }},
             {"reach_rule", [&] { (void)m.reach_rule(device, 1, 0); }}}) {
        CAPTURE(factory);
        const std::string what = runtime_error_of(call);
        CHECK(what.find(factory) != std::string::npos);
        CHECK(what.find("007-QWEN4-35B/QWEN-STACK") != std::string::npos);
    }
}

TEST_CASE("Qwen: codec_of refuses a header whose pre-tokenizer is not qwen4") {
    const std::string what =
        runtime_error_of([] { (void)qwen4::codec_of(ttiom::test::tokenizer::tiny_vocab().read()); });
    CHECK(what.find("joyai-llm") != std::string::npos);
    CHECK(what.find("qwen4") != std::string::npos);
}

TEST_CASE("Qwen: an end ids lookup on a vocabulary without <|endoftext|> is refused naming it") {
    auto g = ttiom::test::tokenizer::tiny_qwen4_vocab();
    auto tokens = std::get<std::vector<std::string>>(g.values["tokenizer.ggml.tokens"]);
    for (std::string& t : tokens) {
        if (t == "<|endoftext|>") {
            t = "<|eot|>";
        }
    }
    g.values["tokenizer.ggml.tokens"] = tokens;
    const auto codec = qwen4::codec_of(g.read());
    CHECK_FALSE(codec->joins_strings());
    CHECK(runtime_error_of([&] { (void)qwen4::model().end_ids(*codec); }).find("<|endoftext|>") != std::string::npos);
}

#ifdef TTIOM_QWEN4_TOKENIZER_GGUF
TEST_SUITE("qwen4-codec") {
    TEST_CASE("Qwen's codec on the shipped tokenizer: the end ids and the specials' ids") {
        const ttiom::gguf::Reader header(std::filesystem::path(TTIOM_QWEN4_TOKENIZER_GGUF));
        const auto codec = qwen4::codec_of(header);
        CHECK(qwen4::model().end_ids(*codec) == std::vector<std::int32_t>{248046, 248044});
        const std::vector<std::pair<std::string, std::int32_t>> want{
            {"<|im_start|>", 248045},
            {"<|im_end|>", 248046},
            {"<|endoftext|>", 248044},
            {"<think>", 248068},
            {"</think>", 248069},
            {"<tool_call>", 248058},
            {"</tool_call>", 248059}};
        for (const auto& [text, id] : want) {
            CAPTURE(text);
            CHECK(codec->special(text) == id);
        }
    }
}
#endif
