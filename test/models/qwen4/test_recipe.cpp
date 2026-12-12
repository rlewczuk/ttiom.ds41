// SPDX-License-Identifier: Apache-2.0

// Qwen's Qwen4Args, check_args, shape and Precision (src/models/qwen4/dense/), host only. Suite `host`: a committed
// copy of the real config.json's text_config fields, mutated one field per case, and the mini Qwen directory's Device
// Pack (loader_fixtures). Suite `config`: $TTIOM_QWEN4_CHECKPOINT_DIR/config.json (read only).

#include <doctest/doctest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include <nlohmann/json.hpp>

#include "models/qwen4/dense/args.hpp"
#include "models/qwen4/dense/dram_sharded_table.hpp"
#include "models/qwen4/dense/precision.hpp"
#include "models/qwen4/model.hpp"
#include "real_config.hpp"
#include "test_paths.hpp"
#include "ttiom/dense/layer_recipe.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/loader/device_pack.hpp"
#include "ttiom/loader/model_dir.hpp"

namespace {

using json = nlohmann::json;
using ttiom::models::qwen4::check_args;
using ttiom::models::qwen4::Precision;
using ttiom::models::qwen4::Qwen4Args;
using ttiom::test::qwen4::kConfigJson;

json copy() { return json::parse(kConfigJson); }

Qwen4Args parse(const json& j) { return Qwen4Args::parse(j.dump()); }

// The message of the std::invalid_argument f throws ("" when it throws none).
template <class F>
std::string refusal(F&& f) {
    try {
        f();
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return "";
}

std::vector<int> every_fourth() {
    std::vector<int> v;
    for (int i = 3; i < 40; i += 4) {
        v.push_back(i);
    }
    return v;
}

// gr-math.md's values.
void check_real_values(const Qwen4Args& a) {
    CHECK(a.hidden_size == 2048);
    CHECK(a.hc_count == 4);
    CHECK(a.hc_lowrank == 256);
    CHECK(a.rms_norm_eps == 1e-6);
    CHECK(a.vocab_size == 248320);
    CHECK(a.num_hidden_layers == 40);
    CHECK(a.layer_types.size() == 40);
    CHECK_FALSE(a.tie_word_embeddings);
    CHECK(a.linear_num_key_heads == 16);
    CHECK(a.linear_num_value_heads == 32);
    CHECK(a.linear_key_head_dim == 128);
    CHECK(a.linear_value_head_dim == 128);
    CHECK(a.linear_conv_kernel_dim == 4);
    CHECK(a.num_attention_heads == 16);
    CHECK(a.num_key_value_heads == 2);
    CHECK(a.head_dim == 256);
    CHECK(a.rope_theta == 1e7);
    CHECK(a.partial_rotary_factor == 0.25);
    CHECK(a.output_gate_type == "sigmoid");
    CHECK(a.indexer_n_heads == 4);
    CHECK(a.indexer_kv_heads == 1);
    CHECK(a.indexer_head_dim == 128);
    CHECK(a.indexer_compress_ratio == 4);
    CHECK(a.indexer_budget == 2048);
    CHECK(a.num_experts == 256);
    CHECK(a.num_experts_per_tok == 8);
    CHECK(a.moe_intermediate_size == 512);
    CHECK(a.shared_expert_intermediate_size == 512);
    CHECK(a.hidden_act == "silu");
    CHECK(a.norm_topk_prob);
    CHECK(a.ple_layer_ids == std::vector<int>{2});
    CHECK(a.ple_embed_dim == 2048);
    CHECK(a.ple_conv_kernel_size == 4);
    CHECK(a.ngram_size == 3);
    CHECK(a.heads_per_ngram == 8);
    CHECK(a.ngram_vocab_size_base == 10000000);
    CHECK(a.make_ngram_vocab_size_divisible_by == 512);
    CHECK(a.split_ngram_parts == 128);
    CHECK(a.eos_token_id == 248044);
    CHECK(a.qsa_layers == every_fourth());
    CHECK(a.engram_layers == std::vector<int>{1});
}

void check_real_shape(const Qwen4Args& a) {
    const ttiom::dense::RecipeShape s = ttiom::models::qwen4::shape(a);
    CHECK(s.moe.layers == 40);
    CHECK(s.moe.experts == 256);
    CHECK(s.moe.k == 8);
    CHECK(s.moe.dim == 2048);
    CHECK(s.moe.inter == 512);
    CHECK(s.moe.swiglu_limit == 0.0f);
    CHECK_FALSE(s.moe.round_fp8);
    CHECK(s.vocab == 248320);
    CHECK(s.skip_tail == 0);
    CHECK(s.skip_source == -1);
}

std::string check_refusal(const json& j, std::int64_t context_length = 131072) {
    ttiom::dense::Config config;
    config.context_length = context_length;
    const Qwen4Args args = parse(j);
    return refusal([&] { check_args(args, config, ttiom::models::qwen4::model()); });
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("Qwen4Args: the committed copy parses to the real values") { check_real_values(parse(copy())); }

    TEST_CASE("Qwen4Args: a missing field is refused naming it") {
        for (const char* field :
             {"hidden_size",
              "layer_types",
              "tie_word_embeddings",
              "linear_conv_kernel_dim",
              "output_gate_type",
              "indexer_budget",
              "num_experts_per_tok",
              "ple_layer_ids",
              "eos_token_id",
              "rope_parameters"}) {
            CAPTURE(field);
            json j = copy();
            j["text_config"].erase(field);
            CHECK(refusal([&] { parse(j); }) == std::string("qwen4 config: missing text_config.") + field);
        }
        for (const char* field : {"rope_theta", "partial_rotary_factor"}) {
            CAPTURE(field);
            json j = copy();
            j["text_config"]["rope_parameters"].erase(field);
            CHECK(refusal([&] {
                      parse(j);
                  }) == std::string("qwen4 config: missing text_config.rope_parameters.") + field);
        }
        json j = copy();
        j.erase("text_config");
        CHECK(refusal([&] { parse(j); }) == "qwen4 config: missing text_config");
        CHECK(refusal([] { Qwen4Args::parse("{"); }).starts_with("qwen4 config: "));
    }

    TEST_CASE("Qwen4Args: a mistyped field is refused naming it") {
        const auto mistyped = [](const char* field, const json& value) {
            json j = copy();
            j["text_config"][field] = value;
            return refusal([&] { parse(j); });
        };
        const auto wrong = [](const char* field) {
            return std::string("qwen4 config: text_config.") + field + " has the wrong type";
        };
        CHECK(mistyped("hidden_size", "2048") == wrong("hidden_size"));
        CHECK(mistyped("hidden_size", 2048.5) == wrong("hidden_size"));
        CHECK(mistyped("layer_types", 40) == wrong("layer_types"));
        CHECK(mistyped("layer_types", json::array({1, 2})) == wrong("layer_types"));
        CHECK(mistyped("tie_word_embeddings", 0) == wrong("tie_word_embeddings"));
        CHECK(mistyped("ple_layer_ids", 2) == wrong("ple_layer_ids"));
        CHECK(mistyped("rms_norm_eps", "1e-6") == wrong("rms_norm_eps"));
        CHECK(mistyped("output_gate_type", 1) == wrong("output_gate_type"));
        CHECK(mistyped("rope_parameters", 1) == wrong("rope_parameters"));
        // Out of int's range: get<int> would wrap 4,294,967,336 to 40.
        CHECK(mistyped("num_hidden_layers", std::uint64_t{4294967336}) == wrong("num_hidden_layers"));
        CHECK(mistyped("ple_layer_ids", json::array({std::int64_t{-3000000000}})) == wrong("ple_layer_ids"));
        CHECK(mistyped("hidden_size", std::int64_t{-2147483649}) == wrong("hidden_size"));
        json j = copy();
        j["text_config"]["rope_parameters"]["rope_theta"] = "1e7";
        CHECK(refusal([&] { parse(j); }) == wrong("rope_parameters.rope_theta"));
        j = copy();
        j["text_config"] = json::array();
        CHECK(refusal([&] { parse(j); }) == "qwen4 config: text_config has the wrong type");
    }

    TEST_CASE("check_args: the copy passes, up to the Model's max_context") {
        CHECK(check_refusal(copy()) == "");
        CHECK(check_refusal(copy(), 1048576) == "");
    }

    TEST_CASE("check_args: each refusal names the field and both numbers") {
        const auto with = [](const char* field, const json& value) {
            json j = copy();
            j["text_config"][field] = value;
            return j;
        };
        CHECK(
            check_refusal(with("num_hidden_layers", 39)) ==
            "qwen4: the Device Pack's num_hidden_layers is 39, the Model's 40");
        CHECK(
            check_refusal(with("num_experts", 384)) == "qwen4: the Device Pack's num_experts is 384, the Model's 256");
        CHECK(
            check_refusal(with("num_experts_per_tok", 6)) ==
            "qwen4: the Device Pack's num_experts_per_tok is 6, the Model's 8");
        CHECK(
            check_refusal(with("hidden_size", 5120)) ==
            "qwen4: the Device Pack's hidden_size is 5120, GR's stages' 2048");
        CHECK(check_refusal(with("hc_count", 2)) == "qwen4: the Device Pack's hc_count is 2, GR's stages' 4");
        CHECK(check_refusal(with("hc_lowrank", 128)) == "qwen4: the Device Pack's hc_lowrank is 128, GR's stages' 256");

        json third = copy();
        third["text_config"]["layer_types"][5] = "sliding_attention";
        CHECK(
            check_refusal(third) ==
            "qwen4: the Device Pack's layer_types[5] is sliding_attention, not linear_attention or full_attention");
        json short_types = copy();
        short_types["text_config"]["layer_types"].erase(39);
        CHECK(
            check_refusal(short_types) ==
            "qwen4: the Device Pack's layer_types has 39 entries, its num_hidden_layers 40");
        CHECK(
            check_refusal(with("tie_word_embeddings", true)) ==
            "qwen4: the Device Pack's tie_word_embeddings is true, GR's head needs false");
        CHECK(
            check_refusal(copy(), 1048577) == "qwen4: context_length 1048577 is over the Model's max_context 1048576");
    }

    TEST_CASE("shape: the copy's RecipeShape") { check_real_shape(parse(copy())); }

    TEST_CASE("Qwen4Args::read: the mini Qwen directory's Device Pack") {
        const std::filesystem::path fixtures = TTIOM_LOADER_FIXTURES;
        std::ifstream f(fixtures / "record.json");
        REQUIRE(f);
        const json record = json::parse(f);
        const auto pack =
            ttiom::DevicePack::open(fixtures / record["qwen4"]["dir"].get<std::string>() / "device-pack.gguf");
        const Qwen4Args a = Qwen4Args::read(pack);
        CHECK(a.num_hidden_layers == 4);
        CHECK(a.layer_types.size() == 4);
        CHECK(a.qsa_layers == std::vector<int>{3});
        CHECK(a.engram_layers == std::vector<int>{1});
        CHECK(a.hidden_act == "silu");
        CHECK(a.norm_topk_prob);
    }

    TEST_CASE("open_recipe: the mini Qwen directory is refused for its 4 layers, before any device work") {
        const std::filesystem::path fixtures = TTIOM_LOADER_FIXTURES;
        std::ifstream f(fixtures / "record.json");
        REQUIRE(f);
        const json record = json::parse(f);
        const json& shape = record["qwen4"]["shape"];
        ttiom::ModelFiles files = ttiom::models::qwen4::model().files();
        files.shape.layers = shape["layers"].get<int>();
        files.shape.experts = shape["experts"].get<int>();
        files.shape.hidden = shape["hidden"].get<std::uint32_t>();
        files.shape.intermediate = shape["intermediate"].get<std::uint32_t>();
        const ttiom::ModelDir dir = ttiom::ModelDir::open(fixtures / record["qwen4"]["dir"].get<std::string>(), files);
        CHECK(refusal([&] {
                  (void)ttiom::models::qwen4::model().open_recipe(dir, ttiom::dense::Config{});
              }) == "qwen4: the Device Pack's num_hidden_layers is 4, the Model's 40");
    }

    TEST_CASE("dram_sharded_table: lm_head's chunks fit its dtype, bfp8_b and bf16 (the full-16-bit dense option)") {
        namespace ds = ttiom::dense::ds;
        constexpr ds::Device kBlackhole{.banks = 8, .cores = 110};
        for (const auto [dtype, chunks, chunk_tiles] :
             {std::tuple{ttnn::DataType::BFLOAT8_B, 5U, 1552U}, std::tuple{ttnn::DataType::BFLOAT16, 7U, 1120U}}) {
            CAPTURE(chunks);
            const auto table = ttiom::models::qwen4::dram_sharded_table(dtype);
            const ds::Entry* e = ds::entry(table, "lm_head.weight");
            REQUIRE(e != nullptr);
            CHECK(e->chunks == chunks);
            const ds::Plan p = ds::plan(*e, 2048, 248320, kBlackhole, dtype);  // throws when it does not fit
            CHECK(p.chunks == chunks);
            CHECK(p.chunk_tiles == chunk_tiles);
            CHECK(p.cb_bytes <= ds::kCbBudget);
        }
    }

    TEST_CASE(
        "dram_sharded_table: every Entry plans at both Pack dtypes and both x dtypes; only GR down and the "
        "indexer pad") {
        namespace ds = ttiom::dense::ds;
        constexpr ds::Device kBlackhole{.banks = 8, .cores = 110};
        const auto bf16 = ttnn::DataType::BFLOAT16, bfp8 = ttnn::DataType::BFLOAT8_B;
        struct Weight {
            const char* name;
            std::uint32_t K, N;
            ttnn::DataType pack;   // the default Device Pack's dtype; --dense-bf16's is bf16
            std::uint32_t padded;  // N's tiles as planned on 8 banks
        };
        const std::vector<Weight> weights{
            {"attn_hyper_connection.down_inject.weight", 8192, 384, bf16, 16},
            {"mlp_hyper_connection.down_inject.weight", 8192, 384, bf16, 16},
            {"hyper_connection_mixer.input_mix_weight_down.weight", 8192, 256, bf16, 8},
            {"linear_attn.out_proj.weight", 4096, 2048, bf16, 64},
            {"linear_attn.in_proj_z.weight", 2048, 4096, bfp8, 128},
            {"self_attn.o_proj.weight", 4096, 2048, bf16, 64},
            {"self_attn.k_proj.weight", 2048, 512, bfp8, 16},
            {"self_attn.v_proj.weight", 2048, 512, bfp8, 16},
            {"self_attn.indexer.index_qk_proj.weight", 2048, 640, bfp8, 32},
            {"mlp.shared_expert.gate_proj.weight", 2048, 512, bfp8, 16},
            {"mlp.shared_expert.up_proj.weight", 2048, 512, bfp8, 16},
            {"mlp.shared_expert.down_proj.weight", 512, 2048, bfp8, 64},
        };
        const auto table = ttiom::models::qwen4::dram_sharded_table(bfp8);
        CHECK(table.size() == weights.size() + 1);  // and lm_head
        for (const ds::Entry& e : table) {
            CAPTURE(e.name);
            const bool padding = e.name == "lm_head.weight" || e.name.ends_with("down_inject.weight") ||
                                 e.name == "self_attn.indexer.index_qk_proj.weight";
            CHECK(e.pads == padding);
        }
        for (const Weight& w : weights) {
            CAPTURE(w.name);
            const ds::Entry* e = ds::entry(table, w.name);
            REQUIRE(e != nullptr);
            for (const auto in1 : {w.pack, bf16}) {
                for (const auto in0 : {ttnn::DataType::FLOAT32, bf16}) {
                    CAPTURE(in1);
                    CAPTURE(in0);
                    const ds::Plan p = ds::plan(*e, w.K, w.N, kBlackhole, in1, in0);  // throws when it cannot
                    CHECK(p.chunk_tiles == w.padded);
                    CHECK(p.chunks == 1);
                }
            }
        }
    }

    TEST_CASE("Precision: every subset round-trips") {
        const char* names[] = {"hc", "qsa", "indexer", "router"};
        for (int mask = 0; mask < 16; ++mask) {
            const Precision p{
                .hc = (mask & 1) != 0, .qsa = (mask & 2) != 0, .indexer = (mask & 4) != 0, .router = (mask & 8) != 0};
            std::string text;
            for (int i = 0; i < 4; ++i) {
                if ((mask >> i) & 1) {
                    text += (text.empty() ? "" : ",") + std::string(names[i]);
                }
            }
            CAPTURE(text);
            CHECK(p.str() == text);
            CHECK(Precision::parse(text) == p);
        }
        CHECK(Precision::parse("") == Precision{});
        CHECK(Precision::parse("router,hc") == Precision{.hc = true, .router = true});
        CHECK(Precision::parse("hc,hc") == Precision{.hc = true});
    }

    TEST_CASE("Precision: an unknown part is refused naming it") {
        CHECK(refusal([] { Precision::parse("hc,bogus"); }) == "qwen4 precision: unknown part \"bogus\"");
        CHECK(refusal([] { Precision::parse("hc,"); }) == "qwen4 precision: unknown part \"\"");
        CHECK(refusal([] { Precision::parse("HC"); }) == "qwen4 precision: unknown part \"HC\"");
    }
}

TEST_SUITE("config") {
    TEST_CASE("Qwen4Args: the real config.json holds the copy's values") {
        const auto path = ttiom::test::require_path("TTIOM_QWEN4_CHECKPOINT_DIR") / "config.json";
        std::ifstream f(path);
        REQUIRE_MESSAGE(f, path.string());
        const std::string text{std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
        const Qwen4Args real = Qwen4Args::parse(text);
        CHECK(real == parse(copy()));
        check_real_values(real);
        check_real_shape(real);
        ttiom::dense::Config config;
        CHECK_NOTHROW(check_args(real, config, ttiom::models::qwen4::model()));
    }
}
