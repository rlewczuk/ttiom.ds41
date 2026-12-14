// SPDX-License-Identifier: Apache-2.0

// DeepSeek's fixed values against the portable GGUF model (headers only, no device), and --print-config on it.
// Suite pack: host_models_pack, NEEDS TTIOM_MODEL.

#include <doctest/doctest.h>

#include <array>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <vector>

#include "models/deepseek/dense/kv_io.hpp"
#include "models/deepseek/dense/layer_table.hpp"
#include "models/deepseek/dense/model_args.hpp"
#include "models/deepseek/model.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/tokenizer.hpp"

namespace {

std::string model_path() {
    const char* path = std::getenv("TTIOM_MODEL");  // NOLINT(concurrency-mt-unsafe): no thread sets it
    REQUIRE(path != nullptr);
    return path;
}

}  // namespace

TEST_SUITE("pack") {
    TEST_CASE("DeepSeek's constants and KV sources equal the GGUF model's ModelArgs and LayerTable") {
        const ttiom::GgufSet gguf(model_path());
        const auto args = ttiom::models::deepseek::ModelArgs::from_gguf(gguf.metadata());
        namespace ds = ttiom::models::deepseek;
        CHECK(ds::kConstants.layers == args.n_layers);
        CHECK(ds::kConstants.experts == args.n_routed_experts);
        CHECK(ds::kConstants.k == args.n_activated_experts);
        const auto table = ds::LayerTable::build(args, 131'072, 2'048);
        std::vector<std::pair<int, int>> sources;
        for (const auto& s : ds::kv_io::sources(table)) {
            sources.emplace_back(s.layer, s.ratio);
        }
        CHECK(ds::kv_sources().sources == sources);
        CHECK(ds::kv_sources().ring_layers == table.num_layers());
        CHECK(ds::kv_sources().ring_positions == ds::kv_io::kRingPositions);
    }

    TEST_CASE("DeepSeek's open_codec on the GGUF model: 129,280 ids, end ids [1], the tokenizer's EOS") {
        const ttiom::GgufSet gguf(model_path());
        namespace ds = ttiom::models::deepseek;
        const std::unique_ptr<ttiom::engine::Codec> codec = ds::open_codec(gguf);
        CHECK(codec->vocab() == 129'280);
        CHECK(ds::end_ids(*codec) == std::vector<std::int32_t>{1});
        const ttiom::Tokenizer tok(gguf.metadata());
        CHECK(ds::end_ids(*codec) == std::vector<std::int32_t>{tok.eos()});
    }

    TEST_CASE("build/ttiom --print-config with --model: exit 0, hardware.model deepseek") {
        const std::string cmd = std::string(TTIOM_BIN) + " --print-config --model '" + model_path() + "'";
        FILE* p = popen(cmd.c_str(), "r");
        REQUIRE(p != nullptr);
        std::string out;
        std::array<char, 4096> buf{};
        while (fgets(buf.data(), buf.size(), p) != nullptr) {
            out += buf.data();
        }
        const int status = pclose(p);
        CHECK(WIFEXITED(status));
        CHECK(WEXITSTATUS(status) == 0);
        const nlohmann::json event = nlohmann::json::parse(out);
        CHECK(event.at("hardware").at("model") == "deepseek");
    }
}
