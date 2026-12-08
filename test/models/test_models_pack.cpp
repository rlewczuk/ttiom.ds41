// SPDX-License-Identifier: Apache-2.0

// DeepSeek's fixed values against the real Device Pack (headers only, no device), and --print-config on the real
// Model Directory. Suite pack: host_models_pack, NEEDS TTIOM_MODEL_DIR.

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
#include "ttiom/engine/model.hpp"
#include "ttiom/loader/model_dir.hpp"
#include "ttiom/tokenizer.hpp"

namespace {

std::string model_dir() {
    const char* dir = std::getenv("TTIOM_MODEL_DIR");  // NOLINT(concurrency-mt-unsafe): no thread sets it
    REQUIRE(dir != nullptr);
    return dir;
}

}  // namespace

TEST_SUITE("pack") {
    TEST_CASE("DeepSeek's constants and KV sources equal the Device Pack's ModelArgs and LayerTable") {
        const ttiom::ModelDir dir = ttiom::ModelDir::open(model_dir(), ttiom::engine::model_by_id("deepseek").files());
        const auto args = ttiom::models::deepseek::ModelArgs::parse(
            dir.device_pack().metadata().get<std::string>("ttiom-pack.config.inference"));
        const ttiom::models::deepseek::Model& m = ttiom::models::deepseek::model();
        CHECK(m.constants().layers == args.n_layers);
        CHECK(m.constants().experts == args.n_routed_experts);
        CHECK(m.constants().k == args.n_activated_experts);
        const auto table = ttiom::models::deepseek::LayerTable::build(args, 131'072, 2'048);
        std::vector<std::pair<int, int>> sources;
        for (const auto& s : ttiom::models::deepseek::kv_io::sources(table)) {
            sources.emplace_back(s.layer, s.ratio);
        }
        CHECK(m.kv_sources().sources == sources);
        CHECK(m.kv_sources().ring_layers == table.num_layers());
        CHECK(m.kv_sources().ring_positions == ttiom::models::deepseek::kv_io::kRingPositions);
    }

    TEST_CASE("DeepSeek's open_codec on the Model Directory: 129,280 ids, end ids [1], the tokenizer's EOS") {
        const ttiom::ModelDir dir = ttiom::ModelDir::open(model_dir(), ttiom::engine::model_by_id("deepseek").files());
        const ttiom::models::deepseek::Model& m = ttiom::models::deepseek::model();
        const std::unique_ptr<ttiom::engine::Codec> codec = m.open_codec(dir);
        CHECK(codec->vocab() == 129'280);
        CHECK(m.end_ids(*codec) == std::vector<std::int32_t>{1});
        const ttiom::Tokenizer tok(dir.ista().metadata());
        CHECK(m.end_ids(*codec) == std::vector<std::int32_t>{tok.eos()});
    }

    TEST_CASE("build/ttiom --print-config on the Model Directory: exit 0, hardware.model deepseek") {
        const std::string cmd = std::string(TTIOM_BIN) + " --print-config --model-dir '" + model_dir() + "'";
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
