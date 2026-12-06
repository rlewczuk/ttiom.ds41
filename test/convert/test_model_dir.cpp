// SPDX-License-Identifier: Apache-2.0

// LOADER's C++ reader on the converter's output: the convert_mini_dir fixture
// (make_mini_dir.py) builds the mini Model Directory with ttiom-convert build;
// ModelDir::open runs the quick check and verify_full the full check.

#include <doctest/doctest.h>

#include <algorithm>
#include <filesystem>
#include <map>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>
#include <vector>

#include "mini_model_dir.hpp"
#include "ttiom/loader/model_dir.hpp"

namespace {

const std::filesystem::path mini_dir{TTIOM_CONVERT_MINI_DIR};

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("modeldir: the converter's mini directory opens with its Host Pack and passes the full check") {
        const std::filesystem::path dir = mini_dir / "model";
        const ttiom::ModelDir model = ttiom::ModelDir::open(dir, ttiom::test::mini::files(mini_dir));

        std::map<std::string, std::vector<double>> calls;
        model.verify_full(0, [&](std::string_view file, double done) { calls[std::string(file)].push_back(done); });

        // Every listed file reported, never decreasing, ending with its only 1.0.
        const nlohmann::json manifest = ttiom::test::mini::read_json(dir / "manifest.json");
        std::vector<std::string> listed;
        for (const nlohmann::json& f : manifest["files"]) {
            listed.push_back(f["name"].get<std::string>());
        }
        std::sort(listed.begin(), listed.end());
        std::vector<std::string> reported;
        for (const auto& [file, values] : calls) {
            CAPTURE(file);
            reported.push_back(file);
            REQUIRE(!values.empty());
            CHECK(std::is_sorted(values.begin(), values.end()));
            CHECK(values.back() == 1.0);
            CHECK(std::count(values.begin(), values.end(), 1.0) == 1);
        }
        CHECK(reported == listed);
        CHECK(listed.size() == 9);  // with the Host Pack, which build adds last
        CHECK(model.has_host_pack());
    }
}
