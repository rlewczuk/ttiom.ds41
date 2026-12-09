// SPDX-License-Identifier: Apache-2.0

// models::qwen4::kv_format against 007-QWEN4-35B/QWEN-STACK/QSA/KV-FORMAT's Spec (§ Reader): both values from both
// overloads, the absent entry's default tied to the registry, a bad value's error. Host only; writes nothing.

#include <doctest/doctest.h>

#include <initializer_list>
#include <utility>
#include <stdexcept>
#include <string>
#include <vector>

#include "models/qwen4/kv_format.hpp"
#include "models/qwen4/model.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/engine/config.hpp"

namespace {

namespace qwen4 = ttiom::models::qwen4;
using ttiom::engine::Config;
using ttiom::engine::Source;

// A finished fake Qwen Config after the given --set values, without hardware rows (the machine's do not apply).
Config qwen_config(std::initializer_list<const char*> sets) {
    static const std::vector<ttiom::engine::HardwareRow> no_rows;
    Config c(ttiom::engine::ConfigOptions{.fake = true, .hardware_rows = &no_rows, .model = &qwen4::model()});
    for (const char* s : sets) {
        c.apply_set(s);
    }
    c.finish();
    return c;
}

// The recipe's view of c: device_params' copy of its Model's keys.
ttiom::dense::Config dense_of(const Config& c) {
    ttiom::dense::Config d;
    d.model_keys = c.model_keys();
    return d;
}

}  // namespace

TEST_CASE("Qwen kv_format: bfp8_b is BFLOAT8_B and format 2; bf16 is BFLOAT16 and format 3; both overloads agree") {
    const qwen4::KvFormat bfp8{.dtype = ttnn::DataType::BFLOAT8_B, .format = 2};
    const qwen4::KvFormat bf16{.dtype = ttnn::DataType::BFLOAT16, .format = 3};
    for (const auto& [set, want] : std::vector<std::pair<const char*, qwen4::KvFormat>>{
             {"qwen4.kv_format=bfp8_b", bfp8}, {"qwen4.kv_format=bf16", bf16}}) {
        CAPTURE(set);
        const Config c = qwen_config({set});
        CHECK(qwen4::kv_format(c) == want);
        CHECK(qwen4::kv_format(dense_of(c)) == want);
    }
}

TEST_CASE("Qwen kv_format: an empty model_keys gives the registry's default") {
    const Config c = qwen_config({});
    REQUIRE(c.source("qwen4.kv_format") == Source::default_value);
    CHECK(qwen4::kv_format(ttiom::dense::Config{}) == qwen4::kv_format(c));
    CHECK(qwen4::kv_format(dense_of(c)) == qwen4::kv_format(c));
}

TEST_CASE("Qwen kv_format: a bad value throws invalid_argument naming the key and the value") {
    ttiom::dense::Config d;
    d.model_keys.emplace("qwen4.kv_format", "fp8");
    try {
        (void)qwen4::kv_format(d);
        FAIL("no invalid_argument");
    } catch (const std::invalid_argument& e) {
        const std::string what = e.what();
        CHECK(what.find("qwen4.kv_format") != std::string::npos);
        CHECK(what.find("fp8") != std::string::npos);
    }
}
