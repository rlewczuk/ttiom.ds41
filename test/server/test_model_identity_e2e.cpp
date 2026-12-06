// SPDX-License-Identifier: Apache-2.0

// 007-QWEN4-35B/SEAMS/MODEL-IDENTITY, suite model_identity_e2e: with model.id unset the server serves under the
// engine's ready.model (docs/MODELS.md § 6.1 item 5), on build/ttiom --fake-backend and on the scripted fake.

#include <doctest/doctest.h>

#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "e2e_helpers.hpp"
#include "fake_scripts.hpp"
#include "run_fixture.hpp"

using nlohmann::json;
using ttiom::test::server::check_error;
using ttiom::test::server::ClientResponse;
using ttiom::test::server::InProcess;
using ttiom::test::server::request;
using ttiom::test::server::roundtrip;
using ttiom::test::server::script;
using ttiom::test::server::wait_healthy;

namespace {

const std::string served = "deepseek-v4.1-flash";

std::vector<std::string> listed(const ClientResponse& r) {
    std::vector<std::string> ids;
    const json body = json::parse(r.body);
    for (const json& m : body.at("data")) {
        ids.push_back(m.at("id").get<std::string>());
    }
    return ids;
}

std::string chat(const std::string& model) {
    const json b{
        {"model", model},
        {"messages", {{{"role", "user"}, {"content", "hi"}}}},
        {"max_tokens", 4},
        {"thinking", {{"type", "disabled"}}}};
    return request("POST", "/v1/chat/completions", b.dump());
}

}  // namespace

TEST_SUITE("model_identity_e2e") {
    TEST_CASE("build/ttiom --fake-backend, model.id unset: /v1/models lists ready.model; a chat under it is 200") {
        InProcess s(
            {"engine.command=" + json::array({TTIOM_BIN, "--fake-backend"}).dump(), R"(model.aliases=["short"])"},
            {},
            false);
        wait_healthy(s.port());
        const ClientResponse list = roundtrip(s.port(), request("GET", "/v1/models", ""));
        REQUIRE(list.status == 200);
        CHECK(listed(list) == std::vector<std::string>{served, "short"});
        CHECK(roundtrip(s.port(), request("GET", "/v1/models/" + served, "")).status == 200);
        const ClientResponse r = roundtrip(s.port(), chat(served));
        CAPTURE(r.raw);
        REQUIRE(r.status == 200);
        CHECK(json::parse(r.body).at("model") == served);
        check_error(roundtrip(s.port(), chat("gpt-4o")), 404, "invalid_request_error", "model_not_found", "model");
    }

    TEST_CASE("the scripted fake with a late ready: /v1/models 503 before it, 200 after; a parked other name is 404") {
        InProcess s({}, {script({{"startup", {{"ready_ms", 1000}}}})});
        check_error(
            roundtrip(s.port(), request("GET", "/v1/models", "")),
            503,
            "server_error",
            "engine_restarting",
            std::nullopt,
            true);
        check_error(
            roundtrip(s.port(), request("GET", "/v1/models/" + served, "")),
            503,
            "server_error",
            "engine_restarting",
            std::nullopt,
            true);
        // Sent before ready: parked, then checked against ready.model at arrival.
        check_error(roundtrip(s.port(), chat("gpt-4o")), 404, "invalid_request_error", "model_not_found", "model");
        CHECK(s.sent("generate").empty());
        const ClientResponse list = roundtrip(s.port(), request("GET", "/v1/models", ""));
        REQUIRE(list.status == 200);
        CHECK(listed(list) == std::vector<std::string>{served});
    }

    TEST_CASE("the scripted fake with a late ready: an input_tokens count naming another model is 404") {
        InProcess s({}, {script({{"startup", {{"ready_ms", 1000}}}})});
        // Sent before ready: the name is checked once the count is answered, under ready.model.
        const json b{{"model", "gpt-4o"}, {"input", "hi"}};
        check_error(
            roundtrip(s.port(), request("POST", "/v1/responses/input_tokens", b.dump())),
            404,
            "invalid_request_error",
            "model_not_found",
            "model");
    }

    TEST_CASE("the scripted fake's ready.model names the served model") {
        InProcess s({}, {script({{"startup", {{"ready", {{"model", "other-name"}}}}}})});
        wait_healthy(s.port());
        const ClientResponse list = roundtrip(s.port(), request("GET", "/v1/models", ""));
        CAPTURE(list.raw);
        REQUIRE(list.status == 200);
        CHECK(listed(list) == std::vector<std::string>{"other-name"});
    }
}
