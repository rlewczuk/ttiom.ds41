// SPDX-License-Identifier: Apache-2.0

#include "server/models_api.hpp"

#include <algorithm>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <vector>

#include "server/generation.hpp"
#include "server/http_error.hpp"
#include "server/scheduler.hpp"

namespace ttiom::server::models_api {

using nlohmann::ordered_json;

std::optional<std::vector<std::string>> served_names(
    const std::string& model_id,
    const std::vector<std::string>& aliases,
    const std::optional<std::string>& ready_model) {
    if (model_id.empty() && !ready_model) {
        return std::nullopt;
    }
    std::vector<std::string> names{model_id.empty() ? *ready_model : model_id};
    for (const std::string& a : aliases) {
        if (std::find(names.begin(), names.end(), a) == names.end()) {
            names.push_back(a);
        }
    }
    return names;
}

void add_routes(Router& router, const generation::Generation& generation, std::int64_t created) {
    const auto model = [created](const std::string& id) {
        return ordered_json{{"id", id}, {"object", "model"}, {"created", created}, {"owned_by", "ttiom"}};
    };
    // The names, or the 503 sent.
    const auto names_or_503 = [&generation](Response& r) {
        auto names = generation.served_names();
        if (!names) {
            send_error(r, error_for(Failure{.kind = Failure::Kind::engine_restarting}));
        }
        return names;
    };
    router.add("GET", "/v1/models", [names_or_503, model](const Request&, Response& r) {
        const auto names = names_or_503(r);
        if (!names) {
            return;
        }
        ordered_json data = ordered_json::array();
        for (const std::string& id : *names) {
            data.push_back(model(id));
        }
        r.send(200, "application/json", ordered_json{{"object", "list"}, {"data", std::move(data)}}.dump());
    });
    router.add("GET", "/v1/models/{id*}", [names_or_503, model](const Request& q, Response& r) {
        const auto names = names_or_503(r);
        if (!names) {
            return;
        }
        const std::string& id = q.params.at("id");
        if (std::find(names->begin(), names->end(), id) != names->end()) {
            r.send(200, "application/json", model(id).dump());
            return;
        }
        const generation::ApiError e = generation::model_not_found(id);
        error_response(r, e.status, e.type, e.code, e.param, e.message);
    });
}

}  // namespace ttiom::server::models_api
