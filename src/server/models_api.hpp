// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "server/router.hpp"

namespace ttiom::server::generation {
class Generation;
}

// GET /v1/models and GET /v1/models/{id} (003-SERVER/CHAT-COMPLETIONS spec § Models): the served names, as owned_by
// "ttiom" with the server's start time.
namespace ttiom::server::models_api {

// The served names (docs/MODELS.md § 6.1 item 5): model.id, or when it is unset ("") the last ready's model, then the
// aliases (one equal to that name is skipped). nullopt: model.id unset and no ready yet.
std::optional<std::vector<std::string>> served_names(
    const std::string& model_id,
    const std::vector<std::string>& aliases,
    const std::optional<std::string>& ready_model);

// Before the served names are known: 503 engine_restarting, Retry-After: 10.
void add_routes(Router& router, const generation::Generation& generation, std::int64_t created);

}  // namespace ttiom::server::models_api
