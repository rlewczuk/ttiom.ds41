// SPDX-License-Identifier: Apache-2.0

// The registry of Models: the only shared engine code that names one (docs/MODELS.md § 2, § 6.1).

#include <array>
#include <stdexcept>
#include <string>

#include "models/deepseek/model.hpp"
#include "models/qwen4/model.hpp"
#include "ttiom/engine/model.hpp"
#include "ttiom/engram/policy.hpp"

namespace ttiom::engine {

namespace {

std::array<const Model*, 2> models() { return {&models::deepseek::model(), &models::qwen4::model()}; }

template <class Key>
const Model& find(std::string_view value, const char* what, Key key) {
    std::string known;
    for (const Model* m : models()) {
        if ((m->*key)() == value) {
            return *m;
        }
        known += (known.empty() ? "" : ", ") + std::string((m->*key)());
    }
    throw std::invalid_argument(
        std::string(what) + " " + std::string(value) + " is not a Model's (known: " + known + ")");
}

}  // namespace

const Model& model_for_manifest(std::string_view name) { return find(name, "manifest name", &Model::manifest_name); }

const Model& model_by_id(std::string_view id) { return find(id, "Model id", &Model::id); }

void check_engram_policy(const Model& model, const engram::HashPolicy* policy) {
    const int history = policy != nullptr ? policy->history() : 0;
    if (history != model.constants().restore_ids) {
        throw std::invalid_argument(
            "Model " + std::string(model.id()) + ": the Engram policy keeps " + std::to_string(history) +
            " ids, the description " + std::to_string(model.constants().restore_ids));
    }
}

}  // namespace ttiom::engine
