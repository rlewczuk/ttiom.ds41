// SPDX-License-Identifier: Apache-2.0

// The registry of Models: the only shared engine code that names one (docs/MODELS.md § 2, § 6.1).

#include <array>
#include <stdexcept>
#include <string>

#include "models/deepseek/model.hpp"
#include "ttiom/engine/model.hpp"

namespace ttiom::engine {

namespace {

std::array<const Model*, 1> models() { return {&models::deepseek::model()}; }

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

}  // namespace ttiom::engine
