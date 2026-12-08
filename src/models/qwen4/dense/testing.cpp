// SPDX-License-Identifier: Apache-2.0

#include "models/qwen4/dense/testing.hpp"

#include <array>
#include <stdexcept>
#include <string>
#include <utility>

namespace ttiom::models::qwen4::testing {

namespace {

// Each lookup: the slot of that interface by name, nullptr for any other name.
std::unique_ptr<Stage>* stage_slot(Slots& s, std::string_view name) {
    for (auto [n, slot] : std::array<std::pair<std::string_view, std::unique_ptr<Stage>*>, 9>{{
             {"gdn", &s.gdn},
             {"qsa", &s.qsa},
             {"ffn_combine", &s.ffn_combine},
             {"shared_expert", &s.shared_expert},
             {"gr_read_attn", &s.gr_read_attn},
             {"gr_write_attn", &s.gr_write_attn},
             {"gr_read_ffn", &s.gr_read_ffn},
             {"gr_write_ffn", &s.gr_write_ffn},
             {"final_mix", &s.final_mix},
         }}) {
        if (n == name) {
            return slot;
        }
    }
    return nullptr;
}
std::unique_ptr<EngramStage>* engram_slot(Slots& s, std::string_view name) {
    return name == "engram" ? &s.engram : nullptr;
}
std::unique_ptr<dense::RouterStage>* router_slot(Slots& s, std::string_view name) {
    return name == "router" ? &s.router : nullptr;
}
std::unique_ptr<dense::HeadStage>* head_slot(Slots& s, std::string_view name) {
    return name == "head" ? &s.head : nullptr;
}

template <typename T>
void put(Slots& s, std::unique_ptr<T>* slot, std::string_view name, std::unique_ptr<T> stage, const char* kind) {
    if (slot == nullptr) {
        const bool other = stage_slot(s, name) != nullptr || engram_slot(s, name) != nullptr ||
                           router_slot(s, name) != nullptr || head_slot(s, name) != nullptr;
        throw std::invalid_argument(
            other ? "qwen4 testing: slot " + std::string(name) + " is not a " + kind + " slot"
                  : "qwen4 testing: no slot " + std::string(name));
    }
    *slot = std::move(stage);
}

}  // namespace

void set_slot(Program& p, std::string_view name, std::unique_ptr<Stage> stage) {
    put(p.slots(), stage_slot(p.slots(), name), name, std::move(stage), "Stage");
}

void set_slot(Program& p, std::string_view name, std::unique_ptr<EngramStage> stage) {
    put(p.slots(), engram_slot(p.slots(), name), name, std::move(stage), "EngramStage");
}

void set_slot(Program& p, std::string_view name, std::unique_ptr<dense::RouterStage> stage) {
    put(p.slots(), router_slot(p.slots(), name), name, std::move(stage), "RouterStage");
}

void set_slot(Program& p, std::string_view name, std::unique_ptr<dense::HeadStage> stage) {
    put(p.slots(), head_slot(p.slots(), name), name, std::move(stage), "HeadStage");
}

}  // namespace ttiom::models::qwen4::testing
