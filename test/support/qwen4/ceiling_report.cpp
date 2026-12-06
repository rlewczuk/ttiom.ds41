// SPDX-License-Identifier: Apache-2.0

#include "qwen4/ceiling_report.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

#include "qwen4/detail.hpp"

namespace ttiom::test::qwen4 {

namespace {

// A number, or the strings "inf", "-inf", "nan".
double number(const nlohmann::json& j) {
    if (j.is_string()) {
        const auto& s = j.get_ref<const std::string&>();
        if (s == "inf") {
            return std::numeric_limits<double>::infinity();
        }
        if (s == "-inf") {
            return -std::numeric_limits<double>::infinity();
        }
        if (s == "nan") {
            return std::numeric_limits<double>::quiet_NaN();
        }
        throw std::runtime_error("not a number: \"" + s + "\"");
    }
    return j.get<double>();
}

std::string phase_key(std::optional<int> decode_step) {
    if (!decode_step) {
        return "prefill";
    }
    char key[32];
    std::snprintf(key, sizeof key, "decode/%02d", *decode_step);
    return key;
}

std::string layer_key(int layer) { return layer == kTop ? "top" : std::to_string(layer); }

std::optional<CeilingPoint> float_point(const nlohmann::json* e) {
    if (e == nullptr || !e->contains("rel_l2")) {
        return std::nullopt;
    }
    return CeilingPoint{number(e->at("rel_l2")), number(e->at("max_abs"))};
}

std::optional<dense::SetStats> set_point(const nlohmann::json* e) {
    if (e == nullptr || !e->contains("unequal")) {
        return std::nullopt;
    }
    return dense::SetStats{
        e->at("rows").get<std::int64_t>(),
        e->at("unequal").get<std::int64_t>(),
        e->at("untied").get<std::int64_t>(),
        number(e->at("gap"))};
}

double untied_fraction(const dense::SetStats& s) {
    return s.rows == 0 ? 0.0 : static_cast<double>(s.untied) / static_cast<double>(s.rows);
}

}  // namespace

std::string_view name(Mode mode) { return mode == Mode::PerLayer ? "per-layer" : "free"; }

std::string_view name(Phase phase) { return phase == Phase::Prefill ? "prefill" : "decode"; }

CeilingReport CeilingReport::open(std::string_view set, const std::filesystem::path& root) {
    CeilingReport r;
    r.set_ = set;
    const auto dir = root / "reports" / "ceiling";
    const auto manifest = detail::read_json(dir / "manifest.json");
    try {
        r.spec_ = manifest.at("ceiling").get<std::string>();
        const auto& entry = manifest.at("sets").at(r.set_);
        const auto path = dir / entry.at("file").get<std::string>();
        r.report_ = detail::read_json(path);
        if (r.report_.at("set") != r.set_) {
            throw std::runtime_error(path.string() + " is the report of " + r.report_.at("set").dump());
        }
        r.report_.at("modes").at(std::string(name(Mode::PerLayer)));
        r.report_.at("modes").at(std::string(name(Mode::Free)));
    } catch (const std::exception& e) {
        throw std::runtime_error("ceiling report of " + r.set_ + " in " + dir.string() + ": " + e.what());
    }
    return r;
}

const nlohmann::json* CeilingReport::entry(
    Mode mode, const std::string& phase, int layer, std::string_view point) const {
    const nlohmann::json* at = &report_.at("modes").at(std::string(name(mode)));
    for (const std::string& k : {std::string("points"), phase, layer_key(layer), std::string(point)}) {
        if (!at->is_object() || !at->contains(k)) {
            return nullptr;
        }
        at = &at->at(k);
    }
    return at;
}

std::vector<std::string> CeilingReport::decode_phases(Mode mode) const {
    std::vector<std::string> out;
    for (const auto& [phase, layers] : report_.at("modes").at(std::string(name(mode))).at("points").items()) {
        if (phase.starts_with("decode/")) {
            out.push_back(phase);  // nlohmann's object keys are sorted: decode/00, decode/01, ...
        }
    }
    return out;
}

std::optional<CeilingPoint> CeilingReport::point(
    Mode mode, std::optional<int> decode_step, int layer, std::string_view point) const {
    return float_point(entry(mode, phase_key(decode_step), layer, point));
}

std::optional<CeilingPoint> CeilingReport::decode_max(Mode mode, int layer, std::string_view point) const {
    std::optional<CeilingPoint> worst;
    for (const std::string& phase : decode_phases(mode)) {
        const auto p = float_point(entry(mode, phase, layer, point));
        if (p && (!worst || (!std::isnan(worst->rel_l2) && (std::isnan(p->rel_l2) || p->rel_l2 > worst->rel_l2)))) {
            worst = p;
        }
    }
    return worst;
}

std::optional<dense::SetStats> CeilingReport::sets(
    Mode mode, std::optional<int> decode_step, int layer, std::string_view point) const {
    return set_point(entry(mode, phase_key(decode_step), layer, point));
}

std::optional<dense::SetStats> CeilingReport::sets_decode_max(Mode mode, int layer, std::string_view point) const {
    std::optional<dense::SetStats> worst;
    for (const std::string& phase : decode_phases(mode)) {
        const auto s = set_point(entry(mode, phase, layer, point));
        if (s && (!worst || untied_fraction(*s) > untied_fraction(*worst))) {
            worst = s;
        }
    }
    return worst;
}

std::optional<CeilingLogits> CeilingReport::logits(Mode mode, Phase phase) const {
    const auto& all = report_.at("modes").at(std::string(name(mode))).at("logits");
    const std::string key(name(phase));
    if (!all.contains(key)) {
        return std::nullopt;
    }
    const auto& e = all.at(key);
    CeilingLogits out{
        e.at("positions").get<std::vector<std::int64_t>>(),
        {},
        number(e.at("mean_kl")),
        number(e.at("max_kl")),
        number(e.at("top1_agreement")),
        e.at("confident").get<std::int64_t>(),
        number(e.at("confident_top1_agreement"))};
    for (const auto& m : e.at("margin")) {
        out.margin.push_back(number(m));
    }
    return out;
}

}  // namespace ttiom::test::qwen4
