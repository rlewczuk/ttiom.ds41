// SPDX-License-Identifier: Apache-2.0

#include "qwen4/bounds.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

#include "qwen4/detail.hpp"

namespace ttiom::test::qwen4 {

namespace {

// max(floor, factor c), keeping a NaN c (std::max would return the floor).
double floor_max(double floor, double factor, double c) {
    return std::isnan(c) ? std::numeric_limits<double>::quiet_NaN() : std::max(floor, factor * c);
}

[[noreturn]] void no_c(const CeilingReport& report, Mode mode, Phase phase, int layer, std::string_view point) {
    throw std::runtime_error(
        "ceiling report " + report.set() + " " + std::string(name(mode)) + " " + std::string(name(phase)) + " " +
        detail::layer_label(layer) + " " + std::string(point) + ": no c for the bound");
}

}  // namespace

std::optional<double> point_bound(std::string_view point, double c) {
    if (std::find(kReportedOnly.begin(), kReportedOnly.end(), point) != kReportedOnly.end()) {
        return std::nullopt;
    }
    return floor_max(point == "out" || point == "mid" ? kOutFloor : kPointFloor, kPointFactor, c);
}

double untied_bound(const dense::SetStats& c) {
    if (c.rows == 0) {
        return kUntiedFloor;
    }
    return floor_max(kUntiedFloor, kUntiedFactor, static_cast<double>(c.untied) / static_cast<double>(c.rows));
}

ChainedBound chained_bound(const CeilingLogits& c) {
    ChainedBound out{floor_max(kKlFloor, kChainedFactor, c.mean_kl), kTop1Floor, {}};
    if (c.confident > 0) {
        out.top1_disagreement = floor_max(kTop1Floor, kChainedFactor, 1 - c.confident_top1);
    }
    for (std::size_t i = 0; i < c.positions.size() && i < c.margin.size(); ++i) {
        if (c.margin[i] > kConfidentMargin) {
            out.top1_positions.push_back(c.positions[i]);
        }
    }
    return out;
}

double free_kl_bound(double c, double h) {
    return floor_max(kKlFloor, kChainedFactor, std::isnan(h) ? h : std::max(c, h));
}

std::optional<double> point_bound(const CeilingReport& report, Phase phase, int layer, std::string_view point) {
    if (std::find(kReportedOnly.begin(), kReportedOnly.end(), point) != kReportedOnly.end()) {
        return std::nullopt;
    }
    const auto c = phase == Phase::Prefill ? report.point(Mode::PerLayer, std::nullopt, layer, point)
                                           : report.decode_max(Mode::PerLayer, layer, point);
    if (!c) {
        no_c(report, Mode::PerLayer, phase, layer, point);
    }
    return point_bound(point, c->rel_l2);
}

double untied_bound(const CeilingReport& report, Phase phase, int layer, std::string_view point) {
    const auto c = phase == Phase::Prefill ? report.sets(Mode::PerLayer, std::nullopt, layer, point)
                                           : report.sets_decode_max(Mode::PerLayer, layer, point);
    if (!c) {
        no_c(report, Mode::PerLayer, phase, layer, point);
    }
    return untied_bound(*c);
}

ChainedBound chained_bound(const CeilingReport& report, Phase phase) {
    const auto c = report.logits(Mode::Free, phase);
    if (!c) {
        no_c(report, Mode::Free, phase, kTop, "logits");
    }
    return chained_bound(*c);
}

std::string report_line(
    std::string_view what,
    const dense::Metrics& device,
    const std::optional<CeilingPoint>& c,
    std::optional<double> bound) {
    char buf[256];
    std::snprintf(
        buf, sizeof buf, ": rel_l2 %.3e max_abs %.3e pcc %.6f | ceiling", device.rel_l2, device.max_abs, device.pcc);
    std::string out = std::string(what) + buf;
    if (c) {
        std::snprintf(buf, sizeof buf, " rel_l2 %.3e max_abs %.3e", c->rel_l2, c->max_abs);
        out += buf;
    } else {
        out += " —";
    }
    if (!bound) {
        return out + " | reported only";
    }
    std::snprintf(buf, sizeof buf, " | bound %.3e", *bound);
    return out + buf;
}

}  // namespace ttiom::test::qwen4
