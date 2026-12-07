// SPDX-License-Identifier: Apache-2.0

#include "qwen4/golden.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <nlohmann/json.hpp>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "qwen4/detail.hpp"
#include "test_paths.hpp"

namespace ttiom::test::qwen4 {

namespace {

bool has(const RefDump& dump, const std::string& name) {
    const auto names = dump.names();
    return std::find(names.begin(), names.end(), name) != names.end();
}

std::int64_t row_size_of(const std::vector<std::int64_t>& shape) {
    return shape.empty() ? 1 : std::accumulate(shape.begin() + 1, shape.end(), std::int64_t{1}, std::multiplies<>());
}

// Rows [row, row + n) of an F32 point appended to out; the caller has checked the point exists.
void append_float(
    const RefDump& dump, const std::string& name, std::int64_t row, std::int64_t n, std::vector<float>& out) {
    if (dump.dtype(name) != "F32") {
        throw std::runtime_error("the point is " + dump.dtype(name) + ", not F32");
    }
    const std::int64_t size = row_size_of(dump.shape(name));
    const auto d =
        dump.data<float>(name).subspan(static_cast<std::size_t>(row * size), static_cast<std::size_t>(n * size));
    out.insert(out.end(), d.begin(), d.end());
}

// Rows [row, row + n) of an I32 or I64 point appended to out.
void append_index(
    const RefDump& dump, const std::string& name, std::int64_t row, std::int64_t n, std::vector<std::int64_t>& out) {
    const std::int64_t size = row_size_of(dump.shape(name));
    const auto begin = static_cast<std::size_t>(row * size), count = static_cast<std::size_t>(n * size);
    const std::string& dtype = dump.dtype(name);
    if (dtype == "I32") {
        for (std::int32_t x : dump.data<std::int32_t>(name).subspan(begin, count)) {
            out.push_back(x);
        }
    } else if (dtype == "I64") {
        const auto d = dump.data<std::int64_t>(name).subspan(begin, count);
        out.insert(out.end(), d.begin(), d.end());
    } else {
        throw std::runtime_error("the point is " + dtype + ", not I32 or I64");
    }
}

std::int64_t rows_of(const std::vector<std::int64_t>& shape) { return shape.empty() ? 1 : shape[0]; }

std::string phase_name(int step) {
    if (step < 0) {
        return "prefill";
    }
    char buf[32];
    std::snprintf(buf, sizeof buf, "decode/%02d", step);
    return buf;
}

std::string state_name(std::int64_t R) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "state/%05lld", static_cast<long long>(R));
    return buf;
}

std::string layer_file(int layer) {
    if (layer == kTop) {
        return "top.safetensors";
    }
    char buf[32];
    std::snprintf(buf, sizeof buf, "L%02d.safetensors", layer);
    return buf;
}

std::string layer_key(int layer) {
    if (layer == kTop) {
        return "top";
    }
    char buf[16];
    std::snprintf(buf, sizeof buf, "L%02d", layer);
    return buf;
}

}  // namespace

std::filesystem::path refdata_qwen4_dir() {
    const auto dir = require_path("TTIOM_DATA_DIR") / "refdata-qwen4";
    if (!std::filesystem::is_directory(dir)) {
        throw std::runtime_error(
            dir.string() + " is not a directory: TTIOM_DATA_DIR must hold refdata-qwen4/ (docs/REFDATA.md)");
    }
    return dir;
}

bool golden_listed(const std::filesystem::path& root, std::string_view set) {
    std::ifstream in(root / "SHA256SUMS");
    const std::string want = "  model/" + std::string(set) + "/manifest.json";
    std::string line;
    while (std::getline(in, line)) {
        if (line.size() > want.size() && line.ends_with(want)) {
            return true;
        }
    }
    return false;
}

Golden Golden::open(std::string_view set, const std::filesystem::path& root) {
    Golden g;
    g.set_ = set;
    g.dir_ = root / "model" / g.set_;
    if (!std::filesystem::is_directory(g.dir_)) {
        throw std::runtime_error("no golden set " + g.set_ + ": " + g.dir_.string() + " is not a directory");
    }
    const auto manifest = detail::read_json(g.dir_ / "manifest.json");
    const auto ids = detail::read_json(g.dir_ / "ids.json");
    try {
        g.n_tokens_ = manifest.at("prompt").at("n_tokens").get<std::int64_t>();
        g.n_decode_ = manifest.at("prompt").at("n_decode").get<int>();
        const auto prompt = ids.at("prompt").get<std::vector<std::int32_t>>();
        const auto decode = ids.at("decode").get<std::vector<std::int32_t>>();
        if (static_cast<std::int64_t>(prompt.size()) != g.n_tokens_ ||
            static_cast<std::int64_t>(decode.size()) < g.n_decode_) {
            throw std::runtime_error("ids.json does not hold n_tokens and n_decode ids");
        }
        g.tokens_ = prompt;
        g.tokens_.insert(g.tokens_.end(), decode.begin(), decode.begin() + g.n_decode_);
        for (const auto& c : manifest.at("calls")) {
            g.calls_.emplace_back(c.at(0).get<std::int64_t>(), c.at(1).get<std::int64_t>());
        }
        g.state_at_ = manifest.at("state_at").get<std::vector<std::int64_t>>();
        for (const auto& [phase, layers] : manifest.at("select").items()) {
            for (const auto& [layer, points] : layers.items()) {
                auto& out = g.select_[phase][layer];
                for (const auto& [point, first_pos] : points.items()) {
                    out.push_back(point);
                }
            }
        }
    } catch (const std::exception& e) {
        throw std::runtime_error("golden set " + g.set_ + ": " + e.what());
    }
    return g;
}

std::vector<std::string> Golden::points(int layer, bool decode) const {
    const auto phase = select_.find(decode ? "decode" : "prefill");
    if (phase == select_.end()) {
        return {};
    }
    const auto it = phase->second.find(layer_key(layer));
    return it == phase->second.end() ? std::vector<std::string>{} : it->second;
}

std::string Golden::where(const std::string& phase, int layer, std::string_view point) const {
    return set_ + " " + phase + " " + detail::layer_label(layer) + " " + std::string(point);
}

std::filesystem::path Golden::path(int step, int layer) const {
    return step < 0 ? dir_ / "prefill" / layer_file(layer)
                    : dir_ / "decode" / phase_name(step).substr(7) / layer_file(layer);
}

const RefDump* Golden::file(int step, int layer) const {
    const auto key = std::pair{step, layer};
    if (const auto it = files_.find(key); it != files_.end()) {
        return &it->second;
    }
    const auto p = path(step, layer);
    if (!std::filesystem::is_regular_file(p)) {
        return nullptr;
    }
    return &files_.emplace(key, RefDump::open(p)).first->second;
}

Golden::Place Golden::place(int layer, std::string_view point, std::int64_t p, bool required) const {
    const int step = p < n_tokens_ ? -1 : static_cast<int>(p - n_tokens_);
    const std::string name(point);
    auto fail = [&](const std::string& what) -> Place {
        if (!required) {
            return {nullptr, 0};
        }
        throw std::runtime_error(
            where(phase_name(step), layer, point) + " position " + std::to_string(p) + ": " + what + " (" +
            path(step, layer).string() + ")");
    };
    if (p < 0 || p >= end()) {
        return fail("outside the set's positions 0.." + std::to_string(end() - 1));
    }
    const RefDump* f = file(step, layer);
    if (f == nullptr) {
        return fail("no such file");
    }
    if (!has(*f, name)) {
        return fail("the file has no such point");
    }
    std::int64_t first_pos = 0;
    try {
        first_pos = std::stoll(f->metadata("first_pos." + name));
    } catch (const std::out_of_range&) {
        first_pos = std::stoll(f->metadata("first_pos"));
    }
    const std::int64_t row = p - first_pos, rows = rows_of(f->shape(name));
    if (row < 0 || row >= rows) {
        return fail(
            "not held: the file holds positions " + std::to_string(first_pos) + ".." +
            std::to_string(first_pos + rows - 1));
    }
    return {f, row};
}

bool Golden::holds(int layer, std::string_view point, std::int64_t first, std::int64_t count) const {
    try {
        for (std::int64_t p = first; p < first + count; ++p) {
            if (place(layer, point, p, false).file == nullptr) {
                return false;
            }
        }
        return count >= 0;
    } catch (const std::exception&) {
        return false;
    }
}

template <class T, class Read>
HostTensor<T> Golden::gather(
    int layer, std::string_view point, std::int64_t first, std::int64_t count, Read&& read) const {
    const std::string name(point);
    HostTensor<T> out{{count}, {}};
    for (std::int64_t p = first; p < first + count;) {
        const Place at = place(layer, point, p, true);
        const auto& shape = at.file->shape(name);
        auto fail = [&](const std::string& what) {
            throw std::runtime_error(
                where(phase_name(p < n_tokens_ ? -1 : static_cast<int>(p - n_tokens_)), layer, point) + " position " +
                std::to_string(p) + ": " + what + " (" + at.file->path().string() + ")");
        };
        if (p == first) {
            out.shape.insert(out.shape.end(), shape.begin() + 1, shape.end());
            out.data.reserve(static_cast<std::size_t>(count * out.row_size()));
        } else if (!std::equal(shape.begin() + 1, shape.end(), out.shape.begin() + 1, out.shape.end())) {
            fail("the row width differs from the earlier positions'");
        }
        // the rest of this file's rows in one copy
        const std::int64_t n = std::min(first + count - p, rows_of(shape) - at.row);
        try {
            read(*at.file, name, at.row, n, out.data);
        } catch (const std::runtime_error& e) {
            fail(e.what());
        }
        p += n;
    }
    return out;
}

HostTensor<float> Golden::rows(int layer, std::string_view point, std::int64_t first, std::int64_t count) const {
    return gather<float>(layer, point, first, count, append_float);
}

HostTensor<std::int64_t> Golden::index_rows(
    int layer, std::string_view point, std::int64_t first, std::int64_t count) const {
    return gather<std::int64_t>(layer, point, first, count, append_index);
}

HostTensor<float> Golden::kv(int layer, std::string_view point, std::int64_t first, std::int64_t count) const {
    if (point != "qsa.k" && point != "qsa.v") {
        throw std::runtime_error(
            where("prefill", layer, point) + ": kv reads qsa.k or qsa.v (" + path(-1, layer).string() + ")");
    }
    return rows(layer, point, first, count);
}

const RefDump& Golden::state_file(std::int64_t R, int layer, std::string_view point) const {
    const auto file_path = dir_ / state_name(R) / layer_file(layer);
    auto fail = [&](const std::string& what) {
        throw std::runtime_error(where(state_name(R), layer, point) + ": " + what + " (" + file_path.string() + ")");
    };
    if (std::find(state_at_.begin(), state_at_.end(), R) == state_at_.end()) {
        fail("R is not in the set's state_at");
    }
    const auto key = std::pair{R, layer};
    auto it = state_files_.find(key);
    if (it == state_files_.end()) {
        if (!std::filesystem::is_regular_file(file_path)) {
            fail("no such file");
        }
        it = state_files_.emplace(key, RefDump::open(file_path)).first;
    }
    if (!has(it->second, std::string(point))) {
        fail("the file has no such point");
    }
    return it->second;
}

HostTensor<float> Golden::state(std::int64_t R, int layer, std::string_view point) const {
    const RefDump& f = state_file(R, layer, point);
    const std::string name(point);
    HostTensor<float> out{f.shape(name), {}};
    try {
        append_float(f, name, 0, rows_of(out.shape), out.data);
    } catch (const std::runtime_error& e) {
        throw std::runtime_error(where(state_name(R), layer, point) + ": " + e.what() + " (" + f.path().string() + ")");
    }
    return out;
}

HostTensor<std::int64_t> Golden::state_index(std::int64_t R, int layer, std::string_view point) const {
    const RefDump& f = state_file(R, layer, point);
    const std::string name(point);
    HostTensor<std::int64_t> out{f.shape(name), {}};
    try {
        append_index(f, name, 0, rows_of(out.shape), out.data);
    } catch (const std::runtime_error& e) {
        throw std::runtime_error(where(state_name(R), layer, point) + ": " + e.what() + " (" + f.path().string() + ")");
    }
    return out;
}

HostTensor<float> Golden::router_probs(int layer, std::int64_t first, std::int64_t count) const {
    HostTensor<float> logits = rows(layer, "router.logits", first, count);
    std::vector<double> e(static_cast<std::size_t>(logits.row_size()));
    for (std::int64_t r = 0; r < logits.rows(); ++r) {
        const auto row = logits.row(r);
        double top = -INFINITY;
        for (float x : row) {
            top = std::max(top, static_cast<double>(x));
        }
        double sum = 0;
        for (std::size_t i = 0; i < row.size(); ++i) {
            e[i] = std::exp(static_cast<double>(row[i]) - top);
            sum += e[i];
        }
        float* out = logits.data.data() + r * logits.row_size();
        for (std::size_t i = 0; i < row.size(); ++i) {
            out[i] = static_cast<float>(e[i] / sum);
        }
    }
    return logits;
}

}  // namespace ttiom::test::qwen4
