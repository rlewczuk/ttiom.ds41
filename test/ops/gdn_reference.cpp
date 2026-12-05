// SPDX-License-Identifier: Apache-2.0

#include "gdn_reference.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ttiom::test {

namespace {

constexpr std::size_t kHead = ttiom::ops::kGdnHeadDim;
constexpr std::size_t kRows = ttiom::ops::kGdnRows;
constexpr std::size_t kHistory = ttiom::ops::kGdnHistory;
constexpr std::size_t kTaps = ttiom::ops::kGdnTaps;

void check_size(std::size_t got, std::size_t want, const char* what) {
    if (got != want) {
        throw std::invalid_argument(
            std::string("gdn_reference: ") + what + " has " + std::to_string(got) + " values, not " +
            std::to_string(want));
    }
}

// x · (Σx² + 1e-6)^(−1/2) · scale over one head, in place (HF's l2norm, eps inside the root).
void l2norm(double* x, double scale) {
    double sum = 0;
    for (std::size_t i = 0; i < kHead; ++i) {
        sum += x[i] * x[i];
    }
    const double f = scale / std::sqrt(sum + 1e-6);
    for (std::size_t i = 0; i < kHead; ++i) {
        x[i] *= f;
    }
}

}  // namespace

void gdn_reference(
    const GdnDims& dims,
    std::span<const ttiom::ops::GdnPart> parts,
    std::span<const double> qkv,
    std::span<const double> g,
    std::span<const double> beta,
    std::span<const double> conv_w,
    std::span<double> state,
    std::span<double> conv_state,
    std::span<double> out) {
    ttiom::ops::gdn_step_table(parts, dims.sets);  // the parts' rules
    if (dims.key_heads <= 0 || dims.value_heads <= 0 || dims.value_heads % dims.key_heads != 0) {
        throw std::invalid_argument("gdn_reference: H_v must be a positive multiple of H_k");
    }
    const auto hk = static_cast<std::size_t>(dims.key_heads);
    const auto hv = static_cast<std::size_t>(dims.value_heads);
    const auto sets = static_cast<std::size_t>(dims.sets);
    const std::size_t key_dim = hk * kHead;
    const std::size_t channels = (2 * hk + hv) * kHead;
    check_size(qkv.size(), kRows * channels, "qkv");
    check_size(g.size(), kRows * hv, "g");
    check_size(beta.size(), kRows * hv, "beta");
    check_size(conv_w.size(), kTaps * channels, "conv_w");
    check_size(state.size(), sets * hv * kHead * kHead, "state");
    check_size(conv_state.size(), kHistory * sets * channels, "conv_state");
    check_size(out.size(), kRows * hv * kHead, "out");

    std::fill(out.begin(), out.end(), 0.0);
    const double q_scale = 1.0 / std::sqrt(static_cast<double>(kHead));
    std::vector<double> c(channels);
    std::vector<double> u(kHead);
    for (const auto& p : parts) {
        // The part's own copies: written back after `commit` rows.
        std::vector<double> window(
            conv_state.begin() + static_cast<std::ptrdiff_t>(kHistory * p.set * channels),
            conv_state.begin() + static_cast<std::ptrdiff_t>(kHistory * (p.set + 1) * channels));
        std::vector<double> s(
            state.begin() + static_cast<std::ptrdiff_t>(p.set * hv * kHead * kHead),
            state.begin() + static_cast<std::ptrdiff_t>((p.set + 1) * hv * kHead * kHead));
        for (std::size_t t = 0; t < p.rows; ++t) {
            const std::size_t r = p.first_row + t;
            const double* x = qkv.data() + r * channels;
            // 1. conv over positions t − 3 … t (window rows oldest first, then x), SiLU
            for (std::size_t ch = 0; ch < channels; ++ch) {
                double acc = 0;
                for (std::size_t j = 0; j < kHistory; ++j) {
                    acc += conv_w[j * channels + ch] * window[j * channels + ch];
                }
                acc += conv_w[kHistory * channels + ch] * x[ch];
                c[ch] = acc / (1.0 + std::exp(-acc));
            }
            std::copy(window.begin() + static_cast<std::ptrdiff_t>(channels), window.end(), window.begin());
            std::copy_n(x, channels, window.begin() + static_cast<std::ptrdiff_t>((kHistory - 1) * channels));
            // 2. q and k per key head
            for (std::size_t i = 0; i < hk; ++i) {
                l2norm(c.data() + i * kHead, q_scale);
                l2norm(c.data() + key_dim + i * kHead, 1.0);
            }
            // 3. the delta rule per value head; value head h reads key head h / (H_v / H_k)
            for (std::size_t h = 0; h < hv; ++h) {
                const std::size_t i = h / (hv / hk);
                const double* q = c.data() + i * kHead;
                const double* k = c.data() + key_dim + i * kHead;
                const double* v = c.data() + 2 * key_dim + h * kHead;
                double* sh = s.data() + h * kHead * kHead;  // [K, V]
                const double decay = std::exp(g[r * hv + h]);
                const double b = beta[r * hv + h];
                for (std::size_t e = 0; e < kHead * kHead; ++e) {
                    sh[e] *= decay;
                }
                for (std::size_t col = 0; col < kHead; ++col) {
                    double kv = 0;
                    for (std::size_t row = 0; row < kHead; ++row) {
                        kv += sh[row * kHead + col] * k[row];
                    }
                    u[col] = b * (v[col] - kv);
                }
                for (std::size_t row = 0; row < kHead; ++row) {
                    for (std::size_t col = 0; col < kHead; ++col) {
                        sh[row * kHead + col] += k[row] * u[col];
                    }
                }
                double* o = out.data() + (r * hv + h) * kHead;
                for (std::size_t col = 0; col < kHead; ++col) {
                    double acc = 0;
                    for (std::size_t row = 0; row < kHead; ++row) {
                        acc += sh[row * kHead + col] * q[row];
                    }
                    o[col] = acc;
                }
            }
            // 4. commit
            if (t + 1 == p.commit) {
                std::copy(s.begin(), s.end(), state.begin() + static_cast<std::ptrdiff_t>(p.set * hv * kHead * kHead));
                std::copy(
                    window.begin(),
                    window.end(),
                    conv_state.begin() + static_cast<std::ptrdiff_t>(kHistory * p.set * channels));
            }
        }
    }
}

namespace {

// A little-endian raw file of n values of T, widened to double.
template <typename T>
std::vector<double> read_values(const std::filesystem::path& path, std::size_t n) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("read_gdn_cases: cannot open " + path.string());
    }
    std::vector<char> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (raw.size() != n * sizeof(T)) {
        throw std::runtime_error(
            "read_gdn_cases: " + path.string() + " has " + std::to_string(raw.size()) + " bytes, not " +
            std::to_string(n * sizeof(T)));
    }
    std::vector<double> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        T v;
        std::memcpy(&v, raw.data() + i * sizeof(T), sizeof(T));
        out[i] = static_cast<double>(v);
    }
    return out;
}

}  // namespace

std::vector<GdnCase> read_gdn_cases(const std::filesystem::path& dir) {
    std::ifstream in(dir / "cases.json");
    if (!in) {
        throw std::runtime_error("read_gdn_cases: cannot open " + (dir / "cases.json").string());
    }
    const auto json = nlohmann::json::parse(in);
    std::vector<GdnCase> cases;
    for (const auto& j : json) {
        GdnCase c;
        c.name = j.at("name").get<std::string>();
        c.dims = {j.at("key_heads").get<int>(), j.at("value_heads").get<int>(), j.at("sets").get<int>()};
        for (const auto& p : j.at("parts")) {
            c.parts.push_back(
                {p.at("set").get<std::uint32_t>(),
                 p.at("first_row").get<std::uint32_t>(),
                 p.at("rows").get<std::uint32_t>(),
                 p.at("commit").get<std::uint32_t>()});
        }
        c.state_heads = j.at("state_heads").get<std::vector<int>>();
        const auto hk = static_cast<std::size_t>(c.dims.key_heads);
        const auto hv = static_cast<std::size_t>(c.dims.value_heads);
        const auto n = static_cast<std::size_t>(c.dims.sets);
        const std::size_t channels = (2 * hk + hv) * kHead;
        const std::size_t stored = n * c.state_heads.size() * kHead * kHead;
        const auto file = [&](const char* ext) { return dir / (c.name + "." + ext); };
        c.qkv = read_values<float>(file("qkv"), kRows * channels);
        c.g = read_values<float>(file("g"), kRows * hv);
        c.beta = read_values<float>(file("beta"), kRows * hv);
        c.conv_w = read_values<float>(file("conv_w"), kTaps * channels);
        c.history0 = read_values<float>(file("history0"), kHistory * n * channels);
        c.state0 = read_values<float>(file("state0"), stored);
        c.out = read_values<double>(file("out"), kRows * hv * kHead);
        c.history = read_values<double>(file("history"), kHistory * n * channels);
        c.state = read_values<double>(file("state"), stored);
        cases.push_back(std::move(c));
    }
    return cases;
}

}  // namespace ttiom::test
