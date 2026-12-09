// SPDX-License-Identifier: Apache-2.0

#include "models/deepseek/dense/stages/attention/rope.hpp"

#include <algorithm>
#include <functional>
#include <cmath>
#include <numbers>
#include <string>

namespace ttiom::models::deepseek::attn {

dense::RopeFreqs rope_freqs(const ModelArgs& args, RopeKind kind) {
    const bool yarn = kind == RopeKind::Compressed;
    const double base = yarn ? args.compress_rope_theta : args.rope_theta;
    constexpr int dim = dense::kRopeDim;
    dense::RopeFreqs freqs{};
    for (int i = 0; i < dim / 2; ++i) {
        // torch: base ** (arange(0, dim, 2, fp32) / dim) in fp32, then 1.0 / it.
        const float exponent = static_cast<float>(2 * i) / static_cast<float>(dim);
        const auto power = static_cast<float>(std::pow(base, static_cast<double>(exponent)));
        freqs[i] = 1.0f / power;
    }
    if (!yarn) {
        return freqs;
    }
    // The YaRN band from dim `low` to `high`, computed in double as model.py's Python floats.
    const auto corrected = [&](double rotations) {
        return dim * std::log(args.original_seq_len / (rotations * 2 * std::numbers::pi)) / (2 * std::log(base));
    };
    const double low = std::max(std::floor(corrected(args.beta_fast)), 0.0);
    const double high = std::min(std::ceil(corrected(args.beta_slow)), static_cast<double>(dim - 1));
    const auto span = static_cast<float>(std::max(high - low, 1e-3));
    const auto factor = static_cast<float>(args.rope_factor);
    for (int i = 0; i < dim / 2; ++i) {
        const float ramp = std::clamp((static_cast<float>(i) - static_cast<float>(low)) / span, 0.0f, 1.0f);
        const float smooth = 1.0f - ramp;
        freqs[i] = (freqs[i] / factor * (1.0f - smooth)) + (freqs[i] * smooth);
    }
    return freqs;
}

std::vector<bfloat16> rope_table(
    const ModelArgs& args, RopeKind kind, bool sine, std::int64_t first_pos, std::int64_t count) {
    return dense::rope_table(rope_freqs(args, kind), sine, first_pos, count);
}

namespace {

ttnn::Tensor& shared(StageEnv& env, const std::string& name, const std::function<ttnn::Tensor()>& make) {
    auto it = env.shared.find(name);
    if (it == env.shared.end()) {
        it = env.shared.emplace(name, make()).first;
    }
    return it->second;
}

}  // namespace

dense::RopeTables rope_tables(StageEnv& env, RopeKind kind) {
    const std::string prefix = kind == RopeKind::Window ? "attn.rope.window." : "attn.rope.compressed.";
    const std::int64_t n = env.layers.context_length();
    const auto table = [&](bool sine) {
        return [&, sine] { return dense::upload_rope_table(env.device, rope_freqs(env.args, kind), sine, n); };
    };
    return {.cos = shared(env, prefix + "cos", table(false)), .sin = shared(env, prefix + "sin", table(true))};
}

ttnn::Tensor trans_mat(StageEnv& env, bool inverse) {
    return shared(env, inverse ? "attn.rope.trans_mat_inv" : "attn.rope.trans_mat", [&] {
        return dense::upload_trans_mat(env.device, inverse);
    });
}

}  // namespace ttiom::models::deepseek::attn
