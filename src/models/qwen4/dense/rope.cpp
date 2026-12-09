// SPDX-License-Identifier: Apache-2.0

#include "models/qwen4/dense/rope.hpp"

#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>

#include "models/qwen4/dense/args.hpp"

namespace ttiom::models::qwen4 {

namespace {

std::string str(double v) {
    std::ostringstream s;
    s << v;
    return s.str();
}

}  // namespace

dense::RopeFreqs rope_freqs(const Qwen4Args& args) {
    const double theta = args.rope_theta;
    if (!(theta > 0)) {
        throw std::invalid_argument("qwen4: rope_theta " + str(theta) + " is not positive");
    }
    const double width = args.head_dim * args.partial_rotary_factor;
    if (width != dense::kRopeDim) {
        throw std::invalid_argument(
            "qwen4: rotary width " + std::to_string(args.head_dim) + "·" + str(args.partial_rotary_factor) + " = " +
            str(width) + ", not 64");
    }
    constexpr int dim = dense::kRopeDim;
    dense::RopeFreqs freqs{};
    for (int i = 0; i < dim / 2; ++i) {
        // torch: base ** (arange(0, dim, 2, int64).float() / dim) in fp32, then 1.0 / it.
        const float exponent = static_cast<float>(2 * i) / static_cast<float>(dim);
        const auto power = static_cast<float>(std::pow(theta, static_cast<double>(exponent)));
        freqs[i] = 1.0f / power;
    }
    return freqs;
}

dense::RopeTables rope_tables(ttnn::MeshDevice& device, const Qwen4Args& args, std::int64_t n) {
    if (n < 1 || n > (std::int64_t{1} << 24)) {
        throw std::invalid_argument("qwen4: RoPE table length " + std::to_string(n) + " is outside [1, 2^24]");
    }
    const dense::RopeFreqs freqs = rope_freqs(args);
    return {
        .cos = dense::upload_rope_table(device, freqs, false, n),
        .sin = dense::upload_rope_table(device, freqs, true, n)};
}

}  // namespace ttiom::models::qwen4
