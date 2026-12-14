// SPDX-License-Identifier: Apache-2.0

#include "host/quant_k.hpp"

#include <cstddef>

#include "host/cpu_features.hpp"
#include "host/ggml/k_vec_dot.h"
#include "ttiom/host/quant_registry.hpp"

namespace ttiom::host::detail {

namespace {

using VecDotFn = void (*)(int, float*, std::size_t, const void*, std::size_t, const void*, std::size_t, int);

template <VecDotFn Dot>
void matmul_rows_k(const QuantMatmulArgs& args) {
    const auto* base = static_cast<const std::byte*>(args.weights);
    for (int c = args.c0; c < args.c1; ++c) {
        const std::byte* row = base + static_cast<std::size_t>(c) * args.row_bytes;
        const int out_idx = c - args.c0;
        for (int r = 0; r < args.n_rows; ++r) {
            float s = 0.0F;
            Dot(args.n_k, &s, 0, row, 0, args.x[r], 0, 1);
            if (args.accumulate) {
                args.y[r][out_idx] += s;
            } else {
                args.y[r][out_idx] = s;
            }
        }
    }
}

template <VecDotFn Dot>
QuantKernel make_k_kernel(gguf::Type type) {
    return QuantKernel{
        .type = type,
        .act_format = ActFormat::q8_k,
        .col_block = 32,
        .min_k_multiple = 256,
        .workspace_bytes = 0,
        .missing_cpu_feature = &detail::missing_cpu_feature,
        .matmul_rows = &matmul_rows_k<Dot>,
    };
}

}  // namespace

void register_k_quant_kernels(QuantRegistry& reg) {
    reg.register_kernel(make_k_kernel<&ggml_vec_dot_q2_K_q8_K>(gguf::Type::Q2_K));
    reg.register_kernel(make_k_kernel<&ggml_vec_dot_q3_K_q8_K>(gguf::Type::Q3_K));
    reg.register_kernel(make_k_kernel<&ggml_vec_dot_q4_K_q8_K>(gguf::Type::Q4_K));
    reg.register_kernel(make_k_kernel<&ggml_vec_dot_q5_K_q8_K>(gguf::Type::Q5_K));
    reg.register_kernel(make_k_kernel<&ggml_vec_dot_q6_K_q8_K>(gguf::Type::Q6_K));
}

}  // namespace ttiom::host::detail
