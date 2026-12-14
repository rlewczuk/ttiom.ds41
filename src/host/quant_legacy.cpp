// SPDX-License-Identifier: Apache-2.0

#include "host/quant_legacy.hpp"

#include <cstddef>

#include "host/cpu_features.hpp"
#include "host/ggml/legacy_vec_dot.h"
#include "ttiom/host/quant_registry.hpp"
#include "ttiom/loader/gguf.hpp"

namespace ttiom::host::detail {

namespace {

using VecDotFn = void (*)(int, float*, size_t, const void*, size_t, const void*, size_t, int);

template <VecDotFn Fn>
void vec_dot_matmul_rows(const QuantMatmulArgs& args) {
    const auto* w_base = static_cast<const std::byte*>(args.weights);
    for (int r = 0; r < args.n_rows; ++r) {
        const void* xr = args.x[r];
        float* yr = args.y[r];
        for (int c = args.c0; c < args.c1; ++c) {
            const void* wrow = w_base + static_cast<std::size_t>(c) * args.row_bytes;
            float dot = 0.0F;
            Fn(args.n_k, &dot, 0, wrow, 0, xr, 0, 1);
            if (args.accumulate) {
                yr[c - args.c0] += dot;
            } else {
                yr[c - args.c0] = dot;
            }
        }
    }
}

}  // namespace

void register_quant_legacy_kernels(QuantRegistry& reg) {
    reg.register_kernel(QuantKernel{
        .type = gguf::Type::Q4_0,
        .act_format = ActFormat::q8_0,
        .col_block = 32,
        .min_k_multiple = 32,
        .workspace_bytes = 0,
        .missing_cpu_feature = &missing_cpu_feature,
        .matmul_rows = &vec_dot_matmul_rows<&ggml_vec_dot_q4_0_q8_0>,
    });
    reg.register_kernel(QuantKernel{
        .type = gguf::Type::Q4_1,
        .act_format = ActFormat::q8_1,
        .col_block = 32,
        .min_k_multiple = 32,
        .workspace_bytes = 0,
        .missing_cpu_feature = &missing_cpu_feature,
        .matmul_rows = &vec_dot_matmul_rows<&ggml_vec_dot_q4_1_q8_1>,
    });
    reg.register_kernel(QuantKernel{
        .type = gguf::Type::Q5_0,
        .act_format = ActFormat::q8_0,
        .col_block = 32,
        .min_k_multiple = 32,
        .workspace_bytes = 0,
        .missing_cpu_feature = &missing_cpu_feature,
        .matmul_rows = &vec_dot_matmul_rows<&ggml_vec_dot_q5_0_q8_0>,
    });
    reg.register_kernel(QuantKernel{
        .type = gguf::Type::Q5_1,
        .act_format = ActFormat::q8_1,
        .col_block = 32,
        .min_k_multiple = 32,
        .workspace_bytes = 0,
        .missing_cpu_feature = &missing_cpu_feature,
        .matmul_rows = &vec_dot_matmul_rows<&ggml_vec_dot_q5_1_q8_1>,
    });
    reg.register_kernel(QuantKernel{
        .type = gguf::Type::Q8_0,
        .act_format = ActFormat::q8_0,
        .col_block = 32,
        .min_k_multiple = 32,
        .workspace_bytes = 0,
        .missing_cpu_feature = &missing_cpu_feature,
        .matmul_rows = &vec_dot_matmul_rows<&ggml_vec_dot_q8_0_q8_0>,
    });
}

}  // namespace ttiom::host::detail
