// SPDX-License-Identifier: Apache-2.0

#include "host/quant_ista.hpp"

#include "host/cpu_features.hpp"
#include "host/kernels.hpp"
#include "ttiom/host/quant_registry.hpp"

namespace ttiom::host::detail {

namespace {

template <int TypeId>
void ista_matmul_rows(const QuantMatmulArgs& a) {
    MatmulRows m{};
    m.type = TypeId;
    m.weights = a.weights;
    m.row_bytes = a.row_bytes;
    m.k_blocks = a.n_k / qk_k;
    m.c0 = a.c0;
    m.c1 = a.c1;
    m.n_rows = a.n_rows;
    m.x = a.x;
    m.y = a.y;
    m.accumulate = a.accumulate;
    m.tiled = path_tiled(a.n_rows);
    m.workspace = a.workspace;
    matmul_rows(m);
}

template <int TypeId>
QuantKernel make_ista_kernel(gguf::Type type) {
    return QuantKernel{
        .type = type,
        .act_format = ActFormat::q8_k,
        .col_block = 64,
        .min_k_multiple = qk_k,
        .workspace_bytes = matmul_workspace_bytes(),
        .missing_cpu_feature = &missing_cpu_feature,
        .matmul_rows = &ista_matmul_rows<TypeId>,
    };
}

}  // namespace

void register_ista_kernels(QuantRegistry& reg) {
    reg.register_kernel(make_ista_kernel<type_iq2_xxs>(gguf::Type::IQ2_XXS));
    reg.register_kernel(make_ista_kernel<type_iq2_xs>(gguf::Type::IQ2_XS));
    reg.register_kernel(make_ista_kernel<type_iq2_s>(gguf::Type::IQ2_S));
    reg.register_kernel(make_ista_kernel<type_iq3_xxs>(gguf::Type::IQ3_XXS));
}

}  // namespace ttiom::host::detail
