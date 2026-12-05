# SPDX-License-Identifier: Apache-2.0

# QSA's sparse GQA attention op, part of libttiom; an edit of a kernel file reconfigures and rebuilds.
ttiom_embed_kernels(qsa_attention NAMESPACE ttiom::ops::qsa_attention_kernels KERNELS dataflow compute)

target_sources(libttiom
    PRIVATE
        partition.cpp
        partition.hpp
        qsa_attention.cpp
        qsa_attention_detail.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/qsa_attention.hpp
)
