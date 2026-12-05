# SPDX-License-Identifier: Apache-2.0

# The QSA index list op, part of libttiom; an edit of a kernel file reconfigures and rebuilds.
ttiom_embed_kernels(qsa_index_list NAMESPACE ttiom::ops::qsa_index_list_kernels KERNELS qsa_index_list)

target_sources(libttiom
    PRIVATE
        partition.cpp
        partition.hpp
        qsa_index_list.cpp
        qsa_index_list_detail.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/qsa_index_list.hpp
)
