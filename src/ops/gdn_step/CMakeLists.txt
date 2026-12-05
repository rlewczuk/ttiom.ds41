# SPDX-License-Identifier: Apache-2.0

# The 32-row Gated DeltaNet step op, part of libttiom; an edit of a kernel file reconfigures and rebuilds.
ttiom_embed_kernels(gdn_step NAMESPACE ttiom::ops::gdn_step_kernels KERNELS reader compute writer)

target_sources(libttiom
    PRIVATE
        gdn_step.cpp
        gdn_step_table.cpp
        partition.cpp
        partition.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/gdn_step.hpp
)
