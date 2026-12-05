# SPDX-License-Identifier: Apache-2.0

# The slot-indexed BFP8_b expert matmul op, part of libttiom; an edit of a kernel file reconfigures and rebuilds.
ttiom_embed_kernels(bfp8_slot_matmul NAMESPACE ttiom::ops::bfp8_slot_matmul_kernels KERNELS reader compute writer)

target_sources(libttiom
    PRIVATE
        bfp8_slot_matmul.cpp
        partition.cpp
        partition.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/bfp8_slot_matmul.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/slot_mode.hpp
)
