# SPDX-License-Identifier: Apache-2.0

# The TILE row read op, part of libttiom; an edit of a kernel file reconfigures and rebuilds.
ttiom_embed_kernels(tile_row_read NAMESPACE ttiom::ops::tile_row_read_kernels KERNELS tile_row_read)

target_sources(libttiom
    PRIVATE
        tile_row_read.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/tile_row_read.hpp
)
