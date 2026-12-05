# SPDX-License-Identifier: Apache-2.0

# The 32-row Gated DeltaNet step op, part of libttiom.
target_sources(libttiom
    PRIVATE
        gdn_step_table.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/gdn_step.hpp
)
