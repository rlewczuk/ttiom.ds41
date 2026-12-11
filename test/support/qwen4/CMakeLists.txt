# SPDX-License-Identifier: Apache-2.0

# ttiom::test::qwen4: host-only support for Qwen's tests (docs/REFDATA.md § Qwen golden data): the golden reader
# by position, the ceiling report's numbers, the device bounds, the qwen4-* selections and
# segment_profile's layer kinds. No device, no libttiom.
# Its headers are included as "qwen4/<name>.hpp" through ttiom_test_main's include dir; it adds none of its own.
add_library(ttiom_qwen4_testkit STATIC
        golden.hpp
        golden.cpp
        ceiling_report.hpp
        ceiling_report.cpp
        bounds.hpp
        bounds.cpp
        selection.hpp
        selection.cpp
        detail.hpp
        layer_kind.hpp
        layer_kind.cpp
)

target_link_libraries(ttiom_qwen4_testkit
    PUBLIC
        ttiom_test_main
        ttiom_dense_testkit
)

# The derived sums (router_probs) in a fixed order, as the dense kit's.
target_compile_options(ttiom_qwen4_testkit
    PRIVATE
        -ffp-contract=off
)
