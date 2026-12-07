# SPDX-License-Identifier: Apache-2.0

# ttiom::test::dense: host-only, Model-free support for the dense path's tests (REF's metrics and tie rule,
# HostTensor), shared by DeepSeek's (test/support/deepseek/) and Qwen's (test/support/qwen4/) testkits. No device,
# no libttiom.
add_library(ttiom_dense_testkit STATIC
        host_tensor.hpp
        metrics.hpp
        metrics.cpp
)

target_include_directories(ttiom_dense_testkit
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(ttiom_dense_testkit
    PUBLIC
        ttiom_test_main
)

# An FMA changes the bits of hc_post and the sums the tests compare bitwise.
target_compile_options(ttiom_dense_testkit
    PRIVATE
        -ffp-contract=off
)
