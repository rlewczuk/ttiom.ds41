# SPDX-License-Identifier: Apache-2.0

# ttiom::test::dense, DeepSeek's half: host-only support for DeepSeek's dense tests (golden readers by position,
# the dense-* selections, REF's report numbers, the test copy of the model config in dense_model_config.hpp), over
# ttiom_dense_testkit's metrics. No device, no libttiom.
add_library(ttiom_deepseek_testkit STATIC
        dense_model_config.hpp
        golden.hpp
        golden.cpp
        selection.hpp
        selection.cpp
        ref_report.hpp
        ref_report.cpp
)

target_include_directories(ttiom_deepseek_testkit
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(ttiom_deepseek_testkit
    PUBLIC
        ttiom_dense_testkit
)

# An FMA changes the bits of hc_post and the sums the tests compare bitwise.
target_compile_options(ttiom_deepseek_testkit
    PRIVATE
        -ffp-contract=off
)
