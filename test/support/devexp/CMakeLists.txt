# SPDX-License-Identifier: Apache-2.0

# ttiom::test::devexp: the host emulation of the Hot Experts' FFN (002-ENGINE/DEVEXP) and the host port of
# act_quant, for DEVEXP's and MOE's tests, the host decode and writer of Coded Form pages (coded.hpp), for
# mxfp4_matmul's, with the decode of a Coded Pack's experts for DEVEXP's and MOE's emulations, and of BFP8_b pages
# (bfp8.hpp), for bfp8_slot_matmul's. Host code only.
add_library(ttiom_devexp_testkit STATIC
        act_quant.hpp
        act_quant.cpp
        bfp8.hpp
        bfp8.cpp
        coded.hpp
        coded.cpp
        emulation.hpp
        emulation.cpp
)

target_include_directories(ttiom_devexp_testkit
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(ttiom_devexp_testkit
    PUBLIC
        libttiom
)

# The emulation's sums and products in a fixed order: no FMA contraction.
target_compile_options(ttiom_devexp_testkit
    PRIVATE
        -ffp-contract=off
)
