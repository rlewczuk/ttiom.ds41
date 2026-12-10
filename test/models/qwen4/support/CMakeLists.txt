# SPDX-License-Identifier: Apache-2.0

# ttiom_qwen4_test_support: Qwen's stage-test driver (driver.hpp; GR's spec § Stage-test driver), the one driver
# every Qwen stage leaf adds its cases to: fixture, schedule runs on a Program, golden writes, point capture,
# per-bucket bounds, stand-ins and test hooks. Device; included as "driver.hpp". QSA/STATE adds the q/k RoPE
# permutation (rope_permutation.hpp, host only) and QSA's state I/O and tie-order harness (qsa_state_io.hpp);
# QSA/STAGE the golden-picks conversion (qsa_picks.hpp) and the driver's index_overrides; KV-POLICY the stages'
# per-step calls shared by the stage tests and the KV I/O golden restore (stage_calls.hpp).
add_library(ttiom_qwen4_test_support STATIC
        conv_history.cpp
        conv_history.hpp
        driver.cpp
        driver.hpp
        golden_engram_source.cpp
        golden_engram_source.hpp
        qsa_picks.cpp
        qsa_picks.hpp
        qsa_state_io.cpp
        qsa_state_io.hpp
        rope_permutation.cpp
        rope_permutation.hpp
        stage_calls.cpp
        stage_calls.hpp
)

target_include_directories(ttiom_qwen4_test_support
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(ttiom_qwen4_test_support
    PUBLIC
        ttiom_qwen4_testkit
        ttiom_dense_test_support
)
