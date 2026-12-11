# SPDX-License-Identifier: Apache-2.0

# What DeepSeek's dense test binaries share, over ttiom_dense_test_support (test/dense/support/): TRACE's replay check
# over its buffers and KV state (replay_check.hpp, over the dense support's replay_compare.hpp), the indexer candidate
# chain's composite reference (candidates_reference.hpp), HARNESS's golden hooks and drivers (ref_hooks.hpp,
# drivers.hpp) over TESTKIT's readers (ttiom_deepseek_testkit), BLOCKS-ENTRY's padding hooks (padding_hooks.hpp), the
# model benchmarks' 40-layer stack (model_stack.hpp), a Session's state rows for the plans over several Sessions
# (sessions.hpp, over the dense support's session_plan.hpp), the Prefill Sweep's fake hooks (sweep_hooks.hpp) and
# segment_profile's DeepSeek target (profile_target.cpp, test/perf/profile_target.hpp's make_deepseek_target).

add_library(ttiom_deepseek_test_support STATIC
        candidates_reference.cpp
        candidates_reference.hpp
        drivers.cpp
        drivers.hpp
        model_stack.cpp
        model_stack.hpp
        padding_hooks.cpp
        padding_hooks.hpp
        profile_target.cpp
        ref_hooks.cpp
        ref_hooks.hpp
        replay_check.cpp
        replay_check.hpp
        sessions.cpp
        sessions.hpp
        sweep_hooks.cpp
        sweep_hooks.hpp
)

target_include_directories(ttiom_deepseek_test_support
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/perf
)

target_link_libraries(ttiom_deepseek_test_support
    PUBLIC
        ttiom_dense_test_support
        ttiom_deepseek_testkit
        libttiom
)
