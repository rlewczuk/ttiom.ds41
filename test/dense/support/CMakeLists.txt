# SPDX-License-Identifier: Apache-2.0

# What the dense path's test binaries share, Model-free: list_threads (threads.hpp), the device
# fixture (device_fixture.hpp), TRACE's allocation check and the Sessions tests' step checks
# (alloc_check.hpp), its replay = eager check over a Model's probe (replay_compare.hpp),
# CAPTURE-ALLOC-GUARD's transients check (transients.hpp) and ROWS' plans over several Sessions
# with their runs alone (session_plan.hpp; each Model reads its own Session state). DeepSeek's dense test
# support is ttiom_deepseek_test_support (test/models/deepseek/support/).

add_library(ttiom_dense_test_support STATIC
        alloc_check.cpp
        alloc_check.hpp
        device_fixture.cpp
        device_fixture.hpp
        open_device_listener.hpp
        replay_compare.cpp
        replay_compare.hpp
        session_plan.cpp
        session_plan.hpp
        threads.cpp
        threads.hpp
        transients.cpp
        transients.hpp
)

target_include_directories(ttiom_dense_test_support
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(ttiom_dense_test_support
    PUBLIC
        libttiom
        ttiom_test_main
)
