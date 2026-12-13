# SPDX-License-Identifier: Apache-2.0

# The Models' descriptions and registry (007-QWEN4-35B/SEAMS/MODEL-IDENTITY); writes nothing.
add_executable(test_models
        test_models.cpp
        test_models_pack.cpp
        deepseek/test_kv_policy.cpp
        deepseek/test_kv_reach.cpp
)
add_dependencies(test_models ttiom)
target_compile_definitions(test_models
    PRIVATE
        TTIOM_BIN="$<TARGET_FILE:ttiom>"
)

target_include_directories(test_models
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test
)

target_link_libraries(test_models
    PRIVATE
        ttiom_test_main
        libttiom
        ttiom_chat
)

ttiom_add_test(NAME host_models COMMAND test_models --test-suite-exclude=pack LABEL host)
# Suite pack: the real Device Pack's headers and build/ttiom --print-config on it (no device, ≈ 1 s).
ttiom_add_test(NAME host_models_pack COMMAND test_models --test-suite=pack LABEL host NEEDS TTIOM_MODEL_DIR)

add_subdirectory(deepseek)
