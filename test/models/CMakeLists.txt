# SPDX-License-Identifier: Apache-2.0

# The Models' descriptions and registry (007-QWEN4-35B/SEAMS/MODEL-IDENTITY); writes nothing.
add_executable(test_models
        test_models.cpp
        test_models_pack.cpp
        deepseek/test_kv_policy.cpp
        deepseek/test_kv_reach.cpp
        qwen4/test_fake_kv.cpp
        qwen4/test_kv_format.cpp
        qwen4/test_kv_policy.cpp
        qwen4/test_model.cpp
        qwen4/test_qwen4_config.cpp
        qwen4/test_rope.cpp
)
add_dependencies(test_models ttiom)
target_compile_definitions(test_models
    PRIVATE
        TTIOM_BIN="$<TARGET_FILE:ttiom>"
        TTIOM_QWEN4_TOKENIZER_GGUF="${TTIOM_QWEN4_TOKENIZER_GGUF}"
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

ttiom_add_test(NAME host_models COMMAND test_models --test-suite-exclude=pack,qwen4-codec,qwen4-kv-policy,qwen4-config,qwen4-startup
               LABEL host)
# Suite qwen4-kv-policy: Qwen's device KvPolicy and reach rule (< 1 s).
ttiom_add_test(NAME host_qwen4_kv_policy COMMAND test_models --test-suite=qwen4-kv-policy LABEL host)
# Suite qwen4-config: qwen4.fp32, its reader, Qwen's and DeepSeek's owner errors, --print-config (< 1 s, writes only
# temp manifests).
ttiom_add_test(NAME host_qwen4_config COMMAND test_models --test-suite=qwen4-config LABEL host)
# Suite qwen4-startup: build/ttiom to step memory without a shipped Usage Profile, and an explicit missing one (no
# device: memory.cap_mib=1024 stops it at step memory; ≈ 1 s a case).
ttiom_add_test(NAME host_qwen4_startup COMMAND test_models --test-suite=qwen4-startup LABEL host
               NEEDS TTIOM_MODEL_DIR TTIOM_QWEN4_MODEL_DIR)
# Suite pack: the real Device Pack's headers and build/ttiom --print-config on it (no device, ≈ 1 s).
ttiom_add_test(NAME host_models_pack COMMAND test_models --test-suite=pack LABEL host NEEDS TTIOM_MODEL_DIR)
# Suite qwen4-codec: Qwen's codec on qwen4_tokenizer_fixture's header-only GGUF (no device, < 1 s).
ttiom_add_test(NAME host_models_qwen4 COMMAND test_models --test-suite=qwen4-codec LABEL host
               NEEDS TTIOM_QWEN4_CHECKPOINT_DIR)
set_tests_properties(host_models_qwen4 PROPERTIES FIXTURES_REQUIRED qwen4_tokenizer_fixture)

add_subdirectory(deepseek)
add_subdirectory(qwen4)
