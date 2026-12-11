# SPDX-License-Identifier: Apache-2.0

# ttiom_qwen4_test_support: Qwen's stage-test driver (driver.hpp; GR's spec § Stage-test driver), the one driver every
# Qwen stage leaf adds its cases to: fixture, schedule runs on a Program, golden writes, point capture, per-bucket
# bounds, stand-ins and test hooks. Device; included as "driver.hpp". QSA/STATE adds the q/k RoPE permutation
# (rope_permutation.hpp, host only) and QSA's state I/O and tie-order harness (qsa_state_io.hpp); QSA/STAGE the
# golden-picks conversion (qsa_picks.hpp) and the driver's index_overrides; KV-POLICY the stages' per-step calls shared
# by the stage tests and the KV I/O golden restore (stage_calls.hpp). RUNTIME/LAYERS the 40-layer LayerStack open shared
# with RUNTIME/TRACE (full_stack.hpp, with ZeroMoe; TRACE its hook-call log and Session bytes; SESSIONS its Session
# zeroing and replay probe at any Session count), golden state into a Session (golden_state.hpp) and the per-layer and
# free drivers over the stack (layer_drivers.hpp; its MoeStep from the MoE kit). MOE-TEST-TIDY the golden MoE call of
# the MoE kit's direct calls (golden_call.hpp; qwen4_moe_direct, qwen4_moe_all_hot). QWEN-PERF/TOOLS segment_profile's
# Qwen target (profile_target.cpp, test/perf/profile_target.hpp's make_qwen4_target).
add_library(ttiom_qwen4_test_support STATIC
        conv_history.cpp
        conv_history.hpp
        driver.cpp
        driver.hpp
        full_stack.cpp
        full_stack.hpp
        golden_call.cpp
        golden_call.hpp
        golden_engram_source.cpp
        golden_engram_source.hpp
        golden_state.cpp
        golden_state.hpp
        layer_drivers.cpp
        layer_drivers.hpp
        profile_target.cpp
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
    PRIVATE
        ${PROJECT_SOURCE_DIR}/test/perf
)
# profile_target.cpp reads data/teacher/qwen4.ids.json.
target_compile_definitions(ttiom_qwen4_test_support PRIVATE TTIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

# ttiom_moe_testkit is public: golden_call.hpp returns its DirectCall. ttiom_devexp_testkit: float_to_bf16.
target_link_libraries(ttiom_qwen4_test_support
    PUBLIC
        ttiom_qwen4_testkit
        ttiom_dense_test_support
        ttiom_moe_testkit
    PRIVATE
        ttiom_devexp_testkit
)

# ttiom_qwen4_engine_support: RUNTIME/ENGINE's in-process engine harness on Qwen (engine_run.hpp; reused by
# QWEN-STACK/ASSEMBLY): Engine over make_device_backend, a driver thread, score logits after run(). Reuses
# test/engine/support's PipeBuf and LineSink.
add_library(ttiom_qwen4_engine_support STATIC
        engine_run.cpp
        engine_run.hpp
)
target_include_directories(ttiom_qwen4_engine_support
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/engine
)
target_link_libraries(ttiom_qwen4_engine_support
    PUBLIC
        libttiom
        ttiom_test_main
)
# fixed_ids reads test/data/engine/passage.txt.
target_compile_definitions(ttiom_qwen4_engine_support PRIVATE TTIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
