# SPDX-License-Identifier: Apache-2.0

# The shared dense Runtime's tests; DeepSeek's dense tests are in test/models/deepseek/. Device tests open the device
# through ttiom_dense_test_support's fixture (device_fixture.hpp), except dense_device_threads, which opens its own.

add_subdirectory(support)

add_executable(test_dense_device_host
        test_dense_device_host.cpp
)

# The host tests reach the mask code behind open_device (src/dense/cpu_mask.hpp).
target_include_directories(test_dense_device_host
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_dense_device_host
    PRIVATE
        ttiom_dense_test_support
)

ttiom_add_test(NAME dense_device_host COMMAND test_dense_device_host LABEL host)

add_executable(test_dense_device_fixture
        test_dense_device_fixture.cpp
)

target_link_libraries(test_dense_device_fixture
    PRIVATE
        ttiom_dense_test_support
)

ttiom_add_test(NAME dense_device_fixture COMMAND test_dense_device_fixture LABEL device)

add_executable(test_dense_device_threads
        test_dense_device_threads.cpp
)

target_link_libraries(test_dense_device_threads
    PRIVATE
        ttiom_dense_test_support
)

ttiom_add_test(NAME dense_device_threads COMMAND test_dense_device_threads LABEL device)

# RUNTIME: the LayerStack with identity stages; the host half on the synthetic Pack (loader_fixtures).
add_executable(test_dense_runtime_host
        test_dense_runtime_host.cpp
)

target_include_directories(test_dense_runtime_host
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/loader
)

target_link_libraries(test_dense_runtime_host
    PRIVATE
        libttiom
        ttiom_deepseek_testkit
        ttiom_test_main
)

target_compile_definitions(test_dense_runtime_host
    PRIVATE
        TTIOM_LOADER_FIXTURES="${PROJECT_BINARY_DIR}/test/loader/fixtures"
)

ttiom_add_test(NAME host_dense_runtime COMMAND test_dense_runtime_host LABEL host)
set_tests_properties(host_dense_runtime PROPERTIES FIXTURES_REQUIRED loader_fixtures)

# FFN: route_rows, the router's host top-k, on synthetic staging rows.
add_executable(test_dense_ffn_route_host
        test_dense_ffn_route_host.cpp
)

target_include_directories(test_dense_ffn_route_host
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_dense_ffn_route_host
    PRIVATE
        libttiom
        ttiom_test_main
)

ttiom_add_test(NAME dense_ffn_route_host COMMAND test_dense_ffn_route_host LABEL host)

# HC: the bf16 split.
add_executable(test_dense_hc_host
        test_dense_hc_host.cpp
)

target_include_directories(test_dense_hc_host
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_dense_hc_host
    PRIVATE
        libttiom
        ttiom_test_main
)

ttiom_add_test(NAME dense_hc_host COMMAND test_dense_hc_host LABEL host)

# HEAD: host sampling, on small logits and on s2's golden logits (chi-square over 10,000 draws per setting, on
# threads).
add_executable(test_dense_head_sampling_host
        test_dense_head_sampling_host.cpp
)

target_include_directories(test_dense_head_sampling_host
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_dense_head_sampling_host
    PRIVATE
        libttiom
        ttiom_deepseek_testkit
        ttiom_test_main
)

ttiom_add_test(NAME dense_head_sampling_host COMMAND test_dense_head_sampling_host LABEL host NEEDS TTIOM_DATA_DIR)

# The device half on the real Model Directory; exits 77 while $TTIOM_MODEL_DIR holds no manifest.json.
add_executable(test_dense_runtime
        test_dense_runtime.cpp
)

target_include_directories(test_dense_runtime
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_dense_runtime
    PRIVATE
        ttiom_dense_test_support
)

ttiom_add_test(NAME device_dense_runtime COMMAND test_dense_runtime "--test-case-exclude=*every page unchanged" LABEL device
               NEEDS TTIOM_MODEL_DIR)
# The readback of every uploaded page (2.7 GB) after the shared open: 2.4 s more than the default case's one tensor of
# each kind, 10.5 s with the open (load 17-21, 2026-12-10, 007-QWEN4-35B/QUICKCHECK-OPTIMIZE); writes nothing but
# tt-metal's logs.
#   scripts/device-run --device --timeout 600 -- ctest --test-dir build -R '^device_dense_runtime_pages$'
ttiom_add_test(NAME device_dense_runtime_pages COMMAND test_dense_runtime "--test-case=*every page unchanged" LABEL long
               LOCKS device TIMEOUT 300 NEEDS TTIOM_MODEL_DIR)

# TRACE: the Traced Segments; the host half (names, order, the replay rule, TraceStats).
add_executable(test_dense_trace_host
        test_dense_trace_host.cpp
)

target_include_directories(test_dense_trace_host
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_dense_trace_host
    PRIVATE
        libttiom
        ttiom_test_main
)

ttiom_add_test(NAME dense_trace_host COMMAND test_dense_trace_host LABEL host)

# A capture past the trace region, on a device opened with a 1 MiB region: Traces' readable error on both of
# tt-metal's overflow paths (banks full while the count fits; the count past the region), and capture after it.
add_executable(test_dense_trace_overflow
        test_dense_trace_overflow.cpp
)

target_include_directories(test_dense_trace_overflow
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_dense_trace_overflow
    PRIVATE
        ttiom_dense_test_support
)

ttiom_add_test(NAME dense_trace_overflow COMMAND test_dense_trace_overflow LABEL device)

# The transients check's overlap rule (test/dense/support/transients.hpp) on synthetic records; opens no device.
add_executable(test_dense_transients_host
        test_dense_transients_host.cpp
)

target_link_libraries(test_dense_transients_host
    PRIVATE
        ttiom_dense_test_support
)

ttiom_add_test(NAME dense_transients_host COMMAND test_dense_transients_host LABEL host)

# The device half: capture, replay = eager, the allocation and transients checks with pattern hooks; exits 77 while
# $TTIOM_MODEL_DIR holds no manifest.json.
add_executable(test_dense_trace
        test_dense_trace.cpp
)

target_include_directories(test_dense_trace
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_dense_trace
    PRIVATE
        ttiom_deepseek_test_support
)

ttiom_add_test(NAME dense_trace COMMAND test_dense_trace LABEL device NEEDS TTIOM_MODEL_DIR)
# tt-metal's trace allocation tracker: the case on it and the transients check's allocation contexts (no
# measurable writes; 0-1.2 s, 4.0-5.7 s with it and 4.3-4.5 s without at load 21-23).
set_property(TEST dense_trace APPEND PROPERTY ENVIRONMENT_MODIFICATION TT_METAL_TRACE_ALLOC_TRACKING=set:1)

# DRAM-SHARDED: the weights' host planning and page remap (src/dense/dram_sharded.hpp).
add_executable(test_dense_dram_sharded_host
        test_dense_dram_sharded_host.cpp
)

target_include_directories(test_dense_dram_sharded_host
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_dense_dram_sharded_host
    PRIVATE
        libttiom
        ttiom_test_main
)

ttiom_add_test(NAME dense_dram_sharded_host COMMAND test_dense_dram_sharded_host LABEL host)

# On-the-fly host TILED_NFACES transforms and DeepSeek GGUF tensor mapping.
add_executable(test_dense_tilize_host
        test_dense_tilize_host.cpp
)

target_include_directories(test_dense_tilize_host
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_dense_tilize_host
    PRIVATE
        libttiom
        ttiom_test_main
)

ttiom_add_test(NAME host_dense_tilize COMMAND test_dense_tilize_host LABEL host)

# Device bitwise-equivalence test: GgufSet on-the-fly dense upload vs pre-tilized DevicePack upload.
add_executable(test_dense_gguf_device
        test_dense_gguf_device.cpp
)

target_include_directories(test_dense_gguf_device
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_dense_gguf_device
    PRIVATE
        ttiom_dense_test_support
)

ttiom_add_test(NAME device_dense_gguf COMMAND test_dense_gguf_device LABEL device)

# SWEEP-DENSE: a Prefill Sweep against the chunk steps it replaces, bitwise, with fake hooks (R = 128, W = 3-4): the
# store's bytes, the phase order, dense_blocks' layers, a sink that skips layers, identity_stages; exits 77 while
# $TTIOM_MODEL_DIR holds no manifest.json. Writes nothing. dense_sweep_sessions is the same binary's 4-Session
# chunk-ring case, opt-in (its own open):
#   scripts/device-run --device --timeout 600 -- ctest --test-dir build -R '^dense_sweep_sessions$'
add_executable(test_dense_sweep
        test_dense_sweep.cpp
)

target_include_directories(test_dense_sweep
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/models/deepseek/blocks
)

target_link_libraries(test_dense_sweep
    PRIVATE
        ttiom_deepseek_test_support
)

ttiom_add_test(NAME dense_sweep COMMAND test_dense_sweep --test-suite-exclude=sweep-sessions LABEL device
               NEEDS TTIOM_MODEL_DIR)
ttiom_add_test(NAME dense_sweep_sessions COMMAND test_dense_sweep --test-suite=sweep-sessions LABEL long LOCKS device
               TIMEOUT 600 NEEDS TTIOM_MODEL_DIR)
