# SPDX-License-Identifier: Apache-2.0

# segment_profile (docs/PERF.md § Segment profiles): the Traced Segments and eager prefill chunks of the Model
# Directory's stack (--model-dir) under tt-metal's device profiler, opt-in.
add_executable(test_segment_profile
        segment_profile.cpp
)

target_include_directories(test_segment_profile
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_segment_profile
    PRIVATE
        ttiom_deepseek_test_support
        ttiom_qwen4_test_support
)

# The run's build type and source, for config.json; a build other than RelWithDebInfo refuses to measure.
target_compile_definitions(test_segment_profile
    PRIVATE
        TTIOM_BUILD_TYPE="${CMAKE_BUILD_TYPE}"
        TTIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
)

# The profiled default selection (layers 0, 2, 20 and H; both modes): 97 s (2026-11-12, load 1.6-1.3, io full avg60
# 2.8-1.0; runner max RSS 5.1 GB); ~180 MB into its run directory under $TTIOM_TMP_DIR/segment-profile/ (run.tracy
# 161 MB, the report 19 MB; the summarizer, 21 s and 3.7 GB RSS, adds ~82 MB, 69 MB of it tracy_ops_data.csv),
# removed by hand.
# The first profiled run with a given --program-support compiles the profiler's kernels once (~1.2 GB into tt-metal's
# cache, ~1.5 GB of compiler temporaries). --profiler off: 20 s, 15 KB. --segments all (profiled): 242 s (2026-11-10,
# load 0.8-2.8, io 0.0), 500 MB (run.tracy 438 MB; the summarizer adds 42 MB).
#   scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^segment_profile$' -V
#   TTIOM_SEGMENT_PROFILE_ARGS='--profiler off' scripts/device-run --device --ram --timeout 1350 -- \
#     ctest --test-dir build -R '^segment_profile$' -V
#   TTIOM_SEGMENT_PROFILE_ARGS='--segments all' (the same command as the profiled one)
ttiom_add_test(NAME segment_profile COMMAND test_segment_profile --tracy LABEL model TIMEOUT 1350 LOCKS device ram
               NEEDS TTIOM_MODEL_DIR TTIOM_DATA_DIR)
# The fixed port keeps tracy-capture off other processes' Tracy clients; without TRACY_SYMBOL_OFFLINE_RESOLVE the
# runner crashes at exit while a capture is connected (docs/DEBUGGING.md § Tracy). A dropped-marker warning fails it.
set_property(TEST segment_profile APPEND PROPERTY ENVIRONMENT_MODIFICATION
             TRACY_PORT=set:8786 TRACY_SYMBOL_OFFLINE_RESOLVE=set:1)
set_tests_properties(segment_profile PROPERTIES FAIL_REGULAR_EXPRESSION "markers were dropped")

# Qwen (QWEN-PERF/TOOLS): every Routed Expert Hot, the default selection (layers 0, 1, 3 and H), --mode all (decode
# steps and replays, then one measured prefill chunk at P = 0 after a warm-up chunk).
# Profiled: 230 s (2026-12-11, load 1.7-3.1, io full avg60 10.5-0.9; runner max RSS 22.8 GB); 458 MB into its run
# directory (run.tracy 391 MB; the summarizer, 54 s and 8.7 GB RSS, adds 306 MB, 265 MB of it tracy_ops_data.csv),
# removed by hand. --profiler off: 37 s, 10.2 GB RSS, 110 KB. The deep position: 93 s, 145 MB (+ 246 MB). A first run
# compiles the profiler's kernels and the chunk shape's programs (+ ~2 min). The deep position with a real fill (62
# chunks in an unprofiled fill process, the Session handed over by a 1.49 GB state file under the run directory,
# removed by the run): 243 s (2026-12-12, load 1.1-2.2, io full avg60 0.0-9.4; max RSS 19.6 GB), 137 MB (the
# summarizer adds 274 MB).
#   scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^segment_profile_qwen4$' -V
#   TTIOM_SEGMENT_PROFILE_ARGS='--profiler off' (the same command)
#   TTIOM_SEGMENT_PROFILE_ARGS='--mode prefill --position 126976' (the deep position, real fill)
#   TTIOM_SEGMENT_PROFILE_ARGS='--mode prefill --position 126976 --position-fill jump' (the deep position, a jump)
# The path option reaches the test in its environment, so a shell names it.
ttiom_add_test(NAME segment_profile_qwen4
               COMMAND sh -c "exec \"\$0\" --tracy --model-dir \"\$TTIOM_QWEN4_MODEL_DIR\" --mode all \"\$@\""
                       $<TARGET_FILE:test_segment_profile>
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_QWEN4_MODEL_DIR)
set_property(TEST segment_profile_qwen4 APPEND PROPERTY ENVIRONMENT_MODIFICATION
             TRACY_PORT=set:8786 TRACY_SYMBOL_OFFLINE_RESOLVE=set:1)
set_tests_properties(segment_profile_qwen4 PROPERTIES FAIL_REGULAR_EXPRESSION "markers were dropped")

# opbench (docs/PERF.md § Op microbenchmarks): one op's configurations at the decode shapes, timed as trace replays;
# a tool run by hand, opt-in. It reads no model files; label model and both locks keep it out of every default run
# and alone on the machine.
add_executable(opbench
        opbench.cpp
        ${PROJECT_SOURCE_DIR}/test/ops/gdn_reference.cpp
        ${PROJECT_SOURCE_DIR}/test/ops/hc_reference.cpp
        ${PROJECT_SOURCE_DIR}/test/ops/qsa_attention_reference.cpp
        ${PROJECT_SOURCE_DIR}/test/ops/qsa_index_list_reference.cpp
)

target_include_directories(opbench
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support/deepseek
        ${PROJECT_SOURCE_DIR}/test/ops
)

target_link_libraries(opbench
    PRIVATE
        libttiom
        ttiom_devexp_testkit
)

target_compile_definitions(opbench
    PRIVATE
        TTIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
)

# The whole table (281 benches): 25 s (2026-11-17, load 1.7-1.6, io full avg60 3.3-2.2, warm kernel cache); of it
# mxfp4_matmul/*'s 33: 12 s alone (the host pages and fp64 checks included).
# DRAM-SHARDED's 71 (the weight families, prefill at 2,048 rows included): 12 s. opbench writes no file of its own.
# The 2026-11-11 run (75 benches) was cold (the first compile of its ops' kernels): 170 MiB into tt-metal's kernel
# cache, 228 MiB of the compilers' temporaries under TMPDIR (removed at once), 0.6 MiB of tt-metal logs; a warm run
# writes the logs only. mxfp4_matmul/* add 14 programs to a cold compile.
# bfp8_slot_matmul/*'s 36 (18 cases and their mx- twins): 4.2 s warm, 13 s with its kernels compiled (2026-12-05, load
# 10-20, io full avg60 10-23); its 36 programs (18 per op) add to a cold compile.
# qsa_index_list/*'s 8: 1.1 s warm, 1.8 s with its kernels compiled (2026-12-05, load 2.6-2.5, io full avg60 2.7-2.5);
# 5 programs.
# qsa_attention/*'s 19 (cases and their P and bounding-term variants): 38 s (2026-12-05, load 3.1-2.2, io full avg60
# 0.17-0.13), mostly the host fill, upload and readback of each case's K/V (2 x 67 M values) and its fp64 checks;
# 12 programs.
# gdn_step/*'s 5: 2.7 s warm (2026-12-05, load 1.2-1.2, io full avg60 0.03); 1 program (the bf16 qkv/out combo).
#   scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^opbench$' -V
#   TTIOM_OPBENCH_ARGS='w1/*' scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^opbench$' -V
ttiom_add_test(NAME opbench COMMAND opbench LABEL model TIMEOUT 1350 LOCKS device ram)

add_executable(test_perf
        test_perf.cpp
)

target_link_libraries(test_perf
    PRIVATE
        ttiom_test_main
)

target_compile_definitions(test_perf
    PRIVATE
        TTIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
)

ttiom_add_test(NAME host_perf COMMAND test_perf LABEL host)
