# SPDX-License-Identifier: Apache-2.0

# DeepSeek's dense tests. Device tests open the device through ttiom_dense_test_support's fixture
# (device_fixture.hpp); DeepSeek's golden hooks, drivers and stacks are ttiom_deepseek_test_support (support/). Its
# Model tests test_kv_policy.cpp and test_kv_reach.cpp are part of test_models (test/models/CMakeLists.txt).

add_subdirectory(support)
add_subdirectory(blocks)
add_subdirectory(model)
add_subdirectory(engram)

# TABLES: the layer table, the step tables and the state writes (src/models/deepseek/dense/), on the host and on the
# device.
add_executable(test_dense_tables_host
        test_dense_tables_host.cpp
)

target_include_directories(test_dense_tables_host
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_dense_tables_host
    PRIVATE
        libttiom
        ttiom_deepseek_testkit
        ttiom_test_main
)

ttiom_add_test(NAME host_dense_tables COMMAND test_dense_tables_host LABEL host)

add_executable(test_dense_tables
        test_dense_tables.cpp
)

target_include_directories(test_dense_tables
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_dense_tables
    PRIVATE
        ttiom_dense_test_support
        ttiom_deepseek_testkit
)

ttiom_add_test(NAME device_dense_tables COMMAND test_dense_tables LABEL device)

# KV at several Sessions (BATCH/ROWS/KV): the layout, its bytes, reset(session), a chunk at four Sessions, 32 × 16K's memory;
# exits 77 while $TTIOM_MODEL_DIR holds no manifest.json.
add_executable(test_dense_kv_sessions
        test_dense_kv_sessions.cpp
)

target_include_directories(test_dense_kv_sessions
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_dense_kv_sessions
    PRIVATE
        ttiom_deepseek_test_support
)

ttiom_add_test(NAME dense_kv_sessions COMMAND test_dense_kv_sessions LABEL device NEEDS TTIOM_MODEL_DIR)

# PROBES: the test-only eager mode, on the test's own tensors and through the LayerStack; exits 77 before any
# case while $TTIOM_MODEL_DIR holds no manifest.json.
add_executable(test_dense_probes
        test_dense_probes.cpp
)

target_include_directories(test_dense_probes
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_dense_probes
    PRIVATE
        ttiom_dense_test_support
)

ttiom_add_test(NAME device_dense_probes COMMAND test_dense_probes LABEL device NEEDS TTIOM_MODEL_DIR)

# ATTN on the host: RoPE tables, index lists and the attn.topk point map.
add_executable(test_dense_attn_host
        test_attn_host.cpp
)

target_include_directories(test_dense_attn_host
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_dense_attn_host
    PRIVATE
        libttiom
        ttiom_deepseek_testkit
        ttiom_test_main
)

ttiom_add_test(NAME dense_attn_host COMMAND test_dense_attn_host LABEL host)

# INDEXER on the host: the candidate_pin table and the host port of select_candidate_blocks (candidates_host.hpp).
add_executable(test_dense_indexer_host
        test_indexer_host.cpp
        candidates_host.hpp
)

target_include_directories(test_dense_indexer_host
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_dense_indexer_host
    PRIVATE
        libttiom
        ttiom_deepseek_testkit
        ttiom_test_main
)

ttiom_add_test(NAME dense_indexer_host COMMAND test_dense_indexer_host LABEL host)

# TESTKIT: the host support library's own tests; the golden half reads the real sets.
foreach(area dense_testkit dense_testkit_golden)
  add_executable(test_${area}
          test_${area}.cpp
  )
  target_link_libraries(test_${area}
      PRIVATE
          ttiom_deepseek_testkit
  )
  target_compile_definitions(test_${area}
      PRIVATE
          TTIOM_DENSE_TESTKIT_EXPECTED="${PROJECT_SOURCE_DIR}/test/data/dense_testkit_expected.safetensors"
  )
endforeach()

ttiom_add_test(NAME host_dense_testkit COMMAND test_dense_testkit LABEL host)
ttiom_add_test(NAME host_dense_testkit_golden COMMAND test_dense_testkit_golden LABEL host NEEDS TTIOM_DATA_DIR)

# HARNESS: the golden hooks and the per-layer and forced drivers; the host half's expected values come from the
# golden sets.
add_executable(test_dense_harness_host
        test_dense_harness_host.cpp
)

target_link_libraries(test_dense_harness_host
    PRIVATE
        ttiom_deepseek_test_support
)

ttiom_add_test(NAME dense_harness_host COMMAND test_dense_harness_host LABEL host NEEDS TTIOM_DATA_DIR)

# The device half: the golden hooks and drivers on RUNTIME's identity stages; exits 77 before any case while
# $TTIOM_MODEL_DIR holds no manifest.json (testing::open reads the Device Pack's config and embedding).
# 8.8 s warm, 10.0-10.3 s cold (load 1.4-2.0, io full avg60 4-19, 2026-11-16), 13.5 s with 4 direct readers on
# /v/data1 (io full avg60 up to 21); killed at 180 s once at io full avg60 45 (2026-11-14): I/O starvation of the golden
# mmap reads and the open's reads on a contended disk, no stall. TIMEOUT 300 holds it under load.
add_executable(test_dense_harness
        test_dense_harness.cpp
)

target_include_directories(test_dense_harness
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_dense_harness
    PRIVATE
        ttiom_deepseek_test_support
)

ttiom_add_test(NAME dense_harness COMMAND test_dense_harness LABEL device TIMEOUT 300 NEEDS TTIOM_DATA_DIR TTIOM_MODEL_DIR)

# STACK: the 40-layer stack end to end on BLOCKS-ENTRY's fixture, opened at every layer with Config{}; its checks
# (stack_cases.hpp) are shared with dense_stack_full. Exits 77 before any case while $TTIOM_MODEL_DIR holds no
# manifest.json. STACK: open is the fixture's open (the 40 layers' upload, stack_weights(), and the 81 captures).
# Then the sessions cases (BATCH/ROWS/SESSIONS-TEST, test_stack_sessions.cpp, suite "sessions"): the fixture's stack
# closed, a stack of their own at 4 Sessions (each Session's logits and state rows bitwise those alone in another slot;
# traced = eager) and at 32 (the trace region, no allocation in a step), on the same upload, so the binary uploads the
# weights once in any case order. 37.9 s quiet (load 5.2-7.6, io full avg60 2.6-3.0, 2026-12-07; 40.8 s at load
# 17-30), against 25.7 s + 25.2 s when dense_sessions was an entry of its own with a second upload
# (007-QWEN4-35B/QWEN-CHAT-FORMAT/DEVICE-TESTS-246S).
# Recorded exception (docs/TESTING_MANUAL.md § Recorded exceptions): 107 s quiet (load 0.4-1.0), x 2 = 214 s over the
# Epic's 90 s and Decision 10's 45 s target: the 40-layer upload and open's chunk warm-up (open 23.2 s), which the
# trace measurement needs, and every eager step at 40 layers (~3 s each: replay = eager 30.7 s, hooks and padding
# 28.4 s, allocation 15.2 s);
# its cases are those plan.md Decision 10 keeps. TIMEOUT 300 holds it under load.
add_executable(test_dense_stack
        test_stack.cpp
        test_stack_sessions.cpp
        stack_cases.cpp
        stack_cases.hpp
)

target_include_directories(test_dense_stack
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_dense_stack
    PRIVATE
        ttiom_deepseek_block_checks
        ttiom_deepseek_blocks_fixture
)

ttiom_add_test(NAME dense_stack COMMAND test_dense_stack LABEL device TIMEOUT 300 NEEDS TTIOM_DATA_DIR TTIOM_MODEL_DIR)

# STACK's breadth: per-layer on s2 and c1 at dense-fast's 9 layers, forced at 40 layers on s2's three schedules, c1's
# replay, allocation, hooks and padding, and the M = 32 weight bandwidth; writes nothing but tt-metal's kernel cache
# and logs. 428 s quiet (2026-11-06, load ~1), 95 % of a 7.5-minute device job: every eager step at 40 layers costs
# ~3.5 s (c1 replay = eager alone 131 s, forced 103 s). A run over 450 s is captured as test:slow:dense_stack_full.
#   scripts/device-run --device --timeout 600 -- ctest --test-dir build -R '^dense_stack_full$'
ttiom_dense_full_test(stack TIMEOUT 600 test_stack_full.cpp stack_cases.cpp stack_cases.hpp)

# PREFILL-WINDOW: the dense stack at a grown chunk shape: STACK's per-layer check on s2 and c1 at dense-fast's 9 layers
# over their schedules with a Chunk segment, opened with Config{4096, 4096} (the chunks run at R = 4,096 with padding
# rows). ≈ 75 s as a job (open 15.0 s, the case 59.9 s; 2026-11-23, load 19.9 → 2.6, io full avg60 4.3 → 1.7), every
# worst rel. L2 the same as at Config{4096, 2048}; writes ≈ 2 MiB of its own (a first run at R = 4,096 compiles its
# kernels, ≈ 430 MB into tt-metal's kernel cache). Opt-in (`long`), though under 2 minutes: its ≈ 75 s did not fit
# the device label's then 240 s budget (now 300 s) beside the label's ≈ 190–207 s quiet at the time
# (docs/TESTING_MANUAL.md § Test duration).
#   scripts/device-run --device --wait 1800 --timeout 1350 -- ctest --test-dir build -R '^dense_chunk4096_full$'
ttiom_dense_full_test(chunk4096 TIMEOUT 1200 test_chunk4096_full.cpp stack_cases.cpp stack_cases.hpp)

# ATTENTION (BATCH/ROWS): the per-row top-k and the scorer over the span on synthetic tensors, then one LayerStack at
# four Sessions (blocks' weights, zero MoE): the compressor's partner and state, logit_rows; CHUNK-RING's ring copies
# and a chunk in Session 3, each against the same rows alone; exits 77 while $TTIOM_MODEL_DIR holds no manifest.json.
add_executable(test_dense_rows
        test_dense_rows.cpp
)

target_include_directories(test_dense_rows
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/blocks
)

target_link_libraries(test_dense_rows
    PRIVATE
        ttiom_deepseek_test_support
)

ttiom_add_test(NAME dense_rows COMMAND test_dense_rows LABEL device NEEDS TTIOM_MODEL_DIR)

# KV-DENSE (006-CACHE/KV-IO): LayerStack's read_rows, write_rows, read_point and restore over
# src/models/deepseek/dense/kv_io.
# dense_kv_io: on identity stages (context 8,192, chunk 2,048, 1 and 4 Sessions) the byte round trip, the TILE copy
# rebuilt at restore, the bounds checks and the stale TILE mark; on dense_blocks' layers with zero MoE the restore
# exactness, checked on the final streams (no head upload). The Restore cases share one upload of dense_blocks' layers
# and every open one embedding table (testing::OpenOptions::weights); the upload is its own case (Open with
# dense_blocks' layers at 4 Sessions), a precondition of both Restore cases rather than a check of either, so neither
# carries it (Restore at 4 Sessions was 11.7 s with it at load 19-46). Then Restore at 4 Sessions (8 chunks of up to
# 2,048 rows and 40 decodes), and Restore at 1 Session as two cases (one case was 10.3 s at load 9-16). Times, alone
# (load 1.4-1.9, io full avg60 2.5-3.1, 2026-12-10): open 2.2 s, Restore at 4 Sessions 3.7 s, reference and mid-call
# 3.1 s, odd and even 2.3 s, 11.3 s in all. The open is bound by ~2.1 GB of O_DIRECT reads of the QLC Model Directory
# disk, which other jobs share: beside one competing O_DIRECT reader (dd of host-pack.gguf) it took 5.4-5.9 s, the
# rest unchanged (007-QWEN4-35B/DENSE-KV-IO-OPEN4-SLOW-UNDER-LOAD; 12.8 s with the head's 1.32 GB too under an
# engine's expert reads). Exit 77 while $TTIOM_MODEL_DIR holds no manifest.json. Writes nothing but tt-metal's logs and
# kernel cache.
add_executable(test_kv_io
        test_kv_io.cpp
)

target_include_directories(test_kv_io
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/blocks
)

target_link_libraries(test_kv_io
    PRIVATE
        ttiom_deepseek_test_support
)

ttiom_add_test(NAME dense_kv_io COMMAND test_kv_io --test-case-exclude=Reach*,Rates LABEL device NEEDS TTIOM_MODEL_DIR)
# dense_kv_io_reach (opt-in, every layer's dense weights): KV-ROUNDTRIP's ring reach per layer after every call
# (chunks, short and decode steps, a Prefill Sweep at 1 Session; own and chunk ring at 4) against the bytes the
# writing call left, and a dense round trip through write_rows + restore at each. Two opens of every layer (≈ 13.5 s
# each) and 4-6 chunks and a sweep of 8,191 rows: 78 s of device time (2026-11-27, load 3.4).
# Run: scripts/device-run --device --timeout 900 -- ctest --test-dir build -R '^dense_kv_io_reach$'
# dense_kv_io_rates (opt-in, a measurement): at 131,072 positions on identity stages, Session 0 of 1 and 2 of 4, the
# first and later restores, the Copy cost sums (each ≤ 0.40 s), the rates per object and the retile's DRAM peak, with
# the load and I/O pressure: 8 s of device time (2026-11-27: copy cost 50.5 ms in, 49.9 ms out at both Session counts).
# Run: scripts/device-run --device --timeout 900 -- ctest --test-dir build -R '^dense_kv_io_rates$'
# Both write nothing but tt-metal's logs and kernel cache.
ttiom_add_test(NAME dense_kv_io_reach COMMAND test_kv_io --test-case=Reach* LABEL long TIMEOUT 900 LOCKS device
               NEEDS TTIOM_MODEL_DIR)
ttiom_add_test(NAME dense_kv_io_rates COMMAND test_kv_io --test-case=Rates LABEL long TIMEOUT 900 LOCKS device
               NEEDS TTIOM_MODEL_DIR)
