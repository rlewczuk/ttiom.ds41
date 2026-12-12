# SPDX-License-Identifier: Apache-2.0

# The tests of ttiom's own device ops.

add_executable(test_rounding
        test_rounding.cpp
)

target_link_libraries(test_rounding
    PRIVATE
        ttiom_dense_test_support
)

# rounding_device: generated cases, the golden rounding set and a sample of s2's call records (one per phase,
# site, in-place and tile class); rounding_long: every s2 record; rounding_model: every cs1 record.
ttiom_add_test(NAME rounding_device COMMAND test_rounding --test-case-exclude=*cs1*,*s2?all*,mock*
               LABEL device NEEDS TTIOM_DATA_DIR)
# scripts/device-run --device --timeout 1350 -- ctest --test-dir build -R '^rounding_long$'
# TIMEOUT 180 (it takes ~10 s): the long default of 5400 s would let a hang hold the device for 1.5 hours.
ttiom_add_test(NAME rounding_long COMMAND test_rounding --test-case=*s2?all*
               LABEL long TIMEOUT 180 LOCKS device NEEDS TTIOM_DATA_DIR)
# scripts/device-run --device --timeout 1350 -- ctest --test-dir build -R '^rounding_model$'
# TIMEOUT 810 (it takes ~70-125 s): + 30 s kill grace + 300 s reset keeps a hang's device hold under 22.5 min.
ttiom_add_test(NAME rounding_model COMMAND test_rounding --test-case=*cs1*
               LABEL model TIMEOUT 810 LOCKS device NEEDS TTIOM_DATA_DIR)

add_executable(test_ops_row_write
        test_row_write.cpp
)

target_link_libraries(test_ops_row_write
    PRIVATE
        ttiom_dense_test_support
)

ttiom_add_test(NAME dense_op_row_write_device COMMAND test_ops_row_write LABEL device TIMEOUT 450)

add_executable(test_ops_sinkhorn
        test_sinkhorn.cpp
)

target_include_directories(test_ops_sinkhorn
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_sinkhorn
    PRIVATE
        ttiom_dense_test_support
        ttiom_deepseek_testkit
)

# The deal of sinkhorn_partition on several grids, host only.
ttiom_add_test(NAME dense_op_sinkhorn_host COMMAND test_ops_sinkhorn --test-case=partition* LABEL host)
ttiom_add_test(NAME dense_op_sinkhorn_device COMMAND test_ops_sinkhorn --test-case-exclude=partition* LABEL device
               TIMEOUT 450 NEEDS TTIOM_DATA_DIR)

add_executable(test_ops_tile_row_write
        test_tile_row_write.cpp
)

target_link_libraries(test_ops_tile_row_write
    PRIVATE
        ttiom_dense_test_support
)

ttiom_add_test(NAME dense_op_tile_row_write_device COMMAND test_ops_tile_row_write LABEL device TIMEOUT 450)

add_executable(test_ops_tile_row_read
        test_tile_row_read.cpp
)

target_include_directories(test_ops_tile_row_read
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_tile_row_read
    PRIVATE
        ttiom_dense_test_support
)

ttiom_add_test(NAME dense_op_tile_row_read_device COMMAND test_ops_tile_row_read LABEL device TIMEOUT 450)

add_executable(test_ops_hc_post
        test_hc_post.cpp
        hc_reference.cpp
)

target_include_directories(test_ops_hc_post
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_hc_post
    PRIVATE
        ttiom_dense_test_support
        ttiom_deepseek_testkit
)

# scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^dense_op_hc_post_long$'
# Opt-in (002-ENGINE/PERF/DECODE-OPS spec § Rules: no Quickcheck device time). ~1.8 s quiet with a warm kernel cache
# (load 2.5), ~6 s with the kernels compiled; writes 0.5 MiB (0.1 by the cases, 0.4 tt-metal's logs). TIMEOUT 180 so
# that a hang holds the device for minutes, not the long default's 1.5 hours.
# The rows: case reads golden s2 (TTIOM_DATA_DIR).
ttiom_add_test(NAME dense_op_hc_post_long COMMAND test_ops_hc_post LABEL long TIMEOUT 180 LOCKS device
               NEEDS TTIOM_DATA_DIR)

add_executable(test_ops_hc_mixes
        test_hc_mixes.cpp
        hc_reference.cpp
)

target_include_directories(test_ops_hc_mixes
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_hc_mixes
    PRIVATE
        ttiom_dense_test_support
        ttiom_deepseek_testkit
)

# The K partition and the reducer order on several grids, host only.
ttiom_add_test(NAME dense_op_hc_mixes_host COMMAND test_ops_hc_mixes --test-case=partition* LABEL host)
# Row independence (docs/architecture.md § 8.2.7 row 4): golden s2 rows of layers 0-1 copied into every row.
# 0.9 s in the Quickcheck with a warm kernel cache (load 15.5 -> 2.0, io 1.1 -> 4.5); writes 0.2 MiB, tt-metal's logs
# 0.1 MiB.
ttiom_add_test(NAME dense_op_hc_mixes_rows COMMAND test_ops_hc_mixes --test-case=rows*
               LABEL device TIMEOUT 120 LOCKS device NEEDS TTIOM_DATA_DIR TTIOM_MODEL_DIR)
# The device cases, opt-in: golden s2 and the Device Pack's layer 1 (TTIOM_MODEL_DIR); the largest upload is
# R = 8,192's 671 MB (three launches, with an fp64 host reference of its rows). 8.2 s with a warm kernel cache (load
# 10.3, io 6.1); writes 0.1 MiB, tt-metal's logs 0.6 MiB and its kernel cache (a cold compile adds its build).
#   scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^dense_op_hc_mixes_long$'
ttiom_add_test(NAME dense_op_hc_mixes_long COMMAND test_ops_hc_mixes --test-case=device*
               LABEL long TIMEOUT 180 LOCKS device NEEDS TTIOM_DATA_DIR TTIOM_MODEL_DIR)

add_executable(test_ops_hc_pre
        test_hc_pre.cpp
        hc_reference.cpp
)

target_include_directories(test_ops_hc_pre
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_hc_pre
    PRIVATE
        ttiom_dense_test_support
        ttiom_deepseek_testkit
)

# scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^dense_op_hc_pre_long$'
# Opt-in (002-ENGINE/PERF/DECODE-OPS spec § Rules: no Quickcheck device time). 1.6 s quiet with a warm kernel cache
# (load 1.3, io 1.9); writes 0.1 MiB, tt-metal's logs 0.1 MiB. TIMEOUT 180 so that a hang holds the device for
# minutes, not the long default's 1.5 hours. The mock: case (a compile check without the device) is left out. The
# rows: case reads golden s2 (TTIOM_DATA_DIR).
ttiom_add_test(NAME dense_op_hc_pre_long COMMAND test_ops_hc_pre --test-case-exclude=mock*
               LABEL long TIMEOUT 180 LOCKS device NEEDS TTIOM_DATA_DIR)

add_executable(test_ops_index_candidates
        test_index_candidates.cpp
)

target_include_directories(test_ops_index_candidates
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_index_candidates
    PRIVATE
        ttiom_deepseek_test_support
)

# The mock: case (a compile check without the device) is left out.
ttiom_add_test(NAME dense_op_index_candidates_device COMMAND test_ops_index_candidates --test-case-exclude=mock*
               LABEL device TIMEOUT 450)

add_executable(test_ops_block_norm
        test_block_norm.cpp
)

target_include_directories(test_ops_block_norm
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_block_norm
    PRIVATE
        ttiom_dense_test_support
        ttiom_deepseek_testkit
)

# The W partition and the reducer order on several grids, host only.
ttiom_add_test(NAME dense_op_block_norm_host COMMAND test_ops_block_norm --test-case=partition* LABEL host)
# The default device case: groups, a zero-centred weight, bf16 and fp32 out at R = 32, W = 8192, G = 2048 against
# fp64, on random inputs (no model files). 0.9 s with the kernels compiled (load 19, io 18; 15 s at load 118 just after
# a device reset); writes 0.1 MiB of tt-metal's logs and its kernel cache on a cold compile.
ttiom_add_test(NAME dense_op_block_norm_device COMMAND test_ops_block_norm --test-case=group:* LABEL device TIMEOUT 90)
# The device cases, opt-in (002-ENGINE/PERF/DECODE-OPS spec § Rules: no Quickcheck device time): golden s2 and the
# Device Pack's layer 1 attn_norm.weight (TTIOM_MODEL_DIR), and the groups' cases on random inputs (among them every
# finite bf16 zero-centred weight); the largest upload is R = 8,192's 168 MB (three launches). The mock: case and the
# default group: case are left out. 4.1 s with the kernels compiled (load 3.3, io 1.8), 25 s into an empty kernel
# cache; writes 0.1 MiB, tt-metal's logs 5.3 MiB and its kernel cache (324 MiB into an empty cache: every kernel the
# entry runs, tt-metal's firmware and the ttnn ops' included).
#   scripts/device-run --device --ram --timeout 450 -- ctest --test-dir build -R '^dense_op_block_norm_long$'
ttiom_add_test(NAME dense_op_block_norm_long COMMAND test_ops_block_norm --test-case-exclude=partition*,mock*,group:*
               LABEL long TIMEOUT 180 LOCKS device NEEDS TTIOM_DATA_DIR TTIOM_MODEL_DIR)

add_executable(test_ops_index_list
        test_index_list.cpp
)

target_include_directories(test_ops_index_list
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support/deepseek
)

target_link_libraries(test_ops_index_list
    PRIVATE
        ttiom_dense_test_support
)

# The deal and the chunk bounds on several grids, host only.
ttiom_add_test(NAME dense_op_index_list_host COMMAND test_ops_index_list --test-case=partition* LABEL host)
# The device cases, opt-in (002-ENGINE/PERF/DECODE-OPS spec § Rules: no Quickcheck device time). The mock: case is
# left out. 1.7 s with a warm kernel cache, 3.8 s with the op's kernels compiled (load 0.5, io 0.3); writes 0.1 MiB,
# tt-metal's logs 0.2 MiB and its kernel cache on a cold compile. TIMEOUT 180 so that a hang holds the device for
# minutes, not the long default's 1.5 hours.
#   scripts/device-run --device --ram --timeout 450 -- ctest --test-dir build -R '^dense_op_index_list_long$'
ttiom_add_test(NAME dense_op_index_list_long COMMAND test_ops_index_list --test-case-exclude=partition*,mock*
               LABEL long TIMEOUT 180 LOCKS device)

# mxfp4_matmul (004-IQUANTS/OP-MXFP4-MATMUL): the host decode against the fixture oracle (test/ops/mxfp4_fixture.py),
# the host planning, and the op on the device.
if(UV_EXECUTABLE)
    add_executable(test_ops_mxfp4_matmul
            test_mxfp4_matmul.cpp
    )

    set(mxfp4_inputs ${CMAKE_CURRENT_BINARY_DIR}/mxfp4_inputs)  # = TTIOM_MXFP4_INPUTS
    target_compile_definitions(test_ops_mxfp4_matmul
        PRIVATE
            TTIOM_MXFP4_INPUTS="${mxfp4_inputs}"
    )

    target_include_directories(test_ops_mxfp4_matmul
        PRIVATE
            ${PROJECT_SOURCE_DIR}/src
    )

    target_link_libraries(test_ops_mxfp4_matmul
        PRIVATE
            ttiom_dense_test_support
            ttiom_devexp_testkit
    )

    # OUTPUT: 0.2 MiB in the generated-input cache, < 1 s once per machine.
    ttiom_add_test(NAME mxfp4_fixture
                   COMMAND ${UV_EXECUTABLE} run --project python --frozen python -B test/ops/mxfp4_fixture.py
                           --output ${mxfp4_inputs}
                   LABEL host WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
                   OUTPUT ${mxfp4_inputs}
                   INPUTS ${CMAKE_CURRENT_SOURCE_DIR}/mxfp4_fixture.py ${TTIOM_PYTHON_INPUTS})
    set_tests_properties(mxfp4_fixture PROPERTIES FIXTURES_SETUP mxfp4_inputs)
    # The oracle uses no BLAS: numpy's import would start one spinning OpenBLAS thread per core, ~2 s of CPU.
    set_property(TEST mxfp4_fixture APPEND PROPERTY ENVIRONMENT_MODIFICATION OPENBLAS_NUM_THREADS=set:1)

    # < 1 s, writes nothing.
    ttiom_add_test(NAME op_mxfp4_matmul_host COMMAND test_ops_mxfp4_matmul --test-suite=host LABEL host)
    set_tests_properties(op_mxfp4_matmul_host PROPERTIES FIXTURES_REQUIRED mxfp4_inputs)
    # ~3 s with a warm kernel cache, each case <= 0.8 s (load 29-32, io full avg60 54-56); writes 0.1 MiB, tt-metal's
    # logs 0.8 MiB. TIMEOUT 180 so that a hang holds the device for minutes.
    ttiom_add_test(NAME op_mxfp4_matmul_device COMMAND test_ops_mxfp4_matmul --test-suite=device LABEL device
                   TIMEOUT 180)
    set_tests_properties(op_mxfp4_matmul_device PROPERTIES FIXTURES_REQUIRED mxfp4_inputs)
else()
    message(STATUS "uv not found: the mxfp4_matmul fixture and its host tests are not registered")
endif()

# gdn_step (007-QWEN4-35B/OP-GDN-STEP): the part table's rules and the fp64 reference (gdn_reference) against HF's
# own functions run in float64 (test/ops/gdn_step_fixture.py).
if(UV_EXECUTABLE)
    add_executable(test_ops_gdn_step
            gdn_reference.cpp
            test_gdn_step.cpp
    )

    set(gdn_inputs ${CMAKE_CURRENT_BINARY_DIR}/gdn_inputs)  # = TTIOM_GDN_INPUTS
    target_compile_definitions(test_ops_gdn_step
        PRIVATE
            TTIOM_GDN_INPUTS="${gdn_inputs}"
    )

    target_include_directories(test_ops_gdn_step
        PRIVATE
            ${PROJECT_SOURCE_DIR}/src
    )

    target_link_libraries(test_ops_gdn_step
        PRIVATE
            ttiom_dense_test_support
    )

    # OUTPUT: 5.2 MiB in the generated-input cache, ~1 s once per machine.
    ttiom_add_test(NAME gdn_step_fixture
                   COMMAND ${UV_EXECUTABLE} run --project python --frozen python -B test/ops/gdn_step_fixture.py
                           --output ${gdn_inputs}
                   LABEL host WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
                   OUTPUT ${gdn_inputs}
                   INPUTS ${CMAKE_CURRENT_SOURCE_DIR}/gdn_step_fixture.py ${TTIOM_PYTHON_INPUTS})
    set_tests_properties(gdn_step_fixture PROPERTIES FIXTURES_SETUP gdn_inputs)
    # numpy's import would start one spinning OpenBLAS thread per core.
    set_property(TEST gdn_step_fixture APPEND PROPERTY ENVIRONMENT_MODIFICATION OPENBLAS_NUM_THREADS=set:1)

    # < 1 s, writes nothing.
    ttiom_add_test(NAME op_gdn_step_host COMMAND test_ops_gdn_step --test-suite=host LABEL host)
    set_tests_properties(op_gdn_step_host PROPERTIES FIXTURES_REQUIRED gdn_inputs)
    # 4.5 s warm, each case <= 1.1 s (2026-12-05, load 0.5-3.3, io full avg60 0.2-3.4); 4.9 s, cases <= 1.3 s at
    # load 42-48; ~8 s with a fresh tt-metal cache (firmware and its 4 programs compiled in the run; the cache then held
    # 124 MiB). Writes 0.4 MiB, tt-metal's logs 0.3 MiB. TIMEOUT 180 so that a hang holds the device for minutes.
    ttiom_add_test(NAME op_gdn_step_device COMMAND test_ops_gdn_step --test-suite=device LABEL device TIMEOUT 180)
    set_tests_properties(op_gdn_step_device PROPERTIES FIXTURES_REQUIRED gdn_inputs)
    # Opt-in: 4,096 rows of one Session against gdn_reference (fp64) per decay class, and 32 Sessions of 64 one-row
    # steps bitwise against each Session alone. 12.9 s warm (2026-12-05, load 1.2 -> 1.1, io full avg60 0.0; the
    # fp64 reference of the 4,096 rows dominates; RSS 0.6 GB); writes 0.1 MiB, tt-metal's logs 0.1 MiB. TIMEOUT 90 so
    # that a hang holds the device for minutes, not the long default's 1.5 hours.
    #   scripts/device-run --device --timeout 900 -- ctest --test-dir build -R '^op_gdn_step_long$'
    ttiom_add_test(NAME op_gdn_step_long COMMAND test_ops_gdn_step --test-suite=long LABEL long TIMEOUT 90
                   LOCKS device)
else()
    message(STATUS "uv not found: the gdn_step fixture and its host tests are not registered")
endif()

# bfp8_slot_matmul (007-QWEN4-35B/OP-BFP8-SLOT-MATMUL): the BFP8_b page decode on hand-built bytes, the K block, and
# the op on the device; no Python fixture.
add_executable(test_ops_bfp8_slot_matmul
        test_bfp8_slot_matmul.cpp
)

target_include_directories(test_ops_bfp8_slot_matmul
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_bfp8_slot_matmul
    PRIVATE
        ttiom_dense_test_support
        ttiom_devexp_testkit
)

# < 1 s, writes nothing.
ttiom_add_test(NAME op_bfp8_slot_matmul_host COMMAND test_ops_bfp8_slot_matmul --test-suite=host LABEL host)
# 8.6 s with its kernels compiled in the run, each case <= 2.1 s (2026-12-05, load 5.6-3.5, io full avg60 2.4-2.9);
# writes 0.3 MiB, tt-metal's logs 1.3 MiB, its kernel cache 45 MiB when cold. TIMEOUT 180 so that a hang holds the
# device for minutes.
ttiom_add_test(NAME op_bfp8_slot_matmul_device COMMAND test_ops_bfp8_slot_matmul --test-suite=device LABEL device
               TIMEOUT 180)

# qsa_attention (007-QWEN4-35B/OP-QSA-ATTENTION): its host partition, the fp64 reference and list builder, and the op on
# the device; no Python fixture.
add_executable(test_ops_qsa_attention
        test_qsa_attention.cpp
        qsa_attention_reference.cpp
)

target_include_directories(test_ops_qsa_attention
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_qsa_attention
    PRIVATE
        ttiom_dense_test_support
        ttiom_devexp_testkit
)

# < 1 s, writes nothing.
ttiom_add_test(NAME op_qsa_attention_host COMMAND test_ops_qsa_attention --test-suite=host LABEL host)
# 3 s with its kernels compiled in the run, each case <= 0.7 s (2026-12-05, load 19-28, io full avg60 1.5-1.1); writes
# 0.2 MiB, tt-metal's logs 0.4 MiB, its kernel cache 5 MiB when cold. TIMEOUT 180 so that a hang holds the device for
# minutes.
ttiom_add_test(NAME op_qsa_attention_device COMMAND test_ops_qsa_attention --test-suite=device LABEL device
               TIMEOUT 180)
# scripts/device-run --device --timeout 450 -- build/test/ops/test_ops_qsa_attention --test-suite=long
# 2026-12-06: 55 s with its kernels compiled in the run (an empty kernel cache), 28-34 s warm, each from load 6-8
# (io full avg60 < 1) rising to 31-41 under its own threaded fp64 references; peak RSS 4.7 GB; writes 1.6 MiB,
# tt-metal's logs 8.2 MiB, its kernel cache 266 MiB when empty (firmware included): under 64 MiB without the kernel
# cache. The prefill case takes 6-14 s (its two fp64 references, ~34 G multiply-adds each), the staged / fallback /
# unstaged case about 4-6 s, the staged repeat and replay, L1 tensors, caller's L1 buffer and L = 45,000 cases about 1-1.7 s each (2026-12-06,
# Round 3: 32 s warm at load 21-32).
ttiom_add_test(NAME op_qsa_attention_long COMMAND test_ops_qsa_attention --test-suite=long LABEL long TIMEOUT 300
               LOCKS device)

# qsa_index_list (007-QWEN4-35B/OP-QSA-INDEX-LIST): the deal and the chunk bounds on several grids and widths, host
# only; the op on the device against the host reference of its formula.
add_executable(test_ops_qsa_index_list
        test_qsa_index_list.cpp
        qsa_index_list_reference.cpp
)

target_include_directories(test_ops_qsa_index_list
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_qsa_index_list
    PRIVATE
        ttiom_dense_test_support
)

# < 1 s, writes nothing.
ttiom_add_test(NAME op_qsa_index_list_host COMMAND test_ops_qsa_index_list --test-suite=host LABEL host)
# 2 s with its kernel compiled in the run, the case 0.9 s (2026-12-05, load 16-58, io full avg60 1.6-1.2); writes
# 0.1 MiB, tt-metal's logs < 0.1 MiB, its kernel cache 0.8 MiB when cold. TIMEOUT 90 so that a hang holds the device for
# minutes.
ttiom_add_test(NAME op_qsa_index_list_device COMMAND test_ops_qsa_index_list --test-suite=device LABEL device
               TIMEOUT 90)
# Opt-in: 5.5 s with its kernels compiled in the run (2026-12-05, load 58-54, io full avg60 1.1); writes 0.4 MiB,
# tt-metal's logs 0.3 MiB, its kernel cache 14 MiB when cold. TIMEOUT 180 so that a hang holds the device for minutes.
#   scripts/device-run --device --timeout 450 -- ctest --test-dir build -R '^op_qsa_index_list_long$'
ttiom_add_test(NAME op_qsa_index_list_long COMMAND test_ops_qsa_index_list --test-suite=long
               LABEL long TIMEOUT 180 LOCKS device)
