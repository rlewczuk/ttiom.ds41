# SPDX-License-Identifier: Apache-2.0

# TESTKIT: ttiom_qwen4_testkit's own tests. host_qwen4_testkit reads the committed golden-tiny fixture; the golden
# half reads $TTIOM_DATA_DIR/refdata-qwen4 (headers, manifests, reports and l1's indexer.topk) and exits 77 while it
# is absent or incomplete (its SHA256SUMS lists no model/s1/ or model/l1/manifest.json yet).
foreach(area qwen4_testkit qwen4_testkit_golden)
  add_executable(test_${area}
          test_${area}.cpp
  )
  target_link_libraries(test_${area}
      PRIVATE
          ttiom_qwen4_testkit
  )
endforeach()
target_compile_definitions(test_qwen4_testkit
    PRIVATE
        TTIOM_QWEN4_GOLDEN_TINY="${PROJECT_SOURCE_DIR}/test/data/qwen4/golden-tiny"
)

ttiom_add_test(NAME host_qwen4_testkit COMMAND test_qwen4_testkit LABEL host)
ttiom_add_test(NAME host_qwen4_testkit_golden COMMAND test_qwen4_testkit_golden LABEL host NEEDS TTIOM_DATA_DIR)

# ENGRAM/POLICY: Qwen's HashPolicy on $TTIOM_QWEN4_MODEL_DIR against refdata-qwen4's s1: engram_policy(dir), the
# row ids of s1's calls and of a seeded run against engram.ids, Lookup's rows against engram.rows. Reads the Engram
# File's header and 1,536 rows (~6 MB), ~1 MB of golden; writes nothing; exits 77 without s1 or the directory's
# manifest.json.
add_executable(test_qwen4_engram_hash
        test_engram_hash.cpp
)
target_include_directories(test_qwen4_engram_hash
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)
target_link_libraries(test_qwen4_engram_hash
    PRIVATE
        ttiom_qwen4_testkit
        libttiom
)
ttiom_add_test(NAME qwen4_engram_hash_host COMMAND test_qwen4_engram_hash
               LABEL host NEEDS TTIOM_DATA_DIR TTIOM_QWEN4_MODEL_DIR)

# QWEN-ENGRAM-FILE: Qwen's RowFormat, RowReader and Lookup on the converter-built mini engram.gguf (version 2) of
# loader_fixtures, against the generator's rtn rows (< 1 s, writes nothing).
if(UV_EXECUTABLE)
  add_executable(test_qwen4_engram
          test_engram.cpp
  )
  target_include_directories(test_qwen4_engram
      PRIVATE
          ${PROJECT_SOURCE_DIR}/src
  )
  target_link_libraries(test_qwen4_engram
      PRIVATE
          ttiom_test_main
          libttiom
  )
  target_compile_definitions(test_qwen4_engram
      PRIVATE
          TTIOM_LOADER_FIXTURES="${PROJECT_BINARY_DIR}/test/loader/fixtures"
  )
  ttiom_add_test(NAME host_qwen4_engram COMMAND test_qwen4_engram --test-suite=host LABEL host)
  set_tests_properties(host_qwen4_engram PROPERTIES FIXTURES_REQUIRED loader_fixtures)

  # ENGRAM/POLICY: Qwen's HashPolicy on plain constants (the mini engram.gguf's, the real config of
  # real_config.hpp), the real-file refusals and engram_policy on the mini Qwen directory (< 1 s, writes nothing).
  # ENGRAM/STAGE adds its rotation helper's cases to this executable.
  add_executable(test_qwen4_engram_host
          test_engram_host.cpp
          support/conv_history.cpp
  )
  target_include_directories(test_qwen4_engram_host
      PRIVATE
          ${PROJECT_SOURCE_DIR}/src
          ${CMAKE_CURRENT_SOURCE_DIR}/support
  )
  target_link_libraries(test_qwen4_engram_host
      PRIVATE
          ttiom_test_main
          libttiom
  )
  target_compile_definitions(test_qwen4_engram_host
      PRIVATE
          TTIOM_LOADER_FIXTURES="${PROJECT_BINARY_DIR}/test/loader/fixtures"
  )
  ttiom_add_test(NAME qwen4_engram_host COMMAND test_qwen4_engram_host LABEL host)
  set_tests_properties(qwen4_engram_host PROPERTIES FIXTURES_REQUIRED loader_fixtures)

  # GR/ARGS: Qwen4Args, check_args, shape and Precision on a committed copy of the real config.json and on the mini
  # Qwen directory's Device Pack (< 1 s, writes nothing); the config entry reads the real config.json only.
  add_executable(test_qwen4_recipe
          test_recipe.cpp
  )
  target_include_directories(test_qwen4_recipe
      PRIVATE
          ${PROJECT_SOURCE_DIR}/src
  )
  target_link_libraries(test_qwen4_recipe
      PRIVATE
          ttiom_test_main
          libttiom
  )
  target_compile_definitions(test_qwen4_recipe
      PRIVATE
          TTIOM_LOADER_FIXTURES="${PROJECT_BINARY_DIR}/test/loader/fixtures"
  )
  ttiom_add_test(NAME host_qwen4_recipe COMMAND test_qwen4_recipe --test-suite=host LABEL host)
  set_tests_properties(host_qwen4_recipe PROPERTIES FIXTURES_REQUIRED loader_fixtures)
  ttiom_add_test(NAME host_qwen4_recipe_config COMMAND test_qwen4_recipe --test-suite=config
                 LABEL host NEEDS TTIOM_QWEN4_CHECKPOINT_DIR)

  # The real engram.gguf in $TTIOM_QWEN4_MODEL_DIR (built by python/tests/qwen4/convert/test_model.py's command):
  # 4,096 rows (the first, the last, each shard's last, random) read by RowReader with Qwen's RowFormat equal
  # engram_sample.py's rtn decode of the checkpoint rows. The sample reads 4,096 rows of the checkpoint and writes
  # 1 MiB; the model case exits 77 without engram.gguf. Both a few seconds.
  #   ctest --test-dir build -R 'model_qwen4_engram'
  set(engram_sample ${CMAKE_CURRENT_BINARY_DIR}/engram-sample)
  ttiom_add_test(NAME model_qwen4_engram_sample
                 COMMAND ${UV_EXECUTABLE} run --project python --frozen python -B
                         test/models/qwen4/engram_sample.py ${engram_sample}
                 LABEL model WORKING_DIRECTORY ${PROJECT_SOURCE_DIR} NEEDS TTIOM_QWEN4_CHECKPOINT_DIR)
  set_tests_properties(model_qwen4_engram_sample PROPERTIES FIXTURES_SETUP qwen4_engram_sample)
  ttiom_add_test(NAME model_qwen4_engram COMMAND test_qwen4_engram --test-suite=model
                 LABEL model NEEDS TTIOM_QWEN4_MODEL_DIR TTIOM_QWEN4_CHECKPOINT_DIR)
  set_tests_properties(model_qwen4_engram PROPERTIES FIXTURES_REQUIRED qwen4_engram_sample)
  target_compile_definitions(test_qwen4_engram PRIVATE TTIOM_QWEN4_ENGRAM_SAMPLE="${engram_sample}")

  # MOE/MINI: MoeStep at Qwen's form (the MoE test kit at the mini's own MoeShape, 4 layers × 4 experts of 64 × 64,
  # k 2, the MXFP4 Host Form on its coded-pack.gguf, a uniform synthetic Usage Profile) on the mini Qwen directory,
  # hook phases called directly on seeded synthetic x and picks: all Hot, mixed, all Cold and budget 0, against the
  # separate HotExpertFfn + MXFP4 kernel sums and DEVEXP's emulation, padding rows 0. 3.5 s
  # (2026-12-09, warm kernel cache), peak RSS 205 MB; writes ≈ 0.6 MiB besides tt-metal's kernel cache and logs
  # (622,592 B in the 2026-12-09 Quickcheck; bound 8 MiB).
  # host_qwen4_moe_profile: the uniform profile writer (4 × 4 and 40 × 256) and the kit loading it (< 1 s, writes
  # < 100 KiB into test temp, removed).
  add_executable(test_qwen4_moe_mini
          test_moe_mini.cpp
  )
  target_include_directories(test_qwen4_moe_mini
      PRIVATE
          ${PROJECT_SOURCE_DIR}/src
  )
  target_link_libraries(test_qwen4_moe_mini
      PRIVATE
          ttiom_moe_testkit
          ttiom_devexp_testkit
  )
  target_compile_definitions(test_qwen4_moe_mini
      PRIVATE
          TTIOM_LOADER_FIXTURES="${PROJECT_BINARY_DIR}/test/loader/fixtures"
  )
  ttiom_add_test(NAME qwen4_moe_mini COMMAND test_qwen4_moe_mini --test-suite=device LABEL device)
  ttiom_add_test(NAME host_qwen4_moe_profile COMMAND test_qwen4_moe_mini --test-suite=host LABEL host)
  set_tests_properties(qwen4_moe_mini host_qwen4_moe_profile PROPERTIES FIXTURES_REQUIRED loader_fixtures)
endif()

add_subdirectory(support)

# GDN/STATE: GdnState and GDN's host tables (src/models/qwen4/dense/gdn_{state,tables}.*). qwen4_gdn_host: the layer
# mapping on real_config.hpp's copy, gdn_parts and the chunk shape's mask and history rows tables (< 1 s, writes
# nothing). qwen4_gdn_state: GdnState at 3 sets on the device and real_config.hpp only (layout, zero-fill, write and
# read bitwise, write isolation, reset's isolation and no allocation, refusals; ≈ 120 MiB each way over PCIe, no
# file I/O): 0.7 s case, 1.3 s entry with the device open; wrote 132 KiB besides tt-metal's logs (2026-12-09
# Quickcheck, warm kernel cache).
# GDN/ROWS32 and GDN/CHUNK (test_gdn_stage.cpp): the GDN stage's 32-row and chunk shapes on the stage-test driver at
# layer 0 (≈ 70 MB of weights, 3 state sets), fed refdata-qwen4's s1 golden attn.x. qwen4_gdn_stage (suite stage):
# F2 in variant A with both states at 64, 96 and 104, F1 in variant A (the eleven gdn.* points in the chunk call) with
# both states at 96 and 104, two parts against one, the stage without a GdnState and the refused chunk options, chunk
# padding invariance, the n = 2 handover, the same chunk twice and the program cache, replay = eager and no
# allocation; 1.9 s entry with the fixture load, CHUNK's five cases 0.27 s (2026-12-09, warm kernel cache, load 0.5,
# io full avg60 0.2); wrote 0.38 MiB (397,312 B: 294,912 in F2, 98,304 in F1) besides tt-metal's logs.
# qwen4_gdn_full (long, suite full; GDN/BREADTH): the 30 GDN layers loaded once (1 set). s1 at layers 0, 1, 2, 38 in
# F1, F2 and F3 (Rows32 [0, 64) + Chunk [64, 96) + Decode), and F1 at chunk R 1,024; l1 at all 30 GDN layers from
# state/2496, Chunk [2496, 2560) at R 2,048 + 8 decode steps (attn.y, both states at 2,560 and 2,568); both conv
# variants everywhere, and in each chunk call the fused config against the phased one bitwise (GDN's config rule); the
# transient DRAM peak (< 600 MiB) and the times of one layer at R 2,048 and 32 rows, printed. 32.6 s entry (2026-12-10,
# load 13, warm kernel cache). The test writes 0 B of its own: the entry's 0.84 MiB (876,544 B) are tt-metal's logs
# (~0.77 MiB in pages) and OpenMPI's sm_segment (76 KiB), and 0 B into its kernel cache (GDN/BREADTH v-001 § Item 7).
#   scripts/device-run --device --timeout 450 -- ctest --test-dir build -R '^qwen4_gdn_full$'
add_executable(test_qwen4_gdn
        test_gdn_host.cpp
        test_gdn_stage.cpp
        test_gdn_state.cpp
)
target_include_directories(test_qwen4_gdn
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)
target_link_libraries(test_qwen4_gdn
    PRIVATE
        ttiom_qwen4_test_support
)
ttiom_add_test(NAME qwen4_gdn_host COMMAND test_qwen4_gdn --test-suite=host LABEL host)
ttiom_add_test(NAME qwen4_gdn_state COMMAND test_qwen4_gdn --test-suite=device LABEL device)
ttiom_add_test(NAME qwen4_gdn_stage COMMAND test_qwen4_gdn --test-suite=stage
               LABEL device NEEDS TTIOM_DATA_DIR TTIOM_QWEN4_MODEL_DIR)
ttiom_add_test(NAME qwen4_gdn_full COMMAND test_qwen4_gdn --test-suite=full
               LABEL long LOCKS device NEEDS TTIOM_DATA_DIR TTIOM_QWEN4_MODEL_DIR)

# QSA/STATE: QsaState and QSA's host tables (src/models/qwen4/dense/qsa_{state,tables}.*). qwen4_qsa_host: the layer
# mapping on real_config.hpp's copy, S, the host bytes form, qsa_tables' hand-written cases and rope_permutation
# against stored.py's values (< 1 s, writes nothing). qwen4_qsa_state: QsaState built directly at N 2 / 4 and a small C
# on the device (forms, refusals; golden s1 state/64 and a synthetic P = 67 state loaded into set 1 and read back
# bitwise, set 0 untouched; topk_large_indices' tie order in QSA's windows): 1 s with the device open, 0.2 MiB written
# besides tt-metal's logs (2026-12-09, warm kernel cache).
# QSA/STAGE: qwen4_qsa_host also holds the stage's open refusals, qsa_score_rows and the golden-picks conversion on
# hand-written rows; qwen4_qsa_golden_host the conversion on s1's golden rows (< 1 s, writes nothing). qwen4_qsa
# (test_qsa_stage.cpp, suite stage): the QSA stage on the stage-test driver at layer 3, s1 fed golden attn.x and golden
# picks in F2 (states at 64, 96, 99, 104) and F1 (the R 512 chunk shape; states at 96, 99, 104): every point, the own
# top-k, the state; 2.0 s entry with the fixture load (2026-12-10, warm kernel cache, load 12.6, io full avg60 15),
# 1.6 MiB written with tt-metal's logs.
# QSA/BREADTH: qwen4_qsa_state also holds tile_row_bytes on ttnn's host TILE pages. qwen4_qsa adds, on one fixture of layer 3
# at 3 sets and C 4,096 (FixtureOptions sessions, context_length), the padded rows (a Rows32 step of one valid row and
# 31 padded rows changes no state byte but the row's own targets) and set independence (s1 [64, 96) as Score16 in set
# 0 alone and in set 2 beside set 1's decode rows, bitwise equal): 0.2–2.4 s and 0.04–0.25 s, the fixture load in the
# first (2026-12-10, warm kernel cache, load 1.8–2.3); qwen4_qsa's four cases ≤ 4.2 s (NARROW-OPS adds the rope32 flat-view case: x·T on the flat view against the batched call at 16 and 4 heads, bitwise; qwen4_qsa 1.8 s in all, 2026-12-13, load ≈ 1), with qwen4_qsa_state's ≈ 1 s inside
# QSA's 15 s.
# qwen4_qsa_long (suite full): QSA/BREADTH's sweep, every QSA layer (3, 7, …, 39) × {s1 F1, s1 F2, l1 from state/2048}
# with their states, one case per qwen4.kv_format on a 10-layer fixture at C 131,072 (bfp8_b 13.7 s, bf16 15.2 s:
# 30 runs and a 10-layer load each, over 10 s as one fixture per format is the cheapest way to cover them); s1 layer 3
# F1 at N 8 sets (row-block scoring, B 64 < R 512: chunk rows 64–95 in block 1) bitwise against N 1, and layer 3 F1
# at Precision{} (reported, finite). 28 s entry (2026-12-10, warm kernel cache, load 1.8–2.3, io full avg60 29–37),
# peak RSS 1.1 GB, 0.1 MiB written besides tt-metal's logs (3.8 MiB) and kernel cache (0 MiB).
#   scripts/device-run --device --timeout 1300 -- ctest --test-dir build -R '^qwen4_qsa_long$'
add_executable(test_qwen4_qsa
        test_qsa_host.cpp
        test_qsa_stage.cpp
        test_qsa_state.cpp
)
target_link_libraries(test_qwen4_qsa
    PRIVATE
        ttiom_qwen4_test_support
)
ttiom_add_test(NAME qwen4_qsa_host COMMAND test_qwen4_qsa --test-suite=host LABEL host)
ttiom_add_test(NAME qwen4_qsa_state COMMAND test_qwen4_qsa --test-suite=device LABEL device NEEDS TTIOM_DATA_DIR)
ttiom_add_test(NAME qwen4_qsa_golden_host COMMAND test_qwen4_qsa --test-suite=host_golden
               LABEL host NEEDS TTIOM_DATA_DIR)
ttiom_add_test(NAME qwen4_qsa COMMAND test_qwen4_qsa --test-suite=stage
               LABEL device NEEDS TTIOM_DATA_DIR TTIOM_QWEN4_MODEL_DIR)
ttiom_add_test(NAME qwen4_qsa_long COMMAND test_qwen4_qsa --test-suite=full
               LABEL long LOCKS device TIMEOUT 1200 NEEDS TTIOM_DATA_DIR TTIOM_QWEN4_MODEL_DIR)

# GR/SKELETON: Qwen's recipe and program skeleton on $TTIOM_QWEN4_MODEL_DIR (layers {0, 3} and the top: ≈ 0.8 GB read
# and uploaded once), placeholders, GR's step tables at R 32 and 512, chunk sets; writes nothing.
# GR/STAGES (test_gr_stages.cpp): GR's reads and writes on the stage-test driver (support/), fed golden inputs of
# refdata-qwen4's s1 and l1 at qwen4-fast's layers {0, 1, 2, 3, 39} (≈ 1.5 GB of weights read and uploaded once, and
# the 1 GB embedding table), the embedding through segment A_0, padding, allocation and chunk-set cases; writes
# nothing. The fixture includes the top (≈ 0.55 GB more), shared with GR/HEAD's cases.
# GR/HEAD (test_gr_head.cpp): the final mix and head fed golden out of layer 39 and final.x (s1 both schedules, l1
# from 2,048), logits() of marked rows, allocation, and the segment skeleton A_1–B_3 and A_39, B_39, H chained with
# stand-ins; reads ≈ 1 MB of golden logits a row checked; writes nothing.
# Doctest suite `full` is qwen4_gr_full (below), never in the default entry.
add_executable(test_qwen4_gr
        test_gr.cpp
        test_gr_stages.cpp
        test_gr_head.cpp
)
target_link_libraries(test_qwen4_gr
    PRIVATE
        ttiom_qwen4_test_support
)
ttiom_add_test(NAME qwen4_gr COMMAND test_qwen4_gr --test-suite-exclude=full
               LABEL device NEEDS TTIOM_DATA_DIR TTIOM_QWEN4_MODEL_DIR)
# GR/HEAD: qwen4_gr_full, the GR reads and writes, the final mix and the head at qwen4-full's per-layer schedules
# (s1 every layer, both schedules; l1's QSA layers from 2,048 and every layer from 2,496), hc set and unset: two
# fixtures of all 40 layers and the top. Budget ≤ 15 min, ≤ 8 MiB written, ≤ 16 GB RAM; measured 2026-12-09 (load
# 4.9, io full avg60 12): 36 s, 0.57 MB written (0.46 MB of them tt-metal's logs), max RSS 1.1 GB.
#   scripts/device-run --device --timeout 900 -- ctest --test-dir build -R '^qwen4_gr_full$'
ttiom_add_test(NAME qwen4_gr_full COMMAND test_qwen4_gr --test-suite=full
               LABEL long LOCKS device TIMEOUT 900 NEEDS TTIOM_DATA_DIR TTIOM_QWEN4_MODEL_DIR)

# ENGRAM/STAGE (test_engram_device.cpp): Qwen's Engram stage and conv history at layer 1 on the stage-test driver,
# fed refdata-qwen4's s1 golden in and engram.rows (and once the production Lookup over engram.gguf's rows): both
# qwen4-fast s1 schedules, the history against state/{64,96,104}, a restore from state/64, padding, two Sessions,
# allocation and the stage without the Engram. Reads layer 1's weights with and without the Engram (≈ 150 MB) and
# ≈ 140 KB of engram.gguf rows; ≈ 30 s warm; writes nothing.
add_executable(test_qwen4_engram_device
        test_engram_device.cpp
)
target_link_libraries(test_qwen4_engram_device
    PRIVATE
        ttiom_qwen4_test_support
        libttiom
)
ttiom_add_test(NAME qwen4_engram_device COMMAND test_qwen4_engram_device
               LABEL device NEEDS TTIOM_DATA_DIR TTIOM_QWEN4_MODEL_DIR)

# MOE/STAGES: the open refusals of hidden_act and norm_topk_prob on real_config.hpp's copy, and the router's host
# pick on golden-tiny's router_probs (< 1 s, writes nothing).
add_executable(test_qwen4_moe_host
        test_moe_host.cpp
)
target_include_directories(test_qwen4_moe_host
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)
target_link_libraries(test_qwen4_moe_host
    PRIVATE
        ttiom_qwen4_testkit
        libttiom
)
target_compile_definitions(test_qwen4_moe_host
    PRIVATE
        TTIOM_QWEN4_GOLDEN_TINY="${PROJECT_SOURCE_DIR}/test/data/qwen4/golden-tiny"
)
ttiom_add_test(NAME host_qwen4_moe COMMAND test_qwen4_moe_host --test-suite=host LABEL host)

# MOE/STAGES (test_moe_stages.cpp): Qwen's router, Shared Expert and ffn_combine on the stage-test driver, fed
# refdata-qwen4's golden ffn.x and routed.out at the ceiling precision. qwen4_moe_stages (suite device): s1 at layer 0
# in both schedules, ffn_combine bit for bit, allocation and chunk sets, and the driver's moe_hook reached by
# hooks(R) (layer 0's weights); 1.3 s. When it was split (2026-12-09) the Quickcheck's device phase was at its then
# 240 s budget (now 300 s), so the rest stayed opt-in: qwen4_moe_stages_full (long, every suite) adds s1 at
# layers 1, 2, 3, 39, l1 at 3 and 39 from 2,048, Precision{} and padding (qwen4-fast's layers, ≈ 1.5 GB read and
# uploaded once); 2.0 s, peak RSS 0.5 GB (2026-12-09, warm page cache). qwen4_moe_stages wrote 0.24 MiB besides
# tt-metal's logs in the 2026-12-09 Quickcheck.
#   scripts/device-run --device --timeout 450 -- ctest --test-dir build -R '^qwen4_moe_stages_full$'
add_executable(test_qwen4_moe_stages
        test_moe_stages.cpp
)
target_link_libraries(test_qwen4_moe_stages
    PRIVATE
        ttiom_qwen4_test_support
        libttiom
)
ttiom_add_test(NAME qwen4_moe_stages COMMAND test_qwen4_moe_stages --test-suite=device
               LABEL device NEEDS TTIOM_DATA_DIR TTIOM_QWEN4_MODEL_DIR)
ttiom_add_test(NAME qwen4_moe_stages_full COMMAND test_qwen4_moe_stages
               LABEL long LOCKS device NEEDS TTIOM_DATA_DIR TTIOM_QWEN4_MODEL_DIR)

# MOE/MODEL (test_moe_direct.cpp): MoeStep at GR's shape().moe on the real MXFP4 Coded Pack, fed refdata-qwen4's
# golden ffn.x, router.picks and router.weights at qwen4-fast's layers and calls, all Hot, mixed, all Cold and
# budget 0: the hook phases called directly against the separate Hot + Cold sums, the emulation and golden routed.out,
# then the same calls through the stage-test driver with the MoeStep as moe_hook (Shared Expert, ffn_combine): ffn.y
# against the emulated one. 80.8 s (2026-12-09, load 7.8, io full avg60 34 -> 4.7; all Hot 40.6 s, mixed 15.3 s, all
# Cold and budget 0 24.0 s; the emulation ≈ 3 s a (set, layer)), peak RSS 11.0 GB; reads ≈ 13 GB (the fixture's
# layers {0, 1, 2, 3, 39}, the picked experts' Coded Pack pages, refdata-qwen4's s1 and l1); writes tt-metal's kernel
# cache (66 MiB, cold compiles) and logs (4.3 MiB) and the few-KiB uniform Usage Profile in test temp; the test
# writes nothing else. The 1.4 MiB the writes report put on the cases' own lines in that cold run (all Hot 1.1,
# mixed 0.3, all Cold 0) are tt-metal's kernel-cache files rewritten in place beside cold compiles, which the cache
# estimate leaves on the case's line (docs/TESTING_MANUAL.md § Test disk writes); a warm run puts ≤ 0.2 MiB a case
# there (MOE/MODEL v-001 § criterion 6). Run alone:
#   scripts/device-run --device --timeout 900 -- ctest --test-dir build -R '^qwen4_moe_direct$'
add_executable(test_qwen4_moe_direct
        test_moe_direct.cpp
)
target_link_libraries(test_qwen4_moe_direct
    PRIVATE
        ttiom_qwen4_test_support
        ttiom_moe_testkit
)
ttiom_add_test(NAME qwen4_moe_direct COMMAND test_qwen4_moe_direct
               LABEL model TIMEOUT 900 LOCKS device NEEDS TTIOM_DATA_DIR TTIOM_QWEN4_MODEL_DIR)

# MOE/MODEL (test_moe_all_hot.cpp): all 10,240 Routed Experts Hot under the default policy and the auto budget (no
# dense weights), s1's chunk schedule at all 40 layers all Hot: S_l 256 at every layer, scan outputs 92,274,688 B,
# 80 L2 writes (41,963,520 B) per decode step. 23.7 s (2026-12-09, load 4.3 -> 8.7, io full avg60 40 -> 27; the
# initial load of 17.1 GB 15.7 s), peak RSS 8.9 GB; reads the Coded Pack whole (≈ 17.3 GB) and s1's golden; writes
# tt-metal's kernel cache (39 MiB, cold compiles) and logs (1.2 MiB) and the few-KiB uniform Usage Profile in test
# temp; the test writes nothing else. The 0.8 MiB the writes report put on the case's own line in that cold
# run are tt-metal's kernel-cache files rewritten in place beside cold compiles, which the cache estimate leaves on the
# case's line (docs/TESTING_MANUAL.md § Test disk writes); a warm run puts ≤ 0.2 MiB there (MOE/MODEL v-001
# § criterion 6). Run alone:
#   scripts/device-run --device --timeout 900 -- ctest --test-dir build -R '^qwen4_moe_all_hot$'
add_executable(test_qwen4_moe_all_hot
        test_moe_all_hot.cpp
)
target_include_directories(test_qwen4_moe_all_hot
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)
target_link_libraries(test_qwen4_moe_all_hot
    PRIVATE
        ttiom_qwen4_test_support
        ttiom_moe_testkit
)
ttiom_add_test(NAME qwen4_moe_all_hot COMMAND test_qwen4_moe_all_hot
               LABEL model TIMEOUT 900 LOCKS device NEEDS TTIOM_DATA_DIR TTIOM_QWEN4_MODEL_DIR)

# KV-POLICY: Qwen's Session state KV I/O (src/models/qwen4/dense/kv_io.*, session_state.cpp) on a loaded Recipe of
# layers {1, 3} with the Engram (all three state parts, ≈ 200 MB of weights), C 8,192 (plan Decisions 1, 2).
# qwen4_kv_io (suite copy): at 4 Sessions byte round trips of rows [0, 4,096) and a point, neighbouring groups and
# pooled tile rows untouched by writes, every other Session untouched (also by GdnState::write), in place and R = 0,
# each bounds error, no allocation, the open check; at 1 Session bfp8_b round trips.
add_executable(test_qwen4_kv_io
        test_kv_io.cpp
)
target_link_libraries(test_qwen4_kv_io
    PRIVATE
        ttiom_qwen4_test_support
)
ttiom_add_test(NAME qwen4_kv_io COMMAND test_qwen4_kv_io --test-suite=copy
               LABEL device NEEDS TTIOM_QWEN4_MODEL_DIR)
# qwen4_kv_io_golden (suite golden): s1's state/64 loaded into Session 0 by the owners' loaders, its rows and point
# restored into Session 1; Engram and GDN at layer 1, QSA at layer 3, over Chunk and Score16 [64, 96) + Decode, both
# Sessions within the per-layer bounds, Session 1 bitwise equal to Session 0. qwen4_kv_io + qwen4_kv_io_golden: 5.1 s
# and 2.9 s entries with the fixture loads (2026-12-10 Quickcheck, warm kernel cache, load 1.6–2.0); write nothing
# besides tt-metal's logs.
ttiom_add_test(NAME qwen4_kv_io_golden COMMAND test_qwen4_kv_io --test-suite=golden
               LABEL device NEEDS TTIOM_QWEN4_MODEL_DIR TTIOM_DATA_DIR)
# qwen4_kv_io_golden_l1 (long, suite golden_l1): l1's state/2048 at layers 3 and 39 (QSA's K, V and tails past 2,048
# positions), Chunk [2,048, 2,560) + Decode; layer 1 loaded only so the GDN part exists. The picks are golden's
# (index_overrides), so the restored pooled keys reach no compared point here: slice_order_case (copy) and
# qwen4_kv_io_full (own picks past 2,048) cover them. 2.7 s entry
# (2026-12-10, warm kernel cache, load 2.9–3.2, io full avg60 20–50).
#   scripts/device-run --device --timeout 900 -- ctest --test-dir build -R '^qwen4_kv_io_golden_l1$'
ttiom_add_test(NAME qwen4_kv_io_golden_l1 COMMAND test_qwen4_kv_io --test-suite=golden_l1
               LABEL long LOCKS device TIMEOUT 900 NEEDS TTIOM_QWEN4_MODEL_DIR TTIOM_DATA_DIR)
# qwen4_kv_io_full (long, suite full): restore exactness on the support's FullStack (all 40 layers: dense stages real,
# qwen4.fp32 at its registry default, the production EngramStage over the Engram File, Routed Experts zeroed, chunk
# 1,024, C 8,192) at 1 and 4 Sessions: Session 0's reference [0, 1,024) (E), [1,024, 2,047) (O), in place at 2,047, 4
# decodes (D at 2,051), [2,051, 3,000) + 8 decodes; a target restored from E, O and D (tail ids seeded as
# DeviceBackend::restore does) continues with bitwise the reference's logits, from O with other tail ids it differs.
# Also the bf16 1-Session byte round trip and pooled-key slices. Before each restore the target runs an unrelated
# stream to 3,009, so every row [0, R) must come from the restore. On FullStack (RUNTIME/TRACE): entry 44.2 s loaded
# (2026-12-10, warm kernel cache, load 17.7 -> 12.3, io full avg60 23): open 15.3 s (1 Session, the first 40-layer open
# of the run) and 5.3 s (4 Sessions), each restore with its clobber 1.5-3.2 s. Before, on its own open: 35.8 s quiet
# (load 1.55, io full avg60 3.8), open 4.7 s and 4.5 s.
#   scripts/device-run --device --timeout 900 -- ctest --test-dir build -R '^qwen4_kv_io_full$'
ttiom_add_test(NAME qwen4_kv_io_full COMMAND test_qwen4_kv_io --test-suite=full
               LABEL long LOCKS device TIMEOUT 900 NEEDS TTIOM_QWEN4_MODEL_DIR)
# qwen4_kv_io_rates (long, suite rates): 1 Session, C 131,072, no stage runs: write and read of rows [0, 131,072)
# (1.47 GB) and of a point (66 MB), bytes, ms and GB/s printed. 2026-12-10 (load 2.7–3.2, io full avg60 50–55): rows
# written 243 ms (6.05 GB/s), read 245 ms (6.00 GB/s); point written 10.3 ms (6.41 GB/s), read 10.4 ms (6.37 GB/s);
# 3.4 s entry.
#   scripts/device-run --device --timeout 900 -- ctest --test-dir build -R '^qwen4_kv_io_rates$'
ttiom_add_test(NAME qwen4_kv_io_rates COMMAND test_qwen4_kv_io --test-suite=rates
               LABEL long LOCKS device TIMEOUT 900 NEEDS TTIOM_QWEN4_MODEL_DIR)

# RUNTIME/TRACE (test_trace.cpp): Qwen's whole program traced on LayerStack at 1 Session, on the support's FullStack
# (context 8,192, chunk 2,048, dense stages and the production EngramStage real, Routed Experts zeroed), one shared
# open per entry. qwen4_trace (suite fast): the 81 captures (each > 0 B, total = the device's trace buffers <= the
# region) and the open line, the hook calls of open (eager at 2,048 and 32, then capturing at 32; no host phase),
# replay = eager (role buffers, logits, Session 0's rows and point) over Prefill 20, 3 decodes, Score 16 and a decode
# with the device phases by step kind, no allocation in a traced decode. 7.3 s entry, open 5.0 s (2026-12-10, warm
# kernel cache, load 6.5 -> 7.5, io full avg60 5.3 -> 5.0); writes 0.1 MiB besides tt-metal's logs (2.8 MiB). Captures
# 24.8 MiB at 1 Session, largest A_3 1.09 MiB (Routed Experts zeroed).
add_executable(test_qwen4_trace
        test_trace.cpp
)
target_link_libraries(test_qwen4_trace
    PRIVATE
        ttiom_qwen4_test_support
)
ttiom_add_test(NAME qwen4_trace COMMAND test_qwen4_trace --test-suite=fast
               LABEL device NEEDS TTIOM_QWEN4_MODEL_DIR)
# qwen4_trace_long (long, suite long; user: RUNTIME adds at most 30 s to the Quickcheck's device phase): replay = eager
# over a 2,048-row chunk, a 100-row chunk at R 2,048, 3 decodes and Score 16; no allocation in a Score Window; the
# graph peaks of a 2,048-row and a 100-row chunk, dram_peak_bytes < 600 MiB (docs/architecture.md § 4.4), printed:
# 128 MiB for both (440 buffer allocations, the chunk shape's). 11.7 s entry alone, open 5.0 s (2026-12-10, warm kernel
# cache, load 6.5 -> 7.5, io full avg60 5.3 -> 5.0); peak RSS 2.3 GB (/usr/bin/time -v); writes 0.1 MiB besides
# tt-metal's logs (2.8 MiB). Run alone:
#   scripts/device-run --device --ram --wait 1800 --timeout 900 -- ctest --test-dir build -R '^qwen4_trace_long$'
ttiom_add_test(NAME qwen4_trace_long COMMAND test_qwen4_trace --test-suite=long
               LABEL long LOCKS device ram TIMEOUT 900 NEEDS TTIOM_QWEN4_MODEL_DIR)

# RUNTIME/SESSIONS (test_sessions.cpp): Qwen's whole program on LayerStack at 4 and 32 Sessions, on the support's
# FullStack (context 4,096, chunk 2,048, dense stages and the production EngramStage real, Routed Experts zeroed), one
# shared open per entry; long (user: RUNTIME adds at most 30 s to the Quickcheck's device phase). Their fast default
# coverage: qwen4_gdn_stage's "two parts against one, a third set unchanged" and "chunk padding rows change nothing",
# qwen4_qsa's "padded rows" and "set independence", qwen4_engram_device's "a padded 32-row step changes only its own
# Session's slot" and "two Sessions in one 32-row step", and qwen4_trace. Over 10 s: the 40-layer open (5 s quiet,
# 9-12 s at load 13) and the plan runs.
# qwen4_sessions (suite case1): a host check of the plan (DeepSeek's case 1 plus M6, a 32-row step with Session 2
# idle); traced = eager over it (role buffers, logits, every Session's rows and point) with every idle Session that
# holds state compared before and after its step (C: 2, M6: 1, in each run), then, in the same case, each Session
# alone in slot 3 - s, its logits rows, rows and point bitwise equal. 12.6 s entry: open 4.9 s, passes 5.2 s, alone
# runs 1.9 s (2026-12-11, warm kernel cache, 1-min load 2.2 -> 2.0, io full avg60 2.6); peak RSS 5.4 GB; writes
# 0.3 MiB besides tt-metal's cache (15.3 MiB) and logs (2.8 MiB). Captures 24.8 MiB at 4 Sessions.
# qwen4_sessions32 (suite case2): the open at 32 Sessions, 81 captures within the region, printed (24.9 MiB, largest
# A_3 1.09 MiB); DeepSeek's case 2 plan: B2 allocates nothing (0 buffer allocations), B3's 500-row chunk dram peak
# 128 MiB < 600 MiB. 7.4 s entry: open 5.0 s, plan runs 1.8 s (2026-12-11, warm kernel cache, 1-min load 2.0 -> 1.9,
# io full avg60 2.6 -> 2.8); peak RSS 1.9 GB; writes 0.4 MiB besides tt-metal's cache (15.0 MiB) and logs (2.8 MiB).
# The binary unfiltered runs both suites (the second closes the first's stack), 19.6 s. Run each alone:
#   scripts/device-run --device --ram --wait 1800 --timeout 900 -- ctest --test-dir build -R '^qwen4_sessions$'
#   scripts/device-run --device --ram --wait 1800 --timeout 900 -- ctest --test-dir build -R '^qwen4_sessions32$'
add_executable(test_qwen4_sessions
        test_sessions.cpp
)
target_link_libraries(test_qwen4_sessions
    PRIVATE
        ttiom_qwen4_test_support
)
ttiom_add_test(NAME qwen4_sessions COMMAND test_qwen4_sessions --test-suite=case1
               LABEL long LOCKS device ram TIMEOUT 900 NEEDS TTIOM_QWEN4_MODEL_DIR)
ttiom_add_test(NAME qwen4_sessions32 COMMAND test_qwen4_sessions --test-suite=case2
               LABEL long LOCKS device ram TIMEOUT 900 NEEDS TTIOM_QWEN4_MODEL_DIR)

# RUNTIME/SWEEP (test_sweep.cpp): Qwen's whole program on LayerStack, the first 8,192 ids of TEXTS' long prompt
# prefilled as one Prefill Sweep (W = 4 at chunk 2,048) and as four chunk steps, each from a cleared Session 0, on the
# support's FullStack (context 8,192, sweep_tokens 8,192). host_qwen4_sweep (suite host): the byte locator naming a
# difference's part (kv_part, first_difference; < 1 s, writes nothing).
add_executable(test_qwen4_sweep
        test_sweep.cpp
)
target_link_libraries(test_qwen4_sweep
    PRIVATE
        ttiom_qwen4_test_support
)
ttiom_add_test(NAME host_qwen4_sweep COMMAND test_qwen4_sweep --test-suite=host LABEL host)
# qwen4_sweep (long, suite sweep; user: RUNTIME adds at most 30 s to the Quickcheck's device phase): logits of the last
# position (every 4-byte word), QSA K/V and pooled-key rows [0, 8,192) and the point at 8,192 bitwise equal; the ids'
# sha256 equal to manifest.json's ids_sha256; the hook log shows the sweep layer-major (each layer's 4 chunks), the
# chunk steps step-major. Prints the sweep store: 330,366,976 B, 53,770 B a row past the first chunk. Fast default
# coverage: dense_sweep (the Model-free sweep mechanism), qwen4_gdn_stage's chunk handover (the Recurrent State across
# chunks), qwen4_trace. Over 10 s: the 40-layer open plus 16,384 prefill rows. 12.7 s warm (2026-12-11, load 2.1 -> 2.0,
# io full avg60 5.5 -> 5.2; open 5.0 s, the chunk steps 3.3 s, the sweep 3.3 s); peak RSS 1.9 GB (/usr/bin/time -v);
# writes 0.1 MiB besides tt-metal's logs (2.8 MiB). Run alone:
#   scripts/device-run --device --ram --wait 1800 --timeout 900 -- ctest --test-dir build -R '^qwen4_sweep$'
ttiom_add_test(NAME qwen4_sweep COMMAND test_qwen4_sweep --test-suite=sweep
               LABEL long LOCKS device ram TIMEOUT 900 NEEDS TTIOM_QWEN4_MODEL_DIR TTIOM_DATA_DIR)

# RUNTIME/LAYERS (test_layers.cpp): Qwen's per-layer and free drivers over the 40-layer LayerStack
# (support/layer_drivers.hpp: FullStack with replay off and an EagerMode), QWEN-GOLDEN's qwen4-fast and qwen4-full run
# through them, every number printed beside its c and bound (bounds.hpp, unchanged). host_qwen4_layers (suite host): the
# step plans, golden pick weights, set comparison and worst table on synthetic rows and golden-tiny's report (< 1 s,
# writes nothing). Each device entry is one case (one 40-layer open shared by the entry's Runs).
add_executable(test_qwen4_layers
        test_layers.cpp
)
target_link_libraries(test_qwen4_layers
    PRIVATE
        ttiom_qwen4_test_support
)
target_compile_definitions(test_qwen4_layers
    PRIVATE
        TTIOM_QWEN4_GOLDEN_TINY="${PROJECT_SOURCE_DIR}/test/data/qwen4/golden-tiny"
)
ttiom_add_test(NAME host_qwen4_layers COMMAND test_qwen4_layers --test-suite=host LABEL host)
# qwen4_layers_fast, _kv_bf16, _fp32_none (long: over 10 s, one 40-layer open shared by the entry's Runs, open ≈ 5 s):
# qwen4-fast's two per-layer Runs, Routed Experts zeroed (golden routed.out fed), at the defaults, qwen4.kv_format bf16
# and qwen4.fp32 "" (plus the "differs" case: s1's first Chunk's out at the fast layers, "" stack against the default).
# The own router.picks and indexer.topk untied fractions are reported only (user, LAYERS rounds 1, 3).
# 2026-12-10 quiet, warm kernel cache: 14.3 s, 13.3 s and 18.4 s (two more opens) (load 4.1 -> 2.8, io full avg60
# 1.0 -> 2.5); rerun alone 13.3, 13.0 and 18.2 s (load 5.7 -> 3.1, io full avg60 5.0 -> 4.8). Peak RSS 2.5 GB; each
# writes 0.1 MiB besides tt-metal's logs (2.8, 2.8 and 5.6 MiB). Worst ratio number / bound: out/mid 0.060, 0.060,
# 0.058; other points 0.369, 0.362, 0.460 (shared.out decode); own indexer.topk 0. Reported only: own router.picks
# untied 25.0, 12.5 (l1 L39 Decode, 0.25 and 0.125 against 0.01), 1.56 (s1 L3 Rows32). Run each alone:
#   scripts/device-run --device --ram --wait 1800 --timeout 900 -- ctest --test-dir build -R '^qwen4_layers_fast$'
#   scripts/device-run --device --ram --wait 1800 --timeout 900 -- ctest --test-dir build -R '^qwen4_layers_fast_kv_bf16$'
#   scripts/device-run --device --ram --wait 1800 --timeout 900 -- ctest --test-dir build -R '^qwen4_layers_fast_fp32_none$'
# qwen4_layers_full (model): qwen4-full's five Runs with real Routed Experts (an MXFP4 MoeStep, uniform Usage Profile
# of a few KiB in test temp) at DeviceConfig's 160 MiB trace region: its captures 86.4 MiB, largest B_0 1.65 MB
# (211.4 MiB before RUNTIME/MOE-TRACE-SIZE); the allocations during the captures, the transients and, under
# TT_METAL_TRACE_ALLOC_TRACKING=1, tt-metal's tracker are checked. 83.0 s warm (2026-12-10, load 0.8 -> 1.1, io full
# avg60 7.1; open 19.9 s with the 14.4 s initial load), 100.4 s at load 10.9 (io full avg60 10.5; open 28.5 s),
# peak RSS 14.3 GB; writes 0.2 MiB besides tt-metal's logs (5.1 MiB); cold, LAYERS measured 100.8 s (load 6.5 -> 16.5)
# and 103.5 MiB of tt-metal's cache. Worst ratio number / bound: out/mid 0.629 (s1 L23 Rows32 out), other points 0.537
# (s1 L23 Decode shared.out), free top-1 0.870 (s1 prefill), free KL 0.708 (l1 decode 1.049; bound max(0.05,
# 2 max(c, h)), h the M2 Coded Pack's host reference, FREE-KL-GAP). Reported only (user, LAYERS rounds 1, 3): own
# indexer.topk untied, worst 1.56 (l1 L15 Chunk, one pick, gap 0.0110); own router.picks untied, worst 25.0 (l1
# L39 Decode, 0.25 against 0.01). Alone, ≥ 16 GB RAM free, no build running:
#   scripts/device-run --device --ram --wait 1800 --timeout 1800 -- ctest --test-dir build -R '^qwen4_layers_full$'
ttiom_add_test(NAME qwen4_layers_fast COMMAND test_qwen4_layers --test-suite=fast
               LABEL long TIMEOUT 900 LOCKS device ram NEEDS TTIOM_QWEN4_MODEL_DIR TTIOM_DATA_DIR)
ttiom_add_test(NAME qwen4_layers_fast_kv_bf16 COMMAND test_qwen4_layers --test-suite=fast_kv_bf16
               LABEL long TIMEOUT 900 LOCKS device ram NEEDS TTIOM_QWEN4_MODEL_DIR TTIOM_DATA_DIR)
ttiom_add_test(NAME qwen4_layers_fast_fp32_none COMMAND test_qwen4_layers --test-suite=fast_fp32_none
               LABEL long TIMEOUT 900 LOCKS device ram NEEDS TTIOM_QWEN4_MODEL_DIR TTIOM_DATA_DIR)
ttiom_add_test(NAME qwen4_layers_full COMMAND test_qwen4_layers --test-suite=full
               LABEL model TIMEOUT 1800 LOCKS device ram NEEDS TTIOM_QWEN4_MODEL_DIR TTIOM_DATA_DIR)
set_property(TEST qwen4_layers_full APPEND PROPERTY ENVIRONMENT_MODIFICATION TT_METAL_TRACE_ALLOC_TRACKING=set:1)

# RUNTIME/ENGINE (test_engine.cpp): the engine on $TTIOM_QWEN4_MODEL_DIR. Their fast default coverage: fake.model
# qwen4's engine cases (test/engine) and qwen4_trace's fast part.
add_executable(test_qwen4_engine
        test_engine.cpp
)
target_include_directories(test_qwen4_engine
    PRIVATE
        ${PROJECT_SOURCE_DIR}/test/engine
)
target_link_libraries(test_qwen4_engine
    PRIVATE
        ttiom_qwen4_engine_support
)
target_compile_definitions(test_qwen4_engine
    PRIVATE
        TTIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
        TTIOM_BIN="$<TARGET_FILE:ttiom>"
)
add_dependencies(test_qwen4_engine ttiom)
# qwen4_engine (case engine): build/ttiom at Qwen's defaults (context_length 131,072, sessions 1, sweep_tokens auto,
# the directory's shipped Usage Profile) but memory.cap_mib 131,072 and moe.host_fill false; one 32-token greedy "The
# capital of France is": the startup lines (no usage_profile diag), "Paris", the decode counts (81 and 41 + 1 per step
# exactly, writes <= 138 per step, per-class perf_writes means; E0, E and L3 one zero region more after the short
# prompt). 17.0 s warm (2026-12-11, QWEN-RUNS/USAGE-PROFILE v-002, the shipped profile, run alone); peak RSS 18.6 GB
# (build/ttiom's VmHWM, QWEN-STACK/ASSEMBLY); writes 0.3 MiB besides tt-metal's logs (3.0 MiB). Decode perf_writes means
# on the shipped profile: p 11.9, e0 1.03, e 1.03, l2 48.2, l3 40.03 (3,168 writes in 31 steps; the uniform profile
# gave l2 4.2, l3 39.4). TIMEOUT 130 (the in-test deadline 120 s): with a cold kernel cache Qwen's whole program
# compiles, 75.6 s (2026-12-11, QWEN-STACK/RUNTIME, a fresh TT_METAL_CACHE, load 5.4 -> 5.1, io full avg60 2.8 -> 1.8;
# 1.0 GB of tt-metal's cache). Run alone, >= 16 GB RAM free:
#   scripts/device-run --device --ram --wait 1800 --timeout 900 -- ctest --preset model -R '^qwen4_engine$'
ttiom_add_test(NAME qwen4_engine COMMAND test_qwen4_engine --test-case=engine
               LABEL model TIMEOUT 130 LOCKS device ram NEEDS TTIOM_QWEN4_MODEL_DIR)
# qwen4_engine_bfp8 (case engine_bfp8, QWEN-RUNS/8BIT): build/ttiom at host.form bfp8_b, Qwen's defaults otherwise
# (context_length 131,072) but memory.cap_mib 131,072; one 32-token greedy "The capital of France is": ready, one Host
# Cache class of 3,342,336 B in memory_ledger, Hot and Cold picks both > 0. TIMEOUT 180 (the in-test deadline 165 s: a cold kernel cache compiles Qwen's program, 75.6 s).
# 19.2 s (2026-12-11, QWEN-RUNS/8BIT, warm kernel cache, load 16.1 -> 14.7, io full avg60 76.7 -> 59.3: another job's
# reads; open 6.8 s, cache_slots 7,926 of 10,240 experts, the initial load cancelled at the end: 701 loaded); peak RSS
# 13.2 GB (ru_maxrss); writes 20 KiB (the kept run lines) besides tt-metal's (cache 7.7 MiB, logs 3.3 MiB, a kernel compile 10.8 MiB). Run
# alone, >= 16 GB RAM free:
#   scripts/device-run --device --ram --wait 1800 --timeout 900 -- ctest --preset model -R '^qwen4_engine_bfp8$'
ttiom_add_test(NAME qwen4_engine_bfp8 COMMAND test_qwen4_engine --test-case=engine_bfp8
               LABEL model TIMEOUT 180 LOCKS device ram NEEDS TTIOM_QWEN4_MODEL_DIR)
# qwen4_engine_repro (case engine_repro): ttiom-eval repro's method in process (support/engine_run.hpp), kReproSets
# (Reproducible Mode, context 8,192, memory.cap_mib 32,768, no fill): two 256-token greedy generates of passage.txt
# on engine A, one on a fresh engine B; the three id lists, Session 0's position (1,335) and the 16 fixed ids' 16 x
# 248,320 fp32 score logits bitwise equal; the finals' waits end 400 s after the case starts (TIMEOUT 450). 154.4 s
# warm (2026-12-11, QWEN-STACK/ASSEMBLY, run alone, load 3.0 -> 1.7, io full avg60 3.2 -> 12.7; opens 6.6 and 5.9 s,
# engine A's two generates 88.3 s, engine B's 51.2 s); peak RSS 18.7 GB; writes 4.4 MiB besides tt-metal's logs
# (4.2 MiB). Run alone, >= 16 GB RAM free:
#   scripts/device-run --device --ram --wait 1800 --timeout 1500 -- ctest --preset model -R '^qwen4_engine_repro$'
ttiom_add_test(NAME qwen4_engine_repro COMMAND test_qwen4_engine --test-case=engine_repro
               LABEL model TIMEOUT 450 LOCKS device ram NEEDS TTIOM_QWEN4_MODEL_DIR)
# qwen4_engine_repro_tier (case engine_repro_tier, QWEN-RUNS/REPRO): kReproSets + moe.reproducible_tier host at
# cache.budget_mib "auto" and 4,096 (different cache_slots): the 256 greedy ids of passage.txt and the 16 fixed ids'
# score logits bitwise equal, 0 Hot picks; a frozen engine's 16-token generate has Hot picks; the finals' waits end
# 360 s after the case starts (TIMEOUT 400). 137.0 s warm (2026-12-11, QWEN-RUNS/REPRO, run alone, load 16.6 -> 7.5,
# io full avg60 15.6 -> 21.8; cache_slots 10,240 / 2,549, runs 57.6 / 36.7 / 20.9 s); peak RSS 19.6 GB; writes
# 6.3 MiB besides tt-metal's logs (4.2 MiB). Host decode 129.5 ms a token at "auto", 89.9 at 4,096 (frozen at "auto"
# 121.2; docs/MODELS.md § 6.11 item 6). Run alone, >= 16 GB RAM free:
#   scripts/device-run --device --ram --wait 1800 --timeout 1200 -- ctest --preset model -R '^qwen4_engine_repro_tier$'
ttiom_add_test(NAME qwen4_engine_repro_tier COMMAND test_qwen4_engine --test-case=engine_repro_tier
               LABEL model TIMEOUT 400 LOCKS device ram NEEDS TTIOM_QWEN4_MODEL_DIR)

# ASSEMBLY (test_engine_cache.cpp): Qwen's Prompt Cache through the engine, in process on RUNTIME's harness with a
# ForwardBackend (test/engine/support/forward_backend.hpp) watching the engine's saves and restores. Their fast default
# checks: fake.model qwen4's Prompt Cache cases (test/engine) and KV-POLICY's LayerStack restores.
add_executable(test_qwen4_engine_cache
        test_engine_cache.cpp
)
target_include_directories(test_qwen4_engine_cache
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/engine
)
target_link_libraries(test_qwen4_engine_cache
    PRIVATE
        ttiom_qwen4_engine_support
)
target_compile_definitions(test_qwen4_engine_cache PRIVATE TTIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
# qwen4_engine_cache_exact (case cache_exact): kReproSets with prompt_cache.reproducible, sessions 2,
# prompt_cache.device.sessions 1, prompt_cache.host.mib 1,024; three engines. E1: A (passage.txt, 1,080 ids, mark 777,
# history_end 1,080, 32 ids), then B_dev (in place, tier device) and B_host (from host) at R 1,111: B_host's state
# right after its restore A's saved end state, both B sets' ids, rows below the position, points and 16-id score
# logits bitwise equal; A's calls end at 777 and 1,080. E2: A, then C (A's first 777 ids + 680 others) restored at 777
# from host with a point (not in place), its state right after the restore A's at 777. E3: C with the mark on a fresh
# engine: ids and score logits bitwise E2's; E3's calls end at 777 and 1,457. 113.1 s (2026-12-11, warm kernel cache,
# load 0.7 -> 1.0, io full avg60 17.4 -> 30.4: the job's own model reads, entries run in sequence; opens 6.9, 5.9
# and 5.5 s, A 26.2 s, B_dev and B_host 4.5 s, C 8.1 s restored and 26.6 s cold; restore_ms B_dev 25.2, B_host 38.3,
# C 34.4); peak RSS 20.6 GB; 9.2 MiB written besides tt-metal's logs (4.1 MiB). TIMEOUT 300 (the finals' waits end
# 270 s after the case starts): 2.7x the measured time, room for a cold kernel cache's first open (qwen4_engine's cold
# run: + 60 s). Run alone, >= 16 GB RAM free:
#   scripts/device-run --device --ram --wait 1800 --timeout 900 -- ctest --preset model -R '^qwen4_engine_cache_exact$'
ttiom_add_test(NAME qwen4_engine_cache_exact COMMAND test_qwen4_engine_cache --test-case=cache_exact
               LABEL model TIMEOUT 300 LOCKS device ram NEEDS TTIOM_QWEN4_MODEL_DIR)
# qwen4_engine_cache_ssd (case cache_ssd): kReproSets with prompt_cache.reproducible, sessions 1,
# prompt_cache.host.mib 1,024, a temp SSD dir under TMPDIR (max_gib 1). Engine 1: A (passage.txt, 32 ids), then B (A +
# its ids + 16 ids) in place (no side Request: the write budget, ASSEMBLY round 1 Q3); engine 2: B queued before ready,
# restored from SSD at R 1,111: the same 32 ids, the Session's rows below its position, point and the 16 ids' score
# logits after run() bitwise equal, ssd_cache_bytes the restored files' sizes (2 Blocks of 5,744,640 B payload, the
# point's 66,173,952 B plus its rows from 1,024: 78,757,888 B with the headers). 60.8 s (2026-12-11, warm kernel cache,
# load 1.0, io full avg60 30.4 -> 38.6: the job's own model reads, entries run in sequence; opens 6.8 and 5.9 s,
# A 22.9 s, engine 1's B 4.1 s, engine 2's B 18.6 s; restore_ms 0.04 in place and 82.3 from SSD); peak RSS 19.2 GB;
# 144.3 MiB written by the case (both engines' generation-end points and Blocks on SSD, within the 256 MiB budget of
# ASSEMBLY's spec), besides tt-metal's logs (3.0 MiB). TIMEOUT 180 (the waits end 160 s after the case starts): 3x the
# measured time, room for a cold first open. Run alone, >= 16 GB RAM free:
#   scripts/device-run --device --ram --wait 1800 --timeout 900 -- ctest --preset model -R '^qwen4_engine_cache_ssd$'
ttiom_add_test(NAME qwen4_engine_cache_ssd COMMAND test_qwen4_engine_cache --test-case=cache_ssd
               LABEL model TIMEOUT 180 LOCKS device ram NEEDS TTIOM_QWEN4_MODEL_DIR)
