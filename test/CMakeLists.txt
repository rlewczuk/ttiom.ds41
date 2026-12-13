# SPDX-License-Identifier: Apache-2.0

# One doctest executable per area: target test_<area>, built from
# test_<area>.cpp, linked with ttiom_test_main and registered once as
# <label>_<area>.

# This checkout's directory name, as ttiom.paths.checkout_name and scripts/clean-tmp name it, for
# test/loader/loader_test.hpp's scratch_base, which the test areas that read the loader fixtures include.
ttiom_checkout_name("${PROJECT_SOURCE_DIR}" checkout_name)
add_compile_definitions(TTIOM_CHECKOUT_NAME="${checkout_name}")

add_executable(test_add
        test_add.cpp
)

target_link_libraries(test_add
    PRIVATE
        ttiom_test_main
        libttiom
)

ttiom_add_test(NAME device_add COMMAND test_add LABEL device)

add_executable(test_ref_dump
        test_ref_dump.cpp
)

target_link_libraries(test_ref_dump
    PRIVATE
        ttiom_test_main
)

target_compile_definitions(test_ref_dump
    PRIVATE
        TTIOM_REF_DUMP_SAMPLE="${PROJECT_SOURCE_DIR}/test/data/ref_dump_sample.safetensors"
)

ttiom_add_test(NAME host_ref_dump COMMAND test_ref_dump LABEL host)

add_subdirectory(dense)
add_subdirectory(engram)

# pytest over python/tests, one test per label (model: two, by the ram lock). An empty selection passes. The long ones:
#   ctest --test-dir build -L long   (their device items: under scripts/device-run --device)
find_program(UV_EXECUTABLE uv)
if(UV_EXECUTABLE)
  set(pytest ${UV_EXECUTABLE} run --project python --frozen pytest)
  # eatmydata: the convert tests' fsync/fdatasync would wait behind any big writer on TTIOM_TMP_DIR's disk
  # (TIMEOUT at load ~15 while a Model Directory build wrote; 002-ENGINE/QUICKCHECK-OVER-BUDGET). Host-only
  # entries only: pytest_device runs tt-metal under device-run, pytest_model builds nothing into the temp disk.
  find_program(EATMYDATA_EXECUTABLE eatmydata)
  set(pytest_nosync ${pytest})
  if(EATMYDATA_EXECUTABLE)
    set(pytest_nosync ${EATMYDATA_EXECUTABLE} ${pytest})
  else()
    message(STATUS "eatmydata not found: pytest_host and pytest_long run with real syncs")
  endif()
  # pytest_host on tmpfs (TTIOM_TMP_FAST=1 -> TTIOM_TEST_TMP_DIR, ttiom.paths.apply_tmp_dir): the convert tests'
  # O_DIRECT reads and syncs would wait behind a Model Directory job on the temp disk
  # (002-ENGINE/QUICKCHECK-OVER-BUDGET); a passing session removes its dir, and apply_tmp_dir removes dead (failed,
  # killed) ones when the next starts. RAM: ~1.3 GB while it runs; at rest at most the last failed or killed session.
  # pytest_long stays on the disk: its fixtures would take ~4.5 GB of RAM there (the user's choice).
  set(pytest_fast ${pytest_nosync} -o tmp_path_retention_policy=failed -o tmp_path_retention_count=1)
  # Four entries, so that the Quickcheck's parallel host phase (ctest -j 4) overlaps them: pytest_host_convert runs
  # python/tests/convert and python/tests/deepseek (the converter's DeepSeek rules), pytest_host_eval
  # python/tests/eval, pytest_host_ref python/tests/ref, pytest_host the rest
  # (--ignore, so a new directory falls into it); together exactly the old single entry's items. All in one checkout
  # share pytest's numbered base dirs safely (each session locks its own; _sweep_dead_sessions keeps live ones).
  # The host phase is its longest parallel chain plus the sum of the RUN_SERIAL entries (~37 s quiet), since ctest
  # starts a RUN_SERIAL entry only once nothing else runs; a single pytest_host (1006 items, 77.7 s at load 12.1,
  # io full avg60 0.0, 2026-11-24: host phase 114 s) held them all back (005-SSD-STREAMING/QUICKCHECK-468S-AT-LOAD-26).
  # TIMEOUT 450: each the sum of its items, under the Quickcheck's ctest -j 4 (2026-11-24, two runs at load 3.1 and
  # 2.8, io full avg60 3.8 and 4.2): pytest_host 556 items, 31.2 s and 31.1 s (items 28.4 s, 28.6 s); pytest_host_eval
  # 236, 29.3 s and 28.2 s (26.8 s, 26.6 s); pytest_host_convert 449, 24.4 s and 18.8 s (21.9 s, 16.8 s);
  # pytest_host_ref 214, 16.4 s and 15.3 s (13.1 s, 13.1 s). Host phase 103 s and 96 s, against 114 s before.
  # COST: ctest starts them first, before it has times of its own.
  set(pytest_host_args ${pytest_fast} -m "not device and not model and not long")
  ttiom_add_test(NAME pytest_host COMMAND ${pytest_host_args} --ignore=python/tests/convert
                 --ignore=python/tests/deepseek --ignore=python/tests/qwen4/convert --ignore=python/tests/eval
                 --ignore=python/tests/ref
                 LABEL host TIMEOUT 450 WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
  ttiom_add_test(NAME pytest_host_convert COMMAND ${pytest_host_args} python/tests/convert python/tests/deepseek
                 python/tests/qwen4/convert LABEL host TIMEOUT 450 WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
  foreach(dir eval ref)
    ttiom_add_test(NAME pytest_host_${dir} COMMAND ${pytest_host_args} python/tests/${dir}
                   LABEL host TIMEOUT 450 WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
  endforeach()
  foreach(entry pytest_host pytest_host_convert pytest_host_eval pytest_host_ref)
    # Small tensors: torch's all-core threads triple the CPU time and starve under parallel agents.
    set_property(TEST ${entry} APPEND PROPERTY ENVIRONMENT_MODIFICATION OMP_NUM_THREADS=set:4 TTIOM_TMP_FAST=set:1)
    set_property(TEST ${entry} PROPERTY COST 1000)
  endforeach()
  # python/tests/convert/test_verify.py reads the loader_fixtures entry (test/loader, registered under the same
  # condition) instead of generating its own copy of the same ~600 MiB (a generated input of each cold run).
  set_property(TEST pytest_host_convert APPEND PROPERTY FIXTURES_REQUIRED loader_fixtures)
  set_property(TEST pytest_host_convert APPEND PROPERTY ENVIRONMENT_MODIFICATION
               TTIOM_LOADER_FIXTURES=set:${CMAKE_CURRENT_BINARY_DIR}/loader/fixtures)
  ttiom_add_test(NAME pytest_device COMMAND ${pytest} -m "device and not model and not long"
                 LABEL device WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
  # -rs, --durations=0: the summary lists the skipped pytests and why, and each pytest's time.
  set(profile python/tests/ref/test_profile.py)
  set(profile_deselects --deselect ${profile}::test_resume_on_the_gpu
                        --deselect ${profile}::test_source_ref_equals_the_hook)
  # ~2.0 GiB under TMPDIR, all of it deepseek/convert/test_engram.py::test_real_write_rows_of_eight_pieces; 798 s, no lock.
  ttiom_add_test(NAME pytest_model COMMAND ${pytest} -m "model and not ram" -rs --durations=0 ${profile_deselects}
                 LABEL model WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
  # The model pytests marked ram, holding the ram lock (002-ENGINE/EVAL/PYTEST-MODEL-RAM-LOCK): REF on the CPU over
  # the real model: 4501 s measured (002-ENGINE/EVAL/PYTEST-MODEL-RAM-LOCK, load 0.1 to 16), under the default
  # 10800 s; ~3 MiB written.
  # python/tests/ref/test_golden_real.py (~6.2 h) is in no entry: a manual check (docs/TESTING_MANUAL.md
  # § Manual checks).
  # Run: scripts/device-run --ram --timeout 11000 -- ctest --test-dir build -R '^pytest_model_ram$'
  ttiom_add_test(NAME pytest_model_ram COMMAND ${pytest} -m "model and ram" -rs --durations=0 ${profile_deselects}
                 --ignore python/tests/ref/test_golden_real.py
                 LABEL model LOCKS ram WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
  # The two profile pytests take the ram and gpu locks per job, so each has its own entry; with no -m they run because
  # they are named by node ID (python/tests/conftest.py leaves out model items otherwise). Deadline = quiet time
  # + 3600 s of lock waits, then the test stops its job and skips with a note (-rs lists it);
  # TIMEOUT = (deadline + 120 s per stop after it) / 0.8, rounded up to 100 s; test_profile.py checks these
  # against its constants. Resume: (900 + 3600 + 2 x 120) / 0.8 = 5925 (a1's stop after the test's own SIGTERM
  # runs outside the deadline).
  # Run without an outer lock: ctest --test-dir build -R '^pytest_model_profile_resume$'
  ttiom_add_test(NAME pytest_model_profile_resume COMMAND ${pytest} -rs --durations=0 ${profile}::test_resume_on_the_gpu
                 LABEL model TIMEOUT 6000 WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
  # REF = hook: (7300 + 3600 + 120) / 0.8 = 13775, rounded up; -s: its REF-vs-golden line reaches the log.
  # Run without an outer lock: ctest --test-dir build -R '^pytest_model_profile_ref$'
  ttiom_add_test(NAME pytest_model_profile_ref COMMAND ${pytest} -rs -s --durations=0
                 ${profile}::test_source_ref_equals_the_hook
                 LABEL model TIMEOUT 13800 WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
  # ~8.1 GB written under TMPDIR (docs/TESTING_MANUAL.md § Test disk writes; 002-ENGINE/TEST-DISK-WRITES audit.md):
  # REF's synthetic ISTA, Engram and config checkpoints (0.6-1.2 GB each) and test_golden.py's copies of data1
  # (~330 MB per test). pytest.ini's tmp_path_retention_policy = failed removes them after a pass.
  ttiom_add_test(NAME pytest_long COMMAND ${pytest_nosync} -m "long and not model"
                 LABEL long WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
  set_property(TEST pytest_long APPEND PROPERTY ENVIRONMENT_MODIFICATION OMP_NUM_THREADS=set:4)
else()
  message(STATUS "uv not found: pytest_host, pytest_device, pytest_model, pytest_model_ram, "
                 "pytest_model_profile_resume, pytest_model_profile_ref and pytest_long are not registered")
endif()

# Qwen4's tokenizer as a header-only GGUF, written by test/tokenizer's qwen4_tokenizer_fixture; read by the tokenizer's
# and the Models' tests.
set(TTIOM_QWEN4_TOKENIZER_GGUF ${CMAKE_CURRENT_BINARY_DIR}/tokenizer/qwen4/tokenizer.gguf)

add_subdirectory(cache)
add_subdirectory(chat)
add_subdirectory(convert)
add_subdirectory(devexp)
add_subdirectory(engine)
add_subdirectory(grammar)
add_subdirectory(host)
add_subdirectory(hostcache)
add_subdirectory(loader)
add_subdirectory(models)
add_subdirectory(moe)
add_subdirectory(placement)
add_subdirectory(prompt_cache)
add_subdirectory(protocol)
add_subdirectory(reader)
add_subdirectory(server)
add_subdirectory(tokenizer)
add_subdirectory(ops)
add_subdirectory(perf)
