# SPDX-License-Identifier: Apache-2.0

# The tokenizer's tests. gen_cases.py writes the committed expected values
# (test/data/tokenizer/cases.jsonl) and gen_class_overrides.py the splitter's
# class overrides (src/tokenizer/unicode-overrides.inc), both from HF
# tokenizers; gen_cases_qwen4.py and gen_class_overrides.py --tiktoken do the same
# for Qwen4 from tiktoken (test/data/tokenizer/qwen4/cases.jsonl,
# src/tokenizer/unicode-overrides-qwen4.inc). Their --check runs make sure a fresh
# run gives the same bytes.
# host_tokenizer_cases checks the codepoint sweep (the last line) on a sample;
# tokenizer_cases_full regenerates it too.
set(qwen4_gguf ${TTIOM_QWEN4_TOKENIZER_GGUF})
cmake_path(GET qwen4_gguf PARENT_PATH qwen4_dir)
if(UV_EXECUTABLE)
  set(python ${UV_EXECUTABLE} run --project python --frozen python -B)
  ttiom_add_test(NAME host_tokenizer_cases
                 COMMAND ${python} test/tokenizer/gen_cases.py --check
                 LABEL host NEEDS TTIOM_CHECKPOINT_DIR WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
  # The full sweep, 4.45M pre-tokenizer calls (~10 s of CPU), opt-in: it changes only with the tokenizers
  # version or tokenizer.json (pinned by the meta line, so host_tokenizer_cases fails), PROBES or the sweep
  # code. Run it after editing either: ctest --test-dir build -R '^tokenizer_cases_full$'
  ttiom_add_test(NAME tokenizer_cases_full
                 COMMAND ${python} test/tokenizer/gen_cases.py --check --full
                 LABEL long NEEDS TTIOM_CHECKPOINT_DIR WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
  ttiom_add_test(NAME host_tokenizer_overrides
                 COMMAND ${python} test/tokenizer/gen_class_overrides.py --check
                 LABEL host WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
  # Qwen4's tokenizer as a header-only GGUF (~6 MiB, a generated input) from the checkpoint's tokenizer files, which
  # the builder's sha256 pins fix: the key needs only the builder (in TTIOM_PYTHON_INPUTS), and the checkpoint
  # path comes from the environment, as path options are not in the CMake cache.
  ttiom_add_test(NAME qwen4_tokenizer_fixture
                 COMMAND sh -c "exec \"\$@\" \"\$TTIOM_QWEN4_CHECKPOINT_DIR\" \"\$0\"" ${qwen4_gguf}
                         ${python} -m ttiom.convert.qwen4_tokenizer
                 LABEL host NEEDS TTIOM_QWEN4_CHECKPOINT_DIR WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
                 OUTPUT ${qwen4_dir} INPUTS ${TTIOM_PYTHON_INPUTS})
  set_tests_properties(qwen4_tokenizer_fixture PROPERTIES FIXTURES_SETUP qwen4_tokenizer_fixture)
  ttiom_add_test(NAME host_tokenizer_qwen4_cases
                 COMMAND ${python} test/tokenizer/gen_cases_qwen4.py --check
                 LABEL host NEEDS TTIOM_QWEN4_CHECKPOINT_DIR WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
  ttiom_add_test(NAME host_tokenizer_qwen4_overrides
                 COMMAND ${python} test/tokenizer/gen_class_overrides.py --tiktoken --check
                 LABEL host WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
else()
  message(STATUS "uv not found: the tokenizer's Python checks (host_tokenizer_cases, tokenizer_cases_full, host_tokenizer_*overrides) are not registered")
endif()

add_executable(test_tokenizer
        cases.hpp
        test_speed.cpp
        test_split.cpp
        test_tokenizer.cpp
        tiny_gguf.hpp
)

# The splitter tests reach split_joyai behind the public header (src/tokenizer/unicode.h).
target_include_directories(test_tokenizer
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_tokenizer
    PRIVATE
        ttiom_test_main
        libttiom
)

target_compile_definitions(test_tokenizer
    PRIVATE
        TTIOM_TOKENIZER_CASES="${PROJECT_SOURCE_DIR}/test/data/tokenizer/cases.jsonl"
        TTIOM_TOKENIZER_QWEN4_CASES="${PROJECT_SOURCE_DIR}/test/data/tokenizer/qwen4/cases.jsonl"
        TTIOM_QWEN4_TOKENIZER_GGUF="${qwen4_gguf}"
)

ttiom_add_test(NAME host_tokenizer COMMAND test_tokenizer --test-suite=host LABEL host)
# The cases on the vocabulary of $TTIOM_ISTA_DIR's shard 1 (its header only, a few MB).
ttiom_add_test(NAME host_tokenizer_vocab COMMAND test_tokenizer --test-suite=vocab
               LABEL host NEEDS TTIOM_ISTA_DIR)
# Encode speed on one thread: the limits hold only in an optimised build without
# sanitizers or a test wrapper; elsewhere the test only prints the times. A 64 KiB
# single-character run must scale linearly at any load and encode in 0.1 s on a
# quiet machine (load1 under the physical cores, io full avg60 under 5).
ttiom_add_test(NAME host_tokenizer_speed COMMAND test_tokenizer --test-suite=speed
               LABEL host NEEDS TTIOM_ISTA_DIR)
set_tests_properties(host_tokenizer_speed PROPERTIES RUN_SERIAL TRUE)  # alone under ctest -j: wall-clock limits
# Qwen4's tokenizer on the full vocabulary (qwen4_tokenizer_fixture's GGUF) against gen_cases_qwen4.py's cases,
# and its encode speed under the speed suite's limits.
ttiom_add_test(NAME host_tokenizer_qwen4 COMMAND test_tokenizer --test-suite=qwen4
               LABEL host NEEDS TTIOM_QWEN4_CHECKPOINT_DIR)
ttiom_add_test(NAME host_tokenizer_qwen4_speed COMMAND test_tokenizer --test-suite=qwen4-speed
               LABEL host NEEDS TTIOM_QWEN4_CHECKPOINT_DIR)
set_tests_properties(host_tokenizer_qwen4 host_tokenizer_qwen4_speed PROPERTIES FIXTURES_REQUIRED qwen4_tokenizer_fixture)
set_tests_properties(host_tokenizer_qwen4_speed PROPERTIES RUN_SERIAL TRUE)  # wall-clock limits
