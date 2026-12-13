# SPDX-License-Identifier: Apache-2.0

# The loader's tests: make_fixtures.py writes the synthetic files into the build
# tree as a ctest fixture setup, and test_loader reads them.
if(NOT UV_EXECUTABLE)
  message(STATUS "uv not found: the loader tests are not registered")
  return()
endif()

set(fixtures ${CMAKE_CURRENT_BINARY_DIR}/fixtures)
set(generate ${UV_EXECUTABLE} run --project python --frozen python -B test/loader/make_fixtures.py)

# OUTPUT: ~618 MiB (the next test ~41 MiB, its _full variant the same 618), a generated input in the machine-wide cache,
# written again only when the generator or ttiom's Python change. That large because the loader reads every format it
# must handle: the Pack and Coded Pack variants of at least D (16 MiB, fixed by the format) each (~325 and ~84 MiB), the
# ISTA shards and the Model Directory (its Coded Pack 22 MiB, its Host Pack 20 MiB), the two mini Qwen directories
# (51 MiB with the converter's BFP8_b pack, 34 MiB without), and the mini Qwen directory's two hand-built version 2
# Coded Packs (~33 MiB; its other directories are hard links). The 19 Host Pack variants are hollow (their filler and
# records file holes): 156 KiB on disk. pytest_host_convert reads it too (python/tests/convert/test_verify.py,
# test/CMakeLists.txt).
set(generator_inputs ${CMAKE_CURRENT_SOURCE_DIR}/make_fixtures.py ${CMAKE_CURRENT_SOURCE_DIR}/fixtures
    ${TTIOM_PYTHON_INPUTS})
ttiom_add_test(NAME loader_fixtures
               COMMAND ${generate} ${fixtures}
               LABEL host TIMEOUT 450 WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
               OUTPUT ${fixtures} INPUTS ${generator_inputs})
set_tests_properties(loader_fixtures PROPERTIES FIXTURES_SETUP loader_fixtures)

# A second run gives the same bytes as loader_fixtures' run: by default its Pack and Coded Pack (--only-pack --coded,
# ~41 MiB, ~1 s), compared with the full set's, which also catches a drift between the subset and the full path. Its
# key also covers ${fixtures}' contents (read, ~380 MiB hashed, nothing written), so a fixtures/ written again, e.g.
# after it was lost, is compared again. The determinism is sampled once per change of the generator, ttiom's Python or
# fixtures/, not in every run. Its entry is left empty once compared: it only marks the check as done, so the cache
# keeps no second copy.
list(JOIN generate " " generate_line)
set(again_packs "")
foreach(file device-pack.gguf coded-pack.gguf)
  list(APPEND again_packs "cmp ${fixtures}/model/${file} ${fixtures}-again/model/${file}")
endforeach()
list(JOIN again_packs " && " compare)
ttiom_add_test(NAME loader_fixtures_deterministic
               COMMAND sh -c "${generate_line} ${fixtures}-again --only-pack --coded && ${compare} &&
                              find ${fixtures}-again -mindepth 1 -delete"
               LABEL host TIMEOUT 450 WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
               OUTPUT ${fixtures}-again INPUTS ${generator_inputs} ${fixtures})
set_tests_properties(loader_fixtures_deterministic PROPERTIES FIXTURES_REQUIRED loader_fixtures)
# LONG: the full second run, for the determinism of the parts the default leaves out (ISTA, Engram, Host Pack, Model
# Directory, the qwen4 directories); an OUTPUT entry like the default, left empty once compared. Writes 618 MiB,
# 10.8 s at load 12 (2026-12-07).
# Run: ctest --test-dir build -R '^loader_fixtures_deterministic_full$' (or scripts/fullcheck full).
set(compare_full "diff -r ${fixtures} ${fixtures}-full && find ${fixtures}-full -mindepth 1 -delete")
ttiom_add_test(NAME loader_fixtures_deterministic_full
               COMMAND sh -c "${generate_line} ${fixtures}-full && ${compare_full}"
               LABEL long TIMEOUT 450 WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
               OUTPUT ${fixtures}-full INPUTS ${generator_inputs} ${fixtures})
set_tests_properties(loader_fixtures_deterministic_full PROPERTIES FIXTURES_REQUIRED loader_fixtures)

# Shapes ISTA cannot be split into are refused. The argparse message (always exit
# 2) shows the refusal, which a bare WILL_FAIL would confuse with any failure.
ttiom_add_test(NAME loader_fixtures_rejects_layers
               COMMAND ${generate} ${fixtures}-rejected --layers 2
               LABEL host WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
set_tests_properties(loader_fixtures_rejects_layers PROPERTIES PASS_REGULAR_EXPRESSION "--layers must be at least 3")
ttiom_add_test(NAME loader_fixtures_rejects_hidden
               COMMAND ${generate} ${fixtures}-rejected --hidden 500
               LABEL host WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
set_tests_properties(loader_fixtures_rejects_hidden PROPERTIES PASS_REGULAR_EXPRESSION "--hidden must be a positive multiple of 256")

add_executable(test_loader
        loader_test.hpp
        test_engram_file.cpp
        test_gguf.cpp
        test_io.cpp
        test_checksum.cpp
        test_coded_pack.cpp
        test_host_pack.cpp
        test_device_pack.cpp
        test_ista.cpp
        test_model_dir.cpp
)

target_link_libraries(test_loader
    PRIVATE
        ttiom_test_main
        ttiom_devexp_testkit
        libttiom
)

target_compile_definitions(test_loader
    PRIVATE
        TTIOM_LOADER_FIXTURES="${fixtures}"
        TTIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
)

# ~2 s quiet, ~8 s under a bulk write to /v/data2: its many-read cases read /dev/shm copies (shm_copy, loader_test.hpp),
# and its scratch is on $TTIOM_TEST_TMP_DIR (scratch_dir, the same), which machine.sh exports to ctest.
ttiom_add_test(NAME host_loader COMMAND test_loader --test-suite=host LABEL host)
set_tests_properties(host_loader PROPERTIES FIXTURES_REQUIRED loader_fixtures)

# The model cases on $TTIOM_ISTA_DIR: headers and 64 slices; 0.8 s (2026-11-20).
ttiom_add_test(NAME model_loader_ista
               COMMAND test_loader --test-suite=model --test-case=ista:* --test-case-exclude=*]
               LABEL model NEEDS TTIOM_ISTA_DIR)

# The model cases on $TTIOM_MODEL_DIR; each exits 77 while it has no manifest.json
# (002-ENGINE/CONVERT builds it). The [full] case reads all 787 GB.
ttiom_add_test(NAME model_loader_modeldir
               COMMAND test_loader --test-suite=model --test-case=modeldir:* --test-case-exclude=*]
               LABEL model NEEDS TTIOM_MODEL_DIR TTIOM_ISTA_DIR TTIOM_CHECKPOINT_DIR)
# The real Host Pack: open, example 2, 8 records against their ISTA slices; ≤ 60 s, writes nothing. Exits 77 while the
# manifest lists no host-pack.gguf (ttiom-convert host-pack adds it).
ttiom_add_test(NAME model_loader_host_pack
               COMMAND test_loader --test-suite=model --test-case=hostpack:model*
               LABEL model NEEDS TTIOM_MODEL_DIR)
# Qwen's real Model Directory with model_by_id("qwen4").files(): open, both Coded Packs' forms and versions, and 64
# random tensors of the Pack and 64 matrices of each Coded Pack verified, ≤ 10 s, writes nothing; exits 77 while it has
# no manifest.json (built by python/tests/qwen4/convert/test_model.py's commands).
ttiom_add_test(NAME model_loader_qwen4dir
               COMMAND test_loader --test-suite=model --test-case=qwen4dir:*
               LABEL model NEEDS TTIOM_QWEN4_MODEL_DIR)
ttiom_add_test(NAME model_loader_modeldir_full
               COMMAND test_loader --test-suite=model --test-case=modeldir:*[full]
               LABEL model TIMEOUT 10800 NEEDS TTIOM_MODEL_DIR)
