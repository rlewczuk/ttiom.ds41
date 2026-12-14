# SPDX-License-Identifier: Apache-2.0

# The loader's tests: make_fixtures.py writes the synthetic generic GGUF files
# and data.bin into the build tree as a ctest fixture setup, and test_loader reads them.
if(NOT UV_EXECUTABLE)
  message(STATUS "uv not found: the loader tests are not registered")
  return()
endif()

set(fixtures ${CMAKE_CURRENT_BINARY_DIR}/fixtures)
set(generate ${UV_EXECUTABLE} run --project python --frozen python -B test/loader/make_fixtures.py)

# OUTPUT: generated inputs in the machine-wide cache, written again only when the generator or ttiom's Python change.
set(generator_inputs ${CMAKE_CURRENT_SOURCE_DIR}/make_fixtures.py ${CMAKE_CURRENT_SOURCE_DIR}/fixtures
    ${TTIOM_PYTHON_INPUTS})
ttiom_add_test(NAME loader_fixtures
               COMMAND ${generate} ${fixtures}
               LABEL host TIMEOUT 450 WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
               OUTPUT ${fixtures} INPUTS ${generator_inputs})
set_tests_properties(loader_fixtures PROPERTIES FIXTURES_SETUP loader_fixtures)

# A second run gives the same bytes as loader_fixtures' run. Its key also covers ${fixtures}' contents,
# so a fixtures/ written again is compared again. Its entry is left empty once compared.
list(JOIN generate " " generate_line)
ttiom_add_test(NAME loader_fixtures_deterministic
               COMMAND sh -c "${generate_line} ${fixtures}-again && diff -r ${fixtures} ${fixtures}-again &&
                              find ${fixtures}-again -mindepth 1 -delete"
               LABEL host TIMEOUT 450 WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
               OUTPUT ${fixtures}-again INPUTS ${generator_inputs} ${fixtures})
set_tests_properties(loader_fixtures_deterministic PROPERTIES FIXTURES_REQUIRED loader_fixtures)

add_executable(test_loader
        loader_test.hpp
        test_gguf.cpp
        test_gguf_set.cpp
        test_io.cpp
        test_checksum.cpp
)

target_link_libraries(test_loader
    PRIVATE
        ttiom_test_main
        libttiom
)

target_compile_definitions(test_loader
    PRIVATE
        TTIOM_LOADER_FIXTURES="${fixtures}"
)

# ~2 s quiet, ~8 s under a bulk write to /v/data2: its many-read cases read /dev/shm copies (shm_copy, loader_test.hpp),
# and its scratch is on $TTIOM_TEST_TMP_DIR (scratch_dir, the same), which machine.sh exports to ctest.
ttiom_add_test(NAME host_loader COMMAND test_loader --test-suite=host LABEL host)
set_tests_properties(host_loader PROPERTIES FIXTURES_REQUIRED loader_fixtures)
