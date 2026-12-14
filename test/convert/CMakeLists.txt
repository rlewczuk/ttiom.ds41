# SPDX-License-Identifier: Apache-2.0

# CONVERT's C++ checks:
# - convert_mini_dir (legacy fixture backed by loader_fixtures until LEGACY-CLEANUP)
# - convert_portable_gguf + test_portable_gguf (Python ttiom-convert -> C++ GgufSet + Tokenizer round-trip)
if(NOT UV_EXECUTABLE)
  message(STATUS "uv not found: the convert tests are not registered")
  return()
endif()

set(mini_dir ${CMAKE_CURRENT_BINARY_DIR}/mini)
set(loader_fixtures_dir ${CMAKE_BINARY_DIR}/test/loader/fixtures)

ttiom_add_test(NAME convert_mini_dir
               COMMAND ${UV_EXECUTABLE} run --project python --frozen python -B test/convert/make_mini_dir.py
                       ${mini_dir} ${loader_fixtures_dir}
               LABEL host TIMEOUT 120 WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
set_tests_properties(convert_mini_dir PROPERTIES
                     FIXTURES_REQUIRED loader_fixtures
                     FIXTURES_SETUP convert_mini_dir)

add_executable(test_convert
        test_model_dir.cpp
)

target_link_libraries(test_convert
    PRIVATE
        ttiom_test_main
        libttiom
)

target_compile_definitions(test_convert
    PRIVATE
        TTIOM_CONVERT_MINI_DIR="${mini_dir}"
)

ttiom_add_test(NAME host_convert_modeldir COMMAND test_convert --test-suite=host LABEL host)
set_tests_properties(host_convert_modeldir PROPERTIES FIXTURES_REQUIRED convert_mini_dir)

set(portable_dir ${CMAKE_CURRENT_BINARY_DIR}/portable)
ttiom_add_test(NAME convert_portable_gguf
               COMMAND ${UV_EXECUTABLE} run --project python --frozen python -B test/convert/make_portable_gguf.py
                       ${portable_dir}
               LABEL host TIMEOUT 450 WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
               OUTPUT ${portable_dir} INPUTS ${CMAKE_CURRENT_SOURCE_DIR}/make_portable_gguf.py ${TTIOM_PYTHON_INPUTS})
set_tests_properties(convert_portable_gguf PROPERTIES FIXTURES_SETUP convert_portable_gguf)

add_executable(test_portable_gguf
        test_portable_gguf.cpp
)

target_link_libraries(test_portable_gguf
    PRIVATE
        ttiom_test_main
        libttiom
)

target_compile_definitions(test_portable_gguf
    PRIVATE
        TTIOM_CONVERT_PORTABLE_DIR="${portable_dir}"
)

ttiom_add_test(NAME host_convert_portable_gguf COMMAND test_portable_gguf --test-suite=host LABEL host)
set_tests_properties(host_convert_portable_gguf PROPERTIES FIXTURES_REQUIRED convert_portable_gguf)
