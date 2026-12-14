# SPDX-License-Identifier: Apache-2.0

# CONVERT's C++ check: convert_portable_gguf + test_portable_gguf (Python ttiom-convert -> C++ GgufSet + Tokenizer
# round-trip).
if(NOT UV_EXECUTABLE)
  message(STATUS "uv not found: the convert tests are not registered")
  return()
endif()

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
