# SPDX-License-Identifier: Apache-2.0

# Engram's host tests; its device add tests (engram_device, engram_full, engram_model, engram_bench) are DeepSeek's,
# in test/models/deepseek/engram/.

# test/CMakeLists.txt finds uv only after this directory; the loader fixtures need it.
find_program(UV_EXECUTABLE uv)

# engram_lookup_host: hashing against golden engram.hash with ISTA shard 1's tables, row reads and Lookup on the
# loader's synthetic Engram File, the dequantization.
if(UV_EXECUTABLE)
  # alloc_hook.cpp replaces the global operator new to count allocations (HOSTEXP's hook).
  add_executable(test_engram_lookup
          test_lookup_host.cpp
          ${PROJECT_SOURCE_DIR}/test/host/alloc_hook.cpp
  )

  target_link_libraries(test_engram_lookup
      PRIVATE
          ttiom_test_main
          ttiom_deepseek_testkit
          libttiom
  )

  target_include_directories(test_engram_lookup
      PRIVATE
          ${PROJECT_SOURCE_DIR}/src
  )

  target_compile_definitions(test_engram_lookup
      PRIVATE
          TTIOM_LOADER_FIXTURES="${PROJECT_BINARY_DIR}/test/loader/fixtures"
  )

  ttiom_add_test(NAME engram_lookup_host COMMAND test_engram_lookup LABEL host NEEDS TTIOM_ISTA_DIR TTIOM_DATA_DIR)
  set_tests_properties(engram_lookup_host PROPERTIES FIXTURES_REQUIRED loader_fixtures)
else()
  message(STATUS "uv not found: engram_lookup_host is not registered")
endif()

# engram_gguf_host: direct Engram reader over portable GGUF shards (single-file and multi-shard).
add_executable(test_engram_gguf
    test_gguf_engram.cpp
    ${PROJECT_SOURCE_DIR}/test/host/alloc_hook.cpp
)

target_link_libraries(test_engram_gguf
    PRIVATE
        ttiom_test_main
        libttiom
)

target_include_directories(test_engram_gguf
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/support
)

ttiom_add_test(NAME engram_gguf_host COMMAND test_engram_gguf LABEL host)
