# SPDX-License-Identifier: Apache-2.0

# TESTKIT: ttiom_qwen4_testkit's own tests. host_qwen4_testkit reads the committed golden-tiny fixture; the golden
# half reads $TTIOM_DATA_DIR/refdata-qwen4 (headers, manifests, reports and l1's indexer.topk) and exits 77 without it.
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
