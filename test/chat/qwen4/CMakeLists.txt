# SPDX-License-Identifier: Apache-2.0

# Qwen's chat format tests (007-QWEN4-35B/QWEN-CHAT-FORMAT). They read the oracle cases in test/data/chat/qwen4/ from
# the source tree and write nothing. ttiom_grammar is linked here only, to compile and match the output grammars.
add_executable(test_chat_qwen4
        cases.cpp
        cases.hpp
        grammar_check.cpp
        grammar_check.hpp
        test_cases.cpp
        test_grammar_oracle.cpp
        test_output_grammar.cpp
        test_output_parser.cpp
        test_parser_oracle.cpp
        test_schema_type.cpp
)

# The internal headers (src/chat/) and the chat tests' helpers ("chat/<name>.hpp").
target_include_directories(test_chat_qwen4 PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/test)

target_link_libraries(test_chat_qwen4
    PRIVATE
        ttiom_chat_test_support
        ttiom_test_main
        ttiom_chat
        ttiom_grammar
)

target_compile_definitions(test_chat_qwen4
    PRIVATE
        TTIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
)

ttiom_add_test(NAME host_chat_qwen4 COMMAND test_chat_qwen4 LABEL host)
set_tests_properties(host_chat_qwen4 PROPERTIES RUN_SERIAL TRUE)  # alone under ctest -j: wall-clock bounds
