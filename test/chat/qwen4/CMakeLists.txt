# SPDX-License-Identifier: Apache-2.0

# Qwen's chat format tests (007-QWEN4-35B/QWEN-CHAT-FORMAT). They read the oracle cases in test/data/chat/qwen4/ from
# the source tree and write nothing. ttiom_grammar is linked here only, to compile and match the output grammars.
add_executable(test_chat_qwen4
        cases.cpp
        cases.hpp
        grammar_check.cpp
        grammar_check.hpp
        test_cache_cause.cpp
        test_cases.cpp
        test_format.cpp
        test_grammar_oracle.cpp
        test_output_grammar.cpp
        test_output_parser.cpp
        test_parser_oracle.cpp
        test_render.cpp
        test_render_cause.cpp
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

# Each encoding case's render through Qwen's codec on the shipped tokenizer (qwen4_tokenizer_fixture's header-only
# GGUF) against the encoder's ids; links libttiom for check_prompt and the codec. Reads only (< 5 s).
add_executable(test_chat_qwen4_ids
        cases.cpp
        cases.hpp
        test_ids.cpp
)
target_include_directories(test_chat_qwen4_ids PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/test)
target_link_libraries(test_chat_qwen4_ids
    PRIVATE
        ttiom_chat_test_support
        ttiom_test_main
        libttiom
        ttiom_chat
)
target_compile_definitions(test_chat_qwen4_ids
    PRIVATE
        TTIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
        TTIOM_QWEN4_TOKENIZER_GGUF="${TTIOM_QWEN4_TOKENIZER_GGUF}"
)
ttiom_add_test(NAME host_chat_qwen4_ids COMMAND test_chat_qwen4_ids LABEL host NEEDS TTIOM_QWEN4_CHECKPOINT_DIR)
set_tests_properties(host_chat_qwen4_ids PROPERTIES FIXTURES_REQUIRED qwen4_tokenizer_fixture)
