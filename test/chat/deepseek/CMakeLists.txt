# SPDX-License-Identifier: Apache-2.0

# DeepSeek's chat format tests (003-SERVER/CHAT-TEMPLATE, OUTPUT-PARSER, CONSTRAINED-DECODING/GRAMMAR-BUILD,
# 006-CACHE's cause classifiers). They read DeepSeek's golden pairs in python/tests/client/encoding/ and
# test/data/chat/deepseek/ from the source tree and write nothing. ttiom_grammar is linked here only, to compile and
# match the output grammars.
add_executable(test_chat_deepseek
        break_event.cpp
        break_event.hpp
        cases.cpp
        cases.hpp
        grammar_check.cpp
        grammar_check.hpp
        parser_stream.cpp
        parser_stream.hpp
        render_check.cpp
        render_check.hpp
        test_cache_cause.cpp
        test_format.cpp
        test_golden.cpp
        test_grammar_oracle.cpp
        test_oracle.cpp
        test_output_grammar.cpp
        test_output_parser.cpp
        test_parser_oracle.cpp
        test_render.cpp
        test_render_cause.cpp
        test_render_segments.cpp
)

# The internal headers (src/chat/deepseek/encode.hpp, format.hpp, python_json.hpp) and ttiom_grammar's test
# vocabulary (test/grammar/vocab.hpp).
target_include_directories(test_chat_deepseek PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/test)

target_link_libraries(test_chat_deepseek
    PRIVATE
        ttiom_chat_test_support
        ttiom_test_main
        ttiom_chat
        ttiom_grammar
)

target_compile_definitions(test_chat_deepseek
    PRIVATE
        TTIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
)

ttiom_add_test(NAME host_chat_deepseek COMMAND test_chat_deepseek LABEL host)
set_tests_properties(host_chat_deepseek PROPERTIES RUN_SERIAL TRUE)  # alone under ctest -j: wall-clock bounds
