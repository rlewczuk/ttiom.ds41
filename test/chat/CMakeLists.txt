# SPDX-License-Identifier: Apache-2.0

# ttiom_chat's Model-free tests (003-SERVER/CONSTRAINED-DECODING/GRAMMAR-BUILD, 007-QWEN4-35B/SEAMS/CHAT-FORMAT); each
# Model's chat tests are in <model>/. They write nothing. ttiom_grammar is linked here only, to compile and match the
# output grammars, which the JSON Schema cases build through DeepSeek's format (deepseek/grammar_check.cpp).
add_executable(test_chat
        deepseek/cases.cpp
        deepseek/cases.hpp
        deepseek/grammar_check.cpp
        deepseek/grammar_check.hpp
        test_client_json.cpp
        test_format.cpp
        test_json_schema_grammar.cpp
        test_python_json.cpp
)

# The internal headers (src/chat/parts.hpp, python_json.hpp) and ttiom_grammar's test vocabulary
# (test/grammar/vocab.hpp).
target_include_directories(test_chat PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/test)

target_link_libraries(test_chat
    PRIVATE
        ttiom_test_main
        ttiom_chat
        ttiom_grammar
)

ttiom_add_test(NAME host_chat COMMAND test_chat LABEL host)
set_tests_properties(host_chat PROPERTIES RUN_SERIAL TRUE)  # alone under ctest -j: wall-clock bounds

add_subdirectory(deepseek)
