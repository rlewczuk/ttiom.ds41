# SPDX-License-Identifier: Apache-2.0

# The chat side of the OpenAI-compatible server (003-SERVER): the Model-free chat, parts, output grammar and cause
# rules, and each Model's ChatFormat in <model>/ (docs/MODELS.md § 6.8). Host only, linking nothing but
# ttiom_protocol and nlohmann json.
add_library(ttiom_chat STATIC
        cache_cause.cpp
        client_json.cpp
        format.cpp
        grammar_writer.cpp
        grammar_writer.hpp
        json_schema_grammar.cpp
        json_schema_grammar.hpp
        output_grammar.cpp
        output_grammar.hpp
        parts.cpp
        parts.hpp
        python_json.cpp
        python_json.hpp
        deepseek/cause_rules.cpp
        deepseek/encode.hpp
        deepseek/format.cpp
        deepseek/format.hpp
        deepseek/output_grammar.cpp
        deepseek/output_parser.cpp
        deepseek/template.cpp
        qwen4/cause_rules.cpp
        qwen4/format.cpp
        qwen4/format.hpp
        qwen4/output_grammar.cpp
        qwen4/output_parser.cpp
        qwen4/python_space.cpp
        qwen4/python_space.hpp
        qwen4/schema_type.cpp
        qwen4/schema_type.hpp
        qwen4/template.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/chat/cache_cause.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/chat/chat.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/chat/client_json.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/chat/format.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/chat/output_constraint.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/chat/output_parser.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/chat/start.hpp
)

target_include_directories(ttiom_chat
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(ttiom_chat
    PUBLIC
        ttiom_protocol
        nlohmann_json::nlohmann_json
)
