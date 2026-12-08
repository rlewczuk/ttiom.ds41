# SPDX-License-Identifier: Apache-2.0

# The Models (docs/MODELS.md § 6.1), part of libttiom: the registry and each Model's adapters, namespace
# ttiom::models::<model>.
target_sources(libttiom
    PRIVATE
        registry.cpp
        deepseek/dense/eager_state.cpp
        deepseek/dense/eager_state.hpp
        deepseek/dense/dram_sharded_table.hpp
        deepseek/dense/engram_add.cpp
        deepseek/dense/engram_add.hpp
        deepseek/dense/engram_testing.hpp
        deepseek/dense/program.cpp
        deepseek/dense/program.hpp
        deepseek/dense/recipe.cpp
        deepseek/dense/recipe.hpp
        deepseek/dense/session_state.cpp
        deepseek/dense/session_state.hpp
        deepseek/dense/testing.cpp
        deepseek/dense/testing.hpp
        deepseek/fake_kv.cpp
        deepseek/kv_policy.cpp
        deepseek/kv_policy.hpp
        deepseek/kv_reach.cpp
        deepseek/kv_reach.hpp
        deepseek/model.cpp
        deepseek/model.hpp
        deepseek/engram/hash_policy.cpp
        deepseek/engram/hash_policy.hpp
        deepseek/engram/row_format.cpp
        deepseek/engram/row_format.hpp
        qwen4/engram/row_format.cpp
        qwen4/engram/row_format.hpp
        qwen4/fake_kv.cpp
        qwen4/fake_kv.hpp
        qwen4/model.cpp
        qwen4/model.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/engine/kv_policy.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/engine/model.hpp
)
