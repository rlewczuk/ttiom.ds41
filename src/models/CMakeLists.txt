# SPDX-License-Identifier: Apache-2.0

# The Models (docs/MODELS.md § 6.1), part of libttiom: the registry and each Model's adapters, namespace
# ttiom::models::<model>.
target_sources(libttiom
    PRIVATE
        registry.cpp
        deepseek/dense/program.cpp
        deepseek/dense/program.hpp
        deepseek/dense/recipe.cpp
        deepseek/dense/recipe.hpp
        deepseek/dense/testing.cpp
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
        ${PROJECT_SOURCE_DIR}/include/ttiom/engine/kv_policy.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/engine/model.hpp
)
