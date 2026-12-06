# SPDX-License-Identifier: Apache-2.0

# The Models (docs/MODELS.md § 6.1), part of libttiom: the registry and each Model's adapters, namespace
# ttiom::models::<model>.
target_sources(libttiom
    PRIVATE
        registry.cpp
        deepseek/model.cpp
        deepseek/model.hpp
        deepseek/engram/hash_policy.cpp
        deepseek/engram/hash_policy.hpp
        deepseek/engram/row_format.cpp
        deepseek/engram/row_format.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/engine/model.hpp
)
