# SPDX-License-Identifier: Apache-2.0

# The Models (docs/MODELS.md § 6.1), part of libttiom: the registry and each Model's adapters, namespace
# ttiom::models::<model>.
target_sources(libttiom
    PRIVATE
        registry.cpp
        deepseek/model.cpp
        deepseek/model.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/engine/model.hpp
)
