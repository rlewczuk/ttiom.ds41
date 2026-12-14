# SPDX-License-Identifier: Apache-2.0

# GGUF, direct I/O, and checksum primitives, part of libttiom.
target_sources(libttiom
    PRIVATE
        gguf.cpp
        gguf_set.cpp
        io.cpp
        checksum.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/error.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/gguf.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/gguf_set.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/io.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/checksum.hpp
)
# xxhash.h, included by checksum.cpp only; SYSTEM hides its warnings.
target_include_directories(libttiom SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/xxhash)
