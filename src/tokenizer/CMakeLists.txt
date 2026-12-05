# SPDX-License-Identifier: Apache-2.0

# The tokenizer, part of libttiom: llama.cpp's BPE and Unicode code plus the
# JoyAI (DeepSeek) and Qwen4 splitters.
target_sources(libttiom
    PRIVATE
        bpe.cpp
        bpe.hpp
        tokenizer.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/tokenizer.hpp
        unicode.cpp
        unicode.h
        unicode-data.cpp
        unicode-data.h
        unicode-overrides.inc
        unicode-overrides-qwen4.inc
        utf8.hpp
)
