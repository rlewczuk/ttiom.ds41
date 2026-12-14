// SPDX-License-Identifier: MIT
//
// The declarations of ref_dequant_k.c (llama.cpp ggml/src/ggml-quants.h at commit
// 8642541b255bfb5dc39cd351a178be09013a55d6, Copyright (c) 2023-2026 The ggml
// authors), with C linkage and the block types as void pointers. See
// THIRD_PARTY_NOTICES.md.

#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void dequantize_row_q2_K(const void * x, float * y, int64_t k);
void dequantize_row_q3_K(const void * x, float * y, int64_t k);
void dequantize_row_q4_K(const void * x, float * y, int64_t k);
void dequantize_row_q5_K(const void * x, float * y, int64_t k);
void dequantize_row_q6_K(const void * x, float * y, int64_t k);

#ifdef __cplusplus
}
#endif
