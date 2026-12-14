// SPDX-License-Identifier: MIT
//
// The declarations of iq_extra_vec_dot.c, as in llama.cpp ggml/src/ggml-cpu/quants.h
// at commit 8642541b255bfb5dc39cd351a178be09013a55d6, Copyright (c) 2023-2026 The ggml
// authors. Changed: only these five, with C linkage and ggml's block types as void
// pointers. See THIRD_PARTY_NOTICES.md.

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void ggml_vec_dot_iq1_s_q8_K (int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void ggml_vec_dot_iq1_m_q8_K (int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void ggml_vec_dot_iq3_s_q8_K (int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void ggml_vec_dot_iq4_xs_q8_K(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void ggml_vec_dot_iq4_nl_q8_0(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);

#ifdef __cplusplus
}
#endif
