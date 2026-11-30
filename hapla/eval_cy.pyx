# cython: language_level=3
# cython: boundscheck=False, wraparound=False, initializedcheck=False
# cython: cdivision=True
"""Direct label projections, SIMD Gram accumulation, fused variances, and correlation output."""

__author__ = "Jonas Meisner"

import numpy as np

cimport openmp as omp
from cython.parallel cimport prange
from libc.stdint cimport int64_t, uint8_t, uint32_t
from libc.stdio cimport FILE, _IOFBF, fclose, fdopen, fwrite, setvbuf

cdef extern from "unistd.h" nogil:
    int dup(int)
    int close(int)

ctypedef uint8_t u8
ctypedef uint32_t u32
ctypedef int64_t i64
ctypedef double f64


cdef extern from *:
    """
    #include <math.h>
    #include <stdint.h>
    #include <stdio.h>
    #include <stdlib.h>
    #include <string.h>
    #ifdef _OPENMP
    #include <omp.h>
    #endif

    #if defined(__aarch64__) || defined(_M_ARM64)
    #include <arm_neon.h>
    #define HAPLA_EVAL_NEON 1
    #define HAPLA_EVAL_SSE2 0
    #elif defined(__SSE2__)
    #include <emmintrin.h>
    #define HAPLA_EVAL_NEON 0
    #define HAPLA_EVAL_SSE2 1
    #else
    #define HAPLA_EVAL_NEON 0
    #define HAPLA_EVAL_SSE2 0
    #endif

    #if HAPLA_EVAL_NEON
    static inline void hapla_add_u8x16_to_f64(
        double* __restrict__ dst,
        uint8x16_t v,
        int nj,
        double invK
    ) {
        if (nj == 16) {
            float64x2_t vinv = vdupq_n_f64(invK);
            uint16x8_t lo16 = vmovl_u8(vget_low_u8(v));
            uint16x8_t hi16 = vmovl_u8(vget_high_u8(v));
            uint32x4_t q0 = vmovl_u16(vget_low_u16(lo16));
            uint32x4_t q1 = vmovl_u16(vget_high_u16(lo16));
            uint32x4_t q2 = vmovl_u16(vget_low_u16(hi16));
            uint32x4_t q3 = vmovl_u16(vget_high_u16(hi16));
            vst1q_f64(
                dst + 0,
                vfmaq_f64(vld1q_f64(dst + 0), vcvtq_f64_u64(vmovl_u32(vget_low_u32(q0))), vinv));
            vst1q_f64(
                dst + 2,
                vfmaq_f64(vld1q_f64(dst + 2), vcvtq_f64_u64(vmovl_u32(vget_high_u32(q0))), vinv));
            vst1q_f64(
                dst + 4,
                vfmaq_f64(vld1q_f64(dst + 4), vcvtq_f64_u64(vmovl_u32(vget_low_u32(q1))), vinv));
            vst1q_f64(
                dst + 6,
                vfmaq_f64(vld1q_f64(dst + 6), vcvtq_f64_u64(vmovl_u32(vget_high_u32(q1))), vinv));
            vst1q_f64(
                dst + 8,
                vfmaq_f64(vld1q_f64(dst + 8), vcvtq_f64_u64(vmovl_u32(vget_low_u32(q2))), vinv));
            vst1q_f64(
                dst + 10,
                vfmaq_f64(vld1q_f64(dst + 10), vcvtq_f64_u64(vmovl_u32(vget_high_u32(q2))), vinv));
            vst1q_f64(
                dst + 12,
                vfmaq_f64(vld1q_f64(dst + 12), vcvtq_f64_u64(vmovl_u32(vget_low_u32(q3))), vinv));
            vst1q_f64(
                dst + 14,
                vfmaq_f64(vld1q_f64(dst + 14), vcvtq_f64_u64(vmovl_u32(vget_high_u32(q3))), vinv));
        } else {
            uint8_t tmp[16];
            vst1q_u8(tmp, v);
            for (int c = 0; c < nj; c++) {
                dst[c] += (double)tmp[c] * invK;
            }
        }
    }

    static inline void hapla_add_u8x16_to_u32(
        uint32_t* __restrict__ dst,
        uint8x16_t v,
        int nj
    ) {
        if (nj == 16) {
            uint16x8_t lo16 = vmovl_u8(vget_low_u8(v));
            uint16x8_t hi16 = vmovl_u8(vget_high_u8(v));
            vst1q_u32(dst +  0, vaddq_u32(vld1q_u32(dst +  0), vmovl_u16(vget_low_u16(lo16))));
            vst1q_u32(dst +  4, vaddq_u32(vld1q_u32(dst +  4), vmovl_u16(vget_high_u16(lo16))));
            vst1q_u32(dst +  8, vaddq_u32(vld1q_u32(dst +  8), vmovl_u16(vget_low_u16(hi16))));
            vst1q_u32(dst + 12, vaddq_u32(vld1q_u32(dst + 12), vmovl_u16(vget_high_u16(hi16))));
        } else {
            uint8_t tmp[16];
            vst1q_u8(tmp, v);
            for (int c = 0; c < nj; c++) {
                dst[c] += (uint32_t)tmp[c];
            }
        }
    }

    static inline void hapla_gram_sub_complete_neon(
        const uint8_t* __restrict__ A,
        const uint8_t* __restrict__ B,
        Py_ssize_t Np,
        int w0,
        int w1,
        int i0,
        int j0,
        int ni,
        int nj,
        double invK,
        int to_tile,
        double tile[64][64],
        uint32_t acc32[64][64]
    ) {
        int r = 0;
        if (nj == 64) {
            for (; r + 4 <= ni; r += 4) {
                uint8x16_t a00 = vdupq_n_u8(0), a01 = vdupq_n_u8(0);
                uint8x16_t a02 = vdupq_n_u8(0), a03 = vdupq_n_u8(0);
                uint8x16_t a10 = vdupq_n_u8(0), a11 = vdupq_n_u8(0);
                uint8x16_t a12 = vdupq_n_u8(0), a13 = vdupq_n_u8(0);
                uint8x16_t a20 = vdupq_n_u8(0), a21 = vdupq_n_u8(0);
                uint8x16_t a22 = vdupq_n_u8(0), a23 = vdupq_n_u8(0);
                uint8x16_t a30 = vdupq_n_u8(0), a31 = vdupq_n_u8(0);
                uint8x16_t a32 = vdupq_n_u8(0), a33 = vdupq_n_u8(0);
                for (int w = w0; w < w1; w++) {
                    const uint8_t* __restrict__ aw = A + (Py_ssize_t)w * Np;
                    const uint8_t* __restrict__ bw = B + (Py_ssize_t)w * Np;
                    uint8x16_t vai0 = vdupq_n_u8(aw[i0 + r + 0]);
                    uint8x16_t vbi0 = vdupq_n_u8(bw[i0 + r + 0]);
                    uint8x16_t vai1 = vdupq_n_u8(aw[i0 + r + 1]);
                    uint8x16_t vbi1 = vdupq_n_u8(bw[i0 + r + 1]);
                    uint8x16_t vai2 = vdupq_n_u8(aw[i0 + r + 2]);
                    uint8x16_t vbi2 = vdupq_n_u8(bw[i0 + r + 2]);
                    uint8x16_t vai3 = vdupq_n_u8(aw[i0 + r + 3]);
                    uint8x16_t vbi3 = vdupq_n_u8(bw[i0 + r + 3]);

                    uint8x16_t vaj = vld1q_u8(aw + j0 + 0);
                    uint8x16_t vbj = vld1q_u8(bw + j0 + 0);
                    a00 = vsubq_u8(vsubq_u8(a00, vceqq_u8(vai0, vaj)), vceqq_u8(vai0, vbj));
                    a00 = vsubq_u8(vsubq_u8(a00, vceqq_u8(vbi0, vaj)), vceqq_u8(vbi0, vbj));
                    a10 = vsubq_u8(vsubq_u8(a10, vceqq_u8(vai1, vaj)), vceqq_u8(vai1, vbj));
                    a10 = vsubq_u8(vsubq_u8(a10, vceqq_u8(vbi1, vaj)), vceqq_u8(vbi1, vbj));
                    a20 = vsubq_u8(vsubq_u8(a20, vceqq_u8(vai2, vaj)), vceqq_u8(vai2, vbj));
                    a20 = vsubq_u8(vsubq_u8(a20, vceqq_u8(vbi2, vaj)), vceqq_u8(vbi2, vbj));
                    a30 = vsubq_u8(vsubq_u8(a30, vceqq_u8(vai3, vaj)), vceqq_u8(vai3, vbj));
                    a30 = vsubq_u8(vsubq_u8(a30, vceqq_u8(vbi3, vaj)), vceqq_u8(vbi3, vbj));

                    vaj = vld1q_u8(aw + j0 + 16);
                    vbj = vld1q_u8(bw + j0 + 16);
                    a01 = vsubq_u8(vsubq_u8(a01, vceqq_u8(vai0, vaj)), vceqq_u8(vai0, vbj));
                    a01 = vsubq_u8(vsubq_u8(a01, vceqq_u8(vbi0, vaj)), vceqq_u8(vbi0, vbj));
                    a11 = vsubq_u8(vsubq_u8(a11, vceqq_u8(vai1, vaj)), vceqq_u8(vai1, vbj));
                    a11 = vsubq_u8(vsubq_u8(a11, vceqq_u8(vbi1, vaj)), vceqq_u8(vbi1, vbj));
                    a21 = vsubq_u8(vsubq_u8(a21, vceqq_u8(vai2, vaj)), vceqq_u8(vai2, vbj));
                    a21 = vsubq_u8(vsubq_u8(a21, vceqq_u8(vbi2, vaj)), vceqq_u8(vbi2, vbj));
                    a31 = vsubq_u8(vsubq_u8(a31, vceqq_u8(vai3, vaj)), vceqq_u8(vai3, vbj));
                    a31 = vsubq_u8(vsubq_u8(a31, vceqq_u8(vbi3, vaj)), vceqq_u8(vbi3, vbj));

                    vaj = vld1q_u8(aw + j0 + 32);
                    vbj = vld1q_u8(bw + j0 + 32);
                    a02 = vsubq_u8(vsubq_u8(a02, vceqq_u8(vai0, vaj)), vceqq_u8(vai0, vbj));
                    a02 = vsubq_u8(vsubq_u8(a02, vceqq_u8(vbi0, vaj)), vceqq_u8(vbi0, vbj));
                    a12 = vsubq_u8(vsubq_u8(a12, vceqq_u8(vai1, vaj)), vceqq_u8(vai1, vbj));
                    a12 = vsubq_u8(vsubq_u8(a12, vceqq_u8(vbi1, vaj)), vceqq_u8(vbi1, vbj));
                    a22 = vsubq_u8(vsubq_u8(a22, vceqq_u8(vai2, vaj)), vceqq_u8(vai2, vbj));
                    a22 = vsubq_u8(vsubq_u8(a22, vceqq_u8(vbi2, vaj)), vceqq_u8(vbi2, vbj));
                    a32 = vsubq_u8(vsubq_u8(a32, vceqq_u8(vai3, vaj)), vceqq_u8(vai3, vbj));
                    a32 = vsubq_u8(vsubq_u8(a32, vceqq_u8(vbi3, vaj)), vceqq_u8(vbi3, vbj));

                    vaj = vld1q_u8(aw + j0 + 48);
                    vbj = vld1q_u8(bw + j0 + 48);
                    a03 = vsubq_u8(vsubq_u8(a03, vceqq_u8(vai0, vaj)), vceqq_u8(vai0, vbj));
                    a03 = vsubq_u8(vsubq_u8(a03, vceqq_u8(vbi0, vaj)), vceqq_u8(vbi0, vbj));
                    a13 = vsubq_u8(vsubq_u8(a13, vceqq_u8(vai1, vaj)), vceqq_u8(vai1, vbj));
                    a13 = vsubq_u8(vsubq_u8(a13, vceqq_u8(vbi1, vaj)), vceqq_u8(vbi1, vbj));
                    a23 = vsubq_u8(vsubq_u8(a23, vceqq_u8(vai2, vaj)), vceqq_u8(vai2, vbj));
                    a23 = vsubq_u8(vsubq_u8(a23, vceqq_u8(vbi2, vaj)), vceqq_u8(vbi2, vbj));
                    a33 = vsubq_u8(vsubq_u8(a33, vceqq_u8(vai3, vaj)), vceqq_u8(vai3, vbj));
                    a33 = vsubq_u8(vsubq_u8(a33, vceqq_u8(vbi3, vaj)), vceqq_u8(vbi3, vbj));
                }
                if (to_tile) {
                    hapla_add_u8x16_to_f64(tile[r + 0] +  0, a00, 16, invK);
                    hapla_add_u8x16_to_f64(tile[r + 0] + 16, a01, 16, invK);
                    hapla_add_u8x16_to_f64(tile[r + 0] + 32, a02, 16, invK);
                    hapla_add_u8x16_to_f64(tile[r + 0] + 48, a03, 16, invK);
                    hapla_add_u8x16_to_f64(tile[r + 1] +  0, a10, 16, invK);
                    hapla_add_u8x16_to_f64(tile[r + 1] + 16, a11, 16, invK);
                    hapla_add_u8x16_to_f64(tile[r + 1] + 32, a12, 16, invK);
                    hapla_add_u8x16_to_f64(tile[r + 1] + 48, a13, 16, invK);
                    hapla_add_u8x16_to_f64(tile[r + 2] +  0, a20, 16, invK);
                    hapla_add_u8x16_to_f64(tile[r + 2] + 16, a21, 16, invK);
                    hapla_add_u8x16_to_f64(tile[r + 2] + 32, a22, 16, invK);
                    hapla_add_u8x16_to_f64(tile[r + 2] + 48, a23, 16, invK);
                    hapla_add_u8x16_to_f64(tile[r + 3] +  0, a30, 16, invK);
                    hapla_add_u8x16_to_f64(tile[r + 3] + 16, a31, 16, invK);
                    hapla_add_u8x16_to_f64(tile[r + 3] + 32, a32, 16, invK);
                    hapla_add_u8x16_to_f64(tile[r + 3] + 48, a33, 16, invK);
                } else {
                    hapla_add_u8x16_to_u32(acc32[r + 0] +  0, a00, 16);
                    hapla_add_u8x16_to_u32(acc32[r + 0] + 16, a01, 16);
                    hapla_add_u8x16_to_u32(acc32[r + 0] + 32, a02, 16);
                    hapla_add_u8x16_to_u32(acc32[r + 0] + 48, a03, 16);
                    hapla_add_u8x16_to_u32(acc32[r + 1] +  0, a10, 16);
                    hapla_add_u8x16_to_u32(acc32[r + 1] + 16, a11, 16);
                    hapla_add_u8x16_to_u32(acc32[r + 1] + 32, a12, 16);
                    hapla_add_u8x16_to_u32(acc32[r + 1] + 48, a13, 16);
                    hapla_add_u8x16_to_u32(acc32[r + 2] +  0, a20, 16);
                    hapla_add_u8x16_to_u32(acc32[r + 2] + 16, a21, 16);
                    hapla_add_u8x16_to_u32(acc32[r + 2] + 32, a22, 16);
                    hapla_add_u8x16_to_u32(acc32[r + 2] + 48, a23, 16);
                    hapla_add_u8x16_to_u32(acc32[r + 3] +  0, a30, 16);
                    hapla_add_u8x16_to_u32(acc32[r + 3] + 16, a31, 16);
                    hapla_add_u8x16_to_u32(acc32[r + 3] + 32, a32, 16);
                    hapla_add_u8x16_to_u32(acc32[r + 3] + 48, a33, 16);
                }
            }
        }
        int nj16 = (nj + 15) & ~15;
        for (; r < ni; r++) {
            for (int c = 0; c < nj16; c += 16) {
                uint8x16_t acc = vdupq_n_u8(0);
                for (int w = w0; w < w1; w++) {
                    const uint8_t* __restrict__ aw = A + (Py_ssize_t)w * Np;
                    const uint8_t* __restrict__ bw = B + (Py_ssize_t)w * Np;
                    uint8x16_t vai = vdupq_n_u8(aw[i0 + r]);
                    uint8x16_t vbi = vdupq_n_u8(bw[i0 + r]);
                    uint8x16_t vaj = vld1q_u8(aw + j0 + c);
                    uint8x16_t vbj = vld1q_u8(bw + j0 + c);
                    acc = vsubq_u8(vsubq_u8(acc, vceqq_u8(vai, vaj)), vceqq_u8(vai, vbj));
                    acc = vsubq_u8(vsubq_u8(acc, vceqq_u8(vbi, vaj)), vceqq_u8(vbi, vbj));
                }
                int cend = (nj - c < 16) ? (nj - c) : 16;
                if (to_tile) hapla_add_u8x16_to_f64(tile[r] + c, acc, cend, invK);
                else hapla_add_u8x16_to_u32(acc32[r] + c, acc, cend);
            }
        }
    }

    static inline void hapla_gram_sub_missing_neon(
        const uint8_t* __restrict__ A,
        const uint8_t* __restrict__ B,
        Py_ssize_t Np,
        int w0,
        int w1,
        int i0,
        int j0,
        int ni,
        int nj,
        double invK,
        int to_tile,
        double tile[64][64],
        uint32_t acc32[64][64]
    ) {
        uint8x16_t v255 = vdupq_n_u8(255);
        int nj16 = (nj + 15) & ~15;
        int r = 0;
        for (; r + 4 <= ni; r += 4) {
            for (int c = 0; c < nj16; c += 16) {
                uint8x16_t a0 = vdupq_n_u8(0), a1 = vdupq_n_u8(0);
                uint8x16_t a2 = vdupq_n_u8(0), a3 = vdupq_n_u8(0);
                for (int w = w0; w < w1; w++) {
                    const uint8_t* __restrict__ aw = A + (Py_ssize_t)w * Np;
                    const uint8_t* __restrict__ bw = B + (Py_ssize_t)w * Np;
                    uint8x16_t vaj = vld1q_u8(aw + j0 + c);
                    uint8x16_t vbj = vld1q_u8(bw + j0 + c);
                    uint8x16_t maj = vmvnq_u8(vceqq_u8(vaj, v255));
                    uint8x16_t mbj = vmvnq_u8(vceqq_u8(vbj, v255));

                    uint8x16_t vai0 = vdupq_n_u8(aw[i0 + r + 0]);
                    uint8x16_t vbi0 = vdupq_n_u8(bw[i0 + r + 0]);
                    a0 = vsubq_u8(a0, vandq_u8(vceqq_u8(vai0, vaj), maj));
                    a0 = vsubq_u8(a0, vandq_u8(vceqq_u8(vai0, vbj), mbj));
                    a0 = vsubq_u8(a0, vandq_u8(vceqq_u8(vbi0, vaj), maj));
                    a0 = vsubq_u8(a0, vandq_u8(vceqq_u8(vbi0, vbj), mbj));

                    uint8x16_t vai1 = vdupq_n_u8(aw[i0 + r + 1]);
                    uint8x16_t vbi1 = vdupq_n_u8(bw[i0 + r + 1]);
                    a1 = vsubq_u8(a1, vandq_u8(vceqq_u8(vai1, vaj), maj));
                    a1 = vsubq_u8(a1, vandq_u8(vceqq_u8(vai1, vbj), mbj));
                    a1 = vsubq_u8(a1, vandq_u8(vceqq_u8(vbi1, vaj), maj));
                    a1 = vsubq_u8(a1, vandq_u8(vceqq_u8(vbi1, vbj), mbj));

                    uint8x16_t vai2 = vdupq_n_u8(aw[i0 + r + 2]);
                    uint8x16_t vbi2 = vdupq_n_u8(bw[i0 + r + 2]);
                    a2 = vsubq_u8(a2, vandq_u8(vceqq_u8(vai2, vaj), maj));
                    a2 = vsubq_u8(a2, vandq_u8(vceqq_u8(vai2, vbj), mbj));
                    a2 = vsubq_u8(a2, vandq_u8(vceqq_u8(vbi2, vaj), maj));
                    a2 = vsubq_u8(a2, vandq_u8(vceqq_u8(vbi2, vbj), mbj));

                    uint8x16_t vai3 = vdupq_n_u8(aw[i0 + r + 3]);
                    uint8x16_t vbi3 = vdupq_n_u8(bw[i0 + r + 3]);
                    a3 = vsubq_u8(a3, vandq_u8(vceqq_u8(vai3, vaj), maj));
                    a3 = vsubq_u8(a3, vandq_u8(vceqq_u8(vai3, vbj), mbj));
                    a3 = vsubq_u8(a3, vandq_u8(vceqq_u8(vbi3, vaj), maj));
                    a3 = vsubq_u8(a3, vandq_u8(vceqq_u8(vbi3, vbj), mbj));
                }
                int cend = (nj - c < 16) ? (nj - c) : 16;
                if (to_tile) {
                    hapla_add_u8x16_to_f64(tile[r + 0] + c, a0, cend, invK);
                    hapla_add_u8x16_to_f64(tile[r + 1] + c, a1, cend, invK);
                    hapla_add_u8x16_to_f64(tile[r + 2] + c, a2, cend, invK);
                    hapla_add_u8x16_to_f64(tile[r + 3] + c, a3, cend, invK);
                } else {
                    hapla_add_u8x16_to_u32(acc32[r + 0] + c, a0, cend);
                    hapla_add_u8x16_to_u32(acc32[r + 1] + c, a1, cend);
                    hapla_add_u8x16_to_u32(acc32[r + 2] + c, a2, cend);
                    hapla_add_u8x16_to_u32(acc32[r + 3] + c, a3, cend);
                }
            }
        }
        for (; r < ni; r++) {
            for (int c = 0; c < nj16; c += 16) {
                uint8x16_t acc = vdupq_n_u8(0);
                for (int w = w0; w < w1; w++) {
                    const uint8_t* __restrict__ aw = A + (Py_ssize_t)w * Np;
                    const uint8_t* __restrict__ bw = B + (Py_ssize_t)w * Np;
                    uint8x16_t vai = vdupq_n_u8(aw[i0 + r]);
                    uint8x16_t vbi = vdupq_n_u8(bw[i0 + r]);
                    uint8x16_t vaj = vld1q_u8(aw + j0 + c);
                    uint8x16_t vbj = vld1q_u8(bw + j0 + c);
                    uint8x16_t maj = vmvnq_u8(vceqq_u8(vaj, v255));
                    uint8x16_t mbj = vmvnq_u8(vceqq_u8(vbj, v255));
                    acc = vsubq_u8(acc, vandq_u8(vceqq_u8(vai, vaj), maj));
                    acc = vsubq_u8(acc, vandq_u8(vceqq_u8(vai, vbj), mbj));
                    acc = vsubq_u8(acc, vandq_u8(vceqq_u8(vbi, vaj), maj));
                    acc = vsubq_u8(acc, vandq_u8(vceqq_u8(vbi, vbj), mbj));
                }
                int cend = (nj - c < 16) ? (nj - c) : 16;
                if (to_tile) hapla_add_u8x16_to_f64(tile[r] + c, acc, cend, invK);
                else hapla_add_u8x16_to_u32(acc32[r] + c, acc, cend);
            }
        }
    }
    #elif HAPLA_EVAL_SSE2

    static inline void hapla_add_u8x16_to_f64_sse2(
        double *__restrict dst,
        __m128i v,
        int nj,
        double invK
    ) {
        uint8_t tmp[16];
        _mm_storeu_si128((__m128i *)tmp, v);
        for (int c = 0; c < nj; c++) {
            dst[c] += (double)tmp[c] * invK;
        }
    }

    static inline void hapla_add_u8x16_to_u32_sse2(
        uint32_t *__restrict dst,
        __m128i v,
        int nj
    ) {
        uint8_t tmp[16];
        _mm_storeu_si128((__m128i *)tmp, v);
        for (int c = 0; c < nj; c++) {
            dst[c] += (uint32_t)tmp[c];
        }
    }

    static inline void hapla_gram_sub_complete_sse2(
        const uint8_t *__restrict A,
        const uint8_t *__restrict B,
        Py_ssize_t Np,
        int w0,
        int w1,
        int i0,
        int j0,
        int ni,
        int nj,
        double invK,
        int to_tile,
        double tile[64][64],
        uint32_t acc32[64][64]
    ) {
        int r = 0;
        for (; r + 4 <= ni; r += 4) {
            for (int c = 0; c < nj; c += 16) {
                int cend = (nj - c < 16) ? (nj - c) : 16;
                __m128i acc0 = _mm_setzero_si128();
                __m128i acc1 = _mm_setzero_si128();
                __m128i acc2 = _mm_setzero_si128();
                __m128i acc3 = _mm_setzero_si128();
                for (int w = w0; w < w1; w++) {
                    const uint8_t *__restrict aw = A + (Py_ssize_t)w * Np;
                    const uint8_t *__restrict bw = B + (Py_ssize_t)w * Np;
                    __m128i aj = _mm_loadu_si128((const __m128i *)(aw + j0 + c));
                    __m128i bj = _mm_loadu_si128((const __m128i *)(bw + j0 + c));
                    __m128i ai0 = _mm_set1_epi8((char)aw[i0 + r + 0]);
                    __m128i bi0 = _mm_set1_epi8((char)bw[i0 + r + 0]);
                    acc0 = _mm_sub_epi8(acc0, _mm_cmpeq_epi8(ai0, aj));
                    acc0 = _mm_sub_epi8(acc0, _mm_cmpeq_epi8(ai0, bj));
                    acc0 = _mm_sub_epi8(acc0, _mm_cmpeq_epi8(bi0, aj));
                    acc0 = _mm_sub_epi8(acc0, _mm_cmpeq_epi8(bi0, bj));
                    __m128i ai1 = _mm_set1_epi8((char)aw[i0 + r + 1]);
                    __m128i bi1 = _mm_set1_epi8((char)bw[i0 + r + 1]);
                    acc1 = _mm_sub_epi8(acc1, _mm_cmpeq_epi8(ai1, aj));
                    acc1 = _mm_sub_epi8(acc1, _mm_cmpeq_epi8(ai1, bj));
                    acc1 = _mm_sub_epi8(acc1, _mm_cmpeq_epi8(bi1, aj));
                    acc1 = _mm_sub_epi8(acc1, _mm_cmpeq_epi8(bi1, bj));
                    __m128i ai2 = _mm_set1_epi8((char)aw[i0 + r + 2]);
                    __m128i bi2 = _mm_set1_epi8((char)bw[i0 + r + 2]);
                    acc2 = _mm_sub_epi8(acc2, _mm_cmpeq_epi8(ai2, aj));
                    acc2 = _mm_sub_epi8(acc2, _mm_cmpeq_epi8(ai2, bj));
                    acc2 = _mm_sub_epi8(acc2, _mm_cmpeq_epi8(bi2, aj));
                    acc2 = _mm_sub_epi8(acc2, _mm_cmpeq_epi8(bi2, bj));
                    __m128i ai3 = _mm_set1_epi8((char)aw[i0 + r + 3]);
                    __m128i bi3 = _mm_set1_epi8((char)bw[i0 + r + 3]);
                    acc3 = _mm_sub_epi8(acc3, _mm_cmpeq_epi8(ai3, aj));
                    acc3 = _mm_sub_epi8(acc3, _mm_cmpeq_epi8(ai3, bj));
                    acc3 = _mm_sub_epi8(acc3, _mm_cmpeq_epi8(bi3, aj));
                    acc3 = _mm_sub_epi8(acc3, _mm_cmpeq_epi8(bi3, bj));
                }
                if (to_tile) {
                    hapla_add_u8x16_to_f64_sse2(tile[r + 0] + c, acc0, cend, invK);
                    hapla_add_u8x16_to_f64_sse2(tile[r + 1] + c, acc1, cend, invK);
                    hapla_add_u8x16_to_f64_sse2(tile[r + 2] + c, acc2, cend, invK);
                    hapla_add_u8x16_to_f64_sse2(tile[r + 3] + c, acc3, cend, invK);
                } else {
                    hapla_add_u8x16_to_u32_sse2(acc32[r + 0] + c, acc0, cend);
                    hapla_add_u8x16_to_u32_sse2(acc32[r + 1] + c, acc1, cend);
                    hapla_add_u8x16_to_u32_sse2(acc32[r + 2] + c, acc2, cend);
                    hapla_add_u8x16_to_u32_sse2(acc32[r + 3] + c, acc3, cend);
                }
            }
        }
        for (; r < ni; r++) {
            for (int c = 0; c < nj; c += 16) {
                int cend = (nj - c < 16) ? (nj - c) : 16;
                __m128i acc = _mm_setzero_si128();
                for (int w = w0; w < w1; w++) {
                    const uint8_t *__restrict aw = A + (Py_ssize_t)w * Np;
                    const uint8_t *__restrict bw = B + (Py_ssize_t)w * Np;
                    __m128i aj = _mm_loadu_si128((const __m128i *)(aw + j0 + c));
                    __m128i bj = _mm_loadu_si128((const __m128i *)(bw + j0 + c));
                    __m128i ai = _mm_set1_epi8((char)aw[i0 + r]);
                    __m128i bi = _mm_set1_epi8((char)bw[i0 + r]);
                    acc = _mm_sub_epi8(acc, _mm_cmpeq_epi8(ai, aj));
                    acc = _mm_sub_epi8(acc, _mm_cmpeq_epi8(ai, bj));
                    acc = _mm_sub_epi8(acc, _mm_cmpeq_epi8(bi, aj));
                    acc = _mm_sub_epi8(acc, _mm_cmpeq_epi8(bi, bj));
                }
                if (to_tile) hapla_add_u8x16_to_f64_sse2(tile[r] + c, acc, cend, invK);
                else hapla_add_u8x16_to_u32_sse2(acc32[r] + c, acc, cend);
            }
        }
    }

    static inline void hapla_gram_sub_missing_sse2(
        const uint8_t *__restrict A,
        const uint8_t *__restrict B,
        Py_ssize_t Np,
        int w0,
        int w1,
        int i0,
        int j0,
        int ni,
        int nj,
        double invK,
        int to_tile,
        double tile[64][64],
        uint32_t acc32[64][64]
    ) {
        const __m128i v255 = _mm_set1_epi8((char)255);
        int r = 0;
        for (; r + 4 <= ni; r += 4) {
            for (int c = 0; c < nj; c += 16) {
                int cend = (nj - c < 16) ? (nj - c) : 16;
                __m128i acc0 = _mm_setzero_si128();
                __m128i acc1 = _mm_setzero_si128();
                __m128i acc2 = _mm_setzero_si128();
                __m128i acc3 = _mm_setzero_si128();
                for (int w = w0; w < w1; w++) {
                    const uint8_t *__restrict aw = A + (Py_ssize_t)w * Np;
                    const uint8_t *__restrict bw = B + (Py_ssize_t)w * Np;
                    __m128i aj = _mm_loadu_si128((const __m128i *)(aw + j0 + c));
                    __m128i bj = _mm_loadu_si128((const __m128i *)(bw + j0 + c));
                    __m128i ai0 = _mm_set1_epi8((char)aw[i0 + r + 0]);
                    __m128i bi0 = _mm_set1_epi8((char)bw[i0 + r + 0]);
                    __m128i ma0 = _mm_cmpeq_epi8(ai0, v255);
                    __m128i mb0 = _mm_cmpeq_epi8(bi0, v255);
                    acc0 = _mm_sub_epi8(acc0, _mm_andnot_si128(ma0, _mm_cmpeq_epi8(ai0, aj)));
                    acc0 = _mm_sub_epi8(acc0, _mm_andnot_si128(ma0, _mm_cmpeq_epi8(ai0, bj)));
                    acc0 = _mm_sub_epi8(acc0, _mm_andnot_si128(mb0, _mm_cmpeq_epi8(bi0, aj)));
                    acc0 = _mm_sub_epi8(acc0, _mm_andnot_si128(mb0, _mm_cmpeq_epi8(bi0, bj)));
                    __m128i ai1 = _mm_set1_epi8((char)aw[i0 + r + 1]);
                    __m128i bi1 = _mm_set1_epi8((char)bw[i0 + r + 1]);
                    __m128i ma1 = _mm_cmpeq_epi8(ai1, v255);
                    __m128i mb1 = _mm_cmpeq_epi8(bi1, v255);
                    acc1 = _mm_sub_epi8(acc1, _mm_andnot_si128(ma1, _mm_cmpeq_epi8(ai1, aj)));
                    acc1 = _mm_sub_epi8(acc1, _mm_andnot_si128(ma1, _mm_cmpeq_epi8(ai1, bj)));
                    acc1 = _mm_sub_epi8(acc1, _mm_andnot_si128(mb1, _mm_cmpeq_epi8(bi1, aj)));
                    acc1 = _mm_sub_epi8(acc1, _mm_andnot_si128(mb1, _mm_cmpeq_epi8(bi1, bj)));
                    __m128i ai2 = _mm_set1_epi8((char)aw[i0 + r + 2]);
                    __m128i bi2 = _mm_set1_epi8((char)bw[i0 + r + 2]);
                    __m128i ma2 = _mm_cmpeq_epi8(ai2, v255);
                    __m128i mb2 = _mm_cmpeq_epi8(bi2, v255);
                    acc2 = _mm_sub_epi8(acc2, _mm_andnot_si128(ma2, _mm_cmpeq_epi8(ai2, aj)));
                    acc2 = _mm_sub_epi8(acc2, _mm_andnot_si128(ma2, _mm_cmpeq_epi8(ai2, bj)));
                    acc2 = _mm_sub_epi8(acc2, _mm_andnot_si128(mb2, _mm_cmpeq_epi8(bi2, aj)));
                    acc2 = _mm_sub_epi8(acc2, _mm_andnot_si128(mb2, _mm_cmpeq_epi8(bi2, bj)));
                    __m128i ai3 = _mm_set1_epi8((char)aw[i0 + r + 3]);
                    __m128i bi3 = _mm_set1_epi8((char)bw[i0 + r + 3]);
                    __m128i ma3 = _mm_cmpeq_epi8(ai3, v255);
                    __m128i mb3 = _mm_cmpeq_epi8(bi3, v255);
                    acc3 = _mm_sub_epi8(acc3, _mm_andnot_si128(ma3, _mm_cmpeq_epi8(ai3, aj)));
                    acc3 = _mm_sub_epi8(acc3, _mm_andnot_si128(ma3, _mm_cmpeq_epi8(ai3, bj)));
                    acc3 = _mm_sub_epi8(acc3, _mm_andnot_si128(mb3, _mm_cmpeq_epi8(bi3, aj)));
                    acc3 = _mm_sub_epi8(acc3, _mm_andnot_si128(mb3, _mm_cmpeq_epi8(bi3, bj)));
                }
                if (to_tile) {
                    hapla_add_u8x16_to_f64_sse2(tile[r + 0] + c, acc0, cend, invK);
                    hapla_add_u8x16_to_f64_sse2(tile[r + 1] + c, acc1, cend, invK);
                    hapla_add_u8x16_to_f64_sse2(tile[r + 2] + c, acc2, cend, invK);
                    hapla_add_u8x16_to_f64_sse2(tile[r + 3] + c, acc3, cend, invK);
                } else {
                    hapla_add_u8x16_to_u32_sse2(acc32[r + 0] + c, acc0, cend);
                    hapla_add_u8x16_to_u32_sse2(acc32[r + 1] + c, acc1, cend);
                    hapla_add_u8x16_to_u32_sse2(acc32[r + 2] + c, acc2, cend);
                    hapla_add_u8x16_to_u32_sse2(acc32[r + 3] + c, acc3, cend);
                }
            }
        }
        for (; r < ni; r++) {
            for (int c = 0; c < nj; c += 16) {
                int cend = (nj - c < 16) ? (nj - c) : 16;
                __m128i acc = _mm_setzero_si128();
                for (int w = w0; w < w1; w++) {
                    const uint8_t *__restrict aw = A + (Py_ssize_t)w * Np;
                    const uint8_t *__restrict bw = B + (Py_ssize_t)w * Np;
                    __m128i aj = _mm_loadu_si128((const __m128i *)(aw + j0 + c));
                    __m128i bj = _mm_loadu_si128((const __m128i *)(bw + j0 + c));
                    __m128i ai = _mm_set1_epi8((char)aw[i0 + r]);
                    __m128i bi = _mm_set1_epi8((char)bw[i0 + r]);
                    __m128i ma = _mm_cmpeq_epi8(ai, v255);
                    __m128i mb = _mm_cmpeq_epi8(bi, v255);
                    acc = _mm_sub_epi8(acc, _mm_andnot_si128(ma, _mm_cmpeq_epi8(ai, aj)));
                    acc = _mm_sub_epi8(acc, _mm_andnot_si128(ma, _mm_cmpeq_epi8(ai, bj)));
                    acc = _mm_sub_epi8(acc, _mm_andnot_si128(mb, _mm_cmpeq_epi8(bi, aj)));
                    acc = _mm_sub_epi8(acc, _mm_andnot_si128(mb, _mm_cmpeq_epi8(bi, bj)));
                }
                if (to_tile) hapla_add_u8x16_to_f64_sse2(tile[r] + c, acc, cend, invK);
                else hapla_add_u8x16_to_u32_sse2(acc32[r] + c, acc, cend);
            }
        }
    }
    #else

    static inline void hapla_gram_sub_portable(
        const uint8_t* __restrict__ A,
        const uint8_t* __restrict__ B,
        Py_ssize_t Np,
        int w0,
        int w1,
        int i0,
        int j0,
        int ni,
        int nj,
        int is_miss,
        double invK,
        int to_tile,
        double tile[64][64],
        uint32_t acc32[64][64]
    ) {
        uint8_t acc8[64];
        for (int r = 0; r < ni; r++) {
            memset(acc8, 0, (size_t)nj);
            if (!is_miss) {
                for (int w = w0; w < w1; w++) {
                    const uint8_t* __restrict__ aw = A + (Py_ssize_t)w * Np;
                    const uint8_t* __restrict__ bw = B + (Py_ssize_t)w * Np;
                    uint8_t ai = aw[i0 + r], bi = bw[i0 + r];
                    const uint8_t* __restrict__ aj = aw + j0;
                    const uint8_t* __restrict__ bj = bw + j0;
                    for (int c = 0; c < nj; c++) {
                        acc8[c] += (uint8_t)(
                            (ai == aj[c]) + (ai == bj[c]) + (bi == aj[c]) + (bi == bj[c]));
                    }
                }
            } else {
                for (int w = w0; w < w1; w++) {
                    const uint8_t* __restrict__ aw = A + (Py_ssize_t)w * Np;
                    const uint8_t* __restrict__ bw = B + (Py_ssize_t)w * Np;
                    uint8_t ai = aw[i0 + r], bi = bw[i0 + r];
                    const uint8_t* __restrict__ aj = aw + j0;
                    const uint8_t* __restrict__ bj = bw + j0;
                    if (ai == 255u && bi == 255u) continue;
                    if (ai != 255u && bi != 255u) {
                        for (int c = 0; c < nj; c++) {
                            acc8[c] += (uint8_t)(
                                (ai == aj[c]) + (ai == bj[c]) + (bi == aj[c]) + (bi == bj[c]));
                        }
                    } else {
                        uint8_t v = (ai != 255u) ? ai : bi;
                        for (int c = 0; c < nj; c++) {
                            acc8[c] += (uint8_t)((v == aj[c]) + (v == bj[c]));
                        }
                    }
                }
            }
            if (to_tile) {
                for (int c = 0; c < nj; c++) tile[r][c] += (double)acc8[c] * invK;
            } else {
                for (int c = 0; c < nj; c++) acc32[r][c] += (uint32_t)acc8[c];
            }
        }
    }
    #endif

    static int hapla_gram_accum(
        const uint8_t* __restrict__ Z,
        const int64_t* __restrict__ c_off,
        const uint8_t* __restrict__ active,
        const int64_t* __restrict__ obs,
        Py_ssize_t W,
        Py_ssize_t N,
        double* __restrict__ S
    ) {
        if (W <= 0 || N <= 0) return 0;
        Py_ssize_t Np = (N + 63) & ~(Py_ssize_t)63;
        // Bounded temporary workspace <= 32 MiB
        Py_ssize_t max_wb = (32 * 1024 * 1024) / (2 * Np);
        if (max_wb < 1) max_wb = 1;
        if (max_wb > W) max_wb = W;

        uint8_t* A = (uint8_t*)malloc((size_t)max_wb * (size_t)Np);
        uint8_t* B = (uint8_t*)malloc((size_t)max_wb * (size_t)Np);
        int* w_dst = (int*)malloc((size_t)max_wb * sizeof(int));
        int n_tiles_1d = (int)((N + 63) / 64);
        int n_tiles = n_tiles_1d * (n_tiles_1d + 1) / 2;
        int* ti_arr = (int*)malloc((size_t)n_tiles * sizeof(int));
        int* tj_arr = (int*)malloc((size_t)n_tiles * sizeof(int));
        if (!A || !B || !w_dst || !ti_arr || !tj_arr) {
            free(A); free(B); free(w_dst); free(ti_arr); free(tj_arr);
            return -1;
        }

        int tidx = 0;
        for (int ti = 0; ti < n_tiles_1d; ti++) {
            for (int tj = ti; tj < n_tiles_1d; tj++) {
                ti_arr[tidx] = ti * 64;
                tj_arr[tidx] = tj * 64;
                tidx++;
            }
        }

        for (Py_ssize_t wb0 = 0; wb0 < W; wb0 += max_wb) {
            Py_ssize_t wb1 = wb0 + max_wb;
            if (wb1 > W) wb1 = W;
            Py_ssize_t nw_blk = wb1 - wb0;

            // Bucket active windows by (is_miss, K) -> 512 buckets
            int counts[512];
            memset(counts, 0, sizeof(counts));
            for (Py_ssize_t j = 0; j < nw_blk; j++) {
                Py_ssize_t w = wb0 + j;
                if (active != NULL && !active[w]) continue;
                int64_t K = c_off[w + 1] - c_off[w];
                if (K <= 0 || K > 255) continue;
                int is_m = (obs != NULL && obs[w] < 2 * N) ? 1 : 0;
                if (obs != NULL && obs[w] == 0) continue;
                counts[(is_m << 8) | (int)K]++;
            }

            int n_groups = 0;
            int group_K[512], group_miss[512], group_off[513];
            int cur_pos[512];
            int total_w = 0;
            for (int b = 0; b < 512; b++) {
                if (counts[b] > 0) {
                    group_K[n_groups] = b & 255;
                    group_miss[n_groups] = b >> 8;
                    group_off[n_groups] = total_w;
                    cur_pos[b] = total_w;
                    total_w += counts[b];
                    n_groups++;
                }
            }
            group_off[n_groups] = total_w;
            if (total_w == 0) continue;

            for (Py_ssize_t j = 0; j < nw_blk; j++) {
                Py_ssize_t w = wb0 + j;
                w_dst[j] = -1;
                if (active != NULL && !active[w]) continue;
                int64_t K = c_off[w + 1] - c_off[w];
                if (K <= 0 || K > 255) continue;
                if (obs != NULL && obs[w] == 0) continue;
                int is_m = (obs != NULL && obs[w] < 2 * N) ? 1 : 0;
                w_dst[j] = cur_pos[(is_m << 8) | (int)K]++;
            }

            #pragma omp parallel for schedule(static) if ((int64_t)nw_blk * N >= 131072)
            for (Py_ssize_t j = 0; j < nw_blk; j++) {
                int dst = w_dst[j];
                if (dst < 0) continue;
                const uint8_t* __restrict__ zw = Z + (wb0 + j) * (2 * N);
                uint8_t* __restrict__ aw = A + (Py_ssize_t)dst * Np;
                uint8_t* __restrict__ bw = B + (Py_ssize_t)dst * Np;
                Py_ssize_t i = 0;
                #if HAPLA_EVAL_NEON
                for (; i + 16 <= N; i += 16) {
                    uint8x16x2_t pair = vld2q_u8(zw + 2 * i);
                    vst1q_u8(aw + i, pair.val[0]);
                    vst1q_u8(bw + i, pair.val[1]);
                }
                #endif
                for (; i < N; i++) {
                    aw[i] = zw[2 * i];
                    bw[i] = zw[2 * i + 1];
                }
                if (N < Np) {
                    memset(aw + N, 255, (size_t)(Np - N));
                    memset(bw + N, 255, (size_t)(Np - N));
                }
            }

            int use_par = (n_tiles >= 4 && (int64_t)total_w * N * N >= 500000);
            (void)use_par;
            #pragma omp parallel if (use_par)
            {
                double tile[64][64];
                uint32_t acc32[64][64];
                #pragma omp for schedule(dynamic, 4)
                for (int t = 0; t < n_tiles; t++) {
                    int i0 = ti_arr[t];
                    int j0 = tj_arr[t];
                    int ni = (N - i0 < 64) ? (int)(N - i0) : 64;
                    int nj = (N - j0 < 64) ? (int)(N - j0) : 64;
                    memset(tile, 0, sizeof(tile));

                    for (int g = 0; g < n_groups; g++) {
                        int w0 = group_off[g];
                        int w1 = group_off[g + 1];
                        int is_m = group_miss[g];
                        double invK = 1.0 / (double)group_K[g];
                        if (w1 - w0 <= 63) {
                            #if HAPLA_EVAL_NEON
                            if (!is_m) {
                                hapla_gram_sub_complete_neon(
                                    A, B, Np, w0, w1, i0, j0, ni, nj, invK, 1, tile, acc32);
                            } else {
                                hapla_gram_sub_missing_neon(
                                    A, B, Np, w0, w1, i0, j0, ni, nj, invK, 1, tile, acc32);
                            }
                            #elif HAPLA_EVAL_SSE2
                            if (!is_m) {
                                hapla_gram_sub_complete_sse2(
                                    A, B, Np, w0, w1, i0, j0, ni, nj, invK, 1, tile, acc32);
                            } else {
                                hapla_gram_sub_missing_sse2(
                                    A, B, Np, w0, w1, i0, j0, ni, nj, invK, 1, tile, acc32);
                            }
                            #else
                            hapla_gram_sub_portable(
                                A, B, Np, w0, w1, i0, j0, ni, nj, is_m, invK, 1, tile, acc32);
                            #endif
                        } else {
                            for (int r = 0; r < ni; r++) {
                                memset(acc32[r], 0, (size_t)nj * sizeof(uint32_t));
                            }
                            for (int ws = w0; ws < w1; ws += 63) {
                                int we = (ws + 63 < w1) ? (ws + 63) : w1;
                                #if HAPLA_EVAL_NEON
                                if (!is_m) {
                                    hapla_gram_sub_complete_neon(
                                        A, B, Np, ws, we, i0, j0, ni, nj, invK, 0, tile, acc32);
                                } else {
                                    hapla_gram_sub_missing_neon(
                                        A, B, Np, ws, we, i0, j0, ni, nj, invK, 0, tile, acc32);
                                }
                                #elif HAPLA_EVAL_SSE2
                                if (!is_m) {
                                    hapla_gram_sub_complete_sse2(
                                        A, B, Np, ws, we, i0, j0, ni, nj, invK, 0, tile, acc32);
                                } else {
                                    hapla_gram_sub_missing_sse2(
                                        A, B, Np, ws, we, i0, j0, ni, nj, invK, 0, tile, acc32);
                                }
                                #else
                                hapla_gram_sub_portable(
                                    A, B, Np, ws, we, i0, j0, ni, nj, is_m, invK, 0, tile, acc32);
                                #endif
                            }
                            for (int r = 0; r < ni; r++) {
                                for (int c = 0; c < nj; c++) {
                                    tile[r][c] += (double)acc32[r][c] * invK;
                                }
                            }
                        }
                    }

                    if (i0 == j0) {
                        for (int r = 0; r < ni; r++) {
                            S[(Py_ssize_t)(i0 + r) * N + (j0 + r)] += tile[r][r];
                            for (int c = r + 1; c < nj; c++) {
                                double val = tile[r][c];
                                S[(Py_ssize_t)(i0 + r) * N + (j0 + c)] += val;
                                S[(Py_ssize_t)(j0 + c) * N + (i0 + r)] += val;
                            }
                        }
                    } else {
                        for (int r = 0; r < ni; r++) {
                            double* __restrict__ sr = S + (Py_ssize_t)(i0 + r) * N + j0;
                            for (int c = 0; c < nj; c++) {
                                double val = tile[r][c];
                                sr[c] += val;
                                S[(Py_ssize_t)(j0 + c) * N + (i0 + r)] += val;
                            }
                        }
                    }
                }
            }
        }

        free(A); free(B); free(w_dst); free(ti_arr); free(tj_arr);
        return 0;
    }

    static int hapla_expected_var(
        const double* __restrict__ A,
        const double* __restrict__ U,
        const double* __restrict__ row_invK,
        Py_ssize_t M,
        Py_ssize_t N,
        Py_ssize_t R,
        const double* __restrict__ h,
        double* __restrict__ v
    ) {
        if (M <= 0 || N <= 0 || R <= 0) return 0;
        Py_ssize_t n_tiles = (N + 63) / 64;
        int use_par = (n_tiles >= 2 && M * N * R >= 262144);
        int n_thr = 1;
        #ifdef _OPENMP
        if (use_par) {
            n_thr = omp_get_max_threads();
            if (n_thr < 1) n_thr = 1;
            if ((Py_ssize_t)n_thr > n_tiles) n_thr = (int)n_tiles;
        }
        #endif
        (void)use_par;
        double *Ut_all = (double *)malloc((size_t)n_thr * (size_t)R * 64 * sizeof(double));
        if (!Ut_all) return -1;

        #pragma omp parallel num_threads(n_thr) if (use_par)
        {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            #endif
            double *Ut = Ut_all + (size_t)tid * (size_t)R * 64;
            #if !HAPLA_EVAL_NEON
            double p[64];
            #endif
            double v_loc[64];
            double h_loc[64];
            double inv_h_loc[64];
            #pragma omp for schedule(static)
            for (Py_ssize_t tb = 0; tb < n_tiles; tb++) {
                    Py_ssize_t i0 = tb * 64;
                    Py_ssize_t ni = (N - i0 < 64) ? (N - i0) : 64;
                    for (Py_ssize_t q = 0; q < R; q++) {
                        double* __restrict__ uq = Ut + q * 64;
                        for (Py_ssize_t t = 0; t < ni; t++) {
                            uq[t] = U[(i0 + t) * R + q];
                        }
                        for (Py_ssize_t t = ni; t < 64; t++) {
                            uq[t] = 0.0;
                        }
                    }
                    memset(v_loc, 0, sizeof(v_loc));
                    if (h == NULL) {
                        #if HAPLA_EVAL_NEON
                        float64x2_t vzero = vdupq_n_f64(0.0);
                        float64x2_t vone = vdupq_n_f64(1.0);
                        float64x2_t vtwo = vdupq_n_f64(2.0);
                        float64x2_t vhalf = vdupq_n_f64(0.5);
                        Py_ssize_t t = 0;
                        for (; t + 8 <= ni; t += 8) {
                            float64x2_t vl0 = vzero, vl1 = vzero, vl2 = vzero, vl3 = vzero;
                            for (Py_ssize_t a = 0; a < M; a++) {
                                const double* __restrict__ aa = A + a * R;
                                double invK = row_invK[a];
                                if (invK == 0.0) continue;
                                float64x2_t va0 = vdupq_n_f64(aa[0]);
                                float64x2_t p0 = vmulq_f64(va0, vld1q_f64(Ut + t + 0));
                                float64x2_t p1 = vmulq_f64(va0, vld1q_f64(Ut + t + 2));
                                float64x2_t p2 = vmulq_f64(va0, vld1q_f64(Ut + t + 4));
                                float64x2_t p3 = vmulq_f64(va0, vld1q_f64(Ut + t + 6));
                                for (Py_ssize_t q = 1; q < R; q++) {
                                    float64x2_t vaq = vdupq_n_f64(aa[q]);
                                    const double* __restrict__ uq = Ut + q * 64 + t;
                                    p0 = vfmaq_f64(p0, vaq, vld1q_f64(uq + 0));
                                    p1 = vfmaq_f64(p1, vaq, vld1q_f64(uq + 2));
                                    p2 = vfmaq_f64(p2, vaq, vld1q_f64(uq + 4));
                                    p3 = vfmaq_f64(p3, vaq, vld1q_f64(uq + 6));
                                }
                                float64x2_t vinv = vdupq_n_f64(invK);
                                uint64x2_t m0 = vandq_u64(
                                    vcgtq_f64(p0, vzero), vcltq_f64(p0, vtwo));
                                uint64x2_t m1 = vandq_u64(
                                    vcgtq_f64(p1, vzero), vcltq_f64(p1, vtwo));
                                uint64x2_t m2 = vandq_u64(
                                    vcgtq_f64(p2, vzero), vcltq_f64(p2, vtwo));
                                uint64x2_t m3 = vandq_u64(
                                    vcgtq_f64(p3, vzero), vcltq_f64(p3, vtwo));
                                float64x2_t f0 = vmulq_f64(p0, vfmsq_f64(vone, p0, vhalf));
                                float64x2_t f1 = vmulq_f64(p1, vfmsq_f64(vone, p1, vhalf));
                                float64x2_t f2 = vmulq_f64(p2, vfmsq_f64(vone, p2, vhalf));
                                float64x2_t f3 = vmulq_f64(p3, vfmsq_f64(vone, p3, vhalf));
                                vl0 = vfmaq_f64(vl0, vbslq_f64(m0, f0, vzero), vinv);
                                vl1 = vfmaq_f64(vl1, vbslq_f64(m1, f1, vzero), vinv);
                                vl2 = vfmaq_f64(vl2, vbslq_f64(m2, f2, vzero), vinv);
                                vl3 = vfmaq_f64(vl3, vbslq_f64(m3, f3, vzero), vinv);
                            }
                            vst1q_f64(v_loc + t + 0, vl0);
                            vst1q_f64(v_loc + t + 2, vl1);
                            vst1q_f64(v_loc + t + 4, vl2);
                            vst1q_f64(v_loc + t + 6, vl3);
                        }
                        if (t < ni) {
                            for (Py_ssize_t a = 0; a < M; a++) {
                                const double* __restrict__ aa = A + a * R;
                                double invK = row_invK[a];
                                if (invK == 0.0) continue;
                                for (Py_ssize_t s = t; s < ni; s++) {
                                    double pt = aa[0] * Ut[s];
                                    for (Py_ssize_t q = 1; q < R; q++) {
                                        pt += aa[q] * Ut[q * 64 + s];
                                    }
                                    if (pt > 0.0 && pt < 2.0) {
                                        v_loc[s] += pt * (1.0 - 0.5 * pt) * invK;
                                    }
                                }
                            }
                        }
                        #else
                        for (Py_ssize_t a = 0; a < M; a++) {
                            const double* __restrict__ aa = A + a * R;
                            double invK = row_invK[a];
                            if (invK == 0.0) continue;
                            double a0 = aa[0];
                            const double* __restrict__ u0 = Ut;
                            for (Py_ssize_t t = 0; t < ni; t++) p[t] = a0 * u0[t];
                            for (Py_ssize_t q = 1; q < R; q++) {
                                double aq = aa[q];
                                const double* __restrict__ uq = Ut + q * 64;
                                for (Py_ssize_t t = 0; t < ni; t++) p[t] += aq * uq[t];
                            }
                            for (Py_ssize_t t = 0; t < ni; t++) {
                                double pt = p[t];
                                if (pt > 0.0 && pt < 2.0) {
                                    v_loc[t] += pt * (1.0 - 0.5 * pt) * invK;
                                }
                            }
                        }
                        #endif
                    } else {
                        int any_obs = 0;
                        for (Py_ssize_t t = 0; t < ni; t++) {
                            double ht = h[i0 + t];
                            h_loc[t] = ht;
                            inv_h_loc[t] = (ht > 0.0) ? (1.0 / ht) : 0.0;
                            if (ht > 0.0) any_obs = 1;
                        }
                        for (Py_ssize_t t = ni; t < 64; t++) {
                            h_loc[t] = 0.0;
                            inv_h_loc[t] = 0.0;
                        }
                        if (any_obs) {
                            #if HAPLA_EVAL_NEON
                            float64x2_t vzero = vdupq_n_f64(0.0);
                            float64x2_t vone = vdupq_n_f64(1.0);
                            Py_ssize_t t = 0;
                            for (; t + 8 <= ni; t += 8) {
                                float64x2_t vh0 = vld1q_f64(h_loc + t + 0);
                                float64x2_t vh1 = vld1q_f64(h_loc + t + 2);
                                float64x2_t vh2 = vld1q_f64(h_loc + t + 4);
                                float64x2_t vh3 = vld1q_f64(h_loc + t + 6);
                                float64x2_t vih0 = vld1q_f64(inv_h_loc + t + 0);
                                float64x2_t vih1 = vld1q_f64(inv_h_loc + t + 2);
                                float64x2_t vih2 = vld1q_f64(inv_h_loc + t + 4);
                                float64x2_t vih3 = vld1q_f64(inv_h_loc + t + 6);
                                float64x2_t vl0 = vzero, vl1 = vzero, vl2 = vzero, vl3 = vzero;
                                for (Py_ssize_t a = 0; a < M; a++) {
                                    const double* __restrict__ aa = A + a * R;
                                    double invK = row_invK[a];
                                    if (invK == 0.0) continue;
                                    float64x2_t va0 = vdupq_n_f64(aa[0]);
                                    float64x2_t p0 = vmulq_f64(va0, vld1q_f64(Ut + t + 0));
                                    float64x2_t p1 = vmulq_f64(va0, vld1q_f64(Ut + t + 2));
                                    float64x2_t p2 = vmulq_f64(va0, vld1q_f64(Ut + t + 4));
                                    float64x2_t p3 = vmulq_f64(va0, vld1q_f64(Ut + t + 6));
                                    for (Py_ssize_t q = 1; q < R; q++) {
                                        float64x2_t vaq = vdupq_n_f64(aa[q]);
                                        const double* __restrict__ uq = Ut + q * 64 + t;
                                        p0 = vfmaq_f64(p0, vaq, vld1q_f64(uq + 0));
                                        p1 = vfmaq_f64(p1, vaq, vld1q_f64(uq + 2));
                                        p2 = vfmaq_f64(p2, vaq, vld1q_f64(uq + 4));
                                        p3 = vfmaq_f64(p3, vaq, vld1q_f64(uq + 6));
                                    }
                                    float64x2_t vinv = vdupq_n_f64(invK);
                                    uint64x2_t m0 = vandq_u64(
                                        vcgtq_f64(p0, vzero), vcltq_f64(p0, vh0));
                                    uint64x2_t m1 = vandq_u64(
                                        vcgtq_f64(p1, vzero), vcltq_f64(p1, vh1));
                                    uint64x2_t m2 = vandq_u64(
                                        vcgtq_f64(p2, vzero), vcltq_f64(p2, vh2));
                                    uint64x2_t m3 = vandq_u64(
                                        vcgtq_f64(p3, vzero), vcltq_f64(p3, vh3));
                                    float64x2_t f0 = vmulq_f64(p0, vfmsq_f64(vone, p0, vih0));
                                    float64x2_t f1 = vmulq_f64(p1, vfmsq_f64(vone, p1, vih1));
                                    float64x2_t f2 = vmulq_f64(p2, vfmsq_f64(vone, p2, vih2));
                                    float64x2_t f3 = vmulq_f64(p3, vfmsq_f64(vone, p3, vih3));
                                    vl0 = vfmaq_f64(vl0, vbslq_f64(m0, f0, vzero), vinv);
                                    vl1 = vfmaq_f64(vl1, vbslq_f64(m1, f1, vzero), vinv);
                                    vl2 = vfmaq_f64(vl2, vbslq_f64(m2, f2, vzero), vinv);
                                    vl3 = vfmaq_f64(vl3, vbslq_f64(m3, f3, vzero), vinv);
                                }
                                vst1q_f64(v_loc + t + 0, vl0);
                                vst1q_f64(v_loc + t + 2, vl1);
                                vst1q_f64(v_loc + t + 4, vl2);
                                vst1q_f64(v_loc + t + 6, vl3);
                            }
                            if (t < ni) {
                                for (Py_ssize_t a = 0; a < M; a++) {
                                    const double* __restrict__ aa = A + a * R;
                                    double invK = row_invK[a];
                                    if (invK == 0.0) continue;
                                    for (Py_ssize_t s = t; s < ni; s++) {
                                        double pt = aa[0] * Ut[s];
                                        for (Py_ssize_t q = 1; q < R; q++) {
                                            pt += aa[q] * Ut[q * 64 + s];
                                        }
                                        double ht = h_loc[s];
                                        if (pt > 0.0 && pt < ht) {
                                            v_loc[s] += pt * (1.0 - pt * inv_h_loc[s]) * invK;
                                        }
                                    }
                                }
                            }
                            #else
                            for (Py_ssize_t a = 0; a < M; a++) {
                                const double* __restrict__ aa = A + a * R;
                                double invK = row_invK[a];
                                if (invK == 0.0) continue;
                                double a0 = aa[0];
                                const double* __restrict__ u0 = Ut;
                                for (Py_ssize_t t = 0; t < ni; t++) p[t] = a0 * u0[t];
                                for (Py_ssize_t q = 1; q < R; q++) {
                                    double aq = aa[q];
                                    const double* __restrict__ uq = Ut + q * 64;
                                    for (Py_ssize_t t = 0; t < ni; t++) p[t] += aq * uq[t];
                                }
                                for (Py_ssize_t t = 0; t < ni; t++) {
                                    double pt = p[t];
                                    double ht = h_loc[t];
                                    if (pt > 0.0 && pt < ht) {
                                        v_loc[t] += pt * (1.0 - pt * inv_h_loc[t]) * invK;
                                    }
                                }
                            }
                            #endif
                        }
                    }
                    for (Py_ssize_t t = 0; t < ni; t++) {
                        v[i0 + t] += v_loc[t];
                    }
            }
        }
        free(Ut_all);
        return 0;
    }

    static void hapla_add_sym_rank2k(
        double* __restrict__ A,
        const double* __restrict__ L,
        const double* __restrict__ R,
        Py_ssize_t N,
        Py_ssize_t K
    ) {
        if (N <= 0 || K <= 0) return;
        int use_par = (N >= 256);
        (void)use_par;
        #pragma omp parallel for schedule(guided) if (use_par)
        for (Py_ssize_t i = 0; i < N; i++) {
            const double* __restrict__ li = L + i * K;
            const double* __restrict__ ri = R + i * K;
            double diag = 0.0;
            for (Py_ssize_t k = 0; k < K; k++) diag += li[k] * ri[k];
            A[i * N + i] += 2.0 * diag;
            double* __restrict__ ai = A + i * N;
            for (Py_ssize_t j = i + 1; j < N; j++) {
                const double* __restrict__ lj = L + j * K;
                const double* __restrict__ rj = R + j * K;
                double s = 0.0;
                for (Py_ssize_t k = 0; k < K; k++) {
                    s += li[k] * rj[k] + ri[k] * lj[k];
                }
                ai[j] += s;
                A[j * N + i] += s;
            }
        }
    }

    // 2-pass Modified Gram-Schmidt for well-conditioned tall matrices (N > K):
    // returns 1 if well-conditioned, 0 if ill-conditioned/rank-deficient, -1 on OOM
    static int hapla_mgs2_qr(
        const double* __restrict__ D,
        Py_ssize_t N,
        Py_ssize_t K,
        double* __restrict__ Q_out,
        double* __restrict__ R_out
    ) {
        double* U = (double*)malloc((size_t)K * (size_t)N * sizeof(double));
        if (!U) return -1;
        memset(R_out, 0, (size_t)K * (size_t)K * sizeof(double));
        for (Py_ssize_t j = 0; j < K; j++) {
            double* __restrict__ uj = U + j * N;
            for (Py_ssize_t i = 0; i < N; i++) uj[i] = D[i * K + j];
        }
        double max_norm = 0.0;
        for (Py_ssize_t j = 0; j < K; j++) {
            double* __restrict__ uj = U + j * N;
            double s0 = 0.0;
            for (Py_ssize_t i = 0; i < N; i++) s0 += uj[i] * uj[i];
            double n0 = sqrt(s0);
            if (!(n0 > 0.0) || !isfinite(n0)) { free(U); return 0; }
            if (n0 > max_norm) max_norm = n0;
            for (int pass = 0; pass < 2; pass++) {
                for (Py_ssize_t k = 0; k < j; k++) {
                    const double* __restrict__ uk = U + k * N;
                    double dot = 0.0;
                    for (Py_ssize_t i = 0; i < N; i++) dot += uk[i] * uj[i];
                    R_out[k * K + j] += dot;
                    for (Py_ssize_t i = 0; i < N; i++) uj[i] -= dot * uk[i];
                }
            }
            double s1 = 0.0;
            for (Py_ssize_t i = 0; i < N; i++) s1 += uj[i] * uj[i];
            double n1 = sqrt(s1);
            if (!(n1 > 1e-4 * max_norm) || !isfinite(n1)) {
                free(U);
                return 0;
            }
            R_out[j * K + j] = n1;
            double inv = 1.0 / n1;
            for (Py_ssize_t i = 0; i < N; i++) uj[i] *= inv;
        }
        for (Py_ssize_t i = 0; i < N; i++) {
            double* __restrict__ qi = Q_out + i * K;
            for (Py_ssize_t j = 0; j < K; j++) qi[j] = U[j * N + i];
        }
        free(U);
        return 1;
    }

    static const char HAPLA_DIGITS2[201] =
        "0001020304050607080910111213141516171819"
        "2021222324252627282930313233343536373839"
        "4041424344454647484950515253545556575859"
        "6061626364656667686970717273747576777879"
        "8081828384858687888990919293949596979899";

    static inline int hapla_fixed4(double val, char* __restrict__ buf) {
        if (!(val >= -2.0 && val <= 2.0)) {
            return snprintf(buf, 32, "%.4f", val);
        }
        uint64_t bits = 0;
        memcpy(&bits, &val, sizeof(double));
        int n = 0;
        if (bits >> 63) {
            buf[0] = '-';
            n = 1;
        }
        int shift = 1071 - (int)((bits >> 52) & 2047u);
        int q = 0;
        if (shift < 64) {
            uint64_t mant = ((bits & ((1ULL << 52) - 1ULL)) | (1ULL << 52)) * 625ULL;
            q = (int)(mant >> shift);
            uint64_t rem = mant & ((1ULL << shift) - 1ULL);
            uint64_t half = 1ULL << (shift - 1);
            if (rem > half || (rem == half && (q & 1))) {
                q += 1;
            }
        }
        int ip = (q >= 10000) + (q >= 20000);
        int frac = q - ip * 10000;
        int hi = frac / 100;
        int lo = frac - hi * 100;
        buf[n] = (char)('0' + ip);
        buf[n + 1] = '.';
        buf[n + 2] = HAPLA_DIGITS2[2 * hi];
        buf[n + 3] = HAPLA_DIGITS2[2 * hi + 1];
        buf[n + 4] = HAPLA_DIGITS2[2 * lo];
        buf[n + 5] = HAPLA_DIGITS2[2 * lo + 1];
        return n + 6;
    }
    """
    int hapla_gram_accum(
        const u8*, const i64*, const u8*, const i64*, Py_ssize_t, Py_ssize_t, f64*
    ) noexcept nogil
    int hapla_expected_var(
        const f64*, const f64*, const f64*, Py_ssize_t, Py_ssize_t, Py_ssize_t, const f64*, f64*
    ) noexcept nogil
    void hapla_add_sym_rank2k(f64*, const f64*, const f64*, Py_ssize_t, Py_ssize_t) noexcept nogil
    int hapla_mgs2_qr(const f64*, Py_ssize_t, Py_ssize_t, f64*, f64*) noexcept nogil
    int hapla_fixed4(f64, char*) noexcept nogil


### Accumulate X'X / K across active windows into a symmetric N x N matrix
def gramAccum(
    const u8[:, ::1] Z,
    const i64[::1] c,
    f64[:, ::1] S,
    const u8[::1] active = None,
    const i64[::1] obs = None,
):
    cdef:
        Py_ssize_t W = Z.shape[0], N = Z.shape[1] // 2
        const u8* act_ptr = &active[0] if active is not None and W > 0 else NULL
        const i64* obs_ptr = &obs[0] if obs is not None and W > 0 else NULL
        int err = 0
    if Z.shape[1] % 2 or c.shape[0] != W + 1 or S.shape[0] != N or S.shape[1] != N:
        raise ValueError("Invalid Gram matrix dimensions")
    if active is not None and active.shape[0] != W:
        raise ValueError("Active window mask length differs from window count")
    if obs is not None and obs.shape[0] != W:
        raise ValueError("Observed count length differs from window count")
    if W == 0 or N == 0:
        return
    with nogil:
        err = hapla_gram_accum(&Z[0, 0], &c[0], act_ptr, obs_ptr, W, N, &S[0, 0])
    if err != 0:
        raise MemoryError("Cannot allocate Gram matrix workspace")


### Project selected windows onto U, accumulate X'A / K and A'A / K, and update expected variance v
def evalWindows(
    const u8[:, ::1] Z,
    const i64[::1] c,
    const i64[::1] win_idx,
    const f64[:, ::1] U,
    f64[::1] v,
    const f64[::1] h = None,
    f64[:, ::1] B_acc = None,
    f64[:, ::1] ATA_acc = None,
):
    cdef:
        Py_ssize_t W = Z.shape[0], n_win = win_idx.shape[0], N = Z.shape[1] // 2, R = U.shape[1]
        Py_ssize_t m, w, cw, K, total_M = 0, i, q, a, b, off
        f64 invK, s_val
        i64[::1] loc_off = np.empty(n_win + 1, dtype=np.int64)
        f64[:, ::1] A
        f64[::1] row_invK
        f64* a_ptr
        f64* b_ptr
        f64* bi_ptr
        const f64* u_ptr
        const f64* h_ptr = &h[0] if h is not None and N > 0 else NULL
        int err = 0, bad = 0

    if Z.shape[1] % 2 or c.shape[0] != W + 1 or U.shape[0] != N or v.shape[0] != N:
        raise ValueError("Invalid window projection dimensions")
    if h is not None and h.shape[0] != N:
        raise ValueError("Observed haplotype count vector length differs from sample count")
    if B_acc is not None and (B_acc.shape[0] != N or B_acc.shape[1] != R):
        raise ValueError("Backprojection buffer dimensions differ")
    if ATA_acc is not None and (ATA_acc.shape[0] != R or ATA_acc.shape[1] != R):
        raise ValueError("Gram projection buffer dimensions differ")
    if n_win == 0 or N == 0 or R == 0:
        return
    loc_off[0] = 0
    for m in range(n_win):
        w = win_idx[m]
        if w < 0 or w >= W:
            raise ValueError("Window index out of bounds")
        K = c[w + 1] - c[w]
        if K < 0 or K > 255:
            raise ValueError("Invalid cluster count in window offsets")
        total_M += K
        loc_off[m + 1] = total_M
    if total_M == 0:
        return

    A = np.zeros((total_M, R), dtype=np.float64)
    row_invK = np.empty(total_M, dtype=np.float64)

    # 1. Project A_w = X_w U for all selected windows in parallel
    for m in prange(
        n_win,
        nogil=True,
        schedule="static",
        num_threads=max(1, min(n_win, omp.omp_get_max_threads())),
        use_threads_if=n_win * N * R >= 262144,
    ):
        w = win_idx[m]
        cw = loc_off[m]
        K = loc_off[m + 1] - cw
        if K == 0:
            continue
        invK = 1.0 / <f64>K
        for q in range(K):
            row_invK[cw + q] = invK
        for i in range(N):
            a, b = Z[w, 2 * i], Z[w, 2 * i + 1]
            u_ptr = &U[i, 0]
            if a == b:
                if a != 255:
                    if a >= K:
                        bad += 1
                    else:
                        a_ptr = &A[cw + a, 0]
                        for q in range(R):
                            a_ptr[q] += 2.0 * u_ptr[q]
            else:
                if a != 255:
                    if a >= K:
                        bad += 1
                    else:
                        a_ptr = &A[cw + a, 0]
                        for q in range(R):
                            a_ptr[q] += u_ptr[q]
                if b != 255:
                    if b >= K:
                        bad += 1
                    else:
                        b_ptr = &A[cw + b, 0]
                        for q in range(R):
                            b_ptr[q] += u_ptr[q]
    if bad:
        raise ValueError("Cluster label exceeds window cluster count")

    # 2. Optional sparse backprojection B_acc += sum_w (1/K_w) X_w' A_w
    if B_acc is not None:
        for i in prange(
            N,
            nogil=True,
            schedule="static",
            num_threads=max(1, min(N, omp.omp_get_max_threads())),
            use_threads_if=n_win * N * R >= 262144,
        ):
            bi_ptr = &B_acc[i, 0]
            for m in range(n_win):
                w = win_idx[m]
                cw = loc_off[m]
                K = loc_off[m + 1] - cw
                if K == 0:
                    continue
                invK = row_invK[cw]
                a, b = Z[w, 2 * i], Z[w, 2 * i + 1]
                if a == b:
                    if a != 255:
                        a_ptr = &A[cw + a, 0]
                        s_val = 2.0 * invK
                        for q in range(R):
                            bi_ptr[q] += s_val * a_ptr[q]
                else:
                    if a != 255:
                        a_ptr = &A[cw + a, 0]
                        for q in range(R):
                            bi_ptr[q] += invK * a_ptr[q]
                    if b != 255:
                        b_ptr = &A[cw + b, 0]
                        for q in range(R):
                            bi_ptr[q] += invK * b_ptr[q]

    # 3. Optional ATA_acc += sum_w (1/K_w) A_w' A_w
    if ATA_acc is not None:
        with nogil:
            for off in range(total_M):
                invK = row_invK[off]
                a_ptr = &A[off, 0]
                for q in range(R):
                    s_val = invK * a_ptr[q]
                    for m in range(q, R):
                        ATA_acc[q, m] += s_val * a_ptr[m]
            for q in range(R):
                for m in range(q + 1, R):
                    ATA_acc[m, q] = ATA_acc[q, m]

    # 4. Fused L1-tiled expected variance accumulation without forming R
    with nogil:
        err = hapla_expected_var(&A[0, 0], &U[0, 0], &row_invK[0], total_M, N, R, h_ptr, &v[0])
    if err != 0:
        raise MemoryError("Cannot allocate expected-variance tile buffer")


### Extract sparse missingness pattern (sample indices and h in {0, 1}) for one window
def missingPattern(const u8[::1] z):
    cdef:
        Py_ssize_t N, i, count = 0, pos = 0
        u8 a, b
    if z.shape[0] % 2:
        raise ValueError("Missingness pattern requires diploid haplotype rows")
    N = z.shape[0] // 2
    for i in range(N):
        if z[2 * i] == 255 or z[2 * i + 1] == 255:
            count += 1
    cdef u32[::1] idx = np.empty(count, dtype=np.uint32)
    cdef u8[::1] h_val = np.empty(count, dtype=np.uint8)
    with nogil:
        for i in range(N):
            a, b = z[2 * i], z[2 * i + 1]
            if a == 255 or b == 255:
                idx[pos] = <u32>i
                h_val[pos] = <u8>((a != 255) + (b != 255))
                pos += 1
    return np.asarray(idx), np.asarray(h_val)


### Fast 2-pass MGS QR for well-conditioned tall matrices; returns None on ill-conditioning
def mgsQR(const f64[:, ::1] D):
    cdef:
        Py_ssize_t N = D.shape[0], K = D.shape[1]
        f64[:, ::1] Q_out
        f64[:, ::1] R_out
        int status = 0
    if N <= K or K == 0:
        return None
    Q_out = np.empty((N, K), dtype=np.float64)
    R_out = np.empty((K, K), dtype=np.float64)
    with nogil:
        status = hapla_mgs2_qr(&D[0, 0], N, K, &Q_out[0, 0], &R_out[0, 0])
    if status < 0:
        raise MemoryError("Cannot allocate QR workspace")
    if status == 0:
        return None
    return np.asarray(Q_out), np.asarray(R_out)


### Single-pass parallel sample subsetting, validation, and observed count extraction
def subsetLabels(
    const u8[:, ::1] Z_src,
    const i64[::1] c,
    const u32[::1] idx,
):
    cdef:
        Py_ssize_t W = Z_src.shape[0], N_full = Z_src.shape[1] // 2
        Py_ssize_t N_sub = idx.shape[0], w, j, s, K, count
        u8 a, b
        u8[:, ::1] Z_out = np.empty((W, 2 * N_sub), dtype=np.uint8)
        i64[::1] obs = np.zeros(W, dtype=np.int64)
        int bad = 0
    if Z_src.shape[1] % 2 or c.shape[0] != W + 1:
        raise ValueError("Invalid label dimensions for sample subsetting")
    for j in range(N_sub):
        if <Py_ssize_t>idx[j] >= N_full:
            raise ValueError("Sample subset index exceeds sample count")
    if W == 0 or N_sub == 0:
        return np.asarray(Z_out), np.asarray(obs)
    for w in prange(
        W,
        nogil=True,
        schedule="static",
        num_threads=max(1, min(W, omp.omp_get_max_threads())),
        use_threads_if=W * N_sub >= 131072,
    ):
        K = c[w + 1] - c[w]
        count = 0
        for j in range(N_sub):
            s = idx[j]
            a = Z_src[w, 2 * s]
            b = Z_src[w, 2 * s + 1]
            Z_out[w, 2 * j] = a
            Z_out[w, 2 * j + 1] = b
            if a != 255:
                if a >= K:
                    bad += 1
                else:
                    count = count + 1
            if b != 255:
                if b >= K:
                    bad += 1
                else:
                    count = count + 1
        obs[w] = count
    if bad:
        raise ValueError("Cluster label exceeds window cluster count")
    return np.asarray(Z_out), np.asarray(obs)


### Add L R' + R L' directly into symmetric matrix A without an N x N temporary
def addSymRank2k(f64[:, ::1] A, const f64[:, ::1] L, const f64[:, ::1] R):
    cdef Py_ssize_t N = A.shape[0], K = L.shape[1]
    if A.shape[1] != N or L.shape[0] != N or R.shape[0] != N or R.shape[1] != K:
        raise ValueError("Symmetric rank-2k dimensions differ")
    if N == 0 or K == 0:
        return
    with nogil:
        hapla_add_sym_rank2k(&A[0, 0], &L[0, 0], &R[0, 0], N, K)


### Add (tmp + tmp') in one parallel pass over symmetric matrix A
def addSymTranspose(f64[:, ::1] A, const f64[:, ::1] tmp):
    cdef:
        Py_ssize_t N = A.shape[0], i, j
        f64 val
    if A.shape[1] != N or tmp.shape[0] != N or tmp.shape[1] != N:
        raise ValueError("Symmetric matrix dimensions differ")
    for i in prange(
        N,
        nogil=True,
        schedule="guided",
        num_threads=max(1, min(N, omp.omp_get_max_threads())),
        use_threads_if=N >= 256,
    ):
        A[i, i] += 2.0 * tmp[i, i]
        for j in range(i + 1, N):
            val = tmp[i, j] + tmp[j, i]
            A[i, j] += val
            A[j, i] += val


### Convert each symmetric covariance entry once using saved standard deviations
cpdef void correlation(f64[:, ::1] C, const f64[::1] d) noexcept nogil:
    cdef:
        Py_ssize_t N = C.shape[0], i, j
        f64 di, inv_di, val
    for i in prange(N, schedule="guided", use_threads_if=N >= 256):
        di = d[i]
        if di > 0.0:
            inv_di = 1.0 / di
            C[i, i] = 1.0
            for j in range(i + 1, N):
                if d[j] > 0.0:
                    val = C[i, j] * (inv_di / d[j])
                    C[i, j] = val
                    C[j, i] = val
                else:
                    C[i, j] = 0.0
                    C[j, i] = 0.0
        else:
            for j in range(i, N):
                C[i, j] = 0.0
                C[j, i] = 0.0


### Format independent rows in parallel, retaining the exact four-decimal output
cdef int _row(const f64* a, const f64* b, char* buf, Py_ssize_t N, i64* size) noexcept nogil:
    cdef:
        Py_ssize_t j, n = 0
        int digits
    for j in range(N):
        digits = hapla_fixed4(a[j] if b == NULL else a[j] - b[j], buf + n)
        if digits < 0 or digits >= 32:
            return 1
        n += digits
        buf[n] = 10 if j + 1 == N else 32
        n += 1
    size[0] = n
    return 0


### Stream bounded text blocks with optional subtraction to avoid another square matrix
def writeMatrix(int fd, const f64[:, ::1] A, const f64[:, ::1] B = None):
    cdef:
        Py_ssize_t M = A.shape[0], N = A.shape[1], start, i, row, end
        Py_ssize_t width, batch
        u8[:, ::1] buf
        i64[::1] size
        int copy, bad = 0
        FILE* out
    if N < 1:
        raise ValueError("Residual output requires nonempty rows")
    if B is not None and (B.shape[0] != M or B.shape[1] != N):
        raise ValueError("Correlation output dimensions differ")
    width = 32 * N + 1
    batch = max(1, min(256, 16 * 1024**2 // width))
    buf = np.empty((batch, width), np.uint8)
    size = np.empty(batch, np.int64)
    copy = dup(fd)
    if copy < 0:
        raise OSError("Cannot duplicate residual output handle")
    out = fdopen(copy, "w")
    if out == NULL:
        close(copy)
        raise OSError("Cannot open residual output stream")
    setvbuf(out, NULL, _IOFBF, 1024 * 1024)
    with nogil:
        start = 0
        while start < M:
            end = min(batch, M - start)
            for i in prange(
                end,
                schedule="static",
                num_threads=min(end, omp.omp_get_max_threads()),
                use_threads_if=end * N >= 65536,
            ):
                row = start + i
                bad += _row(
                    &A[row, 0],
                    &B[row, 0] if B is not None else NULL,
                    <char*>&buf[i, 0],
                    N,
                    &size[i],
                )
            if bad:
                break
            for i in range(end):
                if fwrite(&buf[i, 0], 1, size[i], out) != <size_t>size[i]:
                    bad = 1
                    break
            if bad:
                break
            start += end
        if fclose(out) != 0:
            bad = 1
    if bad:
        raise OSError("Failed to write residual correlations")
