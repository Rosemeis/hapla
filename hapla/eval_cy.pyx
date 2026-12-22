# cython: language_level=3
# cython: boundscheck=False, wraparound=False, initializedcheck=False
# cython: cdivision=True
"""Direct label projections, SIMD Gram accumulation, fused variances, and correlation output."""

__author__ = "Jonas Meisner"

import numpy as np

cimport openmp as omp
from cython.parallel cimport prange
from libc.stdint cimport int32_t, int64_t, uint8_t, uint32_t, uint64_t
from libc.stdlib cimport free, malloc

from hapla._simd cimport hapla_has_avx2, hapla_has_avx2_fma, hapla_has_avx512

ctypedef uint8_t u8
ctypedef uint32_t u32
ctypedef uint64_t u64
ctypedef int32_t i32
ctypedef int64_t i64
ctypedef double f64


cdef extern from *:
    r"""
    #include <math.h>
    #include <stdint.h>
    #include <stdio.h>
    #include <stdlib.h>
    #include <string.h>
    #include <unistd.h>
    #ifdef _OPENMP
    #include <omp.h>
    #endif

    // -------------------------------------------------------------------------
    // Panel-major SIMD Gram accumulation:
    // AB[(panel * total_w + w) * 128 + {0..63 = A, 64..127 = B}], 64B aligned
    // -------------------------------------------------------------------------

    #if HAPLA_AVX512
    HAPLA_TARGET_AVX512_INL
    static inline void hapla_add_u8x64_u32_avx512(uint32_t* HAPLA_RESTRICT dst, __m512i v) {
        __m128i l0 = _mm512_castsi512_si128(v);
        __m128i l1 = _mm512_extracti32x4_epi32(v, 1);
        __m128i l2 = _mm512_extracti32x4_epi32(v, 2);
        __m128i l3 = _mm512_extracti32x4_epi32(v, 3);
        _mm512_storeu_si512((void*)(dst +  0), _mm512_add_epi32(_mm512_loadu_si512((const void*)(dst +  0)), _mm512_cvtepu8_epi32(l0)));
        _mm512_storeu_si512((void*)(dst + 16), _mm512_add_epi32(_mm512_loadu_si512((const void*)(dst + 16)), _mm512_cvtepu8_epi32(l1)));
        _mm512_storeu_si512((void*)(dst + 32), _mm512_add_epi32(_mm512_loadu_si512((const void*)(dst + 32)), _mm512_cvtepu8_epi32(l2)));
        _mm512_storeu_si512((void*)(dst + 48), _mm512_add_epi32(_mm512_loadu_si512((const void*)(dst + 48)), _mm512_cvtepu8_epi32(l3)));
    }

    HAPLA_TARGET_AVX512_INL
    static inline void hapla_add_u8x64_f64_avx512(
        double* HAPLA_RESTRICT dst,
        __m512i v,
        __m512d vinv
    ) {
        __m512i q0 = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(v));
        __m512i q1 = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(v, 1));
        __m512i q2 = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(v, 2));
        __m512i q3 = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(v, 3));
        _mm512_storeu_pd(dst +  0, _mm512_add_pd(_mm512_loadu_pd(dst +  0), _mm512_mul_pd(_mm512_cvtepi32_pd(_mm512_castsi512_si256(q0)), vinv)));
        _mm512_storeu_pd(dst +  8, _mm512_add_pd(_mm512_loadu_pd(dst +  8), _mm512_mul_pd(_mm512_cvtepi32_pd(_mm512_extracti64x4_epi64(q0, 1)), vinv)));
        _mm512_storeu_pd(dst + 16, _mm512_add_pd(_mm512_loadu_pd(dst + 16), _mm512_mul_pd(_mm512_cvtepi32_pd(_mm512_castsi512_si256(q1)), vinv)));
        _mm512_storeu_pd(dst + 24, _mm512_add_pd(_mm512_loadu_pd(dst + 24), _mm512_mul_pd(_mm512_cvtepi32_pd(_mm512_extracti64x4_epi64(q1, 1)), vinv)));
        _mm512_storeu_pd(dst + 32, _mm512_add_pd(_mm512_loadu_pd(dst + 32), _mm512_mul_pd(_mm512_cvtepi32_pd(_mm512_castsi512_si256(q2)), vinv)));
        _mm512_storeu_pd(dst + 40, _mm512_add_pd(_mm512_loadu_pd(dst + 40), _mm512_mul_pd(_mm512_cvtepi32_pd(_mm512_extracti64x4_epi64(q2, 1)), vinv)));
        _mm512_storeu_pd(dst + 48, _mm512_add_pd(_mm512_loadu_pd(dst + 48), _mm512_mul_pd(_mm512_cvtepi32_pd(_mm512_castsi512_si256(q3)), vinv)));
        _mm512_storeu_pd(dst + 56, _mm512_add_pd(_mm512_loadu_pd(dst + 56), _mm512_mul_pd(_mm512_cvtepi32_pd(_mm512_extracti64x4_epi64(q3, 1)), vinv)));
    }

    HAPLA_TARGET_AVX512
    static void hapla_gram_tile_avx512(
        const uint8_t* HAPLA_RESTRICT AB_i,
        const uint8_t* HAPLA_RESTRICT AB_j,
        int n_groups,
        const int* HAPLA_RESTRICT group_off,
        const int* HAPLA_RESTRICT group_K,
        const int* HAPLA_RESTRICT group_miss,
        int ni,
        int nj,
        double tile[64][64],
        uint32_t acc32[64][64]
    ) {
        const __m512i vone = _mm512_set1_epi8(1);
        const __m512i v255 = _mm512_set1_epi8((char)255);
        int ni8 = (ni + 7) & ~7;
        memset(tile, 0, (size_t)ni8 * 64u * sizeof(double));
        for (int g = 0; g < n_groups; g++) {
            int w0 = group_off[g];
            int w1 = group_off[g + 1];
            int is_m = group_miss[g];
            double invK = 1.0 / (double)group_K[g];
            __m512d vinv = _mm512_set1_pd(invK);
            int direct = (w1 - w0 <= 63);
            if (!direct) {
                memset(acc32, 0, (size_t)ni8 * 64u * sizeof(uint32_t));
            }
            for (int ws = w0; ws < w1; ws += 63) {
                int we = (ws + 63 < w1) ? (ws + 63) : w1;
                for (int r = 0; r < ni; r += 8) {
                    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
                    __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
                    __m512i a4 = _mm512_setzero_si512(), a5 = _mm512_setzero_si512();
                    __m512i a6 = _mm512_setzero_si512(), a7 = _mm512_setzero_si512();
                    const uint8_t* pi = AB_i + (size_t)ws * 128u + r;
                    const uint8_t* pj = AB_j + (size_t)ws * 128u;
                    if (is_m == 0) {
                        for (int w = ws; w < we; w++, pi += 128, pj += 128) {
                            __m512i aj = _mm512_load_si512((const void*)(pj +  0));
                            __m512i bj = _mm512_load_si512((const void*)(pj + 64));
                            __m512i ai, bi;
                            #define HAPLA_G512_C(AK, IDX) \
                                ai = _mm512_set1_epi8((char)pi[IDX]); \
                                bi = _mm512_set1_epi8((char)pi[64 + (IDX)]); \
                                AK = _mm512_mask_add_epi8(AK, _mm512_cmpeq_epu8_mask(ai, aj), AK, vone); \
                                AK = _mm512_mask_add_epi8(AK, _mm512_cmpeq_epu8_mask(ai, bj), AK, vone); \
                                AK = _mm512_mask_add_epi8(AK, _mm512_cmpeq_epu8_mask(bi, aj), AK, vone); \
                                AK = _mm512_mask_add_epi8(AK, _mm512_cmpeq_epu8_mask(bi, bj), AK, vone)
                            HAPLA_G512_C(a0, 0); HAPLA_G512_C(a1, 1);
                            HAPLA_G512_C(a2, 2); HAPLA_G512_C(a3, 3);
                            HAPLA_G512_C(a4, 4); HAPLA_G512_C(a5, 5);
                            HAPLA_G512_C(a6, 6); HAPLA_G512_C(a7, 7);
                            #undef HAPLA_G512_C
                        }
                    } else if (is_m == 1) {
                        for (int w = ws; w < we; w++, pi += 128, pj += 128) {
                            __m512i aj = _mm512_load_si512((const void*)(pj +  0));
                            __m512i bj = _mm512_load_si512((const void*)(pj + 64));
                            __m512i ai, bi;
                            uint8_t ra, rb;
                            #define HAPLA_G512_R(AK, IDX) \
                                ra = pi[IDX]; ra -= (uint8_t)(ra == 255u); \
                                rb = pi[64 + (IDX)]; rb -= (uint8_t)(rb == 255u); \
                                ai = _mm512_set1_epi8((char)ra); \
                                bi = _mm512_set1_epi8((char)rb); \
                                AK = _mm512_mask_add_epi8(AK, _mm512_cmpeq_epu8_mask(ai, aj), AK, vone); \
                                AK = _mm512_mask_add_epi8(AK, _mm512_cmpeq_epu8_mask(ai, bj), AK, vone); \
                                AK = _mm512_mask_add_epi8(AK, _mm512_cmpeq_epu8_mask(bi, aj), AK, vone); \
                                AK = _mm512_mask_add_epi8(AK, _mm512_cmpeq_epu8_mask(bi, bj), AK, vone)
                            HAPLA_G512_R(a0, 0); HAPLA_G512_R(a1, 1);
                            HAPLA_G512_R(a2, 2); HAPLA_G512_R(a3, 3);
                            HAPLA_G512_R(a4, 4); HAPLA_G512_R(a5, 5);
                            HAPLA_G512_R(a6, 6); HAPLA_G512_R(a7, 7);
                            #undef HAPLA_G512_R
                        }
                    } else {
                        for (int w = ws; w < we; w++, pi += 128, pj += 128) {
                            __m512i aj = _mm512_load_si512((const void*)(pj +  0));
                            __m512i bj = _mm512_load_si512((const void*)(pj + 64));
                            __mmask64 vaj = _mm512_cmpneq_epu8_mask(aj, v255);
                            __mmask64 vbj = _mm512_cmpneq_epu8_mask(bj, v255);
                            __m512i ai, bi;
                            #define HAPLA_G512_M(AK, IDX) \
                                ai = _mm512_set1_epi8((char)pi[IDX]); \
                                bi = _mm512_set1_epi8((char)pi[64 + (IDX)]); \
                                AK = _mm512_mask_add_epi8(AK, _mm512_mask_cmpeq_epu8_mask(vaj, ai, aj), AK, vone); \
                                AK = _mm512_mask_add_epi8(AK, _mm512_mask_cmpeq_epu8_mask(vbj, ai, bj), AK, vone); \
                                AK = _mm512_mask_add_epi8(AK, _mm512_mask_cmpeq_epu8_mask(vaj, bi, aj), AK, vone); \
                                AK = _mm512_mask_add_epi8(AK, _mm512_mask_cmpeq_epu8_mask(vbj, bi, bj), AK, vone)
                            HAPLA_G512_M(a0, 0); HAPLA_G512_M(a1, 1);
                            HAPLA_G512_M(a2, 2); HAPLA_G512_M(a3, 3);
                            HAPLA_G512_M(a4, 4); HAPLA_G512_M(a5, 5);
                            HAPLA_G512_M(a6, 6); HAPLA_G512_M(a7, 7);
                            #undef HAPLA_G512_M
                        }
                    }
                    if (direct) {
                        hapla_add_u8x64_f64_avx512(tile[r + 0], a0, vinv);
                        hapla_add_u8x64_f64_avx512(tile[r + 1], a1, vinv);
                        hapla_add_u8x64_f64_avx512(tile[r + 2], a2, vinv);
                        hapla_add_u8x64_f64_avx512(tile[r + 3], a3, vinv);
                        hapla_add_u8x64_f64_avx512(tile[r + 4], a4, vinv);
                        hapla_add_u8x64_f64_avx512(tile[r + 5], a5, vinv);
                        hapla_add_u8x64_f64_avx512(tile[r + 6], a6, vinv);
                        hapla_add_u8x64_f64_avx512(tile[r + 7], a7, vinv);
                    } else {
                        hapla_add_u8x64_u32_avx512(acc32[r + 0], a0);
                        hapla_add_u8x64_u32_avx512(acc32[r + 1], a1);
                        hapla_add_u8x64_u32_avx512(acc32[r + 2], a2);
                        hapla_add_u8x64_u32_avx512(acc32[r + 3], a3);
                        hapla_add_u8x64_u32_avx512(acc32[r + 4], a4);
                        hapla_add_u8x64_u32_avx512(acc32[r + 5], a5);
                        hapla_add_u8x64_u32_avx512(acc32[r + 6], a6);
                        hapla_add_u8x64_u32_avx512(acc32[r + 7], a7);
                    }
                }
            }
            if (!direct) {
                for (int r = 0; r < ni; r++) {
                    const uint32_t* ar = acc32[r];
                    double* tr = tile[r];
                    for (int c = 0; c < nj; c += 8) {
                        __m256i q = _mm256_loadu_si256((const __m256i*)(ar + c));
                        _mm512_storeu_pd(
                            tr + c,
                            _mm512_add_pd(_mm512_loadu_pd(tr + c), _mm512_mul_pd(_mm512_cvtepi32_pd(q), vinv)));
                    }
                }
            }
        }
    }

    HAPLA_TARGET_AVX512
    static void hapla_gram_tile_avx512_pair(
        const uint8_t* HAPLA_RESTRICT AB_i,
        const uint8_t* HAPLA_RESTRICT AB_j0,
        const uint8_t* HAPLA_RESTRICT AB_j1,
        int n_groups,
        const int* HAPLA_RESTRICT group_off,
        const int* HAPLA_RESTRICT group_K,
        const int* HAPLA_RESTRICT group_miss,
        int ni,
        int nj0,
        int nj1,
        double tile0[64][64],
        double tile1[64][64],
        uint32_t acc0[64][64],
        uint32_t acc1[64][64]
    ) {
        const __m512i vone = _mm512_set1_epi8(1);
        const __m512i v255 = _mm512_set1_epi8((char)255);
        int ni8 = (ni + 7) & ~7;
        memset(tile0, 0, (size_t)ni8 * 64u * sizeof(double));
        memset(tile1, 0, (size_t)ni8 * 64u * sizeof(double));
        for (int g = 0; g < n_groups; g++) {
            int w0 = group_off[g];
            int w1 = group_off[g + 1];
            int is_m = group_miss[g];
            double invK = 1.0 / (double)group_K[g];
            __m512d vinv = _mm512_set1_pd(invK);
            int direct = (w1 - w0 <= 63);
            if (!direct) {
                memset(acc0, 0, (size_t)ni8 * 64u * sizeof(uint32_t));
                memset(acc1, 0, (size_t)ni8 * 64u * sizeof(uint32_t));
            }
            for (int ws = w0; ws < w1; ws += 63) {
                int we = (ws + 63 < w1) ? (ws + 63) : w1;
                for (int r = 0; r < ni; r += 8) {
                    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
                    __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
                    __m512i a4 = _mm512_setzero_si512(), a5 = _mm512_setzero_si512();
                    __m512i a6 = _mm512_setzero_si512(), a7 = _mm512_setzero_si512();
                    __m512i b0 = _mm512_setzero_si512(), b1 = _mm512_setzero_si512();
                    __m512i b2 = _mm512_setzero_si512(), b3 = _mm512_setzero_si512();
                    __m512i b4 = _mm512_setzero_si512(), b5 = _mm512_setzero_si512();
                    __m512i b6 = _mm512_setzero_si512(), b7 = _mm512_setzero_si512();
                    const uint8_t* pi = AB_i + (size_t)ws * 128u + r;
                    const uint8_t* pj0 = AB_j0 + (size_t)ws * 128u;
                    const uint8_t* pj1 = AB_j1 + (size_t)ws * 128u;
                    if (is_m == 0) {
                        for (int w = ws; w < we; w++, pi += 128, pj0 += 128, pj1 += 128) {
                            __m512i aj0 = _mm512_load_si512((const void*)(pj0 +  0));
                            __m512i bj0 = _mm512_load_si512((const void*)(pj0 + 64));
                            __m512i aj1 = _mm512_load_si512((const void*)(pj1 +  0));
                            __m512i bj1 = _mm512_load_si512((const void*)(pj1 + 64));
                            __m512i ai, bi;
                            #define HAPLA_G512_P_C(AK, BK, IDX) \
                                ai = _mm512_set1_epi8((char)pi[IDX]); \
                                bi = _mm512_set1_epi8((char)pi[64 + (IDX)]); \
                                AK = _mm512_mask_add_epi8(AK, _mm512_cmpeq_epu8_mask(ai, aj0), AK, vone); \
                                AK = _mm512_mask_add_epi8(AK, _mm512_cmpeq_epu8_mask(ai, bj0), AK, vone); \
                                AK = _mm512_mask_add_epi8(AK, _mm512_cmpeq_epu8_mask(bi, aj0), AK, vone); \
                                AK = _mm512_mask_add_epi8(AK, _mm512_cmpeq_epu8_mask(bi, bj0), AK, vone); \
                                BK = _mm512_mask_add_epi8(BK, _mm512_cmpeq_epu8_mask(ai, aj1), BK, vone); \
                                BK = _mm512_mask_add_epi8(BK, _mm512_cmpeq_epu8_mask(ai, bj1), BK, vone); \
                                BK = _mm512_mask_add_epi8(BK, _mm512_cmpeq_epu8_mask(bi, aj1), BK, vone); \
                                BK = _mm512_mask_add_epi8(BK, _mm512_cmpeq_epu8_mask(bi, bj1), BK, vone)
                            HAPLA_G512_P_C(a0, b0, 0); HAPLA_G512_P_C(a1, b1, 1);
                            HAPLA_G512_P_C(a2, b2, 2); HAPLA_G512_P_C(a3, b3, 3);
                            HAPLA_G512_P_C(a4, b4, 4); HAPLA_G512_P_C(a5, b5, 5);
                            HAPLA_G512_P_C(a6, b6, 6); HAPLA_G512_P_C(a7, b7, 7);
                            #undef HAPLA_G512_P_C
                        }
                    } else if (is_m == 1) {
                        for (int w = ws; w < we; w++, pi += 128, pj0 += 128, pj1 += 128) {
                            __m512i aj0 = _mm512_load_si512((const void*)(pj0 +  0));
                            __m512i bj0 = _mm512_load_si512((const void*)(pj0 + 64));
                            __m512i aj1 = _mm512_load_si512((const void*)(pj1 +  0));
                            __m512i bj1 = _mm512_load_si512((const void*)(pj1 + 64));
                            __m512i ai, bi;
                            uint8_t ra, rb;
                            #define HAPLA_G512_P_R(AK, BK, IDX) \
                                ra = pi[IDX]; ra -= (uint8_t)(ra == 255u); \
                                rb = pi[64 + (IDX)]; rb -= (uint8_t)(rb == 255u); \
                                ai = _mm512_set1_epi8((char)ra); \
                                bi = _mm512_set1_epi8((char)rb); \
                                AK = _mm512_mask_add_epi8(AK, _mm512_cmpeq_epu8_mask(ai, aj0), AK, vone); \
                                AK = _mm512_mask_add_epi8(AK, _mm512_cmpeq_epu8_mask(ai, bj0), AK, vone); \
                                AK = _mm512_mask_add_epi8(AK, _mm512_cmpeq_epu8_mask(bi, aj0), AK, vone); \
                                AK = _mm512_mask_add_epi8(AK, _mm512_cmpeq_epu8_mask(bi, bj0), AK, vone); \
                                BK = _mm512_mask_add_epi8(BK, _mm512_cmpeq_epu8_mask(ai, aj1), BK, vone); \
                                BK = _mm512_mask_add_epi8(BK, _mm512_cmpeq_epu8_mask(ai, bj1), BK, vone); \
                                BK = _mm512_mask_add_epi8(BK, _mm512_cmpeq_epu8_mask(bi, aj1), BK, vone); \
                                BK = _mm512_mask_add_epi8(BK, _mm512_cmpeq_epu8_mask(bi, bj1), BK, vone)
                            HAPLA_G512_P_R(a0, b0, 0); HAPLA_G512_P_R(a1, b1, 1);
                            HAPLA_G512_P_R(a2, b2, 2); HAPLA_G512_P_R(a3, b3, 3);
                            HAPLA_G512_P_R(a4, b4, 4); HAPLA_G512_P_R(a5, b5, 5);
                            HAPLA_G512_P_R(a6, b6, 6); HAPLA_G512_P_R(a7, b7, 7);
                            #undef HAPLA_G512_P_R
                        }
                    } else {
                        for (int w = ws; w < we; w++, pi += 128, pj0 += 128, pj1 += 128) {
                            __m512i aj0 = _mm512_load_si512((const void*)(pj0 +  0));
                            __m512i bj0 = _mm512_load_si512((const void*)(pj0 + 64));
                            __m512i aj1 = _mm512_load_si512((const void*)(pj1 +  0));
                            __m512i bj1 = _mm512_load_si512((const void*)(pj1 + 64));
                            __mmask64 vaj0 = _mm512_cmpneq_epu8_mask(aj0, v255);
                            __mmask64 vbj0 = _mm512_cmpneq_epu8_mask(bj0, v255);
                            __mmask64 vaj1 = _mm512_cmpneq_epu8_mask(aj1, v255);
                            __mmask64 vbj1 = _mm512_cmpneq_epu8_mask(bj1, v255);
                            __m512i ai, bi;
                            #define HAPLA_G512_P_M(AK, BK, IDX) \
                                ai = _mm512_set1_epi8((char)pi[IDX]); \
                                bi = _mm512_set1_epi8((char)pi[64 + (IDX)]); \
                                AK = _mm512_mask_add_epi8(AK, _mm512_mask_cmpeq_epu8_mask(vaj0, ai, aj0), AK, vone); \
                                AK = _mm512_mask_add_epi8(AK, _mm512_mask_cmpeq_epu8_mask(vbj0, ai, bj0), AK, vone); \
                                AK = _mm512_mask_add_epi8(AK, _mm512_mask_cmpeq_epu8_mask(vaj0, bi, aj0), AK, vone); \
                                AK = _mm512_mask_add_epi8(AK, _mm512_mask_cmpeq_epu8_mask(vbj0, bi, bj0), AK, vone); \
                                BK = _mm512_mask_add_epi8(BK, _mm512_mask_cmpeq_epu8_mask(vaj1, ai, aj1), BK, vone); \
                                BK = _mm512_mask_add_epi8(BK, _mm512_mask_cmpeq_epu8_mask(vbj1, ai, bj1), BK, vone); \
                                BK = _mm512_mask_add_epi8(BK, _mm512_mask_cmpeq_epu8_mask(vaj1, bi, aj1), BK, vone); \
                                BK = _mm512_mask_add_epi8(BK, _mm512_mask_cmpeq_epu8_mask(vbj1, bi, bj1), BK, vone)
                            HAPLA_G512_P_M(a0, b0, 0); HAPLA_G512_P_M(a1, b1, 1);
                            HAPLA_G512_P_M(a2, b2, 2); HAPLA_G512_P_M(a3, b3, 3);
                            HAPLA_G512_P_M(a4, b4, 4); HAPLA_G512_P_M(a5, b5, 5);
                            HAPLA_G512_P_M(a6, b6, 6); HAPLA_G512_P_M(a7, b7, 7);
                            #undef HAPLA_G512_P_M
                        }
                    }
                    if (direct) {
                        hapla_add_u8x64_f64_avx512(tile0[r + 0], a0, vinv);
                        hapla_add_u8x64_f64_avx512(tile0[r + 1], a1, vinv);
                        hapla_add_u8x64_f64_avx512(tile0[r + 2], a2, vinv);
                        hapla_add_u8x64_f64_avx512(tile0[r + 3], a3, vinv);
                        hapla_add_u8x64_f64_avx512(tile0[r + 4], a4, vinv);
                        hapla_add_u8x64_f64_avx512(tile0[r + 5], a5, vinv);
                        hapla_add_u8x64_f64_avx512(tile0[r + 6], a6, vinv);
                        hapla_add_u8x64_f64_avx512(tile0[r + 7], a7, vinv);
                        hapla_add_u8x64_f64_avx512(tile1[r + 0], b0, vinv);
                        hapla_add_u8x64_f64_avx512(tile1[r + 1], b1, vinv);
                        hapla_add_u8x64_f64_avx512(tile1[r + 2], b2, vinv);
                        hapla_add_u8x64_f64_avx512(tile1[r + 3], b3, vinv);
                        hapla_add_u8x64_f64_avx512(tile1[r + 4], b4, vinv);
                        hapla_add_u8x64_f64_avx512(tile1[r + 5], b5, vinv);
                        hapla_add_u8x64_f64_avx512(tile1[r + 6], b6, vinv);
                        hapla_add_u8x64_f64_avx512(tile1[r + 7], b7, vinv);
                    } else {
                        hapla_add_u8x64_u32_avx512(acc0[r + 0], a0);
                        hapla_add_u8x64_u32_avx512(acc0[r + 1], a1);
                        hapla_add_u8x64_u32_avx512(acc0[r + 2], a2);
                        hapla_add_u8x64_u32_avx512(acc0[r + 3], a3);
                        hapla_add_u8x64_u32_avx512(acc0[r + 4], a4);
                        hapla_add_u8x64_u32_avx512(acc0[r + 5], a5);
                        hapla_add_u8x64_u32_avx512(acc0[r + 6], a6);
                        hapla_add_u8x64_u32_avx512(acc0[r + 7], a7);
                        hapla_add_u8x64_u32_avx512(acc1[r + 0], b0);
                        hapla_add_u8x64_u32_avx512(acc1[r + 1], b1);
                        hapla_add_u8x64_u32_avx512(acc1[r + 2], b2);
                        hapla_add_u8x64_u32_avx512(acc1[r + 3], b3);
                        hapla_add_u8x64_u32_avx512(acc1[r + 4], b4);
                        hapla_add_u8x64_u32_avx512(acc1[r + 5], b5);
                        hapla_add_u8x64_u32_avx512(acc1[r + 6], b6);
                        hapla_add_u8x64_u32_avx512(acc1[r + 7], b7);
                    }
                }
            }
            if (!direct) {
                for (int r = 0; r < ni; r++) {
                    const uint32_t* ar0 = acc0[r];
                    double* tr0 = tile0[r];
                    for (int c = 0; c < nj0; c += 8) {
                        __m256i q = _mm256_loadu_si256((const __m256i*)(ar0 + c));
                        _mm512_storeu_pd(
                            tr0 + c,
                            _mm512_add_pd(_mm512_loadu_pd(tr0 + c), _mm512_mul_pd(_mm512_cvtepi32_pd(q), vinv)));
                    }
                    const uint32_t* ar1 = acc1[r];
                    double* tr1 = tile1[r];
                    for (int c = 0; c < nj1; c += 8) {
                        __m256i q = _mm256_loadu_si256((const __m256i*)(ar1 + c));
                        _mm512_storeu_pd(
                            tr1 + c,
                            _mm512_add_pd(_mm512_loadu_pd(tr1 + c), _mm512_mul_pd(_mm512_cvtepi32_pd(q), vinv)));
                    }
                }
            }
        }
    }
    #endif

    #if HAPLA_AVX2
    HAPLA_TARGET_AVX2_INL
    static inline void hapla_deinterleave64_avx2(
        const uint8_t* __restrict__ src,
        uint8_t* __restrict__ dst
    ) {
        const __m256i shuf = _mm256_setr_epi8(
            0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
            0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15
        );
        __m256i v0 = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(src +  0)), shuf);
        __m256i v1 = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(src + 32)), shuf);
        __m256i v2 = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(src + 64)), shuf);
        __m256i v3 = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(src + 96)), shuf);
        _mm256_store_si256(
            (__m256i*)(dst +  0), _mm256_permute4x64_epi64(_mm256_unpacklo_epi64(v0, v1), 0xD8));
        _mm256_store_si256(
            (__m256i*)(dst + 32), _mm256_permute4x64_epi64(_mm256_unpacklo_epi64(v2, v3), 0xD8));
        _mm256_store_si256(
            (__m256i*)(dst + 64), _mm256_permute4x64_epi64(_mm256_unpackhi_epi64(v0, v1), 0xD8));
        _mm256_store_si256(
            (__m256i*)(dst + 96), _mm256_permute4x64_epi64(_mm256_unpackhi_epi64(v2, v3), 0xD8));
    }

    HAPLA_TARGET_AVX2
    static void hapla_pack_panel_avx2(
        const uint8_t* __restrict__ Z_blk,
        const int* __restrict__ src_w,
        int total_w,
        Py_ssize_t N,
        int p,
        uint8_t* __restrict__ dst_panel
    ) {
        Py_ssize_t i0 = (Py_ssize_t)p * 64;
        int ni = (N - i0 < 64) ? (int)(N - i0) : 64;
        Py_ssize_t stride = 2 * N;
        if (ni == 64) {
            for (int w = 0; w < total_w; w++) {
                hapla_deinterleave64_avx2(
                    Z_blk + (Py_ssize_t)src_w[w] * stride + 2 * i0,
                    dst_panel + (size_t)w * 128u
                );
            }
        } else {
            for (int w = 0; w < total_w; w++) {
                const uint8_t* __restrict__ zp = Z_blk + (Py_ssize_t)src_w[w] * stride + 2 * i0;
                uint8_t* __restrict__ dp = dst_panel + (size_t)w * 128u;
                for (int r = 0; r < ni; r++) {
                    dp[r] = zp[2 * r];
                    dp[64 + r] = zp[2 * r + 1];
                }
                memset(dp + ni, 255, (size_t)(64 - ni));
                memset(dp + 64 + ni, 255, (size_t)(64 - ni));
            }
        }
    }

    HAPLA_TARGET_AVX2_INL
    static inline void hapla_add_u8x32_u32_avx2(uint32_t* __restrict__ dst, __m256i v) {
        __m128i lo = _mm256_castsi256_si128(v);
        __m128i hi = _mm256_extracti128_si256(v, 1);
        _mm256_storeu_si256(
            (__m256i*)(dst +  0),
            _mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(dst +  0)), _mm256_cvtepu8_epi32(lo)));
        _mm256_storeu_si256(
            (__m256i*)(dst +  8),
            _mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(dst +  8)), _mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8))));
        _mm256_storeu_si256(
            (__m256i*)(dst + 16),
            _mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(dst + 16)), _mm256_cvtepu8_epi32(hi)));
        _mm256_storeu_si256(
            (__m256i*)(dst + 24),
            _mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(dst + 24)), _mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8))));
    }

    HAPLA_TARGET_AVX2_INL
    static inline void hapla_add_u8x32_f64_avx2(
        double* __restrict__ dst,
        __m256i v,
        __m256d vinv
    ) {
        __m128i lo = _mm256_castsi256_si128(v);
        __m128i hi = _mm256_extracti128_si256(v, 1);
        __m256i q0 = _mm256_cvtepu8_epi32(lo);
        __m256i q1 = _mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8));
        __m256i q2 = _mm256_cvtepu8_epi32(hi);
        __m256i q3 = _mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8));
        _mm256_storeu_pd(dst +  0, _mm256_add_pd(_mm256_loadu_pd(dst +  0), _mm256_mul_pd(_mm256_cvtepi32_pd(_mm256_castsi256_si128(q0)), vinv)));
        _mm256_storeu_pd(dst +  4, _mm256_add_pd(_mm256_loadu_pd(dst +  4), _mm256_mul_pd(_mm256_cvtepi32_pd(_mm256_extracti128_si256(q0, 1)), vinv)));
        _mm256_storeu_pd(dst +  8, _mm256_add_pd(_mm256_loadu_pd(dst +  8), _mm256_mul_pd(_mm256_cvtepi32_pd(_mm256_castsi256_si128(q1)), vinv)));
        _mm256_storeu_pd(dst + 12, _mm256_add_pd(_mm256_loadu_pd(dst + 12), _mm256_mul_pd(_mm256_cvtepi32_pd(_mm256_extracti128_si256(q1, 1)), vinv)));
        _mm256_storeu_pd(dst + 16, _mm256_add_pd(_mm256_loadu_pd(dst + 16), _mm256_mul_pd(_mm256_cvtepi32_pd(_mm256_castsi256_si128(q2)), vinv)));
        _mm256_storeu_pd(dst + 20, _mm256_add_pd(_mm256_loadu_pd(dst + 20), _mm256_mul_pd(_mm256_cvtepi32_pd(_mm256_extracti128_si256(q2, 1)), vinv)));
        _mm256_storeu_pd(dst + 24, _mm256_add_pd(_mm256_loadu_pd(dst + 24), _mm256_mul_pd(_mm256_cvtepi32_pd(_mm256_castsi256_si128(q3)), vinv)));
        _mm256_storeu_pd(dst + 28, _mm256_add_pd(_mm256_loadu_pd(dst + 28), _mm256_mul_pd(_mm256_cvtepi32_pd(_mm256_extracti128_si256(q3, 1)), vinv)));
    }

    HAPLA_TARGET_AVX2
    static void hapla_gram_tile_avx2(
        const uint8_t* __restrict__ AB_i,
        const uint8_t* __restrict__ AB_j,
        int n_groups,
        const int* __restrict__ group_off,
        const int* __restrict__ group_K,
        const int* __restrict__ group_miss,
        int ni,
        int nj,
        double tile[64][64],
        uint32_t acc32[64][64]
    ) {
        const __m256i v255 = _mm256_set1_epi8((char)255);
        int ni4 = (ni + 3) & ~3;
        memset(tile, 0, (size_t)ni4 * 64u * sizeof(double));
        for (int g = 0; g < n_groups; g++) {
            int w0 = group_off[g];
            int w1 = group_off[g + 1];
            int is_m = group_miss[g];
            double invK = 1.0 / (double)group_K[g];
            __m256d vinv = _mm256_set1_pd(invK);
            int direct = (w1 - w0 <= 63);
            if (!direct) {
                memset(acc32, 0, (size_t)ni4 * 64u * sizeof(uint32_t));
            }
            for (int ws = w0; ws < w1; ws += 63) {
                int we = (ws + 63 < w1) ? (ws + 63) : w1;
                if (is_m <= 1) {
                    for (int r = 0; r < ni; r += 4) {
                        __m256i a00 = _mm256_setzero_si256(), a01 = _mm256_setzero_si256();
                        __m256i a10 = _mm256_setzero_si256(), a11 = _mm256_setzero_si256();
                        __m256i a20 = _mm256_setzero_si256(), a21 = _mm256_setzero_si256();
                        __m256i a30 = _mm256_setzero_si256(), a31 = _mm256_setzero_si256();
                        const uint8_t* pi = AB_i + (size_t)ws * 128u + r;
                        const uint8_t* pj = AB_j + (size_t)ws * 128u;
                        if (is_m == 0) {
                            for (int w = ws; w < we; w++, pi += 128, pj += 128) {
                                __m256i aj0 = _mm256_load_si256((const __m256i*)(pj +  0));
                                __m256i aj1 = _mm256_load_si256((const __m256i*)(pj + 32));
                                __m256i bj0 = _mm256_load_si256((const __m256i*)(pj + 64));
                                __m256i bj1 = _mm256_load_si256((const __m256i*)(pj + 96));
                                __m256i ai, bi;
                                ai = _mm256_set1_epi8((char)pi[0]); bi = _mm256_set1_epi8((char)pi[64]);
                                a00 = _mm256_sub_epi8(_mm256_sub_epi8(a00, _mm256_cmpeq_epi8(ai, aj0)), _mm256_cmpeq_epi8(ai, bj0));
                                a00 = _mm256_sub_epi8(_mm256_sub_epi8(a00, _mm256_cmpeq_epi8(bi, aj0)), _mm256_cmpeq_epi8(bi, bj0));
                                a01 = _mm256_sub_epi8(_mm256_sub_epi8(a01, _mm256_cmpeq_epi8(ai, aj1)), _mm256_cmpeq_epi8(ai, bj1));
                                a01 = _mm256_sub_epi8(_mm256_sub_epi8(a01, _mm256_cmpeq_epi8(bi, aj1)), _mm256_cmpeq_epi8(bi, bj1));
                                ai = _mm256_set1_epi8((char)pi[1]); bi = _mm256_set1_epi8((char)pi[65]);
                                a10 = _mm256_sub_epi8(_mm256_sub_epi8(a10, _mm256_cmpeq_epi8(ai, aj0)), _mm256_cmpeq_epi8(ai, bj0));
                                a10 = _mm256_sub_epi8(_mm256_sub_epi8(a10, _mm256_cmpeq_epi8(bi, aj0)), _mm256_cmpeq_epi8(bi, bj0));
                                a11 = _mm256_sub_epi8(_mm256_sub_epi8(a11, _mm256_cmpeq_epi8(ai, aj1)), _mm256_cmpeq_epi8(ai, bj1));
                                a11 = _mm256_sub_epi8(_mm256_sub_epi8(a11, _mm256_cmpeq_epi8(bi, aj1)), _mm256_cmpeq_epi8(bi, bj1));
                                ai = _mm256_set1_epi8((char)pi[2]); bi = _mm256_set1_epi8((char)pi[66]);
                                a20 = _mm256_sub_epi8(_mm256_sub_epi8(a20, _mm256_cmpeq_epi8(ai, aj0)), _mm256_cmpeq_epi8(ai, bj0));
                                a20 = _mm256_sub_epi8(_mm256_sub_epi8(a20, _mm256_cmpeq_epi8(bi, aj0)), _mm256_cmpeq_epi8(bi, bj0));
                                a21 = _mm256_sub_epi8(_mm256_sub_epi8(a21, _mm256_cmpeq_epi8(ai, aj1)), _mm256_cmpeq_epi8(ai, bj1));
                                a21 = _mm256_sub_epi8(_mm256_sub_epi8(a21, _mm256_cmpeq_epi8(bi, aj1)), _mm256_cmpeq_epi8(bi, bj1));
                                ai = _mm256_set1_epi8((char)pi[3]); bi = _mm256_set1_epi8((char)pi[67]);
                                a30 = _mm256_sub_epi8(_mm256_sub_epi8(a30, _mm256_cmpeq_epi8(ai, aj0)), _mm256_cmpeq_epi8(ai, bj0));
                                a30 = _mm256_sub_epi8(_mm256_sub_epi8(a30, _mm256_cmpeq_epi8(bi, aj0)), _mm256_cmpeq_epi8(bi, bj0));
                                a31 = _mm256_sub_epi8(_mm256_sub_epi8(a31, _mm256_cmpeq_epi8(ai, aj1)), _mm256_cmpeq_epi8(ai, bj1));
                                a31 = _mm256_sub_epi8(_mm256_sub_epi8(a31, _mm256_cmpeq_epi8(bi, aj1)), _mm256_cmpeq_epi8(bi, bj1));
                            }
                        } else {
                            for (int w = ws; w < we; w++, pi += 128, pj += 128) {
                                __m256i aj0 = _mm256_load_si256((const __m256i*)(pj +  0));
                                __m256i aj1 = _mm256_load_si256((const __m256i*)(pj + 32));
                                __m256i bj0 = _mm256_load_si256((const __m256i*)(pj + 64));
                                __m256i bj1 = _mm256_load_si256((const __m256i*)(pj + 96));
                                __m256i ai, bi;
                                uint8_t ra, rb;
                                #define HAPLA_G256_R(A0, A1, IDX) \
                                    ra = pi[IDX]; ra -= (uint8_t)(ra == 255u); \
                                    rb = pi[64 + (IDX)]; rb -= (uint8_t)(rb == 255u); \
                                    ai = _mm256_set1_epi8((char)ra); bi = _mm256_set1_epi8((char)rb); \
                                    A0 = _mm256_sub_epi8(_mm256_sub_epi8(A0, _mm256_cmpeq_epi8(ai, aj0)), _mm256_cmpeq_epi8(ai, bj0)); \
                                    A0 = _mm256_sub_epi8(_mm256_sub_epi8(A0, _mm256_cmpeq_epi8(bi, aj0)), _mm256_cmpeq_epi8(bi, bj0)); \
                                    A1 = _mm256_sub_epi8(_mm256_sub_epi8(A1, _mm256_cmpeq_epi8(ai, aj1)), _mm256_cmpeq_epi8(ai, bj1)); \
                                    A1 = _mm256_sub_epi8(_mm256_sub_epi8(A1, _mm256_cmpeq_epi8(bi, aj1)), _mm256_cmpeq_epi8(bi, bj1))
                                HAPLA_G256_R(a00, a01, 0); HAPLA_G256_R(a10, a11, 1);
                                HAPLA_G256_R(a20, a21, 2); HAPLA_G256_R(a30, a31, 3);
                                #undef HAPLA_G256_R
                            }
                        }
                        if (direct) {
                            hapla_add_u8x32_f64_avx2(tile[r + 0] +  0, a00, vinv);
                            hapla_add_u8x32_f64_avx2(tile[r + 0] + 32, a01, vinv);
                            hapla_add_u8x32_f64_avx2(tile[r + 1] +  0, a10, vinv);
                            hapla_add_u8x32_f64_avx2(tile[r + 1] + 32, a11, vinv);
                            hapla_add_u8x32_f64_avx2(tile[r + 2] +  0, a20, vinv);
                            hapla_add_u8x32_f64_avx2(tile[r + 2] + 32, a21, vinv);
                            hapla_add_u8x32_f64_avx2(tile[r + 3] +  0, a30, vinv);
                            hapla_add_u8x32_f64_avx2(tile[r + 3] + 32, a31, vinv);
                        } else {
                            hapla_add_u8x32_u32_avx2(acc32[r + 0] +  0, a00);
                            hapla_add_u8x32_u32_avx2(acc32[r + 0] + 32, a01);
                            hapla_add_u8x32_u32_avx2(acc32[r + 1] +  0, a10);
                            hapla_add_u8x32_u32_avx2(acc32[r + 1] + 32, a11);
                            hapla_add_u8x32_u32_avx2(acc32[r + 2] +  0, a20);
                            hapla_add_u8x32_u32_avx2(acc32[r + 2] + 32, a21);
                            hapla_add_u8x32_u32_avx2(acc32[r + 3] +  0, a30);
                            hapla_add_u8x32_u32_avx2(acc32[r + 3] + 32, a31);
                        }
                    }
                } else {
                    for (int r = 0; r < ni; r += 4) {
                        for (int c = 0; c < nj; c += 32) {
                            __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
                            __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
                            const uint8_t* pi = AB_i + (size_t)ws * 128u + r;
                            const uint8_t* pj = AB_j + (size_t)ws * 128u + c;
                            for (int w = ws; w < we; w++, pi += 128, pj += 128) {
                                __m256i aj = _mm256_load_si256((const __m256i*)pj);
                                __m256i bj = _mm256_load_si256((const __m256i*)(pj + 64));
                                __m256i maj = _mm256_cmpeq_epi8(aj, v255);
                                __m256i mbj = _mm256_cmpeq_epi8(bj, v255);
                                __m256i ai, bi;
                                ai = _mm256_set1_epi8((char)pi[0]); bi = _mm256_set1_epi8((char)pi[64]);
                                a0 = _mm256_sub_epi8(a0, _mm256_andnot_si256(maj, _mm256_cmpeq_epi8(ai, aj)));
                                a0 = _mm256_sub_epi8(a0, _mm256_andnot_si256(mbj, _mm256_cmpeq_epi8(ai, bj)));
                                a0 = _mm256_sub_epi8(a0, _mm256_andnot_si256(maj, _mm256_cmpeq_epi8(bi, aj)));
                                a0 = _mm256_sub_epi8(a0, _mm256_andnot_si256(mbj, _mm256_cmpeq_epi8(bi, bj)));
                                ai = _mm256_set1_epi8((char)pi[1]); bi = _mm256_set1_epi8((char)pi[65]);
                                a1 = _mm256_sub_epi8(a1, _mm256_andnot_si256(maj, _mm256_cmpeq_epi8(ai, aj)));
                                a1 = _mm256_sub_epi8(a1, _mm256_andnot_si256(mbj, _mm256_cmpeq_epi8(ai, bj)));
                                a1 = _mm256_sub_epi8(a1, _mm256_andnot_si256(maj, _mm256_cmpeq_epi8(bi, aj)));
                                a1 = _mm256_sub_epi8(a1, _mm256_andnot_si256(mbj, _mm256_cmpeq_epi8(bi, bj)));
                                ai = _mm256_set1_epi8((char)pi[2]); bi = _mm256_set1_epi8((char)pi[66]);
                                a2 = _mm256_sub_epi8(a2, _mm256_andnot_si256(maj, _mm256_cmpeq_epi8(ai, aj)));
                                a2 = _mm256_sub_epi8(a2, _mm256_andnot_si256(mbj, _mm256_cmpeq_epi8(ai, bj)));
                                a2 = _mm256_sub_epi8(a2, _mm256_andnot_si256(maj, _mm256_cmpeq_epi8(bi, aj)));
                                a2 = _mm256_sub_epi8(a2, _mm256_andnot_si256(mbj, _mm256_cmpeq_epi8(bi, bj)));
                                ai = _mm256_set1_epi8((char)pi[3]); bi = _mm256_set1_epi8((char)pi[67]);
                                a3 = _mm256_sub_epi8(a3, _mm256_andnot_si256(maj, _mm256_cmpeq_epi8(ai, aj)));
                                a3 = _mm256_sub_epi8(a3, _mm256_andnot_si256(mbj, _mm256_cmpeq_epi8(ai, bj)));
                                a3 = _mm256_sub_epi8(a3, _mm256_andnot_si256(maj, _mm256_cmpeq_epi8(bi, aj)));
                                a3 = _mm256_sub_epi8(a3, _mm256_andnot_si256(mbj, _mm256_cmpeq_epi8(bi, bj)));
                            }
                            if (direct) {
                                hapla_add_u8x32_f64_avx2(tile[r + 0] + c, a0, vinv);
                                hapla_add_u8x32_f64_avx2(tile[r + 1] + c, a1, vinv);
                                hapla_add_u8x32_f64_avx2(tile[r + 2] + c, a2, vinv);
                                hapla_add_u8x32_f64_avx2(tile[r + 3] + c, a3, vinv);
                            } else {
                                hapla_add_u8x32_u32_avx2(acc32[r + 0] + c, a0);
                                hapla_add_u8x32_u32_avx2(acc32[r + 1] + c, a1);
                                hapla_add_u8x32_u32_avx2(acc32[r + 2] + c, a2);
                                hapla_add_u8x32_u32_avx2(acc32[r + 3] + c, a3);
                            }
                        }
                    }
                }
            }
            if (!direct) {
                for (int r = 0; r < ni; r++) {
                    const uint32_t* ar = acc32[r];
                    double* tr = tile[r];
                    for (int c = 0; c < nj; c += 8) {
                        __m256i q = _mm256_loadu_si256((const __m256i*)(ar + c));
                        _mm256_storeu_pd(
                            tr + c + 0,
                            _mm256_add_pd(_mm256_loadu_pd(tr + c + 0),
                                _mm256_mul_pd(_mm256_cvtepi32_pd(_mm256_castsi256_si128(q)), vinv)));
                        _mm256_storeu_pd(
                            tr + c + 4,
                            _mm256_add_pd(_mm256_loadu_pd(tr + c + 4),
                                _mm256_mul_pd(_mm256_cvtepi32_pd(_mm256_extracti128_si256(q, 1)), vinv)));
                    }
                }
            }
        }
    }
    #endif

    #if HAPLA_NEON
    static inline void hapla_add_u8x16_f64_neon(double* __restrict__ dst, uint8x16_t v, double invK) {
        float64x2_t vinv = vdupq_n_f64(invK);
        uint16x8_t lo16 = vmovl_u8(vget_low_u8(v));
        uint16x8_t hi16 = vmovl_u8(vget_high_u8(v));
        uint32x4_t q0 = vmovl_u16(vget_low_u16(lo16));
        uint32x4_t q1 = vmovl_u16(vget_high_u16(lo16));
        uint32x4_t q2 = vmovl_u16(vget_low_u16(hi16));
        uint32x4_t q3 = vmovl_u16(vget_high_u16(hi16));
        vst1q_f64(dst +  0, vfmaq_f64(vld1q_f64(dst +  0), vcvtq_f64_u64(vmovl_u32(vget_low_u32(q0))), vinv));
        vst1q_f64(dst +  2, vfmaq_f64(vld1q_f64(dst +  2), vcvtq_f64_u64(vmovl_u32(vget_high_u32(q0))), vinv));
        vst1q_f64(dst +  4, vfmaq_f64(vld1q_f64(dst +  4), vcvtq_f64_u64(vmovl_u32(vget_low_u32(q1))), vinv));
        vst1q_f64(dst +  6, vfmaq_f64(vld1q_f64(dst +  6), vcvtq_f64_u64(vmovl_u32(vget_high_u32(q1))), vinv));
        vst1q_f64(dst +  8, vfmaq_f64(vld1q_f64(dst +  8), vcvtq_f64_u64(vmovl_u32(vget_low_u32(q2))), vinv));
        vst1q_f64(dst + 10, vfmaq_f64(vld1q_f64(dst + 10), vcvtq_f64_u64(vmovl_u32(vget_high_u32(q2))), vinv));
        vst1q_f64(dst + 12, vfmaq_f64(vld1q_f64(dst + 12), vcvtq_f64_u64(vmovl_u32(vget_low_u32(q3))), vinv));
        vst1q_f64(dst + 14, vfmaq_f64(vld1q_f64(dst + 14), vcvtq_f64_u64(vmovl_u32(vget_high_u32(q3))), vinv));
    }

    static inline void hapla_add_u8x16_u32_neon(uint32_t* __restrict__ dst, uint8x16_t v) {
        uint16x8_t lo16 = vmovl_u8(vget_low_u8(v));
        uint16x8_t hi16 = vmovl_u8(vget_high_u8(v));
        vst1q_u32(dst +  0, vaddq_u32(vld1q_u32(dst +  0), vmovl_u16(vget_low_u16(lo16))));
        vst1q_u32(dst +  4, vaddq_u32(vld1q_u32(dst +  4), vmovl_u16(vget_high_u16(lo16))));
        vst1q_u32(dst +  8, vaddq_u32(vld1q_u32(dst +  8), vmovl_u16(vget_low_u16(hi16))));
        vst1q_u32(dst + 12, vaddq_u32(vld1q_u32(dst + 12), vmovl_u16(vget_high_u16(hi16))));
    }

    static void hapla_gram_tile_neon(
        const uint8_t* __restrict__ AB_i,
        const uint8_t* __restrict__ AB_j,
        int n_groups,
        const int* __restrict__ group_off,
        const int* __restrict__ group_K,
        const int* __restrict__ group_miss,
        int ni,
        int nj,
        double tile[64][64],
        uint32_t acc32[64][64]
    ) {
        const uint8x16_t v255 = vdupq_n_u8(255);
        const uint8x8_t v255_8 = vdup_n_u8(255);
        int ni4 = (ni + 3) & ~3;
        memset(tile, 0, (size_t)ni4 * 64u * sizeof(double));
        for (int g = 0; g < n_groups; g++) {
            int w0 = group_off[g];
            int w1 = group_off[g + 1];
            int is_m = group_miss[g];
            double invK = 1.0 / (double)group_K[g];
            int direct = (w1 - w0 <= 63);
            if (!direct) {
                memset(acc32, 0, (size_t)ni4 * 64u * sizeof(uint32_t));
            }
            for (int ws = w0; ws < w1; ws += 63) {
                int we = (ws + 63 < w1) ? (ws + 63) : w1;
                if (is_m <= 1) {
                    for (int r = 0; r < ni; r += 4) {
                        uint8x16_t a00 = vdupq_n_u8(0), a01 = vdupq_n_u8(0), a02 = vdupq_n_u8(0), a03 = vdupq_n_u8(0);
                        uint8x16_t a10 = vdupq_n_u8(0), a11 = vdupq_n_u8(0), a12 = vdupq_n_u8(0), a13 = vdupq_n_u8(0);
                        uint8x16_t a20 = vdupq_n_u8(0), a21 = vdupq_n_u8(0), a22 = vdupq_n_u8(0), a23 = vdupq_n_u8(0);
                        uint8x16_t a30 = vdupq_n_u8(0), a31 = vdupq_n_u8(0), a32 = vdupq_n_u8(0), a33 = vdupq_n_u8(0);
                        const uint8_t* pi = AB_i + (size_t)ws * 128u + r;
                        const uint8_t* pj = AB_j + (size_t)ws * 128u;
                        #define HAPLA_NEON_GRAM_BODY                                            \
                            uint8x16_t vai0 = vdupq_lane_u8(va4, 0), vbi0 = vdupq_lane_u8(vb4, 0); \
                            uint8x16_t vai1 = vdupq_lane_u8(va4, 1), vbi1 = vdupq_lane_u8(vb4, 1); \
                            uint8x16_t vai2 = vdupq_lane_u8(va4, 2), vbi2 = vdupq_lane_u8(vb4, 2); \
                            uint8x16_t vai3 = vdupq_lane_u8(va4, 3), vbi3 = vdupq_lane_u8(vb4, 3); \
                            uint8x16_t vaj, vbj;                                                \
                            vaj = vld1q_u8(pj +  0); vbj = vld1q_u8(pj + 64);                   \
                            a00 = vsubq_u8(vsubq_u8(a00, vceqq_u8(vai0, vaj)), vceqq_u8(vai0, vbj)); \
                            a00 = vsubq_u8(vsubq_u8(a00, vceqq_u8(vbi0, vaj)), vceqq_u8(vbi0, vbj)); \
                            a10 = vsubq_u8(vsubq_u8(a10, vceqq_u8(vai1, vaj)), vceqq_u8(vai1, vbj)); \
                            a10 = vsubq_u8(vsubq_u8(a10, vceqq_u8(vbi1, vaj)), vceqq_u8(vbi1, vbj)); \
                            a20 = vsubq_u8(vsubq_u8(a20, vceqq_u8(vai2, vaj)), vceqq_u8(vai2, vbj)); \
                            a20 = vsubq_u8(vsubq_u8(a20, vceqq_u8(vbi2, vaj)), vceqq_u8(vbi2, vbj)); \
                            a30 = vsubq_u8(vsubq_u8(a30, vceqq_u8(vai3, vaj)), vceqq_u8(vai3, vbj)); \
                            a30 = vsubq_u8(vsubq_u8(a30, vceqq_u8(vbi3, vaj)), vceqq_u8(vbi3, vbj)); \
                            vaj = vld1q_u8(pj + 16); vbj = vld1q_u8(pj + 80);                   \
                            a01 = vsubq_u8(vsubq_u8(a01, vceqq_u8(vai0, vaj)), vceqq_u8(vai0, vbj)); \
                            a01 = vsubq_u8(vsubq_u8(a01, vceqq_u8(vbi0, vaj)), vceqq_u8(vbi0, vbj)); \
                            a11 = vsubq_u8(vsubq_u8(a11, vceqq_u8(vai1, vaj)), vceqq_u8(vai1, vbj)); \
                            a11 = vsubq_u8(vsubq_u8(a11, vceqq_u8(vbi1, vaj)), vceqq_u8(vbi1, vbj)); \
                            a21 = vsubq_u8(vsubq_u8(a21, vceqq_u8(vai2, vaj)), vceqq_u8(vai2, vbj)); \
                            a21 = vsubq_u8(vsubq_u8(a21, vceqq_u8(vbi2, vaj)), vceqq_u8(vbi2, vbj)); \
                            a31 = vsubq_u8(vsubq_u8(a31, vceqq_u8(vai3, vaj)), vceqq_u8(vai3, vbj)); \
                            a31 = vsubq_u8(vsubq_u8(a31, vceqq_u8(vbi3, vaj)), vceqq_u8(vbi3, vbj)); \
                            vaj = vld1q_u8(pj + 32); vbj = vld1q_u8(pj + 96);                   \
                            a02 = vsubq_u8(vsubq_u8(a02, vceqq_u8(vai0, vaj)), vceqq_u8(vai0, vbj)); \
                            a02 = vsubq_u8(vsubq_u8(a02, vceqq_u8(vbi0, vaj)), vceqq_u8(vbi0, vbj)); \
                            a12 = vsubq_u8(vsubq_u8(a12, vceqq_u8(vai1, vaj)), vceqq_u8(vai1, vbj)); \
                            a12 = vsubq_u8(vsubq_u8(a12, vceqq_u8(vbi1, vaj)), vceqq_u8(vbi1, vbj)); \
                            a22 = vsubq_u8(vsubq_u8(a22, vceqq_u8(vai2, vaj)), vceqq_u8(vai2, vbj)); \
                            a22 = vsubq_u8(vsubq_u8(a22, vceqq_u8(vbi2, vaj)), vceqq_u8(vbi2, vbj)); \
                            a32 = vsubq_u8(vsubq_u8(a32, vceqq_u8(vai3, vaj)), vceqq_u8(vai3, vbj)); \
                            a32 = vsubq_u8(vsubq_u8(a32, vceqq_u8(vbi3, vaj)), vceqq_u8(vbi3, vbj)); \
                            vaj = vld1q_u8(pj + 48); vbj = vld1q_u8(pj + 112);                  \
                            a03 = vsubq_u8(vsubq_u8(a03, vceqq_u8(vai0, vaj)), vceqq_u8(vai0, vbj)); \
                            a03 = vsubq_u8(vsubq_u8(a03, vceqq_u8(vbi0, vaj)), vceqq_u8(vbi0, vbj)); \
                            a13 = vsubq_u8(vsubq_u8(a13, vceqq_u8(vai1, vaj)), vceqq_u8(vai1, vbj)); \
                            a13 = vsubq_u8(vsubq_u8(a13, vceqq_u8(vbi1, vaj)), vceqq_u8(vbi1, vbj)); \
                            a23 = vsubq_u8(vsubq_u8(a23, vceqq_u8(vai2, vaj)), vceqq_u8(vai2, vbj)); \
                            a23 = vsubq_u8(vsubq_u8(a23, vceqq_u8(vbi2, vaj)), vceqq_u8(vbi2, vbj)); \
                            a33 = vsubq_u8(vsubq_u8(a33, vceqq_u8(vai3, vaj)), vceqq_u8(vai3, vbj)); \
                            a33 = vsubq_u8(vsubq_u8(a33, vceqq_u8(vbi3, vaj)), vceqq_u8(vbi3, vbj))
                        if (is_m == 0) {
                            for (int w = ws; w < we; w++, pi += 128, pj += 128) {
                                uint32_t ra4, rb4;
                                memcpy(&ra4, pi, 4);
                                memcpy(&rb4, pi + 64, 4);
                                uint8x8_t va4 = vreinterpret_u8_u32(vdup_n_u32(ra4));
                                uint8x8_t vb4 = vreinterpret_u8_u32(vdup_n_u32(rb4));
                                HAPLA_NEON_GRAM_BODY;
                            }
                        } else {
                            for (int w = ws; w < we; w++, pi += 128, pj += 128) {
                                uint32_t ra4, rb4;
                                memcpy(&ra4, pi, 4);
                                memcpy(&rb4, pi + 64, 4);
                                uint8x8_t va4 = vreinterpret_u8_u32(vdup_n_u32(ra4));
                                uint8x8_t vb4 = vreinterpret_u8_u32(vdup_n_u32(rb4));
                                va4 = vadd_u8(va4, vceq_u8(va4, v255_8));
                                vb4 = vadd_u8(vb4, vceq_u8(vb4, v255_8));
                                HAPLA_NEON_GRAM_BODY;
                            }
                        }
                        #undef HAPLA_NEON_GRAM_BODY
                        if (direct) {
                            hapla_add_u8x16_f64_neon(tile[r + 0] +  0, a00, invK);
                            hapla_add_u8x16_f64_neon(tile[r + 0] + 16, a01, invK);
                            hapla_add_u8x16_f64_neon(tile[r + 0] + 32, a02, invK);
                            hapla_add_u8x16_f64_neon(tile[r + 0] + 48, a03, invK);
                            hapla_add_u8x16_f64_neon(tile[r + 1] +  0, a10, invK);
                            hapla_add_u8x16_f64_neon(tile[r + 1] + 16, a11, invK);
                            hapla_add_u8x16_f64_neon(tile[r + 1] + 32, a12, invK);
                            hapla_add_u8x16_f64_neon(tile[r + 1] + 48, a13, invK);
                            hapla_add_u8x16_f64_neon(tile[r + 2] +  0, a20, invK);
                            hapla_add_u8x16_f64_neon(tile[r + 2] + 16, a21, invK);
                            hapla_add_u8x16_f64_neon(tile[r + 2] + 32, a22, invK);
                            hapla_add_u8x16_f64_neon(tile[r + 2] + 48, a23, invK);
                            hapla_add_u8x16_f64_neon(tile[r + 3] +  0, a30, invK);
                            hapla_add_u8x16_f64_neon(tile[r + 3] + 16, a31, invK);
                            hapla_add_u8x16_f64_neon(tile[r + 3] + 32, a32, invK);
                            hapla_add_u8x16_f64_neon(tile[r + 3] + 48, a33, invK);
                        } else {
                            hapla_add_u8x16_u32_neon(acc32[r + 0] +  0, a00);
                            hapla_add_u8x16_u32_neon(acc32[r + 0] + 16, a01);
                            hapla_add_u8x16_u32_neon(acc32[r + 0] + 32, a02);
                            hapla_add_u8x16_u32_neon(acc32[r + 0] + 48, a03);
                            hapla_add_u8x16_u32_neon(acc32[r + 1] +  0, a10);
                            hapla_add_u8x16_u32_neon(acc32[r + 1] + 16, a11);
                            hapla_add_u8x16_u32_neon(acc32[r + 1] + 32, a12);
                            hapla_add_u8x16_u32_neon(acc32[r + 1] + 48, a13);
                            hapla_add_u8x16_u32_neon(acc32[r + 2] +  0, a20);
                            hapla_add_u8x16_u32_neon(acc32[r + 2] + 16, a21);
                            hapla_add_u8x16_u32_neon(acc32[r + 2] + 32, a22);
                            hapla_add_u8x16_u32_neon(acc32[r + 2] + 48, a23);
                            hapla_add_u8x16_u32_neon(acc32[r + 3] +  0, a30);
                            hapla_add_u8x16_u32_neon(acc32[r + 3] + 16, a31);
                            hapla_add_u8x16_u32_neon(acc32[r + 3] + 32, a32);
                            hapla_add_u8x16_u32_neon(acc32[r + 3] + 48, a33);
                        }
                    }
                } else {
                    for (int r = 0; r < ni; r += 4) {
                        for (int c = 0; c < nj; c += 16) {
                            uint8x16_t a0 = vdupq_n_u8(0), a1 = vdupq_n_u8(0);
                            uint8x16_t a2 = vdupq_n_u8(0), a3 = vdupq_n_u8(0);
                            const uint8_t* pi = AB_i + (size_t)ws * 128u + r;
                            const uint8_t* pj = AB_j + (size_t)ws * 128u + c;
                            for (int w = ws; w < we; w++, pi += 128, pj += 128) {
                                uint32_t ra4, rb4;
                                memcpy(&ra4, pi, 4);
                                memcpy(&rb4, pi + 64, 4);
                                uint8x8_t va4 = vreinterpret_u8_u32(vdup_n_u32(ra4));
                                uint8x8_t vb4 = vreinterpret_u8_u32(vdup_n_u32(rb4));
                                uint8x16_t vaj = vld1q_u8(pj);
                                uint8x16_t vbj = vld1q_u8(pj + 64);
                                uint8x16_t maj = vmvnq_u8(vceqq_u8(vaj, v255));
                                uint8x16_t mbj = vmvnq_u8(vceqq_u8(vbj, v255));
                                uint8x16_t vai, vbi;
                                vai = vdupq_lane_u8(va4, 0); vbi = vdupq_lane_u8(vb4, 0);
                                a0 = vsubq_u8(a0, vandq_u8(vceqq_u8(vai, vaj), maj));
                                a0 = vsubq_u8(a0, vandq_u8(vceqq_u8(vai, vbj), mbj));
                                a0 = vsubq_u8(a0, vandq_u8(vceqq_u8(vbi, vaj), maj));
                                a0 = vsubq_u8(a0, vandq_u8(vceqq_u8(vbi, vbj), mbj));
                                vai = vdupq_lane_u8(va4, 1); vbi = vdupq_lane_u8(vb4, 1);
                                a1 = vsubq_u8(a1, vandq_u8(vceqq_u8(vai, vaj), maj));
                                a1 = vsubq_u8(a1, vandq_u8(vceqq_u8(vai, vbj), mbj));
                                a1 = vsubq_u8(a1, vandq_u8(vceqq_u8(vbi, vaj), maj));
                                a1 = vsubq_u8(a1, vandq_u8(vceqq_u8(vbi, vbj), mbj));
                                vai = vdupq_lane_u8(va4, 2); vbi = vdupq_lane_u8(vb4, 2);
                                a2 = vsubq_u8(a2, vandq_u8(vceqq_u8(vai, vaj), maj));
                                a2 = vsubq_u8(a2, vandq_u8(vceqq_u8(vai, vbj), mbj));
                                a2 = vsubq_u8(a2, vandq_u8(vceqq_u8(vbi, vaj), maj));
                                a2 = vsubq_u8(a2, vandq_u8(vceqq_u8(vbi, vbj), mbj));
                                vai = vdupq_lane_u8(va4, 3); vbi = vdupq_lane_u8(vb4, 3);
                                a3 = vsubq_u8(a3, vandq_u8(vceqq_u8(vai, vaj), maj));
                                a3 = vsubq_u8(a3, vandq_u8(vceqq_u8(vai, vbj), mbj));
                                a3 = vsubq_u8(a3, vandq_u8(vceqq_u8(vbi, vaj), maj));
                                a3 = vsubq_u8(a3, vandq_u8(vceqq_u8(vbi, vbj), mbj));
                            }
                            if (direct) {
                                hapla_add_u8x16_f64_neon(tile[r + 0] + c, a0, invK);
                                hapla_add_u8x16_f64_neon(tile[r + 1] + c, a1, invK);
                                hapla_add_u8x16_f64_neon(tile[r + 2] + c, a2, invK);
                                hapla_add_u8x16_f64_neon(tile[r + 3] + c, a3, invK);
                            } else {
                                hapla_add_u8x16_u32_neon(acc32[r + 0] + c, a0);
                                hapla_add_u8x16_u32_neon(acc32[r + 1] + c, a1);
                                hapla_add_u8x16_u32_neon(acc32[r + 2] + c, a2);
                                hapla_add_u8x16_u32_neon(acc32[r + 3] + c, a3);
                            }
                        }
                    }
                }
            }
            if (!direct) {
                float64x2_t vinv = vdupq_n_f64(invK);
                for (int r = 0; r < ni; r++) {
                    const uint32_t* ar = acc32[r];
                    double* tr = tile[r];
                    int c = 0;
                    for (; c + 4 <= nj; c += 4) {
                        uint32x4_t q = vld1q_u32(ar + c);
                        vst1q_f64(tr + c + 0, vfmaq_f64(vld1q_f64(tr + c + 0), vcvtq_f64_u64(vmovl_u32(vget_low_u32(q))), vinv));
                        vst1q_f64(tr + c + 2, vfmaq_f64(vld1q_f64(tr + c + 2), vcvtq_f64_u64(vmovl_u32(vget_high_u32(q))), vinv));
                    }
                    for (; c < nj; c++) tr[c] += (double)ar[c] * invK;
                }
            }
        }
    }
    #elif HAPLA_SSE2
    static inline void hapla_add_u8x16_f64_sse2(double* __restrict__ dst, __m128i v, double invK) {
        uint8_t tmp[16];
        _mm_storeu_si128((__m128i*)tmp, v);
        for (int c = 0; c < 16; c++) dst[c] += (double)tmp[c] * invK;
    }

    static inline void hapla_add_u8x16_u32_sse2(uint32_t* __restrict__ dst, __m128i v) {
        uint8_t tmp[16];
        _mm_storeu_si128((__m128i*)tmp, v);
        for (int c = 0; c < 16; c++) dst[c] += (uint32_t)tmp[c];
    }

    static void hapla_gram_tile_sse2(
        const uint8_t* __restrict__ AB_i,
        const uint8_t* __restrict__ AB_j,
        int n_groups,
        const int* __restrict__ group_off,
        const int* __restrict__ group_K,
        const int* __restrict__ group_miss,
        int ni,
        int nj,
        double tile[64][64],
        uint32_t acc32[64][64]
    ) {
        const __m128i v255 = _mm_set1_epi8((char)255);
        int ni4 = (ni + 3) & ~3;
        memset(tile, 0, (size_t)ni4 * 64u * sizeof(double));
        for (int g = 0; g < n_groups; g++) {
            int w0 = group_off[g];
            int w1 = group_off[g + 1];
            int is_m = group_miss[g];
            double invK = 1.0 / (double)group_K[g];
            int direct = (w1 - w0 <= 63);
            if (!direct) {
                memset(acc32, 0, (size_t)ni4 * 64u * sizeof(uint32_t));
            }
            for (int ws = w0; ws < w1; ws += 63) {
                int we = (ws + 63 < w1) ? (ws + 63) : w1;
                for (int r = 0; r < ni; r += 4) {
                    for (int c = 0; c < nj; c += 16) {
                        __m128i a0 = _mm_setzero_si128(), a1 = _mm_setzero_si128();
                        __m128i a2 = _mm_setzero_si128(), a3 = _mm_setzero_si128();
                        const uint8_t* pi = AB_i + (size_t)ws * 128u + r;
                        const uint8_t* pj = AB_j + (size_t)ws * 128u + c;
                        if (is_m <= 1) {
                            for (int w = ws; w < we; w++, pi += 128, pj += 128) {
                                __m128i aj = _mm_load_si128((const __m128i*)pj);
                                __m128i bj = _mm_load_si128((const __m128i*)(pj + 64));
                                __m128i ai, bi;
                                uint8_t ra, rb;
                                #define HAPLA_G128_R(AK, IDX) \
                                    ra = pi[IDX]; rb = pi[64 + (IDX)]; \
                                    if (is_m) { ra -= (uint8_t)(ra == 255u); rb -= (uint8_t)(rb == 255u); } \
                                    ai = _mm_set1_epi8((char)ra); bi = _mm_set1_epi8((char)rb); \
                                    AK = _mm_sub_epi8(_mm_sub_epi8(AK, _mm_cmpeq_epi8(ai, aj)), _mm_cmpeq_epi8(ai, bj)); \
                                    AK = _mm_sub_epi8(_mm_sub_epi8(AK, _mm_cmpeq_epi8(bi, aj)), _mm_cmpeq_epi8(bi, bj))
                                HAPLA_G128_R(a0, 0); HAPLA_G128_R(a1, 1);
                                HAPLA_G128_R(a2, 2); HAPLA_G128_R(a3, 3);
                                #undef HAPLA_G128_R
                            }
                        } else {
                            for (int w = ws; w < we; w++, pi += 128, pj += 128) {
                                __m128i aj = _mm_load_si128((const __m128i*)pj);
                                __m128i bj = _mm_load_si128((const __m128i*)(pj + 64));
                                __m128i maj = _mm_cmpeq_epi8(aj, v255);
                                __m128i mbj = _mm_cmpeq_epi8(bj, v255);
                                __m128i ai, bi;
                                ai = _mm_set1_epi8((char)pi[0]); bi = _mm_set1_epi8((char)pi[64]);
                                a0 = _mm_sub_epi8(a0, _mm_andnot_si128(maj, _mm_cmpeq_epi8(ai, aj)));
                                a0 = _mm_sub_epi8(a0, _mm_andnot_si128(mbj, _mm_cmpeq_epi8(ai, bj)));
                                a0 = _mm_sub_epi8(a0, _mm_andnot_si128(maj, _mm_cmpeq_epi8(bi, aj)));
                                a0 = _mm_sub_epi8(a0, _mm_andnot_si128(mbj, _mm_cmpeq_epi8(bi, bj)));
                                ai = _mm_set1_epi8((char)pi[1]); bi = _mm_set1_epi8((char)pi[65]);
                                a1 = _mm_sub_epi8(a1, _mm_andnot_si128(maj, _mm_cmpeq_epi8(ai, aj)));
                                a1 = _mm_sub_epi8(a1, _mm_andnot_si128(mbj, _mm_cmpeq_epi8(ai, bj)));
                                a1 = _mm_sub_epi8(a1, _mm_andnot_si128(maj, _mm_cmpeq_epi8(bi, aj)));
                                a1 = _mm_sub_epi8(a1, _mm_andnot_si128(mbj, _mm_cmpeq_epi8(bi, bj)));
                                ai = _mm_set1_epi8((char)pi[2]); bi = _mm_set1_epi8((char)pi[66]);
                                a2 = _mm_sub_epi8(a2, _mm_andnot_si128(maj, _mm_cmpeq_epi8(ai, aj)));
                                a2 = _mm_sub_epi8(a2, _mm_andnot_si128(mbj, _mm_cmpeq_epi8(ai, bj)));
                                a2 = _mm_sub_epi8(a2, _mm_andnot_si128(maj, _mm_cmpeq_epi8(bi, aj)));
                                a2 = _mm_sub_epi8(a2, _mm_andnot_si128(mbj, _mm_cmpeq_epi8(bi, bj)));
                                ai = _mm_set1_epi8((char)pi[3]); bi = _mm_set1_epi8((char)pi[67]);
                                a3 = _mm_sub_epi8(a3, _mm_andnot_si128(maj, _mm_cmpeq_epi8(ai, aj)));
                                a3 = _mm_sub_epi8(a3, _mm_andnot_si128(mbj, _mm_cmpeq_epi8(ai, bj)));
                                a3 = _mm_sub_epi8(a3, _mm_andnot_si128(maj, _mm_cmpeq_epi8(bi, aj)));
                                a3 = _mm_sub_epi8(a3, _mm_andnot_si128(mbj, _mm_cmpeq_epi8(bi, bj)));
                            }
                        }
                        if (direct) {
                            hapla_add_u8x16_f64_sse2(tile[r + 0] + c, a0, invK);
                            hapla_add_u8x16_f64_sse2(tile[r + 1] + c, a1, invK);
                            hapla_add_u8x16_f64_sse2(tile[r + 2] + c, a2, invK);
                            hapla_add_u8x16_f64_sse2(tile[r + 3] + c, a3, invK);
                        } else {
                            hapla_add_u8x16_u32_sse2(acc32[r + 0] + c, a0);
                            hapla_add_u8x16_u32_sse2(acc32[r + 1] + c, a1);
                            hapla_add_u8x16_u32_sse2(acc32[r + 2] + c, a2);
                            hapla_add_u8x16_u32_sse2(acc32[r + 3] + c, a3);
                        }
                    }
                }
            }
            if (!direct) {
                for (int r = 0; r < ni; r++) {
                    for (int c = 0; c < nj; c++) {
                        tile[r][c] += (double)acc32[r][c] * invK;
                    }
                }
            }
        }
    }
    #else
    static void hapla_gram_tile_portable(
        const uint8_t* __restrict__ AB_i,
        const uint8_t* __restrict__ AB_j,
        int n_groups,
        const int* __restrict__ group_off,
        const int* __restrict__ group_K,
        const int* __restrict__ group_miss,
        int ni,
        int nj,
        double tile[64][64],
        uint32_t acc32[64][64]
    ) {
        uint8_t acc8[64];
        memset(tile, 0, (size_t)ni * 64u * sizeof(double));
        for (int g = 0; g < n_groups; g++) {
            int w0 = group_off[g];
            int w1 = group_off[g + 1];
            int is_m = group_miss[g];
            double invK = 1.0 / (double)group_K[g];
            int direct = (w1 - w0 <= 63);
            if (!direct) {
                for (int r = 0; r < ni; r++) memset(acc32[r], 0, (size_t)nj * sizeof(uint32_t));
            }
            for (int ws = w0; ws < w1; ws += 63) {
                int we = (ws + 63 < w1) ? (ws + 63) : w1;
                for (int r = 0; r < ni; r++) {
                    memset(acc8, 0, (size_t)nj);
                    const uint8_t* pi = AB_i + (size_t)ws * 128u + r;
                    const uint8_t* pj = AB_j + (size_t)ws * 128u;
                    if (!is_m) {
                        for (int w = ws; w < we; w++, pi += 128, pj += 128) {
                            uint8_t ai = pi[0], bi = pi[64];
                            for (int c = 0; c < nj; c++) {
                                acc8[c] += (uint8_t)(
                                    (ai == pj[c]) + (ai == pj[64 + c]) +
                                    (bi == pj[c]) + (bi == pj[64 + c]));
                            }
                        }
                    } else {
                        for (int w = ws; w < we; w++, pi += 128, pj += 128) {
                            uint8_t ai = pi[0], bi = pi[64];
                            if (ai == 255u && bi == 255u) continue;
                            if (ai != 255u && bi != 255u) {
                                for (int c = 0; c < nj; c++) {
                                    acc8[c] += (uint8_t)(
                                        (ai == pj[c]) + (ai == pj[64 + c]) +
                                        (bi == pj[c]) + (bi == pj[64 + c]));
                                }
                            } else {
                                uint8_t v = (ai != 255u) ? ai : bi;
                                for (int c = 0; c < nj; c++) {
                                    acc8[c] += (uint8_t)((v == pj[c]) + (v == pj[64 + c]));
                                }
                            }
                        }
                    }
                    if (direct) {
                        for (int c = 0; c < nj; c++) tile[r][c] += (double)acc8[c] * invK;
                    } else {
                        for (int c = 0; c < nj; c++) acc32[r][c] += (uint32_t)acc8[c];
                    }
                }
            }
            if (!direct) {
                for (int r = 0; r < ni; r++) {
                    for (int c = 0; c < nj; c++) tile[r][c] += (double)acc32[r][c] * invK;
                }
            }
        }
    }
    #endif

    static void hapla_pack_panel_default(
        const uint8_t* __restrict__ Z_blk,
        const int* __restrict__ src_w,
        int total_w,
        Py_ssize_t N,
        int p,
        uint8_t* __restrict__ dst_panel
    ) {
        Py_ssize_t i0 = (Py_ssize_t)p * 64;
        int ni = (N - i0 < 64) ? (int)(N - i0) : 64;
        Py_ssize_t stride = 2 * N;
        for (int w = 0; w < total_w; w++) {
            const uint8_t* __restrict__ zp = Z_blk + (Py_ssize_t)src_w[w] * stride + 2 * i0;
            uint8_t* __restrict__ dp = dst_panel + (size_t)w * 128u;
            int r = 0;
            #if HAPLA_NEON
            for (; r + 16 <= ni; r += 16) {
                uint8x16x2_t pair = vld2q_u8(zp + 2 * r);
                vst1q_u8(dp + r, pair.val[0]);
                vst1q_u8(dp + 64 + r, pair.val[1]);
            }
            #endif
            for (; r < ni; r++) {
                dp[r] = zp[2 * r];
                dp[64 + r] = zp[2 * r + 1];
            }
            if (ni < 64) {
                memset(dp + ni, 255, (size_t)(64 - ni));
                memset(dp + 64 + ni, 255, (size_t)(64 - ni));
            }
        }
    }

    static void hapla_mirror_upper(double* HAPLA_RESTRICT S, Py_ssize_t N) {
        if (N <= 1) return;
        Py_ssize_t Np = (N + 63) & ~(Py_ssize_t)63;
        int n_panels = (int)(Np / 64);
        int n_tiles = n_panels * (n_panels + 1) / 2;
        int par_mir = (n_tiles >= 4 && N >= 256);
        (void)par_mir;
        #pragma omp parallel for schedule(dynamic, 1) if (par_mir)
        for (int t = 0; t < n_tiles; t++) {
            int u = n_tiles - 1 - t;
            int rv = (int)((sqrt(8.0 * (double)u + 1.0) - 1.0) * 0.5);
            while ((rv + 1) * (rv + 2) / 2 <= u) rv++;
            while (rv * (rv + 1) / 2 > u) rv--;
            int pi = n_panels - 1 - rv;
            int pj = pi + (u - rv * (rv + 1) / 2);
            int i0 = pi * 64;
            int j0 = pj * 64;
            int ni = (N - i0 < 64) ? (int)(N - i0) : 64;
            int nj = (N - j0 < 64) ? (int)(N - j0) : 64;
            if (i0 == j0) {
                for (int r = 0; r < ni; r++) {
                    for (int c = r + 1; c < nj; c++) {
                        S[(Py_ssize_t)(i0 + c) * N + (i0 + r)] =
                            S[(Py_ssize_t)(i0 + r) * N + (i0 + c)];
                    }
                }
            } else {
                for (int c = 0; c < nj; c++) {
                    double* HAPLA_RESTRICT dst = S + (Py_ssize_t)(j0 + c) * N + i0;
                    for (int r = 0; r < ni; r++) {
                        dst[r] = S[(Py_ssize_t)(i0 + r) * N + (j0 + c)];
                    }
                }
            }
        }
    }

    static int hapla_gram_accum(
        const uint8_t* __restrict__ Z,
        const int64_t* __restrict__ c_off,
        const uint8_t* __restrict__ active,
        const int64_t* __restrict__ obs,
        Py_ssize_t W,
        Py_ssize_t N,
        double* __restrict__ S,
        int use_avx512,
        int use_avx2,
        int do_mirror
    ) {
        if (W <= 0 || N <= 0) return 0;
        Py_ssize_t Np = (N + 63) & ~(Py_ssize_t)63;
        int n_panels = (int)(Np / 64);
        // Bounded temporary workspace <= 32 MiB and max_wb <= 262144 (exact int32 conversion)
        Py_ssize_t max_wb = (32 * 1024 * 1024) / (2 * Np);
        if (max_wb > 262144) max_wb = 262144;
        if (max_wb < 1) max_wb = 1;
        if (max_wb > W) max_wb = W;

        // Superblock K-bucketing across all windows before AB packing minimizes tile flushes
        int b_cnt[257];
        uint8_t b_has_miss[257];
        memset(b_cnt, 0, sizeof(b_cnt));
        memset(b_has_miss, 0, sizeof(b_has_miss));
        Py_ssize_t total_act = 0;
        for (Py_ssize_t w = 0; w < W; w++) {
            if (active != NULL && !active[w]) continue;
            int64_t K = c_off[w + 1] - c_off[w];
            if (K <= 0 || K > 255) continue;
            if (obs != NULL && obs[w] == 0) continue;
            int is_m = (obs != NULL && obs[w] < 2 * N) ? 1 : 0;
            int b = (K == 255 && is_m) ? 256 : (int)K;
            b_cnt[b]++;
            if (is_m) b_has_miss[b] = 1;
            total_act++;
        }
        if (total_act == 0) {
            if (do_mirror && N > 1) hapla_mirror_upper(S, N);
            return 0;
        }

        int b_cur[257];
        int run = 0;
        for (int b = 0; b < 257; b++) {
            b_cur[b] = run;
            run += b_cnt[b];
        }

        int* order = (int*)malloc((size_t)total_act * sizeof(int));
        int* order_b = (int*)malloc((size_t)total_act * sizeof(int));
        if (!order || !order_b) {
            free(order); free(order_b);
            return -1;
        }
        for (Py_ssize_t w = 0; w < W; w++) {
            if (active != NULL && !active[w]) continue;
            int64_t K = c_off[w + 1] - c_off[w];
            if (K <= 0 || K > 255) continue;
            if (obs != NULL && obs[w] == 0) continue;
            int is_m = (obs != NULL && obs[w] < 2 * N) ? 1 : 0;
            int b = (K == 255 && is_m) ? 256 : (int)K;
            int pos = b_cur[b]++;
            order[pos] = (int)w;
            order_b[pos] = b;
        }

        Py_ssize_t blk_cap = (total_act < max_wb) ? total_act : max_wb;
        size_t ab_bytes = (size_t)n_panels * (size_t)blk_cap * 128u;
        void* ab_raw = malloc(ab_bytes + 64u);
        int n_tiles = n_panels * (n_panels + 1) / 2;
        int* ti_arr = (int*)malloc((size_t)n_tiles * sizeof(int));
        int* tj_arr = (int*)malloc((size_t)n_tiles * sizeof(int));
        int* tk_arr = (int*)malloc((size_t)n_tiles * sizeof(int));
        if (!ab_raw || !ti_arr || !tj_arr || !tk_arr) {
            free(order); free(order_b); free(ab_raw); free(ti_arr); free(tj_arr); free(tk_arr);
            return -1;
        }
        uint8_t* AB = (uint8_t*)(((uintptr_t)ab_raw + 63u) & ~(uintptr_t)63u);

        // 4x4 macro-block tile order improves panel reuse in L2/L3 across neighboring tiles
        int tidx = 0;
        for (int bi = 0; bi < n_panels; bi += 4) {
            int bi_end = (bi + 4 < n_panels) ? (bi + 4) : n_panels;
            for (int bj = bi; bj < n_panels; bj += 4) {
                int bj_end = (bj + 4 < n_panels) ? (bj + 4) : n_panels;
                for (int ti = bi; ti < bi_end; ti++) {
                    int tj0 = (bj > ti) ? bj : ti;
                    for (int tj = tj0; tj < bj_end; tj++) {
                        ti_arr[tidx] = ti;
                        tj_arr[tidx] = tj;
                        tk_arr[tidx] = -1;
                        tidx++;
                    }
                }
            }
        }
        int n_tasks = n_tiles;
        #if HAPLA_AVX512
        if (use_avx512) {
            int nt_p = 0;
            for (int t = 0; t < n_tiles; ) {
                ti_arr[nt_p] = ti_arr[t];
                tj_arr[nt_p] = tj_arr[t];
                if (t + 1 < n_tiles && ti_arr[t + 1] == ti_arr[t]) {
                    tk_arr[nt_p] = tj_arr[t + 1];
                    t += 2;
                } else {
                    tk_arr[nt_p] = -1;
                    t += 1;
                }
                nt_p++;
            }
            n_tasks = nt_p;
        }
        #endif

        (void)use_avx512;
        (void)use_avx2;
        int n_thr = 1;
        #ifdef _OPENMP
        n_thr = omp_get_max_threads();
        int tlim_b = omp_get_thread_limit();
        if (tlim_b > 0 && tlim_b < n_thr) n_thr = tlim_b;
        if (n_thr < 1) n_thr = 1;
        #endif

        for (Py_ssize_t pos0 = 0; pos0 < total_act; pos0 += max_wb) {
            Py_ssize_t pos1 = pos0 + max_wb;
            if (pos1 > total_act) pos1 = total_act;
            int total_w = (int)(pos1 - pos0);
            const int* src_w = order + pos0;

            int n_groups = 0;
            int group_K[257], group_miss[257], group_off[258];
            int j = 0;
            while (j < total_w) {
                int b = order_b[pos0 + j];
                int j0 = j;
                while (j < total_w && order_b[pos0 + j] == b) j++;
                group_off[n_groups] = j0;
                group_K[n_groups] = (b == 256) ? 255 : b;
                group_miss[n_groups] = (b == 256) ? 2 : (int)b_has_miss[b];
                n_groups++;
            }
            group_off[n_groups] = total_w;

            int par_pack = (n_panels >= 2 && (int64_t)total_w * N >= 131072);
            (void)par_pack;
            #pragma omp parallel for schedule(static) if (par_pack)
            for (int p = 0; p < n_panels; p++) {
                uint8_t* dst_p = AB + (size_t)p * (size_t)total_w * 128u;
                #if HAPLA_AVX2
                if (use_avx2) {
                    hapla_pack_panel_avx2(Z, src_w, total_w, N, p, dst_p);
                } else
                #endif
                {
                    hapla_pack_panel_default(Z, src_w, total_w, N, p, dst_p);
                }
            }

            int use_par = (n_tasks >= 2 && (int64_t)total_w * N * N >= 500000);
            int dyn_chunk = (n_tasks < 16 * n_thr) ? 1 : 4;
            (void)use_par;
            (void)dyn_chunk;
            #pragma omp parallel if (use_par)
            {
                HAPLA_ALIGN(64) double tile[64][64];
                HAPLA_ALIGN(64) uint32_t acc32[64][64];
                #if HAPLA_AVX512
                HAPLA_ALIGN(64) double tile1[64][64];
                HAPLA_ALIGN(64) uint32_t acc32_1[64][64];
                #endif
                #pragma omp for schedule(dynamic, dyn_chunk)
                for (int t = 0; t < n_tasks; t++) {
                    int pi = ti_arr[t];
                    int pj = tj_arr[t];
                    int pk = tk_arr[t];
                    (void)pk;
                    int i0 = pi * 64;
                    int j0 = pj * 64;
                    int ni = (N - i0 < 64) ? (int)(N - i0) : 64;
                    int nj = (N - j0 < 64) ? (int)(N - j0) : 64;
                    const uint8_t* AB_i = AB + (size_t)pi * (size_t)total_w * 128u;
                    const uint8_t* AB_j = AB + (size_t)pj * (size_t)total_w * 128u;

                    #if HAPLA_AVX512
                    if (use_avx512 && pk >= 0) {
                        int k0 = pk * 64;
                        int nk = (N - k0 < 64) ? (int)(N - k0) : 64;
                        const uint8_t* AB_k = AB + (size_t)pk * (size_t)total_w * 128u;
                        hapla_gram_tile_avx512_pair(
                            AB_i, AB_j, AB_k, n_groups, group_off, group_K, group_miss,
                            ni, nj, nk, tile, tile1, acc32, acc32_1);
                        for (int r = 0; r < ni; r++) {
                            double* __restrict__ sr0 = S + (Py_ssize_t)(i0 + r) * N + j0;
                            int c0 = (i0 == j0) ? r : 0;
                            for (int c = c0; c < nj; c++) sr0[c] += tile[r][c];
                            double* __restrict__ sr1 = S + (Py_ssize_t)(i0 + r) * N + k0;
                            for (int c = 0; c < nk; c++) sr1[c] += tile1[r][c];
                        }
                        continue;
                    }
                    if (use_avx512) {
                        hapla_gram_tile_avx512(
                            AB_i, AB_j, n_groups, group_off, group_K, group_miss, ni, nj, tile, acc32);
                    } else
                    #endif
                    #if HAPLA_AVX2
                    if (use_avx2) {
                        hapla_gram_tile_avx2(
                            AB_i, AB_j, n_groups, group_off, group_K, group_miss, ni, nj, tile, acc32);
                    } else
                    #endif
                    {
                        #if HAPLA_NEON
                        hapla_gram_tile_neon(
                            AB_i, AB_j, n_groups, group_off, group_K, group_miss, ni, nj, tile, acc32);
                        #elif HAPLA_SSE2
                        hapla_gram_tile_sse2(
                            AB_i, AB_j, n_groups, group_off, group_K, group_miss, ni, nj, tile, acc32);
                        #else
                        hapla_gram_tile_portable(
                            AB_i, AB_j, n_groups, group_off, group_K, group_miss, ni, nj, tile, acc32);
                        #endif
                    }

                    // Accumulate upper triangle only, mirroring once after all chunks/files
                    for (int r = 0; r < ni; r++) {
                        double* __restrict__ sr = S + (Py_ssize_t)(i0 + r) * N + j0;
                        int c0 = (i0 == j0) ? r : 0;
                        for (int c = c0; c < nj; c++) {
                            sr[c] += tile[r][c];
                        }
                    }
                }
            }
        }

        if (do_mirror) {
            hapla_mirror_upper(S, N);
        }

        free(order); free(order_b); free(ab_raw); free(ti_arr); free(tj_arr); free(tk_arr);
        return 0;
    }

    // -------------------------------------------------------------------------
    // Window projection, tiled backprojection, and SIMD expected variance
    // -------------------------------------------------------------------------

    #if HAPLA_AVX512
    HAPLA_TARGET_AVX512_INL
    static inline int hapla_proj_sample_avx512(
        uint8_t a,
        uint8_t b,
        const double* HAPLA_RESTRICT ui,
        Py_ssize_t R,
        Py_ssize_t R8,
        __mmask8 tail_m,
        Py_ssize_t K,
        double* HAPLA_RESTRICT Aw,
        int half_miss
    ) {
        const __m512d vtwo = _mm512_set1_pd(2.0);
        if (a == b) {
            if (a != 255u) {
                if ((Py_ssize_t)a >= K) return 1;
                double* HAPLA_RESTRICT ap = Aw + (Py_ssize_t)a * R;
                for (Py_ssize_t q = 0; q < R8; q += 8) {
                    _mm512_storeu_pd(
                        ap + q,
                        _mm512_add_pd(_mm512_loadu_pd(ap + q), _mm512_mul_pd(vtwo, _mm512_loadu_pd(ui + q))));
                }
                if (tail_m) {
                    __m512d cur = _mm512_maskz_loadu_pd(tail_m, ap + R8);
                    __m512d u = _mm512_maskz_loadu_pd(tail_m, ui + R8);
                    _mm512_mask_storeu_pd(ap + R8, tail_m, _mm512_add_pd(cur, _mm512_mul_pd(vtwo, u)));
                }
            }
        } else if (a != 255u && b != 255u) {
            if ((Py_ssize_t)a >= K || (Py_ssize_t)b >= K) return 1;
            double* HAPLA_RESTRICT ap = Aw + (Py_ssize_t)a * R;
            double* HAPLA_RESTRICT bp = Aw + (Py_ssize_t)b * R;
            for (Py_ssize_t q = 0; q < R8; q += 8) {
                __m512d u = _mm512_loadu_pd(ui + q);
                _mm512_storeu_pd(ap + q, _mm512_add_pd(_mm512_loadu_pd(ap + q), u));
                _mm512_storeu_pd(bp + q, _mm512_add_pd(_mm512_loadu_pd(bp + q), u));
            }
            if (tail_m) {
                __m512d u = _mm512_maskz_loadu_pd(tail_m, ui + R8);
                _mm512_mask_storeu_pd(ap + R8, tail_m, _mm512_add_pd(_mm512_maskz_loadu_pd(tail_m, ap + R8), u));
                _mm512_mask_storeu_pd(bp + R8, tail_m, _mm512_add_pd(_mm512_maskz_loadu_pd(tail_m, bp + R8), u));
            }
        } else {
            uint8_t x = (a != 255u) ? a : b;
            if ((Py_ssize_t)x >= K) return 1;
            double* HAPLA_RESTRICT xp = Aw + (Py_ssize_t)x * R;
            if (half_miss) {
                const __m512d vhalf = _mm512_set1_pd(0.5);
                for (Py_ssize_t q = 0; q < R8; q += 8) {
                    _mm512_storeu_pd(
                        xp + q,
                        _mm512_add_pd(_mm512_loadu_pd(xp + q), _mm512_mul_pd(vhalf, _mm512_loadu_pd(ui + q))));
                }
                if (tail_m) {
                    __m512d u = _mm512_maskz_loadu_pd(tail_m, ui + R8);
                    _mm512_mask_storeu_pd(
                        xp + R8, tail_m,
                        _mm512_add_pd(_mm512_maskz_loadu_pd(tail_m, xp + R8), _mm512_mul_pd(vhalf, u)));
                }
            } else {
                for (Py_ssize_t q = 0; q < R8; q += 8) {
                    _mm512_storeu_pd(
                        xp + q, _mm512_add_pd(_mm512_loadu_pd(xp + q), _mm512_loadu_pd(ui + q)));
                }
                if (tail_m) {
                    __m512d u = _mm512_maskz_loadu_pd(tail_m, ui + R8);
                    _mm512_mask_storeu_pd(xp + R8, tail_m, _mm512_add_pd(_mm512_maskz_loadu_pd(tail_m, xp + R8), u));
                }
            }
        }
        return 0;
    }

    HAPLA_TARGET_AVX512
    static int hapla_proj_win_avx512(
        const uint8_t* HAPLA_RESTRICT zw,
        const double* HAPLA_RESTRICT U,
        Py_ssize_t N,
        Py_ssize_t R,
        Py_ssize_t K,
        double* HAPLA_RESTRICT Aw
    ) {
        const Py_ssize_t R8 = R & ~(Py_ssize_t)7;
        const __mmask8 tail_m = (R > R8) ? (__mmask8)((1u << (unsigned)(R - R8)) - 1u) : 0;
        int bad = 0;
        for (Py_ssize_t i = 0; i < N; i++) {
            bad |= hapla_proj_sample_avx512(
                zw[2 * i], zw[2 * i + 1], U + i * R, R, R8, tail_m, K, Aw, 0);
        }
        return bad;
    }

    HAPLA_TARGET_AVX512
    static int hapla_proj_win_half_avx512(
        const uint8_t* HAPLA_RESTRICT zw,
        const double* HAPLA_RESTRICT U,
        Py_ssize_t N,
        Py_ssize_t R,
        Py_ssize_t K,
        double* HAPLA_RESTRICT Aw
    ) {
        const Py_ssize_t R8 = R & ~(Py_ssize_t)7;
        const __mmask8 tail_m = (R > R8) ? (__mmask8)((1u << (unsigned)(R - R8)) - 1u) : 0;
        int bad = 0;
        for (Py_ssize_t i = 0; i < N; i++) {
            bad |= hapla_proj_sample_avx512(
                zw[2 * i], zw[2 * i + 1], U + i * R, R, R8, tail_m, K, Aw, 1);
        }
        return bad;
    }

    HAPLA_TARGET_AVX512
    static int hapla_proj_win4_avx512(
        const uint8_t* zw0, const uint8_t* zw1, const uint8_t* zw2, const uint8_t* zw3,
        const double* HAPLA_RESTRICT U,
        Py_ssize_t N,
        Py_ssize_t R,
        Py_ssize_t K0, Py_ssize_t K1, Py_ssize_t K2, Py_ssize_t K3,
        double* Aw0, double* Aw1, double* Aw2, double* Aw3
    ) {
        const Py_ssize_t R8 = R & ~(Py_ssize_t)7;
        const __mmask8 tail_m = (R > R8) ? (__mmask8)((1u << (unsigned)(R - R8)) - 1u) : 0;
        int bad = 0;
        for (Py_ssize_t i = 0; i < N; i++) {
            const double* HAPLA_RESTRICT ui = U + i * R;
            bad |= hapla_proj_sample_avx512(zw0[2 * i], zw0[2 * i + 1], ui, R, R8, tail_m, K0, Aw0, 0);
            bad |= hapla_proj_sample_avx512(zw1[2 * i], zw1[2 * i + 1], ui, R, R8, tail_m, K1, Aw1, 0);
            bad |= hapla_proj_sample_avx512(zw2[2 * i], zw2[2 * i + 1], ui, R, R8, tail_m, K2, Aw2, 0);
            bad |= hapla_proj_sample_avx512(zw3[2 * i], zw3[2 * i + 1], ui, R, R8, tail_m, K3, Aw3, 0);
        }
        return bad;
    }

    HAPLA_TARGET_AVX512
    static void hapla_backproj_tile_avx512(
        const uint8_t* HAPLA_RESTRICT Z,
        const int64_t* HAPLA_RESTRICT win_idx,
        const int64_t* HAPLA_RESTRICT loc_off,
        const double* HAPLA_RESTRICT A,
        const double* HAPLA_RESTRICT row_invK,
        Py_ssize_t n_win,
        Py_ssize_t N,
        Py_ssize_t R,
        Py_ssize_t i0,
        Py_ssize_t ni,
        double* HAPLA_RESTRICT B_acc
    ) {
        const Py_ssize_t stride = 2 * N;
        const Py_ssize_t R8 = R & ~(Py_ssize_t)7;
        const __mmask8 tail_m = (R > R8) ? (__mmask8)((1u << (unsigned)(R - R8)) - 1u) : 0;
        for (Py_ssize_t m = 0; m < n_win; m++) {
            Py_ssize_t cw = loc_off[m];
            Py_ssize_t K = loc_off[m + 1] - cw;
            if (K == 0) continue;
            const uint8_t* HAPLA_RESTRICT zw = Z + win_idx[m] * stride + 2 * i0;
            const double* HAPLA_RESTRICT Aw = A + cw * R;
            double invK = row_invK[cw];
            __m512d vik = _mm512_set1_pd(invK);
            __m512d v2ik = _mm512_set1_pd(2.0 * invK);
            for (Py_ssize_t t = 0; t < ni; t++) {
                uint8_t a = zw[2 * t];
                uint8_t b = zw[2 * t + 1];
                double* HAPLA_RESTRICT bi = B_acc + (i0 + t) * R;
                if (a == b) {
                    if (a != 255u) {
                        const double* HAPLA_RESTRICT ap = Aw + (Py_ssize_t)a * R;
                        for (Py_ssize_t q = 0; q < R8; q += 8) {
                            _mm512_storeu_pd(
                                bi + q,
                                _mm512_add_pd(_mm512_loadu_pd(bi + q), _mm512_mul_pd(v2ik, _mm512_loadu_pd(ap + q))));
                        }
                        if (tail_m) {
                            __m512d cur = _mm512_maskz_loadu_pd(tail_m, bi + R8);
                            __m512d av = _mm512_maskz_loadu_pd(tail_m, ap + R8);
                            _mm512_mask_storeu_pd(bi + R8, tail_m, _mm512_add_pd(cur, _mm512_mul_pd(v2ik, av)));
                        }
                    }
                } else if (a != 255u && b != 255u) {
                    const double* HAPLA_RESTRICT ap = Aw + (Py_ssize_t)a * R;
                    const double* HAPLA_RESTRICT bp = Aw + (Py_ssize_t)b * R;
                    for (Py_ssize_t q = 0; q < R8; q += 8) {
                        __m512d biq = _mm512_loadu_pd(bi + q);
                        biq = _mm512_add_pd(biq, _mm512_mul_pd(vik, _mm512_loadu_pd(ap + q)));
                        biq = _mm512_add_pd(biq, _mm512_mul_pd(vik, _mm512_loadu_pd(bp + q)));
                        _mm512_storeu_pd(bi + q, biq);
                    }
                    if (tail_m) {
                        __m512d biq = _mm512_maskz_loadu_pd(tail_m, bi + R8);
                        biq = _mm512_add_pd(biq, _mm512_mul_pd(vik, _mm512_maskz_loadu_pd(tail_m, ap + R8)));
                        biq = _mm512_add_pd(biq, _mm512_mul_pd(vik, _mm512_maskz_loadu_pd(tail_m, bp + R8)));
                        _mm512_mask_storeu_pd(bi + R8, tail_m, biq);
                    }
                } else {
                    uint8_t x = (a != 255u) ? a : b;
                    const double* HAPLA_RESTRICT xp = Aw + (Py_ssize_t)x * R;
                    for (Py_ssize_t q = 0; q < R8; q += 8) {
                        _mm512_storeu_pd(
                            bi + q,
                            _mm512_add_pd(_mm512_loadu_pd(bi + q), _mm512_mul_pd(vik, _mm512_loadu_pd(xp + q))));
                    }
                    if (tail_m) {
                        __m512d cur = _mm512_maskz_loadu_pd(tail_m, bi + R8);
                        __m512d xv = _mm512_maskz_loadu_pd(tail_m, xp + R8);
                        _mm512_mask_storeu_pd(bi + R8, tail_m, _mm512_add_pd(cur, _mm512_mul_pd(vik, xv)));
                    }
                }
            }
        }
    }
    #endif

    #if HAPLA_AVX2
    HAPLA_TARGET_AVX2_INL
    static inline int hapla_proj_sample_avx2(
        uint8_t a,
        uint8_t b,
        const double* __restrict__ ui,
        Py_ssize_t R,
        Py_ssize_t K,
        double* __restrict__ Aw,
        int half_miss
    ) {
        const __m256d vtwo = _mm256_set1_pd(2.0);
        if (a == b) {
            if (a != 255u) {
                if ((Py_ssize_t)a >= K) return 1;
                double* __restrict__ ap = Aw + (Py_ssize_t)a * R;
                Py_ssize_t q = 0;
                for (; q + 4 <= R; q += 4) {
                    _mm256_storeu_pd(
                        ap + q,
                        _mm256_add_pd(_mm256_loadu_pd(ap + q), _mm256_mul_pd(vtwo, _mm256_loadu_pd(ui + q))));
                }
                for (; q < R; q++) ap[q] += 2.0 * ui[q];
            }
        } else if (a != 255u && b != 255u) {
            if ((Py_ssize_t)a >= K || (Py_ssize_t)b >= K) return 1;
            double* __restrict__ ap = Aw + (Py_ssize_t)a * R;
            double* __restrict__ bp = Aw + (Py_ssize_t)b * R;
            Py_ssize_t q = 0;
            for (; q + 4 <= R; q += 4) {
                __m256d u = _mm256_loadu_pd(ui + q);
                _mm256_storeu_pd(ap + q, _mm256_add_pd(_mm256_loadu_pd(ap + q), u));
                _mm256_storeu_pd(bp + q, _mm256_add_pd(_mm256_loadu_pd(bp + q), u));
            }
            for (; q < R; q++) {
                double u = ui[q];
                ap[q] += u;
                bp[q] += u;
            }
        } else {
            uint8_t x = (a != 255u) ? a : b;
            if ((Py_ssize_t)x >= K) return 1;
            double* __restrict__ xp = Aw + (Py_ssize_t)x * R;
            Py_ssize_t q = 0;
            if (half_miss) {
                const __m256d vhalf = _mm256_set1_pd(0.5);
                for (; q + 4 <= R; q += 4) {
                    _mm256_storeu_pd(
                        xp + q,
                        _mm256_add_pd(_mm256_loadu_pd(xp + q), _mm256_mul_pd(vhalf, _mm256_loadu_pd(ui + q))));
                }
                for (; q < R; q++) xp[q] += 0.5 * ui[q];
            } else {
                for (; q + 4 <= R; q += 4) {
                    _mm256_storeu_pd(
                        xp + q, _mm256_add_pd(_mm256_loadu_pd(xp + q), _mm256_loadu_pd(ui + q)));
                }
                for (; q < R; q++) xp[q] += ui[q];
            }
        }
        return 0;
    }

    HAPLA_TARGET_AVX2
    static int hapla_proj_win_avx2(
        const uint8_t* __restrict__ zw,
        const double* __restrict__ U,
        Py_ssize_t N,
        Py_ssize_t R,
        Py_ssize_t K,
        double* __restrict__ Aw
    ) {
        int bad = 0;
        for (Py_ssize_t i = 0; i < N; i++) {
            bad |= hapla_proj_sample_avx2(zw[2 * i], zw[2 * i + 1], U + i * R, R, K, Aw, 0);
        }
        return bad;
    }

    HAPLA_TARGET_AVX2
    static int hapla_proj_win_half_avx2(
        const uint8_t* __restrict__ zw,
        const double* __restrict__ U,
        Py_ssize_t N,
        Py_ssize_t R,
        Py_ssize_t K,
        double* __restrict__ Aw
    ) {
        int bad = 0;
        for (Py_ssize_t i = 0; i < N; i++) {
            bad |= hapla_proj_sample_avx2(zw[2 * i], zw[2 * i + 1], U + i * R, R, K, Aw, 1);
        }
        return bad;
    }

    HAPLA_TARGET_AVX2
    static int hapla_proj_win4_avx2(
        const uint8_t* zw0, const uint8_t* zw1, const uint8_t* zw2, const uint8_t* zw3,
        const double* __restrict__ U,
        Py_ssize_t N,
        Py_ssize_t R,
        Py_ssize_t K0, Py_ssize_t K1, Py_ssize_t K2, Py_ssize_t K3,
        double* Aw0, double* Aw1, double* Aw2, double* Aw3
    ) {
        int bad = 0;
        for (Py_ssize_t i = 0; i < N; i++) {
            const double* __restrict__ ui = U + i * R;
            bad |= hapla_proj_sample_avx2(zw0[2 * i], zw0[2 * i + 1], ui, R, K0, Aw0, 0);
            bad |= hapla_proj_sample_avx2(zw1[2 * i], zw1[2 * i + 1], ui, R, K1, Aw1, 0);
            bad |= hapla_proj_sample_avx2(zw2[2 * i], zw2[2 * i + 1], ui, R, K2, Aw2, 0);
            bad |= hapla_proj_sample_avx2(zw3[2 * i], zw3[2 * i + 1], ui, R, K3, Aw3, 0);
        }
        return bad;
    }

    HAPLA_TARGET_AVX2
    static void hapla_backproj_tile_avx2(
        const uint8_t* __restrict__ Z,
        const int64_t* __restrict__ win_idx,
        const int64_t* __restrict__ loc_off,
        const double* __restrict__ A,
        const double* __restrict__ row_invK,
        Py_ssize_t n_win,
        Py_ssize_t N,
        Py_ssize_t R,
        Py_ssize_t i0,
        Py_ssize_t ni,
        double* __restrict__ B_acc
    ) {
        Py_ssize_t stride = 2 * N;
        for (Py_ssize_t m = 0; m < n_win; m++) {
            Py_ssize_t cw = loc_off[m];
            Py_ssize_t K = loc_off[m + 1] - cw;
            if (K == 0) continue;
            const uint8_t* __restrict__ zw = Z + win_idx[m] * stride + 2 * i0;
            const double* __restrict__ Aw = A + cw * R;
            double invK = row_invK[cw];
            __m256d vik = _mm256_set1_pd(invK);
            __m256d v2ik = _mm256_set1_pd(2.0 * invK);
            for (Py_ssize_t t = 0; t < ni; t++) {
                uint8_t a = zw[2 * t];
                uint8_t b = zw[2 * t + 1];
                double* __restrict__ bi = B_acc + (i0 + t) * R;
                if (a == b) {
                    if (a != 255u) {
                        const double* __restrict__ ap = Aw + (Py_ssize_t)a * R;
                        Py_ssize_t q = 0;
                        for (; q + 4 <= R; q += 4) {
                            _mm256_storeu_pd(
                                bi + q,
                                _mm256_add_pd(_mm256_loadu_pd(bi + q), _mm256_mul_pd(v2ik, _mm256_loadu_pd(ap + q))));
                        }
                        for (; q < R; q++) bi[q] += (2.0 * invK) * ap[q];
                    }
                } else if (a != 255u && b != 255u) {
                    const double* __restrict__ ap = Aw + (Py_ssize_t)a * R;
                    const double* __restrict__ bp = Aw + (Py_ssize_t)b * R;
                    Py_ssize_t q = 0;
                    for (; q + 4 <= R; q += 4) {
                        __m256d biq = _mm256_loadu_pd(bi + q);
                        biq = _mm256_add_pd(biq, _mm256_mul_pd(vik, _mm256_loadu_pd(ap + q)));
                        biq = _mm256_add_pd(biq, _mm256_mul_pd(vik, _mm256_loadu_pd(bp + q)));
                        _mm256_storeu_pd(bi + q, biq);
                    }
                    for (; q < R; q++) {
                        bi[q] += invK * ap[q];
                        bi[q] += invK * bp[q];
                    }
                } else {
                    uint8_t x = (a != 255u) ? a : b;
                    const double* __restrict__ xp = Aw + (Py_ssize_t)x * R;
                    Py_ssize_t q = 0;
                    for (; q + 4 <= R; q += 4) {
                        _mm256_storeu_pd(
                            bi + q,
                            _mm256_add_pd(_mm256_loadu_pd(bi + q), _mm256_mul_pd(vik, _mm256_loadu_pd(xp + q))));
                    }
                    for (; q < R; q++) bi[q] += invK * xp[q];
                }
            }
        }
    }
    #endif

    static inline int hapla_proj_sample_default(
        uint8_t a,
        uint8_t b,
        const double* __restrict__ ui,
        Py_ssize_t R,
        Py_ssize_t K,
        double* __restrict__ Aw,
        int half_miss
    ) {
        #if HAPLA_NEON
        const float64x2_t vtwo = vdupq_n_f64(2.0);
        #endif
        if (a == b) {
            if (a != 255u) {
                if ((Py_ssize_t)a >= K) return 1;
                double* __restrict__ ap = Aw + (Py_ssize_t)a * R;
                Py_ssize_t q = 0;
                #if HAPLA_NEON
                for (; q + 2 <= R; q += 2) {
                    vst1q_f64(ap + q, vaddq_f64(vld1q_f64(ap + q), vmulq_f64(vtwo, vld1q_f64(ui + q))));
                }
                #endif
                for (; q < R; q++) ap[q] += 2.0 * ui[q];
            }
        } else if (a != 255u && b != 255u) {
            if ((Py_ssize_t)a >= K || (Py_ssize_t)b >= K) return 1;
            double* __restrict__ ap = Aw + (Py_ssize_t)a * R;
            double* __restrict__ bp = Aw + (Py_ssize_t)b * R;
            Py_ssize_t q = 0;
            #if HAPLA_NEON
            for (; q + 2 <= R; q += 2) {
                float64x2_t u = vld1q_f64(ui + q);
                vst1q_f64(ap + q, vaddq_f64(vld1q_f64(ap + q), u));
                vst1q_f64(bp + q, vaddq_f64(vld1q_f64(bp + q), u));
            }
            #endif
            for (; q < R; q++) {
                double u = ui[q];
                ap[q] += u;
                bp[q] += u;
            }
        } else {
            uint8_t x = (a != 255u) ? a : b;
            if ((Py_ssize_t)x >= K) return 1;
            double* __restrict__ xp = Aw + (Py_ssize_t)x * R;
            Py_ssize_t q = 0;
            if (half_miss) {
                #if HAPLA_NEON
                const float64x2_t vhalf = vdupq_n_f64(0.5);
                for (; q + 2 <= R; q += 2) {
                    vst1q_f64(xp + q, vaddq_f64(vld1q_f64(xp + q), vmulq_f64(vhalf, vld1q_f64(ui + q))));
                }
                #endif
                for (; q < R; q++) xp[q] += 0.5 * ui[q];
            } else {
                #if HAPLA_NEON
                for (; q + 2 <= R; q += 2) {
                    vst1q_f64(xp + q, vaddq_f64(vld1q_f64(xp + q), vld1q_f64(ui + q)));
                }
                #endif
                for (; q < R; q++) xp[q] += ui[q];
            }
        }
        return 0;
    }

    static int hapla_proj_win_default(
        const uint8_t* __restrict__ zw,
        const double* __restrict__ U,
        Py_ssize_t N,
        Py_ssize_t R,
        Py_ssize_t K,
        double* __restrict__ Aw
    ) {
        int bad = 0;
        for (Py_ssize_t i = 0; i < N; i++) {
            bad |= hapla_proj_sample_default(zw[2 * i], zw[2 * i + 1], U + i * R, R, K, Aw, 0);
        }
        return bad;
    }

    static int hapla_proj_win_half_default(
        const uint8_t* __restrict__ zw,
        const double* __restrict__ U,
        Py_ssize_t N,
        Py_ssize_t R,
        Py_ssize_t K,
        double* __restrict__ Aw
    ) {
        int bad = 0;
        for (Py_ssize_t i = 0; i < N; i++) {
            bad |= hapla_proj_sample_default(zw[2 * i], zw[2 * i + 1], U + i * R, R, K, Aw, 1);
        }
        return bad;
    }

    static int hapla_proj_win4_default(
        const uint8_t* zw0, const uint8_t* zw1, const uint8_t* zw2, const uint8_t* zw3,
        const double* __restrict__ U,
        Py_ssize_t N,
        Py_ssize_t R,
        Py_ssize_t K0, Py_ssize_t K1, Py_ssize_t K2, Py_ssize_t K3,
        double* Aw0, double* Aw1, double* Aw2, double* Aw3
    ) {
        int bad = 0;
        for (Py_ssize_t i = 0; i < N; i++) {
            const double* __restrict__ ui = U + i * R;
            bad |= hapla_proj_sample_default(zw0[2 * i], zw0[2 * i + 1], ui, R, K0, Aw0, 0);
            bad |= hapla_proj_sample_default(zw1[2 * i], zw1[2 * i + 1], ui, R, K1, Aw1, 0);
            bad |= hapla_proj_sample_default(zw2[2 * i], zw2[2 * i + 1], ui, R, K2, Aw2, 0);
            bad |= hapla_proj_sample_default(zw3[2 * i], zw3[2 * i + 1], ui, R, K3, Aw3, 0);
        }
        return bad;
    }

    static void hapla_backproj_tile_default(
        const uint8_t* __restrict__ Z,
        const int64_t* __restrict__ win_idx,
        const int64_t* __restrict__ loc_off,
        const double* __restrict__ A,
        const double* __restrict__ row_invK,
        Py_ssize_t n_win,
        Py_ssize_t N,
        Py_ssize_t R,
        Py_ssize_t i0,
        Py_ssize_t ni,
        double* __restrict__ B_acc
    ) {
        Py_ssize_t stride = 2 * N;
        for (Py_ssize_t m = 0; m < n_win; m++) {
            Py_ssize_t cw = loc_off[m];
            Py_ssize_t K = loc_off[m + 1] - cw;
            if (K == 0) continue;
            const uint8_t* __restrict__ zw = Z + win_idx[m] * stride + 2 * i0;
            const double* __restrict__ Aw = A + cw * R;
            double invK = row_invK[cw];
            #if HAPLA_NEON
            float64x2_t vik = vdupq_n_f64(invK);
            float64x2_t v2ik = vdupq_n_f64(2.0 * invK);
            #endif
            for (Py_ssize_t t = 0; t < ni; t++) {
                uint8_t a = zw[2 * t];
                uint8_t b = zw[2 * t + 1];
                double* __restrict__ bi = B_acc + (i0 + t) * R;
                if (a == b) {
                    if (a != 255u) {
                        const double* __restrict__ ap = Aw + (Py_ssize_t)a * R;
                        double s = 2.0 * invK;
                        Py_ssize_t q = 0;
                        #if HAPLA_NEON
                        for (; q + 2 <= R; q += 2) {
                            vst1q_f64(bi + q, vfmaq_f64(vld1q_f64(bi + q), v2ik, vld1q_f64(ap + q)));
                        }
                        #endif
                        for (; q < R; q++) bi[q] += s * ap[q];
                    }
                } else if (a != 255u && b != 255u) {
                    const double* __restrict__ ap = Aw + (Py_ssize_t)a * R;
                    const double* __restrict__ bp = Aw + (Py_ssize_t)b * R;
                    Py_ssize_t q = 0;
                    #if HAPLA_NEON
                    for (; q + 2 <= R; q += 2) {
                        float64x2_t biq = vld1q_f64(bi + q);
                        biq = vfmaq_f64(biq, vik, vld1q_f64(ap + q));
                        biq = vfmaq_f64(biq, vik, vld1q_f64(bp + q));
                        vst1q_f64(bi + q, biq);
                    }
                    #endif
                    for (; q < R; q++) {
                        bi[q] += invK * ap[q];
                        bi[q] += invK * bp[q];
                    }
                } else {
                    uint8_t x = (a != 255u) ? a : b;
                    const double* __restrict__ xp = Aw + (Py_ssize_t)x * R;
                    Py_ssize_t q = 0;
                    #if HAPLA_NEON
                    for (; q + 2 <= R; q += 2) {
                        vst1q_f64(bi + q, vfmaq_f64(vld1q_f64(bi + q), vik, vld1q_f64(xp + q)));
                    }
                    #endif
                    for (; q < R; q++) bi[q] += invK * xp[q];
                }
            }
        }
    }

    #if HAPLA_AVX512
    HAPLA_TARGET_AVX512
    static void hapla_exp_var_complete_avx512(
        const double* HAPLA_RESTRICT A,
        const double* HAPLA_RESTRICT Ut,
        const double* HAPLA_RESTRICT row_invK,
        Py_ssize_t M,
        Py_ssize_t ni,
        Py_ssize_t R,
        double* HAPLA_RESTRICT v_loc
    ) {
        const __m512d vzero = _mm512_setzero_pd();
        const __m512d vone = _mm512_set1_pd(1.0);
        const __m512d vhalf = _mm512_set1_pd(0.5);
        memset(v_loc, 0, 64u * sizeof(double));
        for (Py_ssize_t a0 = 0; a0 < M; a0 += 256) {
            Py_ssize_t a1 = (a0 + 256 < M) ? (a0 + 256) : M;
            for (Py_ssize_t t = 0; t < ni; t += 32) {
                __m512d vl0 = _mm512_load_pd(v_loc + t +  0);
                __m512d vl1 = _mm512_load_pd(v_loc + t +  8);
                __m512d vl2 = _mm512_load_pd(v_loc + t + 16);
                __m512d vl3 = _mm512_load_pd(v_loc + t + 24);
                Py_ssize_t a = a0;
                for (; a + 4 <= a1; a += 4) {
                    const double* HAPLA_RESTRICT pa0 = A + (a + 0) * R;
                    const double* HAPLA_RESTRICT pa1 = pa0 + R;
                    const double* HAPLA_RESTRICT pa2 = pa1 + R;
                    const double* HAPLA_RESTRICT pa3 = pa2 + R;
                    __m512d u0 = _mm512_load_pd(Ut + t +  0);
                    __m512d u1 = _mm512_load_pd(Ut + t +  8);
                    __m512d u2 = _mm512_load_pd(Ut + t + 16);
                    __m512d u3 = _mm512_load_pd(Ut + t + 24);
                    __m512d va = _mm512_set1_pd(pa0[0]);
                    __m512d p00 = _mm512_mul_pd(va, u0), p01 = _mm512_mul_pd(va, u1);
                    __m512d p02 = _mm512_mul_pd(va, u2), p03 = _mm512_mul_pd(va, u3);
                    va = _mm512_set1_pd(pa1[0]);
                    __m512d p10 = _mm512_mul_pd(va, u0), p11 = _mm512_mul_pd(va, u1);
                    __m512d p12 = _mm512_mul_pd(va, u2), p13 = _mm512_mul_pd(va, u3);
                    va = _mm512_set1_pd(pa2[0]);
                    __m512d p20 = _mm512_mul_pd(va, u0), p21 = _mm512_mul_pd(va, u1);
                    __m512d p22 = _mm512_mul_pd(va, u2), p23 = _mm512_mul_pd(va, u3);
                    va = _mm512_set1_pd(pa3[0]);
                    __m512d p30 = _mm512_mul_pd(va, u0), p31 = _mm512_mul_pd(va, u1);
                    __m512d p32 = _mm512_mul_pd(va, u2), p33 = _mm512_mul_pd(va, u3);
                    for (Py_ssize_t r = 1; r < R; r++) {
                        const double* HAPLA_RESTRICT ur = Ut + r * 64 + t;
                        u0 = _mm512_load_pd(ur +  0); u1 = _mm512_load_pd(ur +  8);
                        u2 = _mm512_load_pd(ur + 16); u3 = _mm512_load_pd(ur + 24);
                        va = _mm512_set1_pd(pa0[r]);
                        p00 = _mm512_fmadd_pd(va, u0, p00); p01 = _mm512_fmadd_pd(va, u1, p01);
                        p02 = _mm512_fmadd_pd(va, u2, p02); p03 = _mm512_fmadd_pd(va, u3, p03);
                        va = _mm512_set1_pd(pa1[r]);
                        p10 = _mm512_fmadd_pd(va, u0, p10); p11 = _mm512_fmadd_pd(va, u1, p11);
                        p12 = _mm512_fmadd_pd(va, u2, p12); p13 = _mm512_fmadd_pd(va, u3, p13);
                        va = _mm512_set1_pd(pa2[r]);
                        p20 = _mm512_fmadd_pd(va, u0, p20); p21 = _mm512_fmadd_pd(va, u1, p21);
                        p22 = _mm512_fmadd_pd(va, u2, p22); p23 = _mm512_fmadd_pd(va, u3, p23);
                        va = _mm512_set1_pd(pa3[r]);
                        p30 = _mm512_fmadd_pd(va, u0, p30); p31 = _mm512_fmadd_pd(va, u1, p31);
                        p32 = _mm512_fmadd_pd(va, u2, p32); p33 = _mm512_fmadd_pd(va, u3, p33);
                    }
                    #define HAPLA_EVC512(P0, P1, P2, P3, VI) \
                        vl0 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(P0, _mm512_fnmadd_pd(P0, vhalf, vone)), vzero), VI, vl0); \
                        vl1 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(P1, _mm512_fnmadd_pd(P1, vhalf, vone)), vzero), VI, vl1); \
                        vl2 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(P2, _mm512_fnmadd_pd(P2, vhalf, vone)), vzero), VI, vl2); \
                        vl3 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(P3, _mm512_fnmadd_pd(P3, vhalf, vone)), vzero), VI, vl3)
                    HAPLA_EVC512(p00, p01, p02, p03, _mm512_set1_pd(row_invK[a + 0]));
                    HAPLA_EVC512(p10, p11, p12, p13, _mm512_set1_pd(row_invK[a + 1]));
                    HAPLA_EVC512(p20, p21, p22, p23, _mm512_set1_pd(row_invK[a + 2]));
                    HAPLA_EVC512(p30, p31, p32, p33, _mm512_set1_pd(row_invK[a + 3]));
                    #undef HAPLA_EVC512
                }
                for (; a < a1; a++) {
                    const double* HAPLA_RESTRICT aa = A + a * R;
                    __m512d va = _mm512_set1_pd(aa[0]);
                    __m512d p0 = _mm512_mul_pd(va, _mm512_load_pd(Ut + t +  0));
                    __m512d p1 = _mm512_mul_pd(va, _mm512_load_pd(Ut + t +  8));
                    __m512d p2 = _mm512_mul_pd(va, _mm512_load_pd(Ut + t + 16));
                    __m512d p3 = _mm512_mul_pd(va, _mm512_load_pd(Ut + t + 24));
                    for (Py_ssize_t r = 1; r < R; r++) {
                        va = _mm512_set1_pd(aa[r]);
                        const double* HAPLA_RESTRICT ur = Ut + r * 64 + t;
                        p0 = _mm512_fmadd_pd(va, _mm512_load_pd(ur +  0), p0);
                        p1 = _mm512_fmadd_pd(va, _mm512_load_pd(ur +  8), p1);
                        p2 = _mm512_fmadd_pd(va, _mm512_load_pd(ur + 16), p2);
                        p3 = _mm512_fmadd_pd(va, _mm512_load_pd(ur + 24), p3);
                    }
                    __m512d vi = _mm512_set1_pd(row_invK[a]);
                    vl0 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(p0, _mm512_fnmadd_pd(p0, vhalf, vone)), vzero), vi, vl0);
                    vl1 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(p1, _mm512_fnmadd_pd(p1, vhalf, vone)), vzero), vi, vl1);
                    vl2 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(p2, _mm512_fnmadd_pd(p2, vhalf, vone)), vzero), vi, vl2);
                    vl3 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(p3, _mm512_fnmadd_pd(p3, vhalf, vone)), vzero), vi, vl3);
                }
                _mm512_store_pd(v_loc + t +  0, vl0);
                _mm512_store_pd(v_loc + t +  8, vl1);
                _mm512_store_pd(v_loc + t + 16, vl2);
                _mm512_store_pd(v_loc + t + 24, vl3);
            }
        }
    }

    HAPLA_TARGET_AVX512
    static void hapla_exp_var_missing_avx512(
        const double* HAPLA_RESTRICT A,
        const double* HAPLA_RESTRICT Ut,
        const double* HAPLA_RESTRICT row_invK,
        const double* HAPLA_RESTRICT inv_h_loc,
        Py_ssize_t M,
        Py_ssize_t ni,
        Py_ssize_t R,
        double* HAPLA_RESTRICT v_loc
    ) {
        const __m512d vzero = _mm512_setzero_pd();
        const __m512d vone = _mm512_set1_pd(1.0);
        memset(v_loc, 0, 64u * sizeof(double));
        for (Py_ssize_t a0 = 0; a0 < M; a0 += 256) {
            Py_ssize_t a1 = (a0 + 256 < M) ? (a0 + 256) : M;
            for (Py_ssize_t t = 0; t < ni; t += 32) {
                const __m512d vih0 = _mm512_load_pd(inv_h_loc + t +  0);
                const __m512d vih1 = _mm512_load_pd(inv_h_loc + t +  8);
                const __m512d vih2 = _mm512_load_pd(inv_h_loc + t + 16);
                const __m512d vih3 = _mm512_load_pd(inv_h_loc + t + 24);
                __m512d vl0 = _mm512_load_pd(v_loc + t +  0);
                __m512d vl1 = _mm512_load_pd(v_loc + t +  8);
                __m512d vl2 = _mm512_load_pd(v_loc + t + 16);
                __m512d vl3 = _mm512_load_pd(v_loc + t + 24);
                Py_ssize_t a = a0;
                for (; a + 2 <= a1; a += 2) {
                    const double* HAPLA_RESTRICT aa = A + a * R;
                    const double* HAPLA_RESTRICT ab = aa + R;
                    __m512d va = _mm512_set1_pd(aa[0]);
                    __m512d vb = _mm512_set1_pd(ab[0]);
                    __m512d u0 = _mm512_load_pd(Ut + t +  0);
                    __m512d u1 = _mm512_load_pd(Ut + t +  8);
                    __m512d u2 = _mm512_load_pd(Ut + t + 16);
                    __m512d u3 = _mm512_load_pd(Ut + t + 24);
                    __m512d p0 = _mm512_mul_pd(va, u0), p1 = _mm512_mul_pd(va, u1);
                    __m512d p2 = _mm512_mul_pd(va, u2), p3 = _mm512_mul_pd(va, u3);
                    __m512d q0 = _mm512_mul_pd(vb, u0), q1 = _mm512_mul_pd(vb, u1);
                    __m512d q2 = _mm512_mul_pd(vb, u2), q3 = _mm512_mul_pd(vb, u3);
                    for (Py_ssize_t r = 1; r < R; r++) {
                        va = _mm512_set1_pd(aa[r]);
                        vb = _mm512_set1_pd(ab[r]);
                        const double* HAPLA_RESTRICT ur = Ut + r * 64 + t;
                        u0 = _mm512_load_pd(ur +  0); p0 = _mm512_fmadd_pd(va, u0, p0); q0 = _mm512_fmadd_pd(vb, u0, q0);
                        u1 = _mm512_load_pd(ur +  8); p1 = _mm512_fmadd_pd(va, u1, p1); q1 = _mm512_fmadd_pd(vb, u1, q1);
                        u2 = _mm512_load_pd(ur + 16); p2 = _mm512_fmadd_pd(va, u2, p2); q2 = _mm512_fmadd_pd(vb, u2, q2);
                        u3 = _mm512_load_pd(ur + 24); p3 = _mm512_fmadd_pd(va, u3, p3); q3 = _mm512_fmadd_pd(vb, u3, q3);
                    }
                    __m512d vi0 = _mm512_set1_pd(row_invK[a]);
                    __m512d vi1 = _mm512_set1_pd(row_invK[a + 1]);
                    vl0 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(p0, _mm512_fnmadd_pd(p0, vih0, vone)), vzero), vi0, vl0);
                    vl1 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(p1, _mm512_fnmadd_pd(p1, vih1, vone)), vzero), vi0, vl1);
                    vl2 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(p2, _mm512_fnmadd_pd(p2, vih2, vone)), vzero), vi0, vl2);
                    vl3 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(p3, _mm512_fnmadd_pd(p3, vih3, vone)), vzero), vi0, vl3);
                    vl0 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(q0, _mm512_fnmadd_pd(q0, vih0, vone)), vzero), vi1, vl0);
                    vl1 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(q1, _mm512_fnmadd_pd(q1, vih1, vone)), vzero), vi1, vl1);
                    vl2 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(q2, _mm512_fnmadd_pd(q2, vih2, vone)), vzero), vi1, vl2);
                    vl3 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(q3, _mm512_fnmadd_pd(q3, vih3, vone)), vzero), vi1, vl3);
                }
                for (; a < a1; a++) {
                    const double* HAPLA_RESTRICT aa = A + a * R;
                    __m512d va = _mm512_set1_pd(aa[0]);
                    __m512d p0 = _mm512_mul_pd(va, _mm512_load_pd(Ut + t +  0));
                    __m512d p1 = _mm512_mul_pd(va, _mm512_load_pd(Ut + t +  8));
                    __m512d p2 = _mm512_mul_pd(va, _mm512_load_pd(Ut + t + 16));
                    __m512d p3 = _mm512_mul_pd(va, _mm512_load_pd(Ut + t + 24));
                    for (Py_ssize_t r = 1; r < R; r++) {
                        va = _mm512_set1_pd(aa[r]);
                        const double* HAPLA_RESTRICT ur = Ut + r * 64 + t;
                        p0 = _mm512_fmadd_pd(va, _mm512_load_pd(ur +  0), p0);
                        p1 = _mm512_fmadd_pd(va, _mm512_load_pd(ur +  8), p1);
                        p2 = _mm512_fmadd_pd(va, _mm512_load_pd(ur + 16), p2);
                        p3 = _mm512_fmadd_pd(va, _mm512_load_pd(ur + 24), p3);
                    }
                    __m512d vi = _mm512_set1_pd(row_invK[a]);
                    vl0 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(p0, _mm512_fnmadd_pd(p0, vih0, vone)), vzero), vi, vl0);
                    vl1 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(p1, _mm512_fnmadd_pd(p1, vih1, vone)), vzero), vi, vl1);
                    vl2 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(p2, _mm512_fnmadd_pd(p2, vih2, vone)), vzero), vi, vl2);
                    vl3 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(p3, _mm512_fnmadd_pd(p3, vih3, vone)), vzero), vi, vl3);
                }
                _mm512_store_pd(v_loc + t +  0, vl0);
                _mm512_store_pd(v_loc + t +  8, vl1);
                _mm512_store_pd(v_loc + t + 16, vl2);
                _mm512_store_pd(v_loc + t + 24, vl3);
            }
        }
    }
    #endif

    #if HAPLA_AVX2_FMA
    HAPLA_TARGET_AVX2_FMA
    static void hapla_exp_var_complete_avx2(
        const double* __restrict__ A,
        const double* __restrict__ Ut,
        const double* __restrict__ row_invK,
        Py_ssize_t M,
        Py_ssize_t ni,
        Py_ssize_t R,
        double* __restrict__ v_loc
    ) {
        const __m256d vzero = _mm256_setzero_pd();
        const __m256d vone = _mm256_set1_pd(1.0);
        const __m256d vhalf = _mm256_set1_pd(0.5);
        memset(v_loc, 0, 64u * sizeof(double));
        for (Py_ssize_t a0 = 0; a0 < M; a0 += 256) {
            Py_ssize_t a1 = (a0 + 256 < M) ? (a0 + 256) : M;
            for (Py_ssize_t t = 0; t < ni; t += 16) {
                __m256d vl0 = _mm256_load_pd(v_loc + t +  0);
                __m256d vl1 = _mm256_load_pd(v_loc + t +  4);
                __m256d vl2 = _mm256_load_pd(v_loc + t +  8);
                __m256d vl3 = _mm256_load_pd(v_loc + t + 12);
                Py_ssize_t a = a0;
                for (; a + 2 <= a1; a += 2) {
                    const double* __restrict__ aa = A + a * R;
                    const double* __restrict__ ab = aa + R;
                    __m256d va = _mm256_set1_pd(aa[0]);
                    __m256d vb = _mm256_set1_pd(ab[0]);
                    __m256d u0 = _mm256_load_pd(Ut + t +  0);
                    __m256d u1 = _mm256_load_pd(Ut + t +  4);
                    __m256d u2 = _mm256_load_pd(Ut + t +  8);
                    __m256d u3 = _mm256_load_pd(Ut + t + 12);
                    __m256d p0 = _mm256_mul_pd(va, u0), p1 = _mm256_mul_pd(va, u1);
                    __m256d p2 = _mm256_mul_pd(va, u2), p3 = _mm256_mul_pd(va, u3);
                    __m256d q0 = _mm256_mul_pd(vb, u0), q1 = _mm256_mul_pd(vb, u1);
                    __m256d q2 = _mm256_mul_pd(vb, u2), q3 = _mm256_mul_pd(vb, u3);
                    for (Py_ssize_t r = 1; r < R; r++) {
                        va = _mm256_set1_pd(aa[r]);
                        vb = _mm256_set1_pd(ab[r]);
                        const double* __restrict__ ur = Ut + r * 64 + t;
                        u0 = _mm256_load_pd(ur +  0); p0 = _mm256_fmadd_pd(va, u0, p0); q0 = _mm256_fmadd_pd(vb, u0, q0);
                        u1 = _mm256_load_pd(ur +  4); p1 = _mm256_fmadd_pd(va, u1, p1); q1 = _mm256_fmadd_pd(vb, u1, q1);
                        u2 = _mm256_load_pd(ur +  8); p2 = _mm256_fmadd_pd(va, u2, p2); q2 = _mm256_fmadd_pd(vb, u2, q2);
                        u3 = _mm256_load_pd(ur + 12); p3 = _mm256_fmadd_pd(va, u3, p3); q3 = _mm256_fmadd_pd(vb, u3, q3);
                    }
                    __m256d vi0 = _mm256_set1_pd(row_invK[a]);
                    vl0 = _mm256_fmadd_pd(_mm256_max_pd(_mm256_mul_pd(p0, _mm256_fnmadd_pd(p0, vhalf, vone)), vzero), vi0, vl0);
                    vl1 = _mm256_fmadd_pd(_mm256_max_pd(_mm256_mul_pd(p1, _mm256_fnmadd_pd(p1, vhalf, vone)), vzero), vi0, vl1);
                    vl2 = _mm256_fmadd_pd(_mm256_max_pd(_mm256_mul_pd(p2, _mm256_fnmadd_pd(p2, vhalf, vone)), vzero), vi0, vl2);
                    vl3 = _mm256_fmadd_pd(_mm256_max_pd(_mm256_mul_pd(p3, _mm256_fnmadd_pd(p3, vhalf, vone)), vzero), vi0, vl3);
                    __m256d vi1 = _mm256_set1_pd(row_invK[a + 1]);
                    vl0 = _mm256_fmadd_pd(_mm256_max_pd(_mm256_mul_pd(q0, _mm256_fnmadd_pd(q0, vhalf, vone)), vzero), vi1, vl0);
                    vl1 = _mm256_fmadd_pd(_mm256_max_pd(_mm256_mul_pd(q1, _mm256_fnmadd_pd(q1, vhalf, vone)), vzero), vi1, vl1);
                    vl2 = _mm256_fmadd_pd(_mm256_max_pd(_mm256_mul_pd(q2, _mm256_fnmadd_pd(q2, vhalf, vone)), vzero), vi1, vl2);
                    vl3 = _mm256_fmadd_pd(_mm256_max_pd(_mm256_mul_pd(q3, _mm256_fnmadd_pd(q3, vhalf, vone)), vzero), vi1, vl3);
                }
                for (; a < a1; a++) {
                    const double* __restrict__ aa = A + a * R;
                    __m256d va = _mm256_set1_pd(aa[0]);
                    __m256d p0 = _mm256_mul_pd(va, _mm256_load_pd(Ut + t +  0));
                    __m256d p1 = _mm256_mul_pd(va, _mm256_load_pd(Ut + t +  4));
                    __m256d p2 = _mm256_mul_pd(va, _mm256_load_pd(Ut + t +  8));
                    __m256d p3 = _mm256_mul_pd(va, _mm256_load_pd(Ut + t + 12));
                    for (Py_ssize_t r = 1; r < R; r++) {
                        va = _mm256_set1_pd(aa[r]);
                        const double* __restrict__ ur = Ut + r * 64 + t;
                        p0 = _mm256_fmadd_pd(va, _mm256_load_pd(ur +  0), p0);
                        p1 = _mm256_fmadd_pd(va, _mm256_load_pd(ur +  4), p1);
                        p2 = _mm256_fmadd_pd(va, _mm256_load_pd(ur +  8), p2);
                        p3 = _mm256_fmadd_pd(va, _mm256_load_pd(ur + 12), p3);
                    }
                    __m256d vi = _mm256_set1_pd(row_invK[a]);
                    vl0 = _mm256_fmadd_pd(_mm256_max_pd(_mm256_mul_pd(p0, _mm256_fnmadd_pd(p0, vhalf, vone)), vzero), vi, vl0);
                    vl1 = _mm256_fmadd_pd(_mm256_max_pd(_mm256_mul_pd(p1, _mm256_fnmadd_pd(p1, vhalf, vone)), vzero), vi, vl1);
                    vl2 = _mm256_fmadd_pd(_mm256_max_pd(_mm256_mul_pd(p2, _mm256_fnmadd_pd(p2, vhalf, vone)), vzero), vi, vl2);
                    vl3 = _mm256_fmadd_pd(_mm256_max_pd(_mm256_mul_pd(p3, _mm256_fnmadd_pd(p3, vhalf, vone)), vzero), vi, vl3);
                }
                _mm256_store_pd(v_loc + t +  0, vl0);
                _mm256_store_pd(v_loc + t +  4, vl1);
                _mm256_store_pd(v_loc + t +  8, vl2);
                _mm256_store_pd(v_loc + t + 12, vl3);
            }
        }
    }

    HAPLA_TARGET_AVX2_FMA
    static void hapla_exp_var_missing_avx2(
        const double* __restrict__ A,
        const double* __restrict__ Ut,
        const double* __restrict__ row_invK,
        const double* __restrict__ inv_h_loc,
        Py_ssize_t M,
        Py_ssize_t ni,
        Py_ssize_t R,
        double* __restrict__ v_loc
    ) {
        const __m256d vzero = _mm256_setzero_pd();
        const __m256d vone = _mm256_set1_pd(1.0);
        memset(v_loc, 0, 64u * sizeof(double));
        for (Py_ssize_t a0 = 0; a0 < M; a0 += 256) {
            Py_ssize_t a1 = (a0 + 256 < M) ? (a0 + 256) : M;
            for (Py_ssize_t t = 0; t < ni; t += 16) {
                const __m256d vih0 = _mm256_load_pd(inv_h_loc + t +  0);
                const __m256d vih1 = _mm256_load_pd(inv_h_loc + t +  4);
                const __m256d vih2 = _mm256_load_pd(inv_h_loc + t +  8);
                const __m256d vih3 = _mm256_load_pd(inv_h_loc + t + 12);
                __m256d vl0 = _mm256_load_pd(v_loc + t +  0);
                __m256d vl1 = _mm256_load_pd(v_loc + t +  4);
                __m256d vl2 = _mm256_load_pd(v_loc + t +  8);
                __m256d vl3 = _mm256_load_pd(v_loc + t + 12);
                Py_ssize_t a = a0;
                for (; a + 2 <= a1; a += 2) {
                    const double* __restrict__ aa = A + a * R;
                    const double* __restrict__ ab = aa + R;
                    __m256d va = _mm256_set1_pd(aa[0]);
                    __m256d vb = _mm256_set1_pd(ab[0]);
                    __m256d u0 = _mm256_load_pd(Ut + t +  0);
                    __m256d u1 = _mm256_load_pd(Ut + t +  4);
                    __m256d u2 = _mm256_load_pd(Ut + t +  8);
                    __m256d u3 = _mm256_load_pd(Ut + t + 12);
                    __m256d p0 = _mm256_mul_pd(va, u0), p1 = _mm256_mul_pd(va, u1);
                    __m256d p2 = _mm256_mul_pd(va, u2), p3 = _mm256_mul_pd(va, u3);
                    __m256d q0 = _mm256_mul_pd(vb, u0), q1 = _mm256_mul_pd(vb, u1);
                    __m256d q2 = _mm256_mul_pd(vb, u2), q3 = _mm256_mul_pd(vb, u3);
                    for (Py_ssize_t r = 1; r < R; r++) {
                        va = _mm256_set1_pd(aa[r]);
                        vb = _mm256_set1_pd(ab[r]);
                        const double* __restrict__ ur = Ut + r * 64 + t;
                        u0 = _mm256_load_pd(ur +  0); p0 = _mm256_fmadd_pd(va, u0, p0); q0 = _mm256_fmadd_pd(vb, u0, q0);
                        u1 = _mm256_load_pd(ur +  4); p1 = _mm256_fmadd_pd(va, u1, p1); q1 = _mm256_fmadd_pd(vb, u1, q1);
                        u2 = _mm256_load_pd(ur +  8); p2 = _mm256_fmadd_pd(va, u2, p2); q2 = _mm256_fmadd_pd(vb, u2, q2);
                        u3 = _mm256_load_pd(ur + 12); p3 = _mm256_fmadd_pd(va, u3, p3); q3 = _mm256_fmadd_pd(vb, u3, q3);
                    }
                    __m256d vi0 = _mm256_set1_pd(row_invK[a]);
                    __m256d vi1 = _mm256_set1_pd(row_invK[a + 1]);
                    vl0 = _mm256_fmadd_pd(_mm256_max_pd(_mm256_mul_pd(p0, _mm256_fnmadd_pd(p0, vih0, vone)), vzero), vi0, vl0);
                    vl1 = _mm256_fmadd_pd(_mm256_max_pd(_mm256_mul_pd(p1, _mm256_fnmadd_pd(p1, vih1, vone)), vzero), vi0, vl1);
                    vl2 = _mm256_fmadd_pd(_mm256_max_pd(_mm256_mul_pd(p2, _mm256_fnmadd_pd(p2, vih2, vone)), vzero), vi0, vl2);
                    vl3 = _mm256_fmadd_pd(_mm256_max_pd(_mm256_mul_pd(p3, _mm256_fnmadd_pd(p3, vih3, vone)), vzero), vi0, vl3);
                    vl0 = _mm256_fmadd_pd(_mm256_max_pd(_mm256_mul_pd(q0, _mm256_fnmadd_pd(q0, vih0, vone)), vzero), vi1, vl0);
                    vl1 = _mm256_fmadd_pd(_mm256_max_pd(_mm256_mul_pd(q1, _mm256_fnmadd_pd(q1, vih1, vone)), vzero), vi1, vl1);
                    vl2 = _mm256_fmadd_pd(_mm256_max_pd(_mm256_mul_pd(q2, _mm256_fnmadd_pd(q2, vih2, vone)), vzero), vi1, vl2);
                    vl3 = _mm256_fmadd_pd(_mm256_max_pd(_mm256_mul_pd(q3, _mm256_fnmadd_pd(q3, vih3, vone)), vzero), vi1, vl3);
                }
                for (; a < a1; a++) {
                    const double* __restrict__ aa = A + a * R;
                    __m256d va = _mm256_set1_pd(aa[0]);
                    __m256d p0 = _mm256_mul_pd(va, _mm256_load_pd(Ut + t +  0));
                    __m256d p1 = _mm256_mul_pd(va, _mm256_load_pd(Ut + t +  4));
                    __m256d p2 = _mm256_mul_pd(va, _mm256_load_pd(Ut + t +  8));
                    __m256d p3 = _mm256_mul_pd(va, _mm256_load_pd(Ut + t + 12));
                    for (Py_ssize_t r = 1; r < R; r++) {
                        va = _mm256_set1_pd(aa[r]);
                        const double* __restrict__ ur = Ut + r * 64 + t;
                        p0 = _mm256_fmadd_pd(va, _mm256_load_pd(ur +  0), p0);
                        p1 = _mm256_fmadd_pd(va, _mm256_load_pd(ur +  4), p1);
                        p2 = _mm256_fmadd_pd(va, _mm256_load_pd(ur +  8), p2);
                        p3 = _mm256_fmadd_pd(va, _mm256_load_pd(ur + 12), p3);
                    }
                    __m256d vi = _mm256_set1_pd(row_invK[a]);
                    vl0 = _mm256_fmadd_pd(_mm256_max_pd(_mm256_mul_pd(p0, _mm256_fnmadd_pd(p0, vih0, vone)), vzero), vi, vl0);
                    vl1 = _mm256_fmadd_pd(_mm256_max_pd(_mm256_mul_pd(p1, _mm256_fnmadd_pd(p1, vih1, vone)), vzero), vi, vl1);
                    vl2 = _mm256_fmadd_pd(_mm256_max_pd(_mm256_mul_pd(p2, _mm256_fnmadd_pd(p2, vih2, vone)), vzero), vi, vl2);
                    vl3 = _mm256_fmadd_pd(_mm256_max_pd(_mm256_mul_pd(p3, _mm256_fnmadd_pd(p3, vih3, vone)), vzero), vi, vl3);
                }
                _mm256_store_pd(v_loc + t +  0, vl0);
                _mm256_store_pd(v_loc + t +  4, vl1);
                _mm256_store_pd(v_loc + t +  8, vl2);
                _mm256_store_pd(v_loc + t + 12, vl3);
            }
        }
    }
    #endif

    static void hapla_exp_var_tile_default(
        const double* __restrict__ A,
        const double* __restrict__ Ut,
        const double* __restrict__ row_invK,
        const double* __restrict__ inv_h_loc,
        Py_ssize_t M,
        Py_ssize_t ni,
        Py_ssize_t R,
        int has_h,
        double* __restrict__ v_loc
    ) {
        #if HAPLA_NEON
        float64x2_t vzero = vdupq_n_f64(0.0);
        float64x2_t vone = vdupq_n_f64(1.0);
        memset(v_loc, 0, 64u * sizeof(double));
        if (!has_h) {
            float64x2_t vhalf = vdupq_n_f64(0.5);
            for (Py_ssize_t a0 = 0; a0 < M; a0 += 256) {
                Py_ssize_t a1 = (a0 + 256 < M) ? (a0 + 256) : M;
                for (Py_ssize_t t = 0; t < ni; t += 8) {
                    float64x2_t vl0 = vld1q_f64(v_loc + t + 0), vl1 = vld1q_f64(v_loc + t + 2);
                    float64x2_t vl2 = vld1q_f64(v_loc + t + 4), vl3 = vld1q_f64(v_loc + t + 6);
                    Py_ssize_t a = a0;
                    for (; a + 2 <= a1; a += 2) {
                        const double* __restrict__ aa = A + a * R;
                        const double* __restrict__ ab = aa + R;
                        float64x2_t va = vdupq_n_f64(aa[0]);
                        float64x2_t vb = vdupq_n_f64(ab[0]);
                        float64x2_t u0 = vld1q_f64(Ut + t + 0), u1 = vld1q_f64(Ut + t + 2);
                        float64x2_t u2 = vld1q_f64(Ut + t + 4), u3 = vld1q_f64(Ut + t + 6);
                        float64x2_t p0 = vmulq_f64(va, u0), p1 = vmulq_f64(va, u1);
                        float64x2_t p2 = vmulq_f64(va, u2), p3 = vmulq_f64(va, u3);
                        float64x2_t q0 = vmulq_f64(vb, u0), q1 = vmulq_f64(vb, u1);
                        float64x2_t q2 = vmulq_f64(vb, u2), q3 = vmulq_f64(vb, u3);
                        for (Py_ssize_t q = 1; q < R; q++) {
                            va = vdupq_n_f64(aa[q]);
                            vb = vdupq_n_f64(ab[q]);
                            const double* __restrict__ uq = Ut + q * 64 + t;
                            u0 = vld1q_f64(uq + 0); p0 = vfmaq_f64(p0, va, u0); q0 = vfmaq_f64(q0, vb, u0);
                            u1 = vld1q_f64(uq + 2); p1 = vfmaq_f64(p1, va, u1); q1 = vfmaq_f64(q1, vb, u1);
                            u2 = vld1q_f64(uq + 4); p2 = vfmaq_f64(p2, va, u2); q2 = vfmaq_f64(q2, vb, u2);
                            u3 = vld1q_f64(uq + 6); p3 = vfmaq_f64(p3, va, u3); q3 = vfmaq_f64(q3, vb, u3);
                        }
                        float64x2_t vi0 = vdupq_n_f64(row_invK[a]);
                        vl0 = vfmaq_f64(vl0, vmaxnmq_f64(vmulq_f64(p0, vfmsq_f64(vone, p0, vhalf)), vzero), vi0);
                        vl1 = vfmaq_f64(vl1, vmaxnmq_f64(vmulq_f64(p1, vfmsq_f64(vone, p1, vhalf)), vzero), vi0);
                        vl2 = vfmaq_f64(vl2, vmaxnmq_f64(vmulq_f64(p2, vfmsq_f64(vone, p2, vhalf)), vzero), vi0);
                        vl3 = vfmaq_f64(vl3, vmaxnmq_f64(vmulq_f64(p3, vfmsq_f64(vone, p3, vhalf)), vzero), vi0);
                        float64x2_t vi1 = vdupq_n_f64(row_invK[a + 1]);
                        vl0 = vfmaq_f64(vl0, vmaxnmq_f64(vmulq_f64(q0, vfmsq_f64(vone, q0, vhalf)), vzero), vi1);
                        vl1 = vfmaq_f64(vl1, vmaxnmq_f64(vmulq_f64(q1, vfmsq_f64(vone, q1, vhalf)), vzero), vi1);
                        vl2 = vfmaq_f64(vl2, vmaxnmq_f64(vmulq_f64(q2, vfmsq_f64(vone, q2, vhalf)), vzero), vi1);
                        vl3 = vfmaq_f64(vl3, vmaxnmq_f64(vmulq_f64(q3, vfmsq_f64(vone, q3, vhalf)), vzero), vi1);
                    }
                    for (; a < a1; a++) {
                        const double* __restrict__ aa = A + a * R;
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
                        float64x2_t vinv = vdupq_n_f64(row_invK[a]);
                        vl0 = vfmaq_f64(vl0, vmaxnmq_f64(vmulq_f64(p0, vfmsq_f64(vone, p0, vhalf)), vzero), vinv);
                        vl1 = vfmaq_f64(vl1, vmaxnmq_f64(vmulq_f64(p1, vfmsq_f64(vone, p1, vhalf)), vzero), vinv);
                        vl2 = vfmaq_f64(vl2, vmaxnmq_f64(vmulq_f64(p2, vfmsq_f64(vone, p2, vhalf)), vzero), vinv);
                        vl3 = vfmaq_f64(vl3, vmaxnmq_f64(vmulq_f64(p3, vfmsq_f64(vone, p3, vhalf)), vzero), vinv);
                    }
                    vst1q_f64(v_loc + t + 0, vl0);
                    vst1q_f64(v_loc + t + 2, vl1);
                    vst1q_f64(v_loc + t + 4, vl2);
                    vst1q_f64(v_loc + t + 6, vl3);
                }
            }
        } else {
            for (Py_ssize_t a0 = 0; a0 < M; a0 += 256) {
                Py_ssize_t a1 = (a0 + 256 < M) ? (a0 + 256) : M;
                for (Py_ssize_t t = 0; t < ni; t += 8) {
                    float64x2_t vih0 = vld1q_f64(inv_h_loc + t + 0), vih1 = vld1q_f64(inv_h_loc + t + 2);
                    float64x2_t vih2 = vld1q_f64(inv_h_loc + t + 4), vih3 = vld1q_f64(inv_h_loc + t + 6);
                    float64x2_t vl0 = vld1q_f64(v_loc + t + 0), vl1 = vld1q_f64(v_loc + t + 2);
                    float64x2_t vl2 = vld1q_f64(v_loc + t + 4), vl3 = vld1q_f64(v_loc + t + 6);
                    Py_ssize_t a = a0;
                    for (; a + 2 <= a1; a += 2) {
                        const double* __restrict__ aa = A + a * R;
                        const double* __restrict__ ab = aa + R;
                        float64x2_t va = vdupq_n_f64(aa[0]);
                        float64x2_t vb = vdupq_n_f64(ab[0]);
                        float64x2_t u = vld1q_f64(Ut + t + 0);
                        float64x2_t p0 = vmulq_f64(va, u), q0 = vmulq_f64(vb, u);
                        u = vld1q_f64(Ut + t + 2);
                        float64x2_t p1 = vmulq_f64(va, u), q1 = vmulq_f64(vb, u);
                        u = vld1q_f64(Ut + t + 4);
                        float64x2_t p2 = vmulq_f64(va, u), q2 = vmulq_f64(vb, u);
                        u = vld1q_f64(Ut + t + 6);
                        float64x2_t p3 = vmulq_f64(va, u), q3 = vmulq_f64(vb, u);
                        for (Py_ssize_t q = 1; q < R; q++) {
                            va = vdupq_n_f64(aa[q]);
                            vb = vdupq_n_f64(ab[q]);
                            const double* __restrict__ uq = Ut + q * 64 + t;
                            u = vld1q_f64(uq + 0); p0 = vfmaq_f64(p0, va, u); q0 = vfmaq_f64(q0, vb, u);
                            u = vld1q_f64(uq + 2); p1 = vfmaq_f64(p1, va, u); q1 = vfmaq_f64(q1, vb, u);
                            u = vld1q_f64(uq + 4); p2 = vfmaq_f64(p2, va, u); q2 = vfmaq_f64(q2, vb, u);
                            u = vld1q_f64(uq + 6); p3 = vfmaq_f64(p3, va, u); q3 = vfmaq_f64(q3, vb, u);
                        }
                        float64x2_t vi0 = vdupq_n_f64(row_invK[a]);
                        float64x2_t vi1 = vdupq_n_f64(row_invK[a + 1]);
                        vl0 = vfmaq_f64(vl0, vmaxnmq_f64(vmulq_f64(p0, vfmsq_f64(vone, p0, vih0)), vzero), vi0);
                        vl1 = vfmaq_f64(vl1, vmaxnmq_f64(vmulq_f64(p1, vfmsq_f64(vone, p1, vih1)), vzero), vi0);
                        vl2 = vfmaq_f64(vl2, vmaxnmq_f64(vmulq_f64(p2, vfmsq_f64(vone, p2, vih2)), vzero), vi0);
                        vl3 = vfmaq_f64(vl3, vmaxnmq_f64(vmulq_f64(p3, vfmsq_f64(vone, p3, vih3)), vzero), vi0);
                        vl0 = vfmaq_f64(vl0, vmaxnmq_f64(vmulq_f64(q0, vfmsq_f64(vone, q0, vih0)), vzero), vi1);
                        vl1 = vfmaq_f64(vl1, vmaxnmq_f64(vmulq_f64(q1, vfmsq_f64(vone, q1, vih1)), vzero), vi1);
                        vl2 = vfmaq_f64(vl2, vmaxnmq_f64(vmulq_f64(q2, vfmsq_f64(vone, q2, vih2)), vzero), vi1);
                        vl3 = vfmaq_f64(vl3, vmaxnmq_f64(vmulq_f64(q3, vfmsq_f64(vone, q3, vih3)), vzero), vi1);
                    }
                    for (; a < a1; a++) {
                        const double* __restrict__ aa = A + a * R;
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
                        float64x2_t vinv = vdupq_n_f64(row_invK[a]);
                        vl0 = vfmaq_f64(vl0, vmaxnmq_f64(vmulq_f64(p0, vfmsq_f64(vone, p0, vih0)), vzero), vinv);
                        vl1 = vfmaq_f64(vl1, vmaxnmq_f64(vmulq_f64(p1, vfmsq_f64(vone, p1, vih1)), vzero), vinv);
                        vl2 = vfmaq_f64(vl2, vmaxnmq_f64(vmulq_f64(p2, vfmsq_f64(vone, p2, vih2)), vzero), vinv);
                        vl3 = vfmaq_f64(vl3, vmaxnmq_f64(vmulq_f64(p3, vfmsq_f64(vone, p3, vih3)), vzero), vinv);
                    }
                    vst1q_f64(v_loc + t + 0, vl0);
                    vst1q_f64(v_loc + t + 2, vl1);
                    vst1q_f64(v_loc + t + 4, vl2);
                    vst1q_f64(v_loc + t + 6, vl3);
                }
            }
        }
        #else
        double p[64];
        memset(v_loc, 0, 64u * sizeof(double));
        for (Py_ssize_t a = 0; a < M; a++) {
            const double* __restrict__ aa = A + a * R;
            double invK = row_invK[a];
            if (invK == 0.0) continue;
            double a0 = aa[0];
            for (Py_ssize_t t = 0; t < ni; t++) p[t] = a0 * Ut[t];
            for (Py_ssize_t q = 1; q < R; q++) {
                double aq = aa[q];
                const double* __restrict__ uq = Ut + q * 64;
                for (Py_ssize_t t = 0; t < ni; t++) p[t] += aq * uq[t];
            }
            if (!has_h) {
                for (Py_ssize_t t = 0; t < ni; t++) {
                    double val = p[t] * (1.0 - 0.5 * p[t]);
                    if (val > 0.0) v_loc[t] += val * invK;
                }
            } else {
                for (Py_ssize_t t = 0; t < ni; t++) {
                    double val = p[t] * (1.0 - p[t] * inv_h_loc[t]);
                    if (val > 0.0) v_loc[t] += val * invK;
                }
            }
        }
        #endif
    }

    static int hapla_eval_windows(
        const uint8_t* __restrict__ Z,
        const int64_t* __restrict__ c_off,
        const int64_t* __restrict__ win_idx,
        Py_ssize_t n_win,
        const double* __restrict__ U,
        Py_ssize_t N,
        Py_ssize_t R,
        const double* __restrict__ h,
        double* __restrict__ v,
        double* __restrict__ B_acc,
        double* __restrict__ ATA_acc,
        int use_avx512,
        int use_avx2,
        int use_avx2_fma
    ) {
        if (n_win <= 0 || N <= 0 || R <= 0) return 0;

        // Pre-scan batch sizing so workspace is allocated once per call
        Py_ssize_t max_bm = 0, max_bw = 0;
        for (Py_ssize_t beg = 0; beg < n_win; ) {
            Py_ssize_t acc_m = 0, end = beg;
            while (end < n_win) {
                Py_ssize_t w = win_idx[end];
                Py_ssize_t kw = c_off[w + 1] - c_off[w];
                if (end > beg && acc_m + kw > 4096) break;
                acc_m += kw;
                end++;
            }
            if (acc_m > max_bm) max_bm = acc_m;
            if (end - beg > max_bw) max_bw = end - beg;
            beg = end;
        }
        if (max_bm == 0) return 0;

        double* A = (double*)malloc((size_t)max_bm * (size_t)R * sizeof(double));
        double* row_invK = (double*)malloc((size_t)max_bm * sizeof(double));
        int64_t* loc_off = (int64_t*)malloc((size_t)(max_bw + 1) * sizeof(int64_t));
        Py_ssize_t n_tiles = (N + 63) / 64;
        int n_thr_max = 1;
        #ifdef _OPENMP
        n_thr_max = omp_get_max_threads();
        int tlim_w = omp_get_thread_limit();
        if (tlim_w > 0 && tlim_w < n_thr_max) n_thr_max = tlim_w;
        if (n_thr_max < 1) n_thr_max = 1;
        #endif
        int n_thr_v = ((Py_ssize_t)n_thr_max > n_tiles) ? (int)n_tiles : n_thr_max;

        // Pre-pack Ut_all / inv_h_all once across all batches when bounded by 16 MiB
        int use_ut_all = (
            (size_t)n_tiles * (size_t)R * 64u * sizeof(double) <= 16u * 1024u * 1024u
        );
        void* Ut_all_raw = NULL;
        double* Ut_all = NULL;
        void* inv_h_all_raw = NULL;
        double* inv_h_all = NULL;
        uint8_t* tile_any_obs = NULL;
        void* Ut_raw = NULL;
        double* Ut_heap = NULL;
        if (use_ut_all) {
            Ut_all_raw = malloc((size_t)n_tiles * (size_t)R * 64u * sizeof(double) + 64u);
            if (Ut_all_raw) {
                Ut_all = (double*)(((uintptr_t)Ut_all_raw + 63u) & ~(uintptr_t)63u);
            }
            if (h != NULL) {
                inv_h_all_raw = malloc((size_t)n_tiles * 64u * sizeof(double) + 64u);
                tile_any_obs = (uint8_t*)malloc((size_t)n_tiles);
                if (inv_h_all_raw) {
                    inv_h_all = (double*)(((uintptr_t)inv_h_all_raw + 63u) & ~(uintptr_t)63u);
                }
            }
        } else if (R > 64) {
            Ut_raw = malloc((size_t)n_thr_v * (size_t)R * 64u * sizeof(double) + 64u);
            if (Ut_raw) {
                Ut_heap = (double*)(((uintptr_t)Ut_raw + 63u) & ~(uintptr_t)63u);
            }
        }
        Py_ssize_t max_nb = (max_bm + 255) / 256;
        double* ata_part = NULL;
        if (
            ATA_acc != NULL && max_nb >= 2
            && (size_t)max_nb * (size_t)R * (size_t)R * sizeof(double) <= 8u * 1024u * 1024u
        ) {
            ata_part = (double*)malloc((size_t)max_nb * (size_t)R * (size_t)R * sizeof(double));
        }
        if (
            !A || !row_invK || !loc_off
            || (use_ut_all && (!Ut_all_raw || (h != NULL && (!inv_h_all_raw || !tile_any_obs))))
            || (!use_ut_all && R > 64 && !Ut_raw)
        ) {
            free(A); free(row_invK); free(loc_off);
            free(Ut_all_raw); free(inv_h_all_raw); free(tile_any_obs);
            free(Ut_raw); free(ata_part);
            return -1;
        }

        if (use_ut_all) {
            int par_ut = (n_tiles >= 4 && N * R >= 4096);
            (void)par_ut;
            #pragma omp parallel for schedule(static) num_threads(n_thr_v) if (par_ut)
            for (Py_ssize_t tb = 0; tb < n_tiles; tb++) {
                Py_ssize_t i0 = tb * 64;
                Py_ssize_t ni = (N - i0 < 64) ? (N - i0) : 64;
                double* Ut = Ut_all + tb * R * 64;
                if (h == NULL) {
                    for (Py_ssize_t q = 0; q < R; q++) {
                        double* __restrict__ uq = Ut + q * 64;
                        for (Py_ssize_t t = 0; t < ni; t++) uq[t] = U[(i0 + t) * R + q];
                        for (Py_ssize_t t = ni; t < 64; t++) uq[t] = 0.0;
                    }
                } else {
                    double* inv_hl = inv_h_all + tb * 64;
                    uint8_t any_obs = 0;
                    for (Py_ssize_t t = 0; t < ni; t++) {
                        double ht = h[i0 + t];
                        inv_hl[t] = (ht > 0.0) ? (1.0 / ht) : 0.0;
                        if (ht > 0.0) any_obs = 1;
                    }
                    for (Py_ssize_t t = ni; t < 64; t++) inv_hl[t] = 0.0;
                    tile_any_obs[tb] = any_obs;
                    if (any_obs) {
                        for (Py_ssize_t q = 0; q < R; q++) {
                            double* __restrict__ uq = Ut + q * 64;
                            for (Py_ssize_t t = 0; t < ni; t++) {
                                uq[t] = (h[i0 + t] > 0.0) ? U[(i0 + t) * R + q] : 0.0;
                            }
                            for (Py_ssize_t t = ni; t < 64; t++) uq[t] = 0.0;
                        }
                    }
                }
            }
        }

        (void)use_avx512;
        (void)use_avx2;
        (void)use_avx2_fma;
        int bad = 0;

        for (Py_ssize_t beg = 0; beg < n_win; ) {
            Py_ssize_t bm = 0, end = beg;
            loc_off[0] = 0;
            while (end < n_win) {
                Py_ssize_t w = win_idx[end];
                Py_ssize_t kw = c_off[w + 1] - c_off[w];
                if (end > beg && bm + kw > 4096) break;
                bm += kw;
                end++;
                loc_off[end - beg] = bm;
            }
            Py_ssize_t bw = end - beg;
            if (bm == 0) { beg = end; continue; }

            // 1. Project A_w = X_w U with 4-window U-reuse per thread slice
            int par_p = (bw >= 2 && bw * N * R >= 262144);
            int nt_p = par_p ? (((Py_ssize_t)n_thr_max > bw) ? (int)bw : n_thr_max) : 1;
            (void)par_p;
            #pragma omp parallel num_threads(nt_p) reduction(|:bad) if (par_p)
            {
                int tid = 0, team = 1;
                #ifdef _OPENMP
                tid = omp_get_thread_num();
                team = omp_get_num_threads();
                #endif
                Py_ssize_t m0 = ((Py_ssize_t)tid * bw) / team;
                Py_ssize_t m1 = ((Py_ssize_t)(tid + 1) * bw) / team;
                Py_ssize_t m = m0;
                int loc_bad = 0;
                while (m + 4 <= m1) {
                    Py_ssize_t c0 = loc_off[m + 0], K0 = loc_off[m + 1] - c0;
                    Py_ssize_t c1 = loc_off[m + 1], K1 = loc_off[m + 2] - c1;
                    Py_ssize_t c2 = loc_off[m + 2], K2 = loc_off[m + 3] - c2;
                    Py_ssize_t c3 = loc_off[m + 3], K3 = loc_off[m + 4] - c3;
                    if (K0 > 0 && K1 > 0 && K2 > 0 && K3 > 0) {
                        double i0 = 1.0 / (double)K0, i1 = 1.0 / (double)K1;
                        double i2 = 1.0 / (double)K2, i3 = 1.0 / (double)K3;
                        for (Py_ssize_t k = 0; k < K0; k++) row_invK[c0 + k] = i0;
                        for (Py_ssize_t k = 0; k < K1; k++) row_invK[c1 + k] = i1;
                        for (Py_ssize_t k = 0; k < K2; k++) row_invK[c2 + k] = i2;
                        for (Py_ssize_t k = 0; k < K3; k++) row_invK[c3 + k] = i3;
                        double* Aw0 = A + c0 * R;
                        double* Aw1 = A + c1 * R;
                        double* Aw2 = A + c2 * R;
                        double* Aw3 = A + c3 * R;
                        memset(Aw0, 0, (size_t)(K0 + K1 + K2 + K3) * (size_t)R * sizeof(double));
                        const uint8_t* z0 = Z + win_idx[beg + m + 0] * (2 * N);
                        const uint8_t* z1 = Z + win_idx[beg + m + 1] * (2 * N);
                        const uint8_t* z2 = Z + win_idx[beg + m + 2] * (2 * N);
                        const uint8_t* z3 = Z + win_idx[beg + m + 3] * (2 * N);
                        #if HAPLA_AVX512
                        if (use_avx512 && R > 4) {
                            loc_bad |= hapla_proj_win4_avx512(
                                z0, z1, z2, z3, U, N, R, K0, K1, K2, K3, Aw0, Aw1, Aw2, Aw3);
                        } else
                        #endif
                        #if HAPLA_AVX2
                        if (use_avx2) {
                            loc_bad |= hapla_proj_win4_avx2(
                                z0, z1, z2, z3, U, N, R, K0, K1, K2, K3, Aw0, Aw1, Aw2, Aw3);
                        } else
                        #endif
                        {
                            loc_bad |= hapla_proj_win4_default(
                                z0, z1, z2, z3, U, N, R, K0, K1, K2, K3, Aw0, Aw1, Aw2, Aw3);
                        }
                        m += 4;
                    } else {
                        break;
                    }
                }
                for (; m < m1; m++) {
                    Py_ssize_t cw = loc_off[m];
                    Py_ssize_t K = loc_off[m + 1] - cw;
                    if (K == 0) continue;
                    double invK = 1.0 / (double)K;
                    for (Py_ssize_t k = 0; k < K; k++) row_invK[cw + k] = invK;
                    double* Aw = A + cw * R;
                    memset(Aw, 0, (size_t)K * (size_t)R * sizeof(double));
                    const uint8_t* zw = Z + win_idx[beg + m] * (2 * N);
                    #if HAPLA_AVX512
                    if (use_avx512 && R > 4) {
                        loc_bad |= hapla_proj_win_avx512(zw, U, N, R, K, Aw);
                    } else
                    #endif
                    #if HAPLA_AVX2
                    if (use_avx2) {
                        loc_bad |= hapla_proj_win_avx2(zw, U, N, R, K, Aw);
                    } else
                    #endif
                    {
                        loc_bad |= hapla_proj_win_default(zw, U, N, R, K, Aw);
                    }
                }
                bad |= loc_bad;
            }
            if (bad) break;

            // 2. Optional tiled sparse backprojection B_acc += sum_w (1/K_w) X_w' A_w
            if (B_acc != NULL) {
                int par_b = (n_tiles >= 2 && bw * N * R >= 262144);
                (void)par_b;
                #pragma omp parallel for schedule(static) num_threads(n_thr_v) if (par_b)
                for (Py_ssize_t tb = 0; tb < n_tiles; tb++) {
                    Py_ssize_t i0 = tb * 64;
                    Py_ssize_t ni = (N - i0 < 64) ? (N - i0) : 64;
                    #if HAPLA_AVX512
                    if (use_avx512 && R > 4) {
                        hapla_backproj_tile_avx512(
                            Z, win_idx + beg, loc_off, A, row_invK, bw, N, R, i0, ni, B_acc);
                    } else
                    #endif
                    #if HAPLA_AVX2
                    if (use_avx2) {
                        hapla_backproj_tile_avx2(
                            Z, win_idx + beg, loc_off, A, row_invK, bw, N, R, i0, ni, B_acc);
                    } else
                    #endif
                    {
                        hapla_backproj_tile_default(
                            Z, win_idx + beg, loc_off, A, row_invK, bw, N, R, i0, ni, B_acc);
                    }
                }
            }

            // 3. Optional ATA_acc += sum_w (1/K_w) A_w' A_w with fixed 256-row reduction tree
            if (ATA_acc != NULL) {
                Py_ssize_t nb = (bm + 255) / 256;
                if (ata_part != NULL && nb >= 2 && bm * R * R >= 65536) {
                    int par_ata = (n_thr_max > 1);
                    int nt_ata = ((Py_ssize_t)n_thr_max > nb) ? (int)nb : n_thr_max;
                    (void)par_ata; (void)nt_ata;
                    #pragma omp parallel for schedule(static) num_threads(nt_ata) if (par_ata)
                    for (Py_ssize_t b = 0; b < nb; b++) {
                        double* ap_b = ata_part + b * R * R;
                        memset(ap_b, 0, (size_t)R * (size_t)R * sizeof(double));
                        Py_ssize_t o0 = b * 256;
                        Py_ssize_t o1 = (o0 + 256 < bm) ? (o0 + 256) : bm;
                        for (Py_ssize_t off = o0; off < o1; off++) {
                            double invK = row_invK[off];
                            const double* __restrict__ ap = A + off * R;
                            for (Py_ssize_t q = 0; q < R; q++) {
                                double sv = invK * ap[q];
                                double* __restrict__ rq = ap_b + q * R;
                                for (Py_ssize_t j = q; j < R; j++) {
                                    rq[j] += sv * ap[j];
                                }
                            }
                        }
                    }
                    for (Py_ssize_t b = 0; b < nb; b++) {
                        const double* ap_b = ata_part + b * R * R;
                        for (Py_ssize_t q = 0; q < R; q++) {
                            double* __restrict__ dst = ATA_acc + q * R;
                            const double* __restrict__ src = ap_b + q * R;
                            for (Py_ssize_t j = q; j < R; j++) dst[j] += src[j];
                        }
                    }
                } else {
                    for (Py_ssize_t off = 0; off < bm; off++) {
                        double invK = row_invK[off];
                        const double* __restrict__ ap = A + off * R;
                        for (Py_ssize_t q = 0; q < R; q++) {
                            double sv = invK * ap[q];
                            double* __restrict__ rq = ATA_acc + q * R;
                            for (Py_ssize_t j = q; j < R; j++) {
                                rq[j] += sv * ap[j];
                            }
                        }
                    }
                }
            }

            // 4. Fused L1-tiled expected variance accumulation
            int par_v = (n_tiles >= 2 && bm * N * R >= 262144);
            (void)par_v;
            #pragma omp parallel num_threads(n_thr_v) if (par_v)
            {
                int tid = 0;
                #ifdef _OPENMP
                tid = omp_get_thread_num();
                #endif
                HAPLA_ALIGN(64) double Ut_stack[64 * 64];
                double* Ut_tmp = (R <= 64) ? Ut_stack : (Ut_heap + (size_t)tid * (size_t)R * 64u);
                HAPLA_ALIGN(64) double v_loc[64];
                HAPLA_ALIGN(64) double inv_h_tmp[64];
                #pragma omp for schedule(static)
                for (Py_ssize_t tb = 0; tb < n_tiles; tb++) {
                    Py_ssize_t i0 = tb * 64;
                    Py_ssize_t ni = (N - i0 < 64) ? (N - i0) : 64;
                    if (h == NULL) {
                        const double* Ut = use_ut_all ? (Ut_all + tb * R * 64) : Ut_tmp;
                        if (!use_ut_all) {
                            for (Py_ssize_t q = 0; q < R; q++) {
                                double* __restrict__ uq = Ut_tmp + q * 64;
                                for (Py_ssize_t t = 0; t < ni; t++) uq[t] = U[(i0 + t) * R + q];
                                for (Py_ssize_t t = ni; t < 64; t++) uq[t] = 0.0;
                            }
                        }
                        #if HAPLA_AVX512
                        if (use_avx512) {
                            hapla_exp_var_complete_avx512(A, Ut, row_invK, bm, ni, R, v_loc);
                        } else
                        #endif
                        #if HAPLA_AVX2_FMA
                        if (use_avx2_fma) {
                            hapla_exp_var_complete_avx2(A, Ut, row_invK, bm, ni, R, v_loc);
                        } else
                        #endif
                        {
                            hapla_exp_var_tile_default(
                                A, Ut, row_invK, NULL, bm, ni, R, 0, v_loc);
                        }
                        for (Py_ssize_t t = 0; t < ni; t++) v[i0 + t] += v_loc[t];
                    } else {
                        int any_obs = 0;
                        const double* inv_h_loc = inv_h_tmp;
                        const double* Ut = Ut_tmp;
                        if (use_ut_all) {
                            any_obs = (int)tile_any_obs[tb];
                            inv_h_loc = inv_h_all + tb * 64;
                            Ut = Ut_all + tb * R * 64;
                        } else {
                            for (Py_ssize_t t = 0; t < ni; t++) {
                                double ht = h[i0 + t];
                                inv_h_tmp[t] = (ht > 0.0) ? (1.0 / ht) : 0.0;
                                if (ht > 0.0) any_obs = 1;
                            }
                            for (Py_ssize_t t = ni; t < 64; t++) inv_h_tmp[t] = 0.0;
                            if (any_obs) {
                                // Zero Ut where h <= 0 so max(p*(1 - p*inv_h), 0) is IEEE-754 exact
                                for (Py_ssize_t q = 0; q < R; q++) {
                                    double* __restrict__ uq = Ut_tmp + q * 64;
                                    for (Py_ssize_t t = 0; t < ni; t++) {
                                        uq[t] = (h[i0 + t] > 0.0) ? U[(i0 + t) * R + q] : 0.0;
                                    }
                                    for (Py_ssize_t t = ni; t < 64; t++) uq[t] = 0.0;
                                }
                            }
                        }
                        if (any_obs) {
                            #if HAPLA_AVX512
                            if (use_avx512) {
                                hapla_exp_var_missing_avx512(
                                    A, Ut, row_invK, inv_h_loc, bm, ni, R, v_loc);
                            } else
                            #endif
                            #if HAPLA_AVX2_FMA
                            if (use_avx2_fma) {
                                hapla_exp_var_missing_avx2(
                                    A, Ut, row_invK, inv_h_loc, bm, ni, R, v_loc);
                            } else
                            #endif
                            {
                                hapla_exp_var_tile_default(
                                    A, Ut, row_invK, inv_h_loc, bm, ni, R, 1, v_loc);
                            }
                            for (Py_ssize_t t = 0; t < ni; t++) v[i0 + t] += v_loc[t];
                        }
                    }
                }
            }
            beg = end;
        }

        if (!bad && ATA_acc != NULL) {
            for (Py_ssize_t q = 0; q < R; q++) {
                for (Py_ssize_t j = q + 1; j < R; j++) {
                    ATA_acc[j * R + q] = ATA_acc[q * R + j];
                }
            }
        }

        free(A); free(row_invK); free(loc_off);
        free(Ut_all_raw); free(inv_h_all_raw); free(tile_any_obs);
        free(Ut_raw); free(ata_part);
        return bad ? 1 : 0;
    }

    // -------------------------------------------------------------------------
    // Packed 48x64 outer-product symmetric rank-2k, symMatMul, correlation, MGS
    // -------------------------------------------------------------------------

    static inline void hapla_r2k_pack_block(
        const double* HAPLA_RESTRICT M,
        Py_ssize_t nrows,
        Py_ssize_t k0,
        Py_ssize_t kb,
        Py_ssize_t ld,
        double* HAPLA_RESTRICT dst
    ) {
        for (Py_ssize_t k = 0; k < kb; k++) {
            double* HAPLA_RESTRICT dk = dst + k * 48;
            for (Py_ssize_t r = 0; r < nrows; r++) {
                dk[r] = M[r * ld + k0 + k];
            }
            for (Py_ssize_t r = nrows; r < 48; r++) {
                dk[r] = 0.0;
            }
        }
    }

    #if HAPLA_AVX512
    HAPLA_TARGET_AVX512
    static void hapla_r2k_outer_avx512(
        const double* HAPLA_RESTRICT Pp,
        const double* HAPLA_RESTRICT Qp,
        double (* HAPLA_RESTRICT buf)[48],
        Py_ssize_t ni,
        Py_ssize_t nj,
        Py_ssize_t kb
    ) {
        for (Py_ssize_t r = 0; r < ni; r += 8) {
            Py_ssize_t nr = (ni - r < 8) ? (ni - r) : 8;
            for (Py_ssize_t c = 0; c < nj; c += 16) {
                __m512d c00 = _mm512_load_pd(buf[r + 0] + c + 0), c01 = _mm512_load_pd(buf[r + 0] + c + 8);
                __m512d c10 = (nr > 1) ? _mm512_load_pd(buf[r + 1] + c + 0) : _mm512_setzero_pd();
                __m512d c11 = (nr > 1) ? _mm512_load_pd(buf[r + 1] + c + 8) : _mm512_setzero_pd();
                __m512d c20 = (nr > 2) ? _mm512_load_pd(buf[r + 2] + c + 0) : _mm512_setzero_pd();
                __m512d c21 = (nr > 2) ? _mm512_load_pd(buf[r + 2] + c + 8) : _mm512_setzero_pd();
                __m512d c30 = (nr > 3) ? _mm512_load_pd(buf[r + 3] + c + 0) : _mm512_setzero_pd();
                __m512d c31 = (nr > 3) ? _mm512_load_pd(buf[r + 3] + c + 8) : _mm512_setzero_pd();
                __m512d c40 = (nr > 4) ? _mm512_load_pd(buf[r + 4] + c + 0) : _mm512_setzero_pd();
                __m512d c41 = (nr > 4) ? _mm512_load_pd(buf[r + 4] + c + 8) : _mm512_setzero_pd();
                __m512d c50 = (nr > 5) ? _mm512_load_pd(buf[r + 5] + c + 0) : _mm512_setzero_pd();
                __m512d c51 = (nr > 5) ? _mm512_load_pd(buf[r + 5] + c + 8) : _mm512_setzero_pd();
                __m512d c60 = (nr > 6) ? _mm512_load_pd(buf[r + 6] + c + 0) : _mm512_setzero_pd();
                __m512d c61 = (nr > 6) ? _mm512_load_pd(buf[r + 6] + c + 8) : _mm512_setzero_pd();
                __m512d c70 = (nr > 7) ? _mm512_load_pd(buf[r + 7] + c + 0) : _mm512_setzero_pd();
                __m512d c71 = (nr > 7) ? _mm512_load_pd(buf[r + 7] + c + 8) : _mm512_setzero_pd();
                for (Py_ssize_t k = 0; k < kb; k++) {
                    const double* HAPLA_RESTRICT pk = Pp + k * 48 + r;
                    const double* HAPLA_RESTRICT qk = Qp + k * 48 + c;
                    __m512d b0 = _mm512_load_pd(qk + 0);
                    __m512d b1 = _mm512_load_pd(qk + 8);
                    __m512d a;
                    a = _mm512_set1_pd(pk[0]); c00 = _mm512_fmadd_pd(a, b0, c00); c01 = _mm512_fmadd_pd(a, b1, c01);
                    a = _mm512_set1_pd(pk[1]); c10 = _mm512_fmadd_pd(a, b0, c10); c11 = _mm512_fmadd_pd(a, b1, c11);
                    a = _mm512_set1_pd(pk[2]); c20 = _mm512_fmadd_pd(a, b0, c20); c21 = _mm512_fmadd_pd(a, b1, c21);
                    a = _mm512_set1_pd(pk[3]); c30 = _mm512_fmadd_pd(a, b0, c30); c31 = _mm512_fmadd_pd(a, b1, c31);
                    a = _mm512_set1_pd(pk[4]); c40 = _mm512_fmadd_pd(a, b0, c40); c41 = _mm512_fmadd_pd(a, b1, c41);
                    a = _mm512_set1_pd(pk[5]); c50 = _mm512_fmadd_pd(a, b0, c50); c51 = _mm512_fmadd_pd(a, b1, c51);
                    a = _mm512_set1_pd(pk[6]); c60 = _mm512_fmadd_pd(a, b0, c60); c61 = _mm512_fmadd_pd(a, b1, c61);
                    a = _mm512_set1_pd(pk[7]); c70 = _mm512_fmadd_pd(a, b0, c70); c71 = _mm512_fmadd_pd(a, b1, c71);
                }
                _mm512_store_pd(buf[r + 0] + c + 0, c00); _mm512_store_pd(buf[r + 0] + c + 8, c01);
                if (nr > 1) { _mm512_store_pd(buf[r + 1] + c + 0, c10); _mm512_store_pd(buf[r + 1] + c + 8, c11); }
                if (nr > 2) { _mm512_store_pd(buf[r + 2] + c + 0, c20); _mm512_store_pd(buf[r + 2] + c + 8, c21); }
                if (nr > 3) { _mm512_store_pd(buf[r + 3] + c + 0, c30); _mm512_store_pd(buf[r + 3] + c + 8, c31); }
                if (nr > 4) { _mm512_store_pd(buf[r + 4] + c + 0, c40); _mm512_store_pd(buf[r + 4] + c + 8, c41); }
                if (nr > 5) { _mm512_store_pd(buf[r + 5] + c + 0, c50); _mm512_store_pd(buf[r + 5] + c + 8, c51); }
                if (nr > 6) { _mm512_store_pd(buf[r + 6] + c + 0, c60); _mm512_store_pd(buf[r + 6] + c + 8, c61); }
                if (nr > 7) { _mm512_store_pd(buf[r + 7] + c + 0, c70); _mm512_store_pd(buf[r + 7] + c + 8, c71); }
            }
        }
    }
    #endif

    #if HAPLA_AVX2_FMA
    HAPLA_TARGET_AVX2_FMA
    static void hapla_r2k_outer_avx2(
        const double* HAPLA_RESTRICT Pp,
        const double* HAPLA_RESTRICT Qp,
        double (* HAPLA_RESTRICT buf)[48],
        Py_ssize_t ni,
        Py_ssize_t nj,
        Py_ssize_t kb
    ) {
        for (Py_ssize_t r = 0; r < ni; r += 4) {
            Py_ssize_t nr = (ni - r < 4) ? (ni - r) : 4;
            for (Py_ssize_t c = 0; c < nj; c += 8) {
                __m256d c00 = _mm256_load_pd(buf[r + 0] + c + 0), c01 = _mm256_load_pd(buf[r + 0] + c + 4);
                __m256d c10 = (nr > 1) ? _mm256_load_pd(buf[r + 1] + c + 0) : _mm256_setzero_pd();
                __m256d c11 = (nr > 1) ? _mm256_load_pd(buf[r + 1] + c + 4) : _mm256_setzero_pd();
                __m256d c20 = (nr > 2) ? _mm256_load_pd(buf[r + 2] + c + 0) : _mm256_setzero_pd();
                __m256d c21 = (nr > 2) ? _mm256_load_pd(buf[r + 2] + c + 4) : _mm256_setzero_pd();
                __m256d c30 = (nr > 3) ? _mm256_load_pd(buf[r + 3] + c + 0) : _mm256_setzero_pd();
                __m256d c31 = (nr > 3) ? _mm256_load_pd(buf[r + 3] + c + 4) : _mm256_setzero_pd();
                for (Py_ssize_t k = 0; k < kb; k++) {
                    const double* HAPLA_RESTRICT pk = Pp + k * 48 + r;
                    const double* HAPLA_RESTRICT qk = Qp + k * 48 + c;
                    __m256d b0 = _mm256_load_pd(qk + 0);
                    __m256d b1 = _mm256_load_pd(qk + 4);
                    __m256d a;
                    a = _mm256_set1_pd(pk[0]); c00 = _mm256_fmadd_pd(a, b0, c00); c01 = _mm256_fmadd_pd(a, b1, c01);
                    a = _mm256_set1_pd(pk[1]); c10 = _mm256_fmadd_pd(a, b0, c10); c11 = _mm256_fmadd_pd(a, b1, c11);
                    a = _mm256_set1_pd(pk[2]); c20 = _mm256_fmadd_pd(a, b0, c20); c21 = _mm256_fmadd_pd(a, b1, c21);
                    a = _mm256_set1_pd(pk[3]); c30 = _mm256_fmadd_pd(a, b0, c30); c31 = _mm256_fmadd_pd(a, b1, c31);
                }
                _mm256_store_pd(buf[r + 0] + c + 0, c00); _mm256_store_pd(buf[r + 0] + c + 4, c01);
                if (nr > 1) { _mm256_store_pd(buf[r + 1] + c + 0, c10); _mm256_store_pd(buf[r + 1] + c + 4, c11); }
                if (nr > 2) { _mm256_store_pd(buf[r + 2] + c + 0, c20); _mm256_store_pd(buf[r + 2] + c + 4, c21); }
                if (nr > 3) { _mm256_store_pd(buf[r + 3] + c + 0, c30); _mm256_store_pd(buf[r + 3] + c + 4, c31); }
            }
        }
    }
    #endif

    static inline void hapla_r2k_gemm(
        const double* P,
        const double* Q,
        double (* HAPLA_RESTRICT buf)[48],
        Py_ssize_t ni,
        Py_ssize_t nj,
        Py_ssize_t K,
        Py_ssize_t ldP,
        Py_ssize_t ldQ,
        int simd_lvl
    ) {
        (void)simd_lvl;
        HAPLA_ALIGN(64) double Pp[64 * 48];
        HAPLA_ALIGN(64) double Qp[64 * 48];
        for (Py_ssize_t k0 = 0; k0 < K; k0 += 64) {
            Py_ssize_t kb = (K - k0 < 64) ? (K - k0) : 64;
            hapla_r2k_pack_block(P, ni, k0, kb, ldP, Pp);
            hapla_r2k_pack_block(Q, nj, k0, kb, ldQ, Qp);
            #if HAPLA_AVX512
            if (simd_lvl >= 2) {
                hapla_r2k_outer_avx512(Pp, Qp, buf, ni, nj, kb);
                continue;
            }
            #endif
            #if HAPLA_AVX2_FMA
            if (simd_lvl >= 1) {
                hapla_r2k_outer_avx2(Pp, Qp, buf, ni, nj, kb);
                continue;
            }
            #endif
            #if HAPLA_NEON
            for (Py_ssize_t r = 0; r < ni; r += 4) {
                Py_ssize_t nr = (ni - r < 4) ? (ni - r) : 4;
                for (Py_ssize_t c = 0; c < nj; c += 8) {
                    float64x2_t z = vdupq_n_f64(0.0);
                    float64x2_t c00 = vld1q_f64(buf[r + 0] + c + 0), c01 = vld1q_f64(buf[r + 0] + c + 2);
                    float64x2_t c02 = vld1q_f64(buf[r + 0] + c + 4), c03 = vld1q_f64(buf[r + 0] + c + 6);
                    float64x2_t c10 = (nr > 1) ? vld1q_f64(buf[r + 1] + c + 0) : z;
                    float64x2_t c11 = (nr > 1) ? vld1q_f64(buf[r + 1] + c + 2) : z;
                    float64x2_t c12 = (nr > 1) ? vld1q_f64(buf[r + 1] + c + 4) : z;
                    float64x2_t c13 = (nr > 1) ? vld1q_f64(buf[r + 1] + c + 6) : z;
                    float64x2_t c20 = (nr > 2) ? vld1q_f64(buf[r + 2] + c + 0) : z;
                    float64x2_t c21 = (nr > 2) ? vld1q_f64(buf[r + 2] + c + 2) : z;
                    float64x2_t c22 = (nr > 2) ? vld1q_f64(buf[r + 2] + c + 4) : z;
                    float64x2_t c23 = (nr > 2) ? vld1q_f64(buf[r + 2] + c + 6) : z;
                    float64x2_t c30 = (nr > 3) ? vld1q_f64(buf[r + 3] + c + 0) : z;
                    float64x2_t c31 = (nr > 3) ? vld1q_f64(buf[r + 3] + c + 2) : z;
                    float64x2_t c32 = (nr > 3) ? vld1q_f64(buf[r + 3] + c + 4) : z;
                    float64x2_t c33 = (nr > 3) ? vld1q_f64(buf[r + 3] + c + 6) : z;
                    for (Py_ssize_t k = 0; k < kb; k++) {
                        const double* HAPLA_RESTRICT pk = Pp + k * 48 + r;
                        const double* HAPLA_RESTRICT qk = Qp + k * 48 + c;
                        float64x2_t b0 = vld1q_f64(qk + 0), b1 = vld1q_f64(qk + 2);
                        float64x2_t b2 = vld1q_f64(qk + 4), b3 = vld1q_f64(qk + 6);
                        float64x2_t a;
                        a = vdupq_n_f64(pk[0]);
                        c00 = vfmaq_f64(c00, a, b0); c01 = vfmaq_f64(c01, a, b1);
                        c02 = vfmaq_f64(c02, a, b2); c03 = vfmaq_f64(c03, a, b3);
                        a = vdupq_n_f64(pk[1]);
                        c10 = vfmaq_f64(c10, a, b0); c11 = vfmaq_f64(c11, a, b1);
                        c12 = vfmaq_f64(c12, a, b2); c13 = vfmaq_f64(c13, a, b3);
                        a = vdupq_n_f64(pk[2]);
                        c20 = vfmaq_f64(c20, a, b0); c21 = vfmaq_f64(c21, a, b1);
                        c22 = vfmaq_f64(c22, a, b2); c23 = vfmaq_f64(c23, a, b3);
                        a = vdupq_n_f64(pk[3]);
                        c30 = vfmaq_f64(c30, a, b0); c31 = vfmaq_f64(c31, a, b1);
                        c32 = vfmaq_f64(c32, a, b2); c33 = vfmaq_f64(c33, a, b3);
                    }
                    vst1q_f64(buf[r + 0] + c + 0, c00); vst1q_f64(buf[r + 0] + c + 2, c01);
                    vst1q_f64(buf[r + 0] + c + 4, c02); vst1q_f64(buf[r + 0] + c + 6, c03);
                    if (nr > 1) {
                        vst1q_f64(buf[r + 1] + c + 0, c10); vst1q_f64(buf[r + 1] + c + 2, c11);
                        vst1q_f64(buf[r + 1] + c + 4, c12); vst1q_f64(buf[r + 1] + c + 6, c13);
                    }
                    if (nr > 2) {
                        vst1q_f64(buf[r + 2] + c + 0, c20); vst1q_f64(buf[r + 2] + c + 2, c21);
                        vst1q_f64(buf[r + 2] + c + 4, c22); vst1q_f64(buf[r + 2] + c + 6, c23);
                    }
                    if (nr > 3) {
                        vst1q_f64(buf[r + 3] + c + 0, c30); vst1q_f64(buf[r + 3] + c + 2, c31);
                        vst1q_f64(buf[r + 3] + c + 4, c32); vst1q_f64(buf[r + 3] + c + 6, c33);
                    }
                }
            }
            #else
            for (Py_ssize_t k = 0; k < kb; k++) {
                const double* HAPLA_RESTRICT pk = Pp + k * 48;
                const double* HAPLA_RESTRICT qk = Qp + k * 48;
                for (Py_ssize_t r = 0; r < ni; r++) {
                    double a = pk[r];
                    double* HAPLA_RESTRICT br = buf[r];
                    for (Py_ssize_t c = 0; c < nj; c++) br[c] += a * qk[c];
                }
            }
            #endif
        }
    }

    static void hapla_add_sym_rank2k(
        double* HAPLA_RESTRICT A,
        const double* L,
        const double* R,
        Py_ssize_t N,
        Py_ssize_t K,
        Py_ssize_t ldL,
        Py_ssize_t ldR,
        int simd_lvl
    ) {
        if (N <= 0 || K <= 0) return;
        Py_ssize_t nb = (N + 47) / 48;
        Py_ssize_t n_tiles = nb * (nb + 1) / 2;
        int use_par = (n_tiles > 1 && (double)N * (double)N * (double)K >= 262144.0);
        (void)use_par;
        #pragma omp parallel for schedule(dynamic, 1) if (use_par)
        for (Py_ssize_t t = 0; t < n_tiles; t++) {
            Py_ssize_t u = n_tiles - 1 - t;
            Py_ssize_t rv = (Py_ssize_t)((sqrt(8.0 * (double)u + 1.0) - 1.0) * 0.5);
            while ((rv + 1) * (rv + 2) / 2 <= u) rv++;
            while (rv * (rv + 1) / 2 > u) rv--;
            Py_ssize_t bi = nb - 1 - rv;
            Py_ssize_t bj = bi + (u - rv * (rv + 1) / 2);
            HAPLA_ALIGN(64) double buf[48][48];
            Py_ssize_t i0 = bi * 48;
            Py_ssize_t ni = (N - i0 < 48) ? (N - i0) : 48;
            if (bi == bj) {
                memset(buf, 0, (size_t)ni * 48u * sizeof(double));
                hapla_r2k_gemm(L + i0 * ldL, R + i0 * ldR, buf, ni, ni, K, ldL, ldR, simd_lvl);
                for (Py_ssize_t r = 0; r < ni; r++) {
                    A[(i0 + r) * N + (i0 + r)] += 2.0 * buf[r][r];
                    for (Py_ssize_t c = r + 1; c < ni; c++) {
                        double s = buf[r][c] + buf[c][r];
                        A[(i0 + r) * N + (i0 + c)] += s;
                        A[(i0 + c) * N + (i0 + r)] += s;
                    }
                }
            } else {
                Py_ssize_t j0 = bj * 48;
                Py_ssize_t nj = (N - j0 < 48) ? (N - j0) : 48;
                memset(buf, 0, (size_t)ni * 48u * sizeof(double));
                hapla_r2k_gemm(L + i0 * ldL, R + j0 * ldR, buf, ni, nj, K, ldL, ldR, simd_lvl);
                hapla_r2k_gemm(R + i0 * ldR, L + j0 * ldL, buf, ni, nj, K, ldR, ldL, simd_lvl);
                for (Py_ssize_t r = 0; r < ni; r++) {
                    double* HAPLA_RESTRICT ar = A + (i0 + r) * N + j0;
                    for (Py_ssize_t c = 0; c < nj; c++) ar[c] += buf[r][c];
                }
                for (Py_ssize_t c = 0; c < nj; c++) {
                    double* HAPLA_RESTRICT ac = A + (j0 + c) * N + i0;
                    for (Py_ssize_t r = 0; r < ni; r++) ac[r] += buf[r][c];
                }
            }
        }
    }

    // Parallel B = C @ U for symmetric/dense C (N x N) and skinny U (N x R)
    static void hapla_sym_matmul(
        const double* HAPLA_RESTRICT C,
        const double* HAPLA_RESTRICT U,
        double* HAPLA_RESTRICT B,
        Py_ssize_t N,
        Py_ssize_t R
    ) {
        if (N <= 0 || R <= 0) return;
        int use_par = (N >= 64 && N * N * R >= 262144);
        (void)use_par;
        #pragma omp parallel for schedule(static) if (use_par)
        for (Py_ssize_t i = 0; i < N; i++) {
            const double* HAPLA_RESTRICT ci = C + i * N;
            double* HAPLA_RESTRICT bi = B + i * R;
            memset(bi, 0, (size_t)R * sizeof(double));
            for (Py_ssize_t j = 0; j < N; j++) {
                double cij = ci[j];
                const double* HAPLA_RESTRICT uj = U + j * R;
                Py_ssize_t r = 0;
                #if HAPLA_NEON
                float64x2_t vc = vdupq_n_f64(cij);
                for (; r + 2 <= R; r += 2) {
                    vst1q_f64(bi + r, vfmaq_f64(vld1q_f64(bi + r), vc, vld1q_f64(uj + r)));
                }
                #endif
                for (; r < R; r++) bi[r] += cij * uj[r];
            }
        }
    }

    static int hapla_correlation(
        double* __restrict__ C,
        const double* __restrict__ d,
        Py_ssize_t N
    ) {
        if (N <= 0) return 0;
        double* inv_d = (double*)malloc((size_t)N * sizeof(double));
        if (!inv_d) return -1;
        for (Py_ssize_t i = 0; i < N; i++) {
            inv_d[i] = (d[i] > 0.0) ? (1.0 / d[i]) : 0.0;
        }
        Py_ssize_t nb = (N + 63) / 64;
        int use_par = (N >= 256);
        (void)use_par;
        #pragma omp parallel for schedule(dynamic, 1) if (use_par)
        for (Py_ssize_t bi = 0; bi < nb; bi++) {
            double buf[64][64];
            Py_ssize_t i0 = bi * 64;
            Py_ssize_t ni = (N - i0 < 64) ? (N - i0) : 64;
            for (Py_ssize_t r = 0; r < ni; r++) {
                double inv_di = inv_d[i0 + r];
                if (inv_di > 0.0) {
                    buf[r][r] = 1.0;
                    for (Py_ssize_t c = r + 1; c < ni; c++) {
                        double inv_dj = inv_d[i0 + c];
                        double val = (inv_dj > 0.0) ? (C[(i0 + r) * N + (i0 + c)] * (inv_di * inv_dj)) : 0.0;
                        buf[r][c] = val;
                        buf[c][r] = val;
                    }
                } else {
                    for (Py_ssize_t c = r; c < ni; c++) {
                        buf[r][c] = 0.0;
                        buf[c][r] = 0.0;
                    }
                }
            }
            for (Py_ssize_t r = 0; r < ni; r++) {
                double* __restrict__ cr = C + (i0 + r) * N + i0;
                for (Py_ssize_t c = 0; c < ni; c++) cr[c] = buf[r][c];
            }
            for (Py_ssize_t bj = bi + 1; bj < nb; bj++) {
                Py_ssize_t j0 = bj * 64;
                Py_ssize_t nj = (N - j0 < 64) ? (N - j0) : 64;
                const double* __restrict__ idj = inv_d + j0;
                for (Py_ssize_t r = 0; r < ni; r++) {
                    double inv_di = inv_d[i0 + r];
                    double* __restrict__ cr = C + (i0 + r) * N + j0;
                    if (inv_di > 0.0) {
                        for (Py_ssize_t c = 0; c < nj; c++) {
                            double val = (idj[c] > 0.0) ? (cr[c] * (inv_di * idj[c])) : 0.0;
                            cr[c] = val;
                            buf[r][c] = val;
                        }
                    } else {
                        for (Py_ssize_t c = 0; c < nj; c++) {
                            cr[c] = 0.0;
                            buf[r][c] = 0.0;
                        }
                    }
                }
                for (Py_ssize_t c = 0; c < nj; c++) {
                    double* __restrict__ cc = C + (j0 + c) * N + i0;
                    for (Py_ssize_t r = 0; r < ni; r++) cc[r] = buf[r][c];
                }
            }
        }
        free(inv_d);
        return 0;
    }

    // Exact upper-triangular Frobenius condition bound proving full numerical rank of R
    static inline int hapla_r_full_rank_proof(
        const double* HAPLA_RESTRICT R,
        Py_ssize_t N,
        Py_ssize_t K,
        double* HAPLA_RESTRICT Rinv
    ) {
        double frob_r2 = 0.0, frob_ri2 = 0.0;
        for (Py_ssize_t i = 0; i < K; i++) {
            double rii = R[i * K + i];
            if (!(rii > 0.0) || !isfinite(rii)) return 0;
            for (Py_ssize_t j = i; j < K; j++) {
                double v = R[i * K + j];
                frob_r2 += v * v;
            }
        }
        for (Py_ssize_t j = 0; j < K; j++) {
            double diag = 1.0 / R[j * K + j];
            Rinv[j * K + j] = diag;
            frob_ri2 += diag * diag;
            for (Py_ssize_t i = j - 1; i >= 0; i--) {
                double s = 0.0;
                for (Py_ssize_t l = i + 1; l <= j; l++) s += R[i * K + l] * Rinv[l * K + j];
                double v = -s / R[i * K + i];
                Rinv[i * K + j] = v;
                frob_ri2 += v * v;
            }
        }
        double bound = sqrt(frob_r2) * sqrt(frob_ri2);
        double dim = (double)((N > K) ? N : K);
        double limit = 0.5 / (2.220446049250313e-16 * dim);
        return (isfinite(bound) && bound < limit) ? 1 : 0;
    }

    // 2-pass MGS on column-major U (K x N) in-place. Returns 2=proven full rank, 1=well-cond, 0=ill-cond
    static int hapla_mgs2_inplace(
        double* HAPLA_RESTRICT U,
        Py_ssize_t N,
        Py_ssize_t K,
        double* HAPLA_RESTRICT R_out,
        double* HAPLA_RESTRICT Rinv
    ) {
        memset(R_out, 0, (size_t)K * (size_t)K * sizeof(double));
        double max_norm = 0.0;
        for (Py_ssize_t j = 0; j < K; j++) {
            double* HAPLA_RESTRICT uj = U + j * N;
            double s0 = 0.0;
            for (Py_ssize_t i = 0; i < N; i++) s0 += uj[i] * uj[i];
            double n0 = sqrt(s0);
            if (!(n0 > 0.0) || !isfinite(n0)) return 0;
            if (n0 > max_norm) max_norm = n0;
            for (int pass = 0; pass < 2; pass++) {
                for (Py_ssize_t k = 0; k < j; k++) {
                    const double* HAPLA_RESTRICT uk = U + k * N;
                    double dot = 0.0;
                    for (Py_ssize_t i = 0; i < N; i++) dot += uk[i] * uj[i];
                    R_out[k * K + j] += dot;
                    for (Py_ssize_t i = 0; i < N; i++) uj[i] -= dot * uk[i];
                }
            }
            double s1 = 0.0;
            for (Py_ssize_t i = 0; i < N; i++) s1 += uj[i] * uj[i];
            double n1 = sqrt(s1);
            if (!(n1 > 1e-4 * max_norm) || !isfinite(n1)) return 0;
            R_out[j * K + j] = n1;
            double inv = 1.0 / n1;
            for (Py_ssize_t i = 0; i < N; i++) uj[i] *= inv;
        }
        if (Rinv != NULL && hapla_r_full_rank_proof(R_out, N, K, Rinv)) return 2;
        return 1;
    }

    // 2-pass Modified Gram-Schmidt for well-conditioned tall matrices (N > K):
    // returns 2 if proven full rank, 1 if well-conditioned, 0 if ill-conditioned, -1 on OOM
    static int hapla_mgs2_qr(
        const double* __restrict__ D,
        Py_ssize_t N,
        Py_ssize_t K,
        double* __restrict__ Q_out,
        double* __restrict__ R_out
    ) {
        double* U = (double*)malloc((size_t)K * (size_t)N * sizeof(double));
        double* Rinv = (double*)malloc((size_t)K * (size_t)K * sizeof(double));
        if (!U || !Rinv) {
            free(U); free(Rinv);
            return -1;
        }
        for (Py_ssize_t j = 0; j < K; j++) {
            double* __restrict__ uj = U + j * N;
            for (Py_ssize_t i = 0; i < N; i++) uj[i] = D[i * K + j];
        }
        int status = hapla_mgs2_inplace(U, N, K, R_out, Rinv);
        if (status > 0) {
            for (Py_ssize_t i = 0; i < N; i++) {
                double* __restrict__ qi = Q_out + i * K;
                for (Py_ssize_t j = 0; j < K; j++) qi[j] = U[j * N + i];
            }
        }
        free(U);
        free(Rinv);
        return status;
    }

    // SIMD missing-sample extraction for one window (count if idx_out == NULL, else fill + hash)
    static inline uint64_t hapla_hash_mix(uint64_t h, uint64_t x) {
        h ^= x + UINT64_C(0x9e3779b97f4a7c15) + (h << 6) + (h >> 2);
        return h;
    }

    #if HAPLA_AVX2
    HAPLA_TARGET_AVX2
    static Py_ssize_t hapla_scan_miss_avx2(
        const uint8_t* HAPLA_RESTRICT z,
        Py_ssize_t N,
        uint32_t* HAPLA_RESTRICT idx_out,
        uint8_t* HAPLA_RESTRICT h_out,
        uint64_t* HAPLA_RESTRICT hash_out
    ) {
        const __m256i v255 = _mm256_set1_epi8((char)255);
        Py_ssize_t pos = 0, i = 0;
        uint64_t hsh = UINT64_C(0xcbf29ce484222325);
        for (; i + 16 <= N; i += 16) {
            uint32_t mask = (uint32_t)_mm256_movemask_epi8(
                _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i*)(z + 2 * i)), v255)
            );
            if (!mask) continue;
            for (Py_ssize_t d = 0; d < 16; d++) {
                uint32_t pair = (mask >> (2 * d)) & 3u;
                if (pair) {
                    if (idx_out != NULL) {
                        uint8_t hv = (uint8_t)(2u - (pair & 1u) - (pair >> 1));
                        uint32_t si = (uint32_t)(i + d);
                        idx_out[pos] = si;
                        h_out[pos] = hv;
                        hsh = hapla_hash_mix(hsh, ((uint64_t)si << 8) | (uint64_t)hv);
                    }
                    pos++;
                }
            }
        }
        for (; i < N; i++) {
            uint8_t a = z[2 * i], b = z[2 * i + 1];
            if (a == 255u || b == 255u) {
                if (idx_out != NULL) {
                    uint8_t hv = (uint8_t)((a != 255u) + (b != 255u));
                    idx_out[pos] = (uint32_t)i;
                    h_out[pos] = hv;
                    hsh = hapla_hash_mix(hsh, ((uint64_t)(uint32_t)i << 8) | (uint64_t)hv);
                }
                pos++;
            }
        }
        if (hash_out != NULL) *hash_out = hapla_hash_mix(hsh, (uint64_t)pos);
        return pos;
    }
    #endif

    static Py_ssize_t hapla_scan_miss_default(
        const uint8_t* HAPLA_RESTRICT z,
        Py_ssize_t N,
        uint32_t* HAPLA_RESTRICT idx_out,
        uint8_t* HAPLA_RESTRICT h_out,
        uint64_t* HAPLA_RESTRICT hash_out
    ) {
        Py_ssize_t pos = 0, i = 0;
        uint64_t hsh = UINT64_C(0xcbf29ce484222325);
        #if HAPLA_NEON
        const uint8x16_t v255 = vdupq_n_u8(255);
        for (; i + 8 <= N; i += 8) {
            if (!vmaxvq_u8(vceqq_u8(vld1q_u8(z + 2 * i), v255))) continue;
            for (Py_ssize_t d = 0; d < 8; d++) {
                uint8_t a = z[2 * (i + d)], b = z[2 * (i + d) + 1];
                if (a == 255u || b == 255u) {
                    if (idx_out != NULL) {
                        uint8_t hv = (uint8_t)((a != 255u) + (b != 255u));
                        uint32_t si = (uint32_t)(i + d);
                        idx_out[pos] = si;
                        h_out[pos] = hv;
                        hsh = hapla_hash_mix(hsh, ((uint64_t)si << 8) | (uint64_t)hv);
                    }
                    pos++;
                }
            }
        }
        #endif
        for (; i < N; i++) {
            uint8_t a = z[2 * i], b = z[2 * i + 1];
            if (a == 255u || b == 255u) {
                if (idx_out != NULL) {
                    uint8_t hv = (uint8_t)((a != 255u) + (b != 255u));
                    idx_out[pos] = (uint32_t)i;
                    h_out[pos] = hv;
                    hsh = hapla_hash_mix(hsh, ((uint64_t)(uint32_t)i << 8) | (uint64_t)hv);
                }
                pos++;
            }
        }
        if (hash_out != NULL) *hash_out = hapla_hash_mix(hsh, (uint64_t)pos);
        return pos;
    }

    static inline Py_ssize_t hapla_scan_miss(
        const uint8_t* HAPLA_RESTRICT z,
        Py_ssize_t N,
        uint32_t* HAPLA_RESTRICT idx_out,
        uint8_t* HAPLA_RESTRICT h_out,
        uint64_t* HAPLA_RESTRICT hash_out,
        int use_avx2
    ) {
        (void)use_avx2;
        #if HAPLA_AVX2
        if (use_avx2) return hapla_scan_miss_avx2(z, N, idx_out, h_out, hash_out);
        #endif
        return hapla_scan_miss_default(z, N, idx_out, h_out, hash_out);
    }

    // Batched parallel evaluation of independent missingness patterns directly into staging buffers
    static int hapla_eval_patterns(
        const uint8_t* const* Z_list,
        const int64_t* const* c_list,
        const double* HAPLA_RESTRICT Q_T,
        Py_ssize_t N,
        Py_ssize_t K,
        Py_ssize_t n_pat,
        const int64_t* HAPLA_RESTRICT pat_m_off,
        const uint32_t* HAPLA_RESTRICT pat_m_idx,
        const uint8_t* HAPLA_RESTRICT pat_m_h,
        const int64_t* HAPLA_RESTRICT pat_w_off,
        const int32_t* HAPLA_RESTRICT pat_f,
        const int64_t* HAPLA_RESTRICT pat_w,
        double* HAPLA_RESTRICT buf_LC,
        double* HAPLA_RESTRICT buf_RC,
        double* HAPLA_RESTRICT buf_LE,
        double* HAPLA_RESTRICT buf_RE,
        Py_ssize_t cap,
        double* HAPLA_RESTRICT V,
        uint8_t* HAPLA_RESTRICT status,
        uint8_t* HAPLA_RESTRICT has_v,
        int use_avx512,
        int use_avx2,
        int use_avx2_fma,
        Py_ssize_t* out_cols_C,
        Py_ssize_t* out_cols_E
    ) {
        (void)use_avx512; (void)use_avx2; (void)use_avx2_fma;
        double* V_all = (double*)malloc((size_t)n_pat * (size_t)N * sizeof(double));
        if (!V_all) return -1;

        int n_thr = 1;
        #ifdef _OPENMP
        n_thr = omp_get_max_threads();
        int tlim_p = omp_get_thread_limit();
        if (tlim_p > 0 && tlim_p < n_thr) n_thr = tlim_p;
        if (n_thr < 1) n_thr = 1;
        #endif
        if ((Py_ssize_t)n_thr > n_pat) n_thr = (int)n_pat;

        int bad = 0;
        int oom = 0;

        #pragma omp parallel num_threads(n_thr) reduction(|:bad, oom) if (n_thr > 1)
        {
            double* U_T = (double*)malloc((size_t)K * (size_t)N * sizeof(double));
            double* u = (double*)malloc((size_t)N * (size_t)K * sizeof(double));
            double* B_p = (double*)malloc((size_t)N * (size_t)K * sizeof(double));
            double* h_arr = (double*)malloc((size_t)N * sizeof(double));
            double* R_mat = (double*)malloc((size_t)K * (size_t)K * sizeof(double));
            double* Rinv = (double*)malloc((size_t)K * (size_t)K * sizeof(double));
            double* ATA = (double*)malloc((size_t)K * (size_t)K * sizeof(double));
            double* Me = (double*)malloc((size_t)K * (size_t)K * sizeof(double));
            double* Aw = (double*)malloc(256u * (size_t)K * sizeof(double));
            double* row_invK = (double*)malloc(256u * sizeof(double));
            void* Ut_raw = (K > 64) ? malloc((size_t)K * 64u * sizeof(double) + 64u) : NULL;
            double* Ut_heap = Ut_raw ? (double*)(((uintptr_t)Ut_raw + 63u) & ~(uintptr_t)63u) : NULL;
            HAPLA_ALIGN(64) double Ut_stack[64 * 64];
            double* Ut = (K <= 64) ? Ut_stack : Ut_heap;
            HAPLA_ALIGN(64) double v_loc[64];
            HAPLA_ALIGN(64) double inv_h_loc[64];

            int ok = (
                U_T != NULL && u != NULL && B_p != NULL && h_arr != NULL
                && R_mat != NULL && Rinv != NULL && ATA != NULL && Me != NULL
                && Aw != NULL && row_invK != NULL && (K <= 64 || Ut_raw != NULL)
            );
            if (!ok) oom = 1;
            #pragma omp for schedule(dynamic, 1)
            for (Py_ssize_t p = 0; p < n_pat; p++) {
                status[p] = 0;
                has_v[p] = 0;
                if (!ok || bad) continue;
                    int64_t m0 = pat_m_off[p], m1 = pat_m_off[p + 1];
                    Py_ssize_t n_zero = 0;
                    for (int64_t e = m0; e < m1; e++) {
                        if (pat_m_h[e] == 0) n_zero++;
                    }
                    Py_ssize_t n_obs = N - n_zero;
                    if (n_obs < K || N < K) {
                        status[p] = 0;
                        continue;
                    }
                    // Build column-major D_T = Q_T * h without copying Q
                    for (Py_ssize_t j = 0; j < K; j++) {
                        const double* HAPLA_RESTRICT qj = Q_T + j * N;
                        double* HAPLA_RESTRICT uj = U_T + j * N;
                        for (Py_ssize_t i = 0; i < N; i++) uj[i] = 2.0 * qj[i];
                        for (int64_t e = m0; e < m1; e++) {
                            uint32_t si = pat_m_idx[e];
                            uj[si] = (double)pat_m_h[e] * qj[si];
                        }
                    }
                    int qr_st = hapla_mgs2_inplace(U_T, N, K, R_mat, Rinv);
                    if (qr_st != 2) {
                        status[p] = 0;
                        continue;
                    }
                    if (K == n_obs) {
                        status[p] = 2;
                        continue;
                    }
                    for (Py_ssize_t i = 0; i < N; i++) {
                        double* HAPLA_RESTRICT ui = u + i * K;
                        for (Py_ssize_t j = 0; j < K; j++) ui[j] = U_T[j * N + i];
                        h_arr[i] = 2.0;
                    }
                    for (int64_t e = m0; e < m1; e++) h_arr[pat_m_idx[e]] = (double)pat_m_h[e];

                    double* HAPLA_RESTRICT part_v = V_all + p * N;
                    memset(part_v, 0, (size_t)N * sizeof(double));
                    memset(B_p, 0, (size_t)N * (size_t)K * sizeof(double));
                    memset(ATA, 0, (size_t)K * (size_t)K * sizeof(double));

                    int64_t w0 = pat_w_off[p], w1 = pat_w_off[p + 1];
                    int loc_bad = 0;
                    for (int64_t wi = w0; wi < w1; wi++) {
                        int32_t fi = pat_f[wi];
                        int64_t w = pat_w[wi];
                        const uint8_t* zw = Z_list[fi] + w * (2 * N);
                        const int64_t* cf = c_list[fi];
                        Py_ssize_t Kw = cf[w + 1] - cf[w];
                        if (Kw <= 0 || Kw > 255) continue;
                        double invK = 1.0 / (double)Kw;
                        for (Py_ssize_t k = 0; k < Kw; k++) row_invK[k] = invK;
                        memset(Aw, 0, (size_t)Kw * (size_t)K * sizeof(double));
                        #if HAPLA_AVX512
                        if (use_avx512 && K > 4) {
                            loc_bad |= hapla_proj_win_avx512(zw, u, N, K, Kw, Aw);
                        } else
                        #endif
                        #if HAPLA_AVX2
                        if (use_avx2) {
                            loc_bad |= hapla_proj_win_avx2(zw, u, N, K, Kw, Aw);
                        } else
                        #endif
                        {
                            loc_bad |= hapla_proj_win_default(zw, u, N, K, Kw, Aw);
                        }
                        if (loc_bad) break;

                        int64_t loc_off[2];
                        loc_off[0] = 0;
                        loc_off[1] = Kw;
                        #if HAPLA_AVX512
                        if (use_avx512 && K > 4) {
                            hapla_backproj_tile_avx512(Z_list[fi], &w, loc_off, Aw, row_invK, 1, N, K, 0, N, B_p);
                        } else
                        #endif
                        #if HAPLA_AVX2
                        if (use_avx2) {
                            hapla_backproj_tile_avx2(Z_list[fi], &w, loc_off, Aw, row_invK, 1, N, K, 0, N, B_p);
                        } else
                        #endif
                        {
                            hapla_backproj_tile_default(Z_list[fi], &w, loc_off, Aw, row_invK, 1, N, K, 0, N, B_p);
                        }

                        for (Py_ssize_t k = 0; k < Kw; k++) {
                            const double* HAPLA_RESTRICT ap = Aw + k * K;
                            for (Py_ssize_t q = 0; q < K; q++) {
                                double sv = invK * ap[q];
                                double* HAPLA_RESTRICT rq = ATA + q * K;
                                for (Py_ssize_t j = q; j < K; j++) rq[j] += sv * ap[j];
                            }
                        }

                        for (Py_ssize_t i0 = 0; i0 < N; i0 += 64) {
                            Py_ssize_t ni = (N - i0 < 64) ? (N - i0) : 64;
                            int any_obs = 0;
                            for (Py_ssize_t t = 0; t < ni; t++) {
                                double ht = h_arr[i0 + t];
                                inv_h_loc[t] = (ht > 0.0) ? (1.0 / ht) : 0.0;
                                if (ht > 0.0) any_obs = 1;
                            }
                            for (Py_ssize_t t = ni; t < 64; t++) inv_h_loc[t] = 0.0;
                            if (!any_obs) continue;
                            for (Py_ssize_t q = 0; q < K; q++) {
                                double* HAPLA_RESTRICT uq = Ut + q * 64;
                                for (Py_ssize_t t = 0; t < ni; t++) {
                                    uq[t] = (h_arr[i0 + t] > 0.0) ? u[(i0 + t) * K + q] : 0.0;
                                }
                                for (Py_ssize_t t = ni; t < 64; t++) uq[t] = 0.0;
                            }
                            #if HAPLA_AVX512
                            if (use_avx512) {
                                hapla_exp_var_missing_avx512(Aw, Ut, row_invK, inv_h_loc, Kw, ni, K, v_loc);
                            } else
                            #endif
                            #if HAPLA_AVX2_FMA
                            if (use_avx2_fma) {
                                hapla_exp_var_missing_avx2(Aw, Ut, row_invK, inv_h_loc, Kw, ni, K, v_loc);
                            } else
                            #endif
                            {
                                hapla_exp_var_tile_default(Aw, Ut, row_invK, inv_h_loc, Kw, ni, K, 1, v_loc);
                            }
                            for (Py_ssize_t t = 0; t < ni; t++) part_v[i0 + t] += v_loc[t];
                        }
                    }
                    if (loc_bad) {
                        bad = 1;
                        continue;
                    }
                    for (Py_ssize_t q = 0; q < K; q++) {
                        for (Py_ssize_t j = q + 1; j < K; j++) ATA[j * K + q] = ATA[q * K + j];
                    }

                    Py_ssize_t col = p * K;
                    for (Py_ssize_t i = 0; i < N; i++) {
                        const double* HAPLA_RESTRICT ui = u + i * K;
                        const double* HAPLA_RESTRICT bi = B_p + i * K;
                        double* HAPLA_RESTRICT lc = buf_LC + i * cap + col;
                        double* HAPLA_RESTRICT rc = buf_RC + i * cap + col;
                        for (Py_ssize_t q = 0; q < K; q++) {
                            double s = 0.0;
                            for (Py_ssize_t j = 0; j < K; j++) s += ui[j] * ATA[j * K + q];
                            lc[q] = 0.5 * s - bi[q];
                            rc[q] = ui[q];
                        }
                    }

                    int any_v = 0;
                    for (Py_ssize_t i = 0; i < N; i++) {
                        if (part_v[i] != 0.0) { any_v = 1; break; }
                    }
                    if (any_v) {
                        has_v[p] = 1;
                        memset(Me, 0, (size_t)K * (size_t)K * sizeof(double));
                        for (Py_ssize_t i = 0; i < N; i++) {
                            double vi = part_v[i];
                            if (vi == 0.0) continue;
                            const double* HAPLA_RESTRICT ui = u + i * K;
                            for (Py_ssize_t q = 0; q < K; q++) {
                                double sv = vi * ui[q];
                                double* HAPLA_RESTRICT mq = Me + q * K;
                                for (Py_ssize_t j = q; j < K; j++) mq[j] += sv * ui[j];
                            }
                        }
                        for (Py_ssize_t q = 0; q < K; q++) {
                            for (Py_ssize_t j = q + 1; j < K; j++) Me[j * K + q] = Me[q * K + j];
                        }
                        for (Py_ssize_t i = 0; i < N; i++) {
                            const double* HAPLA_RESTRICT ui = u + i * K;
                            double vi = part_v[i];
                            double* HAPLA_RESTRICT le = buf_LE + i * cap + col;
                            double* HAPLA_RESTRICT re = buf_RE + i * cap + col;
                            for (Py_ssize_t q = 0; q < K; q++) {
                                double s = 0.0;
                                for (Py_ssize_t j = 0; j < K; j++) s += ui[j] * Me[j * K + q];
                                le[q] = 0.5 * s - vi * ui[q];
                                re[q] = ui[q];
                            }
                        }
                    }
                    status[p] = 1;
            }

            free(U_T); free(u); free(B_p); free(h_arr); free(R_mat);
            free(Rinv); free(ATA); free(Me); free(Aw); free(row_invK); free(Ut_raw);
        }

        if (oom) {
            free(V_all);
            return -1;
        }
        if (bad) {
            free(V_all);
            return 1;
        }

        // Accumulate V in exact deterministic pattern order and compact valid C/E columns
        Py_ssize_t n_ok_C = 0, n_ok_E = 0;
        int need_comp_C = 0, need_comp_E = 0;
        for (Py_ssize_t p = 0; p < n_pat; p++) {
            if (status[p] == 1) {
                if (n_ok_C != p) need_comp_C = 1;
                n_ok_C++;
                if (has_v[p]) {
                    const double* HAPLA_RESTRICT pv = V_all + p * N;
                    for (Py_ssize_t i = 0; i < N; i++) V[i] += pv[i];
                    if (n_ok_E != p) need_comp_E = 1;
                    n_ok_E++;
                } else {
                    need_comp_E = 1;
                }
            } else {
                need_comp_C = 1;
                need_comp_E = 1;
            }
        }
        if (need_comp_C && n_ok_C > 0) {
            #pragma omp parallel for schedule(static) if (N >= 64)
            for (Py_ssize_t i = 0; i < N; i++) {
                double* lc = buf_LC + i * cap;
                double* rc = buf_RC + i * cap;
                Py_ssize_t dst = 0;
                for (Py_ssize_t p = 0; p < n_pat; p++) {
                    if (status[p] == 1) {
                        if (dst != p) {
                            memmove(lc + dst * K, lc + p * K, (size_t)K * sizeof(double));
                            memmove(rc + dst * K, rc + p * K, (size_t)K * sizeof(double));
                        }
                        dst++;
                    }
                }
            }
        }
        if (need_comp_E && n_ok_E > 0) {
            #pragma omp parallel for schedule(static) if (N >= 64)
            for (Py_ssize_t i = 0; i < N; i++) {
                double* le = buf_LE + i * cap;
                double* re = buf_RE + i * cap;
                Py_ssize_t dst = 0;
                for (Py_ssize_t p = 0; p < n_pat; p++) {
                    if (status[p] == 1 && has_v[p]) {
                        if (dst != p) {
                            memmove(le + dst * K, le + p * K, (size_t)K * sizeof(double));
                            memmove(re + dst * K, re + p * K, (size_t)K * sizeof(double));
                        }
                        dst++;
                    }
                }
            }
        }
        *out_cols_C = n_ok_C * K;
        *out_cols_E = n_ok_E * K;
        free(V_all);
        return 0;
    }

    // Flush stacked Atilde rows into expected variance v_p plus exact half-missing overrides
    static void hapla_sparse_flush_v(
        const double* HAPLA_RESTRICT Atilde,
        const double* HAPLA_RESTRICT row_invK,
        Py_ssize_t m_cur,
        const double* HAPLA_RESTRICT U,
        const double* HAPLA_RESTRICT Ut_all,
        double* HAPLA_RESTRICT Ut_tmp,
        int use_ut_all,
        Py_ssize_t N,
        Py_ssize_t R,
        Py_ssize_t n_tiles,
        const uint32_t* HAPLA_RESTRICT m_idx,
        const uint8_t* HAPLA_RESTRICT m_h,
        Py_ssize_t m_p,
        double* HAPLA_RESTRICT v_p,
        double* HAPLA_RESTRICT v_miss,
        int use_avx512,
        int use_avx2_fma
    ) {
        (void)use_avx512;
        (void)use_avx2_fma;
        if (m_cur <= 0) return;
        HAPLA_ALIGN(64) double v_loc[64];
        for (Py_ssize_t tb = 0; tb < n_tiles; tb++) {
            Py_ssize_t i0 = tb * 64;
            Py_ssize_t ni = (N - i0 < 64) ? (N - i0) : 64;
            const double* Ut = use_ut_all ? (Ut_all + tb * R * 64) : Ut_tmp;
            if (!use_ut_all) {
                for (Py_ssize_t q = 0; q < R; q++) {
                    double* HAPLA_RESTRICT uq = Ut_tmp + q * 64;
                    for (Py_ssize_t t = 0; t < ni; t++) uq[t] = U[(i0 + t) * R + q];
                    for (Py_ssize_t t = ni; t < 64; t++) uq[t] = 0.0;
                }
            }
            #if HAPLA_AVX512
            if (use_avx512) {
                hapla_exp_var_complete_avx512(Atilde, Ut, row_invK, m_cur, ni, R, v_loc);
            } else
            #endif
            #if HAPLA_AVX2_FMA
            if (use_avx2_fma) {
                hapla_exp_var_complete_avx2(Atilde, Ut, row_invK, m_cur, ni, R, v_loc);
            } else
            #endif
            {
                hapla_exp_var_tile_default(Atilde, Ut, row_invK, NULL, m_cur, ni, R, 0, v_loc);
            }
            for (Py_ssize_t t = 0; t < ni; t++) v_p[i0 + t] += v_loc[t];
        }
        for (Py_ssize_t a = 0; a < m_p; a++) {
            if (m_h[a] == 1u) {
                const double* HAPLA_RESTRICT ui = U + (Py_ssize_t)m_idx[a] * R;
                double acc = 0.0;
                for (Py_ssize_t k = 0; k < m_cur; k++) {
                    const double* HAPLA_RESTRICT ak = Atilde + k * R;
                    double dot = 0.0;
                    for (Py_ssize_t r = 0; r < R; r++) dot += ui[r] * ak[r];
                    double pv = 0.5 * dot;
                    double val = pv * (1.0 - pv);
                    if (val > 0.0) acc += val * row_invK[k];
                }
                v_miss[a] += acc;
            }
        }
    }

    // Exact algebraic sparse-perturbation missingness evaluation against global orthonormal U
    static int hapla_eval_sparse_patterns(
        const uint8_t* const* Z_list,
        const int64_t* const* c_list,
        const double* HAPLA_RESTRICT U,
        Py_ssize_t N,
        Py_ssize_t R,
        Py_ssize_t n_pat,
        const int64_t* HAPLA_RESTRICT pat_m_off,
        const uint32_t* HAPLA_RESTRICT pat_m_idx,
        const uint8_t* HAPLA_RESTRICT pat_m_h,
        const int64_t* HAPLA_RESTRICT pat_w_off,
        const int32_t* HAPLA_RESTRICT pat_f,
        const int64_t* HAPLA_RESTRICT pat_w,
        double* HAPLA_RESTRICT C,
        double* HAPLA_RESTRICT E,
        double* HAPLA_RESTRICT L_C_glob,
        double* HAPLA_RESTRICT W_C_glob,
        double* HAPLA_RESTRICT L_E_glob,
        double* HAPLA_RESTRICT W_E_glob,
        double* HAPLA_RESTRICT V,
        uint8_t* HAPLA_RESTRICT status,
        int use_avx512,
        int use_avx2,
        int use_avx2_fma
    ) {
        (void)use_avx512; (void)use_avx2; (void)use_avx2_fma;
        if (n_pat <= 0 || N <= 0 || R <= 0) return 0;

        int n_thr_max = 1;
        #ifdef _OPENMP
        n_thr_max = omp_get_max_threads();
        int tlim_s = omp_get_thread_limit();
        if (tlim_s > 0 && tlim_s < n_thr_max) n_thr_max = tlim_s;
        if (n_thr_max < 1) n_thr_max = 1;
        #endif

        Py_ssize_t n_tiles = (N + 63) / 64;
        int use_ut_all = (
            (size_t)n_tiles * (size_t)R * 64u * sizeof(double) <= 16u * 1024u * 1024u
        );
        void* Ut_all_raw = NULL;
        double* Ut_all = NULL;
        if (use_ut_all) {
            Ut_all_raw = malloc((size_t)n_tiles * (size_t)R * 64u * sizeof(double) + 64u);
            if (!Ut_all_raw) return -1;
            Ut_all = (double*)(((uintptr_t)Ut_all_raw + 63u) & ~(uintptr_t)63u);
            int par_ut = (n_tiles >= 4 && N * R >= 4096);
            int nt_ut = ((Py_ssize_t)n_thr_max > n_tiles) ? (int)n_tiles : n_thr_max;
            (void)par_ut; (void)nt_ut;
            #pragma omp parallel for schedule(static) num_threads(nt_ut) if (par_ut)
            for (Py_ssize_t tb = 0; tb < n_tiles; tb++) {
                Py_ssize_t i0 = tb * 64;
                Py_ssize_t ni = (N - i0 < 64) ? (N - i0) : 64;
                double* Ut = Ut_all + tb * R * 64;
                for (Py_ssize_t q = 0; q < R; q++) {
                    double* HAPLA_RESTRICT uq = Ut + q * 64;
                    for (Py_ssize_t t = 0; t < ni; t++) uq[t] = U[(i0 + t) * R + q];
                    for (Py_ssize_t t = ni; t < 64; t++) uq[t] = 0.0;
                }
            }
        }

        // Pre-scan batch bounds (<= 256 patterns, <= 8 MiB Y/v, <= 16 MiB sparse rows)
        Py_ssize_t max_B = 0, max_M_batch = 0, max_mp = 1;
        const size_t pat_lim = 8u * 1024u * 1024u;
        const size_t row_lim = 16u * 1024u * 1024u;
        const size_t per_pat_bytes = (size_t)N * (size_t)(R + 2) * sizeof(double);
        const size_t per_row_bytes = (size_t)N * 2u * sizeof(double);
        for (Py_ssize_t p0 = 0; p0 < n_pat; ) {
            Py_ssize_t p1 = p0;
            Py_ssize_t m_sum = 0;
            while (p1 < n_pat) {
                Py_ssize_t mp = (Py_ssize_t)(pat_m_off[p1 + 1] - pat_m_off[p1]);
                if (mp > max_mp) max_mp = mp;
                Py_ssize_t nb = p1 - p0 + 1;
                if (
                    p1 > p0
                    && (
                        nb > 256
                        || (size_t)nb * per_pat_bytes > pat_lim
                        || (size_t)(m_sum + mp) * per_row_bytes > row_lim
                    )
                ) {
                    break;
                }
                m_sum += mp;
                p1++;
            }
            if (p1 - p0 > max_B) max_B = p1 - p0;
            if (m_sum > max_M_batch) max_M_batch = m_sum;
            p0 = p1;
        }
        Py_ssize_t m_alloc = (max_M_batch > 0) ? max_M_batch : 1;

        double* Y_C_all = (double*)malloc((size_t)max_B * (size_t)N * (size_t)R * sizeof(double));
        double* v_all = (double*)malloc((size_t)max_B * (size_t)N * sizeof(double));
        double* vt_all = (double*)malloc((size_t)max_B * (size_t)N * sizeof(double));
        double* M_all = (double*)malloc((size_t)max_B * (size_t)R * (size_t)R * sizeof(double));
        double* WC_all = (double*)malloc((size_t)max_B * (size_t)R * (size_t)R * sizeof(double));
        double* WE_all = (double*)malloc((size_t)max_B * (size_t)R * (size_t)R * sizeof(double));
        double* rC_all = (double*)malloc((size_t)m_alloc * (size_t)N * sizeof(double));
        double* rE_all = (double*)malloc((size_t)m_alloc * (size_t)N * sizeof(double));
        double* zC_all = (double*)malloc((size_t)m_alloc * (size_t)R * sizeof(double));
        double* zE_all = (double*)malloc((size_t)m_alloc * (size_t)R * sizeof(double));
        uint8_t* has_v = (uint8_t*)malloc((size_t)max_B);
        Py_ssize_t* s_off = (Py_ssize_t*)malloc((size_t)(max_B + 1) * sizeof(Py_ssize_t));
        Py_ssize_t* s_idx = (Py_ssize_t*)malloc((size_t)m_alloc * sizeof(Py_ssize_t));
        uint32_t* s_row = (uint32_t*)malloc((size_t)m_alloc * sizeof(uint32_t));
        uint8_t* s_has_v = (uint8_t*)malloc((size_t)m_alloc);

        int nt_ws = ((Py_ssize_t)n_thr_max > max_B) ? (int)max_B : n_thr_max;
        if (nt_ws < 1) nt_ws = 1;
        size_t rr_sz = (size_t)R * (size_t)R;
        size_t mp_r = (size_t)max_mp * (size_t)R;
        size_t ut_sz = (!use_ut_all && R > 64) ? ((size_t)R * 64u + 8u) : 0u;
        size_t ws_stride = (
            5u * rr_sz + 768u * (size_t)R + 512u + 2u * mp_r + (size_t)max_mp + (size_t)N + ut_sz
            + 8u
        );
        ws_stride = (ws_stride + 7u) & ~(size_t)7u;
        void* ws_raw = malloc((size_t)nt_ws * ws_stride * sizeof(double) + 64u);
        double* ws_base = ws_raw
            ? (double*)(((uintptr_t)ws_raw + 63u) & ~(uintptr_t)63u) : NULL;

        if (
            !Y_C_all || !v_all || !vt_all || !M_all || !WC_all || !WE_all
            || !rC_all || !rE_all || !zC_all || !zE_all || !has_v
            || !s_off || !s_idx || !s_row || !s_has_v || !ws_raw
        ) {
            free(Ut_all_raw);
            free(Y_C_all); free(v_all); free(vt_all);
            free(M_all); free(WC_all); free(WE_all);
            free(rC_all); free(rE_all); free(zC_all); free(zE_all);
            free(has_v); free(s_off); free(s_idx); free(s_row); free(s_has_v);
            free(ws_raw);
            return -1;
        }

        const Py_ssize_t row_blk = (N <= 1024) ? 16 : 8;
        const Py_ssize_t n_rblk = (N + row_blk - 1) / row_blk;
        int bad = 0;

        for (Py_ssize_t p0 = 0; p0 < n_pat; ) {
            Py_ssize_t p1 = p0;
            Py_ssize_t m_sum = 0;
            s_off[0] = 0;
            while (p1 < n_pat) {
                Py_ssize_t mp = (Py_ssize_t)(pat_m_off[p1 + 1] - pat_m_off[p1]);
                Py_ssize_t nb = p1 - p0 + 1;
                if (
                    p1 > p0
                    && (
                        nb > 256
                        || (size_t)nb * per_pat_bytes > pat_lim
                        || (size_t)(m_sum + mp) * per_row_bytes > row_lim
                    )
                ) {
                    break;
                }
                m_sum += mp;
                p1++;
                s_off[p1 - p0] = m_sum;
            }
            Py_ssize_t B_pat = p1 - p0;
            int nt_s1 = ((Py_ssize_t)nt_ws > B_pat) ? (int)B_pat : nt_ws;
            int par_s1 = (nt_s1 > 1);
            (void)par_s1;

            // Step 1: evaluate patterns in parallel into disjoint batch slots
            #pragma omp parallel num_threads(nt_s1) reduction(|:bad) if (par_s1)
            {
                int tid = 0;
                #ifdef _OPENMP
                tid = omp_get_thread_num();
                #endif
                double* cur = ws_base + (size_t)tid * ws_stride;
                double* G = cur; cur += rr_sz;
                double* L = cur; cur += rr_sz;
                double* Linv = cur; cur += rr_sz;
                double* TE = cur; cur += rr_sz;
                double* TMP = cur; cur += rr_sz;
                double* Aw = cur; cur += 256u * (size_t)R;
                double* Atilde = cur; cur += 512u * (size_t)R;
                double* row_invK = cur; cur += 512u;
                double* d_mat = cur; cur += mp_r;
                double* qE_mat = cur; cur += mp_r;
                double* v_miss = cur; cur += (size_t)max_mp;
                double* vh_p = cur; cur += (size_t)N;
                double* Ut_heap = ut_sz
                    ? (double*)(((uintptr_t)cur + 63u) & ~(uintptr_t)63u) : NULL;
                HAPLA_ALIGN(64) double Ut_stack[64 * 64];
                double* Ut_tmp = (R <= 64) ? Ut_stack : Ut_heap;

                #pragma omp for schedule(dynamic, 1)
                for (Py_ssize_t bp = 0; bp < B_pat; bp++) {
                    Py_ssize_t p = p0 + bp;
                    status[p] = 0;
                    has_v[bp] = 0;
                    if (bad) continue;

                    int64_t m0 = pat_m_off[p], m1 = pat_m_off[p + 1];
                    Py_ssize_t m_p = (Py_ssize_t)(m1 - m0);
                    const uint32_t* m_idx = pat_m_idx + m0;
                    const uint8_t* m_h = pat_m_h + m0;

                    Py_ssize_t n_zero = 0;
                    for (Py_ssize_t a = 0; a < m_p; a++) {
                        if (m_h[a] == 0u) n_zero++;
                    }
                    Py_ssize_t n_obs = N - n_zero;
                    if (n_obs < R || N < R) {
                        status[p] = 0;
                        continue;
                    }

                    // G_p = I_R - sum_{i in M_p} c_i U_i' U_i, c_i = 1 - (h_i / 2)^2
                    memset(G, 0, (size_t)R * (size_t)R * sizeof(double));
                    for (Py_ssize_t r = 0; r < R; r++) G[r * R + r] = 1.0;
                    for (Py_ssize_t a = 0; a < m_p; a++) {
                        double ci = (m_h[a] == 0u) ? 1.0 : 0.75;
                        const double* HAPLA_RESTRICT ui = U + (Py_ssize_t)m_idx[a] * R;
                        for (Py_ssize_t r = 0; r < R; r++) {
                            double cuv = ci * ui[r];
                            double* HAPLA_RESTRICT gr = G + r * R;
                            for (Py_ssize_t q = r; q < R; q++) gr[q] -= cuv * ui[q];
                        }
                    }
                    double frob_G2 = 0.0;
                    for (Py_ssize_t r = 0; r < R; r++) {
                        double grr = G[r * R + r];
                        frob_G2 += grr * grr;
                        for (Py_ssize_t q = r + 1; q < R; q++) {
                            double v_rq = G[r * R + q];
                            G[q * R + r] = v_rq;
                            frob_G2 += 2.0 * v_rq * v_rq;
                        }
                    }

                    // Cholesky G = L L'
                    int chol_ok = 1;
                    for (Py_ssize_t r = 0; r < R; r++) {
                        for (Py_ssize_t q = 0; q < r; q++) {
                            double s = G[r * R + q];
                            for (Py_ssize_t k = 0; k < q; k++) s -= L[r * R + k] * L[q * R + k];
                            L[r * R + q] = s / L[q * R + q];
                        }
                        double d = G[r * R + r];
                        for (Py_ssize_t k = 0; k < r; k++) d -= L[r * R + k] * L[r * R + k];
                        if (!(d > 1e-8) || !isfinite(d)) { chol_ok = 0; break; }
                        L[r * R + r] = sqrt(d);
                        for (Py_ssize_t q = r + 1; q < R; q++) L[r * R + q] = 0.0;
                    }
                    if (!chol_ok) {
                        status[p] = 0;
                        continue;
                    }

                    // Invert lower-triangular L -> Linv and form M_p = Linv' Linv
                    for (Py_ssize_t j = 0; j < R; j++) {
                        double inv_d = 1.0 / L[j * R + j];
                        Linv[j * R + j] = inv_d;
                        for (Py_ssize_t i = 0; i < j; i++) Linv[i * R + j] = 0.0;
                        for (Py_ssize_t i = j + 1; i < R; i++) {
                            double s = 0.0;
                            for (Py_ssize_t k = j; k < i; k++) s += L[i * R + k] * Linv[k * R + j];
                            Linv[i * R + j] = -s / L[i * R + i];
                        }
                    }
                    double* M_p = M_all + bp * R * R;
                    double frob_M2 = 0.0;
                    for (Py_ssize_t r = 0; r < R; r++) {
                        for (Py_ssize_t q = r; q < R; q++) {
                            double s = 0.0;
                            for (Py_ssize_t k = q; k < R; k++) s += Linv[k * R + r] * Linv[k * R + q];
                            M_p[r * R + q] = s;
                            M_p[q * R + r] = s;
                            frob_M2 += (r == q) ? (s * s) : (2.0 * s * s);
                        }
                    }
                    if (!isfinite(frob_M2) || !(frob_G2 * frob_M2 < 1e8)) {
                        status[p] = 0;
                        continue;
                    }
                    if (n_obs == R) {
                        status[p] = 2;
                        continue;
                    }

                    double* Y_C = Y_C_all + bp * N * R;
                    double* v_p = v_all + bp * N;
                    double* vt_p = vt_all + bp * N;
                    double* WC = WC_all + bp * R * R;
                    double* WE = WE_all + bp * R * R;
                    memset(Y_C, 0, (size_t)N * (size_t)R * sizeof(double));
                    memset(v_p, 0, (size_t)N * sizeof(double));
                    memset(WC, 0, (size_t)R * (size_t)R * sizeof(double));
                    if (m_p > 0) memset(v_miss, 0, (size_t)m_p * sizeof(double));

                    Py_ssize_t m_cur = 0;
                    int64_t w0 = pat_w_off[p], w1 = pat_w_off[p + 1];
                    int loc_bad = 0;
                    for (int64_t wi = w0; wi < w1; wi++) {
                        int32_t fi = pat_f[wi];
                        int64_t w = pat_w[wi];
                        const uint8_t* zw = Z_list[fi] + w * (2 * N);
                        const int64_t* cf = c_list[fi];
                        Py_ssize_t Kw = cf[w + 1] - cf[w];
                        if (Kw <= 0 || Kw > 255) continue;

                        if (m_cur + Kw > 512) {
                            hapla_sparse_flush_v(
                                Atilde, row_invK, m_cur, U, Ut_all, Ut_tmp, use_ut_all,
                                N, R, n_tiles, m_idx, m_h, m_p, v_p, v_miss,
                                use_avx512, use_avx2_fma
                            );
                            m_cur = 0;
                        }

                        memset(Aw, 0, (size_t)Kw * (size_t)R * sizeof(double));
                        #if HAPLA_AVX512
                        if (use_avx512 && R > 4) {
                            loc_bad |= hapla_proj_win_half_avx512(zw, U, N, R, Kw, Aw);
                        } else
                        #endif
                        #if HAPLA_AVX2
                        if (use_avx2) {
                            loc_bad |= hapla_proj_win_half_avx2(zw, U, N, R, Kw, Aw);
                        } else
                        #endif
                        {
                            loc_bad |= hapla_proj_win_half_default(zw, U, N, R, Kw, Aw);
                        }
                        if (loc_bad) break;

                        double invK = 1.0 / (double)Kw;
                        double* At_w = Atilde + m_cur * R;
                        for (Py_ssize_t k = 0; k < Kw; k++) {
                            row_invK[m_cur + k] = invK;
                            const double* HAPLA_RESTRICT aw_k = Aw + k * R;
                            double* HAPLA_RESTRICT at_k = At_w + k * R;
                            for (Py_ssize_t q = 0; q < R; q++) {
                                const double* HAPLA_RESTRICT mp_q = M_p + q * R;
                                double s = 0.0;
                                for (Py_ssize_t r = 0; r < R; r++) s += aw_k[r] * mp_q[r];
                                at_k[q] = s;
                            }
                        }

                        int64_t loc_off[2];
                        loc_off[0] = 0;
                        loc_off[1] = Kw;
                        #if HAPLA_AVX512
                        if (use_avx512 && R > 4) {
                            hapla_backproj_tile_avx512(
                                Z_list[fi], &w, loc_off, At_w, row_invK + m_cur, 1, N, R, 0, N, Y_C);
                        } else
                        #endif
                        #if HAPLA_AVX2
                        if (use_avx2) {
                            hapla_backproj_tile_avx2(
                                Z_list[fi], &w, loc_off, At_w, row_invK + m_cur, 1, N, R, 0, N, Y_C);
                        } else
                        #endif
                        {
                            hapla_backproj_tile_default(
                                Z_list[fi], &w, loc_off, At_w, row_invK + m_cur, 1, N, R, 0, N, Y_C);
                        }

                        for (Py_ssize_t k = 0; k < Kw; k++) {
                            const double* HAPLA_RESTRICT at_k = At_w + k * R;
                            for (Py_ssize_t r = 0; r < R; r++) {
                                double sv = invK * at_k[r];
                                double* HAPLA_RESTRICT wr = WC + r * R;
                                for (Py_ssize_t q = r; q < R; q++) wr[q] += sv * at_k[q];
                            }
                        }
                        m_cur += Kw;
                    }
                    if (loc_bad) {
                        bad = 1;
                        continue;
                    }
                    if (m_cur > 0) {
                        hapla_sparse_flush_v(
                            Atilde, row_invK, m_cur, U, Ut_all, Ut_tmp, use_ut_all,
                            N, R, n_tiles, m_idx, m_h, m_p, v_p, v_miss,
                            use_avx512, use_avx2_fma
                        );
                    }
                    for (Py_ssize_t a = 0; a < m_p; a++) {
                        v_p[m_idx[a]] = (m_h[a] == 1u) ? v_miss[a] : 0.0;
                    }
                    for (Py_ssize_t r = 0; r < R; r++) {
                        for (Py_ssize_t q = r + 1; q < R; q++) WC[q * R + r] = WC[r * R + q];
                    }

                    int any_v = 0;
                    for (Py_ssize_t i = 0; i < N; i++) {
                        if (v_p[i] != 0.0) { any_v = 1; break; }
                    }
                    if (any_v) {
                        has_v[bp] = 1;
                        memcpy(vt_p, v_p, (size_t)N * sizeof(double));
                        memcpy(vh_p, v_p, (size_t)N * sizeof(double));
                        for (Py_ssize_t a = 0; a < m_p; a++) {
                            if (m_h[a] == 1u) {
                                uint32_t si = m_idx[a];
                                vt_p[si] *= 0.5;
                                vh_p[si] *= 0.25;
                            }
                        }
                        memset(TE, 0, (size_t)R * (size_t)R * sizeof(double));
                        for (Py_ssize_t i = 0; i < N; i++) {
                            double vhi = vh_p[i];
                            if (vhi == 0.0) continue;
                            const double* HAPLA_RESTRICT ui = U + i * R;
                            for (Py_ssize_t r = 0; r < R; r++) {
                                double sv = vhi * ui[r];
                                double* HAPLA_RESTRICT tr = TE + r * R;
                                for (Py_ssize_t q = r; q < R; q++) tr[q] += sv * ui[q];
                            }
                        }
                        for (Py_ssize_t r = 0; r < R; r++) {
                            for (Py_ssize_t q = r + 1; q < R; q++) TE[q * R + r] = TE[r * R + q];
                        }
                        // W_E = M_p T_E M_p
                        for (Py_ssize_t r = 0; r < R; r++) {
                            const double* HAPLA_RESTRICT mr = M_p + r * R;
                            double* HAPLA_RESTRICT tr = TMP + r * R;
                            for (Py_ssize_t q = 0; q < R; q++) {
                                double s = 0.0;
                                for (Py_ssize_t k = 0; k < R; k++) s += mr[k] * TE[k * R + q];
                                tr[q] = s;
                            }
                        }
                        for (Py_ssize_t r = 0; r < R; r++) {
                            const double* HAPLA_RESTRICT tr = TMP + r * R;
                            for (Py_ssize_t q = r; q < R; q++) {
                                const double* HAPLA_RESTRICT mq = M_p + q * R;
                                double s = 0.0;
                                for (Py_ssize_t k = 0; k < R; k++) s += tr[k] * mq[k];
                                WE[r * R + q] = s;
                                WE[q * R + r] = s;
                            }
                        }
                    }

                    // Build sparse perturbation rows rC, rE and zC, zE for m_p missing samples
                    Py_ssize_t s0 = s_off[bp];
                    for (Py_ssize_t a = 0; a < m_p; a++) {
                        double delta = (m_h[a] == 0u) ? 1.0 : 0.5;
                        const double* HAPLA_RESTRICT ui = U + (Py_ssize_t)m_idx[a] * R;
                        double* HAPLA_RESTRICT da = d_mat + a * R;
                        for (Py_ssize_t r = 0; r < R; r++) da[r] = delta * ui[r];
                        double* HAPLA_RESTRICT zc = zC_all + (s0 + a) * R;
                        for (Py_ssize_t r = 0; r < R; r++) {
                            const double* HAPLA_RESTRICT wr = WC + r * R;
                            double s = 0.0;
                            for (Py_ssize_t q = 0; q < R; q++) s += wr[q] * da[q];
                            zc[r] = s;
                        }
                        if (any_v) {
                            double* HAPLA_RESTRICT ze = zE_all + (s0 + a) * R;
                            double* HAPLA_RESTRICT qe = qE_mat + a * R;
                            for (Py_ssize_t r = 0; r < R; r++) {
                                const double* HAPLA_RESTRICT wr = WE + r * R;
                                const double* HAPLA_RESTRICT mr = M_p + r * R;
                                double se = 0.0, sq = 0.0;
                                for (Py_ssize_t q = 0; q < R; q++) {
                                    se += wr[q] * da[q];
                                    sq += mr[q] * da[q];
                                }
                                ze[r] = se;
                                qe[r] = sq;
                            }
                        }
                    }

                    Py_ssize_t a = 0;
                    for (; a + 4 <= m_p; a += 4) {
                        const double* HAPLA_RESTRICT d0 = d_mat + (a + 0) * R;
                        const double* HAPLA_RESTRICT d1 = d_mat + (a + 1) * R;
                        const double* HAPLA_RESTRICT d2 = d_mat + (a + 2) * R;
                        const double* HAPLA_RESTRICT d3 = d_mat + (a + 3) * R;
                        double* HAPLA_RESTRICT rc0 = rC_all + (s0 + a + 0) * N;
                        double* HAPLA_RESTRICT rc1 = rC_all + (s0 + a + 1) * N;
                        double* HAPLA_RESTRICT rc2 = rC_all + (s0 + a + 2) * N;
                        double* HAPLA_RESTRICT rc3 = rC_all + (s0 + a + 3) * N;
                        for (Py_ssize_t j = 0; j < N; j++) {
                            const double* HAPLA_RESTRICT yj = Y_C + j * R;
                            double s0v = 0.0, s1v = 0.0, s2v = 0.0, s3v = 0.0;
                            for (Py_ssize_t r = 0; r < R; r++) {
                                double yr = yj[r];
                                s0v += d0[r] * yr;
                                s1v += d1[r] * yr;
                                s2v += d2[r] * yr;
                                s3v += d3[r] * yr;
                            }
                            rc0[j] = s0v; rc1[j] = s1v; rc2[j] = s2v; rc3[j] = s3v;
                        }
                    }
                    for (; a < m_p; a++) {
                        const double* HAPLA_RESTRICT da = d_mat + a * R;
                        double* HAPLA_RESTRICT rca = rC_all + (s0 + a) * N;
                        for (Py_ssize_t j = 0; j < N; j++) {
                            const double* HAPLA_RESTRICT yj = Y_C + j * R;
                            double sv = 0.0;
                            for (Py_ssize_t r = 0; r < R; r++) sv += da[r] * yj[r];
                            rca[j] = sv;
                        }
                    }
                    for (a = 0; a < m_p; a++) {
                        const double* HAPLA_RESTRICT zca = zC_all + (s0 + a) * R;
                        double* HAPLA_RESTRICT rca = rC_all + (s0 + a) * N;
                        for (Py_ssize_t b = 0; b < m_p; b++) {
                            const double* HAPLA_RESTRICT db = d_mat + b * R;
                            double dot = 0.0;
                            for (Py_ssize_t r = 0; r < R; r++) dot += zca[r] * db[r];
                            rca[m_idx[b]] += 0.5 * dot;
                        }
                    }

                    if (any_v) {
                        a = 0;
                        for (; a + 4 <= m_p; a += 4) {
                            const double* HAPLA_RESTRICT q0 = qE_mat + (a + 0) * R;
                            const double* HAPLA_RESTRICT q1 = qE_mat + (a + 1) * R;
                            const double* HAPLA_RESTRICT q2 = qE_mat + (a + 2) * R;
                            const double* HAPLA_RESTRICT q3 = qE_mat + (a + 3) * R;
                            double* HAPLA_RESTRICT re0 = rE_all + (s0 + a + 0) * N;
                            double* HAPLA_RESTRICT re1 = rE_all + (s0 + a + 1) * N;
                            double* HAPLA_RESTRICT re2 = rE_all + (s0 + a + 2) * N;
                            double* HAPLA_RESTRICT re3 = rE_all + (s0 + a + 3) * N;
                            for (Py_ssize_t j = 0; j < N; j++) {
                                double vtj = vt_p[j];
                                if (vtj == 0.0) {
                                    re0[j] = 0.0; re1[j] = 0.0; re2[j] = 0.0; re3[j] = 0.0;
                                    continue;
                                }
                                const double* HAPLA_RESTRICT uj = U + j * R;
                                double s0v = 0.0, s1v = 0.0, s2v = 0.0, s3v = 0.0;
                                for (Py_ssize_t r = 0; r < R; r++) {
                                    double ur = uj[r];
                                    s0v += q0[r] * ur;
                                    s1v += q1[r] * ur;
                                    s2v += q2[r] * ur;
                                    s3v += q3[r] * ur;
                                }
                                re0[j] = vtj * s0v; re1[j] = vtj * s1v;
                                re2[j] = vtj * s2v; re3[j] = vtj * s3v;
                            }
                        }
                        for (; a < m_p; a++) {
                            const double* HAPLA_RESTRICT qa = qE_mat + a * R;
                            double* HAPLA_RESTRICT rea = rE_all + (s0 + a) * N;
                            for (Py_ssize_t j = 0; j < N; j++) {
                                double vtj = vt_p[j];
                                if (vtj == 0.0) { rea[j] = 0.0; continue; }
                                const double* HAPLA_RESTRICT uj = U + j * R;
                                double sv = 0.0;
                                for (Py_ssize_t r = 0; r < R; r++) sv += qa[r] * uj[r];
                                rea[j] = vtj * sv;
                            }
                        }
                        for (a = 0; a < m_p; a++) {
                            const double* HAPLA_RESTRICT zea = zE_all + (s0 + a) * R;
                            double* HAPLA_RESTRICT rea = rE_all + (s0 + a) * N;
                            for (Py_ssize_t b = 0; b < m_p; b++) {
                                const double* HAPLA_RESTRICT db = d_mat + b * R;
                                double dot = 0.0;
                                for (Py_ssize_t r = 0; r < R; r++) dot += zea[r] * db[r];
                                rea[m_idx[b]] += 0.5 * dot;
                            }
                        }
                    }

                    status[p] = 1;
                }
            }

            if (bad) break;

            // Compact valid sparse rows and update global R x R W_C / W_E in deterministic order
            Py_ssize_t n_ok = 0, M_ok = 0;
            for (Py_ssize_t bp = 0; bp < B_pat; bp++) {
                Py_ssize_t p = p0 + bp;
                if (status[p] != 1) continue;
                n_ok++;
                const double* WC = WC_all + bp * R * R;
                for (Py_ssize_t k = 0; k < R * R; k++) W_C_glob[k] += WC[k];
                int hv = (int)has_v[bp];
                if (hv) {
                    const double* WE = WE_all + bp * R * R;
                    for (Py_ssize_t k = 0; k < R * R; k++) W_E_glob[k] += WE[k];
                }
                int64_t m0 = pat_m_off[p], m1 = pat_m_off[p + 1];
                Py_ssize_t s0 = s_off[bp];
                for (Py_ssize_t a = 0; a < (Py_ssize_t)(m1 - m0); a++) {
                    s_idx[M_ok] = s0 + a;
                    s_row[M_ok] = pat_m_idx[m0 + a];
                    s_has_v[M_ok] = (uint8_t)hv;
                    M_ok++;
                }
            }

            // Step 2: row-partitioned deterministic reduction into L_C, L_E, V, and upper C, E
            if (n_ok > 0) {
                int nt_s2 = ((Py_ssize_t)n_thr_max > n_rblk) ? (int)n_rblk : n_thr_max;
                int par_s2 = (nt_s2 > 1 && (n_ok * N * R + M_ok * N) >= 65536);
                (void)par_s2;
                #pragma omp parallel for schedule(static) num_threads(nt_s2) if (par_s2)
                for (Py_ssize_t rb = 0; rb < n_rblk; rb++) {
                    Py_ssize_t i0 = rb * row_blk;
                    Py_ssize_t i1 = (i0 + row_blk < N) ? (i0 + row_blk) : N;

                    for (Py_ssize_t bp = 0; bp < B_pat; bp++) {
                        if (status[p0 + bp] != 1) continue;
                        const double* HAPLA_RESTRICT yc_b = Y_C_all + bp * N * R;
                        const double* HAPLA_RESTRICT vp_b = v_all + bp * N;
                        const double* HAPLA_RESTRICT vt_b = vt_all + bp * N;
                        const double* HAPLA_RESTRICT mp_b = M_all + bp * R * R;
                        int hv = (int)has_v[bp];
                        for (Py_ssize_t i = i0; i < i1; i++) {
                            double* HAPLA_RESTRICT lc = L_C_glob + i * R;
                            const double* HAPLA_RESTRICT yci = yc_b + i * R;
                            for (Py_ssize_t r = 0; r < R; r++) lc[r] -= yci[r];
                            if (hv) {
                                V[i] += vp_b[i];
                                double vti = vt_b[i];
                                if (vti != 0.0) {
                                    double* HAPLA_RESTRICT le = L_E_glob + i * R;
                                    const double* HAPLA_RESTRICT ui = U + i * R;
                                    for (Py_ssize_t r = 0; r < R; r++) {
                                        double u_vt = vti * ui[r];
                                        const double* HAPLA_RESTRICT mr = mp_b + r * R;
                                        for (Py_ssize_t q = 0; q < R; q++) le[q] -= u_vt * mr[q];
                                    }
                                }
                            }
                        }
                    }

                    for (Py_ssize_t k = 0; k < M_ok; k++) {
                        Py_ssize_t s = s_idx[k];
                        Py_ssize_t row_s = (Py_ssize_t)s_row[k];
                        int hv = (int)s_has_v[k];
                        if (row_s >= i0 && row_s < i1) {
                            double* HAPLA_RESTRICT lc = L_C_glob + row_s * R;
                            const double* HAPLA_RESTRICT zc = zC_all + s * R;
                            for (Py_ssize_t r = 0; r < R; r++) lc[r] -= zc[r];
                            double* HAPLA_RESTRICT cr = C + row_s * N;
                            const double* HAPLA_RESTRICT rc = rC_all + s * N;
                            cr[row_s] += 2.0 * rc[row_s];
                            for (Py_ssize_t j = row_s + 1; j < N; j++) cr[j] += rc[j];
                            if (hv) {
                                double* HAPLA_RESTRICT le = L_E_glob + row_s * R;
                                const double* HAPLA_RESTRICT ze = zE_all + s * R;
                                for (Py_ssize_t r = 0; r < R; r++) le[r] -= ze[r];
                                double* HAPLA_RESTRICT er = E + row_s * N;
                                const double* HAPLA_RESTRICT re = rE_all + s * N;
                                er[row_s] += 2.0 * re[row_s];
                                for (Py_ssize_t j = row_s + 1; j < N; j++) er[j] += re[j];
                            }
                        }
                        Py_ssize_t col_end = (i1 < row_s) ? i1 : row_s;
                        if (i0 < col_end) {
                            const double* HAPLA_RESTRICT rc = rC_all + s * N;
                            for (Py_ssize_t i = i0; i < col_end; i++) {
                                C[i * N + row_s] += rc[i];
                            }
                            if (hv) {
                                const double* HAPLA_RESTRICT re = rE_all + s * N;
                                for (Py_ssize_t i = i0; i < col_end; i++) {
                                    E[i * N + row_s] += re[i];
                                }
                            }
                        }
                    }
                }
            }

            p0 = p1;
        }

        free(Ut_all_raw);
        free(Y_C_all); free(v_all); free(vt_all);
        free(M_all); free(WC_all); free(WE_all);
        free(rC_all); free(rE_all); free(zC_all); free(zE_all);
        free(has_v); free(s_off); free(s_idx); free(s_row); free(s_has_v);
        free(ws_raw);
        return bad ? 1 : 0;
    }

    // -------------------------------------------------------------------------
    // Exact four-decimal formatting and contiguous parallel matrix streaming
    // -------------------------------------------------------------------------

    static const char HAPLA_DIGITS2[201] =
        "0001020304050607080910111213141516171819"
        "2021222324252627282930313233343536373839"
        "4041424344454647484950515253545556575859"
        "6061626364656667686970717273747576777879"
        "8081828384858687888990919293949596979899";

    static inline int hapla_fixed4(double val, char* __restrict__ buf) {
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

    static int hapla_write_matrix(
        int fd,
        const double* __restrict__ A,
        const double* __restrict__ B,
        Py_ssize_t M,
        Py_ssize_t N
    ) {
        int copy = dup(fd);
        if (copy < 0) return -1;
        FILE* out = fdopen(copy, "wb");
        if (out == NULL) {
            close(copy);
            return -2;
        }
        setvbuf(out, NULL, _IONBF, 0);
        if (M == 0) {
            return (fclose(out) == 0) ? 0 : -4;
        }

        size_t width = (size_t)8 * (size_t)N + 32u;
        Py_ssize_t batch = (Py_ssize_t)((16u * 1024u * 1024u) / width);
        if (batch < 1) batch = 1;
        if (batch > 256) batch = 256;
        if (batch > M) batch = M;

        int max_thr = 1;
        #ifdef _OPENMP
        if (batch * N >= 65536) {
            max_thr = omp_get_max_threads();
            int tlim = omp_get_thread_limit();
            if (tlim > 0 && max_thr > tlim) max_thr = tlim;
            if (max_thr < 1) max_thr = 1;
            if ((Py_ssize_t)max_thr > batch) max_thr = (int)batch;
        }
        #endif
        Py_ssize_t per_thr = (batch + max_thr - 1) / max_thr;
        size_t init_cap = (size_t)per_thr * width + 64u;
        char** tbuf = (char**)calloc((size_t)max_thr, sizeof(char*));
        size_t* tcap = (size_t*)calloc((size_t)max_thr, sizeof(size_t));
        size_t* tlen = (size_t*)calloc((size_t)max_thr, sizeof(size_t));
        int alloc_ok = (tbuf != NULL && tcap != NULL && tlen != NULL);
        if (alloc_ok) {
            for (int tid = 0; tid < max_thr; tid++) {
                tbuf[tid] = (char*)malloc(init_cap);
                tcap[tid] = init_cap;
                if (!tbuf[tid]) { alloc_ok = 0; break; }
            }
        }
        if (!alloc_ok) {
            if (tbuf) {
                for (int tid = 0; tid < max_thr; tid++) free(tbuf[tid]);
            }
            free(tbuf); free(tcap); free(tlen);
            fclose(out);
            return -3;
        }

        int bad = 0;
        Py_ssize_t start = 0;
        while (start < M) {
            Py_ssize_t end = M - start;
            if (end > batch) end = batch;
            int nt = max_thr;
            if ((Py_ssize_t)nt > end) nt = (int)end;
            int par = (nt > 1 && end * N >= 65536);
            if (!par) nt = 1;
            (void)par;
            #pragma omp parallel for schedule(static) num_threads(nt) reduction(|:bad) if (par)
            for (int tid = 0; tid < nt; tid++) {
                Py_ssize_t r0 = ((Py_ssize_t)tid * end) / nt;
                Py_ssize_t r1 = ((Py_ssize_t)(tid + 1) * end) / nt;
                char* dst = tbuf[tid];
                size_t cap_i = tcap[tid];
                size_t pos = 0;
                int loc_bad = 0;
                for (Py_ssize_t i = r0; i < r1; i++) {
                    const double* __restrict__ ar = A + (start + i) * N;
                    const double* __restrict__ br = (B != NULL) ? (B + (start + i) * N) : NULL;
                    for (Py_ssize_t j = 0; j < N; j++) {
                        double val = (br == NULL) ? ar[j] : (ar[j] - br[j]);
                        if (val >= -2.0 && val <= 2.0) {
                            if (pos + 16u > cap_i) {
                                size_t ncap = cap_i * 2u + 64u;
                                char* nb = (char*)realloc(dst, ncap);
                                if (!nb) { loc_bad = 1; break; }
                                dst = nb;
                                cap_i = ncap;
                                tbuf[tid] = dst;
                                tcap[tid] = cap_i;
                            }
                            pos += (size_t)hapla_fixed4(val, dst + pos);
                        } else {
                            char tmp[384];
                            int d = snprintf(tmp, sizeof(tmp), "%.4f", val);
                            if (d < 0 || (size_t)d >= sizeof(tmp)) { loc_bad = 1; break; }
                            if (pos + (size_t)d + 2u > cap_i) {
                                size_t ncap = cap_i * 2u + (size_t)d + 64u;
                                char* nb = (char*)realloc(dst, ncap);
                                if (!nb) { loc_bad = 1; break; }
                                dst = nb;
                                cap_i = ncap;
                                tbuf[tid] = dst;
                                tcap[tid] = cap_i;
                            }
                            memcpy(dst + pos, tmp, (size_t)d);
                            pos += (size_t)d;
                        }
                        dst[pos++] = ' ';
                    }
                    if (loc_bad) break;
                    dst[pos - 1] = '\n';
                }
                tlen[tid] = pos;
                bad |= loc_bad;
            }
            if (bad) break;
            for (int tid = 0; tid < nt; tid++) {
                size_t len = tlen[tid];
                if (len > 0 && fwrite(tbuf[tid], 1, len, out) != len) {
                    bad = 1;
                    break;
                }
            }
            if (bad) break;
            start += end;
        }

        for (int tid = 0; tid < max_thr; tid++) free(tbuf[tid]);
        free(tbuf);
        free(tcap);
        free(tlen);
        if (fclose(out) != 0) bad = 1;
        return bad ? -4 : 0;
    }
    """
    void hapla_mirror_upper(f64*, Py_ssize_t) noexcept nogil
    int hapla_gram_accum(
        const u8*, const i64*, const u8*, const i64*, Py_ssize_t, Py_ssize_t, f64*, int, int, int
    ) noexcept nogil
    int hapla_eval_windows(
        const u8*, const i64*, const i64*, Py_ssize_t,
        const f64*, Py_ssize_t, Py_ssize_t,
        const f64*, f64*, f64*, f64*, int, int, int
    ) noexcept nogil
    void hapla_add_sym_rank2k(
        f64*, const f64*, const f64*, Py_ssize_t, Py_ssize_t, Py_ssize_t, Py_ssize_t, int
    ) noexcept nogil
    void hapla_sym_matmul(const f64*, const f64*, f64*, Py_ssize_t, Py_ssize_t) noexcept nogil
    int hapla_correlation(f64*, const f64*, Py_ssize_t) noexcept nogil
    int hapla_mgs2_qr(const f64*, Py_ssize_t, Py_ssize_t, f64*, f64*) noexcept nogil
    Py_ssize_t hapla_scan_miss(const u8*, Py_ssize_t, u32*, u8*, u64*, int) noexcept nogil
    int hapla_eval_patterns(
        const u8* const*, const i64* const*, const f64*, Py_ssize_t, Py_ssize_t, Py_ssize_t,
        const i64*, const u32*, const u8*, const i64*, const i32*, const i64*,
        f64*, f64*, f64*, f64*, Py_ssize_t, f64*, u8*, u8*,
        int, int, int, Py_ssize_t*, Py_ssize_t*
    ) noexcept nogil
    int hapla_eval_sparse_patterns(
        const u8* const*, const i64* const*, const f64*, Py_ssize_t, Py_ssize_t, Py_ssize_t,
        const i64*, const u32*, const u8*, const i64*, const i32*, const i64*,
        f64*, f64*, f64*, f64*, f64*, f64*, f64*, u8*, int, int, int
    ) noexcept nogil
    int hapla_write_matrix(int, const f64*, const f64*, Py_ssize_t, Py_ssize_t) noexcept nogil


### Mirror the upper triangle of a symmetric N x N matrix into the lower triangle
def mirrorUpper(f64[:, ::1] S):
    cdef Py_ssize_t N = S.shape[0]
    if S.shape[1] != N:
        raise ValueError("Symmetric matrix dimensions differ")
    if N > 1:
        with nogil:
            hapla_mirror_upper(&S[0, 0], N)


### Compute B = C @ U in parallel under blasThreads(1)
def symMatMul(const f64[:, ::1] C, const f64[:, ::1] U):
    cdef Py_ssize_t N = C.shape[0], R = U.shape[1]
    if C.shape[1] != N or U.shape[0] != N:
        raise ValueError("Matrix multiplication dimensions differ")
    cdef f64[:, ::1] B = np.empty((N, R), dtype=np.float64)
    if N > 0 and R > 0:
        with nogil:
            hapla_sym_matmul(&C[0, 0], &U[0, 0], &B[0, 0], N, R)
    return np.asarray(B)


### Accumulate X'X / K across active windows into a symmetric N x N matrix
def gramAccum(
    const u8[:, ::1] Z,
    const i64[::1] c,
    f64[:, ::1] S,
    const u8[::1] active = None,
    const i64[::1] obs = None,
    bint mirror = True,
):
    cdef:
        Py_ssize_t W = Z.shape[0], N = Z.shape[1] // 2
        const u8* act_ptr = NULL
        const i64* obs_ptr = NULL
        int err = 0, use_avx512 = hapla_has_avx512(), use_avx2 = hapla_has_avx2()
        int do_mir = 1 if mirror else 0
    if Z.shape[1] % 2 or c.shape[0] != W + 1 or S.shape[0] != N or S.shape[1] != N:
        raise ValueError("Invalid Gram matrix dimensions")
    if active is not None and active.shape[0] != W:
        raise ValueError("Active window mask length differs from window count")
    if obs is not None and obs.shape[0] != W:
        raise ValueError("Observed count length differs from window count")
    if W == 0 or N == 0:
        if do_mir and N > 1:
            with nogil:
                hapla_mirror_upper(&S[0, 0], N)
        return
    act_ptr = &active[0] if active is not None else NULL
    obs_ptr = &obs[0] if obs is not None else NULL
    with nogil:
        err = hapla_gram_accum(
            &Z[0, 0], &c[0], act_ptr, obs_ptr, W, N, &S[0, 0], use_avx512, use_avx2, do_mir
        )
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
        Py_ssize_t m, w, K
        const f64* h_ptr = NULL
        f64* b_ptr = NULL
        f64* ata_ptr = NULL
        int err = 0
        int use_avx512 = hapla_has_avx512()
        int use_avx2 = hapla_has_avx2()
        int use_avx2_fma = hapla_has_avx2_fma()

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
    h_ptr = &h[0] if h is not None else NULL
    b_ptr = &B_acc[0, 0] if B_acc is not None else NULL
    ata_ptr = &ATA_acc[0, 0] if ATA_acc is not None else NULL
    for m in range(n_win):
        w = win_idx[m]
        if w < 0 or w >= W:
            raise ValueError("Window index out of bounds")
        K = c[w + 1] - c[w]
        if K < 0 or K > 255:
            raise ValueError("Invalid cluster count in window offsets")

    with nogil:
        err = hapla_eval_windows(
            &Z[0, 0], &c[0], &win_idx[0], n_win,
            &U[0, 0], N, R, h_ptr, &v[0], b_ptr, ata_ptr,
            use_avx512, use_avx2, use_avx2_fma,
        )
    if err < 0:
        raise MemoryError("Cannot allocate expected-variance tile buffer")
    if err > 0:
        raise ValueError("Cluster label exceeds window cluster count")


### Extract sparse missingness pattern (sample indices and h in {0, 1}) for one window
def missingPattern(const u8[::1] z):
    cdef:
        Py_ssize_t N, count
        int use_avx2 = hapla_has_avx2()
    if z.shape[0] % 2:
        raise ValueError("Missingness pattern requires diploid haplotype rows")
    N = z.shape[0] // 2
    if N == 0:
        return np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.uint8)
    with nogil:
        count = hapla_scan_miss(&z[0], N, NULL, NULL, NULL, use_avx2)
    cdef u32[::1] idx = np.empty(count, dtype=np.uint32)
    cdef u8[::1] h_val = np.empty(count, dtype=np.uint8)
    if count > 0:
        with nogil:
            hapla_scan_miss(&z[0], N, &idx[0], &h_val[0], NULL, use_avx2)
    return np.asarray(idx), np.asarray(h_val)


### Extract CSR missingness patterns and 64-bit hashes for a batch of windows in parallel
def missingPatterns(const u8[:, ::1] Z, const i64[::1] w_miss):
    cdef:
        Py_ssize_t W = Z.shape[0], N = Z.shape[1] // 2, nw = w_miss.shape[0], m, total = 0
        int use_avx2 = hapla_has_avx2()
        i64[::1] counts = np.empty(nw, dtype=np.int64)
        i64[::1] offsets = np.empty(nw + 1, dtype=np.int64)
        u64[::1] hashes = np.empty(nw, dtype=np.uint64)
        u32[::1] idx_all
        u8[::1] h_all
    if Z.shape[1] % 2:
        raise ValueError("Missingness pattern requires diploid haplotype rows")
    for m in range(nw):
        if w_miss[m] < 0 or w_miss[m] >= W:
            raise ValueError("Window index out of bounds")
    if nw == 0:
        offsets[0] = 0
        return (
            np.asarray(hashes),
            np.asarray(offsets),
            np.empty(0, dtype=np.uint32),
            np.empty(0, dtype=np.uint8),
        )
    for m in prange(nw, nogil=True, schedule="static", use_threads_if=nw * N >= 65536):
        counts[m] = hapla_scan_miss(&Z[w_miss[m], 0], N, NULL, NULL, NULL, use_avx2)
    with nogil:
        offsets[0] = 0
        for m in range(nw):
            total += counts[m]
            offsets[m + 1] = total
    idx_all = np.empty(total, dtype=np.uint32)
    h_all = np.empty(total, dtype=np.uint8)
    for m in prange(nw, nogil=True, schedule="static", use_threads_if=nw * N >= 65536):
        if counts[m] > 0:
            hapla_scan_miss(
                &Z[w_miss[m], 0], N, &idx_all[offsets[m]], &h_all[offsets[m]], &hashes[m], use_avx2
            )
        else:
            hashes[m] = 0
    return np.asarray(hashes), np.asarray(offsets), np.asarray(idx_all), np.asarray(h_all)


### Evaluate a batch of independent missingness patterns in parallel directly into staging buffers
def evalPatterns(
    list data,
    const f64[:, ::1] Q_T,
    const i64[::1] pat_m_off,
    const u32[::1] pat_m_idx,
    const u8[::1] pat_m_h,
    const i64[::1] pat_w_off,
    const i32[::1] pat_f,
    const i64[::1] pat_w,
    f64[:, ::1] buf_LC,
    f64[:, ::1] buf_RC,
    f64[:, ::1] buf_LE,
    f64[:, ::1] buf_RE,
    f64[::1] V,
):
    cdef:
        Py_ssize_t n_files = len(data), K = Q_T.shape[0], N = Q_T.shape[1]
        Py_ssize_t n_pat = pat_m_off.shape[0] - 1, cap = buf_LC.shape[1]
        Py_ssize_t cols_C = 0, cols_E = 0, f, p_i, e_i, n_m = pat_m_idx.shape[0], n_w = pat_f.shape[0]
        int err = 0
        int use_avx512 = hapla_has_avx512()
        int use_avx2 = hapla_has_avx2()
        int use_avx2_fma = hapla_has_avx2_fma()
        u8[::1] status
        u8[::1] has_v
        const u8** Z_list = NULL
        const i64** c_list = NULL
        const u8[:, ::1] Z_view
        const i64[::1] c_view
    if n_pat < 0 or pat_w_off.shape[0] != n_pat + 1 or pat_m_h.shape[0] != n_m or pat_w.shape[0] != n_w:
        raise ValueError("Invalid pattern index dimensions")
    status = np.zeros(n_pat, dtype=np.uint8)
    has_v = np.zeros(n_pat, dtype=np.uint8)
    if n_pat == 0 or N == 0 or K == 0:
        return np.asarray(status), 0, 0
    if (
        buf_LC.shape[0] != N or buf_RC.shape[0] != N or buf_LE.shape[0] != N or buf_RE.shape[0] != N
        or buf_RC.shape[1] != cap or buf_LE.shape[1] != cap or buf_RE.shape[1] != cap
        or cap < n_pat * K or V.shape[0] != N
    ):
        raise ValueError("Pattern staging buffer dimensions differ")
    if pat_m_off[0] != 0 or pat_m_off[n_pat] > n_m or pat_w_off[0] != 0 or pat_w_off[n_pat] > n_w:
        raise ValueError("Invalid pattern CSR offsets")
    for p_i in range(n_pat):
        if pat_m_off[p_i] > pat_m_off[p_i + 1] or pat_w_off[p_i] > pat_w_off[p_i + 1]:
            raise ValueError("Invalid pattern CSR offsets")
    for e_i in range(pat_m_off[n_pat]):
        if <Py_ssize_t>pat_m_idx[e_i] >= N or pat_m_h[e_i] > 1:
            raise ValueError("Pattern sample index or haplotype count out of bounds")
    if n_files == 0:
        if pat_w_off[n_pat] > 0:
            raise ValueError("Pattern file index out of bounds")
        return np.asarray(status), 0, 0
    Z_list = <const u8**>malloc(<size_t>n_files * sizeof(const u8*))
    c_list = <const i64**>malloc(<size_t>n_files * sizeof(const i64*))
    if Z_list == NULL or c_list == NULL:
        free(Z_list)
        free(c_list)
        raise MemoryError("Cannot allocate pattern file pointer table")
    keep_views = []
    try:
        for f in range(n_files):
            Z_view = data[f][0]
            c_view = data[f][1]
            if Z_view.shape[1] != 2 * N or c_view.shape[0] != Z_view.shape[0] + 1:
                raise ValueError("Pattern data dimensions differ")
            keep_views.append((Z_view, c_view))
            Z_list[f] = &Z_view[0, 0] if Z_view.shape[0] > 0 else NULL
            c_list[f] = &c_view[0]
        for e_i in range(pat_w_off[n_pat]):
            if pat_f[e_i] < 0 or pat_f[e_i] >= n_files:
                raise ValueError("Pattern file index out of bounds")
            if pat_w[e_i] < 0 or pat_w[e_i] >= data[pat_f[e_i]][0].shape[0]:
                raise ValueError("Pattern window index out of bounds")
        with nogil:
            err = hapla_eval_patterns(
                Z_list, c_list, &Q_T[0, 0], N, K, n_pat,
                &pat_m_off[0],
                &pat_m_idx[0] if pat_m_idx.shape[0] > 0 else NULL,
                &pat_m_h[0] if pat_m_h.shape[0] > 0 else NULL,
                &pat_w_off[0],
                &pat_f[0] if pat_f.shape[0] > 0 else NULL,
                &pat_w[0] if pat_w.shape[0] > 0 else NULL,
                &buf_LC[0, 0], &buf_RC[0, 0], &buf_LE[0, 0], &buf_RE[0, 0], cap,
                &V[0], &status[0], &has_v[0],
                use_avx512, use_avx2, use_avx2_fma, &cols_C, &cols_E,
            )
    finally:
        free(Z_list)
        free(c_list)
    if err < 0:
        raise MemoryError("Cannot allocate pattern evaluation workspace")
    if err > 0:
        raise ValueError("Cluster label exceeds window cluster count")
    return np.asarray(status), cols_C, cols_E


### Evaluate sparse missingness patterns via exact low-rank perturbation of global U
def evalSparsePatterns(
    list data,
    const f64[:, ::1] U,
    const i64[::1] pat_m_off,
    const u32[::1] pat_m_idx,
    const u8[::1] pat_m_h,
    const i64[::1] pat_w_off,
    const i32[::1] pat_f,
    const i64[::1] pat_w,
    f64[:, ::1] C,
    f64[:, ::1] E,
    f64[:, ::1] L_C_glob,
    f64[:, ::1] W_C_glob,
    f64[:, ::1] L_E_glob,
    f64[:, ::1] W_E_glob,
    f64[::1] V,
):
    cdef:
        Py_ssize_t n_files = len(data), N = U.shape[0], R = U.shape[1]
        Py_ssize_t n_pat = pat_m_off.shape[0] - 1
        Py_ssize_t f, p_i, e_i, n_m = pat_m_idx.shape[0], n_w = pat_f.shape[0]
        int err = 0
        int use_avx512 = hapla_has_avx512()
        int use_avx2 = hapla_has_avx2()
        int use_avx2_fma = hapla_has_avx2_fma()
        u8[::1] status
        const u8** Z_list = NULL
        const i64** c_list = NULL
        const u8[:, ::1] Z_view
        const i64[::1] c_view
    if n_pat < 0 or pat_w_off.shape[0] != n_pat + 1 or pat_m_h.shape[0] != n_m or pat_w.shape[0] != n_w:
        raise ValueError("Invalid pattern index dimensions")
    status = np.zeros(n_pat, dtype=np.uint8)
    if n_pat == 0 or N == 0 or R == 0:
        return np.asarray(status)
    if (
        C.shape[0] != N or C.shape[1] != N or E.shape[0] != N or E.shape[1] != N
        or L_C_glob.shape[0] != N or L_C_glob.shape[1] != R
        or W_C_glob.shape[0] != R or W_C_glob.shape[1] != R
        or L_E_glob.shape[0] != N or L_E_glob.shape[1] != R
        or W_E_glob.shape[0] != R or W_E_glob.shape[1] != R
        or V.shape[0] != N
    ):
        raise ValueError("Sparse pattern accumulator dimensions differ")
    if pat_m_off[0] != 0 or pat_m_off[n_pat] > n_m or pat_w_off[0] != 0 or pat_w_off[n_pat] > n_w:
        raise ValueError("Invalid pattern CSR offsets")
    for p_i in range(n_pat):
        if pat_m_off[p_i] > pat_m_off[p_i + 1] or pat_w_off[p_i] > pat_w_off[p_i + 1]:
            raise ValueError("Invalid pattern CSR offsets")
    for e_i in range(pat_m_off[n_pat]):
        if <Py_ssize_t>pat_m_idx[e_i] >= N or pat_m_h[e_i] > 1:
            raise ValueError("Pattern sample index or haplotype count out of bounds")
    if n_files == 0:
        if pat_w_off[n_pat] > 0:
            raise ValueError("Pattern file index out of bounds")
        return np.asarray(status)
    Z_list = <const u8**>malloc(<size_t>n_files * sizeof(const u8*))
    c_list = <const i64**>malloc(<size_t>n_files * sizeof(const i64*))
    if Z_list == NULL or c_list == NULL:
        free(Z_list)
        free(c_list)
        raise MemoryError("Cannot allocate pattern file pointer table")
    keep_views = []
    try:
        for f in range(n_files):
            Z_view = data[f][0]
            c_view = data[f][1]
            if Z_view.shape[1] != 2 * N or c_view.shape[0] != Z_view.shape[0] + 1:
                raise ValueError("Pattern data dimensions differ")
            keep_views.append((Z_view, c_view))
            Z_list[f] = &Z_view[0, 0] if Z_view.shape[0] > 0 else NULL
            c_list[f] = &c_view[0]
        for e_i in range(pat_w_off[n_pat]):
            if pat_f[e_i] < 0 or pat_f[e_i] >= n_files:
                raise ValueError("Pattern file index out of bounds")
            if pat_w[e_i] < 0 or pat_w[e_i] >= data[pat_f[e_i]][0].shape[0]:
                raise ValueError("Pattern window index out of bounds")
        with nogil:
            err = hapla_eval_sparse_patterns(
                Z_list, c_list, &U[0, 0], N, R, n_pat,
                &pat_m_off[0],
                &pat_m_idx[0] if pat_m_idx.shape[0] > 0 else NULL,
                &pat_m_h[0] if pat_m_h.shape[0] > 0 else NULL,
                &pat_w_off[0],
                &pat_f[0] if pat_f.shape[0] > 0 else NULL,
                &pat_w[0] if pat_w.shape[0] > 0 else NULL,
                &C[0, 0], &E[0, 0],
                &L_C_glob[0, 0], &W_C_glob[0, 0],
                &L_E_glob[0, 0], &W_E_glob[0, 0],
                &V[0], &status[0],
                use_avx512, use_avx2, use_avx2_fma,
            )
    finally:
        free(Z_list)
        free(c_list)
    if err < 0:
        raise MemoryError("Cannot allocate sparse pattern evaluation workspace")
    if err > 0:
        raise ValueError("Cluster label exceeds window cluster count")
    return np.asarray(status)


### Two-pass MGS QR for well-conditioned tall matrices with optional exact full-rank proof
def mgsQR(const f64[:, ::1] D, bint check_rank = False):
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
    if check_rank:
        return np.asarray(Q_out), np.asarray(R_out), status == 2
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
                    bad |= 1
                else:
                    count = count + 1
            if b != 255:
                if b >= K:
                    bad |= 1
                else:
                    count = count + 1
        obs[w] = count
    if bad:
        raise ValueError("Cluster label exceeds window cluster count")
    return np.asarray(Z_out), np.asarray(obs)


### Add L R' + R L' directly into symmetric matrix A without an N x N temporary
def addSymRank2k(f64[:, ::1] A, const f64[:, ::1] L, const f64[:, ::1] R, Py_ssize_t cols = -1):
    cdef:
        Py_ssize_t N = A.shape[0], ldL = L.shape[1], ldR = R.shape[1]
        Py_ssize_t K = ldL if cols < 0 else cols
        int simd_lvl = 2 if hapla_has_avx512() else (1 if hapla_has_avx2_fma() else 0)
    if (
        A.shape[1] != N
        or L.shape[0] != N
        or R.shape[0] != N
        or K < 0
        or K > ldL
        or K > ldR
        or (cols < 0 and ldL != ldR)
    ):
        raise ValueError("Symmetric rank-2k dimensions differ")
    if N == 0 or K == 0:
        return
    with nogil:
        hapla_add_sym_rank2k(&A[0, 0], &L[0, 0], &R[0, 0], N, K, ldL, ldR, simd_lvl)


### Convert each symmetric covariance entry once using saved standard deviations
def correlation(f64[:, ::1] C, const f64[::1] d):
    cdef Py_ssize_t N = C.shape[0]
    cdef int err = 0
    if C.shape[1] != N or d.shape[0] != N:
        raise ValueError("Correlation matrix dimensions differ")
    if N > 0:
        with nogil:
            err = hapla_correlation(&C[0, 0], &d[0], N)
        if err != 0:
            raise MemoryError("Cannot allocate inverse standard deviation buffer")


### Stream bounded text blocks with optional subtraction to avoid another square matrix
def writeMatrix(int fd, const f64[:, ::1] A, const f64[:, ::1] B = None):
    cdef:
        Py_ssize_t M = A.shape[0], N = A.shape[1]
        const f64* a_ptr = NULL
        const f64* b_ptr = NULL
        int err = 0
    if N < 1:
        raise ValueError("Residual output requires nonempty rows")
    if B is not None and (B.shape[0] != M or B.shape[1] != N):
        raise ValueError("Correlation output dimensions differ")
    if M > 0:
        a_ptr = &A[0, 0]
        b_ptr = &B[0, 0] if B is not None else NULL
    with nogil:
        err = hapla_write_matrix(fd, a_ptr, b_ptr, M, N)
    if err == -1:
        raise OSError("Cannot duplicate residual output handle")
    if err == -2:
        raise OSError("Cannot open residual output stream")
    if err == -3:
        raise MemoryError("Cannot allocate residual output buffer")
    if err != 0:
        raise OSError("Failed to write residual correlations")
