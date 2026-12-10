# cython: language_level=3
# cython: boundscheck=False, wraparound=False, initializedcheck=False
# cython: cdivision=True
"""Direct label projections, SIMD Gram accumulation, fused variances, and correlation output."""

__author__ = "Jonas Meisner"

import numpy as np

cimport openmp as omp
from cython.parallel cimport prange
from libc.stdint cimport int64_t, uint8_t, uint32_t

from hapla._simd cimport hapla_has_avx2, hapla_has_avx2_fma, hapla_has_avx512

ctypedef uint8_t u8
ctypedef uint32_t u32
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
                    if (!is_m) {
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
                if (!is_m) {
                    for (int r = 0; r < ni; r += 4) {
                        __m256i a00 = _mm256_setzero_si256(), a01 = _mm256_setzero_si256();
                        __m256i a10 = _mm256_setzero_si256(), a11 = _mm256_setzero_si256();
                        __m256i a20 = _mm256_setzero_si256(), a21 = _mm256_setzero_si256();
                        __m256i a30 = _mm256_setzero_si256(), a31 = _mm256_setzero_si256();
                        const uint8_t* pi = AB_i + (size_t)ws * 128u + r;
                        const uint8_t* pj = AB_j + (size_t)ws * 128u;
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
        uint8x16_t v255 = vdupq_n_u8(255);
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
                if (!is_m) {
                    for (int r = 0; r < ni; r += 4) {
                        uint8x16_t a00 = vdupq_n_u8(0), a01 = vdupq_n_u8(0), a02 = vdupq_n_u8(0), a03 = vdupq_n_u8(0);
                        uint8x16_t a10 = vdupq_n_u8(0), a11 = vdupq_n_u8(0), a12 = vdupq_n_u8(0), a13 = vdupq_n_u8(0);
                        uint8x16_t a20 = vdupq_n_u8(0), a21 = vdupq_n_u8(0), a22 = vdupq_n_u8(0), a23 = vdupq_n_u8(0);
                        uint8x16_t a30 = vdupq_n_u8(0), a31 = vdupq_n_u8(0), a32 = vdupq_n_u8(0), a33 = vdupq_n_u8(0);
                        const uint8_t* pi = AB_i + (size_t)ws * 128u + r;
                        const uint8_t* pj = AB_j + (size_t)ws * 128u;
                        for (int w = ws; w < we; w++, pi += 128, pj += 128) {
                            uint8x16_t vai0 = vdupq_n_u8(pi[0]), vbi0 = vdupq_n_u8(pi[64]);
                            uint8x16_t vai1 = vdupq_n_u8(pi[1]), vbi1 = vdupq_n_u8(pi[65]);
                            uint8x16_t vai2 = vdupq_n_u8(pi[2]), vbi2 = vdupq_n_u8(pi[66]);
                            uint8x16_t vai3 = vdupq_n_u8(pi[3]), vbi3 = vdupq_n_u8(pi[67]);
                            uint8x16_t vaj, vbj;
                            vaj = vld1q_u8(pj +  0); vbj = vld1q_u8(pj + 64);
                            a00 = vsubq_u8(vsubq_u8(a00, vceqq_u8(vai0, vaj)), vceqq_u8(vai0, vbj));
                            a00 = vsubq_u8(vsubq_u8(a00, vceqq_u8(vbi0, vaj)), vceqq_u8(vbi0, vbj));
                            a10 = vsubq_u8(vsubq_u8(a10, vceqq_u8(vai1, vaj)), vceqq_u8(vai1, vbj));
                            a10 = vsubq_u8(vsubq_u8(a10, vceqq_u8(vbi1, vaj)), vceqq_u8(vbi1, vbj));
                            a20 = vsubq_u8(vsubq_u8(a20, vceqq_u8(vai2, vaj)), vceqq_u8(vai2, vbj));
                            a20 = vsubq_u8(vsubq_u8(a20, vceqq_u8(vbi2, vaj)), vceqq_u8(vbi2, vbj));
                            a30 = vsubq_u8(vsubq_u8(a30, vceqq_u8(vai3, vaj)), vceqq_u8(vai3, vbj));
                            a30 = vsubq_u8(vsubq_u8(a30, vceqq_u8(vbi3, vaj)), vceqq_u8(vbi3, vbj));
                            vaj = vld1q_u8(pj + 16); vbj = vld1q_u8(pj + 80);
                            a01 = vsubq_u8(vsubq_u8(a01, vceqq_u8(vai0, vaj)), vceqq_u8(vai0, vbj));
                            a01 = vsubq_u8(vsubq_u8(a01, vceqq_u8(vbi0, vaj)), vceqq_u8(vbi0, vbj));
                            a11 = vsubq_u8(vsubq_u8(a11, vceqq_u8(vai1, vaj)), vceqq_u8(vai1, vbj));
                            a11 = vsubq_u8(vsubq_u8(a11, vceqq_u8(vbi1, vaj)), vceqq_u8(vbi1, vbj));
                            a21 = vsubq_u8(vsubq_u8(a21, vceqq_u8(vai2, vaj)), vceqq_u8(vai2, vbj));
                            a21 = vsubq_u8(vsubq_u8(a21, vceqq_u8(vbi2, vaj)), vceqq_u8(vbi2, vbj));
                            a31 = vsubq_u8(vsubq_u8(a31, vceqq_u8(vai3, vaj)), vceqq_u8(vai3, vbj));
                            a31 = vsubq_u8(vsubq_u8(a31, vceqq_u8(vbi3, vaj)), vceqq_u8(vbi3, vbj));
                            vaj = vld1q_u8(pj + 32); vbj = vld1q_u8(pj + 96);
                            a02 = vsubq_u8(vsubq_u8(a02, vceqq_u8(vai0, vaj)), vceqq_u8(vai0, vbj));
                            a02 = vsubq_u8(vsubq_u8(a02, vceqq_u8(vbi0, vaj)), vceqq_u8(vbi0, vbj));
                            a12 = vsubq_u8(vsubq_u8(a12, vceqq_u8(vai1, vaj)), vceqq_u8(vai1, vbj));
                            a12 = vsubq_u8(vsubq_u8(a12, vceqq_u8(vbi1, vaj)), vceqq_u8(vbi1, vbj));
                            a22 = vsubq_u8(vsubq_u8(a22, vceqq_u8(vai2, vaj)), vceqq_u8(vai2, vbj));
                            a22 = vsubq_u8(vsubq_u8(a22, vceqq_u8(vbi2, vaj)), vceqq_u8(vbi2, vbj));
                            a32 = vsubq_u8(vsubq_u8(a32, vceqq_u8(vai3, vaj)), vceqq_u8(vai3, vbj));
                            a32 = vsubq_u8(vsubq_u8(a32, vceqq_u8(vbi3, vaj)), vceqq_u8(vbi3, vbj));
                            vaj = vld1q_u8(pj + 48); vbj = vld1q_u8(pj + 112);
                            a03 = vsubq_u8(vsubq_u8(a03, vceqq_u8(vai0, vaj)), vceqq_u8(vai0, vbj));
                            a03 = vsubq_u8(vsubq_u8(a03, vceqq_u8(vbi0, vaj)), vceqq_u8(vbi0, vbj));
                            a13 = vsubq_u8(vsubq_u8(a13, vceqq_u8(vai1, vaj)), vceqq_u8(vai1, vbj));
                            a13 = vsubq_u8(vsubq_u8(a13, vceqq_u8(vbi1, vaj)), vceqq_u8(vbi1, vbj));
                            a23 = vsubq_u8(vsubq_u8(a23, vceqq_u8(vai2, vaj)), vceqq_u8(vai2, vbj));
                            a23 = vsubq_u8(vsubq_u8(a23, vceqq_u8(vbi2, vaj)), vceqq_u8(vbi2, vbj));
                            a33 = vsubq_u8(vsubq_u8(a33, vceqq_u8(vai3, vaj)), vceqq_u8(vai3, vbj));
                            a33 = vsubq_u8(vsubq_u8(a33, vceqq_u8(vbi3, vaj)), vceqq_u8(vbi3, vbj));
                        }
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
                                uint8x16_t vaj = vld1q_u8(pj);
                                uint8x16_t vbj = vld1q_u8(pj + 64);
                                uint8x16_t maj = vmvnq_u8(vceqq_u8(vaj, v255));
                                uint8x16_t mbj = vmvnq_u8(vceqq_u8(vbj, v255));
                                uint8x16_t vai, vbi;
                                vai = vdupq_n_u8(pi[0]); vbi = vdupq_n_u8(pi[64]);
                                a0 = vsubq_u8(a0, vandq_u8(vceqq_u8(vai, vaj), maj));
                                a0 = vsubq_u8(a0, vandq_u8(vceqq_u8(vai, vbj), mbj));
                                a0 = vsubq_u8(a0, vandq_u8(vceqq_u8(vbi, vaj), maj));
                                a0 = vsubq_u8(a0, vandq_u8(vceqq_u8(vbi, vbj), mbj));
                                vai = vdupq_n_u8(pi[1]); vbi = vdupq_n_u8(pi[65]);
                                a1 = vsubq_u8(a1, vandq_u8(vceqq_u8(vai, vaj), maj));
                                a1 = vsubq_u8(a1, vandq_u8(vceqq_u8(vai, vbj), mbj));
                                a1 = vsubq_u8(a1, vandq_u8(vceqq_u8(vbi, vaj), maj));
                                a1 = vsubq_u8(a1, vandq_u8(vceqq_u8(vbi, vbj), mbj));
                                vai = vdupq_n_u8(pi[2]); vbi = vdupq_n_u8(pi[66]);
                                a2 = vsubq_u8(a2, vandq_u8(vceqq_u8(vai, vaj), maj));
                                a2 = vsubq_u8(a2, vandq_u8(vceqq_u8(vai, vbj), mbj));
                                a2 = vsubq_u8(a2, vandq_u8(vceqq_u8(vbi, vaj), maj));
                                a2 = vsubq_u8(a2, vandq_u8(vceqq_u8(vbi, vbj), mbj));
                                vai = vdupq_n_u8(pi[3]); vbi = vdupq_n_u8(pi[67]);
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
                for (int r = 0; r < ni; r++) {
                    for (int c = 0; c < nj; c++) {
                        tile[r][c] += (double)acc32[r][c] * invK;
                    }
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
                        if (!is_m) {
                            for (int w = ws; w < we; w++, pi += 128, pj += 128) {
                                __m128i aj = _mm_load_si128((const __m128i*)pj);
                                __m128i bj = _mm_load_si128((const __m128i*)(pj + 64));
                                __m128i ai, bi;
                                ai = _mm_set1_epi8((char)pi[0]); bi = _mm_set1_epi8((char)pi[64]);
                                a0 = _mm_sub_epi8(_mm_sub_epi8(a0, _mm_cmpeq_epi8(ai, aj)), _mm_cmpeq_epi8(ai, bj));
                                a0 = _mm_sub_epi8(_mm_sub_epi8(a0, _mm_cmpeq_epi8(bi, aj)), _mm_cmpeq_epi8(bi, bj));
                                ai = _mm_set1_epi8((char)pi[1]); bi = _mm_set1_epi8((char)pi[65]);
                                a1 = _mm_sub_epi8(_mm_sub_epi8(a1, _mm_cmpeq_epi8(ai, aj)), _mm_cmpeq_epi8(ai, bj));
                                a1 = _mm_sub_epi8(_mm_sub_epi8(a1, _mm_cmpeq_epi8(bi, aj)), _mm_cmpeq_epi8(bi, bj));
                                ai = _mm_set1_epi8((char)pi[2]); bi = _mm_set1_epi8((char)pi[66]);
                                a2 = _mm_sub_epi8(_mm_sub_epi8(a2, _mm_cmpeq_epi8(ai, aj)), _mm_cmpeq_epi8(ai, bj));
                                a2 = _mm_sub_epi8(_mm_sub_epi8(a2, _mm_cmpeq_epi8(bi, aj)), _mm_cmpeq_epi8(bi, bj));
                                ai = _mm_set1_epi8((char)pi[3]); bi = _mm_set1_epi8((char)pi[67]);
                                a3 = _mm_sub_epi8(_mm_sub_epi8(a3, _mm_cmpeq_epi8(ai, aj)), _mm_cmpeq_epi8(ai, bj));
                                a3 = _mm_sub_epi8(_mm_sub_epi8(a3, _mm_cmpeq_epi8(bi, aj)), _mm_cmpeq_epi8(bi, bj));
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

    static int hapla_gram_accum(
        const uint8_t* __restrict__ Z,
        const int64_t* __restrict__ c_off,
        const uint8_t* __restrict__ active,
        const int64_t* __restrict__ obs,
        Py_ssize_t W,
        Py_ssize_t N,
        double* __restrict__ S,
        int use_avx512,
        int use_avx2
    ) {
        if (W <= 0 || N <= 0) return 0;
        Py_ssize_t Np = (N + 63) & ~(Py_ssize_t)63;
        int n_panels = (int)(Np / 64);
        // Bounded temporary workspace <= 32 MiB and max_wb <= 262144 (exact int32 conversion)
        Py_ssize_t max_wb = (32 * 1024 * 1024) / (2 * Np);
        if (max_wb > 262144) max_wb = 262144;
        if (max_wb < 1) max_wb = 1;
        if (max_wb > W) max_wb = W;

        size_t ab_bytes = (size_t)n_panels * (size_t)max_wb * 128u;
        void* ab_raw = malloc(ab_bytes + 64u);
        int* src_w = (int*)malloc((size_t)max_wb * sizeof(int));
        int n_tiles = n_panels * (n_panels + 1) / 2;
        int* ti_arr = (int*)malloc((size_t)n_tiles * sizeof(int));
        int* tj_arr = (int*)malloc((size_t)n_tiles * sizeof(int));
        if (!ab_raw || !src_w || !ti_arr || !tj_arr) {
            free(ab_raw); free(src_w); free(ti_arr); free(tj_arr);
            return -1;
        }
        uint8_t* AB = (uint8_t*)(((uintptr_t)ab_raw + 63u) & ~(uintptr_t)63u);

        int tidx = 0;
        for (int ti = 0; ti < n_panels; ti++) {
            for (int tj = ti; tj < n_panels; tj++) {
                ti_arr[tidx] = ti;
                tj_arr[tidx] = tj;
                tidx++;
            }
        }

        (void)use_avx512;
        (void)use_avx2;
        int touched = 0;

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
                if (obs != NULL && obs[w] == 0) continue;
                int is_m = (obs != NULL && obs[w] < 2 * N) ? 1 : 0;
                counts[(is_m << 8) | (int)K]++;
            }

            int n_groups = 0;
            int group_K[512], group_miss[512], group_off[513], cur_pos[512];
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
            touched = 1;

            for (Py_ssize_t j = 0; j < nw_blk; j++) {
                Py_ssize_t w = wb0 + j;
                if (active != NULL && !active[w]) continue;
                int64_t K = c_off[w + 1] - c_off[w];
                if (K <= 0 || K > 255) continue;
                if (obs != NULL && obs[w] == 0) continue;
                int is_m = (obs != NULL && obs[w] < 2 * N) ? 1 : 0;
                src_w[cur_pos[(is_m << 8) | (int)K]++] = (int)j;
            }

            const uint8_t* Z_blk = Z + wb0 * (2 * N);
            int par_pack = (n_panels >= 2 && (int64_t)total_w * N >= 131072);
            (void)par_pack;
            #pragma omp parallel for schedule(static) if (par_pack)
            for (int p = 0; p < n_panels; p++) {
                uint8_t* dst_p = AB + (size_t)p * (size_t)total_w * 128u;
                #if HAPLA_AVX2
                if (use_avx2) {
                    hapla_pack_panel_avx2(Z_blk, src_w, total_w, N, p, dst_p);
                } else
                #endif
                {
                    hapla_pack_panel_default(Z_blk, src_w, total_w, N, p, dst_p);
                }
            }

            int use_par = (n_tiles >= 4 && (int64_t)total_w * N * N >= 500000);
            (void)use_par;
            #pragma omp parallel if (use_par)
            {
                HAPLA_ALIGN(64) double tile[64][64];
                HAPLA_ALIGN(64) uint32_t acc32[64][64];
                #pragma omp for schedule(dynamic, 4)
                for (int t = 0; t < n_tiles; t++) {
                    int pi = ti_arr[t];
                    int pj = tj_arr[t];
                    int i0 = pi * 64;
                    int j0 = pj * 64;
                    int ni = (N - i0 < 64) ? (int)(N - i0) : 64;
                    int nj = (N - j0 < 64) ? (int)(N - j0) : 64;
                    const uint8_t* AB_i = AB + (size_t)pi * (size_t)total_w * 128u;
                    const uint8_t* AB_j = AB + (size_t)pj * (size_t)total_w * 128u;

                    #if HAPLA_AVX512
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

                    // Accumulate upper triangle only; mirror once after all chunks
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

        if (touched) {
            int par_mir = (n_tiles >= 4 && N >= 256);
            (void)par_mir;
            #pragma omp parallel for schedule(dynamic, 4) if (par_mir)
            for (int t = 0; t < n_tiles; t++) {
                int i0 = ti_arr[t] * 64;
                int j0 = tj_arr[t] * 64;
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
                        double* __restrict__ dst = S + (Py_ssize_t)(j0 + c) * N + i0;
                        for (int r = 0; r < ni; r++) {
                            dst[r] = S[(Py_ssize_t)(i0 + r) * N + (j0 + c)];
                        }
                    }
                }
            }
        }

        free(ab_raw); free(src_w); free(ti_arr); free(tj_arr);
        return 0;
    }

    // -------------------------------------------------------------------------
    // Window projection, tiled backprojection, and SIMD expected variance
    // -------------------------------------------------------------------------

    #if HAPLA_AVX512
    HAPLA_TARGET_AVX512
    static int hapla_proj_win_avx512(
        const uint8_t* HAPLA_RESTRICT zw,
        const double* HAPLA_RESTRICT U,
        Py_ssize_t N,
        Py_ssize_t R,
        Py_ssize_t K,
        double* HAPLA_RESTRICT Aw
    ) {
        const __m512d vtwo = _mm512_set1_pd(2.0);
        const Py_ssize_t R8 = R & ~(Py_ssize_t)7;
        const __mmask8 tail_m = (R > R8) ? (__mmask8)((1u << (unsigned)(R - R8)) - 1u) : 0;
        int bad = 0;
        for (Py_ssize_t i = 0; i < N; i++) {
            uint8_t a = zw[2 * i];
            uint8_t b = zw[2 * i + 1];
            const double* HAPLA_RESTRICT ui = U + i * R;
            if (a == b) {
                if (a != 255u) {
                    if ((Py_ssize_t)a >= K) { bad = 1; continue; }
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
                if ((Py_ssize_t)a >= K || (Py_ssize_t)b >= K) { bad = 1; continue; }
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
                if ((Py_ssize_t)x >= K) { bad = 1; continue; }
                double* HAPLA_RESTRICT xp = Aw + (Py_ssize_t)x * R;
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
    HAPLA_TARGET_AVX2
    static int hapla_proj_win_avx2(
        const uint8_t* __restrict__ zw,
        const double* __restrict__ U,
        Py_ssize_t N,
        Py_ssize_t R,
        Py_ssize_t K,
        double* __restrict__ Aw
    ) {
        const __m256d vtwo = _mm256_set1_pd(2.0);
        int bad = 0;
        for (Py_ssize_t i = 0; i < N; i++) {
            uint8_t a = zw[2 * i];
            uint8_t b = zw[2 * i + 1];
            const double* __restrict__ ui = U + i * R;
            if (a == b) {
                if (a != 255u) {
                    if ((Py_ssize_t)a >= K) { bad = 1; continue; }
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
                if ((Py_ssize_t)a >= K || (Py_ssize_t)b >= K) { bad = 1; continue; }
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
                if ((Py_ssize_t)x >= K) { bad = 1; continue; }
                double* __restrict__ xp = Aw + (Py_ssize_t)x * R;
                Py_ssize_t q = 0;
                for (; q + 4 <= R; q += 4) {
                    _mm256_storeu_pd(
                        xp + q, _mm256_add_pd(_mm256_loadu_pd(xp + q), _mm256_loadu_pd(ui + q)));
                }
                for (; q < R; q++) xp[q] += ui[q];
            }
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

    static int hapla_proj_win_default(
        const uint8_t* __restrict__ zw,
        const double* __restrict__ U,
        Py_ssize_t N,
        Py_ssize_t R,
        Py_ssize_t K,
        double* __restrict__ Aw
    ) {
        int bad = 0;
        #if HAPLA_NEON
        const float64x2_t vtwo = vdupq_n_f64(2.0);
        #endif
        for (Py_ssize_t i = 0; i < N; i++) {
            uint8_t a = zw[2 * i];
            uint8_t b = zw[2 * i + 1];
            const double* __restrict__ ui = U + i * R;
            if (a == b) {
                if (a != 255u) {
                    if ((Py_ssize_t)a >= K) { bad = 1; continue; }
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
                if ((Py_ssize_t)a >= K || (Py_ssize_t)b >= K) { bad = 1; continue; }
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
                if ((Py_ssize_t)x >= K) { bad = 1; continue; }
                double* __restrict__ xp = Aw + (Py_ssize_t)x * R;
                Py_ssize_t q = 0;
                #if HAPLA_NEON
                for (; q + 2 <= R; q += 2) {
                    vst1q_f64(xp + q, vaddq_f64(vld1q_f64(xp + q), vld1q_f64(ui + q)));
                }
                #endif
                for (; q < R; q++) xp[q] += ui[q];
            }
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
        if (ni > 32) {
            __m512d vl0 = vzero, vl1 = vzero, vl2 = vzero, vl3 = vzero;
            __m512d vl4 = vzero, vl5 = vzero, vl6 = vzero, vl7 = vzero;
            for (Py_ssize_t a = 0; a < M; a++) {
                const double* HAPLA_RESTRICT aa = A + a * R;
                __m512d va = _mm512_set1_pd(aa[0]);
                __m512d p0 = _mm512_mul_pd(va, _mm512_loadu_pd(Ut +  0));
                __m512d p1 = _mm512_mul_pd(va, _mm512_loadu_pd(Ut +  8));
                __m512d p2 = _mm512_mul_pd(va, _mm512_loadu_pd(Ut + 16));
                __m512d p3 = _mm512_mul_pd(va, _mm512_loadu_pd(Ut + 24));
                __m512d p4 = _mm512_mul_pd(va, _mm512_loadu_pd(Ut + 32));
                __m512d p5 = _mm512_mul_pd(va, _mm512_loadu_pd(Ut + 40));
                __m512d p6 = _mm512_mul_pd(va, _mm512_loadu_pd(Ut + 48));
                __m512d p7 = _mm512_mul_pd(va, _mm512_loadu_pd(Ut + 56));
                for (Py_ssize_t r = 1; r < R; r++) {
                    va = _mm512_set1_pd(aa[r]);
                    const double* HAPLA_RESTRICT ur = Ut + r * 64;
                    p0 = _mm512_fmadd_pd(va, _mm512_loadu_pd(ur +  0), p0);
                    p1 = _mm512_fmadd_pd(va, _mm512_loadu_pd(ur +  8), p1);
                    p2 = _mm512_fmadd_pd(va, _mm512_loadu_pd(ur + 16), p2);
                    p3 = _mm512_fmadd_pd(va, _mm512_loadu_pd(ur + 24), p3);
                    p4 = _mm512_fmadd_pd(va, _mm512_loadu_pd(ur + 32), p4);
                    p5 = _mm512_fmadd_pd(va, _mm512_loadu_pd(ur + 40), p5);
                    p6 = _mm512_fmadd_pd(va, _mm512_loadu_pd(ur + 48), p6);
                    p7 = _mm512_fmadd_pd(va, _mm512_loadu_pd(ur + 56), p7);
                }
                __m512d vi = _mm512_set1_pd(row_invK[a]);
                vl0 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(p0, _mm512_fnmadd_pd(p0, vhalf, vone)), vzero), vi, vl0);
                vl1 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(p1, _mm512_fnmadd_pd(p1, vhalf, vone)), vzero), vi, vl1);
                vl2 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(p2, _mm512_fnmadd_pd(p2, vhalf, vone)), vzero), vi, vl2);
                vl3 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(p3, _mm512_fnmadd_pd(p3, vhalf, vone)), vzero), vi, vl3);
                vl4 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(p4, _mm512_fnmadd_pd(p4, vhalf, vone)), vzero), vi, vl4);
                vl5 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(p5, _mm512_fnmadd_pd(p5, vhalf, vone)), vzero), vi, vl5);
                vl6 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(p6, _mm512_fnmadd_pd(p6, vhalf, vone)), vzero), vi, vl6);
                vl7 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(p7, _mm512_fnmadd_pd(p7, vhalf, vone)), vzero), vi, vl7);
            }
            _mm512_storeu_pd(v_loc +  0, vl0); _mm512_storeu_pd(v_loc +  8, vl1);
            _mm512_storeu_pd(v_loc + 16, vl2); _mm512_storeu_pd(v_loc + 24, vl3);
            _mm512_storeu_pd(v_loc + 32, vl4); _mm512_storeu_pd(v_loc + 40, vl5);
            _mm512_storeu_pd(v_loc + 48, vl6); _mm512_storeu_pd(v_loc + 56, vl7);
            return;
        }
        for (Py_ssize_t t = 0; t < ni; t += 32) {
            __m512d vl0 = vzero, vl1 = vzero, vl2 = vzero, vl3 = vzero;
            Py_ssize_t a = 0;
            for (; a + 2 <= M; a += 2) {
                const double* HAPLA_RESTRICT aa = A + a * R;
                const double* HAPLA_RESTRICT ab = aa + R;
                __m512d va = _mm512_set1_pd(aa[0]);
                __m512d vb = _mm512_set1_pd(ab[0]);
                __m512d u0 = _mm512_loadu_pd(Ut + t +  0);
                __m512d u1 = _mm512_loadu_pd(Ut + t +  8);
                __m512d u2 = _mm512_loadu_pd(Ut + t + 16);
                __m512d u3 = _mm512_loadu_pd(Ut + t + 24);
                __m512d p0 = _mm512_mul_pd(va, u0), p1 = _mm512_mul_pd(va, u1);
                __m512d p2 = _mm512_mul_pd(va, u2), p3 = _mm512_mul_pd(va, u3);
                __m512d q0 = _mm512_mul_pd(vb, u0), q1 = _mm512_mul_pd(vb, u1);
                __m512d q2 = _mm512_mul_pd(vb, u2), q3 = _mm512_mul_pd(vb, u3);
                for (Py_ssize_t r = 1; r < R; r++) {
                    va = _mm512_set1_pd(aa[r]);
                    vb = _mm512_set1_pd(ab[r]);
                    const double* HAPLA_RESTRICT ur = Ut + r * 64 + t;
                    u0 = _mm512_loadu_pd(ur +  0); p0 = _mm512_fmadd_pd(va, u0, p0); q0 = _mm512_fmadd_pd(vb, u0, q0);
                    u1 = _mm512_loadu_pd(ur +  8); p1 = _mm512_fmadd_pd(va, u1, p1); q1 = _mm512_fmadd_pd(vb, u1, q1);
                    u2 = _mm512_loadu_pd(ur + 16); p2 = _mm512_fmadd_pd(va, u2, p2); q2 = _mm512_fmadd_pd(vb, u2, q2);
                    u3 = _mm512_loadu_pd(ur + 24); p3 = _mm512_fmadd_pd(va, u3, p3); q3 = _mm512_fmadd_pd(vb, u3, q3);
                }
                __m512d vi0 = _mm512_set1_pd(row_invK[a]);
                vl0 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(p0, _mm512_fnmadd_pd(p0, vhalf, vone)), vzero), vi0, vl0);
                vl1 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(p1, _mm512_fnmadd_pd(p1, vhalf, vone)), vzero), vi0, vl1);
                vl2 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(p2, _mm512_fnmadd_pd(p2, vhalf, vone)), vzero), vi0, vl2);
                vl3 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(p3, _mm512_fnmadd_pd(p3, vhalf, vone)), vzero), vi0, vl3);
                __m512d vi1 = _mm512_set1_pd(row_invK[a + 1]);
                vl0 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(q0, _mm512_fnmadd_pd(q0, vhalf, vone)), vzero), vi1, vl0);
                vl1 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(q1, _mm512_fnmadd_pd(q1, vhalf, vone)), vzero), vi1, vl1);
                vl2 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(q2, _mm512_fnmadd_pd(q2, vhalf, vone)), vzero), vi1, vl2);
                vl3 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(q3, _mm512_fnmadd_pd(q3, vhalf, vone)), vzero), vi1, vl3);
            }
            for (; a < M; a++) {
                const double* HAPLA_RESTRICT aa = A + a * R;
                __m512d va = _mm512_set1_pd(aa[0]);
                __m512d p0 = _mm512_mul_pd(va, _mm512_loadu_pd(Ut + t +  0));
                __m512d p1 = _mm512_mul_pd(va, _mm512_loadu_pd(Ut + t +  8));
                __m512d p2 = _mm512_mul_pd(va, _mm512_loadu_pd(Ut + t + 16));
                __m512d p3 = _mm512_mul_pd(va, _mm512_loadu_pd(Ut + t + 24));
                for (Py_ssize_t r = 1; r < R; r++) {
                    va = _mm512_set1_pd(aa[r]);
                    const double* HAPLA_RESTRICT ur = Ut + r * 64 + t;
                    p0 = _mm512_fmadd_pd(va, _mm512_loadu_pd(ur +  0), p0);
                    p1 = _mm512_fmadd_pd(va, _mm512_loadu_pd(ur +  8), p1);
                    p2 = _mm512_fmadd_pd(va, _mm512_loadu_pd(ur + 16), p2);
                    p3 = _mm512_fmadd_pd(va, _mm512_loadu_pd(ur + 24), p3);
                }
                __m512d vi = _mm512_set1_pd(row_invK[a]);
                vl0 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(p0, _mm512_fnmadd_pd(p0, vhalf, vone)), vzero), vi, vl0);
                vl1 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(p1, _mm512_fnmadd_pd(p1, vhalf, vone)), vzero), vi, vl1);
                vl2 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(p2, _mm512_fnmadd_pd(p2, vhalf, vone)), vzero), vi, vl2);
                vl3 = _mm512_fmadd_pd(_mm512_max_pd(_mm512_mul_pd(p3, _mm512_fnmadd_pd(p3, vhalf, vone)), vzero), vi, vl3);
            }
            _mm512_storeu_pd(v_loc + t +  0, vl0);
            _mm512_storeu_pd(v_loc + t +  8, vl1);
            _mm512_storeu_pd(v_loc + t + 16, vl2);
            _mm512_storeu_pd(v_loc + t + 24, vl3);
        }
    }

    HAPLA_TARGET_AVX512
    static void hapla_exp_var_missing_avx512(
        const double* HAPLA_RESTRICT A,
        const double* HAPLA_RESTRICT Ut,
        const double* HAPLA_RESTRICT row_invK,
        const double* HAPLA_RESTRICT h_loc,
        const double* HAPLA_RESTRICT inv_h_loc,
        Py_ssize_t M,
        Py_ssize_t ni,
        Py_ssize_t R,
        double* HAPLA_RESTRICT v_loc
    ) {
        const __m512d vzero = _mm512_setzero_pd();
        const __m512d vone = _mm512_set1_pd(1.0);
        for (Py_ssize_t t = 0; t < ni; t += 32) {
            const __m512d vh0 = _mm512_loadu_pd(h_loc + t +  0), vih0 = _mm512_loadu_pd(inv_h_loc + t +  0);
            const __m512d vh1 = _mm512_loadu_pd(h_loc + t +  8), vih1 = _mm512_loadu_pd(inv_h_loc + t +  8);
            const __m512d vh2 = _mm512_loadu_pd(h_loc + t + 16), vih2 = _mm512_loadu_pd(inv_h_loc + t + 16);
            const __m512d vh3 = _mm512_loadu_pd(h_loc + t + 24), vih3 = _mm512_loadu_pd(inv_h_loc + t + 24);
            __m512d vl0 = vzero, vl1 = vzero, vl2 = vzero, vl3 = vzero;
            Py_ssize_t a = 0;
            for (; a + 2 <= M; a += 2) {
                const double* HAPLA_RESTRICT aa = A + a * R;
                const double* HAPLA_RESTRICT ab = aa + R;
                __m512d va = _mm512_set1_pd(aa[0]);
                __m512d vb = _mm512_set1_pd(ab[0]);
                __m512d u0 = _mm512_loadu_pd(Ut + t +  0);
                __m512d u1 = _mm512_loadu_pd(Ut + t +  8);
                __m512d u2 = _mm512_loadu_pd(Ut + t + 16);
                __m512d u3 = _mm512_loadu_pd(Ut + t + 24);
                __m512d p0 = _mm512_mul_pd(va, u0), p1 = _mm512_mul_pd(va, u1);
                __m512d p2 = _mm512_mul_pd(va, u2), p3 = _mm512_mul_pd(va, u3);
                __m512d q0 = _mm512_mul_pd(vb, u0), q1 = _mm512_mul_pd(vb, u1);
                __m512d q2 = _mm512_mul_pd(vb, u2), q3 = _mm512_mul_pd(vb, u3);
                for (Py_ssize_t r = 1; r < R; r++) {
                    va = _mm512_set1_pd(aa[r]);
                    vb = _mm512_set1_pd(ab[r]);
                    const double* HAPLA_RESTRICT ur = Ut + r * 64 + t;
                    u0 = _mm512_loadu_pd(ur +  0); p0 = _mm512_fmadd_pd(va, u0, p0); q0 = _mm512_fmadd_pd(vb, u0, q0);
                    u1 = _mm512_loadu_pd(ur +  8); p1 = _mm512_fmadd_pd(va, u1, p1); q1 = _mm512_fmadd_pd(vb, u1, q1);
                    u2 = _mm512_loadu_pd(ur + 16); p2 = _mm512_fmadd_pd(va, u2, p2); q2 = _mm512_fmadd_pd(vb, u2, q2);
                    u3 = _mm512_loadu_pd(ur + 24); p3 = _mm512_fmadd_pd(va, u3, p3); q3 = _mm512_fmadd_pd(vb, u3, q3);
                }
                __m512d vi0 = _mm512_set1_pd(row_invK[a]);
                __m512d vi1 = _mm512_set1_pd(row_invK[a + 1]);
                __mmask8 m;
                m = _mm512_cmp_pd_mask(p0, vzero, _CMP_GT_OQ) & _mm512_cmp_pd_mask(p0, vh0, _CMP_LT_OQ);
                vl0 = _mm512_mask3_fmadd_pd(_mm512_mul_pd(p0, _mm512_fnmadd_pd(p0, vih0, vone)), vi0, vl0, m);
                m = _mm512_cmp_pd_mask(q0, vzero, _CMP_GT_OQ) & _mm512_cmp_pd_mask(q0, vh0, _CMP_LT_OQ);
                vl0 = _mm512_mask3_fmadd_pd(_mm512_mul_pd(q0, _mm512_fnmadd_pd(q0, vih0, vone)), vi1, vl0, m);

                m = _mm512_cmp_pd_mask(p1, vzero, _CMP_GT_OQ) & _mm512_cmp_pd_mask(p1, vh1, _CMP_LT_OQ);
                vl1 = _mm512_mask3_fmadd_pd(_mm512_mul_pd(p1, _mm512_fnmadd_pd(p1, vih1, vone)), vi0, vl1, m);
                m = _mm512_cmp_pd_mask(q1, vzero, _CMP_GT_OQ) & _mm512_cmp_pd_mask(q1, vh1, _CMP_LT_OQ);
                vl1 = _mm512_mask3_fmadd_pd(_mm512_mul_pd(q1, _mm512_fnmadd_pd(q1, vih1, vone)), vi1, vl1, m);

                m = _mm512_cmp_pd_mask(p2, vzero, _CMP_GT_OQ) & _mm512_cmp_pd_mask(p2, vh2, _CMP_LT_OQ);
                vl2 = _mm512_mask3_fmadd_pd(_mm512_mul_pd(p2, _mm512_fnmadd_pd(p2, vih2, vone)), vi0, vl2, m);
                m = _mm512_cmp_pd_mask(q2, vzero, _CMP_GT_OQ) & _mm512_cmp_pd_mask(q2, vh2, _CMP_LT_OQ);
                vl2 = _mm512_mask3_fmadd_pd(_mm512_mul_pd(q2, _mm512_fnmadd_pd(q2, vih2, vone)), vi1, vl2, m);

                m = _mm512_cmp_pd_mask(p3, vzero, _CMP_GT_OQ) & _mm512_cmp_pd_mask(p3, vh3, _CMP_LT_OQ);
                vl3 = _mm512_mask3_fmadd_pd(_mm512_mul_pd(p3, _mm512_fnmadd_pd(p3, vih3, vone)), vi0, vl3, m);
                m = _mm512_cmp_pd_mask(q3, vzero, _CMP_GT_OQ) & _mm512_cmp_pd_mask(q3, vh3, _CMP_LT_OQ);
                vl3 = _mm512_mask3_fmadd_pd(_mm512_mul_pd(q3, _mm512_fnmadd_pd(q3, vih3, vone)), vi1, vl3, m);
            }
            for (; a < M; a++) {
                const double* HAPLA_RESTRICT aa = A + a * R;
                __m512d va = _mm512_set1_pd(aa[0]);
                __m512d p0 = _mm512_mul_pd(va, _mm512_loadu_pd(Ut + t +  0));
                __m512d p1 = _mm512_mul_pd(va, _mm512_loadu_pd(Ut + t +  8));
                __m512d p2 = _mm512_mul_pd(va, _mm512_loadu_pd(Ut + t + 16));
                __m512d p3 = _mm512_mul_pd(va, _mm512_loadu_pd(Ut + t + 24));
                for (Py_ssize_t r = 1; r < R; r++) {
                    va = _mm512_set1_pd(aa[r]);
                    const double* HAPLA_RESTRICT ur = Ut + r * 64 + t;
                    p0 = _mm512_fmadd_pd(va, _mm512_loadu_pd(ur +  0), p0);
                    p1 = _mm512_fmadd_pd(va, _mm512_loadu_pd(ur +  8), p1);
                    p2 = _mm512_fmadd_pd(va, _mm512_loadu_pd(ur + 16), p2);
                    p3 = _mm512_fmadd_pd(va, _mm512_loadu_pd(ur + 24), p3);
                }
                __m512d vi = _mm512_set1_pd(row_invK[a]);
                __mmask8 m;
                m = _mm512_cmp_pd_mask(p0, vzero, _CMP_GT_OQ) & _mm512_cmp_pd_mask(p0, vh0, _CMP_LT_OQ);
                vl0 = _mm512_mask3_fmadd_pd(_mm512_mul_pd(p0, _mm512_fnmadd_pd(p0, vih0, vone)), vi, vl0, m);
                m = _mm512_cmp_pd_mask(p1, vzero, _CMP_GT_OQ) & _mm512_cmp_pd_mask(p1, vh1, _CMP_LT_OQ);
                vl1 = _mm512_mask3_fmadd_pd(_mm512_mul_pd(p1, _mm512_fnmadd_pd(p1, vih1, vone)), vi, vl1, m);
                m = _mm512_cmp_pd_mask(p2, vzero, _CMP_GT_OQ) & _mm512_cmp_pd_mask(p2, vh2, _CMP_LT_OQ);
                vl2 = _mm512_mask3_fmadd_pd(_mm512_mul_pd(p2, _mm512_fnmadd_pd(p2, vih2, vone)), vi, vl2, m);
                m = _mm512_cmp_pd_mask(p3, vzero, _CMP_GT_OQ) & _mm512_cmp_pd_mask(p3, vh3, _CMP_LT_OQ);
                vl3 = _mm512_mask3_fmadd_pd(_mm512_mul_pd(p3, _mm512_fnmadd_pd(p3, vih3, vone)), vi, vl3, m);
            }
            _mm512_storeu_pd(v_loc + t +  0, vl0);
            _mm512_storeu_pd(v_loc + t +  8, vl1);
            _mm512_storeu_pd(v_loc + t + 16, vl2);
            _mm512_storeu_pd(v_loc + t + 24, vl3);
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
        for (Py_ssize_t t = 0; t < ni; t += 16) {
            __m256d vl0 = vzero, vl1 = vzero, vl2 = vzero, vl3 = vzero;
            Py_ssize_t a = 0;
            for (; a + 2 <= M; a += 2) {
                const double* __restrict__ aa = A + a * R;
                const double* __restrict__ ab = aa + R;
                __m256d va = _mm256_set1_pd(aa[0]);
                __m256d vb = _mm256_set1_pd(ab[0]);
                __m256d u0 = _mm256_loadu_pd(Ut + t +  0);
                __m256d u1 = _mm256_loadu_pd(Ut + t +  4);
                __m256d u2 = _mm256_loadu_pd(Ut + t +  8);
                __m256d u3 = _mm256_loadu_pd(Ut + t + 12);
                __m256d p0 = _mm256_mul_pd(va, u0), p1 = _mm256_mul_pd(va, u1);
                __m256d p2 = _mm256_mul_pd(va, u2), p3 = _mm256_mul_pd(va, u3);
                __m256d q0 = _mm256_mul_pd(vb, u0), q1 = _mm256_mul_pd(vb, u1);
                __m256d q2 = _mm256_mul_pd(vb, u2), q3 = _mm256_mul_pd(vb, u3);
                for (Py_ssize_t r = 1; r < R; r++) {
                    va = _mm256_set1_pd(aa[r]);
                    vb = _mm256_set1_pd(ab[r]);
                    const double* __restrict__ ur = Ut + r * 64 + t;
                    u0 = _mm256_loadu_pd(ur +  0); p0 = _mm256_fmadd_pd(va, u0, p0); q0 = _mm256_fmadd_pd(vb, u0, q0);
                    u1 = _mm256_loadu_pd(ur +  4); p1 = _mm256_fmadd_pd(va, u1, p1); q1 = _mm256_fmadd_pd(vb, u1, q1);
                    u2 = _mm256_loadu_pd(ur +  8); p2 = _mm256_fmadd_pd(va, u2, p2); q2 = _mm256_fmadd_pd(vb, u2, q2);
                    u3 = _mm256_loadu_pd(ur + 12); p3 = _mm256_fmadd_pd(va, u3, p3); q3 = _mm256_fmadd_pd(vb, u3, q3);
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
            for (; a < M; a++) {
                const double* __restrict__ aa = A + a * R;
                __m256d va = _mm256_set1_pd(aa[0]);
                __m256d p0 = _mm256_mul_pd(va, _mm256_loadu_pd(Ut + t +  0));
                __m256d p1 = _mm256_mul_pd(va, _mm256_loadu_pd(Ut + t +  4));
                __m256d p2 = _mm256_mul_pd(va, _mm256_loadu_pd(Ut + t +  8));
                __m256d p3 = _mm256_mul_pd(va, _mm256_loadu_pd(Ut + t + 12));
                for (Py_ssize_t r = 1; r < R; r++) {
                    va = _mm256_set1_pd(aa[r]);
                    const double* __restrict__ ur = Ut + r * 64 + t;
                    p0 = _mm256_fmadd_pd(va, _mm256_loadu_pd(ur +  0), p0);
                    p1 = _mm256_fmadd_pd(va, _mm256_loadu_pd(ur +  4), p1);
                    p2 = _mm256_fmadd_pd(va, _mm256_loadu_pd(ur +  8), p2);
                    p3 = _mm256_fmadd_pd(va, _mm256_loadu_pd(ur + 12), p3);
                }
                __m256d vi = _mm256_set1_pd(row_invK[a]);
                vl0 = _mm256_fmadd_pd(_mm256_max_pd(_mm256_mul_pd(p0, _mm256_fnmadd_pd(p0, vhalf, vone)), vzero), vi, vl0);
                vl1 = _mm256_fmadd_pd(_mm256_max_pd(_mm256_mul_pd(p1, _mm256_fnmadd_pd(p1, vhalf, vone)), vzero), vi, vl1);
                vl2 = _mm256_fmadd_pd(_mm256_max_pd(_mm256_mul_pd(p2, _mm256_fnmadd_pd(p2, vhalf, vone)), vzero), vi, vl2);
                vl3 = _mm256_fmadd_pd(_mm256_max_pd(_mm256_mul_pd(p3, _mm256_fnmadd_pd(p3, vhalf, vone)), vzero), vi, vl3);
            }
            _mm256_storeu_pd(v_loc + t +  0, vl0);
            _mm256_storeu_pd(v_loc + t +  4, vl1);
            _mm256_storeu_pd(v_loc + t +  8, vl2);
            _mm256_storeu_pd(v_loc + t + 12, vl3);
        }
    }

    HAPLA_TARGET_AVX2_FMA
    static void hapla_exp_var_missing_avx2(
        const double* __restrict__ A,
        const double* __restrict__ Ut,
        const double* __restrict__ row_invK,
        const double* __restrict__ h_loc,
        const double* __restrict__ inv_h_loc,
        Py_ssize_t M,
        Py_ssize_t ni,
        Py_ssize_t R,
        double* __restrict__ v_loc
    ) {
        const __m256d vzero = _mm256_setzero_pd();
        const __m256d vone = _mm256_set1_pd(1.0);
        for (Py_ssize_t t = 0; t < ni; t += 16) {
            __m256d vl0 = vzero, vl1 = vzero, vl2 = vzero, vl3 = vzero;
            Py_ssize_t a = 0;
            for (; a + 2 <= M; a += 2) {
                const double* __restrict__ aa = A + a * R;
                const double* __restrict__ ab = aa + R;
                __m256d va = _mm256_set1_pd(aa[0]);
                __m256d vb = _mm256_set1_pd(ab[0]);
                __m256d u0 = _mm256_loadu_pd(Ut + t +  0);
                __m256d u1 = _mm256_loadu_pd(Ut + t +  4);
                __m256d u2 = _mm256_loadu_pd(Ut + t +  8);
                __m256d u3 = _mm256_loadu_pd(Ut + t + 12);
                __m256d p0 = _mm256_mul_pd(va, u0), p1 = _mm256_mul_pd(va, u1);
                __m256d p2 = _mm256_mul_pd(va, u2), p3 = _mm256_mul_pd(va, u3);
                __m256d q0 = _mm256_mul_pd(vb, u0), q1 = _mm256_mul_pd(vb, u1);
                __m256d q2 = _mm256_mul_pd(vb, u2), q3 = _mm256_mul_pd(vb, u3);
                for (Py_ssize_t r = 1; r < R; r++) {
                    va = _mm256_set1_pd(aa[r]);
                    vb = _mm256_set1_pd(ab[r]);
                    const double* __restrict__ ur = Ut + r * 64 + t;
                    u0 = _mm256_loadu_pd(ur +  0); p0 = _mm256_fmadd_pd(va, u0, p0); q0 = _mm256_fmadd_pd(vb, u0, q0);
                    u1 = _mm256_loadu_pd(ur +  4); p1 = _mm256_fmadd_pd(va, u1, p1); q1 = _mm256_fmadd_pd(vb, u1, q1);
                    u2 = _mm256_loadu_pd(ur +  8); p2 = _mm256_fmadd_pd(va, u2, p2); q2 = _mm256_fmadd_pd(vb, u2, q2);
                    u3 = _mm256_loadu_pd(ur + 12); p3 = _mm256_fmadd_pd(va, u3, p3); q3 = _mm256_fmadd_pd(vb, u3, q3);
                }
                __m256d vi0 = _mm256_set1_pd(row_invK[a]);
                __m256d vi1 = _mm256_set1_pd(row_invK[a + 1]);
                __m256d vh, vih, m;
                vh = _mm256_loadu_pd(h_loc + t +  0); vih = _mm256_loadu_pd(inv_h_loc + t +  0);
                m = _mm256_and_pd(_mm256_cmp_pd(p0, vzero, _CMP_GT_OQ), _mm256_cmp_pd(p0, vh, _CMP_LT_OQ));
                vl0 = _mm256_fmadd_pd(_mm256_and_pd(m, _mm256_mul_pd(p0, _mm256_fnmadd_pd(p0, vih, vone))), vi0, vl0);
                m = _mm256_and_pd(_mm256_cmp_pd(q0, vzero, _CMP_GT_OQ), _mm256_cmp_pd(q0, vh, _CMP_LT_OQ));
                vl0 = _mm256_fmadd_pd(_mm256_and_pd(m, _mm256_mul_pd(q0, _mm256_fnmadd_pd(q0, vih, vone))), vi1, vl0);

                vh = _mm256_loadu_pd(h_loc + t +  4); vih = _mm256_loadu_pd(inv_h_loc + t +  4);
                m = _mm256_and_pd(_mm256_cmp_pd(p1, vzero, _CMP_GT_OQ), _mm256_cmp_pd(p1, vh, _CMP_LT_OQ));
                vl1 = _mm256_fmadd_pd(_mm256_and_pd(m, _mm256_mul_pd(p1, _mm256_fnmadd_pd(p1, vih, vone))), vi0, vl1);
                m = _mm256_and_pd(_mm256_cmp_pd(q1, vzero, _CMP_GT_OQ), _mm256_cmp_pd(q1, vh, _CMP_LT_OQ));
                vl1 = _mm256_fmadd_pd(_mm256_and_pd(m, _mm256_mul_pd(q1, _mm256_fnmadd_pd(q1, vih, vone))), vi1, vl1);

                vh = _mm256_loadu_pd(h_loc + t +  8); vih = _mm256_loadu_pd(inv_h_loc + t +  8);
                m = _mm256_and_pd(_mm256_cmp_pd(p2, vzero, _CMP_GT_OQ), _mm256_cmp_pd(p2, vh, _CMP_LT_OQ));
                vl2 = _mm256_fmadd_pd(_mm256_and_pd(m, _mm256_mul_pd(p2, _mm256_fnmadd_pd(p2, vih, vone))), vi0, vl2);
                m = _mm256_and_pd(_mm256_cmp_pd(q2, vzero, _CMP_GT_OQ), _mm256_cmp_pd(q2, vh, _CMP_LT_OQ));
                vl2 = _mm256_fmadd_pd(_mm256_and_pd(m, _mm256_mul_pd(q2, _mm256_fnmadd_pd(q2, vih, vone))), vi1, vl2);

                vh = _mm256_loadu_pd(h_loc + t + 12); vih = _mm256_loadu_pd(inv_h_loc + t + 12);
                m = _mm256_and_pd(_mm256_cmp_pd(p3, vzero, _CMP_GT_OQ), _mm256_cmp_pd(p3, vh, _CMP_LT_OQ));
                vl3 = _mm256_fmadd_pd(_mm256_and_pd(m, _mm256_mul_pd(p3, _mm256_fnmadd_pd(p3, vih, vone))), vi0, vl3);
                m = _mm256_and_pd(_mm256_cmp_pd(q3, vzero, _CMP_GT_OQ), _mm256_cmp_pd(q3, vh, _CMP_LT_OQ));
                vl3 = _mm256_fmadd_pd(_mm256_and_pd(m, _mm256_mul_pd(q3, _mm256_fnmadd_pd(q3, vih, vone))), vi1, vl3);
            }
            for (; a < M; a++) {
                const double* __restrict__ aa = A + a * R;
                __m256d va = _mm256_set1_pd(aa[0]);
                __m256d p0 = _mm256_mul_pd(va, _mm256_loadu_pd(Ut + t +  0));
                __m256d p1 = _mm256_mul_pd(va, _mm256_loadu_pd(Ut + t +  4));
                __m256d p2 = _mm256_mul_pd(va, _mm256_loadu_pd(Ut + t +  8));
                __m256d p3 = _mm256_mul_pd(va, _mm256_loadu_pd(Ut + t + 12));
                for (Py_ssize_t r = 1; r < R; r++) {
                    va = _mm256_set1_pd(aa[r]);
                    const double* __restrict__ ur = Ut + r * 64 + t;
                    p0 = _mm256_fmadd_pd(va, _mm256_loadu_pd(ur +  0), p0);
                    p1 = _mm256_fmadd_pd(va, _mm256_loadu_pd(ur +  4), p1);
                    p2 = _mm256_fmadd_pd(va, _mm256_loadu_pd(ur +  8), p2);
                    p3 = _mm256_fmadd_pd(va, _mm256_loadu_pd(ur + 12), p3);
                }
                __m256d vi = _mm256_set1_pd(row_invK[a]);
                __m256d vh, vih, m;
                vh = _mm256_loadu_pd(h_loc + t +  0); vih = _mm256_loadu_pd(inv_h_loc + t +  0);
                m = _mm256_and_pd(_mm256_cmp_pd(p0, vzero, _CMP_GT_OQ), _mm256_cmp_pd(p0, vh, _CMP_LT_OQ));
                vl0 = _mm256_fmadd_pd(_mm256_and_pd(m, _mm256_mul_pd(p0, _mm256_fnmadd_pd(p0, vih, vone))), vi, vl0);
                vh = _mm256_loadu_pd(h_loc + t +  4); vih = _mm256_loadu_pd(inv_h_loc + t +  4);
                m = _mm256_and_pd(_mm256_cmp_pd(p1, vzero, _CMP_GT_OQ), _mm256_cmp_pd(p1, vh, _CMP_LT_OQ));
                vl1 = _mm256_fmadd_pd(_mm256_and_pd(m, _mm256_mul_pd(p1, _mm256_fnmadd_pd(p1, vih, vone))), vi, vl1);
                vh = _mm256_loadu_pd(h_loc + t +  8); vih = _mm256_loadu_pd(inv_h_loc + t +  8);
                m = _mm256_and_pd(_mm256_cmp_pd(p2, vzero, _CMP_GT_OQ), _mm256_cmp_pd(p2, vh, _CMP_LT_OQ));
                vl2 = _mm256_fmadd_pd(_mm256_and_pd(m, _mm256_mul_pd(p2, _mm256_fnmadd_pd(p2, vih, vone))), vi, vl2);
                vh = _mm256_loadu_pd(h_loc + t + 12); vih = _mm256_loadu_pd(inv_h_loc + t + 12);
                m = _mm256_and_pd(_mm256_cmp_pd(p3, vzero, _CMP_GT_OQ), _mm256_cmp_pd(p3, vh, _CMP_LT_OQ));
                vl3 = _mm256_fmadd_pd(_mm256_and_pd(m, _mm256_mul_pd(p3, _mm256_fnmadd_pd(p3, vih, vone))), vi, vl3);
            }
            _mm256_storeu_pd(v_loc + t +  0, vl0);
            _mm256_storeu_pd(v_loc + t +  4, vl1);
            _mm256_storeu_pd(v_loc + t +  8, vl2);
            _mm256_storeu_pd(v_loc + t + 12, vl3);
        }
    }
    #endif

    static void hapla_exp_var_tile_default(
        const double* __restrict__ A,
        const double* __restrict__ Ut,
        const double* __restrict__ row_invK,
        const double* __restrict__ h_loc,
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
        if (!has_h) {
            float64x2_t vhalf = vdupq_n_f64(0.5);
            for (Py_ssize_t t = 0; t < ni; t += 8) {
                float64x2_t vl0 = vzero, vl1 = vzero, vl2 = vzero, vl3 = vzero;
                Py_ssize_t a = 0;
                for (; a + 2 <= M; a += 2) {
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
                for (; a < M; a++) {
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
        } else {
            for (Py_ssize_t t = 0; t < ni; t += 8) {
                float64x2_t vh0 = vld1q_f64(h_loc + t + 0), vh1 = vld1q_f64(h_loc + t + 2);
                float64x2_t vh2 = vld1q_f64(h_loc + t + 4), vh3 = vld1q_f64(h_loc + t + 6);
                float64x2_t vih0 = vld1q_f64(inv_h_loc + t + 0), vih1 = vld1q_f64(inv_h_loc + t + 2);
                float64x2_t vih2 = vld1q_f64(inv_h_loc + t + 4), vih3 = vld1q_f64(inv_h_loc + t + 6);
                float64x2_t vl0 = vzero, vl1 = vzero, vl2 = vzero, vl3 = vzero;
                Py_ssize_t a = 0;
                for (; a + 2 <= M; a += 2) {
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
                    uint64x2_t m;
                    m = vandq_u64(vcgtq_f64(p0, vzero), vcltq_f64(p0, vh0));
                    vl0 = vfmaq_f64(vl0, vbslq_f64(m, vmulq_f64(p0, vfmsq_f64(vone, p0, vih0)), vzero), vi0);
                    m = vandq_u64(vcgtq_f64(q0, vzero), vcltq_f64(q0, vh0));
                    vl0 = vfmaq_f64(vl0, vbslq_f64(m, vmulq_f64(q0, vfmsq_f64(vone, q0, vih0)), vzero), vi1);
                    m = vandq_u64(vcgtq_f64(p1, vzero), vcltq_f64(p1, vh1));
                    vl1 = vfmaq_f64(vl1, vbslq_f64(m, vmulq_f64(p1, vfmsq_f64(vone, p1, vih1)), vzero), vi0);
                    m = vandq_u64(vcgtq_f64(q1, vzero), vcltq_f64(q1, vh1));
                    vl1 = vfmaq_f64(vl1, vbslq_f64(m, vmulq_f64(q1, vfmsq_f64(vone, q1, vih1)), vzero), vi1);
                    m = vandq_u64(vcgtq_f64(p2, vzero), vcltq_f64(p2, vh2));
                    vl2 = vfmaq_f64(vl2, vbslq_f64(m, vmulq_f64(p2, vfmsq_f64(vone, p2, vih2)), vzero), vi0);
                    m = vandq_u64(vcgtq_f64(q2, vzero), vcltq_f64(q2, vh2));
                    vl2 = vfmaq_f64(vl2, vbslq_f64(m, vmulq_f64(q2, vfmsq_f64(vone, q2, vih2)), vzero), vi1);
                    m = vandq_u64(vcgtq_f64(p3, vzero), vcltq_f64(p3, vh3));
                    vl3 = vfmaq_f64(vl3, vbslq_f64(m, vmulq_f64(p3, vfmsq_f64(vone, p3, vih3)), vzero), vi0);
                    m = vandq_u64(vcgtq_f64(q3, vzero), vcltq_f64(q3, vh3));
                    vl3 = vfmaq_f64(vl3, vbslq_f64(m, vmulq_f64(q3, vfmsq_f64(vone, q3, vih3)), vzero), vi1);
                }
                for (; a < M; a++) {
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
                    uint64x2_t m0 = vandq_u64(vcgtq_f64(p0, vzero), vcltq_f64(p0, vh0));
                    uint64x2_t m1 = vandq_u64(vcgtq_f64(p1, vzero), vcltq_f64(p1, vh1));
                    uint64x2_t m2 = vandq_u64(vcgtq_f64(p2, vzero), vcltq_f64(p2, vh2));
                    uint64x2_t m3 = vandq_u64(vcgtq_f64(p3, vzero), vcltq_f64(p3, vh3));
                    vl0 = vfmaq_f64(vl0, vbslq_f64(m0, vmulq_f64(p0, vfmsq_f64(vone, p0, vih0)), vzero), vinv);
                    vl1 = vfmaq_f64(vl1, vbslq_f64(m1, vmulq_f64(p1, vfmsq_f64(vone, p1, vih1)), vzero), vinv);
                    vl2 = vfmaq_f64(vl2, vbslq_f64(m2, vmulq_f64(p2, vfmsq_f64(vone, p2, vih2)), vzero), vinv);
                    vl3 = vfmaq_f64(vl3, vbslq_f64(m3, vmulq_f64(p3, vfmsq_f64(vone, p3, vih3)), vzero), vinv);
                }
                vst1q_f64(v_loc + t + 0, vl0);
                vst1q_f64(v_loc + t + 2, vl1);
                vst1q_f64(v_loc + t + 4, vl2);
                vst1q_f64(v_loc + t + 6, vl3);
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
                    double pt = p[t];
                    if (pt > 0.0 && pt < 2.0) v_loc[t] += pt * (1.0 - 0.5 * pt) * invK;
                }
            } else {
                for (Py_ssize_t t = 0; t < ni; t++) {
                    double pt = p[t];
                    if (pt > 0.0 && pt < h_loc[t]) {
                        v_loc[t] += pt * (1.0 - pt * inv_h_loc[t]) * invK;
                    }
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
        if (n_thr_max < 1) n_thr_max = 1;
        #endif
        int n_thr_v = ((Py_ssize_t)n_thr_max > n_tiles) ? (int)n_tiles : n_thr_max;
        double* Ut_heap = NULL;
        if (R > 64) {
            Ut_heap = (double*)malloc((size_t)n_thr_v * (size_t)R * 64u * sizeof(double));
        }
        if (!A || !row_invK || !loc_off || (R > 64 && !Ut_heap)) {
            free(A); free(row_invK); free(loc_off); free(Ut_heap);
            return -1;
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

            // 1. Project A_w = X_w U for batch windows in parallel
            int par_p = (bw >= 2 && bw * N * R >= 262144);
            int nt_p = ((Py_ssize_t)n_thr_max > bw) ? (int)bw : n_thr_max;
            (void)par_p; (void)nt_p;
            #pragma omp parallel for schedule(static) num_threads(nt_p) reduction(|:bad) if (par_p)
            for (Py_ssize_t m = 0; m < bw; m++) {
                Py_ssize_t cw = loc_off[m];
                Py_ssize_t K = loc_off[m + 1] - cw;
                if (K == 0) continue;
                double invK = 1.0 / (double)K;
                for (Py_ssize_t k = 0; k < K; k++) row_invK[cw + k] = invK;
                double* Aw = A + cw * R;
                memset(Aw, 0, (size_t)K * (size_t)R * sizeof(double));
                const uint8_t* zw = Z + win_idx[beg + m] * (2 * N);
                int loc_bad = 0;
                #if HAPLA_AVX512
                if (use_avx512 && R > 4) {
                    loc_bad = hapla_proj_win_avx512(zw, U, N, R, K, Aw);
                } else
                #endif
                #if HAPLA_AVX2
                if (use_avx2) {
                    loc_bad = hapla_proj_win_avx2(zw, U, N, R, K, Aw);
                } else
                #endif
                {
                    loc_bad = hapla_proj_win_default(zw, U, N, R, K, Aw);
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

            // 3. Optional ATA_acc += sum_w (1/K_w) A_w' A_w (upper triangle; mirrored once at end)
            if (ATA_acc != NULL) {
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

            // 4. Fused L1-tiled expected variance accumulation
            int par_v = (n_tiles >= 2 && bm * N * R >= 262144);
            (void)par_v;
            #pragma omp parallel num_threads(n_thr_v) if (par_v)
            {
                int tid = 0;
                #ifdef _OPENMP
                tid = omp_get_thread_num();
                #endif
                double Ut_stack[64 * 64];
                double* Ut = (R <= 64) ? Ut_stack : (Ut_heap + (size_t)tid * (size_t)R * 64u);
                double v_loc[64];
                double h_loc[64];
                double inv_h_loc[64];
                #pragma omp for schedule(static)
                for (Py_ssize_t tb = 0; tb < n_tiles; tb++) {
                    Py_ssize_t i0 = tb * 64;
                    Py_ssize_t ni = (N - i0 < 64) ? (N - i0) : 64;
                    for (Py_ssize_t q = 0; q < R; q++) {
                        double* __restrict__ uq = Ut + q * 64;
                        for (Py_ssize_t t = 0; t < ni; t++) uq[t] = U[(i0 + t) * R + q];
                        for (Py_ssize_t t = ni; t < 64; t++) uq[t] = 0.0;
                    }
                    if (h == NULL) {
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
                                A, Ut, row_invK, NULL, NULL, bm, ni, R, 0, v_loc);
                        }
                        for (Py_ssize_t t = 0; t < ni; t++) v[i0 + t] += v_loc[t];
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
                            #if HAPLA_AVX512
                            if (use_avx512) {
                                hapla_exp_var_missing_avx512(
                                    A, Ut, row_invK, h_loc, inv_h_loc, bm, ni, R, v_loc);
                            } else
                            #endif
                            #if HAPLA_AVX2_FMA
                            if (use_avx2_fma) {
                                hapla_exp_var_missing_avx2(
                                    A, Ut, row_invK, h_loc, inv_h_loc, bm, ni, R, v_loc);
                            } else
                            #endif
                            {
                                hapla_exp_var_tile_default(
                                    A, Ut, row_invK, h_loc, inv_h_loc, bm, ni, R, 1, v_loc);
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

        free(A); free(row_invK); free(loc_off); free(Ut_heap);
        return bad ? 1 : 0;
    }

    // -------------------------------------------------------------------------
    // Cache-tiled symmetric rank-2k, symmetric transpose, correlation, and MGS
    // -------------------------------------------------------------------------

    #if HAPLA_AVX512
    HAPLA_TARGET_AVX512_INL
    static inline HAPLA_ALWAYS_INLINE double hapla_r2k_hsum512(__m512d v) {
        __m256d s = _mm256_add_pd(_mm512_castpd512_pd256(v), _mm512_extractf64x4_pd(v, 1));
        __m128d t = _mm_add_pd(_mm256_castpd256_pd128(s), _mm256_extractf128_pd(s, 1));
        return _mm_cvtsd_f64(_mm_add_sd(t, _mm_unpackhi_pd(t, t)));
    }

    HAPLA_TARGET_AVX512
    static void hapla_r2k_gemm_avx512(
        const double* P,
        const double* Q,
        double (* HAPLA_RESTRICT buf)[48],
        Py_ssize_t ni,
        Py_ssize_t nj,
        Py_ssize_t K
    ) {
        Py_ssize_t k8 = K & ~((Py_ssize_t)7);
        for (Py_ssize_t k0 = 0; k0 < k8; k0 += 512) {
            Py_ssize_t k1 = (k0 + 512 < k8) ? (k0 + 512) : k8;
            Py_ssize_t r = 0;
            for (; r + 4 <= ni; r += 4) {
                const double* p0 = P + (r + 0) * K;
                const double* p1 = P + (r + 1) * K;
                const double* p2 = P + (r + 2) * K;
                const double* p3 = P + (r + 3) * K;
                Py_ssize_t c = 0;
                for (; c + 6 <= nj; c += 6) {
                    const double* q0 = Q + (c + 0) * K;
                    const double* q1 = Q + (c + 1) * K;
                    const double* q2 = Q + (c + 2) * K;
                    const double* q3 = Q + (c + 3) * K;
                    const double* q4 = Q + (c + 4) * K;
                    const double* q5 = Q + (c + 5) * K;
                    __m512d s00 = _mm512_setzero_pd(), s01 = _mm512_setzero_pd();
                    __m512d s02 = _mm512_setzero_pd(), s03 = _mm512_setzero_pd();
                    __m512d s04 = _mm512_setzero_pd(), s05 = _mm512_setzero_pd();
                    __m512d s10 = _mm512_setzero_pd(), s11 = _mm512_setzero_pd();
                    __m512d s12 = _mm512_setzero_pd(), s13 = _mm512_setzero_pd();
                    __m512d s14 = _mm512_setzero_pd(), s15 = _mm512_setzero_pd();
                    __m512d s20 = _mm512_setzero_pd(), s21 = _mm512_setzero_pd();
                    __m512d s22 = _mm512_setzero_pd(), s23 = _mm512_setzero_pd();
                    __m512d s24 = _mm512_setzero_pd(), s25 = _mm512_setzero_pd();
                    __m512d s30 = _mm512_setzero_pd(), s31 = _mm512_setzero_pd();
                    __m512d s32 = _mm512_setzero_pd(), s33 = _mm512_setzero_pd();
                    __m512d s34 = _mm512_setzero_pd(), s35 = _mm512_setzero_pd();
                    for (Py_ssize_t k = k0; k < k1; k += 8) {
                        __m512d b0 = _mm512_loadu_pd(q0 + k);
                        __m512d b1 = _mm512_loadu_pd(q1 + k);
                        __m512d b2 = _mm512_loadu_pd(q2 + k);
                        __m512d b3 = _mm512_loadu_pd(q3 + k);
                        __m512d b4 = _mm512_loadu_pd(q4 + k);
                        __m512d b5 = _mm512_loadu_pd(q5 + k);
                        __m512d a = _mm512_loadu_pd(p0 + k);
                        s00 = _mm512_fmadd_pd(a, b0, s00); s01 = _mm512_fmadd_pd(a, b1, s01);
                        s02 = _mm512_fmadd_pd(a, b2, s02); s03 = _mm512_fmadd_pd(a, b3, s03);
                        s04 = _mm512_fmadd_pd(a, b4, s04); s05 = _mm512_fmadd_pd(a, b5, s05);
                        a = _mm512_loadu_pd(p1 + k);
                        s10 = _mm512_fmadd_pd(a, b0, s10); s11 = _mm512_fmadd_pd(a, b1, s11);
                        s12 = _mm512_fmadd_pd(a, b2, s12); s13 = _mm512_fmadd_pd(a, b3, s13);
                        s14 = _mm512_fmadd_pd(a, b4, s14); s15 = _mm512_fmadd_pd(a, b5, s15);
                        a = _mm512_loadu_pd(p2 + k);
                        s20 = _mm512_fmadd_pd(a, b0, s20); s21 = _mm512_fmadd_pd(a, b1, s21);
                        s22 = _mm512_fmadd_pd(a, b2, s22); s23 = _mm512_fmadd_pd(a, b3, s23);
                        s24 = _mm512_fmadd_pd(a, b4, s24); s25 = _mm512_fmadd_pd(a, b5, s25);
                        a = _mm512_loadu_pd(p3 + k);
                        s30 = _mm512_fmadd_pd(a, b0, s30); s31 = _mm512_fmadd_pd(a, b1, s31);
                        s32 = _mm512_fmadd_pd(a, b2, s32); s33 = _mm512_fmadd_pd(a, b3, s33);
                        s34 = _mm512_fmadd_pd(a, b4, s34); s35 = _mm512_fmadd_pd(a, b5, s35);
                    }
                    buf[r + 0][c + 0] += hapla_r2k_hsum512(s00);
                    buf[r + 0][c + 1] += hapla_r2k_hsum512(s01);
                    buf[r + 0][c + 2] += hapla_r2k_hsum512(s02);
                    buf[r + 0][c + 3] += hapla_r2k_hsum512(s03);
                    buf[r + 0][c + 4] += hapla_r2k_hsum512(s04);
                    buf[r + 0][c + 5] += hapla_r2k_hsum512(s05);
                    buf[r + 1][c + 0] += hapla_r2k_hsum512(s10);
                    buf[r + 1][c + 1] += hapla_r2k_hsum512(s11);
                    buf[r + 1][c + 2] += hapla_r2k_hsum512(s12);
                    buf[r + 1][c + 3] += hapla_r2k_hsum512(s13);
                    buf[r + 1][c + 4] += hapla_r2k_hsum512(s14);
                    buf[r + 1][c + 5] += hapla_r2k_hsum512(s15);
                    buf[r + 2][c + 0] += hapla_r2k_hsum512(s20);
                    buf[r + 2][c + 1] += hapla_r2k_hsum512(s21);
                    buf[r + 2][c + 2] += hapla_r2k_hsum512(s22);
                    buf[r + 2][c + 3] += hapla_r2k_hsum512(s23);
                    buf[r + 2][c + 4] += hapla_r2k_hsum512(s24);
                    buf[r + 2][c + 5] += hapla_r2k_hsum512(s25);
                    buf[r + 3][c + 0] += hapla_r2k_hsum512(s30);
                    buf[r + 3][c + 1] += hapla_r2k_hsum512(s31);
                    buf[r + 3][c + 2] += hapla_r2k_hsum512(s32);
                    buf[r + 3][c + 3] += hapla_r2k_hsum512(s33);
                    buf[r + 3][c + 4] += hapla_r2k_hsum512(s34);
                    buf[r + 3][c + 5] += hapla_r2k_hsum512(s35);
                }
                for (; c < nj; c++) {
                    const double* q0 = Q + c * K;
                    __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
                    __m512d s2 = _mm512_setzero_pd(), s3 = _mm512_setzero_pd();
                    for (Py_ssize_t k = k0; k < k1; k += 8) {
                        __m512d b0 = _mm512_loadu_pd(q0 + k);
                        s0 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + k), b0, s0);
                        s1 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + k), b0, s1);
                        s2 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + k), b0, s2);
                        s3 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + k), b0, s3);
                    }
                    buf[r + 0][c] += hapla_r2k_hsum512(s0);
                    buf[r + 1][c] += hapla_r2k_hsum512(s1);
                    buf[r + 2][c] += hapla_r2k_hsum512(s2);
                    buf[r + 3][c] += hapla_r2k_hsum512(s3);
                }
            }
            for (; r < ni; r++) {
                const double* p0 = P + r * K;
                for (Py_ssize_t c = 0; c < nj; c++) {
                    const double* q0 = Q + c * K;
                    __m512d s = _mm512_setzero_pd();
                    for (Py_ssize_t k = k0; k < k1; k += 8) {
                        s = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + k), _mm512_loadu_pd(q0 + k), s);
                    }
                    buf[r][c] += hapla_r2k_hsum512(s);
                }
            }
        }
        if (k8 < K) {
            for (Py_ssize_t r = 0; r < ni; r++) {
                const double* p0 = P + r * K;
                for (Py_ssize_t c = 0; c < nj; c++) {
                    const double* q0 = Q + c * K;
                    double d = 0.0;
                    for (Py_ssize_t k = k8; k < K; k++) d += p0[k] * q0[k];
                    buf[r][c] += d;
                }
            }
        }
    }
    #endif

    #if HAPLA_AVX2_FMA
    HAPLA_TARGET_AVX2_FMA_INL
    static inline HAPLA_ALWAYS_INLINE double hapla_r2k_hsum256(__m256d v) {
        __m128d t = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
        return _mm_cvtsd_f64(_mm_add_sd(t, _mm_unpackhi_pd(t, t)));
    }

    HAPLA_TARGET_AVX2_FMA
    static void hapla_r2k_gemm_avx2(
        const double* P,
        const double* Q,
        double (* HAPLA_RESTRICT buf)[48],
        Py_ssize_t ni,
        Py_ssize_t nj,
        Py_ssize_t K
    ) {
        Py_ssize_t k4 = K & ~((Py_ssize_t)3);
        for (Py_ssize_t k0 = 0; k0 < k4; k0 += 512) {
            Py_ssize_t k1 = (k0 + 512 < k4) ? (k0 + 512) : k4;
            Py_ssize_t r = 0;
            for (; r + 4 <= ni; r += 4) {
                const double* p0 = P + (r + 0) * K;
                const double* p1 = P + (r + 1) * K;
                const double* p2 = P + (r + 2) * K;
                const double* p3 = P + (r + 3) * K;
                Py_ssize_t c = 0;
                for (; c + 3 <= nj; c += 3) {
                    const double* q0 = Q + (c + 0) * K;
                    const double* q1 = Q + (c + 1) * K;
                    const double* q2 = Q + (c + 2) * K;
                    __m256d s00 = _mm256_setzero_pd(), s01 = _mm256_setzero_pd(), s02 = _mm256_setzero_pd();
                    __m256d s10 = _mm256_setzero_pd(), s11 = _mm256_setzero_pd(), s12 = _mm256_setzero_pd();
                    __m256d s20 = _mm256_setzero_pd(), s21 = _mm256_setzero_pd(), s22 = _mm256_setzero_pd();
                    __m256d s30 = _mm256_setzero_pd(), s31 = _mm256_setzero_pd(), s32 = _mm256_setzero_pd();
                    for (Py_ssize_t k = k0; k < k1; k += 4) {
                        __m256d b0 = _mm256_loadu_pd(q0 + k);
                        __m256d b1 = _mm256_loadu_pd(q1 + k);
                        __m256d b2 = _mm256_loadu_pd(q2 + k);
                        __m256d a = _mm256_loadu_pd(p0 + k);
                        s00 = _mm256_fmadd_pd(a, b0, s00);
                        s01 = _mm256_fmadd_pd(a, b1, s01);
                        s02 = _mm256_fmadd_pd(a, b2, s02);
                        a = _mm256_loadu_pd(p1 + k);
                        s10 = _mm256_fmadd_pd(a, b0, s10);
                        s11 = _mm256_fmadd_pd(a, b1, s11);
                        s12 = _mm256_fmadd_pd(a, b2, s12);
                        a = _mm256_loadu_pd(p2 + k);
                        s20 = _mm256_fmadd_pd(a, b0, s20);
                        s21 = _mm256_fmadd_pd(a, b1, s21);
                        s22 = _mm256_fmadd_pd(a, b2, s22);
                        a = _mm256_loadu_pd(p3 + k);
                        s30 = _mm256_fmadd_pd(a, b0, s30);
                        s31 = _mm256_fmadd_pd(a, b1, s31);
                        s32 = _mm256_fmadd_pd(a, b2, s32);
                    }
                    buf[r + 0][c + 0] += hapla_r2k_hsum256(s00);
                    buf[r + 0][c + 1] += hapla_r2k_hsum256(s01);
                    buf[r + 0][c + 2] += hapla_r2k_hsum256(s02);
                    buf[r + 1][c + 0] += hapla_r2k_hsum256(s10);
                    buf[r + 1][c + 1] += hapla_r2k_hsum256(s11);
                    buf[r + 1][c + 2] += hapla_r2k_hsum256(s12);
                    buf[r + 2][c + 0] += hapla_r2k_hsum256(s20);
                    buf[r + 2][c + 1] += hapla_r2k_hsum256(s21);
                    buf[r + 2][c + 2] += hapla_r2k_hsum256(s22);
                    buf[r + 3][c + 0] += hapla_r2k_hsum256(s30);
                    buf[r + 3][c + 1] += hapla_r2k_hsum256(s31);
                    buf[r + 3][c + 2] += hapla_r2k_hsum256(s32);
                }
                for (; c < nj; c++) {
                    const double* q0 = Q + c * K;
                    __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
                    __m256d s2 = _mm256_setzero_pd(), s3 = _mm256_setzero_pd();
                    for (Py_ssize_t k = k0; k < k1; k += 4) {
                        __m256d b0 = _mm256_loadu_pd(q0 + k);
                        s0 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + k), b0, s0);
                        s1 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 + k), b0, s1);
                        s2 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 + k), b0, s2);
                        s3 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 + k), b0, s3);
                    }
                    buf[r + 0][c] += hapla_r2k_hsum256(s0);
                    buf[r + 1][c] += hapla_r2k_hsum256(s1);
                    buf[r + 2][c] += hapla_r2k_hsum256(s2);
                    buf[r + 3][c] += hapla_r2k_hsum256(s3);
                }
            }
            for (; r < ni; r++) {
                const double* p0 = P + r * K;
                for (Py_ssize_t c = 0; c < nj; c++) {
                    const double* q0 = Q + c * K;
                    __m256d s = _mm256_setzero_pd();
                    for (Py_ssize_t k = k0; k < k1; k += 4) {
                        s = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + k), _mm256_loadu_pd(q0 + k), s);
                    }
                    buf[r][c] += hapla_r2k_hsum256(s);
                }
            }
        }
        if (k4 < K) {
            for (Py_ssize_t r = 0; r < ni; r++) {
                const double* p0 = P + r * K;
                for (Py_ssize_t c = 0; c < nj; c++) {
                    const double* q0 = Q + c * K;
                    double d = 0.0;
                    for (Py_ssize_t k = k4; k < K; k++) d += p0[k] * q0[k];
                    buf[r][c] += d;
                }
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
        int simd_lvl
    ) {
        #if HAPLA_AVX512
        if (simd_lvl >= 2 && K >= 8) {
            hapla_r2k_gemm_avx512(P, Q, buf, ni, nj, K);
            return;
        }
        #endif
        #if HAPLA_AVX2_FMA
        if (simd_lvl >= 1 && K >= 4) {
            hapla_r2k_gemm_avx2(P, Q, buf, ni, nj, K);
            return;
        }
        #else
        (void)simd_lvl;
        #endif
        #if HAPLA_NEON
        Py_ssize_t k2 = K & ~((Py_ssize_t)1);
        for (Py_ssize_t k0 = 0; k0 < k2; k0 += 512) {
            Py_ssize_t k1 = (k0 + 512 < k2) ? (k0 + 512) : k2;
            Py_ssize_t r = 0;
            for (; r + 4 <= ni; r += 4) {
                const double* p0 = P + (r + 0) * K;
                const double* p1 = P + (r + 1) * K;
                const double* p2 = P + (r + 2) * K;
                const double* p3 = P + (r + 3) * K;
                Py_ssize_t c = 0;
                for (; c + 4 <= nj; c += 4) {
                    const double* q0 = Q + (c + 0) * K;
                    const double* q1 = Q + (c + 1) * K;
                    const double* q2 = Q + (c + 2) * K;
                    const double* q3 = Q + (c + 3) * K;
                    float64x2_t z = vdupq_n_f64(0.0);
                    float64x2_t s00 = z, s01 = z, s02 = z, s03 = z;
                    float64x2_t s10 = z, s11 = z, s12 = z, s13 = z;
                    float64x2_t s20 = z, s21 = z, s22 = z, s23 = z;
                    float64x2_t s30 = z, s31 = z, s32 = z, s33 = z;
                    for (Py_ssize_t k = k0; k < k1; k += 2) {
                        float64x2_t b0 = vld1q_f64(q0 + k);
                        float64x2_t b1 = vld1q_f64(q1 + k);
                        float64x2_t b2 = vld1q_f64(q2 + k);
                        float64x2_t b3 = vld1q_f64(q3 + k);
                        float64x2_t a = vld1q_f64(p0 + k);
                        s00 = vfmaq_f64(s00, a, b0); s01 = vfmaq_f64(s01, a, b1);
                        s02 = vfmaq_f64(s02, a, b2); s03 = vfmaq_f64(s03, a, b3);
                        a = vld1q_f64(p1 + k);
                        s10 = vfmaq_f64(s10, a, b0); s11 = vfmaq_f64(s11, a, b1);
                        s12 = vfmaq_f64(s12, a, b2); s13 = vfmaq_f64(s13, a, b3);
                        a = vld1q_f64(p2 + k);
                        s20 = vfmaq_f64(s20, a, b0); s21 = vfmaq_f64(s21, a, b1);
                        s22 = vfmaq_f64(s22, a, b2); s23 = vfmaq_f64(s23, a, b3);
                        a = vld1q_f64(p3 + k);
                        s30 = vfmaq_f64(s30, a, b0); s31 = vfmaq_f64(s31, a, b1);
                        s32 = vfmaq_f64(s32, a, b2); s33 = vfmaq_f64(s33, a, b3);
                    }
                    buf[r + 0][c + 0] += vaddvq_f64(s00); buf[r + 0][c + 1] += vaddvq_f64(s01);
                    buf[r + 0][c + 2] += vaddvq_f64(s02); buf[r + 0][c + 3] += vaddvq_f64(s03);
                    buf[r + 1][c + 0] += vaddvq_f64(s10); buf[r + 1][c + 1] += vaddvq_f64(s11);
                    buf[r + 1][c + 2] += vaddvq_f64(s12); buf[r + 1][c + 3] += vaddvq_f64(s13);
                    buf[r + 2][c + 0] += vaddvq_f64(s20); buf[r + 2][c + 1] += vaddvq_f64(s21);
                    buf[r + 2][c + 2] += vaddvq_f64(s22); buf[r + 2][c + 3] += vaddvq_f64(s23);
                    buf[r + 3][c + 0] += vaddvq_f64(s30); buf[r + 3][c + 1] += vaddvq_f64(s31);
                    buf[r + 3][c + 2] += vaddvq_f64(s32); buf[r + 3][c + 3] += vaddvq_f64(s33);
                }
                for (; c < nj; c++) {
                    const double* q0 = Q + c * K;
                    float64x2_t z = vdupq_n_f64(0.0);
                    float64x2_t s0 = z, s1 = z, s2 = z, s3 = z;
                    for (Py_ssize_t k = k0; k < k1; k += 2) {
                        float64x2_t b0 = vld1q_f64(q0 + k);
                        s0 = vfmaq_f64(s0, vld1q_f64(p0 + k), b0);
                        s1 = vfmaq_f64(s1, vld1q_f64(p1 + k), b0);
                        s2 = vfmaq_f64(s2, vld1q_f64(p2 + k), b0);
                        s3 = vfmaq_f64(s3, vld1q_f64(p3 + k), b0);
                    }
                    buf[r + 0][c] += vaddvq_f64(s0); buf[r + 1][c] += vaddvq_f64(s1);
                    buf[r + 2][c] += vaddvq_f64(s2); buf[r + 3][c] += vaddvq_f64(s3);
                }
            }
            for (; r < ni; r++) {
                const double* p0 = P + r * K;
                for (Py_ssize_t c = 0; c < nj; c++) {
                    const double* q0 = Q + c * K;
                    float64x2_t s = vdupq_n_f64(0.0);
                    for (Py_ssize_t k = k0; k < k1; k += 2) {
                        s = vfmaq_f64(s, vld1q_f64(p0 + k), vld1q_f64(q0 + k));
                    }
                    buf[r][c] += vaddvq_f64(s);
                }
            }
        }
        if (K & 1) {
            for (Py_ssize_t r = 0; r < ni; r++) {
                double pr = P[r * K + (K - 1)];
                for (Py_ssize_t c = 0; c < nj; c++) buf[r][c] += pr * Q[c * K + (K - 1)];
            }
        }
        #else
        for (Py_ssize_t k0 = 0; k0 < K; k0 += 512) {
            Py_ssize_t k1 = (k0 + 512 < K) ? (k0 + 512) : K;
            Py_ssize_t r = 0;
            for (; r + 4 <= ni; r += 4) {
                const double* p0 = P + (r + 0) * K;
                const double* p1 = P + (r + 1) * K;
                const double* p2 = P + (r + 2) * K;
                const double* p3 = P + (r + 3) * K;
                Py_ssize_t c = 0;
                for (; c + 4 <= nj; c += 4) {
                    const double* q0 = Q + (c + 0) * K;
                    const double* q1 = Q + (c + 1) * K;
                    const double* q2 = Q + (c + 2) * K;
                    const double* q3 = Q + (c + 3) * K;
                    double s00 = buf[r + 0][c + 0], s01 = buf[r + 0][c + 1];
                    double s02 = buf[r + 0][c + 2], s03 = buf[r + 0][c + 3];
                    double s10 = buf[r + 1][c + 0], s11 = buf[r + 1][c + 1];
                    double s12 = buf[r + 1][c + 2], s13 = buf[r + 1][c + 3];
                    double s20 = buf[r + 2][c + 0], s21 = buf[r + 2][c + 1];
                    double s22 = buf[r + 2][c + 2], s23 = buf[r + 2][c + 3];
                    double s30 = buf[r + 3][c + 0], s31 = buf[r + 3][c + 1];
                    double s32 = buf[r + 3][c + 2], s33 = buf[r + 3][c + 3];
                    for (Py_ssize_t k = k0; k < k1; k++) {
                        double a0 = p0[k], a1 = p1[k], a2 = p2[k], a3 = p3[k];
                        double b0 = q0[k], b1 = q1[k], b2 = q2[k], b3 = q3[k];
                        s00 += a0 * b0; s01 += a0 * b1; s02 += a0 * b2; s03 += a0 * b3;
                        s10 += a1 * b0; s11 += a1 * b1; s12 += a1 * b2; s13 += a1 * b3;
                        s20 += a2 * b0; s21 += a2 * b1; s22 += a2 * b2; s23 += a2 * b3;
                        s30 += a3 * b0; s31 += a3 * b1; s32 += a3 * b2; s33 += a3 * b3;
                    }
                    buf[r + 0][c + 0] = s00; buf[r + 0][c + 1] = s01;
                    buf[r + 0][c + 2] = s02; buf[r + 0][c + 3] = s03;
                    buf[r + 1][c + 0] = s10; buf[r + 1][c + 1] = s11;
                    buf[r + 1][c + 2] = s12; buf[r + 1][c + 3] = s13;
                    buf[r + 2][c + 0] = s20; buf[r + 2][c + 1] = s21;
                    buf[r + 2][c + 2] = s22; buf[r + 2][c + 3] = s23;
                    buf[r + 3][c + 0] = s30; buf[r + 3][c + 1] = s31;
                    buf[r + 3][c + 2] = s32; buf[r + 3][c + 3] = s33;
                }
                for (; c < nj; c++) {
                    const double* q0 = Q + c * K;
                    double s0 = buf[r + 0][c], s1 = buf[r + 1][c];
                    double s2 = buf[r + 2][c], s3 = buf[r + 3][c];
                    for (Py_ssize_t k = k0; k < k1; k++) {
                        double b0 = q0[k];
                        s0 += p0[k] * b0; s1 += p1[k] * b0;
                        s2 += p2[k] * b0; s3 += p3[k] * b0;
                    }
                    buf[r + 0][c] = s0; buf[r + 1][c] = s1;
                    buf[r + 2][c] = s2; buf[r + 3][c] = s3;
                }
            }
            for (; r < ni; r++) {
                const double* p0 = P + r * K;
                for (Py_ssize_t c = 0; c < nj; c++) {
                    const double* q0 = Q + c * K;
                    double s = buf[r][c];
                    for (Py_ssize_t k = k0; k < k1; k++) s += p0[k] * q0[k];
                    buf[r][c] = s;
                }
            }
        }
        #endif
    }

    static void hapla_add_sym_rank2k(
        double* HAPLA_RESTRICT A,
        const double* L,
        const double* R,
        Py_ssize_t N,
        Py_ssize_t K,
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
            double buf[48][48];
            Py_ssize_t i0 = bi * 48;
            Py_ssize_t ni = (N - i0 < 48) ? (N - i0) : 48;
            if (bi == bj) {
                for (Py_ssize_t r = 0; r < ni; r++) {
                    for (Py_ssize_t c = 0; c < ni; c++) buf[r][c] = 0.0;
                }
                hapla_r2k_gemm(L + i0 * K, R + i0 * K, buf, ni, ni, K, simd_lvl);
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
                for (Py_ssize_t r = 0; r < ni; r++) {
                    for (Py_ssize_t c = 0; c < nj; c++) buf[r][c] = 0.0;
                }
                hapla_r2k_gemm(L + i0 * K, R + j0 * K, buf, ni, nj, K, simd_lvl);
                hapla_r2k_gemm(R + i0 * K, L + j0 * K, buf, ni, nj, K, simd_lvl);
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

    static void hapla_add_sym_transpose(
        double* __restrict__ A,
        const double* __restrict__ tmp,
        Py_ssize_t N
    ) {
        if (N <= 0) return;
        Py_ssize_t nb = (N + 63) / 64;
        int use_par = (N >= 256);
        (void)use_par;
        #pragma omp parallel for schedule(dynamic, 1) if (use_par)
        for (Py_ssize_t bi = 0; bi < nb; bi++) {
            double buf[64][64];
            Py_ssize_t i0 = bi * 64;
            Py_ssize_t ni = (N - i0 < 64) ? (N - i0) : 64;
            for (Py_ssize_t r = 0; r < ni; r++) {
                buf[r][r] = 2.0 * tmp[(i0 + r) * N + (i0 + r)];
                for (Py_ssize_t c = r + 1; c < ni; c++) {
                    double val = tmp[(i0 + r) * N + (i0 + c)] + tmp[(i0 + c) * N + (i0 + r)];
                    buf[r][c] = val;
                    buf[c][r] = val;
                }
            }
            for (Py_ssize_t r = 0; r < ni; r++) {
                double* __restrict__ ar = A + (i0 + r) * N + i0;
                for (Py_ssize_t c = 0; c < ni; c++) ar[c] += buf[r][c];
            }
            for (Py_ssize_t bj = bi + 1; bj < nb; bj++) {
                Py_ssize_t j0 = bj * 64;
                Py_ssize_t nj = (N - j0 < 64) ? (N - j0) : 64;
                for (Py_ssize_t r = 0; r < ni; r++) {
                    const double* __restrict__ tr = tmp + (i0 + r) * N + j0;
                    for (Py_ssize_t c = 0; c < nj; c++) buf[r][c] = tr[c];
                }
                for (Py_ssize_t c = 0; c < nj; c++) {
                    const double* __restrict__ tc = tmp + (j0 + c) * N + i0;
                    for (Py_ssize_t r = 0; r < ni; r++) buf[r][c] += tc[r];
                }
                for (Py_ssize_t r = 0; r < ni; r++) {
                    double* __restrict__ ar = A + (i0 + r) * N + j0;
                    for (Py_ssize_t c = 0; c < nj; c++) ar[c] += buf[r][c];
                }
                for (Py_ssize_t c = 0; c < nj; c++) {
                    double* __restrict__ ac = A + (j0 + c) * N + i0;
                    for (Py_ssize_t r = 0; r < ni; r++) ac[r] += buf[r][c];
                }
            }
        }
    }

    static void hapla_correlation(
        double* __restrict__ C,
        const double* __restrict__ d,
        Py_ssize_t N
    ) {
        if (N <= 0) return;
        Py_ssize_t nb = (N + 63) / 64;
        int use_par = (N >= 256);
        (void)use_par;
        #pragma omp parallel for schedule(dynamic, 1) if (use_par)
        for (Py_ssize_t bi = 0; bi < nb; bi++) {
            double buf[64][64];
            Py_ssize_t i0 = bi * 64;
            Py_ssize_t ni = (N - i0 < 64) ? (N - i0) : 64;
            // Diagonal tile
            for (Py_ssize_t r = 0; r < ni; r++) {
                double di = d[i0 + r];
                if (di > 0.0) {
                    double inv_di = 1.0 / di;
                    buf[r][r] = 1.0;
                    for (Py_ssize_t c = r + 1; c < ni; c++) {
                        double dj = d[i0 + c];
                        double val = (dj > 0.0) ? (C[(i0 + r) * N + (i0 + c)] * (inv_di / dj)) : 0.0;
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
            // Off-diagonal upper tiles and their transposed lower counterparts
            for (Py_ssize_t bj = bi + 1; bj < nb; bj++) {
                Py_ssize_t j0 = bj * 64;
                Py_ssize_t nj = (N - j0 < 64) ? (N - j0) : 64;
                for (Py_ssize_t r = 0; r < ni; r++) {
                    double di = d[i0 + r];
                    double* __restrict__ cr = C + (i0 + r) * N + j0;
                    if (di > 0.0) {
                        double inv_di = 1.0 / di;
                        for (Py_ssize_t c = 0; c < nj; c++) {
                            double dj = d[j0 + c];
                            double val = (dj > 0.0) ? (cr[c] * (inv_di / dj)) : 0.0;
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

        size_t width = (size_t)32 * (size_t)N + 1u;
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
        size_t stride_thr = (size_t)per_thr * width;
        char* buf = (char*)malloc((size_t)max_thr * stride_thr);
        size_t* tlen = (size_t*)calloc((size_t)max_thr, sizeof(size_t));
        if (!buf || !tlen) {
            free(buf); free(tlen);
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
                char* __restrict__ dst = buf + (size_t)tid * stride_thr;
                size_t pos = 0;
                int loc_bad = 0;
                if (B == NULL) {
                    for (Py_ssize_t i = r0; i < r1; i++) {
                        const double* __restrict__ ar = A + (start + i) * N;
                        for (Py_ssize_t j = 0; j < N; j++) {
                            int d = hapla_fixed4(ar[j], dst + pos);
                            if (d < 0 || d >= 32) { loc_bad = 1; break; }
                            pos += (size_t)d;
                            dst[pos++] = ' ';
                        }
                        if (loc_bad) break;
                        dst[pos - 1] = '\n';
                    }
                } else {
                    for (Py_ssize_t i = r0; i < r1; i++) {
                        const double* __restrict__ ar = A + (start + i) * N;
                        const double* __restrict__ br = B + (start + i) * N;
                        for (Py_ssize_t j = 0; j < N; j++) {
                            int d = hapla_fixed4(ar[j] - br[j], dst + pos);
                            if (d < 0 || d >= 32) { loc_bad = 1; break; }
                            pos += (size_t)d;
                            dst[pos++] = ' ';
                        }
                        if (loc_bad) break;
                        dst[pos - 1] = '\n';
                    }
                }
                tlen[tid] = pos;
                bad |= loc_bad;
            }
            if (bad) break;
            for (int tid = 0; tid < nt; tid++) {
                size_t len = tlen[tid];
                if (len > 0 && fwrite(buf + (size_t)tid * stride_thr, 1, len, out) != len) {
                    bad = 1;
                    break;
                }
            }
            if (bad) break;
            start += end;
        }

        free(buf);
        free(tlen);
        if (fclose(out) != 0) bad = 1;
        return bad ? -4 : 0;
    }
    """
    int hapla_gram_accum(
        const u8*, const i64*, const u8*, const i64*, Py_ssize_t, Py_ssize_t, f64*, int, int
    ) noexcept nogil
    int hapla_eval_windows(
        const u8*, const i64*, const i64*, Py_ssize_t,
        const f64*, Py_ssize_t, Py_ssize_t,
        const f64*, f64*, f64*, f64*, int, int, int
    ) noexcept nogil
    void hapla_add_sym_rank2k(
        f64*, const f64*, const f64*, Py_ssize_t, Py_ssize_t, int
    ) noexcept nogil
    void hapla_add_sym_transpose(f64*, const f64*, Py_ssize_t) noexcept nogil
    void hapla_correlation(f64*, const f64*, Py_ssize_t) noexcept nogil
    int hapla_mgs2_qr(const f64*, Py_ssize_t, Py_ssize_t, f64*, f64*) noexcept nogil
    int hapla_write_matrix(int, const f64*, const f64*, Py_ssize_t, Py_ssize_t) noexcept nogil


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
        const u8* act_ptr = NULL
        const i64* obs_ptr = NULL
        int err = 0, use_avx512 = hapla_has_avx512(), use_avx2 = hapla_has_avx2()
    if Z.shape[1] % 2 or c.shape[0] != W + 1 or S.shape[0] != N or S.shape[1] != N:
        raise ValueError("Invalid Gram matrix dimensions")
    if active is not None and active.shape[0] != W:
        raise ValueError("Active window mask length differs from window count")
    if obs is not None and obs.shape[0] != W:
        raise ValueError("Observed count length differs from window count")
    if W == 0 or N == 0:
        return
    act_ptr = &active[0] if active is not None else NULL
    obs_ptr = &obs[0] if obs is not None else NULL
    with nogil:
        err = hapla_gram_accum(
            &Z[0, 0], &c[0], act_ptr, obs_ptr, W, N, &S[0, 0], use_avx512, use_avx2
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
def addSymRank2k(f64[:, ::1] A, const f64[:, ::1] L, const f64[:, ::1] R):
    cdef:
        Py_ssize_t N = A.shape[0], K = L.shape[1]
        int simd_lvl = 2 if hapla_has_avx512() else (1 if hapla_has_avx2_fma() else 0)
    if A.shape[1] != N or L.shape[0] != N or R.shape[0] != N or R.shape[1] != K:
        raise ValueError("Symmetric rank-2k dimensions differ")
    if N == 0 or K == 0:
        return
    with nogil:
        hapla_add_sym_rank2k(&A[0, 0], &L[0, 0], &R[0, 0], N, K, simd_lvl)


### Add (tmp + tmp') in one parallel pass over symmetric matrix A
def addSymTranspose(f64[:, ::1] A, const f64[:, ::1] tmp):
    cdef Py_ssize_t N = A.shape[0]
    if A.shape[1] != N or tmp.shape[0] != N or tmp.shape[1] != N:
        raise ValueError("Symmetric matrix dimensions differ")
    if N == 0:
        return
    with nogil:
        hapla_add_sym_transpose(&A[0, 0], &tmp[0, 0], N)


### Convert each symmetric covariance entry once using saved standard deviations
def correlation(f64[:, ::1] C, const f64[::1] d):
    cdef Py_ssize_t N = C.shape[0]
    if C.shape[1] != N or d.shape[0] != N:
        raise ValueError("Correlation matrix dimensions differ")
    if N > 0:
        with nogil:
            hapla_correlation(&C[0, 0], &d[0], N)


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
