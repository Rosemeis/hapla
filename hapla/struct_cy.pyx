# cython: language_level=3
# cython: boundscheck=False, wraparound=False, initializedcheck=False
# cython: cdivision=True
"""Direct products of validated cluster labels, without expanded dosage matrices."""

__author__ = "Jonas Meisner"

import numpy as np

cimport openmp as omp
from cpython.bytes cimport PyBytes_AS_STRING, PyBytes_FromStringAndSize
from cython.parallel cimport prange
from libc.math cimport isfinite
from libc.stdint cimport int64_t, uint8_t, uint64_t
from libc.stdlib cimport free, malloc, realloc
from libc.string cimport memchr, memcpy, memset

from hapla._simd cimport hapla_has_avx2_fma, hapla_has_avx512, hapla_has_neon

ctypedef uint8_t u8
ctypedef uint64_t u64
ctypedef int64_t i64
ctypedef double f64

cdef extern from *:
    r"""
    #include <stdint.h>
    #include <stddef.h>
    #include <stdlib.h>
    #include <string.h>
    #include <stdio.h>
    #include <math.h>

    #define HAPLA_LEFT_COMPLETE_BODY                                                \
        if (cw1 <= cw0) {                                                           \
            if (scale2) memset(sw, 0, (size_t)L * sizeof(double));                  \
            return;                                                                 \
        }                                                                           \
        double * HAPLA_RESTRICT Aw = A + cw0 * L;                                   \
        memset(Aw, 0, (size_t)(cw1 - cw0) * (size_t)L * sizeof(double));            \
        for (int64_t i = 0; i < N; ++i) {                                           \
            const double * HAPLA_RESTRICT qi = Q + i * L;                           \
            uint8_t r = zw[2 * i];                                                  \
            uint8_t s = zw[2 * i + 1];                                              \
            if (r == s) {                                                           \
                double * HAPLA_RESTRICT ar = Aw + (int64_t)r * L;                   \
                for (int64_t l = 0; l < L; ++l) {                                   \
                    ar[l] += 2.0 * qi[l];                                           \
                }                                                                   \
            } else {                                                                \
                double * HAPLA_RESTRICT ar = Aw + (int64_t)r * L;                   \
                double * HAPLA_RESTRICT as_ = Aw + (int64_t)s * L;                  \
                for (int64_t l = 0; l < L; ++l) {                                   \
                    double v = qi[l];                                               \
                    ar[l] += v;                                                     \
                    as_[l] += v;                                                    \
                }                                                                   \
            }                                                                       \
        }                                                                           \
        if (!scale2) {                                                              \
            for (int64_t k = cw0; k < cw1; ++k) {                                   \
                double pk = p[k];                                                   \
                double ak = a[k];                                                   \
                double * HAPLA_RESTRICT akp = A + k * L;                            \
                for (int64_t l = 0; l < L; ++l) {                                   \
                    akp[l] = (akp[l] - pk * (2.0 * sums[l])) * ak;                  \
                }                                                                   \
            }                                                                       \
        } else {                                                                    \
            memset(sw, 0, (size_t)L * sizeof(double));                              \
            for (int64_t k = cw0; k < cw1; ++k) {                                   \
                double pk = p[k];                                                   \
                double ak = a[k];                                                   \
                double * HAPLA_RESTRICT akp = A + k * L;                            \
                for (int64_t l = 0; l < L; ++l) {                                   \
                    double v = ((akp[l] - pk * (2.0 * sums[l])) * ak) * ak;         \
                    akp[l] = v;                                                     \
                    sw[l] += pk * v;                                                \
                }                                                                   \
            }                                                                       \
        }

    #define HAPLA_LEFT_INCOMPLETE_BODY                                              \
        if (cw1 <= cw0) {                                                           \
            if (scale2) memset(sw, 0, (size_t)L * sizeof(double));                  \
            return;                                                                 \
        }                                                                           \
        memset(A + cw0 * L, 0, (size_t)(cw1 - cw0) * (size_t)L * sizeof(double));   \
        if (obs_w == 0) {                                                           \
            if (scale2) memset(sw, 0, (size_t)L * sizeof(double));                  \
            return;                                                                 \
        }                                                                           \
        for (int64_t l = 0; l < L; ++l) {                                           \
            work[l] = 2.0 * sums[l];                                                \
        }                                                                           \
        for (int64_t i = 0; i < N; ++i) {                                           \
            const double * HAPLA_RESTRICT qi = Q + i * L;                           \
            uint8_t r = zw[2 * i];                                                  \
            uint8_t s = zw[2 * i + 1];                                              \
            if (r != 255 && s != 255) {                                             \
                if (r == s) {                                                       \
                    double * HAPLA_RESTRICT ar = A + (cw0 + r) * L;                 \
                    for (int64_t l = 0; l < L; ++l) ar[l] += 2.0 * qi[l];           \
                } else {                                                            \
                    double * HAPLA_RESTRICT ar = A + (cw0 + r) * L;                 \
                    double * HAPLA_RESTRICT as_ = A + (cw0 + s) * L;                \
                    for (int64_t l = 0; l < L; ++l) {                               \
                        double v = qi[l];                                           \
                        ar[l] += v;                                                 \
                        as_[l] += v;                                                \
                    }                                                               \
                }                                                                   \
            } else {                                                                \
                if (r == 255) {                                                     \
                    for (int64_t l = 0; l < L; ++l) work[l] -= qi[l];               \
                } else {                                                            \
                    double * HAPLA_RESTRICT ar = A + (cw0 + r) * L;                 \
                    for (int64_t l = 0; l < L; ++l) ar[l] += qi[l];                 \
                }                                                                   \
                if (s == 255) {                                                     \
                    for (int64_t l = 0; l < L; ++l) work[l] -= qi[l];               \
                } else {                                                            \
                    double * HAPLA_RESTRICT as_ = A + (cw0 + s) * L;                \
                    for (int64_t l = 0; l < L; ++l) as_[l] += qi[l];                \
                }                                                                   \
            }                                                                       \
        }                                                                           \
        if (!scale2) {                                                              \
            for (int64_t k = cw0; k < cw1; ++k) {                                   \
                double pk = p[k];                                                   \
                double ak = a[k];                                                   \
                double * HAPLA_RESTRICT akp = A + k * L;                            \
                for (int64_t l = 0; l < L; ++l) {                                   \
                    akp[l] = (akp[l] - pk * work[l]) * ak;                          \
                }                                                                   \
            }                                                                       \
        } else {                                                                    \
            memset(sw, 0, (size_t)L * sizeof(double));                              \
            for (int64_t k = cw0; k < cw1; ++k) {                                   \
                double pk = p[k];                                                   \
                double ak = a[k];                                                   \
                double * HAPLA_RESTRICT akp = A + k * L;                            \
                for (int64_t l = 0; l < L; ++l) {                                   \
                    double v = ((akp[l] - pk * work[l]) * ak) * ak;                 \
                    akp[l] = v;                                                     \
                    sw[l] += pk * v;                                                \
                }                                                                   \
            }                                                                       \
        }

    #define HAPLA_RIGHT_TILE_BODY                                                   \
        int64_t twoN = 2 * N;                                                       \
        int64_t w = 0;                                                              \
        if (obs == NULL) {                                                          \
            while (w < W) {                                                         \
                if (                                                                \
                    w + 3 < W                                                       \
                    && c[w + 1] > c[w] && c[w + 2] > c[w + 1]                       \
                    && c[w + 3] > c[w + 2] && c[w + 4] > c[w + 3]                   \
                ) {                                                                 \
                    int64_t c0 = c[w], c1 = c[w + 1], c2 = c[w + 2], c3 = c[w + 3]; \
                    const uint8_t * HAPLA_RESTRICT z0 = Z + (w + 0) * H;            \
                    const uint8_t * HAPLA_RESTRICT z1 = Z + (w + 1) * H;            \
                    const uint8_t * HAPLA_RESTRICT z2 = Z + (w + 2) * H;            \
                    const uint8_t * HAPLA_RESTRICT z3 = Z + (w + 3) * H;            \
                    for (int64_t i = i0; i < i1; ++i) {                             \
                        int64_t h = 2 * i;                                          \
                        const double *a0 = A + (c0 + z0[h]) * L;                    \
                        const double *b0 = A + (c0 + z0[h + 1]) * L;                \
                        const double *a1 = A + (c1 + z1[h]) * L;                    \
                        const double *b1 = A + (c1 + z1[h + 1]) * L;                \
                        const double *a2 = A + (c2 + z2[h]) * L;                    \
                        const double *b2 = A + (c2 + z2[h + 1]) * L;                \
                        const double *a3 = A + (c3 + z3[h]) * L;                    \
                        const double *b3 = A + (c3 + z3[h + 1]) * L;                \
                        double * HAPLA_RESTRICT qi = Q + i * L;                     \
                        for (int64_t l = 0; l < L; ++l) {                           \
                            qi[l] += (a0[l] + b0[l]) + (a1[l] + b1[l])              \
                                + (a2[l] + b2[l]) + (a3[l] + b3[l]);                \
                        }                                                           \
                    }                                                               \
                    w += 4;                                                         \
                    continue;                                                       \
                }                                                                   \
                int64_t cw = c[w];                                                  \
                if (c[w + 1] > cw) {                                                \
                    const uint8_t * HAPLA_RESTRICT zw = Z + w * H;                  \
                    for (int64_t i = i0; i < i1; ++i) {                             \
                        int64_t r = cw + zw[2 * i];                                 \
                        int64_t s = cw + zw[2 * i + 1];                             \
                        double * HAPLA_RESTRICT qi = Q + i * L;                     \
                        if (r == s) {                                               \
                            const double * HAPLA_RESTRICT ar = A + r * L;           \
                            for (int64_t l = 0; l < L; ++l) {                       \
                                qi[l] += 2.0 * ar[l];                               \
                            }                                                       \
                        } else {                                                    \
                            const double * HAPLA_RESTRICT ar = A + r * L;           \
                            const double * HAPLA_RESTRICT as_ = A + s * L;          \
                            for (int64_t l = 0; l < L; ++l) {                       \
                                qi[l] += ar[l] + as_[l];                            \
                            }                                                       \
                        }                                                           \
                    }                                                               \
                }                                                                   \
                ++w;                                                                \
            }                                                                       \
            return;                                                                 \
        }                                                                           \
        for (; w < W; ++w) {                                                        \
            int64_t cw = c[w];                                                      \
            if (c[w + 1] <= cw) continue;                                           \
            const uint8_t * HAPLA_RESTRICT zw = Z + w * H;                          \
            if (obs[w] == twoN) {                                                   \
                for (int64_t i = i0; i < i1; ++i) {                                 \
                    int64_t r = cw + zw[2 * i];                                     \
                    int64_t s = cw + zw[2 * i + 1];                                 \
                    double * HAPLA_RESTRICT qi = Q + i * L;                         \
                    if (r == s) {                                                   \
                        const double * HAPLA_RESTRICT ar = A + r * L;               \
                        for (int64_t l = 0; l < L; ++l) {                           \
                            qi[l] += 2.0 * ar[l];                                   \
                        }                                                           \
                    } else {                                                        \
                        const double * HAPLA_RESTRICT ar = A + r * L;               \
                        const double * HAPLA_RESTRICT as_ = A + s * L;              \
                        for (int64_t l = 0; l < L; ++l) {                           \
                            qi[l] += ar[l] + as_[l];                                \
                        }                                                           \
                    }                                                               \
                }                                                                   \
            } else {                                                                \
                const double * HAPLA_RESTRICT mw = mean + w * L;                    \
                for (int64_t i = i0; i < i1; ++i) {                                 \
                    uint8_t r = zw[2 * i];                                          \
                    uint8_t s = zw[2 * i + 1];                                      \
                    double * HAPLA_RESTRICT qi = Q + i * L;                         \
                    const double *ar = (r != 255) ? (A + (cw + r) * L) : mw;        \
                    const double *as_ = (s != 255) ? (A + (cw + s) * L) : mw;       \
                    for (int64_t l = 0; l < L; ++l) {                               \
                        qi[l] += ar[l] + as_[l];                                    \
                    }                                                               \
                }                                                                   \
            }                                                                       \
        }

    static inline void hapla_left_complete_win_base(
        const uint8_t * HAPLA_RESTRICT zw,
        int64_t cw0,
        int64_t cw1,
        const double * HAPLA_RESTRICT p,
        const double * HAPLA_RESTRICT a,
        const double * HAPLA_RESTRICT Q,
        const double * HAPLA_RESTRICT sums,
        double * HAPLA_RESTRICT A,
        double * HAPLA_RESTRICT sw,
        int64_t N,
        int64_t L,
        int scale2
    ) {
        HAPLA_LEFT_COMPLETE_BODY
    }

    static inline void hapla_left_incomplete_win_base(
        const uint8_t * HAPLA_RESTRICT zw,
        int64_t cw0,
        int64_t cw1,
        int64_t obs_w,
        const double * HAPLA_RESTRICT p,
        const double * HAPLA_RESTRICT a,
        const double * HAPLA_RESTRICT Q,
        const double * HAPLA_RESTRICT sums,
        double * HAPLA_RESTRICT A,
        double * HAPLA_RESTRICT work,
        double * HAPLA_RESTRICT sw,
        int64_t N,
        int64_t L,
        int scale2
    ) {
        HAPLA_LEFT_INCOMPLETE_BODY
    }

    static inline void hapla_right_tile_base(
        const uint8_t * HAPLA_RESTRICT Z,
        int64_t W,
        int64_t H,
        const int64_t * HAPLA_RESTRICT c,
        const double * HAPLA_RESTRICT A,
        double * HAPLA_RESTRICT Q,
        const int64_t * HAPLA_RESTRICT obs,
        const double * HAPLA_RESTRICT mean,
        int64_t i0,
        int64_t i1,
        int64_t N,
        int64_t L
    ) {
        HAPLA_RIGHT_TILE_BODY
    }

    #if HAPLA_AVX512
    HAPLA_TARGET_AVX512
    static void hapla_left_complete_win_avx512(
        const uint8_t * HAPLA_RESTRICT zw,
        int64_t cw0,
        int64_t cw1,
        const double * HAPLA_RESTRICT p,
        const double * HAPLA_RESTRICT a,
        const double * HAPLA_RESTRICT Q,
        const double * HAPLA_RESTRICT sums,
        double * HAPLA_RESTRICT A,
        double * HAPLA_RESTRICT sw,
        int64_t N,
        int64_t L,
        int scale2
    ) {
        HAPLA_LEFT_COMPLETE_BODY
    }

    HAPLA_TARGET_AVX512
    static void hapla_left_complete_4win_avx512(
        const uint8_t * HAPLA_RESTRICT Z,
        int64_t w0,
        int64_t H,
        const int64_t * HAPLA_RESTRICT c,
        const double * HAPLA_RESTRICT p,
        const double * HAPLA_RESTRICT a,
        const double * HAPLA_RESTRICT Q,
        const double * HAPLA_RESTRICT sums,
        double * HAPLA_RESTRICT A,
        double * HAPLA_RESTRICT sw,
        int64_t N,
        int64_t L,
        int scale2
    ) {
        int64_t c0 = c[w0], c1 = c[w0 + 1], c2 = c[w0 + 2], c3 = c[w0 + 3], c4 = c[w0 + 4];
        const uint8_t * HAPLA_RESTRICT z0 = Z + (w0 + 0) * H;
        const uint8_t * HAPLA_RESTRICT z1 = Z + (w0 + 1) * H;
        const uint8_t * HAPLA_RESTRICT z2 = Z + (w0 + 2) * H;
        const uint8_t * HAPLA_RESTRICT z3 = Z + (w0 + 3) * H;
        double *A0 = A + c0 * L, *A1 = A + c1 * L, *A2 = A + c2 * L, *A3 = A + c3 * L;
        memset(A0, 0, (size_t)(c4 - c0) * (size_t)L * sizeof(double));
        for (int64_t l0 = 0; l0 < L; l0 += 32) {
            int64_t n = (L - l0 > 32) ? 32 : (L - l0);
            double *B0 = A0 + l0, *B1 = A1 + l0, *B2 = A2 + l0, *B3 = A3 + l0;
            if (n == 32) {
                for (int64_t i = 0; i < N; ++i) {
                    const double *qi = Q + i * L + l0;
                    __m512d q0 = _mm512_loadu_pd(qi +  0);
                    __m512d q1 = _mm512_loadu_pd(qi +  8);
                    __m512d q2 = _mm512_loadu_pd(qi + 16);
                    __m512d q3 = _mm512_loadu_pd(qi + 24);
                    #define HAPLA_S512_4(P) do { double *p_ = (P); \
                        _mm512_storeu_pd(p_ +  0, _mm512_add_pd(_mm512_loadu_pd(p_ +  0), q0)); \
                        _mm512_storeu_pd(p_ +  8, _mm512_add_pd(_mm512_loadu_pd(p_ +  8), q1)); \
                        _mm512_storeu_pd(p_ + 16, _mm512_add_pd(_mm512_loadu_pd(p_ + 16), q2)); \
                        _mm512_storeu_pd(p_ + 24, _mm512_add_pd(_mm512_loadu_pd(p_ + 24), q3)); \
                    } while (0)
                    HAPLA_S512_4(B0 + (int64_t)z0[2 * i] * L);
                    HAPLA_S512_4(B1 + (int64_t)z1[2 * i] * L);
                    HAPLA_S512_4(B2 + (int64_t)z2[2 * i] * L);
                    HAPLA_S512_4(B3 + (int64_t)z3[2 * i] * L);
                    HAPLA_S512_4(B0 + (int64_t)z0[2 * i + 1] * L);
                    HAPLA_S512_4(B1 + (int64_t)z1[2 * i + 1] * L);
                    HAPLA_S512_4(B2 + (int64_t)z2[2 * i + 1] * L);
                    HAPLA_S512_4(B3 + (int64_t)z3[2 * i + 1] * L);
                    #undef HAPLA_S512_4
                }
            } else if (n == 24) {
                for (int64_t i = 0; i < N; ++i) {
                    const double *qi = Q + i * L + l0;
                    __m512d q0 = _mm512_loadu_pd(qi +  0);
                    __m512d q1 = _mm512_loadu_pd(qi +  8);
                    __m512d q2 = _mm512_loadu_pd(qi + 16);
                    #define HAPLA_S512_3(P) do { double *p_ = (P); \
                        _mm512_storeu_pd(p_ +  0, _mm512_add_pd(_mm512_loadu_pd(p_ +  0), q0)); \
                        _mm512_storeu_pd(p_ +  8, _mm512_add_pd(_mm512_loadu_pd(p_ +  8), q1)); \
                        _mm512_storeu_pd(p_ + 16, _mm512_add_pd(_mm512_loadu_pd(p_ + 16), q2)); \
                    } while (0)
                    HAPLA_S512_3(B0 + (int64_t)z0[2 * i] * L);
                    HAPLA_S512_3(B1 + (int64_t)z1[2 * i] * L);
                    HAPLA_S512_3(B2 + (int64_t)z2[2 * i] * L);
                    HAPLA_S512_3(B3 + (int64_t)z3[2 * i] * L);
                    HAPLA_S512_3(B0 + (int64_t)z0[2 * i + 1] * L);
                    HAPLA_S512_3(B1 + (int64_t)z1[2 * i + 1] * L);
                    HAPLA_S512_3(B2 + (int64_t)z2[2 * i + 1] * L);
                    HAPLA_S512_3(B3 + (int64_t)z3[2 * i + 1] * L);
                    #undef HAPLA_S512_3
                }
            } else if (n == 16) {
                for (int64_t i = 0; i < N; ++i) {
                    const double *qi = Q + i * L + l0;
                    __m512d q0 = _mm512_loadu_pd(qi + 0);
                    __m512d q1 = _mm512_loadu_pd(qi + 8);
                    #define HAPLA_S512_2(P) do { double *p_ = (P); \
                        _mm512_storeu_pd(p_ + 0, _mm512_add_pd(_mm512_loadu_pd(p_ + 0), q0)); \
                        _mm512_storeu_pd(p_ + 8, _mm512_add_pd(_mm512_loadu_pd(p_ + 8), q1)); \
                    } while (0)
                    HAPLA_S512_2(B0 + (int64_t)z0[2 * i] * L);
                    HAPLA_S512_2(B1 + (int64_t)z1[2 * i] * L);
                    HAPLA_S512_2(B2 + (int64_t)z2[2 * i] * L);
                    HAPLA_S512_2(B3 + (int64_t)z3[2 * i] * L);
                    HAPLA_S512_2(B0 + (int64_t)z0[2 * i + 1] * L);
                    HAPLA_S512_2(B1 + (int64_t)z1[2 * i + 1] * L);
                    HAPLA_S512_2(B2 + (int64_t)z2[2 * i + 1] * L);
                    HAPLA_S512_2(B3 + (int64_t)z3[2 * i + 1] * L);
                    #undef HAPLA_S512_2
                }
            } else if (n == 8) {
                for (int64_t i = 0; i < N; ++i) {
                    __m512d q0 = _mm512_loadu_pd(Q + i * L + l0);
                    #define HAPLA_S512_1(P) do { double *p_ = (P); \
                        _mm512_storeu_pd(p_, _mm512_add_pd(_mm512_loadu_pd(p_), q0)); \
                    } while (0)
                    HAPLA_S512_1(B0 + (int64_t)z0[2 * i] * L);
                    HAPLA_S512_1(B1 + (int64_t)z1[2 * i] * L);
                    HAPLA_S512_1(B2 + (int64_t)z2[2 * i] * L);
                    HAPLA_S512_1(B3 + (int64_t)z3[2 * i] * L);
                    HAPLA_S512_1(B0 + (int64_t)z0[2 * i + 1] * L);
                    HAPLA_S512_1(B1 + (int64_t)z1[2 * i + 1] * L);
                    HAPLA_S512_1(B2 + (int64_t)z2[2 * i + 1] * L);
                    HAPLA_S512_1(B3 + (int64_t)z3[2 * i + 1] * L);
                    #undef HAPLA_S512_1
                }
            } else {
                const int64_t n8 = n & ~(int64_t)7;
                const int64_t rem = n - n8;
                for (int64_t i = 0; i < N; ++i) {
                    const double *qi = Q + i * L + l0;
                    __m512d q0 = (n8 >=  8) ? _mm512_loadu_pd(qi +  0) : _mm512_setzero_pd();
                    __m512d q1 = (n8 >= 16) ? _mm512_loadu_pd(qi +  8) : _mm512_setzero_pd();
                    __m512d q2 = (n8 >= 24) ? _mm512_loadu_pd(qi + 16) : _mm512_setzero_pd();
                    __m256d q4 = (rem >= 4) ? _mm256_loadu_pd(qi + n8) : _mm256_setzero_pd();
                    int64_t o2 = n8 + (rem & ~(int64_t)3);
                    __m128d q2v = ((rem & 2) != 0) ? _mm_loadu_pd(qi + o2) : _mm_setzero_pd();
                    double q1s = (rem & 1) ? qi[n - 1] : 0.0;
                    double *ptrs[8] = {
                        B0 + (int64_t)z0[2 * i] * L,     B1 + (int64_t)z1[2 * i] * L,
                        B2 + (int64_t)z2[2 * i] * L,     B3 + (int64_t)z3[2 * i] * L,
                        B0 + (int64_t)z0[2 * i + 1] * L, B1 + (int64_t)z1[2 * i + 1] * L,
                        B2 + (int64_t)z2[2 * i + 1] * L, B3 + (int64_t)z3[2 * i + 1] * L
                    };
                    for (int t = 0; t < 8; ++t) {
                        double *p_ = ptrs[t];
                        if (n8 >=  8) _mm512_storeu_pd(p_ +  0, _mm512_add_pd(_mm512_loadu_pd(p_ +  0), q0));
                        if (n8 >= 16) _mm512_storeu_pd(p_ +  8, _mm512_add_pd(_mm512_loadu_pd(p_ +  8), q1));
                        if (n8 >= 24) _mm512_storeu_pd(p_ + 16, _mm512_add_pd(_mm512_loadu_pd(p_ + 16), q2));
                        if (rem >= 4) _mm256_storeu_pd(p_ + n8, _mm256_add_pd(_mm256_loadu_pd(p_ + n8), q4));
                        if (rem & 2)  _mm_storeu_pd(p_ + o2, _mm_add_pd(_mm_loadu_pd(p_ + o2), q2v));
                        if (rem & 1)  p_[n - 1] += q1s;
                    }
                }
            }
        }
        const int64_t L8 = L & ~(int64_t)7;
        const __mmask8 tm = (L > L8) ? (__mmask8)((1u << (unsigned)(L - L8)) - 1u) : 0;
        if (!scale2) {
            for (int64_t k = c0; k < c4; ++k) {
                __m512d vpk = _mm512_set1_pd(p[k]);
                __m512d vak = _mm512_set1_pd(a[k]);
                double * HAPLA_RESTRICT akp = A + k * L;
                for (int64_t l = 0; l < L8; l += 8) {
                    __m512d vs = _mm512_loadu_pd(sums + l);
                    __m512d va = _mm512_loadu_pd(akp + l);
                    _mm512_storeu_pd(akp + l, _mm512_mul_pd(_mm512_fnmadd_pd(vpk, _mm512_add_pd(vs, vs), va), vak));
                }
                if (tm) {
                    __m512d vs = _mm512_maskz_loadu_pd(tm, sums + L8);
                    __m512d va = _mm512_maskz_loadu_pd(tm, akp + L8);
                    _mm512_mask_storeu_pd(akp + L8, tm, _mm512_mul_pd(_mm512_fnmadd_pd(vpk, _mm512_add_pd(vs, vs), va), vak));
                }
            }
        } else {
            for (int64_t w = w0; w < w0 + 4; ++w) {
                double * HAPLA_RESTRICT swp = sw + w * L;
                memset(swp, 0, (size_t)L * sizeof(double));
                for (int64_t k = c[w]; k < c[w + 1]; ++k) {
                    __m512d vpk = _mm512_set1_pd(p[k]);
                    __m512d vak = _mm512_set1_pd(a[k]);
                    double * HAPLA_RESTRICT akp = A + k * L;
                    for (int64_t l = 0; l < L8; l += 8) {
                        __m512d vs = _mm512_loadu_pd(sums + l);
                        __m512d va = _mm512_loadu_pd(akp + l);
                        __m512d v = _mm512_mul_pd(_mm512_mul_pd(_mm512_fnmadd_pd(vpk, _mm512_add_pd(vs, vs), va), vak), vak);
                        _mm512_storeu_pd(akp + l, v);
                        _mm512_storeu_pd(swp + l, _mm512_fmadd_pd(vpk, v, _mm512_loadu_pd(swp + l)));
                    }
                    if (tm) {
                        __m512d vs = _mm512_maskz_loadu_pd(tm, sums + L8);
                        __m512d va = _mm512_maskz_loadu_pd(tm, akp + L8);
                        __m512d v = _mm512_mul_pd(_mm512_mul_pd(_mm512_fnmadd_pd(vpk, _mm512_add_pd(vs, vs), va), vak), vak);
                        _mm512_mask_storeu_pd(akp + L8, tm, v);
                        _mm512_mask_storeu_pd(swp + L8, tm, _mm512_fmadd_pd(vpk, v, _mm512_maskz_loadu_pd(tm, swp + L8)));
                    }
                }
            }
        }
    }

    HAPLA_TARGET_AVX512
    static void hapla_left_incomplete_win_avx512(
        const uint8_t * HAPLA_RESTRICT zw,
        int64_t cw0,
        int64_t cw1,
        int64_t obs_w,
        const double * HAPLA_RESTRICT p,
        const double * HAPLA_RESTRICT a,
        const double * HAPLA_RESTRICT Q,
        const double * HAPLA_RESTRICT sums,
        double * HAPLA_RESTRICT A,
        double * HAPLA_RESTRICT work,
        double * HAPLA_RESTRICT sw,
        int64_t N,
        int64_t L,
        int scale2
    ) {
        HAPLA_LEFT_INCOMPLETE_BODY
    }

    HAPLA_TARGET_AVX512_INL
    static inline void hapla_right_grp_avx512(
        const double * const *Aw,
        const uint8_t * const *zw,
        int nw,
        double * HAPLA_RESTRICT Q,
        int64_t i0,
        int64_t i1,
        int64_t L
    ) {
        for (int64_t l0 = 0; l0 < L; l0 += 32) {
            int64_t n = (L - l0 > 32) ? 32 : (L - l0);
            if (n <= 8) {
                const __mmask8 m0 = (__mmask8)((1u << (unsigned)n) - 1u);
                for (int64_t i = i0; i < i1; ++i) {
                    double * HAPLA_RESTRICT qi = Q + i * L + l0;
                    int64_t h = 2 * i;
                    __m512d a0 = _mm512_maskz_loadu_pd(m0, qi);
                    for (int t = 0; t < nw; ++t) {
                        const double *r_ = Aw[t] + (int64_t)zw[t][h] * L + l0;
                        const double *s_ = Aw[t] + (int64_t)zw[t][h + 1] * L + l0;
                        a0 = _mm512_add_pd(a0, _mm512_add_pd(_mm512_maskz_loadu_pd(m0, r_), _mm512_maskz_loadu_pd(m0, s_)));
                    }
                    _mm512_mask_storeu_pd(qi, m0, a0);
                }
            } else if (n <= 16) {
                const __mmask8 m1 = (__mmask8)((1u << (unsigned)(n - 8)) - 1u);
                for (int64_t i = i0; i < i1; ++i) {
                    double * HAPLA_RESTRICT qi = Q + i * L + l0;
                    int64_t h = 2 * i;
                    __m512d a0 = _mm512_loadu_pd(qi + 0);
                    __m512d a1 = _mm512_maskz_loadu_pd(m1, qi + 8);
                    for (int t = 0; t < nw; ++t) {
                        const double *r_ = Aw[t] + (int64_t)zw[t][h] * L + l0;
                        const double *s_ = Aw[t] + (int64_t)zw[t][h + 1] * L + l0;
                        a0 = _mm512_add_pd(a0, _mm512_add_pd(_mm512_loadu_pd(r_ + 0), _mm512_loadu_pd(s_ + 0)));
                        a1 = _mm512_add_pd(a1, _mm512_add_pd(_mm512_maskz_loadu_pd(m1, r_ + 8), _mm512_maskz_loadu_pd(m1, s_ + 8)));
                    }
                    _mm512_storeu_pd(qi + 0, a0);
                    _mm512_mask_storeu_pd(qi + 8, m1, a1);
                }
            } else if (n <= 24) {
                const __mmask8 m2 = (__mmask8)((1u << (unsigned)(n - 16)) - 1u);
                for (int64_t i = i0; i < i1; ++i) {
                    double * HAPLA_RESTRICT qi = Q + i * L + l0;
                    int64_t h = 2 * i;
                    __m512d a0 = _mm512_loadu_pd(qi + 0);
                    __m512d a1 = _mm512_loadu_pd(qi + 8);
                    __m512d a2 = _mm512_maskz_loadu_pd(m2, qi + 16);
                    for (int t = 0; t < nw; ++t) {
                        const double *r_ = Aw[t] + (int64_t)zw[t][h] * L + l0;
                        const double *s_ = Aw[t] + (int64_t)zw[t][h + 1] * L + l0;
                        a0 = _mm512_add_pd(a0, _mm512_add_pd(_mm512_loadu_pd(r_ +  0), _mm512_loadu_pd(s_ +  0)));
                        a1 = _mm512_add_pd(a1, _mm512_add_pd(_mm512_loadu_pd(r_ +  8), _mm512_loadu_pd(s_ +  8)));
                        a2 = _mm512_add_pd(a2, _mm512_add_pd(_mm512_maskz_loadu_pd(m2, r_ + 16), _mm512_maskz_loadu_pd(m2, s_ + 16)));
                    }
                    _mm512_storeu_pd(qi +  0, a0);
                    _mm512_storeu_pd(qi +  8, a1);
                    _mm512_mask_storeu_pd(qi + 16, m2, a2);
                }
            } else {
                const __mmask8 m3 = (__mmask8)((1u << (unsigned)(n - 24)) - 1u);
                for (int64_t i = i0; i < i1; ++i) {
                    double * HAPLA_RESTRICT qi = Q + i * L + l0;
                    int64_t h = 2 * i;
                    __m512d a0 = _mm512_loadu_pd(qi + 0);
                    __m512d a1 = _mm512_loadu_pd(qi + 8);
                    __m512d a2 = _mm512_loadu_pd(qi + 16);
                    __m512d a3 = _mm512_maskz_loadu_pd(m3, qi + 24);
                    for (int t = 0; t < nw; ++t) {
                        const double *r_ = Aw[t] + (int64_t)zw[t][h] * L + l0;
                        const double *s_ = Aw[t] + (int64_t)zw[t][h + 1] * L + l0;
                        a0 = _mm512_add_pd(a0, _mm512_add_pd(_mm512_loadu_pd(r_ +  0), _mm512_loadu_pd(s_ +  0)));
                        a1 = _mm512_add_pd(a1, _mm512_add_pd(_mm512_loadu_pd(r_ +  8), _mm512_loadu_pd(s_ +  8)));
                        a2 = _mm512_add_pd(a2, _mm512_add_pd(_mm512_loadu_pd(r_ + 16), _mm512_loadu_pd(s_ + 16)));
                        a3 = _mm512_add_pd(a3, _mm512_add_pd(_mm512_maskz_loadu_pd(m3, r_ + 24), _mm512_maskz_loadu_pd(m3, s_ + 24)));
                    }
                    _mm512_storeu_pd(qi +  0, a0);
                    _mm512_storeu_pd(qi +  8, a1);
                    _mm512_storeu_pd(qi + 16, a2);
                    _mm512_mask_storeu_pd(qi + 24, m3, a3);
                }
            }
        }
    }

    HAPLA_TARGET_AVX512
    static void hapla_right_tile_avx512(
        const uint8_t * HAPLA_RESTRICT Z,
        int64_t W,
        int64_t H,
        const int64_t * HAPLA_RESTRICT c,
        const double * HAPLA_RESTRICT A,
        double * HAPLA_RESTRICT Q,
        const int64_t * HAPLA_RESTRICT obs,
        const double * HAPLA_RESTRICT mean,
        int64_t i0,
        int64_t i1,
        int64_t N,
        int64_t L
    ) {
        const int64_t twoN = 2 * N;
        const int64_t L8 = L & ~(int64_t)7;
        const __mmask8 tm = (L > L8) ? (__mmask8)((1u << (unsigned)(L - L8)) - 1u) : 0;
        const double *Aw[8];
        const uint8_t *zw[8];
        int64_t w = 0;
        while (w < W) {
            int cnt = 0;
            while (w < W && cnt < 8) {
                int64_t cw = c[w];
                if (c[w + 1] <= cw) { ++w; continue; }
                if (obs != NULL && obs[w] < twoN) break;
                Aw[cnt] = A + cw * L;
                zw[cnt] = Z + w * H;
                ++cnt;
                ++w;
            }
            if (cnt > 0) {
                hapla_right_grp_avx512(Aw, zw, cnt, Q, i0, i1, L);
            }
            if (w < W && obs != NULL && obs[w] < twoN) {
                int64_t cw = c[w];
                if (c[w + 1] > cw) {
                    const uint8_t * HAPLA_RESTRICT z = Z + w * H;
                    const double * HAPLA_RESTRICT mw = mean + w * L;
                    for (int64_t i = i0; i < i1; ++i) {
                        uint8_t r = z[2 * i], s = z[2 * i + 1];
                        double * HAPLA_RESTRICT qi = Q + i * L;
                        const double *ar = (r != 255) ? (A + (cw + r) * L) : mw;
                        const double *as_ = (s != 255) ? (A + (cw + s) * L) : mw;
                        for (int64_t l = 0; l < L8; l += 8) {
                            _mm512_storeu_pd(
                                qi + l,
                                _mm512_add_pd(
                                    _mm512_loadu_pd(qi + l),
                                    _mm512_add_pd(_mm512_loadu_pd(ar + l), _mm512_loadu_pd(as_ + l))
                                )
                            );
                        }
                        if (tm) {
                            _mm512_mask_storeu_pd(
                                qi + L8, tm,
                                _mm512_add_pd(
                                    _mm512_maskz_loadu_pd(tm, qi + L8),
                                    _mm512_add_pd(_mm512_maskz_loadu_pd(tm, ar + L8), _mm512_maskz_loadu_pd(tm, as_ + L8))
                                )
                            );
                        }
                    }
                }
                ++w;
            }
        }
    }
    #endif

    #if HAPLA_AVX2_FMA
    HAPLA_TARGET_AVX2_FMA
    static void hapla_left_complete_win_avx2(
        const uint8_t * HAPLA_RESTRICT zw,
        int64_t cw0,
        int64_t cw1,
        const double * HAPLA_RESTRICT p,
        const double * HAPLA_RESTRICT a,
        const double * HAPLA_RESTRICT Q,
        const double * HAPLA_RESTRICT sums,
        double * HAPLA_RESTRICT A,
        double * HAPLA_RESTRICT sw,
        int64_t N,
        int64_t L,
        int scale2
    ) {
        HAPLA_LEFT_COMPLETE_BODY
    }

    #define HAPLA_L4_LD1 __m256d q0 = _mm256_loadu_pd(qi + 0)
    #define HAPLA_L4_LD2 HAPLA_L4_LD1; __m256d q1 = _mm256_loadu_pd(qi + 4)
    #define HAPLA_L4_LD3 HAPLA_L4_LD2; __m256d q2 = _mm256_loadu_pd(qi + 8)
    #define HAPLA_L4_LD4 HAPLA_L4_LD3; __m256d q3 = _mm256_loadu_pd(qi + 12)
    #define HAPLA_L4_LD5 HAPLA_L4_LD4; __m256d q4 = _mm256_loadu_pd(qi + 16)
    #define HAPLA_L4_LD6 HAPLA_L4_LD5; __m256d q5 = _mm256_loadu_pd(qi + 20)
    #define HAPLA_L4_LD7 HAPLA_L4_LD6; __m256d q6 = _mm256_loadu_pd(qi + 24)
    #define HAPLA_L4_LD8 HAPLA_L4_LD7; __m256d q7 = _mm256_loadu_pd(qi + 28)

    #define HAPLA_L4_AD1(p_) _mm256_storeu_pd((p_) + 0, _mm256_add_pd(_mm256_loadu_pd((p_) + 0), q0))
    #define HAPLA_L4_AD2(p_) HAPLA_L4_AD1(p_); _mm256_storeu_pd((p_) + 4, _mm256_add_pd(_mm256_loadu_pd((p_) + 4), q1))
    #define HAPLA_L4_AD3(p_) HAPLA_L4_AD2(p_); _mm256_storeu_pd((p_) + 8, _mm256_add_pd(_mm256_loadu_pd((p_) + 8), q2))
    #define HAPLA_L4_AD4(p_) HAPLA_L4_AD3(p_); _mm256_storeu_pd((p_) + 12, _mm256_add_pd(_mm256_loadu_pd((p_) + 12), q3))
    #define HAPLA_L4_AD5(p_) HAPLA_L4_AD4(p_); _mm256_storeu_pd((p_) + 16, _mm256_add_pd(_mm256_loadu_pd((p_) + 16), q4))
    #define HAPLA_L4_AD6(p_) HAPLA_L4_AD5(p_); _mm256_storeu_pd((p_) + 20, _mm256_add_pd(_mm256_loadu_pd((p_) + 20), q5))
    #define HAPLA_L4_AD7(p_) HAPLA_L4_AD6(p_); _mm256_storeu_pd((p_) + 24, _mm256_add_pd(_mm256_loadu_pd((p_) + 24), q6))
    #define HAPLA_L4_AD8(p_) HAPLA_L4_AD7(p_); _mm256_storeu_pd((p_) + 28, _mm256_add_pd(_mm256_loadu_pd((p_) + 28), q7))
    #define HAPLA_L4_AD0(p_) ((void)0)

    #define HAPLA_L4_STEP(P, ADD_VEC, ADD_TAIL) do { \
        double *p_ = (P); ADD_VEC(p_); ADD_TAIL; \
    } while (0)

    #define HAPLA_L4_LOOP(LD_VEC, ADD_VEC, LD_TAIL, ADD_TAIL) do { \
        for (int64_t i = 0; i < N; ++i) { \
            const double * HAPLA_RESTRICT qi = Q + i * L + l0; \
            LD_VEC; LD_TAIL; \
            HAPLA_L4_STEP(B0 + (int64_t)z0[2 * i] * L, ADD_VEC, ADD_TAIL); \
            HAPLA_L4_STEP(B1 + (int64_t)z1[2 * i] * L, ADD_VEC, ADD_TAIL); \
            HAPLA_L4_STEP(B2 + (int64_t)z2[2 * i] * L, ADD_VEC, ADD_TAIL); \
            HAPLA_L4_STEP(B3 + (int64_t)z3[2 * i] * L, ADD_VEC, ADD_TAIL); \
            HAPLA_L4_STEP(B0 + (int64_t)z0[2 * i + 1] * L, ADD_VEC, ADD_TAIL); \
            HAPLA_L4_STEP(B1 + (int64_t)z1[2 * i + 1] * L, ADD_VEC, ADD_TAIL); \
            HAPLA_L4_STEP(B2 + (int64_t)z2[2 * i + 1] * L, ADD_VEC, ADD_TAIL); \
            HAPLA_L4_STEP(B3 + (int64_t)z3[2 * i + 1] * L, ADD_VEC, ADD_TAIL); \
        } \
    } while (0)

    #define HAPLA_L4_DISP(NV, OFF) do { \
        if (rem == 0) { \
            HAPLA_L4_LOOP(HAPLA_L4_LD##NV, HAPLA_L4_AD##NV, (void)0, (void)0); \
        } else if (rem == 2) { \
            HAPLA_L4_LOOP(HAPLA_L4_LD##NV, HAPLA_L4_AD##NV, \
                __m128d qx = _mm_loadu_pd(qi + (OFF)), \
                _mm_storeu_pd(p_ + (OFF), _mm_add_pd(_mm_loadu_pd(p_ + (OFF)), qx))); \
        } else if (rem == 1) { \
            HAPLA_L4_LOOP(HAPLA_L4_LD##NV, HAPLA_L4_AD##NV, \
                double qs = qi[OFF], \
                p_[OFF] += qs); \
        } else { \
            HAPLA_L4_LOOP(HAPLA_L4_LD##NV, HAPLA_L4_AD##NV, \
                __m128d qx = _mm_loadu_pd(qi + (OFF)); double qs = qi[(OFF) + 2], \
                _mm_storeu_pd(p_ + (OFF), _mm_add_pd(_mm_loadu_pd(p_ + (OFF)), qx)); \
                p_[(OFF) + 2] += qs); \
        } \
    } while (0)

    HAPLA_TARGET_AVX2_FMA
    static void hapla_left_complete_4win_avx2(
        const uint8_t * HAPLA_RESTRICT Z,
        int64_t w0,
        int64_t H,
        const int64_t * HAPLA_RESTRICT c,
        const double * HAPLA_RESTRICT p,
        const double * HAPLA_RESTRICT a,
        const double * HAPLA_RESTRICT Q,
        const double * HAPLA_RESTRICT sums,
        double * HAPLA_RESTRICT A,
        double * HAPLA_RESTRICT sw,
        int64_t N,
        int64_t L,
        int scale2
    ) {
        int64_t c0 = c[w0], c1 = c[w0 + 1], c2 = c[w0 + 2], c3 = c[w0 + 3], c4 = c[w0 + 4];
        const uint8_t * HAPLA_RESTRICT z0 = Z + (w0 + 0) * H;
        const uint8_t * HAPLA_RESTRICT z1 = Z + (w0 + 1) * H;
        const uint8_t * HAPLA_RESTRICT z2 = Z + (w0 + 2) * H;
        const uint8_t * HAPLA_RESTRICT z3 = Z + (w0 + 3) * H;
        double *A0 = A + c0 * L, *A1 = A + c1 * L, *A2 = A + c2 * L, *A3 = A + c3 * L;
        memset(A0, 0, (size_t)(c4 - c0) * (size_t)L * sizeof(double));
        for (int64_t l0 = 0; l0 < L; l0 += 32) {
            int64_t n = (L - l0 > 32) ? 32 : (L - l0);
            int64_t nv = n >> 2, rem = n & 3;
            double *B0 = A0 + l0, *B1 = A1 + l0, *B2 = A2 + l0, *B3 = A3 + l0;
            switch (nv) {
                case 8:
                    HAPLA_L4_LOOP(HAPLA_L4_LD8, HAPLA_L4_AD8, (void)0, (void)0);
                    break;
                case 7: HAPLA_L4_DISP(7, 28); break;
                case 6: HAPLA_L4_DISP(6, 24); break;
                case 5: HAPLA_L4_DISP(5, 20); break;
                case 4: HAPLA_L4_DISP(4, 16); break;
                case 3: HAPLA_L4_DISP(3, 12); break;
                case 2: HAPLA_L4_DISP(2, 8); break;
                case 1: HAPLA_L4_DISP(1, 4); break;
                default:
                    if (rem == 2) {
                        HAPLA_L4_LOOP((void)0, HAPLA_L4_AD0,
                            __m128d qx = _mm_loadu_pd(qi),
                            _mm_storeu_pd(p_, _mm_add_pd(_mm_loadu_pd(p_), qx)));
                    } else if (rem == 1) {
                        HAPLA_L4_LOOP((void)0, HAPLA_L4_AD0,
                            double qs = qi[0], p_[0] += qs);
                    } else if (rem == 3) {
                        HAPLA_L4_LOOP((void)0, HAPLA_L4_AD0,
                            __m128d qx = _mm_loadu_pd(qi); double qs = qi[2],
                            _mm_storeu_pd(p_, _mm_add_pd(_mm_loadu_pd(p_), qx)); p_[2] += qs);
                    }
                    break;
            }
        }
        if (!scale2) {
            for (int64_t k = c0; k < c4; ++k) {
                __m256d vpk = _mm256_set1_pd(p[k]);
                __m256d vak = _mm256_set1_pd(a[k]);
                double pk = p[k], ak = a[k];
                double * HAPLA_RESTRICT akp = A + k * L;
                int64_t l = 0;
                for (; l + 4 <= L; l += 4) {
                    __m256d vs = _mm256_loadu_pd(sums + l);
                    __m256d vs2 = _mm256_add_pd(vs, vs);
                    __m256d va = _mm256_loadu_pd(akp + l);
                    _mm256_storeu_pd(akp + l, _mm256_mul_pd(_mm256_fnmadd_pd(vpk, vs2, va), vak));
                }
                for (; l < L; ++l) {
                    akp[l] = (akp[l] - pk * (2.0 * sums[l])) * ak;
                }
            }
        } else {
            for (int64_t w = w0; w < w0 + 4; ++w) {
                double * HAPLA_RESTRICT swp = sw + w * L;
                memset(swp, 0, (size_t)L * sizeof(double));
                for (int64_t k = c[w]; k < c[w + 1]; ++k) {
                    __m256d vpk = _mm256_set1_pd(p[k]);
                    __m256d vak = _mm256_set1_pd(a[k]);
                    double pk = p[k], ak = a[k];
                    double * HAPLA_RESTRICT akp = A + k * L;
                    int64_t l = 0;
                    for (; l + 4 <= L; l += 4) {
                        __m256d vs = _mm256_loadu_pd(sums + l);
                        __m256d vs2 = _mm256_add_pd(vs, vs);
                        __m256d va = _mm256_loadu_pd(akp + l);
                        __m256d v = _mm256_mul_pd(
                            _mm256_mul_pd(_mm256_fnmadd_pd(vpk, vs2, va), vak), vak
                        );
                        _mm256_storeu_pd(akp + l, v);
                        _mm256_storeu_pd(swp + l, _mm256_fmadd_pd(vpk, v, _mm256_loadu_pd(swp + l)));
                    }
                    for (; l < L; ++l) {
                        double v = ((akp[l] - pk * (2.0 * sums[l])) * ak) * ak;
                        akp[l] = v;
                        swp[l] += pk * v;
                    }
                }
            }
        }
    }

    #undef HAPLA_L4_LD1
    #undef HAPLA_L4_LD2
    #undef HAPLA_L4_LD3
    #undef HAPLA_L4_LD4
    #undef HAPLA_L4_LD5
    #undef HAPLA_L4_LD6
    #undef HAPLA_L4_LD7
    #undef HAPLA_L4_LD8
    #undef HAPLA_L4_AD0
    #undef HAPLA_L4_AD1
    #undef HAPLA_L4_AD2
    #undef HAPLA_L4_AD3
    #undef HAPLA_L4_AD4
    #undef HAPLA_L4_AD5
    #undef HAPLA_L4_AD6
    #undef HAPLA_L4_AD7
    #undef HAPLA_L4_AD8
    #undef HAPLA_L4_STEP
    #undef HAPLA_L4_LOOP
    #undef HAPLA_L4_DISP

    HAPLA_TARGET_AVX2_FMA
    static void hapla_left_incomplete_win_avx2(
        const uint8_t * HAPLA_RESTRICT zw,
        int64_t cw0,
        int64_t cw1,
        int64_t obs_w,
        const double * HAPLA_RESTRICT p,
        const double * HAPLA_RESTRICT a,
        const double * HAPLA_RESTRICT Q,
        const double * HAPLA_RESTRICT sums,
        double * HAPLA_RESTRICT A,
        double * HAPLA_RESTRICT work,
        double * HAPLA_RESTRICT sw,
        int64_t N,
        int64_t L,
        int scale2
    ) {
        HAPLA_LEFT_INCOMPLETE_BODY
    }

    #define HAPLA_R8_LD0 ((void)0)
    #define HAPLA_R8_LD1 __m256d a0 = _mm256_loadu_pd(qi + 0)
    #define HAPLA_R8_LD2 HAPLA_R8_LD1; __m256d a1 = _mm256_loadu_pd(qi + 4)
    #define HAPLA_R8_LD3 HAPLA_R8_LD2; __m256d a2 = _mm256_loadu_pd(qi + 8)
    #define HAPLA_R8_LD4 HAPLA_R8_LD3; __m256d a3 = _mm256_loadu_pd(qi + 12)
    #define HAPLA_R8_LD5 HAPLA_R8_LD4; __m256d a4 = _mm256_loadu_pd(qi + 16)
    #define HAPLA_R8_LD6 HAPLA_R8_LD5; __m256d a5 = _mm256_loadu_pd(qi + 20)
    #define HAPLA_R8_LD7 HAPLA_R8_LD6; __m256d a6 = _mm256_loadu_pd(qi + 24)
    #define HAPLA_R8_LD8 HAPLA_R8_LD7; __m256d a7 = _mm256_loadu_pd(qi + 28)

    #define HAPLA_R8_AD0 ((void)0)
    #define HAPLA_R8_AD1 a0 = _mm256_add_pd(a0, _mm256_add_pd(_mm256_loadu_pd(r_ + 0), _mm256_loadu_pd(s_ + 0)))
    #define HAPLA_R8_AD2 HAPLA_R8_AD1; a1 = _mm256_add_pd(a1, _mm256_add_pd(_mm256_loadu_pd(r_ + 4), _mm256_loadu_pd(s_ + 4)))
    #define HAPLA_R8_AD3 HAPLA_R8_AD2; a2 = _mm256_add_pd(a2, _mm256_add_pd(_mm256_loadu_pd(r_ + 8), _mm256_loadu_pd(s_ + 8)))
    #define HAPLA_R8_AD4 HAPLA_R8_AD3; a3 = _mm256_add_pd(a3, _mm256_add_pd(_mm256_loadu_pd(r_ + 12), _mm256_loadu_pd(s_ + 12)))
    #define HAPLA_R8_AD5 HAPLA_R8_AD4; a4 = _mm256_add_pd(a4, _mm256_add_pd(_mm256_loadu_pd(r_ + 16), _mm256_loadu_pd(s_ + 16)))
    #define HAPLA_R8_AD6 HAPLA_R8_AD5; a5 = _mm256_add_pd(a5, _mm256_add_pd(_mm256_loadu_pd(r_ + 20), _mm256_loadu_pd(s_ + 20)))
    #define HAPLA_R8_AD7 HAPLA_R8_AD6; a6 = _mm256_add_pd(a6, _mm256_add_pd(_mm256_loadu_pd(r_ + 24), _mm256_loadu_pd(s_ + 24)))
    #define HAPLA_R8_AD8 HAPLA_R8_AD7; a7 = _mm256_add_pd(a7, _mm256_add_pd(_mm256_loadu_pd(r_ + 28), _mm256_loadu_pd(s_ + 28)))

    #define HAPLA_R8_ST0 ((void)0)
    #define HAPLA_R8_ST1 _mm256_storeu_pd(qi + 0, a0)
    #define HAPLA_R8_ST2 HAPLA_R8_ST1; _mm256_storeu_pd(qi + 4, a1)
    #define HAPLA_R8_ST3 HAPLA_R8_ST2; _mm256_storeu_pd(qi + 8, a2)
    #define HAPLA_R8_ST4 HAPLA_R8_ST3; _mm256_storeu_pd(qi + 12, a3)
    #define HAPLA_R8_ST5 HAPLA_R8_ST4; _mm256_storeu_pd(qi + 16, a4)
    #define HAPLA_R8_ST6 HAPLA_R8_ST5; _mm256_storeu_pd(qi + 20, a5)
    #define HAPLA_R8_ST7 HAPLA_R8_ST6; _mm256_storeu_pd(qi + 24, a6)
    #define HAPLA_R8_ST8 HAPLA_R8_ST7; _mm256_storeu_pd(qi + 28, a7)

    #define HAPLA_R8_LOOP(K, NV, T_LD, T_AD, T_ST) do { \
        for (int64_t i = i0; i < i1; ++i) { \
            double * HAPLA_RESTRICT qi = Q + i * L + l0; \
            int64_t h = 2 * i; \
            HAPLA_R8_LD##NV; T_LD; \
            for (int t = 0; t < (K); ++t) { \
                const double *r_ = Aw[t] + (int64_t)zw[t][h] * L + l0; \
                const double *s_ = Aw[t] + (int64_t)zw[t][h + 1] * L + l0; \
                HAPLA_R8_AD##NV; T_AD; \
            } \
            HAPLA_R8_ST##NV; T_ST; \
        } \
    } while (0)

    #define HAPLA_R8_DISP(K, NV, OFF) do { \
        if (rem == 0) { \
            HAPLA_R8_LOOP(K, NV, (void)0, (void)0, (void)0); \
        } else if (rem == 2) { \
            HAPLA_R8_LOOP(K, NV, \
                __m128d ax = _mm_loadu_pd(qi + (OFF)), \
                ax = _mm_add_pd(ax, _mm_add_pd(_mm_loadu_pd(r_ + (OFF)), _mm_loadu_pd(s_ + (OFF)))), \
                _mm_storeu_pd(qi + (OFF), ax)); \
        } else if (rem == 1) { \
            HAPLA_R8_LOOP(K, NV, \
                double as_ = qi[OFF], \
                as_ += r_[OFF] + s_[OFF], \
                qi[OFF] = as_); \
        } else { \
            HAPLA_R8_LOOP(K, NV, \
                __m128d ax = _mm_loadu_pd(qi + (OFF)); double as_ = qi[(OFF) + 2], \
                ax = _mm_add_pd(ax, _mm_add_pd(_mm_loadu_pd(r_ + (OFF)), _mm_loadu_pd(s_ + (OFF)))); \
                as_ += r_[(OFF) + 2] + s_[(OFF) + 2], \
                _mm_storeu_pd(qi + (OFF), ax); qi[(OFF) + 2] = as_); \
        } \
    } while (0)

    #define HAPLA_R8_DISP0(K) do { \
        if (rem == 2) { \
            HAPLA_R8_LOOP(K, 0, \
                __m128d ax = _mm_loadu_pd(qi), \
                ax = _mm_add_pd(ax, _mm_add_pd(_mm_loadu_pd(r_), _mm_loadu_pd(s_))), \
                _mm_storeu_pd(qi, ax)); \
        } else if (rem == 1) { \
            HAPLA_R8_LOOP(K, 0, double as_ = qi[0], as_ += r_[0] + s_[0], qi[0] = as_); \
        } else if (rem == 3) { \
            HAPLA_R8_LOOP(K, 0, \
                __m128d ax = _mm_loadu_pd(qi); double as_ = qi[2], \
                ax = _mm_add_pd(ax, _mm_add_pd(_mm_loadu_pd(r_), _mm_loadu_pd(s_))); \
                as_ += r_[2] + s_[2], \
                _mm_storeu_pd(qi, ax); qi[2] = as_); \
        } \
    } while (0)

    HAPLA_TARGET_AVX2_FMA_INL
    static inline void hapla_right_grp_avx2(
        const double * const *Aw,
        const uint8_t * const *zw,
        int nw,
        double * HAPLA_RESTRICT Q,
        int64_t i0,
        int64_t i1,
        int64_t L
    ) {
        for (int64_t l0 = 0; l0 < L; l0 += 32) {
            int64_t n = (L - l0 > 32) ? 32 : (L - l0);
            int64_t nv = n >> 2, rem = n & 3;
            if (nw == 8) {
                switch (nv) {
                    case 8: HAPLA_R8_LOOP(8, 8, (void)0, (void)0, (void)0); break;
                    case 7: HAPLA_R8_DISP(8, 7, 28); break;
                    case 6: HAPLA_R8_DISP(8, 6, 24); break;
                    case 5: HAPLA_R8_DISP(8, 5, 20); break;
                    case 4: HAPLA_R8_DISP(8, 4, 16); break;
                    case 3: HAPLA_R8_DISP(8, 3, 12); break;
                    case 2: HAPLA_R8_DISP(8, 2, 8); break;
                    case 1: HAPLA_R8_DISP(8, 1, 4); break;
                    default: HAPLA_R8_DISP0(8); break;
                }
            } else {
                switch (nv) {
                    case 8: HAPLA_R8_LOOP(nw, 8, (void)0, (void)0, (void)0); break;
                    case 7: HAPLA_R8_DISP(nw, 7, 28); break;
                    case 6: HAPLA_R8_DISP(nw, 6, 24); break;
                    case 5: HAPLA_R8_DISP(nw, 5, 20); break;
                    case 4: HAPLA_R8_DISP(nw, 4, 16); break;
                    case 3: HAPLA_R8_DISP(nw, 3, 12); break;
                    case 2: HAPLA_R8_DISP(nw, 2, 8); break;
                    case 1: HAPLA_R8_DISP(nw, 1, 4); break;
                    default: HAPLA_R8_DISP0(nw); break;
                }
            }
        }
    }

    #undef HAPLA_R8_LD0
    #undef HAPLA_R8_LD1
    #undef HAPLA_R8_LD2
    #undef HAPLA_R8_LD3
    #undef HAPLA_R8_LD4
    #undef HAPLA_R8_LD5
    #undef HAPLA_R8_LD6
    #undef HAPLA_R8_LD7
    #undef HAPLA_R8_LD8
    #undef HAPLA_R8_AD0
    #undef HAPLA_R8_AD1
    #undef HAPLA_R8_AD2
    #undef HAPLA_R8_AD3
    #undef HAPLA_R8_AD4
    #undef HAPLA_R8_AD5
    #undef HAPLA_R8_AD6
    #undef HAPLA_R8_AD7
    #undef HAPLA_R8_AD8
    #undef HAPLA_R8_ST0
    #undef HAPLA_R8_ST1
    #undef HAPLA_R8_ST2
    #undef HAPLA_R8_ST3
    #undef HAPLA_R8_ST4
    #undef HAPLA_R8_ST5
    #undef HAPLA_R8_ST6
    #undef HAPLA_R8_ST7
    #undef HAPLA_R8_ST8
    #undef HAPLA_R8_LOOP
    #undef HAPLA_R8_DISP
    #undef HAPLA_R8_DISP0

    HAPLA_TARGET_AVX2_FMA
    static void hapla_right_tile_avx2(
        const uint8_t * HAPLA_RESTRICT Z,
        int64_t W,
        int64_t H,
        const int64_t * HAPLA_RESTRICT c,
        const double * HAPLA_RESTRICT A,
        double * HAPLA_RESTRICT Q,
        const int64_t * HAPLA_RESTRICT obs,
        const double * HAPLA_RESTRICT mean,
        int64_t i0,
        int64_t i1,
        int64_t N,
        int64_t L
    ) {
        int64_t twoN = 2 * N;
        const double *Aw[8];
        const uint8_t *zw[8];
        int64_t w = 0;
        while (w < W) {
            int cnt = 0;
            while (w < W && cnt < 8) {
                int64_t cw = c[w];
                if (c[w + 1] <= cw) { ++w; continue; }
                if (obs != NULL && obs[w] < twoN) break;
                Aw[cnt] = A + cw * L;
                zw[cnt] = Z + w * H;
                ++cnt;
                ++w;
            }
            if (cnt > 0) {
                hapla_right_grp_avx2(Aw, zw, cnt, Q, i0, i1, L);
            }
            if (w < W && obs != NULL && obs[w] < twoN) {
                int64_t cw = c[w];
                if (c[w + 1] > cw) {
                    const uint8_t * HAPLA_RESTRICT z = Z + w * H;
                    const double * HAPLA_RESTRICT mw = mean + w * L;
                    for (int64_t i = i0; i < i1; ++i) {
                        uint8_t r = z[2 * i], s = z[2 * i + 1];
                        double * HAPLA_RESTRICT qi = Q + i * L;
                        const double *ar = (r != 255) ? (A + (cw + r) * L) : mw;
                        const double *as_ = (s != 255) ? (A + (cw + s) * L) : mw;
                        int64_t l = 0;
                        for (; l + 4 <= L; l += 4) {
                            _mm256_storeu_pd(
                                qi + l,
                                _mm256_add_pd(
                                    _mm256_loadu_pd(qi + l),
                                    _mm256_add_pd(_mm256_loadu_pd(ar + l), _mm256_loadu_pd(as_ + l))
                                )
                            );
                        }
                        for (; l < L; ++l) qi[l] += ar[l] + as_[l];
                    }
                }
                ++w;
            }
        }
    }
    #endif

    #undef HAPLA_LEFT_COMPLETE_BODY
    #undef HAPLA_LEFT_INCOMPLETE_BODY
    #undef HAPLA_RIGHT_TILE_BODY

    #if HAPLA_NEON
    static void hapla_left_complete_4win_neon(
        const uint8_t * HAPLA_RESTRICT Z,
        int64_t w0,
        int64_t H,
        const int64_t * HAPLA_RESTRICT c,
        const double * HAPLA_RESTRICT p,
        const double * HAPLA_RESTRICT a,
        const double * HAPLA_RESTRICT Q,
        const double * HAPLA_RESTRICT sums,
        double * HAPLA_RESTRICT A,
        double * HAPLA_RESTRICT sw,
        int64_t N,
        int64_t L,
        int scale2
    ) {
        int64_t c0 = c[w0], c1 = c[w0 + 1], c2 = c[w0 + 2], c3 = c[w0 + 3], c4 = c[w0 + 4];
        const uint8_t * HAPLA_RESTRICT z0 = Z + (w0 + 0) * H;
        const uint8_t * HAPLA_RESTRICT z1 = Z + (w0 + 1) * H;
        const uint8_t * HAPLA_RESTRICT z2 = Z + (w0 + 2) * H;
        const uint8_t * HAPLA_RESTRICT z3 = Z + (w0 + 3) * H;
        double *A0 = A + c0 * L, *A1 = A + c1 * L, *A2 = A + c2 * L, *A3 = A + c3 * L;
        memset(A0, 0, (size_t)(c4 - c0) * (size_t)L * sizeof(double));
        for (int64_t l0 = 0; l0 < L; l0 += 8) {
            int64_t n = (L - l0 > 8) ? 8 : (L - l0);
            double *B0 = A0 + l0, *B1 = A1 + l0, *B2 = A2 + l0, *B3 = A3 + l0;
            if (n == 8) {
                for (int64_t i = 0; i < N; ++i) {
                    const double *qi = Q + i * L + l0;
                    float64x2_t q0 = vld1q_f64(qi + 0), q1 = vld1q_f64(qi + 2);
                    float64x2_t q2 = vld1q_f64(qi + 4), q3 = vld1q_f64(qi + 6);
                    #define HAPLA_SN_4(P) do { double *p_ = (P); \
                        vst1q_f64(p_ + 0, vaddq_f64(vld1q_f64(p_ + 0), q0)); \
                        vst1q_f64(p_ + 2, vaddq_f64(vld1q_f64(p_ + 2), q1)); \
                        vst1q_f64(p_ + 4, vaddq_f64(vld1q_f64(p_ + 4), q2)); \
                        vst1q_f64(p_ + 6, vaddq_f64(vld1q_f64(p_ + 6), q3)); \
                    } while (0)
                    HAPLA_SN_4(B0 + (int64_t)z0[2 * i] * L);
                    HAPLA_SN_4(B1 + (int64_t)z1[2 * i] * L);
                    HAPLA_SN_4(B2 + (int64_t)z2[2 * i] * L);
                    HAPLA_SN_4(B3 + (int64_t)z3[2 * i] * L);
                    HAPLA_SN_4(B0 + (int64_t)z0[2 * i + 1] * L);
                    HAPLA_SN_4(B1 + (int64_t)z1[2 * i + 1] * L);
                    HAPLA_SN_4(B2 + (int64_t)z2[2 * i + 1] * L);
                    HAPLA_SN_4(B3 + (int64_t)z3[2 * i + 1] * L);
                    #undef HAPLA_SN_4
                }
            } else {
                for (int64_t i = 0; i < N; ++i) {
                    const double *qi = Q + i * L + l0;
                    float64x2_t q0 = (n >= 2) ? vld1q_f64(qi + 0) : vdupq_n_f64(0.0);
                    float64x2_t q1 = (n >= 4) ? vld1q_f64(qi + 2) : vdupq_n_f64(0.0);
                    float64x2_t q2 = (n >= 6) ? vld1q_f64(qi + 4) : vdupq_n_f64(0.0);
                    double qs = (n & 1) ? qi[n - 1] : 0.0;
                    double *ptrs[8] = {
                        B0 + (int64_t)z0[2 * i] * L,     B1 + (int64_t)z1[2 * i] * L,
                        B2 + (int64_t)z2[2 * i] * L,     B3 + (int64_t)z3[2 * i] * L,
                        B0 + (int64_t)z0[2 * i + 1] * L, B1 + (int64_t)z1[2 * i + 1] * L,
                        B2 + (int64_t)z2[2 * i + 1] * L, B3 + (int64_t)z3[2 * i + 1] * L
                    };
                    for (int t = 0; t < 8; ++t) {
                        double *p_ = ptrs[t];
                        if (n >= 2) vst1q_f64(p_ + 0, vaddq_f64(vld1q_f64(p_ + 0), q0));
                        if (n >= 4) vst1q_f64(p_ + 2, vaddq_f64(vld1q_f64(p_ + 2), q1));
                        if (n >= 6) vst1q_f64(p_ + 4, vaddq_f64(vld1q_f64(p_ + 4), q2));
                        if (n & 1)  p_[n - 1] += qs;
                    }
                }
            }
        }
        if (!scale2) {
            for (int64_t k = c0; k < c4; ++k) {
                float64x2_t vpk = vdupq_n_f64(p[k]);
                float64x2_t vak = vdupq_n_f64(a[k]);
                double pk = p[k], ak = a[k];
                double * HAPLA_RESTRICT akp = A + k * L;
                int64_t l = 0;
                for (; l + 2 <= L; l += 2) {
                    float64x2_t vs = vld1q_f64(sums + l);
                    float64x2_t va = vld1q_f64(akp + l);
                    vst1q_f64(akp + l, vmulq_f64(vfmsq_f64(va, vpk, vaddq_f64(vs, vs)), vak));
                }
                for (; l < L; ++l) akp[l] = (akp[l] - pk * (2.0 * sums[l])) * ak;
            }
        } else {
            for (int64_t w = w0; w < w0 + 4; ++w) {
                double * HAPLA_RESTRICT swp = sw + w * L;
                memset(swp, 0, (size_t)L * sizeof(double));
                for (int64_t k = c[w]; k < c[w + 1]; ++k) {
                    float64x2_t vpk = vdupq_n_f64(p[k]);
                    float64x2_t vak = vdupq_n_f64(a[k]);
                    double pk = p[k], ak = a[k];
                    double * HAPLA_RESTRICT akp = A + k * L;
                    int64_t l = 0;
                    for (; l + 2 <= L; l += 2) {
                        float64x2_t vs = vld1q_f64(sums + l);
                        float64x2_t va = vld1q_f64(akp + l);
                        float64x2_t v = vmulq_f64(vmulq_f64(vfmsq_f64(va, vpk, vaddq_f64(vs, vs)), vak), vak);
                        vst1q_f64(akp + l, v);
                        vst1q_f64(swp + l, vfmaq_f64(vld1q_f64(swp + l), vpk, v));
                    }
                    for (; l < L; ++l) {
                        double v = ((akp[l] - pk * (2.0 * sums[l])) * ak) * ak;
                        akp[l] = v;
                        swp[l] += pk * v;
                    }
                }
            }
        }
    }

    static inline void hapla_right_grp_neon(
        const double * const *Aw,
        const uint8_t * const *zw,
        int nw,
        double * HAPLA_RESTRICT Q,
        int64_t i0,
        int64_t i1,
        int64_t L
    ) {
        for (int64_t l0 = 0; l0 < L; l0 += 8) {
            int64_t n = (L - l0 > 8) ? 8 : (L - l0);
            if (n == 8) {
                for (int64_t i = i0; i < i1; ++i) {
                    double * HAPLA_RESTRICT qi = Q + i * L + l0;
                    int64_t h = 2 * i;
                    float64x2_t a0 = vld1q_f64(qi + 0), a1 = vld1q_f64(qi + 2);
                    float64x2_t a2 = vld1q_f64(qi + 4), a3 = vld1q_f64(qi + 6);
                    for (int t = 0; t < nw; ++t) {
                        const double *r_ = Aw[t] + (int64_t)zw[t][h] * L + l0;
                        const double *s_ = Aw[t] + (int64_t)zw[t][h + 1] * L + l0;
                        a0 = vaddq_f64(a0, vaddq_f64(vld1q_f64(r_ + 0), vld1q_f64(s_ + 0)));
                        a1 = vaddq_f64(a1, vaddq_f64(vld1q_f64(r_ + 2), vld1q_f64(s_ + 2)));
                        a2 = vaddq_f64(a2, vaddq_f64(vld1q_f64(r_ + 4), vld1q_f64(s_ + 4)));
                        a3 = vaddq_f64(a3, vaddq_f64(vld1q_f64(r_ + 6), vld1q_f64(s_ + 6)));
                    }
                    vst1q_f64(qi + 0, a0); vst1q_f64(qi + 2, a1);
                    vst1q_f64(qi + 4, a2); vst1q_f64(qi + 6, a3);
                }
            } else {
                for (int64_t i = i0; i < i1; ++i) {
                    double * HAPLA_RESTRICT qi = Q + i * L + l0;
                    int64_t h = 2 * i;
                    float64x2_t a0 = (n >= 2) ? vld1q_f64(qi + 0) : vdupq_n_f64(0.0);
                    float64x2_t a1 = (n >= 4) ? vld1q_f64(qi + 2) : vdupq_n_f64(0.0);
                    float64x2_t a2 = (n >= 6) ? vld1q_f64(qi + 4) : vdupq_n_f64(0.0);
                    double as = (n & 1) ? qi[n - 1] : 0.0;
                    for (int t = 0; t < nw; ++t) {
                        const double *r_ = Aw[t] + (int64_t)zw[t][h] * L + l0;
                        const double *s_ = Aw[t] + (int64_t)zw[t][h + 1] * L + l0;
                        if (n >= 2) a0 = vaddq_f64(a0, vaddq_f64(vld1q_f64(r_ + 0), vld1q_f64(s_ + 0)));
                        if (n >= 4) a1 = vaddq_f64(a1, vaddq_f64(vld1q_f64(r_ + 2), vld1q_f64(s_ + 2)));
                        if (n >= 6) a2 = vaddq_f64(a2, vaddq_f64(vld1q_f64(r_ + 4), vld1q_f64(s_ + 4)));
                        if (n & 1)  as += r_[n - 1] + s_[n - 1];
                    }
                    if (n >= 2) vst1q_f64(qi + 0, a0);
                    if (n >= 4) vst1q_f64(qi + 2, a1);
                    if (n >= 6) vst1q_f64(qi + 4, a2);
                    if (n & 1)  qi[n - 1] = as;
                }
            }
        }
    }

    static void hapla_right_tile_neon(
        const uint8_t * HAPLA_RESTRICT Z,
        int64_t W,
        int64_t H,
        const int64_t * HAPLA_RESTRICT c,
        const double * HAPLA_RESTRICT A,
        double * HAPLA_RESTRICT Q,
        const int64_t * HAPLA_RESTRICT obs,
        const double * HAPLA_RESTRICT mean,
        int64_t i0,
        int64_t i1,
        int64_t N,
        int64_t L
    ) {
        int64_t twoN = 2 * N;
        const double *Aw[8];
        const uint8_t *zw[8];
        int64_t w = 0;
        while (w < W) {
            int cnt = 0;
            while (w < W && cnt < 8) {
                int64_t cw = c[w];
                if (c[w + 1] <= cw) { ++w; continue; }
                if (obs != NULL && obs[w] < twoN) break;
                Aw[cnt] = A + cw * L;
                zw[cnt] = Z + w * H;
                ++cnt;
                ++w;
            }
            if (cnt > 0) {
                hapla_right_grp_neon(Aw, zw, cnt, Q, i0, i1, L);
            }
            if (w < W && obs != NULL && obs[w] < twoN) {
                int64_t cw = c[w];
                if (c[w + 1] > cw) {
                    const uint8_t * HAPLA_RESTRICT z = Z + w * H;
                    const double * HAPLA_RESTRICT mw = mean + w * L;
                    for (int64_t i = i0; i < i1; ++i) {
                        uint8_t r = z[2 * i], s = z[2 * i + 1];
                        double * HAPLA_RESTRICT qi = Q + i * L;
                        const double *ar = (r != 255) ? (A + (cw + r) * L) : mw;
                        const double *as_ = (s != 255) ? (A + (cw + s) * L) : mw;
                        int64_t l = 0;
                        for (; l + 2 <= L; l += 2) {
                            vst1q_f64(qi + l, vaddq_f64(vld1q_f64(qi + l), vaddq_f64(vld1q_f64(ar + l), vld1q_f64(as_ + l))));
                        }
                        for (; l < L; ++l) qi[l] += ar[l] + as_[l];
                    }
                }
                ++w;
            }
        }
    }
    #endif

    static inline int hapla_check_z_win(
        const uint8_t * HAPLA_RESTRICT zw, int64_t H, int64_t K, int complete
    ) {
        if (H <= 0) return 0;
        if (complete) {
            uint8_t mx = 0;
            for (int64_t i = 0; i < H; ++i) {
                uint8_t v = zw[i];
                if (v > mx) mx = v;
            }
            return (int64_t)mx >= K;
        }
        for (int64_t i = 0; i < H; ++i) {
            uint8_t v = zw[i];
            if (v != 255 && (int64_t)v >= K) return 1;
        }
        return 0;
    }

    static inline void hapla_left_complete_win(
        const uint8_t * HAPLA_RESTRICT zw, int64_t cw0, int64_t cw1,
        const double * HAPLA_RESTRICT p, const double * HAPLA_RESTRICT a,
        const double * HAPLA_RESTRICT Q, const double * HAPLA_RESTRICT sums,
        double * HAPLA_RESTRICT A, double * HAPLA_RESTRICT sw,
        int64_t N, int64_t L, int scale2, int isa
    ) {
        (void)isa;
        #if HAPLA_AVX512
        if (isa >= 2) {
            hapla_left_complete_win_avx512(zw, cw0, cw1, p, a, Q, sums, A, sw, N, L, scale2);
            return;
        }
        #endif
        #if HAPLA_AVX2_FMA
        if (isa >= 1) {
            hapla_left_complete_win_avx2(zw, cw0, cw1, p, a, Q, sums, A, sw, N, L, scale2);
            return;
        }
        #endif
        hapla_left_complete_win_base(zw, cw0, cw1, p, a, Q, sums, A, sw, N, L, scale2);
    }

    static inline void hapla_left_complete_4win(
        const uint8_t * HAPLA_RESTRICT Z, int64_t w0, int64_t H,
        const int64_t * HAPLA_RESTRICT c, const double * HAPLA_RESTRICT p,
        const double * HAPLA_RESTRICT a, const double * HAPLA_RESTRICT Q,
        const double * HAPLA_RESTRICT sums, double * HAPLA_RESTRICT A,
        double * HAPLA_RESTRICT sw, int64_t N, int64_t L, int scale2, int isa
    ) {
        (void)isa;
        #if HAPLA_AVX512
        if (isa >= 2) {
            hapla_left_complete_4win_avx512(Z, w0, H, c, p, a, Q, sums, A, sw, N, L, scale2);
            return;
        }
        #endif
        #if HAPLA_AVX2_FMA
        if (isa >= 1) {
            hapla_left_complete_4win_avx2(Z, w0, H, c, p, a, Q, sums, A, sw, N, L, scale2);
            return;
        }
        #endif
        #if HAPLA_NEON
        hapla_left_complete_4win_neon(Z, w0, H, c, p, a, Q, sums, A, sw, N, L, scale2);
        return;
        #else
        for (int64_t w = w0; w < w0 + 4; ++w) {
            hapla_left_complete_win_base(
                Z + w * H, c[w], c[w + 1], p, a, Q, sums, A,
                scale2 ? sw + w * L : NULL, N, L, scale2
            );
        }
        #endif
    }

    static inline void hapla_left_incomplete_win(
        const uint8_t * HAPLA_RESTRICT zw, int64_t cw0, int64_t cw1, int64_t obs_w,
        const double * HAPLA_RESTRICT p, const double * HAPLA_RESTRICT a,
        const double * HAPLA_RESTRICT Q, const double * HAPLA_RESTRICT sums,
        double * HAPLA_RESTRICT A, double * HAPLA_RESTRICT work,
        double * HAPLA_RESTRICT sw, int64_t N, int64_t L, int scale2, int isa
    ) {
        (void)isa;
        #if HAPLA_AVX512
        if (isa >= 2) {
            hapla_left_incomplete_win_avx512(
                zw, cw0, cw1, obs_w, p, a, Q, sums, A, work, sw, N, L, scale2
            );
            return;
        }
        #endif
        #if HAPLA_AVX2_FMA
        if (isa >= 1) {
            hapla_left_incomplete_win_avx2(
                zw, cw0, cw1, obs_w, p, a, Q, sums, A, work, sw, N, L, scale2
            );
            return;
        }
        #endif
        hapla_left_incomplete_win_base(
            zw, cw0, cw1, obs_w, p, a, Q, sums, A, work, sw, N, L, scale2
        );
    }

    static inline void hapla_right_tile(
        const uint8_t * HAPLA_RESTRICT Z, int64_t W, int64_t H,
        const int64_t * HAPLA_RESTRICT c, const double * HAPLA_RESTRICT A,
        double * HAPLA_RESTRICT Q, const int64_t * HAPLA_RESTRICT obs,
        const double * HAPLA_RESTRICT mean, int64_t i0, int64_t i1,
        int64_t N, int64_t L, int isa
    ) {
        (void)isa;
        #if HAPLA_AVX512
        if (isa >= 2) {
            hapla_right_tile_avx512(Z, W, H, c, A, Q, obs, mean, i0, i1, N, L);
            return;
        }
        #endif
        #if HAPLA_AVX2_FMA
        if (isa >= 1) {
            hapla_right_tile_avx2(Z, W, H, c, A, Q, obs, mean, i0, i1, N, L);
            return;
        }
        #endif
        #if HAPLA_NEON
        hapla_right_tile_neon(Z, W, H, c, A, Q, obs, mean, i0, i1, N, L);
        return;
        #else
        hapla_right_tile_base(Z, W, H, c, A, Q, obs, mean, i0, i1, N, L);
        #endif
    }

    #if HAPLA_AVX512
    HAPLA_TARGET_AVX512_INL
    static inline uint32_t hapla_hsum_epu8_avx512(__m512i v) {
        __m512i sad = _mm512_sad_epu8(v, _mm512_setzero_si512());
        __m256i s256 = _mm256_add_epi64(
            _mm512_castsi512_si256(sad), _mm512_extracti64x4_epi64(sad, 1));
        __m128i s128 = _mm_add_epi64(
            _mm256_castsi256_si128(s256), _mm256_extracti128_si256(s256, 1));
        return (uint32_t)_mm_cvtsi128_si32(_mm_add_epi64(s128, _mm_unpackhi_epi64(s128, s128)));
    }

    HAPLA_TARGET_AVX512
    static void hapla_ibs_complete_rows_avx512(
        const uint8_t * HAPLA_RESTRICT H,
        int64_t B,
        double * HAPLA_RESTRICT G,
        int64_t i0,
        int64_t i1
    ) {
        const int64_t stride = 2 * B;
        const int64_t Bv = B & ~((int64_t)63);
        const int64_t rem = B - Bv;
        const __mmask64 tm = rem ? ((UINT64_C(1) << (unsigned)rem) - UINT64_C(1)) : 0;
        const uint8_t * HAPLA_RESTRICT r0 = H + i0 * stride;
        const uint8_t * HAPLA_RESTRICT s0 = r0 + B;
        double * HAPLA_RESTRICT G0 = G + i0 * (i0 + 1) / 2;
        const __m512i vone = _mm512_set1_epi8(1);

        if (i1 >= 0) {
            const uint8_t * HAPLA_RESTRICT r1 = H + i1 * stride;
            const uint8_t * HAPLA_RESTRICT s1 = r1 + B;
            double * HAPLA_RESTRICT G1 = G + i1 * (i1 + 1) / 2;
            int64_t j = 0;

            for (; j + 3 <= i0; j += 4) {
                const uint8_t *a0 = H + (j + 0) * stride, *b0 = a0 + B;
                const uint8_t *a1 = H + (j + 1) * stride, *b1 = a1 + B;
                const uint8_t *a2 = H + (j + 2) * stride, *b2 = a2 + B;
                const uint8_t *a3 = H + (j + 3) * stride, *b3 = a3 + B;
                __m512i c00 = _mm512_setzero_si512(), c01 = _mm512_setzero_si512();
                __m512i c02 = _mm512_setzero_si512(), c03 = _mm512_setzero_si512();
                __m512i c10 = _mm512_setzero_si512(), c11 = _mm512_setzero_si512();
                __m512i c12 = _mm512_setzero_si512(), c13 = _mm512_setzero_si512();
                for (int64_t w = 0; w < Bv; w += 64) {
                    __m512i vr0 = _mm512_loadu_si512((const void *)(r0 + w));
                    __m512i vs0 = _mm512_loadu_si512((const void *)(s0 + w));
                    __m512i vr1 = _mm512_loadu_si512((const void *)(r1 + w));
                    __m512i vs1 = _mm512_loadu_si512((const void *)(s1 + w));
                    __m512i va, vb;
                    #define HAPLA_IBS512_PAIR(C0, C1, AP, BP) \
                        va = _mm512_loadu_si512((const void *)((AP) + w)); \
                        vb = _mm512_loadu_si512((const void *)((BP) + w)); \
                        C0 = _mm512_mask_add_epi8(C0, _mm512_cmpeq_epu8_mask(vr0, va), C0, vone); \
                        C0 = _mm512_mask_add_epi8(C0, _mm512_cmpeq_epu8_mask(vr0, vb), C0, vone); \
                        C0 = _mm512_mask_add_epi8(C0, _mm512_cmpeq_epu8_mask(vs0, va), C0, vone); \
                        C0 = _mm512_mask_add_epi8(C0, _mm512_cmpeq_epu8_mask(vs0, vb), C0, vone); \
                        C1 = _mm512_mask_add_epi8(C1, _mm512_cmpeq_epu8_mask(vr1, va), C1, vone); \
                        C1 = _mm512_mask_add_epi8(C1, _mm512_cmpeq_epu8_mask(vr1, vb), C1, vone); \
                        C1 = _mm512_mask_add_epi8(C1, _mm512_cmpeq_epu8_mask(vs1, va), C1, vone); \
                        C1 = _mm512_mask_add_epi8(C1, _mm512_cmpeq_epu8_mask(vs1, vb), C1, vone)
                    HAPLA_IBS512_PAIR(c00, c10, a0, b0);
                    HAPLA_IBS512_PAIR(c01, c11, a1, b1);
                    HAPLA_IBS512_PAIR(c02, c12, a2, b2);
                    HAPLA_IBS512_PAIR(c03, c13, a3, b3);
                    #undef HAPLA_IBS512_PAIR
                }
                if (tm) {
                    __m512i vr0 = _mm512_maskz_loadu_epi8(tm, r0 + Bv);
                    __m512i vs0 = _mm512_maskz_loadu_epi8(tm, s0 + Bv);
                    __m512i vr1 = _mm512_maskz_loadu_epi8(tm, r1 + Bv);
                    __m512i vs1 = _mm512_maskz_loadu_epi8(tm, s1 + Bv);
                    __m512i va, vb;
                    #define HAPLA_IBS512_PAIR_T(C0, C1, AP, BP) \
                        va = _mm512_maskz_loadu_epi8(tm, (AP) + Bv); \
                        vb = _mm512_maskz_loadu_epi8(tm, (BP) + Bv); \
                        C0 = _mm512_mask_add_epi8(C0, _mm512_mask_cmpeq_epu8_mask(tm, vr0, va), C0, vone); \
                        C0 = _mm512_mask_add_epi8(C0, _mm512_mask_cmpeq_epu8_mask(tm, vr0, vb), C0, vone); \
                        C0 = _mm512_mask_add_epi8(C0, _mm512_mask_cmpeq_epu8_mask(tm, vs0, va), C0, vone); \
                        C0 = _mm512_mask_add_epi8(C0, _mm512_mask_cmpeq_epu8_mask(tm, vs0, vb), C0, vone); \
                        C1 = _mm512_mask_add_epi8(C1, _mm512_mask_cmpeq_epu8_mask(tm, vr1, va), C1, vone); \
                        C1 = _mm512_mask_add_epi8(C1, _mm512_mask_cmpeq_epu8_mask(tm, vr1, vb), C1, vone); \
                        C1 = _mm512_mask_add_epi8(C1, _mm512_mask_cmpeq_epu8_mask(tm, vs1, va), C1, vone); \
                        C1 = _mm512_mask_add_epi8(C1, _mm512_mask_cmpeq_epu8_mask(tm, vs1, vb), C1, vone)
                    HAPLA_IBS512_PAIR_T(c00, c10, a0, b0);
                    HAPLA_IBS512_PAIR_T(c01, c11, a1, b1);
                    HAPLA_IBS512_PAIR_T(c02, c12, a2, b2);
                    HAPLA_IBS512_PAIR_T(c03, c13, a3, b3);
                    #undef HAPLA_IBS512_PAIR_T
                }
                G0[j + 0] += (double)hapla_hsum_epu8_avx512(c00);
                G0[j + 1] += (double)hapla_hsum_epu8_avx512(c01);
                G0[j + 2] += (double)hapla_hsum_epu8_avx512(c02);
                G0[j + 3] += (double)hapla_hsum_epu8_avx512(c03);
                G1[j + 0] += (double)hapla_hsum_epu8_avx512(c10);
                G1[j + 1] += (double)hapla_hsum_epu8_avx512(c11);
                G1[j + 2] += (double)hapla_hsum_epu8_avx512(c12);
                G1[j + 3] += (double)hapla_hsum_epu8_avx512(c13);
            }
            for (; j <= i0; ++j) {
                const uint8_t *a0 = H + j * stride, *b0 = a0 + B;
                __m512i c00 = _mm512_setzero_si512(), c10 = _mm512_setzero_si512();
                for (int64_t w = 0; w < Bv; w += 64) {
                    __m512i va = _mm512_loadu_si512((const void *)(a0 + w));
                    __m512i vb = _mm512_loadu_si512((const void *)(b0 + w));
                    __m512i vr0 = _mm512_loadu_si512((const void *)(r0 + w));
                    __m512i vs0 = _mm512_loadu_si512((const void *)(s0 + w));
                    __m512i vr1 = _mm512_loadu_si512((const void *)(r1 + w));
                    __m512i vs1 = _mm512_loadu_si512((const void *)(s1 + w));
                    c00 = _mm512_mask_add_epi8(c00, _mm512_cmpeq_epu8_mask(vr0, va), c00, vone);
                    c00 = _mm512_mask_add_epi8(c00, _mm512_cmpeq_epu8_mask(vr0, vb), c00, vone);
                    c00 = _mm512_mask_add_epi8(c00, _mm512_cmpeq_epu8_mask(vs0, va), c00, vone);
                    c00 = _mm512_mask_add_epi8(c00, _mm512_cmpeq_epu8_mask(vs0, vb), c00, vone);
                    c10 = _mm512_mask_add_epi8(c10, _mm512_cmpeq_epu8_mask(vr1, va), c10, vone);
                    c10 = _mm512_mask_add_epi8(c10, _mm512_cmpeq_epu8_mask(vr1, vb), c10, vone);
                    c10 = _mm512_mask_add_epi8(c10, _mm512_cmpeq_epu8_mask(vs1, va), c10, vone);
                    c10 = _mm512_mask_add_epi8(c10, _mm512_cmpeq_epu8_mask(vs1, vb), c10, vone);
                }
                if (tm) {
                    __m512i va = _mm512_maskz_loadu_epi8(tm, a0 + Bv);
                    __m512i vb = _mm512_maskz_loadu_epi8(tm, b0 + Bv);
                    __m512i vr0 = _mm512_maskz_loadu_epi8(tm, r0 + Bv);
                    __m512i vs0 = _mm512_maskz_loadu_epi8(tm, s0 + Bv);
                    __m512i vr1 = _mm512_maskz_loadu_epi8(tm, r1 + Bv);
                    __m512i vs1 = _mm512_maskz_loadu_epi8(tm, s1 + Bv);
                    c00 = _mm512_mask_add_epi8(c00, _mm512_mask_cmpeq_epu8_mask(tm, vr0, va), c00, vone);
                    c00 = _mm512_mask_add_epi8(c00, _mm512_mask_cmpeq_epu8_mask(tm, vr0, vb), c00, vone);
                    c00 = _mm512_mask_add_epi8(c00, _mm512_mask_cmpeq_epu8_mask(tm, vs0, va), c00, vone);
                    c00 = _mm512_mask_add_epi8(c00, _mm512_mask_cmpeq_epu8_mask(tm, vs0, vb), c00, vone);
                    c10 = _mm512_mask_add_epi8(c10, _mm512_mask_cmpeq_epu8_mask(tm, vr1, va), c10, vone);
                    c10 = _mm512_mask_add_epi8(c10, _mm512_mask_cmpeq_epu8_mask(tm, vr1, vb), c10, vone);
                    c10 = _mm512_mask_add_epi8(c10, _mm512_mask_cmpeq_epu8_mask(tm, vs1, va), c10, vone);
                    c10 = _mm512_mask_add_epi8(c10, _mm512_mask_cmpeq_epu8_mask(tm, vs1, vb), c10, vone);
                }
                G0[j] += (double)hapla_hsum_epu8_avx512(c00);
                G1[j] += (double)hapla_hsum_epu8_avx512(c10);
            }
            {
                __m512i cd = _mm512_setzero_si512();
                for (int64_t w = 0; w < Bv; w += 64) {
                    __m512i vr1 = _mm512_loadu_si512((const void *)(r1 + w));
                    __m512i vs1 = _mm512_loadu_si512((const void *)(s1 + w));
                    cd = _mm512_mask_add_epi8(cd, _mm512_cmpeq_epu8_mask(vr1, vs1), cd, vone);
                }
                if (tm) {
                    __m512i vr1 = _mm512_maskz_loadu_epi8(tm, r1 + Bv);
                    __m512i vs1 = _mm512_maskz_loadu_epi8(tm, s1 + Bv);
                    cd = _mm512_mask_add_epi8(cd, _mm512_mask_cmpeq_epu8_mask(tm, vr1, vs1), cd, vone);
                }
                G1[i1] += (double)(2 * B + 2 * (int64_t)hapla_hsum_epu8_avx512(cd));
            }
        } else {
            for (int64_t j = 0; j <= i0; ++j) {
                const uint8_t *a0 = H + j * stride, *b0 = a0 + B;
                __m512i c00 = _mm512_setzero_si512();
                for (int64_t w = 0; w < Bv; w += 64) {
                    __m512i vr0 = _mm512_loadu_si512((const void *)(r0 + w));
                    __m512i vs0 = _mm512_loadu_si512((const void *)(s0 + w));
                    __m512i va = _mm512_loadu_si512((const void *)(a0 + w));
                    __m512i vb = _mm512_loadu_si512((const void *)(b0 + w));
                    c00 = _mm512_mask_add_epi8(c00, _mm512_cmpeq_epu8_mask(vr0, va), c00, vone);
                    c00 = _mm512_mask_add_epi8(c00, _mm512_cmpeq_epu8_mask(vr0, vb), c00, vone);
                    c00 = _mm512_mask_add_epi8(c00, _mm512_cmpeq_epu8_mask(vs0, va), c00, vone);
                    c00 = _mm512_mask_add_epi8(c00, _mm512_cmpeq_epu8_mask(vs0, vb), c00, vone);
                }
                if (tm) {
                    __m512i vr0 = _mm512_maskz_loadu_epi8(tm, r0 + Bv);
                    __m512i vs0 = _mm512_maskz_loadu_epi8(tm, s0 + Bv);
                    __m512i va = _mm512_maskz_loadu_epi8(tm, a0 + Bv);
                    __m512i vb = _mm512_maskz_loadu_epi8(tm, b0 + Bv);
                    c00 = _mm512_mask_add_epi8(c00, _mm512_mask_cmpeq_epu8_mask(tm, vr0, va), c00, vone);
                    c00 = _mm512_mask_add_epi8(c00, _mm512_mask_cmpeq_epu8_mask(tm, vr0, vb), c00, vone);
                    c00 = _mm512_mask_add_epi8(c00, _mm512_mask_cmpeq_epu8_mask(tm, vs0, va), c00, vone);
                    c00 = _mm512_mask_add_epi8(c00, _mm512_mask_cmpeq_epu8_mask(tm, vs0, vb), c00, vone);
                }
                G0[j] += (double)hapla_hsum_epu8_avx512(c00);
            }
        }
    }

    HAPLA_TARGET_AVX512
    static void hapla_ibs_incomplete_row_avx512(
        const uint8_t * HAPLA_RESTRICT H,
        const double * HAPLA_RESTRICT nf,
        const double * HAPLA_RESTRICT mf,
        const double * HAPLA_RESTRICT qf,
        int64_t B,
        double * HAPLA_RESTRICT G,
        int64_t i
    ) {
        const int64_t stride = 2 * B;
        const int64_t Bv = B & ~((int64_t)63);
        const int64_t rem = B - Bv;
        const __mmask64 tm = rem ? ((UINT64_C(1) << (unsigned)rem) - UINT64_C(1)) : 0;
        const uint8_t * HAPLA_RESTRICT r0 = H + i * stride;
        const uint8_t * HAPLA_RESTRICT s0 = r0 + B;
        const double * HAPLA_RESTRICT ni = nf + i * B;
        const double * HAPLA_RESTRICT mi = mf + i * B;
        double * HAPLA_RESTRICT Gi = G + i * (i + 1) / 2;
        const __m512i v255 = _mm512_set1_epi8((char)255);
        const __m512i vone = _mm512_set1_epi8(1);

        for (int64_t j = 0; j <= i; ++j) {
            const uint8_t * HAPLA_RESTRICT a0 = H + j * stride;
            const uint8_t * HAPLA_RESTRICT b0 = a0 + B;
            const double * HAPLA_RESTRICT nj = nf + j * B;
            const double * HAPLA_RESTRICT qj = qf + j * B;
            __m512i acc = _mm512_setzero_si512();
            for (int64_t w = 0; w < Bv; w += 64) {
                __m512i vr = _mm512_loadu_si512((const void *)(r0 + w));
                __m512i vs = _mm512_loadu_si512((const void *)(s0 + w));
                __mmask64 mr = _mm512_cmpneq_epu8_mask(vr, v255);
                __mmask64 ms = _mm512_cmpneq_epu8_mask(vs, v255);
                __m512i va = _mm512_loadu_si512((const void *)(a0 + w));
                __m512i vb = _mm512_loadu_si512((const void *)(b0 + w));
                acc = _mm512_mask_add_epi8(acc, _mm512_mask_cmpeq_epu8_mask(mr, vr, va), acc, vone);
                acc = _mm512_mask_add_epi8(acc, _mm512_mask_cmpeq_epu8_mask(mr, vr, vb), acc, vone);
                acc = _mm512_mask_add_epi8(acc, _mm512_mask_cmpeq_epu8_mask(ms, vs, va), acc, vone);
                acc = _mm512_mask_add_epi8(acc, _mm512_mask_cmpeq_epu8_mask(ms, vs, vb), acc, vone);
            }
            if (tm) {
                __m512i vr = _mm512_maskz_loadu_epi8(tm, r0 + Bv);
                __m512i vs = _mm512_maskz_loadu_epi8(tm, s0 + Bv);
                __mmask64 mr = _mm512_mask_cmpneq_epu8_mask(tm, vr, v255);
                __mmask64 ms = _mm512_mask_cmpneq_epu8_mask(tm, vs, v255);
                __m512i va = _mm512_maskz_loadu_epi8(tm, a0 + Bv);
                __m512i vb = _mm512_maskz_loadu_epi8(tm, b0 + Bv);
                acc = _mm512_mask_add_epi8(acc, _mm512_mask_cmpeq_epu8_mask(mr, vr, va), acc, vone);
                acc = _mm512_mask_add_epi8(acc, _mm512_mask_cmpeq_epu8_mask(mr, vr, vb), acc, vone);
                acc = _mm512_mask_add_epi8(acc, _mm512_mask_cmpeq_epu8_mask(ms, vs, va), acc, vone);
                acc = _mm512_mask_add_epi8(acc, _mm512_mask_cmpeq_epu8_mask(ms, vs, vb), acc, vone);
            }
            uint32_t ibs = hapla_hsum_epu8_avx512(acc);
            __m512d vp = _mm512_setzero_pd(), vn = _mm512_setzero_pd();
            int64_t k = 0;
            for (; k + 8 <= B; k += 8) {
                vp = _mm512_fmadd_pd(_mm512_loadu_pd(ni + k), _mm512_loadu_pd(qj + k), vp);
                vn = _mm512_fmadd_pd(_mm512_loadu_pd(mi + k), _mm512_loadu_pd(nj + k), vn);
            }
            __m512d vc = _mm512_sub_pd(vp, vn);
            __m256d s256 = _mm256_add_pd(_mm512_castpd512_pd256(vc), _mm512_extractf64x4_pd(vc, 1));
            __m128d s128 = _mm_add_pd(_mm256_castpd256_pd128(s256), _mm256_extractf128_pd(s256, 1));
            double corr = _mm_cvtsd_f64(_mm_add_sd(s128, _mm_unpackhi_pd(s128, s128)));
            for (; k < B; ++k) corr += ni[k] * qj[k] - mi[k] * nj[k];
            Gi[j] += (double)ibs + corr;
        }
    }
    #endif

    #if HAPLA_AVX2_FMA
    HAPLA_TARGET_AVX2_INL
    static inline uint32_t hapla_hsum_epu8_avx2(__m256i v) {
        __m256i sad = _mm256_sad_epu8(v, _mm256_setzero_si256());
        __m128i lo = _mm256_castsi256_si128(sad);
        __m128i hi = _mm256_extracti128_si256(sad, 1);
        __m128i sum = _mm_add_epi64(lo, hi);
        __m128i shuf = _mm_unpackhi_epi64(sum, sum);
        return (uint32_t)_mm_cvtsi128_si32(_mm_add_epi64(sum, shuf));
    }
    #endif
    #if HAPLA_SSE2
    static inline uint32_t hapla_hsum_epu8_sse2(__m128i v) {
        __m128i sad = _mm_sad_epu8(v, _mm_setzero_si128());
        __m128i hi = _mm_unpackhi_epi64(sad, sad);
        return (uint32_t)_mm_cvtsi128_si32(_mm_add_epi64(sad, hi));
    }
    #endif

    #if HAPLA_AVX2_FMA
    // Runtime-dispatched spill-free 2x2 AVX2 byte-IBS for row pair (i0, i1) or single row i0
    HAPLA_TARGET_AVX2
    static void hapla_ibs_complete_rows_avx2(
        const uint8_t * HAPLA_RESTRICT H,
        int64_t B,
        double * HAPLA_RESTRICT G,
        int64_t i0,
        int64_t i1
    ) {
        const int64_t stride = 2 * B;
        const int64_t Bv = B & ~((int64_t)31);
        const uint8_t * HAPLA_RESTRICT r0 = H + i0 * stride;
        const uint8_t * HAPLA_RESTRICT s0 = r0 + B;
        double * HAPLA_RESTRICT G0 = G + i0 * (i0 + 1) / 2;

        if (i1 >= 0) {
            const uint8_t * HAPLA_RESTRICT r1 = H + i1 * stride;
            const uint8_t * HAPLA_RESTRICT s1 = r1 + B;
            double * HAPLA_RESTRICT G1 = G + i1 * (i1 + 1) / 2;
            int64_t j = 0;

            for (; j + 1 <= i0; j += 2) {
                const uint8_t *a0 = H + (j + 0) * stride, *b0 = a0 + B;
                const uint8_t *a1 = H + (j + 1) * stride, *b1 = a1 + B;
                __m256i c00 = _mm256_setzero_si256(), c01 = _mm256_setzero_si256();
                __m256i c10 = _mm256_setzero_si256(), c11 = _mm256_setzero_si256();
                for (int64_t w = 0; w < Bv; w += 32) {
                    __m256i vr0 = _mm256_loadu_si256((const __m256i *)(r0 + w));
                    __m256i vs0 = _mm256_loadu_si256((const __m256i *)(s0 + w));
                    __m256i vr1 = _mm256_loadu_si256((const __m256i *)(r1 + w));
                    __m256i vs1 = _mm256_loadu_si256((const __m256i *)(s1 + w));

                    __m256i va = _mm256_loadu_si256((const __m256i *)(a0 + w));
                    __m256i vb = _mm256_loadu_si256((const __m256i *)(b0 + w));
                    c00 = _mm256_sub_epi8(c00, _mm256_cmpeq_epi8(vr0, va));
                    c00 = _mm256_sub_epi8(c00, _mm256_cmpeq_epi8(vr0, vb));
                    c00 = _mm256_sub_epi8(c00, _mm256_cmpeq_epi8(vs0, va));
                    c00 = _mm256_sub_epi8(c00, _mm256_cmpeq_epi8(vs0, vb));
                    c10 = _mm256_sub_epi8(c10, _mm256_cmpeq_epi8(vr1, va));
                    c10 = _mm256_sub_epi8(c10, _mm256_cmpeq_epi8(vr1, vb));
                    c10 = _mm256_sub_epi8(c10, _mm256_cmpeq_epi8(vs1, va));
                    c10 = _mm256_sub_epi8(c10, _mm256_cmpeq_epi8(vs1, vb));

                    va = _mm256_loadu_si256((const __m256i *)(a1 + w));
                    vb = _mm256_loadu_si256((const __m256i *)(b1 + w));
                    c01 = _mm256_sub_epi8(c01, _mm256_cmpeq_epi8(vr0, va));
                    c01 = _mm256_sub_epi8(c01, _mm256_cmpeq_epi8(vr0, vb));
                    c01 = _mm256_sub_epi8(c01, _mm256_cmpeq_epi8(vs0, va));
                    c01 = _mm256_sub_epi8(c01, _mm256_cmpeq_epi8(vs0, vb));
                    c11 = _mm256_sub_epi8(c11, _mm256_cmpeq_epi8(vr1, va));
                    c11 = _mm256_sub_epi8(c11, _mm256_cmpeq_epi8(vr1, vb));
                    c11 = _mm256_sub_epi8(c11, _mm256_cmpeq_epi8(vs1, va));
                    c11 = _mm256_sub_epi8(c11, _mm256_cmpeq_epi8(vs1, vb));
                }
                uint32_t s00 = hapla_hsum_epu8_avx2(c00), s01 = hapla_hsum_epu8_avx2(c01);
                uint32_t s10 = hapla_hsum_epu8_avx2(c10), s11 = hapla_hsum_epu8_avx2(c11);
                for (int64_t w = Bv; w < B; ++w) {
                    uint8_t xr0 = r0[w], xs0 = s0[w], xr1 = r1[w], xs1 = s1[w];
                    uint8_t xa = a0[w], xb = b0[w];
                    s00 += (xr0 == xa) + (xr0 == xb) + (xs0 == xa) + (xs0 == xb);
                    s10 += (xr1 == xa) + (xr1 == xb) + (xs1 == xa) + (xs1 == xb);
                    xa = a1[w]; xb = b1[w];
                    s01 += (xr0 == xa) + (xr0 == xb) + (xs0 == xa) + (xs0 == xb);
                    s11 += (xr1 == xa) + (xr1 == xb) + (xs1 == xa) + (xs1 == xb);
                }
                G0[j + 0] += (double)s00; G0[j + 1] += (double)s01;
                G1[j + 0] += (double)s10; G1[j + 1] += (double)s11;
            }
            for (; j <= i0; ++j) {
                const uint8_t *a0 = H + j * stride, *b0 = a0 + B;
                __m256i c00 = _mm256_setzero_si256(), c10 = _mm256_setzero_si256();
                for (int64_t w = 0; w < Bv; w += 32) {
                    __m256i va = _mm256_loadu_si256((const __m256i *)(a0 + w));
                    __m256i vb = _mm256_loadu_si256((const __m256i *)(b0 + w));
                    __m256i vr0 = _mm256_loadu_si256((const __m256i *)(r0 + w));
                    __m256i vs0 = _mm256_loadu_si256((const __m256i *)(s0 + w));
                    __m256i vr1 = _mm256_loadu_si256((const __m256i *)(r1 + w));
                    __m256i vs1 = _mm256_loadu_si256((const __m256i *)(s1 + w));
                    c00 = _mm256_sub_epi8(c00, _mm256_cmpeq_epi8(vr0, va));
                    c00 = _mm256_sub_epi8(c00, _mm256_cmpeq_epi8(vr0, vb));
                    c00 = _mm256_sub_epi8(c00, _mm256_cmpeq_epi8(vs0, va));
                    c00 = _mm256_sub_epi8(c00, _mm256_cmpeq_epi8(vs0, vb));
                    c10 = _mm256_sub_epi8(c10, _mm256_cmpeq_epi8(vr1, va));
                    c10 = _mm256_sub_epi8(c10, _mm256_cmpeq_epi8(vr1, vb));
                    c10 = _mm256_sub_epi8(c10, _mm256_cmpeq_epi8(vs1, va));
                    c10 = _mm256_sub_epi8(c10, _mm256_cmpeq_epi8(vs1, vb));
                }
                uint32_t s00 = hapla_hsum_epu8_avx2(c00), s10 = hapla_hsum_epu8_avx2(c10);
                for (int64_t w = Bv; w < B; ++w) {
                    uint8_t xa = a0[w], xb = b0[w];
                    s00 += (r0[w] == xa) + (r0[w] == xb) + (s0[w] == xa) + (s0[w] == xb);
                    s10 += (r1[w] == xa) + (r1[w] == xb) + (s1[w] == xa) + (s1[w] == xb);
                }
                G0[j] += (double)s00;
                G1[j] += (double)s10;
            }
            {
                __m256i cd = _mm256_setzero_si256();
                for (int64_t w = 0; w < Bv; w += 32) {
                    cd = _mm256_sub_epi8(cd, _mm256_cmpeq_epi8(
                        _mm256_loadu_si256((const __m256i *)(r1 + w)),
                        _mm256_loadu_si256((const __m256i *)(s1 + w))));
                }
                uint32_t sd = hapla_hsum_epu8_avx2(cd);
                for (int64_t w = Bv; w < B; ++w) sd += (r1[w] == s1[w]);
                G1[i1] += (double)(2 * B + 2 * (int64_t)sd);
            }
        } else {
            for (int64_t j = 0; j <= i0; ++j) {
                const uint8_t *a0 = H + j * stride, *b0 = a0 + B;
                __m256i c00 = _mm256_setzero_si256();
                for (int64_t w = 0; w < Bv; w += 32) {
                    __m256i vr0 = _mm256_loadu_si256((const __m256i *)(r0 + w));
                    __m256i vs0 = _mm256_loadu_si256((const __m256i *)(s0 + w));
                    __m256i va = _mm256_loadu_si256((const __m256i *)(a0 + w));
                    __m256i vb = _mm256_loadu_si256((const __m256i *)(b0 + w));
                    c00 = _mm256_sub_epi8(c00, _mm256_cmpeq_epi8(vr0, va));
                    c00 = _mm256_sub_epi8(c00, _mm256_cmpeq_epi8(vr0, vb));
                    c00 = _mm256_sub_epi8(c00, _mm256_cmpeq_epi8(vs0, va));
                    c00 = _mm256_sub_epi8(c00, _mm256_cmpeq_epi8(vs0, vb));
                }
                uint32_t s00 = hapla_hsum_epu8_avx2(c00);
                for (int64_t w = Bv; w < B; ++w) {
                    s00 += (r0[w] == a0[w]) + (r0[w] == b0[w]) + (s0[w] == a0[w]) + (s0[w] == b0[w]);
                }
                G0[j] += (double)s00;
            }
        }
    }

    HAPLA_TARGET_AVX2_FMA
    static void hapla_ibs_incomplete_row_avx2(
        const uint8_t * HAPLA_RESTRICT H,
        const double * HAPLA_RESTRICT nf,
        const double * HAPLA_RESTRICT mf,
        const double * HAPLA_RESTRICT qf,
        int64_t B,
        double * HAPLA_RESTRICT G,
        int64_t i
    ) {
        const int64_t stride = 2 * B;
        const int64_t Bv = B & ~((int64_t)31);
        const uint8_t * HAPLA_RESTRICT r0 = H + i * stride;
        const uint8_t * HAPLA_RESTRICT s0 = r0 + B;
        const double * HAPLA_RESTRICT ni = nf + i * B;
        const double * HAPLA_RESTRICT mi = mf + i * B;
        double * HAPLA_RESTRICT Gi = G + i * (i + 1) / 2;
        const __m256i v255 = _mm256_set1_epi8((char)255);

        for (int64_t j = 0; j <= i; ++j) {
            const uint8_t * HAPLA_RESTRICT a0 = H + j * stride;
            const uint8_t * HAPLA_RESTRICT b0 = a0 + B;
            const double * HAPLA_RESTRICT nj = nf + j * B;
            const double * HAPLA_RESTRICT qj = qf + j * B;
            __m256i acc = _mm256_setzero_si256();
            int64_t w = 0;
            for (; w < Bv; w += 32) {
                __m256i vr = _mm256_loadu_si256((const __m256i *)(r0 + w));
                __m256i vs = _mm256_loadu_si256((const __m256i *)(s0 + w));
                __m256i mr = _mm256_cmpeq_epi8(vr, v255);
                __m256i ms = _mm256_cmpeq_epi8(vs, v255);
                __m256i va = _mm256_loadu_si256((const __m256i *)(a0 + w));
                __m256i vb = _mm256_loadu_si256((const __m256i *)(b0 + w));
                acc = _mm256_sub_epi8(acc, _mm256_andnot_si256(mr, _mm256_cmpeq_epi8(vr, va)));
                acc = _mm256_sub_epi8(acc, _mm256_andnot_si256(mr, _mm256_cmpeq_epi8(vr, vb)));
                acc = _mm256_sub_epi8(acc, _mm256_andnot_si256(ms, _mm256_cmpeq_epi8(vs, va)));
                acc = _mm256_sub_epi8(acc, _mm256_andnot_si256(ms, _mm256_cmpeq_epi8(vs, vb)));
            }
            uint32_t ibs = hapla_hsum_epu8_avx2(acc);
            for (; w < B; ++w) {
                uint8_t xr = r0[w], xs = s0[w], xa = a0[w], xb = b0[w];
                if (xr != 255) ibs += (xr == xa) + (xr == xb);
                if (xs != 255) ibs += (xs == xa) + (xs == xb);
            }
            __m256d vp = _mm256_setzero_pd(), vn = _mm256_setzero_pd();
            int64_t k = 0;
            for (; k + 4 <= B; k += 4) {
                vp = _mm256_fmadd_pd(_mm256_loadu_pd(ni + k), _mm256_loadu_pd(qj + k), vp);
                vn = _mm256_fmadd_pd(_mm256_loadu_pd(mi + k), _mm256_loadu_pd(nj + k), vn);
            }
            __m256d vc = _mm256_sub_pd(vp, vn);
            __m128d lo = _mm256_castpd256_pd128(vc);
            __m128d hi = _mm256_extractf128_pd(vc, 1);
            __m128d s2 = _mm_add_pd(lo, hi);
            double corr = _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
            for (; k < B; ++k) corr += ni[k] * qj[k] - mi[k] * nj[k];
            Gi[j] += (double)ibs + corr;
        }
    }
    #endif

    // Accumulate exact integer IBS for row pair (i0, i1) or single row i0 over B <= 2048 windows
    static inline void hapla_ibs_complete_rows(
        const uint8_t * HAPLA_RESTRICT H,
        int64_t B,
        double * HAPLA_RESTRICT G,
        int64_t i0,
        int64_t i1,
        int isa
    ) {
        (void)isa;
        #if HAPLA_AVX512
        if (isa >= 2) {
            hapla_ibs_complete_rows_avx512(H, B, G, i0, i1);
            return;
        }
        #endif
        #if HAPLA_AVX2_FMA
        if (isa >= 1) {
            hapla_ibs_complete_rows_avx2(H, B, G, i0, i1);
            return;
        }
        #endif
        const int64_t stride = 2 * B;
        const uint8_t * HAPLA_RESTRICT r0 = H + i0 * stride;
        const uint8_t * HAPLA_RESTRICT s0 = r0 + B;
        double * HAPLA_RESTRICT G0 = G + i0 * (i0 + 1) / 2;

        if (i1 >= 0) {
            const uint8_t * HAPLA_RESTRICT r1 = H + i1 * stride;
            const uint8_t * HAPLA_RESTRICT s1 = r1 + B;
            double * HAPLA_RESTRICT G1 = G + i1 * (i1 + 1) / 2;
            int64_t j = 0;

            #if HAPLA_NEON
            const int64_t Bv = B & ~((int64_t)15);
            for (; j + 3 <= i0; j += 4) {
                const uint8_t *a0 = H + (j + 0) * stride, *b0 = a0 + B;
                const uint8_t *a1 = H + (j + 1) * stride, *b1 = a1 + B;
                const uint8_t *a2 = H + (j + 2) * stride, *b2 = a2 + B;
                const uint8_t *a3 = H + (j + 3) * stride, *b3 = a3 + B;
                uint8x16_t c00 = vdupq_n_u8(0), c01 = vdupq_n_u8(0);
                uint8x16_t c02 = vdupq_n_u8(0), c03 = vdupq_n_u8(0);
                uint8x16_t c10 = vdupq_n_u8(0), c11 = vdupq_n_u8(0);
                uint8x16_t c12 = vdupq_n_u8(0), c13 = vdupq_n_u8(0);
                for (int64_t w = 0; w < Bv; w += 16) {
                    uint8x16_t vr0 = vld1q_u8(r0 + w), vs0 = vld1q_u8(s0 + w);
                    uint8x16_t vr1 = vld1q_u8(r1 + w), vs1 = vld1q_u8(s1 + w);

                    uint8x16_t va = vld1q_u8(a0 + w), vb = vld1q_u8(b0 + w);
                    c00 = vsubq_u8(c00, vceqq_u8(vr0, va)); c00 = vsubq_u8(c00, vceqq_u8(vr0, vb));
                    c00 = vsubq_u8(c00, vceqq_u8(vs0, va)); c00 = vsubq_u8(c00, vceqq_u8(vs0, vb));
                    c10 = vsubq_u8(c10, vceqq_u8(vr1, va)); c10 = vsubq_u8(c10, vceqq_u8(vr1, vb));
                    c10 = vsubq_u8(c10, vceqq_u8(vs1, va)); c10 = vsubq_u8(c10, vceqq_u8(vs1, vb));

                    va = vld1q_u8(a1 + w); vb = vld1q_u8(b1 + w);
                    c01 = vsubq_u8(c01, vceqq_u8(vr0, va)); c01 = vsubq_u8(c01, vceqq_u8(vr0, vb));
                    c01 = vsubq_u8(c01, vceqq_u8(vs0, va)); c01 = vsubq_u8(c01, vceqq_u8(vs0, vb));
                    c11 = vsubq_u8(c11, vceqq_u8(vr1, va)); c11 = vsubq_u8(c11, vceqq_u8(vr1, vb));
                    c11 = vsubq_u8(c11, vceqq_u8(vs1, va)); c11 = vsubq_u8(c11, vceqq_u8(vs1, vb));

                    va = vld1q_u8(a2 + w); vb = vld1q_u8(b2 + w);
                    c02 = vsubq_u8(c02, vceqq_u8(vr0, va)); c02 = vsubq_u8(c02, vceqq_u8(vr0, vb));
                    c02 = vsubq_u8(c02, vceqq_u8(vs0, va)); c02 = vsubq_u8(c02, vceqq_u8(vs0, vb));
                    c12 = vsubq_u8(c12, vceqq_u8(vr1, va)); c12 = vsubq_u8(c12, vceqq_u8(vr1, vb));
                    c12 = vsubq_u8(c12, vceqq_u8(vs1, va)); c12 = vsubq_u8(c12, vceqq_u8(vs1, vb));

                    va = vld1q_u8(a3 + w); vb = vld1q_u8(b3 + w);
                    c03 = vsubq_u8(c03, vceqq_u8(vr0, va)); c03 = vsubq_u8(c03, vceqq_u8(vr0, vb));
                    c03 = vsubq_u8(c03, vceqq_u8(vs0, va)); c03 = vsubq_u8(c03, vceqq_u8(vs0, vb));
                    c13 = vsubq_u8(c13, vceqq_u8(vr1, va)); c13 = vsubq_u8(c13, vceqq_u8(vr1, vb));
                    c13 = vsubq_u8(c13, vceqq_u8(vs1, va)); c13 = vsubq_u8(c13, vceqq_u8(vs1, vb));
                }
                uint32_t s00 = vaddlvq_u8(c00), s01 = vaddlvq_u8(c01);
                uint32_t s02 = vaddlvq_u8(c02), s03 = vaddlvq_u8(c03);
                uint32_t s10 = vaddlvq_u8(c10), s11 = vaddlvq_u8(c11);
                uint32_t s12 = vaddlvq_u8(c12), s13 = vaddlvq_u8(c13);
                for (int64_t w = Bv; w < B; ++w) {
                    uint8_t xr0 = r0[w], xs0 = s0[w], xr1 = r1[w], xs1 = s1[w];
                    uint8_t xa = a0[w], xb = b0[w];
                    s00 += (xr0 == xa) + (xr0 == xb) + (xs0 == xa) + (xs0 == xb);
                    s10 += (xr1 == xa) + (xr1 == xb) + (xs1 == xa) + (xs1 == xb);
                    xa = a1[w]; xb = b1[w];
                    s01 += (xr0 == xa) + (xr0 == xb) + (xs0 == xa) + (xs0 == xb);
                    s11 += (xr1 == xa) + (xr1 == xb) + (xs1 == xa) + (xs1 == xb);
                    xa = a2[w]; xb = b2[w];
                    s02 += (xr0 == xa) + (xr0 == xb) + (xs0 == xa) + (xs0 == xb);
                    s12 += (xr1 == xa) + (xr1 == xb) + (xs1 == xa) + (xs1 == xb);
                    xa = a3[w]; xb = b3[w];
                    s03 += (xr0 == xa) + (xr0 == xb) + (xs0 == xa) + (xs0 == xb);
                    s13 += (xr1 == xa) + (xr1 == xb) + (xs1 == xa) + (xs1 == xb);
                }
                G0[j + 0] += (double)s00; G0[j + 1] += (double)s01;
                G0[j + 2] += (double)s02; G0[j + 3] += (double)s03;
                G1[j + 0] += (double)s10; G1[j + 1] += (double)s11;
                G1[j + 2] += (double)s12; G1[j + 3] += (double)s13;
            }
            for (; j <= i0; ++j) {
                const uint8_t *a0 = H + j * stride, *b0 = a0 + B;
                uint8x16_t c00 = vdupq_n_u8(0), c10 = vdupq_n_u8(0);
                for (int64_t w = 0; w < Bv; w += 16) {
                    uint8x16_t va = vld1q_u8(a0 + w), vb = vld1q_u8(b0 + w);
                    uint8x16_t vr0 = vld1q_u8(r0 + w), vs0 = vld1q_u8(s0 + w);
                    uint8x16_t vr1 = vld1q_u8(r1 + w), vs1 = vld1q_u8(s1 + w);
                    c00 = vsubq_u8(c00, vceqq_u8(vr0, va)); c00 = vsubq_u8(c00, vceqq_u8(vr0, vb));
                    c00 = vsubq_u8(c00, vceqq_u8(vs0, va)); c00 = vsubq_u8(c00, vceqq_u8(vs0, vb));
                    c10 = vsubq_u8(c10, vceqq_u8(vr1, va)); c10 = vsubq_u8(c10, vceqq_u8(vr1, vb));
                    c10 = vsubq_u8(c10, vceqq_u8(vs1, va)); c10 = vsubq_u8(c10, vceqq_u8(vs1, vb));
                }
                uint32_t s00 = vaddlvq_u8(c00), s10 = vaddlvq_u8(c10);
                for (int64_t w = Bv; w < B; ++w) {
                    uint8_t xa = a0[w], xb = b0[w];
                    s00 += (r0[w] == xa) + (r0[w] == xb) + (s0[w] == xa) + (s0[w] == xb);
                    s10 += (r1[w] == xa) + (r1[w] == xb) + (s1[w] == xa) + (s1[w] == xb);
                }
                G0[j] += (double)s00;
                G1[j] += (double)s10;
            }
            {
                uint8x16_t cd = vdupq_n_u8(0);
                for (int64_t w = 0; w < Bv; w += 16) {
                    cd = vsubq_u8(cd, vceqq_u8(vld1q_u8(r1 + w), vld1q_u8(s1 + w)));
                }
                uint32_t sd = vaddlvq_u8(cd);
                for (int64_t w = Bv; w < B; ++w) sd += (r1[w] == s1[w]);
                G1[i1] += (double)(2 * B + 2 * (int64_t)sd);
            }
            #elif HAPLA_SSE2
            const int64_t Bv = B & ~((int64_t)15);
            for (; j + 1 <= i0; j += 2) {
                const uint8_t *a0 = H + (j + 0) * stride, *b0 = a0 + B;
                const uint8_t *a1 = H + (j + 1) * stride, *b1 = a1 + B;
                __m128i c00 = _mm_setzero_si128(), c01 = _mm_setzero_si128();
                __m128i c10 = _mm_setzero_si128(), c11 = _mm_setzero_si128();
                for (int64_t w = 0; w < Bv; w += 16) {
                    __m128i vr0 = _mm_loadu_si128((const __m128i *)(r0 + w));
                    __m128i vs0 = _mm_loadu_si128((const __m128i *)(s0 + w));
                    __m128i vr1 = _mm_loadu_si128((const __m128i *)(r1 + w));
                    __m128i vs1 = _mm_loadu_si128((const __m128i *)(s1 + w));

                    __m128i va = _mm_loadu_si128((const __m128i *)(a0 + w));
                    __m128i vb = _mm_loadu_si128((const __m128i *)(b0 + w));
                    c00 = _mm_sub_epi8(c00, _mm_cmpeq_epi8(vr0, va));
                    c00 = _mm_sub_epi8(c00, _mm_cmpeq_epi8(vr0, vb));
                    c00 = _mm_sub_epi8(c00, _mm_cmpeq_epi8(vs0, va));
                    c00 = _mm_sub_epi8(c00, _mm_cmpeq_epi8(vs0, vb));
                    c10 = _mm_sub_epi8(c10, _mm_cmpeq_epi8(vr1, va));
                    c10 = _mm_sub_epi8(c10, _mm_cmpeq_epi8(vr1, vb));
                    c10 = _mm_sub_epi8(c10, _mm_cmpeq_epi8(vs1, va));
                    c10 = _mm_sub_epi8(c10, _mm_cmpeq_epi8(vs1, vb));

                    va = _mm_loadu_si128((const __m128i *)(a1 + w));
                    vb = _mm_loadu_si128((const __m128i *)(b1 + w));
                    c01 = _mm_sub_epi8(c01, _mm_cmpeq_epi8(vr0, va));
                    c01 = _mm_sub_epi8(c01, _mm_cmpeq_epi8(vr0, vb));
                    c01 = _mm_sub_epi8(c01, _mm_cmpeq_epi8(vs0, va));
                    c01 = _mm_sub_epi8(c01, _mm_cmpeq_epi8(vs0, vb));
                    c11 = _mm_sub_epi8(c11, _mm_cmpeq_epi8(vr1, va));
                    c11 = _mm_sub_epi8(c11, _mm_cmpeq_epi8(vr1, vb));
                    c11 = _mm_sub_epi8(c11, _mm_cmpeq_epi8(vs1, va));
                    c11 = _mm_sub_epi8(c11, _mm_cmpeq_epi8(vs1, vb));
                }
                uint32_t s00 = hapla_hsum_epu8_sse2(c00), s01 = hapla_hsum_epu8_sse2(c01);
                uint32_t s10 = hapla_hsum_epu8_sse2(c10), s11 = hapla_hsum_epu8_sse2(c11);
                for (int64_t w = Bv; w < B; ++w) {
                    uint8_t xr0 = r0[w], xs0 = s0[w], xr1 = r1[w], xs1 = s1[w];
                    uint8_t xa = a0[w], xb = b0[w];
                    s00 += (xr0 == xa) + (xr0 == xb) + (xs0 == xa) + (xs0 == xb);
                    s10 += (xr1 == xa) + (xr1 == xb) + (xs1 == xa) + (xs1 == xb);
                    xa = a1[w]; xb = b1[w];
                    s01 += (xr0 == xa) + (xr0 == xb) + (xs0 == xa) + (xs0 == xb);
                    s11 += (xr1 == xa) + (xr1 == xb) + (xs1 == xa) + (xs1 == xb);
                }
                G0[j + 0] += (double)s00; G0[j + 1] += (double)s01;
                G1[j + 0] += (double)s10; G1[j + 1] += (double)s11;
            }
            for (; j <= i0; ++j) {
                const uint8_t *a0 = H + j * stride, *b0 = a0 + B;
                __m128i c00 = _mm_setzero_si128(), c10 = _mm_setzero_si128();
                for (int64_t w = 0; w < Bv; w += 16) {
                    __m128i va = _mm_loadu_si128((const __m128i *)(a0 + w));
                    __m128i vb = _mm_loadu_si128((const __m128i *)(b0 + w));
                    __m128i vr0 = _mm_loadu_si128((const __m128i *)(r0 + w));
                    __m128i vs0 = _mm_loadu_si128((const __m128i *)(s0 + w));
                    __m128i vr1 = _mm_loadu_si128((const __m128i *)(r1 + w));
                    __m128i vs1 = _mm_loadu_si128((const __m128i *)(s1 + w));
                    c00 = _mm_sub_epi8(c00, _mm_cmpeq_epi8(vr0, va));
                    c00 = _mm_sub_epi8(c00, _mm_cmpeq_epi8(vr0, vb));
                    c00 = _mm_sub_epi8(c00, _mm_cmpeq_epi8(vs0, va));
                    c00 = _mm_sub_epi8(c00, _mm_cmpeq_epi8(vs0, vb));
                    c10 = _mm_sub_epi8(c10, _mm_cmpeq_epi8(vr1, va));
                    c10 = _mm_sub_epi8(c10, _mm_cmpeq_epi8(vr1, vb));
                    c10 = _mm_sub_epi8(c10, _mm_cmpeq_epi8(vs1, va));
                    c10 = _mm_sub_epi8(c10, _mm_cmpeq_epi8(vs1, vb));
                }
                uint32_t s00 = hapla_hsum_epu8_sse2(c00), s10 = hapla_hsum_epu8_sse2(c10);
                for (int64_t w = Bv; w < B; ++w) {
                    uint8_t xa = a0[w], xb = b0[w];
                    s00 += (r0[w] == xa) + (r0[w] == xb) + (s0[w] == xa) + (s0[w] == xb);
                    s10 += (r1[w] == xa) + (r1[w] == xb) + (s1[w] == xa) + (s1[w] == xb);
                }
                G0[j] += (double)s00;
                G1[j] += (double)s10;
            }
            {
                __m128i cd = _mm_setzero_si128();
                for (int64_t w = 0; w < Bv; w += 16) {
                    cd = _mm_sub_epi8(cd, _mm_cmpeq_epi8(
                        _mm_loadu_si128((const __m128i *)(r1 + w)),
                        _mm_loadu_si128((const __m128i *)(s1 + w))));
                }
                uint32_t sd = hapla_hsum_epu8_sse2(cd);
                for (int64_t w = Bv; w < B; ++w) sd += (r1[w] == s1[w]);
                G1[i1] += (double)(2 * B + 2 * (int64_t)sd);
            }
            #else
            for (; j <= i0; ++j) {
                const uint8_t *a0 = H + j * stride, *b0 = a0 + B;
                uint32_t s00 = 0, s10 = 0;
                for (int64_t w = 0; w < B; ++w) {
                    uint8_t xa = a0[w], xb = b0[w];
                    s00 += (r0[w] == xa) + (r0[w] == xb) + (s0[w] == xa) + (s0[w] == xb);
                    s10 += (r1[w] == xa) + (r1[w] == xb) + (s1[w] == xa) + (s1[w] == xb);
                }
                G0[j] += (double)s00;
                G1[j] += (double)s10;
            }
            {
                uint32_t sd = 0;
                for (int64_t w = 0; w < B; ++w) sd += (r1[w] == s1[w]);
                G1[i1] += (double)(2 * B + 2 * (int64_t)sd);
            }
            #endif
        } else {
            for (int64_t j = 0; j <= i0; ++j) {
                const uint8_t *a0 = H + j * stride, *b0 = a0 + B;
                uint32_t s00 = 0;
                int64_t w = 0;
                #if HAPLA_NEON
                const int64_t Bv = B & ~((int64_t)15);
                uint8x16_t c00 = vdupq_n_u8(0);
                for (; w < Bv; w += 16) {
                    uint8x16_t vr0 = vld1q_u8(r0 + w), vs0 = vld1q_u8(s0 + w);
                    uint8x16_t va = vld1q_u8(a0 + w), vb = vld1q_u8(b0 + w);
                    c00 = vsubq_u8(c00, vceqq_u8(vr0, va)); c00 = vsubq_u8(c00, vceqq_u8(vr0, vb));
                    c00 = vsubq_u8(c00, vceqq_u8(vs0, va)); c00 = vsubq_u8(c00, vceqq_u8(vs0, vb));
                }
                s00 = vaddlvq_u8(c00);
                #elif HAPLA_SSE2
                const int64_t Bv = B & ~((int64_t)15);
                __m128i c00 = _mm_setzero_si128();
                for (; w < Bv; w += 16) {
                    __m128i vr0 = _mm_loadu_si128((const __m128i *)(r0 + w));
                    __m128i vs0 = _mm_loadu_si128((const __m128i *)(s0 + w));
                    __m128i va = _mm_loadu_si128((const __m128i *)(a0 + w));
                    __m128i vb = _mm_loadu_si128((const __m128i *)(b0 + w));
                    c00 = _mm_sub_epi8(c00, _mm_cmpeq_epi8(vr0, va));
                    c00 = _mm_sub_epi8(c00, _mm_cmpeq_epi8(vr0, vb));
                    c00 = _mm_sub_epi8(c00, _mm_cmpeq_epi8(vs0, va));
                    c00 = _mm_sub_epi8(c00, _mm_cmpeq_epi8(vs0, vb));
                }
                s00 = hapla_hsum_epu8_sse2(c00);
                #endif
                for (; w < B; ++w) {
                    uint8_t xa = a0[w], xb = b0[w];
                    s00 += (r0[w] == xa) + (r0[w] == xb) + (s0[w] == xa) + (s0[w] == xb);
                }
                G0[j] += (double)s00;
            }
        }
    }

    // Masked SIMD IBS and float64 missingness correction for row i over B <= 256 incomplete windows
    static inline void hapla_ibs_incomplete_row(
        const uint8_t * HAPLA_RESTRICT H,
        const double * HAPLA_RESTRICT nf,
        const double * HAPLA_RESTRICT mf,
        const double * HAPLA_RESTRICT qf,
        int64_t B,
        double * HAPLA_RESTRICT G,
        int64_t i,
        int isa
    ) {
        (void)isa;
        #if HAPLA_AVX512
        if (isa >= 2) {
            hapla_ibs_incomplete_row_avx512(H, nf, mf, qf, B, G, i);
            return;
        }
        #endif
        #if HAPLA_AVX2_FMA
        if (isa >= 1) {
            hapla_ibs_incomplete_row_avx2(H, nf, mf, qf, B, G, i);
            return;
        }
        #endif
        const int64_t stride = 2 * B;
        const uint8_t * HAPLA_RESTRICT r0 = H + i * stride;
        const uint8_t * HAPLA_RESTRICT s0 = r0 + B;
        const double * HAPLA_RESTRICT ni = nf + i * B;
        const double * HAPLA_RESTRICT mi = mf + i * B;
        double * HAPLA_RESTRICT Gi = G + i * (i + 1) / 2;

        #if HAPLA_NEON
        const uint8x16_t v255 = vdupq_n_u8(255);
        const int64_t Bv = B & ~((int64_t)15);
        #elif HAPLA_SSE2
        const __m128i v255 = _mm_set1_epi8((char)255);
        const int64_t Bv = B & ~((int64_t)15);
        #endif

        for (int64_t j = 0; j <= i; ++j) {
            const uint8_t * HAPLA_RESTRICT a0 = H + j * stride;
            const uint8_t * HAPLA_RESTRICT b0 = a0 + B;
            const double * HAPLA_RESTRICT nj = nf + j * B;
            const double * HAPLA_RESTRICT qj = qf + j * B;
            uint32_t ibs = 0;
            int64_t w = 0;
            #if HAPLA_NEON
            uint8x16_t acc = vdupq_n_u8(0);
            for (; w < Bv; w += 16) {
                uint8x16_t vr = vld1q_u8(r0 + w), vs = vld1q_u8(s0 + w);
                uint8x16_t mr = vceqq_u8(vr, v255), ms = vceqq_u8(vs, v255);
                uint8x16_t va = vld1q_u8(a0 + w), vb = vld1q_u8(b0 + w);
                acc = vsubq_u8(acc, vbicq_u8(vceqq_u8(vr, va), mr));
                acc = vsubq_u8(acc, vbicq_u8(vceqq_u8(vr, vb), mr));
                acc = vsubq_u8(acc, vbicq_u8(vceqq_u8(vs, va), ms));
                acc = vsubq_u8(acc, vbicq_u8(vceqq_u8(vs, vb), ms));
            }
            ibs = vaddlvq_u8(acc);
            #elif HAPLA_SSE2
            __m128i acc = _mm_setzero_si128();
            for (; w < Bv; w += 16) {
                __m128i vr = _mm_loadu_si128((const __m128i *)(r0 + w));
                __m128i vs = _mm_loadu_si128((const __m128i *)(s0 + w));
                __m128i mr = _mm_cmpeq_epi8(vr, v255);
                __m128i ms = _mm_cmpeq_epi8(vs, v255);
                __m128i va = _mm_loadu_si128((const __m128i *)(a0 + w));
                __m128i vb = _mm_loadu_si128((const __m128i *)(b0 + w));
                acc = _mm_sub_epi8(acc, _mm_andnot_si128(mr, _mm_cmpeq_epi8(vr, va)));
                acc = _mm_sub_epi8(acc, _mm_andnot_si128(mr, _mm_cmpeq_epi8(vr, vb)));
                acc = _mm_sub_epi8(acc, _mm_andnot_si128(ms, _mm_cmpeq_epi8(vs, va)));
                acc = _mm_sub_epi8(acc, _mm_andnot_si128(ms, _mm_cmpeq_epi8(vs, vb)));
            }
            ibs = hapla_hsum_epu8_sse2(acc);
            #endif
            for (; w < B; ++w) {
                uint8_t xr = r0[w], xs = s0[w], xa = a0[w], xb = b0[w];
                if (xr != 255) ibs += (xr == xa) + (xr == xb);
                if (xs != 255) ibs += (xs == xa) + (xs == xb);
            }
            #if HAPLA_NEON
            float64x2_t vp = vdupq_n_f64(0.0), vn = vdupq_n_f64(0.0);
            int64_t k = 0;
            for (; k + 2 <= B; k += 2) {
                vp = vfmaq_f64(vp, vld1q_f64(ni + k), vld1q_f64(qj + k));
                vn = vfmaq_f64(vn, vld1q_f64(mi + k), vld1q_f64(nj + k));
            }
            double corr = vaddvq_f64(vp) - vaddvq_f64(vn);
            for (; k < B; ++k) corr += ni[k] * qj[k] - mi[k] * nj[k];
            #else
            double corr = 0.0;
            for (int64_t k = 0; k < B; ++k) {
                corr += ni[k] * qj[k] - mi[k] * nj[k];
            }
            #endif
            Gi[j] += (double)ibs + corr;
        }
    }

    static const double HAPLA_P10[23] = {
        1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10,
        1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22
    };

    static inline double hapla_scale10(double v, int shift) {
        if (shift >= 0 && shift <= 22) return v * HAPLA_P10[shift];
        if (shift < 0 && -shift <= 22) return v / HAPLA_P10[-shift];
        return v * pow(10.0, (double)shift);
    }

    static inline int hapla_snprintf_g10(char *dst, size_t cap, double v) {
        int n = snprintf(dst, cap, "%.10g", v);
        if (n <= 0 || (size_t)n >= cap) return n;
        char *dot = (char *)memchr(dst, '.', (size_t)n);
        if (dot == NULL) return n;
        char *exp = (char *)memchr(dot, 'e', (size_t)(dst + n - dot));
        if (exp == NULL) exp = (char *)memchr(dot, 'E', (size_t)(dst + n - dot));
        char *end = (exp != NULL) ? exp : (dst + n);
        char *trim = end;
        while (trim > dot && trim[-1] == '0') trim--;
        if (trim > dst && trim[-1] == '.') trim--;
        if (trim < end) {
            size_t tail = (size_t)(dst + n - end);
            if (tail > 0) memmove(trim, end, tail);
            n -= (int)(end - trim);
            dst[n] = '\0';
        }
        return n;
    }

    static const char HAPLA_DIGITS2[201] =
        "0001020304050607080910111213141516171819"
        "2021222324252627282930313233343536373839"
        "4041424344454647484950515253545556575859"
        "6061626364656667686970717273747576777879"
        "8081828384858687888990919293949596979899";

    static inline int hapla_fmt_g10_one(char *dst, size_t cap, double v) {
        if (cap < 24) return -1;
        if (isnan(v)) {
            memcpy(dst, "nan", 3);
            return 3;
        }
        if (!isfinite(v)) {
            return snprintf(dst, cap, "%.10g", v);
        }
        char *p = dst;
        if (signbit(v)) {
            *p++ = '-';
            v = -v;
        }
        if (v == 0.0) {
            *p++ = '0';
            return (int)(p - dst);
        }
        if (v < 1e-290 || v > 1e290) {
            return hapla_snprintf_g10(dst, cap, (p > dst) ? -v : v);
        }
        uint64_t bits;
        memcpy(&bits, &v, sizeof(bits));
        int b = (int)((bits >> 52) & 0x7FFU) - 1023;
        int e = (b >= 0) ? ((b * 1233) >> 12) : -(((-b) * 1233 + 4095) >> 12);
        double scaled = hapla_scale10(v, 9 - e);

        while (scaled < 1e9) {
            e--;
            scaled = hapla_scale10(v, 9 - e);
        }
        while (scaled >= 1e10) {
            e++;
            scaled = hapla_scale10(v, 9 - e);
        }

        double fl = floor(scaled);
        double frac = scaled - fl;
        if (fabs(frac - 0.5) < 1e-3) {
            return hapla_snprintf_g10(dst, cap, (p > dst) ? -v : v);
        }
        uint64_t m = (uint64_t)(frac > 0.5 ? fl + 1.0 : fl);
        if (m < 1000000000ULL || m > 10000000000ULL) {
            return hapla_snprintf_g10(dst, cap, (p > dst) ? -v : v);
        }
        if (m == 10000000000ULL) {
            m = 1000000000ULL;
            e++;
        }
        char dig[10];
        uint32_t hi = (uint32_t)(m / 100000000ULL);
        uint32_t lo = (uint32_t)(m - (uint64_t)hi * 100000000ULL);
        uint32_t da = lo / 10000U;
        uint32_t db = lo - da * 10000U;
        uint32_t a1 = da / 100U, a2 = da - a1 * 100U;
        uint32_t b1 = db / 100U, b2 = db - b1 * 100U;
        memcpy(dig + 0, HAPLA_DIGITS2 + 2 * hi, 2);
        memcpy(dig + 2, HAPLA_DIGITS2 + 2 * a1, 2);
        memcpy(dig + 4, HAPLA_DIGITS2 + 2 * a2, 2);
        memcpy(dig + 6, HAPLA_DIGITS2 + 2 * b1, 2);
        memcpy(dig + 8, HAPLA_DIGITS2 + 2 * b2, 2);
        int len = 10;
        while (len > 1 && dig[len - 1] == '0') len--;

        if (e >= -4 && e < 10) {
            if (e < 0) {
                *p++ = '0';
                *p++ = '.';
                for (int z = -1; z > e; --z) *p++ = '0';
                memcpy(p, dig, (size_t)len);
                p += len;
            } else if (e + 1 >= len) {
                memcpy(p, dig, (size_t)len);
                p += len;
                for (int z = len; z <= e; ++z) *p++ = '0';
            } else {
                int int_d = e + 1;
                memcpy(p, dig, (size_t)int_d);
                p += int_d;
                *p++ = '.';
                memcpy(p, dig + int_d, (size_t)(len - int_d));
                p += (len - int_d);
            }
        } else {
            *p++ = dig[0];
            if (len > 1) {
                *p++ = '.';
                memcpy(p, dig + 1, (size_t)(len - 1));
                p += (len - 1);
            }
            *p++ = 'e';
            int ae = e;
            if (ae < 0) { *p++ = '-'; ae = -ae; } else { *p++ = '+'; }
            if (ae >= 100) {
                *p++ = (char)('0' + ae / 100);
                ae %= 100;
            }
            memcpy(p, HAPLA_DIGITS2 + 2 * ae, 2);
            p += 2;
        }
        return (int)(p - dst);
    }

    static inline int64_t hapla_format_row_g10(
        const double * HAPLA_RESTRICT row,
        int64_t cols,
        char * HAPLA_RESTRICT dst,
        size_t cap,
        char sep
    ) {
        size_t pos = 0;
        for (int64_t c = 0; c < cols; ++c) {
            if (c > 0) dst[pos++] = sep;
            int n = hapla_fmt_g10_one(dst + pos, cap - pos, row[c]);
            if (n < 0 || (size_t)n >= cap - pos) return -1;
            pos += (size_t)n;
        }
        dst[pos++] = '\n';
        return (int64_t)pos;
    }

    static inline int hapla_is_hspace(char ch) {
        return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\v' || ch == '\f';
    }

    static inline int hapla_parse_double(
        const char * HAPLA_RESTRICT s,
        const char * HAPLA_RESTRICT end,
        double *out_val
    ) {
        if (s >= end || hapla_is_hspace(*s)) return -1;
        const char *p = s;
        int neg = 0;
        if (*p == '-') { neg = 1; p++; }
        else if (*p == '+') { p++; }
        if (p >= end) return -1;
        // Reject C99 hex floats (0x...) and nan(payload) to match numpy.loadtxt
        if (p + 1 < end && p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) return -1;

        uint64_t mant = 0;
        int digits = 0, sig = 0, exp10 = 0;
        int fallback = 0;
        while (p < end && *p >= '0' && *p <= '9') {
            int d = *p - '0';
            digits++;
            if (sig > 0 || d != 0) {
                if (sig < 15) {
                    mant = mant * 10ULL + (uint64_t)d;
                    sig++;
                } else {
                    fallback = 1;
                }
            }
            p++;
        }
        if (p < end && *p == '.') {
            p++;
            while (p < end && *p >= '0' && *p <= '9') {
                int d = *p - '0';
                digits++;
                exp10--;
                if (sig > 0 || d != 0) {
                    if (sig < 15) {
                        mant = mant * 10ULL + (uint64_t)d;
                        sig++;
                    } else {
                        fallback = 1;
                    }
                }
                p++;
            }
        }
        if (digits == 0) {
            fallback = 1;
        } else if (p < end && (*p == 'e' || *p == 'E')) {
            p++;
            int eneg = 0;
            if (p < end && *p == '-') { eneg = 1; p++; }
            else if (p < end && *p == '+') { p++; }
            if (p >= end || *p < '0' || *p > '9') return -1;
            int ev = 0;
            while (p < end && *p >= '0' && *p <= '9') {
                if (ev < 10000) ev = ev * 10 + (*p - '0');
                else fallback = 1;
                p++;
            }
            exp10 += eneg ? -ev : ev;
        }
        if (!fallback && p == end) {
            if (mant == 0) {
                *out_val = neg ? -0.0 : 0.0;
                return 0;
            }
            if (mant <= 9007199254740991ULL && exp10 >= -22 && exp10 <= 22) {
                double v = hapla_scale10((double)mant, exp10);
                *out_val = neg ? -v : v;
                return 0;
            }
        }
        // Exact strtod fallback for >15 digits, |exp| > 22, inf, nan, etc.
        size_t len = (size_t)(end - s);
        if (len == 0) return -1;
        for (size_t k = 0; k < len; ++k) {
            if (s[k] == '(' || s[k] == ')') return -1;
        }
        char tmp[128];
        char *buf = tmp;
        if (len >= sizeof(tmp)) {
            buf = (char *)malloc(len + 1);
            if (buf == NULL) return -1;
        }
        memcpy(buf, s, len);
        buf[len] = '\0';
        char *ep = NULL;
        double v = strtod(buf, &ep);
        int ok = (ep == buf + len);
        if (buf != tmp) free(buf);
        if (!ok) return -1;
        *out_val = v;
        return 0;
    }

    static inline int64_t hapla_count_cols(const char *s, const char *end) {
        int64_t cols = 0;
        const char *p = s;
        while (p < end) {
            while (p < end && hapla_is_hspace(*p)) p++;
            if (p >= end || *p == '#') break;
            cols++;
            while (p < end && !hapla_is_hspace(*p) && *p != '#') p++;
        }
        return cols;
    }

    // Single-pass [0, 1] fixed-decimal fast path with exact fallback per token
    static inline int hapla_parse_row(
        const char * HAPLA_RESTRICT s,
        const char * HAPLA_RESTRICT end,
        double * HAPLA_RESTRICT dst,
        int64_t cols
    ) {
        const char *p = s;
        for (int64_t c = 0; c < cols; ++c) {
            while (p < end && hapla_is_hspace(*p)) p++;
            if (p >= end || *p == '#') return -1;
            const char *tok = p;
            if (*p == '0' || *p == '1') {
                const char head = *p++;
                if (p < end && *p == '.') {
                    p++;
                    uint64_t n = 0;
                    int nd = 0;
                    while (p < end) {
                        const unsigned int d = (unsigned int)(unsigned char)(*p) - '0';
                        if (d > 9U) break;
                        if (nd == 15) goto fallback_tok;
                        n = n * 10ULL + d;
                        nd++;
                        p++;
                    }
                    if (nd > 0 && (p == end || hapla_is_hspace(*p) || *p == '#')) {
                        if (head == '1') {
                            if (n != 0) goto fallback_tok;
                            dst[c] = 1.0;
                        } else {
                            dst[c] = (double)n / HAPLA_P10[nd];
                        }
                        continue;
                    }
                } else if (p == end || hapla_is_hspace(*p) || *p == '#') {
                    dst[c] = (head == '1') ? 1.0 : 0.0;
                    continue;
                }
            }
        fallback_tok:
            p = tok;
            while (p < end && !hapla_is_hspace(*p) && *p != '#') p++;
            if (hapla_parse_double(tok, p, dst + c) != 0) return -1;
        }
        while (p < end && hapla_is_hspace(*p)) p++;
        return (p >= end || *p == '#') ? 0 : -1;
    }
    """
    int hapla_check_z_win(const u8* zw, i64 H, i64 K, int complete) noexcept nogil
    void hapla_left_complete_win(
        const u8* zw, i64 cw0, i64 cw1, const f64* p, const f64* a,
        const f64* Q, const f64* sums, f64* A, f64* sw,
        i64 N, i64 L, int scale2, int isa,
    ) noexcept nogil
    void hapla_left_complete_4win(
        const u8* Z, i64 w0, i64 H, const i64* c, const f64* p, const f64* a,
        const f64* Q, const f64* sums, f64* A, f64* sw,
        i64 N, i64 L, int scale2, int isa,
    ) noexcept nogil
    void hapla_left_incomplete_win(
        const u8* zw, i64 cw0, i64 cw1, i64 obs_w, const f64* p, const f64* a,
        const f64* Q, const f64* sums, f64* A, f64* work, f64* sw,
        i64 N, i64 L, int scale2, int isa,
    ) noexcept nogil
    void hapla_right_tile(
        const u8* Z, i64 W, i64 H, const i64* c, const f64* A, f64* Q,
        const i64* obs, const f64* mean, i64 i0, i64 i1, i64 N, i64 L, int isa,
    ) noexcept nogil
    void hapla_ibs_complete_rows(
        const u8* H, i64 B, f64* G, i64 i0, i64 i1, int isa,
    ) noexcept nogil
    void hapla_ibs_incomplete_row(
        const u8* H, const f64* nf, const f64* mf, const f64* qf,
        i64 B, f64* G, i64 i, int isa,
    ) noexcept nogil
    i64 hapla_format_row_g10(
        const f64* row, i64 cols, char* dst, size_t cap, char sep,
    ) noexcept nogil
    i64 hapla_count_cols(const char* s, const char* end) noexcept nogil
    int hapla_parse_row(const char* s, const char* end, f64* dst, i64 cols) noexcept nogil


### Validate labels and reuse histograms for requested window summaries
cdef int _frequency(
    const u8* z,
    Py_ssize_t H,
    Py_ssize_t K,
    f64* p,
    i64* obs,
    u8* levels,
) noexcept nogil:
    cdef:
        Py_ssize_t h, k, total = 0
        u64[256] cnt
        u8 limit = K
        int bad = 0
    if p == NULL and levels == NULL:
        for h in range(H):
            total += z[h] != 255
            bad |= (z[h] != 255) & (z[h] >= limit)
        obs[0] = total
        return bad
    memset(&cnt[0], 0, 256 * sizeof(u64))
    for h in range(H):
        cnt[z[h]] += 1
    for k in range(K, 255):
        if cnt[k]:
            bad = 1
    obs[0] = H - cnt[255]
    if levels != NULL:
        levels[0] = 0
        for k in range(K):
            levels[0] += cnt[k] != 0
    if p != NULL:
        if obs[0]:
            for k in range(K):
                p[k] = <f64>cnt[k] / obs[0]
        else:
            for k in range(K):
                p[k] = 0.0
    return bad


### Validate labels while counting each window once
cpdef void frequencies(
    const u8[:, ::1] Z,
    const i64[::1] c,
    f64[::1] p,
    i64[::1] obs,
    u8[::1] levels = None,
):
    cdef:
        Py_ssize_t W = Z.shape[0], H = Z.shape[1], w
        int bad = 0
    if H == 0 or H % 2 or c.shape[0] != W + 1 or c[0] != 0 or obs.shape[0] != W:
        raise ValueError("Invalid assignment or frequency dimensions")
    if p is not None and c[W] != p.shape[0]:
        raise ValueError("Invalid frequency dimensions")
    if levels is not None and levels.shape[0] != W:
        raise ValueError("Invalid observed-category dimensions")
    for w in range(W):
        if not 0 <= c[w + 1] - c[w] <= 255:
            raise ValueError("Population structure requires 0..255 clusters per window")
    for w in prange(W, nogil=True, schedule="static"):
        bad |= _frequency(
            &Z[w, 0],
            H,
            c[w + 1] - c[w],
            &p[c[w]] if p is not None and c[w + 1] > c[w] else NULL,
            &obs[w],
            &levels[w] if levels is not None else NULL,
        )
    if bad:
        raise ValueError("Observed assignment is outside its window's cluster range")


### Sum nonnegative squared dosage deviations without subtracting large moments
cdef int _variation(
    const u8* z,
    const f64* p,
    f64* out,
    Py_ssize_t N,
    Py_ssize_t K,
) noexcept nogil:
    cdef:
        u64[255] hom
        u64[255] het
        u64[255] one
        Py_ssize_t i, k, r, s, full = 0, partial = 0
        f64 q, x
    memset(&hom[0], 0, K * sizeof(u64))
    memset(&het[0], 0, K * sizeof(u64))
    memset(&one[0], 0, K * sizeof(u64))
    for i in range(N):
        r, s = z[2 * i], z[2 * i + 1]
        if r != 255 and s != 255:
            if r >= K or s >= K:
                return 1
            full += 1
            if r == s:
                hom[r] += 1
            else:
                het[r] += 1
                het[s] += 1
        elif r != 255 or s != 255:
            k = r if r != 255 else s
            if k >= K:
                return 1
            partial += 1
            one[k] += 1
    for k in range(K):
        q, x = p[k], 1 - 2 * p[k]
        out[k] = (
            4 * hom[k] * (1 - q) * (1 - q)
            + het[k] * x * x
            + 4 * (full - hom[k] - het[k]) * q * q
            + one[k] * (1 - q) * (1 - q)
            + (partial - one[k]) * q * q
        )
    return 0


### Measure dosage variation independently for each window
cpdef void variation(const u8[:, ::1] Z, const i64[::1] c, const f64[::1] p, f64[::1] out):
    cdef:
        Py_ssize_t W = Z.shape[0], N = Z.shape[1] // 2, w
        int bad = 0
    if Z.shape[1] % 2 or N < 1 or c.shape[0] != W + 1 or c[0] != 0 or c[W] != p.shape[0]:
        raise ValueError("Invalid dosage variation dimensions")
    if out.shape[0] != p.shape[0]:
        raise ValueError("Invalid dosage variation output dimensions")
    for w in range(W):
        if not 0 <= c[w + 1] - c[w] <= 255:
            raise ValueError("Population structure requires 0..255 clusters per window")
    for w in prange(W, nogil=True, schedule="static"):
        if c[w + 1] > c[w]:
            bad |= _variation(&Z[w, 0], &p[c[w]], &out[c[w]], N, c[w + 1] - c[w])
    if bad:
        raise ValueError("Observed assignment is outside its window's cluster range")


### Compute X Q per window, with optional fused scaling and shift accumulation
cpdef void leftProduct(
    const u8[:, ::1] Z,
    const i64[::1] c,
    const f64[::1] p,
    const f64[::1] a,
    const f64[:, ::1] Q,
    const f64[::1] sums,
    f64[:, ::1] A,
    const i64[::1] obs = None,
    bint scale2 = False,
    f64[::1] shift = None,
):
    cdef:
        Py_ssize_t W = Z.shape[0], N = Q.shape[0], L = Q.shape[1]
        Py_ssize_t w, wb, ngrp, l
        int nt, s2 = 1 if scale2 else 0, tid, bad = 0, grp_bad
        int isa = 2 if hapla_has_avx512() else (1 if hapla_has_avx2_fma() else 0)
        int use_4win = 1 if (isa > 0 or hapla_has_neon()) else 0
        f64[:, ::1] work = None
        f64[:, ::1] shift_w = None
        f64* shift_ptr = NULL
        f64* work_ptr = NULL
        const i64* obs_ptr = NULL

    if Z.shape[1] != 2 * N or c.shape[0] != W + 1 or c[0] != 0 or c[W] < 0:
        raise ValueError("Left product dimensions differ")
    if (
        p.shape[0] < c[W]
        or a.shape[0] < c[W]
        or A.shape[0] < c[W]
        or A.shape[1] != L
        or sums.shape[0] < L
        or (obs is not None and obs.shape[0] != W)
    ):
        raise ValueError("Left product buffer dimensions differ")
    if scale2 and (shift is None or shift.shape[0] < L):
        raise ValueError("scale2=True requires a shift buffer of length at least L")
    for w in range(W):
        if not 0 <= c[w + 1] - c[w] <= 255:
            raise ValueError("Population structure requires 0..255 clusters per window")
        if obs is not None and (obs[w] < 0 or obs[w] > 2 * N):
            raise ValueError("Invalid observed haplotype count")
    if W == 0 or N == 0 or L == 0 or c[W] == 0:
        return
    nt = <int>max(<Py_ssize_t>1, min(W, <Py_ssize_t>omp.omp_get_max_threads()))
    if obs is not None:
        work = np.empty((nt, L))
        work_ptr = &work[0, 0]
        obs_ptr = &obs[0]
    if s2:
        shift_w = np.empty((W, L))
        shift_ptr = &shift_w[0, 0]

    if use_4win and W >= 4:
        ngrp = (W + 3) // 4
        for wb in prange(ngrp, nogil=True, schedule="dynamic", chunksize=2, num_threads=nt):
            w = wb * 4
            if (
                w + 4 <= W
                and c[w + 1] > c[w] and c[w + 2] > c[w + 1]
                and c[w + 3] > c[w + 2] and c[w + 4] > c[w + 3]
                and (
                    obs_ptr == NULL
                    or (
                        obs_ptr[w] == 2 * N and obs_ptr[w + 1] == 2 * N
                        and obs_ptr[w + 2] == 2 * N and obs_ptr[w + 3] == 2 * N
                    )
                )
            ):
                grp_bad = (
                    hapla_check_z_win(&Z[w, 0], 2 * N, c[w + 1] - c[w], 1)
                    | hapla_check_z_win(&Z[w + 1, 0], 2 * N, c[w + 2] - c[w + 1], 1)
                    | hapla_check_z_win(&Z[w + 2, 0], 2 * N, c[w + 3] - c[w + 2], 1)
                    | hapla_check_z_win(&Z[w + 3, 0], 2 * N, c[w + 4] - c[w + 3], 1)
                )
                if grp_bad:
                    bad |= 1
                else:
                    hapla_left_complete_4win(
                        &Z[0, 0], w, 2 * N, &c[0], &p[0], &a[0], &Q[0, 0], &sums[0], &A[0, 0],
                        shift_ptr if s2 else NULL, N, L, s2, isa,
                    )
            else:
                tid = omp.omp_get_thread_num()
                for l in range(w, min(W, w + 4)):
                    if obs_ptr == NULL or obs_ptr[l] == 2 * N:
                        if c[l + 1] > c[l] and hapla_check_z_win(&Z[l, 0], 2 * N, c[l + 1] - c[l], 1):
                            bad |= 1
                        else:
                            hapla_left_complete_win(
                                &Z[l, 0], c[l], c[l + 1], &p[0], &a[0], &Q[0, 0], &sums[0],
                                &A[0, 0], shift_ptr + l * L if s2 else NULL, N, L, s2, isa,
                            )
                    else:
                        if (
                            c[l + 1] > c[l]
                            and obs_ptr[l] > 0
                            and hapla_check_z_win(&Z[l, 0], 2 * N, c[l + 1] - c[l], 0)
                        ):
                            bad |= 1
                        else:
                            hapla_left_incomplete_win(
                                &Z[l, 0], c[l], c[l + 1], obs_ptr[l], &p[0], &a[0], &Q[0, 0],
                                &sums[0], &A[0, 0], work_ptr + tid * L,
                                shift_ptr + l * L if s2 else NULL, N, L, s2, isa,
                            )
    else:
        for w in prange(W, nogil=True, schedule="dynamic", chunksize=4, num_threads=nt):
            if obs_ptr == NULL or obs_ptr[w] == 2 * N:
                if c[w + 1] > c[w] and hapla_check_z_win(&Z[w, 0], 2 * N, c[w + 1] - c[w], 1):
                    bad |= 1
                else:
                    hapla_left_complete_win(
                        &Z[w, 0], c[w], c[w + 1], &p[0], &a[0], &Q[0, 0], &sums[0], &A[0, 0],
                        shift_ptr + w * L if s2 else NULL, N, L, s2, isa,
                    )
            else:
                if (
                    c[w + 1] > c[w]
                    and obs_ptr[w] > 0
                    and hapla_check_z_win(&Z[w, 0], 2 * N, c[w + 1] - c[w], 0)
                ):
                    bad |= 1
                else:
                    tid = omp.omp_get_thread_num()
                    hapla_left_incomplete_win(
                        &Z[w, 0], c[w], c[w + 1], obs_ptr[w], &p[0], &a[0], &Q[0, 0],
                        &sums[0], &A[0, 0], work_ptr + tid * L,
                        shift_ptr + w * L if s2 else NULL, N, L, s2, isa,
                    )
    if bad:
        raise ValueError("Observed assignment is outside its window's cluster range")

    if s2:
        with nogil:
            for w in range(W):
                for l in range(L):
                    shift[l] += 2.0 * shift_ptr[w * L + l]


### Add D' A in 64-sample L1 tiles with 8-window fusion
cpdef void rightProduct(
    const u8[:, ::1] Z,
    const i64[::1] c,
    const f64[:, ::1] A,
    f64[:, ::1] Q,
    const f64[::1] p,
    const i64[::1] obs = None,
):
    cdef:
        Py_ssize_t W = Z.shape[0], H = Z.shape[1], N = Q.shape[0], L = Q.shape[1]
        Py_ssize_t w, k, l, b, ntiles, i0, i1
        int isa = 2 if hapla_has_avx512() else (1 if hapla_has_avx2_fma() else 0), bad = 0
        f64[:, ::1] mean = None
        const i64* obs_ptr = NULL
        f64* mean_ptr = NULL

    if H != 2 * N or c.shape[0] != W + 1 or c[0] != 0 or c[W] < 0:
        raise ValueError("Right product dimensions differ")
    if (
        A.shape[0] < c[W]
        or A.shape[1] != L
        or p.shape[0] < c[W]
        or (obs is not None and obs.shape[0] != W)
    ):
        raise ValueError("Right product buffer dimensions differ")
    for w in range(W):
        if not 0 <= c[w + 1] - c[w] <= 255:
            raise ValueError("Population structure requires 0..255 clusters per window")
        if obs is not None and (obs[w] < 0 or obs[w] > H):
            raise ValueError("Invalid observed haplotype count")
    if W == 0 or N == 0 or L == 0 or c[W] == 0:
        return
    if obs is not None:
        mean = np.zeros((W, L))
        obs_ptr = &obs[0]
        mean_ptr = &mean[0, 0]
        for w in prange(W, nogil=True, schedule="static"):
            if c[w + 1] > c[w]:
                bad |= hapla_check_z_win(&Z[w, 0], H, c[w + 1] - c[w], obs_ptr[w] == H)
                if obs_ptr[w] < H:
                    for k in range(c[w], c[w + 1]):
                        for l in range(L):
                            mean_ptr[w * L + l] += p[k] * A[k, l]
    else:
        for w in prange(W, nogil=True, schedule="static"):
            if c[w + 1] > c[w]:
                bad |= hapla_check_z_win(&Z[w, 0], H, c[w + 1] - c[w], 1)
    if bad:
        raise ValueError("Observed assignment is outside its window's cluster range")

    ntiles = (N + 63) // 64
    for b in prange(ntiles, nogil=True, schedule="dynamic", chunksize=1):
        i0 = b * 64
        i1 = min(N, i0 + 64)
        hapla_right_tile(
            &Z[0, 0], W, H, &c[0], &A[0, 0], &Q[0, 0], obs_ptr, mean_ptr, i0, i1, N, L, isa,
        )


### Center and scale the packed GRM without allocating a square matrix
cpdef f64 normalizeGram(f64[::1] G, f64 den, Py_ssize_t N, bint center):
    cdef:
        Py_ssize_t i, j, off, size
        f64 inv, val, total, trace = 0.0, mean = 0.0, scale = 1.0
        f64[::1] u
    if N < 1 or not (den > 0.0) or not isfinite(den):
        raise ValueError("Invalid GRM normalization dimensions or denominator")
    size = N * (N + 1) // 2
    if G.shape[0] < size:
        raise ValueError("Invalid GRM normalization dimensions or denominator")
    inv = 0.5 / den
    u = np.zeros(N) if center else None
    if not center:
        for i in prange(size, nogil=True, schedule="static", use_threads_if=size >= 262144):
            G[i] *= inv
        with nogil:
            for i in range(N):
                trace += G[i * (i + 1) // 2 + i]
    else:
        with nogil:
            for i in range(N):
                off = i * (i + 1) // 2
                total = 0.0
                for j in range(i):
                    val = G[off + j] * inv
                    G[off + j] = val
                    total += val
                    u[j] += val
                val = G[off + i] * inv
                G[off + i] = val
                u[i] = total + val
                trace += val
            for i in range(N):
                u[i] /= N
                mean += u[i] / N
            trace -= N * mean
    if not (trace > 0.0) or not isfinite(trace):
        raise ValueError("Population structure requires positive empirical dosage variation")
    if center:
        scale = (N - 1) / trace
        for i in prange(N, nogil=True, schedule="dynamic", chunksize=16):
            off = i * (i + 1) // 2
            for j in range(i + 1):
                G[off + j] = (G[off + j] - u[i] - u[j] + mean) * scale
    return scale


### Form exact categorical Gram products via SIMD byte-IBS identity
def gram(
    const u8[:, ::1] Z,
    const i64[::1] c,
    const f64[::1] p,
    f64[::1] G,
    int threads = 1,
    const i64[::1] obs = None,
):
    cdef:
        Py_ssize_t W = Z.shape[0], Hlen = Z.shape[1], N = Hlen // 2
        Py_ssize_t w, k, kw, i, j, t, t0, t1, B, nb, off, Wc = 0, Wi = 0, Bmax, Binc, pairs
        f64 val, P2 = 0.0, s_m, nv, mv
        u8 r, s
        f64[::1] p2 = np.empty(W, dtype=np.float64)
        u8[::1] kind = np.zeros(W, dtype=np.uint8)
        i64[::1] comp_w = np.empty(W, dtype=np.int64)
        i64[::1] inc_w = np.empty(W, dtype=np.int64)
        f64[::1] M
        u8[::1] Hbuf
        f64[::1] nf, mf, qf
        const i64* obs_ptr = NULL
        u8* dst_r
        u8* dst_s
        int isa = 2 if hapla_has_avx512() else (1 if hapla_has_avx2_fma() else 0), bad = 0

    if Hlen % 2 or c.shape[0] != W + 1 or c[0] != 0 or c[W] != p.shape[0]:
        raise ValueError("Invalid Gram matrix input dimensions")
    if G.shape[0] < N * (N + 1) // 2:
        raise ValueError("Invalid Gram matrix output dimensions")
    if obs is not None and obs.shape[0] != W:
        raise ValueError("Invalid Gram observed-count dimensions")
    if W == 0 or N == 0:
        return
    for w in range(W):
        if not 0 <= c[w + 1] - c[w] <= 255:
            raise ValueError("Population structure requires 0..255 clusters per window")
        if obs is not None and (obs[w] < 0 or obs[w] > Hlen):
            raise ValueError("Invalid observed haplotype count")
    if obs is not None:
        obs_ptr = &obs[0]
    if threads < 1:
        threads = 1

    # Classify windows into skip (0), complete (1), or incomplete (2)
    for w in prange(
        W,
        nogil=True,
        schedule="static",
        num_threads=<int>min(W, <Py_ssize_t>threads),
    ):
        if c[w + 1] <= c[w]:
            kind[w] = 0
            p2[w] = 0.0
            continue
        val = 0.0
        for k in range(c[w], c[w + 1]):
            val = val + p[k] * p[k]
        p2[w] = val
        if obs_ptr != NULL:
            if obs_ptr[w] == 0:
                kind[w] = 0
            elif obs_ptr[w] < Hlen:
                kind[w] = 2
            elif c[w + 1] - c[w] == 1 and p[c[w]] == 1.0:
                kind[w] = 0
            else:
                kind[w] = 1
        else:
            if memchr(&Z[w, 0], 255, <size_t>Hlen) != NULL:
                kind[w] = 2
            elif c[w + 1] - c[w] == 1 and p[c[w]] == 1.0:
                kind[w] = 0
            else:
                kind[w] = 1

    with nogil:
        for w in range(W):
            if kind[w] == 1:
                comp_w[Wc] = w
                Wc += 1
            elif kind[w] == 2:
                inc_w[Wi] = w
                Wi += 1

    threads = <int>min(N, <Py_ssize_t>threads)

    # Complete windows: exact SIMD byte-IBS plus O(W*N) rank-1 frequency correction
    if Wc > 0:
        M = np.zeros(N, dtype=np.float64)
        with nogil:
            for t in range(Wc):
                P2 += p2[comp_w[t]]

        # Keep scratch <= 32 MiB and uint8 lane accumulators <= 128
        # (B <= 2048 AVX-512, 1024 AVX2, 512 SSE2/NEON)
        Bmax = min(
            <Py_ssize_t>(2048 if isa >= 2 else (1024 if isa >= 1 else 512)),
            max(<Py_ssize_t>64, (<Py_ssize_t>(32 * 1024 * 1024) // (2 * N)) & ~63),
        )
        Hbuf = np.empty(N * 2 * min(Wc, Bmax), dtype=np.uint8)
        t0 = 0
        while t0 < Wc:
            t1 = min(Wc, t0 + Bmax)
            B = t1 - t0
            for i in prange(N, nogil=True, schedule="static", num_threads=threads):
                dst_r = &Hbuf[i * 2 * B]
                dst_s = dst_r + B
                s_m = M[i]
                for t in range(B):
                    w = comp_w[t0 + t]
                    k = c[w]
                    kw = c[w + 1] - k
                    r = Z[w, 2 * i]
                    s = Z[w, 2 * i + 1]
                    if r >= kw or s >= kw:
                        bad |= 1
                        continue
                    dst_r[t] = r
                    dst_s[t] = s
                    s_m = s_m + p[k + r] + p[k + s]
                M[i] = s_m
            if bad:
                raise ValueError("Observed assignment is outside its window's cluster range")
            pairs = (N + 1) // 2
            for nb in prange(
                pairs, nogil=True, schedule="dynamic", chunksize=8, num_threads=threads
            ):
                i = 2 * nb
                hapla_ibs_complete_rows(
                    &Hbuf[0], B, &G[0], i, i + 1 if i + 1 < N else -1, isa
                )
            t0 = t1

        for i in prange(N, nogil=True, schedule="dynamic", chunksize=16, num_threads=threads):
            off = i * (i + 1) // 2
            val = 4.0 * P2 - 2.0 * M[i]
            for j in range(i + 1):
                G[off + j] += val - 2.0 * M[j]

    # Incomplete windows: masked SIMD IBS + exact float64 missingness correction
    if Wi > 0:
        Binc = min(
            <Py_ssize_t>256,
            max(<Py_ssize_t>16, (<Py_ssize_t>(32 * 1024 * 1024) // (26 * N)) & ~15),
        )
        B = min(Wi, Binc)
        Hbuf = np.empty(N * 2 * B, dtype=np.uint8)
        nf = np.empty(N * B, dtype=np.float64)
        mf = np.empty(N * B, dtype=np.float64)
        qf = np.empty(N * B, dtype=np.float64)
        t0 = 0
        while t0 < Wi:
            t1 = min(Wi, t0 + Binc)
            B = t1 - t0
            for i in prange(N, nogil=True, schedule="static", num_threads=threads):
                dst_r = &Hbuf[i * 2 * B]
                dst_s = dst_r + B
                off = i * B
                for t in range(B):
                    w = inc_w[t0 + t]
                    k = c[w]
                    kw = c[w + 1] - k
                    r = Z[w, 2 * i]
                    s = Z[w, 2 * i + 1]
                    if (r != 255 and r >= kw) or (s != 255 and s >= kw):
                        bad |= 1
                        continue
                    dst_r[t] = r
                    dst_s[t] = s
                    nv = 0.0
                    mv = 0.0
                    if r != 255:
                        nv = nv + 1.0
                        mv = mv + p[k + r]
                    if s != 255:
                        nv = nv + 1.0
                        mv = mv + p[k + s]
                    nf[off + t] = nv
                    mf[off + t] = mv
                    qf[off + t] = nv * p2[w] - mv
            if bad:
                raise ValueError("Observed assignment is outside its window's cluster range")
            for i in prange(N, nogil=True, schedule="dynamic", chunksize=8, num_threads=threads):
                hapla_ibs_incomplete_row(&Hbuf[0], &nf[0], &mf[0], &qf[0], B, &G[0], i, isa)
            t0 = t1


### Format a contiguous float64 matrix with %.10g across OpenMP threads
def formatMatrix(const f64[:, ::1] X, bytes sep = b" "):
    cdef:
        Py_ssize_t rows = X.shape[0], cols = X.shape[1], r
        Py_ssize_t cap = 24 * cols + 2
        i64 total = 0
        char sep_c = sep[0] if len(sep) else b" "[0]
        int err = 0
        char* tmp = NULL
        i64* lens = NULL
        i64* offs = NULL
        char* out_buf
        bytes result

    if rows == 0:
        return b""
    if cols == 0:
        return b"\n" * rows

    tmp = <char*>malloc(<size_t>rows * <size_t>cap)
    lens = <i64*>malloc(<size_t>rows * sizeof(i64))
    offs = <i64*>malloc(<size_t>rows * sizeof(i64))
    if tmp == NULL or lens == NULL or offs == NULL:
        free(tmp)
        free(lens)
        free(offs)
        raise MemoryError("Cannot allocate matrix formatting buffer")

    try:
        for r in prange(
            rows, nogil=True, schedule="static", use_threads_if=rows * cols >= 8192
        ):
            lens[r] = hapla_format_row_g10(&X[r, 0], cols, tmp + r * cap, <size_t>cap, sep_c)
            if lens[r] < 0:
                err |= 1
        if err:
            raise ValueError("Numeric formatting overflow")
        with nogil:
            for r in range(rows):
                offs[r] = total
                total += lens[r]
        result = PyBytes_FromStringAndSize(NULL, total)
        out_buf = PyBytes_AS_STRING(result)
        for r in prange(
            rows, nogil=True, schedule="static", use_threads_if=total >= 65536
        ):
            memcpy(out_buf + offs[r], tmp + r * cap, <size_t>lens[r])
        return result
    finally:
        free(tmp)
        free(lens)
        free(offs)


### Parse a whitespace-delimited ASCII float64 matrix across OpenMP threads
def parseMatrix(const u8[::1] raw, int ndmin = 2):
    cdef:
        Py_ssize_t n = raw.shape[0], pos = 0, start, end, cap = 64, nrows = 0, r
        i64 cols = 0
        int err = 0
        const char* data = <const char*>&raw[0] if n > 0 else NULL
        const char* nl
        const char* cr
        i64* lbeg = NULL
        i64* lend = NULL
        i64* nbeg = NULL
        i64* nend = NULL
        f64[:, ::1] out

    if ndmin < 0 or ndmin > 2:
        raise ValueError(f"Illegal value of ndmin keyword: {ndmin}")
    if n == 0:
        return np.empty((0, 1), dtype=np.float64) if ndmin == 2 else np.empty(0, dtype=np.float64)

    lbeg = <i64*>malloc(<size_t>cap * sizeof(i64))
    lend = <i64*>malloc(<size_t>cap * sizeof(i64))
    if lbeg == NULL or lend == NULL:
        free(lbeg)
        free(lend)
        raise MemoryError("Cannot allocate line table")

    try:
        with nogil:
            while pos < n:
                start = pos
                nl = <const char*>memchr(data + pos, 10, <size_t>(n - pos))
                if nl != NULL:
                    end = nl - data
                    pos = end + 1
                else:
                    end = n
                    pos = n
                cr = <const char*>memchr(data + start, 13, <size_t>(end - start))
                if cr != NULL:
                    if cr + 1 < data + end:
                        end = cr - data
                        pos = end + 1
                    else:
                        end = cr - data

                # Skip blank and comment-only lines
                while start < end and (
                    data[start] == 32
                    or data[start] == 9
                    or data[start] == 11
                    or data[start] == 12
                ):
                    start += 1
                if start >= end or data[start] == 35:
                    continue
                if nrows == cap:
                    cap *= 2
                    nbeg = <i64*>realloc(lbeg, <size_t>cap * sizeof(i64))
                    if nbeg == NULL:
                        err = -2
                        break
                    lbeg = nbeg
                    nend = <i64*>realloc(lend, <size_t>cap * sizeof(i64))
                    if nend == NULL:
                        err = -2
                        break
                    lend = nend
                lbeg[nrows] = start
                lend[nrows] = end
                nrows += 1
        if err == -2:
            raise MemoryError("Cannot grow line table")
        if nrows == 0:
            return (
                np.empty((0, 1), dtype=np.float64) if ndmin == 2 else np.empty(0, dtype=np.float64)
            )

        cols = hapla_count_cols(data + lbeg[0], data + lend[0])
        if cols <= 0:
            raise ValueError("Invalid numeric matrix row")
        out = np.empty((nrows, cols), dtype=np.float64)
        for r in prange(
            nrows, nogil=True, schedule="static", use_threads_if=nrows * cols >= 8192
        ):
            if hapla_parse_row(data + lbeg[r], data + lend[r], &out[r, 0], cols) != 0:
                err |= 1
        if err:
            raise ValueError("Malformed numeric matrix entry or inconsistent column count")
        arr = np.asarray(out)
        if ndmin == 0:
            if nrows == 1 and cols == 1:
                return arr.reshape(())
            if nrows == 1 or cols == 1:
                return arr.reshape(-1)
        elif ndmin == 1 and (nrows == 1 or cols == 1):
            return arr.reshape(-1)
        return arr
    finally:
        free(lbeg)
        free(lend)
