# cython: language_level=3
# cython: boundscheck=False, wraparound=False, initializedcheck=False
# cython: cdivision=True
"""Direct products of validated cluster labels, without expanded dosage matrices."""

__author__ = "Jonas Meisner"

import numpy as np

cimport openmp as omp
from cpython.bytes cimport PyBytes_AS_STRING, PyBytes_FromStringAndSize
from cpython.unicode cimport PyUnicode_FromStringAndSize
from cython.parallel cimport prange
from libc.math cimport fabs, isfinite, sqrt
from libc.stdint cimport int32_t, int64_t, uint8_t, uint16_t, uint64_t
from libc.stdlib cimport free, malloc, realloc
from libc.string cimport memchr, memcpy, memset

from hapla._simd cimport hapla_has_avx2_fma, hapla_has_avx512, hapla_has_neon

ctypedef uint8_t u8
ctypedef uint16_t u16
ctypedef uint64_t u64
ctypedef int32_t i32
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
    #ifdef _OPENMP
    #include <omp.h>
    #endif

    static inline int hapla_clamp_threads(int threads) {
        int lim = 1;
        #ifdef _OPENMP
        lim = omp_get_max_threads();
        int tlim = omp_get_thread_limit();
        if (tlim > 0 && tlim < lim) lim = tlim;
        #endif
        if (lim < 1) lim = 1;
        if (threads <= 0 || threads > lim) return lim;
        return threads;
    }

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

    #if !HAPLA_NEON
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
    #endif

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

    // Masked AVX-512 4-window accumulation on sample range [i_beg, i_end), handling all L cleanly
    HAPLA_TARGET_AVX512
    static void hapla_left_accum_4win_avx512(
        const uint8_t * HAPLA_RESTRICT Z,
        int64_t w0,
        int64_t H,
        const int64_t * HAPLA_RESTRICT c,
        const double * HAPLA_RESTRICT Q,
        double * HAPLA_RESTRICT A,
        double * HAPLA_RESTRICT miss4,
        int64_t i_beg,
        int64_t i_end,
        int64_t L,
        int has_miss
    ) {
        int64_t c0 = c[w0], c1 = c[w0 + 1], c2 = c[w0 + 2], c3 = c[w0 + 3];
        const uint8_t * HAPLA_RESTRICT z0 = Z + (w0 + 0) * H;
        const uint8_t * HAPLA_RESTRICT z1 = Z + (w0 + 1) * H;
        const uint8_t * HAPLA_RESTRICT z2 = Z + (w0 + 2) * H;
        const uint8_t * HAPLA_RESTRICT z3 = Z + (w0 + 3) * H;
        double *A0 = A + c0 * L, *A1 = A + c1 * L, *A2 = A + c2 * L, *A3 = A + c3 * L;
        double *M0 = miss4 ? (miss4 + 0 * L) : NULL;
        double *M1 = miss4 ? (miss4 + 1 * L) : NULL;
        double *M2 = miss4 ? (miss4 + 2 * L) : NULL;
        double *M3 = miss4 ? (miss4 + 3 * L) : NULL;
        for (int64_t l0 = 0; l0 < L; l0 += 32) {
            int64_t n = (L - l0 > 32) ? 32 : (L - l0);
            double *B0 = A0 + l0, *B1 = A1 + l0, *B2 = A2 + l0, *B3 = A3 + l0;
            double *m0p = M0 ? (M0 + l0) : NULL, *m1p = M1 ? (M1 + l0) : NULL;
            double *m2p = M2 ? (M2 + l0) : NULL, *m3p = M3 ? (M3 + l0) : NULL;
            if (n <= 8) {
                const __mmask8 mk = (__mmask8)((1u << (unsigned)n) - 1u);
                for (int64_t i = i_beg; i < i_end; ++i) {
                    __m512d q0 = _mm512_maskz_loadu_pd(mk, Q + i * L + l0);
                    int64_t h = 2 * i;
                    double *ptrs[8];
                    if (!has_miss) {
                        ptrs[0] = B0 + (int64_t)z0[h] * L;     ptrs[1] = B1 + (int64_t)z1[h] * L;
                        ptrs[2] = B2 + (int64_t)z2[h] * L;     ptrs[3] = B3 + (int64_t)z3[h] * L;
                        ptrs[4] = B0 + (int64_t)z0[h + 1] * L; ptrs[5] = B1 + (int64_t)z1[h + 1] * L;
                        ptrs[6] = B2 + (int64_t)z2[h + 1] * L; ptrs[7] = B3 + (int64_t)z3[h + 1] * L;
                    } else {
                        uint8_t u;
                        u = z0[h];     ptrs[0] = (u != 255) ? (B0 + (int64_t)u * L) : m0p;
                        u = z1[h];     ptrs[1] = (u != 255) ? (B1 + (int64_t)u * L) : m1p;
                        u = z2[h];     ptrs[2] = (u != 255) ? (B2 + (int64_t)u * L) : m2p;
                        u = z3[h];     ptrs[3] = (u != 255) ? (B3 + (int64_t)u * L) : m3p;
                        u = z0[h + 1]; ptrs[4] = (u != 255) ? (B0 + (int64_t)u * L) : m0p;
                        u = z1[h + 1]; ptrs[5] = (u != 255) ? (B1 + (int64_t)u * L) : m1p;
                        u = z2[h + 1]; ptrs[6] = (u != 255) ? (B2 + (int64_t)u * L) : m2p;
                        u = z3[h + 1]; ptrs[7] = (u != 255) ? (B3 + (int64_t)u * L) : m3p;
                    }
                    for (int t = 0; t < 8; ++t) {
                        double *p_ = ptrs[t];
                        _mm512_mask_storeu_pd(p_, mk, _mm512_add_pd(_mm512_maskz_loadu_pd(mk, p_), q0));
                    }
                }
            } else if (n <= 16) {
                const __mmask8 mk = (__mmask8)((1u << (unsigned)(n - 8)) - 1u);
                for (int64_t i = i_beg; i < i_end; ++i) {
                    const double *qi = Q + i * L + l0;
                    __m512d q0 = _mm512_loadu_pd(qi + 0);
                    __m512d q1 = _mm512_maskz_loadu_pd(mk, qi + 8);
                    int64_t h = 2 * i;
                    double *ptrs[8];
                    if (!has_miss) {
                        ptrs[0] = B0 + (int64_t)z0[h] * L;     ptrs[1] = B1 + (int64_t)z1[h] * L;
                        ptrs[2] = B2 + (int64_t)z2[h] * L;     ptrs[3] = B3 + (int64_t)z3[h] * L;
                        ptrs[4] = B0 + (int64_t)z0[h + 1] * L; ptrs[5] = B1 + (int64_t)z1[h + 1] * L;
                        ptrs[6] = B2 + (int64_t)z2[h + 1] * L; ptrs[7] = B3 + (int64_t)z3[h + 1] * L;
                    } else {
                        uint8_t u;
                        u = z0[h];     ptrs[0] = (u != 255) ? (B0 + (int64_t)u * L) : m0p;
                        u = z1[h];     ptrs[1] = (u != 255) ? (B1 + (int64_t)u * L) : m1p;
                        u = z2[h];     ptrs[2] = (u != 255) ? (B2 + (int64_t)u * L) : m2p;
                        u = z3[h];     ptrs[3] = (u != 255) ? (B3 + (int64_t)u * L) : m3p;
                        u = z0[h + 1]; ptrs[4] = (u != 255) ? (B0 + (int64_t)u * L) : m0p;
                        u = z1[h + 1]; ptrs[5] = (u != 255) ? (B1 + (int64_t)u * L) : m1p;
                        u = z2[h + 1]; ptrs[6] = (u != 255) ? (B2 + (int64_t)u * L) : m2p;
                        u = z3[h + 1]; ptrs[7] = (u != 255) ? (B3 + (int64_t)u * L) : m3p;
                    }
                    for (int t = 0; t < 8; ++t) {
                        double *p_ = ptrs[t];
                        _mm512_storeu_pd(p_ + 0, _mm512_add_pd(_mm512_loadu_pd(p_ + 0), q0));
                        _mm512_mask_storeu_pd(p_ + 8, mk, _mm512_add_pd(_mm512_maskz_loadu_pd(mk, p_ + 8), q1));
                    }
                }
            } else if (n <= 24) {
                const __mmask8 mk = (__mmask8)((1u << (unsigned)(n - 16)) - 1u);
                for (int64_t i = i_beg; i < i_end; ++i) {
                    const double *qi = Q + i * L + l0;
                    __m512d q0 = _mm512_loadu_pd(qi + 0);
                    __m512d q1 = _mm512_loadu_pd(qi + 8);
                    __m512d q2 = _mm512_maskz_loadu_pd(mk, qi + 16);
                    int64_t h = 2 * i;
                    double *ptrs[8];
                    if (!has_miss) {
                        ptrs[0] = B0 + (int64_t)z0[h] * L;     ptrs[1] = B1 + (int64_t)z1[h] * L;
                        ptrs[2] = B2 + (int64_t)z2[h] * L;     ptrs[3] = B3 + (int64_t)z3[h] * L;
                        ptrs[4] = B0 + (int64_t)z0[h + 1] * L; ptrs[5] = B1 + (int64_t)z1[h + 1] * L;
                        ptrs[6] = B2 + (int64_t)z2[h + 1] * L; ptrs[7] = B3 + (int64_t)z3[h + 1] * L;
                    } else {
                        uint8_t u;
                        u = z0[h];     ptrs[0] = (u != 255) ? (B0 + (int64_t)u * L) : m0p;
                        u = z1[h];     ptrs[1] = (u != 255) ? (B1 + (int64_t)u * L) : m1p;
                        u = z2[h];     ptrs[2] = (u != 255) ? (B2 + (int64_t)u * L) : m2p;
                        u = z3[h];     ptrs[3] = (u != 255) ? (B3 + (int64_t)u * L) : m3p;
                        u = z0[h + 1]; ptrs[4] = (u != 255) ? (B0 + (int64_t)u * L) : m0p;
                        u = z1[h + 1]; ptrs[5] = (u != 255) ? (B1 + (int64_t)u * L) : m1p;
                        u = z2[h + 1]; ptrs[6] = (u != 255) ? (B2 + (int64_t)u * L) : m2p;
                        u = z3[h + 1]; ptrs[7] = (u != 255) ? (B3 + (int64_t)u * L) : m3p;
                    }
                    for (int t = 0; t < 8; ++t) {
                        double *p_ = ptrs[t];
                        _mm512_storeu_pd(p_ +  0, _mm512_add_pd(_mm512_loadu_pd(p_ +  0), q0));
                        _mm512_storeu_pd(p_ +  8, _mm512_add_pd(_mm512_loadu_pd(p_ +  8), q1));
                        _mm512_mask_storeu_pd(p_ + 16, mk, _mm512_add_pd(_mm512_maskz_loadu_pd(mk, p_ + 16), q2));
                    }
                }
            } else {
                const __mmask8 mk = (__mmask8)((1u << (unsigned)(n - 24)) - 1u);
                for (int64_t i = i_beg; i < i_end; ++i) {
                    const double *qi = Q + i * L + l0;
                    __m512d q0 = _mm512_loadu_pd(qi +  0);
                    __m512d q1 = _mm512_loadu_pd(qi +  8);
                    __m512d q2 = _mm512_loadu_pd(qi + 16);
                    __m512d q3 = _mm512_maskz_loadu_pd(mk, qi + 24);
                    int64_t h = 2 * i;
                    double *ptrs[8];
                    if (!has_miss) {
                        ptrs[0] = B0 + (int64_t)z0[h] * L;     ptrs[1] = B1 + (int64_t)z1[h] * L;
                        ptrs[2] = B2 + (int64_t)z2[h] * L;     ptrs[3] = B3 + (int64_t)z3[h] * L;
                        ptrs[4] = B0 + (int64_t)z0[h + 1] * L; ptrs[5] = B1 + (int64_t)z1[h + 1] * L;
                        ptrs[6] = B2 + (int64_t)z2[h + 1] * L; ptrs[7] = B3 + (int64_t)z3[h + 1] * L;
                    } else {
                        uint8_t u;
                        u = z0[h];     ptrs[0] = (u != 255) ? (B0 + (int64_t)u * L) : m0p;
                        u = z1[h];     ptrs[1] = (u != 255) ? (B1 + (int64_t)u * L) : m1p;
                        u = z2[h];     ptrs[2] = (u != 255) ? (B2 + (int64_t)u * L) : m2p;
                        u = z3[h];     ptrs[3] = (u != 255) ? (B3 + (int64_t)u * L) : m3p;
                        u = z0[h + 1]; ptrs[4] = (u != 255) ? (B0 + (int64_t)u * L) : m0p;
                        u = z1[h + 1]; ptrs[5] = (u != 255) ? (B1 + (int64_t)u * L) : m1p;
                        u = z2[h + 1]; ptrs[6] = (u != 255) ? (B2 + (int64_t)u * L) : m2p;
                        u = z3[h + 1]; ptrs[7] = (u != 255) ? (B3 + (int64_t)u * L) : m3p;
                    }
                    for (int t = 0; t < 8; ++t) {
                        double *p_ = ptrs[t];
                        _mm512_storeu_pd(p_ +  0, _mm512_add_pd(_mm512_loadu_pd(p_ +  0), q0));
                        _mm512_storeu_pd(p_ +  8, _mm512_add_pd(_mm512_loadu_pd(p_ +  8), q1));
                        _mm512_storeu_pd(p_ + 16, _mm512_add_pd(_mm512_loadu_pd(p_ + 16), q2));
                        _mm512_mask_storeu_pd(p_ + 24, mk, _mm512_add_pd(_mm512_maskz_loadu_pd(mk, p_ + 24), q3));
                    }
                }
            }
        }
    }

    HAPLA_TARGET_AVX512
    static void hapla_left_finalize_win_avx512(
        int64_t cw0, int64_t cw1, const double * HAPLA_RESTRICT p, const double * HAPLA_RESTRICT a,
        const double * HAPLA_RESTRICT sums, const double * HAPLA_RESTRICT miss_w,
        double * HAPLA_RESTRICT A, double * HAPLA_RESTRICT sw, int64_t L, int scale2
    ) {
        if (cw1 <= cw0) {
            if (scale2) memset(sw, 0, (size_t)L * sizeof(double));
            return;
        }
        const int64_t L8 = L & ~(int64_t)7;
        const __mmask8 tm = (L > L8) ? (__mmask8)((1u << (unsigned)(L - L8)) - 1u) : 0;
        if (!scale2) {
            for (int64_t k = cw0; k < cw1; ++k) {
                __m512d vpk = _mm512_set1_pd(p[k]), vak = _mm512_set1_pd(a[k]);
                double * HAPLA_RESTRICT akp = A + k * L;
                for (int64_t l = 0; l < L8; l += 8) {
                    __m512d vs = _mm512_loadu_pd(sums + l);
                    __m512d vw = _mm512_add_pd(vs, vs);
                    if (miss_w != NULL) vw = _mm512_sub_pd(vw, _mm512_loadu_pd(miss_w + l));
                    _mm512_storeu_pd(akp + l, _mm512_mul_pd(_mm512_fnmadd_pd(vpk, vw, _mm512_loadu_pd(akp + l)), vak));
                }
                if (tm) {
                    __m512d vs = _mm512_maskz_loadu_pd(tm, sums + L8);
                    __m512d vw = _mm512_add_pd(vs, vs);
                    if (miss_w != NULL) vw = _mm512_sub_pd(vw, _mm512_maskz_loadu_pd(tm, miss_w + L8));
                    _mm512_mask_storeu_pd(
                        akp + L8, tm,
                        _mm512_mul_pd(_mm512_fnmadd_pd(vpk, vw, _mm512_maskz_loadu_pd(tm, akp + L8)), vak)
                    );
                }
            }
        } else {
            memset(sw, 0, (size_t)L * sizeof(double));
            for (int64_t k = cw0; k < cw1; ++k) {
                __m512d vpk = _mm512_set1_pd(p[k]), vak = _mm512_set1_pd(a[k]);
                double * HAPLA_RESTRICT akp = A + k * L;
                for (int64_t l = 0; l < L8; l += 8) {
                    __m512d vs = _mm512_loadu_pd(sums + l);
                    __m512d vw = _mm512_add_pd(vs, vs);
                    if (miss_w != NULL) vw = _mm512_sub_pd(vw, _mm512_loadu_pd(miss_w + l));
                    __m512d v = _mm512_mul_pd(_mm512_mul_pd(_mm512_fnmadd_pd(vpk, vw, _mm512_loadu_pd(akp + l)), vak), vak);
                    _mm512_storeu_pd(akp + l, v);
                    _mm512_storeu_pd(sw + l, _mm512_fmadd_pd(vpk, v, _mm512_loadu_pd(sw + l)));
                }
                if (tm) {
                    __m512d vs = _mm512_maskz_loadu_pd(tm, sums + L8);
                    __m512d vw = _mm512_add_pd(vs, vs);
                    if (miss_w != NULL) vw = _mm512_sub_pd(vw, _mm512_maskz_loadu_pd(tm, miss_w + L8));
                    __m512d v = _mm512_mul_pd(_mm512_mul_pd(_mm512_fnmadd_pd(vpk, vw, _mm512_maskz_loadu_pd(tm, akp + L8)), vak), vak);
                    _mm512_mask_storeu_pd(akp + L8, tm, v);
                    _mm512_mask_storeu_pd(sw + L8, tm, _mm512_fmadd_pd(vpk, v, _mm512_maskz_loadu_pd(tm, sw + L8)));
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
        const double * const *mw,
        int nw,
        double * HAPLA_RESTRICT Q,
        int64_t i0,
        int64_t i1,
        int64_t L,
        int has_miss
    ) {
        for (int64_t l0 = 0; l0 < L; l0 += 32) {
            int64_t n = (L - l0 > 32) ? 32 : (L - l0);
            if (n <= 8) {
                const __mmask8 m0 = (__mmask8)((1u << (unsigned)n) - 1u);
                for (int64_t i = i0; i < i1; ++i) {
                    double * HAPLA_RESTRICT qi = Q + i * L + l0;
                    int64_t h = 2 * i;
                    __m512d a0 = _mm512_maskz_loadu_pd(m0, qi);
                    if (!has_miss) {
                        for (int t = 0; t < nw; ++t) {
                            const double *r_ = Aw[t] + (int64_t)zw[t][h] * L + l0;
                            const double *s_ = Aw[t] + (int64_t)zw[t][h + 1] * L + l0;
                            a0 = _mm512_add_pd(a0, _mm512_add_pd(_mm512_maskz_loadu_pd(m0, r_), _mm512_maskz_loadu_pd(m0, s_)));
                        }
                    } else {
                        for (int t = 0; t < nw; ++t) {
                            uint8_t zr = zw[t][h], zs = zw[t][h + 1];
                            const double *r_ = (zr != 255) ? (Aw[t] + (int64_t)zr * L + l0) : (mw[t] + l0);
                            const double *s_ = (zs != 255) ? (Aw[t] + (int64_t)zs * L + l0) : (mw[t] + l0);
                            a0 = _mm512_add_pd(a0, _mm512_add_pd(_mm512_maskz_loadu_pd(m0, r_), _mm512_maskz_loadu_pd(m0, s_)));
                        }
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
                    if (!has_miss) {
                        for (int t = 0; t < nw; ++t) {
                            const double *r_ = Aw[t] + (int64_t)zw[t][h] * L + l0;
                            const double *s_ = Aw[t] + (int64_t)zw[t][h + 1] * L + l0;
                            a0 = _mm512_add_pd(a0, _mm512_add_pd(_mm512_loadu_pd(r_ + 0), _mm512_loadu_pd(s_ + 0)));
                            a1 = _mm512_add_pd(a1, _mm512_add_pd(_mm512_maskz_loadu_pd(m1, r_ + 8), _mm512_maskz_loadu_pd(m1, s_ + 8)));
                        }
                    } else {
                        for (int t = 0; t < nw; ++t) {
                            uint8_t zr = zw[t][h], zs = zw[t][h + 1];
                            const double *r_ = (zr != 255) ? (Aw[t] + (int64_t)zr * L + l0) : (mw[t] + l0);
                            const double *s_ = (zs != 255) ? (Aw[t] + (int64_t)zs * L + l0) : (mw[t] + l0);
                            a0 = _mm512_add_pd(a0, _mm512_add_pd(_mm512_loadu_pd(r_ + 0), _mm512_loadu_pd(s_ + 0)));
                            a1 = _mm512_add_pd(a1, _mm512_add_pd(_mm512_maskz_loadu_pd(m1, r_ + 8), _mm512_maskz_loadu_pd(m1, s_ + 8)));
                        }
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
                    if (!has_miss) {
                        for (int t = 0; t < nw; ++t) {
                            const double *r_ = Aw[t] + (int64_t)zw[t][h] * L + l0;
                            const double *s_ = Aw[t] + (int64_t)zw[t][h + 1] * L + l0;
                            a0 = _mm512_add_pd(a0, _mm512_add_pd(_mm512_loadu_pd(r_ +  0), _mm512_loadu_pd(s_ +  0)));
                            a1 = _mm512_add_pd(a1, _mm512_add_pd(_mm512_loadu_pd(r_ +  8), _mm512_loadu_pd(s_ +  8)));
                            a2 = _mm512_add_pd(a2, _mm512_add_pd(_mm512_maskz_loadu_pd(m2, r_ + 16), _mm512_maskz_loadu_pd(m2, s_ + 16)));
                        }
                    } else {
                        for (int t = 0; t < nw; ++t) {
                            uint8_t zr = zw[t][h], zs = zw[t][h + 1];
                            const double *r_ = (zr != 255) ? (Aw[t] + (int64_t)zr * L + l0) : (mw[t] + l0);
                            const double *s_ = (zs != 255) ? (Aw[t] + (int64_t)zs * L + l0) : (mw[t] + l0);
                            a0 = _mm512_add_pd(a0, _mm512_add_pd(_mm512_loadu_pd(r_ +  0), _mm512_loadu_pd(s_ +  0)));
                            a1 = _mm512_add_pd(a1, _mm512_add_pd(_mm512_loadu_pd(r_ +  8), _mm512_loadu_pd(s_ +  8)));
                            a2 = _mm512_add_pd(a2, _mm512_add_pd(_mm512_maskz_loadu_pd(m2, r_ + 16), _mm512_maskz_loadu_pd(m2, s_ + 16)));
                        }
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
                    if (!has_miss) {
                        for (int t = 0; t < nw; ++t) {
                            const double *r_ = Aw[t] + (int64_t)zw[t][h] * L + l0;
                            const double *s_ = Aw[t] + (int64_t)zw[t][h + 1] * L + l0;
                            a0 = _mm512_add_pd(a0, _mm512_add_pd(_mm512_loadu_pd(r_ +  0), _mm512_loadu_pd(s_ +  0)));
                            a1 = _mm512_add_pd(a1, _mm512_add_pd(_mm512_loadu_pd(r_ +  8), _mm512_loadu_pd(s_ +  8)));
                            a2 = _mm512_add_pd(a2, _mm512_add_pd(_mm512_loadu_pd(r_ + 16), _mm512_loadu_pd(s_ + 16)));
                            a3 = _mm512_add_pd(a3, _mm512_add_pd(_mm512_maskz_loadu_pd(m3, r_ + 24), _mm512_maskz_loadu_pd(m3, s_ + 24)));
                        }
                    } else {
                        for (int t = 0; t < nw; ++t) {
                            uint8_t zr = zw[t][h], zs = zw[t][h + 1];
                            const double *r_ = (zr != 255) ? (Aw[t] + (int64_t)zr * L + l0) : (mw[t] + l0);
                            const double *s_ = (zs != 255) ? (Aw[t] + (int64_t)zs * L + l0) : (mw[t] + l0);
                            a0 = _mm512_add_pd(a0, _mm512_add_pd(_mm512_loadu_pd(r_ +  0), _mm512_loadu_pd(s_ +  0)));
                            a1 = _mm512_add_pd(a1, _mm512_add_pd(_mm512_loadu_pd(r_ +  8), _mm512_loadu_pd(s_ +  8)));
                            a2 = _mm512_add_pd(a2, _mm512_add_pd(_mm512_loadu_pd(r_ + 16), _mm512_loadu_pd(s_ + 16)));
                            a3 = _mm512_add_pd(a3, _mm512_add_pd(_mm512_maskz_loadu_pd(m3, r_ + 24), _mm512_maskz_loadu_pd(m3, s_ + 24)));
                        }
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
        const double *Aw[8];
        const uint8_t *zw[8];
        const double *mw[8];
        int64_t w = 0;
        while (w < W) {
            int cnt = 0, grp_miss = 0;
            while (w < W && cnt < 8) {
                int64_t cw = c[w];
                if (c[w + 1] <= cw) { ++w; continue; }
                int w_miss = (obs != NULL && obs[w] < twoN);
                if (cnt > 0 && w_miss != grp_miss) break;
                grp_miss = w_miss;
                Aw[cnt] = A + cw * L;
                zw[cnt] = Z + w * H;
                mw[cnt] = w_miss ? (mean + w * L) : NULL;
                ++cnt;
                ++w;
            }
            if (cnt > 0) {
                hapla_right_grp_avx512(Aw, zw, mw, cnt, Q, i0, i1, L, grp_miss);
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

    #define HAPLA_L4_LOOP_C(LD_VEC, ADD_VEC, LD_TAIL, ADD_TAIL) do { \
        for (int64_t i = i_beg; i < i_end; ++i) { \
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

    #define HAPLA_L4_LOOP_M(LD_VEC, ADD_VEC, LD_TAIL, ADD_TAIL) do { \
        for (int64_t i = i_beg; i < i_end; ++i) { \
            const double * HAPLA_RESTRICT qi = Q + i * L + l0; \
            int64_t h = 2 * i; \
            uint8_t u; \
            LD_VEC; LD_TAIL; \
            u = z0[h];     HAPLA_L4_STEP((u != 255) ? (B0 + (int64_t)u * L) : m0p, ADD_VEC, ADD_TAIL); \
            u = z1[h];     HAPLA_L4_STEP((u != 255) ? (B1 + (int64_t)u * L) : m1p, ADD_VEC, ADD_TAIL); \
            u = z2[h];     HAPLA_L4_STEP((u != 255) ? (B2 + (int64_t)u * L) : m2p, ADD_VEC, ADD_TAIL); \
            u = z3[h];     HAPLA_L4_STEP((u != 255) ? (B3 + (int64_t)u * L) : m3p, ADD_VEC, ADD_TAIL); \
            u = z0[h + 1]; HAPLA_L4_STEP((u != 255) ? (B0 + (int64_t)u * L) : m0p, ADD_VEC, ADD_TAIL); \
            u = z1[h + 1]; HAPLA_L4_STEP((u != 255) ? (B1 + (int64_t)u * L) : m1p, ADD_VEC, ADD_TAIL); \
            u = z2[h + 1]; HAPLA_L4_STEP((u != 255) ? (B2 + (int64_t)u * L) : m2p, ADD_VEC, ADD_TAIL); \
            u = z3[h + 1]; HAPLA_L4_STEP((u != 255) ? (B3 + (int64_t)u * L) : m3p, ADD_VEC, ADD_TAIL); \
        } \
    } while (0)

    #define HAPLA_L4_LOOP(LD_VEC, ADD_VEC, LD_TAIL, ADD_TAIL) do { \
        if (!has_miss) { HAPLA_L4_LOOP_C(LD_VEC, ADD_VEC, LD_TAIL, ADD_TAIL); } \
        else { HAPLA_L4_LOOP_M(LD_VEC, ADD_VEC, LD_TAIL, ADD_TAIL); } \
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
    static void hapla_left_accum_4win_avx2(
        const uint8_t * HAPLA_RESTRICT Z,
        int64_t w0,
        int64_t H,
        const int64_t * HAPLA_RESTRICT c,
        const double * HAPLA_RESTRICT Q,
        double * HAPLA_RESTRICT A,
        double * HAPLA_RESTRICT miss4,
        int64_t i_beg,
        int64_t i_end,
        int64_t L,
        int has_miss
    ) {
        int64_t c0 = c[w0], c1 = c[w0 + 1], c2 = c[w0 + 2], c3 = c[w0 + 3];
        const uint8_t * HAPLA_RESTRICT z0 = Z + (w0 + 0) * H;
        const uint8_t * HAPLA_RESTRICT z1 = Z + (w0 + 1) * H;
        const uint8_t * HAPLA_RESTRICT z2 = Z + (w0 + 2) * H;
        const uint8_t * HAPLA_RESTRICT z3 = Z + (w0 + 3) * H;
        double *A0 = A + c0 * L, *A1 = A + c1 * L, *A2 = A + c2 * L, *A3 = A + c3 * L;
        double *M0 = miss4 ? (miss4 + 0 * L) : NULL;
        double *M1 = miss4 ? (miss4 + 1 * L) : NULL;
        double *M2 = miss4 ? (miss4 + 2 * L) : NULL;
        double *M3 = miss4 ? (miss4 + 3 * L) : NULL;
        for (int64_t l0 = 0; l0 < L; l0 += 32) {
            int64_t n = (L - l0 > 32) ? 32 : (L - l0);
            int64_t nv = n >> 2, rem = n & 3;
            double *B0 = A0 + l0, *B1 = A1 + l0, *B2 = A2 + l0, *B3 = A3 + l0;
            double *m0p = M0 ? (M0 + l0) : NULL, *m1p = M1 ? (M1 + l0) : NULL;
            double *m2p = M2 ? (M2 + l0) : NULL, *m3p = M3 ? (M3 + l0) : NULL;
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
    }

    HAPLA_TARGET_AVX2_FMA
    static void hapla_left_finalize_win_avx2(
        int64_t cw0, int64_t cw1, const double * HAPLA_RESTRICT p, const double * HAPLA_RESTRICT a,
        const double * HAPLA_RESTRICT sums, const double * HAPLA_RESTRICT miss_w,
        double * HAPLA_RESTRICT A, double * HAPLA_RESTRICT sw, int64_t L, int scale2
    ) {
        if (cw1 <= cw0) {
            if (scale2) memset(sw, 0, (size_t)L * sizeof(double));
            return;
        }
        if (!scale2) {
            for (int64_t k = cw0; k < cw1; ++k) {
                __m256d vpk = _mm256_set1_pd(p[k]), vak = _mm256_set1_pd(a[k]);
                double pk = p[k], ak = a[k];
                double * HAPLA_RESTRICT akp = A + k * L;
                int64_t l = 0;
                for (; l + 4 <= L; l += 4) {
                    __m256d vs = _mm256_loadu_pd(sums + l);
                    __m256d vw = _mm256_add_pd(vs, vs);
                    if (miss_w != NULL) vw = _mm256_sub_pd(vw, _mm256_loadu_pd(miss_w + l));
                    _mm256_storeu_pd(akp + l, _mm256_mul_pd(_mm256_fnmadd_pd(vpk, vw, _mm256_loadu_pd(akp + l)), vak));
                }
                for (; l < L; ++l) {
                    double vw = 2.0 * sums[l] - (miss_w != NULL ? miss_w[l] : 0.0);
                    akp[l] = (akp[l] - pk * vw) * ak;
                }
            }
        } else {
            memset(sw, 0, (size_t)L * sizeof(double));
            for (int64_t k = cw0; k < cw1; ++k) {
                __m256d vpk = _mm256_set1_pd(p[k]), vak = _mm256_set1_pd(a[k]);
                double pk = p[k], ak = a[k];
                double * HAPLA_RESTRICT akp = A + k * L;
                int64_t l = 0;
                for (; l + 4 <= L; l += 4) {
                    __m256d vs = _mm256_loadu_pd(sums + l);
                    __m256d vw = _mm256_add_pd(vs, vs);
                    if (miss_w != NULL) vw = _mm256_sub_pd(vw, _mm256_loadu_pd(miss_w + l));
                    __m256d v = _mm256_mul_pd(_mm256_mul_pd(_mm256_fnmadd_pd(vpk, vw, _mm256_loadu_pd(akp + l)), vak), vak);
                    _mm256_storeu_pd(akp + l, v);
                    _mm256_storeu_pd(sw + l, _mm256_fmadd_pd(vpk, v, _mm256_loadu_pd(sw + l)));
                }
                for (; l < L; ++l) {
                    double vw = 2.0 * sums[l] - (miss_w != NULL ? miss_w[l] : 0.0);
                    double v = ((akp[l] - pk * vw) * ak) * ak;
                    akp[l] = v;
                    sw[l] += pk * v;
                }
            }
        }
    }

    #undef HAPLA_L4_LOOP_C
    #undef HAPLA_L4_LOOP_M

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

    #define HAPLA_R8_LOOP_C(K, NV, T_LD, T_AD, T_ST) do { \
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

    #define HAPLA_R8_LOOP_M(K, NV, T_LD, T_AD, T_ST) do { \
        for (int64_t i = i0; i < i1; ++i) { \
            double * HAPLA_RESTRICT qi = Q + i * L + l0; \
            int64_t h = 2 * i; \
            HAPLA_R8_LD##NV; T_LD; \
            for (int t = 0; t < (K); ++t) { \
                uint8_t zr = zw[t][h], zs = zw[t][h + 1]; \
                const double *r_ = (zr != 255) ? (Aw[t] + (int64_t)zr * L + l0) : (mw[t] + l0); \
                const double *s_ = (zs != 255) ? (Aw[t] + (int64_t)zs * L + l0) : (mw[t] + l0); \
                HAPLA_R8_AD##NV; T_AD; \
            } \
            HAPLA_R8_ST##NV; T_ST; \
        } \
    } while (0)

    #define HAPLA_R8_LOOP(K, NV, T_LD, T_AD, T_ST) do { \
        if (!has_miss) { HAPLA_R8_LOOP_C(K, NV, T_LD, T_AD, T_ST); } \
        else { HAPLA_R8_LOOP_M(K, NV, T_LD, T_AD, T_ST); } \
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
        const double * const *mw,
        int nw,
        double * HAPLA_RESTRICT Q,
        int64_t i0,
        int64_t i1,
        int64_t L,
        int has_miss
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
    #undef HAPLA_R8_LOOP_C
    #undef HAPLA_R8_LOOP_M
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
        const double *mw[8];
        int64_t w = 0;
        while (w < W) {
            int cnt = 0, grp_miss = 0;
            while (w < W && cnt < 8) {
                int64_t cw = c[w];
                if (c[w + 1] <= cw) { ++w; continue; }
                int w_miss = (obs != NULL && obs[w] < twoN);
                if (cnt > 0 && w_miss != grp_miss) break;
                grp_miss = w_miss;
                Aw[cnt] = A + cw * L;
                zw[cnt] = Z + w * H;
                mw[cnt] = w_miss ? (mean + w * L) : NULL;
                ++cnt;
                ++w;
            }
            if (cnt > 0) {
                hapla_right_grp_avx2(Aw, zw, mw, cnt, Q, i0, i1, L, grp_miss);
            }
        }
    }
    #endif

    #undef HAPLA_LEFT_COMPLETE_BODY
    #undef HAPLA_LEFT_INCOMPLETE_BODY
    #undef HAPLA_RIGHT_TILE_BODY

    #if HAPLA_NEON
    // Widened ARM64 NEON (l0 += 30, 15 V-regs) handles up to L = 30 in one single pass
    #define HAPLA_LN_LD0 ((void)0)
    #define HAPLA_LN_LD1 float64x2_t q0 = vld1q_f64(qi + 0)
    #define HAPLA_LN_LD2 HAPLA_LN_LD1; float64x2_t q1 = vld1q_f64(qi + 2)
    #define HAPLA_LN_LD3 HAPLA_LN_LD2; float64x2_t q2 = vld1q_f64(qi + 4)
    #define HAPLA_LN_LD4 HAPLA_LN_LD3; float64x2_t q3 = vld1q_f64(qi + 6)
    #define HAPLA_LN_LD5 HAPLA_LN_LD4; float64x2_t q4 = vld1q_f64(qi + 8)
    #define HAPLA_LN_LD6 HAPLA_LN_LD5; float64x2_t q5 = vld1q_f64(qi + 10)
    #define HAPLA_LN_LD7 HAPLA_LN_LD6; float64x2_t q6 = vld1q_f64(qi + 12)
    #define HAPLA_LN_LD8 HAPLA_LN_LD7; float64x2_t q7 = vld1q_f64(qi + 14)
    #define HAPLA_LN_LD9 HAPLA_LN_LD8; float64x2_t q8 = vld1q_f64(qi + 16)
    #define HAPLA_LN_LD10 HAPLA_LN_LD9; float64x2_t q9 = vld1q_f64(qi + 18)
    #define HAPLA_LN_LD11 HAPLA_LN_LD10; float64x2_t q10 = vld1q_f64(qi + 20)
    #define HAPLA_LN_LD12 HAPLA_LN_LD11; float64x2_t q11 = vld1q_f64(qi + 22)
    #define HAPLA_LN_LD13 HAPLA_LN_LD12; float64x2_t q12 = vld1q_f64(qi + 24)
    #define HAPLA_LN_LD14 HAPLA_LN_LD13; float64x2_t q13 = vld1q_f64(qi + 26)
    #define HAPLA_LN_LD15 HAPLA_LN_LD14; float64x2_t q14 = vld1q_f64(qi + 28)

    #define HAPLA_LN_AD0(p_) ((void)0)
    #define HAPLA_LN_AD1(p_) vst1q_f64((p_) + 0, vaddq_f64(vld1q_f64((p_) + 0), q0))
    #define HAPLA_LN_AD2(p_) HAPLA_LN_AD1(p_); vst1q_f64((p_) + 2, vaddq_f64(vld1q_f64((p_) + 2), q1))
    #define HAPLA_LN_AD3(p_) HAPLA_LN_AD2(p_); vst1q_f64((p_) + 4, vaddq_f64(vld1q_f64((p_) + 4), q2))
    #define HAPLA_LN_AD4(p_) HAPLA_LN_AD3(p_); vst1q_f64((p_) + 6, vaddq_f64(vld1q_f64((p_) + 6), q3))
    #define HAPLA_LN_AD5(p_) HAPLA_LN_AD4(p_); vst1q_f64((p_) + 8, vaddq_f64(vld1q_f64((p_) + 8), q4))
    #define HAPLA_LN_AD6(p_) HAPLA_LN_AD5(p_); vst1q_f64((p_) + 10, vaddq_f64(vld1q_f64((p_) + 10), q5))
    #define HAPLA_LN_AD7(p_) HAPLA_LN_AD6(p_); vst1q_f64((p_) + 12, vaddq_f64(vld1q_f64((p_) + 12), q6))
    #define HAPLA_LN_AD8(p_) HAPLA_LN_AD7(p_); vst1q_f64((p_) + 14, vaddq_f64(vld1q_f64((p_) + 14), q7))
    #define HAPLA_LN_AD9(p_) HAPLA_LN_AD8(p_); vst1q_f64((p_) + 16, vaddq_f64(vld1q_f64((p_) + 16), q8))
    #define HAPLA_LN_AD10(p_) HAPLA_LN_AD9(p_); vst1q_f64((p_) + 18, vaddq_f64(vld1q_f64((p_) + 18), q9))
    #define HAPLA_LN_AD11(p_) HAPLA_LN_AD10(p_); vst1q_f64((p_) + 20, vaddq_f64(vld1q_f64((p_) + 20), q10))
    #define HAPLA_LN_AD12(p_) HAPLA_LN_AD11(p_); vst1q_f64((p_) + 22, vaddq_f64(vld1q_f64((p_) + 22), q11))
    #define HAPLA_LN_AD13(p_) HAPLA_LN_AD12(p_); vst1q_f64((p_) + 24, vaddq_f64(vld1q_f64((p_) + 24), q12))
    #define HAPLA_LN_AD14(p_) HAPLA_LN_AD13(p_); vst1q_f64((p_) + 26, vaddq_f64(vld1q_f64((p_) + 26), q13))
    #define HAPLA_LN_AD15(p_) HAPLA_LN_AD14(p_); vst1q_f64((p_) + 28, vaddq_f64(vld1q_f64((p_) + 28), q14))

    #define HAPLA_LN_STEP(P, NV, ADD_T) do { double *p_ = (P); HAPLA_LN_AD##NV(p_); ADD_T; } while (0)

    #define HAPLA_LN_LOOP_C(NV, LD_T, ADD_T) do { \
        for (int64_t i = i_beg; i < i_end; ++i) { \
            const double * HAPLA_RESTRICT qi = Q + i * L + l0; \
            int64_t h = 2 * i; \
            HAPLA_LN_LD##NV; LD_T; \
            HAPLA_LN_STEP(B0 + (int64_t)z0[h] * L, NV, ADD_T); \
            HAPLA_LN_STEP(B1 + (int64_t)z1[h] * L, NV, ADD_T); \
            HAPLA_LN_STEP(B2 + (int64_t)z2[h] * L, NV, ADD_T); \
            HAPLA_LN_STEP(B3 + (int64_t)z3[h] * L, NV, ADD_T); \
            HAPLA_LN_STEP(B0 + (int64_t)z0[h + 1] * L, NV, ADD_T); \
            HAPLA_LN_STEP(B1 + (int64_t)z1[h + 1] * L, NV, ADD_T); \
            HAPLA_LN_STEP(B2 + (int64_t)z2[h + 1] * L, NV, ADD_T); \
            HAPLA_LN_STEP(B3 + (int64_t)z3[h + 1] * L, NV, ADD_T); \
        } \
    } while (0)

    #define HAPLA_LN_LOOP_M(NV, LD_T, ADD_T) do { \
        for (int64_t i = i_beg; i < i_end; ++i) { \
            const double * HAPLA_RESTRICT qi = Q + i * L + l0; \
            int64_t h = 2 * i; \
            uint8_t u; \
            HAPLA_LN_LD##NV; LD_T; \
            u = z0[h];     HAPLA_LN_STEP((u != 255) ? (B0 + (int64_t)u * L) : m0p, NV, ADD_T); \
            u = z1[h];     HAPLA_LN_STEP((u != 255) ? (B1 + (int64_t)u * L) : m1p, NV, ADD_T); \
            u = z2[h];     HAPLA_LN_STEP((u != 255) ? (B2 + (int64_t)u * L) : m2p, NV, ADD_T); \
            u = z3[h];     HAPLA_LN_STEP((u != 255) ? (B3 + (int64_t)u * L) : m3p, NV, ADD_T); \
            u = z0[h + 1]; HAPLA_LN_STEP((u != 255) ? (B0 + (int64_t)u * L) : m0p, NV, ADD_T); \
            u = z1[h + 1]; HAPLA_LN_STEP((u != 255) ? (B1 + (int64_t)u * L) : m1p, NV, ADD_T); \
            u = z2[h + 1]; HAPLA_LN_STEP((u != 255) ? (B2 + (int64_t)u * L) : m2p, NV, ADD_T); \
            u = z3[h + 1]; HAPLA_LN_STEP((u != 255) ? (B3 + (int64_t)u * L) : m3p, NV, ADD_T); \
        } \
    } while (0)

    #define HAPLA_LN_DISP(NV, OFF) do { \
        if (!rem) { \
            if (!has_miss) { HAPLA_LN_LOOP_C(NV, (void)0, (void)0); } \
            else { HAPLA_LN_LOOP_M(NV, (void)0, (void)0); } \
        } else { \
            if (!has_miss) { HAPLA_LN_LOOP_C(NV, double qs = qi[OFF], p_[OFF] += qs); } \
            else { HAPLA_LN_LOOP_M(NV, double qs = qi[OFF], p_[OFF] += qs); } \
        } \
    } while (0)

    static void hapla_left_accum_4win_neon(
        const uint8_t * HAPLA_RESTRICT Z,
        int64_t w0,
        int64_t H,
        const int64_t * HAPLA_RESTRICT c,
        const double * HAPLA_RESTRICT Q,
        double * HAPLA_RESTRICT A,
        double * HAPLA_RESTRICT miss4,
        int64_t i_beg,
        int64_t i_end,
        int64_t L,
        int has_miss
    ) {
        int64_t c0 = c[w0], c1 = c[w0 + 1], c2 = c[w0 + 2], c3 = c[w0 + 3];
        const uint8_t * HAPLA_RESTRICT z0 = Z + (w0 + 0) * H;
        const uint8_t * HAPLA_RESTRICT z1 = Z + (w0 + 1) * H;
        const uint8_t * HAPLA_RESTRICT z2 = Z + (w0 + 2) * H;
        const uint8_t * HAPLA_RESTRICT z3 = Z + (w0 + 3) * H;
        double *A0 = A + c0 * L, *A1 = A + c1 * L, *A2 = A + c2 * L, *A3 = A + c3 * L;
        double *M0 = miss4 ? (miss4 + 0 * L) : NULL;
        double *M1 = miss4 ? (miss4 + 1 * L) : NULL;
        double *M2 = miss4 ? (miss4 + 2 * L) : NULL;
        double *M3 = miss4 ? (miss4 + 3 * L) : NULL;
        for (int64_t l0 = 0; l0 < L; l0 += 30) {
            int64_t n = (L - l0 > 30) ? 30 : (L - l0);
            int64_t nv = n >> 1, rem = n & 1;
            double *B0 = A0 + l0, *B1 = A1 + l0, *B2 = A2 + l0, *B3 = A3 + l0;
            double *m0p = M0 ? (M0 + l0) : NULL, *m1p = M1 ? (M1 + l0) : NULL;
            double *m2p = M2 ? (M2 + l0) : NULL, *m3p = M3 ? (M3 + l0) : NULL;
            switch (nv) {
                case 15:
                    if (!has_miss) { HAPLA_LN_LOOP_C(15, (void)0, (void)0); }
                    else { HAPLA_LN_LOOP_M(15, (void)0, (void)0); }
                    break;
                case 14: HAPLA_LN_DISP(14, 28); break;
                case 13: HAPLA_LN_DISP(13, 26); break;
                case 12: HAPLA_LN_DISP(12, 24); break;
                case 11: HAPLA_LN_DISP(11, 22); break;
                case 10: HAPLA_LN_DISP(10, 20); break;
                case 9: HAPLA_LN_DISP(9, 18); break;
                case 8: HAPLA_LN_DISP(8, 16); break;
                case 7: HAPLA_LN_DISP(7, 14); break;
                case 6: HAPLA_LN_DISP(6, 12); break;
                case 5: HAPLA_LN_DISP(5, 10); break;
                case 4: HAPLA_LN_DISP(4, 8); break;
                case 3: HAPLA_LN_DISP(3, 6); break;
                case 2: HAPLA_LN_DISP(2, 4); break;
                case 1: HAPLA_LN_DISP(1, 2); break;
                default:
                    if (rem) {
                        if (!has_miss) { HAPLA_LN_LOOP_C(0, double qs = qi[0], p_[0] += qs); }
                        else { HAPLA_LN_LOOP_M(0, double qs = qi[0], p_[0] += qs); }
                    }
                    break;
            }
        }
    }

    static void hapla_left_finalize_win_neon(
        int64_t cw0, int64_t cw1, const double * HAPLA_RESTRICT p, const double * HAPLA_RESTRICT a,
        const double * HAPLA_RESTRICT sums, const double * HAPLA_RESTRICT miss_w,
        double * HAPLA_RESTRICT A, double * HAPLA_RESTRICT sw, int64_t L, int scale2
    ) {
        if (cw1 <= cw0) {
            if (scale2) memset(sw, 0, (size_t)L * sizeof(double));
            return;
        }
        if (!scale2) {
            for (int64_t k = cw0; k < cw1; ++k) {
                float64x2_t vpk = vdupq_n_f64(p[k]), vak = vdupq_n_f64(a[k]);
                double pk = p[k], ak = a[k];
                double * HAPLA_RESTRICT akp = A + k * L;
                int64_t l = 0;
                for (; l + 2 <= L; l += 2) {
                    float64x2_t vs = vld1q_f64(sums + l);
                    float64x2_t vw = vaddq_f64(vs, vs);
                    if (miss_w != NULL) vw = vsubq_f64(vw, vld1q_f64(miss_w + l));
                    vst1q_f64(akp + l, vmulq_f64(vfmsq_f64(vld1q_f64(akp + l), vpk, vw), vak));
                }
                for (; l < L; ++l) {
                    double vw = 2.0 * sums[l] - (miss_w != NULL ? miss_w[l] : 0.0);
                    akp[l] = (akp[l] - pk * vw) * ak;
                }
            }
        } else {
            memset(sw, 0, (size_t)L * sizeof(double));
            for (int64_t k = cw0; k < cw1; ++k) {
                float64x2_t vpk = vdupq_n_f64(p[k]), vak = vdupq_n_f64(a[k]);
                double pk = p[k], ak = a[k];
                double * HAPLA_RESTRICT akp = A + k * L;
                int64_t l = 0;
                for (; l + 2 <= L; l += 2) {
                    float64x2_t vs = vld1q_f64(sums + l);
                    float64x2_t vw = vaddq_f64(vs, vs);
                    if (miss_w != NULL) vw = vsubq_f64(vw, vld1q_f64(miss_w + l));
                    float64x2_t v = vmulq_f64(vmulq_f64(vfmsq_f64(vld1q_f64(akp + l), vpk, vw), vak), vak);
                    vst1q_f64(akp + l, v);
                    vst1q_f64(sw + l, vfmaq_f64(vld1q_f64(sw + l), vpk, v));
                }
                for (; l < L; ++l) {
                    double vw = 2.0 * sums[l] - (miss_w != NULL ? miss_w[l] : 0.0);
                    double v = ((akp[l] - pk * vw) * ak) * ak;
                    akp[l] = v;
                    sw[l] += pk * v;
                }
            }
        }
    }

    #undef HAPLA_LN_LD0
    #undef HAPLA_LN_LD1
    #undef HAPLA_LN_LD2
    #undef HAPLA_LN_LD3
    #undef HAPLA_LN_LD4
    #undef HAPLA_LN_LD5
    #undef HAPLA_LN_LD6
    #undef HAPLA_LN_LD7
    #undef HAPLA_LN_LD8
    #undef HAPLA_LN_LD9
    #undef HAPLA_LN_LD10
    #undef HAPLA_LN_LD11
    #undef HAPLA_LN_LD12
    #undef HAPLA_LN_LD13
    #undef HAPLA_LN_LD14
    #undef HAPLA_LN_LD15
    #undef HAPLA_LN_AD0
    #undef HAPLA_LN_AD1
    #undef HAPLA_LN_AD2
    #undef HAPLA_LN_AD3
    #undef HAPLA_LN_AD4
    #undef HAPLA_LN_AD5
    #undef HAPLA_LN_AD6
    #undef HAPLA_LN_AD7
    #undef HAPLA_LN_AD8
    #undef HAPLA_LN_AD9
    #undef HAPLA_LN_AD10
    #undef HAPLA_LN_AD11
    #undef HAPLA_LN_AD12
    #undef HAPLA_LN_AD13
    #undef HAPLA_LN_AD14
    #undef HAPLA_LN_AD15
    #undef HAPLA_LN_STEP
    #undef HAPLA_LN_LOOP_C
    #undef HAPLA_LN_LOOP_M
    #undef HAPLA_LN_DISP

    #define HAPLA_RN_LD0 ((void)0)
    #define HAPLA_RN_LD1 float64x2_t a0 = vld1q_f64(qi + 0)
    #define HAPLA_RN_LD2 HAPLA_RN_LD1; float64x2_t a1 = vld1q_f64(qi + 2)
    #define HAPLA_RN_LD3 HAPLA_RN_LD2; float64x2_t a2 = vld1q_f64(qi + 4)
    #define HAPLA_RN_LD4 HAPLA_RN_LD3; float64x2_t a3 = vld1q_f64(qi + 6)
    #define HAPLA_RN_LD5 HAPLA_RN_LD4; float64x2_t a4 = vld1q_f64(qi + 8)
    #define HAPLA_RN_LD6 HAPLA_RN_LD5; float64x2_t a5 = vld1q_f64(qi + 10)
    #define HAPLA_RN_LD7 HAPLA_RN_LD6; float64x2_t a6 = vld1q_f64(qi + 12)
    #define HAPLA_RN_LD8 HAPLA_RN_LD7; float64x2_t a7 = vld1q_f64(qi + 14)
    #define HAPLA_RN_LD9 HAPLA_RN_LD8; float64x2_t a8 = vld1q_f64(qi + 16)
    #define HAPLA_RN_LD10 HAPLA_RN_LD9; float64x2_t a9 = vld1q_f64(qi + 18)
    #define HAPLA_RN_LD11 HAPLA_RN_LD10; float64x2_t a10 = vld1q_f64(qi + 20)
    #define HAPLA_RN_LD12 HAPLA_RN_LD11; float64x2_t a11 = vld1q_f64(qi + 22)
    #define HAPLA_RN_LD13 HAPLA_RN_LD12; float64x2_t a12 = vld1q_f64(qi + 24)
    #define HAPLA_RN_LD14 HAPLA_RN_LD13; float64x2_t a13 = vld1q_f64(qi + 26)
    #define HAPLA_RN_LD15 HAPLA_RN_LD14; float64x2_t a14 = vld1q_f64(qi + 28)

    #define HAPLA_RN_AD0 ((void)0)
    #define HAPLA_RN_AD1 a0 = vaddq_f64(a0, vaddq_f64(vld1q_f64(r_ + 0), vld1q_f64(s_ + 0)))
    #define HAPLA_RN_AD2 HAPLA_RN_AD1; a1 = vaddq_f64(a1, vaddq_f64(vld1q_f64(r_ + 2), vld1q_f64(s_ + 2)))
    #define HAPLA_RN_AD3 HAPLA_RN_AD2; a2 = vaddq_f64(a2, vaddq_f64(vld1q_f64(r_ + 4), vld1q_f64(s_ + 4)))
    #define HAPLA_RN_AD4 HAPLA_RN_AD3; a3 = vaddq_f64(a3, vaddq_f64(vld1q_f64(r_ + 6), vld1q_f64(s_ + 6)))
    #define HAPLA_RN_AD5 HAPLA_RN_AD4; a4 = vaddq_f64(a4, vaddq_f64(vld1q_f64(r_ + 8), vld1q_f64(s_ + 8)))
    #define HAPLA_RN_AD6 HAPLA_RN_AD5; a5 = vaddq_f64(a5, vaddq_f64(vld1q_f64(r_ + 10), vld1q_f64(s_ + 10)))
    #define HAPLA_RN_AD7 HAPLA_RN_AD6; a6 = vaddq_f64(a6, vaddq_f64(vld1q_f64(r_ + 12), vld1q_f64(s_ + 12)))
    #define HAPLA_RN_AD8 HAPLA_RN_AD7; a7 = vaddq_f64(a7, vaddq_f64(vld1q_f64(r_ + 14), vld1q_f64(s_ + 14)))
    #define HAPLA_RN_AD9 HAPLA_RN_AD8; a8 = vaddq_f64(a8, vaddq_f64(vld1q_f64(r_ + 16), vld1q_f64(s_ + 16)))
    #define HAPLA_RN_AD10 HAPLA_RN_AD9; a9 = vaddq_f64(a9, vaddq_f64(vld1q_f64(r_ + 18), vld1q_f64(s_ + 18)))
    #define HAPLA_RN_AD11 HAPLA_RN_AD10; a10 = vaddq_f64(a10, vaddq_f64(vld1q_f64(r_ + 20), vld1q_f64(s_ + 20)))
    #define HAPLA_RN_AD12 HAPLA_RN_AD11; a11 = vaddq_f64(a11, vaddq_f64(vld1q_f64(r_ + 22), vld1q_f64(s_ + 22)))
    #define HAPLA_RN_AD13 HAPLA_RN_AD12; a12 = vaddq_f64(a12, vaddq_f64(vld1q_f64(r_ + 24), vld1q_f64(s_ + 24)))
    #define HAPLA_RN_AD14 HAPLA_RN_AD13; a13 = vaddq_f64(a13, vaddq_f64(vld1q_f64(r_ + 26), vld1q_f64(s_ + 26)))
    #define HAPLA_RN_AD15 HAPLA_RN_AD14; a14 = vaddq_f64(a14, vaddq_f64(vld1q_f64(r_ + 28), vld1q_f64(s_ + 28)))

    #define HAPLA_RN_ST0 ((void)0)
    #define HAPLA_RN_ST1 vst1q_f64(qi + 0, a0)
    #define HAPLA_RN_ST2 HAPLA_RN_ST1; vst1q_f64(qi + 2, a1)
    #define HAPLA_RN_ST3 HAPLA_RN_ST2; vst1q_f64(qi + 4, a2)
    #define HAPLA_RN_ST4 HAPLA_RN_ST3; vst1q_f64(qi + 6, a3)
    #define HAPLA_RN_ST5 HAPLA_RN_ST4; vst1q_f64(qi + 8, a4)
    #define HAPLA_RN_ST6 HAPLA_RN_ST5; vst1q_f64(qi + 10, a5)
    #define HAPLA_RN_ST7 HAPLA_RN_ST6; vst1q_f64(qi + 12, a6)
    #define HAPLA_RN_ST8 HAPLA_RN_ST7; vst1q_f64(qi + 14, a7)
    #define HAPLA_RN_ST9 HAPLA_RN_ST8; vst1q_f64(qi + 16, a8)
    #define HAPLA_RN_ST10 HAPLA_RN_ST9; vst1q_f64(qi + 18, a9)
    #define HAPLA_RN_ST11 HAPLA_RN_ST10; vst1q_f64(qi + 20, a10)
    #define HAPLA_RN_ST12 HAPLA_RN_ST11; vst1q_f64(qi + 22, a11)
    #define HAPLA_RN_ST13 HAPLA_RN_ST12; vst1q_f64(qi + 24, a12)
    #define HAPLA_RN_ST14 HAPLA_RN_ST13; vst1q_f64(qi + 26, a13)
    #define HAPLA_RN_ST15 HAPLA_RN_ST14; vst1q_f64(qi + 28, a14)

    #define HAPLA_RN_LOOP_C_N(NV, T_LD, T_AD, T_ST, NW_EXPR) do { \
        for (int64_t i = i0; i < i1; ++i) { \
            double * HAPLA_RESTRICT qi = Q + i * L + l0; \
            int64_t h = 2 * i; \
            HAPLA_RN_LD##NV; T_LD; \
            for (int t = 0; t < (NW_EXPR); ++t) { \
                const double *r_ = Aw[t] + (int64_t)zw[t][h] * L + l0; \
                const double *s_ = Aw[t] + (int64_t)zw[t][h + 1] * L + l0; \
                HAPLA_RN_AD##NV; T_AD; \
            } \
            HAPLA_RN_ST##NV; T_ST; \
        } \
    } while (0)

    #define HAPLA_RN_LOOP_C(NV, T_LD, T_AD, T_ST) do { \
        if (nw == 8) { HAPLA_RN_LOOP_C_N(NV, T_LD, T_AD, T_ST, 8); } \
        else { HAPLA_RN_LOOP_C_N(NV, T_LD, T_AD, T_ST, nw); } \
    } while (0)

    #define HAPLA_RN_LOOP_M_N(NV, T_LD, T_AD, T_ST, NW_EXPR) do { \
        for (int64_t i = i0; i < i1; ++i) { \
            double * HAPLA_RESTRICT qi = Q + i * L + l0; \
            int64_t h = 2 * i; \
            HAPLA_RN_LD##NV; T_LD; \
            for (int t = 0; t < (NW_EXPR); ++t) { \
                uint8_t zr = zw[t][h], zs = zw[t][h + 1]; \
                const double *r_ = (zr != 255) ? (Aw[t] + (int64_t)zr * L + l0) : (mw[t] + l0); \
                const double *s_ = (zs != 255) ? (Aw[t] + (int64_t)zs * L + l0) : (mw[t] + l0); \
                HAPLA_RN_AD##NV; T_AD; \
            } \
            HAPLA_RN_ST##NV; T_ST; \
        } \
    } while (0)

    #define HAPLA_RN_LOOP_M(NV, T_LD, T_AD, T_ST) do { \
        if (nw == 8) { HAPLA_RN_LOOP_M_N(NV, T_LD, T_AD, T_ST, 8); } \
        else { HAPLA_RN_LOOP_M_N(NV, T_LD, T_AD, T_ST, nw); } \
    } while (0)

    #define HAPLA_RN_DISP(NV, OFF) do { \
        if (!rem) { \
            if (!has_miss) { HAPLA_RN_LOOP_C(NV, (void)0, (void)0, (void)0); } \
            else { HAPLA_RN_LOOP_M(NV, (void)0, (void)0, (void)0); } \
        } else { \
            if (!has_miss) { HAPLA_RN_LOOP_C(NV, double as_ = qi[OFF], as_ += r_[OFF] + s_[OFF], qi[OFF] = as_); } \
            else { HAPLA_RN_LOOP_M(NV, double as_ = qi[OFF], as_ += r_[OFF] + s_[OFF], qi[OFF] = as_); } \
        } \
    } while (0)

    static inline void hapla_right_grp_neon(
        const double * const *Aw,
        const uint8_t * const *zw,
        const double * const *mw,
        int nw,
        double * HAPLA_RESTRICT Q,
        int64_t i0,
        int64_t i1,
        int64_t L,
        int has_miss
    ) {
        for (int64_t l0 = 0; l0 < L; l0 += 30) {
            int64_t n = (L - l0 > 30) ? 30 : (L - l0);
            int64_t nv = n >> 1, rem = n & 1;
            switch (nv) {
                case 15:
                    if (!has_miss) { HAPLA_RN_LOOP_C(15, (void)0, (void)0, (void)0); }
                    else { HAPLA_RN_LOOP_M(15, (void)0, (void)0, (void)0); }
                    break;
                case 14: HAPLA_RN_DISP(14, 28); break;
                case 13: HAPLA_RN_DISP(13, 26); break;
                case 12: HAPLA_RN_DISP(12, 24); break;
                case 11: HAPLA_RN_DISP(11, 22); break;
                case 10: HAPLA_RN_DISP(10, 20); break;
                case 9: HAPLA_RN_DISP(9, 18); break;
                case 8: HAPLA_RN_DISP(8, 16); break;
                case 7: HAPLA_RN_DISP(7, 14); break;
                case 6: HAPLA_RN_DISP(6, 12); break;
                case 5: HAPLA_RN_DISP(5, 10); break;
                case 4: HAPLA_RN_DISP(4, 8); break;
                case 3: HAPLA_RN_DISP(3, 6); break;
                case 2: HAPLA_RN_DISP(2, 4); break;
                case 1: HAPLA_RN_DISP(1, 2); break;
                default:
                    if (rem) {
                        if (!has_miss) { HAPLA_RN_LOOP_C(0, double as_ = qi[0], as_ += r_[0] + s_[0], qi[0] = as_); }
                        else { HAPLA_RN_LOOP_M(0, double as_ = qi[0], as_ += r_[0] + s_[0], qi[0] = as_); }
                    }
                    break;
            }
        }
    }

    #undef HAPLA_RN_LD0
    #undef HAPLA_RN_LD1
    #undef HAPLA_RN_LD2
    #undef HAPLA_RN_LD3
    #undef HAPLA_RN_LD4
    #undef HAPLA_RN_LD5
    #undef HAPLA_RN_LD6
    #undef HAPLA_RN_LD7
    #undef HAPLA_RN_LD8
    #undef HAPLA_RN_LD9
    #undef HAPLA_RN_LD10
    #undef HAPLA_RN_LD11
    #undef HAPLA_RN_LD12
    #undef HAPLA_RN_LD13
    #undef HAPLA_RN_LD14
    #undef HAPLA_RN_LD15
    #undef HAPLA_RN_AD0
    #undef HAPLA_RN_AD1
    #undef HAPLA_RN_AD2
    #undef HAPLA_RN_AD3
    #undef HAPLA_RN_AD4
    #undef HAPLA_RN_AD5
    #undef HAPLA_RN_AD6
    #undef HAPLA_RN_AD7
    #undef HAPLA_RN_AD8
    #undef HAPLA_RN_AD9
    #undef HAPLA_RN_AD10
    #undef HAPLA_RN_AD11
    #undef HAPLA_RN_AD12
    #undef HAPLA_RN_AD13
    #undef HAPLA_RN_AD14
    #undef HAPLA_RN_AD15
    #undef HAPLA_RN_ST0
    #undef HAPLA_RN_ST1
    #undef HAPLA_RN_ST2
    #undef HAPLA_RN_ST3
    #undef HAPLA_RN_ST4
    #undef HAPLA_RN_ST5
    #undef HAPLA_RN_ST6
    #undef HAPLA_RN_ST7
    #undef HAPLA_RN_ST8
    #undef HAPLA_RN_ST9
    #undef HAPLA_RN_ST10
    #undef HAPLA_RN_ST11
    #undef HAPLA_RN_ST12
    #undef HAPLA_RN_ST13
    #undef HAPLA_RN_ST14
    #undef HAPLA_RN_ST15
    #undef HAPLA_RN_LOOP_C_N
    #undef HAPLA_RN_LOOP_M_N
    #undef HAPLA_RN_LOOP_C
    #undef HAPLA_RN_LOOP_M
    #undef HAPLA_RN_DISP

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
        const double *mw[8];
        int64_t w = 0;
        while (w < W) {
            int cnt = 0, grp_miss = 0;
            while (w < W && cnt < 8) {
                int64_t cw = c[w];
                if (c[w + 1] <= cw) { ++w; continue; }
                int w_miss = (obs != NULL && obs[w] < twoN);
                if (cnt > 0 && w_miss != grp_miss) break;
                grp_miss = w_miss;
                Aw[cnt] = A + cw * L;
                zw[cnt] = Z + w * H;
                mw[cnt] = w_miss ? (mean + w * L) : NULL;
                ++cnt;
                ++w;
            }
            if (cnt > 0) {
                hapla_right_grp_neon(Aw, zw, mw, cnt, Q, i0, i1, L, grp_miss);
            }
        }
    }
    #endif

    static inline void hapla_left_accum_1win(
        const uint8_t * HAPLA_RESTRICT zw,
        int64_t cw0,
        const double * HAPLA_RESTRICT Q,
        double * HAPLA_RESTRICT A,
        double * HAPLA_RESTRICT miss_w,
        int64_t i_beg,
        int64_t i_end,
        int64_t L,
        int has_miss
    ) {
        double * HAPLA_RESTRICT Aw = A + cw0 * L;
        if (!has_miss) {
            for (int64_t i = i_beg; i < i_end; ++i) {
                const double * HAPLA_RESTRICT qi = Q + i * L;
                uint8_t r = zw[2 * i], s = zw[2 * i + 1];
                if (r == s) {
                    double * HAPLA_RESTRICT ar = Aw + (int64_t)r * L;
                    for (int64_t l = 0; l < L; ++l) ar[l] += 2.0 * qi[l];
                } else {
                    double * HAPLA_RESTRICT ar = Aw + (int64_t)r * L;
                    double * HAPLA_RESTRICT as_ = Aw + (int64_t)s * L;
                    for (int64_t l = 0; l < L; ++l) {
                        double v = qi[l];
                        ar[l] += v;
                        as_[l] += v;
                    }
                }
            }
        } else {
            for (int64_t i = i_beg; i < i_end; ++i) {
                const double * HAPLA_RESTRICT qi = Q + i * L;
                uint8_t r = zw[2 * i], s = zw[2 * i + 1];
                double *ar = (r != 255) ? (Aw + (int64_t)r * L) : miss_w;
                double *as_ = (s != 255) ? (Aw + (int64_t)s * L) : miss_w;
                if (ar == as_) {
                    for (int64_t l = 0; l < L; ++l) ar[l] += 2.0 * qi[l];
                } else {
                    for (int64_t l = 0; l < L; ++l) {
                        double v = qi[l];
                        ar[l] += v;
                        as_[l] += v;
                    }
                }
            }
        }
    }

    static inline void hapla_left_accum_4win(
        const uint8_t * HAPLA_RESTRICT Z,
        int64_t w0,
        int64_t H,
        const int64_t * HAPLA_RESTRICT c,
        const double * HAPLA_RESTRICT Q,
        double * HAPLA_RESTRICT A,
        double * HAPLA_RESTRICT miss4,
        int64_t i_beg,
        int64_t i_end,
        int64_t L,
        int has_miss,
        int isa
    ) {
        (void)isa;
        #if HAPLA_AVX512
        if (isa >= 2) {
            hapla_left_accum_4win_avx512(Z, w0, H, c, Q, A, miss4, i_beg, i_end, L, has_miss);
            return;
        }
        #endif
        #if HAPLA_AVX2_FMA
        if (isa >= 1) {
            hapla_left_accum_4win_avx2(Z, w0, H, c, Q, A, miss4, i_beg, i_end, L, has_miss);
            return;
        }
        #endif
        #if HAPLA_NEON
        hapla_left_accum_4win_neon(Z, w0, H, c, Q, A, miss4, i_beg, i_end, L, has_miss);
        return;
        #else
        for (int64_t t = 0; t < 4; ++t) {
            hapla_left_accum_1win(
                Z + (w0 + t) * H, c[w0 + t], Q, A,
                has_miss ? (miss4 + t * L) : NULL, i_beg, i_end, L, has_miss
            );
        }
        #endif
    }

    static inline void hapla_left_finalize_win(
        int64_t cw0, int64_t cw1, const double * HAPLA_RESTRICT p, const double * HAPLA_RESTRICT a,
        const double * HAPLA_RESTRICT sums, const double * HAPLA_RESTRICT miss_w,
        double * HAPLA_RESTRICT A, double * HAPLA_RESTRICT sw, int64_t L, int scale2, int isa
    ) {
        (void)isa;
        #if HAPLA_AVX512
        if (isa >= 2) {
            hapla_left_finalize_win_avx512(cw0, cw1, p, a, sums, miss_w, A, sw, L, scale2);
            return;
        }
        #endif
        #if HAPLA_AVX2_FMA
        if (isa >= 1) {
            hapla_left_finalize_win_avx2(cw0, cw1, p, a, sums, miss_w, A, sw, L, scale2);
            return;
        }
        #endif
        #if HAPLA_NEON
        hapla_left_finalize_win_neon(cw0, cw1, p, a, sums, miss_w, A, sw, L, scale2);
        return;
        #else
        if (cw1 <= cw0) {
            if (scale2) memset(sw, 0, (size_t)L * sizeof(double));
            return;
        }
        if (!scale2) {
            for (int64_t k = cw0; k < cw1; ++k) {
                double pk = p[k], ak = a[k];
                double * HAPLA_RESTRICT akp = A + k * L;
                for (int64_t l = 0; l < L; ++l) {
                    double vw = 2.0 * sums[l] - (miss_w != NULL ? miss_w[l] : 0.0);
                    akp[l] = (akp[l] - pk * vw) * ak;
                }
            }
        } else {
            memset(sw, 0, (size_t)L * sizeof(double));
            for (int64_t k = cw0; k < cw1; ++k) {
                double pk = p[k], ak = a[k];
                double * HAPLA_RESTRICT akp = A + k * L;
                for (int64_t l = 0; l < L; ++l) {
                    double vw = 2.0 * sums[l] - (miss_w != NULL ? miss_w[l] : 0.0);
                    double v = ((akp[l] - pk * vw) * ak) * ak;
                    akp[l] = v;
                    sw[l] += pk * v;
                }
            }
        }
        #endif
    }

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
        memset(A + c[w0] * L, 0, (size_t)(c[w0 + 4] - c[w0]) * (size_t)L * sizeof(double));
        hapla_left_accum_4win(Z, w0, H, c, Q, A, NULL, 0, N, L, 0, isa);
        for (int64_t t = 0; t < 4; ++t) {
            int64_t w = w0 + t;
            hapla_left_finalize_win(
                c[w], c[w + 1], p, a, sums, NULL, A, scale2 ? (sw + w * L) : NULL, L, scale2, isa
            );
        }
    }

    static inline void hapla_left_miss_4win(
        const uint8_t * HAPLA_RESTRICT Z, int64_t w0, int64_t H,
        const int64_t * HAPLA_RESTRICT c, const int64_t * HAPLA_RESTRICT obs,
        const double * HAPLA_RESTRICT p, const double * HAPLA_RESTRICT a,
        const double * HAPLA_RESTRICT Q, const double * HAPLA_RESTRICT sums,
        double * HAPLA_RESTRICT A, double * HAPLA_RESTRICT miss4,
        double * HAPLA_RESTRICT sw, int64_t N, int64_t L, int scale2, int isa
    ) {
        memset(A + c[w0] * L, 0, (size_t)(c[w0 + 4] - c[w0]) * (size_t)L * sizeof(double));
        memset(miss4, 0, (size_t)(4 * L) * sizeof(double));
        hapla_left_accum_4win(Z, w0, H, c, Q, A, miss4, 0, N, L, 1, isa);
        for (int64_t t = 0; t < 4; ++t) {
            int64_t w = w0 + t;
            if (obs[w] == 0) {
                memset(A + c[w] * L, 0, (size_t)(c[w + 1] - c[w]) * (size_t)L * sizeof(double));
                if (scale2) memset(sw + w * L, 0, (size_t)L * sizeof(double));
            } else {
                const double *mw = (obs[w] < H) ? (miss4 + t * L) : NULL;
                hapla_left_finalize_win(
                    c[w], c[w + 1], p, a, sums, mw, A, scale2 ? (sw + w * L) : NULL, L, scale2, isa
                );
            }
        }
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

    HAPLA_TARGET_AVX512_INL
    static inline uint32_t hapla_ibs_pair_avx512(
        const uint8_t * HAPLA_RESTRICT r0, const uint8_t * HAPLA_RESTRICT s0,
        const uint8_t * HAPLA_RESTRICT a0, const uint8_t * HAPLA_RESTRICT b0,
        int64_t Bv, __mmask64 tm, int masked
    ) {
        const __m512i vone = _mm512_set1_epi8(1);
        const __m512i v255 = _mm512_set1_epi8((char)255);
        __m512i acc = _mm512_setzero_si512();
        for (int64_t w = 0; w < Bv; w += 64) {
            __m512i vr = _mm512_loadu_si512((const void *)(r0 + w));
            __m512i vs = _mm512_loadu_si512((const void *)(s0 + w));
            __m512i va = _mm512_loadu_si512((const void *)(a0 + w));
            __m512i vb = _mm512_loadu_si512((const void *)(b0 + w));
            if (!masked) {
                acc = _mm512_mask_add_epi8(acc, _mm512_cmpeq_epu8_mask(vr, va), acc, vone);
                acc = _mm512_mask_add_epi8(acc, _mm512_cmpeq_epu8_mask(vr, vb), acc, vone);
                acc = _mm512_mask_add_epi8(acc, _mm512_cmpeq_epu8_mask(vs, va), acc, vone);
                acc = _mm512_mask_add_epi8(acc, _mm512_cmpeq_epu8_mask(vs, vb), acc, vone);
            } else {
                __mmask64 mr = _mm512_cmpneq_epu8_mask(vr, v255);
                __mmask64 ms = _mm512_cmpneq_epu8_mask(vs, v255);
                acc = _mm512_mask_add_epi8(acc, _mm512_mask_cmpeq_epu8_mask(mr, vr, va), acc, vone);
                acc = _mm512_mask_add_epi8(acc, _mm512_mask_cmpeq_epu8_mask(mr, vr, vb), acc, vone);
                acc = _mm512_mask_add_epi8(acc, _mm512_mask_cmpeq_epu8_mask(ms, vs, va), acc, vone);
                acc = _mm512_mask_add_epi8(acc, _mm512_mask_cmpeq_epu8_mask(ms, vs, vb), acc, vone);
            }
        }
        if (tm) {
            __m512i vr = _mm512_maskz_loadu_epi8(tm, r0 + Bv);
            __m512i vs = _mm512_maskz_loadu_epi8(tm, s0 + Bv);
            __m512i va = _mm512_maskz_loadu_epi8(tm, a0 + Bv);
            __m512i vb = _mm512_maskz_loadu_epi8(tm, b0 + Bv);
            __mmask64 mr = masked ? _mm512_mask_cmpneq_epu8_mask(tm, vr, v255) : tm;
            __mmask64 ms = masked ? _mm512_mask_cmpneq_epu8_mask(tm, vs, v255) : tm;
            acc = _mm512_mask_add_epi8(acc, _mm512_mask_cmpeq_epu8_mask(mr, vr, va), acc, vone);
            acc = _mm512_mask_add_epi8(acc, _mm512_mask_cmpeq_epu8_mask(mr, vr, vb), acc, vone);
            acc = _mm512_mask_add_epi8(acc, _mm512_mask_cmpeq_epu8_mask(ms, vs, va), acc, vone);
            acc = _mm512_mask_add_epi8(acc, _mm512_mask_cmpeq_epu8_mask(ms, vs, vb), acc, vone);
        }
        return hapla_hsum_epu8_avx512(acc);
    }

    HAPLA_TARGET_AVX512_INL
    static inline void hapla_ibs_4x4_avx512(
        const uint8_t * HAPLA_RESTRICT H, int64_t B, int64_t Bv, __mmask64 tm,
        double * HAPLA_RESTRICT G, int64_t i0, int64_t j0, int masked
    ) {
        const int64_t stride = 2 * B;
        const uint8_t *r0 = H + (i0 + 0) * stride, *s0 = r0 + B;
        const uint8_t *r1 = H + (i0 + 1) * stride, *s1 = r1 + B;
        const uint8_t *r2 = H + (i0 + 2) * stride, *s2 = r2 + B;
        const uint8_t *r3 = H + (i0 + 3) * stride, *s3 = r3 + B;
        const uint8_t *a0 = H + (j0 + 0) * stride, *b0 = a0 + B;
        const uint8_t *a1 = H + (j0 + 1) * stride, *b1 = a1 + B;
        const uint8_t *a2 = H + (j0 + 2) * stride, *b2 = a2 + B;
        const uint8_t *a3 = H + (j0 + 3) * stride, *b3 = a3 + B;
        const __m512i vone = _mm512_set1_epi8(1);
        const __m512i v255 = _mm512_set1_epi8((char)255);
        __m512i c00 = _mm512_setzero_si512(), c01 = _mm512_setzero_si512();
        __m512i c02 = _mm512_setzero_si512(), c03 = _mm512_setzero_si512();
        __m512i c10 = _mm512_setzero_si512(), c11 = _mm512_setzero_si512();
        __m512i c12 = _mm512_setzero_si512(), c13 = _mm512_setzero_si512();
        __m512i c20 = _mm512_setzero_si512(), c21 = _mm512_setzero_si512();
        __m512i c22 = _mm512_setzero_si512(), c23 = _mm512_setzero_si512();
        __m512i c30 = _mm512_setzero_si512(), c31 = _mm512_setzero_si512();
        __m512i c32 = _mm512_setzero_si512(), c33 = _mm512_setzero_si512();
        for (int64_t w = 0; w < Bv; w += 64) {
            __m512i va0 = _mm512_loadu_si512((const void *)(a0 + w));
            __m512i vb0 = _mm512_loadu_si512((const void *)(b0 + w));
            __m512i va1 = _mm512_loadu_si512((const void *)(a1 + w));
            __m512i vb1 = _mm512_loadu_si512((const void *)(b1 + w));
            __m512i va2 = _mm512_loadu_si512((const void *)(a2 + w));
            __m512i vb2 = _mm512_loadu_si512((const void *)(b2 + w));
            __m512i va3 = _mm512_loadu_si512((const void *)(a3 + w));
            __m512i vb3 = _mm512_loadu_si512((const void *)(b3 + w));
            __m512i vr, vs;
            #define HAPLA_IBS512_ROW(RP, SP, C0, C1, C2, C3) \
                vr = _mm512_loadu_si512((const void *)((RP) + w)); \
                vs = _mm512_loadu_si512((const void *)((SP) + w)); \
                if (!masked) { \
                    C0 = _mm512_mask_add_epi8(C0, _mm512_cmpeq_epu8_mask(vr, va0), C0, vone); \
                    C0 = _mm512_mask_add_epi8(C0, _mm512_cmpeq_epu8_mask(vr, vb0), C0, vone); \
                    C0 = _mm512_mask_add_epi8(C0, _mm512_cmpeq_epu8_mask(vs, va0), C0, vone); \
                    C0 = _mm512_mask_add_epi8(C0, _mm512_cmpeq_epu8_mask(vs, vb0), C0, vone); \
                    C1 = _mm512_mask_add_epi8(C1, _mm512_cmpeq_epu8_mask(vr, va1), C1, vone); \
                    C1 = _mm512_mask_add_epi8(C1, _mm512_cmpeq_epu8_mask(vr, vb1), C1, vone); \
                    C1 = _mm512_mask_add_epi8(C1, _mm512_cmpeq_epu8_mask(vs, va1), C1, vone); \
                    C1 = _mm512_mask_add_epi8(C1, _mm512_cmpeq_epu8_mask(vs, vb1), C1, vone); \
                    C2 = _mm512_mask_add_epi8(C2, _mm512_cmpeq_epu8_mask(vr, va2), C2, vone); \
                    C2 = _mm512_mask_add_epi8(C2, _mm512_cmpeq_epu8_mask(vr, vb2), C2, vone); \
                    C2 = _mm512_mask_add_epi8(C2, _mm512_cmpeq_epu8_mask(vs, va2), C2, vone); \
                    C2 = _mm512_mask_add_epi8(C2, _mm512_cmpeq_epu8_mask(vs, vb2), C2, vone); \
                    C3 = _mm512_mask_add_epi8(C3, _mm512_cmpeq_epu8_mask(vr, va3), C3, vone); \
                    C3 = _mm512_mask_add_epi8(C3, _mm512_cmpeq_epu8_mask(vr, vb3), C3, vone); \
                    C3 = _mm512_mask_add_epi8(C3, _mm512_cmpeq_epu8_mask(vs, va3), C3, vone); \
                    C3 = _mm512_mask_add_epi8(C3, _mm512_cmpeq_epu8_mask(vs, vb3), C3, vone); \
                } else { \
                    __mmask64 mr = _mm512_cmpneq_epu8_mask(vr, v255); \
                    __mmask64 ms = _mm512_cmpneq_epu8_mask(vs, v255); \
                    C0 = _mm512_mask_add_epi8(C0, _mm512_mask_cmpeq_epu8_mask(mr, vr, va0), C0, vone); \
                    C0 = _mm512_mask_add_epi8(C0, _mm512_mask_cmpeq_epu8_mask(mr, vr, vb0), C0, vone); \
                    C0 = _mm512_mask_add_epi8(C0, _mm512_mask_cmpeq_epu8_mask(ms, vs, va0), C0, vone); \
                    C0 = _mm512_mask_add_epi8(C0, _mm512_mask_cmpeq_epu8_mask(ms, vs, vb0), C0, vone); \
                    C1 = _mm512_mask_add_epi8(C1, _mm512_mask_cmpeq_epu8_mask(mr, vr, va1), C1, vone); \
                    C1 = _mm512_mask_add_epi8(C1, _mm512_mask_cmpeq_epu8_mask(mr, vr, vb1), C1, vone); \
                    C1 = _mm512_mask_add_epi8(C1, _mm512_mask_cmpeq_epu8_mask(ms, vs, va1), C1, vone); \
                    C1 = _mm512_mask_add_epi8(C1, _mm512_mask_cmpeq_epu8_mask(ms, vs, vb1), C1, vone); \
                    C2 = _mm512_mask_add_epi8(C2, _mm512_mask_cmpeq_epu8_mask(mr, vr, va2), C2, vone); \
                    C2 = _mm512_mask_add_epi8(C2, _mm512_mask_cmpeq_epu8_mask(mr, vr, vb2), C2, vone); \
                    C2 = _mm512_mask_add_epi8(C2, _mm512_mask_cmpeq_epu8_mask(ms, vs, va2), C2, vone); \
                    C2 = _mm512_mask_add_epi8(C2, _mm512_mask_cmpeq_epu8_mask(ms, vs, vb2), C2, vone); \
                    C3 = _mm512_mask_add_epi8(C3, _mm512_mask_cmpeq_epu8_mask(mr, vr, va3), C3, vone); \
                    C3 = _mm512_mask_add_epi8(C3, _mm512_mask_cmpeq_epu8_mask(mr, vr, vb3), C3, vone); \
                    C3 = _mm512_mask_add_epi8(C3, _mm512_mask_cmpeq_epu8_mask(ms, vs, va3), C3, vone); \
                    C3 = _mm512_mask_add_epi8(C3, _mm512_mask_cmpeq_epu8_mask(ms, vs, vb3), C3, vone); \
                }
            HAPLA_IBS512_ROW(r0, s0, c00, c01, c02, c03);
            HAPLA_IBS512_ROW(r1, s1, c10, c11, c12, c13);
            HAPLA_IBS512_ROW(r2, s2, c20, c21, c22, c23);
            HAPLA_IBS512_ROW(r3, s3, c30, c31, c32, c33);
            #undef HAPLA_IBS512_ROW
        }
        if (tm) {
            __m512i va0 = _mm512_maskz_loadu_epi8(tm, a0 + Bv);
            __m512i vb0 = _mm512_maskz_loadu_epi8(tm, b0 + Bv);
            __m512i va1 = _mm512_maskz_loadu_epi8(tm, a1 + Bv);
            __m512i vb1 = _mm512_maskz_loadu_epi8(tm, b1 + Bv);
            __m512i va2 = _mm512_maskz_loadu_epi8(tm, a2 + Bv);
            __m512i vb2 = _mm512_maskz_loadu_epi8(tm, b2 + Bv);
            __m512i va3 = _mm512_maskz_loadu_epi8(tm, a3 + Bv);
            __m512i vb3 = _mm512_maskz_loadu_epi8(tm, b3 + Bv);
            __m512i vr, vs;
            #define HAPLA_IBS512_ROWT(RP, SP, C0, C1, C2, C3) \
                vr = _mm512_maskz_loadu_epi8(tm, (RP) + Bv); \
                vs = _mm512_maskz_loadu_epi8(tm, (SP) + Bv); \
                do { \
                    __mmask64 mr = masked ? _mm512_mask_cmpneq_epu8_mask(tm, vr, v255) : tm; \
                    __mmask64 ms = masked ? _mm512_mask_cmpneq_epu8_mask(tm, vs, v255) : tm; \
                    C0 = _mm512_mask_add_epi8(C0, _mm512_mask_cmpeq_epu8_mask(mr, vr, va0), C0, vone); \
                    C0 = _mm512_mask_add_epi8(C0, _mm512_mask_cmpeq_epu8_mask(mr, vr, vb0), C0, vone); \
                    C0 = _mm512_mask_add_epi8(C0, _mm512_mask_cmpeq_epu8_mask(ms, vs, va0), C0, vone); \
                    C0 = _mm512_mask_add_epi8(C0, _mm512_mask_cmpeq_epu8_mask(ms, vs, vb0), C0, vone); \
                    C1 = _mm512_mask_add_epi8(C1, _mm512_mask_cmpeq_epu8_mask(mr, vr, va1), C1, vone); \
                    C1 = _mm512_mask_add_epi8(C1, _mm512_mask_cmpeq_epu8_mask(mr, vr, vb1), C1, vone); \
                    C1 = _mm512_mask_add_epi8(C1, _mm512_mask_cmpeq_epu8_mask(ms, vs, va1), C1, vone); \
                    C1 = _mm512_mask_add_epi8(C1, _mm512_mask_cmpeq_epu8_mask(ms, vs, vb1), C1, vone); \
                    C2 = _mm512_mask_add_epi8(C2, _mm512_mask_cmpeq_epu8_mask(mr, vr, va2), C2, vone); \
                    C2 = _mm512_mask_add_epi8(C2, _mm512_mask_cmpeq_epu8_mask(mr, vr, vb2), C2, vone); \
                    C2 = _mm512_mask_add_epi8(C2, _mm512_mask_cmpeq_epu8_mask(ms, vs, va2), C2, vone); \
                    C2 = _mm512_mask_add_epi8(C2, _mm512_mask_cmpeq_epu8_mask(ms, vs, vb2), C2, vone); \
                    C3 = _mm512_mask_add_epi8(C3, _mm512_mask_cmpeq_epu8_mask(mr, vr, va3), C3, vone); \
                    C3 = _mm512_mask_add_epi8(C3, _mm512_mask_cmpeq_epu8_mask(mr, vr, vb3), C3, vone); \
                    C3 = _mm512_mask_add_epi8(C3, _mm512_mask_cmpeq_epu8_mask(ms, vs, va3), C3, vone); \
                    C3 = _mm512_mask_add_epi8(C3, _mm512_mask_cmpeq_epu8_mask(ms, vs, vb3), C3, vone); \
                } while (0)
            HAPLA_IBS512_ROWT(r0, s0, c00, c01, c02, c03);
            HAPLA_IBS512_ROWT(r1, s1, c10, c11, c12, c13);
            HAPLA_IBS512_ROWT(r2, s2, c20, c21, c22, c23);
            HAPLA_IBS512_ROWT(r3, s3, c30, c31, c32, c33);
            #undef HAPLA_IBS512_ROWT
        }
        double *G0 = G + (i0 + 0) * (i0 + 1) / 2 + j0;
        double *G1 = G + (i0 + 1) * (i0 + 2) / 2 + j0;
        double *G2 = G + (i0 + 2) * (i0 + 3) / 2 + j0;
        double *G3 = G + (i0 + 3) * (i0 + 4) / 2 + j0;
        G0[0] += (double)hapla_hsum_epu8_avx512(c00);
        G0[1] += (double)hapla_hsum_epu8_avx512(c01);
        G0[2] += (double)hapla_hsum_epu8_avx512(c02);
        G0[3] += (double)hapla_hsum_epu8_avx512(c03);
        G1[0] += (double)hapla_hsum_epu8_avx512(c10);
        G1[1] += (double)hapla_hsum_epu8_avx512(c11);
        G1[2] += (double)hapla_hsum_epu8_avx512(c12);
        G1[3] += (double)hapla_hsum_epu8_avx512(c13);
        G2[0] += (double)hapla_hsum_epu8_avx512(c20);
        G2[1] += (double)hapla_hsum_epu8_avx512(c21);
        G2[2] += (double)hapla_hsum_epu8_avx512(c22);
        G2[3] += (double)hapla_hsum_epu8_avx512(c23);
        G3[0] += (double)hapla_hsum_epu8_avx512(c30);
        G3[1] += (double)hapla_hsum_epu8_avx512(c31);
        G3[2] += (double)hapla_hsum_epu8_avx512(c32);
        G3[3] += (double)hapla_hsum_epu8_avx512(c33);
    }

    HAPLA_TARGET_AVX512
    static void hapla_ibs_strip_avx512(
        const uint8_t * HAPLA_RESTRICT H, int64_t B, double * HAPLA_RESTRICT G,
        int64_t i_beg, int64_t i_end, int masked
    ) {
        const int64_t stride = 2 * B;
        const int64_t Bv = B & ~((int64_t)63);
        const int64_t rem = B - Bv;
        const __mmask64 tm = rem ? ((UINT64_C(1) << (unsigned)rem) - UINT64_C(1)) : 0;
        const int64_t Bj = (B > 1024) ? 32 : 64;
        for (int64_t j_beg = 0; j_beg < i_end; j_beg += Bj) {
            int64_t j_end = j_beg + Bj;
            if (j_end > i_end) j_end = i_end;
            int64_t i0 = i_beg;
            for (; i0 + 4 <= i_end; i0 += 4) {
                int64_t j_lim = (j_end <= i0) ? j_end : i0;
                int64_t j = j_beg;
                if (!masked) {
                    for (; j + 4 <= j_lim; j += 4) {
                        hapla_ibs_4x4_avx512(H, B, Bv, tm, G, i0, j, 0);
                    }
                } else {
                    for (; j + 4 <= j_lim; j += 4) {
                        hapla_ibs_4x4_avx512(H, B, Bv, tm, G, i0, j, 1);
                    }
                }
                for (int64_t u = 0; u < 4; ++u) {
                    int64_t i = i0 + u;
                    int64_t jl = (j_end <= i + 1) ? j_end : (i + 1);
                    const uint8_t *ri = H + i * stride, *si = ri + B;
                    double *Gi = G + i * (i + 1) / 2;
                    if (!masked) {
                        for (int64_t jj = j; jj < jl; ++jj) {
                            const uint8_t *aj = H + jj * stride;
                            Gi[jj] += (double)hapla_ibs_pair_avx512(ri, si, aj, aj + B, Bv, tm, 0);
                        }
                    } else {
                        for (int64_t jj = j; jj < jl; ++jj) {
                            const uint8_t *aj = H + jj * stride;
                            Gi[jj] += (double)hapla_ibs_pair_avx512(ri, si, aj, aj + B, Bv, tm, 1);
                        }
                    }
                }
            }
            for (int64_t i = i0; i < i_end; ++i) {
                int64_t jl = (j_end <= i + 1) ? j_end : (i + 1);
                const uint8_t *ri = H + i * stride, *si = ri + B;
                double *Gi = G + i * (i + 1) / 2;
                if (!masked) {
                    for (int64_t jj = j_beg; jj < jl; ++jj) {
                        const uint8_t *aj = H + jj * stride;
                        Gi[jj] += (double)hapla_ibs_pair_avx512(ri, si, aj, aj + B, Bv, tm, 0);
                    }
                } else {
                    for (int64_t jj = j_beg; jj < jl; ++jj) {
                        const uint8_t *aj = H + jj * stride;
                        Gi[jj] += (double)hapla_ibs_pair_avx512(ri, si, aj, aj + B, Bv, tm, 1);
                    }
                }
            }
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

    HAPLA_TARGET_AVX2_INL
    static inline uint32_t hapla_ibs_pair_avx2(
        const uint8_t * HAPLA_RESTRICT r0, const uint8_t * HAPLA_RESTRICT s0,
        const uint8_t * HAPLA_RESTRICT a0, const uint8_t * HAPLA_RESTRICT b0,
        int64_t B, int64_t Bv, int masked
    ) {
        const __m256i v255 = _mm256_set1_epi8((char)255);
        __m256i acc = _mm256_setzero_si256();
        for (int64_t w = 0; w < Bv; w += 32) {
            __m256i vr = _mm256_loadu_si256((const __m256i *)(r0 + w));
            __m256i vs = _mm256_loadu_si256((const __m256i *)(s0 + w));
            __m256i va = _mm256_loadu_si256((const __m256i *)(a0 + w));
            __m256i vb = _mm256_loadu_si256((const __m256i *)(b0 + w));
            if (!masked) {
                acc = _mm256_sub_epi8(acc, _mm256_cmpeq_epi8(vr, va));
                acc = _mm256_sub_epi8(acc, _mm256_cmpeq_epi8(vr, vb));
                acc = _mm256_sub_epi8(acc, _mm256_cmpeq_epi8(vs, va));
                acc = _mm256_sub_epi8(acc, _mm256_cmpeq_epi8(vs, vb));
            } else {
                __m256i mr = _mm256_cmpeq_epi8(vr, v255);
                __m256i ms = _mm256_cmpeq_epi8(vs, v255);
                acc = _mm256_sub_epi8(acc, _mm256_andnot_si256(mr, _mm256_cmpeq_epi8(vr, va)));
                acc = _mm256_sub_epi8(acc, _mm256_andnot_si256(mr, _mm256_cmpeq_epi8(vr, vb)));
                acc = _mm256_sub_epi8(acc, _mm256_andnot_si256(ms, _mm256_cmpeq_epi8(vs, va)));
                acc = _mm256_sub_epi8(acc, _mm256_andnot_si256(ms, _mm256_cmpeq_epi8(vs, vb)));
            }
        }
        uint32_t res = hapla_hsum_epu8_avx2(acc);
        for (int64_t w = Bv; w < B; ++w) {
            uint8_t xr = r0[w], xs = s0[w], xa = a0[w], xb = b0[w];
            if (!masked) {
                res += (xr == xa) + (xr == xb) + (xs == xa) + (xs == xb);
            } else {
                if (xr != 255) res += (xr == xa) + (xr == xb);
                if (xs != 255) res += (xs == xa) + (xs == xb);
            }
        }
        return res;
    }

    HAPLA_TARGET_AVX2_INL
    static inline void hapla_ibs_4x2_avx2(
        const uint8_t * HAPLA_RESTRICT H, int64_t B, int64_t Bv,
        double * HAPLA_RESTRICT G, int64_t i0, int64_t j0, int masked
    ) {
        const int64_t stride = 2 * B;
        const uint8_t *r0 = H + (i0 + 0) * stride, *s0 = r0 + B;
        const uint8_t *r1 = H + (i0 + 1) * stride, *s1 = r1 + B;
        const uint8_t *r2 = H + (i0 + 2) * stride, *s2 = r2 + B;
        const uint8_t *r3 = H + (i0 + 3) * stride, *s3 = r3 + B;
        const uint8_t *a0 = H + (j0 + 0) * stride, *b0 = a0 + B;
        const uint8_t *a1 = H + (j0 + 1) * stride, *b1 = a1 + B;
        const __m256i v255 = _mm256_set1_epi8((char)255);
        __m256i c00 = _mm256_setzero_si256(), c01 = _mm256_setzero_si256();
        __m256i c10 = _mm256_setzero_si256(), c11 = _mm256_setzero_si256();
        __m256i c20 = _mm256_setzero_si256(), c21 = _mm256_setzero_si256();
        __m256i c30 = _mm256_setzero_si256(), c31 = _mm256_setzero_si256();
        for (int64_t w = 0; w < Bv; w += 32) {
            __m256i va0 = _mm256_loadu_si256((const __m256i *)(a0 + w));
            __m256i vb0 = _mm256_loadu_si256((const __m256i *)(b0 + w));
            __m256i va1 = _mm256_loadu_si256((const __m256i *)(a1 + w));
            __m256i vb1 = _mm256_loadu_si256((const __m256i *)(b1 + w));
            __m256i vx;
            #define HAPLA_IBS256_HALF(PTR, C0, C1) \
                vx = _mm256_loadu_si256((const __m256i *)((PTR) + w)); \
                if (!masked) { \
                    C0 = _mm256_sub_epi8(C0, _mm256_cmpeq_epi8(vx, va0)); \
                    C0 = _mm256_sub_epi8(C0, _mm256_cmpeq_epi8(vx, vb0)); \
                    C1 = _mm256_sub_epi8(C1, _mm256_cmpeq_epi8(vx, va1)); \
                    C1 = _mm256_sub_epi8(C1, _mm256_cmpeq_epi8(vx, vb1)); \
                } else { \
                    __m256i mx = _mm256_cmpeq_epi8(vx, v255); \
                    C0 = _mm256_sub_epi8(C0, _mm256_andnot_si256(mx, _mm256_cmpeq_epi8(vx, va0))); \
                    C0 = _mm256_sub_epi8(C0, _mm256_andnot_si256(mx, _mm256_cmpeq_epi8(vx, vb0))); \
                    C1 = _mm256_sub_epi8(C1, _mm256_andnot_si256(mx, _mm256_cmpeq_epi8(vx, va1))); \
                    C1 = _mm256_sub_epi8(C1, _mm256_andnot_si256(mx, _mm256_cmpeq_epi8(vx, vb1))); \
                }
            HAPLA_IBS256_HALF(r0, c00, c01); HAPLA_IBS256_HALF(s0, c00, c01);
            HAPLA_IBS256_HALF(r1, c10, c11); HAPLA_IBS256_HALF(s1, c10, c11);
            HAPLA_IBS256_HALF(r2, c20, c21); HAPLA_IBS256_HALF(s2, c20, c21);
            HAPLA_IBS256_HALF(r3, c30, c31); HAPLA_IBS256_HALF(s3, c30, c31);
            #undef HAPLA_IBS256_HALF
        }
        uint32_t u00 = hapla_hsum_epu8_avx2(c00), u01 = hapla_hsum_epu8_avx2(c01);
        uint32_t u10 = hapla_hsum_epu8_avx2(c10), u11 = hapla_hsum_epu8_avx2(c11);
        uint32_t u20 = hapla_hsum_epu8_avx2(c20), u21 = hapla_hsum_epu8_avx2(c21);
        uint32_t u30 = hapla_hsum_epu8_avx2(c30), u31 = hapla_hsum_epu8_avx2(c31);
        for (int64_t w = Bv; w < B; ++w) {
            uint8_t xa0 = a0[w], xb0 = b0[w], xa1 = a1[w], xb1 = b1[w];
            uint8_t xr, xs;
            #define HAPLA_IBS_TAIL2(RP, SP, U0, U1) \
                xr = (RP)[w]; xs = (SP)[w]; \
                if (!masked) { \
                    U0 += (xr == xa0) + (xr == xb0) + (xs == xa0) + (xs == xb0); \
                    U1 += (xr == xa1) + (xr == xb1) + (xs == xa1) + (xs == xb1); \
                } else { \
                    if (xr != 255) { U0 += (xr == xa0) + (xr == xb0); U1 += (xr == xa1) + (xr == xb1); } \
                    if (xs != 255) { U0 += (xs == xa0) + (xs == xb0); U1 += (xs == xa1) + (xs == xb1); } \
                }
            HAPLA_IBS_TAIL2(r0, s0, u00, u01);
            HAPLA_IBS_TAIL2(r1, s1, u10, u11);
            HAPLA_IBS_TAIL2(r2, s2, u20, u21);
            HAPLA_IBS_TAIL2(r3, s3, u30, u31);
            #undef HAPLA_IBS_TAIL2
        }
        double *G0 = G + (i0 + 0) * (i0 + 1) / 2 + j0;
        double *G1 = G + (i0 + 1) * (i0 + 2) / 2 + j0;
        double *G2 = G + (i0 + 2) * (i0 + 3) / 2 + j0;
        double *G3 = G + (i0 + 3) * (i0 + 4) / 2 + j0;
        G0[0] += (double)u00; G0[1] += (double)u01;
        G1[0] += (double)u10; G1[1] += (double)u11;
        G2[0] += (double)u20; G2[1] += (double)u21;
        G3[0] += (double)u30; G3[1] += (double)u31;
    }

    HAPLA_TARGET_AVX2
    static void hapla_ibs_strip_avx2(
        const uint8_t * HAPLA_RESTRICT H, int64_t B, double * HAPLA_RESTRICT G,
        int64_t i_beg, int64_t i_end, int masked
    ) {
        const int64_t stride = 2 * B;
        const int64_t Bv = B & ~((int64_t)31);
        const int64_t Bj = 64;
        for (int64_t j_beg = 0; j_beg < i_end; j_beg += Bj) {
            int64_t j_end = j_beg + Bj;
            if (j_end > i_end) j_end = i_end;
            int64_t i0 = i_beg;
            for (; i0 + 4 <= i_end; i0 += 4) {
                int64_t j_lim = (j_end <= i0) ? j_end : i0;
                int64_t j = j_beg;
                if (!masked) {
                    for (; j + 2 <= j_lim; j += 2) {
                        hapla_ibs_4x2_avx2(H, B, Bv, G, i0, j, 0);
                    }
                } else {
                    for (; j + 2 <= j_lim; j += 2) {
                        hapla_ibs_4x2_avx2(H, B, Bv, G, i0, j, 1);
                    }
                }
                for (int64_t u = 0; u < 4; ++u) {
                    int64_t i = i0 + u;
                    int64_t jl = (j_end <= i + 1) ? j_end : (i + 1);
                    const uint8_t *ri = H + i * stride, *si = ri + B;
                    double *Gi = G + i * (i + 1) / 2;
                    if (!masked) {
                        for (int64_t jj = j; jj < jl; ++jj) {
                            const uint8_t *aj = H + jj * stride;
                            Gi[jj] += (double)hapla_ibs_pair_avx2(ri, si, aj, aj + B, B, Bv, 0);
                        }
                    } else {
                        for (int64_t jj = j; jj < jl; ++jj) {
                            const uint8_t *aj = H + jj * stride;
                            Gi[jj] += (double)hapla_ibs_pair_avx2(ri, si, aj, aj + B, B, Bv, 1);
                        }
                    }
                }
            }
            for (int64_t i = i0; i < i_end; ++i) {
                int64_t jl = (j_end <= i + 1) ? j_end : (i + 1);
                const uint8_t *ri = H + i * stride, *si = ri + B;
                double *Gi = G + i * (i + 1) / 2;
                if (!masked) {
                    for (int64_t jj = j_beg; jj < jl; ++jj) {
                        const uint8_t *aj = H + jj * stride;
                        Gi[jj] += (double)hapla_ibs_pair_avx2(ri, si, aj, aj + B, B, Bv, 0);
                    }
                } else {
                    for (int64_t jj = j_beg; jj < jl; ++jj) {
                        const uint8_t *aj = H + jj * stride;
                        Gi[jj] += (double)hapla_ibs_pair_avx2(ri, si, aj, aj + B, B, Bv, 1);
                    }
                }
            }
        }
    }
    #endif

    #if HAPLA_SSE2
    static inline uint32_t hapla_hsum_epu8_sse2(__m128i v) {
        __m128i sad = _mm_sad_epu8(v, _mm_setzero_si128());
        __m128i hi = _mm_unpackhi_epi64(sad, sad);
        return (uint32_t)_mm_cvtsi128_si32(_mm_add_epi64(sad, hi));
    }

    static inline uint32_t hapla_ibs_pair_sse2(
        const uint8_t * HAPLA_RESTRICT r0, const uint8_t * HAPLA_RESTRICT s0,
        const uint8_t * HAPLA_RESTRICT a0, const uint8_t * HAPLA_RESTRICT b0,
        int64_t B, int64_t Bv, int masked
    ) {
        const __m128i v255 = _mm_set1_epi8((char)255);
        __m128i acc = _mm_setzero_si128();
        for (int64_t w = 0; w < Bv; w += 16) {
            __m128i vr = _mm_loadu_si128((const __m128i *)(r0 + w));
            __m128i vs = _mm_loadu_si128((const __m128i *)(s0 + w));
            __m128i va = _mm_loadu_si128((const __m128i *)(a0 + w));
            __m128i vb = _mm_loadu_si128((const __m128i *)(b0 + w));
            if (!masked) {
                acc = _mm_sub_epi8(acc, _mm_cmpeq_epi8(vr, va));
                acc = _mm_sub_epi8(acc, _mm_cmpeq_epi8(vr, vb));
                acc = _mm_sub_epi8(acc, _mm_cmpeq_epi8(vs, va));
                acc = _mm_sub_epi8(acc, _mm_cmpeq_epi8(vs, vb));
            } else {
                __m128i mr = _mm_cmpeq_epi8(vr, v255);
                __m128i ms = _mm_cmpeq_epi8(vs, v255);
                acc = _mm_sub_epi8(acc, _mm_andnot_si128(mr, _mm_cmpeq_epi8(vr, va)));
                acc = _mm_sub_epi8(acc, _mm_andnot_si128(mr, _mm_cmpeq_epi8(vr, vb)));
                acc = _mm_sub_epi8(acc, _mm_andnot_si128(ms, _mm_cmpeq_epi8(vs, va)));
                acc = _mm_sub_epi8(acc, _mm_andnot_si128(ms, _mm_cmpeq_epi8(vs, vb)));
            }
        }
        uint32_t res = hapla_hsum_epu8_sse2(acc);
        for (int64_t w = Bv; w < B; ++w) {
            uint8_t xr = r0[w], xs = s0[w], xa = a0[w], xb = b0[w];
            if (!masked) {
                res += (xr == xa) + (xr == xb) + (xs == xa) + (xs == xb);
            } else {
                if (xr != 255) res += (xr == xa) + (xr == xb);
                if (xs != 255) res += (xs == xa) + (xs == xb);
            }
        }
        return res;
    }

    static inline void hapla_ibs_4x2_sse2(
        const uint8_t * HAPLA_RESTRICT H, int64_t B, int64_t Bv,
        double * HAPLA_RESTRICT G, int64_t i0, int64_t j0, int masked
    ) {
        const int64_t stride = 2 * B;
        const uint8_t *r0 = H + (i0 + 0) * stride, *s0 = r0 + B;
        const uint8_t *r1 = H + (i0 + 1) * stride, *s1 = r1 + B;
        const uint8_t *r2 = H + (i0 + 2) * stride, *s2 = r2 + B;
        const uint8_t *r3 = H + (i0 + 3) * stride, *s3 = r3 + B;
        const uint8_t *a0 = H + (j0 + 0) * stride, *b0 = a0 + B;
        const uint8_t *a1 = H + (j0 + 1) * stride, *b1 = a1 + B;
        const __m128i v255 = _mm_set1_epi8((char)255);
        __m128i c00 = _mm_setzero_si128(), c01 = _mm_setzero_si128();
        __m128i c10 = _mm_setzero_si128(), c11 = _mm_setzero_si128();
        __m128i c20 = _mm_setzero_si128(), c21 = _mm_setzero_si128();
        __m128i c30 = _mm_setzero_si128(), c31 = _mm_setzero_si128();
        for (int64_t w = 0; w < Bv; w += 16) {
            __m128i va0 = _mm_loadu_si128((const __m128i *)(a0 + w));
            __m128i vb0 = _mm_loadu_si128((const __m128i *)(b0 + w));
            __m128i va1 = _mm_loadu_si128((const __m128i *)(a1 + w));
            __m128i vb1 = _mm_loadu_si128((const __m128i *)(b1 + w));
            __m128i vx;
            #define HAPLA_IBS128_HALF(PTR, C0, C1) \
                vx = _mm_loadu_si128((const __m128i *)((PTR) + w)); \
                if (!masked) { \
                    C0 = _mm_sub_epi8(C0, _mm_cmpeq_epi8(vx, va0)); \
                    C0 = _mm_sub_epi8(C0, _mm_cmpeq_epi8(vx, vb0)); \
                    C1 = _mm_sub_epi8(C1, _mm_cmpeq_epi8(vx, va1)); \
                    C1 = _mm_sub_epi8(C1, _mm_cmpeq_epi8(vx, vb1)); \
                } else { \
                    __m128i mx = _mm_cmpeq_epi8(vx, v255); \
                    C0 = _mm_sub_epi8(C0, _mm_andnot_si128(mx, _mm_cmpeq_epi8(vx, va0))); \
                    C0 = _mm_sub_epi8(C0, _mm_andnot_si128(mx, _mm_cmpeq_epi8(vx, vb0))); \
                    C1 = _mm_sub_epi8(C1, _mm_andnot_si128(mx, _mm_cmpeq_epi8(vx, va1))); \
                    C1 = _mm_sub_epi8(C1, _mm_andnot_si128(mx, _mm_cmpeq_epi8(vx, vb1))); \
                }
            HAPLA_IBS128_HALF(r0, c00, c01); HAPLA_IBS128_HALF(s0, c00, c01);
            HAPLA_IBS128_HALF(r1, c10, c11); HAPLA_IBS128_HALF(s1, c10, c11);
            HAPLA_IBS128_HALF(r2, c20, c21); HAPLA_IBS128_HALF(s2, c20, c21);
            HAPLA_IBS128_HALF(r3, c30, c31); HAPLA_IBS128_HALF(s3, c30, c31);
            #undef HAPLA_IBS128_HALF
        }
        uint32_t u00 = hapla_hsum_epu8_sse2(c00), u01 = hapla_hsum_epu8_sse2(c01);
        uint32_t u10 = hapla_hsum_epu8_sse2(c10), u11 = hapla_hsum_epu8_sse2(c11);
        uint32_t u20 = hapla_hsum_epu8_sse2(c20), u21 = hapla_hsum_epu8_sse2(c21);
        uint32_t u30 = hapla_hsum_epu8_sse2(c30), u31 = hapla_hsum_epu8_sse2(c31);
        for (int64_t w = Bv; w < B; ++w) {
            uint8_t xa0 = a0[w], xb0 = b0[w], xa1 = a1[w], xb1 = b1[w];
            uint8_t xr, xs;
            #define HAPLA_IBS_STAIL2(RP, SP, U0, U1) \
                xr = (RP)[w]; xs = (SP)[w]; \
                if (!masked) { \
                    U0 += (xr == xa0) + (xr == xb0) + (xs == xa0) + (xs == xb0); \
                    U1 += (xr == xa1) + (xr == xb1) + (xs == xa1) + (xs == xb1); \
                } else { \
                    if (xr != 255) { U0 += (xr == xa0) + (xr == xb0); U1 += (xr == xa1) + (xr == xb1); } \
                    if (xs != 255) { U0 += (xs == xa0) + (xs == xb0); U1 += (xs == xa1) + (xs == xb1); } \
                }
            HAPLA_IBS_STAIL2(r0, s0, u00, u01);
            HAPLA_IBS_STAIL2(r1, s1, u10, u11);
            HAPLA_IBS_STAIL2(r2, s2, u20, u21);
            HAPLA_IBS_STAIL2(r3, s3, u30, u31);
            #undef HAPLA_IBS_STAIL2
        }
        double *G0 = G + (i0 + 0) * (i0 + 1) / 2 + j0;
        double *G1 = G + (i0 + 1) * (i0 + 2) / 2 + j0;
        double *G2 = G + (i0 + 2) * (i0 + 3) / 2 + j0;
        double *G3 = G + (i0 + 3) * (i0 + 4) / 2 + j0;
        G0[0] += (double)u00; G0[1] += (double)u01;
        G1[0] += (double)u10; G1[1] += (double)u11;
        G2[0] += (double)u20; G2[1] += (double)u21;
        G3[0] += (double)u30; G3[1] += (double)u31;
    }

    static void hapla_ibs_strip_sse2(
        const uint8_t * HAPLA_RESTRICT H, int64_t B, double * HAPLA_RESTRICT G,
        int64_t i_beg, int64_t i_end, int masked
    ) {
        const int64_t stride = 2 * B;
        const int64_t Bv = B & ~((int64_t)15);
        const int64_t Bj = 64;
        for (int64_t j_beg = 0; j_beg < i_end; j_beg += Bj) {
            int64_t j_end = j_beg + Bj;
            if (j_end > i_end) j_end = i_end;
            int64_t i0 = i_beg;
            for (; i0 + 4 <= i_end; i0 += 4) {
                int64_t j_lim = (j_end <= i0) ? j_end : i0;
                int64_t j = j_beg;
                if (!masked) {
                    for (; j + 2 <= j_lim; j += 2) {
                        hapla_ibs_4x2_sse2(H, B, Bv, G, i0, j, 0);
                    }
                } else {
                    for (; j + 2 <= j_lim; j += 2) {
                        hapla_ibs_4x2_sse2(H, B, Bv, G, i0, j, 1);
                    }
                }
                for (int64_t u = 0; u < 4; ++u) {
                    int64_t i = i0 + u;
                    int64_t jl = (j_end <= i + 1) ? j_end : (i + 1);
                    const uint8_t *ri = H + i * stride, *si = ri + B;
                    double *Gi = G + i * (i + 1) / 2;
                    if (!masked) {
                        for (int64_t jj = j; jj < jl; ++jj) {
                            const uint8_t *aj = H + jj * stride;
                            Gi[jj] += (double)hapla_ibs_pair_sse2(ri, si, aj, aj + B, B, Bv, 0);
                        }
                    } else {
                        for (int64_t jj = j; jj < jl; ++jj) {
                            const uint8_t *aj = H + jj * stride;
                            Gi[jj] += (double)hapla_ibs_pair_sse2(ri, si, aj, aj + B, B, Bv, 1);
                        }
                    }
                }
            }
            for (int64_t i = i0; i < i_end; ++i) {
                int64_t jl = (j_end <= i + 1) ? j_end : (i + 1);
                const uint8_t *ri = H + i * stride, *si = ri + B;
                double *Gi = G + i * (i + 1) / 2;
                if (!masked) {
                    for (int64_t jj = j_beg; jj < jl; ++jj) {
                        const uint8_t *aj = H + jj * stride;
                        Gi[jj] += (double)hapla_ibs_pair_sse2(ri, si, aj, aj + B, B, Bv, 0);
                    }
                } else {
                    for (int64_t jj = j_beg; jj < jl; ++jj) {
                        const uint8_t *aj = H + jj * stride;
                        Gi[jj] += (double)hapla_ibs_pair_sse2(ri, si, aj, aj + B, B, Bv, 1);
                    }
                }
            }
        }
    }
    #endif

    #if HAPLA_NEON
    static inline uint32_t hapla_ibs_pair_neon(
        const uint8_t * HAPLA_RESTRICT r0, const uint8_t * HAPLA_RESTRICT s0,
        const uint8_t * HAPLA_RESTRICT a0, const uint8_t * HAPLA_RESTRICT b0,
        int64_t B, int64_t Bv, int masked
    ) {
        const uint8x16_t v255 = vdupq_n_u8(255);
        uint8x16_t acc = vdupq_n_u8(0);
        for (int64_t w = 0; w < Bv; w += 16) {
            uint8x16_t vr = vld1q_u8(r0 + w), vs = vld1q_u8(s0 + w);
            uint8x16_t va = vld1q_u8(a0 + w), vb = vld1q_u8(b0 + w);
            if (!masked) {
                acc = vsubq_u8(acc, vceqq_u8(vr, va));
                acc = vsubq_u8(acc, vceqq_u8(vr, vb));
                acc = vsubq_u8(acc, vceqq_u8(vs, va));
                acc = vsubq_u8(acc, vceqq_u8(vs, vb));
            } else {
                uint8x16_t mr = vceqq_u8(vr, v255), ms = vceqq_u8(vs, v255);
                acc = vsubq_u8(acc, vbicq_u8(vceqq_u8(vr, va), mr));
                acc = vsubq_u8(acc, vbicq_u8(vceqq_u8(vr, vb), mr));
                acc = vsubq_u8(acc, vbicq_u8(vceqq_u8(vs, va), ms));
                acc = vsubq_u8(acc, vbicq_u8(vceqq_u8(vs, vb), ms));
            }
        }
        uint32_t res = vaddlvq_u8(acc);
        for (int64_t w = Bv; w < B; ++w) {
            uint8_t xr = r0[w], xs = s0[w], xa = a0[w], xb = b0[w];
            if (!masked) {
                res += (xr == xa) + (xr == xb) + (xs == xa) + (xs == xb);
            } else {
                if (xr != 255) res += (xr == xa) + (xr == xb);
                if (xs != 255) res += (xs == xa) + (xs == xb);
            }
        }
        return res;
    }

    static inline void hapla_ibs_4x4_neon(
        const uint8_t * HAPLA_RESTRICT H, int64_t B, int64_t Bv,
        double * HAPLA_RESTRICT G, int64_t i0, int64_t j0, int masked
    ) {
        const int64_t stride = 2 * B;
        const uint8_t *r0 = H + (i0 + 0) * stride, *s0 = r0 + B;
        const uint8_t *r1 = H + (i0 + 1) * stride, *s1 = r1 + B;
        const uint8_t *r2 = H + (i0 + 2) * stride, *s2 = r2 + B;
        const uint8_t *r3 = H + (i0 + 3) * stride, *s3 = r3 + B;
        const uint8_t *a0 = H + (j0 + 0) * stride, *b0 = a0 + B;
        const uint8_t *a1 = H + (j0 + 1) * stride, *b1 = a1 + B;
        const uint8_t *a2 = H + (j0 + 2) * stride, *b2 = a2 + B;
        const uint8_t *a3 = H + (j0 + 3) * stride, *b3 = a3 + B;
        const uint8x16_t v255 = vdupq_n_u8(255);
        uint8x16_t c00 = vdupq_n_u8(0), c01 = vdupq_n_u8(0);
        uint8x16_t c02 = vdupq_n_u8(0), c03 = vdupq_n_u8(0);
        uint8x16_t c10 = vdupq_n_u8(0), c11 = vdupq_n_u8(0);
        uint8x16_t c12 = vdupq_n_u8(0), c13 = vdupq_n_u8(0);
        uint8x16_t c20 = vdupq_n_u8(0), c21 = vdupq_n_u8(0);
        uint8x16_t c22 = vdupq_n_u8(0), c23 = vdupq_n_u8(0);
        uint8x16_t c30 = vdupq_n_u8(0), c31 = vdupq_n_u8(0);
        uint8x16_t c32 = vdupq_n_u8(0), c33 = vdupq_n_u8(0);
        for (int64_t w = 0; w < Bv; w += 16) {
            uint8x16_t va0 = vld1q_u8(a0 + w), vb0 = vld1q_u8(b0 + w);
            uint8x16_t va1 = vld1q_u8(a1 + w), vb1 = vld1q_u8(b1 + w);
            uint8x16_t va2 = vld1q_u8(a2 + w), vb2 = vld1q_u8(b2 + w);
            uint8x16_t va3 = vld1q_u8(a3 + w), vb3 = vld1q_u8(b3 + w);
            uint8x16_t vx;
            #define HAPLA_IBSN_HALF(PTR, C0, C1, C2, C3) \
                vx = vld1q_u8((PTR) + w); \
                if (!masked) { \
                    C0 = vsubq_u8(C0, vceqq_u8(vx, va0)); C0 = vsubq_u8(C0, vceqq_u8(vx, vb0)); \
                    C1 = vsubq_u8(C1, vceqq_u8(vx, va1)); C1 = vsubq_u8(C1, vceqq_u8(vx, vb1)); \
                    C2 = vsubq_u8(C2, vceqq_u8(vx, va2)); C2 = vsubq_u8(C2, vceqq_u8(vx, vb2)); \
                    C3 = vsubq_u8(C3, vceqq_u8(vx, va3)); C3 = vsubq_u8(C3, vceqq_u8(vx, vb3)); \
                } else { \
                    uint8x16_t mx = vceqq_u8(vx, v255); \
                    C0 = vsubq_u8(C0, vbicq_u8(vceqq_u8(vx, va0), mx)); \
                    C0 = vsubq_u8(C0, vbicq_u8(vceqq_u8(vx, vb0), mx)); \
                    C1 = vsubq_u8(C1, vbicq_u8(vceqq_u8(vx, va1), mx)); \
                    C1 = vsubq_u8(C1, vbicq_u8(vceqq_u8(vx, vb1), mx)); \
                    C2 = vsubq_u8(C2, vbicq_u8(vceqq_u8(vx, va2), mx)); \
                    C2 = vsubq_u8(C2, vbicq_u8(vceqq_u8(vx, vb2), mx)); \
                    C3 = vsubq_u8(C3, vbicq_u8(vceqq_u8(vx, va3), mx)); \
                    C3 = vsubq_u8(C3, vbicq_u8(vceqq_u8(vx, vb3), mx)); \
                }
            HAPLA_IBSN_HALF(r0, c00, c01, c02, c03); HAPLA_IBSN_HALF(s0, c00, c01, c02, c03);
            HAPLA_IBSN_HALF(r1, c10, c11, c12, c13); HAPLA_IBSN_HALF(s1, c10, c11, c12, c13);
            HAPLA_IBSN_HALF(r2, c20, c21, c22, c23); HAPLA_IBSN_HALF(s2, c20, c21, c22, c23);
            HAPLA_IBSN_HALF(r3, c30, c31, c32, c33); HAPLA_IBSN_HALF(s3, c30, c31, c32, c33);
            #undef HAPLA_IBSN_HALF
        }
        uint32_t u00 = vaddlvq_u8(c00), u01 = vaddlvq_u8(c01);
        uint32_t u02 = vaddlvq_u8(c02), u03 = vaddlvq_u8(c03);
        uint32_t u10 = vaddlvq_u8(c10), u11 = vaddlvq_u8(c11);
        uint32_t u12 = vaddlvq_u8(c12), u13 = vaddlvq_u8(c13);
        uint32_t u20 = vaddlvq_u8(c20), u21 = vaddlvq_u8(c21);
        uint32_t u22 = vaddlvq_u8(c22), u23 = vaddlvq_u8(c23);
        uint32_t u30 = vaddlvq_u8(c30), u31 = vaddlvq_u8(c31);
        uint32_t u32 = vaddlvq_u8(c32), u33 = vaddlvq_u8(c33);
        for (int64_t w = Bv; w < B; ++w) {
            uint8_t xa0 = a0[w], xb0 = b0[w], xa1 = a1[w], xb1 = b1[w];
            uint8_t xa2 = a2[w], xb2 = b2[w], xa3 = a3[w], xb3 = b3[w];
            uint8_t xr, xs;
            #define HAPLA_IBS_TAIL4(RP, SP, U0, U1, U2, U3) \
                xr = (RP)[w]; xs = (SP)[w]; \
                if (!masked) { \
                    U0 += (xr == xa0) + (xr == xb0) + (xs == xa0) + (xs == xb0); \
                    U1 += (xr == xa1) + (xr == xb1) + (xs == xa1) + (xs == xb1); \
                    U2 += (xr == xa2) + (xr == xb2) + (xs == xa2) + (xs == xb2); \
                    U3 += (xr == xa3) + (xr == xb3) + (xs == xa3) + (xs == xb3); \
                } else { \
                    if (xr != 255) { \
                        U0 += (xr == xa0) + (xr == xb0); U1 += (xr == xa1) + (xr == xb1); \
                        U2 += (xr == xa2) + (xr == xb2); U3 += (xr == xa3) + (xr == xb3); \
                    } \
                    if (xs != 255) { \
                        U0 += (xs == xa0) + (xs == xb0); U1 += (xs == xa1) + (xs == xb1); \
                        U2 += (xs == xa2) + (xs == xb2); U3 += (xs == xa3) + (xs == xb3); \
                    } \
                }
            HAPLA_IBS_TAIL4(r0, s0, u00, u01, u02, u03);
            HAPLA_IBS_TAIL4(r1, s1, u10, u11, u12, u13);
            HAPLA_IBS_TAIL4(r2, s2, u20, u21, u22, u23);
            HAPLA_IBS_TAIL4(r3, s3, u30, u31, u32, u33);
            #undef HAPLA_IBS_TAIL4
        }
        double *G0 = G + (i0 + 0) * (i0 + 1) / 2 + j0;
        double *G1 = G + (i0 + 1) * (i0 + 2) / 2 + j0;
        double *G2 = G + (i0 + 2) * (i0 + 3) / 2 + j0;
        double *G3 = G + (i0 + 3) * (i0 + 4) / 2 + j0;
        G0[0] += (double)u00; G0[1] += (double)u01; G0[2] += (double)u02; G0[3] += (double)u03;
        G1[0] += (double)u10; G1[1] += (double)u11; G1[2] += (double)u12; G1[3] += (double)u13;
        G2[0] += (double)u20; G2[1] += (double)u21; G2[2] += (double)u22; G2[3] += (double)u23;
        G3[0] += (double)u30; G3[1] += (double)u31; G3[2] += (double)u32; G3[3] += (double)u33;
    }

    static void hapla_ibs_strip_neon(
        const uint8_t * HAPLA_RESTRICT H, int64_t B, double * HAPLA_RESTRICT G,
        int64_t i_beg, int64_t i_end, int masked
    ) {
        const int64_t stride = 2 * B;
        const int64_t Bv = B & ~((int64_t)15);
        const int64_t Bj = 64;
        for (int64_t j_beg = 0; j_beg < i_end; j_beg += Bj) {
            int64_t j_end = j_beg + Bj;
            if (j_end > i_end) j_end = i_end;
            int64_t i0 = i_beg;
            for (; i0 + 4 <= i_end; i0 += 4) {
                int64_t j_lim = (j_end <= i0) ? j_end : i0;
                int64_t j = j_beg;
                if (!masked) {
                    for (; j + 4 <= j_lim; j += 4) {
                        hapla_ibs_4x4_neon(H, B, Bv, G, i0, j, 0);
                    }
                } else {
                    for (; j + 4 <= j_lim; j += 4) {
                        hapla_ibs_4x4_neon(H, B, Bv, G, i0, j, 1);
                    }
                }
                for (int64_t u = 0; u < 4; ++u) {
                    int64_t i = i0 + u;
                    int64_t jl = (j_end <= i + 1) ? j_end : (i + 1);
                    const uint8_t *ri = H + i * stride, *si = ri + B;
                    double *Gi = G + i * (i + 1) / 2;
                    if (!masked) {
                        for (int64_t jj = j; jj < jl; ++jj) {
                            const uint8_t *aj = H + jj * stride;
                            Gi[jj] += (double)hapla_ibs_pair_neon(ri, si, aj, aj + B, B, Bv, 0);
                        }
                    } else {
                        for (int64_t jj = j; jj < jl; ++jj) {
                            const uint8_t *aj = H + jj * stride;
                            Gi[jj] += (double)hapla_ibs_pair_neon(ri, si, aj, aj + B, B, Bv, 1);
                        }
                    }
                }
            }
            for (int64_t i = i0; i < i_end; ++i) {
                int64_t jl = (j_end <= i + 1) ? j_end : (i + 1);
                const uint8_t *ri = H + i * stride, *si = ri + B;
                double *Gi = G + i * (i + 1) / 2;
                if (!masked) {
                    for (int64_t jj = j_beg; jj < jl; ++jj) {
                        const uint8_t *aj = H + jj * stride;
                        Gi[jj] += (double)hapla_ibs_pair_neon(ri, si, aj, aj + B, B, Bv, 0);
                    }
                } else {
                    for (int64_t jj = j_beg; jj < jl; ++jj) {
                        const uint8_t *aj = H + jj * stride;
                        Gi[jj] += (double)hapla_ibs_pair_neon(ri, si, aj, aj + B, B, Bv, 1);
                    }
                }
            }
        }
    }
    #endif

    // L2-tiled exact byte-IBS for row strip [i_beg, i_end) over B windows (complete or masked)
    static inline void hapla_ibs_strip(
        const uint8_t * HAPLA_RESTRICT H, int64_t B, double * HAPLA_RESTRICT G,
        int64_t i_beg, int64_t i_end, int masked, int isa
    ) {
        (void)isa;
        #if HAPLA_AVX512
        if (isa >= 2) {
            hapla_ibs_strip_avx512(H, B, G, i_beg, i_end, masked);
            return;
        }
        #endif
        #if HAPLA_AVX2_FMA
        if (isa >= 1) {
            hapla_ibs_strip_avx2(H, B, G, i_beg, i_end, masked);
            return;
        }
        #endif
        #if HAPLA_NEON
        hapla_ibs_strip_neon(H, B, G, i_beg, i_end, masked);
        return;
        #elif HAPLA_SSE2
        hapla_ibs_strip_sse2(H, B, G, i_beg, i_end, masked);
        return;
        #else
        const int64_t stride = 2 * B;
        for (int64_t i = i_beg; i < i_end; ++i) {
            const uint8_t *ri = H + i * stride, *si = ri + B;
            double *Gi = G + i * (i + 1) / 2;
            for (int64_t j = 0; j <= i; ++j) {
                const uint8_t *aj = H + j * stride, *bj = aj + B;
                uint32_t acc = 0;
                for (int64_t w = 0; w < B; ++w) {
                    uint8_t xr = ri[w], xs = si[w], xa = aj[w], xb = bj[w];
                    if (!masked) {
                        acc += (xr == xa) + (xr == xb) + (xs == xa) + (xs == xb);
                    } else {
                        if (xr != 255) acc += (xr == xa) + (xr == xb);
                        if (xs != 255) acc += (xs == xa) + (xs == xb);
                    }
                }
                Gi[j] += (double)acc;
            }
        }
        #endif
    }

    // L1-tiled 64x64 Z -> Hbuf transpose and M accumulation for complete windows
    static int hapla_pack_complete_tile(
        const uint8_t * HAPLA_RESTRICT Z, int64_t Hlen,
        const int64_t * HAPLA_RESTRICT c, const double * HAPLA_RESTRICT p,
        const int64_t * HAPLA_RESTRICT comp_w, int64_t t0, int64_t B,
        uint8_t * HAPLA_RESTRICT Hbuf, double * HAPLA_RESTRICT M,
        int64_t i0, int64_t ni
    ) {
        uint8_t tr[64][64], ts[64][64];
        double sm[64];
        int bad = 0;
        const int64_t stride = 2 * B;
        for (int64_t di = 0; di < ni; ++di) sm[di] = M[i0 + di];
        for (int64_t tbeg = 0; tbeg < B; tbeg += 64) {
            int64_t tb = (B - tbeg < 64) ? (B - tbeg) : 64;
            for (int64_t dt = 0; dt < tb; ++dt) {
                int64_t w = comp_w[t0 + tbeg + dt];
                int64_t k = c[w], kw = c[w + 1] - k;
                const uint8_t * HAPLA_RESTRICT zw = Z + w * Hlen + 2 * i0;
                const double * HAPLA_RESTRICT pw = p + k;
                for (int64_t di = 0; di < ni; ++di) {
                    uint8_t r = zw[2 * di], s = zw[2 * di + 1];
                    if ((int64_t)r >= kw || (int64_t)s >= kw) {
                        bad = 1;
                        continue;
                    }
                    tr[di][dt] = r;
                    ts[di][dt] = s;
                    sm[di] += pw[r] + pw[s];
                }
            }
            for (int64_t di = 0; di < ni; ++di) {
                uint8_t *dr = Hbuf + (i0 + di) * stride + tbeg;
                memcpy(dr, tr[di], (size_t)tb);
                memcpy(dr + B, ts[di], (size_t)tb);
            }
        }
        for (int64_t di = 0; di < ni; ++di) M[i0 + di] = sm[di];
        return bad;
    }

    // L1-tiled 64x64 Z -> Hbuf transpose, M/Qstar_W fill, and missingness count for incomplete windows
    static int hapla_pack_incomplete_tile(
        const uint8_t * HAPLA_RESTRICT Z, int64_t Hlen, int64_t N,
        const int64_t * HAPLA_RESTRICT c, const double * HAPLA_RESTRICT p,
        const double * HAPLA_RESTRICT p2, const int64_t * HAPLA_RESTRICT inc_w,
        int64_t t0, int64_t B, uint8_t * HAPLA_RESTRICT Hbuf,
        double * HAPLA_RESTRICT M, double * HAPLA_RESTRICT Qstar_W,
        int32_t * HAPLA_RESTRICT miss_cnt, int64_t i0, int64_t ni
    ) {
        uint8_t tr[64][64], ts[64][64];
        double sm[64];
        int32_t mc[64];
        int bad = 0;
        const int64_t stride = 2 * B;
        for (int64_t di = 0; di < ni; ++di) {
            sm[di] = M[i0 + di];
            mc[di] = 0;
        }
        for (int64_t tbeg = 0; tbeg < B; tbeg += 64) {
            int64_t tb = (B - tbeg < 64) ? (B - tbeg) : 64;
            for (int64_t dt = 0; dt < tb; ++dt) {
                int64_t w = inc_w[t0 + tbeg + dt];
                int64_t k = c[w], kw = c[w + 1] - k;
                double p2w = p2[w], hp2w = 0.5 * p2w;
                const uint8_t * HAPLA_RESTRICT zw = Z + w * Hlen + 2 * i0;
                const double * HAPLA_RESTRICT pw = p + k;
                double * HAPLA_RESTRICT qs = Qstar_W + (tbeg + dt) * N + i0;
                for (int64_t di = 0; di < ni; ++di) {
                    uint8_t r = zw[2 * di], s = zw[2 * di + 1];
                    if ((r != 255 && (int64_t)r >= kw) || (s != 255 && (int64_t)s >= kw)) {
                        bad = 1;
                        continue;
                    }
                    tr[di][dt] = r;
                    ts[di][dt] = s;
                    double mv = 0.0;
                    int d = 0;
                    if (r != 255) mv += pw[r]; else d += 1;
                    if (s != 255) mv += pw[s]; else d += 1;
                    sm[di] += mv + (double)d * p2w;
                    qs[di] = mv + (double)d * hp2w;
                    if (d > 0) mc[di] += 1;
                }
            }
            for (int64_t di = 0; di < ni; ++di) {
                uint8_t *dr = Hbuf + (i0 + di) * stride + tbeg;
                memcpy(dr, tr[di], (size_t)tb);
                memcpy(dr + B, ts[di], (size_t)tb);
            }
        }
        for (int64_t di = 0; di < ni; ++di) {
            M[i0 + di] = sm[di];
            miss_cnt[i0 + di] = mc[di];
        }
        return bad;
    }

    #if HAPLA_AVX512
    HAPLA_TARGET_AVX512
    static void hapla_inc_corr_sparse_strip_avx512(
        const double * HAPLA_RESTRICT Qstar_W,
        const int64_t * HAPLA_RESTRICT miss_ptr,
        const uint16_t * HAPLA_RESTRICT miss_t,
        const uint8_t * HAPLA_RESTRICT miss_d,
        const int32_t * HAPLA_RESTRICT miss_samples,
        int64_t n_ms, int64_t N, int64_t B,
        double * HAPLA_RESTRICT G, double * HAPLA_RESTRICT qi_buf,
        int64_t i_beg, int64_t i_end
    ) {
        // Term 1: unit-stride AXPY Gi[0..i] += sum_{e in miss(i)} d_e * Qstar_W[t_e, 0..i]
        for (int64_t i = i_beg; i < i_end; ++i) {
            int64_t e0 = miss_ptr[i], e1 = miss_ptr[i + 1];
            if (e0 == e1) continue;
            double * HAPLA_RESTRICT Gi = G + i * (i + 1) / 2;
            int64_t len = i + 1;
            int64_t e = e0;
            for (; e + 4 <= e1; e += 4) {
                __m512d vd0 = _mm512_set1_pd((double)miss_d[e + 0]);
                __m512d vd1 = _mm512_set1_pd((double)miss_d[e + 1]);
                __m512d vd2 = _mm512_set1_pd((double)miss_d[e + 2]);
                __m512d vd3 = _mm512_set1_pd((double)miss_d[e + 3]);
                const double *q0 = Qstar_W + (int64_t)miss_t[e + 0] * N;
                const double *q1 = Qstar_W + (int64_t)miss_t[e + 1] * N;
                const double *q2 = Qstar_W + (int64_t)miss_t[e + 2] * N;
                const double *q3 = Qstar_W + (int64_t)miss_t[e + 3] * N;
                int64_t j = 0;
                for (; j + 8 <= len; j += 8) {
                    __m512d vg = _mm512_loadu_pd(Gi + j);
                    vg = _mm512_fmadd_pd(vd0, _mm512_loadu_pd(q0 + j), vg);
                    vg = _mm512_fmadd_pd(vd1, _mm512_loadu_pd(q1 + j), vg);
                    vg = _mm512_fmadd_pd(vd2, _mm512_loadu_pd(q2 + j), vg);
                    vg = _mm512_fmadd_pd(vd3, _mm512_loadu_pd(q3 + j), vg);
                    _mm512_storeu_pd(Gi + j, vg);
                }
                if (j < len) {
                    __mmask8 mk = (__mmask8)((1u << (unsigned)(len - j)) - 1u);
                    __m512d vg = _mm512_maskz_loadu_pd(mk, Gi + j);
                    vg = _mm512_fmadd_pd(vd0, _mm512_maskz_loadu_pd(mk, q0 + j), vg);
                    vg = _mm512_fmadd_pd(vd1, _mm512_maskz_loadu_pd(mk, q1 + j), vg);
                    vg = _mm512_fmadd_pd(vd2, _mm512_maskz_loadu_pd(mk, q2 + j), vg);
                    vg = _mm512_fmadd_pd(vd3, _mm512_maskz_loadu_pd(mk, q3 + j), vg);
                    _mm512_mask_storeu_pd(Gi + j, mk, vg);
                }
            }
            for (; e < e1; ++e) {
                __m512d vd0 = _mm512_set1_pd((double)miss_d[e]);
                const double *q0 = Qstar_W + (int64_t)miss_t[e] * N;
                int64_t j = 0;
                for (; j + 8 <= len; j += 8) {
                    _mm512_storeu_pd(Gi + j, _mm512_fmadd_pd(vd0, _mm512_loadu_pd(q0 + j), _mm512_loadu_pd(Gi + j)));
                }
                if (j < len) {
                    __mmask8 mk = (__mmask8)((1u << (unsigned)(len - j)) - 1u);
                    __m512d vg = _mm512_fmadd_pd(vd0, _mm512_maskz_loadu_pd(mk, q0 + j), _mm512_maskz_loadu_pd(mk, Gi + j));
                    _mm512_mask_storeu_pd(Gi + j, mk, vg);
                }
            }
        }
        // Term 2: 8-row gathered strip over miss_samples[j <= r0 + nr - 1]
        if (n_ms <= 0 || (int64_t)miss_samples[0] >= i_end) return;
        for (int64_t r0 = i_beg; r0 < i_end; r0 += 8) {
            int64_t nr = (i_end - r0 < 8) ? (i_end - r0) : 8;
            if ((int64_t)miss_samples[0] >= r0 + nr) continue;
            for (int64_t t = 0; t < B; ++t) {
                const double *src = Qstar_W + t * N + r0;
                double *dst = qi_buf + 8 * t;
                for (int64_t di = 0; di < nr; ++di) dst[di] = src[di];
                for (int64_t di = nr; di < 8; ++di) dst[di] = 0.0;
            }
            double acc_arr[8];
            for (int64_t m = 0; m < n_ms; ++m) {
                int64_t j = (int64_t)miss_samples[m];
                if (j >= r0 + nr) break;
                int64_t e0 = miss_ptr[j], e1 = miss_ptr[j + 1];
                __m512d vacc = _mm512_setzero_pd();
                for (int64_t e = e0; e < e1; ++e) {
                    vacc = _mm512_fmadd_pd(
                        _mm512_set1_pd((double)miss_d[e]),
                        _mm512_loadu_pd(qi_buf + (int64_t)miss_t[e] * 8),
                        vacc
                    );
                }
                _mm512_storeu_pd(acc_arr, vacc);
                for (int64_t di = 0; di < nr; ++di) {
                    int64_t i = r0 + di;
                    if (j <= i) G[i * (i + 1) / 2 + j] += acc_arr[di];
                }
            }
        }
    }
    #endif

    #if HAPLA_AVX2_FMA
    HAPLA_TARGET_AVX2_FMA
    static void hapla_inc_corr_sparse_strip_avx2(
        const double * HAPLA_RESTRICT Qstar_W,
        const int64_t * HAPLA_RESTRICT miss_ptr,
        const uint16_t * HAPLA_RESTRICT miss_t,
        const uint8_t * HAPLA_RESTRICT miss_d,
        const int32_t * HAPLA_RESTRICT miss_samples,
        int64_t n_ms, int64_t N, int64_t B,
        double * HAPLA_RESTRICT G, double * HAPLA_RESTRICT qi_buf,
        int64_t i_beg, int64_t i_end
    ) {
        for (int64_t i = i_beg; i < i_end; ++i) {
            int64_t e0 = miss_ptr[i], e1 = miss_ptr[i + 1];
            if (e0 == e1) continue;
            double * HAPLA_RESTRICT Gi = G + i * (i + 1) / 2;
            int64_t len = i + 1;
            int64_t e = e0;
            for (; e + 4 <= e1; e += 4) {
                double d0 = (double)miss_d[e + 0], d1 = (double)miss_d[e + 1];
                double d2 = (double)miss_d[e + 2], d3 = (double)miss_d[e + 3];
                __m256d vd0 = _mm256_set1_pd(d0), vd1 = _mm256_set1_pd(d1);
                __m256d vd2 = _mm256_set1_pd(d2), vd3 = _mm256_set1_pd(d3);
                const double *q0 = Qstar_W + (int64_t)miss_t[e + 0] * N;
                const double *q1 = Qstar_W + (int64_t)miss_t[e + 1] * N;
                const double *q2 = Qstar_W + (int64_t)miss_t[e + 2] * N;
                const double *q3 = Qstar_W + (int64_t)miss_t[e + 3] * N;
                int64_t j = 0;
                for (; j + 4 <= len; j += 4) {
                    __m256d vg = _mm256_loadu_pd(Gi + j);
                    vg = _mm256_fmadd_pd(vd0, _mm256_loadu_pd(q0 + j), vg);
                    vg = _mm256_fmadd_pd(vd1, _mm256_loadu_pd(q1 + j), vg);
                    vg = _mm256_fmadd_pd(vd2, _mm256_loadu_pd(q2 + j), vg);
                    vg = _mm256_fmadd_pd(vd3, _mm256_loadu_pd(q3 + j), vg);
                    _mm256_storeu_pd(Gi + j, vg);
                }
                for (; j < len; ++j) {
                    double v = Gi[j];
                    v += d0 * q0[j]; v += d1 * q1[j]; v += d2 * q2[j]; v += d3 * q3[j];
                    Gi[j] = v;
                }
            }
            for (; e < e1; ++e) {
                double d0 = (double)miss_d[e];
                __m256d vd0 = _mm256_set1_pd(d0);
                const double *q0 = Qstar_W + (int64_t)miss_t[e] * N;
                int64_t j = 0;
                for (; j + 4 <= len; j += 4) {
                    _mm256_storeu_pd(Gi + j, _mm256_fmadd_pd(vd0, _mm256_loadu_pd(q0 + j), _mm256_loadu_pd(Gi + j)));
                }
                for (; j < len; ++j) Gi[j] += d0 * q0[j];
            }
        }
        if (n_ms <= 0 || (int64_t)miss_samples[0] >= i_end) return;
        for (int64_t r0 = i_beg; r0 < i_end; r0 += 8) {
            int64_t nr = (i_end - r0 < 8) ? (i_end - r0) : 8;
            if ((int64_t)miss_samples[0] >= r0 + nr) continue;
            for (int64_t t = 0; t < B; ++t) {
                const double *src = Qstar_W + t * N + r0;
                double *dst = qi_buf + 8 * t;
                for (int64_t di = 0; di < nr; ++di) dst[di] = src[di];
                for (int64_t di = nr; di < 8; ++di) dst[di] = 0.0;
            }
            double acc_arr[8];
            for (int64_t m = 0; m < n_ms; ++m) {
                int64_t j = (int64_t)miss_samples[m];
                if (j >= r0 + nr) break;
                int64_t e0 = miss_ptr[j], e1 = miss_ptr[j + 1];
                __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
                for (int64_t e = e0; e < e1; ++e) {
                    __m256d vd = _mm256_set1_pd((double)miss_d[e]);
                    const double *qt = qi_buf + (int64_t)miss_t[e] * 8;
                    a0 = _mm256_fmadd_pd(vd, _mm256_loadu_pd(qt), a0);
                    a1 = _mm256_fmadd_pd(vd, _mm256_loadu_pd(qt + 4), a1);
                }
                _mm256_storeu_pd(acc_arr, a0);
                _mm256_storeu_pd(acc_arr + 4, a1);
                for (int64_t di = 0; di < nr; ++di) {
                    int64_t i = r0 + di;
                    if (j <= i) G[i * (i + 1) / 2 + j] += acc_arr[di];
                }
            }
        }
    }
    #endif

    static inline void hapla_inc_corr_sparse_strip(
        const double * HAPLA_RESTRICT Qstar_W,
        const int64_t * HAPLA_RESTRICT miss_ptr,
        const uint16_t * HAPLA_RESTRICT miss_t,
        const uint8_t * HAPLA_RESTRICT miss_d,
        const int32_t * HAPLA_RESTRICT miss_samples,
        int64_t n_ms, int64_t N, int64_t B,
        double * HAPLA_RESTRICT G, double * HAPLA_RESTRICT qi_buf,
        int64_t i_beg, int64_t i_end, int isa
    ) {
        (void)isa;
        #if HAPLA_AVX512
        if (isa >= 2) {
            hapla_inc_corr_sparse_strip_avx512(
                Qstar_W, miss_ptr, miss_t, miss_d, miss_samples, n_ms, N, B, G, qi_buf, i_beg, i_end
            );
            return;
        }
        #endif
        #if HAPLA_AVX2_FMA
        if (isa >= 1) {
            hapla_inc_corr_sparse_strip_avx2(
                Qstar_W, miss_ptr, miss_t, miss_d, miss_samples, n_ms, N, B, G, qi_buf, i_beg, i_end
            );
            return;
        }
        #endif
        for (int64_t i = i_beg; i < i_end; ++i) {
            int64_t e0 = miss_ptr[i], e1 = miss_ptr[i + 1];
            if (e0 == e1) continue;
            double * HAPLA_RESTRICT Gi = G + i * (i + 1) / 2;
            int64_t len = i + 1;
            int64_t e = e0;
            for (; e + 4 <= e1; e += 4) {
                double d0 = (double)miss_d[e + 0], d1 = (double)miss_d[e + 1];
                double d2 = (double)miss_d[e + 2], d3 = (double)miss_d[e + 3];
                const double *q0 = Qstar_W + (int64_t)miss_t[e + 0] * N;
                const double *q1 = Qstar_W + (int64_t)miss_t[e + 1] * N;
                const double *q2 = Qstar_W + (int64_t)miss_t[e + 2] * N;
                const double *q3 = Qstar_W + (int64_t)miss_t[e + 3] * N;
                int64_t j = 0;
                #if HAPLA_NEON
                float64x2_t vd0 = vdupq_n_f64(d0), vd1 = vdupq_n_f64(d1);
                float64x2_t vd2 = vdupq_n_f64(d2), vd3 = vdupq_n_f64(d3);
                for (; j + 2 <= len; j += 2) {
                    float64x2_t vg = vld1q_f64(Gi + j);
                    vg = vfmaq_f64(vg, vd0, vld1q_f64(q0 + j));
                    vg = vfmaq_f64(vg, vd1, vld1q_f64(q1 + j));
                    vg = vfmaq_f64(vg, vd2, vld1q_f64(q2 + j));
                    vg = vfmaq_f64(vg, vd3, vld1q_f64(q3 + j));
                    vst1q_f64(Gi + j, vg);
                }
                #endif
                for (; j < len; ++j) {
                    double v = Gi[j];
                    v += d0 * q0[j]; v += d1 * q1[j]; v += d2 * q2[j]; v += d3 * q3[j];
                    Gi[j] = v;
                }
            }
            for (; e < e1; ++e) {
                double d0 = (double)miss_d[e];
                const double *q0 = Qstar_W + (int64_t)miss_t[e] * N;
                int64_t j = 0;
                #if HAPLA_NEON
                float64x2_t vd0 = vdupq_n_f64(d0);
                for (; j + 2 <= len; j += 2) {
                    vst1q_f64(Gi + j, vfmaq_f64(vld1q_f64(Gi + j), vd0, vld1q_f64(q0 + j)));
                }
                #endif
                for (; j < len; ++j) Gi[j] += d0 * q0[j];
            }
        }
        if (n_ms <= 0 || (int64_t)miss_samples[0] >= i_end) return;
        for (int64_t r0 = i_beg; r0 < i_end; r0 += 8) {
            int64_t nr = (i_end - r0 < 8) ? (i_end - r0) : 8;
            if ((int64_t)miss_samples[0] >= r0 + nr) continue;
            for (int64_t t = 0; t < B; ++t) {
                const double *src = Qstar_W + t * N + r0;
                double *dst = qi_buf + 8 * t;
                for (int64_t di = 0; di < nr; ++di) dst[di] = src[di];
                for (int64_t di = nr; di < 8; ++di) dst[di] = 0.0;
            }
            double acc_arr[8];
            for (int64_t m = 0; m < n_ms; ++m) {
                int64_t j = (int64_t)miss_samples[m];
                if (j >= r0 + nr) break;
                int64_t e0 = miss_ptr[j], e1 = miss_ptr[j + 1];
                #if HAPLA_NEON
                float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
                float64x2_t a2 = vdupq_n_f64(0.0), a3 = vdupq_n_f64(0.0);
                for (int64_t e = e0; e < e1; ++e) {
                    float64x2_t vd = vdupq_n_f64((double)miss_d[e]);
                    const double *qt = qi_buf + (int64_t)miss_t[e] * 8;
                    a0 = vfmaq_f64(a0, vd, vld1q_f64(qt + 0));
                    a1 = vfmaq_f64(a1, vd, vld1q_f64(qt + 2));
                    a2 = vfmaq_f64(a2, vd, vld1q_f64(qt + 4));
                    a3 = vfmaq_f64(a3, vd, vld1q_f64(qt + 6));
                }
                vst1q_f64(acc_arr + 0, a0); vst1q_f64(acc_arr + 2, a1);
                vst1q_f64(acc_arr + 4, a2); vst1q_f64(acc_arr + 6, a3);
                #else
                for (int64_t di = 0; di < 8; ++di) acc_arr[di] = 0.0;
                for (int64_t e = e0; e < e1; ++e) {
                    double d = (double)miss_d[e];
                    const double *qt = qi_buf + (int64_t)miss_t[e] * 8;
                    for (int64_t di = 0; di < nr; ++di) acc_arr[di] += d * qt[di];
                }
                #endif
                for (int64_t di = 0; di < nr; ++di) {
                    int64_t i = r0 + di;
                    if (j <= i) G[i * (i + 1) / 2 + j] += acc_arr[di];
                }
            }
        }
    }

    #if HAPLA_AVX512
    HAPLA_TARGET_AVX512_INL
    static inline double hapla_hsum512_pd(__m512d v) {
        __m256d s256 = _mm256_add_pd(_mm512_castpd512_pd256(v), _mm512_extractf64x4_pd(v, 1));
        __m128d s128 = _mm_add_pd(_mm256_castpd256_pd128(s256), _mm256_extractf128_pd(s256, 1));
        return _mm_cvtsd_f64(_mm_add_sd(s128, _mm_unpackhi_pd(s128, s128)));
    }

    HAPLA_TARGET_AVX512
    static void hapla_inc_corr_dense_strip_avx512(
        const double * HAPLA_RESTRICT D, const double * HAPLA_RESTRICT Q,
        int64_t B, double * HAPLA_RESTRICT G, int64_t i_beg, int64_t i_end
    ) {
        for (int64_t i0 = i_beg; i0 < i_end; i0 += 4) {
            int64_t ni = (i_end - i0 < 4) ? (i_end - i0) : 4;
            int64_t j_end = i0 + ni;
            if (ni == 4) {
                const double *di0 = D + (i0 + 0) * B, *qi0 = Q + (i0 + 0) * B;
                const double *di1 = D + (i0 + 1) * B, *qi1 = Q + (i0 + 1) * B;
                const double *di2 = D + (i0 + 2) * B, *qi2 = Q + (i0 + 2) * B;
                const double *di3 = D + (i0 + 3) * B, *qi3 = Q + (i0 + 3) * B;
                double *G0 = G + (i0 + 0) * (i0 + 1) / 2;
                double *G1 = G + (i0 + 1) * (i0 + 2) / 2;
                double *G2 = G + (i0 + 2) * (i0 + 3) / 2;
                double *G3 = G + (i0 + 3) * (i0 + 4) / 2;
                int64_t j = 0;
                for (; j + 2 <= i0; j += 2) {
                    const double *dj0 = D + (j + 0) * B, *qj0 = Q + (j + 0) * B;
                    const double *dj1 = D + (j + 1) * B, *qj1 = Q + (j + 1) * B;
                    __m512d a00 = _mm512_setzero_pd(), a01 = _mm512_setzero_pd();
                    __m512d a10 = _mm512_setzero_pd(), a11 = _mm512_setzero_pd();
                    __m512d a20 = _mm512_setzero_pd(), a21 = _mm512_setzero_pd();
                    __m512d a30 = _mm512_setzero_pd(), a31 = _mm512_setzero_pd();
                    int64_t t = 0;
                    for (; t + 8 <= B; t += 8) {
                        __m512d vdj0 = _mm512_loadu_pd(dj0 + t), vqj0 = _mm512_loadu_pd(qj0 + t);
                        __m512d vdj1 = _mm512_loadu_pd(dj1 + t), vqj1 = _mm512_loadu_pd(qj1 + t);
                        __m512d vdi, vqi;
                        vdi = _mm512_loadu_pd(di0 + t); vqi = _mm512_loadu_pd(qi0 + t);
                        a00 = _mm512_fmadd_pd(vdi, vqj0, _mm512_fmadd_pd(vqi, vdj0, a00));
                        a01 = _mm512_fmadd_pd(vdi, vqj1, _mm512_fmadd_pd(vqi, vdj1, a01));
                        vdi = _mm512_loadu_pd(di1 + t); vqi = _mm512_loadu_pd(qi1 + t);
                        a10 = _mm512_fmadd_pd(vdi, vqj0, _mm512_fmadd_pd(vqi, vdj0, a10));
                        a11 = _mm512_fmadd_pd(vdi, vqj1, _mm512_fmadd_pd(vqi, vdj1, a11));
                        vdi = _mm512_loadu_pd(di2 + t); vqi = _mm512_loadu_pd(qi2 + t);
                        a20 = _mm512_fmadd_pd(vdi, vqj0, _mm512_fmadd_pd(vqi, vdj0, a20));
                        a21 = _mm512_fmadd_pd(vdi, vqj1, _mm512_fmadd_pd(vqi, vdj1, a21));
                        vdi = _mm512_loadu_pd(di3 + t); vqi = _mm512_loadu_pd(qi3 + t);
                        a30 = _mm512_fmadd_pd(vdi, vqj0, _mm512_fmadd_pd(vqi, vdj0, a30));
                        a31 = _mm512_fmadd_pd(vdi, vqj1, _mm512_fmadd_pd(vqi, vdj1, a31));
                    }
                    double s00 = hapla_hsum512_pd(a00), s01 = hapla_hsum512_pd(a01);
                    double s10 = hapla_hsum512_pd(a10), s11 = hapla_hsum512_pd(a11);
                    double s20 = hapla_hsum512_pd(a20), s21 = hapla_hsum512_pd(a21);
                    double s30 = hapla_hsum512_pd(a30), s31 = hapla_hsum512_pd(a31);
                    for (; t < B; ++t) {
                        double xdj0 = dj0[t], xqj0 = qj0[t], xdj1 = dj1[t], xqj1 = qj1[t];
                        s00 += di0[t] * xqj0 + qi0[t] * xdj0; s01 += di0[t] * xqj1 + qi0[t] * xdj1;
                        s10 += di1[t] * xqj0 + qi1[t] * xdj0; s11 += di1[t] * xqj1 + qi1[t] * xdj1;
                        s20 += di2[t] * xqj0 + qi2[t] * xdj0; s21 += di2[t] * xqj1 + qi2[t] * xdj1;
                        s30 += di3[t] * xqj0 + qi3[t] * xdj0; s31 += di3[t] * xqj1 + qi3[t] * xdj1;
                    }
                    G0[j + 0] += s00; G0[j + 1] += s01;
                    G1[j + 0] += s10; G1[j + 1] += s11;
                    G2[j + 0] += s20; G2[j + 1] += s21;
                    G3[j + 0] += s30; G3[j + 1] += s31;
                }
                for (int64_t u = 0; u < 4; ++u) {
                    int64_t i = i0 + u;
                    const double *di = D + i * B, *qi = Q + i * B;
                    double *Gi = G + i * (i + 1) / 2;
                    for (int64_t jj = j; jj <= i; ++jj) {
                        const double *dj = D + jj * B, *qj = Q + jj * B;
                        __m512d va = _mm512_setzero_pd();
                        int64_t t = 0;
                        for (; t + 8 <= B; t += 8) {
                            va = _mm512_fmadd_pd(_mm512_loadu_pd(di + t), _mm512_loadu_pd(qj + t),
                                 _mm512_fmadd_pd(_mm512_loadu_pd(qi + t), _mm512_loadu_pd(dj + t), va));
                        }
                        double s = hapla_hsum512_pd(va);
                        for (; t < B; ++t) s += di[t] * qj[t] + qi[t] * dj[t];
                        Gi[jj] += s;
                    }
                }
            } else {
                for (int64_t i = i0; i < j_end; ++i) {
                    const double *di = D + i * B, *qi = Q + i * B;
                    double *Gi = G + i * (i + 1) / 2;
                    for (int64_t j = 0; j <= i; ++j) {
                        const double *dj = D + j * B, *qj = Q + j * B;
                        __m512d va = _mm512_setzero_pd();
                        int64_t t = 0;
                        for (; t + 8 <= B; t += 8) {
                            va = _mm512_fmadd_pd(_mm512_loadu_pd(di + t), _mm512_loadu_pd(qj + t),
                                 _mm512_fmadd_pd(_mm512_loadu_pd(qi + t), _mm512_loadu_pd(dj + t), va));
                        }
                        double s = hapla_hsum512_pd(va);
                        for (; t < B; ++t) s += di[t] * qj[t] + qi[t] * dj[t];
                        Gi[j] += s;
                    }
                }
            }
        }
    }
    #endif

    #if HAPLA_AVX2_FMA
    HAPLA_TARGET_AVX2_FMA_INL
    static inline double hapla_hsum256_pd(__m256d v) {
        __m128d s128 = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
        return _mm_cvtsd_f64(_mm_add_sd(s128, _mm_unpackhi_pd(s128, s128)));
    }

    HAPLA_TARGET_AVX2_FMA
    static void hapla_inc_corr_dense_strip_avx2(
        const double * HAPLA_RESTRICT D, const double * HAPLA_RESTRICT Q,
        int64_t B, double * HAPLA_RESTRICT G, int64_t i_beg, int64_t i_end
    ) {
        for (int64_t i0 = i_beg; i0 < i_end; i0 += 4) {
            int64_t ni = (i_end - i0 < 4) ? (i_end - i0) : 4;
            int64_t j_end = i0 + ni;
            if (ni == 4) {
                const double *di0 = D + (i0 + 0) * B, *qi0 = Q + (i0 + 0) * B;
                const double *di1 = D + (i0 + 1) * B, *qi1 = Q + (i0 + 1) * B;
                const double *di2 = D + (i0 + 2) * B, *qi2 = Q + (i0 + 2) * B;
                const double *di3 = D + (i0 + 3) * B, *qi3 = Q + (i0 + 3) * B;
                double *G0 = G + (i0 + 0) * (i0 + 1) / 2;
                double *G1 = G + (i0 + 1) * (i0 + 2) / 2;
                double *G2 = G + (i0 + 2) * (i0 + 3) / 2;
                double *G3 = G + (i0 + 3) * (i0 + 4) / 2;
                int64_t j = 0;
                for (; j + 2 <= i0; j += 2) {
                    const double *dj0 = D + (j + 0) * B, *qj0 = Q + (j + 0) * B;
                    const double *dj1 = D + (j + 1) * B, *qj1 = Q + (j + 1) * B;
                    __m256d a00 = _mm256_setzero_pd(), a01 = _mm256_setzero_pd();
                    __m256d a10 = _mm256_setzero_pd(), a11 = _mm256_setzero_pd();
                    __m256d a20 = _mm256_setzero_pd(), a21 = _mm256_setzero_pd();
                    __m256d a30 = _mm256_setzero_pd(), a31 = _mm256_setzero_pd();
                    int64_t t = 0;
                    for (; t + 4 <= B; t += 4) {
                        __m256d vdj0 = _mm256_loadu_pd(dj0 + t), vqj0 = _mm256_loadu_pd(qj0 + t);
                        __m256d vdj1 = _mm256_loadu_pd(dj1 + t), vqj1 = _mm256_loadu_pd(qj1 + t);
                        __m256d vdi, vqi;
                        vdi = _mm256_loadu_pd(di0 + t); vqi = _mm256_loadu_pd(qi0 + t);
                        a00 = _mm256_fmadd_pd(vdi, vqj0, _mm256_fmadd_pd(vqi, vdj0, a00));
                        a01 = _mm256_fmadd_pd(vdi, vqj1, _mm256_fmadd_pd(vqi, vdj1, a01));
                        vdi = _mm256_loadu_pd(di1 + t); vqi = _mm256_loadu_pd(qi1 + t);
                        a10 = _mm256_fmadd_pd(vdi, vqj0, _mm256_fmadd_pd(vqi, vdj0, a10));
                        a11 = _mm256_fmadd_pd(vdi, vqj1, _mm256_fmadd_pd(vqi, vdj1, a11));
                        vdi = _mm256_loadu_pd(di2 + t); vqi = _mm256_loadu_pd(qi2 + t);
                        a20 = _mm256_fmadd_pd(vdi, vqj0, _mm256_fmadd_pd(vqi, vdj0, a20));
                        a21 = _mm256_fmadd_pd(vdi, vqj1, _mm256_fmadd_pd(vqi, vdj1, a21));
                        vdi = _mm256_loadu_pd(di3 + t); vqi = _mm256_loadu_pd(qi3 + t);
                        a30 = _mm256_fmadd_pd(vdi, vqj0, _mm256_fmadd_pd(vqi, vdj0, a30));
                        a31 = _mm256_fmadd_pd(vdi, vqj1, _mm256_fmadd_pd(vqi, vdj1, a31));
                    }
                    double s00 = hapla_hsum256_pd(a00), s01 = hapla_hsum256_pd(a01);
                    double s10 = hapla_hsum256_pd(a10), s11 = hapla_hsum256_pd(a11);
                    double s20 = hapla_hsum256_pd(a20), s21 = hapla_hsum256_pd(a21);
                    double s30 = hapla_hsum256_pd(a30), s31 = hapla_hsum256_pd(a31);
                    for (; t < B; ++t) {
                        double xdj0 = dj0[t], xqj0 = qj0[t], xdj1 = dj1[t], xqj1 = qj1[t];
                        s00 += di0[t] * xqj0 + qi0[t] * xdj0; s01 += di0[t] * xqj1 + qi0[t] * xdj1;
                        s10 += di1[t] * xqj0 + qi1[t] * xdj0; s11 += di1[t] * xqj1 + qi1[t] * xdj1;
                        s20 += di2[t] * xqj0 + qi2[t] * xdj0; s21 += di2[t] * xqj1 + qi2[t] * xdj1;
                        s30 += di3[t] * xqj0 + qi3[t] * xdj0; s31 += di3[t] * xqj1 + qi3[t] * xdj1;
                    }
                    G0[j + 0] += s00; G0[j + 1] += s01;
                    G1[j + 0] += s10; G1[j + 1] += s11;
                    G2[j + 0] += s20; G2[j + 1] += s21;
                    G3[j + 0] += s30; G3[j + 1] += s31;
                }
                for (int64_t u = 0; u < 4; ++u) {
                    int64_t i = i0 + u;
                    const double *di = D + i * B, *qi = Q + i * B;
                    double *Gi = G + i * (i + 1) / 2;
                    for (int64_t jj = j; jj <= i; ++jj) {
                        const double *dj = D + jj * B, *qj = Q + jj * B;
                        __m256d va = _mm256_setzero_pd();
                        int64_t t = 0;
                        for (; t + 4 <= B; t += 4) {
                            va = _mm256_fmadd_pd(_mm256_loadu_pd(di + t), _mm256_loadu_pd(qj + t),
                                 _mm256_fmadd_pd(_mm256_loadu_pd(qi + t), _mm256_loadu_pd(dj + t), va));
                        }
                        double s = hapla_hsum256_pd(va);
                        for (; t < B; ++t) s += di[t] * qj[t] + qi[t] * dj[t];
                        Gi[jj] += s;
                    }
                }
            } else {
                for (int64_t i = i0; i < j_end; ++i) {
                    const double *di = D + i * B, *qi = Q + i * B;
                    double *Gi = G + i * (i + 1) / 2;
                    for (int64_t j = 0; j <= i; ++j) {
                        const double *dj = D + j * B, *qj = Q + j * B;
                        __m256d va = _mm256_setzero_pd();
                        int64_t t = 0;
                        for (; t + 4 <= B; t += 4) {
                            va = _mm256_fmadd_pd(_mm256_loadu_pd(di + t), _mm256_loadu_pd(qj + t),
                                 _mm256_fmadd_pd(_mm256_loadu_pd(qi + t), _mm256_loadu_pd(dj + t), va));
                        }
                        double s = hapla_hsum256_pd(va);
                        for (; t < B; ++t) s += di[t] * qj[t] + qi[t] * dj[t];
                        Gi[j] += s;
                    }
                }
            }
        }
    }
    #endif

    static inline void hapla_inc_corr_dense_strip(
        const double * HAPLA_RESTRICT D, const double * HAPLA_RESTRICT Q,
        int64_t B, double * HAPLA_RESTRICT G, int64_t i_beg, int64_t i_end, int isa
    ) {
        (void)isa;
        #if HAPLA_AVX512
        if (isa >= 2) {
            hapla_inc_corr_dense_strip_avx512(D, Q, B, G, i_beg, i_end);
            return;
        }
        #endif
        #if HAPLA_AVX2_FMA
        if (isa >= 1) {
            hapla_inc_corr_dense_strip_avx2(D, Q, B, G, i_beg, i_end);
            return;
        }
        #endif
        #if HAPLA_NEON
        for (int64_t i0 = i_beg; i0 < i_end; i0 += 4) {
            int64_t ni = (i_end - i0 < 4) ? (i_end - i0) : 4;
            int64_t j_end = i0 + ni;
            if (ni == 4) {
                const double *di0 = D + (i0 + 0) * B, *qi0 = Q + (i0 + 0) * B;
                const double *di1 = D + (i0 + 1) * B, *qi1 = Q + (i0 + 1) * B;
                const double *di2 = D + (i0 + 2) * B, *qi2 = Q + (i0 + 2) * B;
                const double *di3 = D + (i0 + 3) * B, *qi3 = Q + (i0 + 3) * B;
                double *G0 = G + (i0 + 0) * (i0 + 1) / 2;
                double *G1 = G + (i0 + 1) * (i0 + 2) / 2;
                double *G2 = G + (i0 + 2) * (i0 + 3) / 2;
                double *G3 = G + (i0 + 3) * (i0 + 4) / 2;
                int64_t j = 0;
                for (; j + 2 <= i0; j += 2) {
                    const double *dj0 = D + (j + 0) * B, *qj0 = Q + (j + 0) * B;
                    const double *dj1 = D + (j + 1) * B, *qj1 = Q + (j + 1) * B;
                    float64x2_t a00 = vdupq_n_f64(0.0), a01 = vdupq_n_f64(0.0);
                    float64x2_t a10 = vdupq_n_f64(0.0), a11 = vdupq_n_f64(0.0);
                    float64x2_t a20 = vdupq_n_f64(0.0), a21 = vdupq_n_f64(0.0);
                    float64x2_t a30 = vdupq_n_f64(0.0), a31 = vdupq_n_f64(0.0);
                    int64_t t = 0;
                    for (; t + 2 <= B; t += 2) {
                        float64x2_t vdj0 = vld1q_f64(dj0 + t), vqj0 = vld1q_f64(qj0 + t);
                        float64x2_t vdj1 = vld1q_f64(dj1 + t), vqj1 = vld1q_f64(qj1 + t);
                        float64x2_t vdi, vqi;
                        vdi = vld1q_f64(di0 + t); vqi = vld1q_f64(qi0 + t);
                        a00 = vfmaq_f64(vfmaq_f64(a00, vqi, vdj0), vdi, vqj0);
                        a01 = vfmaq_f64(vfmaq_f64(a01, vqi, vdj1), vdi, vqj1);
                        vdi = vld1q_f64(di1 + t); vqi = vld1q_f64(qi1 + t);
                        a10 = vfmaq_f64(vfmaq_f64(a10, vqi, vdj0), vdi, vqj0);
                        a11 = vfmaq_f64(vfmaq_f64(a11, vqi, vdj1), vdi, vqj1);
                        vdi = vld1q_f64(di2 + t); vqi = vld1q_f64(qi2 + t);
                        a20 = vfmaq_f64(vfmaq_f64(a20, vqi, vdj0), vdi, vqj0);
                        a21 = vfmaq_f64(vfmaq_f64(a21, vqi, vdj1), vdi, vqj1);
                        vdi = vld1q_f64(di3 + t); vqi = vld1q_f64(qi3 + t);
                        a30 = vfmaq_f64(vfmaq_f64(a30, vqi, vdj0), vdi, vqj0);
                        a31 = vfmaq_f64(vfmaq_f64(a31, vqi, vdj1), vdi, vqj1);
                    }
                    double s00 = vaddvq_f64(a00), s01 = vaddvq_f64(a01);
                    double s10 = vaddvq_f64(a10), s11 = vaddvq_f64(a11);
                    double s20 = vaddvq_f64(a20), s21 = vaddvq_f64(a21);
                    double s30 = vaddvq_f64(a30), s31 = vaddvq_f64(a31);
                    for (; t < B; ++t) {
                        double xdj0 = dj0[t], xqj0 = qj0[t], xdj1 = dj1[t], xqj1 = qj1[t];
                        s00 += di0[t] * xqj0 + qi0[t] * xdj0; s01 += di0[t] * xqj1 + qi0[t] * xdj1;
                        s10 += di1[t] * xqj0 + qi1[t] * xdj0; s11 += di1[t] * xqj1 + qi1[t] * xdj1;
                        s20 += di2[t] * xqj0 + qi2[t] * xdj0; s21 += di2[t] * xqj1 + qi2[t] * xdj1;
                        s30 += di3[t] * xqj0 + qi3[t] * xdj0; s31 += di3[t] * xqj1 + qi3[t] * xdj1;
                    }
                    G0[j + 0] += s00; G0[j + 1] += s01;
                    G1[j + 0] += s10; G1[j + 1] += s11;
                    G2[j + 0] += s20; G2[j + 1] += s21;
                    G3[j + 0] += s30; G3[j + 1] += s31;
                }
                for (int64_t u = 0; u < 4; ++u) {
                    int64_t i = i0 + u;
                    const double *di = D + i * B, *qi = Q + i * B;
                    double *Gi = G + i * (i + 1) / 2;
                    for (int64_t jj = j; jj <= i; ++jj) {
                        const double *dj = D + jj * B, *qj = Q + jj * B;
                        float64x2_t va = vdupq_n_f64(0.0);
                        int64_t t = 0;
                        for (; t + 2 <= B; t += 2) {
                            va = vfmaq_f64(vfmaq_f64(va, vld1q_f64(qi + t), vld1q_f64(dj + t)),
                                           vld1q_f64(di + t), vld1q_f64(qj + t));
                        }
                        double s = vaddvq_f64(va);
                        for (; t < B; ++t) s += di[t] * qj[t] + qi[t] * dj[t];
                        Gi[jj] += s;
                    }
                }
            } else {
                for (int64_t i = i0; i < j_end; ++i) {
                    const double *di = D + i * B, *qi = Q + i * B;
                    double *Gi = G + i * (i + 1) / 2;
                    for (int64_t j = 0; j <= i; ++j) {
                        const double *dj = D + j * B, *qj = Q + j * B;
                        float64x2_t va = vdupq_n_f64(0.0);
                        int64_t t = 0;
                        for (; t + 2 <= B; t += 2) {
                            va = vfmaq_f64(vfmaq_f64(va, vld1q_f64(qi + t), vld1q_f64(dj + t)),
                                           vld1q_f64(di + t), vld1q_f64(qj + t));
                        }
                        double s = vaddvq_f64(va);
                        for (; t < B; ++t) s += di[t] * qj[t] + qi[t] * dj[t];
                        Gi[j] += s;
                    }
                }
            }
        }
        #else
        for (int64_t i = i_beg; i < i_end; ++i) {
            const double *di = D + i * B, *qi = Q + i * B;
            double *Gi = G + i * (i + 1) / 2;
            for (int64_t j = 0; j <= i; ++j) {
                const double *dj = D + j * B, *qj = Q + j * B;
                double s = 0.0;
                for (int64_t t = 0; t < B; ++t) s += di[t] * qj[t] + qi[t] * dj[t];
                Gi[j] += s;
            }
        }
        #endif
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

    typedef struct {
        char *name;
        size_t name_len;
        double *vals;
        int64_t len;
        int64_t cap;
    } hapla_map_chr;

    typedef struct {
        hapla_map_chr *items;
        int64_t n;
        int64_t cap;
    } hapla_map_buf;

    static void hapla_map_free(hapla_map_buf *mb) {
        if (mb->items != NULL) {
            for (int64_t i = 0; i < mb->n; ++i) {
                free(mb->items[i].name);
                free(mb->items[i].vals);
            }
            free(mb->items);
            mb->items = NULL;
        }
        mb->n = 0;
        mb->cap = 0;
    }

    static inline int hapla_parse_bp(const char *s, const char *end, double *out_val) {
        if (s >= end) return -1;
        const char *p = s;
        uint64_t iv = 0;
        int nd = 0;
        while (p < end) {
            unsigned int d = (unsigned int)(unsigned char)(*p) - '0';
            if (d > 9U) break;
            if (nd < 15) {
                iv = iv * 10ULL + d;
                nd++;
            } else {
                nd = 16;
                break;
            }
            p++;
        }
        if (p == end && nd > 0 && nd <= 15) {
            if (iv < 1ULL) return -1;
            *out_val = (double)iv;
            return 0;
        }
        double v = 0.0;
        if (hapla_parse_double(s, end, &v) != 0) return -1;
        if (!isfinite(v) || v < 1.0 || v != trunc(v)) return -1;
        *out_val = v;
        return 0;
    }

    static int hapla_parse_map_buf(
        const char * HAPLA_RESTRICT data,
        int64_t n,
        int col_chr,
        int col_bp,
        int col_cm,
        int allow_blank,
        int allow_comment,
        hapla_map_buf *mb
    ) {
        mb->items = NULL;
        mb->n = 0;
        mb->cap = 0;
        int max_col = col_chr;
        if (col_bp > max_col) max_col = col_bp;
        if (col_cm > max_col) max_col = col_cm;
        int64_t pos = 0;
        int64_t last_idx = -1;
        while (pos < n) {
            int64_t start = pos;
            const char *nl = (const char *)memchr(data + pos, '\n', (size_t)(n - pos));
            int64_t end;
            if (nl != NULL) {
                end = (int64_t)(nl - data);
                pos = end + 1;
            } else {
                end = n;
                pos = n;
            }
            const char *cr = (const char *)memchr(data + start, '\r', (size_t)(end - start));
            if (cr != NULL) {
                if (cr + 1 < data + end) {
                    end = (int64_t)(cr - data);
                    pos = end + 1;
                } else {
                    end = (int64_t)(cr - data);
                }
            }
            const char *p = data + start;
            const char *le = data + end;
            // Defer non-ASCII lines to Python for Unicode whitespace/label parity
            for (const char *q = p; q < le; ++q) {
                if ((unsigned char)(*q) >= 0x80U) return -1;
            }
            while (p < le && hapla_is_hspace(*p)) p++;
            if (p >= le) {
                if (!allow_blank) return -1;
                continue;
            }
            if (*p == '#') {
                if (!allow_comment) return -1;
                continue;
            }
            const char *c_beg = NULL, *c_end = NULL;
            const char *b_beg = NULL, *b_end = NULL;
            const char *m_beg = NULL, *m_end = NULL;
            int col = 0;
            while (p < le && col <= max_col) {
                const char *tok = p;
                while (p < le && !hapla_is_hspace(*p)) p++;
                if (col == col_chr) { c_beg = tok; c_end = p; }
                if (col == col_bp)  { b_beg = tok; b_end = p; }
                if (col == col_cm)  { m_beg = tok; m_end = p; }
                col++;
                while (p < le && hapla_is_hspace(*p)) p++;
            }
            if (c_beg == NULL || b_beg == NULL || m_beg == NULL) return -1;
            size_t c_len = (size_t)(c_end - c_beg);
            if (c_len >= 3 && c_beg[0] == 'c' && c_beg[1] == 'h' && c_beg[2] == 'r') {
                c_beg += 3;
                c_len -= 3;
            }
            if (c_len == 0) return -1;
            double bp = 0.0, cm = 0.0;
            if (hapla_parse_bp(b_beg, b_end, &bp) != 0) return -1;
            if (hapla_parse_double(m_beg, m_end, &cm) != 0) return -1;
            if (!isfinite(cm) || cm < 0.0) return -1;

            int64_t idx = -1;
            if (last_idx >= 0 && mb->items[last_idx].name_len == c_len &&
                    memcmp(mb->items[last_idx].name, c_beg, c_len) == 0) {
                idx = last_idx;
            } else {
                for (int64_t i = 0; i < mb->n; ++i) {
                    if (mb->items[i].name_len == c_len &&
                            memcmp(mb->items[i].name, c_beg, c_len) == 0) {
                        idx = i;
                        break;
                    }
                }
                if (idx < 0) {
                    if (mb->n == mb->cap) {
                        int64_t ncap = mb->cap ? mb->cap * 2 : 32;
                        hapla_map_chr *ni = (hapla_map_chr *)realloc(
                            mb->items, (size_t)ncap * sizeof(hapla_map_chr)
                        );
                        if (ni == NULL) return -2;
                        mb->items = ni;
                        mb->cap = ncap;
                    }
                    idx = mb->n;
                    char *nm = (char *)malloc(c_len);
                    double *vs = (double *)malloc(4096U * 2U * sizeof(double));
                    if (nm == NULL || vs == NULL) {
                        free(nm);
                        free(vs);
                        return -2;
                    }
                    memcpy(nm, c_beg, c_len);
                    mb->items[idx].name = nm;
                    mb->items[idx].name_len = c_len;
                    mb->items[idx].vals = vs;
                    mb->items[idx].len = 0;
                    mb->items[idx].cap = 4096;
                    mb->n++;
                }
                last_idx = idx;
            }
            hapla_map_chr *ch = &mb->items[idx];
            if (ch->len == ch->cap) {
                int64_t ncap = ch->cap * 2;
                double *nv = (double *)realloc(ch->vals, (size_t)ncap * 2U * sizeof(double));
                if (nv == NULL) return -2;
                ch->vals = nv;
                ch->cap = ncap;
            }
            ch->vals[2 * ch->len] = bp;
            ch->vals[2 * ch->len + 1] = cm;
            ch->len++;
        }
        return 0;
    }
    """
    ctypedef struct hapla_map_chr:
        char* name
        size_t name_len
        f64* vals
        i64 len
        i64 cap

    ctypedef struct hapla_map_buf:
        hapla_map_chr* items
        i64 n
        i64 cap

    void hapla_map_free(hapla_map_buf* mb) noexcept nogil
    int hapla_parse_map_buf(
        const char* data, i64 n, int col_chr, int col_bp, int col_cm,
        int allow_blank, int allow_comment, hapla_map_buf* mb,
    ) noexcept nogil
    int hapla_clamp_threads(int threads) noexcept nogil
    int hapla_check_z_win(const u8* zw, i64 H, i64 K, int complete) noexcept nogil
    void hapla_left_accum_1win(
        const u8* zw, i64 cw0, const f64* Q, f64* A, f64* miss_w,
        i64 i_beg, i64 i_end, i64 L, int has_miss,
    ) noexcept nogil
    void hapla_left_accum_4win(
        const u8* Z, i64 w0, i64 H, const i64* c, const f64* Q, f64* A, f64* miss4,
        i64 i_beg, i64 i_end, i64 L, int has_miss, int isa,
    ) noexcept nogil
    void hapla_left_finalize_win(
        i64 cw0, i64 cw1, const f64* p, const f64* a, const f64* sums, const f64* miss_w,
        f64* A, f64* sw, i64 L, int scale2, int isa,
    ) noexcept nogil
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
    void hapla_left_miss_4win(
        const u8* Z, i64 w0, i64 H, const i64* c, const i64* obs, const f64* p, const f64* a,
        const f64* Q, const f64* sums, f64* A, f64* miss4, f64* sw,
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
    void hapla_ibs_strip(
        const u8* H, i64 B, f64* G, i64 i_beg, i64 i_end, int masked, int isa,
    ) noexcept nogil
    int hapla_pack_complete_tile(
        const u8* Z, i64 Hlen, const i64* c, const f64* p, const i64* comp_w,
        i64 t0, i64 B, u8* Hbuf, f64* M, i64 i0, i64 ni,
    ) noexcept nogil
    int hapla_pack_incomplete_tile(
        const u8* Z, i64 Hlen, i64 N, const i64* c, const f64* p, const f64* p2,
        const i64* inc_w, i64 t0, i64 B, u8* Hbuf, f64* M, f64* Qstar_W,
        i32* miss_cnt, i64 i0, i64 ni,
    ) noexcept nogil
    void hapla_inc_corr_sparse_strip(
        const f64* Qstar_W, const i64* miss_ptr, const u16* miss_t, const u8* miss_d,
        const i32* miss_samples, i64 n_ms, i64 N, i64 B, f64* G, f64* qi_buf,
        i64 i_beg, i64 i_end, int isa,
    ) noexcept nogil
    void hapla_inc_corr_dense_strip(
        const f64* D, const f64* Q, i64 B, f64* G, i64 i_beg, i64 i_end, int isa,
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
        Py_ssize_t h, k, total = 0, H4
        u64[256] cnt0
        u64[256] cnt1
        u64[256] cnt2
        u64[256] cnt3
        u8 limit = K
        int bad = 0
    if p == NULL and levels == NULL:
        for h in range(H):
            total += z[h] != 255
            bad |= (z[h] != 255) & (z[h] >= limit)
        obs[0] = total
        return bad
    memset(&cnt0[0], 0, 256 * sizeof(u64))
    if H >= 512:
        memset(&cnt1[0], 0, 256 * sizeof(u64))
        memset(&cnt2[0], 0, 256 * sizeof(u64))
        memset(&cnt3[0], 0, 256 * sizeof(u64))
        H4 = H & ~3
        for h in range(0, H4, 4):
            cnt0[z[h]] += 1
            cnt1[z[h + 1]] += 1
            cnt2[z[h + 2]] += 1
            cnt3[z[h + 3]] += 1
        for h in range(H4, H):
            cnt0[z[h]] += 1
        for k in range(256):
            cnt0[k] += cnt1[k] + cnt2[k] + cnt3[k]
    else:
        for h in range(H):
            cnt0[z[h]] += 1
    for k in range(K, 255):
        if cnt0[k]:
            bad = 1
    obs[0] = H - cnt0[255]
    if levels != NULL:
        levels[0] = 0
        for k in range(K):
            levels[0] += cnt0[k] != 0
    if p != NULL:
        if obs[0]:
            for k in range(K):
                p[k] = <f64>cnt0[k] / obs[0]
        else:
            for k in range(K):
                p[k] = 0.0
    return bad


### Single-pass validation, frequencies, levels, and empirical dosage variation
cdef int _frequency_var(
    const u8* z,
    Py_ssize_t N,
    Py_ssize_t K,
    f64* p,
    i64* obs,
    u8* levels,
    f64* out,
) noexcept nogil:
    cdef:
        u64[256] cnt0
        u64[256] cnt1
        u64[256] hom
        u64[256] het
        u64[256] one
        Py_ssize_t i, N2, k, r, s, r1, s1, full = 0, partial = 0
        u64 cnt_k, hom_k, het_k
        f64 q, x
    memset(&cnt0[0], 0, 256 * sizeof(u64))
    memset(&cnt1[0], 0, 256 * sizeof(u64))
    memset(&hom[0], 0, 256 * sizeof(u64))
    N2 = N & ~1
    for i in range(0, N2, 2):
        r, s = z[2 * i], z[2 * i + 1]
        r1, s1 = z[2 * i + 2], z[2 * i + 3]
        cnt0[r] += 1
        cnt1[s] += 1
        hom[r] += (r == s)
        cnt0[r1] += 1
        cnt1[s1] += 1
        hom[r1] += (r1 == s1)
    if N2 < N:
        r, s = z[2 * N2], z[2 * N2 + 1]
        cnt0[r] += 1
        cnt1[s] += 1
        hom[r] += (r == s)
    for k in range(256):
        cnt0[k] += cnt1[k]
    if cnt0[255] == 0:
        for k in range(K, 255):
            if cnt0[k]:
                return 1
        obs[0] = 2 * N
        if levels != NULL:
            levels[0] = 0
        if obs[0]:
            for k in range(K):
                cnt_k = cnt0[k]
                hom_k = hom[k]
                het_k = cnt_k - 2 * hom_k
                if levels != NULL:
                    levels[0] += cnt_k != 0
                q = <f64>cnt_k / obs[0]
                p[k] = q
                x = 1.0 - 2.0 * q
                out[k] = (
                    4 * hom_k * (1.0 - q) * (1.0 - q)
                    + het_k * x * x
                    + 4 * (N - hom_k - het_k) * q * q
                )
        else:
            for k in range(K):
                p[k] = 0.0
                out[k] = 0.0
        return 0
    # Slow path when missing entries (255) are present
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
    obs[0] = 2 * full + partial
    if levels != NULL:
        levels[0] = 0
    if obs[0]:
        for k in range(K):
            cnt_k = 2 * hom[k] + het[k] + one[k]
            if levels != NULL:
                levels[0] += cnt_k != 0
            q = <f64>cnt_k / obs[0]
            p[k] = q
            x = 1.0 - 2.0 * q
            out[k] = (
                4 * hom[k] * (1.0 - q) * (1.0 - q)
                + het[k] * x * x
                + 4 * (full - hom[k] - het[k]) * q * q
                + one[k] * (1.0 - q) * (1.0 - q)
                + (partial - one[k]) * q * q
            )
    else:
        for k in range(K):
            p[k] = 0.0
            out[k] = 0.0
    return 0


### Validate labels while counting each window once
cpdef void frequencies(
    const u8[:, ::1] Z,
    const i64[::1] c,
    f64[::1] p,
    i64[::1] obs,
    u8[::1] levels = None,
    f64[::1] var = None,
):
    cdef:
        Py_ssize_t W = Z.shape[0], H = Z.shape[1], N = H // 2, w
        int bad = 0
    if H == 0 or H % 2 or c.shape[0] != W + 1 or c[0] != 0 or obs.shape[0] != W:
        raise ValueError("Invalid assignment or frequency dimensions")
    if p is not None and c[W] != p.shape[0]:
        raise ValueError("Invalid frequency dimensions")
    if levels is not None and levels.shape[0] != W:
        raise ValueError("Invalid observed-category dimensions")
    if var is not None:
        if p is None or var.shape[0] != c[W]:
            raise ValueError("Invalid dosage variation dimensions")
    for w in range(W):
        if not 0 <= c[w + 1] - c[w] <= 255:
            raise ValueError("Population structure requires 0..255 clusters per window")
    if var is not None:
        for w in prange(W, nogil=True, schedule="static"):
            if c[w + 1] > c[w]:
                bad |= _frequency_var(
                    &Z[w, 0],
                    N,
                    c[w + 1] - c[w],
                    &p[c[w]],
                    &obs[w],
                    &levels[w] if levels is not None else NULL,
                    &var[c[w]],
                )
            else:
                bad |= _frequency(
                    &Z[w, 0],
                    H,
                    0,
                    NULL,
                    &obs[w],
                    &levels[w] if levels is not None else NULL,
                )
    else:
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
        else:
            bad |= hapla_check_z_win(&Z[w, 0], 2 * N, 0, 0)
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
    bint check = True,
):
    cdef:
        Py_ssize_t W = Z.shape[0], N = Q.shape[0], L = Q.shape[1], Ktot
        Py_ssize_t w, wb, ngrp, l, i0, i1, strip, npart, part, k
        int nt, nt_max, s2 = 1 if scale2 else 0, tid, bad = 0, grp_bad
        int isa = 2 if hapla_has_avx512() else (1 if hapla_has_avx2_fma() else 0)
        int use_4win = 1 if (isa > 0 or hapla_has_neon()) else 0
        int chk = 1 if check else 0
        f64[:, ::1] work = None
        f64[:, ::1] miss_all = None
        f64[:, ::1] shift_w = None
        f64[:, :, ::1] A_parts = None
        f64[:, :, ::1] miss_parts = None
        f64* shift_ptr = NULL
        f64* work_ptr = NULL
        f64* miss_ptr = NULL
        const i64* obs_ptr = NULL

    if Z.shape[1] != 2 * N or c.shape[0] != W + 1 or c[0] != 0:
        raise ValueError("Left product dimensions differ")
    Ktot = c[W]
    if Ktot < 0:
        raise ValueError("Left product dimensions differ")
    if (
        p.shape[0] < Ktot
        or a.shape[0] < Ktot
        or A.shape[0] < Ktot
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
    if W == 0 or N == 0 or L == 0:
        return
    if Ktot == 0:
        if chk:
            for w in prange(W, nogil=True, schedule="static"):
                bad |= hapla_check_z_win(&Z[w, 0], 2 * N, 0, 0)
            if bad:
                raise ValueError("Observed assignment is outside its window's cluster range")
        return
    nt_max = hapla_clamp_threads(0)
    nt = <int>max(<Py_ssize_t>1, min(W, <Py_ssize_t>nt_max))
    if obs is not None:
        obs_ptr = &obs[0]
    if s2:
        shift_w = np.empty((W, L))
        shift_ptr = &shift_w[0, 0]

    ngrp = (W + 3) // 4

    # Fixed-partition sample-parallel path for very narrow cache-resident window blocks
    if W < 12 and N >= 2048 and Ktot * L * 8 <= 256 * 1024:
        npart = min(<Py_ssize_t>16, N // 1024)
        if npart * (Ktot + (W if obs_ptr != NULL else 0)) * L * 8 > 32 * 1024 * 1024:
            npart = max(
                <Py_ssize_t>1,
                (32 * 1024 * 1024) // ((Ktot + (W if obs_ptr != NULL else 0)) * L * 8),
            )
        if npart > 1:
            if chk:
                for w in prange(W, nogil=True, schedule="static", num_threads=nt):
                    if c[w + 1] > c[w]:
                        if obs_ptr == NULL or obs_ptr[w] > 0:
                            bad |= hapla_check_z_win(
                                &Z[w, 0], 2 * N, c[w + 1] - c[w], obs_ptr == NULL or obs_ptr[w] == 2 * N
                            )
                    else:
                        bad |= hapla_check_z_win(&Z[w, 0], 2 * N, 0, 0)
                if bad:
                    raise ValueError("Observed assignment is outside its window's cluster range")
            A_parts = np.zeros((npart, Ktot, L), dtype=np.float64)
            if obs_ptr != NULL:
                miss_parts = np.zeros((npart, W, L), dtype=np.float64)
            for part in prange(
                npart, nogil=True, schedule="static", num_threads=<int>min(npart, <Py_ssize_t>nt_max)
            ):
                i0 = (part * N) // npart
                i1 = ((part + 1) * N) // npart
                w = 0
                while w < W:
                    if (
                        use_4win
                        and w + 4 <= W
                        and c[w + 1] > c[w] and c[w + 2] > c[w + 1]
                        and c[w + 3] > c[w + 2] and c[w + 4] > c[w + 3]
                        and (
                            obs_ptr == NULL
                            or (
                                obs_ptr[w] > 0 and obs_ptr[w + 1] > 0
                                and obs_ptr[w + 2] > 0 and obs_ptr[w + 3] > 0
                            )
                        )
                    ):
                        if obs_ptr == NULL or (
                            obs_ptr[w] == 2 * N and obs_ptr[w + 1] == 2 * N
                            and obs_ptr[w + 2] == 2 * N and obs_ptr[w + 3] == 2 * N
                        ):
                            hapla_left_accum_4win(
                                &Z[0, 0], w, 2 * N, &c[0], &Q[0, 0], &A_parts[part, 0, 0],
                                NULL, i0, i1, L, 0, isa,
                            )
                        else:
                            hapla_left_accum_4win(
                                &Z[0, 0], w, 2 * N, &c[0], &Q[0, 0], &A_parts[part, 0, 0],
                                &miss_parts[part, w, 0], i0, i1, L, 1, isa,
                            )
                        w = w + 4
                    else:
                        if c[w + 1] > c[w] and (obs_ptr == NULL or obs_ptr[w] > 0):
                            if obs_ptr == NULL or obs_ptr[w] == 2 * N:
                                hapla_left_accum_1win(
                                    &Z[w, 0], c[w], &Q[0, 0], &A_parts[part, 0, 0], NULL, i0, i1, L, 0,
                                )
                            else:
                                hapla_left_accum_1win(
                                    &Z[w, 0], c[w], &Q[0, 0], &A_parts[part, 0, 0],
                                    &miss_parts[part, w, 0], i0, i1, L, 1,
                                )
                        w = w + 1
            for k in prange(Ktot, nogil=True, schedule="static", num_threads=<int>min(Ktot, <Py_ssize_t>nt_max)):
                for l in range(L):
                    A[k, l] = A_parts[0, k, l]
                for part in range(1, npart):
                    for l in range(L):
                        A[k, l] += A_parts[part, k, l]
            if obs_ptr != NULL:
                miss_all = np.empty((W, L), dtype=np.float64)
                miss_ptr = &miss_all[0, 0]
                for w in prange(W, nogil=True, schedule="static", num_threads=nt):
                    for l in range(L):
                        miss_all[w, l] = miss_parts[0, w, l]
                    for part in range(1, npart):
                        for l in range(L):
                            miss_all[w, l] += miss_parts[part, w, l]
            for w in prange(W, nogil=True, schedule="static", num_threads=nt):
                if obs_ptr != NULL and obs_ptr[w] == 0:
                    if c[w + 1] > c[w]:
                        memset(&A[c[w], 0], 0, <size_t>((c[w + 1] - c[w]) * L) * sizeof(f64))
                    if s2:
                        memset(shift_ptr + w * L, 0, <size_t>L * sizeof(f64))
                else:
                    hapla_left_finalize_win(
                        c[w], c[w + 1], &p[0], &a[0], &sums[0],
                        miss_ptr + w * L if (obs_ptr != NULL and obs_ptr[w] < 2 * N) else NULL,
                        &A[0, 0], shift_ptr + w * L if s2 else NULL, L, s2, isa,
                    )
            if s2:
                with nogil:
                    for w in range(W):
                        for l in range(L):
                            shift[l] += 2.0 * shift_ptr[w * L + l]
            return

    # L3-tiled i-strip accumulation when Q exceeds 4 MiB and A fits comfortably in L3
    if (
        use_4win
        and W >= 8
        and N * L * 8 > 4 * 1024 * 1024
        and Ktot * L * 8 <= 8 * 1024 * 1024
    ):
        if chk:
            for w in prange(W, nogil=True, schedule="static", num_threads=nt):
                if c[w + 1] > c[w]:
                    if obs_ptr == NULL or obs_ptr[w] > 0:
                        bad |= hapla_check_z_win(
                            &Z[w, 0], 2 * N, c[w + 1] - c[w], obs_ptr == NULL or obs_ptr[w] == 2 * N
                        )
                else:
                    bad |= hapla_check_z_win(&Z[w, 0], 2 * N, 0, 0)
            if bad:
                raise ValueError("Observed assignment is outside its window's cluster range")
        memset(&A[0, 0], 0, <size_t>(Ktot * L) * sizeof(f64))
        if obs_ptr != NULL:
            miss_all = np.zeros((W, L), dtype=np.float64)
            miss_ptr = &miss_all[0, 0]
        strip = max(<Py_ssize_t>256, (<Py_ssize_t>(2 * 1024 * 1024)) // (L * 8))
        i0 = 0
        while i0 < N:
            i1 = min(N, i0 + strip)
            for wb in prange(ngrp, nogil=True, schedule="dynamic", chunksize=1, num_threads=nt):
                w = wb * 4
                if (
                    w + 4 <= W
                    and c[w + 1] > c[w] and c[w + 2] > c[w + 1]
                    and c[w + 3] > c[w + 2] and c[w + 4] > c[w + 3]
                    and (
                        obs_ptr == NULL
                        or (
                            obs_ptr[w] > 0 and obs_ptr[w + 1] > 0
                            and obs_ptr[w + 2] > 0 and obs_ptr[w + 3] > 0
                        )
                    )
                ):
                    if obs_ptr == NULL or (
                        obs_ptr[w] == 2 * N and obs_ptr[w + 1] == 2 * N
                        and obs_ptr[w + 2] == 2 * N and obs_ptr[w + 3] == 2 * N
                    ):
                        hapla_left_accum_4win(
                            &Z[0, 0], w, 2 * N, &c[0], &Q[0, 0], &A[0, 0], NULL, i0, i1, L, 0, isa,
                        )
                    else:
                        hapla_left_accum_4win(
                            &Z[0, 0], w, 2 * N, &c[0], &Q[0, 0], &A[0, 0],
                            miss_ptr + w * L, i0, i1, L, 1, isa,
                        )
                else:
                    for l in range(w, min(W, w + 4)):
                        if c[l + 1] > c[l] and (obs_ptr == NULL or obs_ptr[l] > 0):
                            if obs_ptr == NULL or obs_ptr[l] == 2 * N:
                                hapla_left_accum_1win(
                                    &Z[l, 0], c[l], &Q[0, 0], &A[0, 0], NULL, i0, i1, L, 0,
                                )
                            else:
                                hapla_left_accum_1win(
                                    &Z[l, 0], c[l], &Q[0, 0], &A[0, 0],
                                    miss_ptr + l * L, i0, i1, L, 1,
                                )
            i0 = i1
        for w in prange(W, nogil=True, schedule="static", num_threads=nt):
            if obs_ptr != NULL and obs_ptr[w] == 0:
                if c[w + 1] > c[w]:
                    memset(&A[c[w], 0], 0, <size_t>((c[w + 1] - c[w]) * L) * sizeof(f64))
                if s2:
                    memset(shift_ptr + w * L, 0, <size_t>L * sizeof(f64))
            else:
                hapla_left_finalize_win(
                    c[w], c[w + 1], &p[0], &a[0], &sums[0],
                    miss_ptr + w * L if (obs_ptr != NULL and obs_ptr[w] < 2 * N) else NULL,
                    &A[0, 0], shift_ptr + w * L if s2 else NULL, L, s2, isa,
                )
        if s2:
            with nogil:
                for w in range(W):
                    for l in range(L):
                        shift[l] += 2.0 * shift_ptr[w * L + l]
        return

    if obs_ptr != NULL:
        work = np.empty((nt, 4 * L))
        work_ptr = &work[0, 0]

    if use_4win and W >= 4:
        for wb in prange(ngrp, nogil=True, schedule="dynamic", chunksize=1, num_threads=nt):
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
                if chk:
                    grp_bad = (
                        hapla_check_z_win(&Z[w, 0], 2 * N, c[w + 1] - c[w], 1)
                        | hapla_check_z_win(&Z[w + 1, 0], 2 * N, c[w + 2] - c[w + 1], 1)
                        | hapla_check_z_win(&Z[w + 2, 0], 2 * N, c[w + 3] - c[w + 2], 1)
                        | hapla_check_z_win(&Z[w + 3, 0], 2 * N, c[w + 4] - c[w + 3], 1)
                    )
                else:
                    grp_bad = 0
                if grp_bad:
                    bad |= 1
                else:
                    hapla_left_complete_4win(
                        &Z[0, 0], w, 2 * N, &c[0], &p[0], &a[0], &Q[0, 0], &sums[0], &A[0, 0],
                        shift_ptr if s2 else NULL, N, L, s2, isa,
                    )
            elif (
                w + 4 <= W
                and obs_ptr != NULL
                and c[w + 1] > c[w] and c[w + 2] > c[w + 1]
                and c[w + 3] > c[w + 2] and c[w + 4] > c[w + 3]
                and obs_ptr[w] > 0 and obs_ptr[w + 1] > 0
                and obs_ptr[w + 2] > 0 and obs_ptr[w + 3] > 0
            ):
                if chk:
                    grp_bad = (
                        hapla_check_z_win(&Z[w, 0], 2 * N, c[w + 1] - c[w], obs_ptr[w] == 2 * N)
                        | hapla_check_z_win(&Z[w + 1, 0], 2 * N, c[w + 2] - c[w + 1], obs_ptr[w + 1] == 2 * N)
                        | hapla_check_z_win(&Z[w + 2, 0], 2 * N, c[w + 3] - c[w + 2], obs_ptr[w + 2] == 2 * N)
                        | hapla_check_z_win(&Z[w + 3, 0], 2 * N, c[w + 4] - c[w + 3], obs_ptr[w + 3] == 2 * N)
                    )
                else:
                    grp_bad = 0
                if grp_bad:
                    bad |= 1
                else:
                    tid = omp.omp_get_thread_num()
                    hapla_left_miss_4win(
                        &Z[0, 0], w, 2 * N, &c[0], obs_ptr, &p[0], &a[0], &Q[0, 0], &sums[0],
                        &A[0, 0], work_ptr + tid * 4 * L, shift_ptr if s2 else NULL, N, L, s2, isa,
                    )
            else:
                tid = omp.omp_get_thread_num()
                for l in range(w, min(W, w + 4)):
                    if obs_ptr == NULL or obs_ptr[l] == 2 * N:
                        if chk and hapla_check_z_win(
                            &Z[l, 0], 2 * N, c[l + 1] - c[l], 1 if c[l + 1] > c[l] else 0
                        ):
                            bad |= 1
                        else:
                            hapla_left_complete_win(
                                &Z[l, 0], c[l], c[l + 1], &p[0], &a[0], &Q[0, 0], &sums[0],
                                &A[0, 0], shift_ptr + l * L if s2 else NULL, N, L, s2, isa,
                            )
                    else:
                        if (
                            chk
                            and (c[l + 1] == c[l] or obs_ptr[l] > 0)
                            and hapla_check_z_win(&Z[l, 0], 2 * N, c[l + 1] - c[l], 0)
                        ):
                            bad |= 1
                        else:
                            hapla_left_incomplete_win(
                                &Z[l, 0], c[l], c[l + 1], obs_ptr[l], &p[0], &a[0], &Q[0, 0],
                                &sums[0], &A[0, 0], work_ptr + tid * 4 * L,
                                shift_ptr + l * L if s2 else NULL, N, L, s2, isa,
                            )
    else:
        for w in prange(W, nogil=True, schedule="dynamic", chunksize=4, num_threads=nt):
            if obs_ptr == NULL or obs_ptr[w] == 2 * N:
                if chk and hapla_check_z_win(
                    &Z[w, 0], 2 * N, c[w + 1] - c[w], 1 if c[w + 1] > c[w] else 0
                ):
                    bad |= 1
                else:
                    hapla_left_complete_win(
                        &Z[w, 0], c[w], c[w + 1], &p[0], &a[0], &Q[0, 0], &sums[0], &A[0, 0],
                        shift_ptr + w * L if s2 else NULL, N, L, s2, isa,
                    )
            else:
                if (
                    chk
                    and (c[w + 1] == c[w] or obs_ptr[w] > 0)
                    and hapla_check_z_win(&Z[w, 0], 2 * N, c[w + 1] - c[w], 0)
                ):
                    bad |= 1
                else:
                    tid = omp.omp_get_thread_num()
                    hapla_left_incomplete_win(
                        &Z[w, 0], c[w], c[w + 1], obs_ptr[w], &p[0], &a[0], &Q[0, 0],
                        &sums[0], &A[0, 0], work_ptr + tid * 4 * L,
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
    bint check = True,
):
    cdef:
        Py_ssize_t W = Z.shape[0], H = Z.shape[1], N = Q.shape[0], L = Q.shape[1]
        Py_ssize_t w, k, l, b, ntiles, i0, i1
        int isa = 2 if hapla_has_avx512() else (1 if hapla_has_avx2_fma() else 0), bad = 0
        int chk = 1 if check else 0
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
    if W == 0 or N == 0 or L == 0:
        return
    if c[W] == 0:
        if chk:
            for w in prange(W, nogil=True, schedule="static"):
                bad |= hapla_check_z_win(&Z[w, 0], H, 0, 0)
            if bad:
                raise ValueError("Observed assignment is outside its window's cluster range")
        return
    if obs is not None:
        mean = np.zeros((W, L))
        obs_ptr = &obs[0]
        mean_ptr = &mean[0, 0]
        for w in prange(W, nogil=True, schedule="static"):
            if c[w + 1] > c[w]:
                if chk:
                    bad |= hapla_check_z_win(&Z[w, 0], H, c[w + 1] - c[w], obs_ptr[w] == H)
                if obs_ptr[w] < H:
                    for k in range(c[w], c[w + 1]):
                        for l in range(L):
                            mean_ptr[w * L + l] += p[k] * A[k, l]
            elif chk:
                bad |= hapla_check_z_win(&Z[w, 0], H, 0, 0)
    elif chk:
        for w in prange(W, nogil=True, schedule="static"):
            bad |= hapla_check_z_win(&Z[w, 0], H, c[w + 1] - c[w], 1 if c[w + 1] > c[w] else 0)
    if bad:
        raise ValueError("Observed assignment is outside its window's cluster range")

    ntiles = (N + 63) // 64
    for b in prange(ntiles, nogil=True, schedule="dynamic", chunksize=1):
        i0 = b * 64
        i1 = min(N, i0 + 64)
        hapla_right_tile(
            &Z[0, 0], W, H, &c[0], &A[0, 0], &Q[0, 0], obs_ptr, mean_ptr, i0, i1, N, L, isa,
        )


### Apply the accumulated rank-1 frequency correction to the packed lower-triangular Gram matrix
cpdef void addGramRank1(f64[::1] G, const f64[::1] M, f64 P2, int threads = 1):
    cdef:
        Py_ssize_t N = M.shape[0], idx, i, j, off
        f64 val
    if N == 0:
        return
    if G.shape[0] < N * (N + 1) // 2:
        raise ValueError("Invalid Gram matrix output dimensions")
    if threads < 1:
        threads = 1
    threads = <int>min(N, <Py_ssize_t>hapla_clamp_threads(threads))
    for idx in prange(N, nogil=True, schedule="dynamic", chunksize=16, num_threads=threads):
        i = N - 1 - idx
        off = i * (i + 1) // 2
        val = 4.0 * P2 - 2.0 * M[i]
        for j in range(i + 1):
            G[off + j] += val - 2.0 * M[j]


### Center and scale the packed GRM without allocating a square matrix
cpdef f64 normalizeGram(f64[::1] G, f64 den, Py_ssize_t N, bint center, int threads = 0):
    cdef:
        Py_ssize_t idx, i, j, off, size, npart, part, r0, r1
        int nt = hapla_clamp_threads(threads)
        f64 inv, val, total, trace = 0.0, raw_trace = 0.0, tol = 0.0
        f64 mean = 0.0, scale = 1.0, s_tot, row_c
        f64[::1] u = None
        f64[:, ::1] u_part = None
        f64[::1] tr_part = None
        i64[::1] bounds = None
    if N < 1 or not (den > 0.0) or not isfinite(den):
        raise ValueError("Invalid GRM normalization dimensions or denominator")
    size = N * (N + 1) // 2
    if G.shape[0] < size:
        raise ValueError("Invalid GRM normalization dimensions or denominator")
    inv = 0.5 / den
    if not center:
        if nt > 1 and size >= 262144:
            for i in prange(size, nogil=True, schedule="static", num_threads=nt):
                G[i] *= inv
        else:
            with nogil:
                for i in range(size):
                    G[i] *= inv
        with nogil:
            for i in range(N):
                trace += G[i * (i + 1) // 2 + i]
    else:
        u = np.zeros(N, dtype=np.float64)
        # Fixed N-only partition count preserves exact bit-identity across all thread counts
        if N < 512:
            npart = 1
        else:
            npart = min(<Py_ssize_t>32, max(<Py_ssize_t>1, (<Py_ssize_t>(16 * 1024 * 1024)) // (N * 8)))
        if npart == 1:
            with nogil:
                for i in range(N):
                    off = i * (i + 1) // 2
                    total = 0.0
                    for j in range(i):
                        val = G[off + j]
                        total += val
                        u[j] += val
                    val = G[off + i]
                    u[i] += total + val
                    trace += val
        else:
            bounds = np.empty(npart + 1, dtype=np.int64)
            bounds[0] = 0
            bounds[npart] = N
            for part in range(1, npart):
                bounds[part] = <i64>(N * sqrt(<f64>part / npart) + 0.5)
            u_part = np.zeros((npart, N), dtype=np.float64)
            tr_part = np.zeros(npart, dtype=np.float64)
            for part in prange(
                npart, nogil=True, schedule="static", num_threads=<int>min(npart, <Py_ssize_t>nt)
            ):
                r0 = bounds[part]
                r1 = bounds[part + 1]
                for i in range(r0, r1):
                    off = i * (i + 1) // 2
                    total = 0.0
                    for j in range(i):
                        val = G[off + j]
                        total = total + val
                        u_part[part, j] = u_part[part, j] + val
                    val = G[off + i]
                    u_part[part, i] = u_part[part, i] + total + val
                    tr_part[part] = tr_part[part] + val
            with nogil:
                for part in range(npart):
                    trace += tr_part[part]
                    for j in range(N):
                        u[j] += u_part[part, j]
        with nogil:
            for i in range(N):
                u[i] /= N
                mean += u[i] / N
            raw_trace = trace
            trace = (trace - N * mean) * inv
            tol = (
                max(64.0, 4.0 * <f64>N)
                * 2.220446049250313e-16
                * max(fabs(raw_trace), fabs(N * mean))
                * inv
            )
    if not (trace > tol) or not isfinite(trace):
        raise ValueError("Population structure requires positive empirical dosage variation")
    if center:
        scale = (N - 1) / trace
        s_tot = inv * scale
        for idx in prange(
            N, nogil=True, schedule="dynamic", chunksize=16,
            num_threads=<int>min(N, <Py_ssize_t>nt),
        ):
            i = N - 1 - idx
            off = i * (i + 1) // 2
            row_c = mean - u[i]
            for j in range(i + 1):
                G[off + j] = (G[off + j] + row_c - u[j]) * s_tot
    return scale


### Form exact categorical Gram products via L2-tiled SIMD byte-IBS and sparse missingness correction
def gram(
    const u8[:, ::1] Z,
    const i64[::1] c,
    const f64[::1] p,
    f64[::1] G,
    int threads = 1,
    const i64[::1] obs = None,
    f64[::1] M_acc = None,
    f64[::1] P2_acc = None,
):
    cdef:
        Py_ssize_t W = Z.shape[0], Hlen = Z.shape[1], N = Hlen // 2
        Py_ssize_t w, k, i, t, t0, t1, B, Wc = 0, Wi = 0, Bmax, Binc
        Py_ssize_t n_tiles, tb, i0, ni, n_strips, sb, s_idx, pos, nnz_miss, n_ms, tid
        f64 val, P2 = 0.0
        u8 r, s
        f64[::1] p2 = np.empty(W, dtype=np.float64)
        u8[::1] kind = np.zeros(W, dtype=np.uint8)
        i64[::1] comp_w = np.empty(W, dtype=np.int64)
        i64[::1] inc_w = np.empty(W, dtype=np.int64)
        f64[::1] M
        u8[::1] Hbuf
        f64[::1] Qstar_W
        f64[:, ::1] qi_buf = None
        f64[::1] D_row
        f64[::1] Q_row
        i32[::1] miss_cnt
        i64[::1] miss_ptr
        i32[::1] miss_samples
        u16[::1] miss_t
        u8[::1] miss_d
        const i64* obs_ptr = NULL
        const u8* hr
        const u8* hs
        int isa = 2 if hapla_has_avx512() else (1 if hapla_has_avx2_fma() else 0), bad = 0
        int own_rank1 = 1 if (M_acc is None or P2_acc is None) else 0

    if Hlen % 2 or c.shape[0] != W + 1 or c[0] != 0 or c[W] != p.shape[0]:
        raise ValueError("Invalid Gram matrix input dimensions")
    if G.shape[0] < N * (N + 1) // 2:
        raise ValueError("Invalid Gram matrix output dimensions")
    if obs is not None and obs.shape[0] != W:
        raise ValueError("Invalid Gram observed-count dimensions")
    if (M_acc is None) != (P2_acc is None):
        raise ValueError("M_acc and P2_acc must be provided together")
    if M_acc is not None and M_acc.shape[0] != N:
        raise ValueError("Invalid Gram accumulator dimensions")
    if P2_acc is not None and P2_acc.shape[0] < 1:
        raise ValueError("Invalid Gram accumulator dimensions")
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
    threads = hapla_clamp_threads(threads)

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
            bad |= hapla_check_z_win(&Z[w, 0], Hlen, 0, 0)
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
                bad |= hapla_check_z_win(&Z[w, 0], Hlen, 1, 1)
            else:
                kind[w] = 1
        else:
            if memchr(&Z[w, 0], 255, <size_t>Hlen) != NULL:
                kind[w] = 2
            elif c[w + 1] - c[w] == 1 and p[c[w]] == 1.0:
                kind[w] = 0
                bad |= hapla_check_z_win(&Z[w, 0], Hlen, 1, 1)
            else:
                kind[w] = 1
    if bad:
        raise ValueError("Observed assignment is outside its window's cluster range")

    with nogil:
        for w in range(W):
            if kind[w] == 1:
                comp_w[Wc] = w
                Wc += 1
            elif kind[w] == 2:
                inc_w[Wi] = w
                Wi += 1

    if Wc == 0 and Wi == 0:
        return

    threads = <int>min(N, <Py_ssize_t>threads)
    M = np.zeros(N, dtype=np.float64) if own_rank1 else M_acc
    n_tiles = (N + 63) // 64
    n_strips = (N + 31) // 32

    # Complete windows: L1-tiled transpose + L2-tiled SIMD byte-IBS + shared rank-1 term
    if Wc > 0:
        with nogil:
            for t in range(Wc):
                P2 += p2[comp_w[t]]

        # Keep scratch <= 32 MiB and uint8 lane accumulators <= 240 (< 255)
        Bmax = min(
            <Py_ssize_t>(3840 if isa >= 2 else (1920 if isa >= 1 else 960)),
            max(<Py_ssize_t>64, (<Py_ssize_t>(32 * 1024 * 1024) // (2 * N)) & ~63),
        )
        Hbuf = np.empty(N * 2 * min(Wc, Bmax), dtype=np.uint8)
        t0 = 0
        while t0 < Wc:
            t1 = min(Wc, t0 + Bmax)
            B = t1 - t0
            for tb in prange(
                n_tiles, nogil=True, schedule="static", num_threads=<int>min(n_tiles, <Py_ssize_t>threads)
            ):
                i0 = tb * 64
                ni = min(<Py_ssize_t>64, N - i0)
                bad |= hapla_pack_complete_tile(
                    &Z[0, 0], Hlen, &c[0], &p[0], &comp_w[0], t0, B, &Hbuf[0], &M[0], i0, ni
                )
            if bad:
                raise ValueError("Observed assignment is outside its window's cluster range")
            for s_idx in prange(
                n_strips, nogil=True, schedule="dynamic", chunksize=1,
                num_threads=<int>min(n_strips, <Py_ssize_t>threads),
            ):
                sb = n_strips - 1 - s_idx
                i0 = sb * 32
                hapla_ibs_strip(&Hbuf[0], B, &G[0], i0, min(N, i0 + 32), 0, isa)
            t0 = t1

    # Incomplete windows: L2-tiled masked byte-IBS + algebraic sparse/dense missingness correction
    if Wi > 0:
        with nogil:
            for t in range(Wi):
                P2 += p2[inc_w[t]]

        Binc = min(
            <Py_ssize_t>(3840 if isa >= 2 else (1920 if isa >= 1 else 960)),
            max(<Py_ssize_t>64, (<Py_ssize_t>(32 * 1024 * 1024) // (10 * N)) & ~63),
        )
        B = min(Wi, Binc)
        Hbuf = np.empty(N * 2 * B, dtype=np.uint8)
        Qstar_W = np.empty(B * N, dtype=np.float64)
        miss_cnt = np.empty(N, dtype=np.int32)
        miss_ptr = np.empty(N + 1, dtype=np.int64)
        miss_samples = np.empty(N, dtype=np.int32)
        qi_buf = np.empty((threads, 8 * B), dtype=np.float64)
        t0 = 0
        while t0 < Wi:
            t1 = min(Wi, t0 + Binc)
            B = t1 - t0
            for tb in prange(
                n_tiles, nogil=True, schedule="static", num_threads=<int>min(n_tiles, <Py_ssize_t>threads)
            ):
                i0 = tb * 64
                ni = min(<Py_ssize_t>64, N - i0)
                bad |= hapla_pack_incomplete_tile(
                    &Z[0, 0], Hlen, N, &c[0], &p[0], &p2[0], &inc_w[0], t0, B,
                    &Hbuf[0], &M[0], &Qstar_W[0], &miss_cnt[0], i0, ni,
                )
            if bad:
                raise ValueError("Observed assignment is outside its window's cluster range")

            # Masked L2-tiled SIMD byte-IBS
            for s_idx in prange(
                n_strips, nogil=True, schedule="dynamic", chunksize=1,
                num_threads=<int>min(n_strips, <Py_ssize_t>threads),
            ):
                sb = n_strips - 1 - s_idx
                i0 = sb * 32
                hapla_ibs_strip(&Hbuf[0], B, &G[0], i0, min(N, i0 + 32), 1, isa)

            # Build sparse missingness index and choose sparse vs dense correction
            nnz_miss = 0
            n_ms = 0
            with nogil:
                miss_ptr[0] = 0
                for i in range(N):
                    if miss_cnt[i] > 0:
                        miss_samples[n_ms] = <i32>i
                        n_ms += 1
                    nnz_miss += miss_cnt[i]
                    miss_ptr[i + 1] = nnz_miss

            if nnz_miss > 0:
                if nnz_miss * 5 <= N * B:
                    miss_t = np.empty(nnz_miss, dtype=np.uint16)
                    miss_d = np.empty(nnz_miss, dtype=np.uint8)
                    for i in prange(N, nogil=True, schedule="static", num_threads=threads):
                        if miss_cnt[i] > 0:
                            pos = miss_ptr[i]
                            hr = &Hbuf[i * 2 * B]
                            hs = hr + B
                            for t in range(B):
                                r = hr[t]
                                s = hs[t]
                                if r == 255 or s == 255:
                                    miss_t[pos] = <u16>t
                                    miss_d[pos] = <u8>((r == 255) + (s == 255))
                                    pos = pos + 1
                    for s_idx in prange(
                        n_strips, nogil=True, schedule="dynamic", chunksize=1,
                        num_threads=<int>min(n_strips, <Py_ssize_t>threads),
                    ):
                        tid = omp.omp_get_thread_num()
                        sb = n_strips - 1 - s_idx
                        i0 = sb * 32
                        hapla_inc_corr_sparse_strip(
                            &Qstar_W[0], &miss_ptr[0], &miss_t[0], &miss_d[0],
                            &miss_samples[0], n_ms, N, B, &G[0], &qi_buf[tid, 0],
                            i0, min(N, i0 + 32), isa,
                        )
                else:
                    D_row = np.empty(N * B, dtype=np.float64)
                    Q_row = np.empty(N * B, dtype=np.float64)
                    for i in prange(N, nogil=True, schedule="static", num_threads=threads):
                        hr = &Hbuf[i * 2 * B]
                        hs = hr + B
                        pos = i * B
                        for t in range(B):
                            D_row[pos + t] = <f64>((hr[t] == 255) + (hs[t] == 255))
                            Q_row[pos + t] = Qstar_W[t * N + i]
                    for s_idx in prange(
                        n_strips, nogil=True, schedule="dynamic", chunksize=1,
                        num_threads=<int>min(n_strips, <Py_ssize_t>threads),
                    ):
                        sb = n_strips - 1 - s_idx
                        i0 = sb * 32
                        hapla_inc_corr_dense_strip(
                            &D_row[0], &Q_row[0], B, &G[0], i0, min(N, i0 + 32), isa,
                        )
            t0 = t1

    if own_rank1:
        addGramRank1(G, M, P2, threads)
    else:
        P2_acc[0] += P2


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


### Parse a whitespace-delimited ASCII genetic map directly from bytes without per-line strings
def parseMap(
    const u8[::1] raw,
    int col_chr = 0,
    int col_bp = 1,
    int col_cm = 2,
    bint allow_blank = True,
    bint allow_comment = True,
):
    cdef:
        Py_ssize_t n = raw.shape[0], i
        const char* data = <const char*>&raw[0] if n > 0 else NULL
        hapla_map_buf mb
        int rc
        f64[:, ::1] arr
        dict out = {}

    if col_chr < 0 or col_bp < 0 or col_cm < 0:
        return None
    if n == 0:
        return out
    mb.items = NULL
    mb.n = 0
    mb.cap = 0
    try:
        with nogil:
            rc = hapla_parse_map_buf(
                data,
                n,
                col_chr,
                col_bp,
                col_cm,
                1 if allow_blank else 0,
                1 if allow_comment else 0,
                &mb,
            )
        if rc == -2:
            raise MemoryError("Cannot allocate genetic map buffers")
        if rc != 0:
            return None
        for i in range(mb.n):
            arr = np.empty((mb.items[i].len, 2), dtype=np.float64)
            if mb.items[i].len > 0:
                memcpy(&arr[0, 0], mb.items[i].vals, <size_t>(2 * mb.items[i].len) * sizeof(f64))
            key = PyUnicode_FromStringAndSize(mb.items[i].name, <Py_ssize_t>mb.items[i].name_len)
            out[key] = np.asarray(arr)
        return out
    finally:
        hapla_map_free(&mb)
