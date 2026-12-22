# cython: language_level=3
# cython: boundscheck=False, wraparound=False, initializedcheck=False
# cython: cdivision=True
"""Categorical ancestry updates, constraints, and likelihoods."""

__author__ = "Jonas Meisner"

import numpy as np

cimport openmp as omp
from cython.parallel import parallel, prange
from libc.math cimport fmaxf, fminf, isfinite, sqrt
from libc.stddef cimport size_t
from libc.stdint cimport int64_t, uint8_t, uint32_t
from libc.stdlib cimport calloc, free, malloc
from libc.string cimport memcpy, memset

from hapla._simd cimport hapla_has_avx2_fma, hapla_has_avx512, hapla_has_neon, hapla_omp_barrier

ctypedef uint8_t u8
ctypedef uint32_t u32
ctypedef float f32
ctypedef double f64

cdef:
    f64 PRO_MIN = 1e-5
    f32 FLT_MIN = 1e-5
    f32 FLT_MAX = 1.0 - 1e-5


cdef extern from *:
    """
    #include <math.h>
    #include <stddef.h>
    #include <stdint.h>
    #include <stdlib.h>
    #include <string.h>

    #define HAPLA_ANY_MISS8(a0_, b0_, a1_, b1_, a2_, b2_, a3_, b3_) \
        (((a0_) == 255) | ((b0_) == 255) | ((a1_) == 255) | ((b1_) == 255) \
         | ((a2_) == 255) | ((b2_) == 255) | ((a3_) == 255) | ((b3_) == 255))

    static inline HAPLA_ALWAYS_INLINE double hapla_cap_f64(double v, double cap) {
        return v > cap ? cap : v;
    }

    static inline HAPLA_ALWAYS_INLINE float hapla_cap_f32(double v, double cap) {
        return (float)(v > cap ? cap : v);
    }

    #if HAPLA_AVX2_FMA
    HAPLA_TARGET_AVX2_FMA_INL HAPLA_ALWAYS_INLINE
    static inline double hapla_hsum256_pd(__m256d v) {
        __m128d lo = _mm256_castpd256_pd128(v);
        __m128d hi = _mm256_extractf128_pd(v, 1);
        __m128d s = _mm_add_pd(lo, hi);
        return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
    }
    HAPLA_TARGET_AVX2_FMA_INL HAPLA_ALWAYS_INLINE
    static inline __m256d hapla_hsum4_256_pd(__m256d v0, __m256d v1, __m256d v2, __m256d v3) {
        const __m256d t01 = _mm256_hadd_pd(v0, v1);
        const __m256d t23 = _mm256_hadd_pd(v2, v3);
        const __m256d lo = _mm256_permute2f128_pd(t01, t23, 0x20);
        const __m256d hi = _mm256_permute2f128_pd(t01, t23, 0x31);
        return _mm256_add_pd(lo, hi);
    }
    HAPLA_TARGET_AVX2_FMA_INL HAPLA_ALWAYS_INLINE
    static inline double hapla_dot_f64_avx2(const double *a, const double *b, int K) {
        if (K < 4) {
            double s = 0.0;
            if (K >= 2) {
                const __m128d p = _mm_mul_pd(_mm_loadu_pd(a), _mm_loadu_pd(b));
                s = _mm_cvtsd_f64(_mm_add_sd(p, _mm_unpackhi_pd(p, p)));
                if (K == 3) s += a[2] * b[2];
            } else if (K == 1) {
                s = a[0] * b[0];
            }
            return s;
        }
        int k = 0;
        __m256d acc = _mm256_setzero_pd();
        for (; k + 4 <= K; k += 4)
            acc = _mm256_fmadd_pd(_mm256_loadu_pd(a + k), _mm256_loadu_pd(b + k), acc);
        double s = hapla_hsum256_pd(acc);
        for (; k < K; ++k) s += a[k] * b[k];
        return s;
    }
    HAPLA_TARGET_AVX2_FMA_INL HAPLA_ALWAYS_INLINE
    static inline void hapla_dot2_f64_avx2(
            const double *a0, const double *a1, const double *b, int K,
            double *out0, double *out1) {
        if (K < 4) {
            if (K >= 2) {
                const __m128d bv = _mm_loadu_pd(b);
                const __m128d p0 = _mm_mul_pd(_mm_loadu_pd(a0), bv);
                const __m128d p1 = _mm_mul_pd(_mm_loadu_pd(a1), bv);
                const __m128d s01 = _mm_hadd_pd(p0, p1);
                double s0 = _mm_cvtsd_f64(s01);
                double s1 = _mm_cvtsd_f64(_mm_unpackhi_pd(s01, s01));
                if (K == 3) {
                    const double b2 = b[2];
                    s0 += a0[2] * b2;
                    s1 += a1[2] * b2;
                }
                *out0 = s0;
                *out1 = s1;
            } else if (K == 1) {
                *out0 = a0[0] * b[0];
                *out1 = a1[0] * b[0];
            } else {
                *out0 = 0.0;
                *out1 = 0.0;
            }
            return;
        }
        int k = 0;
        __m256d v0 = _mm256_setzero_pd(), v1 = _mm256_setzero_pd();
        for (; k + 4 <= K; k += 4) {
            __m256d bv = _mm256_loadu_pd(b + k);
            v0 = _mm256_fmadd_pd(_mm256_loadu_pd(a0 + k), bv, v0);
            v1 = _mm256_fmadd_pd(_mm256_loadu_pd(a1 + k), bv, v1);
        }
        double s0 = hapla_hsum256_pd(v0), s1 = hapla_hsum256_pd(v1);
        for (; k < K; ++k) {
            const double bk = b[k];
            s0 += a0[k] * bk;
            s1 += a1[k] * bk;
        }
        *out0 = s0;
        *out1 = s1;
    }
    HAPLA_TARGET_AVX2_FMA_INL HAPLA_ALWAYS_INLINE
    static inline __m256d hapla_dot4_avx2(
            const double *p0, const double *p1, const double *p2, const double *p3,
            const double *qi, int KK) {
        if (KK == 2) {
            const __m128d q0 = _mm_loadu_pd(qi);
            const __m128d a0 = _mm_mul_pd(q0, _mm_loadu_pd(p0));
            const __m128d a1 = _mm_mul_pd(q0, _mm_loadu_pd(p1));
            const __m128d a2 = _mm_mul_pd(q0, _mm_loadu_pd(p2));
            const __m128d a3 = _mm_mul_pd(q0, _mm_loadu_pd(p3));
            return _mm256_insertf128_pd(
                _mm256_castpd128_pd256(_mm_hadd_pd(a0, a1)), _mm_hadd_pd(a2, a3), 1);
        }
        if (KK == 3) {
            const __m128d q0 = _mm_loadu_pd(qi);
            const __m128d a0 = _mm_mul_pd(q0, _mm_loadu_pd(p0));
            const __m128d a1 = _mm_mul_pd(q0, _mm_loadu_pd(p1));
            const __m128d a2 = _mm_mul_pd(q0, _mm_loadu_pd(p2));
            const __m128d a3 = _mm_mul_pd(q0, _mm_loadu_pd(p3));
            const __m256d s01 = _mm256_insertf128_pd(
                _mm256_castpd128_pd256(_mm_hadd_pd(a0, a1)), _mm_hadd_pd(a2, a3), 1);
            return _mm256_fmadd_pd(
                _mm256_set1_pd(qi[2]), _mm256_set_pd(p3[2], p2[2], p1[2], p0[2]), s01);
        }
        __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
        __m256d s2 = _mm256_setzero_pd(), s3 = _mm256_setzero_pd();
        int k = 0;
        for (; k + 4 <= KK; k += 4) {
            const __m256d qv = _mm256_loadu_pd(qi + k);
            s0 = _mm256_fmadd_pd(qv, _mm256_loadu_pd(p0 + k), s0);
            s1 = _mm256_fmadd_pd(qv, _mm256_loadu_pd(p1 + k), s1);
            s2 = _mm256_fmadd_pd(qv, _mm256_loadu_pd(p2 + k), s2);
            s3 = _mm256_fmadd_pd(qv, _mm256_loadu_pd(p3 + k), s3);
        }
        __m256d res = hapla_hsum4_256_pd(s0, s1, s2, s3);
        if (k + 2 <= KK) {
            const __m128d qv = _mm_loadu_pd(qi + k);
            const __m128d a0 = _mm_mul_pd(qv, _mm_loadu_pd(p0 + k));
            const __m128d a1 = _mm_mul_pd(qv, _mm_loadu_pd(p1 + k));
            const __m128d a2 = _mm_mul_pd(qv, _mm_loadu_pd(p2 + k));
            const __m128d a3 = _mm_mul_pd(qv, _mm_loadu_pd(p3 + k));
            res = _mm256_add_pd(res, _mm256_insertf128_pd(
                _mm256_castpd128_pd256(_mm_hadd_pd(a0, a1)), _mm_hadd_pd(a2, a3), 1));
            k += 2;
        }
        if (k < KK) {
            res = _mm256_fmadd_pd(
                _mm256_set1_pd(qi[k]), _mm256_set_pd(p3[k], p2[k], p1[k], p0[k]), res);
        }
        return res;
    }
    HAPLA_TARGET_AVX2_FMA_INL HAPLA_ALWAYS_INLINE
    static inline void hapla_axpy1_f64_avx2(
            double *__restrict dst, const double *__restrict src, double a, int n) {
        int t = 0;
        const __m256d av = _mm256_set1_pd(a);
        for (; t + 4 <= n; t += 4)
            _mm256_storeu_pd(dst + t, _mm256_fmadd_pd(av, _mm256_loadu_pd(src + t), _mm256_loadu_pd(dst + t)));
        if (t + 2 <= n) {
            _mm_storeu_pd(dst + t, _mm_fmadd_pd(_mm_set1_pd(a), _mm_loadu_pd(src + t), _mm_loadu_pd(dst + t)));
            t += 2;
        }
        for (; t < n; ++t) dst[t] += a * src[t];
    }
    HAPLA_TARGET_AVX2_FMA_INL HAPLA_ALWAYS_INLINE
    static inline void hapla_axpy2_f64_avx2(
            double *__restrict d0, double *__restrict d1,
            const double *__restrict src, double a0, double a1, int n) {
        int t = 0;
        const __m256d v0 = _mm256_set1_pd(a0), v1 = _mm256_set1_pd(a1);
        for (; t + 4 <= n; t += 4) {
            const __m256d sv = _mm256_loadu_pd(src + t);
            _mm256_storeu_pd(d0 + t, _mm256_fmadd_pd(v0, sv, _mm256_loadu_pd(d0 + t)));
            _mm256_storeu_pd(d1 + t, _mm256_fmadd_pd(v1, sv, _mm256_loadu_pd(d1 + t)));
        }
        if (t + 2 <= n) {
            const __m128d sv = _mm_loadu_pd(src + t);
            _mm_storeu_pd(d0 + t, _mm_fmadd_pd(_mm_set1_pd(a0), sv, _mm_loadu_pd(d0 + t)));
            _mm_storeu_pd(d1 + t, _mm_fmadd_pd(_mm_set1_pd(a1), sv, _mm_loadu_pd(d1 + t)));
            t += 2;
        }
        for (; t < n; ++t) {
            const double s = src[t];
            d0[t] += a0 * s;
            d1[t] += a1 * s;
        }
    }
    HAPLA_TARGET_AVX2_FMA_INL HAPLA_ALWAYS_INLINE
    static inline void hapla_axpy1_f32_avx2(
            float *__restrict dst, const float *__restrict src, float a, int n) {
        int t = 0;
        const __m256 av = _mm256_set1_ps(a);
        for (; t + 8 <= n; t += 8)
            _mm256_storeu_ps(dst + t, _mm256_fmadd_ps(av, _mm256_loadu_ps(src + t), _mm256_loadu_ps(dst + t)));
        if (t + 4 <= n) {
            _mm_storeu_ps(dst + t, _mm_fmadd_ps(_mm_set1_ps(a), _mm_loadu_ps(src + t), _mm_loadu_ps(dst + t)));
            t += 4;
        }
        for (; t < n; ++t) dst[t] += a * src[t];
    }
    HAPLA_TARGET_AVX2_FMA_INL HAPLA_ALWAYS_INLINE
    static inline void hapla_axpy2_f32_avx2(
            float *__restrict d0, float *__restrict d1,
            const float *__restrict src, float a0, float a1, int n) {
        int t = 0;
        const __m256 v0 = _mm256_set1_ps(a0), v1 = _mm256_set1_ps(a1);
        for (; t + 8 <= n; t += 8) {
            const __m256 sv = _mm256_loadu_ps(src + t);
            _mm256_storeu_ps(d0 + t, _mm256_fmadd_ps(v0, sv, _mm256_loadu_ps(d0 + t)));
            _mm256_storeu_ps(d1 + t, _mm256_fmadd_ps(v1, sv, _mm256_loadu_ps(d1 + t)));
        }
        if (t + 4 <= n) {
            const __m128 sv = _mm_loadu_ps(src + t);
            _mm_storeu_ps(d0 + t, _mm_fmadd_ps(_mm_set1_ps(a0), sv, _mm_loadu_ps(d0 + t)));
            _mm_storeu_ps(d1 + t, _mm_fmadd_ps(_mm_set1_ps(a1), sv, _mm_loadu_ps(d1 + t)));
            t += 4;
        }
        for (; t < n; ++t) {
            const float s = src[t];
            d0[t] += a0 * s;
            d1[t] += a1 * s;
        }
    }
    HAPLA_TARGET_AVX2_FMA_INL HAPLA_ALWAYS_INLINE
    static inline void hapla_axpy2_q_f64_avx2(
            double *__restrict dst, const double *__restrict s0,
            const double *__restrict s1, double a0, double a1, int n) {
        int t = 0;
        const __m256d v0 = _mm256_set1_pd(a0), v1 = _mm256_set1_pd(a1);
        for (; t + 4 <= n; t += 4) {
            __m256d d = _mm256_loadu_pd(dst + t);
            d = _mm256_fmadd_pd(v0, _mm256_loadu_pd(s0 + t), d);
            d = _mm256_fmadd_pd(v1, _mm256_loadu_pd(s1 + t), d);
            _mm256_storeu_pd(dst + t, d);
        }
        if (t + 2 <= n) {
            __m128d d = _mm_loadu_pd(dst + t);
            d = _mm_fmadd_pd(_mm_set1_pd(a0), _mm_loadu_pd(s0 + t), d);
            d = _mm_fmadd_pd(_mm_set1_pd(a1), _mm_loadu_pd(s1 + t), d);
            _mm_storeu_pd(dst + t, d);
            t += 2;
        }
        for (; t < n; ++t) dst[t] += a0 * s0[t] + a1 * s1[t];
    }
    HAPLA_TARGET_AVX2_FMA_INL HAPLA_ALWAYS_INLINE
    static inline void hapla_axpy2_q_f32_avx2(
            float *__restrict dst, const float *__restrict s0,
            const float *__restrict s1, float a0, float a1, int n) {
        int t = 0;
        const __m256 v0 = _mm256_set1_ps(a0), v1 = _mm256_set1_ps(a1);
        for (; t + 8 <= n; t += 8) {
            __m256 d = _mm256_loadu_ps(dst + t);
            d = _mm256_fmadd_ps(v0, _mm256_loadu_ps(s0 + t), d);
            d = _mm256_fmadd_ps(v1, _mm256_loadu_ps(s1 + t), d);
            _mm256_storeu_ps(dst + t, d);
        }
        if (t + 4 <= n) {
            __m128 d = _mm_loadu_ps(dst + t);
            d = _mm_fmadd_ps(_mm_set1_ps(a0), _mm_loadu_ps(s0 + t), d);
            d = _mm_fmadd_ps(_mm_set1_ps(a1), _mm_loadu_ps(s1 + t), d);
            _mm_storeu_ps(dst + t, d);
            t += 4;
        }
        for (; t < n; ++t) dst[t] += a0 * s0[t] + a1 * s1[t];
    }
    HAPLA_TARGET_AVX2_FMA_INL HAPLA_ALWAYS_INLINE
    static inline void hapla_axpy8_f64_avx2(
            double *__restrict dst,
            const double *p0, const double *p1, const double *p2, const double *p3,
            const double *q0, const double *q1, const double *q2, const double *q3,
            const double *a, const double *b, int n) {
        const __m256d g0 = _mm256_set1_pd(a[0]), g1 = _mm256_set1_pd(b[0]);
        const __m256d g2 = _mm256_set1_pd(a[1]), g3 = _mm256_set1_pd(b[1]);
        const __m256d g4 = _mm256_set1_pd(a[2]), g5 = _mm256_set1_pd(b[2]);
        const __m256d g6 = _mm256_set1_pd(a[3]), g7 = _mm256_set1_pd(b[3]);
        int t = 0;
        for (; t + 4 <= n; t += 4) {
            __m256d d0 = _mm256_loadu_pd(dst + t);
            __m256d d1 = _mm256_mul_pd(g1, _mm256_loadu_pd(q0 + t));
            d0 = _mm256_fmadd_pd(g0, _mm256_loadu_pd(p0 + t), d0);
            d1 = _mm256_fmadd_pd(g3, _mm256_loadu_pd(q1 + t), d1);
            d0 = _mm256_fmadd_pd(g2, _mm256_loadu_pd(p1 + t), d0);
            d1 = _mm256_fmadd_pd(g5, _mm256_loadu_pd(q2 + t), d1);
            d0 = _mm256_fmadd_pd(g4, _mm256_loadu_pd(p2 + t), d0);
            d1 = _mm256_fmadd_pd(g7, _mm256_loadu_pd(q3 + t), d1);
            d0 = _mm256_fmadd_pd(g6, _mm256_loadu_pd(p3 + t), d0);
            _mm256_storeu_pd(dst + t, _mm256_add_pd(d0, d1));
        }
        if (t + 2 <= n) {
            __m128d d0 = _mm_loadu_pd(dst + t);
            __m128d d1 = _mm_mul_pd(_mm256_castpd256_pd128(g1), _mm_loadu_pd(q0 + t));
            d0 = _mm_fmadd_pd(_mm256_castpd256_pd128(g0), _mm_loadu_pd(p0 + t), d0);
            d1 = _mm_fmadd_pd(_mm256_castpd256_pd128(g3), _mm_loadu_pd(q1 + t), d1);
            d0 = _mm_fmadd_pd(_mm256_castpd256_pd128(g2), _mm_loadu_pd(p1 + t), d0);
            d1 = _mm_fmadd_pd(_mm256_castpd256_pd128(g5), _mm_loadu_pd(q2 + t), d1);
            d0 = _mm_fmadd_pd(_mm256_castpd256_pd128(g4), _mm_loadu_pd(p2 + t), d0);
            d1 = _mm_fmadd_pd(_mm256_castpd256_pd128(g7), _mm_loadu_pd(q3 + t), d1);
            d0 = _mm_fmadd_pd(_mm256_castpd256_pd128(g6), _mm_loadu_pd(p3 + t), d0);
            _mm_storeu_pd(dst + t, _mm_add_pd(d0, d1));
            t += 2;
        }
        for (; t < n; ++t) {
            dst[t] += a[0] * p0[t] + b[0] * q0[t] + a[1] * p1[t] + b[1] * q1[t]
                    + a[2] * p2[t] + b[2] * q2[t] + a[3] * p3[t] + b[3] * q3[t];
        }
    }
    HAPLA_TARGET_AVX2_FMA_INL HAPLA_ALWAYS_INLINE
    static inline void hapla_axpy8_f32_avx2(
            float *__restrict dst,
            const float *p0, const float *p1, const float *p2, const float *p3,
            const float *q0, const float *q1, const float *q2, const float *q3,
            const float *a, const float *b, int n) {
        const __m256 w0 = _mm256_set1_ps(a[0]), w1 = _mm256_set1_ps(b[0]);
        const __m256 w2 = _mm256_set1_ps(a[1]), w3 = _mm256_set1_ps(b[1]);
        const __m256 w4 = _mm256_set1_ps(a[2]), w5 = _mm256_set1_ps(b[2]);
        const __m256 w6 = _mm256_set1_ps(a[3]), w7 = _mm256_set1_ps(b[3]);
        int t = 0;
        for (; t + 8 <= n; t += 8) {
            __m256 d0 = _mm256_loadu_ps(dst + t);
            __m256 d1 = _mm256_mul_ps(w1, _mm256_loadu_ps(q0 + t));
            d0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(p0 + t), d0);
            d1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(q1 + t), d1);
            d0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(p1 + t), d0);
            d1 = _mm256_fmadd_ps(w5, _mm256_loadu_ps(q2 + t), d1);
            d0 = _mm256_fmadd_ps(w4, _mm256_loadu_ps(p2 + t), d0);
            d1 = _mm256_fmadd_ps(w7, _mm256_loadu_ps(q3 + t), d1);
            d0 = _mm256_fmadd_ps(w6, _mm256_loadu_ps(p3 + t), d0);
            _mm256_storeu_ps(dst + t, _mm256_add_ps(d0, d1));
        }
        if (t + 4 <= n) {
            __m128 d0 = _mm_loadu_ps(dst + t);
            __m128 d1 = _mm_mul_ps(_mm256_castps256_ps128(w1), _mm_loadu_ps(q0 + t));
            d0 = _mm_fmadd_ps(_mm256_castps256_ps128(w0), _mm_loadu_ps(p0 + t), d0);
            d1 = _mm_fmadd_ps(_mm256_castps256_ps128(w3), _mm_loadu_ps(q1 + t), d1);
            d0 = _mm_fmadd_ps(_mm256_castps256_ps128(w2), _mm_loadu_ps(p1 + t), d0);
            d1 = _mm_fmadd_ps(_mm256_castps256_ps128(w5), _mm_loadu_ps(q2 + t), d1);
            d0 = _mm_fmadd_ps(_mm256_castps256_ps128(w4), _mm_loadu_ps(p2 + t), d0);
            d1 = _mm_fmadd_ps(_mm256_castps256_ps128(w7), _mm_loadu_ps(q3 + t), d1);
            d0 = _mm_fmadd_ps(_mm256_castps256_ps128(w6), _mm_loadu_ps(p3 + t), d0);
            _mm_storeu_ps(dst + t, _mm_add_ps(d0, d1));
            t += 4;
        }
        for (; t < n; ++t) {
            dst[t] += a[0] * p0[t] + b[0] * q0[t] + a[1] * p1[t] + b[1] * q1[t]
                    + a[2] * p2[t] + b[2] * q2[t] + a[3] * p3[t] + b[3] * q3[t];
        }
    }
    #endif

    #if HAPLA_AVX512
    HAPLA_TARGET_AVX512_INL HAPLA_ALWAYS_INLINE
    static inline double hapla_hsum512_pd(__m512d v) {
        __m256d s4 = _mm256_add_pd(_mm512_castpd512_pd256(v), _mm512_extractf64x4_pd(v, 1));
        __m128d s2 = _mm_add_pd(_mm256_castpd256_pd128(s4), _mm256_extractf128_pd(s4, 1));
        return _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
    }
    HAPLA_TARGET_AVX512_INL HAPLA_ALWAYS_INLINE
    static inline __m256d hapla_hsum4_512_pd(__m512d v0, __m512d v1, __m512d v2, __m512d v3) {
        const __m256d s0 = _mm256_add_pd(_mm512_castpd512_pd256(v0), _mm512_extractf64x4_pd(v0, 1));
        const __m256d s1 = _mm256_add_pd(_mm512_castpd512_pd256(v1), _mm512_extractf64x4_pd(v1, 1));
        const __m256d s2 = _mm256_add_pd(_mm512_castpd512_pd256(v2), _mm512_extractf64x4_pd(v2, 1));
        const __m256d s3 = _mm256_add_pd(_mm512_castpd512_pd256(v3), _mm512_extractf64x4_pd(v3, 1));
        const __m256d t01 = _mm256_hadd_pd(s0, s1);
        const __m256d t23 = _mm256_hadd_pd(s2, s3);
        return _mm256_add_pd(
            _mm256_permute2f128_pd(t01, t23, 0x20), _mm256_permute2f128_pd(t01, t23, 0x31));
    }
    HAPLA_TARGET_AVX512_INL HAPLA_ALWAYS_INLINE
    static inline __m256d hapla_dot4_avx512(
            const double *p0, const double *p1, const double *p2, const double *p3,
            const double *qi, int KK) {
        __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
        __m512d s2 = _mm512_setzero_pd(), s3 = _mm512_setzero_pd();
        int k = 0;
        for (; k + 8 <= KK; k += 8) {
            const __m512d qv = _mm512_loadu_pd(qi + k);
            s0 = _mm512_fmadd_pd(qv, _mm512_loadu_pd(p0 + k), s0);
            s1 = _mm512_fmadd_pd(qv, _mm512_loadu_pd(p1 + k), s1);
            s2 = _mm512_fmadd_pd(qv, _mm512_loadu_pd(p2 + k), s2);
            s3 = _mm512_fmadd_pd(qv, _mm512_loadu_pd(p3 + k), s3);
        }
        if (k < KK) {
            const __mmask8 m = (__mmask8)((1U << (KK - k)) - 1U);
            const __m512d qv = _mm512_maskz_loadu_pd(m, qi + k);
            s0 = _mm512_fmadd_pd(qv, _mm512_maskz_loadu_pd(m, p0 + k), s0);
            s1 = _mm512_fmadd_pd(qv, _mm512_maskz_loadu_pd(m, p1 + k), s1);
            s2 = _mm512_fmadd_pd(qv, _mm512_maskz_loadu_pd(m, p2 + k), s2);
            s3 = _mm512_fmadd_pd(qv, _mm512_maskz_loadu_pd(m, p3 + k), s3);
        }
        return hapla_hsum4_512_pd(s0, s1, s2, s3);
    }
    HAPLA_TARGET_AVX512_INL HAPLA_ALWAYS_INLINE
    static inline double hapla_dot_f64_avx512(const double *a, const double *b, int K) {
        int k = 0;
        __m512d acc = _mm512_setzero_pd();
        for (; k + 8 <= K; k += 8)
            acc = _mm512_fmadd_pd(_mm512_loadu_pd(a + k), _mm512_loadu_pd(b + k), acc);
        if (k < K) {
            const __mmask8 m = (__mmask8)((1U << (K - k)) - 1U);
            acc = _mm512_fmadd_pd(
                _mm512_maskz_loadu_pd(m, a + k), _mm512_maskz_loadu_pd(m, b + k), acc);
        }
        return hapla_hsum512_pd(acc);
    }
    HAPLA_TARGET_AVX512_INL HAPLA_ALWAYS_INLINE
    static inline void hapla_dot2_f64_avx512(
            const double *a0, const double *a1, const double *b, int K,
            double *out0, double *out1) {
        int k = 0;
        __m512d v0 = _mm512_setzero_pd(), v1 = _mm512_setzero_pd();
        for (; k + 8 <= K; k += 8) {
            const __m512d bv = _mm512_loadu_pd(b + k);
            v0 = _mm512_fmadd_pd(_mm512_loadu_pd(a0 + k), bv, v0);
            v1 = _mm512_fmadd_pd(_mm512_loadu_pd(a1 + k), bv, v1);
        }
        if (k < K) {
            const __mmask8 m = (__mmask8)((1U << (K - k)) - 1U);
            const __m512d bv = _mm512_maskz_loadu_pd(m, b + k);
            v0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(m, a0 + k), bv, v0);
            v1 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(m, a1 + k), bv, v1);
        }
        *out0 = hapla_hsum512_pd(v0);
        *out1 = hapla_hsum512_pd(v1);
    }
    HAPLA_TARGET_AVX512_INL HAPLA_ALWAYS_INLINE
    static inline void hapla_axpy1_f64_avx512(
            double *__restrict dst, const double *__restrict src, double a, int n) {
        int t = 0;
        const __m512d av = _mm512_set1_pd(a);
        for (; t + 8 <= n; t += 8)
            _mm512_storeu_pd(dst + t, _mm512_fmadd_pd(av, _mm512_loadu_pd(src + t), _mm512_loadu_pd(dst + t)));
        if (t < n) {
            const __mmask8 m = (__mmask8)((1U << (n - t)) - 1U);
            _mm512_mask_storeu_pd(
                dst + t, m,
                _mm512_fmadd_pd(av, _mm512_maskz_loadu_pd(m, src + t), _mm512_maskz_loadu_pd(m, dst + t)));
        }
    }
    HAPLA_TARGET_AVX512_INL HAPLA_ALWAYS_INLINE
    static inline void hapla_axpy2_f64_avx512(
            double *__restrict d0, double *__restrict d1,
            const double *__restrict src, double a0, double a1, int n) {
        int t = 0;
        const __m512d v0 = _mm512_set1_pd(a0), v1 = _mm512_set1_pd(a1);
        for (; t + 8 <= n; t += 8) {
            const __m512d sv = _mm512_loadu_pd(src + t);
            _mm512_storeu_pd(d0 + t, _mm512_fmadd_pd(v0, sv, _mm512_loadu_pd(d0 + t)));
            _mm512_storeu_pd(d1 + t, _mm512_fmadd_pd(v1, sv, _mm512_loadu_pd(d1 + t)));
        }
        if (t < n) {
            const __mmask8 m = (__mmask8)((1U << (n - t)) - 1U);
            const __m512d sv = _mm512_maskz_loadu_pd(m, src + t);
            _mm512_mask_storeu_pd(d0 + t, m, _mm512_fmadd_pd(v0, sv, _mm512_maskz_loadu_pd(m, d0 + t)));
            _mm512_mask_storeu_pd(d1 + t, m, _mm512_fmadd_pd(v1, sv, _mm512_maskz_loadu_pd(m, d1 + t)));
        }
    }
    HAPLA_TARGET_AVX512_INL HAPLA_ALWAYS_INLINE
    static inline void hapla_axpy1_f32_avx512(
            float *__restrict dst, const float *__restrict src, float a, int n) {
        int t = 0;
        const __m512 av = _mm512_set1_ps(a);
        for (; t + 16 <= n; t += 16)
            _mm512_storeu_ps(dst + t, _mm512_fmadd_ps(av, _mm512_loadu_ps(src + t), _mm512_loadu_ps(dst + t)));
        if (t < n) {
            const __mmask16 m = (__mmask16)((1U << (n - t)) - 1U);
            _mm512_mask_storeu_ps(
                dst + t, m,
                _mm512_fmadd_ps(av, _mm512_maskz_loadu_ps(m, src + t), _mm512_maskz_loadu_ps(m, dst + t)));
        }
    }
    HAPLA_TARGET_AVX512_INL HAPLA_ALWAYS_INLINE
    static inline void hapla_axpy2_f32_avx512(
            float *__restrict d0, float *__restrict d1,
            const float *__restrict src, float a0, float a1, int n) {
        int t = 0;
        const __m512 v0 = _mm512_set1_ps(a0), v1 = _mm512_set1_ps(a1);
        for (; t + 16 <= n; t += 16) {
            const __m512 sv = _mm512_loadu_ps(src + t);
            _mm512_storeu_ps(d0 + t, _mm512_fmadd_ps(v0, sv, _mm512_loadu_ps(d0 + t)));
            _mm512_storeu_ps(d1 + t, _mm512_fmadd_ps(v1, sv, _mm512_loadu_ps(d1 + t)));
        }
        if (t < n) {
            const __mmask16 m = (__mmask16)((1U << (n - t)) - 1U);
            const __m512 sv = _mm512_maskz_loadu_ps(m, src + t);
            _mm512_mask_storeu_ps(d0 + t, m, _mm512_fmadd_ps(v0, sv, _mm512_maskz_loadu_ps(m, d0 + t)));
            _mm512_mask_storeu_ps(d1 + t, m, _mm512_fmadd_ps(v1, sv, _mm512_maskz_loadu_ps(m, d1 + t)));
        }
    }
    HAPLA_TARGET_AVX512_INL HAPLA_ALWAYS_INLINE
    static inline void hapla_axpy2_q_f64_avx512(
            double *__restrict dst, const double *__restrict s0,
            const double *__restrict s1, double a0, double a1, int n) {
        int t = 0;
        const __m512d v0 = _mm512_set1_pd(a0), v1 = _mm512_set1_pd(a1);
        for (; t + 8 <= n; t += 8) {
            __m512d d = _mm512_loadu_pd(dst + t);
            d = _mm512_fmadd_pd(v0, _mm512_loadu_pd(s0 + t), d);
            d = _mm512_fmadd_pd(v1, _mm512_loadu_pd(s1 + t), d);
            _mm512_storeu_pd(dst + t, d);
        }
        if (t < n) {
            const __mmask8 m = (__mmask8)((1U << (n - t)) - 1U);
            __m512d d = _mm512_maskz_loadu_pd(m, dst + t);
            d = _mm512_fmadd_pd(v0, _mm512_maskz_loadu_pd(m, s0 + t), d);
            d = _mm512_fmadd_pd(v1, _mm512_maskz_loadu_pd(m, s1 + t), d);
            _mm512_mask_storeu_pd(dst + t, m, d);
        }
    }
    HAPLA_TARGET_AVX512_INL HAPLA_ALWAYS_INLINE
    static inline void hapla_axpy2_q_f32_avx512(
            float *__restrict dst, const float *__restrict s0,
            const float *__restrict s1, float a0, float a1, int n) {
        int t = 0;
        const __m512 v0 = _mm512_set1_ps(a0), v1 = _mm512_set1_ps(a1);
        for (; t + 16 <= n; t += 16) {
            __m512 d = _mm512_loadu_ps(dst + t);
            d = _mm512_fmadd_ps(v0, _mm512_loadu_ps(s0 + t), d);
            d = _mm512_fmadd_ps(v1, _mm512_loadu_ps(s1 + t), d);
            _mm512_storeu_ps(dst + t, d);
        }
        if (t < n) {
            const __mmask16 m = (__mmask16)((1U << (n - t)) - 1U);
            __m512 d = _mm512_maskz_loadu_ps(m, dst + t);
            d = _mm512_fmadd_ps(v0, _mm512_maskz_loadu_ps(m, s0 + t), d);
            d = _mm512_fmadd_ps(v1, _mm512_maskz_loadu_ps(m, s1 + t), d);
            _mm512_mask_storeu_ps(dst + t, m, d);
        }
    }
    HAPLA_TARGET_AVX512_INL HAPLA_ALWAYS_INLINE
    static inline void hapla_axpy8_f64_avx512(
            double *__restrict dst,
            const double *p0, const double *p1, const double *p2, const double *p3,
            const double *q0, const double *q1, const double *q2, const double *q3,
            const double *a, const double *b, int n) {
        const __m512d g0 = _mm512_set1_pd(a[0]), g1 = _mm512_set1_pd(b[0]);
        const __m512d g2 = _mm512_set1_pd(a[1]), g3 = _mm512_set1_pd(b[1]);
        const __m512d g4 = _mm512_set1_pd(a[2]), g5 = _mm512_set1_pd(b[2]);
        const __m512d g6 = _mm512_set1_pd(a[3]), g7 = _mm512_set1_pd(b[3]);
        int t = 0;
        for (; t + 8 <= n; t += 8) {
            __m512d d0 = _mm512_loadu_pd(dst + t);
            __m512d d1 = _mm512_mul_pd(g1, _mm512_loadu_pd(q0 + t));
            d0 = _mm512_fmadd_pd(g0, _mm512_loadu_pd(p0 + t), d0);
            d1 = _mm512_fmadd_pd(g3, _mm512_loadu_pd(q1 + t), d1);
            d0 = _mm512_fmadd_pd(g2, _mm512_loadu_pd(p1 + t), d0);
            d1 = _mm512_fmadd_pd(g5, _mm512_loadu_pd(q2 + t), d1);
            d0 = _mm512_fmadd_pd(g4, _mm512_loadu_pd(p2 + t), d0);
            d1 = _mm512_fmadd_pd(g7, _mm512_loadu_pd(q3 + t), d1);
            d0 = _mm512_fmadd_pd(g6, _mm512_loadu_pd(p3 + t), d0);
            _mm512_storeu_pd(dst + t, _mm512_add_pd(d0, d1));
        }
        if (t < n) {
            const __mmask8 m = (__mmask8)((1U << (n - t)) - 1U);
            __m512d d0 = _mm512_maskz_loadu_pd(m, dst + t);
            __m512d d1 = _mm512_mul_pd(g1, _mm512_maskz_loadu_pd(m, q0 + t));
            d0 = _mm512_fmadd_pd(g0, _mm512_maskz_loadu_pd(m, p0 + t), d0);
            d1 = _mm512_fmadd_pd(g3, _mm512_maskz_loadu_pd(m, q1 + t), d1);
            d0 = _mm512_fmadd_pd(g2, _mm512_maskz_loadu_pd(m, p1 + t), d0);
            d1 = _mm512_fmadd_pd(g5, _mm512_maskz_loadu_pd(m, q2 + t), d1);
            d0 = _mm512_fmadd_pd(g4, _mm512_maskz_loadu_pd(m, p2 + t), d0);
            d1 = _mm512_fmadd_pd(g7, _mm512_maskz_loadu_pd(m, q3 + t), d1);
            d0 = _mm512_fmadd_pd(g6, _mm512_maskz_loadu_pd(m, p3 + t), d0);
            _mm512_mask_storeu_pd(dst + t, m, _mm512_add_pd(d0, d1));
        }
    }
    HAPLA_TARGET_AVX512_INL HAPLA_ALWAYS_INLINE
    static inline void hapla_axpy8_f32_avx512(
            float *__restrict dst,
            const float *p0, const float *p1, const float *p2, const float *p3,
            const float *q0, const float *q1, const float *q2, const float *q3,
            const float *a, const float *b, int n) {
        const __m512 w0 = _mm512_set1_ps(a[0]), w1 = _mm512_set1_ps(b[0]);
        const __m512 w2 = _mm512_set1_ps(a[1]), w3 = _mm512_set1_ps(b[1]);
        const __m512 w4 = _mm512_set1_ps(a[2]), w5 = _mm512_set1_ps(b[2]);
        const __m512 w6 = _mm512_set1_ps(a[3]), w7 = _mm512_set1_ps(b[3]);
        int t = 0;
        for (; t + 16 <= n; t += 16) {
            __m512 d0 = _mm512_loadu_ps(dst + t);
            __m512 d1 = _mm512_mul_ps(w1, _mm512_loadu_ps(q0 + t));
            d0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(p0 + t), d0);
            d1 = _mm512_fmadd_ps(w3, _mm512_loadu_ps(q1 + t), d1);
            d0 = _mm512_fmadd_ps(w2, _mm512_loadu_ps(p1 + t), d0);
            d1 = _mm512_fmadd_ps(w5, _mm512_loadu_ps(q2 + t), d1);
            d0 = _mm512_fmadd_ps(w4, _mm512_loadu_ps(p2 + t), d0);
            d1 = _mm512_fmadd_ps(w7, _mm512_loadu_ps(q3 + t), d1);
            d0 = _mm512_fmadd_ps(w6, _mm512_loadu_ps(p3 + t), d0);
            _mm512_storeu_ps(dst + t, _mm512_add_ps(d0, d1));
        }
        if (t < n) {
            const __mmask16 m = (__mmask16)((1U << (n - t)) - 1U);
            __m512 d0 = _mm512_maskz_loadu_ps(m, dst + t);
            __m512 d1 = _mm512_mul_ps(w1, _mm512_maskz_loadu_ps(m, q0 + t));
            d0 = _mm512_fmadd_ps(w0, _mm512_maskz_loadu_ps(m, p0 + t), d0);
            d1 = _mm512_fmadd_ps(w3, _mm512_maskz_loadu_ps(m, q1 + t), d1);
            d0 = _mm512_fmadd_ps(w2, _mm512_maskz_loadu_ps(m, p1 + t), d0);
            d1 = _mm512_fmadd_ps(w5, _mm512_maskz_loadu_ps(m, q2 + t), d1);
            d0 = _mm512_fmadd_ps(w4, _mm512_maskz_loadu_ps(m, p2 + t), d0);
            d1 = _mm512_fmadd_ps(w7, _mm512_maskz_loadu_ps(m, q3 + t), d1);
            d0 = _mm512_fmadd_ps(w6, _mm512_maskz_loadu_ps(m, p3 + t), d0);
            _mm512_mask_storeu_ps(dst + t, m, _mm512_add_ps(d0, d1));
        }
    }
    #endif

    #if HAPLA_NEON
    static inline HAPLA_ALWAYS_INLINE void hapla_dot4_neon(
            const double *p0, const double *p1, const double *p2, const double *p3,
            const double *qi, int KK, float64x2_t *out01, float64x2_t *out23) {
        float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0);
        float64x2_t s2 = vdupq_n_f64(0.0), s3 = vdupq_n_f64(0.0);
        int k = 0;
        for (; k + 2 <= KK; k += 2) {
            const float64x2_t qv = vld1q_f64(qi + k);
            s0 = vfmaq_f64(s0, qv, vld1q_f64(p0 + k));
            s1 = vfmaq_f64(s1, qv, vld1q_f64(p1 + k));
            s2 = vfmaq_f64(s2, qv, vld1q_f64(p2 + k));
            s3 = vfmaq_f64(s3, qv, vld1q_f64(p3 + k));
        }
        float64x2_t v01 = vpaddq_f64(s0, s1);
        float64x2_t v23 = vpaddq_f64(s2, s3);
        if (k < KK) {
            const float64x2_t qk = vdupq_n_f64(qi[k]);
            const float64x2_t t01 = { p0[k], p1[k] };
            const float64x2_t t23 = { p2[k], p3[k] };
            v01 = vfmaq_f64(v01, qk, t01);
            v23 = vfmaq_f64(v23, qk, t23);
        }
        *out01 = v01;
        *out23 = v23;
    }
    static inline HAPLA_ALWAYS_INLINE void hapla_axpy8_f64_neon(
            double *__restrict dst,
            const double *p0, const double *p1, const double *p2, const double *p3,
            const double *q0, const double *q1, const double *q2, const double *q3,
            const double *a, const double *b, int n) {
        const float64x2_t g0 = vdupq_n_f64(a[0]), g1 = vdupq_n_f64(b[0]);
        const float64x2_t g2 = vdupq_n_f64(a[1]), g3 = vdupq_n_f64(b[1]);
        const float64x2_t g4 = vdupq_n_f64(a[2]), g5 = vdupq_n_f64(b[2]);
        const float64x2_t g6 = vdupq_n_f64(a[3]), g7 = vdupq_n_f64(b[3]);
        int t = 0;
        for (; t + 2 <= n; t += 2) {
            float64x2_t d0 = vld1q_f64(dst + t);
            float64x2_t d1 = vmulq_f64(g1, vld1q_f64(q0 + t));
            d0 = vfmaq_f64(d0, g0, vld1q_f64(p0 + t));
            d1 = vfmaq_f64(d1, g3, vld1q_f64(q1 + t));
            d0 = vfmaq_f64(d0, g2, vld1q_f64(p1 + t));
            d1 = vfmaq_f64(d1, g5, vld1q_f64(q2 + t));
            d0 = vfmaq_f64(d0, g4, vld1q_f64(p2 + t));
            d1 = vfmaq_f64(d1, g7, vld1q_f64(q3 + t));
            d0 = vfmaq_f64(d0, g6, vld1q_f64(p3 + t));
            vst1q_f64(dst + t, vaddq_f64(d0, d1));
        }
        if (t < n) {
            dst[t] += a[0] * p0[t] + b[0] * q0[t] + a[1] * p1[t] + b[1] * q1[t]
                    + a[2] * p2[t] + b[2] * q2[t] + a[3] * p3[t] + b[3] * q3[t];
        }
    }
    static inline HAPLA_ALWAYS_INLINE void hapla_axpy8_f32_neon(
            float *__restrict dst,
            const float *p0, const float *p1, const float *p2, const float *p3,
            const float *q0, const float *q1, const float *q2, const float *q3,
            const float *a, const float *b, int n) {
        const float32x4_t w0 = vdupq_n_f32(a[0]), w1 = vdupq_n_f32(b[0]);
        const float32x4_t w2 = vdupq_n_f32(a[1]), w3 = vdupq_n_f32(b[1]);
        const float32x4_t w4 = vdupq_n_f32(a[2]), w5 = vdupq_n_f32(b[2]);
        const float32x4_t w6 = vdupq_n_f32(a[3]), w7 = vdupq_n_f32(b[3]);
        int t = 0;
        for (; t + 4 <= n; t += 4) {
            float32x4_t d0 = vld1q_f32(dst + t);
            float32x4_t d1 = vmulq_f32(w1, vld1q_f32(q0 + t));
            d0 = vfmaq_f32(d0, w0, vld1q_f32(p0 + t));
            d1 = vfmaq_f32(d1, w3, vld1q_f32(q1 + t));
            d0 = vfmaq_f32(d0, w2, vld1q_f32(p1 + t));
            d1 = vfmaq_f32(d1, w5, vld1q_f32(q2 + t));
            d0 = vfmaq_f32(d0, w4, vld1q_f32(p2 + t));
            d1 = vfmaq_f32(d1, w7, vld1q_f32(q3 + t));
            d0 = vfmaq_f32(d0, w6, vld1q_f32(p3 + t));
            vst1q_f32(dst + t, vaddq_f32(d0, d1));
        }
        for (; t < n; ++t) {
            dst[t] += a[0] * p0[t] + b[0] * q0[t] + a[1] * p1[t] + b[1] * q1[t]
                    + a[2] * p2[t] + b[2] * q2[t] + a[3] * p3[t] + b[3] * q3[t];
        }
    }
    #endif

    // Exact mantissa/exponent product batching for fast log-likelihood accumulation
    typedef struct {
        double prod;
        int64_t ex;
        int bad;
    } hapla_log_acc;

    static inline void hapla_log_init(hapla_log_acc *a) {
        a->prod = 1.0;
        a->ex = 0;
        a->bad = 0;
    }

    HAPLA_NOINLINE
    static void hapla_log_renorm(hapla_log_acc *a) {
        uint64_t bits;
        memcpy(&bits, &a->prod, sizeof(bits));
        const uint64_t exp = (bits >> 52) & UINT64_C(0x7ff);
        if (exp == 0 || exp == UINT64_C(0x7ff) || (bits >> 63)) {
            if (a->prod == 0.0) {
                if (!a->bad) a->bad = 1;
            } else if (isnan(a->prod) || a->prod < 0.0 || isinf(a->prod)) {
                a->bad = 2;
            } else {
                int e = 0;
                a->prod = frexp(a->prod, &e) * 2.0;
                a->ex += (int64_t)e - 1;
                return;
            }
            a->prod = 1.0;
            return;
        }
        a->ex += (int64_t)exp - 1023;
        bits = (bits & UINT64_C(0x000fffffffffffff)) | UINT64_C(0x3ff0000000000000);
        memcpy(&a->prod, &bits, sizeof(bits));
    }

    static inline double hapla_log_finish(hapla_log_acc *a) {
        if (a->bad == 2) return NAN;
        if (a->bad == 1) return -INFINITY;
        if (a->prod != 1.0) {
            hapla_log_renorm(a);
            if (a->bad == 2) return NAN;
            if (a->bad == 1) return -INFINITY;
        }
        return log(a->prod) + (double)a->ex * 0.693147180559945309417232121458176568;
    }

    HAPLA_NOINLINE
    static void hapla_log_mul1_slow(hapla_log_acc *a, double h) {
        hapla_log_renorm(a);
        a->prod *= h;
        hapla_log_renorm(a);
    }

    HAPLA_NOINLINE
    static void hapla_log_mul2_slow(hapla_log_acc *a, double h0, double h1) {
        hapla_log_renorm(a);
        a->prod *= h0;
        hapla_log_renorm(a);
        a->prod *= h1;
        hapla_log_renorm(a);
    }

    static inline HAPLA_ALWAYS_INLINE void hapla_log_mul1(hapla_log_acc *a, double h) {
        if (__builtin_expect(h >= 1e-100 && h <= 1e100, 1)) {
            const double p = a->prod * h;
            a->prod = p;
            if (__builtin_expect(!(p >= 1e-200 && p <= 1e200), 0)) hapla_log_renorm(a);
        } else {
            hapla_log_mul1_slow(a, h);
        }
    }

    static inline HAPLA_ALWAYS_INLINE void hapla_log_mul2(hapla_log_acc *a, double h0, double h1) {
        const double h01 = h0 * h1;
        if (__builtin_expect(h0 > 0.0 && h1 > 0.0 && h01 >= 1e-100 && h01 <= 1e100, 1)) {
            const double p = a->prod * h01;
            a->prod = p;
            if (__builtin_expect(!(p >= 1e-200 && p <= 1e200), 0)) hapla_log_renorm(a);
        } else {
            hapla_log_mul2_slow(a, h0, h1);
        }
    }

    static inline HAPLA_ALWAYS_INLINE void hapla_inv2(double h0, double h1, double *r0, double *r1) {
        const double h01 = h0 * h1;
        if (h0 > 0.0 && h1 > 0.0 && h01 >= 1e-200 && h01 <= 1e200) {
            const double inv = 1.0 / h01;
            *r0 = h1 * inv;
            *r1 = h0 * inv;
        } else {
            *r0 = 1.0 / h0;
            *r1 = 1.0 / h1;
        }
    }

    // Exact linear-time Michelot Euclidean projection onto {y >= lo, sum y = 1}
    static inline void hapla_project_simplex(
            double *x, ptrdiff_t n, ptrdiff_t stride, double lo, uint8_t *act) {
        if (n <= 0) return;
        if (n == 1) {
            x[0] = 1.0;
            return;
        }
        if (n == 2) {
            double v = 0.5 * (1.0 + x[0] - x[stride]);
            if (!isfinite(v)) v = 0.5;
            if (v < lo) v = lo;
            if (v > 1.0 - lo) v = 1.0 - lo;
            x[0] = v;
            x[stride] = 1.0 - v;
            return;
        }
        const double s = 1.0 - (double)n * lo;
        if (s <= 0.0) {
            const double inv = 1.0 / (double)n;
            for (ptrdiff_t j = 0; j < n; ++j) x[j * stride] = inv;
            return;
        }
        double sum = 0.0;
        for (ptrdiff_t j = 0; j < n; ++j) {
            const double xj = x[j * stride];
            if (!isfinite(xj)) {
                const double inv = 1.0 / (double)n;
                for (ptrdiff_t t = 0; t < n; ++t) x[t * stride] = inv;
                return;
            }
            act[j] = 1;
            sum += xj - lo;
        }
        ptrdiff_t cnt = n;
        double theta = 0.0;
        for (;;) {
            theta = (sum - s) / (double)cnt;
            ptrdiff_t rem = 0;
            for (ptrdiff_t j = 0; j < n; ++j) {
                if (act[j] && (x[j * stride] - lo) <= theta) {
                    act[j] = 0;
                    sum -= (x[j * stride] - lo);
                    ++rem;
                }
            }
            if (rem == 0 || rem == cnt) break;
            cnt -= rem;
        }
        double excess = 0.0;
        for (ptrdiff_t j = 0; j < n; ++j) {
            if (act[j]) {
                double v = x[j * stride] - lo - theta;
                if (v < 0.0) v = 0.0;
                x[j * stride] = v + lo;
                excess += v;
            } else {
                x[j * stride] = lo;
            }
        }
        if (excess > 0.0 && fabs(excess - s) > 1e-14) {
            const double sc = s / excess;
            for (ptrdiff_t j = 0; j < n; ++j) {
                if (act[j]) x[j * stride] = (x[j * stride] - lo) * sc + lo;
            }
        } else if (excess == 0.0) {
            const double inv = 1.0 / (double)n;
            for (ptrdiff_t j = 0; j < n; ++j) x[j * stride] = inv;
        }
    }

    // Small dense linear algebra + coupled P dual solver (compiled for base and AVX2+FMA)
    static inline int hapla_solve_lu(int n, double *A, double *b) {
        const ptrdiff_t ld = (ptrdiff_t)n;
        for (int c = 0; c < n; ++c) {
            int p = c;
            double best = fabs(A[(ptrdiff_t)c * ld + c]);
            for (int r = c + 1; r < n; ++r) {
                const double v = fabs(A[(ptrdiff_t)r * ld + c]);
                if (v > best) {
                    best = v;
                    p = r;
                }
            }
            if (!(best > 1e-300)) return 0;
            double *ac = A + (ptrdiff_t)c * ld;
            if (p != c) {
                double *ap = A + (ptrdiff_t)p * ld;
                for (int k = c; k < n; ++k) {
                    const double tmp = ac[k];
                    ac[k] = ap[k];
                    ap[k] = tmp;
                }
                const double tmp = b[c];
                b[c] = b[p];
                b[p] = tmp;
            }
            const double inv = 1.0 / ac[c];
            for (int r = c + 1; r < n; ++r) {
                double *ar = A + (ptrdiff_t)r * ld;
                const double m = ar[c] * inv;
                if (m == 0.0) continue;
                for (int k = c + 1; k < n; ++k) ar[k] -= m * ac[k];
                b[r] -= m * b[c];
            }
        }
        for (int c = n - 1; c >= 0; --c) {
            const double *ac = A + (ptrdiff_t)c * ld;
            double s = b[c];
            for (int k = c + 1; k < n; ++k) s -= ac[k] * b[k];
            b[c] = s / ac[c];
            if (!isfinite(b[c])) return 0;
        }
        return 1;
    }

    // Pack symmetric outer product v * v' into upper triangle (kp = K*(K+1)/2)
    static inline void hapla_pack_outer(const double *v, double *out, int K) {
        int t = 0;
        for (int k = 0; k < K; ++k) {
            const double vk = v[k];
            for (int l = k; l < K; ++l) out[t++] = vk * v[l];
        }
    }

    static inline void hapla_pack_outer_f32(const double *v, float *out, int K) {
        int t = 0;
        if (K <= 32) {
            float vf[32];
            for (int k = 0; k < K; ++k) vf[k] = (float)v[k];
            for (int k = 0; k < K; ++k) {
                const float vk = vf[k];
                for (int l = k; l < K; ++l) out[t++] = vk * vf[l];
            }
        } else {
            for (int k = 0; k < K; ++k) {
                const float vk = (float)v[k];
                for (int l = k; l < K; ++l) out[t++] = vk * (float)v[l];
            }
        }
    }

    // Scale vector by max entry before packing symmetric outer product to prevent underflow
    static inline double hapla_pack_outer_scaled(const double *v, double *out, int K) {
        double sc = 0.0;
        for (int k = 0; k < K; ++k) {
            if (v[k] > sc) sc = v[k];
        }
        const int kp = K * (K + 1) / 2;
        if (!(sc > 0.0)) {
            memset(out, 0, (size_t)kp * sizeof(double));
            return 0.0;
        }
        int t = 0;
        if (sc >= 1e-300) {
            const double inv = 1.0 / sc;
            if (K <= 32) {
                double vs[32];
                for (int k = 0; k < K; ++k) vs[k] = v[k] * inv;
                for (int k = 0; k < K; ++k) {
                    const double vk = vs[k];
                    for (int l = k; l < K; ++l) out[t++] = vk * vs[l];
                }
            } else {
                for (int k = 0; k < K; ++k) {
                    const double vk = v[k] * inv;
                    for (int l = k; l < K; ++l) out[t++] = vk * (v[l] * inv);
                }
            }
        } else {
            for (int k = 0; k < K; ++k) {
                const double vk = v[k] / sc;
                for (int l = k; l < K; ++l) out[t++] = vk * (v[l] / sc);
            }
        }
        return sc;
    }

    static inline double hapla_pack_outer_scaled_f32(const double *v, float *out, int K) {
        double sc = 0.0;
        for (int k = 0; k < K; ++k) {
            if (v[k] > sc) sc = v[k];
        }
        const int kp = K * (K + 1) / 2;
        if (!(sc > 0.0)) {
            memset(out, 0, (size_t)kp * sizeof(float));
            return 0.0;
        }
        int t = 0;
        if (sc >= 1e-300) {
            const double inv = 1.0 / sc;
            if (K <= 32) {
                float vs[32];
                for (int k = 0; k < K; ++k) vs[k] = (float)(v[k] * inv);
                for (int k = 0; k < K; ++k) {
                    const float vk = vs[k];
                    for (int l = k; l < K; ++l) out[t++] = vk * vs[l];
                }
            } else {
                for (int k = 0; k < K; ++k) {
                    const float vk = (float)(v[k] * inv);
                    for (int l = k; l < K; ++l) out[t++] = vk * (float)(v[l] * inv);
                }
            }
        } else {
            for (int k = 0; k < K; ++k) {
                const float vk = (float)(v[k] / sc);
                for (int l = k; l < K; ++l) out[t++] = vk * (float)(v[l] / sc);
            }
        }
        return sc;
    }

    static inline HAPLA_ALWAYS_INLINE void hapla_axpy1_f64(
            double *__restrict dst, const double *__restrict src, double a, int n) {
        #if HAPLA_NEON
        int t = 0;
        const float64x2_t av = vdupq_n_f64(a);
        for (; t + 2 <= n; t += 2)
            vst1q_f64(dst + t, vfmaq_f64(vld1q_f64(dst + t), av, vld1q_f64(src + t)));
        if (t < n) dst[t] += a * src[t];
        #else
        HAPLA_OMP_SIMD(omp simd)
        for (int t = 0; t < n; ++t) dst[t] += a * src[t];
        #endif
    }

    static inline HAPLA_ALWAYS_INLINE void hapla_axpy2_f64(
            double *__restrict d0, double *__restrict d1,
            const double *__restrict src, double a0, double a1, int n) {
        #if HAPLA_NEON
        int t = 0;
        const float64x2_t v0 = vdupq_n_f64(a0), v1 = vdupq_n_f64(a1);
        for (; t + 2 <= n; t += 2) {
            const float64x2_t sv = vld1q_f64(src + t);
            vst1q_f64(d0 + t, vfmaq_f64(vld1q_f64(d0 + t), v0, sv));
            vst1q_f64(d1 + t, vfmaq_f64(vld1q_f64(d1 + t), v1, sv));
        }
        if (t < n) {
            const double s = src[t];
            d0[t] += a0 * s;
            d1[t] += a1 * s;
        }
        #else
        HAPLA_OMP_SIMD(omp simd)
        for (int t = 0; t < n; ++t) {
            const double s = src[t];
            d0[t] += a0 * s;
            d1[t] += a1 * s;
        }
        #endif
    }

    static inline HAPLA_ALWAYS_INLINE void hapla_axpy1_f32(
            float *__restrict dst, const float *__restrict src, float a, int n) {
        #if HAPLA_NEON
        int t = 0;
        const float32x4_t av = vdupq_n_f32(a);
        for (; t + 4 <= n; t += 4)
            vst1q_f32(dst + t, vfmaq_f32(vld1q_f32(dst + t), av, vld1q_f32(src + t)));
        for (; t < n; ++t) dst[t] += a * src[t];
        #else
        HAPLA_OMP_SIMD(omp simd)
        for (int t = 0; t < n; ++t) dst[t] += a * src[t];
        #endif
    }

    static inline HAPLA_ALWAYS_INLINE void hapla_axpy2_f32(
            float *__restrict d0, float *__restrict d1,
            const float *__restrict src, float a0, float a1, int n) {
        #if HAPLA_NEON
        int t = 0;
        const float32x4_t v0 = vdupq_n_f32(a0), v1 = vdupq_n_f32(a1);
        for (; t + 4 <= n; t += 4) {
            const float32x4_t sv = vld1q_f32(src + t);
            vst1q_f32(d0 + t, vfmaq_f32(vld1q_f32(d0 + t), v0, sv));
            vst1q_f32(d1 + t, vfmaq_f32(vld1q_f32(d1 + t), v1, sv));
        }
        for (; t < n; ++t) {
            const float s = src[t];
            d0[t] += a0 * s;
            d1[t] += a1 * s;
        }
        #else
        HAPLA_OMP_SIMD(omp simd)
        for (int t = 0; t < n; ++t) {
            const float s = src[t];
            d0[t] += a0 * s;
            d1[t] += a1 * s;
        }
        #endif
    }

    static inline HAPLA_ALWAYS_INLINE void hapla_axpy2_q_f32(
            float *__restrict dst, const float *__restrict s0,
            const float *__restrict s1, float a0, float a1, int n) {
        #if HAPLA_NEON
        int t = 0;
        const float32x4_t v0 = vdupq_n_f32(a0), v1 = vdupq_n_f32(a1);
        for (; t + 4 <= n; t += 4) {
            float32x4_t d = vld1q_f32(dst + t);
            d = vfmaq_f32(d, v0, vld1q_f32(s0 + t));
            d = vfmaq_f32(d, v1, vld1q_f32(s1 + t));
            vst1q_f32(dst + t, d);
        }
        for (; t < n; ++t) dst[t] += a0 * s0[t] + a1 * s1[t];
        #else
        HAPLA_OMP_SIMD(omp simd)
        for (int t = 0; t < n; ++t) dst[t] += a0 * s0[t] + a1 * s1[t];
        #endif
    }

    static inline HAPLA_ALWAYS_INLINE void hapla_axpy2_q_f64(
            double *__restrict dst, const double *__restrict s0,
            const double *__restrict s1, double a0, double a1, int n) {
        #if HAPLA_NEON
        int t = 0;
        const float64x2_t v0 = vdupq_n_f64(a0), v1 = vdupq_n_f64(a1);
        for (; t + 2 <= n; t += 2) {
            float64x2_t d = vld1q_f64(dst + t);
            d = vfmaq_f64(d, v0, vld1q_f64(s0 + t));
            d = vfmaq_f64(d, v1, vld1q_f64(s1 + t));
            vst1q_f64(dst + t, d);
        }
        if (t < n) dst[t] += a0 * s0[t] + a1 * s1[t];
        #else
        HAPLA_OMP_SIMD(omp simd)
        for (int t = 0; t < n; ++t) dst[t] += a0 * s0[t] + a1 * s1[t];
        #endif
    }

    static inline void hapla_unpack_sym(const double *hp, double *H, int K) {
        int t = 0;
        for (int k = 0; k < K; ++k) {
            H[k * K + k] = hp[t++];
            for (int l = k + 1; l < K; ++l) {
                const double v = hp[t++];
                H[k * K + l] = v;
                H[l * K + k] = v;
            }
        }
    }

    static inline HAPLA_ALWAYS_INLINE double hapla_dot_f64_base(const double *a, const double *b, int n) {
        #if HAPLA_NEON
        int k = 0;
        float64x2_t acc = vdupq_n_f64(0.0);
        for (; k + 2 <= n; k += 2)
            acc = vfmaq_f64(acc, vld1q_f64(a + k), vld1q_f64(b + k));
        double s = vaddvq_f64(acc);
        if (k < n) s += a[k] * b[k];
        return s;
        #else
        double s = 0.0;
        for (int k = 0; k < n; ++k) s += a[k] * b[k];
        return s;
        #endif
    }

    // Exact K-variable lower-bounded and box-constrained QP solvers (compiled for base, AVX2, AVX-512)
    // Store reciprocal 1/U[j,j] on diagonal so solves and triangular inverse need zero divisions
    // Returns bitmask: bit 0 = KKT reached with active residuals in r[], bit 1 = valid Cholesky in A
    #define HAPLA_DEFINE_SOLVE_P_SET(SFX, FN_ATTR, INL_ATTR, DOT_FN, AXPY1_FN)               \
    INL_ATTR static inline int hapla_chol_upper_##SFX(int n, double *__restrict A, int ld) { \
        for (int j = 0; j < n; ++j) {                                                        \
            double *__restrict uj = A + (ptrdiff_t)j * ld;                                   \
            if (!(uj[j] > 0.0 && isfinite(uj[j]))) return 0;                                 \
            const double il = 1.0 / sqrt(uj[j]);                                             \
            uj[j] = il;                                                                      \
            for (int k = j + 1; k < n; ++k) uj[k] *= il;                                     \
            for (int i = j + 1; i < n; ++i) {                                                \
                double *__restrict ai = A + (ptrdiff_t)i * ld;                               \
                AXPY1_FN(ai + i, uj + i, -uj[i], n - i);                                     \
            }                                                                                \
        }                                                                                    \
        return 1;                                                                            \
    }                                                                                        \
    INL_ATTR static inline void hapla_chol_solve_##SFX(                                      \
            int n, const double *__restrict U, int ld, double *__restrict b) {               \
        for (int i = 0; i < n; ++i) {                                                        \
            const double *__restrict ui = U + (ptrdiff_t)i * ld;                             \
            const double y = (b[i] *= ui[i]);                                                \
            if (i + 1 < n) AXPY1_FN(b + i + 1, ui + i + 1, -y, n - i - 1);                   \
        }                                                                                    \
        for (int i = n - 1; i >= 0; --i) {                                                   \
            const double *__restrict ui = U + (ptrdiff_t)i * ld;                             \
            const double acc = (i + 1 < n) ? DOT_FN(ui + i + 1, b + i + 1, n - i - 1) : 0.0; \
            b[i] = (b[i] - acc) * ui[i];                                                     \
        }                                                                                    \
    }                                                                                        \
    INL_ATTR static inline void hapla_qp_box2_##SFX(                                         \
            int K, const double *__restrict H, const double *__restrict g,                   \
            const double *__restrict lo, const double *__restrict hi, double mtol,           \
            double *__restrict d, int *__restrict state, int *__restrict fr,                 \
            double *__restrict A, double *__restrict b, double *__restrict r) {              \
        for (int i = 0; i < K; ++i) {                                                        \
            state[i] = lo[i] >= -1e-12 ? -1 : (hi[i] <= 1e-12 ? 1 : 0);                      \
        }                                                                                    \
        for (int it = 0; it < 10; ++it) {                                                    \
            int nf = 0;                                                                      \
            for (int i = 0; i < K; ++i) {                                                    \
                if (state[i] == 0) fr[nf++] = i;                                             \
                else d[i] = state[i] < 0 ? lo[i] : hi[i];                                    \
            }                                                                                \
            if (nf == 1) {                                                                   \
                const int i0 = fr[0];                                                        \
                const double *h0 = H + (ptrdiff_t)i0 * K;                                    \
                double s = g[i0];                                                            \
                for (int i = 0; i < K; ++i) if (state[i] != 0) s -= h0[i] * d[i];            \
                d[i0] = s / h0[i0];                                                          \
            } else if (nf == 2) {                                                            \
                const int i0 = fr[0], i1 = fr[1];                                            \
                const double *h0 = H + (ptrdiff_t)i0 * K, *h1 = H + (ptrdiff_t)i1 * K;       \
                double s0 = g[i0], s1 = g[i1];                                               \
                for (int i = 0; i < K; ++i) {                                                \
                    if (state[i] != 0) { s0 -= h0[i] * d[i]; s1 -= h1[i] * d[i]; }           \
                }                                                                            \
                const double h00 = h0[i0], h01 = h0[i1], h11 = h1[i1];                       \
                const double sc = fmax(h00, h11);                                            \
                if (!(sc > 0.0 && isfinite(sc))) goto fallback_box;                          \
                const double isc = 1.0 / sc;                                                 \
                const double a00 = h00 * isc, a01 = h01 * isc, a11 = h11 * isc;              \
                const double det = a00 * a11 - a01 * a01;                                    \
                if (!(det > 0.0)) goto fallback_box;                                         \
                const double idet = 1.0 / det;                                               \
                const double t0 = s0 * isc, t1 = s1 * isc;                                   \
                d[i0] = (a11 * t0 - a01 * t1) * idet;                                        \
                d[i1] = (a00 * t1 - a01 * t0) * idet;                                        \
            } else if (nf > 2) {                                                             \
                if (nf == K) {                                                               \
                    for (int a = 0; a < K; ++a) {                                            \
                        b[a] = g[a];                                                         \
                        const double *ha = H + (ptrdiff_t)a * K;                             \
                        double *aa = A + (ptrdiff_t)a * K;                                   \
                        for (int c = a; c < K; ++c) aa[c] = ha[c];                           \
                    }                                                                        \
                } else {                                                                     \
                    for (int a = 0; a < nf; ++a) {                                           \
                        const int ia = fr[a];                                                \
                        const double *ha = H + (ptrdiff_t)ia * K;                            \
                        double s = g[ia];                                                    \
                        for (int i = 0; i < K; ++i) if (state[i] != 0) s -= ha[i] * d[i];    \
                        b[a] = s;                                                            \
                        double *aa = A + (ptrdiff_t)a * nf;                                  \
                        for (int c = a; c < nf; ++c) aa[c] = ha[fr[c]];                      \
                    }                                                                        \
                }                                                                            \
                if (!hapla_chol_upper_##SFX(nf, A, nf)) goto fallback_box;                   \
                hapla_chol_solve_##SFX(nf, A, nf, b);                                        \
                for (int a = 0; a < nf; ++a) d[fr[a]] = b[a];                                \
            }                                                                                \
            int kkt = 1;                                                                     \
            for (int i = 0; i < K; ++i) {                                                    \
                int ns = 0;                                                                  \
                if (state[i] == 0) {                                                         \
                    if (!isfinite(d[i])) goto fallback_box;                                  \
                    if (d[i] < lo[i] - 1e-13) ns = -1;                                       \
                    else if (d[i] > hi[i] + 1e-13) ns = 1;                                   \
                    if (ns != 0) kkt = 0;                                                    \
                } else {                                                                     \
                    const double mu = DOT_FN(H + (ptrdiff_t)i * K, d, K) - g[i];             \
                    const double viol = state[i] < 0 ? -mu : mu;                             \
                    ns = viol > mtol ? 0 : state[i];                                         \
                    if (ns == 0) kkt = 0;                                                    \
                }                                                                            \
                if (ns != state[i]) state[i] = ns;                                           \
            }                                                                                \
            if (kkt) return;                                                                 \
        }                                                                                    \
    fallback_box:                                                                            \
        for (int i = 0; i < K; ++i) {                                                        \
            state[i] = 0;                                                                    \
            d[i] = 0.0;                                                                      \
            if (lo[i] >= 0.0) { state[i] = -1; d[i] = lo[i]; }                               \
            else if (hi[i] <= 0.0) { state[i] = 1; d[i] = hi[i]; }                           \
        }                                                                                    \
        for (int iter = 0; iter < 10 * K + 20; ++iter) {                                     \
            int nf = 0;                                                                      \
            for (int i = 0; i < K; ++i) if (state[i] == 0) fr[nf++] = i;                     \
            if (nf > 0) {                                                                    \
                for (int a = 0; a < nf; ++a) {                                               \
                    const int ia = fr[a];                                                    \
                    const double *ha = H + (ptrdiff_t)ia * K;                                \
                    double s = g[ia];                                                        \
                    for (int i = 0; i < K; ++i) if (state[i] != 0) s -= ha[i] * d[i];        \
                    b[a] = s;                                                                \
                    for (int c = a; c < nf; ++c) A[a * nf + c] = ha[fr[c]];                  \
                }                                                                            \
                if (hapla_chol_upper_##SFX(nf, A, nf)) {                                     \
                    hapla_chol_solve_##SFX(nf, A, nf, b);                                    \
                } else {                                                                     \
                    for (int a = 0; a < nf; ++a) {                                           \
                        const int ia = fr[a];                                                \
                        const double *ha = H + (ptrdiff_t)ia * K;                            \
                        double s = g[ia];                                                    \
                        for (int i = 0; i < K; ++i) if (state[i] != 0) s -= ha[i] * d[i];    \
                        b[a] = s;                                                            \
                        for (int c = 0; c < nf; ++c) A[a * nf + c] = ha[fr[c]];              \
                    }                                                                        \
                    if (!hapla_solve_lu(nf, A, b)) break;                                    \
                }                                                                            \
                double t = 1.0;                                                              \
                int blk = -1, bside = 0;                                                     \
                for (int a = 0; a < nf; ++a) {                                               \
                    const int i = fr[a];                                                     \
                    const double p = b[a] - d[i];                                            \
                    if (p < 0.0 && d[i] + p < lo[i]) {                                       \
                        const double ti = fmax(0.0, (lo[i] - d[i]) / p);                     \
                        if (ti < t) { t = ti; blk = i; bside = -1; }                         \
                    } else if (p > 0.0 && d[i] + p > hi[i]) {                                \
                        const double ti = fmax(0.0, (hi[i] - d[i]) / p);                     \
                        if (ti < t) { t = ti; blk = i; bside = 1; }                          \
                    }                                                                        \
                }                                                                            \
                for (int a = 0; a < nf; ++a) d[fr[a]] += t * (b[a] - d[fr[a]]);              \
                if (blk >= 0) {                                                              \
                    state[blk] = bside;                                                      \
                    d[blk] = bside < 0 ? lo[blk] : hi[blk];                                  \
                    continue;                                                                \
                }                                                                            \
            }                                                                                \
            for (int i = 0; i < K; ++i) {                                                    \
                r[i] = DOT_FN(H + (ptrdiff_t)i * K, d, K) - g[i];                            \
            }                                                                                \
            int rel = -1;                                                                    \
            double worst = mtol;                                                             \
            for (int i = 0; i < K; ++i) {                                                    \
                if (state[i] == 0) continue;                                                 \
                const double viol = state[i] < 0 ? -r[i] : r[i];                             \
                if (viol > worst) { worst = viol; rel = i; }                                 \
            }                                                                                \
            if (rel < 0) break;                                                              \
            state[rel] = 0;                                                                  \
        }                                                                                    \
    }                                                                                        \
    INL_ATTR static inline int hapla_qp_lb_##SFX(                                            \
            int K, const double *H, const double *g, const double *lo,                       \
            double *d, uint8_t *state, int *fc, int *ac, double *A, double *b, double *r) {  \
        double gmax = 0.0, tr = 0.0;                                                         \
        for (int k = 0; k < K; ++k) {                                                        \
            const double ag = fabs(g[k]);                                                    \
            if (ag > gmax) gmax = ag;                                                        \
            tr += H[k * K + k];                                                              \
        }                                                                                    \
        const double mtol = 1e-11 * (gmax + tr / (double)K + 1.0);                           \
        uint64_t m_prev1 = 0, m_prev2 = 0;                                                   \
        for (int it = 0; it < 10; ++it) {                                                    \
            int nf = 0, na = 0;                                                              \
            uint64_t cur_mask = 0;                                                           \
            for (int k = 0; k < K; ++k) {                                                    \
                if (state[k] == 0) fc[nf++] = k;                                             \
                else {                                                                       \
                    ac[na++] = k;                                                            \
                    d[k] = lo[k];                                                            \
                    if (K <= 64) cur_mask |= ((uint64_t)1 << k);                             \
                }                                                                            \
            }                                                                                \
            if (nf == 1) {                                                                   \
                const int i0 = fc[0];                                                        \
                double s = g[i0];                                                            \
                const double *h0 = H + (ptrdiff_t)i0 * K;                                    \
                for (int j = 0; j < na; ++j) s -= h0[ac[j]] * lo[ac[j]];                     \
                d[i0] = s / h0[i0];                                                          \
            } else if (nf == 2) {                                                            \
                const int i0 = fc[0], i1 = fc[1];                                            \
                const double *h0 = H + (ptrdiff_t)i0 * K, *h1 = H + (ptrdiff_t)i1 * K;       \
                double s0 = g[i0], s1 = g[i1];                                               \
                for (int j = 0; j < na; ++j) {                                               \
                    const int aj = ac[j];                                                    \
                    const double lj = lo[aj];                                                \
                    s0 -= h0[aj] * lj;                                                       \
                    s1 -= h1[aj] * lj;                                                       \
                }                                                                            \
                const double h00 = h0[i0], h01 = h0[i1], h11 = h1[i1];                       \
                const double sc = fmax(h00, h11);                                            \
                if (!(sc > 0.0 && isfinite(sc))) goto fallback_lb;                           \
                const double isc = 1.0 / sc;                                                 \
                const double a00 = h00 * isc, a01 = h01 * isc, a11 = h11 * isc;              \
                const double det = a00 * a11 - a01 * a01;                                    \
                if (!(det > 0.0)) goto fallback_lb;                                          \
                const double idet = 1.0 / det;                                               \
                const double t0 = s0 * isc, t1 = s1 * isc;                                   \
                d[i0] = (a11 * t0 - a01 * t1) * idet;                                        \
                d[i1] = (a00 * t1 - a01 * t0) * idet;                                        \
            } else if (nf > 2) {                                                             \
                if (na == 0) {                                                               \
                    for (int a = 0; a < K; ++a) {                                            \
                        b[a] = g[a];                                                         \
                        const double *ha = H + (ptrdiff_t)a * K;                             \
                        double *aa = A + (ptrdiff_t)a * K;                                   \
                        for (int c = a; c < K; ++c) aa[c] = ha[c];                           \
                    }                                                                        \
                } else {                                                                     \
                    for (int a = 0; a < nf; ++a) {                                           \
                        const int ia = fc[a];                                                \
                        const double *ha = H + (ptrdiff_t)ia * K;                            \
                        double s = g[ia];                                                    \
                        for (int j = 0; j < na; ++j) s -= ha[ac[j]] * lo[ac[j]];             \
                        b[a] = s;                                                            \
                        double *aa = A + (ptrdiff_t)a * nf;                                  \
                        for (int c = a; c < nf; ++c) aa[c] = ha[fc[c]];                      \
                    }                                                                        \
                }                                                                            \
                if (!hapla_chol_upper_##SFX(nf, A, nf)) goto fallback_lb;                    \
                hapla_chol_solve_##SFX(nf, A, nf, b);                                        \
                for (int a = 0; a < nf; ++a) d[fc[a]] = b[a];                                \
            }                                                                                \
            int kkt = 1;                                                                     \
            uint64_t next_mask = 0;                                                          \
            for (int k = 0; k < K; ++k) {                                                    \
                uint8_t ns = state[k];                                                       \
                if (state[k] == 0) {                                                         \
                    if (!isfinite(d[k])) goto fallback_lb;                                   \
                    if (d[k] < lo[k] - 1e-13) { ns = 1; kkt = 0; }                           \
                } else {                                                                     \
                    const double rk = DOT_FN(H + (ptrdiff_t)k * K, d, K) - g[k];             \
                    r[k] = rk;                                                               \
                    if (rk < -mtol) { ns = 0; kkt = 0; }                                     \
                }                                                                            \
                if (ns != state[k]) state[k] = ns;                                           \
                if (K <= 64 && ns) next_mask |= ((uint64_t)1 << k);                          \
            }                                                                                \
            if (kkt) return 1 | (nf > 2 ? 2 : 0);                                            \
            if (K <= 64 && ((it >= 1 && next_mask == m_prev1)                                \
                    || (it >= 2 && next_mask == m_prev2))) goto fallback_lb;                 \
            m_prev2 = m_prev1;                                                               \
            m_prev1 = cur_mask;                                                              \
        }                                                                                    \
    fallback_lb:                                                                             \
        for (int k = 0; k < K; ++k) {                                                        \
            d[k] = lo[k] > 0.0 ? lo[k] : 0.0;                                                \
            state[k] = (d[k] <= lo[k] + 1e-15) ? 1 : 0;                                      \
        }                                                                                    \
        for (int iter = 0; iter < 10 * K + 20; ++iter) {                                     \
            int nf = 0, na = 0;                                                              \
            for (int k = 0; k < K; ++k) {                                                    \
                if (state[k] == 0) fc[nf++] = k;                                             \
                else ac[na++] = k;                                                           \
            }                                                                                \
            if (nf > 0) {                                                                    \
                for (int a = 0; a < nf; ++a) {                                               \
                    const int ia = fc[a];                                                    \
                    const double *ha = H + (ptrdiff_t)ia * K;                                \
                    double s = g[ia];                                                        \
                    for (int j = 0; j < na; ++j) s -= ha[ac[j]] * d[ac[j]];                  \
                    b[a] = s;                                                                \
                    for (int c = a; c < nf; ++c) A[a * nf + c] = ha[fc[c]];                  \
                }                                                                            \
                if (hapla_chol_upper_##SFX(nf, A, nf)) {                                     \
                    hapla_chol_solve_##SFX(nf, A, nf, b);                                    \
                } else {                                                                     \
                    for (int a = 0; a < nf; ++a) {                                           \
                        const int ia = fc[a];                                                \
                        const double *ha = H + (ptrdiff_t)ia * K;                            \
                        double s = g[ia];                                                    \
                        for (int j = 0; j < na; ++j) s -= ha[ac[j]] * d[ac[j]];              \
                        b[a] = s;                                                            \
                        for (int c = 0; c < nf; ++c) A[a * nf + c] = ha[fc[c]];              \
                    }                                                                        \
                    if (!hapla_solve_lu(nf, A, b)) break;                                    \
                }                                                                            \
                double t = 1.0;                                                              \
                int blk = -1;                                                                \
                for (int a = 0; a < nf; ++a) {                                               \
                    const int k = fc[a];                                                     \
                    const double p = b[a] - d[k];                                            \
                    if (p < 0.0 && d[k] + p < lo[k]) {                                       \
                        const double ti = fmax(0.0, (lo[k] - d[k]) / p);                     \
                        if (ti < t) { t = ti; blk = k; }                                     \
                    }                                                                        \
                }                                                                            \
                for (int a = 0; a < nf; ++a) d[fc[a]] += t * (b[a] - d[fc[a]]);              \
                if (blk >= 0) {                                                              \
                    state[blk] = 1;                                                          \
                    d[blk] = lo[blk];                                                        \
                    continue;                                                                \
                }                                                                            \
            }                                                                                \
            for (int k = 0; k < K; ++k) {                                                    \
                r[k] = DOT_FN(H + (ptrdiff_t)k * K, d, K) - g[k];                            \
            }                                                                                \
            int rel = -1;                                                                    \
            double worst = mtol;                                                             \
            for (int k = 0; k < K; ++k) {                                                    \
                if (state[k] != 0 && -r[k] > worst) { worst = -r[k]; rel = k; }              \
            }                                                                                \
            if (rel < 0) break;                                                              \
            state[rel] = 0;                                                                  \
        }                                                                                    \
        return 0;                                                                            \
    }                                                                                        \
    INL_ATTR static inline void hapla_update_cluster_cache_##SFX(                            \
            int c, int K, int kp, const int *row_off,                                        \
            const double *Hmat, const double *g_c, const double *lo_c,                       \
            const double *dc, const double *nu, int have_chol, const uint8_t *st,            \
            uint8_t *valid, double *M_cache, double *u0_cache,                               \
            double *S, int *fc, int *ac, double *A, double *R, double *rhs) {                \
        double *Mc = M_cache + (ptrdiff_t)c * kp;                                            \
        double *u0 = u0_cache + (ptrdiff_t)c * K;                                            \
        if (valid[c]) {                                                                      \
            int t = 0;                                                                       \
            for (int i = 0; i < K; ++i) {                                                    \
                S[i * K + i] -= Mc[t++];                                                     \
                for (int j = i + 1; j < K; ++j) {                                            \
                    const double v = Mc[t++];                                                \
                    S[i * K + j] -= v;                                                       \
                    S[j * K + i] -= v;                                                       \
                }                                                                            \
            }                                                                                \
        }                                                                                    \
        memset(Mc, 0, (size_t)kp * sizeof(double));                                          \
        int nf = 0, na = 0;                                                                  \
        for (int k = 0; k < K; ++k) {                                                        \
            if (st[k] == 0) { fc[nf++] = k; u0[k] = lo_c[k]; }                               \
            else { ac[na++] = k; u0[k] = lo_c[k]; }                                          \
        }                                                                                    \
        int ok = 1;                                                                          \
        if (nf == 1) {                                                                       \
            const int i0 = fc[0];                                                            \
            const double *h0 = Hmat + (ptrdiff_t)i0 * K;                                     \
            double s = g_c[i0];                                                              \
            for (int j = 0; j < na; ++j) s -= h0[ac[j]] * lo_c[ac[j]];                       \
            const double inv = 1.0 / h0[i0];                                                 \
            u0[i0] = s * inv;                                                                \
            Mc[row_off[i0] + i0] = inv;                                                      \
            S[i0 * K + i0] += inv;                                                           \
        } else if (nf == 2) {                                                                \
            const int i0 = fc[0], i1 = fc[1];                                                \
            const double *h0 = Hmat + (ptrdiff_t)i0 * K, *h1 = Hmat + (ptrdiff_t)i1 * K;     \
            double s0 = g_c[i0], s1 = g_c[i1];                                               \
            for (int j = 0; j < na; ++j) {                                                   \
                const int aj = ac[j];                                                        \
                const double lj = lo_c[aj];                                                  \
                s0 -= h0[aj] * lj;                                                           \
                s1 -= h1[aj] * lj;                                                           \
            }                                                                                \
            double h00 = h0[i0], h11 = h1[i1];                                               \
            const double h01 = h0[i1];                                                       \
            const double sc = fmax(h00, h11);                                                \
            if (sc > 0.0 && isfinite(sc)) {                                                  \
                const double isc = 1.0 / sc;                                                 \
                double a00 = h00 * isc, a11 = h11 * isc;                                     \
                const double a01 = h01 * isc;                                                \
                double det = a00 * a11 - a01 * a01;                                          \
                if (!(det > 1e-30 * a00 * a11)) {                                            \
                    const double bump = 1e-6 * (a00 + a11) + 1e-12;                          \
                    a00 += bump; a11 += bump;                                                \
                    det = a00 * a11 - a01 * a01;                                             \
                }                                                                            \
                const double idet = 1.0 / det;                                               \
                const double m00 = (a11 * idet) * isc;                                       \
                const double m01 = (-a01 * idet) * isc;                                      \
                const double m11 = (a00 * idet) * isc;                                       \
                const double t0 = s0 * isc, t1 = s1 * isc;                                   \
                u0[i0] = (a11 * t0 - a01 * t1) * idet;                                       \
                u0[i1] = (a00 * t1 - a01 * t0) * idet;                                       \
                Mc[row_off[i0] + i0] = m00;                                                  \
                Mc[row_off[i0] + i1] = m01;                                                  \
                Mc[row_off[i1] + i1] = m11;                                                  \
                S[i0 * K + i0] += m00; S[i0 * K + i1] += m01;                                \
                S[i1 * K + i0] += m01; S[i1 * K + i1] += m11;                                \
            } else {                                                                         \
                ok = 0;                                                                      \
            }                                                                                \
        } else if (nf > 2) {                                                                 \
            int use_dc = have_chol != 0;                                                     \
            int ok_chol = (have_chol & 1) != 0;                                              \
            if (!ok_chol) {                                                                  \
                double dmax = 0.0;                                                           \
                if (na == 0) {                                                               \
                    for (int a = 0; a < K; ++a) {                                            \
                        const double *ha = Hmat + (ptrdiff_t)a * K;                          \
                        if (!use_dc) rhs[a] = g_c[a];                                        \
                        if (ha[a] > dmax) dmax = ha[a];                                      \
                        double *aa = A + (ptrdiff_t)a * K;                                   \
                        for (int col = a; col < K; ++col) aa[col] = ha[col];                 \
                    }                                                                        \
                } else {                                                                     \
                    for (int a = 0; a < nf; ++a) {                                           \
                        const int ia = fc[a];                                                \
                        const double *ha = Hmat + (ptrdiff_t)ia * K;                         \
                        if (!use_dc) {                                                       \
                            double s = g_c[ia];                                              \
                            for (int j = 0; j < na; ++j) s -= ha[ac[j]] * lo_c[ac[j]];       \
                            rhs[a] = s;                                                      \
                        }                                                                    \
                        if (ha[ia] > dmax) dmax = ha[ia];                                    \
                        double *aa = A + (ptrdiff_t)a * nf;                                  \
                        for (int col = a; col < nf; ++col) aa[col] = ha[fc[col]];            \
                    }                                                                        \
                }                                                                            \
                ok_chol = hapla_chol_upper_##SFX(nf, A, nf);                                 \
                if (!ok_chol) {                                                              \
                    if (use_dc) {                                                            \
                        for (int a = 0; a < nf; ++a) {                                       \
                            const int ia = fc[a];                                            \
                            const double *ha = Hmat + (ptrdiff_t)ia * K;                     \
                            double s = g_c[ia];                                              \
                            for (int j = 0; j < na; ++j) s -= ha[ac[j]] * lo_c[ac[j]];       \
                            rhs[a] = s;                                                      \
                        }                                                                    \
                        use_dc = 0;                                                          \
                    }                                                                        \
                    double bump = 1e-6 * dmax + 1e-12;                                       \
                    for (int tries = 0; tries < 5 && !ok_chol; ++tries) {                    \
                        for (int a = 0; a < nf; ++a) {                                       \
                            const double *ha = Hmat + (ptrdiff_t)fc[a] * K;                  \
                            for (int col = a; col < nf; ++col) A[a * nf + col] = ha[fc[col]]; \
                            A[a * nf + a] += bump;                                           \
                        }                                                                    \
                        ok_chol = hapla_chol_upper_##SFX(nf, A, nf);                         \
                        bump *= 100.0;                                                       \
                    }                                                                        \
                }                                                                            \
                if (ok_chol && !use_dc) {                                                    \
                    hapla_chol_solve_##SFX(nf, A, nf, rhs);                                  \
                    for (int a = 0; a < nf; ++a) u0[fc[a]] = rhs[a];                         \
                }                                                                            \
            }                                                                                \
            if (ok_chol) {                                                                   \
                for (int i = nf - 1; i >= 0; --i) {                                          \
                    const double rii = A[i * nf + i];                                        \
                    double *__restrict ri = R + (ptrdiff_t)i * nf;                           \
                    ri[i] = rii;                                                             \
                    for (int j = i + 1; j < nf; ++j) ri[j] = 0.0;                            \
                    for (int m = i + 1; m < nf; ++m) {                                       \
                        const double coef = -rii * A[i * nf + m];                            \
                        const double *__restrict rm = R + (ptrdiff_t)m * nf;                 \
                        AXPY1_FN(ri + m, rm + m, coef, nf - m);                              \
                    }                                                                        \
                }                                                                            \
                if (use_dc) {                                                                \
                    for (int i = 0; i < nf; ++i) u0[fc[i]] = dc[fc[i]];                      \
                    for (int i = 0; i < nf; ++i) {                                           \
                        const int fi = fc[i];                                                \
                        const double *ri = R + (ptrdiff_t)i * nf;                            \
                        const double d0 = DOT_FN(ri + i, ri + i, nf - i);                    \
                        Mc[row_off[fi] + fi] = d0;                                           \
                        S[fi * K + fi] += d0;                                                \
                        u0[fi] += d0 * nu[fi];                                               \
                        for (int j = i + 1; j < nf; ++j) {                                   \
                            const int fj = fc[j];                                            \
                            const double *rj = R + (ptrdiff_t)j * nf;                        \
                            const double s = DOT_FN(ri + j, rj + j, nf - j);                 \
                            Mc[row_off[fi] + fj] = s;                                        \
                            S[fi * K + fj] += s;                                             \
                            S[fj * K + fi] += s;                                             \
                            u0[fi] += s * nu[fj];                                            \
                            u0[fj] += s * nu[fi];                                            \
                        }                                                                    \
                    }                                                                        \
                } else {                                                                     \
                    for (int i = 0; i < nf; ++i) {                                           \
                        const int fi = fc[i];                                                \
                        const double *ri = R + (ptrdiff_t)i * nf;                            \
                        for (int j = i; j < nf; ++j) {                                       \
                            const int fj = fc[j];                                            \
                            const double *rj = R + (ptrdiff_t)j * nf;                        \
                            const double s = DOT_FN(ri + j, rj + j, nf - j);                 \
                            Mc[row_off[fi] + fj] = s;                                        \
                            S[fi * K + fj] += s;                                             \
                            if (j > i) S[fj * K + fi] += s;                                  \
                        }                                                                    \
                    }                                                                        \
                }                                                                            \
            } else {                                                                         \
                ok = 0;                                                                      \
            }                                                                                \
        }                                                                                    \
        valid[c] = (uint8_t)ok;                                                              \
    }                                                                                        \
    INL_ATTR static inline void hapla_commit_missed_##SFX(                                   \
            int C, int K, int kp, const int *row_off,                                        \
            const double *H_w, const double *g_w, const double *lo,                          \
            const double *d_all, const double *nu,                                           \
            const uint8_t *st_try, const uint8_t *miss_flag,                                 \
            uint8_t *state, uint8_t *valid,                                                  \
            double *M_cache, double *u0_cache, double *S,                                    \
            int *fc, int *ac, double *Hmat, double *A, double *R, double *rhs) {             \
        for (int c = 0; c < C; ++c) {                                                        \
            const uint8_t mf = miss_flag[c];                                                 \
            if (!mf) continue;                                                               \
            const double *Hc = H_w + (ptrdiff_t)c * kp;                                      \
            const double *g_c = g_w + (ptrdiff_t)c * K;                                      \
            const double *lo_c = lo + (ptrdiff_t)c * K;                                      \
            const double *dc = d_all + (ptrdiff_t)c * K;                                     \
            uint8_t *st = state + (ptrdiff_t)c * K;                                          \
            const uint8_t *stn = st_try + (ptrdiff_t)c * K;                                  \
            for (int k = 0; k < K; ++k) st[k] = stn[k];                                      \
            hapla_unpack_sym(Hc, Hmat, K);                                                   \
            hapla_update_cluster_cache_##SFX(                                                \
                c, K, kp, row_off, Hmat, g_c, lo_c, dc, nu, mf == 2 ? 2 : 0, st, valid,      \
                M_cache, u0_cache, S, fc, ac, A, R, rhs                                      \
            );                                                                               \
        }                                                                                    \
    }                                                                                        \
    INL_ATTR static inline double hapla_eval_dual_P_##SFX(                                   \
            int C, int K, int kp, const int *row_off,                                        \
            const double *H_w, const double *g_w, const double *lo,                          \
            const uint8_t *active_c, double ridge, const double *nu,                         \
            int commit, uint8_t *state, uint8_t *valid,                                      \
            double *M_cache, double *u0_cache, double *d_all,                                \
            double *S, double *res, int *n_miss_out,                                         \
            uint8_t *st_try, uint8_t *miss_flag,                                             \
            int *fc, int *ac, double *Hmat, double *A, double *R,                            \
            double *gc, double *dc, double *rc, double *rhs, uint8_t *st_tmp) {              \
        double val = 0.0;                                                                    \
        int n_miss = 0;                                                                      \
        for (int k = 0; k < K; ++k) res[k] = 0.0;                                            \
        for (int c = 0; c < C; ++c) {                                                        \
            const double *lo_c = lo + (ptrdiff_t)c * K;                                      \
            double *d_out = d_all + (ptrdiff_t)c * K;                                        \
            if (!active_c[c]) {                                                              \
                if (!commit && miss_flag != NULL) miss_flag[c] = 0;                          \
                if (commit && !valid[c]) {                                                   \
                    double *u0 = u0_cache + (ptrdiff_t)c * K;                                \
                    memset(M_cache + (ptrdiff_t)c * kp, 0, (size_t)kp * sizeof(double));     \
                    for (int k = 0; k < K; ++k) {                                            \
                        u0[k] = lo_c[k];                                                     \
                        state[c * K + k] = 1;                                                \
                    }                                                                        \
                    valid[c] = 1;                                                            \
                }                                                                            \
                for (int k = 0; k < K; ++k) {                                                \
                    const double lk = lo_c[k];                                               \
                    d_out[k] = lk;                                                           \
                    res[k] += lk;                                                            \
                    val += 0.5 * ridge * lk * lk + nu[k] * lk;                               \
                }                                                                            \
                continue;                                                                    \
            }                                                                                \
            const double *Hc = H_w + (ptrdiff_t)c * kp;                                      \
            const double *g_c = g_w + (ptrdiff_t)c * K;                                      \
            uint8_t *st = state + (ptrdiff_t)c * K;                                          \
            double gmax = 0.0, tr = 0.0;                                                     \
            for (int k = 0; k < K; ++k) {                                                    \
                gc[k] = g_c[k] - nu[k];                                                      \
                const double ag = fabs(gc[k]);                                               \
                if (ag > gmax) gmax = ag;                                                    \
                tr += Hc[row_off[k] + k];                                                    \
            }                                                                                \
            if (valid[c]) {                                                                  \
                const double *Mc = M_cache + (ptrdiff_t)c * kp;                              \
                const double *u0 = u0_cache + (ptrdiff_t)c * K;                              \
                int nf = 0, na = 0;                                                          \
                for (int k = 0; k < K; ++k) {                                                \
                    if (st[k] == 0) {                                                        \
                        fc[nf++] = k;                                                        \
                        dc[k] = u0[k] - Mc[row_off[k] + k] * nu[k];                          \
                    } else {                                                                 \
                        ac[na++] = k;                                                        \
                        dc[k] = lo_c[k];                                                     \
                    }                                                                        \
                }                                                                            \
                if (na == 0) {                                                               \
                    for (int i = 0; i < K; ++i) {                                            \
                        const double *mi = Mc + row_off[i];                                  \
                        const double ni = nu[i];                                             \
                        double si = dc[i];                                                   \
                        for (int j = i + 1; j < K; ++j) {                                    \
                            const double mij = mi[j];                                        \
                            si -= mij * nu[j];                                               \
                            dc[j] -= mij * ni;                                               \
                        }                                                                    \
                        dc[i] = si;                                                          \
                    }                                                                        \
                } else {                                                                     \
                    for (int a = 0; a < nf; ++a) {                                           \
                        const int i = fc[a];                                                 \
                        const double *mi = Mc + row_off[i];                                  \
                        const double ni = nu[i];                                             \
                        double si = dc[i];                                                   \
                        for (int col = a + 1; col < nf; ++col) {                             \
                            const int j = fc[col];                                           \
                            const double mij = mi[j];                                        \
                            si -= mij * nu[j];                                               \
                            dc[j] -= mij * ni;                                               \
                        }                                                                    \
                        dc[i] = si;                                                          \
                    }                                                                        \
                }                                                                            \
                int ok = 1;                                                                  \
                for (int a = 0; a < nf; ++a) {                                               \
                    const int i = fc[a];                                                     \
                    if (dc[i] < lo_c[i] - 1e-13) { ok = 0; break; }                          \
                }                                                                            \
                if (ok && na > 0) {                                                          \
                    const double mtol = 1e-11 * (gmax + tr / (double)K + 1.0);               \
                    for (int a = 0; a < na; ++a) {                                           \
                        const int i = ac[a];                                                 \
                        double s = -gc[i] + DOT_FN(Hc + row_off[i] + i, dc + i, K - i);      \
                        for (int j = 0; j < i; ++j) s += Hc[row_off[j] + i] * dc[j];         \
                        rc[i] = s;                                                           \
                        if (s < -mtol) { ok = 0; break; }                                    \
                    }                                                                        \
                }                                                                            \
                if (ok) {                                                                    \
                    if (!commit && miss_flag != NULL) miss_flag[c] = 0;                      \
                    double vc = 0.0;                                                         \
                    for (int a = 0; a < na; ++a) vc += lo_c[ac[a]] * rc[ac[a]];              \
                    for (int k = 0; k < K; ++k) {                                            \
                        d_out[k] = dc[k];                                                    \
                        res[k] += dc[k];                                                     \
                        vc -= gc[k] * dc[k];                                                 \
                    }                                                                        \
                    val += 0.5 * vc;                                                         \
                    continue;                                                                \
                }                                                                            \
            }                                                                                \
            ++n_miss;                                                                        \
            hapla_unpack_sym(Hc, Hmat, K);                                                   \
            for (int k = 0; k < K; ++k) st_tmp[k] = st[k];                                   \
            const int qpst = hapla_qp_lb_##SFX(                                              \
                K, Hmat, gc, lo_c, dc, st_tmp, fc, ac, A, rhs, rc);                          \
            if (commit) {                                                                    \
                for (int k = 0; k < K; ++k) st[k] = st_tmp[k];                               \
                hapla_update_cluster_cache_##SFX(                                            \
                    c, K, kp, row_off, Hmat, g_c, lo_c, dc, nu, (qpst & 2) ? 1 : 0, st,      \
                    valid, M_cache, u0_cache, S, fc, ac, A, R, rhs                           \
                );                                                                           \
            } else if (miss_flag != NULL) {                                                  \
                miss_flag[c] = (qpst & 1) ? 2 : 1;                                           \
                uint8_t *stn = st_try + (ptrdiff_t)c * K;                                    \
                for (int k = 0; k < K; ++k) stn[k] = st_tmp[k];                              \
            }                                                                                \
            if (qpst & 1) {                                                                  \
                double vc = 0.0;                                                             \
                for (int k = 0; k < K; ++k) {                                                \
                    if (st_tmp[k]) vc += lo_c[k] * rc[k];                                    \
                    vc -= gc[k] * dc[k];                                                     \
                    d_out[k] = dc[k];                                                        \
                    res[k] += dc[k];                                                         \
                }                                                                            \
                val += 0.5 * vc;                                                             \
            } else {                                                                         \
                double vc = 0.0;                                                             \
                for (int k = 0; k < K; ++k) {                                                \
                    const double hk = DOT_FN(Hmat + (ptrdiff_t)k * K, dc, K);                \
                    vc += dc[k] * (0.5 * hk - gc[k]);                                        \
                    d_out[k] = dc[k];                                                        \
                    res[k] += dc[k];                                                         \
                }                                                                            \
                val += vc;                                                                   \
            }                                                                                \
        }                                                                                    \
        *n_miss_out = n_miss;                                                                \
        return val;                                                                          \
    }                                                                                        \
    FN_ATTR static void hapla_solve_P_window_##SFX(                                          \
            int C, int K, const double *P_w, double *out,                                    \
            double *H_w, double *g_w, const int *obs_c, int f32h,                            \
            double *ws, int *ws_i, uint8_t *ws_u8) {                                         \
        const double PRO_LO = 1e-5;                                                          \
        if (C <= 0) return;                                                                  \
        if (C == 1) {                                                                        \
            for (int k = 0; k < K; ++k) out[k] = 1.0;                                        \
            return;                                                                          \
        }                                                                                    \
        const ptrdiff_t kp = (ptrdiff_t)K * (K + 1) / 2;                                     \
        int *row_off = ws_i + C;                                                             \
        int *fc = row_off + K;                                                               \
        int *ac = fc + K;                                                                    \
        int *qp_st = ac + K;                                                                 \
        row_off[0] = 0;                                                                      \
        for (int r = 1; r < K; ++r) row_off[r] = row_off[r - 1] + (K - r);                   \
        uint8_t *state = ws_u8;                                                              \
        uint8_t *st_try = state + (ptrdiff_t)C * K;                                          \
        uint8_t *st_tmp = st_try + (ptrdiff_t)C * K;                                         \
        uint8_t *valid = st_tmp + K;                                                         \
        uint8_t *active_c = valid + C;                                                       \
        uint8_t *miss_flag = active_c + C;                                                   \
        uint8_t *proj_act = miss_flag + C;                                                    \
        int n_active = 0, last_active = -1;                                                  \
        for (int c = 0; c < C; ++c) {                                                        \
            const int act = obs_c[c] > 0;                                                    \
            active_c[c] = (uint8_t)act;                                                      \
            if (act) { ++n_active; last_active = c; }                                        \
        }                                                                                    \
        if (n_active == 0) {                                                                 \
            if (out != P_w) memcpy(out, P_w, (size_t)C * (size_t)K * sizeof(double));        \
            return;                                                                          \
        }                                                                                    \
        if (n_active == 1) {                                                                 \
            const double hi = 1.0 - (double)(C - 1) * PRO_LO;                                \
            for (int c = 0; c < C; ++c) {                                                    \
                const double v = (c == last_active) ? hi : PRO_LO;                           \
                for (int k = 0; k < K; ++k) out[c * K + k] = v;                              \
            }                                                                                \
            return;                                                                          \
        }                                                                                    \
        double *M_cache = ws + (ptrdiff_t)C * (K + kp);                                      \
        double *u0_cache = M_cache + (ptrdiff_t)C * kp;                                      \
        double *d_all = u0_cache + (ptrdiff_t)C * K;                                         \
        double *lo = d_all + (ptrdiff_t)C * K;                                               \
        double *S = lo + (ptrdiff_t)C * K;                                                   \
        double *S_reg = S + (ptrdiff_t)K * K;                                                \
        double *Hmat = S_reg + (ptrdiff_t)K * K;                                             \
        double *A = Hmat + (ptrdiff_t)K * K;                                                 \
        double *R = A + (ptrdiff_t)(K + 1) * (K + 1);                                        \
        double *nu = R + (ptrdiff_t)K * K;                                                   \
        double *nu_try = nu + K;                                                             \
        double *dnu = nu_try + K;                                                            \
        double *res = dnu + K;                                                               \
        double *res_try = res + K;                                                           \
        double *gc = res_try + K;                                                            \
        double *dc = gc + K;                                                                 \
        double *rc = dc + K;                                                                 \
        double *rhs = rc + K;                                                                \
        double *hi0 = rhs + K + 1;                                                           \
        double *gs_a = hi0 + K;                                                              \
        double *gs_g = gs_a + C;                                                             \
        double *gs_lo = gs_g + C;                                                            \
        double *gs_d = gs_lo + C;                                                            \
        const int is_f32 = (f32h & 1) != 0;                                                  \
        const int folded_c2 = (f32h & 2) != 0;                                               \
        double tr_sum = 0.0, dmax = 0.0;                                                     \
        if (C == 2 && folded_c2) {                                                           \
            for (int k = 0; k < K; ++k) tr_sum += H_w[row_off[k] + k];                       \
            if (is_f32) {                                                                    \
                for (int k = 0; k < 2 * K; ++k) {                                            \
                    if (H_w[kp + k] > dmax) dmax = H_w[kp + k];                              \
                }                                                                            \
            }                                                                                \
            const double tau = tr_sum / (double)(2 * K);                                     \
            const double ridge = (is_f32 ? 1e-5 * dmax : 1e-8 * tau) + 1e-12;                \
            hapla_unpack_sym(H_w, Hmat, K);                                                  \
            double gmax = 0.0;                                                               \
            for (int k = 0; k < K; ++k) {                                                    \
                Hmat[k * K + k] += 2.0 * ridge;                                              \
                gc[k] = g_w[k];                                                              \
                if (fabs(gc[k]) > gmax) gmax = fabs(gc[k]);                                  \
                lo[k] = PRO_LO - P_w[k];                                                     \
                hi0[k] = (1.0 - PRO_LO) - P_w[k];                                            \
            }                                                                                \
            const double mtol = 1e-11 * (gmax + tau) + 1e-12;                                \
            hapla_qp_box2_##SFX(K, Hmat, gc, lo, hi0, mtol, dc, qp_st, fc, A, rhs, rc);      \
            for (int k = 0; k < K; ++k) {                                                    \
                double p0 = isfinite(dc[k]) ? (P_w[k] + dc[k]) : P_w[k];                     \
                if (!(p0 >= PRO_LO)) p0 = PRO_LO;                                            \
                if (p0 > 1.0 - PRO_LO) p0 = 1.0 - PRO_LO;                                    \
                out[k] = p0;                                                                 \
                out[K + k] = 1.0 - p0;                                                       \
            }                                                                                \
            return;                                                                          \
        }                                                                                    \
        for (int c = 0; c < C; ++c) {                                                        \
            if (!active_c[c]) continue;                                                      \
            const double *Hc = H_w + (ptrdiff_t)c * kp;                                      \
            for (int k = 0; k < K; ++k) {                                                    \
                const double dkk = Hc[row_off[k] + k];                                       \
                tr_sum += dkk;                                                               \
                if (dkk > dmax) dmax = dkk;                                                  \
            }                                                                                \
        }                                                                                    \
        const double tau = tr_sum / (double)(n_active * K);                                  \
        const double ridge = (is_f32 ? 1e-5 * dmax : 1e-8 * tau) + 1e-12;                      \
        if (C == 2) {                                                                        \
            for (int t = 0; t < kp; ++t) H_w[t] += H_w[kp + t];                              \
            hapla_unpack_sym(H_w, Hmat, K);                                                  \
            double gmax = 0.0;                                                               \
            for (int k = 0; k < K; ++k) {                                                    \
                Hmat[k * K + k] += 2.0 * ridge;                                              \
                gc[k] = g_w[k] - g_w[K + k];                                                 \
                if (fabs(gc[k]) > gmax) gmax = fabs(gc[k]);                                  \
                lo[k] = PRO_LO - P_w[k];                                                     \
                hi0[k] = (1.0 - PRO_LO) - P_w[k];                                            \
            }                                                                                \
            const double mtol = 1e-11 * (gmax + tau) + 1e-12;                                \
            hapla_qp_box2_##SFX(K, Hmat, gc, lo, hi0, mtol, dc, qp_st, fc, A, rhs, rc);      \
            for (int k = 0; k < K; ++k) {                                                    \
                double p0 = isfinite(dc[k]) ? (P_w[k] + dc[k]) : P_w[k];                     \
                if (!(p0 >= PRO_LO)) p0 = PRO_LO;                                            \
                if (p0 > 1.0 - PRO_LO) p0 = 1.0 - PRO_LO;                                    \
                out[k] = p0;                                                                 \
                out[K + k] = 1.0 - p0;                                                       \
            }                                                                                \
            return;                                                                          \
        }                                                                                    \
        for (int c = 0; c < C; ++c) {                                                        \
            valid[c] = 0;                                                                    \
            if (active_c[c]) {                                                               \
                double *Hc = H_w + (ptrdiff_t)c * kp;                                        \
                for (int k = 0; k < K; ++k) Hc[row_off[k] + k] += ridge;                     \
            }                                                                                \
            for (int k = 0; k < K; ++k) {                                                    \
                const double pv = P_w[c * K + k];                                            \
                lo[c * K + k] = PRO_LO - pv;                                                 \
                state[c * K + k] = (!active_c[c] || pv <= PRO_LO + 1e-12) ? 1 : 0;           \
            }                                                                                \
        }                                                                                    \
        for (int k = 0; k < K; ++k) {                                                        \
            double s = 0.0, sf = 0.0, num = 0.0, den = 0.0, lo_sum = 0.0;                    \
            for (int c = 0; c < C; ++c) {                                                    \
                s += P_w[c * K + k] * g_w[c * K + k];                                        \
                if (active_c[c]) {                                                           \
                    const double ih = 1.0 / H_w[(ptrdiff_t)c * kp + row_off[k] + k];         \
                    sf += ih;                                                                \
                    if (state[c * K + k] == 0) {                                             \
                        num += g_w[c * K + k] * ih;                                          \
                        den += ih;                                                           \
                    } else {                                                                 \
                        lo_sum += lo[c * K + k];                                             \
                    }                                                                        \
                } else {                                                                     \
                    lo_sum += lo[c * K + k];                                                 \
                }                                                                            \
            }                                                                                \
            const double nu_d = den > 0.0 ? (num + lo_sum) / den : s;                        \
            nu[k] = isfinite(nu_d) ? nu_d : s;                                               \
            hi0[k] = sf > 0.0 ? sf : 1e-12;                                                  \
        }                                                                                    \
        memset(S, 0, (size_t)K * (size_t)K * sizeof(double));                                \
        int n_miss = 0;                                                                      \
        double val = hapla_eval_dual_P_##SFX(                                                \
            C, K, kp, row_off, H_w, g_w, lo, active_c, ridge, nu, 1,                         \
            state, valid, M_cache, u0_cache, d_all, S, res, &n_miss, NULL, NULL,             \
            fc, ac, Hmat, A, R, gc, dc, rc, rhs, st_tmp                                      \
        );                                                                                   \
        double res_max = 0.0;                                                                \
        for (int k = 0; k < K; ++k) {                                                        \
            const double ar = fabs(res[k]);                                                  \
            if (!isfinite(ar)) { res_max = INFINITY; break; }                                \
            if (ar > res_max) res_max = ar;                                                  \
        }                                                                                    \
        if (!isfinite(val)) res_max = INFINITY;                                              \
        for (int it = 0; it < 25; ++it) {                                                    \
            if (!isfinite(res_max) || res_max <= 1e-11) break;                               \
            double s_scale = 1e-12;                                                          \
            for (int k = 0; k < K; ++k) {                                                    \
                if (S[k * K + k] > s_scale) s_scale = S[k * K + k];                          \
            }                                                                                \
            for (int i = 0; i < K; ++i) {                                                    \
                for (int j = i; j < K; ++j) {                                                \
                    const double v = 0.5 * (S[i * K + j] + S[j * K + i]);                    \
                    S_reg[i * K + j] = v;                                                    \
                    S_reg[j * K + i] = v;                                                    \
                }                                                                            \
                const double reg = fmax(                                                     \
                    1e-13 * s_scale, S[i * K + i] < 1e-12 * hi0[i] ? hi0[i] : 0.0);          \
                S_reg[i * K + i] += reg;                                                     \
                dnu[i] = res[i];                                                             \
            }                                                                                \
            if (hapla_chol_upper_##SFX(K, S_reg, K)) {                                       \
                hapla_chol_solve_##SFX(K, S_reg, K, dnu);                                    \
            } else {                                                                         \
                for (int i = 0; i < K; ++i) {                                                \
                    for (int j = 0; j < K; ++j) S_reg[i * K + j] = S[i * K + j];             \
                    const double reg = fmax(                                                 \
                        1e-13 * s_scale, S[i * K + i] < 1e-12 * hi0[i] ? hi0[i] : 0.0);      \
                    S_reg[i * K + i] += reg;                                                 \
                    dnu[i] = res[i];                                                         \
                }                                                                            \
                if (!hapla_solve_lu(K, S_reg, dnu)) break;                                   \
            }                                                                                \
            double slope = 0.0;                                                              \
            for (int k = 0; k < K; ++k) slope += res[k] * dnu[k];                            \
            if (!(slope > 0.0) || !isfinite(slope)) break;                                   \
            for (int k = 0; k < K; ++k) nu_try[k] = nu[k] + dnu[k];                          \
            int miss1 = 0;                                                                   \
            double val_try = hapla_eval_dual_P_##SFX(                                        \
                C, K, kp, row_off, H_w, g_w, lo, active_c, ridge, nu_try, 0,                 \
                state, valid, M_cache, u0_cache, d_all, S, res_try, &miss1,                  \
                st_try, miss_flag,                                                           \
                fc, ac, Hmat, A, R, gc, dc, rc, rhs, st_tmp                                  \
            );                                                                               \
            double rmax_try = 0.0;                                                           \
            for (int k = 0; k < K; ++k) {                                                    \
                const double ar = fabs(res_try[k]);                                          \
                if (!isfinite(ar)) { rmax_try = INFINITY; break; }                           \
                if (ar > rmax_try) rmax_try = ar;                                            \
            }                                                                                \
            if (isfinite(val_try) && isfinite(rmax_try)                                      \
                    && (val_try >= val + 1e-4 * slope - 1e-13 * fabs(val)                    \
                        || rmax_try < 0.5 * res_max)) {                                      \
                for (int k = 0; k < K; ++k) { nu[k] = nu_try[k]; res[k] = res_try[k]; }      \
                val = val_try;                                                               \
                res_max = rmax_try;                                                          \
                if (res_max <= 1e-11 || (miss1 == 0 && res_max <= 1e-10)) break;             \
                if (miss1 > 0 && it + 1 < 25) {                                              \
                    hapla_commit_missed_##SFX(                                               \
                        C, K, kp, row_off, H_w, g_w, lo, d_all, nu,                          \
                        st_try, miss_flag, state, valid, M_cache, u0_cache, S,               \
                        fc, ac, Hmat, A, R, rhs                                              \
                    );                                                                       \
                }                                                                            \
                continue;                                                                    \
            }                                                                                \
            double alpha = 0.5;                                                              \
            if (isfinite(val_try) && val_try < val) {                                        \
                const double den = 2.0 * (slope + val - val_try);                            \
                if (den > 0.0) {                                                             \
                    const double aq = slope / den;                                           \
                    if (aq < 0.5) alpha = aq > 1e-5 ? aq : 1e-5;                             \
                }                                                                            \
            }                                                                                \
            int accepted = 0;                                                                \
            while (alpha >= 1e-6) {                                                          \
                for (int k = 0; k < K; ++k) nu_try[k] = nu[k] + alpha * dnu[k];              \
                int miss_t = 0;                                                              \
                val_try = hapla_eval_dual_P_##SFX(                                           \
                    C, K, kp, row_off, H_w, g_w, lo, active_c, ridge, nu_try, 0,             \
                    state, valid, M_cache, u0_cache, d_all, S, res_try, &miss_t,             \
                    st_try, miss_flag,                                                       \
                    fc, ac, Hmat, A, R, gc, dc, rc, rhs, st_tmp                              \
                );                                                                           \
                rmax_try = 0.0;                                                              \
                for (int k = 0; k < K; ++k) {                                                \
                    const double ar = fabs(res_try[k]);                                      \
                    if (!isfinite(ar)) { rmax_try = INFINITY; break; }                       \
                    if (ar > rmax_try) rmax_try = ar;                                        \
                }                                                                            \
                if (isfinite(val_try) && isfinite(rmax_try)                                  \
                        && (val_try >= val + 1e-4 * alpha * slope - 1e-13 * fabs(val)        \
                            || rmax_try < 0.5 * res_max)) {                                  \
                    for (int k = 0; k < K; ++k) { nu[k] = nu_try[k]; res[k] = res_try[k]; }  \
                    val = val_try;                                                           \
                    res_max = rmax_try;                                                      \
                    accepted = 1;                                                            \
                    if (res_max > 1e-11 && miss_t > 0 && it + 1 < 25) {                      \
                        hapla_commit_missed_##SFX(                                           \
                            C, K, kp, row_off, H_w, g_w, lo, d_all, nu,                      \
                            st_try, miss_flag, state, valid, M_cache, u0_cache, S,           \
                            fc, ac, Hmat, A, R, rhs                                          \
                        );                                                                   \
                    }                                                                        \
                    break;                                                                   \
                }                                                                            \
                double next_a = 0.5 * alpha;                                                 \
                if (isfinite(val_try) && val_try < val) {                                    \
                    const double den = 2.0 * (alpha * slope + val - val_try);                \
                    if (den > 0.0) {                                                         \
                        const double aq = (alpha * alpha * slope) / den;                     \
                        if (aq < next_a) next_a = aq > 0.1 * alpha ? aq : 0.1 * alpha;       \
                    }                                                                        \
                }                                                                            \
                alpha = next_a;                                                              \
            }                                                                                \
            if (!accepted) {                                                                 \
                int miss_r = 0;                                                              \
                hapla_eval_dual_P_##SFX(                                                     \
                    C, K, kp, row_off, H_w, g_w, lo, active_c, ridge, nu, 0,                 \
                    state, valid, M_cache, u0_cache, d_all, S, res_try, &miss_r,             \
                    NULL, NULL,                                                              \
                    fc, ac, Hmat, A, R, gc, dc, rc, rhs, st_tmp                              \
                );                                                                           \
                break;                                                                       \
            }                                                                                \
        }                                                                                    \
        int finite_ok = isfinite(res_max) && res_max <= 1e-7;                                \
        if (finite_ok) {                                                                     \
            for (int j = 0; j < C * K; ++j) {                                                \
                if (!isfinite(d_all[j])) { finite_ok = 0; break; }                           \
            }                                                                                \
        }                                                                                    \
        if (!finite_ok) {                                                                    \
            memset(d_all, 0, (size_t)C * (size_t)K * sizeof(double));                        \
            for (int sweep = 0; sweep < 100; ++sweep) {                                      \
                double max_chg = 0.0;                                                        \
                for (int k = 0; k < K; ++k) {                                                \
                    for (int c = 0; c < C; ++c) {                                            \
                        gs_lo[c] = lo[c * K + k];                                            \
                        if (!active_c[c]) {                                                  \
                            gs_a[c] = 1.0; gs_g[c] = 0.0;                                    \
                            continue;                                                        \
                        }                                                                    \
                        const double *Hc = H_w + (ptrdiff_t)c * kp;                          \
                        const double *dc_row = d_all + (ptrdiff_t)c * K;                     \
                        const double hkk = Hc[row_off[k] + k];                               \
                        double rhs_ck = g_w[c * K + k];                                      \
                        for (int l = 0; l < K; ++l) {                                        \
                            if (l == k) continue;                                            \
                            const int r0 = k < l ? k : l, c0 = k < l ? l : k;                \
                            rhs_ck -= Hc[row_off[r0] + c0] * dc_row[l];                      \
                        }                                                                    \
                        gs_a[c] = hkk;                                                       \
                        gs_g[c] = rhs_ck;                                                    \
                    }                                                                        \
                    hapla_solve_diag_simplex(C, gs_a, gs_g, gs_lo, active_c, gs_d, proj_act);\
                    for (int c = 0; c < C; ++c) {                                            \
                        const double chg = fabs(gs_d[c] - d_all[c * K + k]);                 \
                        if (chg > max_chg) max_chg = chg;                                    \
                        d_all[c * K + k] = gs_d[c];                                          \
                    }                                                                        \
                }                                                                            \
                if (max_chg < 1e-11) break;                                                  \
            }                                                                                \
        }                                                                                    \
        for (int j = 0; j < C * K; ++j) out[j] = P_w[j] + d_all[j];                          \
        for (int k = 0; k < K; ++k) hapla_project_simplex(out + k, C, K, PRO_LO, proj_act);  \
    }

    // Exact linear-time weighted diagonal simplex QP for Gauss-Seidel fallback
    static inline void hapla_solve_diag_simplex(
            int C, const double *a, const double *g, const double *lo,
            const uint8_t *active_c, double *d, uint8_t *act) {
        double sum_lo = 0.0, sum_ga = 0.0, sum_ia = 0.0;
        int cnt = 0;
        for (int c = 0; c < C; ++c) {
            if (active_c[c]) {
                act[c] = 1;
                const double inv = 1.0 / a[c];
                sum_ga += g[c] * inv;
                sum_ia += inv;
                ++cnt;
            } else {
                act[c] = 0;
                sum_lo += lo[c];
            }
        }
        if (cnt == 0) {
            for (int c = 0; c < C; ++c) d[c] = lo[c];
            return;
        }
        double nu = 0.0;
        for (;;) {
            nu = (sum_ga + sum_lo) / sum_ia;
            int rem = 0;
            for (int c = 0; c < C; ++c) {
                if (act[c] && (g[c] - nu) / a[c] <= lo[c]) {
                    act[c] = 0;
                    const double inv = 1.0 / a[c];
                    sum_lo += lo[c];
                    sum_ga -= g[c] * inv;
                    sum_ia -= inv;
                    ++rem;
                }
            }
            if (rem == 0 || rem == cnt) break;
            cnt -= rem;
        }
        for (int c = 0; c < C; ++c) {
            if (act[c]) {
                const double v = (g[c] - nu) / a[c];
                d[c] = v > lo[c] ? v : lo[c];
            } else {
                d[c] = lo[c];
            }
        }
    }

    static inline ptrdiff_t hapla_p_ws_doubles(int C_max, int K) {
        const ptrdiff_t kp = (ptrdiff_t)K * (K + 1) / 2;
        return (ptrdiff_t)C_max * (2 * kp + 4 * K + 4)
             + 4 * (ptrdiff_t)K * K + (ptrdiff_t)(K + 1) * (K + 1) + 11 * K + 4;
    }

    static inline ptrdiff_t hapla_p_ws_ints(int C_max, int K) {
        return (ptrdiff_t)C_max + 4 * K + 2;
    }

    static inline ptrdiff_t hapla_p_ws_u8(int C_max, int K) {
        const ptrdiff_t m = C_max > K ? C_max : K;
        return 2 * (ptrdiff_t)C_max * K + 3 * (ptrdiff_t)C_max + K + m + 4;
    }

    static inline ptrdiff_t hapla_q_ws_doubles(int K) {
        return (ptrdiff_t)K * K + (ptrdiff_t)(K + 1) * (K + 1) + 6 * K + 2;
    }

    static inline ptrdiff_t hapla_q_ws_ints(int K) {
        return 2 * (ptrdiff_t)K + 2;
    }

    HAPLA_DEFINE_SOLVE_P_SET(base, , , hapla_dot_f64_base, hapla_axpy1_f64)
    #if HAPLA_AVX2_FMA
    HAPLA_DEFINE_SOLVE_P_SET(
        avx2, HAPLA_TARGET_AVX2_FMA, HAPLA_TARGET_AVX2_FMA_INL,
        hapla_dot_f64_avx2, hapla_axpy1_f64_avx2)
    #endif
    #if HAPLA_AVX512
    HAPLA_DEFINE_SOLVE_P_SET(
        avx512, HAPLA_TARGET_AVX512, HAPLA_TARGET_AVX512_INL,
        hapla_dot_f64_avx512, hapla_axpy1_f64_avx512)
    #endif
    #undef HAPLA_DEFINE_SOLVE_P_SET

    static inline void hapla_solve_P_window(
            int C, int K, const double *P_w, double *out,
            double *H_w, double *g_w, const int *obs_c, int f32h,
            double *ws, int *ws_i, uint8_t *ws_u8, int simd) {
        #if HAPLA_AVX512
        if (simd >= 2) {
            hapla_solve_P_window_avx512(C, K, P_w, out, H_w, g_w, obs_c, f32h, ws, ws_i, ws_u8);
            return;
        }
        #endif
        #if HAPLA_AVX2_FMA
        if (simd >= 1) {
            hapla_solve_P_window_avx2(C, K, P_w, out, H_w, g_w, obs_c, f32h, ws, ws_i, ws_u8);
            return;
        }
        #endif
        (void)simd;
        hapla_solve_P_window_base(C, K, P_w, out, H_w, g_w, obs_c, f32h, ws, ws_i, ws_u8);
    }

    // Exact K-variable simplex QP for one sample Q_i (primal active set with Cholesky + Schur)
    static inline void hapla_solve_Q_row(
            int K, const double *q, double *out, const double *hp, const double *g,
            int f32h, double *ws, int *ws_i, uint8_t *proj_act) {
        const double PRO_LO = 1e-5;
        double *H = ws;
        double *A = H + (ptrdiff_t)K * K;
        double *b = A + (ptrdiff_t)(K + 1) * (K + 1);
        double *v = b + K + 1;
        double *r = v + K;
        double *lo = r + K;
        double *hi = lo + K;
        double *d = hi + K;
        int *state = ws_i;
        int *fr = state + K;

        hapla_unpack_sym(hp, H, K);
        double tr = 0.0, dmax = 0.0, gmax = 0.0;
        for (int k = 0; k < K; ++k) {
            const double dkk = H[k * K + k];
            tr += dkk;
            if (dkk > dmax) dmax = dkk;
            const double ag = fabs(g[k]);
            if (ag > gmax) gmax = ag;
        }
        if (!(tr > 0.0) || !isfinite(tr) || !isfinite(gmax)) {
            if (out != q) memcpy(out, q, (size_t)K * sizeof(double));
            hapla_project_simplex(out, K, 1, PRO_LO, proj_act);
            return;
        }
        const double ridge = (f32h ? 1e-5 * dmax : 1e-8 * (tr / (double)K)) + 1e-12;
        const double mtol = 1e-11 * (gmax + tr / (double)K) + 1e-12;
        const double qhi = 1.0 - (double)(K - 1) * PRO_LO;
        for (int k = 0; k < K; ++k) {
            lo[k] = PRO_LO - q[k];
            hi[k] = qhi - q[k];
            state[k] = 0;
            d[k] = 0.0;
            if (lo[k] >= 0.0) { state[k] = -1; d[k] = lo[k]; }
            else if (hi[k] <= 0.0) { state[k] = 1; d[k] = hi[k]; }
        }
        for (int iter = 0; iter < 10 * K + 20; ++iter) {
            int nf = 0;
            double sumW = 0.0;
            for (int k = 0; k < K; ++k) {
                if (state[k] == 0) fr[nf++] = k;
                else sumW += d[k];
            }
            double nu = 0.0;
            if (nf == 1) {
                const int i0 = fr[0];
                b[0] = -sumW;
                double s = g[i0] - (H[i0 * K + i0] + ridge) * b[0];
                for (int i = 0; i < K; ++i)
                    if (state[i] != 0) s -= H[i0 * K + i] * d[i];
                nu = s;
                d[i0] = b[0];
            } else if (nf == 2) {
                const int i0 = fr[0], i1 = fr[1];
                double s0 = g[i0], s1 = g[i1];
                for (int i = 0; i < K; ++i) {
                    if (state[i] != 0) {
                        s0 -= H[i0 * K + i] * d[i];
                        s1 -= H[i1 * K + i] * d[i];
                    }
                }
                const double h00 = H[i0 * K + i0] + ridge;
                const double h01 = H[i0 * K + i1];
                const double h11 = H[i1 * K + i1] + ridge;
                const double den = fmax(h00 - 2.0 * h01 + h11, 2.0 * ridge);
                const double target = -sumW;
                b[0] = ((s0 - s1) + (h11 - h01) * target) / den;
                b[1] = target - b[0];
                nu = s0 - h00 * b[0] - h01 * b[1];
                double t = 1.0;
                int blk = -1, bside = 0;
                for (int a = 0; a < 2; ++a) {
                    const int i = fr[a];
                    const double p = b[a] - d[i];
                    if (p < 0.0 && d[i] + p < lo[i]) {
                        const double ti = fmax(0.0, (lo[i] - d[i]) / p);
                        if (ti < t) { t = ti; blk = i; bside = -1; }
                    } else if (p > 0.0 && d[i] + p > hi[i]) {
                        const double ti = fmax(0.0, (hi[i] - d[i]) / p);
                        if (ti < t) { t = ti; blk = i; bside = 1; }
                    }
                }
                d[i0] += t * (b[0] - d[i0]);
                d[i1] += t * (b[1] - d[i1]);
                if (blk >= 0) {
                    state[blk] = bside;
                    d[blk] = bside < 0 ? lo[blk] : hi[blk];
                    continue;
                }
            } else if (nf > 2) {
                for (int a = 0; a < nf; ++a) {
                    const int ia = fr[a];
                    double s = g[ia];
                    for (int i = 0; i < K; ++i)
                        if (state[i] != 0) s -= H[ia * K + i] * d[i];
                    b[a] = s;
                    for (int c = a; c < nf; ++c) A[a * nf + c] = H[ia * K + fr[c]];
                    A[a * nf + a] += ridge;
                }
                if (hapla_chol_upper_base(nf, A, nf)) {
                    hapla_chol_solve_base(nf, A, nf, b);
                    for (int a = 0; a < nf; ++a) v[a] = 1.0;
                    hapla_chol_solve_base(nf, A, nf, v);
                    double su = 0.0, sv = 0.0;
                    for (int a = 0; a < nf; ++a) { su += b[a]; sv += v[a]; }
                    nu = (su + sumW) / sv;
                    for (int a = 0; a < nf; ++a) b[a] -= nu * v[a];
                } else {
                    const int ns = nf + 1;
                    const ptrdiff_t nsp = (ptrdiff_t)ns;
                    for (int a = 0; a < nf; ++a) {
                        const int ia = fr[a];
                        double s = g[ia];
                        for (int i = 0; i < K; ++i)
                            if (state[i] != 0) s -= H[(ptrdiff_t)ia * K + i] * d[i];
                        b[a] = s;
                        double *aa = A + (ptrdiff_t)a * nsp;
                        const double *hia = H + (ptrdiff_t)ia * K;
                        for (int c = 0; c < nf; ++c) aa[c] = hia[fr[c]];
                        aa[a] += ridge;
                        aa[nf] = 1.0;
                        A[(ptrdiff_t)nf * nsp + a] = 1.0;
                    }
                    A[(ptrdiff_t)nf * nsp + nf] = 0.0;
                    b[nf] = -sumW;
                    if (!hapla_solve_lu(ns, A, b)) break;
                    nu = b[nf];
                }
                double t = 1.0;
                int blk = -1, bside = 0;
                for (int a = 0; a < nf; ++a) {
                    const int i = fr[a];
                    const double p = b[a] - d[i];
                    if (p < 0.0 && d[i] + p < lo[i]) {
                        const double ti = fmax(0.0, (lo[i] - d[i]) / p);
                        if (ti < t) { t = ti; blk = i; bside = -1; }
                    } else if (p > 0.0 && d[i] + p > hi[i]) {
                        const double ti = fmax(0.0, (hi[i] - d[i]) / p);
                        if (ti < t) { t = ti; blk = i; bside = 1; }
                    }
                }
                for (int a = 0; a < nf; ++a) d[fr[a]] += t * (b[a] - d[fr[a]]);
                if (blk >= 0) {
                    state[blk] = bside;
                    d[blk] = bside < 0 ? lo[blk] : hi[blk];
                    continue;
                }
            }
            for (int i = 0; i < K; ++i) {
                r[i] = hapla_dot_f64_base(H + (ptrdiff_t)i * K, d, K) - g[i] + ridge * d[i];
            }
            if (nf == 0) {
                int i_hi = -1, i_lo = -1;
                double r_hi = -INFINITY, r_lo = INFINITY;
                for (int i = 0; i < K; ++i) {
                    if (state[i] > 0 && r[i] > r_hi) { r_hi = r[i]; i_hi = i; }
                    else if (state[i] < 0 && r[i] < r_lo) { r_lo = r[i]; i_lo = i; }
                }
                if (i_hi < 0 || i_lo < 0 || r_hi - r_lo <= mtol) break;
                state[i_hi] = 0;
                state[i_lo] = 0;
                continue;
            }
            int rel = -1;
            double worst = mtol;
            for (int i = 0; i < K; ++i) {
                if (state[i] == 0) continue;
                const double mu = r[i] + nu;
                const double viol = state[i] < 0 ? -mu : mu;
                if (viol > worst) { worst = viol; rel = i; }
            }
            if (rel < 0) break;
            state[rel] = 0;
        }
        for (int k = 0; k < K; ++k) out[k] = q[k] + d[k];
        hapla_project_simplex(out, K, 1, PRO_LO, proj_act);
    }

    // Subnormal-safe single-allele P gradient/Hessian fallback when h < 1e-150
    HAPLA_NOINLINE
    static void hapla_acc_P_slow_f64(
            double *__restrict gc, double *__restrict Hc,
            const double *__restrict qi, const double *__restrict qo,
            double h, double mult, double sgn, int KK, int KP) {
        if (!(h > 0.0)) return;
        for (int k = 0; k < KK; ++k) {
            if (qi[k] != 0.0) gc[k] += sgn * hapla_cap_f64(mult * (qi[k] / h), 1e150);
        }
        const double r = 1.0 / h;
        const double b = hapla_cap_f64(mult * r * r, 1e200);
        hapla_axpy1_f64(Hc, qo, b, KP);
    }

    HAPLA_NOINLINE
    static void hapla_acc_P_slow_f32(
            double *__restrict gc, float *__restrict Fc, float *__restrict diag,
            const double *__restrict qi, const float *__restrict qo,
            double h, double mult, double sgn, int KK, int KP) {
        if (!(h > 0.0)) return;
        for (int k = 0; k < KK; ++k) {
            if (qi[k] != 0.0) gc[k] += sgn * hapla_cap_f64(mult * (qi[k] / h), 1e150);
        }
        const double r = 1.0 / h;
        const float b = hapla_cap_f32(mult * r * r, 1e28);
        hapla_axpy1_f32(Fc, qo, b, KP);
        if (diag != NULL) {
            for (int k = 0; k < KK; ++k) {
                const float qk = (float)qi[k];
                diag[k] += b * (qk * qk);
            }
        }
    }

    #define HAPLA_SLOW_P_F64(gc_, hc_, qi_, qo_, h_, m_, s_, KK_, KP_) \
        hapla_acc_P_slow_f64((gc_), (hc_), (qi_), (qo_), (h_), (m_), (s_), (KK_), (KP_))
    #define HAPLA_SLOW_P_F32(gc_, hc_, qi_, qo_, h_, m_, s_, KK_, KP_) \
        hapla_acc_P_slow_f32((gc_), (hc_), NULL, (qi_), (qo_), (h_), (m_), (s_), (KK_), (KP_))

    // Deduplicated single-window SQP P accumulation (f64 and f32, base + AVX2+FMA)
    #define HAPLA_ACC_P_PAIR_BODY(H_TYPE, H_DST, CAP, CAST, SLOW_P, DOT1, DOT2, AXPY_G1, AXPY_G2, AXPY_H1, AXPY_H2) \
        if (c0 == c1) {                                                                 \
            const double *p0 = p + (ptrdiff_t)c0 * KK;                                  \
            const double h = DOT1(p0, qi, KK);                                          \
            if (want_ll) hapla_log_mul2(&acc, h, h);                                    \
            obs_c[c0] += 2;                                                             \
            if (__builtin_expect(h >= 1e-150, 1)) {                                     \
                const double r = 1.0 / h, a = 2.0 * r;                                  \
                const H_TYPE b = CAST(hapla_cap_f64(a * r, CAP));                       \
                AXPY_G1(g_w + (ptrdiff_t)c0 * KK, qi, a, KK);                           \
                AXPY_H1((H_DST) + (ptrdiff_t)c0 * KP, qo, b, KP);                       \
            } else {                                                                    \
                SLOW_P(                                                                 \
                    g_w + (ptrdiff_t)c0 * KK, (H_DST) + (ptrdiff_t)c0 * KP,             \
                    qi, qo, h, 2.0, 1.0, KK, KP);                                       \
            }                                                                           \
        } else {                                                                        \
            const double *p0 = p + (ptrdiff_t)c0 * KK;                                  \
            const double *p1 = p + (ptrdiff_t)c1 * KK;                                  \
            double h0, h1;                                                              \
            DOT2(p0, p1, qi, KK, &h0, &h1);                                             \
            if (want_ll) hapla_log_mul2(&acc, h0, h1);                                  \
            obs_c[c0] += 1;                                                             \
            obs_c[c1] += 1;                                                             \
            if (__builtin_expect(h0 >= 1e-150 && h1 >= 1e-150, 1)) {                    \
                double r0, r1;                                                          \
                hapla_inv2(h0, h1, &r0, &r1);                                           \
                const H_TYPE b0 = CAST(hapla_cap_f64(r0 * r0, CAP));                    \
                const H_TYPE b1 = CAST(hapla_cap_f64(r1 * r1, CAP));                    \
                AXPY_G2(                                                                \
                    g_w + (ptrdiff_t)c0 * KK, g_w + (ptrdiff_t)c1 * KK, qi, r0, r1, KK); \
                AXPY_H2(                                                                \
                    (H_DST) + (ptrdiff_t)c0 * KP, (H_DST) + (ptrdiff_t)c1 * KP,         \
                    qo, b0, b1, KP);                                                    \
            } else {                                                                    \
                SLOW_P(                                                                 \
                    g_w + (ptrdiff_t)c0 * KK, (H_DST) + (ptrdiff_t)c0 * KP,             \
                    qi, qo, h0, 1.0, 1.0, KK, KP);                                      \
                SLOW_P(                                                                 \
                    g_w + (ptrdiff_t)c1 * KK, (H_DST) + (ptrdiff_t)c1 * KP,             \
                    qi, qo, h1, 1.0, 1.0, KK, KP);                                      \
            }                                                                           \
        }

    static inline HAPLA_ALWAYS_INLINE void hapla_dot2_f64_base(
            const double *a0, const double *a1, const double *b, int K,
            double *out0, double *out1) {
        #if HAPLA_NEON
        int k = 0;
        float64x2_t v0 = vdupq_n_f64(0.0), v1 = vdupq_n_f64(0.0);
        for (; k + 2 <= K; k += 2) {
            const float64x2_t bv = vld1q_f64(b + k);
            v0 = vfmaq_f64(v0, vld1q_f64(a0 + k), bv);
            v1 = vfmaq_f64(v1, vld1q_f64(a1 + k), bv);
        }
        double s0 = vaddvq_f64(v0), s1 = vaddvq_f64(v1);
        if (k < K) {
            const double bk = b[k];
            s0 += a0[k] * bk;
            s1 += a1[k] * bk;
        }
        *out0 = s0;
        *out1 = s1;
        #else
        double s0 = 0.0, s1 = 0.0;
        for (int k = 0; k < K; ++k) {
            const double bk = b[k];
            s0 += a0[k] * bk;
            s1 += a1[k] * bk;
        }
        *out0 = s0;
        *out1 = s1;
        #endif
    }

    #define HAPLA_ACC_P_F64_BODY(KK_EXPR, KP_EXPR, DOT1, DOT2, AXPY_G1, AXPY_G2)        \
        const int KK = (KK_EXPR), KP = (KP_EXPR);                                       \
        hapla_log_acc acc;                                                              \
        if (want_ll) hapla_log_init(&acc);                                              \
        if (!missing) {                                                                 \
            for (ptrdiff_t i = 0; i < N; ++i) {                                         \
                const uint8_t c0 = z[2 * i], c1 = z[2 * i + 1];                         \
                const double *qi = Q + i * KK, *qo = q_out + i * KP;                    \
                HAPLA_ACC_P_PAIR_BODY(                                                  \
                    double, H_w, 1e200, (double), HAPLA_SLOW_P_F64, DOT1, DOT2,         \
                    AXPY_G1, AXPY_G2, AXPY_G1, AXPY_G2)                                 \
            }                                                                           \
        } else {                                                                        \
            for (ptrdiff_t i = 0; i < N; ++i) {                                         \
                const uint8_t c0 = z[2 * i], c1 = z[2 * i + 1];                         \
                const double *qi = Q + i * KK, *qo = q_out + i * KP;                    \
                if (c0 != 255 && c1 != 255) {                                           \
                    HAPLA_ACC_P_PAIR_BODY(                                              \
                        double, H_w, 1e200, (double), HAPLA_SLOW_P_F64, DOT1, DOT2,     \
                        AXPY_G1, AXPY_G2, AXPY_G1, AXPY_G2)                             \
                } else if (c0 != 255 || c1 != 255) {                                    \
                    const uint8_t cc = (c0 != 255) ? c0 : c1;                           \
                    const double h = DOT1(p + (ptrdiff_t)cc * KK, qi, KK);              \
                    if (want_ll) hapla_log_mul1(&acc, h);                               \
                    obs_c[cc] += 1;                                                     \
                    if (__builtin_expect(h >= 1e-150, 1)) {                             \
                        const double r = 1.0 / h, b = hapla_cap_f64(r * r, 1e200);      \
                        AXPY_G1(g_w + (ptrdiff_t)cc * KK, qi, r, KK);                   \
                        AXPY_G1(H_w + (ptrdiff_t)cc * KP, qo, b, KP);                   \
                    } else {                                                            \
                        HAPLA_SLOW_P_F64(                                               \
                            g_w + (ptrdiff_t)cc * KK, H_w + (ptrdiff_t)cc * KP,         \
                            qi, qo, h, 1.0, 1.0, KK, KP);                               \
                    }                                                                   \
                }                                                                       \
            }                                                                           \
        }                                                                               \
        return want_ll ? hapla_log_finish(&acc) : 0.0;

    #define HAPLA_ACC_P_F32_BODY(KK_EXPR, KP_EXPR, DOT1, DOT2, AXPY_G1, AXPY_G2, AXPY_H1, AXPY_H2) \
        const int KK = (KK_EXPR), KP = (KP_EXPR);                                       \
        const ptrdiff_t ck = (ptrdiff_t)C * KP;                                         \
        hapla_log_acc acc;                                                              \
        if (want_ll) hapla_log_init(&acc);                                              \
        for (ptrdiff_t i0 = 0; i0 < N; i0 += 1024) {                                    \
            const ptrdiff_t i1 = i0 + 1024 < N ? i0 + 1024 : N;                         \
            memset(H_f, 0, (size_t)ck * sizeof(float));                                 \
            if (!missing) {                                                             \
                for (ptrdiff_t i = i0; i < i1; ++i) {                                   \
                    const uint8_t c0 = z[2 * i], c1 = z[2 * i + 1];                     \
                    const double *qi = Q + i * KK;                                      \
                    const float *qo = q_out + i * KP;                                   \
                    HAPLA_ACC_P_PAIR_BODY(                                              \
                        float, H_f, 1e28, (float), HAPLA_SLOW_P_F32, DOT1, DOT2,        \
                        AXPY_G1, AXPY_G2, AXPY_H1, AXPY_H2)                             \
                }                                                                       \
            } else {                                                                    \
                for (ptrdiff_t i = i0; i < i1; ++i) {                                   \
                    const uint8_t c0 = z[2 * i], c1 = z[2 * i + 1];                     \
                    const double *qi = Q + i * KK;                                      \
                    const float *qo = q_out + i * KP;                                   \
                    if (c0 != 255 && c1 != 255) {                                       \
                        HAPLA_ACC_P_PAIR_BODY(                                          \
                            float, H_f, 1e28, (float), HAPLA_SLOW_P_F32, DOT1, DOT2,    \
                            AXPY_G1, AXPY_G2, AXPY_H1, AXPY_H2)                         \
                    } else if (c0 != 255 || c1 != 255) {                                \
                        const uint8_t cc = (c0 != 255) ? c0 : c1;                       \
                        const double h = DOT1(p + (ptrdiff_t)cc * KK, qi, KK);          \
                        if (want_ll) hapla_log_mul1(&acc, h);                           \
                        obs_c[cc] += 1;                                                 \
                        if (__builtin_expect(h >= 1e-150, 1)) {                         \
                            const double r = 1.0 / h;                                   \
                            const float b = hapla_cap_f32(r * r, 1e28);                 \
                            AXPY_G1(g_w + (ptrdiff_t)cc * KK, qi, r, KK);               \
                            AXPY_H1(H_f + (ptrdiff_t)cc * KP, qo, b, KP);               \
                        } else {                                                        \
                            HAPLA_SLOW_P_F32(                                           \
                                g_w + (ptrdiff_t)cc * KK, H_f + (ptrdiff_t)cc * KP,     \
                                qi, qo, h, 1.0, 1.0, KK, KP);                           \
                        }                                                               \
                    }                                                                   \
                }                                                                       \
            }                                                                           \
            for (ptrdiff_t t = 0; t < ck; ++t) H_w[t] += (double)H_f[t];                \
        }                                                                               \
        return want_ll ? hapla_log_finish(&acc) : 0.0;

    static double hapla_acc_P_base(
            const uint8_t *__restrict z, const double *__restrict p,
            const double *__restrict Q, const double *__restrict q_out,
            double *__restrict g_w, double *__restrict H_w, int *__restrict obs_c,
            ptrdiff_t N, int K, int kp, int missing, int want_ll) {
        switch (K) {
            case 2: { HAPLA_ACC_P_F64_BODY(2, 3, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_f64) }
            case 3: { HAPLA_ACC_P_F64_BODY(3, 6, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_f64) }
            case 4: { HAPLA_ACC_P_F64_BODY(4, 10, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_f64) }
            case 5: { HAPLA_ACC_P_F64_BODY(5, 15, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_f64) }
            case 6: { HAPLA_ACC_P_F64_BODY(6, 21, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_f64) }
            case 7: { HAPLA_ACC_P_F64_BODY(7, 28, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_f64) }
            default: { HAPLA_ACC_P_F64_BODY(K, kp, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_f64) }
        }
    }

    static double hapla_acc_P_f32_base(
            const uint8_t *__restrict z, const double *__restrict p,
            const double *__restrict Q, const float *__restrict q_out,
            double *__restrict g_w, double *__restrict H_w, float *__restrict H_f,
            int *__restrict obs_c, ptrdiff_t N, int C, int K, int kp, int missing, int want_ll) {
        switch (K) {
            case 8: { HAPLA_ACC_P_F32_BODY(8, 36, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy1_f32, hapla_axpy2_f32) }
            case 9: { HAPLA_ACC_P_F32_BODY(9, 45, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy1_f32, hapla_axpy2_f32) }
            case 10: { HAPLA_ACC_P_F32_BODY(10, 55, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy1_f32, hapla_axpy2_f32) }
            case 11: { HAPLA_ACC_P_F32_BODY(11, 66, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy1_f32, hapla_axpy2_f32) }
            case 12: { HAPLA_ACC_P_F32_BODY(12, 78, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy1_f32, hapla_axpy2_f32) }
            case 13: { HAPLA_ACC_P_F32_BODY(13, 91, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy1_f32, hapla_axpy2_f32) }
            case 14: { HAPLA_ACC_P_F32_BODY(14, 105, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy1_f32, hapla_axpy2_f32) }
            case 15: { HAPLA_ACC_P_F32_BODY(15, 120, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy1_f32, hapla_axpy2_f32) }
            case 16: { HAPLA_ACC_P_F32_BODY(16, 136, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy1_f32, hapla_axpy2_f32) }
            default: { HAPLA_ACC_P_F32_BODY(K, kp, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy1_f32, hapla_axpy2_f32) }
        }
    }

    #define HAPLA_P4_DIAG1_F32(Fx_, cc_, wh_, KK_, KP_) do { \
        float *da_ = (Fx_) + (KP_) + (ptrdiff_t)(cc_) * (KK_); \
        for (int k_ = 0; k_ < (KK_); ++k_) { \
            const float qk_ = (float)qi[k_]; \
            da_[k_] += (wh_) * (qk_ * qk_); \
        } \
    } while (0)

    #define HAPLA_P4_DIAG2_F32(Fx_, w0_, w1_, KK_, KP_) do { \
        float *d0_ = (Fx_) + (KP_), *d1_ = d0_ + (KK_); \
        for (int k_ = 0; k_ < (KK_); ++k_) { \
            const float qk_ = (float)qi[k_], q2_ = qk_ * qk_; \
            d0_[k_] += (w0_) * q2_; \
            d1_[k_] += (w1_) * q2_; \
        } \
    } while (0)

    #define HAPLA_P4_UPD_F64(Gx, Hx, Ox, ax, bx, k_, KK_, KP_, AXPY_G1, AXPY_G2, AXPY_H1, AXPY_H2) do { \
        if (c2) { \
            (Ox)[ax] += 1; (Ox)[bx] += 1; \
            const double sg_ = ((ax) == 0 ? ra[k_] : -ra[k_]) + ((bx) == 0 ? rb[k_] : -rb[k_]); \
            const double wh_ = ((ax) == (bx)) \
                ? hapla_cap_f64(wa[k_] + wb[k_], 1e200) : (wa[k_] + wb[k_]); \
            AXPY_G1((Gx), qi, sg_, (KK_)); \
            AXPY_H1((Hx), qo, wh_, (KP_)); \
        } else if ((ax) == (bx)) { \
            (Ox)[ax] += 2; \
            AXPY_G1((Gx) + (ptrdiff_t)(ax) * (KK_), qi, ra[k_] + rb[k_], (KK_)); \
            AXPY_H1((Hx) + (ptrdiff_t)(ax) * (KP_), qo, hapla_cap_f64(wa[k_] + wb[k_], 1e200), (KP_)); \
        } else { \
            (Ox)[ax] += 1; (Ox)[bx] += 1; \
            AXPY_G2((Gx) + (ptrdiff_t)(ax) * (KK_), (Gx) + (ptrdiff_t)(bx) * (KK_), qi, ra[k_], rb[k_], (KK_)); \
            AXPY_H2((Hx) + (ptrdiff_t)(ax) * (KP_), (Hx) + (ptrdiff_t)(bx) * (KP_), qo, wa[k_], wb[k_], (KP_)); \
        } \
    } while (0)

    #define HAPLA_P4_UPD_F32(Gx, Fx, Ox, ax, bx, k_, KK_, KP_, AXPY_G1, AXPY_G2, AXPY_H1, AXPY_H2) do { \
        if (c2) { \
            (Ox)[ax] += 1; (Ox)[bx] += 1; \
            const double sg_ = ((ax) == 0 ? ra[k_] : -ra[k_]) + ((bx) == 0 ? rb[k_] : -rb[k_]); \
            const float wsum_ = hapla_cap_f32((double)wa[k_] + (double)wb[k_], 1e28); \
            const float w0_ = ((ax) == (bx)) ? ((ax) == 0 ? wsum_ : 0.0f) : ((ax) == 0 ? wa[k_] : wb[k_]); \
            const float w1_ = ((ax) == (bx)) ? ((ax) == 1 ? wsum_ : 0.0f) : ((ax) == 0 ? wb[k_] : wa[k_]); \
            AXPY_G1((Gx), qi, sg_, (KK_)); \
            AXPY_H1((Fx), qo, w0_ + w1_, (KP_)); \
            if ((KK_) <= 16) { \
                AXPY_H2((Fx) + (KP_), (Fx) + (KP_) + (KK_), q2, w0_, w1_, (KK_)); \
            } else { \
                HAPLA_P4_DIAG2_F32((Fx), w0_, w1_, (KK_), (KP_)); \
            } \
        } else if ((ax) == (bx)) { \
            (Ox)[ax] += 2; \
            AXPY_G1((Gx) + (ptrdiff_t)(ax) * (KK_), qi, ra[k_] + rb[k_], (KK_)); \
            AXPY_H1((Fx) + (ptrdiff_t)(ax) * (KP_), qo, hapla_cap_f32((double)wa[k_] + (double)wb[k_], 1e28), (KP_)); \
        } else { \
            (Ox)[ax] += 1; (Ox)[bx] += 1; \
            AXPY_G2((Gx) + (ptrdiff_t)(ax) * (KK_), (Gx) + (ptrdiff_t)(bx) * (KK_), qi, ra[k_], rb[k_], (KK_)); \
            AXPY_H2((Fx) + (ptrdiff_t)(ax) * (KP_), (Fx) + (ptrdiff_t)(bx) * (KP_), qo, wa[k_], wb[k_], (KP_)); \
        } \
    } while (0)

    #define HAPLA_P4_MISS_F64(KK_, KP_, DOT1_, DOT2_, AXPY_G1_, AXPY_G2_, AXPY_H1_, AXPY_H2_, STORE_AP_, LOAD_AP_) do { \
        double ap_[4]; \
        if (want_ll) { STORE_AP_; } \
        const uint8_t as_[4] = {a0, a1, a2, a3}, bs_[4] = {b0, b1, b2, b3}; \
        const double *ps_[4] = {P0, P1, P2, P3}; \
        double *gs_[4] = {G0, G1, G2, G3}, *hs_[4] = {H0, H1, H2, H3}; \
        int *os_[4] = {O0, O1, O2, O3}; \
        for (int b_ = 0; b_ < 4; ++b_) { \
            const uint8_t ca_ = as_[b_], cb_ = bs_[b_]; \
            if (ca_ != 255 && cb_ != 255) { \
                if (ca_ == cb_) { \
                    const double h_ = DOT1_(ps_[b_] + (ptrdiff_t)ca_ * (KK_), qi, (KK_)); \
                    if (want_ll) { acc[b_].prod = ap_[b_]; hapla_log_mul2(&acc[b_], h_, h_); ap_[b_] = acc[b_].prod; } \
                    os_[b_][ca_] += 2; \
                    if (__builtin_expect(h_ >= 1e-150, 1)) { \
                        const double r_ = 1.0 / h_, a_ = 2.0 * r_, w_ = hapla_cap_f64(a_ * r_, 1e200); \
                        if (c2) { \
                            AXPY_G1_(gs_[b_], qi, ca_ == 0 ? a_ : -a_, (KK_)); \
                            AXPY_H1_(hs_[b_], qo, w_, (KP_)); \
                        } else { \
                            AXPY_G1_(gs_[b_] + (ptrdiff_t)ca_ * (KK_), qi, a_, (KK_)); \
                            AXPY_H1_(hs_[b_] + (ptrdiff_t)ca_ * (KP_), qo, w_, (KP_)); \
                        } \
                    } else { \
                        hapla_acc_P_slow_f64( \
                            c2 ? gs_[b_] : (gs_[b_] + (ptrdiff_t)ca_ * (KK_)), \
                            c2 ? hs_[b_] : (hs_[b_] + (ptrdiff_t)ca_ * (KP_)), \
                            qi, qo, h_, 2.0, (c2 && ca_ != 0) ? -1.0 : 1.0, (KK_), (KP_)); \
                    } \
                } else { \
                    double h0_, h1_; \
                    DOT2_(ps_[b_] + (ptrdiff_t)ca_ * (KK_), ps_[b_] + (ptrdiff_t)cb_ * (KK_), qi, (KK_), &h0_, &h1_); \
                    if (want_ll) { acc[b_].prod = ap_[b_]; hapla_log_mul2(&acc[b_], h0_, h1_); ap_[b_] = acc[b_].prod; } \
                    os_[b_][ca_] += 1; os_[b_][cb_] += 1; \
                    if (__builtin_expect(h0_ >= 1e-150 && h1_ >= 1e-150, 1)) { \
                        double r0_, r1_; \
                        hapla_inv2(h0_, h1_, &r0_, &r1_); \
                        const double w0_ = hapla_cap_f64(r0_ * r0_, 1e200), w1_ = hapla_cap_f64(r1_ * r1_, 1e200); \
                        if (c2) { \
                            AXPY_G1_(gs_[b_], qi, ca_ == 0 ? (r0_ - r1_) : (r1_ - r0_), (KK_)); \
                            AXPY_H1_(hs_[b_], qo, w0_ + w1_, (KP_)); \
                        } else { \
                            AXPY_G2_(gs_[b_] + (ptrdiff_t)ca_ * (KK_), gs_[b_] + (ptrdiff_t)cb_ * (KK_), qi, r0_, r1_, (KK_)); \
                            AXPY_H2_(hs_[b_] + (ptrdiff_t)ca_ * (KP_), hs_[b_] + (ptrdiff_t)cb_ * (KP_), qo, w0_, w1_, (KP_)); \
                        } \
                    } else { \
                        hapla_acc_P_slow_f64( \
                            c2 ? gs_[b_] : (gs_[b_] + (ptrdiff_t)ca_ * (KK_)), \
                            c2 ? hs_[b_] : (hs_[b_] + (ptrdiff_t)ca_ * (KP_)), \
                            qi, qo, h0_, 1.0, (c2 && ca_ != 0) ? -1.0 : 1.0, (KK_), (KP_)); \
                        hapla_acc_P_slow_f64( \
                            c2 ? gs_[b_] : (gs_[b_] + (ptrdiff_t)cb_ * (KK_)), \
                            c2 ? hs_[b_] : (hs_[b_] + (ptrdiff_t)cb_ * (KP_)), \
                            qi, qo, h1_, 1.0, (c2 && cb_ != 0) ? -1.0 : 1.0, (KK_), (KP_)); \
                    } \
                } \
            } else if (ca_ != 255 || cb_ != 255) { \
                const uint8_t cc_ = ca_ != 255 ? ca_ : cb_; \
                const double h_ = DOT1_(ps_[b_] + (ptrdiff_t)cc_ * (KK_), qi, (KK_)); \
                if (want_ll) { acc[b_].prod = ap_[b_]; hapla_log_mul1(&acc[b_], h_); ap_[b_] = acc[b_].prod; } \
                os_[b_][cc_] += 1; \
                if (__builtin_expect(h_ >= 1e-150, 1)) { \
                    const double r_ = 1.0 / h_, w_ = hapla_cap_f64(r_ * r_, 1e200); \
                    if (c2) { \
                        AXPY_G1_(gs_[b_], qi, cc_ == 0 ? r_ : -r_, (KK_)); \
                        AXPY_H1_(hs_[b_], qo, w_, (KP_)); \
                    } else { \
                        AXPY_G1_(gs_[b_] + (ptrdiff_t)cc_ * (KK_), qi, r_, (KK_)); \
                        AXPY_H1_(hs_[b_] + (ptrdiff_t)cc_ * (KP_), qo, w_, (KP_)); \
                    } \
                } else { \
                    hapla_acc_P_slow_f64( \
                        c2 ? gs_[b_] : (gs_[b_] + (ptrdiff_t)cc_ * (KK_)), \
                        c2 ? hs_[b_] : (hs_[b_] + (ptrdiff_t)cc_ * (KP_)), \
                        qi, qo, h_, 1.0, (c2 && cc_ != 0) ? -1.0 : 1.0, (KK_), (KP_)); \
                } \
            } \
        } \
        if (want_ll) { LOAD_AP_; } \
    } while (0)

    #define HAPLA_P4_MISS_F32(KK_, KP_, DOT1_, DOT2_, AXPY_G1_, AXPY_G2_, AXPY_H1_, AXPY_H2_, STORE_AP_, LOAD_AP_) do { \
        double ap_[4]; \
        if (want_ll) { STORE_AP_; } \
        const uint8_t as_[4] = {a0, a1, a2, a3}, bs_[4] = {b0, b1, b2, b3}; \
        const double *ps_[4] = {P0, P1, P2, P3}; \
        double *gs_[4] = {G0, G1, G2, G3}; \
        float *fs_[4] = {F0, F1, F2, F3}; \
        int *os_[4] = {O0, O1, O2, O3}; \
        for (int b_ = 0; b_ < 4; ++b_) { \
            const uint8_t ca_ = as_[b_], cb_ = bs_[b_]; \
            if (ca_ != 255 && cb_ != 255) { \
                if (ca_ == cb_) { \
                    const double h_ = DOT1_(ps_[b_] + (ptrdiff_t)ca_ * (KK_), qi, (KK_)); \
                    if (want_ll) { acc[b_].prod = ap_[b_]; hapla_log_mul2(&acc[b_], h_, h_); ap_[b_] = acc[b_].prod; } \
                    os_[b_][ca_] += 2; \
                    if (__builtin_expect(h_ >= 1e-150, 1)) { \
                        const double r_ = 1.0 / h_, a_ = 2.0 * r_; \
                        const float w_ = hapla_cap_f32(a_ * r_, 1e28); \
                        if (c2) { \
                            AXPY_G1_(gs_[b_], qi, ca_ == 0 ? a_ : -a_, (KK_)); \
                            AXPY_H1_(fs_[b_], qo, w_, (KP_)); \
                            HAPLA_P4_DIAG1_F32(fs_[b_], ca_, w_, (KK_), (KP_)); \
                        } else { \
                            AXPY_G1_(gs_[b_] + (ptrdiff_t)ca_ * (KK_), qi, a_, (KK_)); \
                            AXPY_H1_(fs_[b_] + (ptrdiff_t)ca_ * (KP_), qo, w_, (KP_)); \
                        } \
                    } else { \
                        hapla_acc_P_slow_f32( \
                            c2 ? gs_[b_] : (gs_[b_] + (ptrdiff_t)ca_ * (KK_)), \
                            c2 ? fs_[b_] : (fs_[b_] + (ptrdiff_t)ca_ * (KP_)), \
                            c2 ? (fs_[b_] + (KP_) + (ptrdiff_t)ca_ * (KK_)) : NULL, \
                            qi, qo, h_, 2.0, (c2 && ca_ != 0) ? -1.0 : 1.0, (KK_), (KP_)); \
                    } \
                } else { \
                    double h0_, h1_; \
                    DOT2_(ps_[b_] + (ptrdiff_t)ca_ * (KK_), ps_[b_] + (ptrdiff_t)cb_ * (KK_), qi, (KK_), &h0_, &h1_); \
                    if (want_ll) { acc[b_].prod = ap_[b_]; hapla_log_mul2(&acc[b_], h0_, h1_); ap_[b_] = acc[b_].prod; } \
                    os_[b_][ca_] += 1; os_[b_][cb_] += 1; \
                    if (__builtin_expect(h0_ >= 1e-150 && h1_ >= 1e-150, 1)) { \
                        double r0_, r1_; \
                        hapla_inv2(h0_, h1_, &r0_, &r1_); \
                        const float w0_ = hapla_cap_f32(r0_ * r0_, 1e28), w1_ = hapla_cap_f32(r1_ * r1_, 1e28); \
                        if (c2) { \
                            const float dw0_ = ca_ == 0 ? w0_ : w1_, dw1_ = ca_ == 0 ? w1_ : w0_; \
                            AXPY_G1_(gs_[b_], qi, ca_ == 0 ? (r0_ - r1_) : (r1_ - r0_), (KK_)); \
                            AXPY_H1_(fs_[b_], qo, dw0_ + dw1_, (KP_)); \
                            HAPLA_P4_DIAG2_F32(fs_[b_], dw0_, dw1_, (KK_), (KP_)); \
                        } else { \
                            AXPY_G2_(gs_[b_] + (ptrdiff_t)ca_ * (KK_), gs_[b_] + (ptrdiff_t)cb_ * (KK_), qi, r0_, r1_, (KK_)); \
                            AXPY_H2_(fs_[b_] + (ptrdiff_t)ca_ * (KP_), fs_[b_] + (ptrdiff_t)cb_ * (KP_), qo, w0_, w1_, (KP_)); \
                        } \
                    } else { \
                        hapla_acc_P_slow_f32( \
                            c2 ? gs_[b_] : (gs_[b_] + (ptrdiff_t)ca_ * (KK_)), \
                            c2 ? fs_[b_] : (fs_[b_] + (ptrdiff_t)ca_ * (KP_)), \
                            c2 ? (fs_[b_] + (KP_) + (ptrdiff_t)ca_ * (KK_)) : NULL, \
                            qi, qo, h0_, 1.0, (c2 && ca_ != 0) ? -1.0 : 1.0, (KK_), (KP_)); \
                        hapla_acc_P_slow_f32( \
                            c2 ? gs_[b_] : (gs_[b_] + (ptrdiff_t)cb_ * (KK_)), \
                            c2 ? fs_[b_] : (fs_[b_] + (ptrdiff_t)cb_ * (KP_)), \
                            c2 ? (fs_[b_] + (KP_) + (ptrdiff_t)cb_ * (KK_)) : NULL, \
                            qi, qo, h1_, 1.0, (c2 && cb_ != 0) ? -1.0 : 1.0, (KK_), (KP_)); \
                    } \
                } \
            } else if (ca_ != 255 || cb_ != 255) { \
                const uint8_t cc_ = ca_ != 255 ? ca_ : cb_; \
                const double h_ = DOT1_(ps_[b_] + (ptrdiff_t)cc_ * (KK_), qi, (KK_)); \
                if (want_ll) { acc[b_].prod = ap_[b_]; hapla_log_mul1(&acc[b_], h_); ap_[b_] = acc[b_].prod; } \
                os_[b_][cc_] += 1; \
                if (__builtin_expect(h_ >= 1e-150, 1)) { \
                    const double r_ = 1.0 / h_; \
                    const float w_ = hapla_cap_f32(r_ * r_, 1e28); \
                    if (c2) { \
                        AXPY_G1_(gs_[b_], qi, cc_ == 0 ? r_ : -r_, (KK_)); \
                        AXPY_H1_(fs_[b_], qo, w_, (KP_)); \
                        HAPLA_P4_DIAG1_F32(fs_[b_], cc_, w_, (KK_), (KP_)); \
                    } else { \
                        AXPY_G1_(gs_[b_] + (ptrdiff_t)cc_ * (KK_), qi, r_, (KK_)); \
                        AXPY_H1_(fs_[b_] + (ptrdiff_t)cc_ * (KP_), qo, w_, (KP_)); \
                    } \
                } else { \
                    hapla_acc_P_slow_f32( \
                        c2 ? gs_[b_] : (gs_[b_] + (ptrdiff_t)cc_ * (KK_)), \
                        c2 ? fs_[b_] : (fs_[b_] + (ptrdiff_t)cc_ * (KP_)), \
                        c2 ? (fs_[b_] + (KP_) + (ptrdiff_t)cc_ * (KK_)) : NULL, \
                        qi, qo, h_, 1.0, (c2 && cc_ != 0) ? -1.0 : 1.0, (KK_), (KP_)); \
                } \
            } \
        } \
        if (want_ll) { LOAD_AP_; } \
    } while (0)

    #define HAPLA_P4_SLOW_F64(KK_, KP_, AXPY_G1_, AXPY_G2_, AXPY_H1_, AXPY_H2_) do { \
        const uint8_t as_[4] = {a0, a1, a2, a3}, bs_[4] = {b0, b1, b2, b3}; \
        double *gs_[4] = {G0, G1, G2, G3}, *hs_[4] = {H0, H1, H2, H3}; \
        int *os_[4] = {O0, O1, O2, O3}; \
        for (int b_ = 0; b_ < 4; ++b_) { \
            const uint8_t ca_ = as_[b_], cb_ = bs_[b_]; \
            if (ca_ == cb_) { \
                os_[b_][ca_] += 2; \
                if (ha[b_] >= 1e-150) { \
                    const double r_ = 1.0 / ha[b_], a_ = 2.0 * r_, w_ = hapla_cap_f64(a_ * r_, 1e200); \
                    if (c2) { \
                        AXPY_G1_(gs_[b_], qi, ca_ == 0 ? a_ : -a_, (KK_)); \
                        AXPY_H1_(hs_[b_], qo, w_, (KP_)); \
                    } else { \
                        AXPY_G1_(gs_[b_] + (ptrdiff_t)ca_ * (KK_), qi, a_, (KK_)); \
                        AXPY_H1_(hs_[b_] + (ptrdiff_t)ca_ * (KP_), qo, w_, (KP_)); \
                    } \
                } else { \
                    hapla_acc_P_slow_f64( \
                        c2 ? gs_[b_] : (gs_[b_] + (ptrdiff_t)ca_ * (KK_)), \
                        c2 ? hs_[b_] : (hs_[b_] + (ptrdiff_t)ca_ * (KP_)), \
                        qi, qo, ha[b_], 2.0, (c2 && ca_ != 0) ? -1.0 : 1.0, (KK_), (KP_)); \
                } \
            } else { \
                os_[b_][ca_] += 1; os_[b_][cb_] += 1; \
                if (ha[b_] >= 1e-150 && hb[b_] >= 1e-150) { \
                    double r0_, r1_; \
                    hapla_inv2(ha[b_], hb[b_], &r0_, &r1_); \
                    const double w0_ = hapla_cap_f64(r0_ * r0_, 1e200), w1_ = hapla_cap_f64(r1_ * r1_, 1e200); \
                    if (c2) { \
                        AXPY_G1_(gs_[b_], qi, ca_ == 0 ? (r0_ - r1_) : (r1_ - r0_), (KK_)); \
                        AXPY_H1_(hs_[b_], qo, w0_ + w1_, (KP_)); \
                    } else { \
                        AXPY_G2_(gs_[b_] + (ptrdiff_t)ca_ * (KK_), gs_[b_] + (ptrdiff_t)cb_ * (KK_), qi, r0_, r1_, (KK_)); \
                        AXPY_H2_(hs_[b_] + (ptrdiff_t)ca_ * (KP_), hs_[b_] + (ptrdiff_t)cb_ * (KP_), qo, w0_, w1_, (KP_)); \
                    } \
                } else { \
                    hapla_acc_P_slow_f64( \
                        c2 ? gs_[b_] : (gs_[b_] + (ptrdiff_t)ca_ * (KK_)), \
                        c2 ? hs_[b_] : (hs_[b_] + (ptrdiff_t)ca_ * (KP_)), \
                        qi, qo, ha[b_], 1.0, (c2 && ca_ != 0) ? -1.0 : 1.0, (KK_), (KP_)); \
                    hapla_acc_P_slow_f64( \
                        c2 ? gs_[b_] : (gs_[b_] + (ptrdiff_t)cb_ * (KK_)), \
                        c2 ? hs_[b_] : (hs_[b_] + (ptrdiff_t)cb_ * (KP_)), \
                        qi, qo, hb[b_], 1.0, (c2 && cb_ != 0) ? -1.0 : 1.0, (KK_), (KP_)); \
                } \
            } \
        } \
    } while (0)

    #define HAPLA_P4_SLOW_F32(KK_, KP_, AXPY_G1_, AXPY_G2_, AXPY_H1_, AXPY_H2_) do { \
        const uint8_t as_[4] = {a0, a1, a2, a3}, bs_[4] = {b0, b1, b2, b3}; \
        double *gs_[4] = {G0, G1, G2, G3}; \
        float *fs_[4] = {F0, F1, F2, F3}; \
        int *os_[4] = {O0, O1, O2, O3}; \
        for (int b_ = 0; b_ < 4; ++b_) { \
            const uint8_t ca_ = as_[b_], cb_ = bs_[b_]; \
            if (ca_ == cb_) { \
                os_[b_][ca_] += 2; \
                if (ha[b_] >= 1e-150) { \
                    const double r_ = 1.0 / ha[b_], a_ = 2.0 * r_; \
                    const float w_ = hapla_cap_f32(a_ * r_, 1e28); \
                    if (c2) { \
                        AXPY_G1_(gs_[b_], qi, ca_ == 0 ? a_ : -a_, (KK_)); \
                        AXPY_H1_(fs_[b_], qo, w_, (KP_)); \
                        HAPLA_P4_DIAG1_F32(fs_[b_], ca_, w_, (KK_), (KP_)); \
                    } else { \
                        AXPY_G1_(gs_[b_] + (ptrdiff_t)ca_ * (KK_), qi, a_, (KK_)); \
                        AXPY_H1_(fs_[b_] + (ptrdiff_t)ca_ * (KP_), qo, w_, (KP_)); \
                    } \
                } else { \
                    hapla_acc_P_slow_f32( \
                        c2 ? gs_[b_] : (gs_[b_] + (ptrdiff_t)ca_ * (KK_)), \
                        c2 ? fs_[b_] : (fs_[b_] + (ptrdiff_t)ca_ * (KP_)), \
                        c2 ? (fs_[b_] + (KP_) + (ptrdiff_t)ca_ * (KK_)) : NULL, \
                        qi, qo, ha[b_], 2.0, (c2 && ca_ != 0) ? -1.0 : 1.0, (KK_), (KP_)); \
                } \
            } else { \
                os_[b_][ca_] += 1; os_[b_][cb_] += 1; \
                if (ha[b_] >= 1e-150 && hb[b_] >= 1e-150) { \
                    double r0_, r1_; \
                    hapla_inv2(ha[b_], hb[b_], &r0_, &r1_); \
                    const float w0_ = hapla_cap_f32(r0_ * r0_, 1e28), w1_ = hapla_cap_f32(r1_ * r1_, 1e28); \
                    if (c2) { \
                        const float dw0_ = ca_ == 0 ? w0_ : w1_, dw1_ = ca_ == 0 ? w1_ : w0_; \
                        AXPY_G1_(gs_[b_], qi, ca_ == 0 ? (r0_ - r1_) : (r1_ - r0_), (KK_)); \
                        AXPY_H1_(fs_[b_], qo, dw0_ + dw1_, (KP_)); \
                        HAPLA_P4_DIAG2_F32(fs_[b_], dw0_, dw1_, (KK_), (KP_)); \
                    } else { \
                        AXPY_G2_(gs_[b_] + (ptrdiff_t)ca_ * (KK_), gs_[b_] + (ptrdiff_t)cb_ * (KK_), qi, r0_, r1_, (KK_)); \
                        AXPY_H2_(fs_[b_] + (ptrdiff_t)ca_ * (KP_), fs_[b_] + (ptrdiff_t)cb_ * (KP_), qo, w0_, w1_, (KP_)); \
                    } \
                } else { \
                    hapla_acc_P_slow_f32( \
                        c2 ? gs_[b_] : (gs_[b_] + (ptrdiff_t)ca_ * (KK_)), \
                        c2 ? fs_[b_] : (fs_[b_] + (ptrdiff_t)ca_ * (KP_)), \
                        c2 ? (fs_[b_] + (KP_) + (ptrdiff_t)ca_ * (KK_)) : NULL, \
                        qi, qo, ha[b_], 1.0, (c2 && ca_ != 0) ? -1.0 : 1.0, (KK_), (KP_)); \
                    hapla_acc_P_slow_f32( \
                        c2 ? gs_[b_] : (gs_[b_] + (ptrdiff_t)cb_ * (KK_)), \
                        c2 ? fs_[b_] : (fs_[b_] + (ptrdiff_t)cb_ * (KP_)), \
                        c2 ? (fs_[b_] + (KP_) + (ptrdiff_t)cb_ * (KK_)) : NULL, \
                        qi, qo, hb[b_], 1.0, (c2 && cb_ != 0) ? -1.0 : 1.0, (KK_), (KP_)); \
                } \
            } \
        } \
    } while (0)

    #if HAPLA_AVX2_FMA || HAPLA_AVX512
    #define HAPLA_P4_INV_OK(hprod_, hva_, hvb_) ( \
        _mm256_movemask_pd(_mm256_and_pd( \
            _mm256_and_pd(_mm256_cmp_pd((hprod_), tiny4, _CMP_GE_OQ), \
                          _mm256_cmp_pd((hprod_), hi200, _CMP_LE_OQ)), \
            _mm256_cmp_pd(_mm256_min_pd((hva_), (hvb_)), tiny150, _CMP_GE_OQ))) == 0xF)

    #define HAPLA_P_LL4(hprod_, hva_, hvb_) do { \
        const __m256d np_ = _mm256_mul_pd(acc_p, (hprod_)); \
        const __m256d ok_ = _mm256_and_pd( \
            _mm256_and_pd( \
                _mm256_and_pd(_mm256_cmp_pd((hprod_), lo100, _CMP_GE_OQ), \
                              _mm256_cmp_pd((hprod_), hi100, _CMP_LE_OQ)), \
                _mm256_cmp_pd(_mm256_min_pd((hva_), (hvb_)), _mm256_setzero_pd(), _CMP_GT_OQ)), \
            _mm256_and_pd(_mm256_cmp_pd(np_, lo200, _CMP_GE_OQ), \
                          _mm256_cmp_pd(np_, hi200, _CMP_LE_OQ))); \
        if (__builtin_expect(_mm256_movemask_pd(ok_) == 0xF, 1)) { \
            acc_p = np_; \
        } else { \
            double ap_[4], ha_[4], hb_[4]; \
            _mm256_storeu_pd(ap_, acc_p); \
            _mm256_storeu_pd(ha_, (hva_)); \
            _mm256_storeu_pd(hb_, (hvb_)); \
            for (int b_ = 0; b_ < 4; ++b_) { \
                acc[b_].prod = ap_[b_]; \
                hapla_log_mul2(&acc[b_], ha_[b_], hb_[b_]); \
                ap_[b_] = acc[b_].prod; \
            } \
            acc_p = _mm256_loadu_pd(ap_); \
        } \
    } while (0)

    #define HAPLA_ACC_P_4WIN_X86_BODY(KK_EXPR, KP_EXPR, DOT1, DOT2, DOT4, AXPY_G1, AXPY_G2, AXPY_H1, AXPY_H2) \
        const int KK = (KK_EXPR), KP = (KP_EXPR); \
        for (ptrdiff_t i = 0; i < N; ++i) { \
            const double *qi = Q + i * KK, *qo = q_out + i * KP; \
            const uint8_t a0 = z0[2 * i], b0 = z0[2 * i + 1]; \
            const uint8_t a1 = z1[2 * i], b1 = z1[2 * i + 1]; \
            const uint8_t a2 = z2[2 * i], b2 = z2[2 * i + 1]; \
            const uint8_t a3 = z3[2 * i], b3 = z3[2 * i + 1]; \
            if (__builtin_expect(has_miss && HAPLA_ANY_MISS8(a0, b0, a1, b1, a2, b2, a3, b3), 0)) { \
                HAPLA_P4_MISS_F64(KK, KP, DOT1, DOT2, AXPY_G1, AXPY_G2, AXPY_H1, AXPY_H2, \
                    _mm256_storeu_pd(ap_, acc_p), acc_p = _mm256_loadu_pd(ap_)); \
                continue; \
            } \
            const __m256d hva = DOT4( \
                P0 + (ptrdiff_t)a0 * KK, P1 + (ptrdiff_t)a1 * KK, \
                P2 + (ptrdiff_t)a2 * KK, P3 + (ptrdiff_t)a3 * KK, qi, KK); \
            const __m256d hvb = DOT4( \
                P0 + (ptrdiff_t)b0 * KK, P1 + (ptrdiff_t)b1 * KK, \
                P2 + (ptrdiff_t)b2 * KK, P3 + (ptrdiff_t)b3 * KK, qi, KK); \
            const __m256d hprod = _mm256_mul_pd(hva, hvb); \
            double ra[4], rb[4], wa[4], wb[4]; \
            if (__builtin_expect(HAPLA_P4_INV_OK(hprod, hva, hvb), 1)) { \
                const __m256d inv = _mm256_div_pd(one4, hprod); \
                const __m256d rva = _mm256_mul_pd(hvb, inv); \
                const __m256d rvb = _mm256_mul_pd(hva, inv); \
                _mm256_storeu_pd(ra, rva); \
                _mm256_storeu_pd(rb, rvb); \
                _mm256_storeu_pd(wa, _mm256_min_pd(_mm256_mul_pd(rva, rva), cap4)); \
                _mm256_storeu_pd(wb, _mm256_min_pd(_mm256_mul_pd(rvb, rvb), cap4)); \
            } else { \
                double ha[4], hb[4]; \
                _mm256_storeu_pd(ha, hva); _mm256_storeu_pd(hb, hvb); \
                if (want_ll) HAPLA_P_LL4(hprod, hva, hvb); \
                HAPLA_P4_SLOW_F64(KK, KP, AXPY_G1, AXPY_G2, AXPY_H1, AXPY_H2); \
                continue; \
            } \
            if (want_ll) HAPLA_P_LL4(hprod, hva, hvb); \
            HAPLA_P4_UPD_F64(G0, H0, O0, a0, b0, 0, KK, KP, AXPY_G1, AXPY_G2, AXPY_H1, AXPY_H2); \
            HAPLA_P4_UPD_F64(G1, H1, O1, a1, b1, 1, KK, KP, AXPY_G1, AXPY_G2, AXPY_H1, AXPY_H2); \
            HAPLA_P4_UPD_F64(G2, H2, O2, a2, b2, 2, KK, KP, AXPY_G1, AXPY_G2, AXPY_H1, AXPY_H2); \
            HAPLA_P4_UPD_F64(G3, H3, O3, a3, b3, 3, KK, KP, AXPY_G1, AXPY_G2, AXPY_H1, AXPY_H2); \
        }

    #define HAPLA_ACC_P_F32_4WIN_X86_BODY(KK_EXPR, KP_EXPR, DOT1, DOT2, DOT4, AXPY_G1, AXPY_G2, AXPY_H1, AXPY_H2) \
        const int KK = (KK_EXPR), KP = (KP_EXPR); \
        for (ptrdiff_t i = i0; i < i1; ++i) { \
            const double *qi = Q + i * KK; \
            const float *qo = q_out + i * KP; \
            const uint8_t a0 = z0[2 * i], b0 = z0[2 * i + 1]; \
            const uint8_t a1 = z1[2 * i], b1 = z1[2 * i + 1]; \
            const uint8_t a2 = z2[2 * i], b2 = z2[2 * i + 1]; \
            const uint8_t a3 = z3[2 * i], b3 = z3[2 * i + 1]; \
            if (__builtin_expect(has_miss && HAPLA_ANY_MISS8(a0, b0, a1, b1, a2, b2, a3, b3), 0)) { \
                HAPLA_P4_MISS_F32(KK, KP, DOT1, DOT2, AXPY_G1, AXPY_G2, AXPY_H1, AXPY_H2, \
                    _mm256_storeu_pd(ap_, acc_p), acc_p = _mm256_loadu_pd(ap_)); \
                continue; \
            } \
            const __m256d hva = DOT4( \
                P0 + (ptrdiff_t)a0 * KK, P1 + (ptrdiff_t)a1 * KK, \
                P2 + (ptrdiff_t)a2 * KK, P3 + (ptrdiff_t)a3 * KK, qi, KK); \
            const __m256d hvb = DOT4( \
                P0 + (ptrdiff_t)b0 * KK, P1 + (ptrdiff_t)b1 * KK, \
                P2 + (ptrdiff_t)b2 * KK, P3 + (ptrdiff_t)b3 * KK, qi, KK); \
            const __m256d hprod = _mm256_mul_pd(hva, hvb); \
            double ra[4], rb[4]; \
            float wa[4], wb[4]; \
            if (__builtin_expect(HAPLA_P4_INV_OK(hprod, hva, hvb), 1)) { \
                const __m256d inv = _mm256_div_pd(one4, hprod); \
                const __m256d rva = _mm256_mul_pd(hvb, inv); \
                const __m256d rvb = _mm256_mul_pd(hva, inv); \
                _mm256_storeu_pd(ra, rva); \
                _mm256_storeu_pd(rb, rvb); \
                _mm_storeu_ps(wa, _mm256_cvtpd_ps(_mm256_min_pd(_mm256_mul_pd(rva, rva), cap4))); \
                _mm_storeu_ps(wb, _mm256_cvtpd_ps(_mm256_min_pd(_mm256_mul_pd(rvb, rvb), cap4))); \
            } else { \
                double ha[4], hb[4]; \
                _mm256_storeu_pd(ha, hva); _mm256_storeu_pd(hb, hvb); \
                if (want_ll) HAPLA_P_LL4(hprod, hva, hvb); \
                HAPLA_P4_SLOW_F32(KK, KP, AXPY_G1, AXPY_G2, AXPY_H1, AXPY_H2); \
                continue; \
            } \
            if (want_ll) HAPLA_P_LL4(hprod, hva, hvb); \
            float q2[16]; \
            if (c2 && KK <= 16) { \
                for (int k_ = 0; k_ < KK; ++k_) { \
                    const float qk_ = (float)qi[k_]; \
                    q2[k_] = qk_ * qk_; \
                } \
            } \
            HAPLA_P4_UPD_F32(G0, F0, O0, a0, b0, 0, KK, KP, AXPY_G1, AXPY_G2, AXPY_H1, AXPY_H2); \
            HAPLA_P4_UPD_F32(G1, F1, O1, a1, b1, 1, KK, KP, AXPY_G1, AXPY_G2, AXPY_H1, AXPY_H2); \
            HAPLA_P4_UPD_F32(G2, F2, O2, a2, b2, 2, KK, KP, AXPY_G1, AXPY_G2, AXPY_H1, AXPY_H2); \
            HAPLA_P4_UPD_F32(G3, F3, O3, a3, b3, 3, KK, KP, AXPY_G1, AXPY_G2, AXPY_H1, AXPY_H2); \
        }
    #endif

    #if HAPLA_AVX2_FMA
    HAPLA_TARGET_AVX2_FMA
    static double hapla_acc_P_avx2(
            const uint8_t *__restrict z, const double *__restrict p,
            const double *__restrict Q, const double *__restrict q_out,
            double *__restrict g_w, double *__restrict H_w, int *__restrict obs_c,
            ptrdiff_t N, int K, int kp, int missing, int want_ll) {
        switch (K) {
            case 2: { HAPLA_ACC_P_F64_BODY(2, 3, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2) }
            case 3: { HAPLA_ACC_P_F64_BODY(3, 6, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2) }
            case 4: { HAPLA_ACC_P_F64_BODY(4, 10, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2) }
            case 5: { HAPLA_ACC_P_F64_BODY(5, 15, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2) }
            case 6: { HAPLA_ACC_P_F64_BODY(6, 21, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2) }
            case 7: { HAPLA_ACC_P_F64_BODY(7, 28, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2) }
            default: { HAPLA_ACC_P_F64_BODY(K, kp, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2) }
        }
    }

    HAPLA_TARGET_AVX2_FMA
    static double hapla_acc_P_f32_avx2(
            const uint8_t *__restrict z, const double *__restrict p,
            const double *__restrict Q, const float *__restrict q_out,
            double *__restrict g_w, double *__restrict H_w, float *__restrict H_f,
            int *__restrict obs_c, ptrdiff_t N, int C, int K, int kp, int missing, int want_ll) {
        switch (K) {
            case 8: { HAPLA_ACC_P_F32_BODY(8, 36, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_f32_avx2) }
            case 9: { HAPLA_ACC_P_F32_BODY(9, 45, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_f32_avx2) }
            case 10: { HAPLA_ACC_P_F32_BODY(10, 55, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_f32_avx2) }
            case 11: { HAPLA_ACC_P_F32_BODY(11, 66, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_f32_avx2) }
            case 12: { HAPLA_ACC_P_F32_BODY(12, 78, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_f32_avx2) }
            case 13: { HAPLA_ACC_P_F32_BODY(13, 91, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_f32_avx2) }
            case 14: { HAPLA_ACC_P_F32_BODY(14, 105, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_f32_avx2) }
            case 15: { HAPLA_ACC_P_F32_BODY(15, 120, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_f32_avx2) }
            case 16: { HAPLA_ACC_P_F32_BODY(16, 136, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_f32_avx2) }
            default: { HAPLA_ACC_P_F32_BODY(K, kp, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_f32_avx2) }
        }
    }

    // 4-window batched vdivpd AVX2+FMA SQP P accumulation (f64): shares Q[i] & q_out[i] 4x
    HAPLA_TARGET_AVX2_FMA
    static void hapla_acc_P_4win_avx2(
            const uint8_t *const *z4, const double *const *p4,
            const double *__restrict Q, const double *__restrict q_out,
            double *const *g4, double *const *H4, int *const *obs4,
            double *ll4, ptrdiff_t N, int K, int kp, int want_ll, int has_miss, int c2) {
        const __m256d one4 = _mm256_set1_pd(1.0);
        const __m256d cap4 = _mm256_set1_pd(1e200);
        const __m256d tiny4 = _mm256_set1_pd(1e-200);
        const __m256d tiny150 = _mm256_set1_pd(1e-150);
        const __m256d lo100 = _mm256_set1_pd(1e-100), hi100 = _mm256_set1_pd(1e100);
        const __m256d lo200 = _mm256_set1_pd(1e-200), hi200 = _mm256_set1_pd(1e200);
        const uint8_t *z0 = z4[0], *z1 = z4[1], *z2 = z4[2], *z3 = z4[3];
        const double *P0 = p4[0], *P1 = p4[1], *P2 = p4[2], *P3 = p4[3];
        double *G0 = g4[0], *G1 = g4[1], *G2 = g4[2], *G3 = g4[3];
        double *H0 = H4[0], *H1 = H4[1], *H2 = H4[2], *H3 = H4[3];
        int *O0 = obs4[0], *O1 = obs4[1], *O2 = obs4[2], *O3 = obs4[3];
        hapla_log_acc acc[4];
        __m256d acc_p = one4;
        if (want_ll) {
            for (int b = 0; b < 4; ++b) hapla_log_init(&acc[b]);
        }
        switch (K) {
            case 2: { HAPLA_ACC_P_4WIN_X86_BODY(2, 3, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2) break; }
            case 3: { HAPLA_ACC_P_4WIN_X86_BODY(3, 6, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2) break; }
            case 4: { HAPLA_ACC_P_4WIN_X86_BODY(4, 10, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2) break; }
            case 5: { HAPLA_ACC_P_4WIN_X86_BODY(5, 15, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2) break; }
            case 6: { HAPLA_ACC_P_4WIN_X86_BODY(6, 21, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2) break; }
            case 7: { HAPLA_ACC_P_4WIN_X86_BODY(7, 28, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2) break; }
            case 8: { HAPLA_ACC_P_4WIN_X86_BODY(8, 36, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2) break; }
            case 9: { HAPLA_ACC_P_4WIN_X86_BODY(9, 45, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2) break; }
            case 10: { HAPLA_ACC_P_4WIN_X86_BODY(10, 55, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2) break; }
            case 11: { HAPLA_ACC_P_4WIN_X86_BODY(11, 66, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2) break; }
            case 12: { HAPLA_ACC_P_4WIN_X86_BODY(12, 78, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2) break; }
            case 13: { HAPLA_ACC_P_4WIN_X86_BODY(13, 91, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2) break; }
            case 14: { HAPLA_ACC_P_4WIN_X86_BODY(14, 105, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2) break; }
            case 15: { HAPLA_ACC_P_4WIN_X86_BODY(15, 120, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2) break; }
            case 16: { HAPLA_ACC_P_4WIN_X86_BODY(16, 136, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2) break; }
            default: { HAPLA_ACC_P_4WIN_X86_BODY(K, kp, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2) break; }
        }
        if (want_ll) {
            double ap[4];
            _mm256_storeu_pd(ap, acc_p);
            for (int b = 0; b < 4; ++b) {
                acc[b].prod = ap[b];
                ll4[b] = hapla_log_finish(&acc[b]);
            }
        }
    }

    // 4-window batched vdivpd AVX2+FMA SQP P accumulation (f32 Hessians for K >= 8)
    HAPLA_TARGET_AVX2_FMA
    static void hapla_acc_P_f32_4win_avx2(
            const uint8_t *const *z4, const double *const *p4,
            const double *__restrict Q, const float *__restrict q_out,
            double *const *g4, double *const *H4, float *const *Hf4,
            int *const *obs4, const int *C4, double *ll4,
            ptrdiff_t N, int K, int kp, int want_ll, int has_miss, int c2) {
        const __m256d one4 = _mm256_set1_pd(1.0);
        const __m256d cap4 = _mm256_set1_pd(1e28);
        const __m256d tiny4 = _mm256_set1_pd(1e-200);
        const __m256d tiny150 = _mm256_set1_pd(1e-150);
        const __m256d lo100 = _mm256_set1_pd(1e-100), hi100 = _mm256_set1_pd(1e100);
        const __m256d lo200 = _mm256_set1_pd(1e-200), hi200 = _mm256_set1_pd(1e200);
        const uint8_t *z0 = z4[0], *z1 = z4[1], *z2 = z4[2], *z3 = z4[3];
        const double *P0 = p4[0], *P1 = p4[1], *P2 = p4[2], *P3 = p4[3];
        double *G0 = g4[0], *G1 = g4[1], *G2 = g4[2], *G3 = g4[3];
        float *F0 = Hf4[0], *F1 = Hf4[1], *F2 = Hf4[2], *F3 = Hf4[3];
        int *O0 = obs4[0], *O1 = obs4[1], *O2 = obs4[2], *O3 = obs4[3];
        hapla_log_acc acc[4];
        __m256d acc_p = one4;
        if (want_ll) {
            for (int b = 0; b < 4; ++b) hapla_log_init(&acc[b]);
        }
        for (ptrdiff_t i0 = 0; i0 < N; i0 += 1024) {
            const ptrdiff_t i1 = i0 + 1024 < N ? i0 + 1024 : N;
            for (int b = 0; b < 4; ++b)
                memset(Hf4[b], 0, (size_t)(c2 ? ((ptrdiff_t)kp + 2 * K) : (ptrdiff_t)C4[b] * kp) * sizeof(float));
            switch (K) {
                case 8: { HAPLA_ACC_P_F32_4WIN_X86_BODY(8, 36, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_f32_avx2) break; }
                case 9: { HAPLA_ACC_P_F32_4WIN_X86_BODY(9, 45, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_f32_avx2) break; }
                case 10: { HAPLA_ACC_P_F32_4WIN_X86_BODY(10, 55, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_f32_avx2) break; }
                case 11: { HAPLA_ACC_P_F32_4WIN_X86_BODY(11, 66, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_f32_avx2) break; }
                case 12: { HAPLA_ACC_P_F32_4WIN_X86_BODY(12, 78, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_f32_avx2) break; }
                case 13: { HAPLA_ACC_P_F32_4WIN_X86_BODY(13, 91, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_f32_avx2) break; }
                case 14: { HAPLA_ACC_P_F32_4WIN_X86_BODY(14, 105, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_f32_avx2) break; }
                case 15: { HAPLA_ACC_P_F32_4WIN_X86_BODY(15, 120, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_f32_avx2) break; }
                case 16: { HAPLA_ACC_P_F32_4WIN_X86_BODY(16, 136, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_f32_avx2) break; }
                default: { HAPLA_ACC_P_F32_4WIN_X86_BODY(K, kp, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_f32_avx2) break; }
            }
            for (int b = 0; b < 4; ++b) {
                const ptrdiff_t ck = c2 ? ((ptrdiff_t)kp + 2 * K) : (ptrdiff_t)C4[b] * kp;
                double *Hw = H4[b];
                const float *Hf = Hf4[b];
                HAPLA_OMP_SIMD(omp simd)
                for (ptrdiff_t t = 0; t < ck; ++t) Hw[t] += (double)Hf[t];
            }
        }
        if (want_ll) {
            double ap[4];
            _mm256_storeu_pd(ap, acc_p);
            for (int b = 0; b < 4; ++b) {
                acc[b].prod = ap[b];
                ll4[b] = hapla_log_finish(&acc[b]);
            }
        }
    }
    #endif

    #if HAPLA_AVX512
    HAPLA_TARGET_AVX512
    static double hapla_acc_P_avx512(
            const uint8_t *__restrict z, const double *__restrict p,
            const double *__restrict Q, const double *__restrict q_out,
            double *__restrict g_w, double *__restrict H_w, int *__restrict obs_c,
            ptrdiff_t N, int K, int kp, int missing, int want_ll) {
        switch (K) {
            case 2: { HAPLA_ACC_P_F64_BODY(2, 3, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512) }
            case 3: { HAPLA_ACC_P_F64_BODY(3, 6, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512) }
            case 4: { HAPLA_ACC_P_F64_BODY(4, 10, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512) }
            case 5: { HAPLA_ACC_P_F64_BODY(5, 15, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512) }
            case 6: { HAPLA_ACC_P_F64_BODY(6, 21, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512) }
            case 7: { HAPLA_ACC_P_F64_BODY(7, 28, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512) }
            default: { HAPLA_ACC_P_F64_BODY(K, kp, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512) }
        }
    }

    HAPLA_TARGET_AVX512
    static double hapla_acc_P_f32_avx512(
            const uint8_t *__restrict z, const double *__restrict p,
            const double *__restrict Q, const float *__restrict q_out,
            double *__restrict g_w, double *__restrict H_w, float *__restrict H_f,
            int *__restrict obs_c, ptrdiff_t N, int C, int K, int kp, int missing, int want_ll) {
        switch (K) {
            case 8: { HAPLA_ACC_P_F32_BODY(8, 36, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_f32_avx512) }
            case 9: { HAPLA_ACC_P_F32_BODY(9, 45, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_f32_avx512) }
            case 10: { HAPLA_ACC_P_F32_BODY(10, 55, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_f32_avx512) }
            case 11: { HAPLA_ACC_P_F32_BODY(11, 66, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_f32_avx512) }
            case 12: { HAPLA_ACC_P_F32_BODY(12, 78, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_f32_avx512) }
            case 13: { HAPLA_ACC_P_F32_BODY(13, 91, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_f32_avx512) }
            case 14: { HAPLA_ACC_P_F32_BODY(14, 105, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_f32_avx512) }
            case 15: { HAPLA_ACC_P_F32_BODY(15, 120, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_f32_avx512) }
            case 16: { HAPLA_ACC_P_F32_BODY(16, 136, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_f32_avx512) }
            default: { HAPLA_ACC_P_F32_BODY(K, kp, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_f32_avx512) }
        }
    }

    // 4-window batched AVX-512F SQP P accumulation (f64): 512-bit Q/q_out loads and masked tails
    HAPLA_TARGET_AVX512
    static void hapla_acc_P_4win_avx512(
            const uint8_t *const *z4, const double *const *p4,
            const double *__restrict Q, const double *__restrict q_out,
            double *const *g4, double *const *H4, int *const *obs4,
            double *ll4, ptrdiff_t N, int K, int kp, int want_ll, int has_miss, int c2) {
        const __m256d one4 = _mm256_set1_pd(1.0);
        const __m256d cap4 = _mm256_set1_pd(1e200);
        const __m256d tiny4 = _mm256_set1_pd(1e-200);
        const __m256d tiny150 = _mm256_set1_pd(1e-150);
        const __m256d lo100 = _mm256_set1_pd(1e-100), hi100 = _mm256_set1_pd(1e100);
        const __m256d lo200 = _mm256_set1_pd(1e-200), hi200 = _mm256_set1_pd(1e200);
        const uint8_t *z0 = z4[0], *z1 = z4[1], *z2 = z4[2], *z3 = z4[3];
        const double *P0 = p4[0], *P1 = p4[1], *P2 = p4[2], *P3 = p4[3];
        double *G0 = g4[0], *G1 = g4[1], *G2 = g4[2], *G3 = g4[3];
        double *H0 = H4[0], *H1 = H4[1], *H2 = H4[2], *H3 = H4[3];
        int *O0 = obs4[0], *O1 = obs4[1], *O2 = obs4[2], *O3 = obs4[3];
        hapla_log_acc acc[4];
        __m256d acc_p = one4;
        if (want_ll) {
            for (int b = 0; b < 4; ++b) hapla_log_init(&acc[b]);
        }
        switch (K) {
            case 2: { HAPLA_ACC_P_4WIN_X86_BODY(2, 3, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512) break; }
            case 3: { HAPLA_ACC_P_4WIN_X86_BODY(3, 6, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512) break; }
            case 4: { HAPLA_ACC_P_4WIN_X86_BODY(4, 10, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512) break; }
            case 5: { HAPLA_ACC_P_4WIN_X86_BODY(5, 15, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512) break; }
            case 6: { HAPLA_ACC_P_4WIN_X86_BODY(6, 21, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512) break; }
            case 7: { HAPLA_ACC_P_4WIN_X86_BODY(7, 28, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512) break; }
            case 8: { HAPLA_ACC_P_4WIN_X86_BODY(8, 36, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512) break; }
            case 9: { HAPLA_ACC_P_4WIN_X86_BODY(9, 45, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512) break; }
            case 10: { HAPLA_ACC_P_4WIN_X86_BODY(10, 55, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512) break; }
            case 11: { HAPLA_ACC_P_4WIN_X86_BODY(11, 66, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512) break; }
            case 12: { HAPLA_ACC_P_4WIN_X86_BODY(12, 78, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512) break; }
            case 13: { HAPLA_ACC_P_4WIN_X86_BODY(13, 91, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512) break; }
            case 14: { HAPLA_ACC_P_4WIN_X86_BODY(14, 105, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512) break; }
            case 15: { HAPLA_ACC_P_4WIN_X86_BODY(15, 120, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512) break; }
            case 16: { HAPLA_ACC_P_4WIN_X86_BODY(16, 136, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512) break; }
            default: { HAPLA_ACC_P_4WIN_X86_BODY(K, kp, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512) break; }
        }
        if (want_ll) {
            double ap[4];
            _mm256_storeu_pd(ap, acc_p);
            for (int b = 0; b < 4; ++b) {
                acc[b].prod = ap[b];
                ll4[b] = hapla_log_finish(&acc[b]);
            }
        }
    }

    // 4-window batched AVX-512F SQP P accumulation (f32 Hessians for K >= 8)
    HAPLA_TARGET_AVX512
    static void hapla_acc_P_f32_4win_avx512(
            const uint8_t *const *z4, const double *const *p4,
            const double *__restrict Q, const float *__restrict q_out,
            double *const *g4, double *const *H4, float *const *Hf4,
            int *const *obs4, const int *C4, double *ll4,
            ptrdiff_t N, int K, int kp, int want_ll, int has_miss, int c2) {
        const __m256d one4 = _mm256_set1_pd(1.0);
        const __m256d cap4 = _mm256_set1_pd(1e28);
        const __m256d tiny4 = _mm256_set1_pd(1e-200);
        const __m256d tiny150 = _mm256_set1_pd(1e-150);
        const __m256d lo100 = _mm256_set1_pd(1e-100), hi100 = _mm256_set1_pd(1e100);
        const __m256d lo200 = _mm256_set1_pd(1e-200), hi200 = _mm256_set1_pd(1e200);
        const uint8_t *z0 = z4[0], *z1 = z4[1], *z2 = z4[2], *z3 = z4[3];
        const double *P0 = p4[0], *P1 = p4[1], *P2 = p4[2], *P3 = p4[3];
        double *G0 = g4[0], *G1 = g4[1], *G2 = g4[2], *G3 = g4[3];
        float *F0 = Hf4[0], *F1 = Hf4[1], *F2 = Hf4[2], *F3 = Hf4[3];
        int *O0 = obs4[0], *O1 = obs4[1], *O2 = obs4[2], *O3 = obs4[3];
        hapla_log_acc acc[4];
        __m256d acc_p = one4;
        if (want_ll) {
            for (int b = 0; b < 4; ++b) hapla_log_init(&acc[b]);
        }
        for (ptrdiff_t i0 = 0; i0 < N; i0 += 1024) {
            const ptrdiff_t i1 = i0 + 1024 < N ? i0 + 1024 : N;
            for (int b = 0; b < 4; ++b)
                memset(Hf4[b], 0, (size_t)(c2 ? ((ptrdiff_t)kp + 2 * K) : (ptrdiff_t)C4[b] * kp) * sizeof(float));
            switch (K) {
                case 8: { HAPLA_ACC_P_F32_4WIN_X86_BODY(8, 36, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_f32_avx512) break; }
                case 9: { HAPLA_ACC_P_F32_4WIN_X86_BODY(9, 45, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_f32_avx512) break; }
                case 10: { HAPLA_ACC_P_F32_4WIN_X86_BODY(10, 55, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_f32_avx512) break; }
                case 11: { HAPLA_ACC_P_F32_4WIN_X86_BODY(11, 66, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_f32_avx512) break; }
                case 12: { HAPLA_ACC_P_F32_4WIN_X86_BODY(12, 78, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_f32_avx512) break; }
                case 13: { HAPLA_ACC_P_F32_4WIN_X86_BODY(13, 91, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_f32_avx512) break; }
                case 14: { HAPLA_ACC_P_F32_4WIN_X86_BODY(14, 105, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_f32_avx512) break; }
                case 15: { HAPLA_ACC_P_F32_4WIN_X86_BODY(15, 120, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_f32_avx512) break; }
                case 16: { HAPLA_ACC_P_F32_4WIN_X86_BODY(16, 136, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_f32_avx512) break; }
                default: { HAPLA_ACC_P_F32_4WIN_X86_BODY(K, kp, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_f32_avx512) break; }
            }
            for (int b = 0; b < 4; ++b) {
                const ptrdiff_t ck = c2 ? ((ptrdiff_t)kp + 2 * K) : (ptrdiff_t)C4[b] * kp;
                double *Hw = H4[b];
                const float *Hf = Hf4[b];
                HAPLA_OMP_SIMD(omp simd)
                for (ptrdiff_t t = 0; t < ck; ++t) Hw[t] += (double)Hf[t];
            }
        }
        if (want_ll) {
            double ap[4];
            _mm256_storeu_pd(ap, acc_p);
            for (int b = 0; b < 4; ++b) {
                acc[b].prod = ap[b];
                ll4[b] = hapla_log_finish(&acc[b]);
            }
        }
    }
    #endif

    #if HAPLA_AVX2_FMA || HAPLA_AVX512
    #undef HAPLA_ACC_P_4WIN_X86_BODY
    #undef HAPLA_ACC_P_F32_4WIN_X86_BODY
    #endif

    #if HAPLA_NEON
    #define HAPLA_P4_INV_OK_NEON(hp01_, hp23_, ha01_, ha23_, hb01_, hb23_) ( \
        vminvq_u32(vreinterpretq_u32_u64(vandq_u64( \
            vandq_u64( \
                vandq_u64(vcgeq_f64((hp01_), tiny2), vcleq_f64((hp01_), hi200)), \
                vandq_u64(vcgeq_f64((ha01_), tiny150), vcgeq_f64((hb01_), tiny150))), \
            vandq_u64( \
                vandq_u64(vcgeq_f64((hp23_), tiny2), vcleq_f64((hp23_), hi200)), \
                vandq_u64(vcgeq_f64((ha23_), tiny150), vcgeq_f64((hb23_), tiny150)))))) != 0)

    #define HAPLA_P_LL4_NEON(hp01_, hp23_, ha01_, ha23_, hb01_, hb23_) do { \
        const float64x2_t np01_ = vmulq_f64(acc_p01, (hp01_)); \
        const float64x2_t np23_ = vmulq_f64(acc_p23, (hp23_)); \
        const uint64x2_t ok01_ = vandq_u64( \
            vandq_u64( \
                vandq_u64(vcgeq_f64((hp01_), lo100), vcleq_f64((hp01_), hi100)), \
                vandq_u64(vcgtq_f64((ha01_), zero2), vcgtq_f64((hb01_), zero2))), \
            vandq_u64(vcgeq_f64(np01_, lo200), vcleq_f64(np01_, hi200))); \
        const uint64x2_t ok23_ = vandq_u64( \
            vandq_u64( \
                vandq_u64(vcgeq_f64((hp23_), lo100), vcleq_f64((hp23_), hi100)), \
                vandq_u64(vcgtq_f64((ha23_), zero2), vcgtq_f64((hb23_), zero2))), \
            vandq_u64(vcgeq_f64(np23_, lo200), vcleq_f64(np23_, hi200))); \
        if (__builtin_expect(vminvq_u32(vreinterpretq_u32_u64(vandq_u64(ok01_, ok23_))) != 0, 1)) { \
            acc_p01 = np01_; \
            acc_p23 = np23_; \
        } else { \
            double ap_[4], ha_[4], hb_[4]; \
            vst1q_f64(ap_, acc_p01); vst1q_f64(ap_ + 2, acc_p23); \
            vst1q_f64(ha_, (ha01_)); vst1q_f64(ha_ + 2, (ha23_)); \
            vst1q_f64(hb_, (hb01_)); vst1q_f64(hb_ + 2, (hb23_)); \
            for (int b_ = 0; b_ < 4; ++b_) { \
                acc[b_].prod = ap_[b_]; \
                hapla_log_mul2(&acc[b_], ha_[b_], hb_[b_]); \
                ap_[b_] = acc[b_].prod; \
            } \
            acc_p01 = vld1q_f64(ap_); \
            acc_p23 = vld1q_f64(ap_ + 2); \
        } \
    } while (0)

    #define HAPLA_ACC_P_4WIN_NEON_BODY(KK_EXPR, KP_EXPR) \
        const int KK = (KK_EXPR), KP = (KP_EXPR); \
        for (ptrdiff_t i = 0; i < N; ++i) { \
            const double *qi = Q + i * KK, *qo = q_out + i * KP; \
            const uint8_t a0 = z0[2 * i], b0 = z0[2 * i + 1]; \
            const uint8_t a1 = z1[2 * i], b1 = z1[2 * i + 1]; \
            const uint8_t a2 = z2[2 * i], b2 = z2[2 * i + 1]; \
            const uint8_t a3 = z3[2 * i], b3 = z3[2 * i + 1]; \
            if (__builtin_expect(has_miss && HAPLA_ANY_MISS8(a0, b0, a1, b1, a2, b2, a3, b3), 0)) { \
                HAPLA_P4_MISS_F64(KK, KP, hapla_dot_f64_base, hapla_dot2_f64_base, \
                    hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy1_f64, hapla_axpy2_f64, \
                    vst1q_f64(ap_, acc_p01); vst1q_f64(ap_ + 2, acc_p23), \
                    acc_p01 = vld1q_f64(ap_); acc_p23 = vld1q_f64(ap_ + 2)); \
                continue; \
            } \
            float64x2_t hva01, hva23, hvb01, hvb23; \
            hapla_dot4_neon( \
                P0 + (ptrdiff_t)a0 * KK, P1 + (ptrdiff_t)a1 * KK, \
                P2 + (ptrdiff_t)a2 * KK, P3 + (ptrdiff_t)a3 * KK, qi, KK, &hva01, &hva23); \
            hapla_dot4_neon( \
                P0 + (ptrdiff_t)b0 * KK, P1 + (ptrdiff_t)b1 * KK, \
                P2 + (ptrdiff_t)b2 * KK, P3 + (ptrdiff_t)b3 * KK, qi, KK, &hvb01, &hvb23); \
            const float64x2_t hp01 = vmulq_f64(hva01, hvb01); \
            const float64x2_t hp23 = vmulq_f64(hva23, hvb23); \
            double ra[4], rb[4], wa[4], wb[4]; \
            if (__builtin_expect(HAPLA_P4_INV_OK_NEON(hp01, hp23, hva01, hva23, hvb01, hvb23), 1)) { \
                const float64x2_t inv01 = vdivq_f64(one2, hp01); \
                const float64x2_t inv23 = vdivq_f64(one2, hp23); \
                const float64x2_t rva01 = vmulq_f64(hvb01, inv01); \
                const float64x2_t rva23 = vmulq_f64(hvb23, inv23); \
                const float64x2_t rvb01 = vmulq_f64(hva01, inv01); \
                const float64x2_t rvb23 = vmulq_f64(hva23, inv23); \
                vst1q_f64(ra, rva01); vst1q_f64(ra + 2, rva23); \
                vst1q_f64(rb, rvb01); vst1q_f64(rb + 2, rvb23); \
                vst1q_f64(wa, vminq_f64(vmulq_f64(rva01, rva01), cap2)); \
                vst1q_f64(wa + 2, vminq_f64(vmulq_f64(rva23, rva23), cap2)); \
                vst1q_f64(wb, vminq_f64(vmulq_f64(rvb01, rvb01), cap2)); \
                vst1q_f64(wb + 2, vminq_f64(vmulq_f64(rvb23, rvb23), cap2)); \
            } else { \
                double ha[4], hb[4]; \
                vst1q_f64(ha, hva01); vst1q_f64(ha + 2, hva23); \
                vst1q_f64(hb, hvb01); vst1q_f64(hb + 2, hvb23); \
                if (want_ll) HAPLA_P_LL4_NEON(hp01, hp23, hva01, hva23, hvb01, hvb23); \
                HAPLA_P4_SLOW_F64(KK, KP, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy1_f64, hapla_axpy2_f64); \
                continue; \
            } \
            if (want_ll) HAPLA_P_LL4_NEON(hp01, hp23, hva01, hva23, hvb01, hvb23); \
            HAPLA_P4_UPD_F64(G0, H0, O0, a0, b0, 0, KK, KP, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy1_f64, hapla_axpy2_f64); \
            HAPLA_P4_UPD_F64(G1, H1, O1, a1, b1, 1, KK, KP, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy1_f64, hapla_axpy2_f64); \
            HAPLA_P4_UPD_F64(G2, H2, O2, a2, b2, 2, KK, KP, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy1_f64, hapla_axpy2_f64); \
            HAPLA_P4_UPD_F64(G3, H3, O3, a3, b3, 3, KK, KP, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy1_f64, hapla_axpy2_f64); \
        }

    #define HAPLA_ACC_P_F32_4WIN_NEON_BODY(KK_EXPR, KP_EXPR) \
        const int KK = (KK_EXPR), KP = (KP_EXPR); \
        for (ptrdiff_t i = i0; i < i1; ++i) { \
            const double *qi = Q + i * KK; \
            const float *qo = q_out + i * KP; \
            const uint8_t a0 = z0[2 * i], b0 = z0[2 * i + 1]; \
            const uint8_t a1 = z1[2 * i], b1 = z1[2 * i + 1]; \
            const uint8_t a2 = z2[2 * i], b2 = z2[2 * i + 1]; \
            const uint8_t a3 = z3[2 * i], b3 = z3[2 * i + 1]; \
            if (__builtin_expect(has_miss && HAPLA_ANY_MISS8(a0, b0, a1, b1, a2, b2, a3, b3), 0)) { \
                HAPLA_P4_MISS_F32(KK, KP, hapla_dot_f64_base, hapla_dot2_f64_base, \
                    hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy1_f32, hapla_axpy2_f32, \
                    vst1q_f64(ap_, acc_p01); vst1q_f64(ap_ + 2, acc_p23), \
                    acc_p01 = vld1q_f64(ap_); acc_p23 = vld1q_f64(ap_ + 2)); \
                continue; \
            } \
            float64x2_t hva01, hva23, hvb01, hvb23; \
            hapla_dot4_neon( \
                P0 + (ptrdiff_t)a0 * KK, P1 + (ptrdiff_t)a1 * KK, \
                P2 + (ptrdiff_t)a2 * KK, P3 + (ptrdiff_t)a3 * KK, qi, KK, &hva01, &hva23); \
            hapla_dot4_neon( \
                P0 + (ptrdiff_t)b0 * KK, P1 + (ptrdiff_t)b1 * KK, \
                P2 + (ptrdiff_t)b2 * KK, P3 + (ptrdiff_t)b3 * KK, qi, KK, &hvb01, &hvb23); \
            const float64x2_t hp01 = vmulq_f64(hva01, hvb01); \
            const float64x2_t hp23 = vmulq_f64(hva23, hvb23); \
            double ra[4], rb[4]; \
            float wa[4], wb[4]; \
            if (__builtin_expect(HAPLA_P4_INV_OK_NEON(hp01, hp23, hva01, hva23, hvb01, hvb23), 1)) { \
                const float64x2_t inv01 = vdivq_f64(one2, hp01); \
                const float64x2_t inv23 = vdivq_f64(one2, hp23); \
                const float64x2_t rva01 = vmulq_f64(hvb01, inv01); \
                const float64x2_t rva23 = vmulq_f64(hvb23, inv23); \
                const float64x2_t rvb01 = vmulq_f64(hva01, inv01); \
                const float64x2_t rvb23 = vmulq_f64(hva23, inv23); \
                vst1q_f64(ra, rva01); vst1q_f64(ra + 2, rva23); \
                vst1q_f64(rb, rvb01); vst1q_f64(rb + 2, rvb23); \
                vst1q_f32(wa, vcombine_f32( \
                    vcvt_f32_f64(vminq_f64(vmulq_f64(rva01, rva01), cap2)), \
                    vcvt_f32_f64(vminq_f64(vmulq_f64(rva23, rva23), cap2)))); \
                vst1q_f32(wb, vcombine_f32( \
                    vcvt_f32_f64(vminq_f64(vmulq_f64(rvb01, rvb01), cap2)), \
                    vcvt_f32_f64(vminq_f64(vmulq_f64(rvb23, rvb23), cap2)))); \
            } else { \
                double ha[4], hb[4]; \
                vst1q_f64(ha, hva01); vst1q_f64(ha + 2, hva23); \
                vst1q_f64(hb, hvb01); vst1q_f64(hb + 2, hvb23); \
                if (want_ll) HAPLA_P_LL4_NEON(hp01, hp23, hva01, hva23, hvb01, hvb23); \
                HAPLA_P4_SLOW_F32(KK, KP, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy1_f32, hapla_axpy2_f32); \
                continue; \
            } \
            if (want_ll) HAPLA_P_LL4_NEON(hp01, hp23, hva01, hva23, hvb01, hvb23); \
            float q2[16]; \
            if (c2 && KK <= 16) { \
                for (int k_ = 0; k_ < KK; ++k_) { \
                    const float qk_ = (float)qi[k_]; \
                    q2[k_] = qk_ * qk_; \
                } \
            } \
            HAPLA_P4_UPD_F32(G0, F0, O0, a0, b0, 0, KK, KP, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy1_f32, hapla_axpy2_f32); \
            HAPLA_P4_UPD_F32(G1, F1, O1, a1, b1, 1, KK, KP, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy1_f32, hapla_axpy2_f32); \
            HAPLA_P4_UPD_F32(G2, F2, O2, a2, b2, 2, KK, KP, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy1_f32, hapla_axpy2_f32); \
            HAPLA_P4_UPD_F32(G3, F3, O3, a3, b3, 3, KK, KP, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy1_f32, hapla_axpy2_f32); \
        }

    // 4-window batched ARM64 NEON SQP P accumulation (f64)
    static void hapla_acc_P_4win_neon(
            const uint8_t *const *z4, const double *const *p4,
            const double *__restrict Q, const double *__restrict q_out,
            double *const *g4, double *const *H4, int *const *obs4,
            double *ll4, ptrdiff_t N, int K, int kp, int want_ll, int has_miss, int c2) {
        const float64x2_t zero2 = vdupq_n_f64(0.0);
        const float64x2_t one2 = vdupq_n_f64(1.0);
        const float64x2_t cap2 = vdupq_n_f64(1e200);
        const float64x2_t tiny2 = vdupq_n_f64(1e-200);
        const float64x2_t tiny150 = vdupq_n_f64(1e-150);
        const float64x2_t lo100 = vdupq_n_f64(1e-100), hi100 = vdupq_n_f64(1e100);
        const float64x2_t lo200 = vdupq_n_f64(1e-200), hi200 = vdupq_n_f64(1e200);
        const uint8_t *z0 = z4[0], *z1 = z4[1], *z2 = z4[2], *z3 = z4[3];
        const double *P0 = p4[0], *P1 = p4[1], *P2 = p4[2], *P3 = p4[3];
        double *G0 = g4[0], *G1 = g4[1], *G2 = g4[2], *G3 = g4[3];
        double *H0 = H4[0], *H1 = H4[1], *H2 = H4[2], *H3 = H4[3];
        int *O0 = obs4[0], *O1 = obs4[1], *O2 = obs4[2], *O3 = obs4[3];
        hapla_log_acc acc[4];
        float64x2_t acc_p01 = one2, acc_p23 = one2;
        if (want_ll) {
            for (int b = 0; b < 4; ++b) hapla_log_init(&acc[b]);
        }
        switch (K) {
            case 2: { HAPLA_ACC_P_4WIN_NEON_BODY(2, 3) break; }
            case 3: { HAPLA_ACC_P_4WIN_NEON_BODY(3, 6) break; }
            case 4: { HAPLA_ACC_P_4WIN_NEON_BODY(4, 10) break; }
            case 5: { HAPLA_ACC_P_4WIN_NEON_BODY(5, 15) break; }
            case 6: { HAPLA_ACC_P_4WIN_NEON_BODY(6, 21) break; }
            case 7: { HAPLA_ACC_P_4WIN_NEON_BODY(7, 28) break; }
            case 8: { HAPLA_ACC_P_4WIN_NEON_BODY(8, 36) break; }
            case 9: { HAPLA_ACC_P_4WIN_NEON_BODY(9, 45) break; }
            case 10: { HAPLA_ACC_P_4WIN_NEON_BODY(10, 55) break; }
            case 11: { HAPLA_ACC_P_4WIN_NEON_BODY(11, 66) break; }
            case 12: { HAPLA_ACC_P_4WIN_NEON_BODY(12, 78) break; }
            case 13: { HAPLA_ACC_P_4WIN_NEON_BODY(13, 91) break; }
            case 14: { HAPLA_ACC_P_4WIN_NEON_BODY(14, 105) break; }
            case 15: { HAPLA_ACC_P_4WIN_NEON_BODY(15, 120) break; }
            case 16: { HAPLA_ACC_P_4WIN_NEON_BODY(16, 136) break; }
            default: { HAPLA_ACC_P_4WIN_NEON_BODY(K, kp) break; }
        }
        if (want_ll) {
            double ap[4];
            vst1q_f64(ap, acc_p01); vst1q_f64(ap + 2, acc_p23);
            for (int b = 0; b < 4; ++b) {
                acc[b].prod = ap[b];
                ll4[b] = hapla_log_finish(&acc[b]);
            }
        }
    }

    // 4-window batched ARM64 NEON SQP P accumulation (f32 Hessians for K >= 8)
    static void hapla_acc_P_f32_4win_neon(
            const uint8_t *const *z4, const double *const *p4,
            const double *__restrict Q, const float *__restrict q_out,
            double *const *g4, double *const *H4, float *const *Hf4,
            int *const *obs4, const int *C4, double *ll4,
            ptrdiff_t N, int K, int kp, int want_ll, int has_miss, int c2) {
        const float64x2_t zero2 = vdupq_n_f64(0.0);
        const float64x2_t one2 = vdupq_n_f64(1.0);
        const float64x2_t cap2 = vdupq_n_f64(1e28);
        const float64x2_t tiny2 = vdupq_n_f64(1e-200);
        const float64x2_t tiny150 = vdupq_n_f64(1e-150);
        const float64x2_t lo100 = vdupq_n_f64(1e-100), hi100 = vdupq_n_f64(1e100);
        const float64x2_t lo200 = vdupq_n_f64(1e-200), hi200 = vdupq_n_f64(1e200);
        const uint8_t *z0 = z4[0], *z1 = z4[1], *z2 = z4[2], *z3 = z4[3];
        const double *P0 = p4[0], *P1 = p4[1], *P2 = p4[2], *P3 = p4[3];
        double *G0 = g4[0], *G1 = g4[1], *G2 = g4[2], *G3 = g4[3];
        float *F0 = Hf4[0], *F1 = Hf4[1], *F2 = Hf4[2], *F3 = Hf4[3];
        int *O0 = obs4[0], *O1 = obs4[1], *O2 = obs4[2], *O3 = obs4[3];
        hapla_log_acc acc[4];
        float64x2_t acc_p01 = one2, acc_p23 = one2;
        if (want_ll) {
            for (int b = 0; b < 4; ++b) hapla_log_init(&acc[b]);
        }
        for (ptrdiff_t i0 = 0; i0 < N; i0 += 1024) {
            const ptrdiff_t i1 = i0 + 1024 < N ? i0 + 1024 : N;
            for (int b = 0; b < 4; ++b)
                memset(Hf4[b], 0, (size_t)(c2 ? ((ptrdiff_t)kp + 2 * K) : (ptrdiff_t)C4[b] * kp) * sizeof(float));
            switch (K) {
                case 8: { HAPLA_ACC_P_F32_4WIN_NEON_BODY(8, 36) break; }
                case 9: { HAPLA_ACC_P_F32_4WIN_NEON_BODY(9, 45) break; }
                case 10: { HAPLA_ACC_P_F32_4WIN_NEON_BODY(10, 55) break; }
                case 11: { HAPLA_ACC_P_F32_4WIN_NEON_BODY(11, 66) break; }
                case 12: { HAPLA_ACC_P_F32_4WIN_NEON_BODY(12, 78) break; }
                case 13: { HAPLA_ACC_P_F32_4WIN_NEON_BODY(13, 91) break; }
                case 14: { HAPLA_ACC_P_F32_4WIN_NEON_BODY(14, 105) break; }
                case 15: { HAPLA_ACC_P_F32_4WIN_NEON_BODY(15, 120) break; }
                case 16: { HAPLA_ACC_P_F32_4WIN_NEON_BODY(16, 136) break; }
                default: { HAPLA_ACC_P_F32_4WIN_NEON_BODY(K, kp) break; }
            }
            for (int b = 0; b < 4; ++b) {
                const ptrdiff_t ck = c2 ? ((ptrdiff_t)kp + 2 * K) : (ptrdiff_t)C4[b] * kp;
                double *Hw = H4[b];
                const float *Hf = Hf4[b];
                HAPLA_OMP_SIMD(omp simd)
                for (ptrdiff_t t = 0; t < ck; ++t) Hw[t] += (double)Hf[t];
            }
        }
        if (want_ll) {
            double ap[4];
            vst1q_f64(ap, acc_p01); vst1q_f64(ap + 2, acc_p23);
            for (int b = 0; b < 4; ++b) {
                acc[b].prod = ap[b];
                ll4[b] = hapla_log_finish(&acc[b]);
            }
        }
    }
    #undef HAPLA_ACC_P_4WIN_NEON_BODY
    #undef HAPLA_ACC_P_F32_4WIN_NEON_BODY
    #endif

    #undef HAPLA_P4_DIAG1_F32
    #undef HAPLA_P4_DIAG2_F32
    #undef HAPLA_P4_MISS_F64
    #undef HAPLA_P4_MISS_F32
    #undef HAPLA_P4_SLOW_F64
    #undef HAPLA_P4_SLOW_F32
    #undef HAPLA_P4_UPD_F64
    #undef HAPLA_P4_UPD_F32
    #undef HAPLA_SLOW_P_F64
    #undef HAPLA_SLOW_P_F32
    #undef HAPLA_ACC_P_PAIR_BODY
    #undef HAPLA_ACC_P_F64_BODY
    #undef HAPLA_ACC_P_F32_BODY

    static inline double hapla_acc_P(
            const uint8_t *z, const double *p, const double *Q, const double *q_out,
            double *g_w, double *H_w, int *obs_c, ptrdiff_t N, int K, int kp,
            int missing, int want_ll, int simd) {
        #if HAPLA_AVX512
        if (simd >= 2)
            return hapla_acc_P_avx512(z, p, Q, q_out, g_w, H_w, obs_c, N, K, kp, missing, want_ll);
        #endif
        #if HAPLA_AVX2_FMA
        if (simd >= 1)
            return hapla_acc_P_avx2(z, p, Q, q_out, g_w, H_w, obs_c, N, K, kp, missing, want_ll);
        #endif
        (void)simd;
        return hapla_acc_P_base(z, p, Q, q_out, g_w, H_w, obs_c, N, K, kp, missing, want_ll);
    }

    static inline double hapla_acc_P_f32(
            const uint8_t *z, const double *p, const double *Q, const float *q_out,
            double *g_w, double *H_w, float *H_f, int *obs_c,
            ptrdiff_t N, int C, int K, int kp, int missing, int want_ll, int simd) {
        #if HAPLA_AVX512
        if (simd >= 2)
            return hapla_acc_P_f32_avx512(
                z, p, Q, q_out, g_w, H_w, H_f, obs_c, N, C, K, kp, missing, want_ll);
        #endif
        #if HAPLA_AVX2_FMA
        if (simd >= 1)
            return hapla_acc_P_f32_avx2(
                z, p, Q, q_out, g_w, H_w, H_f, obs_c, N, C, K, kp, missing, want_ll);
        #endif
        (void)simd;
        return hapla_acc_P_f32_base(
            z, p, Q, q_out, g_w, H_w, H_f, obs_c, N, C, K, kp, missing, want_ll);
    }

    static inline void hapla_acc_P_4win(
            const uint8_t *const *z4, const double *const *p4,
            const double *Q, const double *q_out,
            double *const *g4, double *const *H4, int *const *obs4,
            double *ll4, ptrdiff_t N, int K, int kp, int want_ll,
            int has_miss, int c2, int simd) {
        #if HAPLA_AVX512
        if (simd >= 2) {
            hapla_acc_P_4win_avx512(
                z4, p4, Q, q_out, g4, H4, obs4, ll4, N, K, kp, want_ll, has_miss, c2);
            return;
        }
        #endif
        #if HAPLA_AVX2_FMA
        if (simd >= 1) {
            hapla_acc_P_4win_avx2(
                z4, p4, Q, q_out, g4, H4, obs4, ll4, N, K, kp, want_ll, has_miss, c2);
            return;
        }
        #endif
        #if HAPLA_NEON
        if (simd >= 1) {
            hapla_acc_P_4win_neon(
                z4, p4, Q, q_out, g4, H4, obs4, ll4, N, K, kp, want_ll, has_miss, c2);
            return;
        }
        #endif
        (void)z4; (void)p4; (void)Q; (void)q_out; (void)g4; (void)H4;
        (void)obs4; (void)ll4; (void)N; (void)K; (void)kp; (void)want_ll;
        (void)has_miss; (void)c2; (void)simd;
    }

    static inline void hapla_acc_P_f32_4win(
            const uint8_t *const *z4, const double *const *p4,
            const double *Q, const float *q_out,
            double *const *g4, double *const *H4, float *const *Hf4,
            int *const *obs4, const int *C4, double *ll4,
            ptrdiff_t N, int K, int kp, int want_ll, int has_miss, int c2, int simd) {
        #if HAPLA_AVX512
        if (simd >= 2) {
            hapla_acc_P_f32_4win_avx512(
                z4, p4, Q, q_out, g4, H4, Hf4, obs4, C4, ll4, N, K, kp, want_ll, has_miss, c2);
            return;
        }
        #endif
        #if HAPLA_AVX2_FMA
        if (simd >= 1) {
            hapla_acc_P_f32_4win_avx2(
                z4, p4, Q, q_out, g4, H4, Hf4, obs4, C4, ll4, N, K, kp, want_ll, has_miss, c2);
            return;
        }
        #endif
        #if HAPLA_NEON
        if (simd >= 1) {
            hapla_acc_P_f32_4win_neon(
                z4, p4, Q, q_out, g4, H4, Hf4, obs4, C4, ll4, N, K, kp, want_ll, has_miss, c2);
            return;
        }
        #endif
        (void)z4; (void)p4; (void)Q; (void)q_out; (void)g4; (void)H4;
        (void)Hf4; (void)obs4; (void)C4; (void)ll4; (void)N; (void)K; (void)kp;
        (void)want_ll; (void)has_miss; (void)c2; (void)simd;
    }

    // Subnormal-safe single-cluster Q gradient/Hessian fallback when h < 1e-300
    static inline void hapla_acc_Q_slow_f64(
            double *__restrict gi, double *__restrict hi,
            const double *__restrict p0, const double *__restrict po0,
            double sc0, double h, double mult, int KK, int KP) {
        if (!(h > 0.0)) return;
        for (int k = 0; k < KK; ++k) {
            if (p0[k] != 0.0) gi[k] += hapla_cap_f64(mult * (p0[k] / h), 1e150);
        }
        const double rs = sc0 / h;
        const double b = hapla_cap_f64(mult * rs * rs, 1e200);
        hapla_axpy1_f64(hi, po0, b, KP);
    }

    static inline void hapla_acc_Q_slow_f32(
            double *__restrict gi, float *__restrict hi,
            const double *__restrict p0, const float *__restrict po0,
            double sc0, double h, double mult, int KK, int KP) {
        if (!(h > 0.0)) return;
        for (int k = 0; k < KK; ++k) {
            if (p0[k] != 0.0) gi[k] += hapla_cap_f64(mult * (p0[k] / h), 1e150);
        }
        const double rs = sc0 / h;
        const float b = hapla_cap_f32(mult * rs * rs, 1e28);
        hapla_axpy1_f32(hi, po0, b, KP);
    }

    // Deduplicated single-window SQP Q accumulation (f64 and f32, base + AVX2+FMA)
    #define HAPLA_ACC_Q_BODY(H_TYPE, H_PTR_EXPR, CAP, CAST, SLOW_FN, KK_EXPR, KP_EXPR, DOT1, DOT2, AXPY_G1, AXPY_G2, AXPY_H1, AXPY_H2) \
        const int KK = (KK_EXPR), KP = (KP_EXPR);                                       \
        if (!missing && y == NULL && !score) {                                          \
            for (ptrdiff_t i = i0; i < i1; ++i) {                                       \
                const uint8_t c0 = z[2 * i], c1 = z[2 * i + 1];                         \
                const double *qi = Q + i * KK;                                          \
                double *gi = gq + i * KK;                                               \
                H_TYPE *hi = (H_PTR_EXPR);                                              \
                if (c0 == c1) {                                                         \
                    const double *p0 = p + (ptrdiff_t)c0 * KK;                          \
                    const H_TYPE *po0 = p_out + (ptrdiff_t)c0 * KP;                     \
                    const double h = DOT1(p0, qi, KK);                                  \
                    if (h >= 1e-300) {                                                  \
                        const double r = 1.0 / h, rs = p_sc[c0] * r;                    \
                        const double a = hapla_cap_f64(2.0 * wt * r, 1e150);            \
                        const H_TYPE b = CAST(hapla_cap_f64(2.0 * wt * rs * rs, CAP));  \
                        AXPY_G1(gi, p0, a, KK);                                         \
                        AXPY_H1(hi, po0, b, KP);                                        \
                    } else {                                                            \
                        SLOW_FN(gi, hi, p0, po0, p_sc[c0], h, 2.0 * wt, KK, KP);        \
                    }                                                                   \
                } else {                                                                \
                    const double *p0 = p + (ptrdiff_t)c0 * KK;                          \
                    const double *p1 = p + (ptrdiff_t)c1 * KK;                          \
                    const H_TYPE *po0 = p_out + (ptrdiff_t)c0 * KP;                     \
                    const H_TYPE *po1 = p_out + (ptrdiff_t)c1 * KP;                     \
                    double h0, h1;                                                      \
                    DOT2(p0, p1, qi, KK, &h0, &h1);                                     \
                    if (h0 >= 1e-300 && h1 >= 1e-300) {                                 \
                        double r0, r1;                                                  \
                        hapla_inv2(h0, h1, &r0, &r1);                                   \
                        const double a0 = hapla_cap_f64(wt * r0, 1e150);                \
                        const double a1 = hapla_cap_f64(wt * r1, 1e150);                \
                        const double rs0 = p_sc[c0] * r0, rs1 = p_sc[c1] * r1;          \
                        const H_TYPE b0 = CAST(hapla_cap_f64(wt * rs0 * rs0, CAP));     \
                        const H_TYPE b1 = CAST(hapla_cap_f64(wt * rs1 * rs1, CAP));     \
                        AXPY_G2(gi, p0, p1, a0, a1, KK);                                \
                        AXPY_H2(hi, po0, po1, b0, b1, KP);                              \
                    } else {                                                            \
                        SLOW_FN(gi, hi, p0, po0, p_sc[c0], h0, wt, KK, KP);             \
                        SLOW_FN(gi, hi, p1, po1, p_sc[c1], h1, wt, KK, KP);             \
                    }                                                                   \
                }                                                                       \
            }                                                                           \
            return;                                                                     \
        }                                                                               \
        for (ptrdiff_t i = i0; i < i1; ++i) {                                           \
            const int fixed = (y != NULL && y[i] > 0);                                  \
            if (fixed && !score) continue;                                              \
            const uint8_t c0 = z[2 * i], c1 = z[2 * i + 1];                             \
            const int o0 = (!missing || c0 != 255);                                     \
            const int o1 = (!missing || c1 != 255);                                     \
            if (!o0 && !o1) continue;                                                   \
            const double *qi = Q + i * KK;                                              \
            double *gi = gq + i * KK;                                                   \
            H_TYPE *hi = (H_PTR_EXPR);                                                  \
            if (o0 && o1) {                                                             \
                if (c0 == c1) {                                                         \
                    const double *p0 = p + (ptrdiff_t)c0 * KK;                          \
                    const double h = DOT1(p0, qi, KK);                                  \
                    if (score) {                                                        \
                        if (acc_blk != NULL) hapla_log_mul2(acc_blk + (i - i0), h, h);  \
                        else s_ll[i] += 2.0 * wt * log(h);                              \
                    }                                                                   \
                    if (!fixed) {                                                       \
                        const H_TYPE *po0 = p_out + (ptrdiff_t)c0 * KP;                 \
                        if (h >= 1e-300) {                                              \
                            const double r = 1.0 / h, rs = p_sc[c0] * r;                \
                            const double a = hapla_cap_f64(2.0 * wt * r, 1e150);        \
                            const H_TYPE b = CAST(hapla_cap_f64(2.0 * wt * rs * rs, CAP)); \
                            AXPY_G1(gi, p0, a, KK);                                     \
                            AXPY_H1(hi, po0, b, KP);                                    \
                        } else {                                                        \
                            SLOW_FN(gi, hi, p0, po0, p_sc[c0], h, 2.0 * wt, KK, KP);    \
                        }                                                               \
                    }                                                                   \
                } else {                                                                \
                    const double *p0 = p + (ptrdiff_t)c0 * KK;                          \
                    const double *p1 = p + (ptrdiff_t)c1 * KK;                          \
                    double h0, h1;                                                      \
                    DOT2(p0, p1, qi, KK, &h0, &h1);                                     \
                    if (score) {                                                        \
                        if (acc_blk != NULL) {                                          \
                            hapla_log_mul2(acc_blk + (i - i0), h0, h1);                 \
                        } else {                                                        \
                            const double h01 = h0 * h1;                                 \
                            s_ll[i] += wt * (                                           \
                                h0 > 0.0 && h1 > 0.0 && h01 >= 1e-200 && h01 <= 1e200   \
                                ? log(h01) : log(h0) + log(h1));                        \
                        }                                                               \
                    }                                                                   \
                    if (!fixed) {                                                       \
                        const H_TYPE *po0 = p_out + (ptrdiff_t)c0 * KP;                 \
                        const H_TYPE *po1 = p_out + (ptrdiff_t)c1 * KP;                 \
                        if (h0 >= 1e-300 && h1 >= 1e-300) {                             \
                            double r0, r1;                                              \
                            hapla_inv2(h0, h1, &r0, &r1);                               \
                            const double a0 = hapla_cap_f64(wt * r0, 1e150);            \
                            const double a1 = hapla_cap_f64(wt * r1, 1e150);            \
                            const double rs0 = p_sc[c0] * r0, rs1 = p_sc[c1] * r1;      \
                            const H_TYPE b0 = CAST(hapla_cap_f64(wt * rs0 * rs0, CAP)); \
                            const H_TYPE b1 = CAST(hapla_cap_f64(wt * rs1 * rs1, CAP)); \
                            AXPY_G2(gi, p0, p1, a0, a1, KK);                            \
                            AXPY_H2(hi, po0, po1, b0, b1, KP);                          \
                        } else {                                                        \
                            SLOW_FN(gi, hi, p0, po0, p_sc[c0], h0, wt, KK, KP);         \
                            SLOW_FN(gi, hi, p1, po1, p_sc[c1], h1, wt, KK, KP);         \
                        }                                                               \
                    }                                                                   \
                }                                                                       \
            } else {                                                                    \
                const uint8_t c = o0 ? c0 : c1;                                         \
                const double *pc = p + (ptrdiff_t)c * KK;                               \
                const double h = DOT1(pc, qi, KK);                                      \
                if (score) {                                                            \
                    if (acc_blk != NULL) hapla_log_mul1(acc_blk + (i - i0), h);         \
                    else s_ll[i] += wt * log(h);                                        \
                }                                                                       \
                if (!fixed) {                                                           \
                    const H_TYPE *poc = p_out + (ptrdiff_t)c * KP;                      \
                    if (h >= 1e-300) {                                                  \
                        const double r = 1.0 / h, rs = p_sc[c] * r;                     \
                        const double a = hapla_cap_f64(wt * r, 1e150);                  \
                        const H_TYPE b = CAST(hapla_cap_f64(wt * rs * rs, CAP));        \
                        AXPY_G1(gi, pc, a, KK);                                         \
                        AXPY_H1(hi, poc, b, KP);                                        \
                    } else {                                                            \
                        SLOW_FN(gi, hi, pc, poc, p_sc[c], h, wt, KK, KP);               \
                    }                                                                   \
                }                                                                       \
            }                                                                           \
        }

    static void hapla_acc_Q_base(
            const uint8_t *__restrict z, const double *__restrict p,
            const double *__restrict p_out, const double *__restrict p_sc,
            const double *__restrict Q, double *__restrict gq,
            double *__restrict hq, const uint8_t *__restrict y,
            double *__restrict s_ll, hapla_log_acc *__restrict acc_blk,
            ptrdiff_t i0, ptrdiff_t i1, int K, int kp, int missing, double wt, int score) {
        switch (K) {
            case 2: { HAPLA_ACC_Q_BODY(double, hq + i * 3, 1e200, (double), hapla_acc_Q_slow_f64, 2, 3, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_q_f64, hapla_axpy1_f64, hapla_axpy2_q_f64) return; }
            case 3: { HAPLA_ACC_Q_BODY(double, hq + i * 6, 1e200, (double), hapla_acc_Q_slow_f64, 3, 6, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_q_f64, hapla_axpy1_f64, hapla_axpy2_q_f64) return; }
            case 4: { HAPLA_ACC_Q_BODY(double, hq + i * 10, 1e200, (double), hapla_acc_Q_slow_f64, 4, 10, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_q_f64, hapla_axpy1_f64, hapla_axpy2_q_f64) return; }
            case 5: { HAPLA_ACC_Q_BODY(double, hq + i * 15, 1e200, (double), hapla_acc_Q_slow_f64, 5, 15, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_q_f64, hapla_axpy1_f64, hapla_axpy2_q_f64) return; }
            case 6: { HAPLA_ACC_Q_BODY(double, hq + i * 21, 1e200, (double), hapla_acc_Q_slow_f64, 6, 21, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_q_f64, hapla_axpy1_f64, hapla_axpy2_q_f64) return; }
            case 7: { HAPLA_ACC_Q_BODY(double, hq + i * 28, 1e200, (double), hapla_acc_Q_slow_f64, 7, 28, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_q_f64, hapla_axpy1_f64, hapla_axpy2_q_f64) return; }
            default: { HAPLA_ACC_Q_BODY(double, hq + i * KP, 1e200, (double), hapla_acc_Q_slow_f64, K, kp, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_q_f64, hapla_axpy1_f64, hapla_axpy2_q_f64) return; }
        }
    }

    static void hapla_acc_Q_f32_base(
            const uint8_t *__restrict z, const double *__restrict p,
            const float *__restrict p_out, const double *__restrict p_sc,
            const double *__restrict Q, double *__restrict gq,
            float *__restrict hq_blk, const uint8_t *__restrict y,
            double *__restrict s_ll, hapla_log_acc *__restrict acc_blk,
            ptrdiff_t i0, ptrdiff_t i1, int K, int kp, int missing, double wt, int score) {
        switch (K) {
            case 8: { HAPLA_ACC_Q_BODY(float, hq_blk + (i - i0) * 36, 1e28, (float), hapla_acc_Q_slow_f32, 8, 36, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_q_f64, hapla_axpy1_f32, hapla_axpy2_q_f32) return; }
            case 9: { HAPLA_ACC_Q_BODY(float, hq_blk + (i - i0) * 45, 1e28, (float), hapla_acc_Q_slow_f32, 9, 45, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_q_f64, hapla_axpy1_f32, hapla_axpy2_q_f32) return; }
            case 10: { HAPLA_ACC_Q_BODY(float, hq_blk + (i - i0) * 55, 1e28, (float), hapla_acc_Q_slow_f32, 10, 55, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_q_f64, hapla_axpy1_f32, hapla_axpy2_q_f32) return; }
            case 11: { HAPLA_ACC_Q_BODY(float, hq_blk + (i - i0) * 66, 1e28, (float), hapla_acc_Q_slow_f32, 11, 66, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_q_f64, hapla_axpy1_f32, hapla_axpy2_q_f32) return; }
            case 12: { HAPLA_ACC_Q_BODY(float, hq_blk + (i - i0) * 78, 1e28, (float), hapla_acc_Q_slow_f32, 12, 78, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_q_f64, hapla_axpy1_f32, hapla_axpy2_q_f32) return; }
            case 13: { HAPLA_ACC_Q_BODY(float, hq_blk + (i - i0) * 91, 1e28, (float), hapla_acc_Q_slow_f32, 13, 91, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_q_f64, hapla_axpy1_f32, hapla_axpy2_q_f32) return; }
            case 14: { HAPLA_ACC_Q_BODY(float, hq_blk + (i - i0) * 105, 1e28, (float), hapla_acc_Q_slow_f32, 14, 105, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_q_f64, hapla_axpy1_f32, hapla_axpy2_q_f32) return; }
            case 15: { HAPLA_ACC_Q_BODY(float, hq_blk + (i - i0) * 120, 1e28, (float), hapla_acc_Q_slow_f32, 15, 120, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_q_f64, hapla_axpy1_f32, hapla_axpy2_q_f32) return; }
            case 16: { HAPLA_ACC_Q_BODY(float, hq_blk + (i - i0) * 136, 1e28, (float), hapla_acc_Q_slow_f32, 16, 136, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_q_f64, hapla_axpy1_f32, hapla_axpy2_q_f32) return; }
            default: { HAPLA_ACC_Q_BODY(float, hq_blk + (i - i0) * KP, 1e28, (float), hapla_acc_Q_slow_f32, K, kp, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_q_f64, hapla_axpy1_f32, hapla_axpy2_q_f32) return; }
        }
    }

    #define HAPLA_Q4_MISS_LOOP(H_TYPE_, CAP_, CAP_FN_, SLOW_FN_, KK_, KP_, DOT1_, DOT2_, AXPY_G1_, AXPY_G2_, AXPY_H1_, AXPY_H2_) do { \
        const uint8_t as_[4] = {a0, a1, a2, a3}, bs_[4] = {b0, b1, b2, b3}; \
        const double *ps_[4] = {P0, P1, P2, P3}; \
        const H_TYPE_ *os_[4] = {O0, O1, O2, O3}; \
        const double *ss_[4] = {S0, S1, S2, S3}; \
        for (int b_ = 0; b_ < 4; ++b_) { \
            const uint8_t ca_ = as_[b_], cb_ = bs_[b_]; \
            const double wb_ = wt4[b_]; \
            if (ca_ != 255 && cb_ != 255) { \
                if (ca_ == cb_) { \
                    const double *p0_ = ps_[b_] + (ptrdiff_t)ca_ * (KK_); \
                    const double h_ = DOT1_(p0_, qi, (KK_)); \
                    if (score) { \
                        if (acc_blk != NULL) hapla_log_mul2(acc_blk + (i - i0), h_, h_); \
                        else s_ll[i] += 2.0 * wb_ * log(h_); \
                    } \
                    if (!fixed) { \
                        const H_TYPE_ *o0_ = os_[b_] + (ptrdiff_t)ca_ * (KP_); \
                        if (h_ >= 1e-300) { \
                            const double r_ = 1.0 / h_, rs_ = ss_[b_][ca_] * r_; \
                            AXPY_G1_(gi, p0_, hapla_cap_f64(2.0 * wb_ * r_, 1e150), (KK_)); \
                            AXPY_H1_(hi, o0_, CAP_FN_(2.0 * wb_ * rs_ * rs_, (CAP_)), (KP_)); \
                        } else { \
                            SLOW_FN_(gi, hi, p0_, o0_, ss_[b_][ca_], h_, 2.0 * wb_, (KK_), (KP_)); \
                        } \
                    } \
                } else { \
                    const double *p0_ = ps_[b_] + (ptrdiff_t)ca_ * (KK_); \
                    const double *p1_ = ps_[b_] + (ptrdiff_t)cb_ * (KK_); \
                    double h0_, h1_; \
                    DOT2_(p0_, p1_, qi, (KK_), &h0_, &h1_); \
                    if (score) { \
                        if (acc_blk != NULL) hapla_log_mul2(acc_blk + (i - i0), h0_, h1_); \
                        else { \
                            const double h01_ = h0_ * h1_; \
                            s_ll[i] += wb_ * ( \
                                h0_ > 0.0 && h1_ > 0.0 && h01_ >= 1e-200 && h01_ <= 1e200 \
                                ? log(h01_) : log(h0_) + log(h1_)); \
                        } \
                    } \
                    if (!fixed) { \
                        const H_TYPE_ *o0_ = os_[b_] + (ptrdiff_t)ca_ * (KP_); \
                        const H_TYPE_ *o1_ = os_[b_] + (ptrdiff_t)cb_ * (KP_); \
                        if (h0_ >= 1e-300 && h1_ >= 1e-300) { \
                            double r0_, r1_; \
                            hapla_inv2(h0_, h1_, &r0_, &r1_); \
                            const double rs0_ = ss_[b_][ca_] * r0_, rs1_ = ss_[b_][cb_] * r1_; \
                            AXPY_G2_( \
                                gi, p0_, p1_, \
                                hapla_cap_f64(wb_ * r0_, 1e150), \
                                hapla_cap_f64(wb_ * r1_, 1e150), (KK_)); \
                            AXPY_H2_(hi, o0_, o1_, \
                                CAP_FN_(wb_ * rs0_ * rs0_, (CAP_)), \
                                CAP_FN_(wb_ * rs1_ * rs1_, (CAP_)), (KP_)); \
                        } else { \
                            SLOW_FN_(gi, hi, p0_, o0_, ss_[b_][ca_], h0_, wb_, (KK_), (KP_)); \
                            SLOW_FN_(gi, hi, p1_, o1_, ss_[b_][cb_], h1_, wb_, (KK_), (KP_)); \
                        } \
                    } \
                } \
            } else if (ca_ != 255 || cb_ != 255) { \
                const uint8_t cc_ = ca_ != 255 ? ca_ : cb_; \
                const double *pc_ = ps_[b_] + (ptrdiff_t)cc_ * (KK_); \
                const double h_ = DOT1_(pc_, qi, (KK_)); \
                if (score) { \
                    if (acc_blk != NULL) hapla_log_mul1(acc_blk + (i - i0), h_); \
                    else s_ll[i] += wb_ * log(h_); \
                } \
                if (!fixed) { \
                    const H_TYPE_ *oc_ = os_[b_] + (ptrdiff_t)cc_ * (KP_); \
                    if (h_ >= 1e-300) { \
                        const double r_ = 1.0 / h_, rs_ = ss_[b_][cc_] * r_; \
                        AXPY_G1_(gi, pc_, hapla_cap_f64(wb_ * r_, 1e150), (KK_)); \
                        AXPY_H1_(hi, oc_, CAP_FN_(wb_ * rs_ * rs_, (CAP_)), (KP_)); \
                    } else { \
                        SLOW_FN_(gi, hi, pc_, oc_, ss_[b_][cc_], h_, wb_, (KK_), (KP_)); \
                    } \
                } \
            } \
        } \
    } while (0)

    #define HAPLA_Q4_SLOW_LOOP(gi_, hi_, KK_, KP_, CAP_, CAP_FN_, AXPY_G1_, AXPY_G2_, AXPY_H1_, AXPY_H2_, SLOW_FN_) do { \
        const uint8_t as_[4] = {a0, a1, a2, a3}, bs_[4] = {b0, b1, b2, b3}; \
        for (int b_ = 0; b_ < 4; ++b_) { \
            const double wb_ = wt4[b_]; \
            if (as_[b_] == bs_[b_]) { \
                if (ha[b_] >= 1e-300) { \
                    const double r0_ = 1.0 / ha[b_], rs0_ = sas[b_] * r0_; \
                    AXPY_G1_((gi_), pas[b_], hapla_cap_f64(2.0 * wb_ * r0_, 1e150), (KK_)); \
                    AXPY_H1_((hi_), oas[b_], CAP_FN_(2.0 * wb_ * rs0_ * rs0_, (CAP_)), (KP_)); \
                } else { \
                    SLOW_FN_((gi_), (hi_), pas[b_], oas[b_], sas[b_], ha[b_], 2.0 * wb_, (KK_), (KP_)); \
                } \
            } else if (ha[b_] >= 1e-300 && hb[b_] >= 1e-300) { \
                double r0_, r1_; \
                hapla_inv2(ha[b_], hb[b_], &r0_, &r1_); \
                const double rs0_ = sas[b_] * r0_, rs1_ = sbs[b_] * r1_; \
                AXPY_G2_( \
                    (gi_), pas[b_], pbs[b_], \
                    hapla_cap_f64(wb_ * r0_, 1e150), \
                    hapla_cap_f64(wb_ * r1_, 1e150), (KK_)); \
                AXPY_H2_((hi_), oas[b_], obs[b_], \
                    CAP_FN_(wb_ * rs0_ * rs0_, (CAP_)), CAP_FN_(wb_ * rs1_ * rs1_, (CAP_)), (KP_)); \
            } else { \
                SLOW_FN_((gi_), (hi_), pas[b_], oas[b_], sas[b_], ha[b_], wb_, (KK_), (KP_)); \
                SLOW_FN_((gi_), (hi_), pbs[b_], obs[b_], sbs[b_], hb[b_], wb_, (KK_), (KP_)); \
            } \
        } \
    } while (0)

    #if HAPLA_AVX2_FMA || HAPLA_AVX512
    // Helper macro: update one sample's log-likelihood accumulator across 4 windows from hprod
    #define HAPLA_Q_LL4(hprod_, hva_, hvb_, ok_range_, ac_) do { \
        const __m128d plo_ = _mm256_castpd256_pd128(hprod_); \
        const __m128d phi_ = _mm256_extractf128_pd((hprod_), 1); \
        const __m128d p2_ = _mm_mul_pd(plo_, phi_); \
        const double hp4_ = _mm_cvtsd_f64(_mm_mul_sd(p2_, _mm_unpackhi_pd(p2_, p2_))); \
        if (__builtin_expect((ok_range_) && hp4_ >= 1e-100 && hp4_ <= 1e100, 1)) { \
            const double np_ = (ac_)->prod * hp4_; \
            (ac_)->prod = np_; \
            if (__builtin_expect(!(np_ >= 1e-200 && np_ <= 1e200), 0)) hapla_log_renorm(ac_); \
        } else { \
            double ha_[4], hb_[4]; \
            _mm256_storeu_pd(ha_, (hva_)); \
            _mm256_storeu_pd(hb_, (hvb_)); \
            for (int b_ = 0; b_ < 4; ++b_) hapla_log_mul2((ac_), ha_[b_], hb_[b_]); \
        } \
    } while (0)

    // Branchless homozygous Hessian cap matching HAPLA_ACC_Q_BODY's min(2*wt*rs^2, CAP)
    #define HAPLA_Q4_WEIGHTS_F64(wv_, rsa_, rsb_, cap4_, a0_, b0_, a1_, b1_, a2_, b2_, a3_, b3_, wa_, wb_) do { \
        const __m256d eq_ = _mm256_castsi256_pd(_mm256_set_epi64x( \
            -(int64_t)((a3_) == (b3_)), -(int64_t)((a2_) == (b2_)), \
            -(int64_t)((a1_) == (b1_)), -(int64_t)((a0_) == (b0_)))); \
        const __m256d wa0_ = _mm256_min_pd(_mm256_mul_pd(_mm256_mul_pd((wv_), (rsa_)), (rsa_)), (cap4_)); \
        const __m256d wb0_ = _mm256_min_pd(_mm256_mul_pd(_mm256_mul_pd((wv_), (rsb_)), (rsb_)), (cap4_)); \
        const __m256d wav_ = _mm256_blendv_pd(wa0_, _mm256_min_pd(_mm256_add_pd(wa0_, wb0_), (cap4_)), eq_); \
        const __m256d wbv_ = _mm256_andnot_pd(eq_, wb0_); \
        _mm256_storeu_pd((wa_), wav_); \
        _mm256_storeu_pd((wb_), wbv_); \
    } while (0)

    #define HAPLA_Q4_WEIGHTS_F32(wv_, rsa_, rsb_, cap4_, a0_, b0_, a1_, b1_, a2_, b2_, a3_, b3_, wa_, wb_) do { \
        const __m256d eq_ = _mm256_castsi256_pd(_mm256_set_epi64x( \
            -(int64_t)((a3_) == (b3_)), -(int64_t)((a2_) == (b2_)), \
            -(int64_t)((a1_) == (b1_)), -(int64_t)((a0_) == (b0_)))); \
        const __m256d wa0_ = _mm256_min_pd(_mm256_mul_pd(_mm256_mul_pd((wv_), (rsa_)), (rsa_)), (cap4_)); \
        const __m256d wb0_ = _mm256_min_pd(_mm256_mul_pd(_mm256_mul_pd((wv_), (rsb_)), (rsb_)), (cap4_)); \
        const __m256d wav_ = _mm256_blendv_pd(wa0_, _mm256_min_pd(_mm256_add_pd(wa0_, wb0_), (cap4_)), eq_); \
        const __m256d wbv_ = _mm256_andnot_pd(eq_, wb0_); \
        _mm_storeu_ps((wa_), _mm256_cvtpd_ps(wav_)); \
        _mm_storeu_ps((wb_), _mm256_cvtpd_ps(wbv_)); \
    } while (0)

    #define HAPLA_ACC_Q_4WIN_X86_BODY(H_TYPE, H_PTR_EXPR, CAP_LIT, CAP_FN, WEIGHTS_MAC, SLOW_FN, KK_EXPR, KP_EXPR, DOT1, DOT2, DOT4, AXPY_G1, AXPY_G2, AXPY_H1, AXPY_H2, AXPY8_G, AXPY8_H) \
        const int KK = (KK_EXPR), KP = (KP_EXPR); \
        const __m256d wv = _mm256_loadu_pd(wt4); \
        for (ptrdiff_t i = i0; i < i1; ++i) { \
            const int fixed = (y != NULL && y[i] > 0); \
            if (fixed && !score) continue; \
            const double *qi = Q + i * KK; \
            double *gi = gq + i * KK; \
            H_TYPE *hi = (H_PTR_EXPR); \
            const uint8_t a0 = z0[2 * i], b0 = z0[2 * i + 1]; \
            const uint8_t a1 = z1[2 * i], b1 = z1[2 * i + 1]; \
            const uint8_t a2 = z2[2 * i], b2 = z2[2 * i + 1]; \
            const uint8_t a3 = z3[2 * i], b3 = z3[2 * i + 1]; \
            if (__builtin_expect(has_miss && HAPLA_ANY_MISS8(a0, b0, a1, b1, a2, b2, a3, b3), 0)) { \
                HAPLA_Q4_MISS_LOOP(H_TYPE, CAP_LIT, CAP_FN, SLOW_FN, KK, KP, \
                    DOT1, DOT2, AXPY_G1, AXPY_G2, AXPY_H1, AXPY_H2); \
                continue; \
            } \
            const double *pa0 = P0 + (ptrdiff_t)a0 * KK, *pb0 = P0 + (ptrdiff_t)b0 * KK; \
            const double *pa1 = P1 + (ptrdiff_t)a1 * KK, *pb1 = P1 + (ptrdiff_t)b1 * KK; \
            const double *pa2 = P2 + (ptrdiff_t)a2 * KK, *pb2 = P2 + (ptrdiff_t)b2 * KK; \
            const double *pa3 = P3 + (ptrdiff_t)a3 * KK, *pb3 = P3 + (ptrdiff_t)b3 * KK; \
            const __m256d hva = DOT4(pa0, pa1, pa2, pa3, qi, KK); \
            const __m256d hvb = DOT4(pb0, pb1, pb2, pb3, qi, KK); \
            const __m256d hprod = _mm256_mul_pd(hva, hvb); \
            const int ok = _mm256_movemask_pd(_mm256_and_pd( \
                _mm256_and_pd(_mm256_cmp_pd(hprod, tiny200, _CMP_GE_OQ), \
                              _mm256_cmp_pd(_mm256_min_pd(hva, hvb), tiny300, _CMP_GE_OQ)), \
                _mm256_cmp_pd(_mm256_max_pd(hva, hvb), hi10, _CMP_LE_OQ))) == 0xF; \
            if (score) { \
                if (acc_blk != NULL) { \
                    HAPLA_Q_LL4(hprod, hva, hvb, ok, acc_blk + (i - i0)); \
                } else { \
                    double ha_[4], hb_[4]; \
                    _mm256_storeu_pd(ha_, hva); _mm256_storeu_pd(hb_, hvb); \
                    double ls_ = 0.0; \
                    for (int b_ = 0; b_ < 4; ++b_) { \
                        const double hp_ = ha_[b_] * hb_[b_]; \
                        if (__builtin_expect(ok && hp_ >= 1e-200 && hp_ <= 1e200, 1)) \
                            ls_ += wt4[b_] * log(hp_); \
                        else \
                            ls_ += wt4[b_] * (log(ha_[b_]) + log(hb_[b_])); \
                    } \
                    s_ll[i] += ls_; \
                } \
            } \
            if (fixed) continue; \
            const H_TYPE *oa0 = O0 + (ptrdiff_t)a0 * KP, *ob0 = O0 + (ptrdiff_t)b0 * KP; \
            const H_TYPE *oa1 = O1 + (ptrdiff_t)a1 * KP, *ob1 = O1 + (ptrdiff_t)b1 * KP; \
            const H_TYPE *oa2 = O2 + (ptrdiff_t)a2 * KP, *ob2 = O2 + (ptrdiff_t)b2 * KP; \
            const H_TYPE *oa3 = O3 + (ptrdiff_t)a3 * KP, *ob3 = O3 + (ptrdiff_t)b3 * KP; \
            if (__builtin_expect(!ok, 0)) { \
                double ha[4], hb[4]; \
                _mm256_storeu_pd(ha, hva); _mm256_storeu_pd(hb, hvb); \
                const double *pas[4] = {pa0, pa1, pa2, pa3}, *pbs[4] = {pb0, pb1, pb2, pb3}; \
                const H_TYPE *oas[4] = {oa0, oa1, oa2, oa3}, *obs[4] = {ob0, ob1, ob2, ob3}; \
                const double sas[4] = {S0[a0], S1[a1], S2[a2], S3[a3]}; \
                const double sbs[4] = {S0[b0], S1[b1], S2[b2], S3[b3]}; \
                HAPLA_Q4_SLOW_LOOP( \
                    gi, hi, KK, KP, CAP_LIT, CAP_FN, \
                    AXPY_G1, AXPY_G2, AXPY_H1, AXPY_H2, SLOW_FN); \
                continue; \
            } \
            const __m256d inv = _mm256_div_pd(one4, hprod); \
            const __m256d rva0 = _mm256_mul_pd(hvb, inv); \
            const __m256d rvb0 = _mm256_mul_pd(hva, inv); \
            const __m256d rsa = _mm256_mul_pd(_mm256_set_pd(S3[a3], S2[a2], S1[a1], S0[a0]), rva0); \
            const __m256d rsb = _mm256_mul_pd(_mm256_set_pd(S3[b3], S2[b2], S1[b1], S0[b0]), rvb0); \
            double ra[4], rb[4]; \
            H_TYPE wa[4], wb[4]; \
            _mm256_storeu_pd(ra, _mm256_min_pd(_mm256_mul_pd(wv, rva0), gcap4)); \
            _mm256_storeu_pd(rb, _mm256_min_pd(_mm256_mul_pd(wv, rvb0), gcap4)); \
            WEIGHTS_MAC(wv, rsa, rsb, cap4, a0, b0, a1, b1, a2, b2, a3, b3, wa, wb); \
            AXPY8_G(gi, pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3, ra, rb, KK); \
            AXPY8_H(hi, oa0, oa1, oa2, oa3, ob0, ob1, ob2, ob3, wa, wb, KP); \
        }
    #endif

    #if HAPLA_AVX2_FMA
    HAPLA_TARGET_AVX2_FMA
    static void hapla_acc_Q_avx2(
            const uint8_t *__restrict z, const double *__restrict p,
            const double *__restrict p_out, const double *__restrict p_sc,
            const double *__restrict Q, double *__restrict gq,
            double *__restrict hq, const uint8_t *__restrict y,
            double *__restrict s_ll, hapla_log_acc *__restrict acc_blk,
            ptrdiff_t i0, ptrdiff_t i1, int K, int kp, int missing, double wt, int score) {
        switch (K) {
            case 2: { HAPLA_ACC_Q_BODY(double, hq + i * 3, 1e200, (double), hapla_acc_Q_slow_f64, 2, 3, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2) return; }
            case 3: { HAPLA_ACC_Q_BODY(double, hq + i * 6, 1e200, (double), hapla_acc_Q_slow_f64, 3, 6, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2) return; }
            case 4: { HAPLA_ACC_Q_BODY(double, hq + i * 10, 1e200, (double), hapla_acc_Q_slow_f64, 4, 10, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2) return; }
            case 5: { HAPLA_ACC_Q_BODY(double, hq + i * 15, 1e200, (double), hapla_acc_Q_slow_f64, 5, 15, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2) return; }
            case 6: { HAPLA_ACC_Q_BODY(double, hq + i * 21, 1e200, (double), hapla_acc_Q_slow_f64, 6, 21, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2) return; }
            case 7: { HAPLA_ACC_Q_BODY(double, hq + i * 28, 1e200, (double), hapla_acc_Q_slow_f64, 7, 28, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2) return; }
            default: { HAPLA_ACC_Q_BODY(double, hq + i * KP, 1e200, (double), hapla_acc_Q_slow_f64, K, kp, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2) return; }
        }
    }

    HAPLA_TARGET_AVX2_FMA
    static void hapla_acc_Q_f32_avx2(
            const uint8_t *__restrict z, const double *__restrict p,
            const float *__restrict p_out, const double *__restrict p_sc,
            const double *__restrict Q, double *__restrict gq,
            float *__restrict hq_blk, const uint8_t *__restrict y,
            double *__restrict s_ll, hapla_log_acc *__restrict acc_blk,
            ptrdiff_t i0, ptrdiff_t i1, int K, int kp, int missing, double wt, int score) {
        switch (K) {
            case 8: { HAPLA_ACC_Q_BODY(float, hq_blk + (i - i0) * 36, 1e28, (float), hapla_acc_Q_slow_f32, 8, 36, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_q_f32_avx2) return; }
            case 9: { HAPLA_ACC_Q_BODY(float, hq_blk + (i - i0) * 45, 1e28, (float), hapla_acc_Q_slow_f32, 9, 45, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_q_f32_avx2) return; }
            case 10: { HAPLA_ACC_Q_BODY(float, hq_blk + (i - i0) * 55, 1e28, (float), hapla_acc_Q_slow_f32, 10, 55, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_q_f32_avx2) return; }
            case 11: { HAPLA_ACC_Q_BODY(float, hq_blk + (i - i0) * 66, 1e28, (float), hapla_acc_Q_slow_f32, 11, 66, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_q_f32_avx2) return; }
            case 12: { HAPLA_ACC_Q_BODY(float, hq_blk + (i - i0) * 78, 1e28, (float), hapla_acc_Q_slow_f32, 12, 78, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_q_f32_avx2) return; }
            case 13: { HAPLA_ACC_Q_BODY(float, hq_blk + (i - i0) * 91, 1e28, (float), hapla_acc_Q_slow_f32, 13, 91, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_q_f32_avx2) return; }
            case 14: { HAPLA_ACC_Q_BODY(float, hq_blk + (i - i0) * 105, 1e28, (float), hapla_acc_Q_slow_f32, 14, 105, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_q_f32_avx2) return; }
            case 15: { HAPLA_ACC_Q_BODY(float, hq_blk + (i - i0) * 120, 1e28, (float), hapla_acc_Q_slow_f32, 15, 120, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_q_f32_avx2) return; }
            case 16: { HAPLA_ACC_Q_BODY(float, hq_blk + (i - i0) * 136, 1e28, (float), hapla_acc_Q_slow_f32, 16, 136, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_q_f32_avx2) return; }
            default: { HAPLA_ACC_Q_BODY(float, hq_blk + (i - i0) * KP, 1e28, (float), hapla_acc_Q_slow_f32, K, kp, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_q_f32_avx2) return; }
        }
    }

    // 4-window fused vdivpd AVX2+FMA SQP Q accumulation (f64): keeps gq[i] & hq[i] in registers
    HAPLA_TARGET_AVX2_FMA
    static void hapla_acc_Q_4win_avx2(
            const uint8_t *const *z4, const double *const *p4,
            const double *const *o4, const double *const *s4,
            const double *__restrict Q, double *__restrict gq,
            double *__restrict hq, const uint8_t *__restrict y,
            double *__restrict s_ll, hapla_log_acc *__restrict acc_blk,
            const double *__restrict wt4,
            ptrdiff_t i0, ptrdiff_t i1, int K, int kp, int score, int has_miss) {
        const __m256d one4 = _mm256_set1_pd(1.0);
        const __m256d cap4 = _mm256_set1_pd(1e200);
        const __m256d tiny200 = _mm256_set1_pd(1e-200);
        const __m256d tiny300 = _mm256_set1_pd(1e-300);
        const __m256d hi10 = _mm256_set1_pd(1e10);
        const __m256d gcap4 = _mm256_set1_pd(1e150);
        const uint8_t *z0 = z4[0], *z1 = z4[1], *z2 = z4[2], *z3 = z4[3];
        const double *P0 = p4[0], *P1 = p4[1], *P2 = p4[2], *P3 = p4[3];
        const double *O0 = o4[0], *O1 = o4[1], *O2 = o4[2], *O3 = o4[3];
        const double *S0 = s4[0], *S1 = s4[1], *S2 = s4[2], *S3 = s4[3];
        switch (K) {
            case 2: { HAPLA_ACC_Q_4WIN_X86_BODY(double, hq + i * 3, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64, hapla_acc_Q_slow_f64, 2, 3, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy8_f64_avx2, hapla_axpy8_f64_avx2) return; }
            case 3: { HAPLA_ACC_Q_4WIN_X86_BODY(double, hq + i * 6, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64, hapla_acc_Q_slow_f64, 3, 6, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy8_f64_avx2, hapla_axpy8_f64_avx2) return; }
            case 4: { HAPLA_ACC_Q_4WIN_X86_BODY(double, hq + i * 10, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64, hapla_acc_Q_slow_f64, 4, 10, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy8_f64_avx2, hapla_axpy8_f64_avx2) return; }
            case 5: { HAPLA_ACC_Q_4WIN_X86_BODY(double, hq + i * 15, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64, hapla_acc_Q_slow_f64, 5, 15, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy8_f64_avx2, hapla_axpy8_f64_avx2) return; }
            case 6: { HAPLA_ACC_Q_4WIN_X86_BODY(double, hq + i * 21, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64, hapla_acc_Q_slow_f64, 6, 21, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy8_f64_avx2, hapla_axpy8_f64_avx2) return; }
            case 7: { HAPLA_ACC_Q_4WIN_X86_BODY(double, hq + i * 28, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64, hapla_acc_Q_slow_f64, 7, 28, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy8_f64_avx2, hapla_axpy8_f64_avx2) return; }
            case 8: { HAPLA_ACC_Q_4WIN_X86_BODY(double, hq + i * 36, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64, hapla_acc_Q_slow_f64, 8, 36, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy8_f64_avx2, hapla_axpy8_f64_avx2) return; }
            case 9: { HAPLA_ACC_Q_4WIN_X86_BODY(double, hq + i * 45, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64, hapla_acc_Q_slow_f64, 9, 45, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy8_f64_avx2, hapla_axpy8_f64_avx2) return; }
            case 10: { HAPLA_ACC_Q_4WIN_X86_BODY(double, hq + i * 55, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64, hapla_acc_Q_slow_f64, 10, 55, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy8_f64_avx2, hapla_axpy8_f64_avx2) return; }
            case 11: { HAPLA_ACC_Q_4WIN_X86_BODY(double, hq + i * 66, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64, hapla_acc_Q_slow_f64, 11, 66, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy8_f64_avx2, hapla_axpy8_f64_avx2) return; }
            case 12: { HAPLA_ACC_Q_4WIN_X86_BODY(double, hq + i * 78, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64, hapla_acc_Q_slow_f64, 12, 78, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy8_f64_avx2, hapla_axpy8_f64_avx2) return; }
            case 13: { HAPLA_ACC_Q_4WIN_X86_BODY(double, hq + i * 91, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64, hapla_acc_Q_slow_f64, 13, 91, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy8_f64_avx2, hapla_axpy8_f64_avx2) return; }
            case 14: { HAPLA_ACC_Q_4WIN_X86_BODY(double, hq + i * 105, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64, hapla_acc_Q_slow_f64, 14, 105, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy8_f64_avx2, hapla_axpy8_f64_avx2) return; }
            case 15: { HAPLA_ACC_Q_4WIN_X86_BODY(double, hq + i * 120, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64, hapla_acc_Q_slow_f64, 15, 120, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy8_f64_avx2, hapla_axpy8_f64_avx2) return; }
            case 16: { HAPLA_ACC_Q_4WIN_X86_BODY(double, hq + i * 136, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64, hapla_acc_Q_slow_f64, 16, 136, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy8_f64_avx2, hapla_axpy8_f64_avx2) return; }
            default: { HAPLA_ACC_Q_4WIN_X86_BODY(double, hq + i * KP, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64, hapla_acc_Q_slow_f64, K, kp, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy8_f64_avx2, hapla_axpy8_f64_avx2) return; }
        }
    }

    // 4-window fused vdivpd AVX2+FMA SQP Q accumulation (f32 Hessians for K >= 8)
    HAPLA_TARGET_AVX2_FMA
    static void hapla_acc_Q_f32_4win_avx2(
            const uint8_t *const *z4, const double *const *p4,
            const float *const *o4, const double *const *s4,
            const double *__restrict Q, double *__restrict gq,
            float *__restrict hq_blk, const uint8_t *__restrict y,
            double *__restrict s_ll, hapla_log_acc *__restrict acc_blk,
            const double *__restrict wt4,
            ptrdiff_t i0, ptrdiff_t i1, int K, int kp, int score, int has_miss) {
        const __m256d one4 = _mm256_set1_pd(1.0);
        const __m256d cap4 = _mm256_set1_pd(1e28);
        const __m256d tiny200 = _mm256_set1_pd(1e-200);
        const __m256d tiny300 = _mm256_set1_pd(1e-300);
        const __m256d hi10 = _mm256_set1_pd(1e10);
        const __m256d gcap4 = _mm256_set1_pd(1e150);
        const uint8_t *z0 = z4[0], *z1 = z4[1], *z2 = z4[2], *z3 = z4[3];
        const double *P0 = p4[0], *P1 = p4[1], *P2 = p4[2], *P3 = p4[3];
        const float *O0 = o4[0], *O1 = o4[1], *O2 = o4[2], *O3 = o4[3];
        const double *S0 = s4[0], *S1 = s4[1], *S2 = s4[2], *S3 = s4[3];
        switch (K) {
            case 8: { HAPLA_ACC_Q_4WIN_X86_BODY(float, hq_blk + (i - i0) * 36, 1e28, hapla_cap_f32, HAPLA_Q4_WEIGHTS_F32, hapla_acc_Q_slow_f32, 8, 36, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_q_f32_avx2, hapla_axpy8_f64_avx2, hapla_axpy8_f32_avx2) return; }
            case 9: { HAPLA_ACC_Q_4WIN_X86_BODY(float, hq_blk + (i - i0) * 45, 1e28, hapla_cap_f32, HAPLA_Q4_WEIGHTS_F32, hapla_acc_Q_slow_f32, 9, 45, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_q_f32_avx2, hapla_axpy8_f64_avx2, hapla_axpy8_f32_avx2) return; }
            case 10: { HAPLA_ACC_Q_4WIN_X86_BODY(float, hq_blk + (i - i0) * 55, 1e28, hapla_cap_f32, HAPLA_Q4_WEIGHTS_F32, hapla_acc_Q_slow_f32, 10, 55, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_q_f32_avx2, hapla_axpy8_f64_avx2, hapla_axpy8_f32_avx2) return; }
            case 11: { HAPLA_ACC_Q_4WIN_X86_BODY(float, hq_blk + (i - i0) * 66, 1e28, hapla_cap_f32, HAPLA_Q4_WEIGHTS_F32, hapla_acc_Q_slow_f32, 11, 66, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_q_f32_avx2, hapla_axpy8_f64_avx2, hapla_axpy8_f32_avx2) return; }
            case 12: { HAPLA_ACC_Q_4WIN_X86_BODY(float, hq_blk + (i - i0) * 78, 1e28, hapla_cap_f32, HAPLA_Q4_WEIGHTS_F32, hapla_acc_Q_slow_f32, 12, 78, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_q_f32_avx2, hapla_axpy8_f64_avx2, hapla_axpy8_f32_avx2) return; }
            case 13: { HAPLA_ACC_Q_4WIN_X86_BODY(float, hq_blk + (i - i0) * 91, 1e28, hapla_cap_f32, HAPLA_Q4_WEIGHTS_F32, hapla_acc_Q_slow_f32, 13, 91, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_q_f32_avx2, hapla_axpy8_f64_avx2, hapla_axpy8_f32_avx2) return; }
            case 14: { HAPLA_ACC_Q_4WIN_X86_BODY(float, hq_blk + (i - i0) * 105, 1e28, hapla_cap_f32, HAPLA_Q4_WEIGHTS_F32, hapla_acc_Q_slow_f32, 14, 105, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_q_f32_avx2, hapla_axpy8_f64_avx2, hapla_axpy8_f32_avx2) return; }
            case 15: { HAPLA_ACC_Q_4WIN_X86_BODY(float, hq_blk + (i - i0) * 120, 1e28, hapla_cap_f32, HAPLA_Q4_WEIGHTS_F32, hapla_acc_Q_slow_f32, 15, 120, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_q_f32_avx2, hapla_axpy8_f64_avx2, hapla_axpy8_f32_avx2) return; }
            case 16: { HAPLA_ACC_Q_4WIN_X86_BODY(float, hq_blk + (i - i0) * 136, 1e28, hapla_cap_f32, HAPLA_Q4_WEIGHTS_F32, hapla_acc_Q_slow_f32, 16, 136, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_q_f32_avx2, hapla_axpy8_f64_avx2, hapla_axpy8_f32_avx2) return; }
            default: { HAPLA_ACC_Q_4WIN_X86_BODY(float, hq_blk + (i - i0) * KP, 1e28, hapla_cap_f32, HAPLA_Q4_WEIGHTS_F32, hapla_acc_Q_slow_f32, K, kp, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_q_f64_avx2, hapla_axpy1_f32_avx2, hapla_axpy2_q_f32_avx2, hapla_axpy8_f64_avx2, hapla_axpy8_f32_avx2) return; }
        }
    }
    #endif

    #if HAPLA_AVX512
    HAPLA_TARGET_AVX512
    static void hapla_acc_Q_avx512(
            const uint8_t *__restrict z, const double *__restrict p,
            const double *__restrict p_out, const double *__restrict p_sc,
            const double *__restrict Q, double *__restrict gq,
            double *__restrict hq, const uint8_t *__restrict y,
            double *__restrict s_ll, hapla_log_acc *__restrict acc_blk,
            ptrdiff_t i0, ptrdiff_t i1, int K, int kp, int missing, double wt, int score) {
        switch (K) {
            case 2: { HAPLA_ACC_Q_BODY(double, hq + i * 3, 1e200, (double), hapla_acc_Q_slow_f64, 2, 3, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512) return; }
            case 3: { HAPLA_ACC_Q_BODY(double, hq + i * 6, 1e200, (double), hapla_acc_Q_slow_f64, 3, 6, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512) return; }
            case 4: { HAPLA_ACC_Q_BODY(double, hq + i * 10, 1e200, (double), hapla_acc_Q_slow_f64, 4, 10, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512) return; }
            case 5: { HAPLA_ACC_Q_BODY(double, hq + i * 15, 1e200, (double), hapla_acc_Q_slow_f64, 5, 15, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512) return; }
            case 6: { HAPLA_ACC_Q_BODY(double, hq + i * 21, 1e200, (double), hapla_acc_Q_slow_f64, 6, 21, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512) return; }
            case 7: { HAPLA_ACC_Q_BODY(double, hq + i * 28, 1e200, (double), hapla_acc_Q_slow_f64, 7, 28, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512) return; }
            default: { HAPLA_ACC_Q_BODY(double, hq + i * KP, 1e200, (double), hapla_acc_Q_slow_f64, K, kp, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512) return; }
        }
    }

    HAPLA_TARGET_AVX512
    static void hapla_acc_Q_f32_avx512(
            const uint8_t *__restrict z, const double *__restrict p,
            const float *__restrict p_out, const double *__restrict p_sc,
            const double *__restrict Q, double *__restrict gq,
            float *__restrict hq_blk, const uint8_t *__restrict y,
            double *__restrict s_ll, hapla_log_acc *__restrict acc_blk,
            ptrdiff_t i0, ptrdiff_t i1, int K, int kp, int missing, double wt, int score) {
        switch (K) {
            case 8: { HAPLA_ACC_Q_BODY(float, hq_blk + (i - i0) * 36, 1e28, (float), hapla_acc_Q_slow_f32, 8, 36, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_q_f32_avx512) return; }
            case 9: { HAPLA_ACC_Q_BODY(float, hq_blk + (i - i0) * 45, 1e28, (float), hapla_acc_Q_slow_f32, 9, 45, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_q_f32_avx512) return; }
            case 10: { HAPLA_ACC_Q_BODY(float, hq_blk + (i - i0) * 55, 1e28, (float), hapla_acc_Q_slow_f32, 10, 55, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_q_f32_avx512) return; }
            case 11: { HAPLA_ACC_Q_BODY(float, hq_blk + (i - i0) * 66, 1e28, (float), hapla_acc_Q_slow_f32, 11, 66, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_q_f32_avx512) return; }
            case 12: { HAPLA_ACC_Q_BODY(float, hq_blk + (i - i0) * 78, 1e28, (float), hapla_acc_Q_slow_f32, 12, 78, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_q_f32_avx512) return; }
            case 13: { HAPLA_ACC_Q_BODY(float, hq_blk + (i - i0) * 91, 1e28, (float), hapla_acc_Q_slow_f32, 13, 91, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_q_f32_avx512) return; }
            case 14: { HAPLA_ACC_Q_BODY(float, hq_blk + (i - i0) * 105, 1e28, (float), hapla_acc_Q_slow_f32, 14, 105, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_q_f32_avx512) return; }
            case 15: { HAPLA_ACC_Q_BODY(float, hq_blk + (i - i0) * 120, 1e28, (float), hapla_acc_Q_slow_f32, 15, 120, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_q_f32_avx512) return; }
            case 16: { HAPLA_ACC_Q_BODY(float, hq_blk + (i - i0) * 136, 1e28, (float), hapla_acc_Q_slow_f32, 16, 136, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_q_f32_avx512) return; }
            default: { HAPLA_ACC_Q_BODY(float, hq_blk + (i - i0) * KP, 1e28, (float), hapla_acc_Q_slow_f32, K, kp, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_q_f32_avx512) return; }
        }
    }

    // 4-window fused AVX-512F SQP Q accumulation (f64)
    HAPLA_TARGET_AVX512
    static void hapla_acc_Q_4win_avx512(
            const uint8_t *const *z4, const double *const *p4,
            const double *const *o4, const double *const *s4,
            const double *__restrict Q, double *__restrict gq,
            double *__restrict hq, const uint8_t *__restrict y,
            double *__restrict s_ll, hapla_log_acc *__restrict acc_blk,
            const double *__restrict wt4,
            ptrdiff_t i0, ptrdiff_t i1, int K, int kp, int score, int has_miss) {
        const __m256d one4 = _mm256_set1_pd(1.0);
        const __m256d cap4 = _mm256_set1_pd(1e200);
        const __m256d tiny200 = _mm256_set1_pd(1e-200);
        const __m256d tiny300 = _mm256_set1_pd(1e-300);
        const __m256d hi10 = _mm256_set1_pd(1e10);
        const __m256d gcap4 = _mm256_set1_pd(1e150);
        const uint8_t *z0 = z4[0], *z1 = z4[1], *z2 = z4[2], *z3 = z4[3];
        const double *P0 = p4[0], *P1 = p4[1], *P2 = p4[2], *P3 = p4[3];
        const double *O0 = o4[0], *O1 = o4[1], *O2 = o4[2], *O3 = o4[3];
        const double *S0 = s4[0], *S1 = s4[1], *S2 = s4[2], *S3 = s4[3];
        switch (K) {
            case 2: { HAPLA_ACC_Q_4WIN_X86_BODY(double, hq + i * 3, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64, hapla_acc_Q_slow_f64, 2, 3, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy8_f64_avx512, hapla_axpy8_f64_avx512) return; }
            case 3: { HAPLA_ACC_Q_4WIN_X86_BODY(double, hq + i * 6, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64, hapla_acc_Q_slow_f64, 3, 6, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy8_f64_avx512, hapla_axpy8_f64_avx512) return; }
            case 4: { HAPLA_ACC_Q_4WIN_X86_BODY(double, hq + i * 10, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64, hapla_acc_Q_slow_f64, 4, 10, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy8_f64_avx512, hapla_axpy8_f64_avx512) return; }
            case 5: { HAPLA_ACC_Q_4WIN_X86_BODY(double, hq + i * 15, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64, hapla_acc_Q_slow_f64, 5, 15, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy8_f64_avx512, hapla_axpy8_f64_avx512) return; }
            case 6: { HAPLA_ACC_Q_4WIN_X86_BODY(double, hq + i * 21, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64, hapla_acc_Q_slow_f64, 6, 21, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy8_f64_avx512, hapla_axpy8_f64_avx512) return; }
            case 7: { HAPLA_ACC_Q_4WIN_X86_BODY(double, hq + i * 28, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64, hapla_acc_Q_slow_f64, 7, 28, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy8_f64_avx512, hapla_axpy8_f64_avx512) return; }
            case 8: { HAPLA_ACC_Q_4WIN_X86_BODY(double, hq + i * 36, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64, hapla_acc_Q_slow_f64, 8, 36, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy8_f64_avx512, hapla_axpy8_f64_avx512) return; }
            case 9: { HAPLA_ACC_Q_4WIN_X86_BODY(double, hq + i * 45, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64, hapla_acc_Q_slow_f64, 9, 45, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy8_f64_avx512, hapla_axpy8_f64_avx512) return; }
            case 10: { HAPLA_ACC_Q_4WIN_X86_BODY(double, hq + i * 55, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64, hapla_acc_Q_slow_f64, 10, 55, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy8_f64_avx512, hapla_axpy8_f64_avx512) return; }
            case 11: { HAPLA_ACC_Q_4WIN_X86_BODY(double, hq + i * 66, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64, hapla_acc_Q_slow_f64, 11, 66, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy8_f64_avx512, hapla_axpy8_f64_avx512) return; }
            case 12: { HAPLA_ACC_Q_4WIN_X86_BODY(double, hq + i * 78, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64, hapla_acc_Q_slow_f64, 12, 78, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy8_f64_avx512, hapla_axpy8_f64_avx512) return; }
            case 13: { HAPLA_ACC_Q_4WIN_X86_BODY(double, hq + i * 91, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64, hapla_acc_Q_slow_f64, 13, 91, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy8_f64_avx512, hapla_axpy8_f64_avx512) return; }
            case 14: { HAPLA_ACC_Q_4WIN_X86_BODY(double, hq + i * 105, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64, hapla_acc_Q_slow_f64, 14, 105, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy8_f64_avx512, hapla_axpy8_f64_avx512) return; }
            case 15: { HAPLA_ACC_Q_4WIN_X86_BODY(double, hq + i * 120, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64, hapla_acc_Q_slow_f64, 15, 120, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy8_f64_avx512, hapla_axpy8_f64_avx512) return; }
            case 16: { HAPLA_ACC_Q_4WIN_X86_BODY(double, hq + i * 136, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64, hapla_acc_Q_slow_f64, 16, 136, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy8_f64_avx512, hapla_axpy8_f64_avx512) return; }
            default: { HAPLA_ACC_Q_4WIN_X86_BODY(double, hq + i * KP, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64, hapla_acc_Q_slow_f64, K, kp, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy8_f64_avx512, hapla_axpy8_f64_avx512) return; }
        }
    }

    // 4-window fused AVX-512F SQP Q accumulation (f32 Hessians for K >= 8)
    HAPLA_TARGET_AVX512
    static void hapla_acc_Q_f32_4win_avx512(
            const uint8_t *const *z4, const double *const *p4,
            const float *const *o4, const double *const *s4,
            const double *__restrict Q, double *__restrict gq,
            float *__restrict hq_blk, const uint8_t *__restrict y,
            double *__restrict s_ll, hapla_log_acc *__restrict acc_blk,
            const double *__restrict wt4,
            ptrdiff_t i0, ptrdiff_t i1, int K, int kp, int score, int has_miss) {
        const __m256d one4 = _mm256_set1_pd(1.0);
        const __m256d cap4 = _mm256_set1_pd(1e28);
        const __m256d tiny200 = _mm256_set1_pd(1e-200);
        const __m256d tiny300 = _mm256_set1_pd(1e-300);
        const __m256d hi10 = _mm256_set1_pd(1e10);
        const __m256d gcap4 = _mm256_set1_pd(1e150);
        const uint8_t *z0 = z4[0], *z1 = z4[1], *z2 = z4[2], *z3 = z4[3];
        const double *P0 = p4[0], *P1 = p4[1], *P2 = p4[2], *P3 = p4[3];
        const float *O0 = o4[0], *O1 = o4[1], *O2 = o4[2], *O3 = o4[3];
        const double *S0 = s4[0], *S1 = s4[1], *S2 = s4[2], *S3 = s4[3];
        switch (K) {
            case 8: { HAPLA_ACC_Q_4WIN_X86_BODY(float, hq_blk + (i - i0) * 36, 1e28, hapla_cap_f32, HAPLA_Q4_WEIGHTS_F32, hapla_acc_Q_slow_f32, 8, 36, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_q_f32_avx512, hapla_axpy8_f64_avx512, hapla_axpy8_f32_avx512) return; }
            case 9: { HAPLA_ACC_Q_4WIN_X86_BODY(float, hq_blk + (i - i0) * 45, 1e28, hapla_cap_f32, HAPLA_Q4_WEIGHTS_F32, hapla_acc_Q_slow_f32, 9, 45, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_q_f32_avx512, hapla_axpy8_f64_avx512, hapla_axpy8_f32_avx512) return; }
            case 10: { HAPLA_ACC_Q_4WIN_X86_BODY(float, hq_blk + (i - i0) * 55, 1e28, hapla_cap_f32, HAPLA_Q4_WEIGHTS_F32, hapla_acc_Q_slow_f32, 10, 55, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_q_f32_avx512, hapla_axpy8_f64_avx512, hapla_axpy8_f32_avx512) return; }
            case 11: { HAPLA_ACC_Q_4WIN_X86_BODY(float, hq_blk + (i - i0) * 66, 1e28, hapla_cap_f32, HAPLA_Q4_WEIGHTS_F32, hapla_acc_Q_slow_f32, 11, 66, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_q_f32_avx512, hapla_axpy8_f64_avx512, hapla_axpy8_f32_avx512) return; }
            case 12: { HAPLA_ACC_Q_4WIN_X86_BODY(float, hq_blk + (i - i0) * 78, 1e28, hapla_cap_f32, HAPLA_Q4_WEIGHTS_F32, hapla_acc_Q_slow_f32, 12, 78, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_q_f32_avx512, hapla_axpy8_f64_avx512, hapla_axpy8_f32_avx512) return; }
            case 13: { HAPLA_ACC_Q_4WIN_X86_BODY(float, hq_blk + (i - i0) * 91, 1e28, hapla_cap_f32, HAPLA_Q4_WEIGHTS_F32, hapla_acc_Q_slow_f32, 13, 91, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_q_f32_avx512, hapla_axpy8_f64_avx512, hapla_axpy8_f32_avx512) return; }
            case 14: { HAPLA_ACC_Q_4WIN_X86_BODY(float, hq_blk + (i - i0) * 105, 1e28, hapla_cap_f32, HAPLA_Q4_WEIGHTS_F32, hapla_acc_Q_slow_f32, 14, 105, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_q_f32_avx512, hapla_axpy8_f64_avx512, hapla_axpy8_f32_avx512) return; }
            case 15: { HAPLA_ACC_Q_4WIN_X86_BODY(float, hq_blk + (i - i0) * 120, 1e28, hapla_cap_f32, HAPLA_Q4_WEIGHTS_F32, hapla_acc_Q_slow_f32, 15, 120, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_q_f32_avx512, hapla_axpy8_f64_avx512, hapla_axpy8_f32_avx512) return; }
            case 16: { HAPLA_ACC_Q_4WIN_X86_BODY(float, hq_blk + (i - i0) * 136, 1e28, hapla_cap_f32, HAPLA_Q4_WEIGHTS_F32, hapla_acc_Q_slow_f32, 16, 136, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_q_f32_avx512, hapla_axpy8_f64_avx512, hapla_axpy8_f32_avx512) return; }
            default: { HAPLA_ACC_Q_4WIN_X86_BODY(float, hq_blk + (i - i0) * KP, 1e28, hapla_cap_f32, HAPLA_Q4_WEIGHTS_F32, hapla_acc_Q_slow_f32, K, kp, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_q_f64_avx512, hapla_axpy1_f32_avx512, hapla_axpy2_q_f32_avx512, hapla_axpy8_f64_avx512, hapla_axpy8_f32_avx512) return; }
        }
    }
    #endif

    #if HAPLA_AVX2_FMA || HAPLA_AVX512
    #undef HAPLA_Q_LL4
    #undef HAPLA_Q4_WEIGHTS_F64
    #undef HAPLA_Q4_WEIGHTS_F32
    #undef HAPLA_ACC_Q_4WIN_X86_BODY
    #endif

    #if HAPLA_NEON
    #define HAPLA_Q_LL4_NEON(hp01_, hp23_, ha01_, ha23_, hb01_, hb23_, ok_range_, ac_) do { \
        const float64x2_t p2_ = vmulq_f64((hp01_), (hp23_)); \
        const double hp4_ = vgetq_lane_f64(p2_, 0) * vgetq_lane_f64(p2_, 1); \
        if (__builtin_expect((ok_range_) && hp4_ >= 1e-100 && hp4_ <= 1e100, 1)) { \
            const double np_ = (ac_)->prod * hp4_; \
            (ac_)->prod = np_; \
            if (__builtin_expect(!(np_ >= 1e-200 && np_ <= 1e200), 0)) hapla_log_renorm(ac_); \
        } else { \
            double ha_[4], hb_[4]; \
            vst1q_f64(ha_, (ha01_)); vst1q_f64(ha_ + 2, (ha23_)); \
            vst1q_f64(hb_, (hb01_)); vst1q_f64(hb_ + 2, (hb23_)); \
            for (int b_ = 0; b_ < 4; ++b_) hapla_log_mul2((ac_), ha_[b_], hb_[b_]); \
        } \
    } while (0)

    #define HAPLA_Q4_WEIGHTS_F64_NEON(wv01_, wv23_, rsa01_, rsa23_, rsb01_, rsb23_, cap2_, a0_, b0_, a1_, b1_, a2_, b2_, a3_, b3_, wa_, wb_) do { \
        const uint64x2_t eq01_ = { (a0_) == (b0_) ? ~UINT64_C(0) : UINT64_C(0), (a1_) == (b1_) ? ~UINT64_C(0) : UINT64_C(0) }; \
        const uint64x2_t eq23_ = { (a2_) == (b2_) ? ~UINT64_C(0) : UINT64_C(0), (a3_) == (b3_) ? ~UINT64_C(0) : UINT64_C(0) }; \
        const float64x2_t wa0_01_ = vminq_f64(vmulq_f64(vmulq_f64((wv01_), (rsa01_)), (rsa01_)), (cap2_)); \
        const float64x2_t wb0_01_ = vminq_f64(vmulq_f64(vmulq_f64((wv01_), (rsb01_)), (rsb01_)), (cap2_)); \
        const float64x2_t wa0_23_ = vminq_f64(vmulq_f64(vmulq_f64((wv23_), (rsa23_)), (rsa23_)), (cap2_)); \
        const float64x2_t wb0_23_ = vminq_f64(vmulq_f64(vmulq_f64((wv23_), (rsb23_)), (rsb23_)), (cap2_)); \
        vst1q_f64((wa_),     vbslq_f64(eq01_, vminq_f64(vaddq_f64(wa0_01_, wb0_01_), (cap2_)), wa0_01_)); \
        vst1q_f64((wa_) + 2, vbslq_f64(eq23_, vminq_f64(vaddq_f64(wa0_23_, wb0_23_), (cap2_)), wa0_23_)); \
        vst1q_f64((wb_),     vbslq_f64(eq01_, zero2, wb0_01_)); \
        vst1q_f64((wb_) + 2, vbslq_f64(eq23_, zero2, wb0_23_)); \
    } while (0)

    #define HAPLA_Q4_WEIGHTS_F32_NEON(wv01_, wv23_, rsa01_, rsa23_, rsb01_, rsb23_, cap2_, a0_, b0_, a1_, b1_, a2_, b2_, a3_, b3_, wa_, wb_) do { \
        const uint64x2_t eq01_ = { (a0_) == (b0_) ? ~UINT64_C(0) : UINT64_C(0), (a1_) == (b1_) ? ~UINT64_C(0) : UINT64_C(0) }; \
        const uint64x2_t eq23_ = { (a2_) == (b2_) ? ~UINT64_C(0) : UINT64_C(0), (a3_) == (b3_) ? ~UINT64_C(0) : UINT64_C(0) }; \
        const float64x2_t wa0_01_ = vminq_f64(vmulq_f64(vmulq_f64((wv01_), (rsa01_)), (rsa01_)), (cap2_)); \
        const float64x2_t wb0_01_ = vminq_f64(vmulq_f64(vmulq_f64((wv01_), (rsb01_)), (rsb01_)), (cap2_)); \
        const float64x2_t wa0_23_ = vminq_f64(vmulq_f64(vmulq_f64((wv23_), (rsa23_)), (rsa23_)), (cap2_)); \
        const float64x2_t wb0_23_ = vminq_f64(vmulq_f64(vmulq_f64((wv23_), (rsb23_)), (rsb23_)), (cap2_)); \
        const float64x2_t wav01_ = vbslq_f64(eq01_, vminq_f64(vaddq_f64(wa0_01_, wb0_01_), (cap2_)), wa0_01_); \
        const float64x2_t wav23_ = vbslq_f64(eq23_, vminq_f64(vaddq_f64(wa0_23_, wb0_23_), (cap2_)), wa0_23_); \
        const float64x2_t wbv01_ = vbslq_f64(eq01_, zero2, wb0_01_); \
        const float64x2_t wbv23_ = vbslq_f64(eq23_, zero2, wb0_23_); \
        vst1q_f32((wa_), vcombine_f32(vcvt_f32_f64(wav01_), vcvt_f32_f64(wav23_))); \
        vst1q_f32((wb_), vcombine_f32(vcvt_f32_f64(wbv01_), vcvt_f32_f64(wbv23_))); \
    } while (0)

    #define HAPLA_ACC_Q_4WIN_NEON_BODY(H_TYPE, H_PTR_EXPR, CAP_LIT, CAP_FN, WEIGHTS_MAC, SLOW_FN, KK_EXPR, KP_EXPR, AXPY_H1, AXPY_H2, AXPY8_H) \
        const int KK = (KK_EXPR), KP = (KP_EXPR); \
        const float64x2_t wv01 = vld1q_f64(wt4), wv23 = vld1q_f64(wt4 + 2); \
        for (ptrdiff_t i = i0; i < i1; ++i) { \
            const int fixed = (y != NULL && y[i] > 0); \
            if (fixed && !score) continue; \
            const double *qi = Q + i * KK; \
            double *gi = gq + i * KK; \
            H_TYPE *hi = (H_PTR_EXPR); \
            const uint8_t a0 = z0[2 * i], b0 = z0[2 * i + 1]; \
            const uint8_t a1 = z1[2 * i], b1 = z1[2 * i + 1]; \
            const uint8_t a2 = z2[2 * i], b2 = z2[2 * i + 1]; \
            const uint8_t a3 = z3[2 * i], b3 = z3[2 * i + 1]; \
            if (__builtin_expect(has_miss && HAPLA_ANY_MISS8(a0, b0, a1, b1, a2, b2, a3, b3), 0)) { \
                HAPLA_Q4_MISS_LOOP(H_TYPE, CAP_LIT, CAP_FN, SLOW_FN, KK, KP, \
                    hapla_dot_f64_base, hapla_dot2_f64_base, \
                    hapla_axpy1_f64, hapla_axpy2_q_f64, AXPY_H1, AXPY_H2); \
                continue; \
            } \
            const double *pa0 = P0 + (ptrdiff_t)a0 * KK, *pb0 = P0 + (ptrdiff_t)b0 * KK; \
            const double *pa1 = P1 + (ptrdiff_t)a1 * KK, *pb1 = P1 + (ptrdiff_t)b1 * KK; \
            const double *pa2 = P2 + (ptrdiff_t)a2 * KK, *pb2 = P2 + (ptrdiff_t)b2 * KK; \
            const double *pa3 = P3 + (ptrdiff_t)a3 * KK, *pb3 = P3 + (ptrdiff_t)b3 * KK; \
            float64x2_t hva01, hva23, hvb01, hvb23; \
            hapla_dot4_neon(pa0, pa1, pa2, pa3, qi, KK, &hva01, &hva23); \
            hapla_dot4_neon(pb0, pb1, pb2, pb3, qi, KK, &hvb01, &hvb23); \
            const float64x2_t hp01 = vmulq_f64(hva01, hvb01); \
            const float64x2_t hp23 = vmulq_f64(hva23, hvb23); \
            const uint64x2_t ok01 = vandq_u64( \
                vandq_u64(vcgeq_f64(hp01, tiny200), \
                          vandq_u64(vcgeq_f64(hva01, tiny300), vcgeq_f64(hvb01, tiny300))), \
                vandq_u64(vcleq_f64(hva01, hi10), vcleq_f64(hvb01, hi10))); \
            const uint64x2_t ok23 = vandq_u64( \
                vandq_u64(vcgeq_f64(hp23, tiny200), \
                          vandq_u64(vcgeq_f64(hva23, tiny300), vcgeq_f64(hvb23, tiny300))), \
                vandq_u64(vcleq_f64(hva23, hi10), vcleq_f64(hvb23, hi10))); \
            const int ok = vminvq_u32(vreinterpretq_u32_u64(vandq_u64(ok01, ok23))) != 0; \
            if (score) { \
                if (acc_blk != NULL) { \
                    HAPLA_Q_LL4_NEON(hp01, hp23, hva01, hva23, hvb01, hvb23, ok, acc_blk + (i - i0)); \
                } else { \
                    double ha_[4], hb_[4]; \
                    vst1q_f64(ha_, hva01); vst1q_f64(ha_ + 2, hva23); \
                    vst1q_f64(hb_, hvb01); vst1q_f64(hb_ + 2, hvb23); \
                    double ls_ = 0.0; \
                    for (int b_ = 0; b_ < 4; ++b_) { \
                        const double hp_ = ha_[b_] * hb_[b_]; \
                        if (__builtin_expect(ok && hp_ >= 1e-200 && hp_ <= 1e200, 1)) \
                            ls_ += wt4[b_] * log(hp_); \
                        else \
                            ls_ += wt4[b_] * (log(ha_[b_]) + log(hb_[b_])); \
                    } \
                    s_ll[i] += ls_; \
                } \
            } \
            if (fixed) continue; \
            const H_TYPE *oa0 = O0 + (ptrdiff_t)a0 * KP, *ob0 = O0 + (ptrdiff_t)b0 * KP; \
            const H_TYPE *oa1 = O1 + (ptrdiff_t)a1 * KP, *ob1 = O1 + (ptrdiff_t)b1 * KP; \
            const H_TYPE *oa2 = O2 + (ptrdiff_t)a2 * KP, *ob2 = O2 + (ptrdiff_t)b2 * KP; \
            const H_TYPE *oa3 = O3 + (ptrdiff_t)a3 * KP, *ob3 = O3 + (ptrdiff_t)b3 * KP; \
            if (__builtin_expect(!ok, 0)) { \
                double ha[4], hb[4]; \
                vst1q_f64(ha, hva01); vst1q_f64(ha + 2, hva23); \
                vst1q_f64(hb, hvb01); vst1q_f64(hb + 2, hvb23); \
                const double *pas[4] = {pa0, pa1, pa2, pa3}, *pbs[4] = {pb0, pb1, pb2, pb3}; \
                const H_TYPE *oas[4] = {oa0, oa1, oa2, oa3}, *obs[4] = {ob0, ob1, ob2, ob3}; \
                const double sas[4] = {S0[a0], S1[a1], S2[a2], S3[a3]}; \
                const double sbs[4] = {S0[b0], S1[b1], S2[b2], S3[b3]}; \
                HAPLA_Q4_SLOW_LOOP( \
                    gi, hi, KK, KP, CAP_LIT, CAP_FN, \
                    hapla_axpy1_f64, hapla_axpy2_q_f64, AXPY_H1, AXPY_H2, SLOW_FN); \
                continue; \
            } \
            const float64x2_t inv01 = vdivq_f64(one2, hp01); \
            const float64x2_t inv23 = vdivq_f64(one2, hp23); \
            const float64x2_t rva01 = vmulq_f64(hvb01, inv01); \
            const float64x2_t rva23 = vmulq_f64(hvb23, inv23); \
            const float64x2_t rvb01 = vmulq_f64(hva01, inv01); \
            const float64x2_t rvb23 = vmulq_f64(hva23, inv23); \
            const float64x2_t sa01 = { S0[a0], S1[a1] }, sa23 = { S2[a2], S3[a3] }; \
            const float64x2_t sb01 = { S0[b0], S1[b1] }, sb23 = { S2[b2], S3[b3] }; \
            const float64x2_t rsa01 = vmulq_f64(sa01, rva01), rsa23 = vmulq_f64(sa23, rva23); \
            const float64x2_t rsb01 = vmulq_f64(sb01, rvb01), rsb23 = vmulq_f64(sb23, rvb23); \
            double ra[4], rb[4]; \
            H_TYPE wa[4], wb[4]; \
            vst1q_f64(ra, vminq_f64(vmulq_f64(wv01, rva01), gcap2)); vst1q_f64(ra + 2, vminq_f64(vmulq_f64(wv23, rva23), gcap2)); \
            vst1q_f64(rb, vminq_f64(vmulq_f64(wv01, rvb01), gcap2)); vst1q_f64(rb + 2, vminq_f64(vmulq_f64(wv23, rvb23), gcap2)); \
            WEIGHTS_MAC(wv01, wv23, rsa01, rsa23, rsb01, rsb23, cap2, a0, b0, a1, b1, a2, b2, a3, b3, wa, wb); \
            hapla_axpy8_f64_neon(gi, pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3, ra, rb, KK); \
            AXPY8_H(hi, oa0, oa1, oa2, oa3, ob0, ob1, ob2, ob3, wa, wb, KP); \
        }

    // 4-window fused ARM64 NEON SQP Q accumulation (f64)
    static void hapla_acc_Q_4win_neon(
            const uint8_t *const *z4, const double *const *p4,
            const double *const *o4, const double *const *s4,
            const double *__restrict Q, double *__restrict gq,
            double *__restrict hq, const uint8_t *__restrict y,
            double *__restrict s_ll, hapla_log_acc *__restrict acc_blk,
            const double *__restrict wt4,
            ptrdiff_t i0, ptrdiff_t i1, int K, int kp, int score, int has_miss) {
        const float64x2_t zero2 = vdupq_n_f64(0.0);
        const float64x2_t one2 = vdupq_n_f64(1.0);
        const float64x2_t cap2 = vdupq_n_f64(1e200);
        const float64x2_t tiny200 = vdupq_n_f64(1e-200);
        const float64x2_t tiny300 = vdupq_n_f64(1e-300);
        const float64x2_t hi10 = vdupq_n_f64(1e10);
        const float64x2_t gcap2 = vdupq_n_f64(1e150);
        const uint8_t *z0 = z4[0], *z1 = z4[1], *z2 = z4[2], *z3 = z4[3];
        const double *P0 = p4[0], *P1 = p4[1], *P2 = p4[2], *P3 = p4[3];
        const double *O0 = o4[0], *O1 = o4[1], *O2 = o4[2], *O3 = o4[3];
        const double *S0 = s4[0], *S1 = s4[1], *S2 = s4[2], *S3 = s4[3];
        switch (K) {
            case 2: { HAPLA_ACC_Q_4WIN_NEON_BODY(double, hq + i * 3, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64_NEON, hapla_acc_Q_slow_f64, 2, 3, hapla_axpy1_f64, hapla_axpy2_q_f64, hapla_axpy8_f64_neon) return; }
            case 3: { HAPLA_ACC_Q_4WIN_NEON_BODY(double, hq + i * 6, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64_NEON, hapla_acc_Q_slow_f64, 3, 6, hapla_axpy1_f64, hapla_axpy2_q_f64, hapla_axpy8_f64_neon) return; }
            case 4: { HAPLA_ACC_Q_4WIN_NEON_BODY(double, hq + i * 10, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64_NEON, hapla_acc_Q_slow_f64, 4, 10, hapla_axpy1_f64, hapla_axpy2_q_f64, hapla_axpy8_f64_neon) return; }
            case 5: { HAPLA_ACC_Q_4WIN_NEON_BODY(double, hq + i * 15, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64_NEON, hapla_acc_Q_slow_f64, 5, 15, hapla_axpy1_f64, hapla_axpy2_q_f64, hapla_axpy8_f64_neon) return; }
            case 6: { HAPLA_ACC_Q_4WIN_NEON_BODY(double, hq + i * 21, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64_NEON, hapla_acc_Q_slow_f64, 6, 21, hapla_axpy1_f64, hapla_axpy2_q_f64, hapla_axpy8_f64_neon) return; }
            case 7: { HAPLA_ACC_Q_4WIN_NEON_BODY(double, hq + i * 28, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64_NEON, hapla_acc_Q_slow_f64, 7, 28, hapla_axpy1_f64, hapla_axpy2_q_f64, hapla_axpy8_f64_neon) return; }
            case 8: { HAPLA_ACC_Q_4WIN_NEON_BODY(double, hq + i * 36, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64_NEON, hapla_acc_Q_slow_f64, 8, 36, hapla_axpy1_f64, hapla_axpy2_q_f64, hapla_axpy8_f64_neon) return; }
            case 9: { HAPLA_ACC_Q_4WIN_NEON_BODY(double, hq + i * 45, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64_NEON, hapla_acc_Q_slow_f64, 9, 45, hapla_axpy1_f64, hapla_axpy2_q_f64, hapla_axpy8_f64_neon) return; }
            case 10: { HAPLA_ACC_Q_4WIN_NEON_BODY(double, hq + i * 55, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64_NEON, hapla_acc_Q_slow_f64, 10, 55, hapla_axpy1_f64, hapla_axpy2_q_f64, hapla_axpy8_f64_neon) return; }
            case 11: { HAPLA_ACC_Q_4WIN_NEON_BODY(double, hq + i * 66, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64_NEON, hapla_acc_Q_slow_f64, 11, 66, hapla_axpy1_f64, hapla_axpy2_q_f64, hapla_axpy8_f64_neon) return; }
            case 12: { HAPLA_ACC_Q_4WIN_NEON_BODY(double, hq + i * 78, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64_NEON, hapla_acc_Q_slow_f64, 12, 78, hapla_axpy1_f64, hapla_axpy2_q_f64, hapla_axpy8_f64_neon) return; }
            case 13: { HAPLA_ACC_Q_4WIN_NEON_BODY(double, hq + i * 91, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64_NEON, hapla_acc_Q_slow_f64, 13, 91, hapla_axpy1_f64, hapla_axpy2_q_f64, hapla_axpy8_f64_neon) return; }
            case 14: { HAPLA_ACC_Q_4WIN_NEON_BODY(double, hq + i * 105, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64_NEON, hapla_acc_Q_slow_f64, 14, 105, hapla_axpy1_f64, hapla_axpy2_q_f64, hapla_axpy8_f64_neon) return; }
            case 15: { HAPLA_ACC_Q_4WIN_NEON_BODY(double, hq + i * 120, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64_NEON, hapla_acc_Q_slow_f64, 15, 120, hapla_axpy1_f64, hapla_axpy2_q_f64, hapla_axpy8_f64_neon) return; }
            case 16: { HAPLA_ACC_Q_4WIN_NEON_BODY(double, hq + i * 136, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64_NEON, hapla_acc_Q_slow_f64, 16, 136, hapla_axpy1_f64, hapla_axpy2_q_f64, hapla_axpy8_f64_neon) return; }
            default: { HAPLA_ACC_Q_4WIN_NEON_BODY(double, hq + i * KP, 1e200, hapla_cap_f64, HAPLA_Q4_WEIGHTS_F64_NEON, hapla_acc_Q_slow_f64, K, kp, hapla_axpy1_f64, hapla_axpy2_q_f64, hapla_axpy8_f64_neon) return; }
        }
    }

    // 4-window fused ARM64 NEON SQP Q accumulation (f32 Hessians for K >= 8)
    static void hapla_acc_Q_f32_4win_neon(
            const uint8_t *const *z4, const double *const *p4,
            const float *const *o4, const double *const *s4,
            const double *__restrict Q, double *__restrict gq,
            float *__restrict hq_blk, const uint8_t *__restrict y,
            double *__restrict s_ll, hapla_log_acc *__restrict acc_blk,
            const double *__restrict wt4,
            ptrdiff_t i0, ptrdiff_t i1, int K, int kp, int score, int has_miss) {
        const float64x2_t zero2 = vdupq_n_f64(0.0);
        const float64x2_t one2 = vdupq_n_f64(1.0);
        const float64x2_t cap2 = vdupq_n_f64(1e28);
        const float64x2_t tiny200 = vdupq_n_f64(1e-200);
        const float64x2_t tiny300 = vdupq_n_f64(1e-300);
        const float64x2_t hi10 = vdupq_n_f64(1e10);
        const float64x2_t gcap2 = vdupq_n_f64(1e150);
        const uint8_t *z0 = z4[0], *z1 = z4[1], *z2 = z4[2], *z3 = z4[3];
        const double *P0 = p4[0], *P1 = p4[1], *P2 = p4[2], *P3 = p4[3];
        const float *O0 = o4[0], *O1 = o4[1], *O2 = o4[2], *O3 = o4[3];
        const double *S0 = s4[0], *S1 = s4[1], *S2 = s4[2], *S3 = s4[3];
        switch (K) {
            case 8: { HAPLA_ACC_Q_4WIN_NEON_BODY(float, hq_blk + (i - i0) * 36, 1e28, hapla_cap_f32, HAPLA_Q4_WEIGHTS_F32_NEON, hapla_acc_Q_slow_f32, 8, 36, hapla_axpy1_f32, hapla_axpy2_q_f32, hapla_axpy8_f32_neon) return; }
            case 9: { HAPLA_ACC_Q_4WIN_NEON_BODY(float, hq_blk + (i - i0) * 45, 1e28, hapla_cap_f32, HAPLA_Q4_WEIGHTS_F32_NEON, hapla_acc_Q_slow_f32, 9, 45, hapla_axpy1_f32, hapla_axpy2_q_f32, hapla_axpy8_f32_neon) return; }
            case 10: { HAPLA_ACC_Q_4WIN_NEON_BODY(float, hq_blk + (i - i0) * 55, 1e28, hapla_cap_f32, HAPLA_Q4_WEIGHTS_F32_NEON, hapla_acc_Q_slow_f32, 10, 55, hapla_axpy1_f32, hapla_axpy2_q_f32, hapla_axpy8_f32_neon) return; }
            case 11: { HAPLA_ACC_Q_4WIN_NEON_BODY(float, hq_blk + (i - i0) * 66, 1e28, hapla_cap_f32, HAPLA_Q4_WEIGHTS_F32_NEON, hapla_acc_Q_slow_f32, 11, 66, hapla_axpy1_f32, hapla_axpy2_q_f32, hapla_axpy8_f32_neon) return; }
            case 12: { HAPLA_ACC_Q_4WIN_NEON_BODY(float, hq_blk + (i - i0) * 78, 1e28, hapla_cap_f32, HAPLA_Q4_WEIGHTS_F32_NEON, hapla_acc_Q_slow_f32, 12, 78, hapla_axpy1_f32, hapla_axpy2_q_f32, hapla_axpy8_f32_neon) return; }
            case 13: { HAPLA_ACC_Q_4WIN_NEON_BODY(float, hq_blk + (i - i0) * 91, 1e28, hapla_cap_f32, HAPLA_Q4_WEIGHTS_F32_NEON, hapla_acc_Q_slow_f32, 13, 91, hapla_axpy1_f32, hapla_axpy2_q_f32, hapla_axpy8_f32_neon) return; }
            case 14: { HAPLA_ACC_Q_4WIN_NEON_BODY(float, hq_blk + (i - i0) * 105, 1e28, hapla_cap_f32, HAPLA_Q4_WEIGHTS_F32_NEON, hapla_acc_Q_slow_f32, 14, 105, hapla_axpy1_f32, hapla_axpy2_q_f32, hapla_axpy8_f32_neon) return; }
            case 15: { HAPLA_ACC_Q_4WIN_NEON_BODY(float, hq_blk + (i - i0) * 120, 1e28, hapla_cap_f32, HAPLA_Q4_WEIGHTS_F32_NEON, hapla_acc_Q_slow_f32, 15, 120, hapla_axpy1_f32, hapla_axpy2_q_f32, hapla_axpy8_f32_neon) return; }
            case 16: { HAPLA_ACC_Q_4WIN_NEON_BODY(float, hq_blk + (i - i0) * 136, 1e28, hapla_cap_f32, HAPLA_Q4_WEIGHTS_F32_NEON, hapla_acc_Q_slow_f32, 16, 136, hapla_axpy1_f32, hapla_axpy2_q_f32, hapla_axpy8_f32_neon) return; }
            default: { HAPLA_ACC_Q_4WIN_NEON_BODY(float, hq_blk + (i - i0) * KP, 1e28, hapla_cap_f32, HAPLA_Q4_WEIGHTS_F32_NEON, hapla_acc_Q_slow_f32, K, kp, hapla_axpy1_f32, hapla_axpy2_q_f32, hapla_axpy8_f32_neon) return; }
        }
    }
    #undef HAPLA_Q_LL4_NEON
    #undef HAPLA_Q4_WEIGHTS_F64_NEON
    #undef HAPLA_Q4_WEIGHTS_F32_NEON
    #undef HAPLA_ACC_Q_4WIN_NEON_BODY
    #endif

    #undef HAPLA_Q4_MISS_LOOP
    #undef HAPLA_Q4_SLOW_LOOP
    #undef HAPLA_ACC_Q_BODY

    static inline void hapla_acc_Q(
            const uint8_t *z, const double *p, const double *p_out, const double *p_sc,
            const double *Q, double *gq, double *hq, const uint8_t *y, double *s_ll,
            hapla_log_acc *acc_blk, ptrdiff_t i0, ptrdiff_t i1, int K, int kp,
            int missing, double wt, int score, int simd) {
        #if HAPLA_AVX512
        if (simd >= 2) {
            hapla_acc_Q_avx512(
                z, p, p_out, p_sc, Q, gq, hq, y, s_ll, acc_blk,
                i0, i1, K, kp, missing, wt, score);
            return;
        }
        #endif
        #if HAPLA_AVX2_FMA
        if (simd >= 1) {
            hapla_acc_Q_avx2(
                z, p, p_out, p_sc, Q, gq, hq, y, s_ll, acc_blk,
                i0, i1, K, kp, missing, wt, score);
            return;
        }
        #endif
        (void)simd;
        hapla_acc_Q_base(
            z, p, p_out, p_sc, Q, gq, hq, y, s_ll, acc_blk,
            i0, i1, K, kp, missing, wt, score);
    }

    static inline void hapla_acc_Q_f32(
            const uint8_t *z, const double *p, const float *p_out, const double *p_sc,
            const double *Q, double *gq, float *hq_blk, const uint8_t *y, double *s_ll,
            hapla_log_acc *acc_blk, ptrdiff_t i0, ptrdiff_t i1, int K, int kp,
            int missing, double wt, int score, int simd) {
        #if HAPLA_AVX512
        if (simd >= 2) {
            hapla_acc_Q_f32_avx512(
                z, p, p_out, p_sc, Q, gq, hq_blk, y, s_ll, acc_blk,
                i0, i1, K, kp, missing, wt, score);
            return;
        }
        #endif
        #if HAPLA_AVX2_FMA
        if (simd >= 1) {
            hapla_acc_Q_f32_avx2(
                z, p, p_out, p_sc, Q, gq, hq_blk, y, s_ll, acc_blk,
                i0, i1, K, kp, missing, wt, score);
            return;
        }
        #endif
        (void)simd;
        hapla_acc_Q_f32_base(
            z, p, p_out, p_sc, Q, gq, hq_blk, y, s_ll, acc_blk,
            i0, i1, K, kp, missing, wt, score);
    }

    static inline void hapla_acc_Q_4win(
            const uint8_t *const *z4, const double *const *p4,
            const double *const *o4, const double *const *s4,
            const double *Q, double *gq, double *hq, const uint8_t *y,
            double *s_ll, hapla_log_acc *acc_blk, const double *wt4,
            ptrdiff_t i0, ptrdiff_t i1, int K, int kp, int score, int has_miss, int simd) {
        #if HAPLA_AVX512
        if (simd >= 2) {
            hapla_acc_Q_4win_avx512(
                z4, p4, o4, s4, Q, gq, hq, y, s_ll, acc_blk, wt4, i0, i1, K, kp, score, has_miss);
            return;
        }
        #endif
        #if HAPLA_AVX2_FMA
        if (simd >= 1) {
            hapla_acc_Q_4win_avx2(
                z4, p4, o4, s4, Q, gq, hq, y, s_ll, acc_blk, wt4, i0, i1, K, kp, score, has_miss);
            return;
        }
        #endif
        #if HAPLA_NEON
        if (simd >= 1) {
            hapla_acc_Q_4win_neon(
                z4, p4, o4, s4, Q, gq, hq, y, s_ll, acc_blk, wt4, i0, i1, K, kp, score, has_miss);
            return;
        }
        #endif
        (void)z4; (void)p4; (void)o4; (void)s4; (void)Q; (void)gq; (void)hq;
        (void)y; (void)s_ll; (void)acc_blk; (void)wt4; (void)i0; (void)i1;
        (void)K; (void)kp; (void)score; (void)has_miss; (void)simd;
    }

    static inline void hapla_acc_Q_f32_4win(
            const uint8_t *const *z4, const double *const *p4,
            const float *const *o4, const double *const *s4,
            const double *Q, double *gq, float *hq_blk, const uint8_t *y,
            double *s_ll, hapla_log_acc *acc_blk, const double *wt4,
            ptrdiff_t i0, ptrdiff_t i1, int K, int kp, int score, int has_miss, int simd) {
        #if HAPLA_AVX512
        if (simd >= 2) {
            hapla_acc_Q_f32_4win_avx512(
                z4, p4, o4, s4, Q, gq, hq_blk, y, s_ll, acc_blk, wt4,
                i0, i1, K, kp, score, has_miss);
            return;
        }
        #endif
        #if HAPLA_AVX2_FMA
        if (simd >= 1) {
            hapla_acc_Q_f32_4win_avx2(
                z4, p4, o4, s4, Q, gq, hq_blk, y, s_ll, acc_blk, wt4,
                i0, i1, K, kp, score, has_miss);
            return;
        }
        #endif
        #if HAPLA_NEON
        if (simd >= 1) {
            hapla_acc_Q_f32_4win_neon(
                z4, p4, o4, s4, Q, gq, hq_blk, y, s_ll, acc_blk, wt4,
                i0, i1, K, kp, score, has_miss);
            return;
        }
        #endif
        (void)z4; (void)p4; (void)o4; (void)s4; (void)Q; (void)gq; (void)hq_blk;
        (void)y; (void)s_ll; (void)acc_blk; (void)wt4; (void)i0; (void)i1;
        (void)K; (void)kp; (void)score; (void)has_miss; (void)simd;
    }

    // Fused single-pass ALS P update + projection + (P'WP, Y'WP, p'WP) Gram accumulation
    #define HAPLA_ALS_PART_BODY                                                             \
        const float flo = 1e-5f, fhi = 1.0f - 1e-5f;                                        \
        const int want_gram = ptp_out != NULL;                                              \
        float col_s[32], ptp_s[32 * 32], ytp_s[32 * 32], pp_s[32], pwin_s[4096];            \
        float *col_sum = K <= 32 ? col_s : (float *)malloc((size_t)K * sizeof(float));      \
        float *ptp_w = !want_gram ? NULL : (K <= 32 ? ptp_s : (float *)malloc((size_t)K * (size_t)K * sizeof(float))); \
        float *ytp_w = !want_gram ? NULL : ((K <= 32 && D <= 32) ? ytp_s                    \
            : (float *)malloc((size_t)D * (size_t)K * sizeof(float)));                      \
        float *pp_w = !want_gram ? NULL : (K <= 32 ? pp_s : (float *)malloc((size_t)K * sizeof(float))); \
        if (!col_sum || (want_gram && (!ptp_w || !ytp_w || !pp_w))) {                       \
            if (col_sum != col_s) free(col_sum);                                            \
            if (ptp_w != ptp_s) free(ptp_w);                                                \
            if (ytp_w != ytp_s) free(ytp_w);                                                \
            if (pp_w != pp_s) free(pp_w);                                                   \
            return -1;                                                                      \
        }                                                                                   \
        const ptrdiff_t kk = (ptrdiff_t)K * K, dk = (ptrdiff_t)D * K;                       \
        if (want_gram) {                                                                    \
            memset(ptp_w, 0, (size_t)kk * sizeof(float));                                   \
            memset(ytp_w, 0, (size_t)dk * sizeof(float));                                   \
            memset(pp_w, 0, (size_t)K * sizeof(float));                                     \
        }                                                                                   \
        for (ptrdiff_t w = w0; w < w1; ++w) {                                               \
            const ptrdiff_t C = (ptrdiff_t)k_vec[w];                                        \
            if (C == 0) continue;                                                           \
            const ptrdiff_t off = (ptrdiff_t)c_vec[w];                                      \
            if (M1 != NULL) {                                                               \
                const ptrdiff_t ck = C * K;                                                 \
                float *p_win = ck <= 4096 ? pwin_s : (float *)malloc((size_t)ck * sizeof(float)); \
                if (!p_win) {                                                               \
                    if (col_sum != col_s) free(col_sum);                                    \
                    if (ptp_w != ptp_s) free(ptp_w);                                        \
                    if (ytp_w != ytp_s) free(ytp_w);                                        \
                    if (pp_w != pp_s) free(pp_w);                                           \
                    return -1;                                                              \
                }                                                                           \
                for (int k = 0; k < K; ++k) col_sum[k] = 0.0f;                              \
                for (ptrdiff_t c = 0; c < C; ++c) {                                         \
                    const ptrdiff_t row = off + c;                                          \
                    const float *__restrict yr = Y + row * D;                               \
                    float *__restrict pr = p_win + c * K;                                   \
                    const float pc = p_vec[row];                                            \
                    HAPLA_OMP_SIMD(omp simd)                                                \
                    for (int k = 0; k < K; ++k) pr[k] = pc * shift[k];                      \
                    for (int d = 0; d < D; ++d) {                                           \
                        const float yd = yr[d];                                             \
                        const float *__restrict md = M1 + (ptrdiff_t)d * K;                 \
                        HAPLA_OMP_SIMD(omp simd)                                            \
                        for (int k = 0; k < K; ++k) pr[k] += yd * md[k];                    \
                    }                                                                       \
                    HAPLA_OMP_SIMD(omp simd)                                                \
                    for (int k = 0; k < K; ++k) {                                           \
                        float v = pr[k];                                                    \
                        if (v < flo) v = flo;                                               \
                        if (v > fhi) v = fhi;                                               \
                        pr[k] = v;                                                          \
                        col_sum[k] += v;                                                    \
                    }                                                                       \
                }                                                                           \
                for (int k = 0; k < K; ++k) col_sum[k] = 1.0f / col_sum[k];                 \
                for (ptrdiff_t c = 0; c < C; ++c) {                                         \
                    const ptrdiff_t row = off + c;                                          \
                    float *__restrict pr = p_win + c * K;                                   \
                    HAPLA_OMP_SIMD(omp simd)                                                \
                    for (int k = 0; k < K; ++k) pr[k] *= col_sum[k];                        \
                    if (write_p && P != NULL) {                                             \
                        float *__restrict pdst = P + row * K;                               \
                        HAPLA_OMP_SIMD(omp simd)                                            \
                        for (int k = 0; k < K; ++k) pdst[k] = pr[k];                        \
                    }                                                                       \
                    if (!want_gram) continue;                                               \
                    const float *__restrict yr = Y + row * D;                               \
                    const float wc = weights != NULL ? weights[row] : 1.0f;                 \
                    const float pw = p_vec[row] * wc;                                       \
                    HAPLA_OMP_SIMD(omp simd)                                                \
                    for (int k = 0; k < K; ++k) pp_w[k] += pw * pr[k];                      \
                    for (int d = 0; d < D; ++d) {                                           \
                        const float yw = yr[d] * wc;                                        \
                        float *__restrict yrow = ytp_w + (ptrdiff_t)d * K;                  \
                        HAPLA_OMP_SIMD(omp simd)                                            \
                        for (int k = 0; k < K; ++k) yrow[k] += yw * pr[k];                  \
                    }                                                                       \
                    for (int k = 0; k < K; ++k) {                                           \
                        const float pk = pr[k] * wc;                                        \
                        float *__restrict prow = ptp_w + (ptrdiff_t)k * K;                  \
                        HAPLA_OMP_SIMD(omp simd)                                            \
                        for (int l = k; l < K; ++l) prow[l] += pk * pr[l];                  \
                    }                                                                       \
                }                                                                           \
                if (p_win != pwin_s) free(p_win);                                           \
            } else if (want_gram) {                                                         \
                for (ptrdiff_t c = 0; c < C; ++c) {                                         \
                    const ptrdiff_t row = off + c;                                          \
                    const float *__restrict pr = P + row * K;                               \
                    const float *__restrict yr = Y + row * D;                               \
                    const float wc = weights != NULL ? weights[row] : 1.0f;                 \
                    const float pw = p_vec[row] * wc;                                       \
                    HAPLA_OMP_SIMD(omp simd)                                                \
                    for (int k = 0; k < K; ++k) pp_w[k] += pw * pr[k];                      \
                    for (int d = 0; d < D; ++d) {                                           \
                        const float yw = yr[d] * wc;                                        \
                        float *__restrict yrow = ytp_w + (ptrdiff_t)d * K;                  \
                        HAPLA_OMP_SIMD(omp simd)                                            \
                        for (int k = 0; k < K; ++k) yrow[k] += yw * pr[k];                  \
                    }                                                                       \
                    for (int k = 0; k < K; ++k) {                                           \
                        const float pk = pr[k] * wc;                                        \
                        float *__restrict prow = ptp_w + (ptrdiff_t)k * K;                  \
                        HAPLA_OMP_SIMD(omp simd)                                            \
                        for (int l = k; l < K; ++l) prow[l] += pk * pr[l];                  \
                    }                                                                       \
                }                                                                           \
            }                                                                               \
        }                                                                                   \
        if (want_gram) {                                                                    \
            for (int k = 0; k < K; ++k) pp_out[k] = (double)pp_w[k];                        \
            for (ptrdiff_t t = 0; t < dk; ++t) ytp_out[t] = (double)ytp_w[t];               \
            for (int k = 0; k < K; ++k) {                                                   \
                const float *prow = ptp_w + (ptrdiff_t)k * K;                               \
                double *dout = ptp_out + (ptrdiff_t)k * K;                                  \
                for (int l = k; l < K; ++l) dout[l] = (double)prow[l];                      \
            }                                                                               \
        }                                                                                   \
        if (col_sum != col_s) free(col_sum);                                                \
        if (ptp_w != ptp_s) free(ptp_w);                                                    \
        if (ytp_w != ytp_s) free(ytp_w);                                                    \
        if (pp_w != pp_s) free(pp_w);                                                       \
        return 0;

    #if HAPLA_NEON
    // Fast ARM64 NEON L1-staged padded-4 specialized kernel for K <= 16, D <= 16
    static int hapla_als_part_neon_le16(
            const float *__restrict Y, float *__restrict P,
            const float *__restrict M1, const float *__restrict p_vec,
            const float *__restrict shift, const float *__restrict weights,
            const uint32_t *__restrict k_vec, const uint32_t *__restrict c_vec,
            ptrdiff_t w0, ptrdiff_t w1, int D, int K, int write_p,
            double *__restrict ptp_out, double *__restrict ytp_out, double *__restrict pp_out) {
        const float32x4_t vlo = vdupq_n_f32(1e-5f), vhi = vdupq_n_f32(1.0f - 1e-5f);
        const float32x4_t vone = vdupq_n_f32(1.0f);
        const int want_gram = ptp_out != NULL;
        HAPLA_ALIGN(16) float sh_pad[16] = {0};
        HAPLA_ALIGN(16) float m1_pad[16 * 16];
        HAPLA_ALIGN(16) float ptp_p[16 * 16];
        HAPLA_ALIGN(16) float ytp_p[16 * 16];
        HAPLA_ALIGN(16) float pp_p[16];
        HAPLA_ALIGN(16) float p_win_s[255 * 16];
        const int nvec = (K + 3) >> 2;
        if (M1 != NULL) {
            for (int k = 0; k < K; ++k) sh_pad[k] = shift[k];
            memset(m1_pad, 0, (size_t)D * 16 * sizeof(float));
            for (int d = 0; d < D; ++d)
                for (int k = 0; k < K; ++k) m1_pad[d * 16 + k] = M1[d * K + k];
        }
        if (want_gram) {
            memset(ptp_p, 0, sizeof(ptp_p));
            memset(ytp_p, 0, sizeof(ytp_p));
            memset(pp_p, 0, sizeof(pp_p));
        }
        float32x4_t sh[4], vpp[4];
        for (int v = 0; v < nvec; ++v) {
            sh[v] = vld1q_f32(sh_pad + v * 4);
            vpp[v] = vdupq_n_f32(0.0f);
        }
        for (ptrdiff_t w = w0; w < w1; ++w) {
            const ptrdiff_t C = (ptrdiff_t)k_vec[w];
            if (C == 0) continue;
            const ptrdiff_t off = (ptrdiff_t)c_vec[w];
            if (M1 != NULL) {
                float *p_win = C <= 255 ? p_win_s : (float *)malloc((size_t)C * 16 * sizeof(float));
                if (!p_win) return -1;
                float32x4_t cs[4];
                for (int v = 0; v < nvec; ++v) cs[v] = vdupq_n_f32(0.0f);
                for (ptrdiff_t c = 0; c < C; ++c) {
                    const ptrdiff_t row = off + c;
                    const float *__restrict yr = Y + row * D;
                    const float32x4_t vpc = vdupq_n_f32(p_vec[row]);
                    float32x4_t a[4];
                    for (int v = 0; v < nvec; ++v) a[v] = vmulq_f32(vpc, sh[v]);
                    for (int d = 0; d < D; ++d) {
                        const float32x4_t vyd = vdupq_n_f32(yr[d]);
                        const float *md = m1_pad + d * 16;
                        for (int v = 0; v < nvec; ++v)
                            a[v] = vfmaq_f32(a[v], vyd, vld1q_f32(md + v * 4));
                    }
                    float *pw = p_win + c * 16;
                    for (int v = 0; v < nvec; ++v) {
                        a[v] = vminq_f32(vmaxq_f32(a[v], vlo), vhi);
                        cs[v] = vaddq_f32(cs[v], a[v]);
                        vst1q_f32(pw + v * 4, a[v]);
                    }
                }
                float32x4_t iv[4];
                for (int v = 0; v < nvec; ++v) iv[v] = vdivq_f32(vone, cs[v]);
                for (ptrdiff_t c = 0; c < C; ++c) {
                    const ptrdiff_t row = off + c;
                    const float *pw = p_win + c * 16;
                    float32x4_t p[4];
                    for (int v = 0; v < nvec; ++v)
                        p[v] = vmulq_f32(vld1q_f32(pw + v * 4), iv[v]);
                    if (write_p && P != NULL) {
                        float *__restrict pr = P + row * K;
                        HAPLA_ALIGN(16) float tmp[16];
                        for (int v = 0; v < nvec; ++v) vst1q_f32(tmp + v * 4, p[v]);
                        for (int k = 0; k < K; ++k) pr[k] = tmp[k];
                    }
                    if (!want_gram) continue;
                    const float *__restrict yr = Y + row * D;
                    const float wc = weights != NULL ? weights[row] : 1.0f;
                    const float32x4_t vwc = vdupq_n_f32(wc);
                    const float32x4_t vpw = vdupq_n_f32(p_vec[row] * wc);
                    for (int v = 0; v < nvec; ++v) vpp[v] = vfmaq_f32(vpp[v], vpw, p[v]);
                    for (int d = 0; d < D; ++d) {
                        const float32x4_t vyw = vdupq_n_f32(yr[d] * wc);
                        float *yrow = ytp_p + d * 16;
                        for (int v = 0; v < nvec; ++v)
                            vst1q_f32(yrow + v * 4, vfmaq_f32(vld1q_f32(yrow + v * 4), vyw, p[v]));
                    }
                    for (int kv = 0; kv < nvec; ++kv) {
                        const float32x4_t pwc = vmulq_f32(p[kv], vwc);
                        const int kb = kv * 4;
                        if (kb < K) {
                            float *prow = ptp_p + kb * 16;
                            for (int v = kv; v < nvec; ++v)
                                vst1q_f32(prow + v * 4, vfmaq_laneq_f32(vld1q_f32(prow + v * 4), p[v], pwc, 0));
                        }
                        if (kb + 1 < K) {
                            float *prow = ptp_p + (kb + 1) * 16;
                            for (int v = kv; v < nvec; ++v)
                                vst1q_f32(prow + v * 4, vfmaq_laneq_f32(vld1q_f32(prow + v * 4), p[v], pwc, 1));
                        }
                        if (kb + 2 < K) {
                            float *prow = ptp_p + (kb + 2) * 16;
                            for (int v = kv; v < nvec; ++v)
                                vst1q_f32(prow + v * 4, vfmaq_laneq_f32(vld1q_f32(prow + v * 4), p[v], pwc, 2));
                        }
                        if (kb + 3 < K) {
                            float *prow = ptp_p + (kb + 3) * 16;
                            for (int v = kv; v < nvec; ++v)
                                vst1q_f32(prow + v * 4, vfmaq_laneq_f32(vld1q_f32(prow + v * 4), p[v], pwc, 3));
                        }
                    }
                }
                if (p_win != p_win_s) free(p_win);
            } else if (want_gram) {
                for (ptrdiff_t c = 0; c < C; ++c) {
                    const ptrdiff_t row = off + c;
                    const float *__restrict pr = P + row * K;
                    const float *__restrict yr = Y + row * D;
                    HAPLA_ALIGN(16) float tmp[16] = {0};
                    for (int k = 0; k < K; ++k) tmp[k] = pr[k];
                    float32x4_t p[4];
                    for (int v = 0; v < nvec; ++v) p[v] = vld1q_f32(tmp + v * 4);
                    const float wc = weights != NULL ? weights[row] : 1.0f;
                    const float32x4_t vwc = vdupq_n_f32(wc);
                    const float32x4_t vpw = vdupq_n_f32(p_vec[row] * wc);
                    for (int v = 0; v < nvec; ++v) vpp[v] = vfmaq_f32(vpp[v], vpw, p[v]);
                    for (int d = 0; d < D; ++d) {
                        const float32x4_t vyw = vdupq_n_f32(yr[d] * wc);
                        float *yrow = ytp_p + d * 16;
                        for (int v = 0; v < nvec; ++v)
                            vst1q_f32(yrow + v * 4, vfmaq_f32(vld1q_f32(yrow + v * 4), vyw, p[v]));
                    }
                    for (int kv = 0; kv < nvec; ++kv) {
                        const float32x4_t pwc = vmulq_f32(p[kv], vwc);
                        const int kb = kv * 4;
                        if (kb < K) {
                            float *prow = ptp_p + kb * 16;
                            for (int v = kv; v < nvec; ++v)
                                vst1q_f32(prow + v * 4, vfmaq_laneq_f32(vld1q_f32(prow + v * 4), p[v], pwc, 0));
                        }
                        if (kb + 1 < K) {
                            float *prow = ptp_p + (kb + 1) * 16;
                            for (int v = kv; v < nvec; ++v)
                                vst1q_f32(prow + v * 4, vfmaq_laneq_f32(vld1q_f32(prow + v * 4), p[v], pwc, 1));
                        }
                        if (kb + 2 < K) {
                            float *prow = ptp_p + (kb + 2) * 16;
                            for (int v = kv; v < nvec; ++v)
                                vst1q_f32(prow + v * 4, vfmaq_laneq_f32(vld1q_f32(prow + v * 4), p[v], pwc, 2));
                        }
                        if (kb + 3 < K) {
                            float *prow = ptp_p + (kb + 3) * 16;
                            for (int v = kv; v < nvec; ++v)
                                vst1q_f32(prow + v * 4, vfmaq_laneq_f32(vld1q_f32(prow + v * 4), p[v], pwc, 3));
                        }
                    }
                }
            }
        }
        if (want_gram) {
            for (int v = 0; v < nvec; ++v) vst1q_f32(pp_p + v * 4, vpp[v]);
            for (int k = 0; k < K; ++k) pp_out[k] = (double)pp_p[k];
            for (int d = 0; d < D; ++d)
                for (int k = 0; k < K; ++k) ytp_out[d * K + k] = (double)ytp_p[d * 16 + k];
            for (int k = 0; k < K; ++k)
                for (int l = k; l < K; ++l) ptp_out[k * K + l] = (double)ptp_p[k * 16 + l];
        }
        return 0;
    }
    #endif

    static int hapla_als_part_base(
            const float *__restrict Y, float *__restrict P,
            const float *__restrict M1, const float *__restrict p_vec,
            const float *__restrict shift, const float *__restrict weights,
            const uint32_t *__restrict k_vec, const uint32_t *__restrict c_vec,
            ptrdiff_t w0, ptrdiff_t w1, int D, int K, int write_p,
            double *__restrict ptp_out, double *__restrict ytp_out, double *__restrict pp_out) {
        #if HAPLA_NEON
        if (K >= 1 && K <= 16 && D <= 16) {
            return hapla_als_part_neon_le16(
                Y, P, M1, p_vec, shift, weights, k_vec, c_vec, w0, w1, D, K, write_p,
                ptp_out, ytp_out, pp_out);
        }
        #endif
        HAPLA_ALS_PART_BODY
    }

    #if HAPLA_AVX2_FMA
    // Fast AVX2+FMA L1-staged padded-8 specialized kernel for K <= 16
    HAPLA_TARGET_AVX2_FMA
    static int hapla_als_part_avx2_le16(
            const float *__restrict Y, float *__restrict P,
            const float *__restrict M1, const float *__restrict p_vec,
            const float *__restrict shift, const float *__restrict weights,
            const uint32_t *__restrict k_vec, const uint32_t *__restrict c_vec,
            ptrdiff_t w0, ptrdiff_t w1, int D, int K, int write_p,
            double *__restrict ptp_out, double *__restrict ytp_out, double *__restrict pp_out) {
        const __m256 vlo = _mm256_set1_ps(1e-5f), vhi = _mm256_set1_ps(1.0f - 1e-5f);
        const __m256 vone = _mm256_set1_ps(1.0f);
        const int want_gram = ptp_out != NULL;
        HAPLA_ALIGN(32) float sh_pad[16] = {0};
        HAPLA_ALIGN(32) float m1_pad[16 * 16];
        HAPLA_ALIGN(32) float ptp_p[16 * 16];
        HAPLA_ALIGN(32) float ytp_p[16 * 16];
        HAPLA_ALIGN(32) float pp_p[16];
        HAPLA_ALIGN(32) float pwc_s[16];
        HAPLA_ALIGN(32) float p_win_s[255 * 16];
        const int nvec = K > 8 ? 2 : 1;
        if (M1 != NULL) {
            for (int k = 0; k < K; ++k) sh_pad[k] = shift[k];
            memset(m1_pad, 0, (size_t)D * 16 * sizeof(float));
            for (int d = 0; d < D; ++d)
                for (int k = 0; k < K; ++k) m1_pad[d * 16 + k] = M1[d * K + k];
        }
        if (want_gram) {
            memset(ptp_p, 0, sizeof(ptp_p));
            memset(ytp_p, 0, sizeof(ytp_p));
            memset(pp_p, 0, sizeof(pp_p));
        }
        const __m256 sh0 = _mm256_load_ps(sh_pad);
        const __m256 sh1 = nvec == 2 ? _mm256_load_ps(sh_pad + 8) : _mm256_setzero_ps();
        __m256 vpp0 = _mm256_setzero_ps(), vpp1 = _mm256_setzero_ps();
        for (ptrdiff_t w = w0; w < w1; ++w) {
            const ptrdiff_t C = (ptrdiff_t)k_vec[w];
            if (C == 0) continue;
            const ptrdiff_t off = (ptrdiff_t)c_vec[w];
            if (M1 != NULL) {
                float *p_win = C <= 255 ? p_win_s : (float *)malloc((size_t)C * 16 * sizeof(float));
                if (!p_win) return -1;
                __m256 cs0 = _mm256_setzero_ps(), cs1 = _mm256_setzero_ps();
                for (ptrdiff_t c = 0; c < C; ++c) {
                    const ptrdiff_t row = off + c;
                    const float *__restrict yr = Y + row * D;
                    const __m256 vpc = _mm256_set1_ps(p_vec[row]);
                    __m256 a0 = _mm256_mul_ps(vpc, sh0);
                    __m256 a1 = nvec == 2 ? _mm256_mul_ps(vpc, sh1) : _mm256_setzero_ps();
                    for (int d = 0; d < D; ++d) {
                        const __m256 vyd = _mm256_set1_ps(yr[d]);
                        a0 = _mm256_fmadd_ps(vyd, _mm256_load_ps(m1_pad + d * 16), a0);
                        if (nvec == 2)
                            a1 = _mm256_fmadd_ps(vyd, _mm256_load_ps(m1_pad + d * 16 + 8), a1);
                    }
                    float *pw = p_win + c * 16;
                    a0 = _mm256_min_ps(_mm256_max_ps(a0, vlo), vhi);
                    cs0 = _mm256_add_ps(cs0, a0);
                    _mm256_storeu_ps(pw, a0);
                    if (nvec == 2) {
                        a1 = _mm256_min_ps(_mm256_max_ps(a1, vlo), vhi);
                        cs1 = _mm256_add_ps(cs1, a1);
                        _mm256_storeu_ps(pw + 8, a1);
                    }
                }
                const __m256 iv0 = _mm256_div_ps(vone, cs0);
                const __m256 iv1 = nvec == 2 ? _mm256_div_ps(vone, cs1) : _mm256_setzero_ps();
                for (ptrdiff_t c = 0; c < C; ++c) {
                    const ptrdiff_t row = off + c;
                    const float *pw = p_win + c * 16;
                    const __m256 p0 = _mm256_mul_ps(_mm256_loadu_ps(pw), iv0);
                    const __m256 p1 = nvec == 2 ? _mm256_mul_ps(_mm256_loadu_ps(pw + 8), iv1)
                                                : _mm256_setzero_ps();
                    if (write_p && P != NULL) {
                        float *__restrict pr = P + row * K;
                        HAPLA_ALIGN(32) float tmp[16];
                        _mm256_store_ps(tmp, p0);
                        if (nvec == 2) _mm256_store_ps(tmp + 8, p1);
                        for (int k = 0; k < K; ++k) pr[k] = tmp[k];
                    }
                    if (!want_gram) continue;
                    const float *__restrict yr = Y + row * D;
                    const float wc = weights != NULL ? weights[row] : 1.0f;
                    const __m256 vwc = _mm256_set1_ps(wc);
                    _mm256_store_ps(pwc_s, _mm256_mul_ps(p0, vwc));
                    if (nvec == 2) _mm256_store_ps(pwc_s + 8, _mm256_mul_ps(p1, vwc));
                    const __m256 vpw = _mm256_set1_ps(p_vec[row] * wc);
                    vpp0 = _mm256_fmadd_ps(vpw, p0, vpp0);
                    if (nvec == 2) vpp1 = _mm256_fmadd_ps(vpw, p1, vpp1);
                    for (int d = 0; d < D; ++d) {
                        const __m256 vyw = _mm256_set1_ps(yr[d] * wc);
                        float *yrow = ytp_p + d * 16;
                        _mm256_store_ps(yrow, _mm256_fmadd_ps(vyw, p0, _mm256_load_ps(yrow)));
                        if (nvec == 2)
                            _mm256_store_ps(
                                yrow + 8, _mm256_fmadd_ps(vyw, p1, _mm256_load_ps(yrow + 8)));
                    }
                    for (int k = 0; k < K; ++k) {
                        const __m256 vpk = _mm256_set1_ps(pwc_s[k]);
                        float *prow = ptp_p + k * 16;
                        if (k < 8)
                            _mm256_store_ps(prow, _mm256_fmadd_ps(vpk, p0, _mm256_load_ps(prow)));
                        if (nvec == 2)
                            _mm256_store_ps(
                                prow + 8, _mm256_fmadd_ps(vpk, p1, _mm256_load_ps(prow + 8)));
                    }
                }
                if (p_win != p_win_s) free(p_win);
            } else if (want_gram) {
                for (ptrdiff_t c = 0; c < C; ++c) {
                    const ptrdiff_t row = off + c;
                    const float *__restrict pr = P + row * K;
                    const float *__restrict yr = Y + row * D;
                    HAPLA_ALIGN(32) float tmp[16] = {0};
                    for (int k = 0; k < K; ++k) tmp[k] = pr[k];
                    const __m256 p0 = _mm256_load_ps(tmp);
                    const __m256 p1 = nvec == 2 ? _mm256_load_ps(tmp + 8) : _mm256_setzero_ps();
                    const float wc = weights != NULL ? weights[row] : 1.0f;
                    const __m256 vwc = _mm256_set1_ps(wc);
                    _mm256_store_ps(pwc_s, _mm256_mul_ps(p0, vwc));
                    if (nvec == 2) _mm256_store_ps(pwc_s + 8, _mm256_mul_ps(p1, vwc));
                    const __m256 vpw = _mm256_set1_ps(p_vec[row] * wc);
                    vpp0 = _mm256_fmadd_ps(vpw, p0, vpp0);
                    if (nvec == 2) vpp1 = _mm256_fmadd_ps(vpw, p1, vpp1);
                    for (int d = 0; d < D; ++d) {
                        const __m256 vyw = _mm256_set1_ps(yr[d] * wc);
                        float *yrow = ytp_p + d * 16;
                        _mm256_store_ps(yrow, _mm256_fmadd_ps(vyw, p0, _mm256_load_ps(yrow)));
                        if (nvec == 2)
                            _mm256_store_ps(
                                yrow + 8, _mm256_fmadd_ps(vyw, p1, _mm256_load_ps(yrow + 8)));
                    }
                    for (int k = 0; k < K; ++k) {
                        const __m256 vpk = _mm256_set1_ps(pwc_s[k]);
                        float *prow = ptp_p + k * 16;
                        if (k < 8)
                            _mm256_store_ps(prow, _mm256_fmadd_ps(vpk, p0, _mm256_load_ps(prow)));
                        if (nvec == 2)
                            _mm256_store_ps(
                                prow + 8, _mm256_fmadd_ps(vpk, p1, _mm256_load_ps(prow + 8)));
                    }
                }
            }
        }
        if (want_gram) {
            _mm256_store_ps(pp_p, vpp0);
            if (nvec == 2) _mm256_store_ps(pp_p + 8, vpp1);
            for (int k = 0; k < K; ++k) pp_out[k] = (double)pp_p[k];
            for (int d = 0; d < D; ++d)
                for (int k = 0; k < K; ++k) ytp_out[d * K + k] = (double)ytp_p[d * 16 + k];
            for (int k = 0; k < K; ++k)
                for (int l = k; l < K; ++l) ptp_out[k * K + l] = (double)ptp_p[k * 16 + l];
        }
        return 0;
    }

    HAPLA_TARGET_AVX2_FMA
    static int hapla_als_part_avx2(
            const float *__restrict Y, float *__restrict P,
            const float *__restrict M1, const float *__restrict p_vec,
            const float *__restrict shift, const float *__restrict weights,
            const uint32_t *__restrict k_vec, const uint32_t *__restrict c_vec,
            ptrdiff_t w0, ptrdiff_t w1, int D, int K, int write_p,
            double *__restrict ptp_out, double *__restrict ytp_out, double *__restrict pp_out) {
        if (K >= 1 && K <= 16 && D <= 16) {
            return hapla_als_part_avx2_le16(
                Y, P, M1, p_vec, shift, weights, k_vec, c_vec, w0, w1, D, K, write_p,
                ptp_out, ytp_out, pp_out);
        }
        HAPLA_ALS_PART_BODY
    }
    #endif

    #if HAPLA_AVX512
    // Fast AVX-512F L1-staged single-ZMM kernel for K <= 16, D <= 16
    HAPLA_TARGET_AVX512
    static int hapla_als_part_avx512_le16(
            const float *__restrict Y, float *__restrict P,
            const float *__restrict M1, const float *__restrict p_vec,
            const float *__restrict shift, const float *__restrict weights,
            const uint32_t *__restrict k_vec, const uint32_t *__restrict c_vec,
            ptrdiff_t w0, ptrdiff_t w1, int D, int K, int write_p,
            double *__restrict ptp_out, double *__restrict ytp_out, double *__restrict pp_out) {
        const __mmask16 km = (__mmask16)((1U << K) - 1U);
        const __m512 vlo = _mm512_set1_ps(1e-5f), vhi = _mm512_set1_ps(1.0f - 1e-5f);
        const __m512 vone = _mm512_set1_ps(1.0f);
        const int want_gram = ptp_out != NULL;
        HAPLA_ALIGN(64) float m1_pad[16 * 16];
        HAPLA_ALIGN(64) float ptp_p[16 * 16];
        HAPLA_ALIGN(64) float ytp_p[16 * 16];
        HAPLA_ALIGN(64) float pp_p[16];
        HAPLA_ALIGN(64) float pwc_s[16];
        HAPLA_ALIGN(64) float p_win_s[255 * 16];
        const __m512 sh0 = M1 != NULL ? _mm512_maskz_loadu_ps(km, shift) : _mm512_setzero_ps();
        if (M1 != NULL) {
            memset(m1_pad, 0, (size_t)D * 16 * sizeof(float));
            for (int d = 0; d < D; ++d)
                for (int k = 0; k < K; ++k) m1_pad[d * 16 + k] = M1[d * K + k];
        }
        if (want_gram) {
            memset(ptp_p, 0, sizeof(ptp_p));
            memset(ytp_p, 0, sizeof(ytp_p));
        }
        __m512 vpp0 = _mm512_setzero_ps();
        for (ptrdiff_t w = w0; w < w1; ++w) {
            const ptrdiff_t C = (ptrdiff_t)k_vec[w];
            if (C == 0) continue;
            const ptrdiff_t off = (ptrdiff_t)c_vec[w];
            if (M1 != NULL) {
                float *p_win = C <= 255 ? p_win_s : (float *)malloc((size_t)C * 16 * sizeof(float));
                if (!p_win) return -1;
                __m512 cs0 = _mm512_setzero_ps();
                for (ptrdiff_t c = 0; c < C; ++c) {
                    const ptrdiff_t row = off + c;
                    const float *__restrict yr = Y + row * D;
                    __m512 a0 = _mm512_mul_ps(_mm512_set1_ps(p_vec[row]), sh0);
                    for (int d = 0; d < D; ++d)
                        a0 = _mm512_fmadd_ps(_mm512_set1_ps(yr[d]), _mm512_load_ps(m1_pad + d * 16), a0);
                    a0 = _mm512_min_ps(_mm512_max_ps(a0, vlo), vhi);
                    cs0 = _mm512_add_ps(cs0, a0);
                    _mm512_storeu_ps(p_win + c * 16, a0);
                }
                const __m512 iv0 = _mm512_div_ps(vone, cs0);
                for (ptrdiff_t c = 0; c < C; ++c) {
                    const ptrdiff_t row = off + c;
                    const __m512 p0 = _mm512_mul_ps(_mm512_loadu_ps(p_win + c * 16), iv0);
                    if (write_p && P != NULL)
                        _mm512_mask_storeu_ps(P + row * K, km, p0);
                    if (!want_gram) continue;
                    const float *__restrict yr = Y + row * D;
                    const float wc = weights != NULL ? weights[row] : 1.0f;
                    _mm512_store_ps(pwc_s, _mm512_mul_ps(p0, _mm512_set1_ps(wc)));
                    vpp0 = _mm512_fmadd_ps(_mm512_set1_ps(p_vec[row] * wc), p0, vpp0);
                    for (int d = 0; d < D; ++d) {
                        float *yrow = ytp_p + d * 16;
                        _mm512_store_ps(
                            yrow, _mm512_fmadd_ps(_mm512_set1_ps(yr[d] * wc), p0, _mm512_load_ps(yrow)));
                    }
                    for (int k = 0; k < K; ++k) {
                        float *prow = ptp_p + k * 16;
                        _mm512_store_ps(
                            prow, _mm512_fmadd_ps(_mm512_set1_ps(pwc_s[k]), p0, _mm512_load_ps(prow)));
                    }
                }
                if (p_win != p_win_s) free(p_win);
            } else if (want_gram) {
                for (ptrdiff_t c = 0; c < C; ++c) {
                    const ptrdiff_t row = off + c;
                    const float *__restrict pr = P + row * K;
                    const float *__restrict yr = Y + row * D;
                    const __m512 p0 = _mm512_maskz_loadu_ps(km, pr);
                    const float wc = weights != NULL ? weights[row] : 1.0f;
                    _mm512_store_ps(pwc_s, _mm512_mul_ps(p0, _mm512_set1_ps(wc)));
                    vpp0 = _mm512_fmadd_ps(_mm512_set1_ps(p_vec[row] * wc), p0, vpp0);
                    for (int d = 0; d < D; ++d) {
                        float *yrow = ytp_p + d * 16;
                        _mm512_store_ps(
                            yrow, _mm512_fmadd_ps(_mm512_set1_ps(yr[d] * wc), p0, _mm512_load_ps(yrow)));
                    }
                    for (int k = 0; k < K; ++k) {
                        float *prow = ptp_p + k * 16;
                        _mm512_store_ps(
                            prow, _mm512_fmadd_ps(_mm512_set1_ps(pwc_s[k]), p0, _mm512_load_ps(prow)));
                    }
                }
            }
        }
        if (want_gram) {
            _mm512_store_ps(pp_p, vpp0);
            for (int k = 0; k < K; ++k) pp_out[k] = (double)pp_p[k];
            for (int d = 0; d < D; ++d)
                for (int k = 0; k < K; ++k) ytp_out[d * K + k] = (double)ytp_p[d * 16 + k];
            for (int k = 0; k < K; ++k)
                for (int l = k; l < K; ++l) ptp_out[k * K + l] = (double)ptp_p[k * 16 + l];
        }
        return 0;
    }

    HAPLA_TARGET_AVX512
    static int hapla_als_part_avx512(
            const float *__restrict Y, float *__restrict P,
            const float *__restrict M1, const float *__restrict p_vec,
            const float *__restrict shift, const float *__restrict weights,
            const uint32_t *__restrict k_vec, const uint32_t *__restrict c_vec,
            ptrdiff_t w0, ptrdiff_t w1, int D, int K, int write_p,
            double *__restrict ptp_out, double *__restrict ytp_out, double *__restrict pp_out) {
        if (K >= 1 && K <= 16 && D <= 16) {
            return hapla_als_part_avx512_le16(
                Y, P, M1, p_vec, shift, weights, k_vec, c_vec, w0, w1, D, K, write_p,
                ptp_out, ytp_out, pp_out);
        }
        HAPLA_ALS_PART_BODY
    }
    #endif
    #undef HAPLA_ALS_PART_BODY

    // Branchless-friendly likelihood and EM window kernels with runtime AVX-512 / AVX2+FMA dispatch
    static double hapla_likelihood_win_base(
            const uint8_t *__restrict z, const double *__restrict p,
            const double *__restrict q, ptrdiff_t N, int K, int missing) {
        hapla_log_acc acc;
        hapla_log_init(&acc);
        if (!missing) {
            for (ptrdiff_t i = 0; i < N; ++i) {
                const double *qi = q + i * K;
                double h0, h1;
                hapla_dot2_f64_base(
                    p + (ptrdiff_t)z[2 * i] * K, p + (ptrdiff_t)z[2 * i + 1] * K, qi, K, &h0, &h1);
                hapla_log_mul2(&acc, h0, h1);
            }
        } else {
            for (ptrdiff_t i = 0; i < N; ++i) {
                const uint8_t c0 = z[2 * i], c1 = z[2 * i + 1];
                const double *qi = q + i * K;
                if (c0 != 255 && c1 != 255) {
                    double h0, h1;
                    hapla_dot2_f64_base(
                        p + (ptrdiff_t)c0 * K, p + (ptrdiff_t)c1 * K, qi, K, &h0, &h1);
                    hapla_log_mul2(&acc, h0, h1);
                } else if (c0 != 255 || c1 != 255) {
                    const uint8_t c = c0 != 255 ? c0 : c1;
                    hapla_log_mul1(&acc, hapla_dot_f64_base(p + (ptrdiff_t)c * K, qi, K));
                }
            }
        }
        return hapla_log_finish(&acc);
    }

    HAPLA_NOINLINE
    static void hapla_em_slow_one(
            const double *__restrict pc, const double *__restrict qi,
            double *__restrict pt_c, double *__restrict qt_i,
            double h, double weight, int K) {
        if (!(h > 0.0)) return;
        if (pt_c != NULL) {
            for (int k = 0; k < K; ++k) {
                if (qi[k] != 0.0) pt_c[k] += qi[k] / h;
                if (pc[k] != 0.0) qt_i[k] += weight * (pc[k] / h);
            }
        } else {
            for (int k = 0; k < K; ++k) {
                if (pc[k] != 0.0) qt_i[k] += weight * (pc[k] / h);
            }
        }
    }

    #define HAPLA_EM_WIN_BODY(KK_EXPR, DOT1, DOT2, AXPY1, AXPY2, AXPY2Q)                \
        const int KK = (KK_EXPR);                                                       \
        if (!missing) {                                                                 \
            for (ptrdiff_t i = 0; i < N; ++i) {                                         \
                const uint8_t c0 = z[2 * i], c1 = z[2 * i + 1];                         \
                const double *__restrict qi = q + i * KK;                               \
                double *__restrict qti = qt + i * KK;                                   \
                const double *__restrict p0 = p + (ptrdiff_t)c0 * KK;                   \
                const double *__restrict p1 = p + (ptrdiff_t)c1 * KK;                   \
                double h0, h1;                                                          \
                DOT2(p0, p1, qi, KK, &h0, &h1);                                         \
                if (__builtin_expect(h0 >= 1e-300 && h1 >= 1e-300, 1)) {                \
                    double r0, r1;                                                      \
                    hapla_inv2(h0, h1, &r0, &r1);                                       \
                    AXPY2Q(qti, p0, p1, weight * r0, weight * r1, KK);                  \
                    if (pt != NULL) {                                                   \
                        if (c0 == c1) {                                                 \
                            AXPY1(pt + (ptrdiff_t)c0 * KK, qi, r0 + r1, KK);            \
                        } else {                                                        \
                            AXPY2(pt + (ptrdiff_t)c0 * KK, pt + (ptrdiff_t)c1 * KK,     \
                                  qi, r0, r1, KK);                                      \
                        }                                                               \
                    }                                                                   \
                } else {                                                                \
                    hapla_em_slow_one(                                                  \
                        p0, qi, pt != NULL ? pt + (ptrdiff_t)c0 * KK : NULL,            \
                        qti, h0, weight, KK);                                           \
                    hapla_em_slow_one(                                                  \
                        p1, qi, pt != NULL ? pt + (ptrdiff_t)c1 * KK : NULL,            \
                        qti, h1, weight, KK);                                           \
                }                                                                       \
            }                                                                           \
        } else {                                                                        \
            for (ptrdiff_t i = 0; i < N; ++i) {                                         \
                const uint8_t c0 = z[2 * i], c1 = z[2 * i + 1];                         \
                const double *__restrict qi = q + i * KK;                               \
                double *__restrict qti = qt + i * KK;                                   \
                if (c0 != 255 && c1 != 255) {                                           \
                    const double *__restrict p0 = p + (ptrdiff_t)c0 * KK;               \
                    const double *__restrict p1 = p + (ptrdiff_t)c1 * KK;               \
                    double h0, h1;                                                      \
                    DOT2(p0, p1, qi, KK, &h0, &h1);                                     \
                    if (__builtin_expect(h0 >= 1e-300 && h1 >= 1e-300, 1)) {            \
                        double r0, r1;                                                  \
                        hapla_inv2(h0, h1, &r0, &r1);                                   \
                        AXPY2Q(qti, p0, p1, weight * r0, weight * r1, KK);              \
                        if (pt != NULL) {                                               \
                            if (c0 == c1) {                                             \
                                AXPY1(pt + (ptrdiff_t)c0 * KK, qi, r0 + r1, KK);        \
                            } else {                                                    \
                                AXPY2(pt + (ptrdiff_t)c0 * KK, pt + (ptrdiff_t)c1 * KK, \
                                      qi, r0, r1, KK);                                  \
                            }                                                           \
                        }                                                               \
                    } else {                                                            \
                        hapla_em_slow_one(                                              \
                            p0, qi, pt != NULL ? pt + (ptrdiff_t)c0 * KK : NULL,        \
                            qti, h0, weight, KK);                                       \
                        hapla_em_slow_one(                                              \
                            p1, qi, pt != NULL ? pt + (ptrdiff_t)c1 * KK : NULL,        \
                            qti, h1, weight, KK);                                       \
                    }                                                                   \
                } else if (c0 != 255 || c1 != 255) {                                    \
                    const uint8_t c = c0 != 255 ? c0 : c1;                              \
                    const double *__restrict pc = p + (ptrdiff_t)c * KK;                \
                    const double h = DOT1(pc, qi, KK);                                  \
                    if (__builtin_expect(h >= 1e-300, 1)) {                             \
                        const double r = 1.0 / h;                                       \
                        AXPY1(qti, pc, weight * r, KK);                                 \
                        if (pt != NULL) AXPY1(pt + (ptrdiff_t)c * KK, qi, r, KK);       \
                    } else {                                                            \
                        hapla_em_slow_one(                                              \
                            pc, qi, pt != NULL ? pt + (ptrdiff_t)c * KK : NULL,         \
                            qti, h, weight, KK);                                        \
                    }                                                                   \
                }                                                                       \
            }                                                                           \
        }

    static void hapla_em_win_base(
            const uint8_t *__restrict z, const double *__restrict p,
            const double *__restrict q, double *__restrict pt, double *__restrict qt,
            ptrdiff_t N, int K, int missing, double weight) {
        switch (K) {
            case 2: { HAPLA_EM_WIN_BODY(2, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy2_q_f64) break; }
            case 3: { HAPLA_EM_WIN_BODY(3, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy2_q_f64) break; }
            case 4: { HAPLA_EM_WIN_BODY(4, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy2_q_f64) break; }
            case 5: { HAPLA_EM_WIN_BODY(5, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy2_q_f64) break; }
            case 6: { HAPLA_EM_WIN_BODY(6, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy2_q_f64) break; }
            case 7: { HAPLA_EM_WIN_BODY(7, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy2_q_f64) break; }
            case 8: { HAPLA_EM_WIN_BODY(8, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy2_q_f64) break; }
            case 9: { HAPLA_EM_WIN_BODY(9, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy2_q_f64) break; }
            case 10: { HAPLA_EM_WIN_BODY(10, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy2_q_f64) break; }
            case 11: { HAPLA_EM_WIN_BODY(11, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy2_q_f64) break; }
            case 12: { HAPLA_EM_WIN_BODY(12, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy2_q_f64) break; }
            case 13: { HAPLA_EM_WIN_BODY(13, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy2_q_f64) break; }
            case 14: { HAPLA_EM_WIN_BODY(14, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy2_q_f64) break; }
            case 15: { HAPLA_EM_WIN_BODY(15, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy2_q_f64) break; }
            case 16: { HAPLA_EM_WIN_BODY(16, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy2_q_f64) break; }
            default: { HAPLA_EM_WIN_BODY(K, hapla_dot_f64_base, hapla_dot2_f64_base, hapla_axpy1_f64, hapla_axpy2_f64, hapla_axpy2_q_f64) break; }
        }
    }

    #if HAPLA_AVX2_FMA
    HAPLA_TARGET_AVX2_FMA
    static double hapla_likelihood_win_avx2(
            const uint8_t *__restrict z, const double *__restrict p,
            const double *__restrict q, ptrdiff_t N, int K, int missing) {
        hapla_log_acc acc;
        hapla_log_init(&acc);
        if (!missing) {
            if (K == 5) {
                for (ptrdiff_t i = 0; i < N; ++i) {
                    const double *qi = q + i * 5;
                    const double *p0 = p + (ptrdiff_t)z[2 * i] * 5;
                    const double *p1 = p + (ptrdiff_t)z[2 * i + 1] * 5;
                    __m256d qv = _mm256_loadu_pd(qi);
                    double q4 = qi[4];
                    double h0 = hapla_hsum256_pd(_mm256_mul_pd(qv, _mm256_loadu_pd(p0))) + p0[4] * q4;
                    double h1 = hapla_hsum256_pd(_mm256_mul_pd(qv, _mm256_loadu_pd(p1))) + p1[4] * q4;
                    hapla_log_mul2(&acc, h0, h1);
                }
            } else if (K == 8) {
                for (ptrdiff_t i = 0; i < N; ++i) {
                    const double *qi = q + i * 8;
                    const double *p0 = p + (ptrdiff_t)z[2 * i] * 8;
                    const double *p1 = p + (ptrdiff_t)z[2 * i + 1] * 8;
                    __m256d q0 = _mm256_loadu_pd(qi), q1 = _mm256_loadu_pd(qi + 4);
                    double h0 = hapla_hsum256_pd(_mm256_fmadd_pd(
                        q1, _mm256_loadu_pd(p0 + 4), _mm256_mul_pd(q0, _mm256_loadu_pd(p0))));
                    double h1 = hapla_hsum256_pd(_mm256_fmadd_pd(
                        q1, _mm256_loadu_pd(p1 + 4), _mm256_mul_pd(q0, _mm256_loadu_pd(p1))));
                    hapla_log_mul2(&acc, h0, h1);
                }
            } else if (K == 12) {
                for (ptrdiff_t i = 0; i < N; ++i) {
                    const double *qi = q + i * 12;
                    const double *p0 = p + (ptrdiff_t)z[2 * i] * 12;
                    const double *p1 = p + (ptrdiff_t)z[2 * i + 1] * 12;
                    __m256d q0 = _mm256_loadu_pd(qi);
                    __m256d q1 = _mm256_loadu_pd(qi + 4);
                    __m256d q2 = _mm256_loadu_pd(qi + 8);
                    __m256d v0 = _mm256_mul_pd(q0, _mm256_loadu_pd(p0));
                    v0 = _mm256_fmadd_pd(q1, _mm256_loadu_pd(p0 + 4), v0);
                    v0 = _mm256_fmadd_pd(q2, _mm256_loadu_pd(p0 + 8), v0);
                    __m256d v1 = _mm256_mul_pd(q0, _mm256_loadu_pd(p1));
                    v1 = _mm256_fmadd_pd(q1, _mm256_loadu_pd(p1 + 4), v1);
                    v1 = _mm256_fmadd_pd(q2, _mm256_loadu_pd(p1 + 8), v1);
                    hapla_log_mul2(&acc, hapla_hsum256_pd(v0), hapla_hsum256_pd(v1));
                }
            } else if (K <= 4) {
                for (ptrdiff_t i = 0; i < N; ++i) {
                    const double *qi = q + i * K;
                    const double *p0 = p + (ptrdiff_t)z[2 * i] * K;
                    const double *p1 = p + (ptrdiff_t)z[2 * i + 1] * K;
                    double h0 = 0.0, h1 = 0.0;
                    for (int k = 0; k < K; ++k) {
                        h0 += p0[k] * qi[k];
                        h1 += p1[k] * qi[k];
                    }
                    hapla_log_mul2(&acc, h0, h1);
                }
            } else {
                for (ptrdiff_t i = 0; i < N; ++i) {
                    const double *qi = q + i * K;
                    const double *p0 = p + (ptrdiff_t)z[2 * i] * K;
                    const double *p1 = p + (ptrdiff_t)z[2 * i + 1] * K;
                    __m256d v0 = _mm256_setzero_pd(), v1 = _mm256_setzero_pd();
                    int k = 0;
                    for (; k + 4 <= K; k += 4) {
                        __m256d qv = _mm256_loadu_pd(qi + k);
                        v0 = _mm256_fmadd_pd(qv, _mm256_loadu_pd(p0 + k), v0);
                        v1 = _mm256_fmadd_pd(qv, _mm256_loadu_pd(p1 + k), v1);
                    }
                    double h0 = hapla_hsum256_pd(v0), h1 = hapla_hsum256_pd(v1);
                    for (; k < K; ++k) {
                        h0 += p0[k] * qi[k];
                        h1 += p1[k] * qi[k];
                    }
                    hapla_log_mul2(&acc, h0, h1);
                }
            }
        } else {
            for (ptrdiff_t i = 0; i < N; ++i) {
                const uint8_t c0 = z[2 * i], c1 = z[2 * i + 1];
                const double *qi = q + i * K;
                if (c0 != 255 && c1 != 255) {
                    double h0, h1;
                    hapla_dot2_f64_avx2(
                        p + (ptrdiff_t)c0 * K, p + (ptrdiff_t)c1 * K, qi, K, &h0, &h1);
                    hapla_log_mul2(&acc, h0, h1);
                } else if (c0 != 255 || c1 != 255) {
                    const uint8_t c = c0 != 255 ? c0 : c1;
                    hapla_log_mul1(&acc, hapla_dot_f64_avx2(p + (ptrdiff_t)c * K, qi, K));
                }
            }
        }
        return hapla_log_finish(&acc);
    }

    HAPLA_TARGET_AVX2_FMA
    static void hapla_em_win_avx2(
            const uint8_t *__restrict z, const double *__restrict p,
            const double *__restrict q, double *__restrict pt, double *__restrict qt,
            ptrdiff_t N, int K, int missing, double weight) {
        switch (K) {
            case 2: { HAPLA_EM_WIN_BODY(2, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy2_q_f64_avx2) break; }
            case 3: { HAPLA_EM_WIN_BODY(3, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy2_q_f64_avx2) break; }
            case 4: { HAPLA_EM_WIN_BODY(4, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy2_q_f64_avx2) break; }
            case 5: { HAPLA_EM_WIN_BODY(5, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy2_q_f64_avx2) break; }
            case 6: { HAPLA_EM_WIN_BODY(6, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy2_q_f64_avx2) break; }
            case 7: { HAPLA_EM_WIN_BODY(7, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy2_q_f64_avx2) break; }
            case 8: { HAPLA_EM_WIN_BODY(8, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy2_q_f64_avx2) break; }
            case 9: { HAPLA_EM_WIN_BODY(9, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy2_q_f64_avx2) break; }
            case 10: { HAPLA_EM_WIN_BODY(10, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy2_q_f64_avx2) break; }
            case 11: { HAPLA_EM_WIN_BODY(11, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy2_q_f64_avx2) break; }
            case 12: { HAPLA_EM_WIN_BODY(12, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy2_q_f64_avx2) break; }
            case 13: { HAPLA_EM_WIN_BODY(13, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy2_q_f64_avx2) break; }
            case 14: { HAPLA_EM_WIN_BODY(14, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy2_q_f64_avx2) break; }
            case 15: { HAPLA_EM_WIN_BODY(15, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy2_q_f64_avx2) break; }
            case 16: { HAPLA_EM_WIN_BODY(16, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy2_q_f64_avx2) break; }
            default: { HAPLA_EM_WIN_BODY(K, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_axpy1_f64_avx2, hapla_axpy2_f64_avx2, hapla_axpy2_q_f64_avx2) break; }
        }
    }
    #endif

    #if HAPLA_AVX512
    HAPLA_TARGET_AVX512
    static double hapla_likelihood_win_avx512(
            const uint8_t *__restrict z, const double *__restrict p,
            const double *__restrict q, ptrdiff_t N, int K, int missing) {
        hapla_log_acc acc;
        hapla_log_init(&acc);
        if (!missing) {
            if (K == 5) {
                for (ptrdiff_t i = 0; i < N; ++i) {
                    const double *qi = q + i * 5;
                    const double *p0 = p + (ptrdiff_t)z[2 * i] * 5;
                    const double *p1 = p + (ptrdiff_t)z[2 * i + 1] * 5;
                    const __m256d qv = _mm256_loadu_pd(qi);
                    const double q4 = qi[4];
                    const double h0 = hapla_hsum256_pd(_mm256_mul_pd(qv, _mm256_loadu_pd(p0))) + p0[4] * q4;
                    const double h1 = hapla_hsum256_pd(_mm256_mul_pd(qv, _mm256_loadu_pd(p1))) + p1[4] * q4;
                    hapla_log_mul2(&acc, h0, h1);
                }
            } else if (K == 8) {
                for (ptrdiff_t i = 0; i < N; ++i) {
                    const __m512d qv = _mm512_loadu_pd(q + i * 8);
                    const double h0 = hapla_hsum512_pd(
                        _mm512_mul_pd(qv, _mm512_loadu_pd(p + (ptrdiff_t)z[2 * i] * 8)));
                    const double h1 = hapla_hsum512_pd(
                        _mm512_mul_pd(qv, _mm512_loadu_pd(p + (ptrdiff_t)z[2 * i + 1] * 8)));
                    hapla_log_mul2(&acc, h0, h1);
                }
            } else if (K == 12) {
                const __mmask8 m4 = 0x0FU;
                for (ptrdiff_t i = 0; i < N; ++i) {
                    const double *qi = q + i * 12;
                    const double *p0 = p + (ptrdiff_t)z[2 * i] * 12;
                    const double *p1 = p + (ptrdiff_t)z[2 * i + 1] * 12;
                    const __m512d q0 = _mm512_loadu_pd(qi);
                    const __m512d q1 = _mm512_maskz_loadu_pd(m4, qi + 8);
                    const double h0 = hapla_hsum512_pd(_mm512_fmadd_pd(
                        q1, _mm512_maskz_loadu_pd(m4, p0 + 8),
                        _mm512_mul_pd(q0, _mm512_loadu_pd(p0))));
                    const double h1 = hapla_hsum512_pd(_mm512_fmadd_pd(
                        q1, _mm512_maskz_loadu_pd(m4, p1 + 8),
                        _mm512_mul_pd(q0, _mm512_loadu_pd(p1))));
                    hapla_log_mul2(&acc, h0, h1);
                }
            } else if (K <= 4) {
                for (ptrdiff_t i = 0; i < N; ++i) {
                    const double *qi = q + i * K;
                    const double *p0 = p + (ptrdiff_t)z[2 * i] * K;
                    const double *p1 = p + (ptrdiff_t)z[2 * i + 1] * K;
                    double h0 = 0.0, h1 = 0.0;
                    for (int k = 0; k < K; ++k) {
                        h0 += p0[k] * qi[k];
                        h1 += p1[k] * qi[k];
                    }
                    hapla_log_mul2(&acc, h0, h1);
                }
            } else {
                for (ptrdiff_t i = 0; i < N; ++i) {
                    double h0, h1;
                    hapla_dot2_f64_avx512(
                        p + (ptrdiff_t)z[2 * i] * K, p + (ptrdiff_t)z[2 * i + 1] * K,
                        q + i * K, K, &h0, &h1);
                    hapla_log_mul2(&acc, h0, h1);
                }
            }
        } else {
            for (ptrdiff_t i = 0; i < N; ++i) {
                const uint8_t c0 = z[2 * i], c1 = z[2 * i + 1];
                const double *qi = q + i * K;
                if (c0 != 255 && c1 != 255) {
                    double h0, h1;
                    hapla_dot2_f64_avx512(
                        p + (ptrdiff_t)c0 * K, p + (ptrdiff_t)c1 * K, qi, K, &h0, &h1);
                    hapla_log_mul2(&acc, h0, h1);
                } else if (c0 != 255 || c1 != 255) {
                    const uint8_t c = c0 != 255 ? c0 : c1;
                    hapla_log_mul1(&acc, hapla_dot_f64_avx512(p + (ptrdiff_t)c * K, qi, K));
                }
            }
        }
        return hapla_log_finish(&acc);
    }

    HAPLA_TARGET_AVX512
    static void hapla_em_win_avx512(
            const uint8_t *__restrict z, const double *__restrict p,
            const double *__restrict q, double *__restrict pt, double *__restrict qt,
            ptrdiff_t N, int K, int missing, double weight) {
        switch (K) {
            case 2: { HAPLA_EM_WIN_BODY(2, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy2_q_f64_avx512) break; }
            case 3: { HAPLA_EM_WIN_BODY(3, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy2_q_f64_avx512) break; }
            case 4: { HAPLA_EM_WIN_BODY(4, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy2_q_f64_avx512) break; }
            case 5: { HAPLA_EM_WIN_BODY(5, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy2_q_f64_avx512) break; }
            case 6: { HAPLA_EM_WIN_BODY(6, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy2_q_f64_avx512) break; }
            case 7: { HAPLA_EM_WIN_BODY(7, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy2_q_f64_avx512) break; }
            case 8: { HAPLA_EM_WIN_BODY(8, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy2_q_f64_avx512) break; }
            case 9: { HAPLA_EM_WIN_BODY(9, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy2_q_f64_avx512) break; }
            case 10: { HAPLA_EM_WIN_BODY(10, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy2_q_f64_avx512) break; }
            case 11: { HAPLA_EM_WIN_BODY(11, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy2_q_f64_avx512) break; }
            case 12: { HAPLA_EM_WIN_BODY(12, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy2_q_f64_avx512) break; }
            case 13: { HAPLA_EM_WIN_BODY(13, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy2_q_f64_avx512) break; }
            case 14: { HAPLA_EM_WIN_BODY(14, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy2_q_f64_avx512) break; }
            case 15: { HAPLA_EM_WIN_BODY(15, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy2_q_f64_avx512) break; }
            case 16: { HAPLA_EM_WIN_BODY(16, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy2_q_f64_avx512) break; }
            default: { HAPLA_EM_WIN_BODY(K, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_axpy1_f64_avx512, hapla_axpy2_f64_avx512, hapla_axpy2_q_f64_avx512) break; }
        }
    }
    #endif
    #undef HAPLA_EM_WIN_BODY

    #define HAPLA_LIK4_MISS(KK_, DOT1_, DOT2_, STORE_AP_, LOAD_AP_) do { \
        double ap_[4]; \
        STORE_AP_; \
        const uint8_t as_[4] = {a0, a1, a2, a3}, bs_[4] = {b0, b1, b2, b3}; \
        const double *ps_[4] = {P0, P1, P2, P3}; \
        for (int b_ = 0; b_ < 4; ++b_) { \
            const uint8_t ca_ = as_[b_], cb_ = bs_[b_]; \
            if (ca_ != 255 && cb_ != 255) { \
                double h0_, h1_; \
                if (ca_ == cb_) { h0_ = h1_ = DOT1_(ps_[b_] + (ptrdiff_t)ca_ * (KK_), qi, (KK_)); } \
                else { DOT2_(ps_[b_] + (ptrdiff_t)ca_ * (KK_), ps_[b_] + (ptrdiff_t)cb_ * (KK_), qi, (KK_), &h0_, &h1_); } \
                acc[b_].prod = ap_[b_]; \
                hapla_log_mul2(&acc[b_], h0_, h1_); \
                ap_[b_] = acc[b_].prod; \
            } else if (ca_ != 255 || cb_ != 255) { \
                const uint8_t cc_ = ca_ != 255 ? ca_ : cb_; \
                acc[b_].prod = ap_[b_]; \
                hapla_log_mul1(&acc[b_], DOT1_(ps_[b_] + (ptrdiff_t)cc_ * (KK_), qi, (KK_))); \
                ap_[b_] = acc[b_].prod; \
            } \
        } \
        LOAD_AP_; \
    } while (0)

    #if HAPLA_AVX2_FMA || HAPLA_AVX512
    #define HAPLA_LIK_4WIN_X86_BODY(KK_EXPR, DOT1, DOT2, DOT4) \
        const int KK = (KK_EXPR); \
        for (ptrdiff_t i = 0; i < N; ++i) { \
            const double *qi = q + i * KK; \
            const uint8_t a0 = z0[2 * i], b0 = z0[2 * i + 1]; \
            const uint8_t a1 = z1[2 * i], b1 = z1[2 * i + 1]; \
            const uint8_t a2 = z2[2 * i], b2 = z2[2 * i + 1]; \
            const uint8_t a3 = z3[2 * i], b3 = z3[2 * i + 1]; \
            if (__builtin_expect(has_miss && HAPLA_ANY_MISS8(a0, b0, a1, b1, a2, b2, a3, b3), 0)) { \
                HAPLA_LIK4_MISS(KK, DOT1, DOT2, \
                    _mm256_storeu_pd(ap_, acc_p), acc_p = _mm256_loadu_pd(ap_)); \
                continue; \
            } \
            const __m256d hva = DOT4( \
                P0 + (ptrdiff_t)a0 * KK, P1 + (ptrdiff_t)a1 * KK, \
                P2 + (ptrdiff_t)a2 * KK, P3 + (ptrdiff_t)a3 * KK, qi, KK); \
            const __m256d hvb = DOT4( \
                P0 + (ptrdiff_t)b0 * KK, P1 + (ptrdiff_t)b1 * KK, \
                P2 + (ptrdiff_t)b2 * KK, P3 + (ptrdiff_t)b3 * KK, qi, KK); \
            HAPLA_P_LL4(_mm256_mul_pd(hva, hvb), hva, hvb); \
        }
    #endif

    #if HAPLA_AVX2_FMA
    HAPLA_TARGET_AVX2_FMA
    static void hapla_likelihood_4win_avx2(
            const uint8_t *const *z4, const double *const *p4,
            const double *__restrict q, double *__restrict ll4,
            ptrdiff_t N, int K, int has_miss) {
        const __m256d lo100 = _mm256_set1_pd(1e-100), hi100 = _mm256_set1_pd(1e100);
        const __m256d lo200 = _mm256_set1_pd(1e-200), hi200 = _mm256_set1_pd(1e200);
        const uint8_t *z0 = z4[0], *z1 = z4[1], *z2 = z4[2], *z3 = z4[3];
        const double *P0 = p4[0], *P1 = p4[1], *P2 = p4[2], *P3 = p4[3];
        hapla_log_acc acc[4];
        __m256d acc_p = _mm256_set1_pd(1.0);
        for (int b = 0; b < 4; ++b) hapla_log_init(&acc[b]);
        switch (K) {
            case 2: { HAPLA_LIK_4WIN_X86_BODY(2, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2) break; }
            case 3: { HAPLA_LIK_4WIN_X86_BODY(3, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2) break; }
            case 4: { HAPLA_LIK_4WIN_X86_BODY(4, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2) break; }
            case 5: { HAPLA_LIK_4WIN_X86_BODY(5, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2) break; }
            case 6: { HAPLA_LIK_4WIN_X86_BODY(6, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2) break; }
            case 7: { HAPLA_LIK_4WIN_X86_BODY(7, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2) break; }
            case 8: { HAPLA_LIK_4WIN_X86_BODY(8, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2) break; }
            case 9: { HAPLA_LIK_4WIN_X86_BODY(9, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2) break; }
            case 10: { HAPLA_LIK_4WIN_X86_BODY(10, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2) break; }
            case 11: { HAPLA_LIK_4WIN_X86_BODY(11, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2) break; }
            case 12: { HAPLA_LIK_4WIN_X86_BODY(12, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2) break; }
            case 13: { HAPLA_LIK_4WIN_X86_BODY(13, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2) break; }
            case 14: { HAPLA_LIK_4WIN_X86_BODY(14, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2) break; }
            case 15: { HAPLA_LIK_4WIN_X86_BODY(15, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2) break; }
            case 16: { HAPLA_LIK_4WIN_X86_BODY(16, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2) break; }
            default: { HAPLA_LIK_4WIN_X86_BODY(K, hapla_dot_f64_avx2, hapla_dot2_f64_avx2, hapla_dot4_avx2) break; }
        }
        double ap[4];
        _mm256_storeu_pd(ap, acc_p);
        for (int b = 0; b < 4; ++b) {
            acc[b].prod = ap[b];
            ll4[b] = hapla_log_finish(&acc[b]);
        }
    }
    #endif

    #if HAPLA_AVX512
    HAPLA_TARGET_AVX512
    static void hapla_likelihood_4win_avx512(
            const uint8_t *const *z4, const double *const *p4,
            const double *__restrict q, double *__restrict ll4,
            ptrdiff_t N, int K, int has_miss) {
        const __m256d lo100 = _mm256_set1_pd(1e-100), hi100 = _mm256_set1_pd(1e100);
        const __m256d lo200 = _mm256_set1_pd(1e-200), hi200 = _mm256_set1_pd(1e200);
        const uint8_t *z0 = z4[0], *z1 = z4[1], *z2 = z4[2], *z3 = z4[3];
        const double *P0 = p4[0], *P1 = p4[1], *P2 = p4[2], *P3 = p4[3];
        hapla_log_acc acc[4];
        __m256d acc_p = _mm256_set1_pd(1.0);
        for (int b = 0; b < 4; ++b) hapla_log_init(&acc[b]);
        switch (K) {
            case 2: { HAPLA_LIK_4WIN_X86_BODY(2, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512) break; }
            case 3: { HAPLA_LIK_4WIN_X86_BODY(3, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512) break; }
            case 4: { HAPLA_LIK_4WIN_X86_BODY(4, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512) break; }
            case 5: { HAPLA_LIK_4WIN_X86_BODY(5, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512) break; }
            case 6: { HAPLA_LIK_4WIN_X86_BODY(6, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512) break; }
            case 7: { HAPLA_LIK_4WIN_X86_BODY(7, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512) break; }
            case 8: { HAPLA_LIK_4WIN_X86_BODY(8, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512) break; }
            case 9: { HAPLA_LIK_4WIN_X86_BODY(9, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512) break; }
            case 10: { HAPLA_LIK_4WIN_X86_BODY(10, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512) break; }
            case 11: { HAPLA_LIK_4WIN_X86_BODY(11, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512) break; }
            case 12: { HAPLA_LIK_4WIN_X86_BODY(12, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512) break; }
            case 13: { HAPLA_LIK_4WIN_X86_BODY(13, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512) break; }
            case 14: { HAPLA_LIK_4WIN_X86_BODY(14, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512) break; }
            case 15: { HAPLA_LIK_4WIN_X86_BODY(15, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512) break; }
            case 16: { HAPLA_LIK_4WIN_X86_BODY(16, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512) break; }
            default: { HAPLA_LIK_4WIN_X86_BODY(K, hapla_dot_f64_avx512, hapla_dot2_f64_avx512, hapla_dot4_avx512) break; }
        }
        double ap[4];
        _mm256_storeu_pd(ap, acc_p);
        for (int b = 0; b < 4; ++b) {
            acc[b].prod = ap[b];
            ll4[b] = hapla_log_finish(&acc[b]);
        }
    }
    #endif

    #if HAPLA_NEON
    #define HAPLA_LIK_4WIN_NEON_BODY(KK_EXPR) \
        const int KK = (KK_EXPR); \
        for (ptrdiff_t i = 0; i < N; ++i) { \
            const double *qi = q + i * KK; \
            const uint8_t a0 = z0[2 * i], b0 = z0[2 * i + 1]; \
            const uint8_t a1 = z1[2 * i], b1 = z1[2 * i + 1]; \
            const uint8_t a2 = z2[2 * i], b2 = z2[2 * i + 1]; \
            const uint8_t a3 = z3[2 * i], b3 = z3[2 * i + 1]; \
            if (__builtin_expect(has_miss && HAPLA_ANY_MISS8(a0, b0, a1, b1, a2, b2, a3, b3), 0)) { \
                HAPLA_LIK4_MISS(KK, hapla_dot_f64_base, hapla_dot2_f64_base, \
                    vst1q_f64(ap_, acc_p01); vst1q_f64(ap_ + 2, acc_p23), \
                    acc_p01 = vld1q_f64(ap_); acc_p23 = vld1q_f64(ap_ + 2)); \
                continue; \
            } \
            float64x2_t hva01, hva23, hvb01, hvb23; \
            hapla_dot4_neon( \
                P0 + (ptrdiff_t)a0 * KK, P1 + (ptrdiff_t)a1 * KK, \
                P2 + (ptrdiff_t)a2 * KK, P3 + (ptrdiff_t)a3 * KK, qi, KK, &hva01, &hva23); \
            hapla_dot4_neon( \
                P0 + (ptrdiff_t)b0 * KK, P1 + (ptrdiff_t)b1 * KK, \
                P2 + (ptrdiff_t)b2 * KK, P3 + (ptrdiff_t)b3 * KK, qi, KK, &hvb01, &hvb23); \
            HAPLA_P_LL4_NEON(vmulq_f64(hva01, hvb01), vmulq_f64(hva23, hvb23), hva01, hva23, hvb01, hvb23); \
        }

    static void hapla_likelihood_4win_neon(
            const uint8_t *const *z4, const double *const *p4,
            const double *__restrict q, double *__restrict ll4,
            ptrdiff_t N, int K, int has_miss) {
        const float64x2_t zero2 = vdupq_n_f64(0.0);
        const float64x2_t one2 = vdupq_n_f64(1.0);
        const float64x2_t lo100 = vdupq_n_f64(1e-100), hi100 = vdupq_n_f64(1e100);
        const float64x2_t lo200 = vdupq_n_f64(1e-200), hi200 = vdupq_n_f64(1e200);
        const uint8_t *z0 = z4[0], *z1 = z4[1], *z2 = z4[2], *z3 = z4[3];
        const double *P0 = p4[0], *P1 = p4[1], *P2 = p4[2], *P3 = p4[3];
        hapla_log_acc acc[4];
        float64x2_t acc_p01 = one2, acc_p23 = one2;
        for (int b = 0; b < 4; ++b) hapla_log_init(&acc[b]);
        switch (K) {
            case 2: { HAPLA_LIK_4WIN_NEON_BODY(2) break; }
            case 3: { HAPLA_LIK_4WIN_NEON_BODY(3) break; }
            case 4: { HAPLA_LIK_4WIN_NEON_BODY(4) break; }
            case 5: { HAPLA_LIK_4WIN_NEON_BODY(5) break; }
            case 6: { HAPLA_LIK_4WIN_NEON_BODY(6) break; }
            case 7: { HAPLA_LIK_4WIN_NEON_BODY(7) break; }
            case 8: { HAPLA_LIK_4WIN_NEON_BODY(8) break; }
            case 9: { HAPLA_LIK_4WIN_NEON_BODY(9) break; }
            case 10: { HAPLA_LIK_4WIN_NEON_BODY(10) break; }
            case 11: { HAPLA_LIK_4WIN_NEON_BODY(11) break; }
            case 12: { HAPLA_LIK_4WIN_NEON_BODY(12) break; }
            case 13: { HAPLA_LIK_4WIN_NEON_BODY(13) break; }
            case 14: { HAPLA_LIK_4WIN_NEON_BODY(14) break; }
            case 15: { HAPLA_LIK_4WIN_NEON_BODY(15) break; }
            case 16: { HAPLA_LIK_4WIN_NEON_BODY(16) break; }
            default: { HAPLA_LIK_4WIN_NEON_BODY(K) break; }
        }
        double ap[4];
        vst1q_f64(ap, acc_p01); vst1q_f64(ap + 2, acc_p23);
        for (int b = 0; b < 4; ++b) {
            acc[b].prod = ap[b];
            ll4[b] = hapla_log_finish(&acc[b]);
        }
    }
    #undef HAPLA_LIK_4WIN_NEON_BODY
    #undef HAPLA_P4_INV_OK_NEON
    #undef HAPLA_P_LL4_NEON
    #endif

    #undef HAPLA_LIK4_MISS
    #undef HAPLA_ANY_MISS8
    #if HAPLA_AVX2_FMA || HAPLA_AVX512
    #undef HAPLA_LIK_4WIN_X86_BODY
    #undef HAPLA_P4_INV_OK
    #undef HAPLA_P_LL4
    #endif

    static inline double hapla_likelihood_win(
            const uint8_t *z, const double *p, const double *q,
            ptrdiff_t N, int K, int missing, int simd) {
        #if HAPLA_AVX512
        if (simd >= 2) return hapla_likelihood_win_avx512(z, p, q, N, K, missing);
        #endif
        #if HAPLA_AVX2_FMA
        if (simd >= 1) return hapla_likelihood_win_avx2(z, p, q, N, K, missing);
        #endif
        (void)simd;
        return hapla_likelihood_win_base(z, p, q, N, K, missing);
    }

    static inline void hapla_likelihood_4win(
            const uint8_t *const *z4, const double *const *p4,
            const double *q, double *ll4, ptrdiff_t N, int K, int has_miss, int simd) {
        #if HAPLA_AVX512
        if (simd >= 2) {
            hapla_likelihood_4win_avx512(z4, p4, q, ll4, N, K, has_miss);
            return;
        }
        #endif
        #if HAPLA_AVX2_FMA
        if (simd >= 1) {
            hapla_likelihood_4win_avx2(z4, p4, q, ll4, N, K, has_miss);
            return;
        }
        #endif
        #if HAPLA_NEON
        if (simd >= 1) {
            hapla_likelihood_4win_neon(z4, p4, q, ll4, N, K, has_miss);
            return;
        }
        #endif
        (void)z4; (void)p4; (void)q; (void)ll4; (void)N; (void)K; (void)has_miss; (void)simd;
    }

    static inline void hapla_em_win(
            const uint8_t *z, const double *p, const double *q,
            double *pt, double *qt, ptrdiff_t N, int K, int missing,
            double weight, int simd) {
        #if HAPLA_AVX512
        if (simd >= 2) {
            hapla_em_win_avx512(z, p, q, pt, qt, N, K, missing, weight);
            return;
        }
        #endif
        #if HAPLA_AVX2_FMA
        if (simd >= 1) {
            hapla_em_win_avx2(z, p, q, pt, qt, N, K, missing, weight);
            return;
        }
        #endif
        (void)simd;
        hapla_em_win_base(z, p, q, pt, qt, N, K, missing, weight);
    }

    static inline int hapla_als_part(
            const float *Y, float *P, const float *M1, const float *p_vec,
            const float *shift, const float *weights,
            const uint32_t *k_vec, const uint32_t *c_vec,
            ptrdiff_t w0, ptrdiff_t w1, int D, int K, int write_p,
            double *ptp_out, double *ytp_out, double *pp_out, int simd) {
        #if HAPLA_AVX512
        if (simd >= 2) {
            return hapla_als_part_avx512(
                Y, P, M1, p_vec, shift, weights, k_vec, c_vec, w0, w1, D, K, write_p,
                ptp_out, ytp_out, pp_out);
        }
        #endif
        #if HAPLA_AVX2_FMA
        if (simd >= 1) {
            return hapla_als_part_avx2(
                Y, P, M1, p_vec, shift, weights, k_vec, c_vec, w0, w1, D, K, write_p,
                ptp_out, ytp_out, pp_out);
        }
        #endif
        (void)simd;
        return hapla_als_part_base(
            Y, P, M1, p_vec, shift, weights, k_vec, c_vec, w0, w1, D, K, write_p,
            ptp_out, ytp_out, pp_out);
    }
    """
    int hapla_als_part(
        const f32*, f32*, const f32*, const f32*, const f32*, const f32*,
        const u32*, const u32*, Py_ssize_t, Py_ssize_t, int, int, int, f64*, f64*, f64*, int
    ) noexcept nogil
    ctypedef struct hapla_log_acc:
        f64 prod
        int64_t ex
        int bad
    void hapla_log_init(hapla_log_acc*) noexcept nogil
    void hapla_log_mul1(hapla_log_acc*, f64) noexcept nogil
    void hapla_log_mul2(hapla_log_acc*, f64, f64) noexcept nogil
    f64 hapla_log_finish(hapla_log_acc*) noexcept nogil
    f64 hapla_likelihood_win(
        const u8*, const f64*, const f64*, Py_ssize_t, int, int, int
    ) noexcept nogil
    void hapla_likelihood_4win(
        const u8* const*, const f64* const*, const f64*, f64*, Py_ssize_t, int, int, int
    ) noexcept nogil
    void hapla_em_win(
        const u8*, const f64*, const f64*, f64*, f64*, Py_ssize_t, int, int, f64, int
    ) noexcept nogil
    void hapla_project_simplex(f64*, Py_ssize_t, Py_ssize_t, f64, u8*) noexcept nogil
    void hapla_pack_outer(const f64*, f64*, int) noexcept nogil
    void hapla_pack_outer_f32(const f64*, f32*, int) noexcept nogil
    f64 hapla_pack_outer_scaled(const f64*, f64*, int) noexcept nogil
    f64 hapla_pack_outer_scaled_f32(const f64*, f32*, int) noexcept nogil
    Py_ssize_t hapla_p_ws_doubles(int, int) noexcept nogil
    Py_ssize_t hapla_p_ws_ints(int, int) noexcept nogil
    Py_ssize_t hapla_p_ws_u8(int, int) noexcept nogil
    Py_ssize_t hapla_q_ws_doubles(int) noexcept nogil
    Py_ssize_t hapla_q_ws_ints(int) noexcept nogil
    f64 hapla_acc_P(
        const u8*, const f64*, const f64*, const f64*, f64*, f64*, int*,
        Py_ssize_t, int, int, int, int, int
    ) noexcept nogil
    f64 hapla_acc_P_f32(
        const u8*, const f64*, const f64*, const f32*, f64*, f64*, f32*, int*,
        Py_ssize_t, int, int, int, int, int, int
    ) noexcept nogil
    void hapla_acc_P_4win(
        const u8* const*, const f64* const*, const f64*, const f64*,
        f64* const*, f64* const*, int* const*, f64*, Py_ssize_t, int, int, int, int, int, int
    ) noexcept nogil
    void hapla_acc_P_f32_4win(
        const u8* const*, const f64* const*, const f64*, const f32*,
        f64* const*, f64* const*, f32* const*, int* const*, const int*, f64*,
        Py_ssize_t, int, int, int, int, int, int
    ) noexcept nogil
    void hapla_solve_P_window(
        int, int, const f64*, f64*, f64*, f64*, const int*, int, f64*, int*, u8*, int
    ) noexcept nogil
    void hapla_acc_Q(
        const u8*, const f64*, const f64*, const f64*, const f64*, f64*, f64*, const u8*, f64*,
        hapla_log_acc*, Py_ssize_t, Py_ssize_t, int, int, int, f64, int, int
    ) noexcept nogil
    void hapla_acc_Q_f32(
        const u8*, const f64*, const f32*, const f64*, const f64*, f64*, f32*, const u8*, f64*,
        hapla_log_acc*, Py_ssize_t, Py_ssize_t, int, int, int, f64, int, int
    ) noexcept nogil
    void hapla_acc_Q_4win(
        const u8* const*, const f64* const*, const f64* const*, const f64* const*,
        const f64*, f64*, f64*, const u8*, f64*, hapla_log_acc*, const f64*,
        Py_ssize_t, Py_ssize_t, int, int, int, int, int
    ) noexcept nogil
    void hapla_acc_Q_f32_4win(
        const u8* const*, const f64* const*, const f32* const*, const f64* const*,
        const f64*, f64*, f32*, const u8*, f64*, hapla_log_acc*, const f64*,
        Py_ssize_t, Py_ssize_t, int, int, int, int, int
    ) noexcept nogil
    void hapla_solve_Q_row(
        int, const f64*, f64*, const f64*, const f64*, int, f64*, int*, u8*
    ) noexcept nogil


### Exact count M-step on the simplex with a fixed probability floor
cdef inline void _simplex(f64* x, Py_ssize_t n, Py_ssize_t stride) noexcept nogil:
    cdef:
        Py_ssize_t j, active = 0, removed
        f64 total = 0.0, scale = 0.0, top = 0.0, value
    if n == 0:
        return
    if 1.0 - n * PRO_MIN <= 0.0:
        for j in range(n):
            x[j * stride] = 1.0 / n
        return
    for j in range(n):
        value = x[j * stride]
        if not isfinite(value) or value <= 0.0:
            x[j * stride] = 0.0
        else:
            total += value
            if value > top:
                top = value
            active += 1
    if total == 0.0:
        for j in range(n):
            x[j * stride] = 1.0 / n
        return
    if total < 1e-300 or not isfinite(total):
        total = 0.0
        for j in range(n):
            value = x[j * stride] / top
            x[j * stride] = value
            total += value
    while True:
        scale = (1.0 - (n - active) * PRO_MIN) / total
        removed = 0
        for j in range(n):
            value = x[j * stride]
            if value > 0.0 and value * scale < PRO_MIN:
                total -= value
                x[j * stride] = 0.0
                removed += 1
        if removed == 0:
            break
        active -= removed
        if active == 0 or total <= 0.0:
            for j in range(n):
                x[j * stride] = 1.0 / n
            return
    for j in range(n):
        x[j * stride] = x[j * stride] * scale if x[j * stride] > 0.0 else PRO_MIN


### Update one Q simplex and clear its counts
cdef inline void _updateQ(const f64* q, f64* q_new, f64* q_tmp, f64 S, Py_ssize_t K) noexcept nogil:
    cdef Py_ssize_t k
    for k in range(K):
        q_new[k] = q[k] * q_tmp[k] * S
        q_tmp[k] = 0.0
    _simplex(q_new, K, 1)


### Clip and normalize one ALS simplex, with strided columns for P
cdef inline void _project(f32* p, Py_ssize_t n, Py_ssize_t stride) noexcept nogil:
    cdef:
        Py_ssize_t j
        f32 total = 0.0
    for j in range(n):
        p[j * stride] = fmaxf(FLT_MIN, fminf(p[j * stride], FLT_MAX))
        total += p[j * stride]
    for j in range(n):
        p[j * stride] /= total


### Fixed window partitions make the Q reduction independent of thread count
def em(
    const u8[:, ::1] Z,
    const f64[::1] P,
    f64[::1] P_new,
    const f64[:, ::1] Q,
    f64[:, ::1] T,
    const u32[::1] k_vec,
    const u32[::1] c_vec,
    f64[:, ::1] pt,
    f64[:, :, ::1] qt,
    const u32[::1] rows = None,
    const u32[::1] obs = None,
    const f64[::1] weights = None,
):
    cdef:
        Py_ssize_t W_all = Z.shape[0]
        Py_ssize_t W = W_all if rows is None else rows.shape[0]
        Py_ssize_t N = Q.shape[0], K = Q.shape[1], B = min(W, qt.shape[0])
        Py_ssize_t tile = qt.shape[1], j, beg, end, b, t, w, i, k, l, C, c_max = 0
        int simd = 2 if (K > 4 and hapla_has_avx512()) else (1 if hapla_has_avx2_fma() else 0)
        bint missing
        f64* out
        f64* work
        u8* seen = NULL
    if (
        K < 1
        or tile < 1
        or qt.shape[2] != K
        or (W and B < 1)
        or Z.shape[1] != 2 * N
        or k_vec.shape[0] != W_all
        or c_vec.shape[0] != W_all + 1
        or T.shape[0] != N
        or T.shape[1] != K
        or (obs is not None and obs.shape[0] != W_all)
        or (P_new is not None and P_new.shape[0] != P.shape[0])
    ):
        raise ValueError("Invalid EM workspace dimensions")
    if weights is not None and weights.shape[0] != W_all:
        raise ValueError("Window weights do not match assignments")
    if rows is not None and P_new is not None and W > 0 and W_all > 0:
        seen = <u8*>calloc(<size_t>W_all, 1)
        if seen == NULL:
            raise MemoryError("Unable to allocate EM row validation buffer")
    try:
        for t in range(W):
            w = t if rows is None else rows[t]
            if w < 0 or w >= W_all:
                raise ValueError("Window index out of bounds")
            if seen != NULL:
                if seen[w]:
                    raise ValueError("Duplicate window index in rows")
                seen[w] = 1
            C = k_vec[w]
            if <Py_ssize_t>c_vec[w] + C * K > P.shape[0]:
                raise ValueError("Window frequency slice exceeds P buffer")
            if C > c_max:
                c_max = C
    finally:
        free(seen)
    if tile >= N and P_new is not None and W > 0:
        if pt.shape[0] < B or pt.shape[1] < c_max * K:
            raise ValueError("Invalid EM workspace dimensions")

    # Direct native callers may update P in place without a spare output buffer
    if tile < N and P_new is not None and P.shape[0] and &P[0] == &P_new[0]:
        P = np.array(P, copy=True)

    # Each sample retains the same window partitions and final reduction order
    with nogil:
        for j in range((N + tile - 1) // tile):
            beg = j * tile
            end = min(N, beg + tile)
            for b in prange(B, schedule="dynamic", chunksize=1):
                for i in range(end - beg):
                    for k in range(K):
                        qt[b, i, k] = 0.0
                for t in range(b * W // B, (b + 1) * W // B):
                    w = t if rows is None else rows[t]
                    l = c_vec[w]
                    C = k_vec[w]
                    if C == 0 or (obs is not None and obs[w] == 0):
                        if P_new is not None:
                            for k in range(C * K):
                                P_new[l + k] = P[l + k]
                        continue
                    missing = obs is not None and obs[w] != 2 * N
                    out = NULL if P_new is None else &P_new[l]

                    # Keep P counts in the output until the last sample tile
                    work = out if tile < N else &pt[b, 0]
                    if out != NULL and beg == 0:
                        for k in range(C * K):
                            work[k] = 0.0
                    hapla_em_win(
                        &Z[w, 2 * beg], &P[l], &Q[beg, 0],
                        work if out != NULL else NULL, &qt[b, 0, 0],
                        end - beg, <int>K, <int>missing,
                        1.0 if weights is None else weights[w], simd,
                    )
                    if out != NULL and end == N:
                        for k in range(C * K):
                            out[k] = P[l + k] * work[k]
                        for k in range(K):
                            _simplex(&out[k], C, K)
            for t in prange((end - beg + 31) // 32, schedule="static"):
                for i in range(t * 32, min(end - beg, (t + 1) * 32)):
                    for k in range(K):
                        T[beg + i, k] = 0.0
                for b in range(B):
                    for i in range(t * 32, min(end - beg, (t + 1) * 32)):
                        for k in range(K):
                            T[beg + i, k] += qt[b, i, k]


### Sum weighted observed haplotypes without a window-by-sample temporary
def weightedCounts(
    const u8[:, ::1] Z,
    const f64[::1] weights,
    const u32[::1] rows = None,
):
    cdef:
        Py_ssize_t n_rows = Z.shape[0], N = Z.shape[1] // 2
        Py_ssize_t W = n_rows if rows is None else rows.shape[0]
        Py_ssize_t b, t, w, i
        f64[::1] out = np.zeros(N)
    if Z.shape[1] % 2:
        raise ValueError("Haplotype assignment count must be even")
    if weights.shape[0] != n_rows:
        raise ValueError("Window weights do not match assignments")
    if rows is not None:
        for t in range(W):
            if <Py_ssize_t>rows[t] >= n_rows:
                raise ValueError("Row index exceeds window count")
    for b in prange(
        (N + 255) // 256, nogil=True, schedule="static", use_threads_if=N * W >= 1048576
    ):
        for t in range(W):
            w = t if rows is None else rows[t]
            for i in range(b * 256, min(N, (b + 1) * 256)):
                out[i] += weights[w] * (Z[w, 2 * i] != 255)
                out[i] += weights[w] * (Z[w, 2 * i + 1] != 255)
    return np.asarray(out)


### Count observed haplotypes in sample tiles without a window-by-sample mask
def observedCounts(const u8[:, ::1] Z, const u32[::1] rows = None):
    cdef:
        Py_ssize_t n_rows = Z.shape[0], N = Z.shape[1] // 2
        Py_ssize_t W = n_rows if rows is None else rows.shape[0]
        Py_ssize_t b, t, w, i, end
        u32[::1] out = np.zeros(N, np.uint32)
    if Z.shape[1] % 2:
        raise ValueError("Haplotype assignment count must be even")
    if rows is not None:
        for t in range(W):
            if <Py_ssize_t>rows[t] >= n_rows:
                raise ValueError("Row index exceeds window count")
    for b in prange(
        (N + 255) // 256, nogil=True, schedule="static", use_threads_if=N * W >= 1048576
    ):
        end = min(N, (b + 1) * 256)
        for t in range(W):
            w = t if rows is None else rows[t]
            for i in range(b * 256, end):
                out[i] += (Z[w, 2 * i] != 255) + (Z[w, 2 * i + 1] != 255)
    return np.asarray(out)


### Validate mapped labels without allocating chromosome-sized boolean arrays
cpdef void validateLabels(const u8[:, ::1] Z, const u32[::1] k_vec, int threads = 0):
    cdef:
        Py_ssize_t w, i
        int bad = 0
    if Z.shape[0] != k_vec.shape[0] or Z.shape[1] == 0 or Z.shape[1] % 2:
        raise ValueError("Invalid assignment dimensions")
    for w in range(k_vec.shape[0]):
        if k_vec[w] > 255:
            raise ValueError("Admixture requires 0..255 clusters per window")
    if threads == 1:
        with nogil:
            for w in range(Z.shape[0]):
                for i in range(Z.shape[1]):
                    bad |= (Z[w, i] != 255) & (Z[w, i] >= k_vec[w])
    else:
        for w in prange(Z.shape[0], nogil=True, schedule="static"):
            for i in range(Z.shape[1]):
                bad |= (Z[w, i] != 255) & (Z[w, i] >= k_vec[w])
    if bad:
        raise ValueError("Observed assignment is outside its window's cluster range")


### Update Q with a separate fast path for fully observed data
cpdef void accelQ(
    const f64[:, ::1] Q,
    f64[:, ::1] Q_new,
    f64[:, ::1] Q_tmp,
    Py_ssize_t W,
    const u32[::1] obs = None,
) noexcept nogil:
    cdef:
        Py_ssize_t N = Q.shape[0], K = Q.shape[1], i, k
        f64 S
    if obs is None:
        if W <= 0:
            for i in prange(N, schedule="guided"):
                for k in range(K):
                    Q_new[i, k] = Q[i, k]
                    Q_tmp[i, k] = 0.0
            return
        S = 1.0 / <f64>(W << 1)
        for i in prange(N, schedule="guided"):
            _updateQ(&Q[i, 0], &Q_new[i, 0], &Q_tmp[i, 0], S, K)
    else:
        for i in prange(N, schedule="guided"):
            if obs[i] > 0:
                S = 1.0 / <f64>obs[i]
                _updateQ(&Q[i, 0], &Q_new[i, 0], &Q_tmp[i, 0], S, K)
            else:
                for k in range(K):
                    Q_new[i, k] = Q[i, k]
                    Q_tmp[i, k] = 0.0


### Update Q with weighted observations, such as appended SNP rows
cpdef void accelQWeight(
    const f64[:, ::1] Q,
    f64[:, ::1] Q_new,
    f64[:, ::1] Q_tmp,
    const f64[::1] obs,
) noexcept nogil:
    cdef:
        Py_ssize_t N = Q.shape[0], K = Q.shape[1], i, k
    for i in prange(N, schedule="guided"):
        if obs[i] > 0:
            _updateQ(&Q[i, 0], &Q_new[i, 0], &Q_tmp[i, 0], 1.0 / obs[i], K)
        else:
            for k in range(K):
                Q_new[i, k] = Q[i, k]
                Q_tmp[i, k] = 0.0


### Normalize P and Q once after initialization
cpdef void createP(
    f64[::1] P,
    const u32[::1] k_vec,
    const u32[::1] c_vec,
    Py_ssize_t K,
) noexcept nogil:
    cdef Py_ssize_t w, k
    for w in prange(k_vec.shape[0], schedule="static"):
        if k_vec[w]:
            for k in range(K):
                _simplex(&P[c_vec[w] + k], k_vec[w], K)


### Normalize each individual's initial ancestry proportions
cpdef void createQ(f64[:, ::1] Q) noexcept nogil:
    cdef Py_ssize_t i
    for i in prange(Q.shape[0], schedule="static"):
        _simplex(&Q[i, 0], Q.shape[1], 1)


### Evaluate one 4-window likelihood group on thread-private stack arrays
cdef inline void _likelihoodGroup(
    const u8* z_ptr,
    const f64* p_ptr,
    const f64* q_ptr,
    const u32* c_ptr,
    const u32* obs_ptr,
    const f64* wt_ptr,
    f64* work_ptr,
    Py_ssize_t w0,
    Py_ssize_t W,
    Py_ssize_t N,
    int K,
    int simd,
) noexcept nogil:
    cdef:
        Py_ssize_t b, w
        bint can4 = simd >= 1 and w0 + 4 <= W, has_miss = False
        const u8* z4[4]
        const f64* p4[4]
    if can4:
        for b in range(4):
            w = w0 + b
            if (
                c_ptr[w + 1] == c_ptr[w]
                or (obs_ptr != NULL and obs_ptr[w] == 0)
                or (wt_ptr != NULL and wt_ptr[w] == 0.0)
            ):
                can4 = False
                break
            if obs_ptr != NULL and obs_ptr[w] != <u32>(2 * N):
                has_miss = True
            z4[b] = z_ptr + w * (2 * N)
            p4[b] = p_ptr + c_ptr[w]
        if can4:
            hapla_likelihood_4win(z4, p4, q_ptr, work_ptr + w0, N, K, <int>has_miss, simd)
            return
    for w in range(w0, min(W, w0 + 4)):
        if c_ptr[w + 1] == c_ptr[w] or (obs_ptr != NULL and obs_ptr[w] == 0):
            work_ptr[w] = 0.0
        elif wt_ptr != NULL and wt_ptr[w] == 0.0:
            work_ptr[w] = 0.0
        else:
            work_ptr[w] = hapla_likelihood_win(
                z_ptr + w * (2 * N), p_ptr + c_ptr[w], q_ptr, N, K,
                obs_ptr != NULL and obs_ptr[w] != <u32>(2 * N), simd,
            )


### Reuse one scalar per window for deterministic likelihood reduction
cpdef f64 likelihood(
    const u8[:, ::1] Z,
    const f64[::1] P,
    const f64[:, ::1] Q,
    const u32[::1] c_vec,
    f64[::1] work,
    const u32[::1] obs = None,
    const f64[::1] weights = None,
    f64 norm = 0.0,
) noexcept nogil:
    cdef:
        Py_ssize_t grp, ngrp, w, W = Z.shape[0], N = Q.shape[0], K = Q.shape[1]
        int simd = (
            2 if (K > 4 and hapla_has_avx512())
            else (1 if (hapla_has_avx2_fma() or hapla_has_neon()) else 0)
        )
        const u8* z_ptr
        const f64* p_ptr
        const f64* q_ptr
        const u32* c_ptr
        const u32* obs_ptr = NULL
        const f64* wt_ptr = NULL
        f64* work_ptr
        f64 wt, total = 0.0
    if W == 0 or N == 0 or K == 0:
        return 0.0
    z_ptr = &Z[0, 0]
    p_ptr = &P[0] if P.shape[0] > 0 else NULL
    q_ptr = &Q[0, 0]
    c_ptr = &c_vec[0]
    if obs is not None:
        obs_ptr = &obs[0]
    if weights is not None:
        wt_ptr = &weights[0]
    work_ptr = &work[0]
    ngrp = (W + 3) // 4
    for grp in prange(ngrp, schedule="static"):
        _likelihoodGroup(
            z_ptr, p_ptr, q_ptr, c_ptr, obs_ptr, wt_ptr, work_ptr,
            grp * 4, W, N, <int>K, simd,
        )
    if weights is None:
        for w in range(W):
            total += work[w]
    else:
        for w in range(W):
            wt = weights[w]
            if wt != 0.0:
                total += work[w] * wt
    if norm > 0.0:
        return total / norm
    if P.shape[0] == 0:
        return 0.0
    return total * (<f64>K / (<f64>P.shape[0] * (2 * N)))


### Fused single-pass ALS P update, projection, and Gram accumulation (thread-count deterministic)
def alsStepP(
    const f32[:, ::1] Y,
    f32[:, ::1] P,
    const u32[::1] k_vec,
    const u32[::1] c_vec,
    const f32[::1] p_vec,
    const f32[:, ::1] M1 = None,
    const f32[::1] shift = None,
    const f32[::1] weights = None,
    bint write_p = True,
):
    cdef:
        Py_ssize_t W = k_vec.shape[0], M = Y.shape[0], D = Y.shape[1], K
        Py_ssize_t B = min(64, max(1, W // 64)), b, w, k, l, d
        int simd, mem_err = 0, wp
        const f32* y_ptr = NULL
        f32* p_ptr = NULL
        const f32* m1_ptr = NULL
        const f32* pv_ptr = NULL
        const f32* sh_ptr = NULL
        const f32* wt_ptr = NULL
        const u32* kv_ptr = NULL
        const u32* cv_ptr = NULL
        f64[:, :, ::1] ptp_b
        f64[:, :, ::1] ytp_b
        f64[:, ::1] pp_b
        f64[:, ::1] ptp_sum
        f64[:, ::1] ytp_sum
        f64[::1] pp_sum
        f32[:, ::1] ptp_out
        f32[:, ::1] ytp_out
        f32[::1] pp_out
    if (M1 is None) != (shift is None):
        raise ValueError("Invalid ALS update arguments")
    if P is None:
        if M1 is None or write_p:
            raise ValueError("Invalid ALS update arguments")
        K = M1.shape[1]
    else:
        K = P.shape[1]
    if (
        (P is not None and P.shape[0] != M)
        or p_vec.shape[0] != M
        or c_vec.shape[0] != W + 1
        or (M1 is not None and (M1.shape[0] != D or M1.shape[1] != K or shift.shape[0] != K))
        or (weights is not None and weights.shape[0] != M)
    ):
        raise ValueError("Invalid ALS update arguments")
    ptp_out = np.zeros((K, K), dtype=np.float32)
    ytp_out = np.zeros((D, K), dtype=np.float32)
    pp_out = np.zeros(K, dtype=np.float32)
    if M == 0 or W == 0 or K == 0 or D == 0:
        return np.asarray(ptp_out), np.asarray(ytp_out), np.asarray(pp_out)
    for w in range(W):
        if <Py_ssize_t>c_vec[w] + <Py_ssize_t>k_vec[w] > M:
            raise ValueError("Invalid ALS update arguments")
    simd = 2 if (K > 8 and hapla_has_avx512()) else (1 if hapla_has_avx2_fma() else 0)
    y_ptr = &Y[0, 0]
    p_ptr = &P[0, 0] if P is not None else NULL
    m1_ptr = &M1[0, 0] if M1 is not None else NULL
    pv_ptr = &p_vec[0]
    sh_ptr = &shift[0] if shift is not None else NULL
    wt_ptr = &weights[0] if weights is not None else NULL
    kv_ptr = &k_vec[0]
    cv_ptr = &c_vec[0]
    wp = 1 if (write_p and p_ptr != NULL) else 0
    ptp_b = np.empty((B, K, K), dtype=np.float64)
    ytp_b = np.empty((B, D, K), dtype=np.float64)
    pp_b = np.empty((B, K), dtype=np.float64)
    for b in prange(B, nogil=True, schedule="dynamic", chunksize=1):
        if hapla_als_part(
            y_ptr, p_ptr, m1_ptr, pv_ptr, sh_ptr, wt_ptr, kv_ptr, cv_ptr,
            b * W // B, (b + 1) * W // B, <int>D, <int>K, wp,
            &ptp_b[b, 0, 0], &ytp_b[b, 0, 0], &pp_b[b, 0], simd,
        ) != 0:
            mem_err |= 1
    if mem_err:
        raise MemoryError("Cannot allocate ALS workspace")
    ptp_sum = np.zeros((K, K), dtype=np.float64)
    ytp_sum = np.zeros((D, K), dtype=np.float64)
    pp_sum = np.zeros(K, dtype=np.float64)
    with nogil:
        for b in range(B):
            for k in range(K):
                pp_sum[k] += pp_b[b, k]
                for l in range(k, K):
                    ptp_sum[k, l] += ptp_b[b, k, l]
            for d in range(D):
                for k in range(K):
                    ytp_sum[d, k] += ytp_b[b, d, k]
        for k in range(K):
            pp_out[k] = <f32>pp_sum[k]
            ptp_out[k, k] = <f32>ptp_sum[k, k]
            for l in range(k + 1, K):
                ptp_out[k, l] = <f32>ptp_sum[k, l]
                ptp_out[l, k] = <f32>ptp_sum[k, l]
        for d in range(D):
            for k in range(K):
                ytp_out[d, k] = <f32>ytp_sum[d, k]
    return np.asarray(ptp_out), np.asarray(ytp_out), np.asarray(pp_out)


### Write final projected ALS P matrix without recomputing Gram statistics
def alsWriteP(
    const f32[:, ::1] Y,
    f32[:, ::1] P,
    const u32[::1] k_vec,
    const u32[::1] c_vec,
    const f32[::1] p_vec,
    const f32[:, ::1] M1,
    const f32[::1] shift,
):
    cdef:
        Py_ssize_t W = k_vec.shape[0], M = Y.shape[0], D = Y.shape[1], K = P.shape[1]
        Py_ssize_t B = min(64, max(1, W // 64)), b, w
        int simd = 2 if (K > 8 and hapla_has_avx512()) else (1 if hapla_has_avx2_fma() else 0)
        int mem_err = 0
        const f32* y_ptr
        f32* p_ptr
        const f32* m1_ptr
        const f32* pv_ptr
        const f32* sh_ptr
        const u32* kv_ptr
        const u32* cv_ptr
    if (
        P.shape[0] != M
        or p_vec.shape[0] != M
        or c_vec.shape[0] != W + 1
        or M1.shape[0] != D
        or M1.shape[1] != K
        or shift.shape[0] != K
    ):
        raise ValueError("Invalid ALS write arguments")
    if M == 0 or W == 0 or K == 0 or D == 0:
        return
    for w in range(W):
        if <Py_ssize_t>c_vec[w] + <Py_ssize_t>k_vec[w] > M:
            raise ValueError("Invalid ALS write arguments")
    y_ptr = &Y[0, 0]
    p_ptr = &P[0, 0]
    m1_ptr = &M1[0, 0]
    pv_ptr = &p_vec[0]
    sh_ptr = &shift[0]
    kv_ptr = &k_vec[0]
    cv_ptr = &c_vec[0]
    for b in prange(B, nogil=True, schedule="dynamic", chunksize=1):
        if hapla_als_part(
            y_ptr, p_ptr, m1_ptr, pv_ptr, sh_ptr, NULL, kv_ptr, cv_ptr,
            b * W // B, (b + 1) * W // B, <int>D, <int>K, 1,
            NULL, NULL, NULL, simd,
        ) != 0:
            mem_err |= 1
    if mem_err:
        raise MemoryError("Cannot allocate ALS workspace")


### Fused OpenMP deterministic (Q'Q, V'Q, sum(Q)) statistics for ALS Q->P step
def alsStatsQ(const f32[:, ::1] V, const f32[:, ::1] Q):
    cdef:
        Py_ssize_t N = Q.shape[0], K = Q.shape[1], D = V.shape[1]
        Py_ssize_t B = min(64, max(1, N // 256)), b, i, i0, i1, k, l, d
        const f32* v_ptr
        const f32* q_ptr
        const f32* vi
        const f32* qi
        f64* qtq_p
        f64* vtq_p
        f64* qs_p
        f64 qk, vd
        f64[:, :, ::1] qtq_b
        f64[:, :, ::1] vtq_b
        f64[:, ::1] qs_b
        f64[:, ::1] qtq_sum
        f64[:, ::1] vtq_sum
        f64[::1] qs_sum
        f32[:, ::1] qtq_out = np.zeros((K, K), dtype=np.float32)
        f32[:, ::1] vtq_out = np.zeros((D, K), dtype=np.float32)
        f32[::1] qs_out = np.zeros(K, dtype=np.float32)
    if V.shape[0] != N:
        raise ValueError("Invalid ALS Q stats dimensions")
    if N == 0 or K == 0 or D == 0:
        return np.asarray(qtq_out), np.asarray(vtq_out), np.asarray(qs_out)
    v_ptr = &V[0, 0]
    q_ptr = &Q[0, 0]
    qtq_b = np.zeros((B, K, K), dtype=np.float64)
    vtq_b = np.zeros((B, D, K), dtype=np.float64)
    qs_b = np.zeros((B, K), dtype=np.float64)
    for b in prange(B, nogil=True, schedule="static", use_threads_if=N * (K + D) >= 32768):
        i0 = b * N // B
        i1 = (b + 1) * N // B
        qtq_p = &qtq_b[b, 0, 0]
        vtq_p = &vtq_b[b, 0, 0]
        qs_p = &qs_b[b, 0]
        for i in range(i0, i1):
            vi = v_ptr + i * D
            qi = q_ptr + i * K
            for k in range(K):
                qk = <f64>qi[k]
                qs_p[k] += qk
                for l in range(k, K):
                    qtq_p[k * K + l] += qk * <f64>qi[l]
            for d in range(D):
                vd = <f64>vi[d]
                for k in range(K):
                    vtq_p[d * K + k] += vd * <f64>qi[k]
    qtq_sum = np.zeros((K, K), dtype=np.float64)
    vtq_sum = np.zeros((D, K), dtype=np.float64)
    qs_sum = np.zeros(K, dtype=np.float64)
    with nogil:
        for b in range(B):
            for k in range(K):
                qs_sum[k] += qs_b[b, k]
                for l in range(k, K):
                    qtq_sum[k, l] += qtq_b[b, k, l]
            for d in range(D):
                for k in range(K):
                    vtq_sum[d, k] += vtq_b[b, d, k]
        for k in range(K):
            qs_out[k] = <f32>qs_sum[k]
            qtq_out[k, k] = <f32>qtq_sum[k, k]
            for l in range(k + 1, K):
                qtq_out[k, l] = <f32>qtq_sum[k, l]
                qtq_out[l, k] = <f32>qtq_sum[k, l]
        for d in range(D):
            for k in range(K):
                vtq_out[d, k] = <f32>vtq_sum[d, k]
    return np.asarray(qtq_out), np.asarray(vtq_out), np.asarray(qs_out)


### Fused OpenMP Q update: Q_out = project(V @ W_mat + bias) with optional deterministic RMSE
def alsUpdateQ(
    const f32[:, ::1] V,
    const f32[:, ::1] W_mat,
    const f32[::1] bias,
    f32[:, ::1] Q_out,
    const f32[:, ::1] Q_prev = None,
):
    cdef:
        Py_ssize_t N = V.shape[0], D = V.shape[1], K = W_mat.shape[1]
        Py_ssize_t B = min(64, max(1, N // 256)), b, i, i0, i1, d, k
        const f32* v_ptr
        const f32* w_ptr
        const f32* b_ptr
        const f32* qp_ptr = NULL
        const f32* vi
        const f32* wd
        const f32* qpi
        f32* qo_ptr
        f32* qi
        f32 vd
        f64 sse, diff, total = 0.0
        f64[::1] sse_b
    if (
        W_mat.shape[0] != D
        or bias.shape[0] != K
        or Q_out.shape[0] != N
        or Q_out.shape[1] != K
        or (Q_prev is not None and (Q_prev.shape[0] != N or Q_prev.shape[1] != K))
    ):
        raise ValueError("Invalid ALS Q update dimensions")
    if N == 0 or K == 0:
        return <f32>0.0
    if Q_prev is not None and &Q_out[0, 0] == &Q_prev[0, 0]:
        raise ValueError("Q_out and Q_prev must not alias")
    v_ptr = &V[0, 0]
    w_ptr = &W_mat[0, 0]
    b_ptr = &bias[0]
    qo_ptr = &Q_out[0, 0]
    if Q_prev is not None:
        qp_ptr = &Q_prev[0, 0]
    sse_b = np.zeros(B, dtype=np.float64)
    for b in prange(B, nogil=True, schedule="static", use_threads_if=N * K >= 16384):
        i0 = b * N // B
        i1 = (b + 1) * N // B
        sse = 0.0
        for i in range(i0, i1):
            vi = v_ptr + i * D
            qi = qo_ptr + i * K
            for k in range(K):
                qi[k] = b_ptr[k]
            for d in range(D):
                vd = vi[d]
                wd = w_ptr + d * K
                for k in range(K):
                    qi[k] += vd * wd[k]
            _project(qi, K, 1)
            if qp_ptr != NULL:
                qpi = qp_ptr + i * K
                for k in range(K):
                    diff = <f64>qi[k] - <f64>qpi[k]
                    sse = sse + diff * diff
        sse_b[b] = sse
    if qp_ptr == NULL:
        return <f32>0.0
    for b in range(B):
        total += sse_b[b]
    return <f32>sqrt(total / (<f64>N * <f64>K))


### Thread-count deterministic OpenMP column Gram matrix A'A for thin float64 matrices
def gramCol(const f64[:, ::1] A):
    cdef:
        Py_ssize_t M = A.shape[0], L = A.shape[1]
        Py_ssize_t B = min(64, max(1, M // 256)), b, i, i0, i1, k, l
        const f64* a_ptr
        const f64* ai
        f64* gp
        f64 ak
        f64[:, :, ::1] part
        f64[:, ::1] out = np.zeros((L, L), dtype=np.float64)
    if M == 0 or L == 0:
        return np.asarray(out)
    a_ptr = &A[0, 0]
    part = np.zeros((B, L, L), dtype=np.float64)
    for b in prange(B, nogil=True, schedule="static", use_threads_if=M * L * L >= 65536):
        i0 = b * M // B
        i1 = (b + 1) * M // B
        gp = &part[b, 0, 0]
        for i in range(i0, i1):
            ai = a_ptr + i * L
            for k in range(L):
                ak = ai[k]
                for l in range(k, L):
                    gp[k * L + l] += ak * ai[l]
    with nogil:
        for b in range(B):
            for k in range(L):
                for l in range(k, L):
                    out[k, l] += part[b, k, l]
        for k in range(L):
            for l in range(k + 1, L):
                out[l, k] = out[k, l]
    return np.asarray(out)


### Multiply one float64 row by a thin matrix into float32 on a thread-private stack
cdef inline void _matMulF32Row(
    const f64* ar,
    const f64* bp,
    f32* cr,
    f64 scale,
    bint has_scale,
    Py_ssize_t L,
    Py_ssize_t D,
) noexcept nogil:
    cdef:
        Py_ssize_t j0 = 0, j1, l, j, n
        f64 al
        f64[64] acc
    while j0 < D:
        j1 = min(D, j0 + 64)
        n = j1 - j0
        for j in range(n):
            acc[j] = 0.0
        for l in range(L):
            al = ar[l]
            for j in range(n):
                acc[j] += al * bp[l * D + j0 + j]
        if has_scale:
            for j in range(n):
                cr[j0 + j] = <f32>(acc[j] / scale)
        else:
            for j in range(n):
                cr[j0 + j] = <f32>acc[j]
        j0 = j1


### OpenMP float64 thin matrix multiply with optional row divisor, writing directly to float32
def matMulF32(
    const f64[:, ::1] A,
    const f64[:, ::1] B,
    const f64[::1] inv_scale = None,
):
    cdef:
        Py_ssize_t M = A.shape[0], L = A.shape[1], D = B.shape[1], i
        bint has_scale = inv_scale is not None
        const f64* a_ptr
        const f64* b_ptr
        const f64* s_ptr = NULL
        f32* c_ptr
        f32[:, ::1] out = np.empty((M, D), dtype=np.float32)
    if B.shape[0] != L or (has_scale and inv_scale.shape[0] != M):
        raise ValueError("Invalid matrix multiply dimensions")
    if M == 0 or D == 0:
        return np.asarray(out)
    if L == 0:
        out[:] = 0.0
        return np.asarray(out)
    a_ptr = &A[0, 0]
    b_ptr = &B[0, 0]
    c_ptr = &out[0, 0]
    if has_scale:
        s_ptr = &inv_scale[0]
    for i in prange(M, nogil=True, schedule="static", use_threads_if=M * L * D >= 65536):
        _matMulF32Row(
            a_ptr + i * L, b_ptr, c_ptr + i * D,
            s_ptr[i] if has_scale else 1.0, has_scale, L, D,
        )
    return np.asarray(out)


### Thread-count deterministic OpenMP column sums for float64 matrices
def colSums(const f64[:, ::1] A):
    cdef:
        Py_ssize_t N = A.shape[0], L = A.shape[1]
        Py_ssize_t B = min(64, max(1, N // 256)), b, i, i0, i1, l
        const f64* a_ptr
        const f64* ai
        f64* sp
        f64[:, ::1] part
        f64[::1] out = np.zeros(L, dtype=np.float64)
    if N == 0 or L == 0:
        return np.asarray(out)
    a_ptr = &A[0, 0]
    part = np.zeros((B, L), dtype=np.float64)
    for b in prange(B, nogil=True, schedule="static", use_threads_if=N * L >= 32768):
        i0 = b * N // B
        i1 = (b + 1) * N // B
        sp = &part[b, 0]
        for i in range(i0, i1):
            ai = a_ptr + i * L
            for l in range(L):
                sp[l] += ai[l]
    for b in range(B):
        for l in range(L):
            out[l] += part[b, l]
    return np.asarray(out)


### Parallel memory-bandwidth copy for large contiguous float64 buffers
cpdef void copyF64(f64[::1] dst, const f64[::1] src) except *:
    cdef:
        Py_ssize_t n = dst.shape[0], nblk, blk, off, cnt
        f64* d_ptr
        const f64* s_ptr
    if src.shape[0] != n:
        raise ValueError("Copy buffer dimensions do not match")
    if n == 0:
        return
    d_ptr = &dst[0]
    s_ptr = &src[0]
    if d_ptr == s_ptr:
        return
    if n < 65536:
        with nogil:
            memcpy(d_ptr, s_ptr, <size_t>n * sizeof(f64))
        return
    nblk = (n + 4095) // 4096
    for blk in prange(nblk, nogil=True, schedule="static"):
        off = blk * 4096
        cnt = min(<Py_ssize_t>4096, n - off)
        memcpy(d_ptr + off, s_ptr + off, <size_t>cnt * sizeof(f64))


### Center and normalize ALS cluster frequencies without an outer-product buffer
def projectP(
    f32[:, ::1] P,
    const u32[::1] k_vec,
    const u32[::1] c_vec,
    const f32[::1] p = None,
    const f32[::1] shift = None,
):
    cdef:
        Py_ssize_t K = P.shape[1], w, k, c
        volatile f32 value
    if (p is None) != (shift is None) or (
        p is not None and (p.shape[0] != P.shape[0] or shift.shape[0] != K)
    ):
        raise ValueError("Invalid ALS centering dimensions")
    with nogil:
        for w in prange(k_vec.shape[0], schedule="guided"):
            if k_vec[w] == 0:
                continue
            if p is not None:
                for c in range(c_vec[w], c_vec[w] + k_vec[w]):
                    for k in range(K):
                        # Round the mean product before adding it to P
                        value = p[c] * shift[k]
                        P[c, k] *= 0.5
                        P[c, k] += value
            for k in range(K):
                _project(&P[c_vec[w], k], k_vec[w], K)


### Normalize ALS ancestry proportions
cpdef void projectQ(f32[:, ::1] Q) noexcept nogil:
    cdef Py_ssize_t i
    for i in prange(Q.shape[0], schedule="guided"):
        _project(&Q[i, 0], Q.shape[1], 1)


### Root-mean square error between two Q matrices
cpdef f32 rmseQ(f32[:, ::1] A, f32[:, ::1] B) noexcept nogil:
    cdef:
        Py_ssize_t N = A.shape[0], K = A.shape[1], i
        const f32* a
        const f32* b
        f64 r = 0.0, c
    if N == 0 or K == 0:
        return 0.0
    a = &A[0, 0]
    b = &B[0, 0]
    for i in range(N * K):
        c = <f64>a[i] - <f64>b[i]
        r += c * c
    return <f32>sqrt(r / (<f64>N * <f64>K))


### Initialize supervised frequencies from observed labels
cpdef void superP(
    const u8[:, ::1] Z,
    f64[:, ::1] P,
    const u32[::1] k_vec,
    const u32[::1] c_vec,
    const u8[::1] y,
) noexcept nogil:
    cdef Py_ssize_t w, h, k, l, K = P.shape[1]
    for w in prange(Z.shape[0], schedule="static"):
        l = c_vec[w]
        if k_vec[w] == 0:
            continue
        for h in range(Z.shape[1]):
            if y[h // 2] > 0 and Z[w, h] != 255:
                P[l + Z[w, h], y[h // 2] - 1] += 1.0
        for k in range(K):
            _simplex(&P[l, k], k_vec[w], K)


### Update Q in supervised mode
cpdef void superQ(f64[:, ::1] Q, const u8[::1] y) noexcept nogil:
    cdef Py_ssize_t K = Q.shape[1], i, k
    for i in prange(Q.shape[0], schedule="guided"):
        if y[i] > 0:
            for k in range(K):
                Q[i, k] = 1.0 - (K - 1) * PRO_MIN if k == y[i] - 1 else PRO_MIN


### Check haplotype cluster frequencies input
cpdef void checkP(
    f64[::1] P,
    f64[:, ::1] p_sum,
    const u32[::1] k_vec,
    const u32[::1] c_vec,
    Py_ssize_t K,
) noexcept nogil:
    cdef Py_ssize_t c, k, l, w
    for w in prange(k_vec.shape[0], schedule="guided"):
        l = c_vec[w]
        for c in range(k_vec[w]):
            for k in range(K):
                p_sum[w, k] += P[l + c * K + k]


### Normalize accepted reference frequencies without another full-sized array
cpdef void normalizeP(
    f64[::1] P,
    const f64[:, ::1] p_sum,
    const u32[::1] k_vec,
    const u32[::1] c_vec,
    Py_ssize_t K,
) noexcept nogil:
    cdef Py_ssize_t w, c, k, off
    for w in prange(k_vec.shape[0], schedule="static"):
        off = c_vec[w]
        for c in range(k_vec[w]):
            for k in range(K):
                P[off + c * K + k] /= p_sum[w, k]


### Return reusable SQP workspace dimensions for P and Q updates
def sqpWorkspace(
    Py_ssize_t N, Py_ssize_t K, const u32[::1] k_vec, bint f32_hess = True, bint fixed = False
):
    cdef:
        int nt = max(1, omp.omp_get_max_threads())
        int c_max = 1
        Py_ssize_t w, W_k = k_vec.shape[0], kp = K * (K + 1) // 2
        Py_ssize_t q_cap, p_cap, pd_len, pi_len, pu_len, qd_len, qi_len, batch_cap
        Py_ssize_t hf_len, hqb_len, qu_len
        bint f32h = f32_hess and K >= 8
        Py_ssize_t elem = 4 if f32h else 8
    if not 1 <= K <= 46340:
        raise ValueError("SQP requires 1 <= K <= 46340")
    for w in range(W_k):
        if <int>k_vec[w] > c_max:
            c_max = <int>k_vec[w]
    pd_len = ((hapla_p_ws_doubles(c_max, <int>K) + 15) // 16) * 16
    pi_len = ((hapla_p_ws_ints(c_max, <int>K) + 31) // 32) * 32
    pu_len = ((hapla_p_ws_u8(c_max, <int>K) + 127) // 128) * 128
    qd_len = ((hapla_q_ws_doubles(<int>K) + 15) // 16) * 16
    qi_len = ((hapla_q_ws_ints(<int>K) + 31) // 32) * 32
    qu_len = ((K + 127) // 128) * 128
    hf_len = ((c_max * kp + 31) // 32) * 32
    hqb_len = ((64 * kp + 31) // 32) * 32

    # Cap shared outer-product buffers: <=64 MiB full precomp, else thread-independent shared tile
    if N * kp * elem <= (64 << 20) or N <= 64:
        q_cap = N
    else:
        q_cap = min(N, max(<Py_ssize_t>256, min(<Py_ssize_t>4096, (<Py_ssize_t>16 << 20) // max(1, elem * kp))))
    p_cap = max(<Py_ssize_t>c_max, (<Py_ssize_t>4 << 20) // max(1, elem * kp))
    batch_cap = (<Py_ssize_t>512 << 10) // max(1, K * 8 + kp * elem)
    return (
        None if (fixed or f32h) else np.empty((q_cap, kp), dtype=np.float64),
        None if f32h else np.empty((p_cap, kp), dtype=np.float64),
        np.empty((q_cap, kp), dtype=np.float32) if (not fixed and f32h) else None,
        np.empty((p_cap, kp), dtype=np.float32) if f32h else None,
        np.empty((nt, hf_len), dtype=np.float32) if (not fixed and f32h) else None,
        np.empty((nt, hqb_len), dtype=np.float32) if f32h else None,
        np.empty((N, K), dtype=np.float64),
        np.empty((N, kp), dtype=np.float64),
        None if fixed else np.empty((nt, pd_len), dtype=np.float64),
        None if fixed else np.empty((nt, pi_len), dtype=np.int32),
        None if fixed else np.empty((nt, pu_len), dtype=np.uint8),
        np.empty((nt, qd_len), dtype=np.float64),
        np.empty((nt, qi_len), dtype=np.int32),
        np.empty((nt, qu_len), dtype=np.uint8),
        np.empty(N, dtype=np.float64),
        None if (fixed or batch_cap < 8) else np.empty((nt, ((batch_cap * (K + kp) + 15) // 16) * 16), dtype=np.float64),
        None if (fixed or not f32h or batch_cap < 8) else np.empty((nt, ((batch_cap * kp + 31) // 32) * 32), dtype=np.float32),
        None if (fixed or batch_cap < 8) else np.empty((nt, ((batch_cap + 31) // 32) * 32), dtype=np.int32),
        np.empty(3 * W_k + 1, dtype=np.intp),
        np.empty(max(1, p_cap), dtype=np.float64),
    )


### Accumulate and solve one 4-window SQP P group on thread-private stack arrays
cdef inline void _sqpPGroup(
    const u8* z_ptr,
    const f64* p_ptr,
    f64* pout_ptr,
    const f64* q_ptr,
    const f64* qo_ptr,
    const f32* qof_ptr,
    const u32* k_ptr,
    const u32* c_ptr,
    const u32* rows_ptr,
    const u32* obs_ptr,
    const f64* wt_ptr,
    f64* like_ptr,
    f64* thr_d,
    int* thr_i,
    u8* thr_u8,
    f32* hf_ptr,
    f64* g_b,
    f32* hf_b,
    int* obs_b,
    Py_ssize_t batch_cap,
    Py_ssize_t j0,
    Py_ssize_t W,
    Py_ssize_t N,
    int K,
    int kp,
    bint use_f32,
    int simd,
) noexcept nogil:
    cdef:
        Py_ssize_t b, j, w, off, C, i, c_sum = 0, off_b = 0
        bint can_batch = j0 + 4 <= W, miss, has_miss = False, c2 = False
        bint has_like = like_ptr != NULL
        int solve_flags
        f64 wt, ll_w
        f64* g_w
        f64* H_w
        int* obs_c
        const u8* z4[4]
        const f64* p4[4]
        f64* g4[4]
        f64* H4[4]
        f32* Hf4[4]
        int* obs4[4]
        int C4[4]
        Py_ssize_t w4[4]
        f64 ll4[4]
    if can_batch:
        for b in range(4):
            w = rows_ptr[j0 + b] if rows_ptr != NULL else (j0 + b)
            C = k_ptr[w]
            wt = wt_ptr[w] if wt_ptr != NULL else 1.0
            if C == 0 or wt <= 0.0 or (obs_ptr != NULL and obs_ptr[w] == 0):
                can_batch = False
                break
            if obs_ptr != NULL and obs_ptr[w] != <u32>(2 * N):
                has_miss = True
            w4[b] = w
            C4[b] = <int>C
            c_sum += C
        if c_sum > batch_cap:
            can_batch = False
    if can_batch:
        c2 = 3 <= K <= 16 and C4[0] == 2 and C4[1] == 2 and C4[2] == 2 and C4[3] == 2
        g_w = g_b
        H_w = g_b + c_sum * K
        obs_c = obs_b
        for i in range(c_sum * (K + kp)):
            g_w[i] = 0.0
        for i in range(c_sum):
            obs_c[i] = 0
        for b in range(4):
            w = w4[b]
            ll4[b] = 0.0
            z4[b] = z_ptr + w * (2 * N)
            p4[b] = p_ptr + c_ptr[w]
            g4[b] = g_w + off_b * K
            H4[b] = H_w + off_b * kp
            obs4[b] = obs_c + off_b
            if use_f32:
                Hf4[b] = hf_b + off_b * kp
            off_b += C4[b]
        if use_f32:
            hapla_acc_P_f32_4win(
                z4, p4, q_ptr, qof_ptr, g4, H4, Hf4, obs4, C4, ll4,
                N, K, kp, <int>has_like, <int>has_miss, <int>c2, simd,
            )
        else:
            hapla_acc_P_4win(
                z4, p4, q_ptr, qo_ptr, g4, H4, obs4, ll4,
                N, K, kp, <int>has_like, <int>has_miss, <int>c2, simd,
            )
        solve_flags = (<int>use_f32) | (2 if c2 else 0)
        for b in range(4):
            w = w4[b]
            if has_like:
                like_ptr[j0 + b] = ll4[b]
            hapla_solve_P_window(
                C4[b], K, p_ptr + c_ptr[w], pout_ptr + c_ptr[w],
                H4[b], g4[b], obs4[b], solve_flags, thr_d, thr_i, thr_u8, simd,
            )
        return
    for j in range(j0, min(W, j0 + 4)):
        w = rows_ptr[j] if rows_ptr != NULL else j
        C = k_ptr[w]
        off = c_ptr[w]
        wt = wt_ptr[w] if wt_ptr != NULL else 1.0
        if C == 0 or wt <= 0.0 or (obs_ptr != NULL and obs_ptr[w] == 0):
            if pout_ptr != p_ptr:
                for i in range(C * K):
                    pout_ptr[off + i] = p_ptr[off + i]
            if has_like:
                like_ptr[j] = 0.0
            continue
        g_w = thr_d
        H_w = thr_d + C * K
        obs_c = thr_i
        for i in range(C * (K + kp)):
            thr_d[i] = 0.0
        for i in range(C):
            obs_c[i] = 0
        miss = obs_ptr != NULL and obs_ptr[w] != <u32>(2 * N)
        if use_f32:
            ll_w = hapla_acc_P_f32(
                z_ptr + w * (2 * N), p_ptr + off, q_ptr, qof_ptr,
                g_w, H_w, hf_ptr, obs_c, N, <int>C, K, kp,
                <int>miss, <int>has_like, simd,
            )
        else:
            ll_w = hapla_acc_P(
                z_ptr + w * (2 * N), p_ptr + off, q_ptr, qo_ptr,
                g_w, H_w, obs_c, N, K, kp,
                <int>miss, <int>has_like, simd,
            )
        if has_like:
            like_ptr[j] = ll_w
        hapla_solve_P_window(
            <int>C, K, p_ptr + off, pout_ptr + off,
            H_w, g_w, obs_c, <int>use_f32, thr_d, thr_i, thr_u8, simd,
        )


### Accumulate one sample tile [i0, i0+ni) for a 4-window group into chunk-resident (g, H, obs)
cdef inline void _sqpPTileGroup(
    const u8* z_ptr,
    const f64* p_ptr,
    const f64* q_tile,
    const f64* qo_tile,
    const f32* qof_tile,
    const u32* k_ptr,
    const u32* c_ptr,
    const u32* rows_ptr,
    const u32* obs_ptr,
    const f64* wt_ptr,
    f64* like_ptr,
    f64* chk_d,
    int* chk_i,
    const Py_ssize_t* chk_off,
    f32* hf_ptr,
    f32* hf_b,
    Py_ssize_t batch_cap,
    Py_ssize_t j0,
    Py_ssize_t j_end,
    Py_ssize_t i0,
    Py_ssize_t ni,
    Py_ssize_t N,
    int K,
    int kp,
    bint use_f32,
    int simd,
) noexcept nogil:
    cdef:
        Py_ssize_t b, j, w, C, c_off, c_sum = 0, off_f = 0
        bint can_batch = simd >= 1 and j0 + 4 <= j_end and (not use_f32 or hf_b != NULL)
        bint has_like = like_ptr != NULL, miss, has_miss = False
        f64 wt, ll_w
        f64* g_w
        f64* H_w
        int* obs_c
        const u8* z4[4]
        const f64* p4[4]
        f64* g4[4]
        f64* H4[4]
        f32* Hf4[4]
        int* obs4[4]
        int C4[4]
        f64 ll4[4]
    if can_batch:
        for b in range(4):
            j = j0 + b
            w = rows_ptr[j] if rows_ptr != NULL else j
            C = k_ptr[w]
            wt = wt_ptr[w] if wt_ptr != NULL else 1.0
            if C == 0 or wt <= 0.0 or (obs_ptr != NULL and obs_ptr[w] == 0):
                can_batch = False
                break
            if obs_ptr != NULL and obs_ptr[w] != <u32>(2 * N):
                has_miss = True
            C4[b] = <int>C
            c_sum += C
            if use_f32 and c_sum > batch_cap:
                can_batch = False
                break
            c_off = chk_off[j]
            z4[b] = z_ptr + w * (2 * N) + 2 * i0
            p4[b] = p_ptr + c_ptr[w]
            g4[b] = chk_d + c_off * (K + kp)
            H4[b] = g4[b] + C * K
            obs4[b] = chk_i + c_off
            if use_f32:
                Hf4[b] = hf_b + off_f * kp
                off_f += C
            ll4[b] = 0.0
    if can_batch:
        if use_f32:
            hapla_acc_P_f32_4win(
                z4, p4, q_tile, qof_tile, g4, H4, Hf4, obs4, C4, ll4,
                ni, K, kp, <int>has_like, <int>has_miss, 0, simd,
            )
        else:
            hapla_acc_P_4win(
                z4, p4, q_tile, qo_tile, g4, H4, obs4, ll4,
                ni, K, kp, <int>has_like, <int>has_miss, 0, simd,
            )
        if has_like:
            for b in range(4):
                like_ptr[j0 + b] += ll4[b]
        return
    for j in range(j0, min(j_end, j0 + 4)):
        w = rows_ptr[j] if rows_ptr != NULL else j
        C = k_ptr[w]
        wt = wt_ptr[w] if wt_ptr != NULL else 1.0
        if C == 0 or wt <= 0.0 or (obs_ptr != NULL and obs_ptr[w] == 0):
            continue
        c_off = chk_off[j]
        g_w = chk_d + c_off * (K + kp)
        H_w = g_w + C * K
        obs_c = chk_i + c_off
        miss = obs_ptr != NULL and obs_ptr[w] != <u32>(2 * N)
        if use_f32:
            ll_w = hapla_acc_P_f32(
                z_ptr + w * (2 * N) + 2 * i0, p_ptr + c_ptr[w], q_tile, qof_tile,
                g_w, H_w, hf_ptr, obs_c, ni, <int>C, K, kp,
                <int>miss, <int>has_like, simd,
            )
        else:
            ll_w = hapla_acc_P(
                z_ptr + w * (2 * N) + 2 * i0, p_ptr + c_ptr[w], q_tile, qo_tile,
                g_w, H_w, obs_c, ni, K, kp,
                <int>miss, <int>has_like, simd,
            )
        if has_like:
            like_ptr[j] += ll_w


### Exact coupled categorical SQP update for P, returning exact input log-likelihood
def sqpP(
    const u8[:, ::1] Z,
    const f64[::1] P,
    f64[::1] P_out,
    const f64[:, ::1] Q,
    const u32[::1] k_vec,
    const u32[::1] c_vec,
    f64[:, ::1] q_out,
    f64[:, ::1] ws_d,
    int[:, ::1] ws_i,
    u8[:, ::1] ws_u8,
    f64[::1] like = None,
    const u32[::1] rows = None,
    const u32[::1] obs = None,
    const f64[::1] weights = None,
    f64 norm = 0.0,
    f32[:, ::1] q_out_f = None,
    f32[:, ::1] h_f = None,
    f64[:, ::1] batch_d_buf = None,
    f32[:, ::1] batch_f_buf = None,
    int[:, ::1] batch_i_buf = None,
):
    cdef:
        Py_ssize_t W_all = Z.shape[0]
        Py_ssize_t W = W_all if rows is None else rows.shape[0]
        Py_ssize_t N = Q.shape[0], K = Q.shape[1], kp = K * (K + 1) // 2
        bint use_f32 = q_out_f is not None and h_f is not None
        Py_ssize_t q_cap, batch_cap = 0, ngrp, grp, c_max = 1
        Py_ssize_t bd_stride = 0, bf_stride = 0, bi_stride = 0
        Py_ssize_t tile_N = 0, c_budget = 0, n_chk = 0, max_c_chk = 0
        Py_ssize_t ch = 0, ch_j0 = 0, ch_j1 = 0, nw = 0, c_chk = 0, c_off = 0
        int nt
        int simd = (
            2 if (K > 4 and hapla_has_avx512())
            else (1 if (hapla_has_avx2_fma() or hapla_has_neon()) else 0)
        )
        Py_ssize_t i, j, jj, w, off, C, i0, ni, tid
        bint has_rows = rows is not None
        bint has_obs = obs is not None
        bint has_weights = weights is not None
        bint has_like = like is not None
        bint miss, precomp, use_chunk = False
        bint own_bd = False, own_bf = False, own_bi = False
        f64 wt, ll_w, total = 0.0
        const u8* z_ptr = NULL
        const f64* p_ptr = NULL
        f64* pout_ptr = NULL
        const f64* q_ptr = NULL
        const u32* k_ptr = NULL
        const u32* c_ptr = NULL
        const u32* rows_ptr = NULL
        const u32* obs_ptr = NULL
        const f64* wt_ptr = NULL
        f64* like_ptr = NULL
        f64* qo_ptr = NULL
        f32* qof_ptr = NULL
        f32* hf_ptr = NULL
        f64* g_w
        f64* H_w
        int* obs_c
        f64* thr_d
        int* thr_i
        u8* thr_u8
        f64* batch_d = NULL
        f32* batch_f = NULL
        int* batch_i = NULL
        f64* chk_d = NULL
        int* chk_i = NULL
        Py_ssize_t* chk_meta = NULL
        Py_ssize_t* chk_off = NULL
        Py_ssize_t* chk_beg = NULL
        Py_ssize_t* chk_end = NULL
        Py_ssize_t* chk_cnt = NULL
        u8* seen = NULL
    if not 1 <= K <= 46340:
        raise ValueError("SQP requires 1 <= K <= 46340")
    if (
        W_all != k_vec.shape[0]
        or c_vec.shape[0] != W_all + 1
        or Z.shape[1] != 2 * N
        or P_out.shape[0] != P.shape[0]
    ):
        raise ValueError("Invalid SQP P dimensions")
    if has_obs and obs.shape[0] != W_all:
        raise ValueError("Invalid observed haplotype dimensions")
    if has_weights and weights.shape[0] != W_all:
        raise ValueError("Invalid window weight dimensions")
    if has_like and like.shape[0] < W:
        raise ValueError("Invalid likelihood buffer dimensions")
    if (q_out_f is None) != (h_f is None):
        raise ValueError("Provide both float32 Q outer-product and Hessian buffers")
    if not use_f32 and q_out is None:
        raise ValueError("Missing float64 Q outer-product buffer")
    if ws_d.shape[0] < 1 or ws_i.shape[0] < 1 or ws_u8.shape[0] < 1:
        raise ValueError("Invalid SQP P workspace dimensions")
    if W == 0 or K == 0:
        return 0.0
    if has_rows and W_all > 0:
        seen = <u8*>calloc(<size_t>W_all, 1)
        if seen == NULL:
            raise MemoryError("Unable to allocate SQP row validation buffer")
    try:
        for j in range(W):
            w = rows[j] if has_rows else j
            if w < 0 or w >= W_all:
                raise ValueError("Window index out of bounds")
            if seen != NULL:
                if seen[w]:
                    raise ValueError("Duplicate window index in rows")
                seen[w] = 1
            C = k_vec[w]
            if <Py_ssize_t>c_vec[w] + C * K > P.shape[0]:
                raise ValueError("Window frequency slice exceeds P buffer")
            if C > c_max:
                c_max = C
    finally:
        free(seen)
    if N == 0:
        if P.shape[0] > 0 and &P_out[0] != &P[0]:
            for j in range(W):
                w = rows[j] if has_rows else j
                off = c_vec[w]
                C = k_vec[w]
                for i in range(C * K):
                    P_out[off + i] = P[off + i]
        if has_like:
            for j in range(W):
                like[j] = 0.0
        return 0.0
    if (
        ws_d.shape[1] < hapla_p_ws_doubles(<int>c_max, <int>K)
        or ws_i.shape[1] < hapla_p_ws_ints(<int>c_max, <int>K)
        or ws_u8.shape[1] < hapla_p_ws_u8(<int>c_max, <int>K)
    ):
        raise ValueError("Invalid SQP P workspace dimensions")
    nt = <int>min(
        min(ws_d.shape[0], min(ws_i.shape[0], ws_u8.shape[0])),
        <Py_ssize_t>max(1, omp.omp_get_max_threads()),
    )
    if use_f32:
        if q_out_f.shape[0] < 1 or q_out_f.shape[1] < kp or h_f.shape[0] < 1 or h_f.shape[1] < c_max * kp:
            raise ValueError("Invalid SQP float32 P workspace dimensions")
        q_cap = q_out_f.shape[0]
        qof_ptr = &q_out_f[0, 0]
        nt = <int>min(<Py_ssize_t>nt, h_f.shape[0])
    else:
        if q_out.shape[0] < 1 or q_out.shape[1] < kp:
            raise ValueError("Invalid SQP Q outer-product buffer dimensions")
        q_cap = q_out.shape[0]
        qo_ptr = &q_out[0, 0]
    z_ptr = &Z[0, 0]
    p_ptr = &P[0] if P.shape[0] > 0 else NULL
    pout_ptr = &P_out[0] if P_out.shape[0] > 0 else NULL
    q_ptr = &Q[0, 0]
    k_ptr = &k_vec[0]
    c_ptr = &c_vec[0]
    rows_ptr = &rows[0] if has_rows else NULL
    obs_ptr = &obs[0] if has_obs else NULL
    wt_ptr = &weights[0] if has_weights else NULL
    like_ptr = &like[0] if has_like else NULL
    precomp = q_cap >= N and (N * kp * (4 if use_f32 else 8) <= (64 << 20) or N <= 64)
    if not precomp:
        if q_cap < 64:
            raise ValueError("SQP Q outer-product buffer too small for tiled path")
        tile_N = min(N, q_cap)
    if simd >= 1 and W >= 4:
        batch_cap = (<Py_ssize_t>512 << 10) // max(1, K * 8 + kp * (4 if use_f32 else 8))
        if batch_cap >= 8:
            if precomp:
                if (
                    batch_d_buf is not None
                    and batch_d_buf.shape[0] >= nt
                    and batch_d_buf.shape[1] >= batch_cap * (K + kp)
                ):
                    batch_d = &batch_d_buf[0, 0]
                    bd_stride = batch_d_buf.shape[1]
                else:
                    bd_stride = batch_cap * (K + kp)
                    batch_d = <f64*>malloc(<size_t>nt * <size_t>bd_stride * sizeof(f64))
                    own_bd = batch_d != NULL
                if (
                    batch_i_buf is not None
                    and batch_i_buf.shape[0] >= nt
                    and batch_i_buf.shape[1] >= batch_cap
                ):
                    batch_i = &batch_i_buf[0, 0]
                    bi_stride = batch_i_buf.shape[1]
                else:
                    bi_stride = batch_cap
                    batch_i = <int*>malloc(<size_t>nt * <size_t>bi_stride * sizeof(int))
                    own_bi = batch_i != NULL
            if use_f32:
                if (
                    batch_f_buf is not None
                    and batch_f_buf.shape[0] >= nt
                    and batch_f_buf.shape[1] >= batch_cap * kp
                ):
                    batch_f = &batch_f_buf[0, 0]
                    bf_stride = batch_f_buf.shape[1]
                else:
                    bf_stride = batch_cap * kp
                    batch_f = <f32*>malloc(<size_t>nt * <size_t>bf_stride * sizeof(f32))
                    own_bf = batch_f != NULL
            if (precomp and (batch_d == NULL or batch_i == NULL)) or (use_f32 and batch_f == NULL):
                if own_bd:
                    free(batch_d)
                if own_bf:
                    free(batch_f)
                if own_bi:
                    free(batch_i)
                batch_d = NULL
                batch_f = NULL
                batch_i = NULL
                own_bd = False
                own_bf = False
                own_bi = False
                batch_cap = 0
        else:
            batch_cap = 0
    if not precomp:
        c_budget = (<Py_ssize_t>16 << 20) // max(1, (K + kp) * 8)
        if c_budget >= c_max:
            chk_meta = <Py_ssize_t*>malloc(<size_t>(4 * W + 1) * sizeof(Py_ssize_t))
            if chk_meta != NULL:
                chk_off = chk_meta
                chk_beg = chk_meta + W
                chk_end = chk_beg + W
                chk_cnt = chk_end + W
                j = 0
                n_chk = 0
                max_c_chk = 0
                while j < W:
                    ch_j0 = j
                    c_chk = 0
                    while j < W and j - ch_j0 < 4096:
                        w = rows[j] if has_rows else j
                        C = k_vec[w]
                        wt = weights[w] if has_weights else 1.0
                        if C == 0 or wt <= 0.0 or (has_obs and obs[w] == 0):
                            chk_off[j] = 0
                            j += 1
                            continue
                        if c_chk > 0 and c_chk + C > c_budget:
                            break
                        chk_off[j] = c_chk
                        c_chk += C
                        j += 1
                    chk_beg[n_chk] = ch_j0
                    chk_end[n_chk] = j
                    chk_cnt[n_chk] = c_chk
                    if c_chk > max_c_chk:
                        max_c_chk = c_chk
                    n_chk += 1
                if max_c_chk > 0:
                    chk_d = <f64*>malloc(<size_t>max_c_chk * <size_t>(K + kp) * sizeof(f64))
                    chk_i = <int*>malloc(<size_t>max_c_chk * sizeof(int))
                    if chk_d != NULL and chk_i != NULL:
                        use_chunk = True
                    else:
                        free(chk_d)
                        free(chk_i)
                        chk_d = NULL
                        chk_i = NULL
                else:
                    use_chunk = True
    try:
        ngrp = (W + 3) // 4
        if precomp:
            with nogil, parallel(num_threads=nt):
                if use_f32:
                    for i in prange(N, schedule="static"):
                        hapla_pack_outer_f32(q_ptr + i * K, qof_ptr + i * kp, <int>K)
                else:
                    for i in prange(N, schedule="static"):
                        hapla_pack_outer(q_ptr + i * K, qo_ptr + i * kp, <int>K)
                hapla_omp_barrier()
                if batch_cap > 0:
                    for grp in prange(ngrp, schedule="guided"):
                        tid = omp.omp_get_thread_num()
                        _sqpPGroup(
                            z_ptr, p_ptr, pout_ptr, q_ptr, qo_ptr, qof_ptr,
                            k_ptr, c_ptr, rows_ptr, obs_ptr, wt_ptr, like_ptr,
                            &ws_d[tid, 0], &ws_i[tid, 0], &ws_u8[tid, 0],
                            &h_f[tid, 0] if use_f32 else NULL,
                            batch_d + tid * bd_stride,
                            batch_f + tid * bf_stride if use_f32 else NULL,
                            batch_i + tid * bi_stride,
                            batch_cap, grp * 4, W, N, <int>K, <int>kp, use_f32, simd,
                        )
                else:
                    for j in prange(W, schedule="guided"):
                        w = rows_ptr[j] if has_rows else j
                        C = k_ptr[w]
                        off = c_ptr[w]
                        wt = wt_ptr[w] if has_weights else 1.0
                        if C == 0 or wt <= 0.0 or (has_obs and obs_ptr[w] == 0):
                            if pout_ptr != p_ptr:
                                for i in range(C * K):
                                    pout_ptr[off + i] = p_ptr[off + i]
                            if has_like:
                                like_ptr[j] = 0.0
                            continue
                        tid = omp.omp_get_thread_num()
                        thr_d = &ws_d[tid, 0]
                        thr_i = &ws_i[tid, 0]
                        thr_u8 = &ws_u8[tid, 0]
                        g_w = thr_d
                        H_w = thr_d + C * K
                        obs_c = thr_i
                        for i in range(C * (K + kp)):
                            thr_d[i] = 0.0
                        for i in range(C):
                            obs_c[i] = 0
                        miss = has_obs and obs_ptr[w] != <u32>(2 * N)
                        if use_f32:
                            hf_ptr = &h_f[tid, 0]
                            ll_w = hapla_acc_P_f32(
                                z_ptr + w * (2 * N), p_ptr + off, q_ptr, qof_ptr,
                                g_w, H_w, hf_ptr, obs_c, N, <int>C, <int>K, <int>kp,
                                <int>miss, <int>has_like, simd,
                            )
                        else:
                            ll_w = hapla_acc_P(
                                z_ptr + w * (2 * N), p_ptr + off, q_ptr, qo_ptr,
                                g_w, H_w, obs_c, N, <int>K, <int>kp,
                                <int>miss, <int>has_like, simd,
                            )
                        if has_like:
                            like_ptr[j] = ll_w
                        hapla_solve_P_window(
                            <int>C, <int>K, p_ptr + off, pout_ptr + off,
                            H_w, g_w, obs_c, <int>use_f32, thr_d, thr_i, thr_u8, simd,
                        )
        elif use_chunk:
            with nogil, parallel(num_threads=nt):
                for ch in range(n_chk):
                    ch_j0 = chk_beg[ch]
                    ch_j1 = chk_end[ch]
                    nw = ch_j1 - ch_j0
                    c_chk = chk_cnt[ch]
                    if c_chk > 0:
                        for i in prange(c_chk * (K + kp), schedule="static"):
                            chk_d[i] = 0.0
                            if i < c_chk:
                                chk_i[i] = 0
                    if has_like:
                        for jj in prange(nw, schedule="static"):
                            like_ptr[ch_j0 + jj] = 0.0
                    hapla_omp_barrier()
                    if c_chk > 0:
                        i0 = 0
                        while i0 < N:
                            ni = min(tile_N, N - i0)
                            if use_f32:
                                for i in prange(ni, schedule="static"):
                                    hapla_pack_outer_f32(
                                        q_ptr + (i0 + i) * K, qof_ptr + i * kp, <int>K
                                    )
                            else:
                                for i in prange(ni, schedule="static"):
                                    hapla_pack_outer(
                                        q_ptr + (i0 + i) * K, qo_ptr + i * kp, <int>K
                                    )
                            hapla_omp_barrier()
                            for grp in prange((nw + 3) // 4, schedule="guided"):
                                tid = omp.omp_get_thread_num()
                                _sqpPTileGroup(
                                    z_ptr, p_ptr, q_ptr + i0 * K, qo_ptr, qof_ptr,
                                    k_ptr, c_ptr, rows_ptr, obs_ptr, wt_ptr, like_ptr,
                                    chk_d, chk_i, chk_off,
                                    &h_f[tid, 0] if use_f32 else NULL,
                                    batch_f + tid * bf_stride if (use_f32 and batch_f != NULL) else NULL,
                                    batch_cap, ch_j0 + grp * 4, ch_j1, i0, ni, N,
                                    <int>K, <int>kp, use_f32, simd,
                                )
                            hapla_omp_barrier()
                            i0 = i0 + ni
                    for jj in prange(nw, schedule="guided"):
                        j = ch_j0 + jj
                        w = rows_ptr[j] if has_rows else j
                        C = k_ptr[w]
                        off = c_ptr[w]
                        wt = wt_ptr[w] if has_weights else 1.0
                        if C == 0 or wt <= 0.0 or (has_obs and obs_ptr[w] == 0):
                            if pout_ptr != p_ptr:
                                for i in range(C * K):
                                    pout_ptr[off + i] = p_ptr[off + i]
                            continue
                        tid = omp.omp_get_thread_num()
                        c_off = chk_off[j]
                        g_w = chk_d + c_off * (K + kp)
                        H_w = g_w + C * K
                        obs_c = chk_i + c_off
                        hapla_solve_P_window(
                            <int>C, <int>K, p_ptr + off, pout_ptr + off,
                            H_w, g_w, obs_c, <int>use_f32,
                            &ws_d[tid, 0], &ws_i[tid, 0], &ws_u8[tid, 0], simd,
                        )
                    hapla_omp_barrier()
        else:
            # Extreme K*C fallback (>16 MiB per window): nt windows share tiled q_out
            with nogil, parallel(num_threads=nt):
                ch_j0 = 0
                while ch_j0 < W:
                    ch_j1 = min(W, ch_j0 + nt)
                    nw = ch_j1 - ch_j0
                    for jj in prange(nw, schedule="static"):
                        j = ch_j0 + jj
                        w = rows_ptr[j] if has_rows else j
                        C = k_ptr[w]
                        off = c_ptr[w]
                        wt = wt_ptr[w] if has_weights else 1.0
                        if C == 0 or wt <= 0.0 or (has_obs and obs_ptr[w] == 0):
                            if pout_ptr != p_ptr:
                                for i in range(C * K):
                                    pout_ptr[off + i] = p_ptr[off + i]
                            if has_like:
                                like_ptr[j] = 0.0
                        else:
                            thr_d = &ws_d[jj, 0]
                            thr_i = &ws_i[jj, 0]
                            for i in range(C * (K + kp)):
                                thr_d[i] = 0.0
                            for i in range(C):
                                thr_i[i] = 0
                            if has_like:
                                like_ptr[j] = 0.0
                    hapla_omp_barrier()
                    i0 = 0
                    while i0 < N:
                        ni = min(tile_N, N - i0)
                        if use_f32:
                            for i in prange(ni, schedule="static"):
                                hapla_pack_outer_f32(
                                    q_ptr + (i0 + i) * K, qof_ptr + i * kp, <int>K
                                )
                        else:
                            for i in prange(ni, schedule="static"):
                                hapla_pack_outer(
                                    q_ptr + (i0 + i) * K, qo_ptr + i * kp, <int>K
                                )
                        hapla_omp_barrier()
                        for jj in prange(nw, schedule="static"):
                            j = ch_j0 + jj
                            w = rows_ptr[j] if has_rows else j
                            C = k_ptr[w]
                            off = c_ptr[w]
                            wt = wt_ptr[w] if has_weights else 1.0
                            if C > 0 and wt > 0.0 and not (has_obs and obs_ptr[w] == 0):
                                thr_d = &ws_d[jj, 0]
                                thr_i = &ws_i[jj, 0]
                                g_w = thr_d
                                H_w = thr_d + C * K
                                obs_c = thr_i
                                miss = has_obs and obs_ptr[w] != <u32>(2 * N)
                                if use_f32:
                                    hf_ptr = &h_f[jj, 0]
                                    ll_w = hapla_acc_P_f32(
                                        z_ptr + w * (2 * N) + 2 * i0, p_ptr + off,
                                        q_ptr + i0 * K, qof_ptr, g_w, H_w, hf_ptr, obs_c,
                                        ni, <int>C, <int>K, <int>kp,
                                        <int>miss, <int>has_like, simd,
                                    )
                                else:
                                    ll_w = hapla_acc_P(
                                        z_ptr + w * (2 * N) + 2 * i0, p_ptr + off,
                                        q_ptr + i0 * K, qo_ptr, g_w, H_w, obs_c,
                                        ni, <int>K, <int>kp,
                                        <int>miss, <int>has_like, simd,
                                    )
                                if has_like:
                                    like_ptr[j] += ll_w
                        hapla_omp_barrier()
                        i0 = i0 + ni
                    for jj in prange(nw, schedule="static"):
                        j = ch_j0 + jj
                        w = rows_ptr[j] if has_rows else j
                        C = k_ptr[w]
                        off = c_ptr[w]
                        wt = wt_ptr[w] if has_weights else 1.0
                        if C > 0 and wt > 0.0 and not (has_obs and obs_ptr[w] == 0):
                            thr_d = &ws_d[jj, 0]
                            thr_i = &ws_i[jj, 0]
                            thr_u8 = &ws_u8[jj, 0]
                            hapla_solve_P_window(
                                <int>C, <int>K, p_ptr + off, pout_ptr + off,
                                thr_d + C * K, thr_d, thr_i, <int>use_f32,
                                thr_d, thr_i, thr_u8, simd,
                            )
                    hapla_omp_barrier()
                    ch_j0 = ch_j0 + nt
    finally:
        if own_bd:
            free(batch_d)
        if own_bf:
            free(batch_f)
        if own_bi:
            free(batch_i)
        free(chk_d)
        free(chk_i)
        free(chk_meta)
    if has_like:
        if has_weights:
            for j in range(W):
                w = rows[j] if has_rows else j
                wt = weights[w]
                if wt != 0.0:
                    total += like[j] * wt
        else:
            for j in range(W):
                total += like[j]
        if norm > 0.0:
            return total / norm
        return total
    return 0.0


### Accumulate one slab for a fixed sample block on a thread-private stack
cdef inline void _sqpQSlabBlock(
    const u8* z_ptr,
    const f64* p_ptr,
    const f64* po_ptr,
    const f32* pof_ptr,
    const f64* psc_ptr,
    const f64* q_ptr,
    f64* gq_ptr,
    f64* hq_ptr,
    f32* hqb_ptr,
    const u8* y_ptr,
    f64* ll_ptr,
    const u32* k_ptr,
    const u32* c_ptr,
    const u32* rows_ptr,
    const u32* obs_ptr,
    const f64* wt_ptr,
    const Py_ssize_t* slab_off,
    Py_ssize_t s0,
    Py_ssize_t n_sl,
    Py_ssize_t i0,
    Py_ssize_t i1,
    Py_ssize_t N,
    int K,
    int kp,
    bint use_f32,
    bint score,
    int simd,
) noexcept nogil:
    cdef:
        Py_ssize_t j = 0, b, w, c, i, t, ni = i1 - i0
        bint miss, can4, same_wt, has_miss
        bint acc_active = False
        f64 wt, cur_wt = 0.0
        const u8* blk_y = y_ptr
        bint any_free = False, any_fixed = False
        hapla_log_acc[64] acc_blk
        hapla_log_acc* acc_ptr = NULL
        const u8* z4[4]
        const f64* p4[4]
        const f64* o4[4]
        const f32* of4[4]
        const f64* s4[4]
        f64 wt4[4]
    if y_ptr != NULL:
        for i in range(i0, i1):
            if y_ptr[i] > 0:
                any_fixed = True
            else:
                any_free = True
        if not any_free and not score:
            return
        if not any_fixed:
            blk_y = NULL
    if use_f32:
        memset(hqb_ptr, 0, <size_t>(ni * kp) * sizeof(f32))
    while j < n_sl:
        if simd >= 1 and j + 4 <= n_sl:
            can4 = True
            has_miss = False
            for b in range(4):
                w = rows_ptr[s0 + j + b] if rows_ptr != NULL else (s0 + j + b)
                wt = wt_ptr[w] if wt_ptr != NULL else 1.0
                if (
                    k_ptr[w] == 0
                    or wt <= 0.0
                    or (obs_ptr != NULL and obs_ptr[w] == 0)
                ):
                    can4 = False
                    break
                if obs_ptr != NULL and obs_ptr[w] != <u32>(2 * N):
                    has_miss = True
                z4[b] = z_ptr + w * (2 * N)
                p4[b] = p_ptr + c_ptr[w]
                if use_f32:
                    of4[b] = pof_ptr + slab_off[j + b] * kp
                else:
                    o4[b] = po_ptr + slab_off[j + b] * kp
                s4[b] = psc_ptr + slab_off[j + b]
                wt4[b] = wt
            if can4:
                if score:
                    same_wt = wt4[0] == wt4[1] and wt4[0] == wt4[2] and wt4[0] == wt4[3]
                    if same_wt:
                        if acc_active and wt4[0] != cur_wt:
                            for i in range(ni):
                                ll_ptr[i0 + i] += cur_wt * hapla_log_finish(&acc_blk[i])
                                hapla_log_init(&acc_blk[i])
                            cur_wt = wt4[0]
                        elif not acc_active:
                            for i in range(ni):
                                hapla_log_init(&acc_blk[i])
                            cur_wt = wt4[0]
                            acc_active = True
                        acc_ptr = &acc_blk[0]
                    else:
                        if acc_active:
                            for i in range(ni):
                                ll_ptr[i0 + i] += cur_wt * hapla_log_finish(&acc_blk[i])
                            acc_active = False
                        acc_ptr = NULL
                else:
                    acc_ptr = NULL
                if use_f32:
                    hapla_acc_Q_f32_4win(
                        z4, p4, of4, s4, q_ptr, gq_ptr, hqb_ptr, blk_y,
                        ll_ptr, acc_ptr, wt4, i0, i1, K, kp, <int>score, <int>has_miss, simd,
                    )
                else:
                    hapla_acc_Q_4win(
                        z4, p4, o4, s4, q_ptr, gq_ptr, hq_ptr, blk_y,
                        ll_ptr, acc_ptr, wt4, i0, i1, K, kp, <int>score, <int>has_miss, simd,
                    )
                j += 4
                continue
        w = rows_ptr[s0 + j] if rows_ptr != NULL else (s0 + j)
        c = k_ptr[w]
        if c == 0 or (obs_ptr != NULL and obs_ptr[w] == 0):
            j += 1
            continue
        wt = wt_ptr[w] if wt_ptr != NULL else 1.0
        if wt <= 0.0:
            j += 1
            continue
        if score:
            if acc_active and wt != cur_wt:
                for i in range(ni):
                    ll_ptr[i0 + i] += cur_wt * hapla_log_finish(&acc_blk[i])
                    hapla_log_init(&acc_blk[i])
                cur_wt = wt
            elif not acc_active:
                for i in range(ni):
                    hapla_log_init(&acc_blk[i])
                cur_wt = wt
                acc_active = True
            acc_ptr = &acc_blk[0]
        else:
            acc_ptr = NULL
        miss = obs_ptr != NULL and obs_ptr[w] != <u32>(2 * N)
        if use_f32:
            hapla_acc_Q_f32(
                z_ptr + w * (2 * N), p_ptr + c_ptr[w],
                pof_ptr + slab_off[j] * kp, psc_ptr + slab_off[j], q_ptr,
                gq_ptr, hqb_ptr, blk_y, ll_ptr, acc_ptr,
                i0, i1, K, kp, <int>miss, wt, <int>score, simd,
            )
        else:
            hapla_acc_Q(
                z_ptr + w * (2 * N), p_ptr + c_ptr[w],
                po_ptr + slab_off[j] * kp, psc_ptr + slab_off[j], q_ptr,
                gq_ptr, hq_ptr, blk_y, ll_ptr, acc_ptr,
                i0, i1, K, kp, <int>miss, wt, <int>score, simd,
            )
        j += 1
    if use_f32:
        for i in range(ni):
            for t in range(kp):
                hq_ptr[(i0 + i) * kp + t] += <f64>hqb_ptr[i * kp + t]
    if acc_active:
        for i in range(ni):
            ll_ptr[i0 + i] += cur_wt * hapla_log_finish(&acc_blk[i])


### Exact simplex SQP update for Q with slab-cached P outer products (thread-count deterministic)
def sqpQ(
    const u8[:, ::1] Z,
    const f64[::1] P,
    const f64[:, ::1] Q,
    f64[:, ::1] Q_out,
    const u32[::1] k_vec,
    const u32[::1] c_vec,
    f64[:, ::1] p_out,
    f64[:, ::1] gq,
    f64[:, ::1] hq,
    f64[:, ::1] ws_d,
    int[:, ::1] ws_i,
    u8[:, ::1] ws_u8,
    f64[::1] s_ll,
    const u32[::1] rows = None,
    const u32[::1] obs = None,
    const u8[::1] y = None,
    const f64[::1] weights = None,
    bint score = False,
    f64 norm = 0.0,
    f32[:, ::1] p_out_f = None,
    f32[:, ::1] hq_blk = None,
    Py_ssize_t[::1] slab_mem_buf = None,
    f64[::1] p_scale_buf = None,
):
    cdef:
        Py_ssize_t W_all = Z.shape[0]
        Py_ssize_t W = W_all if rows is None else rows.shape[0]
        Py_ssize_t N = Q.shape[0], K = Q.shape[1], kp = K * (K + 1) // 2
        bint use_f32 = p_out_f is not None and hq_blk is not None
        Py_ssize_t p_cap
        int nt
        int simd = (
            2 if (K > 4 and hapla_has_avx512())
            else (1 if (hapla_has_avx2_fma() or hapla_has_neon()) else 0)
        )
        Py_ssize_t bi, n_blk
        Py_ssize_t s0 = 0, s1, sl = 0, n_slabs, n_sl = 0, j, w, c, off, used, blk, i0, i1, i, k, tid
        bint has_rows = rows is not None
        bint has_obs = obs is not None
        bint has_y = y is not None
        bint has_weights = weights is not None
        bint own_slab = False, own_scale = False
        f64 total = 0.0
        const u8* z_ptr = NULL
        const f64* p_ptr = NULL
        const f64* q_ptr = NULL
        f64* qout_ptr = NULL
        f64* po_ptr = NULL
        f32* pof_ptr = NULL
        f64* gq_ptr = NULL
        f64* hq_ptr = NULL
        const u8* y_ptr = NULL
        f64* ll_ptr = NULL
        const u32* k_ptr = NULL
        const u32* c_ptr = NULL
        const u32* rows_ptr = NULL
        const u32* obs_ptr = NULL
        const f64* wt_ptr = NULL
        Py_ssize_t* slab_mem = NULL
        Py_ssize_t* slab_off = NULL
        Py_ssize_t* slab_beg = NULL
        Py_ssize_t* slab_end = NULL
        f64* p_scale = NULL
    if not 1 <= K <= 46340:
        raise ValueError("SQP requires 1 <= K <= 46340")
    if (
        W_all != k_vec.shape[0]
        or c_vec.shape[0] != W_all + 1
        or Z.shape[1] != 2 * N
        or Q_out.shape[0] != N
        or Q_out.shape[1] != K
        or gq.shape[0] != N
        or gq.shape[1] != K
        or hq.shape[0] != N
        or hq.shape[1] != kp
    ):
        raise ValueError("Invalid SQP Q dimensions")
    if has_obs and obs.shape[0] != W_all:
        raise ValueError("Invalid observed haplotype dimensions")
    if has_y and y.shape[0] != N:
        raise ValueError("Invalid supervised label dimensions")
    if score and s_ll.shape[0] < N:
        raise ValueError("Invalid sample log-likelihood buffer dimensions")
    if has_weights and weights.shape[0] != W_all:
        raise ValueError("Invalid window weight dimensions")
    if (p_out_f is None) != (hq_blk is None):
        raise ValueError("Provide both float32 P outer-product and Hessian buffers")
    if not use_f32 and p_out is None:
        raise ValueError("Missing float64 P outer-product buffer")
    if (
        ws_d.shape[0] < 1
        or ws_i.shape[0] < 1
        or ws_u8.shape[0] < 1
        or ws_d.shape[1] < hapla_q_ws_doubles(<int>K)
        or ws_i.shape[1] < hapla_q_ws_ints(<int>K)
        or ws_u8.shape[1] < K
    ):
        raise ValueError("Invalid SQP Q workspace dimensions")
    if N == 0:
        return 0.0
    if W == 0:
        for i in range(N):
            for k in range(K):
                Q_out[i, k] = Q[i, k]
        return 0.0
    nt = <int>min(
        min(ws_d.shape[0], min(ws_i.shape[0], ws_u8.shape[0])),
        <Py_ssize_t>max(1, omp.omp_get_max_threads()),
    )
    bi = min(<Py_ssize_t>64, max(<Py_ssize_t>1, N // (4 * nt)))
    if use_f32:
        if (
            p_out_f.shape[0] < 1
            or p_out_f.shape[1] < kp
            or hq_blk.shape[0] < 1
            or hq_blk.shape[1] < kp
        ):
            raise ValueError("Invalid SQP float32 Q workspace dimensions")
        bi = min(bi, hq_blk.shape[1] // kp)
        p_cap = p_out_f.shape[0]
        pof_ptr = &p_out_f[0, 0]
        nt = <int>min(<Py_ssize_t>nt, hq_blk.shape[0])
    else:
        if p_out.shape[0] < 1 or p_out.shape[1] < kp:
            raise ValueError("Invalid SQP P outer-product buffer dimensions")
        p_cap = p_out.shape[0]
        po_ptr = &p_out[0, 0]
    n_blk = (N + bi - 1) // bi
    for j in range(W):
        w = rows[j] if has_rows else j
        if w < 0 or w >= W_all:
            raise ValueError("Window index out of bounds")
        c = k_vec[w]
        if <Py_ssize_t>c_vec[w] + c * K > P.shape[0]:
            raise ValueError("Window frequency slice exceeds P buffer")
        if c > p_cap:
            raise ValueError("SQP P outer-product buffer smaller than window clusters")
    z_ptr = &Z[0, 0]
    p_ptr = &P[0] if P.shape[0] > 0 else NULL
    q_ptr = &Q[0, 0]
    qout_ptr = &Q_out[0, 0]
    gq_ptr = &gq[0, 0]
    hq_ptr = &hq[0, 0]
    y_ptr = &y[0] if has_y else NULL
    ll_ptr = &s_ll[0] if score else NULL
    k_ptr = &k_vec[0]
    c_ptr = &c_vec[0]
    rows_ptr = &rows[0] if has_rows else NULL
    obs_ptr = &obs[0] if has_obs else NULL
    wt_ptr = &weights[0] if has_weights else NULL
    if slab_mem_buf is not None and slab_mem_buf.shape[0] >= 3 * W + 1:
        slab_mem = &slab_mem_buf[0]
    else:
        slab_mem = <Py_ssize_t*>malloc(<size_t>(3 * W + 1) * sizeof(Py_ssize_t))
        own_slab = slab_mem != NULL
    if p_scale_buf is not None and p_scale_buf.shape[0] >= max(1, p_cap):
        p_scale = &p_scale_buf[0]
    else:
        p_scale = <f64*>malloc(<size_t>max(1, p_cap) * sizeof(f64))
        own_scale = p_scale != NULL
    if slab_mem == NULL or p_scale == NULL:
        if own_slab:
            free(slab_mem)
        if own_scale:
            free(p_scale)
        raise MemoryError("Unable to allocate SQP slab buffers")
    slab_off = slab_mem
    slab_beg = slab_mem + (W + 1)
    slab_end = slab_beg + W
    try:
        # Precompute cache-sized window slabs so all phases share one OpenMP team
        n_slabs = 0
        s0 = 0
        while s0 < W:
            used = 0
            s1 = s0
            while s1 < W:
                w = rows[s1] if has_rows else s1
                c = k_vec[w]
                if used > 0 and used + c > p_cap:
                    break
                slab_off[s1] = used
                used += c
                s1 += 1
            slab_beg[n_slabs] = s0
            slab_end[n_slabs] = s1
            n_slabs += 1
            s0 = s1

        with nogil, parallel(num_threads=nt):
            for i in prange(N, schedule="static"):
                for k in range(K):
                    gq_ptr[i * K + k] = 0.0
                for k in range(kp):
                    hq_ptr[i * kp + k] = 0.0
                if score:
                    ll_ptr[i] = 0.0
            hapla_omp_barrier()

            for sl in range(n_slabs):
                s0 = slab_beg[sl]
                n_sl = slab_end[sl] - s0
                for j in prange(n_sl, schedule="guided"):
                    w = rows_ptr[s0 + j] if has_rows else (s0 + j)
                    c = k_ptr[w]
                    if (
                        c == 0
                        or (has_obs and obs_ptr[w] == 0)
                        or (has_weights and wt_ptr[w] <= 0.0)
                    ):
                        continue
                    off = c_ptr[w]
                    if use_f32:
                        for k in range(c):
                            p_scale[slab_off[s0 + j] + k] = hapla_pack_outer_scaled_f32(
                                p_ptr + off + k * K,
                                pof_ptr + (slab_off[s0 + j] + k) * kp,
                                <int>K,
                            )
                    else:
                        for k in range(c):
                            p_scale[slab_off[s0 + j] + k] = hapla_pack_outer_scaled(
                                p_ptr + off + k * K,
                                po_ptr + (slab_off[s0 + j] + k) * kp,
                                <int>K,
                            )
                hapla_omp_barrier()

                for blk in prange(n_blk, schedule="guided"):
                    i0 = blk * bi
                    i1 = min(N, i0 + bi)
                    tid = omp.omp_get_thread_num()
                    _sqpQSlabBlock(
                        z_ptr, p_ptr, po_ptr, pof_ptr, p_scale, q_ptr, gq_ptr, hq_ptr,
                        &hq_blk[tid, 0] if use_f32 else NULL, y_ptr, ll_ptr,
                        k_ptr, c_ptr, rows_ptr, obs_ptr, wt_ptr, slab_off + s0,
                        s0, n_sl, i0, i1, N, <int>K, <int>kp, use_f32, score, simd,
                    )
                hapla_omp_barrier()

            for i in prange(N, schedule="guided"):
                if has_y and y_ptr[i] > 0:
                    for k in range(K):
                        qout_ptr[i * K + k] = (
                            1.0 - (K - 1) * PRO_MIN if k == y_ptr[i] - 1 else PRO_MIN
                        )
                    continue
                tid = omp.omp_get_thread_num()
                hapla_solve_Q_row(
                    <int>K, q_ptr + i * K, qout_ptr + i * K,
                    hq_ptr + i * kp, gq_ptr + i * K, <int>use_f32,
                    &ws_d[tid, 0], &ws_i[tid, 0], &ws_u8[tid, 0],
                )
    finally:
        if own_slab:
            free(slab_mem)
        if own_scale:
            free(p_scale)
    if score:
        for i in range(N):
            total += s_ll[i]
        if norm > 0.0:
            return total / norm
        return total
    return 0.0


### Store one float32 secant pair (u = x1 - x0, v = x2 - x1) in the ZAL ring buffer
cpdef void zalInsert(
    const f64[::1] P0,
    const f64[::1] P1,
    const f64[::1] P2,
    const f64[:, ::1] Q0,
    const f64[:, ::1] Q1,
    const f64[:, ::1] Q2,
    f32[:, ::1] UP,
    f32[:, ::1] VP,
    f32[:, ::1] UQ,
    f32[:, ::1] VQ,
    Py_ssize_t slot,
) noexcept nogil:
    cdef:
        Py_ssize_t j, n_p, n_q = Q0.shape[0] * Q0.shape[1]
        const f64* q0 = &Q0[0, 0] if n_q > 0 else NULL
        const f64* q1 = &Q1[0, 0] if n_q > 0 else NULL
        const f64* q2 = &Q2[0, 0] if n_q > 0 else NULL
    if UP is not None and VP is not None and P0 is not None and P1 is not None and P2 is not None:
        n_p = P0.shape[0]
        if (
            n_p > 0
            and 0 <= slot < UP.shape[0]
            and slot < VP.shape[0]
            and P1.shape[0] == n_p
            and P2.shape[0] == n_p
            and UP.shape[1] >= n_p
            and VP.shape[1] >= n_p
        ):
            for j in prange(n_p, schedule="static"):
                UP[slot, j] = <f32>(P1[j] - P0[j])
                VP[slot, j] = <f32>(P2[j] - P1[j])
    if (
        n_q > 0
        and 0 <= slot < UQ.shape[0]
        and slot < VQ.shape[0]
        and Q1.shape[0] == Q0.shape[0]
        and Q1.shape[1] == Q0.shape[1]
        and Q2.shape[0] == Q0.shape[0]
        and Q2.shape[1] == Q0.shape[1]
        and UQ.shape[1] >= n_q
        and VQ.shape[1] >= n_q
    ):
        for j in prange(n_q, schedule="static"):
            UQ[slot, j] = <f32>(q1[j] - q0[j])
            VQ[slot, j] = <f32>(q2[j] - q1[j])


### Accumulate one fixed-partition float64 Gram slice in a single streaming pass
cdef void _zalGramBlock(
    const f32* U,
    const f32* V,
    Py_ssize_t stride,
    Py_ssize_t beg,
    Py_ssize_t end,
    Py_ssize_t n,
    Py_ssize_t last,
    f64* out_a,
    f64* out_b,
) noexcept nogil:
    cdef:
        Py_ssize_t j
        f64 u0, u1, u2, v0, v1, v2
        f64 uu00 = 0.0, uu01 = 0.0, uu02 = 0.0, uu11 = 0.0, uu12 = 0.0, uu22 = 0.0
        f64 uv00 = 0.0, uv01 = 0.0, uv02 = 0.0
        f64 uv10 = 0.0, uv11 = 0.0, uv12 = 0.0
        f64 uv20 = 0.0, uv21 = 0.0, uv22 = 0.0
        const f32* p0
        const f32* p1
        const f32* p2
        const f32* q0
        const f32* q1
        const f32* q2
    if n == 1:
        p0, q0 = U, V
        for j in range(beg, end):
            u0 = <f64>p0[j]
            uu00 += u0 * u0
            uv00 += u0 * <f64>q0[j]
        out_a[0] += uu00 - uv00
        out_b[0] += uu00
        return
    if n == 2:
        p0, p1 = U, U + stride
        q0, q1 = V, V + stride
        for j in range(beg, end):
            u0, u1 = <f64>p0[j], <f64>p1[j]
            v0, v1 = <f64>q0[j], <f64>q1[j]
            uu00 += u0 * u0
            uu01 += u0 * u1
            uu11 += u1 * u1
            uv00 += u0 * v0
            uv01 += u0 * v1
            uv10 += u1 * v0
            uv11 += u1 * v1
        out_a[0] += uu00 - uv00
        out_a[1] += uu01 - uv01
        out_a[2] += uu01 - uv10
        out_a[3] += uu11 - uv11
        if last == 0:
            out_b[0] += uu00
            out_b[1] += uu01
        else:
            out_b[0] += uu01
            out_b[1] += uu11
        return
    if n == 3:
        p0, p1, p2 = U, U + stride, U + 2 * stride
        q0, q1, q2 = V, V + stride, V + 2 * stride
        for j in range(beg, end):
            u0, u1, u2 = <f64>p0[j], <f64>p1[j], <f64>p2[j]
            v0, v1, v2 = <f64>q0[j], <f64>q1[j], <f64>q2[j]
            uu00 += u0 * u0
            uu01 += u0 * u1
            uu02 += u0 * u2
            uu11 += u1 * u1
            uu12 += u1 * u2
            uu22 += u2 * u2
            uv00 += u0 * v0
            uv01 += u0 * v1
            uv02 += u0 * v2
            uv10 += u1 * v0
            uv11 += u1 * v1
            uv12 += u1 * v2
            uv20 += u2 * v0
            uv21 += u2 * v1
            uv22 += u2 * v2
        out_a[0] += uu00 - uv00
        out_a[1] += uu01 - uv01
        out_a[2] += uu02 - uv02
        out_a[3] += uu01 - uv10
        out_a[4] += uu11 - uv11
        out_a[5] += uu12 - uv12
        out_a[6] += uu02 - uv20
        out_a[7] += uu12 - uv21
        out_a[8] += uu22 - uv22
        if last == 0:
            out_b[0] += uu00
            out_b[1] += uu01
            out_b[2] += uu02
        elif last == 1:
            out_b[0] += uu01
            out_b[1] += uu11
            out_b[2] += uu12
        else:
            out_b[0] += uu02
            out_b[1] += uu12
            out_b[2] += uu22


### Accumulate deterministic 64-block Gram sums for one parameter tensor
cdef void _zalGramAccum(
    const f32* U,
    const f32* V,
    Py_ssize_t total,
    Py_ssize_t n,
    Py_ssize_t last,
    f64[:, ::1] A,
    f64[::1] b,
) noexcept nogil:
    cdef:
        Py_ssize_t B = 64, blk, a, k
        f64[64 * 9] part_a
        f64[64 * 3] part_b
    for blk in prange(B, schedule="static"):
        for k in range(n * n):
            part_a[blk * 9 + k] = 0.0
        for k in range(n):
            part_b[blk * 3 + k] = 0.0
        _zalGramBlock(
            U, V, total, blk * total // B, (blk + 1) * total // B, n, last,
            &part_a[blk * 9], &part_b[blk * 3],
        )
    for blk in range(B):
        for a in range(n):
            b[a] += part_b[blk * 3 + a]
            for k in range(n):
                A[a, k] += part_a[blk * 9 + a * n + k]


### Compute thread-count deterministic ZAL Gram matrix A = U'(U - V) and b = U'u_last
cpdef void zalGram(
    const f32[:, ::1] UP,
    const f32[:, ::1] VP,
    const f32[:, ::1] UQ,
    const f32[:, ::1] VQ,
    Py_ssize_t n,
    Py_ssize_t last,
    f64[:, ::1] A,
    f64[::1] b,
) noexcept nogil:
    cdef:
        Py_ssize_t a, k, n_q = UQ.shape[1]
        const f32* up = NULL
        const f32* vp = NULL
        const f32* uq = NULL
        const f32* vq = NULL
    if n <= 0 or n > 3 or last < 0 or last >= n or A.shape[0] < n or A.shape[1] < n or b.shape[0] < n:
        return
    if (
        UP is not None
        and VP is not None
        and UP.shape[0] >= n
        and VP.shape[0] >= n
        and UP.shape[1] == VP.shape[1]
        and UP.shape[1] > 0
    ):
        up = &UP[0, 0]
        vp = &VP[0, 0]
    if UQ.shape[0] >= n and VQ.shape[0] >= n and UQ.shape[1] == VQ.shape[1] and n_q > 0:
        uq = &UQ[0, 0]
        vq = &VQ[0, 0]
    for a in range(n):
        b[a] = 0.0
        for k in range(n):
            A[a, k] = 0.0
    if up != NULL and vp != NULL:
        _zalGramAccum(up, vp, UP.shape[1], n, last, A, b)
    if uq != NULL and vq != NULL:
        _zalGramAccum(uq, vq, n_q, n, last, A, b)


### Extrapolate and simplex-project one window of P on a thread-private stack
cdef inline void _zalApplyPWindow(
    const f64* p1,
    f64* pout,
    const f32* vp,
    const f64* coeff,
    Py_ssize_t off,
    Py_ssize_t C,
    Py_ssize_t K,
    Py_ssize_t n,
    Py_ssize_t n_p,
) noexcept nogil:
    cdef:
        Py_ssize_t j, a, k
        f64 c0 = coeff[0] if n >= 1 else 0.0
        f64 c1 = coeff[1] if n >= 2 else 0.0
        f64 c2 = coeff[2] if n >= 3 else 0.0
        f64 d
        u8* act
        u8[256] stack_act
    if n == 1:
        for j in range(off, off + C * K):
            pout[j] = p1[j] + c0 * <f64>vp[j]
    elif n == 2:
        for j in range(off, off + C * K):
            pout[j] = p1[j] + c0 * <f64>vp[j] + c1 * <f64>vp[n_p + j]
    elif n == 3:
        for j in range(off, off + C * K):
            pout[j] = (
                p1[j] + c0 * <f64>vp[j] + c1 * <f64>vp[n_p + j] + c2 * <f64>vp[2 * n_p + j]
            )
    else:
        for j in range(off, off + C * K):
            d = 0.0
            for a in range(n):
                d += coeff[a] * <f64>vp[a * n_p + j]
            pout[j] = p1[j] + d
    if C <= 256:
        for k in range(K):
            hapla_project_simplex(&pout[off + k], C, K, PRO_MIN, &stack_act[0])
    else:
        act = <u8*>malloc(<size_t>C)
        if act != NULL:
            for k in range(K):
                hapla_project_simplex(&pout[off + k], C, K, PRO_MIN, act)
            free(act)
        else:
            for k in range(K):
                _simplex(&pout[off + k], C, K)


### Extrapolate P with ZAL coefficients and project every column onto the floored simplex
cpdef void zalApplyP(
    const f64[::1] P1,
    f64[::1] P_out,
    const f32[:, ::1] VP,
    const f64[::1] coeff,
    const u32[::1] k_vec,
    const u32[::1] c_vec,
    Py_ssize_t K,
) noexcept nogil:
    cdef:
        Py_ssize_t W = k_vec.shape[0], n = coeff.shape[0], n_p = P1.shape[0]
        Py_ssize_t w, C
        const f64* p1
        f64* pout
        const f32* vp
        const f64* cp
    if (
        W == 0
        or n_p == 0
        or n == 0
        or K <= 0
        or P_out.shape[0] != n_p
        or VP.shape[0] < n
        or VP.shape[1] != n_p
        or c_vec.shape[0] < W
    ):
        return
    for w in range(W):
        C = k_vec[w]
        if <Py_ssize_t>c_vec[w] > n_p or (C > 0 and C > (n_p - <Py_ssize_t>c_vec[w]) // K):
            return
    p1 = &P1[0]
    pout = &P_out[0]
    vp = &VP[0, 0]
    cp = &coeff[0]
    for w in prange(W, schedule="guided"):
        C = k_vec[w]
        if C == 0:
            continue
        _zalApplyPWindow(p1, pout, vp, cp, c_vec[w], C, K, n, n_p)


### Extrapolate and simplex-project one Q row on a thread-private stack
cdef inline void _zalApplyQRow(
    const f64* q1,
    f64* qout,
    const f32* vq,
    const f64* coeff,
    Py_ssize_t i,
    Py_ssize_t K,
    Py_ssize_t n,
    Py_ssize_t n_q,
) noexcept nogil:
    cdef:
        Py_ssize_t k, j, a
        f64 c0 = coeff[0] if n >= 1 else 0.0
        f64 c1 = coeff[1] if n >= 2 else 0.0
        f64 c2 = coeff[2] if n >= 3 else 0.0
        f64 d
        u8* act
        u8[256] stack_act
    for k in range(K):
        j = i * K + k
        if n == 1:
            d = c0 * <f64>vq[j]
        elif n == 2:
            d = c0 * <f64>vq[j] + c1 * <f64>vq[n_q + j]
        elif n == 3:
            d = c0 * <f64>vq[j] + c1 * <f64>vq[n_q + j] + c2 * <f64>vq[2 * n_q + j]
        else:
            d = 0.0
            for a in range(n):
                d += coeff[a] * <f64>vq[a * n_q + j]
        qout[j] = q1[j] + d
    if K <= 256:
        hapla_project_simplex(&qout[i * K], K, 1, PRO_MIN, &stack_act[0])
    else:
        act = <u8*>malloc(<size_t>K)
        if act != NULL:
            hapla_project_simplex(&qout[i * K], K, 1, PRO_MIN, act)
            free(act)
        else:
            _simplex(&qout[i * K], K, 1)


### Extrapolate Q with ZAL coefficients and project every row onto the floored simplex
cpdef void zalApplyQ(
    const f64[:, ::1] Q1,
    f64[:, ::1] Q_out,
    const f32[:, ::1] VQ,
    const f64[::1] coeff,
    const u8[::1] y = None,
    const u32[::1] q_obs = None,
    const f64[::1] q_obs_w = None,
) noexcept nogil:
    cdef:
        Py_ssize_t N = Q1.shape[0], K = Q1.shape[1], n = coeff.shape[0], n_q = N * K
        Py_ssize_t i, k
        bint has_y = y is not None
        bint has_qo = q_obs is not None
        bint has_qow = q_obs_w is not None
        const f64* q1
        f64* qout
        const f32* vq
        const f64* cp
    if (
        N == 0
        or K == 0
        or n == 0
        or Q_out.shape[0] != N
        or Q_out.shape[1] != K
        or VQ.shape[0] < n
        or VQ.shape[1] < n_q
        or (has_y and y.shape[0] != N)
        or (has_qo and q_obs.shape[0] != N)
        or (has_qow and q_obs_w.shape[0] != N)
    ):
        return
    q1 = &Q1[0, 0]
    qout = &Q_out[0, 0]
    vq = &VQ[0, 0]
    cp = &coeff[0]
    for i in prange(N, schedule="guided"):
        if has_y and y[i] > 0:
            for k in range(K):
                Q_out[i, k] = 1.0 - (K - 1) * PRO_MIN if k == y[i] - 1 else PRO_MIN
            continue
        if (has_qo and q_obs[i] == 0) or (has_qow and q_obs_w[i] <= 0.0):
            for k in range(K):
                Q_out[i, k] = Q1[i, k]
            continue
        _zalApplyQRow(q1, qout, vq, cp, i, K, n, n_q)
