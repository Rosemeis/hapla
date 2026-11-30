# cython: language_level=3
# cython: boundscheck=False, wraparound=False, initializedcheck=False
# cython: cdivision=True
"""Direct products of validated cluster labels, without expanded dosage matrices."""

__author__ = "Jonas Meisner"

import numpy as np

cimport openmp as omp
from cpython.bytes cimport PyBytes_AS_STRING, PyBytes_FromStringAndSize
from cython.parallel cimport prange
from libc.stdint cimport int64_t, uint8_t, uint64_t
from libc.stdlib cimport free, malloc
from libc.string cimport memchr, memcpy, memset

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
    #if defined(__aarch64__) || defined(_M_ARM64)
    #include <arm_neon.h>
    #elif defined(__AVX2__)
    #include <immintrin.h>
    #elif defined(__SSE2__)
    #include <emmintrin.h>
    #endif

    #if defined(__GNUC__) || defined(__clang__)
    #define HAPLA_RESTRICT __restrict
    #else
    #define HAPLA_RESTRICT
    #endif

    static inline void hapla_left_complete_win(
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
        if (cw1 <= cw0) {
            if (scale2) memset(sw, 0, (size_t)L * sizeof(double));
            return;
        }
        double * HAPLA_RESTRICT Aw = A + cw0 * L;
        memset(Aw, 0, (size_t)(cw1 - cw0) * (size_t)L * sizeof(double));
        for (int64_t i = 0; i < N; ++i) {
            const double * HAPLA_RESTRICT qi = Q + i * L;
            uint8_t r = zw[2 * i];
            uint8_t s = zw[2 * i + 1];
            if (r == s) {
                double * HAPLA_RESTRICT ar = Aw + (int64_t)r * L;
                for (int64_t l = 0; l < L; ++l) {
                    ar[l] += 2.0 * qi[l];
                }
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
        if (!scale2) {
            for (int64_t k = cw0; k < cw1; ++k) {
                double pk = p[k];
                double ak = a[k];
                double * HAPLA_RESTRICT akp = A + k * L;
                for (int64_t l = 0; l < L; ++l) {
                    akp[l] = (akp[l] - pk * (2.0 * sums[l])) * ak;
                }
            }
        } else {
            memset(sw, 0, (size_t)L * sizeof(double));
            for (int64_t k = cw0; k < cw1; ++k) {
                double pk = p[k];
                double ak = a[k];
                double * HAPLA_RESTRICT akp = A + k * L;
                for (int64_t l = 0; l < L; ++l) {
                    double v = ((akp[l] - pk * (2.0 * sums[l])) * ak) * ak;
                    akp[l] = v;
                    sw[l] += pk * v;
                }
            }
        }
    }

    static inline void hapla_left_incomplete_win(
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
        if (cw1 <= cw0) {
            if (scale2) memset(sw, 0, (size_t)L * sizeof(double));
            return;
        }
        memset(A + cw0 * L, 0, (size_t)(cw1 - cw0) * (size_t)L * sizeof(double));
        if (obs_w == 0) {
            if (scale2) memset(sw, 0, (size_t)L * sizeof(double));
            return;
        }
        for (int64_t l = 0; l < L; ++l) {
            work[l] = 2.0 * sums[l];
        }
        for (int64_t i = 0; i < N; ++i) {
            const double * HAPLA_RESTRICT qi = Q + i * L;
            uint8_t r = zw[2 * i];
            uint8_t s = zw[2 * i + 1];
            if (r != 255 && s != 255) {
                if (r == s) {
                    double * HAPLA_RESTRICT ar = A + (cw0 + r) * L;
                    for (int64_t l = 0; l < L; ++l) ar[l] += 2.0 * qi[l];
                } else {
                    double * HAPLA_RESTRICT ar = A + (cw0 + r) * L;
                    double * HAPLA_RESTRICT as_ = A + (cw0 + s) * L;
                    for (int64_t l = 0; l < L; ++l) {
                        double v = qi[l];
                        ar[l] += v;
                        as_[l] += v;
                    }
                }
            } else {
                if (r == 255) {
                    for (int64_t l = 0; l < L; ++l) work[l] -= qi[l];
                } else {
                    double * HAPLA_RESTRICT ar = A + (cw0 + r) * L;
                    for (int64_t l = 0; l < L; ++l) ar[l] += qi[l];
                }
                if (s == 255) {
                    for (int64_t l = 0; l < L; ++l) work[l] -= qi[l];
                } else {
                    double * HAPLA_RESTRICT as_ = A + (cw0 + s) * L;
                    for (int64_t l = 0; l < L; ++l) as_[l] += qi[l];
                }
            }
        }
        if (!scale2) {
            for (int64_t k = cw0; k < cw1; ++k) {
                double pk = p[k];
                double ak = a[k];
                double * HAPLA_RESTRICT akp = A + k * L;
                for (int64_t l = 0; l < L; ++l) {
                    akp[l] = (akp[l] - pk * work[l]) * ak;
                }
            }
        } else {
            memset(sw, 0, (size_t)L * sizeof(double));
            for (int64_t k = cw0; k < cw1; ++k) {
                double pk = p[k];
                double ak = a[k];
                double * HAPLA_RESTRICT akp = A + k * L;
                for (int64_t l = 0; l < L; ++l) {
                    double v = ((akp[l] - pk * work[l]) * ak) * ak;
                    akp[l] = v;
                    sw[l] += pk * v;
                }
            }
        }
    }

    static inline void hapla_right_tile(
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
        int64_t w = 0;
        if (obs == NULL) {
            while (w < W) {
                if (
                    w + 3 < W
                    && c[w + 1] > c[w] && c[w + 2] > c[w + 1]
                    && c[w + 3] > c[w + 2] && c[w + 4] > c[w + 3]
                ) {
                    int64_t c0 = c[w], c1 = c[w + 1], c2 = c[w + 2], c3 = c[w + 3];
                    const uint8_t * HAPLA_RESTRICT z0 = Z + (w + 0) * H;
                    const uint8_t * HAPLA_RESTRICT z1 = Z + (w + 1) * H;
                    const uint8_t * HAPLA_RESTRICT z2 = Z + (w + 2) * H;
                    const uint8_t * HAPLA_RESTRICT z3 = Z + (w + 3) * H;
                    for (int64_t i = i0; i < i1; ++i) {
                        int64_t h = 2 * i;
                        const double *a0 = A + (c0 + z0[h]) * L, *b0 = A + (c0 + z0[h + 1]) * L;
                        const double *a1 = A + (c1 + z1[h]) * L, *b1 = A + (c1 + z1[h + 1]) * L;
                        const double *a2 = A + (c2 + z2[h]) * L, *b2 = A + (c2 + z2[h + 1]) * L;
                        const double *a3 = A + (c3 + z3[h]) * L, *b3 = A + (c3 + z3[h + 1]) * L;
                        double * HAPLA_RESTRICT qi = Q + i * L;
                        for (int64_t l = 0; l < L; ++l) {
                            qi[l] += (a0[l] + b0[l]) + (a1[l] + b1[l])
                                + (a2[l] + b2[l]) + (a3[l] + b3[l]);
                        }
                    }
                    w += 4;
                    continue;
                }
                int64_t cw = c[w];
                if (c[w + 1] > cw) {
                    const uint8_t * HAPLA_RESTRICT zw = Z + w * H;
                    for (int64_t i = i0; i < i1; ++i) {
                        int64_t r = cw + zw[2 * i];
                        int64_t s = cw + zw[2 * i + 1];
                        double * HAPLA_RESTRICT qi = Q + i * L;
                        if (r == s) {
                            const double * HAPLA_RESTRICT ar = A + r * L;
                            for (int64_t l = 0; l < L; ++l) {
                                qi[l] += 2.0 * ar[l];
                            }
                        } else {
                            const double * HAPLA_RESTRICT ar = A + r * L;
                            const double * HAPLA_RESTRICT as_ = A + s * L;
                            for (int64_t l = 0; l < L; ++l) {
                                qi[l] += ar[l] + as_[l];
                            }
                        }
                    }
                }
                ++w;
            }
            return;
        }
        for (; w < W; ++w) {
            int64_t cw = c[w];
            if (c[w + 1] <= cw) continue;
            const uint8_t * HAPLA_RESTRICT zw = Z + w * H;
            if (obs[w] == twoN) {
                for (int64_t i = i0; i < i1; ++i) {
                    int64_t r = cw + zw[2 * i];
                    int64_t s = cw + zw[2 * i + 1];
                    double * HAPLA_RESTRICT qi = Q + i * L;
                    if (r == s) {
                        const double * HAPLA_RESTRICT ar = A + r * L;
                        for (int64_t l = 0; l < L; ++l) {
                            qi[l] += 2.0 * ar[l];
                        }
                    } else {
                        const double * HAPLA_RESTRICT ar = A + r * L;
                        const double * HAPLA_RESTRICT as_ = A + s * L;
                        for (int64_t l = 0; l < L; ++l) {
                            qi[l] += ar[l] + as_[l];
                        }
                    }
                }
            } else {
                const double * HAPLA_RESTRICT mw = mean + w * L;
                for (int64_t i = i0; i < i1; ++i) {
                    uint8_t r = zw[2 * i];
                    uint8_t s = zw[2 * i + 1];
                    double * HAPLA_RESTRICT qi = Q + i * L;
                    const double *ar = (r != 255) ? (A + (cw + r) * L) : mw;
                    const double *as_ = (s != 255) ? (A + (cw + s) * L) : mw;
                    for (int64_t l = 0; l < L; ++l) {
                        qi[l] += ar[l] + as_[l];
                    }
                }
            }
        }
    }

    #if defined(__AVX2__)
    static inline uint32_t hapla_hsum_epu8_avx2(__m256i v) {
        __m256i sad = _mm256_sad_epu8(v, _mm256_setzero_si256());
        __m128i lo = _mm256_castsi256_si128(sad);
        __m128i hi = _mm256_extracti128_si256(sad, 1);
        __m128i sum = _mm_add_epi64(lo, hi);
        __m128i shuf = _mm_unpackhi_epi64(sum, sum);
        return (uint32_t)_mm_cvtsi128_si32(_mm_add_epi64(sum, shuf));
    }
    #elif defined(__SSE2__)
    static inline uint32_t hapla_hsum_epu8_sse2(__m128i v) {
        __m128i sad = _mm_sad_epu8(v, _mm_setzero_si128());
        __m128i hi = _mm_unpackhi_epi64(sad, sad);
        return (uint32_t)_mm_cvtsi128_si32(_mm_add_epi64(sad, hi));
    }
    #endif

    // Accumulate exact integer IBS for row pair (i0, i1) or single row i0 over B <= 512 windows
    static inline void hapla_ibs_complete_rows(
        const uint8_t * HAPLA_RESTRICT H,
        int64_t B,
        double * HAPLA_RESTRICT G,
        int64_t i0,
        int64_t i1
    ) {
        const int64_t stride = 2 * B;
        const uint8_t * HAPLA_RESTRICT r0 = H + i0 * stride;
        const uint8_t * HAPLA_RESTRICT s0 = r0 + B;
        double * HAPLA_RESTRICT G0 = G + i0 * (i0 + 1) / 2;

        if (i1 >= 0) {
            const uint8_t * HAPLA_RESTRICT r1 = H + i1 * stride;
            const uint8_t * HAPLA_RESTRICT s1 = r1 + B;
            double * HAPLA_RESTRICT G1 = G + i1 * (i1 + 1) / 2;
            int64_t j = 0;

            #if defined(__aarch64__) || defined(_M_ARM64)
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
            #elif defined(__AVX2__)
            const int64_t Bv = B & ~((int64_t)31);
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
            #elif defined(__SSE2__)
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
                #if defined(__aarch64__) || defined(_M_ARM64)
                const int64_t Bv = B & ~((int64_t)15);
                uint8x16_t c00 = vdupq_n_u8(0);
                for (; w < Bv; w += 16) {
                    uint8x16_t vr0 = vld1q_u8(r0 + w), vs0 = vld1q_u8(s0 + w);
                    uint8x16_t va = vld1q_u8(a0 + w), vb = vld1q_u8(b0 + w);
                    c00 = vsubq_u8(c00, vceqq_u8(vr0, va)); c00 = vsubq_u8(c00, vceqq_u8(vr0, vb));
                    c00 = vsubq_u8(c00, vceqq_u8(vs0, va)); c00 = vsubq_u8(c00, vceqq_u8(vs0, vb));
                }
                s00 = vaddlvq_u8(c00);
                #elif defined(__AVX2__)
                const int64_t Bv = B & ~((int64_t)31);
                __m256i c00 = _mm256_setzero_si256();
                for (; w < Bv; w += 32) {
                    __m256i vr0 = _mm256_loadu_si256((const __m256i *)(r0 + w));
                    __m256i vs0 = _mm256_loadu_si256((const __m256i *)(s0 + w));
                    __m256i va = _mm256_loadu_si256((const __m256i *)(a0 + w));
                    __m256i vb = _mm256_loadu_si256((const __m256i *)(b0 + w));
                    c00 = _mm256_sub_epi8(c00, _mm256_cmpeq_epi8(vr0, va));
                    c00 = _mm256_sub_epi8(c00, _mm256_cmpeq_epi8(vr0, vb));
                    c00 = _mm256_sub_epi8(c00, _mm256_cmpeq_epi8(vs0, va));
                    c00 = _mm256_sub_epi8(c00, _mm256_cmpeq_epi8(vs0, vb));
                }
                s00 = hapla_hsum_epu8_avx2(c00);
                #elif defined(__SSE2__)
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
        int64_t i
    ) {
        const int64_t stride = 2 * B;
        const uint8_t * HAPLA_RESTRICT r0 = H + i * stride;
        const uint8_t * HAPLA_RESTRICT s0 = r0 + B;
        const double * HAPLA_RESTRICT ni = nf + i * B;
        const double * HAPLA_RESTRICT mi = mf + i * B;
        double * HAPLA_RESTRICT Gi = G + i * (i + 1) / 2;

        #if defined(__aarch64__) || defined(_M_ARM64)
        const uint8x16_t v255 = vdupq_n_u8(255);
        const int64_t Bv = B & ~((int64_t)15);
        #elif defined(__AVX2__)
        const __m256i v255 = _mm256_set1_epi8((char)255);
        const int64_t Bv = B & ~((int64_t)31);
        #elif defined(__SSE2__)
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
            #if defined(__aarch64__) || defined(_M_ARM64)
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
            #elif defined(__AVX2__)
            __m256i acc = _mm256_setzero_si256();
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
            ibs = hapla_hsum_epu8_avx2(acc);
            #elif defined(__SSE2__)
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
            double corr = 0.0;
            for (int64_t k = 0; k < B; ++k) {
                corr += ni[k] * qj[k] - mi[k] * nj[k];
            }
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
        int e = (int)floor(log10(v));
        double scaled = hapla_scale10(v, 9 - e);

        if (scaled < 1e9) {
            e--;
            scaled = hapla_scale10(v, 9 - e);
        } else if (scaled >= 1e10) {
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
        uint64_t tmp = m;
        for (int i = 9; i >= 0; --i) {
            uint64_t q = tmp / 10;
            dig[i] = (char)('0' + (tmp - q * 10));
            tmp = q;
        }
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
            *p++ = (char)('0' + ae / 10);
            *p++ = (char)('0' + ae % 10);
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

    static inline int hapla_parse_double(
        const char * HAPLA_RESTRICT s,
        const char * HAPLA_RESTRICT end,
        double *out_val
    ) {
        if (s >= end) return -1;
        const char *p = s;
        int neg = 0;
        if (*p == '-') { neg = 1; p++; }
        else if (*p == '+') { p++; }
        if (p >= end) return -1;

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
            while (p < end && (*p == ' ' || *p == '\t' || *p == '\r')) p++;
            if (p >= end || *p == '#') break;
            cols++;
            while (p < end && *p != ' ' && *p != '\t' && *p != '\r' && *p != '#') p++;
        }
        return cols;
    }

    static inline int hapla_parse_row(
        const char * HAPLA_RESTRICT s,
        const char * HAPLA_RESTRICT end,
        double * HAPLA_RESTRICT dst,
        int64_t cols
    ) {
        const char *p = s;
        int64_t c = 0;
        while (p < end) {
            while (p < end && (*p == ' ' || *p == '\t' || *p == '\r')) p++;
            if (p >= end || *p == '#') break;
            const char *tok = p;
            while (p < end && *p != ' ' && *p != '\t' && *p != '\r' && *p != '#') p++;
            if (c >= cols) return -1;
            if (hapla_parse_double(tok, p, dst + c) != 0) return -1;
            c++;
        }
        return (c == cols) ? 0 : -1;
    }
    """
    void hapla_left_complete_win(
        const u8* zw, i64 cw0, i64 cw1, const f64* p, const f64* a,
        const f64* Q, const f64* sums, f64* A, f64* sw,
        i64 N, i64 L, int scale2,
    ) noexcept nogil
    void hapla_left_incomplete_win(
        const u8* zw, i64 cw0, i64 cw1, i64 obs_w, const f64* p, const f64* a,
        const f64* Q, const f64* sums, f64* A, f64* work, f64* sw,
        i64 N, i64 L, int scale2,
    ) noexcept nogil
    void hapla_right_tile(
        const u8* Z, i64 W, i64 H, const i64* c, const f64* A, f64* Q,
        const i64* obs, const f64* mean, i64 i0, i64 i1, i64 N, i64 L,
    ) noexcept nogil
    void hapla_ibs_complete_rows(
        const u8* H, i64 B, f64* G, i64 i0, i64 i1,
    ) noexcept nogil
    void hapla_ibs_incomplete_row(
        const u8* H, const f64* nf, const f64* mf, const f64* qf,
        i64 B, f64* G, i64 i,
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
cdef void _variation(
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
            full += 1
            if r == s:
                hom[r] += 1
            else:
                het[r] += 1
                het[s] += 1
        elif r != 255 or s != 255:
            partial += 1
            one[r if r != 255 else s] += 1
    for k in range(K):
        q, x = p[k], 1 - 2 * p[k]
        out[k] = (
            4 * hom[k] * (1 - q) * (1 - q)
            + het[k] * x * x
            + 4 * (full - hom[k] - het[k]) * q * q
            + one[k] * (1 - q) * (1 - q)
            + (partial - one[k]) * q * q
        )


### Measure dosage variation independently for each window
cpdef void variation(const u8[:, ::1] Z, const i64[::1] c, const f64[::1] p, f64[::1] out):
    cdef Py_ssize_t W = Z.shape[0], N = Z.shape[1] // 2, w
    if Z.shape[1] % 2 or N < 1 or c.shape[0] != W + 1 or c[0] != 0 or c[W] != p.shape[0]:
        raise ValueError("Invalid dosage variation dimensions")
    if out.shape[0] != p.shape[0]:
        raise ValueError("Invalid dosage variation output dimensions")
    for w in range(W):
        if not 0 <= c[w + 1] - c[w] <= 255:
            raise ValueError("Population structure requires 0..255 clusters per window")
    for w in prange(W, nogil=True, schedule="static"):
        if c[w + 1] > c[w]:
            _variation(&Z[w, 0], &p[c[w]], &out[c[w]], N, c[w + 1] - c[w])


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
        Py_ssize_t w, l
        int nt, s2 = 1 if scale2 else 0, tid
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
        if c[w + 1] < c[w]:
            raise ValueError("Cluster offsets must be nondecreasing")
    if W == 0 or N == 0 or L == 0 or c[W] == 0:
        return
    nt = max(1, min(<int>W, omp.omp_get_max_threads()))
    if obs is not None:
        work = np.empty((nt, L))
        work_ptr = &work[0, 0]
        obs_ptr = &obs[0]
    if s2:
        shift_w = np.empty((W, L))
        shift_ptr = &shift_w[0, 0]

    for w in prange(W, nogil=True, schedule="dynamic", chunksize=4, num_threads=nt):
        if obs_ptr == NULL or obs_ptr[w] == 2 * N:
            hapla_left_complete_win(
                &Z[w, 0], c[w], c[w + 1], &p[0], &a[0], &Q[0, 0], &sums[0], &A[0, 0],
                shift_ptr + w * L if s2 else NULL, N, L, s2,
            )
        else:
            tid = omp.omp_get_thread_num()
            hapla_left_incomplete_win(
                &Z[w, 0], c[w], c[w + 1], obs_ptr[w], &p[0], &a[0], &Q[0, 0],
                &sums[0], &A[0, 0], work_ptr + tid * L,
                shift_ptr + w * L if s2 else NULL, N, L, s2,
            )

    if s2:
        with nogil:
            for w in range(W):
                for l in range(L):
                    shift[l] += 2.0 * shift_ptr[w * L + l]


### Add D' A in 32-sample L1 tiles with 4-window fusion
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
        if c[w + 1] < c[w]:
            raise ValueError("Cluster offsets must be nondecreasing")
    if W == 0 or N == 0 or L == 0 or c[W] == 0:
        return
    if obs is not None:
        mean = np.zeros((W, L))
        obs_ptr = &obs[0]
        mean_ptr = &mean[0, 0]
        for w in prange(W, nogil=True, schedule="static"):
            if obs_ptr[w] < 2 * N:
                for k in range(c[w], c[w + 1]):
                    for l in range(L):
                        mean_ptr[w * L + l] += p[k] * A[k, l]

    ntiles = (N + 31) // 32
    for b in prange(ntiles, nogil=True, schedule="dynamic", chunksize=2):
        i0 = b * 32
        i1 = min(N, i0 + 32)
        hapla_right_tile(
            &Z[0, 0], W, H, &c[0], &A[0, 0], &Q[0, 0], obs_ptr, mean_ptr, i0, i1, N, L,
        )


### Center and scale the packed GRM without allocating a square matrix
cpdef f64 normalizeGram(f64[::1] G, f64 den, Py_ssize_t N, bint center):
    cdef:
        Py_ssize_t i, j, off, size
        f64 inv, val, total, trace = 0.0, mean = 0.0, scale = 1.0
        f64[::1] u
    if N < 1 or den <= 0.0:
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
    if trace <= 0:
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
        Py_ssize_t w, k, i, j, t, t0, t1, B, nb, off, Wc = 0, Wi = 0, Bmax, Binc, pairs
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
        M = np.empty(N, dtype=np.float64)
        with nogil:
            for t in range(Wc):
                P2 += p2[comp_w[t]]
        for i in prange(N, nogil=True, schedule="static", num_threads=threads):
            s_m = 0.0
            for t in range(Wc):
                w = comp_w[t]
                k = c[w]
                s_m = s_m + p[k + Z[w, 2 * i]] + p[k + Z[w, 2 * i + 1]]
            M[i] = s_m

        # Keep scratch <= 32 MiB and B <= 512 so uint8 lane accumulators never overflow
        Bmax = min(
            <Py_ssize_t>512,
            max(<Py_ssize_t>64, (<Py_ssize_t>(32 * 1024 * 1024) // (2 * N)) & ~31),
        )
        Hbuf = np.empty(N * 2 * min(Wc, Bmax), dtype=np.uint8)
        t0 = 0
        while t0 < Wc:
            t1 = min(Wc, t0 + Bmax)
            B = t1 - t0
            for i in prange(N, nogil=True, schedule="static", num_threads=threads):
                dst_r = &Hbuf[i * 2 * B]
                dst_s = dst_r + B
                for t in range(B):
                    w = comp_w[t0 + t]
                    dst_r[t] = Z[w, 2 * i]
                    dst_s[t] = Z[w, 2 * i + 1]
            pairs = (N + 1) // 2
            for nb in prange(
                pairs, nogil=True, schedule="dynamic", chunksize=8, num_threads=threads
            ):
                i = 2 * nb
                hapla_ibs_complete_rows(&Hbuf[0], B, &G[0], i, i + 1 if i + 1 < N else -1)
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
                    r = Z[w, 2 * i]
                    s = Z[w, 2 * i + 1]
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
            for i in prange(N, nogil=True, schedule="dynamic", chunksize=8, num_threads=threads):
                hapla_ibs_incomplete_row(&Hbuf[0], &nf[0], &mf[0], &qf[0], B, &G[0], i)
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
        i64* lbeg = NULL
        i64* lend = NULL
        i64* nbeg = NULL
        i64* nend = NULL
        f64[:, ::1] out

    if n == 0:
        return np.empty((0, 0), dtype=np.float64) if ndmin == 2 else np.empty(0, dtype=np.float64)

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

                # Skip blank and comment-only lines
                while start < end and (
                    data[start] == 32 or data[start] == 9 or data[start] == 13
                ):
                    start += 1
                if start >= end or data[start] == 35:
                    continue
                if nrows == cap:
                    cap *= 2
                    nbeg = <i64*>malloc(<size_t>cap * sizeof(i64))
                    nend = <i64*>malloc(<size_t>cap * sizeof(i64))
                    if nbeg == NULL or nend == NULL:
                        free(nbeg)
                        free(nend)
                        err = -2
                        break
                    memcpy(nbeg, lbeg, <size_t>nrows * sizeof(i64))
                    memcpy(nend, lend, <size_t>nrows * sizeof(i64))
                    free(lbeg)
                    free(lend)
                    lbeg = nbeg
                    lend = nend
                lbeg[nrows] = start
                lend[nrows] = end
                nrows += 1
        if err == -2:
            raise MemoryError("Cannot grow line table")
        if nrows == 0:
            return (
                np.empty((0, 0), dtype=np.float64) if ndmin == 2 else np.empty(0, dtype=np.float64)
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
        if ndmin == 1 and (nrows == 1 or cols == 1):
            return arr.reshape(-1)
        return arr
    finally:
        free(lbeg)
        free(lend)
