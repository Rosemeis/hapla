# cython: language_level=3
# cython: boundscheck=False, wraparound=False, initializedcheck=False
# cython: cdivision=True
"""Linear-time ancestry HMMs, bounded scratch, and independent haplotype fits."""

__author__ = "Jonas Meisner"

import numpy as np

cimport openmp as omp
from cython.parallel cimport prange, threadid
from libc.math cimport INFINITY, exp, expm1, fabs, isfinite, log, log1p
from libc.stdint cimport int64_t, uint8_t
from libc.stdio cimport FILE, fclose, fdopen, fwrite
from libc.string cimport memset
from posix.unistd cimport close, dup

from hapla._simd cimport hapla_has_avx2_fma, hapla_has_avx512, hapla_omp_barrier, hapla_simd_caps

ctypedef uint8_t u8
ctypedef int64_t i64
ctypedef double f64
ctypedef float f32

cdef extern from *:
    """
    #include <math.h>
    #include <stdint.h>
    #include <stddef.h>
    #include <stdio.h>
    #include <string.h>
    #ifdef _OPENMP
    #include <omp.h>
    #endif

    #if HAPLA_AVX2_FMA
    HAPLA_TARGET_AVX2_FMA_INL
    static inline double hapla_hsum256_pd(__m256d v) {
        __m128d lo = _mm256_castpd256_pd128(v);
        __m128d hi = _mm256_extractf128_pd(v, 1);
        __m128d s = _mm_add_pd(lo, hi);
        __m128d sh = _mm_unpackhi_pd(s, s);
        return _mm_cvtsd_f64(_mm_add_sd(s, sh));
    }

    HAPLA_TARGET_AVX2_FMA_INL
    static inline __m256i hapla_tail_mask256(int k_rem) {
        static const int64_t masks[5][4] = {
            { 0,  0,  0,  0},
            {-1,  0,  0,  0},
            {-1, -1,  0,  0},
            {-1, -1, -1,  0},
            {-1, -1, -1, -1}
        };
        return _mm256_loadu_si256((const __m256i *)masks[k_rem]);
    }
    #endif

    #if HAPLA_AVX512
    HAPLA_TARGET_AVX512_INL
    static inline double hapla_hsum512_pd(__m512d v) {
        __m256d lo = _mm512_castpd512_pd256(v);
        __m256d hi = _mm512_extractf64x4_pd(v, 1);
        __m256d s4 = _mm256_add_pd(lo, hi);
        __m128d lo2 = _mm256_castpd256_pd128(s4);
        __m128d hi2 = _mm256_extractf128_pd(s4, 1);
        __m128d s2 = _mm_add_pd(lo2, hi2);
        return _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
    }
    #endif

    static const char HAPLA_DIGITS2[201] =
        "0001020304050607080910111213141516171819"
        "2021222324252627282930313233343536373839"
        "4041424344454647484950515253545556575859"
        "6061626364656667686970717273747576777879"
        "8081828384858687888990919293949596979899";

    // Cache-blocked 2D byte transpose for tile [w0, w1) x [h0, h1) (portable + SSE2/NEON 16x16)
    #if HAPLA_SSE2
    static inline void hapla_transpose_16x16_sse2(
        const uint8_t *HAPLA_RESTRICT src, int64_t src_stride,
        uint8_t *HAPLA_RESTRICT dst, int64_t dst_stride
    ) {
        __m128i r[16], t[16], u[16], v[16];
        for (int i = 0; i < 16; i++)
            r[i] = _mm_loadu_si128((const __m128i *)(src + i * src_stride));
        for (int g = 0; g < 8; g++) {
            t[2 * g]     = _mm_unpacklo_epi8(r[2 * g], r[2 * g + 1]);
            t[2 * g + 1] = _mm_unpackhi_epi8(r[2 * g], r[2 * g + 1]);
        }
        for (int g = 0; g < 4; g++) {
            u[4 * g]     = _mm_unpacklo_epi16(t[4 * g],     t[4 * g + 2]);
            u[4 * g + 1] = _mm_unpackhi_epi16(t[4 * g],     t[4 * g + 2]);
            u[4 * g + 2] = _mm_unpacklo_epi16(t[4 * g + 1], t[4 * g + 3]);
            u[4 * g + 3] = _mm_unpackhi_epi16(t[4 * g + 1], t[4 * g + 3]);
        }
        for (int g = 0; g < 2; g++) {
            for (int q = 0; q < 4; q++) {
                v[8 * g + 2 * q]     = _mm_unpacklo_epi32(u[8 * g + q], u[8 * g + 4 + q]);
                v[8 * g + 2 * q + 1] = _mm_unpackhi_epi32(u[8 * g + q], u[8 * g + 4 + q]);
            }
        }
        for (int p = 0; p < 8; p++) {
            _mm_storeu_si128((__m128i *)(dst + (2 * p)     * dst_stride),
                _mm_unpacklo_epi64(v[p], v[8 + p]));
            _mm_storeu_si128((__m128i *)(dst + (2 * p + 1) * dst_stride),
                _mm_unpackhi_epi64(v[p], v[8 + p]));
        }
    }
    #elif HAPLA_NEON
    static inline void hapla_transpose_16x16_neon(
        const uint8_t *HAPLA_RESTRICT src, int64_t src_stride,
        uint8_t *HAPLA_RESTRICT dst, int64_t dst_stride
    ) {
        uint8x16_t r[16], t[16];
        uint16x8_t u[16];
        uint32x4_t v[16];
        for (int i = 0; i < 16; i++) r[i] = vld1q_u8(src + i * src_stride);
        for (int g = 0; g < 8; g++) {
            t[2 * g]     = vzip1q_u8(r[2 * g], r[2 * g + 1]);
            t[2 * g + 1] = vzip2q_u8(r[2 * g], r[2 * g + 1]);
        }
        for (int g = 0; g < 4; g++) {
            uint16x8_t t0 = vreinterpretq_u16_u8(t[4 * g]);
            uint16x8_t t1 = vreinterpretq_u16_u8(t[4 * g + 1]);
            uint16x8_t t2 = vreinterpretq_u16_u8(t[4 * g + 2]);
            uint16x8_t t3 = vreinterpretq_u16_u8(t[4 * g + 3]);
            u[4 * g]     = vzip1q_u16(t0, t2);
            u[4 * g + 1] = vzip2q_u16(t0, t2);
            u[4 * g + 2] = vzip1q_u16(t1, t3);
            u[4 * g + 3] = vzip2q_u16(t1, t3);
        }
        for (int g = 0; g < 2; g++) {
            for (int q = 0; q < 4; q++) {
                uint32x4_t a = vreinterpretq_u32_u16(u[8 * g + q]);
                uint32x4_t b = vreinterpretq_u32_u16(u[8 * g + 4 + q]);
                v[8 * g + 2 * q]     = vzip1q_u32(a, b);
                v[8 * g + 2 * q + 1] = vzip2q_u32(a, b);
            }
        }
        for (int p = 0; p < 8; p++) {
            uint64x2_t a = vreinterpretq_u64_u32(v[p]);
            uint64x2_t b = vreinterpretq_u64_u32(v[8 + p]);
            vst1q_u8(dst + (2 * p)     * dst_stride, vreinterpretq_u8_u64(vzip1q_u64(a, b)));
            vst1q_u8(dst + (2 * p + 1) * dst_stride, vreinterpretq_u8_u64(vzip2q_u64(a, b)));
        }
    }
    #endif

    static inline void hapla_transpose_u8_tile(
        const uint8_t *HAPLA_RESTRICT Z,
        int64_t W,
        int64_t N_cols,
        int64_t w0,
        int64_t w1,
        int64_t h0,
        int64_t h1,
        uint8_t *HAPLA_RESTRICT out,
        int64_t out_row0
    ) {
        const int64_t nh = h1 - h0;
        int64_t w = w0;
        #if HAPLA_SSE2
        if (nh == 16) {
            for (; w + 16 <= w1; w += 16) {
                hapla_transpose_16x16_sse2(
                    Z + w * N_cols + h0, N_cols, out + out_row0 * W + w, W);
            }
        }
        #elif HAPLA_NEON
        if (nh == 16) {
            for (; w + 16 <= w1; w += 16) {
                hapla_transpose_16x16_neon(
                    Z + w * N_cols + h0, N_cols, out + out_row0 * W + w, W);
            }
        }
        #endif
        uint8_t tile[16][32];
        for (; w < w1; w += 32) {
            int64_t nw = w1 - w;
            if (nw > 32) nw = 32;
            for (int64_t dw = 0; dw < nw; dw++) {
                const uint8_t *src = Z + (w + dw) * N_cols + h0;
                for (int64_t dh = 0; dh < nh; dh++) tile[dh][dw] = src[dh];
            }
            for (int64_t dh = 0; dh < nh; dh++)
                memcpy(out + (out_row0 + dh) * W + w, tile[dh], (size_t)nw);
        }
    }

    static inline double hapla_log_add(double a, double b) {
        if (a == -INFINITY) return b;
        if (b == -INFINITY) return a;
        if (a < b) {
            double t = a;
            a = b;
            b = t;
        }
        return a + log1p(exp(b - a));
    }

    // Full-precision polynomial -expm1(-a) and log1p(-x) for small a, x <= 0.02
    static inline double hapla_small_s(double a) {
        return a * (1.0 - a * (0.5 - a * (
            (1.0 / 6.0) - a * ((1.0 / 24.0) - a * ((1.0 / 120.0) - a * (
                (1.0 / 720.0) - a / 5040.0
            )))
        )));
    }

    static inline double hapla_small_log1m(double x) {
        return -x * (1.0 + x * (0.5 + x * (
            (1.0 / 3.0) + x * (0.25 + x * (0.2 + x * (
                (1.0 / 6.0) + x * ((1.0 / 7.0) + x * (0.125 + x / 9.0))
            )))
        )));
    }

    // Probability-space forward/backward fallback (lsq < -160; constant alpha or variable steps)
    static double hapla_fb_prob_dispatch(
        const double *HAPLA_RESTRICT S,
        double shift_sum,
        double *HAPLA_RESTRICT scale,
        double *HAPLA_RESTRICT F,
        const double *HAPLA_RESTRICT q,
        double *HAPLA_RESTRICT G_out,
        double *HAPLA_RESTRICT count,
        uint8_t *HAPLA_RESTRICT D_out,
        double *HAPLA_RESTRICT P_out,
        const uint8_t *HAPLA_RESTRICT act,
        int64_t W,
        int64_t K,
        double e_const,
        double s_const,
        const double *HAPLA_RESTRICT step_e,
        const double *HAPLA_RESTRICT step_s
    ) {
        int var_mode = (step_e != NULL);
        double ql[256], f[256];
        for (int64_t k = 0; k < K; k++) ql[k] = q[k];
        double norm = 0.0;
        for (int64_t k = 0; k < K; k++) {
            double fk = S[k] * ql[k];
            if (var_mode && S[k] > 0.0 && fk < 1e-200) return -INFINITY;
            f[k] = fk;
            norm += fk;
        }
        if (var_mode ? !(norm >= 1e-140) : !(norm > 0.0)) return -INFINITY;
        double ll = 0.0, prod = norm;
        if (prod < 1e-100 || prod > 1e100) { ll += log(prod); prod = 1.0; }
        double inv = 1.0 / norm;
        for (int64_t k = 0; k < K; k++) f[k] *= inv;
        if (G_out == NULL && D_out == NULL) {
            for (int64_t w = 1; w < W; w++) {
                const double *HAPLA_RESTRICT sw = S + w * K;
                double e = var_mode ? step_e[w] : e_const;
                double s = var_mode ? step_s[w] : s_const;
                norm = 0.0;
                for (int64_t k = 0; k < K; k++) {
                    double u = e * f[k] + s * ql[k];
                    double fk = sw[k] * u;
                    if (var_mode && u > 0.0 && sw[k] > 0.0 && fk < 1e-200) return -INFINITY;
                    f[k] = fk;
                    norm += fk;
                }
                if (var_mode ? !(norm >= 1e-140) : !(norm > 0.0)) return -INFINITY;
                prod *= norm;
                if (prod < 1e-100 || prod > 1e100) { ll += log(prod); prod = 1.0; }
                inv = 1.0 / norm;
                for (int64_t k = 0; k < K; k++) f[k] *= inv;
            }
            return shift_sum + (ll + log(prod));
        }
        scale[0] = inv;
        for (int64_t k = 0; k < K; k++) F[k] = f[k];
        for (int64_t w = 1; w < W; w++) {
            const double *HAPLA_RESTRICT sw = S + w * K;
            double *HAPLA_RESTRICT fw = F + w * K;
            double e = var_mode ? step_e[w] : e_const;
            double s = var_mode ? step_s[w] : s_const;
            norm = 0.0;
            for (int64_t k = 0; k < K; k++) {
                double u = e * f[k] + s * ql[k];
                double fk = sw[k] * u;
                if (var_mode && u > 0.0 && sw[k] > 0.0 && fk < 1e-200) return -INFINITY;
                f[k] = fk;
                norm += fk;
            }
            if (var_mode ? !(norm >= 1e-140) : !(norm > 0.0)) return -INFINITY;
            prod *= norm;
            if (prod < 1e-100 || prod > 1e100) { ll += log(prod); prod = 1.0; }
            inv = 1.0 / norm;
            scale[w] = inv;
            for (int64_t k = 0; k < K; k++) { f[k] *= inv; fw[k] = f[k]; }
        }
        ll = shift_sum + (ll + log(prod));
        double b[256], v[256], qv[256], c_acc[256];
        for (int64_t k = 0; k < K; k++) { b[k] = 1.0; c_acc[k] = 0.0; }
        if (D_out != NULL) {
            for (int64_t w = W - 1; w >= 1; w--) {
                const double *HAPLA_RESTRICT fw = F + w * K;
                const double *HAPLA_RESTRICT sw = S + w * K;
                double best = fw[0] * b[0];
                int64_t dst = 0;
                double v0 = sw[0] * b[0];
                v[0] = v0;
                double total = ql[0] * v0;
                for (int64_t k = 1; k < K; k++) {
                    double val = fw[k] * b[k];
                    if (val > best) { best = val; dst = k; }
                    double vk = sw[k] * b[k];
                    v[k] = vk;
                    total += ql[k] * vk;
                }
                if (var_mode && !isfinite(total)) return -INFINITY;
                D_out[w] = act != NULL ? act[dst] : (uint8_t)dst;
                if (P_out != NULL) P_out[w] = best;
                double e = var_mode ? step_e[w] : e_const;
                double s = var_mode ? step_s[w] : s_const;
                inv = scale[w];
                double e_inv = e * inv, st_inv = (s * total) * inv;
                for (int64_t k = 0; k < K; k++) {
                    double bk = e_inv * v[k] + st_inv;
                    if (var_mode && !(bk <= 1e140)) return -INFINITY;
                    b[k] = bk;
                }
            }
            double best = F[0] * b[0];
            int64_t dst = 0;
            for (int64_t k = 1; k < K; k++) {
                double val = F[k] * b[k];
                if (val > best) { best = val; dst = k; }
            }
            D_out[0] = act != NULL ? act[dst] : (uint8_t)dst;
            if (P_out != NULL) P_out[0] = best;
            return ll;
        }
        for (int64_t w = W - 1; w >= 1; w--) {
            const double *HAPLA_RESTRICT fw = F + w * K;
            const double *HAPLA_RESTRICT sw = S + w * K;
            double *HAPLA_RESTRICT go = G_out + w * K;
            double total = 0.0;
            for (int64_t k = 0; k < K; k++) {
                go[k] = fw[k] * b[k];
                double vk = sw[k] * b[k], qvk = ql[k] * vk;
                v[k] = vk; qv[k] = qvk; total += qvk;
            }
            if (var_mode && !isfinite(total)) return -INFINITY;
            double e = var_mode ? step_e[w] : e_const;
            double s = var_mode ? step_s[w] : s_const;
            inv = scale[w];
            double e_inv = e * inv, st_inv = (s * total) * inv;
            if (count != NULL) {
                double s_inv = s * inv;
                for (int64_t k = 0; k < K; k++) {
                    c_acc[k] += s_inv * qv[k];
                    double bk = e_inv * v[k] + st_inv;
                    if (var_mode && !(bk <= 1e140)) return -INFINITY;
                    b[k] = bk;
                }
            } else {
                for (int64_t k = 0; k < K; k++) {
                    double bk = e_inv * v[k] + st_inv;
                    if (var_mode && !(bk <= 1e140)) return -INFINITY;
                    b[k] = bk;
                }
            }
        }
        for (int64_t k = 0; k < K; k++) {
            double val = F[k] * b[k];
            G_out[k] = val;
            if (count != NULL) count[k] += c_acc[k] + val;
        }
        return ll;
    }

    // Portable single-rate Viterbi (constant alpha or variable distance steps)
    static int hapla_viterbi_base(
        int var_mode,
        const double *HAPLA_RESTRICT E, const uint8_t *HAPLA_RESTRICT z,
        const double *HAPLA_RESTRICT table, const int64_t *HAPLA_RESTRICT c,
        const uint8_t *HAPLA_RESTRICT use, int64_t beg,
        const double *HAPLA_RESTRICT q, uint8_t *HAPLA_RESTRICT D_out,
        uint8_t *HAPLA_RESTRICT prev, int64_t W, int64_t K,
        double alpha, const double *HAPLA_RESTRICT step_a,
        const double *HAPLA_RESTRICT step_ls
    ) {
        double v[256], diag0[256], off0[256], lq[256], omq[256];
        double neg_a0 = var_mode ? 0.0 : -alpha;
        double ls0 = var_mode ? 0.0 : log(-expm1(neg_a0));
        double norm = -INFINITY;
        const double *e0 = NULL;
        if (E != NULL) {
            e0 = E;
        } else if (use[beg] && z[beg] != 255) {
            if (z[beg] >= c[beg + 1] - c[beg]) return -1;
            e0 = table + (c[beg] + z[beg]) * K;
        }
        for (int64_t k = 0; k < K; k++) {
            double lqk = q[k] > 0.0 ? log(q[k]) : -INFINITY;
            lq[k] = lqk; omq[k] = 1.0 - q[k];
            double ek = e0 != NULL ? e0[k] : 0.0;
            if (ek != ek || ek == INFINITY) return -1;
            double v0 = ek + lqk;
            if (!var_mode) {
                double ok = q[k] > 0.0 ? ls0 + lqk : -INFINITY;
                off0[k] = ok;
                diag0[k] = hapla_log_add(neg_a0, ok);
            } else {
                off0[k] = 0.0; diag0[k] = 0.0;
            }
            v[k] = v0;
            if (v0 > norm) norm = v0;
        }
        if (norm == -INFINITY) return -1;
        if (norm < -1e4 || norm > 1e4) {
            for (int64_t k = 0; k < K; k++) v[k] -= norm;
        }
        for (int64_t w = 1; w < W; w++) {
            int64_t first = 0;
            double best = v[0];
            for (int64_t k = 1; k < K; k++) {
                if (v[k] > best) { best = v[k]; first = k; }
            }
            double aw = var_mode ? step_a[w] : 0.0;
            double lsw = var_mode ? step_ls[w] : 0.0;
            double sw = 0.0;
            int fast_step = 0;
            if (var_mode) {
                if (aw <= 0.02) { sw = hapla_small_s(aw); fast_step = 1; }
                else { sw = aw <= 0.5 ? -expm1(-aw) : -1.0; }
            }
            const double *ew = NULL;
            if (E != NULL) {
                ew = E + w * K;
            } else {
                int64_t a = beg + w;
                if (use[a] && z[a] != 255) {
                    if (z[a] >= c[a + 1] - c[a]) return -1;
                    ew = table + (c[a] + z[a]) * K;
                }
            }
            uint8_t *pw = prev + w * K;
            norm = -INFINITY;
            for (int64_t k = 0; k < K; k++) {
                double ek = ew != NULL ? ew[k] : 0.0;
                if (ek != ek || ek == INFINITY) return -1;
                double ok, dk;
                if (!var_mode) {
                    ok = off0[k]; dk = diag0[k];
                } else {
                    double lqk = lq[k], rk = omq[k];
                    ok = lqk > -INFINITY ? lsw + lqk : -INFINITY;
                    dk = fast_step ? hapla_small_log1m(sw * rk)
                        : (sw >= 0.0 ? log1p(-sw * rk) : hapla_log_add(-aw, ok));
                }
                double jump = best + ok, stay = v[k] + dk;
                int64_t dst = k;
                if (jump > stay || (jump == stay && first < k)) { stay = jump; dst = first; }
                pw[k] = (uint8_t)dst;
                double uk = stay + ek;
                v[k] = uk;
                if (uk > norm) norm = uk;
            }
            if (norm == -INFINITY) return -1;
            if ((w & 63) == 0 || norm < -1e4 || norm > 1e4) {
                for (int64_t k = 0; k < K; k++) v[k] -= norm;
            }
        }
        int64_t dst = 0;
        double best = v[0];
        for (int64_t k = 1; k < K; k++) {
            if (v[k] > best) { best = v[k]; dst = k; }
        }
        if (best == -INFINITY) return -1;
        uint8_t cur = (uint8_t)dst;
        for (int64_t w = W - 1; w >= 0; w--) {
            D_out[w] = cur;
            if (w > 0) cur = prev[w * K + cur];
        }
        return 0;
    }

    #if HAPLA_AVX2_FMA
    // K-vectorized branchless AVX2+FMA single-rate Viterbi with compact bitmask traceback (2 <= K <= 16)
    #define HAPLA_DEFINE_VITERBI_AVX2(NV)                                                   \
    HAPLA_TARGET_AVX2_FMA                                                                   \
    static int hapla_viterbi_avx2_v##NV(                                                    \
        int var_mode,                                                                       \
        const double *HAPLA_RESTRICT E, const uint8_t *HAPLA_RESTRICT z,                    \
        const double *HAPLA_RESTRICT table, const int64_t *HAPLA_RESTRICT c,                \
        const uint8_t *HAPLA_RESTRICT use, int64_t beg,                                     \
        const double *HAPLA_RESTRICT q, uint8_t *HAPLA_RESTRICT D_out,                      \
        uint8_t *HAPLA_RESTRICT prev, int64_t W, int64_t K,                                 \
        double alpha, const double *HAPLA_RESTRICT step_a,                                  \
        const double *HAPLA_RESTRICT step_ls                                                \
    ) {                                                                                     \
        const int64_t K4 = (NV - 1) * 4;                                                    \
        const int k_rem = (int)(K - K4);                                                    \
        const int rec_bytes = (NV <= 2) ? 2 : 4;                                            \
        double lq_p[4 * NV], omq_p[4 * NV], off_p[4 * NV], diag_p[4 * NV], e_p[4 * NV];     \
        double neg_a0 = var_mode ? 0.0 : -alpha;                                            \
        double ls0 = var_mode ? 0.0 : log(-expm1(neg_a0));                                  \
        const double *e0 = NULL;                                                            \
        if (E != NULL) {                                                                    \
            e0 = E;                                                                         \
        } else if (use[beg] && z[beg] != 255) {                                             \
            if (z[beg] >= c[beg + 1] - c[beg]) return -1;                                   \
            e0 = table + (c[beg] + z[beg]) * K;                                             \
        }                                                                                   \
        for (int64_t k = 0; k < 4 * NV; k++) {                                              \
            if (k < K) {                                                                    \
                double lqk = q[k] > 0.0 ? log(q[k]) : -INFINITY;                            \
                lq_p[k] = lqk; omq_p[k] = 1.0 - q[k];                                       \
                double ek = e0 != NULL ? e0[k] : 0.0;                                       \
                if (ek != ek || ek == INFINITY) return -1;                                  \
                e_p[k] = ek;                                                                \
                if (!var_mode) {                                                            \
                    double ok = q[k] > 0.0 ? ls0 + lqk : -INFINITY;                         \
                    off_p[k] = ok;                                                          \
                    diag_p[k] = hapla_log_add(neg_a0, ok);                                  \
                } else {                                                                    \
                    off_p[k] = -INFINITY; diag_p[k] = -INFINITY;                            \
                }                                                                           \
            } else {                                                                        \
                lq_p[k] = -INFINITY; omq_p[k] = 0.0; e_p[k] = -INFINITY;                    \
                off_p[k] = -INFINITY; diag_p[k] = -INFINITY;                                \
            }                                                                               \
        }                                                                                   \
        __m256d vlq[NV], vomq[NV], vv[NV], voff[NV], vdiag[NV], vk_idx[NV];                 \
        for (int v = 0; v < NV; v++) {                                                      \
            vlq[v] = _mm256_loadu_pd(lq_p + 4 * v);                                         \
            vomq[v] = _mm256_loadu_pd(omq_p + 4 * v);                                       \
            vk_idx[v] = _mm256_set_pd(                                                      \
                (double)(4 * v + 3), (double)(4 * v + 2),                                   \
                (double)(4 * v + 1), (double)(4 * v));                                      \
            vv[v] = _mm256_add_pd(_mm256_loadu_pd(e_p + 4 * v), vlq[v]);                    \
            voff[v] = _mm256_loadu_pd(off_p + 4 * v);                                       \
            vdiag[v] = _mm256_loadu_pd(diag_p + 4 * v);                                     \
        }                                                                                   \
        double best;                                                                        \
        int first;                                                                          \
        {                                                                                   \
            __m256d vm = vv[0];                                                             \
            for (int v = 1; v < NV; v++) vm = _mm256_max_pd(vm, vv[v]);                     \
            __m128d lo = _mm256_castpd256_pd128(vm);                                        \
            __m128d hi = _mm256_extractf128_pd(vm, 1);                                      \
            __m128d m2 = _mm_max_pd(lo, hi);                                                \
            best = _mm_cvtsd_f64(_mm_max_sd(m2, _mm_unpackhi_pd(m2, m2)));                  \
            if (!(best > -INFINITY) || best == INFINITY) return -1;                         \
            __m256d vb0 = _mm256_set1_pd(best);                                             \
            unsigned eq = 0;                                                                \
            for (int v = 0; v < NV; v++)                                                    \
                eq |= (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(vv[v], vb0, _CMP_EQ_OQ))   \
                    << (4 * v);                                                             \
            if (!eq) return -1;                                                             \
            first = __builtin_ctz(eq);                                                      \
            if (best < -1e4 || best > 1e4) {                                                \
                for (int v = 0; v < NV; v++) vv[v] = _mm256_sub_pd(vv[v], vb0);             \
                best = 0.0;                                                                 \
            }                                                                               \
        }                                                                                   \
        const __m256d v_zero = _mm256_setzero_pd();                                         \
        const __m256d v_ninf = _mm256_set1_pd(-INFINITY);                                   \
        const __m256d v_pinf = _mm256_set1_pd(INFINITY);                                    \
        const __m256i v_tmask = hapla_tail_mask256(k_rem);                                  \
        const __m256d v_tmask_pd = _mm256_castsi256_pd(v_tmask);                            \
        const __m256d v_zero_tail = _mm256_blendv_pd(v_ninf, v_zero, v_tmask_pd);           \
        const __m256d v_c1 = _mm256_set1_pd(1.0), v_c2 = _mm256_set1_pd(0.5);               \
        const __m256d v_c3 = _mm256_set1_pd(1.0 / 3.0), v_c4 = _mm256_set1_pd(0.25);        \
        const __m256d v_c5 = _mm256_set1_pd(0.2), v_c6 = _mm256_set1_pd(1.0 / 6.0);         \
        const __m256d v_c7 = _mm256_set1_pd(1.0 / 7.0), v_c8 = _mm256_set1_pd(0.125);       \
        const __m256d v_c9 = _mm256_set1_pd(1.0 / 9.0);                                     \
        for (int64_t w = 1; w < W; w++) {                                                   \
            const double *ew = NULL;                                                        \
            if (E != NULL) {                                                                \
                ew = E + w * K;                                                             \
            } else {                                                                        \
                int64_t a = beg + w;                                                        \
                if (w + 4 < W) {                                                            \
                    int64_t ap = a + 4;                                                     \
                    if (use[ap] && z[ap] != 255) {                                          \
                        int64_t cp = c[ap];                                                 \
                        if ((int64_t)z[ap] < c[ap + 1] - cp)                                \
                            _mm_prefetch((const char *)(table + (cp + (int64_t)z[ap]) * K), \
                                _MM_HINT_T0);                                               \
                    }                                                                       \
                }                                                                           \
                if (use[a] && z[a] != 255) {                                                \
                    if (z[a] >= c[a + 1] - c[a]) return -1;                                 \
                    ew = table + (c[a] + z[a]) * K;                                         \
                }                                                                           \
            }                                                                               \
            __m256d ve[NV];                                                                 \
            if (ew != NULL) {                                                               \
                __m256d vbad = v_zero;                                                      \
                for (int v = 0; v < NV - 1; v++) {                                          \
                    ve[v] = _mm256_loadu_pd(ew + 4 * v);                                    \
                    vbad = _mm256_or_pd(vbad, _mm256_cmp_pd(ve[v], v_pinf, _CMP_NLT_UQ));   \
                }                                                                           \
                if (k_rem == 4) {                                                           \
                    ve[NV - 1] = _mm256_loadu_pd(ew + K4);                                  \
                } else {                                                                    \
                    ve[NV - 1] = _mm256_blendv_pd(                                          \
                        v_ninf, _mm256_maskload_pd(ew + K4, v_tmask), v_tmask_pd);          \
                }                                                                           \
                vbad = _mm256_or_pd(vbad, _mm256_cmp_pd(ve[NV - 1], v_pinf, _CMP_NLT_UQ));  \
                if (_mm256_movemask_pd(vbad)) return -1;                                    \
            } else {                                                                        \
                for (int v = 0; v < NV - 1; v++) ve[v] = v_zero;                            \
                ve[NV - 1] = (k_rem == 4) ? v_zero : v_zero_tail;                           \
            }                                                                               \
            const __m256d vbest = _mm256_set1_pd(best);                                     \
            const int f_prev = first;                                                       \
            const __m256d vfirst = _mm256_set1_pd((double)f_prev);                          \
            double aw = 0.0, lsw = 0.0, sw = 0.0;                                           \
            if (var_mode) {                                                                 \
                aw = step_a[w]; lsw = step_ls[w];                                           \
                sw = aw <= 0.02 ? hapla_small_s(aw) : (aw <= 0.5 ? -expm1(-aw) : -1.0);     \
            }                                                                               \
            unsigned jmask = 0;                                                             \
            __m256d vm = v_ninf;                                                            \
            for (int v = 0; v < NV; v++) {                                                  \
                __m256d vok, vdk;                                                           \
                if (!var_mode) {                                                            \
                    vok = voff[v];                                                          \
                    vdk = vdiag[v];                                                         \
                } else if (aw <= 0.02) {                                                    \
                    vok = _mm256_add_pd(_mm256_set1_pd(lsw), vlq[v]);                       \
                    __m256d vx = _mm256_mul_pd(_mm256_set1_pd(sw), vomq[v]);                \
                    __m256d vp = _mm256_fmadd_pd(vx, v_c9, v_c8);                           \
                    vp = _mm256_fmadd_pd(vx, vp, v_c7);                                     \
                    vp = _mm256_fmadd_pd(vx, vp, v_c6);                                     \
                    vp = _mm256_fmadd_pd(vx, vp, v_c5);                                     \
                    vp = _mm256_fmadd_pd(vx, vp, v_c4);                                     \
                    vp = _mm256_fmadd_pd(vx, vp, v_c3);                                     \
                    vp = _mm256_fmadd_pd(vx, vp, v_c2);                                     \
                    vp = _mm256_fmadd_pd(vx, vp, v_c1);                                     \
                    vdk = _mm256_sub_pd(v_zero, _mm256_mul_pd(vx, vp));                     \
                } else {                                                                    \
                    vok = _mm256_add_pd(_mm256_set1_pd(lsw), vlq[v]);                       \
                    double dk_t[4];                                                         \
                    for (int r = 0; r < 4; r++) {                                           \
                        int64_t k = 4 * v + r;                                              \
                        if (k < K) {                                                        \
                            double ok_k = lq_p[k] > -INFINITY ? lsw + lq_p[k] : -INFINITY;  \
                            dk_t[r] = sw >= 0.0 ? log1p(-sw * omq_p[k])                     \
                                : hapla_log_add(-aw, ok_k);                                 \
                        } else {                                                            \
                            dk_t[r] = -INFINITY;                                            \
                        }                                                                   \
                    }                                                                       \
                    vdk = _mm256_loadu_pd(dk_t);                                            \
                }                                                                           \
                __m256d vjump = _mm256_add_pd(vbest, vok);                                  \
                __m256d vstay = _mm256_add_pd(vv[v], vdk);                                  \
                __m256d vgt = _mm256_cmp_pd(vjump, vstay, _CMP_GT_OQ);                      \
                __m256d veq = _mm256_cmp_pd(vjump, vstay, _CMP_EQ_OQ);                      \
                __m256d vflt = _mm256_cmp_pd(vfirst, vk_idx[v], _CMP_LT_OQ);                \
                __m256d vuse = _mm256_or_pd(vgt, _mm256_and_pd(veq, vflt));                 \
                jmask |= (unsigned)_mm256_movemask_pd(vuse) << (4 * v);                     \
                __m256d vuk = _mm256_add_pd(_mm256_blendv_pd(vstay, vjump, vuse), ve[v]);   \
                vv[v] = vuk;                                                                \
                vm = _mm256_max_pd(vm, vuk);                                                \
            }                                                                               \
            uint8_t *pw = prev + w * rec_bytes;                                             \
            if (rec_bytes == 2) {                                                           \
                uint16_t rec = (uint16_t)((uint8_t)f_prev) | ((uint16_t)jmask << 8);        \
                memcpy(pw, &rec, 2);                                                        \
            } else {                                                                        \
                uint32_t rec = (uint32_t)((uint8_t)f_prev) | ((uint32_t)jmask << 16);       \
                memcpy(pw, &rec, 4);                                                        \
            }                                                                               \
            __m128d lo = _mm256_castpd256_pd128(vm);                                        \
            __m128d hi = _mm256_extractf128_pd(vm, 1);                                      \
            __m128d m2 = _mm_max_pd(lo, hi);                                                \
            best = _mm_cvtsd_f64(_mm_max_sd(m2, _mm_unpackhi_pd(m2, m2)));                  \
            if (!(best > -INFINITY) || best == INFINITY) return -1;                         \
            __m256d vb = _mm256_set1_pd(best);                                              \
            unsigned eq = 0;                                                                \
            for (int v = 0; v < NV; v++)                                                    \
                eq |= (unsigned)_mm256_movemask_pd(                                         \
                    _mm256_cmp_pd(vv[v], vb, _CMP_EQ_OQ)) << (4 * v);                       \
            if (!eq) return -1;                                                             \
            first = __builtin_ctz(eq);                                                      \
            if ((w & 63) == 0 || best < -1e4 || best > 1e4) {                               \
                for (int v = 0; v < NV; v++) vv[v] = _mm256_sub_pd(vv[v], vb);              \
                best = 0.0;                                                                 \
            }                                                                               \
        }                                                                                   \
        uint8_t cur = (uint8_t)first;                                                       \
        for (int64_t w = W - 1; w >= 0; w--) {                                              \
            D_out[w] = cur;                                                                 \
            if (w > 0) {                                                                    \
                const uint8_t *pw = prev + w * rec_bytes;                                   \
                if (rec_bytes == 2) {                                                       \
                    uint16_t rec; memcpy(&rec, pw, 2);                                      \
                    if (((rec >> 8) >> cur) & 1U) cur = (uint8_t)(rec & 0xFFU);             \
                } else {                                                                    \
                    uint32_t rec; memcpy(&rec, pw, 4);                                      \
                    if (((rec >> 16) >> cur) & 1U) cur = (uint8_t)(rec & 0xFFU);            \
                }                                                                           \
            }                                                                               \
        }                                                                                   \
        return 0;                                                                           \
    }
    HAPLA_DEFINE_VITERBI_AVX2(1)
    HAPLA_DEFINE_VITERBI_AVX2(2)
    HAPLA_DEFINE_VITERBI_AVX2(3)
    HAPLA_DEFINE_VITERBI_AVX2(4)

    // Diploid-paired AVX2+FMA variable-step Viterbi sharing transition math across both haplotypes (2 <= K <= 8)
    #define HAPLA_VP_FIND_MAX(NV, VV, BEST, FIRST, NORM_COND) do {                          \
        __m256d _vm = (VV)[0];                                                              \
        for (int _v = 1; _v < (NV); _v++) _vm = _mm256_max_pd(_vm, (VV)[_v]);               \
        __m128d _m2 = _mm_max_pd(_mm256_castpd256_pd128(_vm),                               \
            _mm256_extractf128_pd(_vm, 1));                                                 \
        (BEST) = _mm_cvtsd_f64(_mm_max_sd(_m2, _mm_unpackhi_pd(_m2, _m2)));                 \
        if (!((BEST) > -INFINITY) || (BEST) == INFINITY) return -1;                         \
        __m256d _vb = _mm256_set1_pd(BEST);                                                 \
        unsigned _eq = 0;                                                                   \
        for (int _v = 0; _v < (NV); _v++)                                                   \
            _eq |= (unsigned)_mm256_movemask_pd(                                            \
                _mm256_cmp_pd((VV)[_v], _vb, _CMP_EQ_OQ)) << (4 * _v);                      \
        if (!_eq) return -1;                                                                \
        (FIRST) = __builtin_ctz(_eq);                                                       \
        if (NORM_COND) {                                                                    \
            for (int _v = 0; _v < (NV); _v++) (VV)[_v] = _mm256_sub_pd((VV)[_v], _vb);      \
            (BEST) = 0.0;                                                                   \
        }                                                                                   \
    } while (0)

    #define HAPLA_VP_LOAD_E(NV, EW, VE) do {                                                \
        if ((EW) != NULL) {                                                                 \
            __m256d _vb = v_zero;                                                           \
            for (int _v = 0; _v < (NV) - 1; _v++) {                                         \
                (VE)[_v] = _mm256_loadu_pd((EW) + 4 * _v);                                  \
                _vb = _mm256_or_pd(_vb, _mm256_cmp_pd((VE)[_v], v_pinf, _CMP_NLT_UQ));      \
            }                                                                               \
            (VE)[(NV) - 1] = (k_rem == 4) ? _mm256_loadu_pd((EW) + K4)                      \
                : _mm256_blendv_pd(v_ninf, _mm256_maskload_pd((EW) + K4, v_tmask), v_tmask_pd); \
            _vb = _mm256_or_pd(_vb, _mm256_cmp_pd((VE)[(NV) - 1], v_pinf, _CMP_NLT_UQ));    \
            if (_mm256_movemask_pd(_vb)) return -1;                                         \
        } else {                                                                            \
            for (int _v = 0; _v < (NV) - 1; _v++) (VE)[_v] = v_zero;                        \
            (VE)[(NV) - 1] = (k_rem == 4) ? v_zero : v_zero_tail;                           \
        }                                                                                   \
    } while (0)

    #define HAPLA_DEFINE_VITERBI_PAIR_AVX2(NV)                                              \
    HAPLA_TARGET_AVX2_FMA                                                                   \
    static int hapla_viterbi_pair_avx2_v##NV(                                               \
        const uint8_t *HAPLA_RESTRICT z0, const uint8_t *HAPLA_RESTRICT z1,                 \
        const double *HAPLA_RESTRICT table, const int64_t *HAPLA_RESTRICT c,                \
        const uint8_t *HAPLA_RESTRICT use, int64_t beg,                                     \
        const double *HAPLA_RESTRICT q,                                                     \
        uint8_t *HAPLA_RESTRICT D0, uint8_t *HAPLA_RESTRICT D1,                             \
        uint8_t *HAPLA_RESTRICT prev0, uint8_t *HAPLA_RESTRICT prev1,                       \
        int64_t W, int64_t K,                                                               \
        const double *HAPLA_RESTRICT step_a, const double *HAPLA_RESTRICT step_ls           \
    ) {                                                                                     \
        const int64_t K4 = (NV - 1) * 4;                                                    \
        const int k_rem = (int)(K - K4);                                                    \
        double lq_p[4 * NV], omq_p[4 * NV], e0_p[4 * NV], e1_p[4 * NV];                     \
        const double *ew0 = NULL, *ew1 = NULL;                                              \
        if (use[beg]) {                                                                     \
            int64_t kw = c[beg + 1] - c[beg];                                               \
            if (z0[beg] != 255) {                                                           \
                if (z0[beg] >= kw) return -1;                                               \
                ew0 = table + (c[beg] + z0[beg]) * K;                                       \
            }                                                                               \
            if (z1[beg] != 255) {                                                           \
                if (z1[beg] >= kw) return -1;                                               \
                ew1 = table + (c[beg] + z1[beg]) * K;                                       \
            }                                                                               \
        }                                                                                   \
        for (int64_t k = 0; k < 4 * NV; k++) {                                              \
            if (k < K) {                                                                    \
                lq_p[k] = q[k] > 0.0 ? log(q[k]) : -INFINITY;                               \
                omq_p[k] = 1.0 - q[k];                                                      \
                double x0 = ew0 != NULL ? ew0[k] : 0.0;                                     \
                double x1 = ew1 != NULL ? ew1[k] : 0.0;                                     \
                if (x0 != x0 || x0 == INFINITY || x1 != x1 || x1 == INFINITY) return -1;    \
                e0_p[k] = x0; e1_p[k] = x1;                                                 \
            } else {                                                                        \
                lq_p[k] = -INFINITY; omq_p[k] = 0.0; e0_p[k] = -INFINITY; e1_p[k] = -INFINITY; \
            }                                                                               \
        }                                                                                   \
        __m256d vlq[NV], vomq[NV], vv0[NV], vv1[NV], vk_idx[NV];                            \
        for (int v = 0; v < NV; v++) {                                                      \
            vlq[v] = _mm256_loadu_pd(lq_p + 4 * v);                                         \
            vomq[v] = _mm256_loadu_pd(omq_p + 4 * v);                                       \
            vk_idx[v] = _mm256_set_pd(                                                      \
                (double)(4 * v + 3), (double)(4 * v + 2),                                   \
                (double)(4 * v + 1), (double)(4 * v));                                      \
            vv0[v] = _mm256_add_pd(_mm256_loadu_pd(e0_p + 4 * v), vlq[v]);                  \
            vv1[v] = _mm256_add_pd(_mm256_loadu_pd(e1_p + 4 * v), vlq[v]);                  \
        }                                                                                   \
        double best0, best1;                                                                \
        int first0, first1;                                                                 \
        HAPLA_VP_FIND_MAX(NV, vv0, best0, first0, best0 < -1e4 || best0 > 1e4);             \
        HAPLA_VP_FIND_MAX(NV, vv1, best1, first1, best1 < -1e4 || best1 > 1e4);             \
        const __m256d v_zero = _mm256_setzero_pd();                                         \
        const __m256d v_ninf = _mm256_set1_pd(-INFINITY);                                   \
        const __m256d v_pinf = _mm256_set1_pd(INFINITY);                                    \
        const __m256i v_tmask = hapla_tail_mask256(k_rem);                                  \
        const __m256d v_tmask_pd = _mm256_castsi256_pd(v_tmask);                            \
        const __m256d v_zero_tail = _mm256_blendv_pd(v_ninf, v_zero, v_tmask_pd);           \
        const __m256d v_c1 = _mm256_set1_pd(1.0), v_c2 = _mm256_set1_pd(0.5);               \
        const __m256d v_c3 = _mm256_set1_pd(1.0 / 3.0), v_c4 = _mm256_set1_pd(0.25);        \
        const __m256d v_c5 = _mm256_set1_pd(0.2), v_c6 = _mm256_set1_pd(1.0 / 6.0);         \
        const __m256d v_c7 = _mm256_set1_pd(1.0 / 7.0), v_c8 = _mm256_set1_pd(0.125);       \
        const __m256d v_c9 = _mm256_set1_pd(1.0 / 9.0);                                     \
        for (int64_t w = 1; w < W; w++) {                                                   \
            int64_t a = beg + w;                                                            \
            if (w + 4 < W && use[a + 4]) {                                                  \
                int64_t cp = c[a + 4], kwp = c[a + 5] - cp;                                 \
                if (z0[a + 4] != 255 && (int64_t)z0[a + 4] < kwp)                           \
                    _mm_prefetch((const char *)(table + (cp + z0[a + 4]) * K), _MM_HINT_T0);\
                if (z1[a + 4] != 255 && (int64_t)z1[a + 4] < kwp)                           \
                    _mm_prefetch((const char *)(table + (cp + z1[a + 4]) * K), _MM_HINT_T0);\
            }                                                                               \
            ew0 = NULL; ew1 = NULL;                                                         \
            if (use[a]) {                                                                   \
                int64_t kw = c[a + 1] - c[a];                                               \
                if (z0[a] != 255) {                                                         \
                    if (z0[a] >= kw) return -1;                                             \
                    ew0 = table + (c[a] + z0[a]) * K;                                       \
                }                                                                           \
                if (z1[a] != 255) {                                                         \
                    if (z1[a] >= kw) return -1;                                             \
                    ew1 = table + (c[a] + z1[a]) * K;                                       \
                }                                                                           \
            }                                                                               \
            __m256d ve0[NV], ve1[NV];                                                       \
            HAPLA_VP_LOAD_E(NV, ew0, ve0);                                                  \
            HAPLA_VP_LOAD_E(NV, ew1, ve1);                                                  \
            double aw = step_a[w], lsw = step_ls[w];                                        \
            double sw = aw <= 0.02 ? hapla_small_s(aw) : (aw <= 0.5 ? -expm1(-aw) : -1.0);  \
            const __m256d vbest0 = _mm256_set1_pd(best0), vbest1 = _mm256_set1_pd(best1);   \
            const int fp0 = first0, fp1 = first1;                                           \
            const __m256d vf0 = _mm256_set1_pd((double)fp0);                                \
            const __m256d vf1 = _mm256_set1_pd((double)fp1);                                \
            unsigned jm0 = 0, jm1 = 0;                                                      \
            for (int v = 0; v < NV; v++) {                                                  \
                __m256d vok = _mm256_add_pd(_mm256_set1_pd(lsw), vlq[v]), vdk;              \
                if (aw <= 0.02) {                                                           \
                    __m256d vx = _mm256_mul_pd(_mm256_set1_pd(sw), vomq[v]);                \
                    __m256d vp = _mm256_fmadd_pd(vx, v_c9, v_c8);                           \
                    vp = _mm256_fmadd_pd(vx, vp, v_c7);                                     \
                    vp = _mm256_fmadd_pd(vx, vp, v_c6);                                     \
                    vp = _mm256_fmadd_pd(vx, vp, v_c5);                                     \
                    vp = _mm256_fmadd_pd(vx, vp, v_c4);                                     \
                    vp = _mm256_fmadd_pd(vx, vp, v_c3);                                     \
                    vp = _mm256_fmadd_pd(vx, vp, v_c2);                                     \
                    vp = _mm256_fmadd_pd(vx, vp, v_c1);                                     \
                    vdk = _mm256_sub_pd(v_zero, _mm256_mul_pd(vx, vp));                     \
                } else {                                                                    \
                    double dk_t[4];                                                         \
                    for (int r = 0; r < 4; r++) {                                           \
                        int64_t k = 4 * v + r;                                              \
                        if (k < K) {                                                        \
                            double ok_k = lq_p[k] > -INFINITY ? lsw + lq_p[k] : -INFINITY;  \
                            dk_t[r] = sw >= 0.0 ? log1p(-sw * omq_p[k])                     \
                                : hapla_log_add(-aw, ok_k);                                 \
                        } else dk_t[r] = -INFINITY;                                         \
                    }                                                                       \
                    vdk = _mm256_loadu_pd(dk_t);                                            \
                }                                                                           \
                __m256d vj0 = _mm256_add_pd(vbest0, vok), vs0 = _mm256_add_pd(vv0[v], vdk); \
                __m256d vu0 = _mm256_or_pd(_mm256_cmp_pd(vj0, vs0, _CMP_GT_OQ),             \
                    _mm256_and_pd(_mm256_cmp_pd(vj0, vs0, _CMP_EQ_OQ),                      \
                        _mm256_cmp_pd(vf0, vk_idx[v], _CMP_LT_OQ)));                        \
                jm0 |= (unsigned)_mm256_movemask_pd(vu0) << (4 * v);                        \
                vv0[v] = _mm256_add_pd(_mm256_blendv_pd(vs0, vj0, vu0), ve0[v]);            \
                __m256d vj1 = _mm256_add_pd(vbest1, vok), vs1 = _mm256_add_pd(vv1[v], vdk); \
                __m256d vu1 = _mm256_or_pd(_mm256_cmp_pd(vj1, vs1, _CMP_GT_OQ),             \
                    _mm256_and_pd(_mm256_cmp_pd(vj1, vs1, _CMP_EQ_OQ),                      \
                        _mm256_cmp_pd(vf1, vk_idx[v], _CMP_LT_OQ)));                        \
                jm1 |= (unsigned)_mm256_movemask_pd(vu1) << (4 * v);                        \
                vv1[v] = _mm256_add_pd(_mm256_blendv_pd(vs1, vj1, vu1), ve1[v]);            \
            }                                                                               \
            uint16_t rec0 = (uint16_t)((uint8_t)fp0) | ((uint16_t)jm0 << 8);                \
            uint16_t rec1 = (uint16_t)((uint8_t)fp1) | ((uint16_t)jm1 << 8);                \
            memcpy(prev0 + w * 2, &rec0, 2);                                                \
            memcpy(prev1 + w * 2, &rec1, 2);                                                \
            HAPLA_VP_FIND_MAX(NV, vv0, best0, first0, (w & 63) == 0 || best0 < -1e4 || best0 > 1e4); \
            HAPLA_VP_FIND_MAX(NV, vv1, best1, first1, (w & 63) == 0 || best1 < -1e4 || best1 > 1e4); \
        }                                                                                   \
        uint8_t cur0 = (uint8_t)first0, cur1 = (uint8_t)first1;                             \
        for (int64_t w = W - 1; w >= 0; w--) {                                              \
            D0[w] = cur0; D1[w] = cur1;                                                     \
            if (w > 0) {                                                                    \
                uint16_t r0, r1;                                                            \
                memcpy(&r0, prev0 + w * 2, 2); memcpy(&r1, prev1 + w * 2, 2);               \
                if (((r0 >> 8) >> cur0) & 1U) cur0 = (uint8_t)(r0 & 0xFFU);                 \
                if (((r1 >> 8) >> cur1) & 1U) cur1 = (uint8_t)(r1 & 0xFFU);                 \
            }                                                                               \
        }                                                                                   \
        return 0;                                                                           \
    }
    HAPLA_DEFINE_VITERBI_PAIR_AVX2(1)
    HAPLA_DEFINE_VITERBI_PAIR_AVX2(2)
    #endif

    #if HAPLA_NEON
    // K-vectorized branchless ARM64 NEON Viterbi with bitmask traceback (2 <= K <= 16)
    static inline unsigned hapla_neon_mask2(uint64x2_t m) {
        return (unsigned)((vgetq_lane_u64(m, 0) & 1ULL) | ((vgetq_lane_u64(m, 1) & 1ULL) << 1));
    }

    #define HAPLA_DEFINE_VITERBI_NEON(NV)                                                   \
    static int hapla_viterbi_neon_v##NV(                                                    \
        int var_mode,                                                                       \
        const double *HAPLA_RESTRICT E, const uint8_t *HAPLA_RESTRICT z,                    \
        const double *HAPLA_RESTRICT table, const int64_t *HAPLA_RESTRICT c,                \
        const uint8_t *HAPLA_RESTRICT use, int64_t beg,                                     \
        const double *HAPLA_RESTRICT q, uint8_t *HAPLA_RESTRICT D_out,                      \
        uint8_t *HAPLA_RESTRICT prev, int64_t W, int64_t K,                                 \
        double alpha, const double *HAPLA_RESTRICT step_a,                                  \
        const double *HAPLA_RESTRICT step_ls                                                \
    ) {                                                                                     \
        const int64_t K2 = (NV - 1) * 2;                                                    \
        const int k_rem = (int)(K - K2);                                                    \
        const int rec_bytes = (NV <= 4) ? 2 : 4;                                            \
        double lq_p[2 * NV], omq_p[2 * NV], off_p[2 * NV], diag_p[2 * NV], e_p[2 * NV];     \
        double neg_a0 = var_mode ? 0.0 : -alpha;                                            \
        double ls0 = var_mode ? 0.0 : log(-expm1(neg_a0));                                  \
        const double *e0 = NULL;                                                            \
        if (E != NULL) {                                                                    \
            e0 = E;                                                                         \
        } else if (use[beg] && z[beg] != 255) {                                             \
            if (z[beg] >= c[beg + 1] - c[beg]) return -1;                                   \
            e0 = table + (c[beg] + z[beg]) * K;                                             \
        }                                                                                   \
        for (int64_t k = 0; k < 2 * NV; k++) {                                              \
            if (k < K) {                                                                    \
                double lqk = q[k] > 0.0 ? log(q[k]) : -INFINITY;                            \
                lq_p[k] = lqk; omq_p[k] = 1.0 - q[k];                                       \
                double ek = e0 != NULL ? e0[k] : 0.0;                                       \
                if (ek != ek || ek == INFINITY) return -1;                                  \
                e_p[k] = ek;                                                                \
                if (!var_mode) {                                                            \
                    double ok = q[k] > 0.0 ? ls0 + lqk : -INFINITY;                         \
                    off_p[k] = ok;                                                          \
                    diag_p[k] = hapla_log_add(neg_a0, ok);                                  \
                } else {                                                                    \
                    off_p[k] = -INFINITY; diag_p[k] = -INFINITY;                            \
                }                                                                           \
            } else {                                                                        \
                lq_p[k] = -INFINITY; omq_p[k] = 0.0; e_p[k] = -INFINITY;                    \
                off_p[k] = -INFINITY; diag_p[k] = -INFINITY;                                \
            }                                                                               \
        }                                                                                   \
        float64x2_t vlq[NV], vomq[NV], vv[NV], voff[NV], vdiag[NV], vk_idx[NV];             \
        for (int v = 0; v < NV; v++) {                                                      \
            vlq[v] = vld1q_f64(lq_p + 2 * v);                                               \
            vomq[v] = vld1q_f64(omq_p + 2 * v);                                             \
            double idx_t[2] = {(double)(2 * v), (double)(2 * v + 1)};                       \
            vk_idx[v] = vld1q_f64(idx_t);                                                   \
            vv[v] = vaddq_f64(vld1q_f64(e_p + 2 * v), vlq[v]);                              \
            voff[v] = vld1q_f64(off_p + 2 * v);                                             \
            vdiag[v] = vld1q_f64(diag_p + 2 * v);                                           \
        }                                                                                   \
        double best;                                                                        \
        int first;                                                                          \
        {                                                                                   \
            float64x2_t vm = vv[0];                                                         \
            for (int v = 1; v < NV; v++) vm = vmaxq_f64(vm, vv[v]);                         \
            best = vmaxvq_f64(vm);                                                          \
            if (!(best > -INFINITY) || best == INFINITY) return -1;                         \
            float64x2_t vb0 = vdupq_n_f64(best);                                            \
            unsigned eq = 0;                                                                \
            for (int v = 0; v < NV; v++)                                                    \
                eq |= hapla_neon_mask2(vceqq_f64(vv[v], vb0)) << (2 * v);                   \
            if (!eq) return -1;                                                             \
            first = __builtin_ctz(eq);                                                      \
            if (best < -1e4 || best > 1e4) {                                                \
                for (int v = 0; v < NV; v++) vv[v] = vsubq_f64(vv[v], vb0);                 \
                best = 0.0;                                                                 \
            }                                                                               \
        }                                                                                   \
        const float64x2_t v_zero = vdupq_n_f64(0.0);                                        \
        const float64x2_t v_pinf = vdupq_n_f64(INFINITY);                                   \
        const double zt[2] = {0.0, -INFINITY};                                              \
        const float64x2_t v_ztail = vld1q_f64(zt);                                          \
        const float64x2_t v_c1 = vdupq_n_f64(1.0), v_c2 = vdupq_n_f64(0.5);                 \
        const float64x2_t v_c3 = vdupq_n_f64(1.0 / 3.0), v_c4 = vdupq_n_f64(0.25);          \
        const float64x2_t v_c5 = vdupq_n_f64(0.2), v_c6 = vdupq_n_f64(1.0 / 6.0);           \
        const float64x2_t v_c7 = vdupq_n_f64(1.0 / 7.0), v_c8 = vdupq_n_f64(0.125);         \
        const float64x2_t v_c9 = vdupq_n_f64(1.0 / 9.0);                                    \
        for (int64_t w = 1; w < W; w++) {                                                   \
            const double *ew = NULL;                                                        \
            if (E != NULL) {                                                                \
                ew = E + w * K;                                                             \
            } else {                                                                        \
                int64_t a = beg + w;                                                        \
                if (w + 4 < W && use[a + 4]) {                                              \
                    int64_t cp = c[a + 4];                                                  \
                    if (z[a + 4] != 255 && (int64_t)z[a + 4] < c[a + 5] - cp)               \
                        __builtin_prefetch(table + (cp + (int64_t)z[a + 4]) * K, 0, 3);     \
                }                                                                           \
                if (use[a] && z[a] != 255) {                                                \
                    if (z[a] >= c[a + 1] - c[a]) return -1;                                 \
                    ew = table + (c[a] + z[a]) * K;                                         \
                }                                                                           \
            }                                                                               \
            float64x2_t ve[NV];                                                             \
            if (ew != NULL) {                                                               \
                uint64x2_t vbad = vdupq_n_u64(0);                                           \
                for (int v = 0; v < NV - 1; v++) {                                          \
                    ve[v] = vld1q_f64(ew + 2 * v);                                          \
                    vbad = vorrq_u64(vbad, vreinterpretq_u64_u32(vmvnq_u32(                 \
                        vreinterpretq_u32_u64(vcltq_f64(ve[v], v_pinf)))));                 \
                }                                                                           \
                if (k_rem == 2) {                                                           \
                    ve[NV - 1] = vld1q_f64(ew + K2);                                        \
                } else {                                                                    \
                    ve[NV - 1] = vsetq_lane_f64(ew[K2], v_ztail, 0);                        \
                }                                                                           \
                vbad = vorrq_u64(vbad, vreinterpretq_u64_u32(vmvnq_u32(                     \
                    vreinterpretq_u32_u64(vcltq_f64(ve[NV - 1], v_pinf)))));                \
                if (vgetq_lane_u64(vbad, 0) | vgetq_lane_u64(vbad, 1)) return -1;           \
            } else {                                                                        \
                for (int v = 0; v < NV - 1; v++) ve[v] = v_zero;                            \
                ve[NV - 1] = (k_rem == 2) ? v_zero : v_ztail;                               \
            }                                                                               \
            const float64x2_t vbest = vdupq_n_f64(best);                                    \
            const int f_prev = first;                                                       \
            const float64x2_t vfirst = vdupq_n_f64((double)f_prev);                         \
            double aw = 0.0, lsw = 0.0, sw = 0.0;                                           \
            if (var_mode) {                                                                 \
                aw = step_a[w]; lsw = step_ls[w];                                           \
                sw = aw <= 0.02 ? hapla_small_s(aw) : (aw <= 0.5 ? -expm1(-aw) : -1.0);     \
            }                                                                               \
            unsigned jmask = 0;                                                             \
            float64x2_t vm = vdupq_n_f64(-INFINITY);                                        \
            for (int v = 0; v < NV; v++) {                                                  \
                float64x2_t vok, vdk;                                                       \
                if (!var_mode) {                                                            \
                    vok = voff[v]; vdk = vdiag[v];                                          \
                } else if (aw <= 0.02) {                                                    \
                    vok = vaddq_f64(vdupq_n_f64(lsw), vlq[v]);                              \
                    float64x2_t vx = vmulq_f64(vdupq_n_f64(sw), vomq[v]);                   \
                    float64x2_t vp = vfmaq_f64(v_c8, vx, v_c9);                             \
                    vp = vfmaq_f64(v_c7, vx, vp);                                           \
                    vp = vfmaq_f64(v_c6, vx, vp);                                           \
                    vp = vfmaq_f64(v_c5, vx, vp);                                           \
                    vp = vfmaq_f64(v_c4, vx, vp);                                           \
                    vp = vfmaq_f64(v_c3, vx, vp);                                           \
                    vp = vfmaq_f64(v_c2, vx, vp);                                           \
                    vp = vfmaq_f64(v_c1, vx, vp);                                           \
                    vdk = vnegq_f64(vmulq_f64(vx, vp));                                     \
                } else {                                                                    \
                    vok = vaddq_f64(vdupq_n_f64(lsw), vlq[v]);                              \
                    double dk_t[2];                                                         \
                    for (int r = 0; r < 2; r++) {                                           \
                        int64_t k = 2 * v + r;                                              \
                        if (k < K) {                                                        \
                            double ok_k = lq_p[k] > -INFINITY ? lsw + lq_p[k] : -INFINITY;  \
                            dk_t[r] = sw >= 0.0 ? log1p(-sw * omq_p[k])                     \
                                : hapla_log_add(-aw, ok_k);                                 \
                        } else dk_t[r] = -INFINITY;                                         \
                    }                                                                       \
                    vdk = vld1q_f64(dk_t);                                                  \
                }                                                                           \
                float64x2_t vjump = vaddq_f64(vbest, vok);                                  \
                float64x2_t vstay = vaddq_f64(vv[v], vdk);                                  \
                uint64x2_t vuse = vorrq_u64(vcgtq_f64(vjump, vstay),                        \
                    vandq_u64(vceqq_f64(vjump, vstay), vcltq_f64(vfirst, vk_idx[v])));      \
                jmask |= hapla_neon_mask2(vuse) << (2 * v);                                 \
                float64x2_t vuk = vaddq_f64(vbslq_f64(vuse, vjump, vstay), ve[v]);          \
                vv[v] = vuk;                                                                \
                vm = vmaxq_f64(vm, vuk);                                                    \
            }                                                                               \
            uint8_t *pw = prev + w * rec_bytes;                                             \
            if (rec_bytes == 2) {                                                           \
                uint16_t rec = (uint16_t)((uint8_t)f_prev) | ((uint16_t)jmask << 8);        \
                memcpy(pw, &rec, 2);                                                        \
            } else {                                                                        \
                uint32_t rec = (uint32_t)((uint8_t)f_prev) | ((uint32_t)jmask << 16);       \
                memcpy(pw, &rec, 4);                                                        \
            }                                                                               \
            best = vmaxvq_f64(vm);                                                          \
            if (!(best > -INFINITY) || best == INFINITY) return -1;                         \
            float64x2_t vb = vdupq_n_f64(best);                                             \
            unsigned eq = 0;                                                                \
            for (int v = 0; v < NV; v++)                                                    \
                eq |= hapla_neon_mask2(vceqq_f64(vv[v], vb)) << (2 * v);                    \
            if (!eq) return -1;                                                             \
            first = __builtin_ctz(eq);                                                      \
            if ((w & 63) == 0 || best < -1e4 || best > 1e4) {                               \
                for (int v = 0; v < NV; v++) vv[v] = vsubq_f64(vv[v], vb);                  \
                best = 0.0;                                                                 \
            }                                                                               \
        }                                                                                   \
        uint8_t cur = (uint8_t)first;                                                       \
        for (int64_t w = W - 1; w >= 0; w--) {                                              \
            D_out[w] = cur;                                                                 \
            if (w > 0) {                                                                    \
                const uint8_t *pw = prev + w * rec_bytes;                                   \
                if (rec_bytes == 2) {                                                       \
                    uint16_t rec; memcpy(&rec, pw, 2);                                      \
                    if (((rec >> 8) >> cur) & 1U) cur = (uint8_t)(rec & 0xFFU);             \
                } else {                                                                    \
                    uint32_t rec; memcpy(&rec, pw, 4);                                      \
                    if (((rec >> 16) >> cur) & 1U) cur = (uint8_t)(rec & 0xFFU);            \
                }                                                                           \
            }                                                                               \
        }                                                                                   \
        return 0;                                                                           \
    }
    HAPLA_DEFINE_VITERBI_NEON(1)
    HAPLA_DEFINE_VITERBI_NEON(2)
    HAPLA_DEFINE_VITERBI_NEON(3)
    HAPLA_DEFINE_VITERBI_NEON(4)
    HAPLA_DEFINE_VITERBI_NEON(5)
    HAPLA_DEFINE_VITERBI_NEON(6)
    HAPLA_DEFINE_VITERBI_NEON(7)
    HAPLA_DEFINE_VITERBI_NEON(8)

    // Diploid-paired ARM64 NEON variable-step Viterbi (2 <= K <= 8)
    #define HAPLA_VPN_FIND_MAX(NV, VV, BEST, FIRST, NORM_COND) do {                         \
        float64x2_t _vm = (VV)[0];                                                          \
        for (int _v = 1; _v < (NV); _v++) _vm = vmaxq_f64(_vm, (VV)[_v]);                   \
        (BEST) = vmaxvq_f64(_vm);                                                           \
        if (!((BEST) > -INFINITY) || (BEST) == INFINITY) return -1;                         \
        float64x2_t _vb = vdupq_n_f64(BEST);                                                \
        unsigned _eq = 0;                                                                   \
        for (int _v = 0; _v < (NV); _v++)                                                   \
            _eq |= hapla_neon_mask2(vceqq_f64((VV)[_v], _vb)) << (2 * _v);                  \
        if (!_eq) return -1;                                                                \
        (FIRST) = __builtin_ctz(_eq);                                                       \
        if (NORM_COND) {                                                                    \
            for (int _v = 0; _v < (NV); _v++) (VV)[_v] = vsubq_f64((VV)[_v], _vb);          \
            (BEST) = 0.0;                                                                   \
        }                                                                                   \
    } while (0)

    #define HAPLA_VPN_LOAD_E(NV, EW, VE) do {                                               \
        if ((EW) != NULL) {                                                                 \
            uint64x2_t _vb = vdupq_n_u64(0);                                                \
            for (int _v = 0; _v < (NV) - 1; _v++) {                                         \
                (VE)[_v] = vld1q_f64((EW) + 2 * _v);                                        \
                _vb = vorrq_u64(_vb, vreinterpretq_u64_u32(vmvnq_u32(                       \
                    vreinterpretq_u32_u64(vcltq_f64((VE)[_v], v_pinf)))));                  \
            }                                                                               \
            (VE)[(NV) - 1] = (k_rem == 2) ? vld1q_f64((EW) + K2)                            \
                : vsetq_lane_f64((EW)[K2], v_ztail, 0);                                     \
            _vb = vorrq_u64(_vb, vreinterpretq_u64_u32(vmvnq_u32(                           \
                vreinterpretq_u32_u64(vcltq_f64((VE)[(NV) - 1], v_pinf)))));                \
            if (vgetq_lane_u64(_vb, 0) | vgetq_lane_u64(_vb, 1)) return -1;                 \
        } else {                                                                            \
            for (int _v = 0; _v < (NV) - 1; _v++) (VE)[_v] = v_zero;                        \
            (VE)[(NV) - 1] = (k_rem == 2) ? v_zero : v_ztail;                               \
        }                                                                                   \
    } while (0)

    #define HAPLA_DEFINE_VITERBI_PAIR_NEON(NV)                                              \
    static int hapla_viterbi_pair_neon_v##NV(                                               \
        const uint8_t *HAPLA_RESTRICT z0, const uint8_t *HAPLA_RESTRICT z1,                 \
        const double *HAPLA_RESTRICT table, const int64_t *HAPLA_RESTRICT c,                \
        const uint8_t *HAPLA_RESTRICT use, int64_t beg,                                     \
        const double *HAPLA_RESTRICT q,                                                     \
        uint8_t *HAPLA_RESTRICT D0, uint8_t *HAPLA_RESTRICT D1,                             \
        uint8_t *HAPLA_RESTRICT prev0, uint8_t *HAPLA_RESTRICT prev1,                       \
        int64_t W, int64_t K,                                                               \
        const double *HAPLA_RESTRICT step_a, const double *HAPLA_RESTRICT step_ls           \
    ) {                                                                                     \
        const int64_t K2 = (NV - 1) * 2;                                                    \
        const int k_rem = (int)(K - K2);                                                    \
        double lq_p[2 * NV], omq_p[2 * NV], e0_p[2 * NV], e1_p[2 * NV];                     \
        const double *ew0 = NULL, *ew1 = NULL;                                              \
        if (use[beg]) {                                                                     \
            int64_t kw = c[beg + 1] - c[beg];                                               \
            if (z0[beg] != 255) {                                                           \
                if (z0[beg] >= kw) return -1;                                               \
                ew0 = table + (c[beg] + z0[beg]) * K;                                       \
            }                                                                               \
            if (z1[beg] != 255) {                                                           \
                if (z1[beg] >= kw) return -1;                                               \
                ew1 = table + (c[beg] + z1[beg]) * K;                                       \
            }                                                                               \
        }                                                                                   \
        for (int64_t k = 0; k < 2 * NV; k++) {                                              \
            if (k < K) {                                                                    \
                lq_p[k] = q[k] > 0.0 ? log(q[k]) : -INFINITY;                               \
                omq_p[k] = 1.0 - q[k];                                                      \
                double x0 = ew0 != NULL ? ew0[k] : 0.0;                                     \
                double x1 = ew1 != NULL ? ew1[k] : 0.0;                                     \
                if (x0 != x0 || x0 == INFINITY || x1 != x1 || x1 == INFINITY) return -1;    \
                e0_p[k] = x0; e1_p[k] = x1;                                                 \
            } else {                                                                        \
                lq_p[k] = -INFINITY; omq_p[k] = 0.0; e0_p[k] = -INFINITY; e1_p[k] = -INFINITY; \
            }                                                                               \
        }                                                                                   \
        float64x2_t vlq[NV], vomq[NV], vv0[NV], vv1[NV], vk_idx[NV];                        \
        for (int v = 0; v < NV; v++) {                                                      \
            vlq[v] = vld1q_f64(lq_p + 2 * v);                                               \
            vomq[v] = vld1q_f64(omq_p + 2 * v);                                             \
            double idx_t[2] = {(double)(2 * v), (double)(2 * v + 1)};                       \
            vk_idx[v] = vld1q_f64(idx_t);                                                   \
            vv0[v] = vaddq_f64(vld1q_f64(e0_p + 2 * v), vlq[v]);                            \
            vv1[v] = vaddq_f64(vld1q_f64(e1_p + 2 * v), vlq[v]);                            \
        }                                                                                   \
        double best0, best1;                                                                \
        int first0, first1;                                                                 \
        HAPLA_VPN_FIND_MAX(NV, vv0, best0, first0, best0 < -1e4 || best0 > 1e4);            \
        HAPLA_VPN_FIND_MAX(NV, vv1, best1, first1, best1 < -1e4 || best1 > 1e4);            \
        const float64x2_t v_zero = vdupq_n_f64(0.0);                                        \
        const float64x2_t v_pinf = vdupq_n_f64(INFINITY);                                   \
        const double zt[2] = {0.0, -INFINITY};                                              \
        const float64x2_t v_ztail = vld1q_f64(zt);                                          \
        const float64x2_t v_c1 = vdupq_n_f64(1.0), v_c2 = vdupq_n_f64(0.5);                 \
        const float64x2_t v_c3 = vdupq_n_f64(1.0 / 3.0), v_c4 = vdupq_n_f64(0.25);          \
        const float64x2_t v_c5 = vdupq_n_f64(0.2), v_c6 = vdupq_n_f64(1.0 / 6.0);           \
        const float64x2_t v_c7 = vdupq_n_f64(1.0 / 7.0), v_c8 = vdupq_n_f64(0.125);         \
        const float64x2_t v_c9 = vdupq_n_f64(1.0 / 9.0);                                    \
        for (int64_t w = 1; w < W; w++) {                                                   \
            int64_t a = beg + w;                                                            \
            if (w + 4 < W && use[a + 4]) {                                                  \
                int64_t cp = c[a + 4], kwp = c[a + 5] - cp;                                 \
                if (z0[a + 4] != 255 && (int64_t)z0[a + 4] < kwp)                           \
                    __builtin_prefetch(table + (cp + z0[a + 4]) * K, 0, 3);                 \
                if (z1[a + 4] != 255 && (int64_t)z1[a + 4] < kwp)                           \
                    __builtin_prefetch(table + (cp + z1[a + 4]) * K, 0, 3);                 \
            }                                                                               \
            ew0 = NULL; ew1 = NULL;                                                         \
            if (use[a]) {                                                                   \
                int64_t kw = c[a + 1] - c[a];                                               \
                if (z0[a] != 255) {                                                         \
                    if (z0[a] >= kw) return -1;                                             \
                    ew0 = table + (c[a] + z0[a]) * K;                                       \
                }                                                                           \
                if (z1[a] != 255) {                                                         \
                    if (z1[a] >= kw) return -1;                                             \
                    ew1 = table + (c[a] + z1[a]) * K;                                       \
                }                                                                           \
            }                                                                               \
            float64x2_t ve0[NV], ve1[NV];                                                   \
            HAPLA_VPN_LOAD_E(NV, ew0, ve0);                                                 \
            HAPLA_VPN_LOAD_E(NV, ew1, ve1);                                                 \
            double aw = step_a[w], lsw = step_ls[w];                                        \
            double sw = aw <= 0.02 ? hapla_small_s(aw) : (aw <= 0.5 ? -expm1(-aw) : -1.0);  \
            const float64x2_t vbest0 = vdupq_n_f64(best0), vbest1 = vdupq_n_f64(best1);     \
            const int fp0 = first0, fp1 = first1;                                           \
            const float64x2_t vf0 = vdupq_n_f64((double)fp0);                               \
            const float64x2_t vf1 = vdupq_n_f64((double)fp1);                               \
            unsigned jm0 = 0, jm1 = 0;                                                      \
            for (int v = 0; v < NV; v++) {                                                  \
                float64x2_t vok = vaddq_f64(vdupq_n_f64(lsw), vlq[v]), vdk;                 \
                if (aw <= 0.02) {                                                           \
                    float64x2_t vx = vmulq_f64(vdupq_n_f64(sw), vomq[v]);                   \
                    float64x2_t vp = vfmaq_f64(v_c8, vx, v_c9);                             \
                    vp = vfmaq_f64(v_c7, vx, vp);                                           \
                    vp = vfmaq_f64(v_c6, vx, vp);                                           \
                    vp = vfmaq_f64(v_c5, vx, vp);                                           \
                    vp = vfmaq_f64(v_c4, vx, vp);                                           \
                    vp = vfmaq_f64(v_c3, vx, vp);                                           \
                    vp = vfmaq_f64(v_c2, vx, vp);                                           \
                    vp = vfmaq_f64(v_c1, vx, vp);                                           \
                    vdk = vnegq_f64(vmulq_f64(vx, vp));                                     \
                } else {                                                                    \
                    double dk_t[2];                                                         \
                    for (int r = 0; r < 2; r++) {                                           \
                        int64_t k = 2 * v + r;                                              \
                        if (k < K) {                                                        \
                            double ok_k = lq_p[k] > -INFINITY ? lsw + lq_p[k] : -INFINITY;  \
                            dk_t[r] = sw >= 0.0 ? log1p(-sw * omq_p[k])                     \
                                : hapla_log_add(-aw, ok_k);                                 \
                        } else dk_t[r] = -INFINITY;                                         \
                    }                                                                       \
                    vdk = vld1q_f64(dk_t);                                                  \
                }                                                                           \
                float64x2_t vj0 = vaddq_f64(vbest0, vok), vs0 = vaddq_f64(vv0[v], vdk);     \
                uint64x2_t vu0 = vorrq_u64(vcgtq_f64(vj0, vs0),                             \
                    vandq_u64(vceqq_f64(vj0, vs0), vcltq_f64(vf0, vk_idx[v])));             \
                jm0 |= hapla_neon_mask2(vu0) << (2 * v);                                    \
                vv0[v] = vaddq_f64(vbslq_f64(vu0, vj0, vs0), ve0[v]);                       \
                float64x2_t vj1 = vaddq_f64(vbest1, vok), vs1 = vaddq_f64(vv1[v], vdk);     \
                uint64x2_t vu1 = vorrq_u64(vcgtq_f64(vj1, vs1),                             \
                    vandq_u64(vceqq_f64(vj1, vs1), vcltq_f64(vf1, vk_idx[v])));             \
                jm1 |= hapla_neon_mask2(vu1) << (2 * v);                                    \
                vv1[v] = vaddq_f64(vbslq_f64(vu1, vj1, vs1), ve1[v]);                       \
            }                                                                               \
            uint16_t rec0 = (uint16_t)((uint8_t)fp0) | ((uint16_t)jm0 << 8);                \
            uint16_t rec1 = (uint16_t)((uint8_t)fp1) | ((uint16_t)jm1 << 8);                \
            memcpy(prev0 + w * 2, &rec0, 2);                                                \
            memcpy(prev1 + w * 2, &rec1, 2);                                                \
            HAPLA_VPN_FIND_MAX(NV, vv0, best0, first0, (w & 63) == 0 || best0 < -1e4 || best0 > 1e4); \
            HAPLA_VPN_FIND_MAX(NV, vv1, best1, first1, (w & 63) == 0 || best1 < -1e4 || best1 > 1e4); \
        }                                                                                   \
        uint8_t cur0 = (uint8_t)first0, cur1 = (uint8_t)first1;                             \
        for (int64_t w = W - 1; w >= 0; w--) {                                              \
            D0[w] = cur0; D1[w] = cur1;                                                     \
            if (w > 0) {                                                                    \
                uint16_t r0, r1;                                                            \
                memcpy(&r0, prev0 + w * 2, 2); memcpy(&r1, prev1 + w * 2, 2);               \
                if (((r0 >> 8) >> cur0) & 1U) cur0 = (uint8_t)(r0 & 0xFFU);                 \
                if (((r1 >> 8) >> cur1) & 1U) cur1 = (uint8_t)(r1 & 0xFFU);                 \
            }                                                                               \
        }                                                                                   \
        return 0;                                                                           \
    }
    HAPLA_DEFINE_VITERBI_PAIR_NEON(1)
    HAPLA_DEFINE_VITERBI_PAIR_NEON(2)
    HAPLA_DEFINE_VITERBI_PAIR_NEON(3)
    HAPLA_DEFINE_VITERBI_PAIR_NEON(4)
    #endif

    static inline int hapla_viterbi_pair_dispatch(
        const uint8_t *HAPLA_RESTRICT z0, const uint8_t *HAPLA_RESTRICT z1,
        const double *HAPLA_RESTRICT table, const int64_t *HAPLA_RESTRICT c,
        const uint8_t *HAPLA_RESTRICT use, int64_t beg,
        const double *HAPLA_RESTRICT q,
        uint8_t *HAPLA_RESTRICT D0, uint8_t *HAPLA_RESTRICT D1,
        uint8_t *HAPLA_RESTRICT prev0, uint8_t *HAPLA_RESTRICT prev1,
        int64_t W, int64_t K,
        const double *HAPLA_RESTRICT step_a, const double *HAPLA_RESTRICT step_ls
    ) {
        #if HAPLA_AVX2_FMA
        if (K >= 2 && K <= 8 && hapla_has_avx2_fma()) {
            if (K <= 4) return hapla_viterbi_pair_avx2_v1(
                z0, z1, table, c, use, beg, q, D0, D1, prev0, prev1, W, K, step_a, step_ls);
            return hapla_viterbi_pair_avx2_v2(
                z0, z1, table, c, use, beg, q, D0, D1, prev0, prev1, W, K, step_a, step_ls);
        }
        #elif HAPLA_NEON
        if (K >= 2 && K <= 8) {
            int nv = (int)((K + 1) >> 1);
            if (nv == 1) return hapla_viterbi_pair_neon_v1(
                z0, z1, table, c, use, beg, q, D0, D1, prev0, prev1, W, K, step_a, step_ls);
            if (nv == 2) return hapla_viterbi_pair_neon_v2(
                z0, z1, table, c, use, beg, q, D0, D1, prev0, prev1, W, K, step_a, step_ls);
            if (nv == 3) return hapla_viterbi_pair_neon_v3(
                z0, z1, table, c, use, beg, q, D0, D1, prev0, prev1, W, K, step_a, step_ls);
            return hapla_viterbi_pair_neon_v4(
                z0, z1, table, c, use, beg, q, D0, D1, prev0, prev1, W, K, step_a, step_ls);
        }
        #endif
        return -2;
    }

    static inline int hapla_viterbi_dispatch(
        const double *HAPLA_RESTRICT E, const uint8_t *HAPLA_RESTRICT z,
        const double *HAPLA_RESTRICT table, const int64_t *HAPLA_RESTRICT c,
        const uint8_t *HAPLA_RESTRICT use, int64_t beg,
        const double *HAPLA_RESTRICT q, uint8_t *HAPLA_RESTRICT D_out,
        uint8_t *HAPLA_RESTRICT prev, int64_t W, int64_t K,
        double alpha, const double *HAPLA_RESTRICT step_a,
        const double *HAPLA_RESTRICT step_ls
    ) {
        if (K == 1) {
            for (int64_t w = 0; w < W; w++) {
                double ek = 0.0;
                if (E != NULL) {
                    ek = E[w];
                } else {
                    int64_t a = beg + w;
                    if (use[a] && z[a] != 255) {
                        if (z[a] >= c[a + 1] - c[a]) return -1;
                        ek = table[c[a] + z[a]];
                    }
                }
                if (ek != ek || ek == INFINITY || ek == -INFINITY) return -1;
                D_out[w] = 0;
            }
            return 0;
        }
        int var_mode = (step_a != NULL);
        #if HAPLA_AVX2_FMA
        if (K >= 2 && K <= 16 && hapla_has_avx2_fma()) {
            int nv = (int)((K + 3) >> 2);
            if (nv == 1) return hapla_viterbi_avx2_v1(
                var_mode, E, z, table, c, use, beg, q, D_out, prev, W, K, alpha, step_a, step_ls);
            if (nv == 2) return hapla_viterbi_avx2_v2(
                var_mode, E, z, table, c, use, beg, q, D_out, prev, W, K, alpha, step_a, step_ls);
            if (nv == 3) return hapla_viterbi_avx2_v3(
                var_mode, E, z, table, c, use, beg, q, D_out, prev, W, K, alpha, step_a, step_ls);
            return hapla_viterbi_avx2_v4(
                var_mode, E, z, table, c, use, beg, q, D_out, prev, W, K, alpha, step_a, step_ls);
        }
        #elif HAPLA_NEON
        if (K >= 2 && K <= 16) {
            int nv = (int)((K + 1) >> 1);
            switch (nv) {
                case 1: return hapla_viterbi_neon_v1(
                    var_mode, E, z, table, c, use, beg, q, D_out, prev, W, K, alpha, step_a, step_ls);
                case 2: return hapla_viterbi_neon_v2(
                    var_mode, E, z, table, c, use, beg, q, D_out, prev, W, K, alpha, step_a, step_ls);
                case 3: return hapla_viterbi_neon_v3(
                    var_mode, E, z, table, c, use, beg, q, D_out, prev, W, K, alpha, step_a, step_ls);
                case 4: return hapla_viterbi_neon_v4(
                    var_mode, E, z, table, c, use, beg, q, D_out, prev, W, K, alpha, step_a, step_ls);
                case 5: return hapla_viterbi_neon_v5(
                    var_mode, E, z, table, c, use, beg, q, D_out, prev, W, K, alpha, step_a, step_ls);
                case 6: return hapla_viterbi_neon_v6(
                    var_mode, E, z, table, c, use, beg, q, D_out, prev, W, K, alpha, step_a, step_ls);
                case 7: return hapla_viterbi_neon_v7(
                    var_mode, E, z, table, c, use, beg, q, D_out, prev, W, K, alpha, step_a, step_ls);
                default: return hapla_viterbi_neon_v8(
                    var_mode, E, z, table, c, use, beg, q, D_out, prev, W, K, alpha, step_a, step_ls);
            }
        }
        #endif
        return hapla_viterbi_base(
            var_mode, E, z, table, c, use, beg, q, D_out, prev, W, K, alpha, step_a, step_ls);
    }

    // Lazy-rescaled paired diploid forward pass (single time, two haplotypes sharing q, any K >= 2)
    static int hapla_map_fwd_pair_base(
        const uint8_t *HAPLA_RESTRICT z0, const uint8_t *HAPLA_RESTRICT z1,
        const double *HAPLA_RESTRICT p, const int64_t *HAPLA_RESTRICT c,
        const uint8_t *HAPLA_RESTRICT use, const double *HAPLA_RESTRICT q,
        const double *HAPLA_RESTRICT se, const double *HAPLA_RESTRICT ss,
        int64_t W, int64_t K,
        double *HAPLA_RESTRICT ll0_out, double *HAPLA_RESTRICT ll1_out
    ) {
        double ql[256], f0[256], f1[256], ones[256];
        for (int64_t k = 0; k < K; k++) { ql[k] = q[k]; ones[k] = 1.0; }
        const double *p0 = ones, *p1 = ones;
        if (use[0]) {
            int64_t c0 = c[0], kw = c[1] - c0;
            if (kw > 255) kw = 255;
            uint8_t a0 = z0[0], a1 = z1[0];
            if ((int64_t)a0 < kw) p0 = p + (c0 + (int64_t)a0) * K;
            else if (a0 != 255) return -1;
            if ((int64_t)a1 < kw) p1 = p + (c0 + (int64_t)a1) * K;
            else if (a1 != 255) return -1;
        }
        double s0 = 0.0, s1 = 0.0;
        for (int64_t k = 0; k < K; k++) {
            double qk = ql[k];
            double v0 = qk * p0[k], v1 = qk * p1[k];
            f0[k] = v0; s0 += v0;
            f1[k] = v1; s1 += v1;
        }
        if (!(s0 >= 1e-140) || !(s1 >= 1e-140)) return -1;
        double ll0 = 0.0, ll1 = 0.0;
        if (!(s0 >= 1e-50)) {
            double inv = 1.0 / s0; ll0 += log(s0); s0 = 1.0;
            for (int64_t k = 0; k < K; k++) f0[k] *= inv;
        }
        if (!(s1 >= 1e-50)) {
            double inv = 1.0 / s1; ll1 += log(s1); s1 = 1.0;
            for (int64_t k = 0; k < K; k++) f1[k] *= inv;
        }
        for (int64_t w = 1; w < W; w++) {
            double e = se[w], s = ss[w], ss0 = s * s0, ss1 = s * s1;
            p0 = ones; p1 = ones;
            if (use[w]) {
                int64_t cw = c[w], kw = c[w + 1] - cw;
                if (kw > 255) kw = 255;
                uint8_t a0 = z0[w], a1 = z1[w];
                if ((int64_t)a0 < kw) p0 = p + (cw + (int64_t)a0) * K;
                else if (a0 != 255) return -1;
                if ((int64_t)a1 < kw) p1 = p + (cw + (int64_t)a1) * K;
                else if (a1 != 255) return -1;
            }
            double ns0 = 0.0, ns1 = 0.0;
            if (HAPLA_UNLIKELY(s == 0.0)) {
                for (int64_t k = 0; k < K; k++) {
                    double u0 = e * f0[k], v0 = p0[k] * u0;
                    double u1 = e * f1[k], v1 = p1[k] * u1;
                    if ((u0 > 0.0 && p0[k] > 0.0 && v0 < 1e-200)
                        || (u1 > 0.0 && p1[k] > 0.0 && v1 < 1e-200)) return -1;
                    f0[k] = v0; ns0 += v0;
                    f1[k] = v1; ns1 += v1;
                }
            } else {
                for (int64_t k = 0; k < K; k++) {
                    double qk = ql[k];
                    double v0 = p0[k] * (e * f0[k] + ss0 * qk);
                    double v1 = p1[k] * (e * f1[k] + ss1 * qk);
                    f0[k] = v0; ns0 += v0;
                    f1[k] = v1; ns1 += v1;
                }
            }
            s0 = ns0; s1 = ns1;
            if (!(s0 >= 1e-50)) {
                if (!(s0 >= 1e-140)) return -1;
                double inv = 1.0 / s0; ll0 += log(s0); s0 = 1.0;
                for (int64_t k = 0; k < K; k++) f0[k] *= inv;
            }
            if (!(s1 >= 1e-50)) {
                if (!(s1 >= 1e-140)) return -1;
                double inv = 1.0 / s1; ll1 += log(s1); s1 = 1.0;
                for (int64_t k = 0; k < K; k++) f1[k] *= inv;
            }
        }
        *ll0_out = ll0 + log(s0);
        *ll1_out = ll1 + log(s1);
        return 0;
    }

    #if HAPLA_AVX2_FMA
    HAPLA_TARGET_AVX2_FMA
    static int hapla_map_fwd_pair_avx2(
        const uint8_t *HAPLA_RESTRICT z0, const uint8_t *HAPLA_RESTRICT z1,
        const double *HAPLA_RESTRICT p, const int64_t *HAPLA_RESTRICT c,
        const uint8_t *HAPLA_RESTRICT use, const double *HAPLA_RESTRICT q,
        const double *HAPLA_RESTRICT se, const double *HAPLA_RESTRICT ss,
        int64_t W, int64_t K,
        double *HAPLA_RESTRICT ll0_out, double *HAPLA_RESTRICT ll1_out
    ) {
        double ql[256], f0[256], f1[256], ones[256];
        for (int64_t k = 0; k < K; k++) { ql[k] = q[k]; ones[k] = 1.0; }
        const double *p0 = ones, *p1 = ones;
        if (use[0]) {
            int64_t c0 = c[0], kw = c[1] - c0;
            if (kw > 255) kw = 255;
            uint8_t a0 = z0[0], a1 = z1[0];
            if ((int64_t)a0 < kw) p0 = p + (c0 + (int64_t)a0) * K;
            else if (a0 != 255) return -1;
            if ((int64_t)a1 < kw) p1 = p + (c0 + (int64_t)a1) * K;
            else if (a1 != 255) return -1;
        }
        double s0 = 0.0, s1 = 0.0;
        for (int64_t k = 0; k < K; k++) {
            double qk = ql[k];
            double v0 = qk * p0[k], v1 = qk * p1[k];
            f0[k] = v0; s0 += v0;
            f1[k] = v1; s1 += v1;
        }
        if (!(s0 >= 1e-140) || !(s1 >= 1e-140)) return -1;
        double ll0 = 0.0, ll1 = 0.0;
        if (!(s0 >= 1e-50)) {
            double inv = 1.0 / s0; ll0 += log(s0); s0 = 1.0;
            for (int64_t k = 0; k < K; k++) f0[k] *= inv;
        }
        if (!(s1 >= 1e-50)) {
            double inv = 1.0 / s1; ll1 += log(s1); s1 = 1.0;
            for (int64_t k = 0; k < K; k++) f1[k] *= inv;
        }
        int64_t k4 = K & ~3;
        for (int64_t w = 1; w < W; w++) {
            double e = se[w], s = ss[w], ss0 = s * s0, ss1 = s * s1;
            p0 = ones; p1 = ones;
            if (use[w]) {
                int64_t cw = c[w], kw = c[w + 1] - cw;
                if (kw > 255) kw = 255;
                uint8_t a0 = z0[w], a1 = z1[w];
                if ((int64_t)a0 < kw) p0 = p + (cw + (int64_t)a0) * K;
                else if (a0 != 255) return -1;
                if ((int64_t)a1 < kw) p1 = p + (cw + (int64_t)a1) * K;
                else if (a1 != 255) return -1;
            }
            if (w + 4 < W && use[w + 4]) {
                int64_t cp = c[w + 4], kwp = c[w + 5] - cp;
                uint8_t z0p = z0[w + 4], z1p = z1[w + 4];
                if (z0p != 255 && (int64_t)z0p < kwp)
                    _mm_prefetch((const char *)(p + (cp + (int64_t)z0p) * K), _MM_HINT_T0);
                if (z1p != 255 && (int64_t)z1p < kwp)
                    _mm_prefetch((const char *)(p + (cp + (int64_t)z1p) * K), _MM_HINT_T0);
            }
            double ns0 = 0.0, ns1 = 0.0;
            if (HAPLA_UNLIKELY(s == 0.0)) {
                for (int64_t k = 0; k < K; k++) {
                    double u0 = e * f0[k], v0 = p0[k] * u0;
                    double u1 = e * f1[k], v1 = p1[k] * u1;
                    if ((u0 > 0.0 && p0[k] > 0.0 && v0 < 1e-200)
                        || (u1 > 0.0 && p1[k] > 0.0 && v1 < 1e-200)) return -1;
                    f0[k] = v0; ns0 += v0;
                    f1[k] = v1; ns1 += v1;
                }
            } else {
                __m256d ve = _mm256_set1_pd(e), vs0 = _mm256_set1_pd(ss0), vs1 = _mm256_set1_pd(ss1);
                __m256d acc0 = _mm256_setzero_pd(), acc1 = _mm256_setzero_pd();
                for (int64_t k = 0; k < k4; k += 4) {
                    __m256d vq = _mm256_loadu_pd(ql + k);
                    __m256d v0 = _mm256_mul_pd(_mm256_loadu_pd(p0 + k),
                        _mm256_fmadd_pd(vs0, vq, _mm256_mul_pd(ve, _mm256_loadu_pd(f0 + k))));
                    __m256d v1 = _mm256_mul_pd(_mm256_loadu_pd(p1 + k),
                        _mm256_fmadd_pd(vs1, vq, _mm256_mul_pd(ve, _mm256_loadu_pd(f1 + k))));
                    _mm256_storeu_pd(f0 + k, v0); _mm256_storeu_pd(f1 + k, v1);
                    acc0 = _mm256_add_pd(acc0, v0); acc1 = _mm256_add_pd(acc1, v1);
                }
                ns0 = hapla_hsum256_pd(acc0); ns1 = hapla_hsum256_pd(acc1);
                for (int64_t k = k4; k < K; k++) {
                    double qk = ql[k];
                    double v0 = p0[k] * (e * f0[k] + ss0 * qk);
                    double v1 = p1[k] * (e * f1[k] + ss1 * qk);
                    f0[k] = v0; ns0 += v0;
                    f1[k] = v1; ns1 += v1;
                }
            }
            s0 = ns0; s1 = ns1;
            if (!(s0 >= 1e-50)) {
                if (!(s0 >= 1e-140)) return -1;
                double inv = 1.0 / s0; ll0 += log(s0); s0 = 1.0;
                for (int64_t k = 0; k < K; k++) f0[k] *= inv;
            }
            if (!(s1 >= 1e-50)) {
                if (!(s1 >= 1e-140)) return -1;
                double inv = 1.0 / s1; ll1 += log(s1); s1 = 1.0;
                for (int64_t k = 0; k < K; k++) f1[k] *= inv;
            }
        }
        *ll0_out = ll0 + log(s0);
        *ll1_out = ll1 + log(s1);
        return 0;
    }
    #endif

    #if HAPLA_NEON
    static int hapla_map_fwd_pair_neon(
        const uint8_t *HAPLA_RESTRICT z0, const uint8_t *HAPLA_RESTRICT z1,
        const double *HAPLA_RESTRICT p, const int64_t *HAPLA_RESTRICT c,
        const uint8_t *HAPLA_RESTRICT use, const double *HAPLA_RESTRICT q,
        const double *HAPLA_RESTRICT se, const double *HAPLA_RESTRICT ss,
        int64_t W, int64_t K,
        double *HAPLA_RESTRICT ll0_out, double *HAPLA_RESTRICT ll1_out
    ) {
        double ql[256], f0[256], f1[256], ones[256];
        for (int64_t k = 0; k < K; k++) { ql[k] = q[k]; ones[k] = 1.0; }
        const double *p0 = ones, *p1 = ones;
        if (use[0]) {
            int64_t c0 = c[0], kw = c[1] - c0;
            if (kw > 255) kw = 255;
            uint8_t a0 = z0[0], a1 = z1[0];
            if ((int64_t)a0 < kw) p0 = p + (c0 + (int64_t)a0) * K;
            else if (a0 != 255) return -1;
            if ((int64_t)a1 < kw) p1 = p + (c0 + (int64_t)a1) * K;
            else if (a1 != 255) return -1;
        }
        double s0 = 0.0, s1 = 0.0;
        for (int64_t k = 0; k < K; k++) {
            double qk = ql[k];
            double v0 = qk * p0[k], v1 = qk * p1[k];
            f0[k] = v0; s0 += v0;
            f1[k] = v1; s1 += v1;
        }
        if (!(s0 >= 1e-140) || !(s1 >= 1e-140)) return -1;
        double ll0 = 0.0, ll1 = 0.0;
        if (!(s0 >= 1e-50)) {
            double inv = 1.0 / s0; ll0 += log(s0); s0 = 1.0;
            for (int64_t k = 0; k < K; k++) f0[k] *= inv;
        }
        if (!(s1 >= 1e-50)) {
            double inv = 1.0 / s1; ll1 += log(s1); s1 = 1.0;
            for (int64_t k = 0; k < K; k++) f1[k] *= inv;
        }
        const int64_t k2 = K & ~1;
        for (int64_t w = 1; w < W; w++) {
            double e = se[w], s = ss[w], ss0 = s * s0, ss1 = s * s1;
            p0 = ones; p1 = ones;
            if (use[w]) {
                int64_t cw = c[w], kw = c[w + 1] - cw;
                if (kw > 255) kw = 255;
                uint8_t a0 = z0[w], a1 = z1[w];
                if ((int64_t)a0 < kw) p0 = p + (cw + (int64_t)a0) * K;
                else if (a0 != 255) return -1;
                if ((int64_t)a1 < kw) p1 = p + (cw + (int64_t)a1) * K;
                else if (a1 != 255) return -1;
            }
            if (w + 4 < W && use[w + 4]) {
                int64_t cp = c[w + 4], kwp = c[w + 5] - cp;
                uint8_t z0p = z0[w + 4], z1p = z1[w + 4];
                if (z0p != 255 && (int64_t)z0p < kwp)
                    __builtin_prefetch(p + (cp + (int64_t)z0p) * K, 0, 3);
                if (z1p != 255 && (int64_t)z1p < kwp)
                    __builtin_prefetch(p + (cp + (int64_t)z1p) * K, 0, 3);
            }
            double ns0 = 0.0, ns1 = 0.0;
            if (HAPLA_UNLIKELY(s == 0.0)) {
                for (int64_t k = 0; k < K; k++) {
                    double u0 = e * f0[k], v0 = p0[k] * u0;
                    double u1 = e * f1[k], v1 = p1[k] * u1;
                    if ((u0 > 0.0 && p0[k] > 0.0 && v0 < 1e-200)
                        || (u1 > 0.0 && p1[k] > 0.0 && v1 < 1e-200)) return -1;
                    f0[k] = v0; ns0 += v0;
                    f1[k] = v1; ns1 += v1;
                }
            } else {
                float64x2_t ve = vdupq_n_f64(e), vs0 = vdupq_n_f64(ss0), vs1 = vdupq_n_f64(ss1);
                float64x2_t acc0 = vdupq_n_f64(0.0), acc1 = vdupq_n_f64(0.0);
                for (int64_t k = 0; k < k2; k += 2) {
                    float64x2_t vq = vld1q_f64(ql + k);
                    float64x2_t v0 = vmulq_f64(vld1q_f64(p0 + k),
                        vfmaq_f64(vmulq_f64(ve, vld1q_f64(f0 + k)), vs0, vq));
                    float64x2_t v1 = vmulq_f64(vld1q_f64(p1 + k),
                        vfmaq_f64(vmulq_f64(ve, vld1q_f64(f1 + k)), vs1, vq));
                    vst1q_f64(f0 + k, v0); vst1q_f64(f1 + k, v1);
                    acc0 = vaddq_f64(acc0, v0); acc1 = vaddq_f64(acc1, v1);
                }
                ns0 = vaddvq_f64(acc0); ns1 = vaddvq_f64(acc1);
                if (k2 < K) {
                    double qk = ql[k2];
                    double v0 = p0[k2] * (e * f0[k2] + ss0 * qk);
                    double v1 = p1[k2] * (e * f1[k2] + ss1 * qk);
                    f0[k2] = v0; ns0 += v0;
                    f1[k2] = v1; ns1 += v1;
                }
            }
            s0 = ns0; s1 = ns1;
            if (!(s0 >= 1e-50)) {
                if (!(s0 >= 1e-140)) return -1;
                double inv = 1.0 / s0; ll0 += log(s0); s0 = 1.0;
                for (int64_t k = 0; k < K; k++) f0[k] *= inv;
            }
            if (!(s1 >= 1e-50)) {
                if (!(s1 >= 1e-140)) return -1;
                double inv = 1.0 / s1; ll1 += log(s1); s1 = 1.0;
                for (int64_t k = 0; k < K; k++) f1[k] *= inv;
            }
        }
        *ll0_out = ll0 + log(s0);
        *ll1_out = ll1 + log(s1);
        return 0;
    }
    #endif

    static inline int hapla_map_fwd_pair_dispatch(
        const uint8_t *HAPLA_RESTRICT z0, const uint8_t *HAPLA_RESTRICT z1,
        const double *HAPLA_RESTRICT p, const int64_t *HAPLA_RESTRICT c,
        const uint8_t *HAPLA_RESTRICT use, const double *HAPLA_RESTRICT q,
        const double *HAPLA_RESTRICT se, const double *HAPLA_RESTRICT ss,
        int64_t W, int64_t K,
        double *HAPLA_RESTRICT ll0_out, double *HAPLA_RESTRICT ll1_out
    ) {
        #if HAPLA_AVX2_FMA
        if (K >= 4 && hapla_has_avx2_fma()) {
            return hapla_map_fwd_pair_avx2(z0, z1, p, c, use, q, se, ss, W, K, ll0_out, ll1_out);
        }
        #elif HAPLA_NEON
        if (K >= 2) {
            return hapla_map_fwd_pair_neon(z0, z1, p, c, use, q, se, ss, W, K, ll0_out, ll1_out);
        }
        #endif
        return hapla_map_fwd_pair_base(z0, z1, p, c, use, q, se, ss, W, K, ll0_out, ll1_out);
    }

    // Portable scalar multi-time forward pass for any B <= 16 and any K >= 1
    static int hapla_map_fwd_batch_base(
        int B,
        const uint8_t *HAPLA_RESTRICT z, const double *HAPLA_RESTRICT p,
        const int64_t *HAPLA_RESTRICT c, const uint8_t *HAPLA_RESTRICT use,
        const double *HAPLA_RESTRICT q, const double *HAPLA_RESTRICT se,
        const double *HAPLA_RESTRICT ss, int64_t step_stride,
        int64_t W, int64_t K, double *HAPLA_RESTRICT ll_out
    ) {
        double ql[256], f[256][16], sum_f[16], ll[16];
        for (int64_t k = 0; k < K; k++) ql[k] = q[k];
        for (int j = 0; j < B; j++) ll[j] = 0.0;
        const double *pw = NULL;
        if (use[0]) {
            int64_t c0 = c[0], kw = c[1] - c0;
            if (kw > 255) kw = 255;
            uint8_t a = z[0];
            if ((int64_t)a < kw) pw = p + (c0 + (int64_t)a) * K;
            else if (a != 255) return -1;
        }
        double sum0 = 0.0;
        for (int64_t k = 0; k < K; k++) {
            double fk = ql[k] * (pw != NULL ? pw[k] : 1.0);
            sum0 += fk;
            for (int j = 0; j < B; j++) f[k][j] = fk;
        }
        if (!(sum0 >= 1e-140)) return -1;
        if (!(sum0 >= 1e-50)) {
            double inv = 1.0 / sum0, l0 = log(sum0);
            for (int j = 0; j < B; j++) { ll[j] = l0; sum_f[j] = 1.0; }
            for (int64_t k = 0; k < K; k++) {
                double v = f[k][0] * inv;
                for (int j = 0; j < B; j++) f[k][j] = v;
            }
        } else {
            for (int j = 0; j < B; j++) sum_f[j] = sum0;
        }
        for (int64_t w = 1; w < W; w++) {
            pw = NULL;
            if (use[w]) {
                int64_t cw = c[w], kw = c[w + 1] - cw;
                if (kw > 255) kw = 255;
                uint8_t a = z[w];
                if ((int64_t)a < kw) pw = p + (cw + (int64_t)a) * K;
                else if (a != 255) return -1;
            }
            const double *HAPLA_RESTRICT ev = se + w * step_stride;
            const double *HAPLA_RESTRICT sv = ss + w * step_stride;
            double s_sum[16];
            for (int j = 0; j < B; j++) { s_sum[j] = sv[j] * sum_f[j]; sum_f[j] = 0.0; }
            if (pw != NULL) {
                if (HAPLA_UNLIKELY(sv[0] == 0.0)) {
                    for (int64_t k = 0; k < K; k++) {
                        double pk = pw[k];
                        for (int j = 0; j < B; j++) {
                            double u = f[k][j], fk = pk * u;
                            if (u > 0.0 && pk > 0.0 && fk < 1e-200) return -1;
                            f[k][j] = fk; sum_f[j] += fk;
                        }
                    }
                } else {
                    for (int64_t k = 0; k < K; k++) {
                        double pk = pw[k], qk = ql[k];
                        for (int j = 0; j < B; j++) {
                            double fk = pk * (ev[j] * f[k][j] + s_sum[j] * qk);
                            f[k][j] = fk; sum_f[j] += fk;
                        }
                    }
                }
            } else {
                for (int64_t k = 0; k < K; k++) {
                    double qk = ql[k];
                    for (int j = 0; j < B; j++) {
                        double fk = ev[j] * f[k][j] + s_sum[j] * qk;
                        f[k][j] = fk; sum_f[j] += fk;
                    }
                }
            }
            double min_s = sum_f[0];
            for (int j = 1; j < B; j++) {
                if (!(sum_f[j] >= min_s)) min_s = sum_f[j];
            }
            if (!(min_s >= 1e-50)) {
                double inv[16];
                for (int j = 0; j < B; j++) {
                    if (!(sum_f[j] >= 1e-140)) return -1;
                    inv[j] = 1.0 / sum_f[j];
                    ll[j] += log(sum_f[j]);
                    sum_f[j] = 1.0;
                }
                for (int64_t k = 0; k < K; k++) {
                    for (int j = 0; j < B; j++) f[k][j] *= inv[j];
                }
            }
        }
        for (int j = 0; j < B; j++) ll_out[j] = ll[j] + log(sum_f[j]);
        return 0;
    }

    #if HAPLA_AVX2_FMA
    // AVX2+FMA multi-time forward pass vectorized across NB = 1 (B=2..4), 2 (B=8), 4 (B=16) YMM vectors
    #define HAPLA_DEFINE_MAP_BATCH_AVX2(NB)                                                 \
    HAPLA_TARGET_AVX2_FMA                                                                   \
    static int hapla_map_fwd_batch_avx2_v##NB(                                              \
        int B,                                                                              \
        const uint8_t *HAPLA_RESTRICT z, const double *HAPLA_RESTRICT p,                    \
        const int64_t *HAPLA_RESTRICT c, const uint8_t *HAPLA_RESTRICT use,                 \
        const double *HAPLA_RESTRICT q, const double *HAPLA_RESTRICT se,                    \
        const double *HAPLA_RESTRICT ss, int64_t step_stride,                               \
        int64_t W, int64_t K, double *HAPLA_RESTRICT ll_out                                 \
    ) {                                                                                     \
        const int BM = (NB) * 4;                                                            \
        double ql[256], f_arr[256][(NB) * 4], ll[(NB) * 4];                                 \
        for (int64_t k = 0; k < K; k++) ql[k] = q[k];                                       \
        for (int j = 0; j < BM; j++) ll[j] = 0.0;                                           \
        const double *pw = NULL;                                                            \
        if (use[0]) {                                                                       \
            int64_t c0 = c[0], kw = c[1] - c0;                                              \
            if (kw > 255) kw = 255;                                                         \
            uint8_t a = z[0];                                                               \
            if ((int64_t)a < kw) pw = p + (c0 + (int64_t)a) * K;                            \
            else if (a != 255) return -1;                                                   \
        }                                                                                   \
        double sum0 = 0.0;                                                                  \
        for (int64_t k = 0; k < K; k++) {                                                   \
            double fk = ql[k] * (pw != NULL ? pw[k] : 1.0);                                 \
            sum0 += fk;                                                                     \
            __m256d vf = _mm256_set1_pd(fk);                                                \
            for (int v = 0; v < (NB); v++) _mm256_storeu_pd(f_arr[k] + v * 4, vf);          \
        }                                                                                   \
        if (!(sum0 >= 1e-140)) return -1;                                                   \
        __m256d vsum[NB];                                                                   \
        if (!(sum0 >= 1e-50)) {                                                             \
            double inv = 1.0 / sum0, l0 = log(sum0);                                        \
            for (int j = 0; j < BM; j++) ll[j] = l0;                                        \
            for (int v = 0; v < (NB); v++) vsum[v] = _mm256_set1_pd(1.0);                   \
            __m256d vi = _mm256_set1_pd(inv);                                               \
            for (int64_t k = 0; k < K; k++) {                                               \
                for (int v = 0; v < (NB); v++) {                                            \
                    _mm256_storeu_pd(f_arr[k] + v * 4,                                      \
                        _mm256_mul_pd(_mm256_loadu_pd(f_arr[k] + v * 4), vi));              \
                }                                                                           \
            }                                                                               \
        } else {                                                                            \
            for (int v = 0; v < (NB); v++) vsum[v] = _mm256_set1_pd(sum0);                  \
        }                                                                                   \
        const __m256d v_th = _mm256_set1_pd(1e-50);                                         \
        for (int64_t w = 1; w < W; w++) {                                                   \
            pw = NULL;                                                                      \
            if (use[w]) {                                                                   \
                int64_t cw = c[w], kw = c[w + 1] - cw;                                      \
                if (kw > 255) kw = 255;                                                     \
                uint8_t a = z[w];                                                           \
                if ((int64_t)a < kw) pw = p + (cw + (int64_t)a) * K;                        \
                else if (a != 255) return -1;                                               \
            }                                                                               \
            if (w + 4 < W && use[w + 4]) {                                                  \
                int64_t cp = c[w + 4];                                                      \
                uint8_t ap = z[w + 4];                                                      \
                if (ap != 255 && (int64_t)ap < c[w + 5] - cp)                               \
                    _mm_prefetch((const char *)(p + (cp + (int64_t)ap) * K), _MM_HINT_T0);  \
            }                                                                               \
            const double *HAPLA_RESTRICT ev = se + w * step_stride;                         \
            const double *HAPLA_RESTRICT sv = ss + w * step_stride;                         \
            __m256d ve[NB], vs[NB];                                                         \
            if ((NB) == 1 && B < 4) {                                                       \
                double e_pad[4], s_pad[4];                                                  \
                for (int j = 0; j < B; j++) { e_pad[j] = ev[j]; s_pad[j] = sv[j]; }         \
                for (int j = B; j < 4; j++) { e_pad[j] = ev[0]; s_pad[j] = sv[0]; }         \
                ve[0] = _mm256_loadu_pd(e_pad);                                             \
                vs[0] = _mm256_mul_pd(_mm256_loadu_pd(s_pad), vsum[0]);                     \
                vsum[0] = _mm256_setzero_pd();                                              \
            } else {                                                                        \
                for (int v = 0; v < (NB); v++) {                                            \
                    ve[v] = _mm256_loadu_pd(ev + v * 4);                                    \
                    vs[v] = _mm256_mul_pd(_mm256_loadu_pd(sv + v * 4), vsum[v]);            \
                    vsum[v] = _mm256_setzero_pd();                                          \
                }                                                                           \
            }                                                                               \
            if (pw != NULL) {                                                               \
                if (HAPLA_UNLIKELY(sv[0] == 0.0)) {                                         \
                    for (int64_t k = 0; k < K; k++) {                                       \
                        double pk = pw[k], *fk = f_arr[k];                                  \
                        for (int j = 0; j < BM; j++) {                                      \
                            double u = fk[j], nv = pk * u;                                  \
                            if (u > 0.0 && pk > 0.0 && nv < 1e-200) return -1;              \
                            fk[j] = nv;                                                     \
                        }                                                                   \
                        for (int v = 0; v < (NB); v++)                                      \
                            vsum[v] = _mm256_add_pd(vsum[v], _mm256_loadu_pd(fk + v * 4));  \
                    }                                                                       \
                } else {                                                                    \
                    for (int64_t k = 0; k < K; k++) {                                       \
                        __m256d vp = _mm256_set1_pd(pw[k]);                                 \
                        __m256d vq = _mm256_set1_pd(ql[k]);                                 \
                        double *fk = f_arr[k];                                              \
                        for (int v = 0; v < (NB); v++) {                                    \
                            __m256d vf = _mm256_mul_pd(vp, _mm256_fmadd_pd(                 \
                                vs[v], vq, _mm256_mul_pd(ve[v], _mm256_loadu_pd(fk + v * 4)))); \
                            _mm256_storeu_pd(fk + v * 4, vf);                               \
                            vsum[v] = _mm256_add_pd(vsum[v], vf);                           \
                        }                                                                   \
                    }                                                                       \
                }                                                                           \
            } else {                                                                        \
                for (int64_t k = 0; k < K; k++) {                                           \
                    __m256d vq = _mm256_set1_pd(ql[k]);                                     \
                    double *fk = f_arr[k];                                                  \
                    for (int v = 0; v < (NB); v++) {                                        \
                        __m256d vf = _mm256_fmadd_pd(                                       \
                            vs[v], vq, _mm256_mul_pd(ve[v], _mm256_loadu_pd(fk + v * 4)));  \
                        _mm256_storeu_pd(fk + v * 4, vf);                                   \
                        vsum[v] = _mm256_add_pd(vsum[v], vf);                               \
                    }                                                                       \
                }                                                                           \
            }                                                                               \
            __m256d vbad = _mm256_cmp_pd(vsum[0], v_th, _CMP_NGE_UQ);                       \
            for (int v = 1; v < (NB); v++) {                                                \
                vbad = _mm256_or_pd(vbad, _mm256_cmp_pd(vsum[v], v_th, _CMP_NGE_UQ));       \
            }                                                                               \
            if (_mm256_movemask_pd(vbad)) {                                                 \
                double s_tmp[(NB) * 4], inv_tmp[(NB) * 4];                                  \
                for (int v = 0; v < (NB); v++) _mm256_storeu_pd(s_tmp + v * 4, vsum[v]);    \
                for (int j = 0; j < BM; j++) {                                              \
                    if (!(s_tmp[j] >= 1e-140)) return -1;                                   \
                    inv_tmp[j] = 1.0 / s_tmp[j];                                            \
                    ll[j] += log(s_tmp[j]);                                                 \
                }                                                                           \
                __m256d vi[NB];                                                             \
                for (int v = 0; v < (NB); v++) {                                            \
                    vi[v] = _mm256_loadu_pd(inv_tmp + v * 4);                               \
                    vsum[v] = _mm256_set1_pd(1.0);                                          \
                }                                                                           \
                for (int64_t k = 0; k < K; k++) {                                           \
                    double *fk = f_arr[k];                                                  \
                    for (int v = 0; v < (NB); v++) {                                        \
                        _mm256_storeu_pd(fk + v * 4,                                        \
                            _mm256_mul_pd(_mm256_loadu_pd(fk + v * 4), vi[v]));             \
                    }                                                                       \
                }                                                                           \
            }                                                                               \
        }                                                                                   \
        double s_end[(NB) * 4];                                                             \
        for (int v = 0; v < (NB); v++) _mm256_storeu_pd(s_end + v * 4, vsum[v]);            \
        for (int j = 0; j < B; j++) ll_out[j] = ll[j] + log(s_end[j]);                      \
        return 0;                                                                           \
    }

    HAPLA_DEFINE_MAP_BATCH_AVX2(1)
    HAPLA_DEFINE_MAP_BATCH_AVX2(2)
    HAPLA_DEFINE_MAP_BATCH_AVX2(4)
    #endif

    #if HAPLA_AVX512
    // AVX-512 multi-time forward pass: NB=1 (B=8) and NB=2 (B=16)
    #define HAPLA_DEFINE_MAP_BATCH_AVX512(NB)                                               \
    HAPLA_TARGET_AVX512                                                                     \
    static int hapla_map_fwd_batch_avx512_v##NB(                                            \
        int B,                                                                              \
        const uint8_t *HAPLA_RESTRICT z, const double *HAPLA_RESTRICT p,                    \
        const int64_t *HAPLA_RESTRICT c, const uint8_t *HAPLA_RESTRICT use,                 \
        const double *HAPLA_RESTRICT q, const double *HAPLA_RESTRICT se,                    \
        const double *HAPLA_RESTRICT ss, int64_t step_stride,                               \
        int64_t W, int64_t K, double *HAPLA_RESTRICT ll_out                                 \
    ) {                                                                                     \
        const int BM = (NB) * 8;                                                            \
        double ql[256], f_arr[256][(NB) * 8], ll[(NB) * 8];                                 \
        for (int64_t k = 0; k < K; k++) ql[k] = q[k];                                       \
        for (int j = 0; j < BM; j++) ll[j] = 0.0;                                           \
        const double *pw = NULL;                                                            \
        if (use[0]) {                                                                       \
            int64_t c0 = c[0], kw = c[1] - c0;                                              \
            if (kw > 255) kw = 255;                                                         \
            uint8_t a = z[0];                                                               \
            if ((int64_t)a < kw) pw = p + (c0 + (int64_t)a) * K;                            \
            else if (a != 255) return -1;                                                   \
        }                                                                                   \
        double sum0 = 0.0;                                                                  \
        for (int64_t k = 0; k < K; k++) {                                                   \
            double fk = ql[k] * (pw != NULL ? pw[k] : 1.0);                                 \
            sum0 += fk;                                                                     \
            __m512d vf = _mm512_set1_pd(fk);                                                \
            for (int v = 0; v < (NB); v++) _mm512_storeu_pd(f_arr[k] + v * 8, vf);          \
        }                                                                                   \
        if (!(sum0 >= 1e-140)) return -1;                                                   \
        __m512d vsum[NB];                                                                   \
        if (!(sum0 >= 1e-50)) {                                                             \
            double inv = 1.0 / sum0, l0 = log(sum0);                                        \
            for (int j = 0; j < BM; j++) ll[j] = l0;                                        \
            for (int v = 0; v < (NB); v++) vsum[v] = _mm512_set1_pd(1.0);                   \
            __m512d vi = _mm512_set1_pd(inv);                                               \
            for (int64_t k = 0; k < K; k++) {                                               \
                for (int v = 0; v < (NB); v++) {                                            \
                    _mm512_storeu_pd(f_arr[k] + v * 8,                                      \
                        _mm512_mul_pd(_mm512_loadu_pd(f_arr[k] + v * 8), vi));              \
                }                                                                           \
            }                                                                               \
        } else {                                                                            \
            for (int v = 0; v < (NB); v++) vsum[v] = _mm512_set1_pd(sum0);                  \
        }                                                                                   \
        const __m512d v_th = _mm512_set1_pd(1e-50);                                         \
        for (int64_t w = 1; w < W; w++) {                                                   \
            pw = NULL;                                                                      \
            if (use[w]) {                                                                   \
                int64_t cw = c[w], kw = c[w + 1] - cw;                                      \
                if (kw > 255) kw = 255;                                                     \
                uint8_t a = z[w];                                                           \
                if ((int64_t)a < kw) pw = p + (cw + (int64_t)a) * K;                        \
                else if (a != 255) return -1;                                               \
            }                                                                               \
            if (w + 4 < W && use[w + 4]) {                                                  \
                int64_t cp = c[w + 4];                                                      \
                uint8_t ap = z[w + 4];                                                      \
                if (ap != 255 && (int64_t)ap < c[w + 5] - cp)                               \
                    _mm_prefetch((const char *)(p + (cp + (int64_t)ap) * K), _MM_HINT_T0);  \
            }                                                                               \
            const double *HAPLA_RESTRICT ev = se + w * step_stride;                         \
            const double *HAPLA_RESTRICT sv = ss + w * step_stride;                         \
            __m512d ve[NB], vs[NB];                                                         \
            for (int v = 0; v < (NB); v++) {                                                \
                ve[v] = _mm512_loadu_pd(ev + v * 8);                                        \
                vs[v] = _mm512_mul_pd(_mm512_loadu_pd(sv + v * 8), vsum[v]);                \
                vsum[v] = _mm512_setzero_pd();                                              \
            }                                                                               \
            if (pw != NULL) {                                                               \
                if (HAPLA_UNLIKELY(sv[0] == 0.0)) {                                         \
                    for (int64_t k = 0; k < K; k++) {                                       \
                        double pk = pw[k], *fk = f_arr[k];                                  \
                        for (int j = 0; j < BM; j++) {                                      \
                            double u = fk[j], nv = pk * u;                                  \
                            if (u > 0.0 && pk > 0.0 && nv < 1e-200) return -1;              \
                            fk[j] = nv;                                                     \
                        }                                                                   \
                        for (int v = 0; v < (NB); v++)                                      \
                            vsum[v] = _mm512_add_pd(vsum[v], _mm512_loadu_pd(fk + v * 8));  \
                    }                                                                       \
                } else {                                                                    \
                    for (int64_t k = 0; k < K; k++) {                                       \
                        __m512d vp = _mm512_set1_pd(pw[k]);                                 \
                        __m512d vq = _mm512_set1_pd(ql[k]);                                 \
                        double *fk = f_arr[k];                                              \
                        for (int v = 0; v < (NB); v++) {                                    \
                            __m512d vf = _mm512_mul_pd(vp, _mm512_fmadd_pd(                 \
                                vs[v], vq, _mm512_mul_pd(ve[v], _mm512_loadu_pd(fk + v * 8)))); \
                            _mm512_storeu_pd(fk + v * 8, vf);                               \
                            vsum[v] = _mm512_add_pd(vsum[v], vf);                           \
                        }                                                                   \
                    }                                                                       \
                }                                                                           \
            } else {                                                                        \
                for (int64_t k = 0; k < K; k++) {                                           \
                    __m512d vq = _mm512_set1_pd(ql[k]);                                     \
                    double *fk = f_arr[k];                                                  \
                    for (int v = 0; v < (NB); v++) {                                        \
                        __m512d vf = _mm512_fmadd_pd(                                       \
                            vs[v], vq, _mm512_mul_pd(ve[v], _mm512_loadu_pd(fk + v * 8)));  \
                        _mm512_storeu_pd(fk + v * 8, vf);                                   \
                        vsum[v] = _mm512_add_pd(vsum[v], vf);                               \
                    }                                                                       \
                }                                                                           \
            }                                                                               \
            __mmask8 bad_m = _mm512_cmp_pd_mask(vsum[0], v_th, _CMP_NGE_UQ);                \
            for (int v = 1; v < (NB); v++) {                                                \
                bad_m |= _mm512_cmp_pd_mask(vsum[v], v_th, _CMP_NGE_UQ);                    \
            }                                                                               \
            if (bad_m) {                                                                    \
                double s_tmp[(NB) * 8], inv_tmp[(NB) * 8];                                  \
                for (int v = 0; v < (NB); v++) _mm512_storeu_pd(s_tmp + v * 8, vsum[v]);    \
                for (int j = 0; j < BM; j++) {                                              \
                    if (!(s_tmp[j] >= 1e-140)) return -1;                                   \
                    inv_tmp[j] = 1.0 / s_tmp[j];                                            \
                    ll[j] += log(s_tmp[j]);                                                 \
                }                                                                           \
                __m512d vi[NB];                                                             \
                for (int v = 0; v < (NB); v++) {                                            \
                    vi[v] = _mm512_loadu_pd(inv_tmp + v * 8);                               \
                    vsum[v] = _mm512_set1_pd(1.0);                                          \
                }                                                                           \
                for (int64_t k = 0; k < K; k++) {                                           \
                    double *fk = f_arr[k];                                                  \
                    for (int v = 0; v < (NB); v++) {                                        \
                        _mm512_storeu_pd(fk + v * 8,                                        \
                            _mm512_mul_pd(_mm512_loadu_pd(fk + v * 8), vi[v]));             \
                    }                                                                       \
                }                                                                           \
            }                                                                               \
        }                                                                                   \
        double s_end[(NB) * 8];                                                             \
        for (int v = 0; v < (NB); v++) _mm512_storeu_pd(s_end + v * 8, vsum[v]);            \
        for (int j = 0; j < B; j++) ll_out[j] = ll[j] + log(s_end[j]);                      \
        return 0;                                                                           \
    }
    HAPLA_DEFINE_MAP_BATCH_AVX512(1)
    HAPLA_DEFINE_MAP_BATCH_AVX512(2)
    #endif

    #if HAPLA_NEON
    // ARM64 NEON multi-time forward pass vectorized across NB = 1 (B=2), 2 (B=3..4), 4 (B=8), 8 (B=16)
    #define HAPLA_DEFINE_MAP_BATCH_NEON(NB)                                                 \
    static int hapla_map_fwd_batch_neon_v##NB(                                              \
        int B,                                                                              \
        const uint8_t *HAPLA_RESTRICT z, const double *HAPLA_RESTRICT p,                    \
        const int64_t *HAPLA_RESTRICT c, const uint8_t *HAPLA_RESTRICT use,                 \
        const double *HAPLA_RESTRICT q, const double *HAPLA_RESTRICT se,                    \
        const double *HAPLA_RESTRICT ss, int64_t step_stride,                               \
        int64_t W, int64_t K, double *HAPLA_RESTRICT ll_out                                 \
    ) {                                                                                     \
        const int BM = (NB) * 2;                                                            \
        double ql[256], f_arr[256][(NB) * 2], ll[(NB) * 2];                                 \
        for (int64_t k = 0; k < K; k++) ql[k] = q[k];                                       \
        for (int j = 0; j < BM; j++) ll[j] = 0.0;                                           \
        const double *pw = NULL;                                                            \
        if (use[0]) {                                                                       \
            int64_t c0 = c[0], kw = c[1] - c0;                                              \
            if (kw > 255) kw = 255;                                                         \
            uint8_t a = z[0];                                                               \
            if ((int64_t)a < kw) pw = p + (c0 + (int64_t)a) * K;                            \
            else if (a != 255) return -1;                                                   \
        }                                                                                   \
        double sum0 = 0.0;                                                                  \
        for (int64_t k = 0; k < K; k++) {                                                   \
            double fk = ql[k] * (pw != NULL ? pw[k] : 1.0);                                 \
            sum0 += fk;                                                                     \
            float64x2_t vf = vdupq_n_f64(fk);                                               \
            for (int v = 0; v < (NB); v++) vst1q_f64(f_arr[k] + v * 2, vf);                 \
        }                                                                                   \
        if (!(sum0 >= 1e-140)) return -1;                                                   \
        float64x2_t vsum[NB];                                                               \
        if (!(sum0 >= 1e-50)) {                                                             \
            double inv = 1.0 / sum0, l0 = log(sum0);                                        \
            for (int j = 0; j < BM; j++) ll[j] = l0;                                        \
            for (int v = 0; v < (NB); v++) vsum[v] = vdupq_n_f64(1.0);                      \
            float64x2_t vi = vdupq_n_f64(inv);                                              \
            for (int64_t k = 0; k < K; k++) {                                               \
                for (int v = 0; v < (NB); v++) {                                            \
                    vst1q_f64(f_arr[k] + v * 2, vmulq_f64(vld1q_f64(f_arr[k] + v * 2), vi));\
                }                                                                           \
            }                                                                               \
        } else {                                                                            \
            for (int v = 0; v < (NB); v++) vsum[v] = vdupq_n_f64(sum0);                     \
        }                                                                                   \
        const float64x2_t v_th = vdupq_n_f64(1e-50);                                        \
        for (int64_t w = 1; w < W; w++) {                                                   \
            pw = NULL;                                                                      \
            if (use[w]) {                                                                   \
                int64_t cw = c[w], kw = c[w + 1] - cw;                                      \
                if (kw > 255) kw = 255;                                                     \
                uint8_t a = z[w];                                                           \
                if ((int64_t)a < kw) pw = p + (cw + (int64_t)a) * K;                        \
                else if (a != 255) return -1;                                               \
            }                                                                               \
            if (w + 4 < W && use[w + 4]) {                                                  \
                int64_t cp = c[w + 4];                                                      \
                uint8_t ap = z[w + 4];                                                      \
                if (ap != 255 && (int64_t)ap < c[w + 5] - cp)                               \
                    __builtin_prefetch(p + (cp + (int64_t)ap) * K, 0, 3);                   \
            }                                                                               \
            const double *HAPLA_RESTRICT ev = se + w * step_stride;                         \
            const double *HAPLA_RESTRICT sv = ss + w * step_stride;                         \
            float64x2_t ve[NB], vs[NB];                                                     \
            if ((NB) == 2 && B == 3) {                                                      \
                double e_pad[4] = {ev[0], ev[1], ev[2], ev[0]};                             \
                double s_pad[4] = {sv[0], sv[1], sv[2], sv[0]};                             \
                for (int v = 0; v < 2; v++) {                                               \
                    ve[v] = vld1q_f64(e_pad + v * 2);                                       \
                    vs[v] = vmulq_f64(vld1q_f64(s_pad + v * 2), vsum[v]);                   \
                    vsum[v] = vdupq_n_f64(0.0);                                             \
                }                                                                           \
            } else {                                                                        \
                for (int v = 0; v < (NB); v++) {                                            \
                    ve[v] = vld1q_f64(ev + v * 2);                                          \
                    vs[v] = vmulq_f64(vld1q_f64(sv + v * 2), vsum[v]);                      \
                    vsum[v] = vdupq_n_f64(0.0);                                             \
                }                                                                           \
            }                                                                               \
            if (pw != NULL) {                                                               \
                if (HAPLA_UNLIKELY(sv[0] == 0.0)) {                                         \
                    for (int64_t k = 0; k < K; k++) {                                       \
                        double pk = pw[k], *fk = f_arr[k];                                  \
                        for (int j = 0; j < BM; j++) {                                      \
                            double u = fk[j], nv = pk * u;                                  \
                            if (u > 0.0 && pk > 0.0 && nv < 1e-200) return -1;              \
                            fk[j] = nv;                                                     \
                        }                                                                   \
                        for (int v = 0; v < (NB); v++)                                      \
                            vsum[v] = vaddq_f64(vsum[v], vld1q_f64(fk + v * 2));            \
                    }                                                                       \
                } else {                                                                    \
                    for (int64_t k = 0; k < K; k++) {                                       \
                        float64x2_t vp = vdupq_n_f64(pw[k]);                                \
                        float64x2_t vq = vdupq_n_f64(ql[k]);                                \
                        double *fk = f_arr[k];                                              \
                        for (int v = 0; v < (NB); v++) {                                    \
                            float64x2_t vf = vmulq_f64(vp, vfmaq_f64(                       \
                                vmulq_f64(ve[v], vld1q_f64(fk + v * 2)), vs[v], vq));       \
                            vst1q_f64(fk + v * 2, vf);                                      \
                            vsum[v] = vaddq_f64(vsum[v], vf);                               \
                        }                                                                   \
                    }                                                                       \
                }                                                                           \
            } else {                                                                        \
                for (int64_t k = 0; k < K; k++) {                                           \
                    float64x2_t vq = vdupq_n_f64(ql[k]);                                    \
                    double *fk = f_arr[k];                                                  \
                    for (int v = 0; v < (NB); v++) {                                        \
                        float64x2_t vf = vfmaq_f64(                                         \
                            vmulq_f64(ve[v], vld1q_f64(fk + v * 2)), vs[v], vq);            \
                        vst1q_f64(fk + v * 2, vf);                                          \
                        vsum[v] = vaddq_f64(vsum[v], vf);                                   \
                    }                                                                       \
                }                                                                           \
            }                                                                               \
            uint64x2_t vbad = vreinterpretq_u64_u32(vmvnq_u32(                              \
                vreinterpretq_u32_u64(vcgeq_f64(vsum[0], v_th))));                          \
            for (int v = 1; v < (NB); v++) {                                                \
                vbad = vorrq_u64(vbad, vreinterpretq_u64_u32(vmvnq_u32(                     \
                    vreinterpretq_u32_u64(vcgeq_f64(vsum[v], v_th)))));                     \
            }                                                                               \
            if (vgetq_lane_u64(vbad, 0) | vgetq_lane_u64(vbad, 1)) {                        \
                double s_tmp[(NB) * 2], inv_tmp[(NB) * 2];                                  \
                for (int v = 0; v < (NB); v++) vst1q_f64(s_tmp + v * 2, vsum[v]);           \
                for (int j = 0; j < BM; j++) {                                              \
                    if (!(s_tmp[j] >= 1e-140)) return -1;                                   \
                    inv_tmp[j] = 1.0 / s_tmp[j];                                            \
                    ll[j] += log(s_tmp[j]);                                                 \
                }                                                                           \
                float64x2_t vi[NB];                                                         \
                for (int v = 0; v < (NB); v++) {                                            \
                    vi[v] = vld1q_f64(inv_tmp + v * 2);                                     \
                    vsum[v] = vdupq_n_f64(1.0);                                             \
                }                                                                           \
                for (int64_t k = 0; k < K; k++) {                                           \
                    double *fk = f_arr[k];                                                  \
                    for (int v = 0; v < (NB); v++) {                                        \
                        vst1q_f64(fk + v * 2, vmulq_f64(vld1q_f64(fk + v * 2), vi[v]));     \
                    }                                                                       \
                }                                                                           \
            }                                                                               \
        }                                                                                   \
        double s_end[(NB) * 2];                                                             \
        for (int v = 0; v < (NB); v++) vst1q_f64(s_end + v * 2, vsum[v]);                   \
        for (int j = 0; j < B; j++) ll_out[j] = ll[j] + log(s_end[j]);                      \
        return 0;                                                                           \
    }
    HAPLA_DEFINE_MAP_BATCH_NEON(1)
    HAPLA_DEFINE_MAP_BATCH_NEON(2)
    HAPLA_DEFINE_MAP_BATCH_NEON(4)
    HAPLA_DEFINE_MAP_BATCH_NEON(8)
    #endif

    static inline int hapla_map_fwd_batch_dispatch(
        int B,
        const uint8_t *HAPLA_RESTRICT z, const double *HAPLA_RESTRICT p,
        const int64_t *HAPLA_RESTRICT c, const uint8_t *HAPLA_RESTRICT use,
        const double *HAPLA_RESTRICT q, const double *HAPLA_RESTRICT se,
        const double *HAPLA_RESTRICT ss, int64_t step_stride,
        int64_t W, int64_t K, double *HAPLA_RESTRICT ll_out
    ) {
        #if HAPLA_AVX512
        if (hapla_has_avx512()) {
            if (B == 16) return hapla_map_fwd_batch_avx512_v2(
                16, z, p, c, use, q, se, ss, step_stride, W, K, ll_out);
            if (B == 8) return hapla_map_fwd_batch_avx512_v1(
                8, z, p, c, use, q, se, ss, step_stride, W, K, ll_out);
        }
        #endif
        #if HAPLA_AVX2_FMA
        if (B >= 2 && hapla_has_avx2_fma()) {
            if (B == 16) return hapla_map_fwd_batch_avx2_v4(
                16, z, p, c, use, q, se, ss, step_stride, W, K, ll_out);
            if (B == 8) return hapla_map_fwd_batch_avx2_v2(
                8, z, p, c, use, q, se, ss, step_stride, W, K, ll_out);
            if (B <= 4) return hapla_map_fwd_batch_avx2_v1(
                B, z, p, c, use, q, se, ss, step_stride, W, K, ll_out);
        }
        #elif HAPLA_NEON
        if (B >= 2) {
            if (B == 16) return hapla_map_fwd_batch_neon_v8(
                16, z, p, c, use, q, se, ss, step_stride, W, K, ll_out);
            if (B == 8) return hapla_map_fwd_batch_neon_v4(
                8, z, p, c, use, q, se, ss, step_stride, W, K, ll_out);
            if (B >= 3 && B <= 4) return hapla_map_fwd_batch_neon_v2(
                B, z, p, c, use, q, se, ss, step_stride, W, K, ll_out);
            if (B == 2) return hapla_map_fwd_batch_neon_v1(
                2, z, p, c, use, q, se, ss, step_stride, W, K, ll_out);
        }
        #endif
        return hapla_map_fwd_batch_base(B, z, p, c, use, q, se, ss, step_stride, W, K, ll_out);
    }

    // Division-free formatting for uint8 paths and float64 posteriors (portable + SSE2 / NEON)
    #if HAPLA_SSE2
    static size_t hapla_fmt_u8_rows_sse2(
        const uint8_t *HAPLA_RESTRICT D,
        int64_t r0,
        int64_t r1,
        int64_t W,
        uint8_t *HAPLA_RESTRICT buf
    ) {
        size_t n = 0;
        const __m128i v9 = _mm_set1_epi8(9);
        const __m128i v48 = _mm_set1_epi8(48);
        const __m128i v32 = _mm_set1_epi8(32);
        for (int64_t i = r0; i < r1; i++) {
            const uint8_t *HAPLA_RESTRICT row = D + i * W;
            int64_t w = 0;
            while (w + 16 < W) {
                __m128i v = _mm_loadu_si128((const __m128i *)(row + w));
                if (_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_max_epu8(v, v9), v9)) == 0xFFFF) {
                    __m128i dig = _mm_add_epi8(v, v48);
                    _mm_storeu_si128((__m128i *)(buf + n), _mm_unpacklo_epi8(dig, v32));
                    _mm_storeu_si128((__m128i *)(buf + n + 16), _mm_unpackhi_epi8(dig, v32));
                    n += 32;
                    w += 16;
                } else {
                    for (int t = 0; t < 16; t++, w++) {
                        unsigned int val = row[w];
                        if (val < 10) {
                            buf[n++] = (uint8_t)(48 + val);
                        } else if (val < 100) {
                            buf[n++] = (uint8_t)HAPLA_DIGITS2[2 * val];
                            buf[n++] = (uint8_t)HAPLA_DIGITS2[2 * val + 1];
                        } else {
                            unsigned int h = val / 100;
                            unsigned int rem = val - h * 100;
                            buf[n++] = (uint8_t)(48 + h);
                            buf[n++] = (uint8_t)HAPLA_DIGITS2[2 * rem];
                            buf[n++] = (uint8_t)HAPLA_DIGITS2[2 * rem + 1];
                        }
                        buf[n++] = 32;
                    }
                }
            }
            for (; w < W; w++) {
                unsigned int val = row[w];
                if (val < 10) {
                    buf[n++] = (uint8_t)(48 + val);
                } else if (val < 100) {
                    buf[n++] = (uint8_t)HAPLA_DIGITS2[2 * val];
                    buf[n++] = (uint8_t)HAPLA_DIGITS2[2 * val + 1];
                } else {
                    unsigned int h = val / 100;
                    unsigned int rem = val - h * 100;
                    buf[n++] = (uint8_t)(48 + h);
                    buf[n++] = (uint8_t)HAPLA_DIGITS2[2 * rem];
                    buf[n++] = (uint8_t)HAPLA_DIGITS2[2 * rem + 1];
                }
                buf[n++] = (w + 1 == W) ? 10 : 32;
            }
        }
        return n;
    }
    #elif HAPLA_NEON
    static size_t hapla_fmt_u8_rows_neon(
        const uint8_t *HAPLA_RESTRICT D,
        int64_t r0,
        int64_t r1,
        int64_t W,
        uint8_t *HAPLA_RESTRICT buf
    ) {
        size_t n = 0;
        const uint8x16_t v48 = vdupq_n_u8(48);
        const uint8x16_t v32 = vdupq_n_u8(32);
        for (int64_t i = r0; i < r1; i++) {
            const uint8_t *HAPLA_RESTRICT row = D + i * W;
            int64_t w = 0;
            while (w + 16 < W) {
                uint8x16_t v = vld1q_u8(row + w);
                if (vmaxvq_u8(v) <= 9) {
                    uint8x16x2_t out = { { vaddq_u8(v, v48), v32 } };
                    vst2q_u8(buf + n, out);
                    n += 32;
                    w += 16;
                } else {
                    for (int t = 0; t < 16; t++, w++) {
                        unsigned int val = row[w];
                        if (val < 10) {
                            buf[n++] = (uint8_t)(48 + val);
                        } else if (val < 100) {
                            buf[n++] = (uint8_t)HAPLA_DIGITS2[2 * val];
                            buf[n++] = (uint8_t)HAPLA_DIGITS2[2 * val + 1];
                        } else {
                            unsigned int h = val / 100;
                            unsigned int rem = val - h * 100;
                            buf[n++] = (uint8_t)(48 + h);
                            buf[n++] = (uint8_t)HAPLA_DIGITS2[2 * rem];
                            buf[n++] = (uint8_t)HAPLA_DIGITS2[2 * rem + 1];
                        }
                        buf[n++] = 32;
                    }
                }
            }
            for (; w < W; w++) {
                unsigned int val = row[w];
                if (val < 10) {
                    buf[n++] = (uint8_t)(48 + val);
                } else if (val < 100) {
                    buf[n++] = (uint8_t)HAPLA_DIGITS2[2 * val];
                    buf[n++] = (uint8_t)HAPLA_DIGITS2[2 * val + 1];
                } else {
                    unsigned int h = val / 100;
                    unsigned int rem = val - h * 100;
                    buf[n++] = (uint8_t)(48 + h);
                    buf[n++] = (uint8_t)HAPLA_DIGITS2[2 * rem];
                    buf[n++] = (uint8_t)HAPLA_DIGITS2[2 * rem + 1];
                }
                buf[n++] = (w + 1 == W) ? 10 : 32;
            }
        }
        return n;
    }
    #endif

    static inline size_t hapla_fmt_u8_rows(
        const uint8_t *HAPLA_RESTRICT D,
        int64_t r0,
        int64_t r1,
        int64_t W,
        uint8_t *HAPLA_RESTRICT buf
    ) {
        #if HAPLA_SSE2
        if (W >= 17) {
            return hapla_fmt_u8_rows_sse2(D, r0, r1, W, buf);
        }
        #elif HAPLA_NEON
        if (W >= 17) {
            return hapla_fmt_u8_rows_neon(D, r0, r1, W, buf);
        }
        #endif
        size_t n = 0;
        for (int64_t i = r0; i < r1; i++) {
            const uint8_t *HAPLA_RESTRICT row = D + i * W;
            for (int64_t w = 0; w < W; w++) {
                unsigned int val = row[w];
                if (val < 10) {
                    buf[n++] = (uint8_t)(48 + val);
                } else if (val < 100) {
                    buf[n++] = (uint8_t)HAPLA_DIGITS2[2 * val];
                    buf[n++] = (uint8_t)HAPLA_DIGITS2[2 * val + 1];
                } else {
                    unsigned int h = val / 100;
                    unsigned int rem = val - h * 100;
                    buf[n++] = (uint8_t)(48 + h);
                    buf[n++] = (uint8_t)HAPLA_DIGITS2[2 * rem];
                    buf[n++] = (uint8_t)HAPLA_DIGITS2[2 * rem + 1];
                }
                buf[n++] = (w + 1 == W) ? 10 : 32;
            }
        }
        return n;
    }

    static inline int hapla_fmt_f64_val(double x, uint8_t *buf, size_t *pos) {
        size_t n = *pos;
        if (x >= 0.999999996 && x <= 1.0) {
            buf[n++] = 49;
            *pos = n;
            return 0;
        }
        if (x == 0.0 && !signbit(x)) {
            buf[n++] = 48;
            *pos = n;
            return 0;
        }
        if (isfinite(x) && x >= 0.001 && x <= 1.0) {
            uint64_t scale;
            int ndec;
            if (x >= 0.1) {
                scale = 100000000ULL;
                ndec = 8;
            } else if (x >= 0.01) {
                scale = 1000000000ULL;
                ndec = 9;
            } else {
                scale = 10000000000ULL;
                ndec = 10;
            }
            double scaled = x * (double)scale;
            uint64_t rounded = (uint64_t)(scaled + 0.5);
            if (fabs(scaled - ((double)rounded - 0.5)) >= 1e-7) {
                if (rounded == scale) {
                    buf[n++] = 49;
                } else {
                    buf[n] = 48;
                    buf[n + 1] = 46;
                    size_t p = n + 2 + (size_t)ndec;
                    size_t end = p;
                    uint64_t v = rounded;
                    if (ndec == 8) {
                        for (int pair = 0; pair < 3; pair++) {
                            uint64_t q1 = v / 100;
                            uint64_t r1 = v - q1 * 100;
                            v = q1;
                            p -= 2;
                            buf[p] = (uint8_t)HAPLA_DIGITS2[2 * r1];
                            buf[p + 1] = (uint8_t)HAPLA_DIGITS2[2 * r1 + 1];
                        }
                        p -= 2;
                        buf[p] = (uint8_t)HAPLA_DIGITS2[2 * v];
                        buf[p + 1] = (uint8_t)HAPLA_DIGITS2[2 * v + 1];
                    } else if (ndec == 9) {
                        for (int pair = 0; pair < 4; pair++) {
                            uint64_t q1 = v / 100;
                            uint64_t r1 = v - q1 * 100;
                            v = q1;
                            p -= 2;
                            buf[p] = (uint8_t)HAPLA_DIGITS2[2 * r1];
                            buf[p + 1] = (uint8_t)HAPLA_DIGITS2[2 * r1 + 1];
                        }
                        buf[n + 2] = (uint8_t)(48 + v);
                    } else {
                        for (int pair = 0; pair < 4; pair++) {
                            uint64_t q1 = v / 100;
                            uint64_t r1 = v - q1 * 100;
                            v = q1;
                            p -= 2;
                            buf[p] = (uint8_t)HAPLA_DIGITS2[2 * r1];
                            buf[p + 1] = (uint8_t)HAPLA_DIGITS2[2 * r1 + 1];
                        }
                        p -= 2;
                        buf[p] = (uint8_t)HAPLA_DIGITS2[2 * v];
                        buf[p + 1] = (uint8_t)HAPLA_DIGITS2[2 * v + 1];
                    }
                    while (buf[end - 1] == 48) end--;
                    if (buf[end - 1] == 46) end--;
                    n = end;
                }
                *pos = n;
                return 0;
            }
        }
        int digits = snprintf((char *)(buf + n), 32, "%.8g", x);
        if (digits < 0 || digits >= 32) return 1;
        *pos = n + (size_t)digits;
        return 0;
    }

    static inline int hapla_fmt_f64_rows(
        const double *HAPLA_RESTRICT P, int64_t r0, int64_t r1, int64_t W,
        uint8_t *HAPLA_RESTRICT buf, size_t *out_len
    ) {
        size_t n = 0;
        for (int64_t r = r0; r < r1; r++) {
            const double *row = P + r * W;
            for (int64_t w = 0; w < W; w++) {
                if (hapla_fmt_f64_val(row[w], buf, &n) != 0) return 1;
                buf[n++] = (w + 1 == W) ? 10 : 32;
            }
        }
        *out_len = n;
        return 0;
    }

    static inline size_t hapla_fmt_u8_cols(
        const uint8_t *HAPLA_RESTRICT row,
        int64_t w0,
        int64_t w1,
        int64_t W,
        uint8_t *HAPLA_RESTRICT buf
    ) {
        size_t n = hapla_fmt_u8_rows(row + w0, 0, 1, w1 - w0, buf);
        if (w1 < W && n > 0) buf[n - 1] = 32;
        return n;
    }

    static inline int hapla_fmt_f64_cols(
        const double *HAPLA_RESTRICT row,
        int64_t w0,
        int64_t w1,
        int64_t W,
        uint8_t *HAPLA_RESTRICT buf,
        size_t *out_len
    ) {
        size_t n = 0;
        for (int64_t w = w0; w < w1; w++) {
            if (hapla_fmt_f64_val(row[w], buf, &n) != 0) return 1;
            buf[n++] = (w + 1 == W) ? 10 : 32;
        }
        *out_len = n;
        return 0;
    }

    // Lazy-rescaled single-rate forward/backward (portable scalar + AVX2+FMA)
    static int hapla_fb_lazy_base(
        int var_mode,
        const double *HAPLA_RESTRICT S, double shift_sum,
        double *HAPLA_RESTRICT F, double *HAPLA_RESTRICT c_post,
        int64_t *HAPLA_RESTRICT resc_w, double *HAPLA_RESTRICT resc_inv,
        const double *HAPLA_RESTRICT q, double *HAPLA_RESTRICT G_out,
        double *HAPLA_RESTRICT count, uint8_t *HAPLA_RESTRICT D_out,
        double *HAPLA_RESTRICT P_out, const uint8_t *HAPLA_RESTRICT act,
        int64_t W, int64_t K,
        double e_const, double s_const,
        const double *HAPLA_RESTRICT step_e, const double *HAPLA_RESTRICT step_s,
        double *HAPLA_RESTRICT ll_out
    ) {
        double ql[256], f[256];
        for (int64_t k = 0; k < K; k++) ql[k] = q[k];
        double sum_f = 0.0, ll = 0.0;
        for (int64_t k = 0; k < K; k++) {
            double fk0 = S[k] * ql[k];
            f[k] = fk0;
            sum_f += fk0;
        }
        if (!(sum_f >= 1e-140)) return -1;
        if (!(sum_f >= 1e-50)) {
            double inv0 = 1.0 / sum_f;
            ll = log(sum_f);
            sum_f = 1.0;
            for (int64_t k = 0; k < K; k++) f[k] *= inv0;
        }
        int64_t n_resc = 0;
        if (G_out == NULL && D_out == NULL) {
            for (int64_t w = 1; w < W; w++) {
                const double *HAPLA_RESTRICT sw = S + w * K;
                double e = var_mode ? step_e[w] : e_const;
                double s = var_mode ? step_s[w] : s_const;
                double s_sum = s * sum_f;
                int zero_step = var_mode && (s == 0.0);
                sum_f = 0.0;
                for (int64_t k = 0; k < K; k++) {
                    double u = e * f[k] + s_sum * ql[k];
                    double fk = sw[k] * u;
                    if (zero_step && u > 0.0 && sw[k] > 0.0 && fk < 1e-200) return -1;
                    f[k] = fk;
                    sum_f += fk;
                }
                if (!(sum_f >= 1e-50)) {
                    if (!(sum_f >= 1e-140)) return -1;
                    double inv = 1.0 / sum_f;
                    ll += log(sum_f);
                    sum_f = 1.0;
                    for (int64_t k = 0; k < K; k++) f[k] *= inv;
                }
            }
            *ll_out = shift_sum + (ll + log(sum_f));
            return 0;
        }
        for (int64_t k = 0; k < K; k++) F[k] = f[k];
        if (count != NULL) c_post[0] = sum_f;
        for (int64_t w = 1; w < W; w++) {
            const double *HAPLA_RESTRICT sw = S + w * K;
            double *HAPLA_RESTRICT fw = F + w * K;
            double e = var_mode ? step_e[w] : e_const;
            double s = var_mode ? step_s[w] : s_const;
            double s_sum = s * sum_f;
            int zero_step = var_mode && (s == 0.0);
            sum_f = 0.0;
            for (int64_t k = 0; k < K; k++) {
                double u = e * f[k] + s_sum * ql[k];
                double fk = sw[k] * u;
                if (zero_step && u > 0.0 && sw[k] > 0.0 && fk < 1e-200) return -1;
                f[k] = fk;
                sum_f += fk;
            }
            if (!(sum_f >= 1e-50)) {
                if (!(sum_f >= 1e-140)) return -1;
                double inv = 1.0 / sum_f;
                resc_inv[n_resc] = inv;
                resc_w[n_resc++] = w;
                ll += log(sum_f);
                sum_f = 1.0;
                for (int64_t k = 0; k < K; k++) f[k] *= inv;
            }
            for (int64_t k = 0; k < K; k++) fw[k] = f[k];
            if (count != NULL) c_post[w] = sum_f;
        }
        *ll_out = shift_sum + (ll + log(sum_f));
        double b[256], v[256], c_acc[256];
        double inv_e = 1.0 / sum_f;
        for (int64_t k = 0; k < K; k++) { b[k] = inv_e; c_acc[k] = 0.0; }
        int64_t next_resc = n_resc - 1;
        int64_t next_rw = next_resc >= 0 ? resc_w[next_resc] : -1;
        for (int64_t w = W - 1; w >= 1; w--) {
            const double *HAPLA_RESTRICT fw = F + w * K;
            const double *HAPLA_RESTRICT sw = S + w * K;
            double e = var_mode ? step_e[w] : e_const;
            double s = var_mode ? step_s[w] : s_const;
            int is_rw = (w == next_rw);
            double ri = is_rw ? resc_inv[next_resc] : 1.0;
            double total = 0.0;
            if (D_out != NULL) {
                double best = fw[0] * b[0];
                int64_t dst = 0;
                double v0 = sw[0] * b[0];
                v[0] = v0;
                total = ql[0] * v0;
                for (int64_t k = 1; k < K; k++) {
                    double val = fw[k] * b[k];
                    if (val > best) { best = val; dst = k; }
                    double vk = sw[k] * b[k];
                    v[k] = vk;
                    total += ql[k] * vk;
                }
                D_out[w] = act != NULL ? act[dst] : (uint8_t)dst;
                if (P_out != NULL) P_out[w] = best;
            } else {
                double *HAPLA_RESTRICT go = G_out + w * K;
                double ws_c = (count != NULL)
                    ? (is_rw ? ((s * c_post[w - 1]) * ri) : (s * c_post[w - 1])) : 0.0;
                for (int64_t k = 0; k < K; k++) {
                    double bk = b[k];
                    go[k] = fw[k] * bk;
                    double vk = sw[k] * bk, qvk = ql[k] * vk;
                    v[k] = vk;
                    total += qvk;
                    if (count != NULL) c_acc[k] += ws_c * qvk;
                }
            }
            if (is_rw) {
                if (var_mode && !isfinite(total)) return -1;
                double e_sc = e * ri, st_sc = (s * total) * ri;
                for (int64_t k = 0; k < K; k++) {
                    double bk = e_sc * v[k] + st_sc;
                    if (var_mode && !(bk <= 1e140)) return -1;
                    b[k] = bk;
                }
                next_resc--;
                next_rw = next_resc >= 0 ? resc_w[next_resc] : -1;
            } else {
                double st = s * total;
                for (int64_t k = 0; k < K; k++) b[k] = e * v[k] + st;
            }
        }
        if (D_out != NULL) {
            double best = F[0] * b[0];
            int64_t dst = 0;
            for (int64_t k = 1; k < K; k++) {
                double val = F[k] * b[k];
                if (val > best) { best = val; dst = k; }
            }
            D_out[0] = act != NULL ? act[dst] : (uint8_t)dst;
            if (P_out != NULL) P_out[0] = best;
        } else {
            for (int64_t k = 0; k < K; k++) {
                double val = F[k] * b[k];
                G_out[k] = val;
                if (count != NULL) count[k] += c_acc[k] + val;
            }
        }
        return 0;
    }

    // Prefetched gather from padded scaleTable into contiguous S (Ka == K fast path)
    static inline int hapla_gather_scaled(
        const uint8_t *HAPLA_RESTRICT z, const double *HAPLA_RESTRICT scaled,
        const int64_t *HAPLA_RESTRICT c, const uint8_t *HAPLA_RESTRICT use,
        int64_t beg, int64_t W, int64_t K, int64_t K_pad,
        double *HAPLA_RESTRICT S, double *shift_sum_out, double *span_out
    ) {
        const int64_t s_stride = K_pad + 2;
        double shift_sum = 0.0, span = 0.0;
        for (int64_t w = 0; w < W; w++) {
            int64_t a = beg + w;
            #if defined(__GNUC__) || defined(__clang__)
            if (w + 4 < W) {
                int64_t ap = a + 4;
                if (use[ap] && z[ap] != 255) {
                    int64_t cp = c[ap];
                    if ((int64_t)z[ap] < c[ap + 1] - cp)
                        __builtin_prefetch(scaled + (cp + (int64_t)z[ap]) * s_stride, 0, 3);
                }
            }
            #endif
            double *sw = S + w * K;
            if (use[a] && z[a] != 255) {
                if (z[a] >= c[a + 1] - c[a]) return -1;
                const double *row = scaled + (c[a] + z[a]) * s_stride;
                double m = row[K_pad];
                if (!isfinite(m)) return -1;
                shift_sum += m;
                if (row[K_pad + 1] > span) span = row[K_pad + 1];
                memcpy(sw, row, (size_t)K * sizeof(double));
            } else {
                for (int64_t k = 0; k < K; k++) sw[k] = 1.0;
            }
        }
        *shift_sum_out = shift_sum;
        *span_out = span;
        return 0;
    }

    #if HAPLA_AVX2_FMA
    // Checkpointed K-vectorized AVX2+FMA single-rate lazy forward/backward (2 <= K <= 16)
    #define HAPLA_LAZY_LOAD_SW(SW_PTR, K4_V, KREM_V, NV_V, TMASK_V, DST_V) do {             \
        for (int _v = 0; _v < (NV_V) - 1; _v++)                                             \
            (DST_V)[_v] = _mm256_loadu_pd((SW_PTR) + 4 * _v);                               \
        if ((KREM_V) == 4) {                                                                \
            (DST_V)[(NV_V) - 1] = _mm256_loadu_pd((SW_PTR) + (K4_V));                       \
        } else {                                                                            \
            (DST_V)[(NV_V) - 1] = _mm256_maskload_pd((SW_PTR) + (K4_V), (TMASK_V));         \
        }                                                                                   \
    } while (0)

    #define HAPLA_DEFINE_FB_LAZY_AVX2(NV)                                                   \
    HAPLA_TARGET_AVX2_FMA                                                                   \
    static int hapla_fb_lazy_avx2_v##NV(                                                    \
        int var_mode,                                                                       \
        const double *HAPLA_RESTRICT S, double shift_sum,                                   \
        double *HAPLA_RESTRICT F, double *HAPLA_RESTRICT c_post,                            \
        int64_t *HAPLA_RESTRICT resc_w, double *HAPLA_RESTRICT resc_inv,                    \
        const double *HAPLA_RESTRICT q, double *HAPLA_RESTRICT G_out,                       \
        double *HAPLA_RESTRICT count, uint8_t *HAPLA_RESTRICT D_out,                        \
        double *HAPLA_RESTRICT P_out, const uint8_t *HAPLA_RESTRICT act,                    \
        int64_t W, int64_t K,                                                               \
        double e_const, double s_const,                                                     \
        const double *HAPLA_RESTRICT step_e, const double *HAPLA_RESTRICT step_s,           \
        double *HAPLA_RESTRICT ll_out                                                       \
    ) {                                                                                     \
        const int64_t K_pad = 4 * NV;                                                       \
        const int64_t K4 = (NV - 1) * 4;                                                    \
        const int k_rem = (int)(K - K4);                                                    \
        const __m256i v_tmask = hapla_tail_mask256(k_rem);                                  \
        const int64_t W_CHK = 512;                                                          \
        double q_p[4 * NV];                                                                 \
        for (int64_t k = 0; k < 4 * NV; k++) q_p[k] = k < K ? q[k] : 0.0;                   \
        __m256d vq[NV], vf[NV], vsw[NV];                                                    \
        for (int v = 0; v < NV; v++) vq[v] = _mm256_loadu_pd(q_p + 4 * v);                  \
        HAPLA_LAZY_LOAD_SW(S, K4, k_rem, NV, v_tmask, vsw);                                 \
        __m256d vs0 = _mm256_setzero_pd();                                                  \
        for (int v = 0; v < NV; v++) {                                                      \
            vf[v] = _mm256_mul_pd(vsw[v], vq[v]);                                           \
            vs0 = _mm256_add_pd(vs0, vf[v]);                                                \
        }                                                                                   \
        double sum_f = hapla_hsum256_pd(vs0), ll = 0.0;                                     \
        if (!(sum_f >= 1e-140)) return -1;                                                  \
        if (!(sum_f >= 1e-50)) {                                                            \
            double inv0 = 1.0 / sum_f;                                                      \
            ll = log(sum_f);                                                                \
            sum_f = 1.0;                                                                    \
            __m256d vi = _mm256_set1_pd(inv0);                                              \
            for (int v = 0; v < NV; v++) vf[v] = _mm256_mul_pd(vf[v], vi);                  \
        }                                                                                   \
        const int score_only = (G_out == NULL && D_out == NULL);                            \
        const int use_ckpt = (!score_only && W > W_CHK);                                    \
        const int64_t n_chk = use_ckpt ? ((W + W_CHK - 1) / W_CHK) : 1;                     \
        double *HAPLA_RESTRICT F_loc = F;                                                   \
        double *HAPLA_RESTRICT F_ck = use_ckpt ? (F + W_CHK * K_pad) : NULL;                \
        double *HAPLA_RESTRICT S_ck = use_ckpt ? (F_ck + n_chk * K_pad) : NULL;             \
        int64_t n_resc = 0;                                                                 \
        if (!score_only) {                                                                  \
            if (use_ckpt) {                                                                 \
                for (int v = 0; v < NV; v++) _mm256_storeu_pd(F_ck + 4 * v, vf[v]);         \
                S_ck[0] = sum_f;                                                            \
            } else {                                                                        \
                for (int v = 0; v < NV; v++) _mm256_storeu_pd(F_loc + 4 * v, vf[v]);        \
                if (count != NULL) c_post[0] = sum_f;                                       \
            }                                                                               \
        }                                                                                   \
        for (int64_t w = 1; w < W; w++) {                                                   \
            const double *HAPLA_RESTRICT sw = S + w * K;                                    \
            double e = var_mode ? step_e[w] : e_const;                                      \
            double s = var_mode ? step_s[w] : s_const;                                      \
            HAPLA_LAZY_LOAD_SW(sw, K4, k_rem, NV, v_tmask, vsw);                            \
            if (var_mode && s == 0.0) {                                                     \
                double fl[4 * NV];                                                          \
                for (int v = 0; v < NV; v++) _mm256_storeu_pd(fl + 4 * v, vf[v]);           \
                for (int64_t k = 0; k < K; k++) {                                           \
                    double u = e * fl[k], fk = sw[k] * u;                                   \
                    if (u > 0.0 && sw[k] > 0.0 && fk < 1e-200) return -1;                   \
                    fl[k] = fk;                                                             \
                }                                                                           \
                for (int64_t k = K; k < K_pad; k++) fl[k] = 0.0;                            \
                __m256d vac = _mm256_setzero_pd();                                          \
                for (int v = 0; v < NV; v++) {                                              \
                    vf[v] = _mm256_loadu_pd(fl + 4 * v);                                    \
                    vac = _mm256_add_pd(vac, vf[v]);                                        \
                }                                                                           \
                sum_f = hapla_hsum256_pd(vac);                                              \
            } else {                                                                        \
                __m256d ve = _mm256_set1_pd(e);                                             \
                __m256d vs = _mm256_set1_pd(s * sum_f);                                     \
                __m256d vac = _mm256_setzero_pd();                                          \
                for (int v = 0; v < NV; v++) {                                              \
                    __m256d fk = _mm256_mul_pd(vsw[v],                                      \
                        _mm256_fmadd_pd(ve, vf[v], _mm256_mul_pd(vs, vq[v])));              \
                    vf[v] = fk;                                                             \
                    vac = _mm256_add_pd(vac, fk);                                           \
                }                                                                           \
                sum_f = hapla_hsum256_pd(vac);                                              \
            }                                                                               \
            if (!(sum_f >= 1e-50)) {                                                        \
                if (!(sum_f >= 1e-140)) return -1;                                          \
                double inv = 1.0 / sum_f;                                                   \
                if (!score_only && !use_ckpt) {                                             \
                    resc_inv[n_resc] = inv;                                                 \
                    resc_w[n_resc++] = w;                                                   \
                }                                                                           \
                ll += log(sum_f);                                                           \
                sum_f = 1.0;                                                                \
                __m256d vi = _mm256_set1_pd(inv);                                           \
                for (int v = 0; v < NV; v++) vf[v] = _mm256_mul_pd(vf[v], vi);              \
            }                                                                               \
            if (!score_only) {                                                              \
                if (use_ckpt) {                                                             \
                    if (((w + 1) & (W_CHK - 1)) == 0 && w + 1 < W) {                        \
                        int64_t ck = (w + 1) >> 9;                                          \
                        double *fck = F_ck + ck * K_pad;                                    \
                        for (int v = 0; v < NV; v++) _mm256_storeu_pd(fck + 4 * v, vf[v]);  \
                        S_ck[ck] = sum_f;                                                   \
                    }                                                                       \
                } else {                                                                    \
                    double *fw = F_loc + w * K_pad;                                         \
                    for (int v = 0; v < NV; v++) _mm256_storeu_pd(fw + 4 * v, vf[v]);       \
                    if (count != NULL) c_post[w] = sum_f;                                   \
                }                                                                           \
            }                                                                               \
        }                                                                                   \
        *ll_out = shift_sum + (ll + log(sum_f));                                            \
        if (score_only) return 0;                                                           \
                                                                                            \
        __m256d vb[NV], vca[NV];                                                            \
        const __m256d v_zero = _mm256_setzero_pd();                                         \
        const __m256d v_lim = _mm256_set1_pd(1e140);                                        \
        __m256d vie = _mm256_set1_pd(1.0 / sum_f);                                          \
        for (int v = 0; v < NV; v++) { vb[v] = vie; vca[v] = v_zero; }                      \
        double cp_prev = 0.0, row_val[4 * NV];                                              \
        for (int64_t chk = n_chk - 1; chk >= 0; chk--) {                                    \
            int64_t c0 = chk * W_CHK;                                                       \
            int64_t c1 = (c0 + W_CHK < W) ? (c0 + W_CHK) : W;                               \
            if (use_ckpt) {                                                                 \
                n_resc = 0;                                                                 \
                const double *fck = F_ck + chk * K_pad;                                     \
                for (int v = 0; v < NV; v++) vf[v] = _mm256_loadu_pd(fck + 4 * v);          \
                sum_f = S_ck[chk];                                                          \
                cp_prev = sum_f;                                                            \
                int64_t w_start = c0;                                                       \
                if (chk == 0) {                                                             \
                    for (int v = 0; v < NV; v++) _mm256_storeu_pd(F_loc + 4 * v, vf[v]);    \
                    if (count != NULL) c_post[0] = sum_f;                                   \
                    w_start = 1;                                                            \
                }                                                                           \
                for (int64_t w = w_start; w < c1; w++) {                                    \
                    const double *HAPLA_RESTRICT sw = S + w * K;                            \
                    double e = var_mode ? step_e[w] : e_const;                              \
                    double s = var_mode ? step_s[w] : s_const;                              \
                    HAPLA_LAZY_LOAD_SW(sw, K4, k_rem, NV, v_tmask, vsw);                    \
                    __m256d ve = _mm256_set1_pd(e);                                         \
                    __m256d vs = _mm256_set1_pd(s * sum_f);                                 \
                    __m256d vac = _mm256_setzero_pd();                                      \
                    for (int v = 0; v < NV; v++) {                                          \
                        __m256d fk = _mm256_mul_pd(vsw[v],                                  \
                            _mm256_fmadd_pd(ve, vf[v], _mm256_mul_pd(vs, vq[v])));          \
                        vf[v] = fk;                                                         \
                        vac = _mm256_add_pd(vac, fk);                                       \
                    }                                                                       \
                    sum_f = hapla_hsum256_pd(vac);                                          \
                    if (!(sum_f >= 1e-50)) {                                                \
                        double inv = 1.0 / sum_f;                                           \
                        resc_inv[n_resc] = inv;                                             \
                        resc_w[n_resc++] = w;                                               \
                        sum_f = 1.0;                                                        \
                        __m256d vi = _mm256_set1_pd(inv);                                   \
                        for (int v = 0; v < NV; v++) vf[v] = _mm256_mul_pd(vf[v], vi);      \
                    }                                                                       \
                    int64_t lw = w - c0;                                                    \
                    double *fw = F_loc + lw * K_pad;                                        \
                    for (int v = 0; v < NV; v++) _mm256_storeu_pd(fw + 4 * v, vf[v]);       \
                    if (count != NULL) c_post[lw] = sum_f;                                  \
                }                                                                           \
            }                                                                               \
            int64_t next_resc = n_resc - 1;                                                 \
            int64_t next_rw = next_resc >= 0 ? resc_w[next_resc] : -1;                      \
            int64_t w_lo = (c0 > 0) ? c0 : 1;                                               \
            for (int64_t w = c1 - 1; w >= w_lo; w--) {                                      \
                const int64_t lw = w - c0;                                                  \
                const double *HAPLA_RESTRICT fw = F_loc + lw * K_pad;                       \
                const double *HAPLA_RESTRICT sw = S + w * K;                                \
                HAPLA_LAZY_LOAD_SW(sw, K4, k_rem, NV, v_tmask, vsw);                        \
                double e = var_mode ? step_e[w] : e_const;                                  \
                double s = var_mode ? step_s[w] : s_const;                                  \
                const int is_rw = (w == next_rw);                                           \
                const double ri = is_rw ? resc_inv[next_resc] : 1.0;                        \
                __m256d vv[NV], vtot = v_zero;                                              \
                for (int v = 0; v < NV; v++) {                                              \
                    _mm256_storeu_pd(row_val + 4 * v,                                       \
                        _mm256_mul_pd(_mm256_loadu_pd(fw + 4 * v), vb[v]));                 \
                    vv[v] = _mm256_mul_pd(vsw[v], vb[v]);                                   \
                    vtot = _mm256_fmadd_pd(vq[v], vv[v], vtot);                             \
                }                                                                           \
                double tot = hapla_hsum256_pd(vtot);                                        \
                if (count != NULL) {                                                        \
                    double cp = (lw == 0) ? cp_prev : c_post[lw - 1];                       \
                    double wsc = is_rw ? ((s * cp) * ri) : (s * cp);                        \
                    __m256d vwsc = _mm256_set1_pd(wsc);                                     \
                    for (int v = 0; v < NV; v++)                                            \
                        vca[v] = _mm256_fmadd_pd(                                           \
                            _mm256_mul_pd(vwsc, vq[v]), vv[v], vca[v]);                     \
                }                                                                           \
                if (is_rw) {                                                                \
                    if (var_mode && !isfinite(tot)) return -1;                              \
                    __m256d ve_s = _mm256_set1_pd(e * ri);                                  \
                    __m256d vst_s = _mm256_set1_pd((s * tot) * ri);                         \
                    for (int v = 0; v < NV; v++) {                                          \
                        __m256d bnew = _mm256_fmadd_pd(ve_s, vv[v], vst_s);                 \
                        if (var_mode && _mm256_movemask_pd(                                 \
                            _mm256_cmp_pd(bnew, v_lim, _CMP_NLE_UQ))) return -1;            \
                        vb[v] = bnew;                                                       \
                    }                                                                       \
                    next_resc--;                                                            \
                    next_rw = next_resc >= 0 ? resc_w[next_resc] : -1;                      \
                } else {                                                                    \
                    __m256d ve_s = _mm256_set1_pd(e);                                       \
                    __m256d vst_s = _mm256_set1_pd(s * tot);                                \
                    for (int v = 0; v < NV; v++)                                            \
                        vb[v] = _mm256_fmadd_pd(ve_s, vv[v], vst_s);                        \
                }                                                                           \
                if (D_out != NULL) {                                                        \
                    double best = row_val[0]; int64_t dst = 0;                              \
                    for (int64_t k = 1; k < K; k++)                                         \
                        if (row_val[k] > best) { best = row_val[k]; dst = k; }              \
                    D_out[w] = act != NULL ? act[dst] : (uint8_t)dst;                       \
                    if (P_out != NULL) P_out[w] = best;                                     \
                } else {                                                                    \
                    memcpy(G_out + w * K, row_val, (size_t)K * sizeof(double));             \
                }                                                                           \
            }                                                                               \
        }                                                                                   \
        double c_val[4 * NV];                                                               \
        for (int v = 0; v < NV; v++) {                                                      \
            _mm256_storeu_pd(row_val + 4 * v,                                               \
                _mm256_mul_pd(_mm256_loadu_pd(F_loc + 4 * v), vb[v]));                      \
            if (count != NULL) _mm256_storeu_pd(c_val + 4 * v, vca[v]);                     \
        }                                                                                   \
        if (count != NULL) {                                                                \
            for (int64_t k = 0; k < K; k++) count[k] += c_val[k] + row_val[k];              \
        }                                                                                   \
        if (D_out != NULL) {                                                                \
            double best = row_val[0]; int64_t dst = 0;                                      \
            for (int64_t k = 1; k < K; k++)                                                 \
                if (row_val[k] > best) { best = row_val[k]; dst = k; }                      \
            D_out[0] = act != NULL ? act[dst] : (uint8_t)dst;                               \
            if (P_out != NULL) P_out[0] = best;                                             \
        } else {                                                                            \
            memcpy(G_out, row_val, (size_t)K * sizeof(double));                             \
        }                                                                                   \
        return 0;                                                                           \
    }
    HAPLA_DEFINE_FB_LAZY_AVX2(1)
    HAPLA_DEFINE_FB_LAZY_AVX2(2)
    HAPLA_DEFINE_FB_LAZY_AVX2(3)
    HAPLA_DEFINE_FB_LAZY_AVX2(4)
    #endif

    #if HAPLA_NEON
    // Checkpointed K-vectorized ARM64 NEON lazy forward/backward (2 <= K <= 16)
    #define HAPLA_LAZY_LOAD_SW_NEON(SW_PTR, K2_V, KREM_V, NV_V, DST_V) do {                 \
        for (int _v = 0; _v < (NV_V) - 1; _v++)                                             \
            (DST_V)[_v] = vld1q_f64((SW_PTR) + 2 * _v);                                     \
        (DST_V)[(NV_V) - 1] = ((KREM_V) == 2) ? vld1q_f64((SW_PTR) + (K2_V))                \
            : vsetq_lane_f64((SW_PTR)[(K2_V)], vdupq_n_f64(0.0), 0);                        \
    } while (0)

    #define HAPLA_DEFINE_FB_LAZY_NEON(NV)                                                   \
    static int hapla_fb_lazy_neon_v##NV(                                                    \
        int var_mode,                                                                       \
        const double *HAPLA_RESTRICT S, double shift_sum,                                   \
        double *HAPLA_RESTRICT F, double *HAPLA_RESTRICT c_post,                            \
        int64_t *HAPLA_RESTRICT resc_w, double *HAPLA_RESTRICT resc_inv,                    \
        const double *HAPLA_RESTRICT q, double *HAPLA_RESTRICT G_out,                       \
        double *HAPLA_RESTRICT count, uint8_t *HAPLA_RESTRICT D_out,                        \
        double *HAPLA_RESTRICT P_out, const uint8_t *HAPLA_RESTRICT act,                    \
        int64_t W, int64_t K,                                                               \
        double e_const, double s_const,                                                     \
        const double *HAPLA_RESTRICT step_e, const double *HAPLA_RESTRICT step_s,           \
        double *HAPLA_RESTRICT ll_out                                                       \
    ) {                                                                                     \
        const int64_t K_pad = 2 * NV;                                                       \
        const int64_t K2 = (NV - 1) * 2;                                                    \
        const int k_rem = (int)(K - K2);                                                    \
        const int64_t W_CHK = 512;                                                          \
        double q_p[2 * NV];                                                                 \
        for (int64_t k = 0; k < 2 * NV; k++) q_p[k] = k < K ? q[k] : 0.0;                   \
        float64x2_t vq[NV], vf[NV], vsw[NV];                                                \
        for (int v = 0; v < NV; v++) vq[v] = vld1q_f64(q_p + 2 * v);                        \
        HAPLA_LAZY_LOAD_SW_NEON(S, K2, k_rem, NV, vsw);                                     \
        float64x2_t vs0 = vdupq_n_f64(0.0);                                                 \
        for (int v = 0; v < NV; v++) {                                                      \
            vf[v] = vmulq_f64(vsw[v], vq[v]);                                               \
            vs0 = vaddq_f64(vs0, vf[v]);                                                    \
        }                                                                                   \
        double sum_f = vaddvq_f64(vs0), ll = 0.0;                                           \
        if (!(sum_f >= 1e-140)) return -1;                                                  \
        if (!(sum_f >= 1e-50)) {                                                            \
            double inv0 = 1.0 / sum_f; ll = log(sum_f); sum_f = 1.0;                        \
            float64x2_t vi = vdupq_n_f64(inv0);                                             \
            for (int v = 0; v < NV; v++) vf[v] = vmulq_f64(vf[v], vi);                      \
        }                                                                                   \
        const int score_only = (G_out == NULL && D_out == NULL);                            \
        const int use_ckpt = (!score_only && W > W_CHK);                                    \
        const int64_t n_chk = use_ckpt ? ((W + W_CHK - 1) / W_CHK) : 1;                     \
        double *HAPLA_RESTRICT F_loc = F;                                                   \
        double *HAPLA_RESTRICT F_ck = use_ckpt ? (F + W_CHK * K_pad) : NULL;                \
        double *HAPLA_RESTRICT S_ck = use_ckpt ? (F_ck + n_chk * K_pad) : NULL;             \
        int64_t n_resc = 0;                                                                 \
        if (!score_only) {                                                                  \
            if (use_ckpt) {                                                                 \
                for (int v = 0; v < NV; v++) vst1q_f64(F_ck + 2 * v, vf[v]);                \
                S_ck[0] = sum_f;                                                            \
            } else {                                                                        \
                for (int v = 0; v < NV; v++) vst1q_f64(F_loc + 2 * v, vf[v]);               \
                if (count != NULL) c_post[0] = sum_f;                                       \
            }                                                                               \
        }                                                                                   \
        for (int64_t w = 1; w < W; w++) {                                                   \
            const double *HAPLA_RESTRICT sw = S + w * K;                                    \
            double e = var_mode ? step_e[w] : e_const;                                      \
            double s = var_mode ? step_s[w] : s_const;                                      \
            HAPLA_LAZY_LOAD_SW_NEON(sw, K2, k_rem, NV, vsw);                                \
            if (HAPLA_UNLIKELY(var_mode && s == 0.0)) {                                     \
                double fl[2 * NV];                                                          \
                for (int v = 0; v < NV; v++) vst1q_f64(fl + 2 * v, vf[v]);                  \
                for (int64_t k = 0; k < K; k++) {                                           \
                    double u = e * fl[k], fk = sw[k] * u;                                   \
                    if (u > 0.0 && sw[k] > 0.0 && fk < 1e-200) return -1;                   \
                    fl[k] = fk;                                                             \
                }                                                                           \
                for (int64_t k = K; k < K_pad; k++) fl[k] = 0.0;                            \
                float64x2_t vac = vdupq_n_f64(0.0);                                         \
                for (int v = 0; v < NV; v++) {                                              \
                    vf[v] = vld1q_f64(fl + 2 * v);                                          \
                    vac = vaddq_f64(vac, vf[v]);                                            \
                }                                                                           \
                sum_f = vaddvq_f64(vac);                                                    \
            } else {                                                                        \
                float64x2_t ve = vdupq_n_f64(e), vs = vdupq_n_f64(s * sum_f);               \
                float64x2_t vac = vdupq_n_f64(0.0);                                         \
                for (int v = 0; v < NV; v++) {                                              \
                    float64x2_t fk = vmulq_f64(vsw[v],                                      \
                        vfmaq_f64(vmulq_f64(ve, vf[v]), vs, vq[v]));                        \
                    vf[v] = fk; vac = vaddq_f64(vac, fk);                                   \
                }                                                                           \
                sum_f = vaddvq_f64(vac);                                                    \
            }                                                                               \
            if (!(sum_f >= 1e-50)) {                                                        \
                if (!(sum_f >= 1e-140)) return -1;                                          \
                double inv = 1.0 / sum_f;                                                   \
                if (!score_only && !use_ckpt) {                                             \
                    resc_inv[n_resc] = inv; resc_w[n_resc++] = w;                           \
                }                                                                           \
                ll += log(sum_f); sum_f = 1.0;                                              \
                float64x2_t vi = vdupq_n_f64(inv);                                          \
                for (int v = 0; v < NV; v++) vf[v] = vmulq_f64(vf[v], vi);                  \
            }                                                                               \
            if (!score_only) {                                                              \
                if (use_ckpt) {                                                             \
                    if (((w + 1) & (W_CHK - 1)) == 0 && w + 1 < W) {                        \
                        int64_t ck = (w + 1) >> 9;                                          \
                        double *fck = F_ck + ck * K_pad;                                    \
                        for (int v = 0; v < NV; v++) vst1q_f64(fck + 2 * v, vf[v]);         \
                        S_ck[ck] = sum_f;                                                   \
                    }                                                                       \
                } else {                                                                    \
                    double *fw = F_loc + w * K_pad;                                         \
                    for (int v = 0; v < NV; v++) vst1q_f64(fw + 2 * v, vf[v]);              \
                    if (count != NULL) c_post[w] = sum_f;                                   \
                }                                                                           \
            }                                                                               \
        }                                                                                   \
        *ll_out = shift_sum + (ll + log(sum_f));                                            \
        if (score_only) return 0;                                                           \
        float64x2_t vb[NV], vca[NV];                                                        \
        const float64x2_t v_zero = vdupq_n_f64(0.0);                                        \
        const float64x2_t v_lim = vdupq_n_f64(1e140);                                       \
        float64x2_t vie = vdupq_n_f64(1.0 / sum_f);                                         \
        for (int v = 0; v < NV; v++) { vb[v] = vie; vca[v] = v_zero; }                      \
        double cp_prev = 0.0, row_val[2 * NV];                                              \
        for (int64_t chk = n_chk - 1; chk >= 0; chk--) {                                    \
            int64_t c0 = chk * W_CHK;                                                       \
            int64_t c1 = (c0 + W_CHK < W) ? (c0 + W_CHK) : W;                               \
            if (use_ckpt) {                                                                 \
                n_resc = 0;                                                                 \
                const double *fck = F_ck + chk * K_pad;                                     \
                for (int v = 0; v < NV; v++) vf[v] = vld1q_f64(fck + 2 * v);                \
                sum_f = S_ck[chk]; cp_prev = sum_f;                                         \
                int64_t w_start = c0;                                                       \
                if (chk == 0) {                                                             \
                    for (int v = 0; v < NV; v++) vst1q_f64(F_loc + 2 * v, vf[v]);           \
                    if (count != NULL) c_post[0] = sum_f;                                   \
                    w_start = 1;                                                            \
                }                                                                           \
                for (int64_t w = w_start; w < c1; w++) {                                    \
                    const double *HAPLA_RESTRICT sw = S + w * K;                            \
                    double e = var_mode ? step_e[w] : e_const;                              \
                    double s = var_mode ? step_s[w] : s_const;                              \
                    HAPLA_LAZY_LOAD_SW_NEON(sw, K2, k_rem, NV, vsw);                        \
                    float64x2_t ve = vdupq_n_f64(e), vs = vdupq_n_f64(s * sum_f);           \
                    float64x2_t vac = vdupq_n_f64(0.0);                                     \
                    for (int v = 0; v < NV; v++) {                                          \
                        float64x2_t fk = vmulq_f64(vsw[v],                                  \
                            vfmaq_f64(vmulq_f64(ve, vf[v]), vs, vq[v]));                    \
                        vf[v] = fk; vac = vaddq_f64(vac, fk);                               \
                    }                                                                       \
                    sum_f = vaddvq_f64(vac);                                                \
                    if (!(sum_f >= 1e-50)) {                                                \
                        double inv = 1.0 / sum_f;                                           \
                        resc_inv[n_resc] = inv; resc_w[n_resc++] = w; sum_f = 1.0;          \
                        float64x2_t vi = vdupq_n_f64(inv);                                  \
                        for (int v = 0; v < NV; v++) vf[v] = vmulq_f64(vf[v], vi);          \
                    }                                                                       \
                    int64_t lw = w - c0;                                                    \
                    double *fw = F_loc + lw * K_pad;                                        \
                    for (int v = 0; v < NV; v++) vst1q_f64(fw + 2 * v, vf[v]);              \
                    if (count != NULL) c_post[lw] = sum_f;                                  \
                }                                                                           \
            }                                                                               \
            int64_t next_resc = n_resc - 1;                                                 \
            int64_t next_rw = next_resc >= 0 ? resc_w[next_resc] : -1;                      \
            int64_t w_lo = (c0 > 0) ? c0 : 1;                                               \
            for (int64_t w = c1 - 1; w >= w_lo; w--) {                                      \
                const int64_t lw = w - c0;                                                  \
                const double *HAPLA_RESTRICT fw = F_loc + lw * K_pad;                       \
                const double *HAPLA_RESTRICT sw = S + w * K;                                \
                HAPLA_LAZY_LOAD_SW_NEON(sw, K2, k_rem, NV, vsw);                            \
                double e = var_mode ? step_e[w] : e_const;                                  \
                double s = var_mode ? step_s[w] : s_const;                                  \
                const int is_rw = (w == next_rw);                                           \
                const double ri = is_rw ? resc_inv[next_resc] : 1.0;                        \
                float64x2_t vv[NV], vtot = v_zero;                                          \
                for (int v = 0; v < NV; v++) {                                              \
                    vst1q_f64(row_val + 2 * v, vmulq_f64(vld1q_f64(fw + 2 * v), vb[v]));    \
                    vv[v] = vmulq_f64(vsw[v], vb[v]);                                       \
                    vtot = vfmaq_f64(vtot, vq[v], vv[v]);                                   \
                }                                                                           \
                double tot = vaddvq_f64(vtot);                                              \
                if (count != NULL) {                                                        \
                    double cp = (lw == 0) ? cp_prev : c_post[lw - 1];                       \
                    float64x2_t vwsc = vdupq_n_f64(is_rw ? ((s * cp) * ri) : (s * cp));     \
                    for (int v = 0; v < NV; v++)                                            \
                        vca[v] = vfmaq_f64(vca[v], vmulq_f64(vwsc, vq[v]), vv[v]);          \
                }                                                                           \
                if (is_rw) {                                                                \
                    if (var_mode && !isfinite(tot)) return -1;                              \
                    float64x2_t ve_s = vdupq_n_f64(e * ri);                                 \
                    float64x2_t vst_s = vdupq_n_f64((s * tot) * ri);                        \
                    for (int v = 0; v < NV; v++) {                                          \
                        float64x2_t bnew = vfmaq_f64(vst_s, ve_s, vv[v]);                   \
                        if (var_mode) {                                                     \
                            uint64x2_t ob = vreinterpretq_u64_u32(vmvnq_u32(                \
                                vreinterpretq_u32_u64(vcleq_f64(bnew, v_lim))));            \
                            if (vgetq_lane_u64(ob, 0) | vgetq_lane_u64(ob, 1)) return -1;   \
                        }                                                                   \
                        vb[v] = bnew;                                                       \
                    }                                                                       \
                    next_resc--;                                                            \
                    next_rw = next_resc >= 0 ? resc_w[next_resc] : -1;                      \
                } else {                                                                    \
                    float64x2_t ve_s = vdupq_n_f64(e), vst_s = vdupq_n_f64(s * tot);        \
                    for (int v = 0; v < NV; v++) vb[v] = vfmaq_f64(vst_s, ve_s, vv[v]);     \
                }                                                                           \
                if (D_out != NULL) {                                                        \
                    double best = row_val[0]; int64_t dst = 0;                              \
                    for (int64_t k = 1; k < K; k++)                                         \
                        if (row_val[k] > best) { best = row_val[k]; dst = k; }              \
                    D_out[w] = act != NULL ? act[dst] : (uint8_t)dst;                       \
                    if (P_out != NULL) P_out[w] = best;                                     \
                } else {                                                                    \
                    memcpy(G_out + w * K, row_val, (size_t)K * sizeof(double));             \
                }                                                                           \
            }                                                                               \
        }                                                                                   \
        double c_val[2 * NV];                                                               \
        for (int v = 0; v < NV; v++) {                                                      \
            vst1q_f64(row_val + 2 * v, vmulq_f64(vld1q_f64(F_loc + 2 * v), vb[v]));         \
            if (count != NULL) vst1q_f64(c_val + 2 * v, vca[v]);                            \
        }                                                                                   \
        if (count != NULL) {                                                                \
            for (int64_t k = 0; k < K; k++) count[k] += c_val[k] + row_val[k];              \
        }                                                                                   \
        if (D_out != NULL) {                                                                \
            double best = row_val[0]; int64_t dst = 0;                                      \
            for (int64_t k = 1; k < K; k++)                                                 \
                if (row_val[k] > best) { best = row_val[k]; dst = k; }                      \
            D_out[0] = act != NULL ? act[dst] : (uint8_t)dst;                               \
            if (P_out != NULL) P_out[0] = best;                                             \
        } else {                                                                            \
            memcpy(G_out, row_val, (size_t)K * sizeof(double));                             \
        }                                                                                   \
        return 0;                                                                           \
    }
    HAPLA_DEFINE_FB_LAZY_NEON(1)
    HAPLA_DEFINE_FB_LAZY_NEON(2)
    HAPLA_DEFINE_FB_LAZY_NEON(3)
    HAPLA_DEFINE_FB_LAZY_NEON(4)
    HAPLA_DEFINE_FB_LAZY_NEON(5)
    HAPLA_DEFINE_FB_LAZY_NEON(6)
    HAPLA_DEFINE_FB_LAZY_NEON(7)
    HAPLA_DEFINE_FB_LAZY_NEON(8)
    #endif

    static inline int hapla_fb_lazy_dispatch(
        const double *HAPLA_RESTRICT S, double shift_sum,
        double *HAPLA_RESTRICT F, double *HAPLA_RESTRICT c_post,
        int64_t *HAPLA_RESTRICT resc_w, double *HAPLA_RESTRICT resc_inv,
        const double *HAPLA_RESTRICT q, double *HAPLA_RESTRICT G_out,
        double *HAPLA_RESTRICT count, uint8_t *HAPLA_RESTRICT D_out,
        double *HAPLA_RESTRICT P_out, const uint8_t *HAPLA_RESTRICT act,
        int64_t W, int64_t K,
        double e_const, double s_const,
        const double *HAPLA_RESTRICT step_e, const double *HAPLA_RESTRICT step_s,
        double *HAPLA_RESTRICT ll_out
    ) {
        int var_mode = (step_e != NULL);
        #if HAPLA_AVX2_FMA
        if (K >= 2 && K <= 16 && hapla_has_avx2_fma()) {
            int nv = (int)((K + 3) >> 2);
            if (nv == 1) return hapla_fb_lazy_avx2_v1(
                var_mode, S, shift_sum, F, c_post, resc_w, resc_inv, q, G_out,
                count, D_out, P_out, act, W, K, e_const, s_const, step_e, step_s, ll_out);
            if (nv == 2) return hapla_fb_lazy_avx2_v2(
                var_mode, S, shift_sum, F, c_post, resc_w, resc_inv, q, G_out,
                count, D_out, P_out, act, W, K, e_const, s_const, step_e, step_s, ll_out);
            if (nv == 3) return hapla_fb_lazy_avx2_v3(
                var_mode, S, shift_sum, F, c_post, resc_w, resc_inv, q, G_out,
                count, D_out, P_out, act, W, K, e_const, s_const, step_e, step_s, ll_out);
            return hapla_fb_lazy_avx2_v4(
                var_mode, S, shift_sum, F, c_post, resc_w, resc_inv, q, G_out,
                count, D_out, P_out, act, W, K, e_const, s_const, step_e, step_s, ll_out);
        }
        #elif HAPLA_NEON
        if (K >= 2 && K <= 16) {
            int nv = (int)((K + 1) >> 1);
            switch (nv) {
                case 1: return hapla_fb_lazy_neon_v1(
                    var_mode, S, shift_sum, F, c_post, resc_w, resc_inv, q, G_out,
                    count, D_out, P_out, act, W, K, e_const, s_const, step_e, step_s, ll_out);
                case 2: return hapla_fb_lazy_neon_v2(
                    var_mode, S, shift_sum, F, c_post, resc_w, resc_inv, q, G_out,
                    count, D_out, P_out, act, W, K, e_const, s_const, step_e, step_s, ll_out);
                case 3: return hapla_fb_lazy_neon_v3(
                    var_mode, S, shift_sum, F, c_post, resc_w, resc_inv, q, G_out,
                    count, D_out, P_out, act, W, K, e_const, s_const, step_e, step_s, ll_out);
                case 4: return hapla_fb_lazy_neon_v4(
                    var_mode, S, shift_sum, F, c_post, resc_w, resc_inv, q, G_out,
                    count, D_out, P_out, act, W, K, e_const, s_const, step_e, step_s, ll_out);
                case 5: return hapla_fb_lazy_neon_v5(
                    var_mode, S, shift_sum, F, c_post, resc_w, resc_inv, q, G_out,
                    count, D_out, P_out, act, W, K, e_const, s_const, step_e, step_s, ll_out);
                case 6: return hapla_fb_lazy_neon_v6(
                    var_mode, S, shift_sum, F, c_post, resc_w, resc_inv, q, G_out,
                    count, D_out, P_out, act, W, K, e_const, s_const, step_e, step_s, ll_out);
                case 7: return hapla_fb_lazy_neon_v7(
                    var_mode, S, shift_sum, F, c_post, resc_w, resc_inv, q, G_out,
                    count, D_out, P_out, act, W, K, e_const, s_const, step_e, step_s, ll_out);
                default: return hapla_fb_lazy_neon_v8(
                    var_mode, S, shift_sum, F, c_post, resc_w, resc_inv, q, G_out,
                    count, D_out, P_out, act, W, K, e_const, s_const, step_e, step_s, ll_out);
            }
        }
        #endif
        return hapla_fb_lazy_base(
            var_mode, S, shift_sum, F, c_post, resc_w, resc_inv, q, G_out,
            count, D_out, P_out, act, W, K, e_const, s_const, step_e, step_s, ll_out);
    }

    // Checkpointed diploid-pair forward/backward reading directly from padded scaleTable
    #define HAPLA_PAIR_CHUNK 512

    #define HAPLA_PAIR_RESOLVE(AW, P0, P1) do {                                             \
        if (use[(AW)]) {                                                                    \
            int64_t _cw = c[(AW)];                                                          \
            int64_t _kw = c[(AW) + 1] - _cw;                                                \
            if (_kw > 255) _kw = 255;                                                       \
            uint8_t _a0 = z0[(AW)], _a1 = z1[(AW)];                                         \
            if ((int64_t)_a0 < _kw) {                                                       \
                (P0) = scaled + (_cw + (int64_t)_a0) * stride;                              \
            } else if (_a0 == 255) {                                                        \
                (P0) = ones;                                                                \
            } else {                                                                        \
                return -1;                                                                  \
            }                                                                               \
            if ((int64_t)_a1 < _kw) {                                                       \
                (P1) = scaled + (_cw + (int64_t)_a1) * stride;                              \
            } else if (_a1 == 255) {                                                        \
                (P1) = ones;                                                                \
            } else {                                                                        \
                return -1;                                                                  \
            }                                                                               \
        } else {                                                                            \
            (P0) = ones; (P1) = ones;                                                       \
        }                                                                                   \
    } while (0)

    // Portable scalar pair forward (score-only when F_ckpt0 == NULL, else saves checkpoints)
    static int hapla_fb_pair_fwd_base(
        int var_mode,
        const uint8_t *HAPLA_RESTRICT z0, const uint8_t *HAPLA_RESTRICT z1,
        const double *HAPLA_RESTRICT scaled, const int64_t *HAPLA_RESTRICT c,
        const uint8_t *HAPLA_RESTRICT use, int64_t beg,
        const double *HAPLA_RESTRICT q,
        int64_t W, int64_t K, int64_t K_pad,
        const double *HAPLA_RESTRICT se, const double *HAPLA_RESTRICT ss,
        double *HAPLA_RESTRICT F_ckpt0, double *HAPLA_RESTRICT F_ckpt1,
        double *HAPLA_RESTRICT S_ckpt0, double *HAPLA_RESTRICT S_ckpt1,
        double *HAPLA_RESTRICT CP_prev0, double *HAPLA_RESTRICT CP_prev1,
        double *HAPLA_RESTRICT RI_ckpt0, double *HAPLA_RESTRICT RI_ckpt1,
        double *HAPLA_RESTRICT B0_out, double *HAPLA_RESTRICT B1_out,
        double *HAPLA_RESTRICT ll0_out, double *HAPLA_RESTRICT ll1_out
    ) {
        double ql[256], f0[256], f1[256], ones[260];
        int64_t stride = K_pad + 2;
        for (int64_t k = 0; k < K; k++) { ql[k] = q[k]; ones[k] = 1.0; }
        for (int64_t k = K; k < K_pad; k++) { ql[k] = 0.0; ones[k] = 0.0; }
        ones[K_pad] = 0.0; ones[K_pad + 1] = 0.0;
        const double *p0, *p1;
        HAPLA_PAIR_RESOLVE(beg, p0, p1);
        double sh0 = p0[K_pad], sh1 = p1[K_pad];
        double s0 = 0.0, s1 = 0.0;
        for (int64_t k = 0; k < K; k++) {
            double qk = ql[k];
            double v0 = p0[k] * qk; f0[k] = v0; s0 += v0;
            double v1 = p1[k] * qk; f1[k] = v1; s1 += v1;
        }
        if (!(s0 >= 1e-140) || !(s1 >= 1e-140)) return -1;
        double ll0 = 0.0, ll1 = 0.0;
        if (!(s0 >= 1e-50)) {
            double inv = 1.0 / s0; ll0 = log(s0); s0 = 1.0;
            for (int64_t k = 0; k < K; k++) f0[k] *= inv;
        }
        if (!(s1 >= 1e-50)) {
            double inv = 1.0 / s1; ll1 = log(s1); s1 = 1.0;
            for (int64_t k = 0; k < K; k++) f1[k] *= inv;
        }
        if (F_ckpt0 != NULL) {
            for (int64_t k = 0; k < K; k++) { F_ckpt0[k] = f0[k]; F_ckpt1[k] = f1[k]; }
            for (int64_t k = K; k < K_pad; k++) { F_ckpt0[k] = 0.0; F_ckpt1[k] = 0.0; }
            S_ckpt0[0] = s0; S_ckpt1[0] = s1;
            CP_prev0[0] = 0.0; CP_prev1[0] = 0.0;
            RI_ckpt0[0] = 0.0; RI_ckpt1[0] = 0.0;
        }
        int64_t step = var_mode ? 1 : 0;
        int64_t next_ck = HAPLA_PAIR_CHUNK, blk = 1;
        for (int64_t w = 1; w < W; w++) {
            double prev_s0 = s0, prev_s1 = s1;
            HAPLA_PAIR_RESOLVE(beg + w, p0, p1);
            sh0 += p0[K_pad]; sh1 += p1[K_pad];
            double e = se[w * step], s = ss[w * step];
            double ss0 = s * s0, ss1 = s * s1;
            double ns0 = 0.0, ns1 = 0.0;
            if (HAPLA_UNLIKELY(s == 0.0)) {
                if (p0[K_pad + 1] > 200.0 || p1[K_pad + 1] > 200.0) return -1;
                if (w == 1 || ss[(w - 1) * step] > 0.0) {
                    const double *pp0, *pp1;
                    HAPLA_PAIR_RESOLVE(beg + w - 1, pp0, pp1);
                    if (pp0[K_pad + 1] > 200.0 || pp1[K_pad + 1] > 200.0) return -1;
                }
                for (int64_t k = 0; k < K; k++) {
                    double u0 = e * f0[k], v0 = p0[k] * u0;
                    double u1 = e * f1[k], v1 = p1[k] * u1;
                    if ((u0 > 0.0 && p0[k] > 0.0 && v0 < 1e-200)
                        || (u1 > 0.0 && p1[k] > 0.0 && v1 < 1e-200)) return -1;
                    f0[k] = v0; ns0 += v0;
                    f1[k] = v1; ns1 += v1;
                }
            } else {
                for (int64_t k = 0; k < K; k++) {
                    double qk = ql[k];
                    double v0 = p0[k] * (e * f0[k] + ss0 * qk);
                    double v1 = p1[k] * (e * f1[k] + ss1 * qk);
                    f0[k] = v0; ns0 += v0;
                    f1[k] = v1; ns1 += v1;
                }
            }
            s0 = ns0; s1 = ns1;
            double ri0_w = 0.0, ri1_w = 0.0;
            if (!(s0 >= 1e-50)) {
                if (!(s0 >= 1e-140)) return -1;
                double inv = 1.0 / s0; ri0_w = inv; ll0 += log(s0); s0 = 1.0;
                for (int64_t k = 0; k < K; k++) f0[k] *= inv;
            }
            if (!(s1 >= 1e-50)) {
                if (!(s1 >= 1e-140)) return -1;
                double inv = 1.0 / s1; ri1_w = inv; ll1 += log(s1); s1 = 1.0;
                for (int64_t k = 0; k < K; k++) f1[k] *= inv;
            }
            if (F_ckpt0 != NULL && w == next_ck) {
                double *fc0 = F_ckpt0 + blk * K_pad;
                double *fc1 = F_ckpt1 + blk * K_pad;
                for (int64_t k = 0; k < K; k++) { fc0[k] = f0[k]; fc1[k] = f1[k]; }
                for (int64_t k = K; k < K_pad; k++) { fc0[k] = 0.0; fc1[k] = 0.0; }
                S_ckpt0[blk] = s0; S_ckpt1[blk] = s1;
                CP_prev0[blk] = prev_s0; CP_prev1[blk] = prev_s1;
                RI_ckpt0[blk] = ri0_w; RI_ckpt1[blk] = ri1_w;
                blk++;
                next_ck += HAPLA_PAIR_CHUNK;
            }
        }
        double r0 = sh0 + (ll0 + log(s0));
        double r1 = sh1 + (ll1 + log(s1));
        if (!isfinite(r0) || !isfinite(r1)) return -1;
        *ll0_out = r0; *ll1_out = r1;
        if (B0_out != NULL) {
            double ie0 = 1.0 / s0, ie1 = 1.0 / s1;
            for (int64_t k = 0; k < K; k++) { B0_out[k] = ie0; B1_out[k] = ie1; }
            for (int64_t k = K; k < K_pad; k++) { B0_out[k] = 0.0; B1_out[k] = 0.0; }
        }
        return 0;
    }

    // Portable scalar chunk backward for refine (D0 == NULL) or decode (D0 != NULL)
    static int hapla_fb_pair_bwd_chunk_base(
        int var_mode,
        const uint8_t *HAPLA_RESTRICT z0, const uint8_t *HAPLA_RESTRICT z1,
        const double *HAPLA_RESTRICT scaled, const int64_t *HAPLA_RESTRICT c,
        const uint8_t *HAPLA_RESTRICT use, int64_t beg,
        const double *HAPLA_RESTRICT q,
        int64_t c0, int64_t c1, int64_t K, int64_t K_pad,
        const double *HAPLA_RESTRICT se, const double *HAPLA_RESTRICT ss,
        const double *HAPLA_RESTRICT fc0, const double *HAPLA_RESTRICT fc1,
        double sc0, double sc1, double cp_prev0, double cp_prev1,
        double ri_c0_0, double ri_c0_1,
        double *HAPLA_RESTRICT b0, double *HAPLA_RESTRICT b1,
        double *HAPLA_RESTRICT ca0, double *HAPLA_RESTRICT ca1,
        double *HAPLA_RESTRICT F0_loc, double *HAPLA_RESTRICT F1_loc,
        double *HAPLA_RESTRICT G0, double *HAPLA_RESTRICT G1,
        double *HAPLA_RESTRICT c0_out, double *HAPLA_RESTRICT c1_out,
        uint8_t *HAPLA_RESTRICT D0, uint8_t *HAPLA_RESTRICT D1,
        double *HAPLA_RESTRICT P0, double *HAPLA_RESTRICT P1
    ) {
        int64_t L = c1 - c0, stride = K_pad + 2, step = var_mode ? 1 : 0;
        double ql[256], f0[256], f1[256], v0[256], v1[256], ones[260];
        double cp0_loc[HAPLA_PAIR_CHUNK], cp1_loc[HAPLA_PAIR_CHUNK];
        int32_t rw0_loc[HAPLA_PAIR_CHUNK], rw1_loc[HAPLA_PAIR_CHUNK];
        double ri0_loc[HAPLA_PAIR_CHUNK], ri1_loc[HAPLA_PAIR_CHUNK];
        const double *p0_loc[HAPLA_PAIR_CHUNK], *p1_loc[HAPLA_PAIR_CHUNK];
        for (int64_t k = 0; k < K; k++) { ql[k] = q[k]; f0[k] = fc0[k]; f1[k] = fc1[k]; ones[k] = 1.0; }
        for (int64_t k = K; k < K_pad; k++) { ql[k] = 0.0; ones[k] = 0.0; }
        ones[K_pad] = 0.0; ones[K_pad + 1] = 0.0;
        const double *p0, *p1;
        HAPLA_PAIR_RESOLVE(beg + c0, p0, p1);
        p0_loc[0] = p0; p1_loc[0] = p1;
        for (int64_t k = 0; k < K; k++) { F0_loc[k] = f0[k]; F1_loc[k] = f1[k]; }
        double s0 = sc0, s1 = sc1;
        cp0_loc[0] = s0; cp1_loc[0] = s1;
        int32_t nr0 = 0, nr1 = 0;
        for (int64_t lw = 1; lw < L; lw++) {
            int64_t w = c0 + lw;
            HAPLA_PAIR_RESOLVE(beg + w, p0, p1);
            p0_loc[lw] = p0; p1_loc[lw] = p1;
            double e = se[w * step], s = ss[w * step];
            double ss0 = s * s0, ss1 = s * s1;
            double ns0 = 0.0, ns1 = 0.0;
            for (int64_t k = 0; k < K; k++) {
                double qk = ql[k];
                double t0 = p0[k] * (e * f0[k] + ss0 * qk);
                double t1 = p1[k] * (e * f1[k] + ss1 * qk);
                f0[k] = t0; ns0 += t0;
                f1[k] = t1; ns1 += t1;
            }
            s0 = ns0; s1 = ns1;
            if (!(s0 >= 1e-50)) {
                double inv = 1.0 / s0;
                ri0_loc[nr0] = inv; rw0_loc[nr0++] = (int32_t)lw;
                s0 = 1.0;
                for (int64_t k = 0; k < K; k++) f0[k] *= inv;
            }
            if (!(s1 >= 1e-50)) {
                double inv = 1.0 / s1;
                ri1_loc[nr1] = inv; rw1_loc[nr1++] = (int32_t)lw;
                s1 = 1.0;
                for (int64_t k = 0; k < K; k++) f1[k] *= inv;
            }
            double *fw0 = F0_loc + lw * K_pad, *fw1 = F1_loc + lw * K_pad;
            for (int64_t k = 0; k < K; k++) { fw0[k] = f0[k]; fw1[k] = f1[k]; }
            cp0_loc[lw] = s0; cp1_loc[lw] = s1;
        }
        int32_t r0 = nr0 - 1, r1 = nr1 - 1;
        int32_t nxt0 = r0 >= 0 ? rw0_loc[r0] : -1;
        int32_t nxt1 = r1 >= 0 ? rw1_loc[r1] : -1;
        int64_t lw_min = (c0 == 0) ? 1 : 0;
        if (D0 != NULL) {
            for (int64_t lw = L - 1; lw >= lw_min; lw--) {
                int64_t w = c0 + lw;
                p0 = p0_loc[lw]; p1 = p1_loc[lw];
                const double *fw0 = F0_loc + lw * K_pad, *fw1 = F1_loc + lw * K_pad;
                double e = se[w * step], s = ss[w * step];
                double best0 = fw0[0] * b0[0], best1 = fw1[0] * b1[0];
                int64_t dst0 = 0, dst1 = 0;
                double tot0 = 0.0, tot1 = 0.0;
                for (int64_t k = 0; k < K; k++) {
                    double qk = ql[k];
                    double g0 = fw0[k] * b0[k];
                    if (k > 0 && g0 > best0) { best0 = g0; dst0 = k; }
                    double vk0 = p0[k] * b0[k]; v0[k] = vk0; tot0 += qk * vk0;
                    double g1 = fw1[k] * b1[k];
                    if (k > 0 && g1 > best1) { best1 = g1; dst1 = k; }
                    double vk1 = p1[k] * b1[k]; v1[k] = vk1; tot1 += qk * vk1;
                }
                D0[w] = (uint8_t)dst0; D1[w] = (uint8_t)dst1;
                if (P0 != NULL) { P0[w] = best0; P1[w] = best1; }
                int is0 = (lw > 0) ? (lw == nxt0) : (ri_c0_0 != 0.0);
                double inv0 = (lw > 0) ? (is0 ? ri0_loc[r0--] : 1.0) : ri_c0_0;
                if (lw > 0 && is0) nxt0 = r0 >= 0 ? rw0_loc[r0] : -1;
                int is1 = (lw > 0) ? (lw == nxt1) : (ri_c0_1 != 0.0);
                double inv1 = (lw > 0) ? (is1 ? ri1_loc[r1--] : 1.0) : ri_c0_1;
                if (lw > 0 && is1) nxt1 = r1 >= 0 ? rw1_loc[r1] : -1;
                if (is0) {
                    if (var_mode && !isfinite(tot0)) return -1;
                    double e_sc = e * inv0, st_sc = (s * tot0) * inv0;
                    for (int64_t k = 0; k < K; k++) {
                        double bk = e_sc * v0[k] + st_sc;
                        if (var_mode && !(bk <= 1e140)) return -1;
                        b0[k] = bk;
                    }
                } else {
                    double st = s * tot0;
                    if (HAPLA_UNLIKELY(var_mode && s == 0.0)) {
                        for (int64_t k = 0; k < K; k++) {
                            double bk = e * v0[k];
                            if (b0[k] > 0.0 && p0[k] > 0.0 && bk < 1e-200) return -1;
                            b0[k] = bk;
                        }
                    } else {
                        for (int64_t k = 0; k < K; k++) b0[k] = e * v0[k] + st;
                    }
                }
                if (is1) {
                    if (var_mode && !isfinite(tot1)) return -1;
                    double e_sc = e * inv1, st_sc = (s * tot1) * inv1;
                    for (int64_t k = 0; k < K; k++) {
                        double bk = e_sc * v1[k] + st_sc;
                        if (var_mode && !(bk <= 1e140)) return -1;
                        b1[k] = bk;
                    }
                } else {
                    double st = s * tot1;
                    if (HAPLA_UNLIKELY(var_mode && s == 0.0)) {
                        for (int64_t k = 0; k < K; k++) {
                            double bk = e * v1[k];
                            if (b1[k] > 0.0 && p1[k] > 0.0 && bk < 1e-200) return -1;
                            b1[k] = bk;
                        }
                    } else {
                        for (int64_t k = 0; k < K; k++) b1[k] = e * v1[k] + st;
                    }
                }
            }
            if (c0 == 0) {
                double best0 = F0_loc[0] * b0[0], best1 = F1_loc[0] * b1[0];
                int64_t dst0 = 0, dst1 = 0;
                for (int64_t k = 1; k < K; k++) {
                    double g0 = F0_loc[k] * b0[k]; if (g0 > best0) { best0 = g0; dst0 = k; }
                    double g1 = F1_loc[k] * b1[k]; if (g1 > best1) { best1 = g1; dst1 = k; }
                }
                D0[0] = (uint8_t)dst0; D1[0] = (uint8_t)dst1;
                if (P0 != NULL) { P0[0] = best0; P1[0] = best1; }
            }
            return 0;
        }
        for (int64_t lw = L - 1; lw >= lw_min; lw--) {
            int64_t w = c0 + lw;
            p0 = p0_loc[lw]; p1 = p1_loc[lw];
            const double *fw0 = F0_loc + lw * K_pad, *fw1 = F1_loc + lw * K_pad;
            double *go0 = G0 + lw * K_pad, *go1 = G1 + lw * K_pad;
            double e = se[w * step], s = ss[w * step];
            int is0 = (lw > 0) ? (lw == nxt0) : (ri_c0_0 != 0.0);
            double inv0 = (lw > 0) ? (is0 ? ri0_loc[r0--] : 1.0) : (is0 ? ri_c0_0 : 1.0);
            if (lw > 0 && is0) nxt0 = r0 >= 0 ? rw0_loc[r0] : -1;
            int is1 = (lw > 0) ? (lw == nxt1) : (ri_c0_1 != 0.0);
            double inv1 = (lw > 0) ? (is1 ? ri1_loc[r1--] : 1.0) : (is1 ? ri_c0_1 : 1.0);
            if (lw > 0 && is1) nxt1 = r1 >= 0 ? rw1_loc[r1] : -1;
            double cp0p = (lw > 0) ? cp0_loc[lw - 1] : cp_prev0;
            double cp1p = (lw > 0) ? cp1_loc[lw - 1] : cp_prev1;
            double wsc0 = is0 ? ((s * cp0p) * inv0) : (s * cp0p);
            double wsc1 = is1 ? ((s * cp1p) * inv1) : (s * cp1p);
            double tot0 = 0.0, tot1 = 0.0;
            for (int64_t k = 0; k < K; k++) {
                double qk = ql[k];
                go0[k] = fw0[k] * b0[k];
                double vk0 = p0[k] * b0[k]; v0[k] = vk0;
                double qvk0 = qk * vk0; tot0 += qvk0; ca0[k] += wsc0 * qvk0;
                go1[k] = fw1[k] * b1[k];
                double vk1 = p1[k] * b1[k]; v1[k] = vk1;
                double qvk1 = qk * vk1; tot1 += qvk1; ca1[k] += wsc1 * qvk1;
            }
            if (is0) {
                if (var_mode && !isfinite(tot0)) return -1;
                double e_sc = e * inv0, st_sc = (s * tot0) * inv0;
                for (int64_t k = 0; k < K; k++) {
                    double bk = e_sc * v0[k] + st_sc;
                    if (var_mode && !(bk <= 1e140)) return -1;
                    b0[k] = bk;
                }
            } else {
                double st = s * tot0;
                if (HAPLA_UNLIKELY(var_mode && s == 0.0)) {
                    for (int64_t k = 0; k < K; k++) {
                        double bk = e * v0[k];
                        if (b0[k] > 0.0 && p0[k] > 0.0 && bk < 1e-200) return -1;
                        b0[k] = bk;
                    }
                } else {
                    for (int64_t k = 0; k < K; k++) b0[k] = e * v0[k] + st;
                }
            }
            if (is1) {
                if (var_mode && !isfinite(tot1)) return -1;
                double e_sc = e * inv1, st_sc = (s * tot1) * inv1;
                for (int64_t k = 0; k < K; k++) {
                    double bk = e_sc * v1[k] + st_sc;
                    if (var_mode && !(bk <= 1e140)) return -1;
                    b1[k] = bk;
                }
            } else {
                double st = s * tot1;
                if (HAPLA_UNLIKELY(var_mode && s == 0.0)) {
                    for (int64_t k = 0; k < K; k++) {
                        double bk = e * v1[k];
                        if (b1[k] > 0.0 && p1[k] > 0.0 && bk < 1e-200) return -1;
                        b1[k] = bk;
                    }
                } else {
                    for (int64_t k = 0; k < K; k++) b1[k] = e * v1[k] + st;
                }
            }
        }
        if (c0 == 0) {
            for (int64_t k = 0; k < K; k++) {
                double g0 = F0_loc[k] * b0[k], g1 = F1_loc[k] * b1[k];
                G0[k] = g0; G1[k] = g1;
                c0_out[k] += ca0[k] + g0;
                c1_out[k] += ca1[k] + g1;
            }
        }
        return 0;
    }

    #if HAPLA_AVX2_FMA
    // AVX2+FMA register-blocked diploid-pair forward for NV=1 (K<=4), NV=2 (K<=8), NV=3 (K<=12)
    #define HAPLA_DEFINE_PAIR_FWD_AVX2(NV)                                                  \
    HAPLA_TARGET_AVX2_FMA                                                                   \
    static int hapla_fb_pair_fwd_avx2_v##NV(                                                \
        int var_mode,                                                                       \
        const uint8_t *HAPLA_RESTRICT z0, const uint8_t *HAPLA_RESTRICT z1,                 \
        const double *HAPLA_RESTRICT scaled, const int64_t *HAPLA_RESTRICT c,               \
        const uint8_t *HAPLA_RESTRICT use, int64_t beg,                                     \
        const double *HAPLA_RESTRICT q, int64_t W, int64_t K,                               \
        const double *HAPLA_RESTRICT se, const double *HAPLA_RESTRICT ss,                   \
        double *HAPLA_RESTRICT F_ckpt0, double *HAPLA_RESTRICT F_ckpt1,                     \
        double *HAPLA_RESTRICT S_ckpt0, double *HAPLA_RESTRICT S_ckpt1,                     \
        double *HAPLA_RESTRICT CP_prev0, double *HAPLA_RESTRICT CP_prev1,                   \
        double *HAPLA_RESTRICT RI_ckpt0, double *HAPLA_RESTRICT RI_ckpt1,                   \
        double *HAPLA_RESTRICT B0_out, double *HAPLA_RESTRICT B1_out,                       \
        double *HAPLA_RESTRICT ll0_out, double *HAPLA_RESTRICT ll1_out                      \
    ) {                                                                                     \
        const int64_t K_pad = (NV) * 4, stride = K_pad + 2;                                 \
        double qb[(NV) * 4], ones[(NV) * 4 + 2];                                            \
        for (int64_t k = 0; k < K; k++) { qb[k] = q[k]; ones[k] = 1.0; }                    \
        for (int64_t k = K; k < K_pad; k++) { qb[k] = 0.0; ones[k] = 0.0; }                 \
        ones[K_pad] = 0.0; ones[K_pad + 1] = 0.0;                                           \
        __m256d vq[NV], vf0[NV], vf1[NV];                                                   \
        for (int j = 0; j < (NV); j++) vq[j] = _mm256_loadu_pd(qb + j * 4);                 \
        const double *p0, *p1;                                                              \
        HAPLA_PAIR_RESOLVE(beg, p0, p1);                                                    \
        double sh0 = p0[K_pad], sh1 = p1[K_pad];                                            \
        __m256d acc0 = _mm256_setzero_pd(), acc1 = _mm256_setzero_pd();                     \
        for (int j = 0; j < (NV); j++) {                                                    \
            __m256d vp0 = _mm256_loadu_pd(p0 + j * 4);                                      \
            __m256d vp1 = _mm256_loadu_pd(p1 + j * 4);                   \
            vf0[j] = _mm256_mul_pd(vp0, vq[j]);                                             \
            vf1[j] = _mm256_mul_pd(vp1, vq[j]);                                             \
            acc0 = _mm256_add_pd(acc0, vf0[j]);                                             \
            acc1 = _mm256_add_pd(acc1, vf1[j]);                                             \
        }                                                                                   \
        double s0 = hapla_hsum256_pd(acc0), s1 = hapla_hsum256_pd(acc1);                    \
        if (!(s0 >= 1e-140) || !(s1 >= 1e-140)) return -1;                                  \
        double ll0 = 0.0, ll1 = 0.0;                                                        \
        if (!(s0 >= 1e-50)) {                                                               \
            double inv = 1.0 / s0; ll0 = log(s0); s0 = 1.0;                                 \
            __m256d vi = _mm256_set1_pd(inv);                                               \
            for (int j = 0; j < (NV); j++) vf0[j] = _mm256_mul_pd(vf0[j], vi);              \
        }                                                                                   \
        if (!(s1 >= 1e-50)) {                                                               \
            double inv = 1.0 / s1; ll1 = log(s1); s1 = 1.0;                                 \
            __m256d vi = _mm256_set1_pd(inv);                                               \
            for (int j = 0; j < (NV); j++) vf1[j] = _mm256_mul_pd(vf1[j], vi);              \
        }                                                                                   \
        if (F_ckpt0 != NULL) {                                                              \
            for (int j = 0; j < (NV); j++) {                                                \
                _mm256_storeu_pd(F_ckpt0 + j * 4, vf0[j]);                                  \
                _mm256_storeu_pd(F_ckpt1 + j * 4, vf1[j]);                                  \
            }                                                                               \
            S_ckpt0[0] = s0; S_ckpt1[0] = s1;                                               \
            CP_prev0[0] = 0.0; CP_prev1[0] = 0.0;                                           \
            RI_ckpt0[0] = 0.0; RI_ckpt1[0] = 0.0;                                           \
        }                                                                                   \
        int64_t step = var_mode ? 1 : 0;                                                    \
        int64_t next_ck = HAPLA_PAIR_CHUNK, blk = 1;                                        \
        for (int64_t w = 1; w < W; w++) {                                                   \
            double prev_s0 = s0, prev_s1 = s1;                                              \
            HAPLA_PAIR_RESOLVE(beg + w, p0, p1);                                            \
            sh0 += p0[K_pad]; sh1 += p1[K_pad];                                             \
            double e = se[w * step], s = ss[w * step];                                      \
            __m256d ve = _mm256_set1_pd(e);                                                 \
            __m256d vs0 = _mm256_set1_pd(s * s0), vs1 = _mm256_set1_pd(s * s1);             \
            acc0 = _mm256_setzero_pd(); acc1 = _mm256_setzero_pd();                         \
            if (w + 4 < W && use[beg + w + 4]) {                                            \
                int64_t _ap = beg + w + 4, _cp = c[_ap], _kwp = c[_ap + 1] - _cp;           \
                uint8_t _z0p = z0[_ap], _z1p = z1[_ap];                                     \
                if (_z0p != 255 && (int64_t)_z0p < _kwp)                                    \
                    _mm_prefetch((const char *)(scaled + (_cp + (int64_t)_z0p) * stride),   \
                        _MM_HINT_T0);                                                       \
                if (_z1p != 255 && (int64_t)_z1p < _kwp)                                    \
                    _mm_prefetch((const char *)(scaled + (_cp + (int64_t)_z1p) * stride),   \
                        _MM_HINT_T0);                                                       \
            }                                                                               \
            if (HAPLA_UNLIKELY(s == 0.0)) {                                                 \
                if (p0[K_pad + 1] > 200.0 || p1[K_pad + 1] > 200.0) return -1;              \
                if (w == 1 || ss[(w - 1) * step] > 0.0) {                                   \
                    const double *pp0, *pp1;                                                \
                    HAPLA_PAIR_RESOLVE(beg + w - 1, pp0, pp1);                              \
                    if (pp0[K_pad + 1] > 200.0 || pp1[K_pad + 1] > 200.0) return -1;        \
                }                                                                           \
                double _f0[(NV) * 4], _f1[(NV) * 4];                                        \
                for (int j = 0; j < (NV); j++) {                                            \
                    _mm256_storeu_pd(_f0 + j * 4, vf0[j]);                                  \
                    _mm256_storeu_pd(_f1 + j * 4, vf1[j]);                                  \
                }                                                                           \
                for (int64_t k = 0; k < K; k++) {                                           \
                    double u0 = e * _f0[k], v0 = p0[k] * u0;                                \
                    double u1 = e * _f1[k], v1 = p1[k] * u1;                                \
                    if ((u0 > 0.0 && p0[k] > 0.0 && v0 < 1e-200)                            \
                        || (u1 > 0.0 && p1[k] > 0.0 && v1 < 1e-200)) return -1;             \
                    _f0[k] = v0; _f1[k] = v1;                                               \
                }                                                                           \
                for (int j = 0; j < (NV); j++) {                                            \
                    vf0[j] = _mm256_loadu_pd(_f0 + j * 4);                                  \
                    vf1[j] = _mm256_loadu_pd(_f1 + j * 4);                                  \
                    acc0 = _mm256_add_pd(acc0, vf0[j]);                                     \
                    acc1 = _mm256_add_pd(acc1, vf1[j]);                                     \
                }                                                                           \
            } else {                                                                        \
                for (int j = 0; j < (NV); j++) {                                            \
                    __m256d vp0 = _mm256_loadu_pd(p0 + j * 4);                              \
                    __m256d vp1 = _mm256_loadu_pd(p1 + j * 4);                              \
                    vf0[j] = _mm256_mul_pd(vp0, _mm256_fmadd_pd(vs0, vq[j],                 \
                        _mm256_mul_pd(ve, vf0[j])));                                        \
                    vf1[j] = _mm256_mul_pd(vp1, _mm256_fmadd_pd(vs1, vq[j],                 \
                        _mm256_mul_pd(ve, vf1[j])));                                        \
                    acc0 = _mm256_add_pd(acc0, vf0[j]);                                     \
                    acc1 = _mm256_add_pd(acc1, vf1[j]);                                     \
                }                                                                           \
            }                                                                               \
            s0 = hapla_hsum256_pd(acc0); s1 = hapla_hsum256_pd(acc1);                       \
            double ri0_w = 0.0, ri1_w = 0.0;                                                \
            if (!(s0 >= 1e-50)) {                                                           \
                if (!(s0 >= 1e-140)) return -1;                                             \
                double inv = 1.0 / s0; ri0_w = inv; ll0 += log(s0); s0 = 1.0;               \
                __m256d vi = _mm256_set1_pd(inv);                                           \
                for (int j = 0; j < (NV); j++) vf0[j] = _mm256_mul_pd(vf0[j], vi);          \
            }                                                                               \
            if (!(s1 >= 1e-50)) {                                                           \
                if (!(s1 >= 1e-140)) return -1;                                             \
                double inv = 1.0 / s1; ri1_w = inv; ll1 += log(s1); s1 = 1.0;               \
                __m256d vi = _mm256_set1_pd(inv);                                           \
                for (int j = 0; j < (NV); j++) vf1[j] = _mm256_mul_pd(vf1[j], vi);          \
            }                                                                               \
            if (F_ckpt0 != NULL && w == next_ck) {                                          \
                double *fc0 = F_ckpt0 + blk * K_pad, *fc1 = F_ckpt1 + blk * K_pad;          \
                for (int j = 0; j < (NV); j++) {                                            \
                    _mm256_storeu_pd(fc0 + j * 4, vf0[j]);                                  \
                    _mm256_storeu_pd(fc1 + j * 4, vf1[j]);                                  \
                }                                                                           \
                S_ckpt0[blk] = s0; S_ckpt1[blk] = s1;                                       \
                CP_prev0[blk] = prev_s0; CP_prev1[blk] = prev_s1;                           \
                RI_ckpt0[blk] = ri0_w; RI_ckpt1[blk] = ri1_w;                               \
                blk++;                                                                      \
                next_ck += HAPLA_PAIR_CHUNK;                                                \
            }                                                                               \
        }                                                                                   \
        double r0 = sh0 + (ll0 + log(s0));                                                  \
        double r1 = sh1 + (ll1 + log(s1));                                                  \
        if (!isfinite(r0) || !isfinite(r1)) return -1;                                      \
        *ll0_out = r0; *ll1_out = r1;                                                       \
        if (B0_out != NULL) {                                                               \
            double ie0 = 1.0 / s0, ie1 = 1.0 / s1;                                          \
            for (int64_t k = 0; k < K; k++) { B0_out[k] = ie0; B1_out[k] = ie1; }           \
            for (int64_t k = K; k < K_pad; k++) { B0_out[k] = 0.0; B1_out[k] = 0.0; }       \
        }                                                                                   \
        return 0;                                                                           \
    }

    HAPLA_DEFINE_PAIR_FWD_AVX2(1)
    HAPLA_DEFINE_PAIR_FWD_AVX2(2)
    HAPLA_DEFINE_PAIR_FWD_AVX2(3)

    // General AVX2+FMA diploid-pair forward for K > 12
    HAPLA_TARGET_AVX2_FMA
    static int hapla_fb_pair_fwd_avx2_gen(
        int var_mode,
        const uint8_t *HAPLA_RESTRICT z0, const uint8_t *HAPLA_RESTRICT z1,
        const double *HAPLA_RESTRICT scaled, const int64_t *HAPLA_RESTRICT c,
        const uint8_t *HAPLA_RESTRICT use, int64_t beg,
        const double *HAPLA_RESTRICT q, int64_t W, int64_t K, int64_t K_pad,
        const double *HAPLA_RESTRICT se, const double *HAPLA_RESTRICT ss,
        double *HAPLA_RESTRICT F_ckpt0, double *HAPLA_RESTRICT F_ckpt1,
        double *HAPLA_RESTRICT S_ckpt0, double *HAPLA_RESTRICT S_ckpt1,
        double *HAPLA_RESTRICT CP_prev0, double *HAPLA_RESTRICT CP_prev1,
        double *HAPLA_RESTRICT RI_ckpt0, double *HAPLA_RESTRICT RI_ckpt1,
        double *HAPLA_RESTRICT B0_out, double *HAPLA_RESTRICT B1_out,
        double *HAPLA_RESTRICT ll0_out, double *HAPLA_RESTRICT ll1_out
    ) {
        double qb[260], f0[260], f1[260], ones[260];
        int64_t stride = K_pad + 2;
        for (int64_t k = 0; k < K; k++) { qb[k] = q[k]; ones[k] = 1.0; }
        for (int64_t k = K; k < K_pad; k++) { qb[k] = 0.0; ones[k] = 0.0; }
        ones[K_pad] = 0.0; ones[K_pad + 1] = 0.0;
        const double *p0, *p1;
        HAPLA_PAIR_RESOLVE(beg, p0, p1);
        double sh0 = p0[K_pad], sh1 = p1[K_pad];
        __m256d acc0 = _mm256_setzero_pd(), acc1 = _mm256_setzero_pd();
        for (int64_t k = 0; k < K_pad; k += 4) {
            __m256d vq = _mm256_loadu_pd(qb + k);
            __m256d v0 = _mm256_mul_pd(_mm256_loadu_pd(p0 + k), vq);
            __m256d v1 = _mm256_mul_pd(_mm256_loadu_pd(p1 + k), vq);
            _mm256_storeu_pd(f0 + k, v0); _mm256_storeu_pd(f1 + k, v1);
            acc0 = _mm256_add_pd(acc0, v0); acc1 = _mm256_add_pd(acc1, v1);
        }
        double s0 = hapla_hsum256_pd(acc0), s1 = hapla_hsum256_pd(acc1);
        if (!(s0 >= 1e-140) || !(s1 >= 1e-140)) return -1;
        double ll0 = 0.0, ll1 = 0.0;
        if (!(s0 >= 1e-50)) {
            double inv = 1.0 / s0; ll0 = log(s0); s0 = 1.0;
            __m256d vi = _mm256_set1_pd(inv);
            for (int64_t k = 0; k < K_pad; k += 4)
                _mm256_storeu_pd(f0 + k, _mm256_mul_pd(_mm256_loadu_pd(f0 + k), vi));
        }
        if (!(s1 >= 1e-50)) {
            double inv = 1.0 / s1; ll1 = log(s1); s1 = 1.0;
            __m256d vi = _mm256_set1_pd(inv);
            for (int64_t k = 0; k < K_pad; k += 4)
                _mm256_storeu_pd(f1 + k, _mm256_mul_pd(_mm256_loadu_pd(f1 + k), vi));
        }
        if (F_ckpt0 != NULL) {
            memcpy(F_ckpt0, f0, (size_t)K_pad * sizeof(double));
            memcpy(F_ckpt1, f1, (size_t)K_pad * sizeof(double));
            S_ckpt0[0] = s0; S_ckpt1[0] = s1;
            CP_prev0[0] = 0.0; CP_prev1[0] = 0.0;
            RI_ckpt0[0] = 0.0; RI_ckpt1[0] = 0.0;
        }
        int64_t step = var_mode ? 1 : 0;
        int64_t next_ck = HAPLA_PAIR_CHUNK, blk = 1;
        for (int64_t w = 1; w < W; w++) {
            double prev_s0 = s0, prev_s1 = s1;
            HAPLA_PAIR_RESOLVE(beg + w, p0, p1);
            sh0 += p0[K_pad]; sh1 += p1[K_pad];
            double e = se[w * step], s = ss[w * step];
            __m256d ve = _mm256_set1_pd(e);
            __m256d vs0 = _mm256_set1_pd(s * s0), vs1 = _mm256_set1_pd(s * s1);
            acc0 = _mm256_setzero_pd(); acc1 = _mm256_setzero_pd();
            if (w + 4 < W && use[beg + w + 4]) {
                int64_t _ap = beg + w + 4, _cp = c[_ap], _kwp = c[_ap + 1] - _cp;
                uint8_t _z0p = z0[_ap], _z1p = z1[_ap];
                if (_z0p != 255 && (int64_t)_z0p < _kwp)
                    _mm_prefetch((const char *)(scaled + (_cp + (int64_t)_z0p) * stride), _MM_HINT_T0);
                if (_z1p != 255 && (int64_t)_z1p < _kwp)
                    _mm_prefetch((const char *)(scaled + (_cp + (int64_t)_z1p) * stride), _MM_HINT_T0);
            }
            if (HAPLA_UNLIKELY(s == 0.0)) {
                if (p0[K_pad + 1] > 200.0 || p1[K_pad + 1] > 200.0) return -1;
                if (w == 1 || ss[(w - 1) * step] > 0.0) {
                    const double *pp0, *pp1;
                    HAPLA_PAIR_RESOLVE(beg + w - 1, pp0, pp1);
                    if (pp0[K_pad + 1] > 200.0 || pp1[K_pad + 1] > 200.0) return -1;
                }
                for (int64_t k = 0; k < K; k++) {
                    double u0 = e * f0[k], v0 = p0[k] * u0;
                    double u1 = e * f1[k], v1 = p1[k] * u1;
                    if ((u0 > 0.0 && p0[k] > 0.0 && v0 < 1e-200)
                        || (u1 > 0.0 && p1[k] > 0.0 && v1 < 1e-200)) return -1;
                    f0[k] = v0; f1[k] = v1;
                }
                for (int64_t k = 0; k < K_pad; k += 4) {
                    acc0 = _mm256_add_pd(acc0, _mm256_loadu_pd(f0 + k));
                    acc1 = _mm256_add_pd(acc1, _mm256_loadu_pd(f1 + k));
                }
            } else {
                for (int64_t k = 0; k < K_pad; k += 4) {
                    __m256d vq = _mm256_loadu_pd(qb + k);
                    __m256d vp0 = _mm256_loadu_pd(p0 + k);
                    __m256d vp1 = _mm256_loadu_pd(p1 + k);
                    __m256d v0 = _mm256_mul_pd(vp0, _mm256_fmadd_pd(vs0, vq,
                        _mm256_mul_pd(ve, _mm256_loadu_pd(f0 + k))));
                    __m256d v1 = _mm256_mul_pd(vp1, _mm256_fmadd_pd(vs1, vq,
                        _mm256_mul_pd(ve, _mm256_loadu_pd(f1 + k))));
                    _mm256_storeu_pd(f0 + k, v0); _mm256_storeu_pd(f1 + k, v1);
                    acc0 = _mm256_add_pd(acc0, v0); acc1 = _mm256_add_pd(acc1, v1);
                }
            }
            s0 = hapla_hsum256_pd(acc0); s1 = hapla_hsum256_pd(acc1);
            double ri0_w = 0.0, ri1_w = 0.0;
            if (!(s0 >= 1e-50)) {
                if (!(s0 >= 1e-140)) return -1;
                double inv = 1.0 / s0; ri0_w = inv; ll0 += log(s0); s0 = 1.0;
                __m256d vi = _mm256_set1_pd(inv);
                for (int64_t k = 0; k < K_pad; k += 4)
                    _mm256_storeu_pd(f0 + k, _mm256_mul_pd(_mm256_loadu_pd(f0 + k), vi));
            }
            if (!(s1 >= 1e-50)) {
                if (!(s1 >= 1e-140)) return -1;
                double inv = 1.0 / s1; ri1_w = inv; ll1 += log(s1); s1 = 1.0;
                __m256d vi = _mm256_set1_pd(inv);
                for (int64_t k = 0; k < K_pad; k += 4)
                    _mm256_storeu_pd(f1 + k, _mm256_mul_pd(_mm256_loadu_pd(f1 + k), vi));
            }
            if (F_ckpt0 != NULL && w == next_ck) {
                memcpy(F_ckpt0 + blk * K_pad, f0, (size_t)K_pad * sizeof(double));
                memcpy(F_ckpt1 + blk * K_pad, f1, (size_t)K_pad * sizeof(double));
                S_ckpt0[blk] = s0; S_ckpt1[blk] = s1;
                CP_prev0[blk] = prev_s0; CP_prev1[blk] = prev_s1;
                RI_ckpt0[blk] = ri0_w; RI_ckpt1[blk] = ri1_w;
                blk++;
                next_ck += HAPLA_PAIR_CHUNK;
            }
        }
        double r0 = sh0 + (ll0 + log(s0));
        double r1 = sh1 + (ll1 + log(s1));
        if (!isfinite(r0) || !isfinite(r1)) return -1;
        *ll0_out = r0; *ll1_out = r1;
        if (B0_out != NULL) {
            double ie0 = 1.0 / s0, ie1 = 1.0 / s1;
            for (int64_t k = 0; k < K; k++) { B0_out[k] = ie0; B1_out[k] = ie1; }
            for (int64_t k = K; k < K_pad; k++) { B0_out[k] = 0.0; B1_out[k] = 0.0; }
        }
        return 0;
    }

    // AVX2+FMA register-blocked chunk backward (recompute local F + backward) for NV=1,2,3
    #define HAPLA_DEFINE_PAIR_BWD_AVX2(NV)                                                  \
    HAPLA_TARGET_AVX2_FMA                                                                   \
    static int hapla_fb_pair_bwd_chunk_avx2_v##NV(                                          \
        int var_mode,                                                                       \
        const uint8_t *HAPLA_RESTRICT z0, const uint8_t *HAPLA_RESTRICT z1,                 \
        const double *HAPLA_RESTRICT scaled, const int64_t *HAPLA_RESTRICT c,               \
        const uint8_t *HAPLA_RESTRICT use, int64_t beg,                                     \
        const double *HAPLA_RESTRICT q,                                                     \
        int64_t c0, int64_t c1, int64_t K,                                                  \
        const double *HAPLA_RESTRICT se, const double *HAPLA_RESTRICT ss,                   \
        const double *HAPLA_RESTRICT fc0, const double *HAPLA_RESTRICT fc1,                 \
        double sc0, double sc1, double cp_prev0, double cp_prev1,                           \
        double ri_c0_0, double ri_c0_1,                                                     \
        double *HAPLA_RESTRICT b0_st, double *HAPLA_RESTRICT b1_st,                         \
        double *HAPLA_RESTRICT ca0_st, double *HAPLA_RESTRICT ca1_st,                       \
        double *HAPLA_RESTRICT F0_loc, double *HAPLA_RESTRICT F1_loc,                       \
        double *HAPLA_RESTRICT G0, double *HAPLA_RESTRICT G1,                               \
        double *HAPLA_RESTRICT c0_out, double *HAPLA_RESTRICT c1_out,                       \
        uint8_t *HAPLA_RESTRICT D0, uint8_t *HAPLA_RESTRICT D1,                             \
        double *HAPLA_RESTRICT P0, double *HAPLA_RESTRICT P1                                \
    ) {                                                                                     \
        const int64_t K_pad = (NV) * 4, stride = K_pad + 2;                                 \
        int64_t L = c1 - c0, step = var_mode ? 1 : 0;                                       \
        double qb[(NV) * 4], ones[(NV) * 4 + 2];                                            \
        double cp0_loc[HAPLA_PAIR_CHUNK], cp1_loc[HAPLA_PAIR_CHUNK];                        \
        int32_t rw0_loc[HAPLA_PAIR_CHUNK], rw1_loc[HAPLA_PAIR_CHUNK];                       \
        double ri0_loc[HAPLA_PAIR_CHUNK], ri1_loc[HAPLA_PAIR_CHUNK];                        \
        const double *p0_loc[HAPLA_PAIR_CHUNK], *p1_loc[HAPLA_PAIR_CHUNK];                  \
        for (int64_t k = 0; k < K; k++) { qb[k] = q[k]; ones[k] = 1.0; }                    \
        for (int64_t k = K; k < K_pad; k++) { qb[k] = 0.0; ones[k] = 0.0; }                 \
        ones[K_pad] = 0.0; ones[K_pad + 1] = 0.0;                                           \
        __m256d vq[NV], vf0[NV], vf1[NV];                                                   \
        for (int j = 0; j < (NV); j++) {                                                    \
            vq[j] = _mm256_loadu_pd(qb + j * 4);                                            \
            vf0[j] = _mm256_loadu_pd(fc0 + j * 4);                                          \
            vf1[j] = _mm256_loadu_pd(fc1 + j * 4);                                          \
            _mm256_storeu_pd(F0_loc + j * 4, vf0[j]);                                       \
            _mm256_storeu_pd(F1_loc + j * 4, vf1[j]);                                       \
        }                                                                                   \
        const double *p0, *p1;                                                              \
        HAPLA_PAIR_RESOLVE(beg + c0, p0, p1);                                               \
        p0_loc[0] = p0; p1_loc[0] = p1;                                                     \
        double s0 = sc0, s1 = sc1;                                                          \
        cp0_loc[0] = s0; cp1_loc[0] = s1;                                                   \
        int32_t nr0 = 0, nr1 = 0;                                                           \
        for (int64_t lw = 1; lw < L; lw++) {                                                \
            int64_t w = c0 + lw;                                                            \
            HAPLA_PAIR_RESOLVE(beg + w, p0, p1);                                            \
            p0_loc[lw] = p0; p1_loc[lw] = p1;                                               \
            double e = se[w * step], s = ss[w * step];                                      \
            __m256d ve = _mm256_set1_pd(e);                                                 \
            __m256d vs0 = _mm256_set1_pd(s * s0), vs1 = _mm256_set1_pd(s * s1);             \
            __m256d acc0 = _mm256_setzero_pd(), acc1 = _mm256_setzero_pd();                 \
            if (lw + 4 < L && use[beg + w + 4]) {                                           \
                int64_t _ap = beg + w + 4, _cp = c[_ap], _kwp = c[_ap + 1] - _cp;           \
                uint8_t _z0p = z0[_ap], _z1p = z1[_ap];                                     \
                if (_z0p != 255 && (int64_t)_z0p < _kwp)                                    \
                    _mm_prefetch((const char *)(scaled + (_cp + (int64_t)_z0p) * stride),   \
                        _MM_HINT_T0);                                                       \
                if (_z1p != 255 && (int64_t)_z1p < _kwp)                                    \
                    _mm_prefetch((const char *)(scaled + (_cp + (int64_t)_z1p) * stride),   \
                        _MM_HINT_T0);                                                       \
            }                                                                               \
            if (HAPLA_UNLIKELY(s == 0.0)) {                                                 \
                if (p0[K_pad + 1] > 200.0 || p1[K_pad + 1] > 200.0) return -1;              \
                if (w == 1 || ss[(w - 1) * step] > 0.0) {                                   \
                    const double *pp0, *pp1;                                                \
                    HAPLA_PAIR_RESOLVE(beg + w - 1, pp0, pp1);                              \
                    if (pp0[K_pad + 1] > 200.0 || pp1[K_pad + 1] > 200.0) return -1;        \
                }                                                                           \
                double _f0[(NV) * 4], _f1[(NV) * 4];                                        \
                for (int j = 0; j < (NV); j++) {                                            \
                    _mm256_storeu_pd(_f0 + j * 4, vf0[j]);                                  \
                    _mm256_storeu_pd(_f1 + j * 4, vf1[j]);                                  \
                }                                                                           \
                for (int64_t k = 0; k < K; k++) {                                           \
                    double u0 = e * _f0[k], v0 = p0[k] * u0;                                \
                    double u1 = e * _f1[k], v1 = p1[k] * u1;                                \
                    if ((u0 > 0.0 && p0[k] > 0.0 && v0 < 1e-200)                            \
                        || (u1 > 0.0 && p1[k] > 0.0 && v1 < 1e-200)) return -1;             \
                    _f0[k] = v0; _f1[k] = v1;                                               \
                }                                                                           \
                for (int j = 0; j < (NV); j++) {                                            \
                    vf0[j] = _mm256_loadu_pd(_f0 + j * 4);                                  \
                    vf1[j] = _mm256_loadu_pd(_f1 + j * 4);                                  \
                    acc0 = _mm256_add_pd(acc0, vf0[j]);                                     \
                    acc1 = _mm256_add_pd(acc1, vf1[j]);                                     \
                }                                                                           \
            } else {                                                                        \
                for (int j = 0; j < (NV); j++) {                                            \
                    __m256d vp0 = _mm256_loadu_pd(p0 + j * 4);                              \
                    __m256d vp1 = _mm256_loadu_pd(p1 + j * 4);                              \
                    vf0[j] = _mm256_mul_pd(vp0, _mm256_fmadd_pd(vs0, vq[j],                 \
                        _mm256_mul_pd(ve, vf0[j])));                                        \
                    vf1[j] = _mm256_mul_pd(vp1, _mm256_fmadd_pd(vs1, vq[j],                 \
                        _mm256_mul_pd(ve, vf1[j])));                                        \
                    acc0 = _mm256_add_pd(acc0, vf0[j]);                                     \
                    acc1 = _mm256_add_pd(acc1, vf1[j]);                                     \
                }                                                                           \
            }                                                                               \
            s0 = hapla_hsum256_pd(acc0); s1 = hapla_hsum256_pd(acc1);                       \
            if (!(s0 >= 1e-50)) {                                                           \
                double inv = 1.0 / s0;                                                      \
                ri0_loc[nr0] = inv; rw0_loc[nr0++] = (int32_t)lw;                           \
                s0 = 1.0;                                                                   \
                __m256d vi = _mm256_set1_pd(inv);                                           \
                for (int j = 0; j < (NV); j++) vf0[j] = _mm256_mul_pd(vf0[j], vi);          \
            }                                                                               \
            if (!(s1 >= 1e-50)) {                                                           \
                double inv = 1.0 / s1;                                                      \
                ri1_loc[nr1] = inv; rw1_loc[nr1++] = (int32_t)lw;                           \
                s1 = 1.0;                                                                   \
                __m256d vi = _mm256_set1_pd(inv);                                           \
                for (int j = 0; j < (NV); j++) vf1[j] = _mm256_mul_pd(vf1[j], vi);          \
            }                                                                               \
            double *fw0 = F0_loc + lw * K_pad, *fw1 = F1_loc + lw * K_pad;                  \
            for (int j = 0; j < (NV); j++) {                                                \
                _mm256_storeu_pd(fw0 + j * 4, vf0[j]);                                      \
                _mm256_storeu_pd(fw1 + j * 4, vf1[j]);                                      \
            }                                                                               \
            cp0_loc[lw] = s0; cp1_loc[lw] = s1;                                             \
        }                                                                                   \
        __m256d vb0[NV], vb1[NV], vv0[NV], vv1[NV];                                         \
        for (int j = 0; j < (NV); j++) {                                                    \
            vb0[j] = _mm256_loadu_pd(b0_st + j * 4);                                        \
            vb1[j] = _mm256_loadu_pd(b1_st + j * 4);                                        \
        }                                                                                   \
        int32_t r0 = nr0 - 1, r1 = nr1 - 1;                                                 \
        int32_t nxt0 = r0 >= 0 ? rw0_loc[r0] : -1;                                          \
        int32_t nxt1 = r1 >= 0 ? rw1_loc[r1] : -1;                                          \
        int64_t lw_min = (c0 == 0) ? 1 : 0;                                                 \
        if (D0 != NULL) {                                                                   \
            const unsigned kmask = (1U << K) - 1U;                                          \
            for (int64_t lw = L - 1; lw >= lw_min; lw--) {                                  \
                int64_t w = c0 + lw;                                                        \
                p0 = p0_loc[lw]; p1 = p1_loc[lw];                                           \
                const double *fw0 = F0_loc + lw * K_pad, *fw1 = F1_loc + lw * K_pad;        \
                double e = se[w * step], s = ss[w * step];                                  \
                __m256d t0 = _mm256_setzero_pd(), t1 = _mm256_setzero_pd();                 \
                __m256d vg0[NV], vg1[NV];                                                   \
                for (int j = 0; j < (NV); j++) {                                            \
                    __m256d vp0 = _mm256_loadu_pd(p0 + j * 4);                              \
                    __m256d vp1 = _mm256_loadu_pd(p1 + j * 4);                              \
                    vg0[j] = _mm256_mul_pd(_mm256_loadu_pd(fw0 + j * 4), vb0[j]);           \
                    vg1[j] = _mm256_mul_pd(_mm256_loadu_pd(fw1 + j * 4), vb1[j]);           \
                    vv0[j] = _mm256_mul_pd(vp0, vb0[j]);                                    \
                    vv1[j] = _mm256_mul_pd(vp1, vb1[j]);                                    \
                    t0 = _mm256_fmadd_pd(vq[j], vv0[j], t0);                                \
                    t1 = _mm256_fmadd_pd(vq[j], vv1[j], t1);                                \
                }                                                                           \
                __m256d vm0 = vg0[0], vm1 = vg1[0];                                         \
                for (int j = 1; j < (NV); j++) {                                            \
                    vm0 = _mm256_max_pd(vm0, vg0[j]);                                       \
                    vm1 = _mm256_max_pd(vm1, vg1[j]);                                       \
                }                                                                           \
                __m128d m0 = _mm_max_pd(_mm256_castpd256_pd128(vm0), _mm256_extractf128_pd(vm0, 1)); \
                m0 = _mm_max_pd(m0, _mm_unpackhi_pd(m0, m0));                               \
                double best0 = _mm_cvtsd_f64(m0);                                           \
                __m256d vbm0 = _mm256_set1_pd(best0);                                       \
                unsigned eq0 = 0;                                                           \
                for (int j = 0; j < (NV); j++)                                              \
                    eq0 |= (unsigned)_mm256_movemask_pd(                                    \
                        _mm256_cmp_pd(vg0[j], vbm0, _CMP_EQ_OQ)) << (j * 4);                \
                eq0 &= kmask;                                                               \
                int dst0 = eq0 ? __builtin_ctz(eq0) : 0;                                    \
                __m128d m1 = _mm_max_pd(_mm256_castpd256_pd128(vm1), _mm256_extractf128_pd(vm1, 1)); \
                m1 = _mm_max_pd(m1, _mm_unpackhi_pd(m1, m1));                               \
                double best1 = _mm_cvtsd_f64(m1);                                           \
                __m256d vbm1 = _mm256_set1_pd(best1);                                       \
                unsigned eq1 = 0;                                                           \
                for (int j = 0; j < (NV); j++)                                              \
                    eq1 |= (unsigned)_mm256_movemask_pd(                                    \
                        _mm256_cmp_pd(vg1[j], vbm1, _CMP_EQ_OQ)) << (j * 4);                \
                eq1 &= kmask;                                                               \
                int dst1 = eq1 ? __builtin_ctz(eq1) : 0;                                    \
                D0[w] = (uint8_t)dst0; D1[w] = (uint8_t)dst1;                               \
                if (P0 != NULL) { P0[w] = best0; P1[w] = best1; }                           \
                double tot0 = hapla_hsum256_pd(t0), tot1 = hapla_hsum256_pd(t1);            \
                int is0 = (lw > 0) ? (lw == nxt0) : (ri_c0_0 != 0.0);                       \
                double inv0 = (lw > 0) ? (is0 ? ri0_loc[r0--] : 1.0) : ri_c0_0;             \
                if (lw > 0 && is0) nxt0 = r0 >= 0 ? rw0_loc[r0] : -1;                       \
                int is1 = (lw > 0) ? (lw == nxt1) : (ri_c0_1 != 0.0);                       \
                double inv1 = (lw > 0) ? (is1 ? ri1_loc[r1--] : 1.0) : ri_c0_1;             \
                if (lw > 0 && is1) nxt1 = r1 >= 0 ? rw1_loc[r1] : -1;                       \
                if (is0) {                                                                  \
                    if (var_mode && !isfinite(tot0)) return -1;                             \
                    __m256d ve_sc = _mm256_set1_pd(e * inv0);                               \
                    __m256d vst = _mm256_set1_pd((s * tot0) * inv0);                        \
                    for (int j = 0; j < (NV); j++)                                          \
                        vb0[j] = _mm256_fmadd_pd(ve_sc, vv0[j], vst);                       \
                    if (var_mode) {                                                         \
                        double chk[(NV) * 4];                                               \
                        for (int j = 0; j < (NV); j++) _mm256_storeu_pd(chk + j * 4, vb0[j]); \
                        for (int64_t k = 0; k < K; k++) if (!(chk[k] <= 1e140)) return -1;  \
                    }                                                                       \
                } else {                                                                    \
                    __m256d ve = _mm256_set1_pd(e), vst = _mm256_set1_pd(s * tot0);         \
                    if (HAPLA_UNLIKELY(var_mode && s == 0.0)) {                             \
                        double ob[(NV) * 4], nb[(NV) * 4];                                  \
                        for (int j = 0; j < (NV); j++) {                                    \
                            _mm256_storeu_pd(ob + j * 4, vb0[j]);                           \
                            vb0[j] = _mm256_mul_pd(ve, vv0[j]);                             \
                            _mm256_storeu_pd(nb + j * 4, vb0[j]);                           \
                        }                                                                   \
                        for (int64_t k = 0; k < K; k++)                                     \
                            if (ob[k] > 0.0 && p0[k] > 0.0 && nb[k] < 1e-200) return -1;    \
                    } else {                                                                \
                        for (int j = 0; j < (NV); j++)                                      \
                            vb0[j] = _mm256_fmadd_pd(ve, vv0[j], vst);                      \
                    }                                                                       \
                }                                                                           \
                if (is1) {                                                                  \
                    if (var_mode && !isfinite(tot1)) return -1;                             \
                    __m256d ve_sc = _mm256_set1_pd(e * inv1);                               \
                    __m256d vst = _mm256_set1_pd((s * tot1) * inv1);                        \
                    for (int j = 0; j < (NV); j++)                                          \
                        vb1[j] = _mm256_fmadd_pd(ve_sc, vv1[j], vst);                       \
                    if (var_mode) {                                                         \
                        double chk[(NV) * 4];                                               \
                        for (int j = 0; j < (NV); j++) _mm256_storeu_pd(chk + j * 4, vb1[j]); \
                        for (int64_t k = 0; k < K; k++) if (!(chk[k] <= 1e140)) return -1;  \
                    }                                                                       \
                } else {                                                                    \
                    __m256d ve = _mm256_set1_pd(e), vst = _mm256_set1_pd(s * tot1);         \
                    if (HAPLA_UNLIKELY(var_mode && s == 0.0)) {                             \
                        double ob[(NV) * 4], nb[(NV) * 4];                                  \
                        for (int j = 0; j < (NV); j++) {                                    \
                            _mm256_storeu_pd(ob + j * 4, vb1[j]);                           \
                            vb1[j] = _mm256_mul_pd(ve, vv1[j]);                             \
                            _mm256_storeu_pd(nb + j * 4, vb1[j]);                           \
                        }                                                                   \
                        for (int64_t k = 0; k < K; k++)                                     \
                            if (ob[k] > 0.0 && p1[k] > 0.0 && nb[k] < 1e-200) return -1;    \
                    } else {                                                                \
                        for (int j = 0; j < (NV); j++)                                      \
                            vb1[j] = _mm256_fmadd_pd(ve, vv1[j], vst);                      \
                    }                                                                       \
                }                                                                           \
            }                                                                               \
            if (c0 == 0) {                                                                  \
                double g0_buf[(NV) * 4], g1_buf[(NV) * 4];                                  \
                for (int j = 0; j < (NV); j++) {                                            \
                    _mm256_storeu_pd(g0_buf + j * 4,                                        \
                        _mm256_mul_pd(_mm256_loadu_pd(F0_loc + j * 4), vb0[j]));            \
                    _mm256_storeu_pd(g1_buf + j * 4,                                        \
                        _mm256_mul_pd(_mm256_loadu_pd(F1_loc + j * 4), vb1[j]));            \
                }                                                                           \
                double best0 = g0_buf[0], best1 = g1_buf[0];                                \
                int64_t dst0 = 0, dst1 = 0;                                                 \
                for (int64_t k = 1; k < K; k++) {                                           \
                    if (g0_buf[k] > best0) { best0 = g0_buf[k]; dst0 = k; }                 \
                    if (g1_buf[k] > best1) { best1 = g1_buf[k]; dst1 = k; }                 \
                }                                                                           \
                D0[0] = (uint8_t)dst0; D1[0] = (uint8_t)dst1;                               \
                if (P0 != NULL) { P0[0] = best0; P1[0] = best1; }                           \
            } else {                                                                        \
                for (int j = 0; j < (NV); j++) {                                            \
                    _mm256_storeu_pd(b0_st + j * 4, vb0[j]);                                \
                    _mm256_storeu_pd(b1_st + j * 4, vb1[j]);                                \
                }                                                                           \
            }                                                                               \
            return 0;                                                                       \
        }                                                                                   \
        __m256d vca0[NV], vca1[NV];                                                         \
        for (int j = 0; j < (NV); j++) {                                                    \
            vca0[j] = _mm256_loadu_pd(ca0_st + j * 4);                                      \
            vca1[j] = _mm256_loadu_pd(ca1_st + j * 4);                                      \
        }                                                                                   \
        for (int64_t lw = L - 1; lw >= lw_min; lw--) {                                      \
            int64_t w = c0 + lw;                                                            \
            p0 = p0_loc[lw]; p1 = p1_loc[lw];                                               \
            const double *fw0 = F0_loc + lw * K_pad, *fw1 = F1_loc + lw * K_pad;            \
            double *go0 = G0 + lw * K_pad, *go1 = G1 + lw * K_pad;                          \
            double e = se[w * step], s = ss[w * step];                                      \
            int is0 = (lw > 0) ? (lw == nxt0) : (ri_c0_0 != 0.0);                           \
            double inv0 = (lw > 0) ? (is0 ? ri0_loc[r0--] : 1.0) : (is0 ? ri_c0_0 : 1.0);   \
            if (lw > 0 && is0) nxt0 = r0 >= 0 ? rw0_loc[r0] : -1;                           \
            int is1 = (lw > 0) ? (lw == nxt1) : (ri_c0_1 != 0.0);                           \
            double inv1 = (lw > 0) ? (is1 ? ri1_loc[r1--] : 1.0) : (is1 ? ri_c0_1 : 1.0);   \
            if (lw > 0 && is1) nxt1 = r1 >= 0 ? rw1_loc[r1] : -1;                           \
            double cp0p = (lw > 0) ? cp0_loc[lw - 1] : cp_prev0;                            \
            double cp1p = (lw > 0) ? cp1_loc[lw - 1] : cp_prev1;                            \
            __m256d vw0 = _mm256_set1_pd(is0 ? ((s * cp0p) * inv0) : (s * cp0p));           \
            __m256d vw1 = _mm256_set1_pd(is1 ? ((s * cp1p) * inv1) : (s * cp1p));           \
            __m256d t0 = _mm256_setzero_pd(), t1 = _mm256_setzero_pd();                     \
            for (int j = 0; j < (NV); j++) {                                                \
                __m256d vp0 = _mm256_loadu_pd(p0 + j * 4);                                  \
                __m256d vp1 = _mm256_loadu_pd(p1 + j * 4);                                  \
                _mm256_storeu_pd(go0 + j * 4,                                               \
                    _mm256_mul_pd(_mm256_loadu_pd(fw0 + j * 4), vb0[j]));                   \
                _mm256_storeu_pd(go1 + j * 4,                                               \
                    _mm256_mul_pd(_mm256_loadu_pd(fw1 + j * 4), vb1[j]));                   \
                vv0[j] = _mm256_mul_pd(vp0, vb0[j]);                                        \
                vv1[j] = _mm256_mul_pd(vp1, vb1[j]);                                        \
                __m256d qv0 = _mm256_mul_pd(vq[j], vv0[j]);                                 \
                __m256d qv1 = _mm256_mul_pd(vq[j], vv1[j]);                                 \
                t0 = _mm256_add_pd(t0, qv0);                                                \
                t1 = _mm256_add_pd(t1, qv1);                                                \
                vca0[j] = _mm256_fmadd_pd(vw0, qv0, vca0[j]);                               \
                vca1[j] = _mm256_fmadd_pd(vw1, qv1, vca1[j]);                               \
            }                                                                               \
            double tot0 = hapla_hsum256_pd(t0), tot1 = hapla_hsum256_pd(t1);                \
            if (is0) {                                                                      \
                if (var_mode && !isfinite(tot0)) return -1;                                 \
                __m256d ve_sc = _mm256_set1_pd(e * inv0);                                   \
                __m256d vst = _mm256_set1_pd((s * tot0) * inv0);                            \
                for (int j = 0; j < (NV); j++)                                              \
                    vb0[j] = _mm256_fmadd_pd(ve_sc, vv0[j], vst);                           \
                if (var_mode) {                                                             \
                    double chk[(NV) * 4];                                                   \
                    for (int j = 0; j < (NV); j++) _mm256_storeu_pd(chk + j * 4, vb0[j]);   \
                    for (int64_t k = 0; k < K; k++) if (!(chk[k] <= 1e140)) return -1;      \
                }                                                                           \
            } else {                                                                        \
                __m256d ve = _mm256_set1_pd(e), vst = _mm256_set1_pd(s * tot0);             \
                if (HAPLA_UNLIKELY(var_mode && s == 0.0)) {                                 \
                    double ob[(NV) * 4], nb[(NV) * 4];                                      \
                    for (int j = 0; j < (NV); j++) {                                        \
                        _mm256_storeu_pd(ob + j * 4, vb0[j]);                               \
                        vb0[j] = _mm256_mul_pd(ve, vv0[j]);                                 \
                        _mm256_storeu_pd(nb + j * 4, vb0[j]);                               \
                    }                                                                       \
                    for (int64_t k = 0; k < K; k++)                                         \
                        if (ob[k] > 0.0 && p0[k] > 0.0 && nb[k] < 1e-200) return -1;        \
                } else {                                                                    \
                    for (int j = 0; j < (NV); j++)                                          \
                        vb0[j] = _mm256_fmadd_pd(ve, vv0[j], vst);                          \
                }                                                                           \
            }                                                                               \
            if (is1) {                                                                      \
                if (var_mode && !isfinite(tot1)) return -1;                                 \
                __m256d ve_sc = _mm256_set1_pd(e * inv1);                                   \
                __m256d vst = _mm256_set1_pd((s * tot1) * inv1);                            \
                for (int j = 0; j < (NV); j++)                                              \
                    vb1[j] = _mm256_fmadd_pd(ve_sc, vv1[j], vst);                           \
                if (var_mode) {                                                             \
                    double chk[(NV) * 4];                                                   \
                    for (int j = 0; j < (NV); j++) _mm256_storeu_pd(chk + j * 4, vb1[j]);   \
                    for (int64_t k = 0; k < K; k++) if (!(chk[k] <= 1e140)) return -1;      \
                }                                                                           \
            } else {                                                                        \
                __m256d ve = _mm256_set1_pd(e), vst = _mm256_set1_pd(s * tot1);             \
                if (HAPLA_UNLIKELY(var_mode && s == 0.0)) {                                 \
                    double ob[(NV) * 4], nb[(NV) * 4];                                      \
                    for (int j = 0; j < (NV); j++) {                                        \
                        _mm256_storeu_pd(ob + j * 4, vb1[j]);                               \
                        vb1[j] = _mm256_mul_pd(ve, vv1[j]);                                 \
                        _mm256_storeu_pd(nb + j * 4, vb1[j]);                               \
                    }                                                                       \
                    for (int64_t k = 0; k < K; k++)                                         \
                        if (ob[k] > 0.0 && p1[k] > 0.0 && nb[k] < 1e-200) return -1;        \
                } else {                                                                    \
                    for (int j = 0; j < (NV); j++)                                          \
                        vb1[j] = _mm256_fmadd_pd(ve, vv1[j], vst);                          \
                }                                                                           \
            }                                                                               \
        }                                                                                   \
        if (c0 == 0) {                                                                      \
            double ca0_b[(NV) * 4], ca1_b[(NV) * 4], g0_b[(NV) * 4], g1_b[(NV) * 4];        \
            for (int j = 0; j < (NV); j++) {                                                \
                __m256d vg0 = _mm256_mul_pd(_mm256_loadu_pd(F0_loc + j * 4), vb0[j]);       \
                __m256d vg1 = _mm256_mul_pd(_mm256_loadu_pd(F1_loc + j * 4), vb1[j]);       \
                _mm256_storeu_pd(G0 + j * 4, vg0);                                          \
                _mm256_storeu_pd(G1 + j * 4, vg1);                                          \
                _mm256_storeu_pd(g0_b + j * 4, vg0);                                        \
                _mm256_storeu_pd(g1_b + j * 4, vg1);                                        \
                _mm256_storeu_pd(ca0_b + j * 4, vca0[j]);                                   \
                _mm256_storeu_pd(ca1_b + j * 4, vca1[j]);                                   \
            }                                                                               \
            for (int64_t k = 0; k < K; k++) {                                               \
                c0_out[k] += ca0_b[k] + g0_b[k];                                            \
                c1_out[k] += ca1_b[k] + g1_b[k];                                            \
            }                                                                               \
        } else {                                                                            \
            for (int j = 0; j < (NV); j++) {                                                \
                _mm256_storeu_pd(b0_st + j * 4, vb0[j]);                                    \
                _mm256_storeu_pd(b1_st + j * 4, vb1[j]);                                    \
                _mm256_storeu_pd(ca0_st + j * 4, vca0[j]);                                  \
                _mm256_storeu_pd(ca1_st + j * 4, vca1[j]);                                  \
            }                                                                               \
        }                                                                                   \
        return 0;                                                                           \
    }

    HAPLA_DEFINE_PAIR_BWD_AVX2(1)
    HAPLA_DEFINE_PAIR_BWD_AVX2(2)
    HAPLA_DEFINE_PAIR_BWD_AVX2(3)

    // General AVX2+FMA chunk backward for K > 12
    HAPLA_TARGET_AVX2_FMA
    static int hapla_fb_pair_bwd_chunk_avx2_gen(
        int var_mode,
        const uint8_t *HAPLA_RESTRICT z0, const uint8_t *HAPLA_RESTRICT z1,
        const double *HAPLA_RESTRICT scaled, const int64_t *HAPLA_RESTRICT c,
        const uint8_t *HAPLA_RESTRICT use, int64_t beg,
        const double *HAPLA_RESTRICT q,
        int64_t c0, int64_t c1, int64_t K, int64_t K_pad,
        const double *HAPLA_RESTRICT se, const double *HAPLA_RESTRICT ss,
        const double *HAPLA_RESTRICT fc0, const double *HAPLA_RESTRICT fc1,
        double sc0, double sc1, double cp_prev0, double cp_prev1,
        double ri_c0_0, double ri_c0_1,
        double *HAPLA_RESTRICT b0, double *HAPLA_RESTRICT b1,
        double *HAPLA_RESTRICT ca0, double *HAPLA_RESTRICT ca1,
        double *HAPLA_RESTRICT F0_loc, double *HAPLA_RESTRICT F1_loc,
        double *HAPLA_RESTRICT G0, double *HAPLA_RESTRICT G1,
        double *HAPLA_RESTRICT c0_out, double *HAPLA_RESTRICT c1_out,
        uint8_t *HAPLA_RESTRICT D0, uint8_t *HAPLA_RESTRICT D1,
        double *HAPLA_RESTRICT P0, double *HAPLA_RESTRICT P1
    ) {
        int64_t L = c1 - c0, stride = K_pad + 2, step = var_mode ? 1 : 0;
        double qb[260], f0[260], f1[260], v0[260], v1[260], ones[260];
        double cp0_loc[HAPLA_PAIR_CHUNK], cp1_loc[HAPLA_PAIR_CHUNK];
        int32_t rw0_loc[HAPLA_PAIR_CHUNK], rw1_loc[HAPLA_PAIR_CHUNK];
        double ri0_loc[HAPLA_PAIR_CHUNK], ri1_loc[HAPLA_PAIR_CHUNK];
        const double *p0_loc[HAPLA_PAIR_CHUNK], *p1_loc[HAPLA_PAIR_CHUNK];
        for (int64_t k = 0; k < K; k++) { qb[k] = q[k]; ones[k] = 1.0; }
        for (int64_t k = K; k < K_pad; k++) { qb[k] = 0.0; ones[k] = 0.0; }
        ones[K_pad] = 0.0; ones[K_pad + 1] = 0.0;
        memcpy(f0, fc0, (size_t)K_pad * sizeof(double));
        memcpy(f1, fc1, (size_t)K_pad * sizeof(double));
        memcpy(F0_loc, f0, (size_t)K_pad * sizeof(double));
        memcpy(F1_loc, f1, (size_t)K_pad * sizeof(double));
        const double *p0, *p1;
        HAPLA_PAIR_RESOLVE(beg + c0, p0, p1);
        p0_loc[0] = p0; p1_loc[0] = p1;
        double s0 = sc0, s1 = sc1;
        cp0_loc[0] = s0; cp1_loc[0] = s1;
        int32_t nr0 = 0, nr1 = 0;
        for (int64_t lw = 1; lw < L; lw++) {
            int64_t w = c0 + lw;
            HAPLA_PAIR_RESOLVE(beg + w, p0, p1);
            p0_loc[lw] = p0; p1_loc[lw] = p1;
            double e = se[w * step], s = ss[w * step];
            __m256d ve = _mm256_set1_pd(e);
            __m256d vs0 = _mm256_set1_pd(s * s0), vs1 = _mm256_set1_pd(s * s1);
            __m256d acc0 = _mm256_setzero_pd(), acc1 = _mm256_setzero_pd();
            if (lw + 4 < L && use[beg + w + 4]) {
                int64_t _ap = beg + w + 4, _cp = c[_ap], _kwp = c[_ap + 1] - _cp;
                uint8_t _z0p = z0[_ap], _z1p = z1[_ap];
                if (_z0p != 255 && (int64_t)_z0p < _kwp)
                    _mm_prefetch((const char *)(scaled + (_cp + (int64_t)_z0p) * stride), _MM_HINT_T0);
                if (_z1p != 255 && (int64_t)_z1p < _kwp)
                    _mm_prefetch((const char *)(scaled + (_cp + (int64_t)_z1p) * stride), _MM_HINT_T0);
            }
            for (int64_t k = 0; k < K_pad; k += 4) {
                __m256d vq = _mm256_loadu_pd(qb + k);
                __m256d vp0 = _mm256_loadu_pd(p0 + k);
                __m256d vp1 = _mm256_loadu_pd(p1 + k);
                __m256d t0 = _mm256_mul_pd(vp0, _mm256_fmadd_pd(vs0, vq,
                    _mm256_mul_pd(ve, _mm256_loadu_pd(f0 + k))));
                __m256d t1 = _mm256_mul_pd(vp1, _mm256_fmadd_pd(vs1, vq,
                    _mm256_mul_pd(ve, _mm256_loadu_pd(f1 + k))));
                _mm256_storeu_pd(f0 + k, t0); _mm256_storeu_pd(f1 + k, t1);
                acc0 = _mm256_add_pd(acc0, t0); acc1 = _mm256_add_pd(acc1, t1);
            }
            s0 = hapla_hsum256_pd(acc0); s1 = hapla_hsum256_pd(acc1);
            if (!(s0 >= 1e-50)) {
                double inv = 1.0 / s0;
                ri0_loc[nr0] = inv; rw0_loc[nr0++] = (int32_t)lw;
                s0 = 1.0;
                __m256d vi = _mm256_set1_pd(inv);
                for (int64_t k = 0; k < K_pad; k += 4)
                    _mm256_storeu_pd(f0 + k, _mm256_mul_pd(_mm256_loadu_pd(f0 + k), vi));
            }
            if (!(s1 >= 1e-50)) {
                double inv = 1.0 / s1;
                ri1_loc[nr1] = inv; rw1_loc[nr1++] = (int32_t)lw;
                s1 = 1.0;
                __m256d vi = _mm256_set1_pd(inv);
                for (int64_t k = 0; k < K_pad; k += 4)
                    _mm256_storeu_pd(f1 + k, _mm256_mul_pd(_mm256_loadu_pd(f1 + k), vi));
            }
            memcpy(F0_loc + lw * K_pad, f0, (size_t)K_pad * sizeof(double));
            memcpy(F1_loc + lw * K_pad, f1, (size_t)K_pad * sizeof(double));
            cp0_loc[lw] = s0; cp1_loc[lw] = s1;
        }
        int32_t r0 = nr0 - 1, r1 = nr1 - 1;
        int32_t nxt0 = r0 >= 0 ? rw0_loc[r0] : -1;
        int32_t nxt1 = r1 >= 0 ? rw1_loc[r1] : -1;
        int64_t lw_min = (c0 == 0) ? 1 : 0;
        if (D0 != NULL) {
            double g0_buf[260], g1_buf[260];
            for (int64_t lw = L - 1; lw >= lw_min; lw--) {
                int64_t w = c0 + lw;
                p0 = p0_loc[lw]; p1 = p1_loc[lw];
                const double *fw0 = F0_loc + lw * K_pad, *fw1 = F1_loc + lw * K_pad;
                double e = se[w * step], s = ss[w * step];
                __m256d t0 = _mm256_setzero_pd(), t1 = _mm256_setzero_pd();
                for (int64_t k = 0; k < K_pad; k += 4) {
                    __m256d vq = _mm256_loadu_pd(qb + k);
                    __m256d vb0 = _mm256_loadu_pd(b0 + k), vb1 = _mm256_loadu_pd(b1 + k);
                    __m256d vp0 = _mm256_loadu_pd(p0 + k);
                    __m256d vp1 = _mm256_loadu_pd(p1 + k);
                    _mm256_storeu_pd(g0_buf + k, _mm256_mul_pd(_mm256_loadu_pd(fw0 + k), vb0));
                    _mm256_storeu_pd(g1_buf + k, _mm256_mul_pd(_mm256_loadu_pd(fw1 + k), vb1));
                    __m256d vv0 = _mm256_mul_pd(vp0, vb0), vv1 = _mm256_mul_pd(vp1, vb1);
                    _mm256_storeu_pd(v0 + k, vv0); _mm256_storeu_pd(v1 + k, vv1);
                    t0 = _mm256_fmadd_pd(vq, vv0, t0); t1 = _mm256_fmadd_pd(vq, vv1, t1);
                }
                double best0 = g0_buf[0], best1 = g1_buf[0];
                int64_t dst0 = 0, dst1 = 0;
                for (int64_t k = 1; k < K; k++) {
                    if (g0_buf[k] > best0) { best0 = g0_buf[k]; dst0 = k; }
                    if (g1_buf[k] > best1) { best1 = g1_buf[k]; dst1 = k; }
                }
                D0[w] = (uint8_t)dst0; D1[w] = (uint8_t)dst1;
                if (P0 != NULL) { P0[w] = best0; P1[w] = best1; }
                double tot0 = hapla_hsum256_pd(t0), tot1 = hapla_hsum256_pd(t1);
                int is0 = (lw > 0) ? (lw == nxt0) : (ri_c0_0 != 0.0);
                double inv0 = (lw > 0) ? (is0 ? ri0_loc[r0--] : 1.0) : ri_c0_0;
                if (lw > 0 && is0) nxt0 = r0 >= 0 ? rw0_loc[r0] : -1;
                int is1 = (lw > 0) ? (lw == nxt1) : (ri_c0_1 != 0.0);
                double inv1 = (lw > 0) ? (is1 ? ri1_loc[r1--] : 1.0) : ri_c0_1;
                if (lw > 0 && is1) nxt1 = r1 >= 0 ? rw1_loc[r1] : -1;
                if (is0) {
                    if (var_mode && !isfinite(tot0)) return -1;
                    __m256d ve_sc = _mm256_set1_pd(e * inv0);
                    __m256d vst = _mm256_set1_pd((s * tot0) * inv0);
                    for (int64_t k = 0; k < K_pad; k += 4)
                        _mm256_storeu_pd(b0 + k, _mm256_fmadd_pd(ve_sc, _mm256_loadu_pd(v0 + k), vst));
                    if (var_mode) for (int64_t k = 0; k < K; k++) if (!(b0[k] <= 1e140)) return -1;
                } else {
                    if (HAPLA_UNLIKELY(var_mode && s == 0.0)) {
                        for (int64_t k = 0; k < K; k++) {
                            double bk = e * v0[k];
                            if (b0[k] > 0.0 && p0[k] > 0.0 && bk < 1e-200) return -1;
                            b0[k] = bk;
                        }
                    } else {
                        __m256d ve = _mm256_set1_pd(e), vst = _mm256_set1_pd(s * tot0);
                        for (int64_t k = 0; k < K_pad; k += 4)
                            _mm256_storeu_pd(b0 + k, _mm256_fmadd_pd(ve, _mm256_loadu_pd(v0 + k), vst));
                    }
                }
                if (is1) {
                    if (var_mode && !isfinite(tot1)) return -1;
                    __m256d ve_sc = _mm256_set1_pd(e * inv1);
                    __m256d vst = _mm256_set1_pd((s * tot1) * inv1);
                    for (int64_t k = 0; k < K_pad; k += 4)
                        _mm256_storeu_pd(b1 + k, _mm256_fmadd_pd(ve_sc, _mm256_loadu_pd(v1 + k), vst));
                    if (var_mode) for (int64_t k = 0; k < K; k++) if (!(b1[k] <= 1e140)) return -1;
                } else {
                    if (HAPLA_UNLIKELY(var_mode && s == 0.0)) {
                        for (int64_t k = 0; k < K; k++) {
                            double bk = e * v1[k];
                            if (b1[k] > 0.0 && p1[k] > 0.0 && bk < 1e-200) return -1;
                            b1[k] = bk;
                        }
                    } else {
                        __m256d ve = _mm256_set1_pd(e), vst = _mm256_set1_pd(s * tot1);
                        for (int64_t k = 0; k < K_pad; k += 4)
                            _mm256_storeu_pd(b1 + k, _mm256_fmadd_pd(ve, _mm256_loadu_pd(v1 + k), vst));
                    }
                }
            }
            if (c0 == 0) {
                double best0 = F0_loc[0] * b0[0], best1 = F1_loc[0] * b1[0];
                int64_t dst0 = 0, dst1 = 0;
                for (int64_t k = 1; k < K; k++) {
                    double g0 = F0_loc[k] * b0[k]; if (g0 > best0) { best0 = g0; dst0 = k; }
                    double g1 = F1_loc[k] * b1[k]; if (g1 > best1) { best1 = g1; dst1 = k; }
                }
                D0[0] = (uint8_t)dst0; D1[0] = (uint8_t)dst1;
                if (P0 != NULL) { P0[0] = best0; P1[0] = best1; }
            }
            return 0;
        }
        for (int64_t lw = L - 1; lw >= lw_min; lw--) {
            int64_t w = c0 + lw;
            p0 = p0_loc[lw]; p1 = p1_loc[lw];
            const double *fw0 = F0_loc + lw * K_pad, *fw1 = F1_loc + lw * K_pad;
            double *go0 = G0 + lw * K_pad, *go1 = G1 + lw * K_pad;
            double e = se[w * step], s = ss[w * step];
            int is0 = (lw > 0) ? (lw == nxt0) : (ri_c0_0 != 0.0);
            double inv0 = (lw > 0) ? (is0 ? ri0_loc[r0--] : 1.0) : (is0 ? ri_c0_0 : 1.0);
            if (lw > 0 && is0) nxt0 = r0 >= 0 ? rw0_loc[r0] : -1;
            int is1 = (lw > 0) ? (lw == nxt1) : (ri_c0_1 != 0.0);
            double inv1 = (lw > 0) ? (is1 ? ri1_loc[r1--] : 1.0) : (is1 ? ri_c0_1 : 1.0);
            if (lw > 0 && is1) nxt1 = r1 >= 0 ? rw1_loc[r1] : -1;
            double cp0p = (lw > 0) ? cp0_loc[lw - 1] : cp_prev0;
            double cp1p = (lw > 0) ? cp1_loc[lw - 1] : cp_prev1;
            __m256d vw0 = _mm256_set1_pd(is0 ? ((s * cp0p) * inv0) : (s * cp0p));
            __m256d vw1 = _mm256_set1_pd(is1 ? ((s * cp1p) * inv1) : (s * cp1p));
            __m256d t0 = _mm256_setzero_pd(), t1 = _mm256_setzero_pd();
            for (int64_t k = 0; k < K_pad; k += 4) {
                __m256d vq = _mm256_loadu_pd(qb + k);
                __m256d vb0 = _mm256_loadu_pd(b0 + k), vb1 = _mm256_loadu_pd(b1 + k);
                __m256d vp0 = _mm256_loadu_pd(p0 + k);
                __m256d vp1 = _mm256_loadu_pd(p1 + k);
                _mm256_storeu_pd(go0 + k, _mm256_mul_pd(_mm256_loadu_pd(fw0 + k), vb0));
                _mm256_storeu_pd(go1 + k, _mm256_mul_pd(_mm256_loadu_pd(fw1 + k), vb1));
                __m256d vv0 = _mm256_mul_pd(vp0, vb0), vv1 = _mm256_mul_pd(vp1, vb1);
                _mm256_storeu_pd(v0 + k, vv0); _mm256_storeu_pd(v1 + k, vv1);
                __m256d qv0 = _mm256_mul_pd(vq, vv0), qv1 = _mm256_mul_pd(vq, vv1);
                t0 = _mm256_add_pd(t0, qv0); t1 = _mm256_add_pd(t1, qv1);
                _mm256_storeu_pd(ca0 + k, _mm256_fmadd_pd(vw0, qv0, _mm256_loadu_pd(ca0 + k)));
                _mm256_storeu_pd(ca1 + k, _mm256_fmadd_pd(vw1, qv1, _mm256_loadu_pd(ca1 + k)));
            }
            double tot0 = hapla_hsum256_pd(t0), tot1 = hapla_hsum256_pd(t1);
            if (is0) {
                if (var_mode && !isfinite(tot0)) return -1;
                __m256d ve_sc = _mm256_set1_pd(e * inv0);
                __m256d vst = _mm256_set1_pd((s * tot0) * inv0);
                for (int64_t k = 0; k < K_pad; k += 4)
                    _mm256_storeu_pd(b0 + k, _mm256_fmadd_pd(ve_sc, _mm256_loadu_pd(v0 + k), vst));
                if (var_mode) for (int64_t k = 0; k < K; k++) if (!(b0[k] <= 1e140)) return -1;
            } else {
                if (HAPLA_UNLIKELY(var_mode && s == 0.0)) {
                    for (int64_t k = 0; k < K; k++) {
                        double bk = e * v0[k];
                        if (b0[k] > 0.0 && p0[k] > 0.0 && bk < 1e-200) return -1;
                        b0[k] = bk;
                    }
                } else {
                    __m256d ve = _mm256_set1_pd(e), vst = _mm256_set1_pd(s * tot0);
                    for (int64_t k = 0; k < K_pad; k += 4)
                        _mm256_storeu_pd(b0 + k, _mm256_fmadd_pd(ve, _mm256_loadu_pd(v0 + k), vst));
                }
            }
            if (is1) {
                if (var_mode && !isfinite(tot1)) return -1;
                __m256d ve_sc = _mm256_set1_pd(e * inv1);
                __m256d vst = _mm256_set1_pd((s * tot1) * inv1);
                for (int64_t k = 0; k < K_pad; k += 4)
                    _mm256_storeu_pd(b1 + k, _mm256_fmadd_pd(ve_sc, _mm256_loadu_pd(v1 + k), vst));
                if (var_mode) for (int64_t k = 0; k < K; k++) if (!(b1[k] <= 1e140)) return -1;
            } else {
                if (HAPLA_UNLIKELY(var_mode && s == 0.0)) {
                    for (int64_t k = 0; k < K; k++) {
                        double bk = e * v1[k];
                        if (b1[k] > 0.0 && p1[k] > 0.0 && bk < 1e-200) return -1;
                        b1[k] = bk;
                    }
                } else {
                    __m256d ve = _mm256_set1_pd(e), vst = _mm256_set1_pd(s * tot1);
                    for (int64_t k = 0; k < K_pad; k += 4)
                        _mm256_storeu_pd(b1 + k, _mm256_fmadd_pd(ve, _mm256_loadu_pd(v1 + k), vst));
                }
            }
        }
        if (c0 == 0) {
            for (int64_t k = 0; k < K; k++) {
                double g0 = F0_loc[k] * b0[k], g1 = F1_loc[k] * b1[k];
                G0[k] = g0; G1[k] = g1;
                c0_out[k] += ca0[k] + g0;
                c1_out[k] += ca1[k] + g1;
            }
        }
        return 0;
    }
    #endif

    #if HAPLA_AVX512
    // AVX-512 register-blocked diploid-pair forward for NV=1 (K_pad=8) and NV=2 (K_pad=16)
    #define HAPLA_DEFINE_PAIR_FWD_AVX512(NV)                                                \
    HAPLA_TARGET_AVX512                                                                     \
    static int hapla_fb_pair_fwd_avx512_v##NV(                                              \
        int var_mode,                                                                       \
        const uint8_t *HAPLA_RESTRICT z0, const uint8_t *HAPLA_RESTRICT z1,                 \
        const double *HAPLA_RESTRICT scaled, const int64_t *HAPLA_RESTRICT c,               \
        const uint8_t *HAPLA_RESTRICT use, int64_t beg,                                     \
        const double *HAPLA_RESTRICT q, int64_t W, int64_t K,                               \
        const double *HAPLA_RESTRICT se, const double *HAPLA_RESTRICT ss,                   \
        double *HAPLA_RESTRICT F_ckpt0, double *HAPLA_RESTRICT F_ckpt1,                     \
        double *HAPLA_RESTRICT S_ckpt0, double *HAPLA_RESTRICT S_ckpt1,                     \
        double *HAPLA_RESTRICT CP_prev0, double *HAPLA_RESTRICT CP_prev1,                   \
        double *HAPLA_RESTRICT RI_ckpt0, double *HAPLA_RESTRICT RI_ckpt1,                   \
        double *HAPLA_RESTRICT B0_out, double *HAPLA_RESTRICT B1_out,                       \
        double *HAPLA_RESTRICT ll0_out, double *HAPLA_RESTRICT ll1_out                      \
    ) {                                                                                     \
        const int64_t K_pad = (NV) * 8, stride = K_pad + 2;                                 \
        double qb[(NV) * 8], ones[(NV) * 8 + 2];                                            \
        for (int64_t k = 0; k < K; k++) { qb[k] = q[k]; ones[k] = 1.0; }                    \
        for (int64_t k = K; k < K_pad; k++) { qb[k] = 0.0; ones[k] = 0.0; }                 \
        ones[K_pad] = 0.0; ones[K_pad + 1] = 0.0;                                           \
        __m512d vq[NV], vf0[NV], vf1[NV];                                                   \
        for (int j = 0; j < (NV); j++) vq[j] = _mm512_loadu_pd(qb + j * 8);                 \
        const double *p0, *p1;                                                              \
        HAPLA_PAIR_RESOLVE(beg, p0, p1);                                                    \
        double sh0 = p0[K_pad], sh1 = p1[K_pad];                                            \
        __m512d acc0 = _mm512_setzero_pd(), acc1 = _mm512_setzero_pd();                     \
        for (int j = 0; j < (NV); j++) {                                                    \
            vf0[j] = _mm512_mul_pd(_mm512_loadu_pd(p0 + j * 8), vq[j]);                     \
            vf1[j] = _mm512_mul_pd(_mm512_loadu_pd(p1 + j * 8), vq[j]);                     \
            acc0 = _mm512_add_pd(acc0, vf0[j]);                                             \
            acc1 = _mm512_add_pd(acc1, vf1[j]);                                             \
        }                                                                                   \
        double s0 = hapla_hsum512_pd(acc0), s1 = hapla_hsum512_pd(acc1);                    \
        if (!(s0 >= 1e-140) || !(s1 >= 1e-140)) return -1;                                  \
        double ll0 = 0.0, ll1 = 0.0;                                                        \
        if (!(s0 >= 1e-50)) {                                                               \
            double inv = 1.0 / s0; ll0 = log(s0); s0 = 1.0;                                 \
            __m512d vi = _mm512_set1_pd(inv);                                               \
            for (int j = 0; j < (NV); j++) vf0[j] = _mm512_mul_pd(vf0[j], vi);              \
        }                                                                                   \
        if (!(s1 >= 1e-50)) {                                                               \
            double inv = 1.0 / s1; ll1 = log(s1); s1 = 1.0;                                 \
            __m512d vi = _mm512_set1_pd(inv);                                               \
            for (int j = 0; j < (NV); j++) vf1[j] = _mm512_mul_pd(vf1[j], vi);              \
        }                                                                                   \
        if (F_ckpt0 != NULL) {                                                              \
            for (int j = 0; j < (NV); j++) {                                                \
                _mm512_storeu_pd(F_ckpt0 + j * 8, vf0[j]);                                  \
                _mm512_storeu_pd(F_ckpt1 + j * 8, vf1[j]);                                  \
            }                                                                               \
            S_ckpt0[0] = s0; S_ckpt1[0] = s1;                                               \
            CP_prev0[0] = 0.0; CP_prev1[0] = 0.0;                                           \
            RI_ckpt0[0] = 0.0; RI_ckpt1[0] = 0.0;                                           \
        }                                                                                   \
        int64_t step = var_mode ? 1 : 0;                                                    \
        int64_t next_ck = HAPLA_PAIR_CHUNK, blk = 1;                                        \
        for (int64_t w = 1; w < W; w++) {                                                   \
            double prev_s0 = s0, prev_s1 = s1;                                              \
            HAPLA_PAIR_RESOLVE(beg + w, p0, p1);                                            \
            sh0 += p0[K_pad]; sh1 += p1[K_pad];                                             \
            double e = se[w * step], s = ss[w * step];                                      \
            __m512d ve = _mm512_set1_pd(e);                                                 \
            __m512d vs0 = _mm512_set1_pd(s * s0), vs1 = _mm512_set1_pd(s * s1);             \
            acc0 = _mm512_setzero_pd(); acc1 = _mm512_setzero_pd();                         \
            if (w + 4 < W && use[beg + w + 4]) {                                            \
                int64_t _ap = beg + w + 4, _cp = c[_ap], _kwp = c[_ap + 1] - _cp;           \
                uint8_t _z0p = z0[_ap], _z1p = z1[_ap];                                     \
                if (_z0p != 255 && (int64_t)_z0p < _kwp)                                    \
                    _mm_prefetch((const char *)(scaled + (_cp + (int64_t)_z0p) * stride),   \
                        _MM_HINT_T0);                                                       \
                if (_z1p != 255 && (int64_t)_z1p < _kwp)                                    \
                    _mm_prefetch((const char *)(scaled + (_cp + (int64_t)_z1p) * stride),   \
                        _MM_HINT_T0);                                                       \
            }                                                                               \
            if (HAPLA_UNLIKELY(s == 0.0)) {                                                 \
                if (p0[K_pad + 1] > 200.0 || p1[K_pad + 1] > 200.0) return -1;              \
                if (w == 1 || ss[(w - 1) * step] > 0.0) {                                   \
                    const double *pp0, *pp1;                                                \
                    HAPLA_PAIR_RESOLVE(beg + w - 1, pp0, pp1);                              \
                    if (pp0[K_pad + 1] > 200.0 || pp1[K_pad + 1] > 200.0) return -1;        \
                }                                                                           \
                double _f0[(NV) * 8], _f1[(NV) * 8];                                        \
                for (int j = 0; j < (NV); j++) {                                            \
                    _mm512_storeu_pd(_f0 + j * 8, vf0[j]);                                  \
                    _mm512_storeu_pd(_f1 + j * 8, vf1[j]);                                  \
                }                                                                           \
                for (int64_t k = 0; k < K; k++) {                                           \
                    double u0 = e * _f0[k], v0 = p0[k] * u0;                                \
                    double u1 = e * _f1[k], v1 = p1[k] * u1;                                \
                    if ((u0 > 0.0 && p0[k] > 0.0 && v0 < 1e-200)                            \
                        || (u1 > 0.0 && p1[k] > 0.0 && v1 < 1e-200)) return -1;             \
                    _f0[k] = v0; _f1[k] = v1;                                               \
                }                                                                           \
                for (int j = 0; j < (NV); j++) {                                            \
                    vf0[j] = _mm512_loadu_pd(_f0 + j * 8);                                  \
                    vf1[j] = _mm512_loadu_pd(_f1 + j * 8);                                  \
                    acc0 = _mm512_add_pd(acc0, vf0[j]);                                     \
                    acc1 = _mm512_add_pd(acc1, vf1[j]);                                     \
                }                                                                           \
            } else {                                                                        \
                for (int j = 0; j < (NV); j++) {                                            \
                    vf0[j] = _mm512_mul_pd(_mm512_loadu_pd(p0 + j * 8),                     \
                        _mm512_fmadd_pd(vs0, vq[j], _mm512_mul_pd(ve, vf0[j])));            \
                    vf1[j] = _mm512_mul_pd(_mm512_loadu_pd(p1 + j * 8),                     \
                        _mm512_fmadd_pd(vs1, vq[j], _mm512_mul_pd(ve, vf1[j])));            \
                    acc0 = _mm512_add_pd(acc0, vf0[j]);                                     \
                    acc1 = _mm512_add_pd(acc1, vf1[j]);                                     \
                }                                                                           \
            }                                                                               \
            s0 = hapla_hsum512_pd(acc0); s1 = hapla_hsum512_pd(acc1);                       \
            double ri0_w = 0.0, ri1_w = 0.0;                                                \
            if (!(s0 >= 1e-50)) {                                                           \
                if (!(s0 >= 1e-140)) return -1;                                             \
                double inv = 1.0 / s0; ri0_w = inv; ll0 += log(s0); s0 = 1.0;               \
                __m512d vi = _mm512_set1_pd(inv);                                           \
                for (int j = 0; j < (NV); j++) vf0[j] = _mm512_mul_pd(vf0[j], vi);          \
            }                                                                               \
            if (!(s1 >= 1e-50)) {                                                           \
                if (!(s1 >= 1e-140)) return -1;                                             \
                double inv = 1.0 / s1; ri1_w = inv; ll1 += log(s1); s1 = 1.0;               \
                __m512d vi = _mm512_set1_pd(inv);                                           \
                for (int j = 0; j < (NV); j++) vf1[j] = _mm512_mul_pd(vf1[j], vi);          \
            }                                                                               \
            if (F_ckpt0 != NULL && w == next_ck) {                                          \
                double *fc0 = F_ckpt0 + blk * K_pad, *fc1 = F_ckpt1 + blk * K_pad;          \
                for (int j = 0; j < (NV); j++) {                                            \
                    _mm512_storeu_pd(fc0 + j * 8, vf0[j]);                                  \
                    _mm512_storeu_pd(fc1 + j * 8, vf1[j]);                                  \
                }                                                                           \
                S_ckpt0[blk] = s0; S_ckpt1[blk] = s1;                                       \
                CP_prev0[blk] = prev_s0; CP_prev1[blk] = prev_s1;                           \
                RI_ckpt0[blk] = ri0_w; RI_ckpt1[blk] = ri1_w;                               \
                blk++;                                                                      \
                next_ck += HAPLA_PAIR_CHUNK;                                                \
            }                                                                               \
        }                                                                                   \
        double r0 = sh0 + (ll0 + log(s0));                                                  \
        double r1 = sh1 + (ll1 + log(s1));                                                  \
        if (!isfinite(r0) || !isfinite(r1)) return -1;                                      \
        *ll0_out = r0; *ll1_out = r1;                                                       \
        if (B0_out != NULL) {                                                               \
            double ie0 = 1.0 / s0, ie1 = 1.0 / s1;                                          \
            for (int64_t k = 0; k < K; k++) { B0_out[k] = ie0; B1_out[k] = ie1; }           \
            for (int64_t k = K; k < K_pad; k++) { B0_out[k] = 0.0; B1_out[k] = 0.0; }       \
        }                                                                                   \
        return 0;                                                                           \
    }
    HAPLA_DEFINE_PAIR_FWD_AVX512(1)
    HAPLA_DEFINE_PAIR_FWD_AVX512(2)

    // AVX-512 register-blocked chunk backward for NV=1 (K_pad=8) and NV=2 (K_pad=16)
    #define HAPLA_DEFINE_PAIR_BWD_AVX512(NV)                                                \
    HAPLA_TARGET_AVX512                                                                     \
    static int hapla_fb_pair_bwd_chunk_avx512_v##NV(                                        \
        int var_mode,                                                                       \
        const uint8_t *HAPLA_RESTRICT z0, const uint8_t *HAPLA_RESTRICT z1,                 \
        const double *HAPLA_RESTRICT scaled, const int64_t *HAPLA_RESTRICT c,               \
        const uint8_t *HAPLA_RESTRICT use, int64_t beg,                                     \
        const double *HAPLA_RESTRICT q,                                                     \
        int64_t c0, int64_t c1, int64_t K,                                                  \
        const double *HAPLA_RESTRICT se, const double *HAPLA_RESTRICT ss,                   \
        const double *HAPLA_RESTRICT fc0, const double *HAPLA_RESTRICT fc1,                 \
        double sc0, double sc1, double cp_prev0, double cp_prev1,                           \
        double ri_c0_0, double ri_c0_1,                                                     \
        double *HAPLA_RESTRICT b0_st, double *HAPLA_RESTRICT b1_st,                         \
        double *HAPLA_RESTRICT ca0_st, double *HAPLA_RESTRICT ca1_st,                       \
        double *HAPLA_RESTRICT F0_loc, double *HAPLA_RESTRICT F1_loc,                       \
        double *HAPLA_RESTRICT G0, double *HAPLA_RESTRICT G1,                               \
        double *HAPLA_RESTRICT c0_out, double *HAPLA_RESTRICT c1_out,                       \
        uint8_t *HAPLA_RESTRICT D0, uint8_t *HAPLA_RESTRICT D1,                             \
        double *HAPLA_RESTRICT P0, double *HAPLA_RESTRICT P1                                \
    ) {                                                                                     \
        const int64_t K_pad = (NV) * 8, stride = K_pad + 2;                                 \
        int64_t L = c1 - c0, step = var_mode ? 1 : 0;                                       \
        double qb[(NV) * 8], ones[(NV) * 8 + 2];                                            \
        double cp0_loc[HAPLA_PAIR_CHUNK], cp1_loc[HAPLA_PAIR_CHUNK];                        \
        int32_t rw0_loc[HAPLA_PAIR_CHUNK], rw1_loc[HAPLA_PAIR_CHUNK];                       \
        double ri0_loc[HAPLA_PAIR_CHUNK], ri1_loc[HAPLA_PAIR_CHUNK];                        \
        const double *p0_loc[HAPLA_PAIR_CHUNK], *p1_loc[HAPLA_PAIR_CHUNK];                  \
        for (int64_t k = 0; k < K; k++) { qb[k] = q[k]; ones[k] = 1.0; }                    \
        for (int64_t k = K; k < K_pad; k++) { qb[k] = 0.0; ones[k] = 0.0; }                 \
        ones[K_pad] = 0.0; ones[K_pad + 1] = 0.0;                                           \
        __m512d vq[NV], vf0[NV], vf1[NV];                                                   \
        for (int j = 0; j < (NV); j++) {                                                    \
            vq[j] = _mm512_loadu_pd(qb + j * 8);                                            \
            vf0[j] = _mm512_loadu_pd(fc0 + j * 8);                                          \
            vf1[j] = _mm512_loadu_pd(fc1 + j * 8);                                          \
            _mm512_storeu_pd(F0_loc + j * 8, vf0[j]);                                       \
            _mm512_storeu_pd(F1_loc + j * 8, vf1[j]);                                       \
        }                                                                                   \
        const double *p0, *p1;                                                              \
        HAPLA_PAIR_RESOLVE(beg + c0, p0, p1);                                               \
        p0_loc[0] = p0; p1_loc[0] = p1;                                                     \
        double s0 = sc0, s1 = sc1;                                                          \
        cp0_loc[0] = s0; cp1_loc[0] = s1;                                                   \
        int32_t nr0 = 0, nr1 = 0;                                                           \
        for (int64_t lw = 1; lw < L; lw++) {                                                \
            int64_t w = c0 + lw;                                                            \
            HAPLA_PAIR_RESOLVE(beg + w, p0, p1);                                            \
            p0_loc[lw] = p0; p1_loc[lw] = p1;                                               \
            if (lw + 4 < L && use[beg + w + 4]) {                                           \
                int64_t _ap = beg + w + 4, _cp = c[_ap], _kwp = c[_ap + 1] - _cp;           \
                uint8_t _z0p = z0[_ap], _z1p = z1[_ap];                                     \
                if (_z0p != 255 && (int64_t)_z0p < _kwp)                                    \
                    _mm_prefetch((const char *)(scaled + (_cp + (int64_t)_z0p) * stride),   \
                        _MM_HINT_T0);                                                       \
                if (_z1p != 255 && (int64_t)_z1p < _kwp)                                    \
                    _mm_prefetch((const char *)(scaled + (_cp + (int64_t)_z1p) * stride),   \
                        _MM_HINT_T0);                                                       \
            }                                                                               \
            double e = se[w * step], s = ss[w * step];                                      \
            __m512d ve = _mm512_set1_pd(e);                                                 \
            __m512d vs0 = _mm512_set1_pd(s * s0), vs1 = _mm512_set1_pd(s * s1);             \
            __m512d acc0 = _mm512_setzero_pd(), acc1 = _mm512_setzero_pd();                 \
            for (int j = 0; j < (NV); j++) {                                                \
                vf0[j] = _mm512_mul_pd(_mm512_loadu_pd(p0 + j * 8),                         \
                    _mm512_fmadd_pd(vs0, vq[j], _mm512_mul_pd(ve, vf0[j])));                \
                vf1[j] = _mm512_mul_pd(_mm512_loadu_pd(p1 + j * 8),                         \
                    _mm512_fmadd_pd(vs1, vq[j], _mm512_mul_pd(ve, vf1[j])));                \
                acc0 = _mm512_add_pd(acc0, vf0[j]);                                         \
                acc1 = _mm512_add_pd(acc1, vf1[j]);                                         \
            }                                                                               \
            s0 = hapla_hsum512_pd(acc0); s1 = hapla_hsum512_pd(acc1);                       \
            if (!(s0 >= 1e-50)) {                                                           \
                double inv = 1.0 / s0;                                                      \
                ri0_loc[nr0] = inv; rw0_loc[nr0++] = (int32_t)lw;                           \
                s0 = 1.0;                                                                   \
                __m512d vi = _mm512_set1_pd(inv);                                           \
                for (int j = 0; j < (NV); j++) vf0[j] = _mm512_mul_pd(vf0[j], vi);          \
            }                                                                               \
            if (!(s1 >= 1e-50)) {                                                           \
                double inv = 1.0 / s1;                                                      \
                ri1_loc[nr1] = inv; rw1_loc[nr1++] = (int32_t)lw;                           \
                s1 = 1.0;                                                                   \
                __m512d vi = _mm512_set1_pd(inv);                                           \
                for (int j = 0; j < (NV); j++) vf1[j] = _mm512_mul_pd(vf1[j], vi);          \
            }                                                                               \
            double *fw0 = F0_loc + lw * K_pad, *fw1 = F1_loc + lw * K_pad;                  \
            for (int j = 0; j < (NV); j++) {                                                \
                _mm512_storeu_pd(fw0 + j * 8, vf0[j]);                                      \
                _mm512_storeu_pd(fw1 + j * 8, vf1[j]);                                      \
            }                                                                               \
            cp0_loc[lw] = s0; cp1_loc[lw] = s1;                                             \
        }                                                                                   \
        __m512d vb0[NV], vb1[NV], vv0[NV], vv1[NV];                                         \
        for (int j = 0; j < (NV); j++) {                                                    \
            vb0[j] = _mm512_loadu_pd(b0_st + j * 8);                                        \
            vb1[j] = _mm512_loadu_pd(b1_st + j * 8);                                        \
        }                                                                                   \
        int32_t r0 = nr0 - 1, r1 = nr1 - 1;                                                 \
        int32_t nxt0 = r0 >= 0 ? rw0_loc[r0] : -1;                                          \
        int32_t nxt1 = r1 >= 0 ? rw1_loc[r1] : -1;                                          \
        int64_t lw_min = (c0 == 0) ? 1 : 0;                                                 \
        if (D0 != NULL) {                                                                   \
            const unsigned kmask = (1U << K) - 1U;                                          \
            for (int64_t lw = L - 1; lw >= lw_min; lw--) {                                  \
                int64_t w = c0 + lw;                                                        \
                p0 = p0_loc[lw]; p1 = p1_loc[lw];                                           \
                const double *fw0 = F0_loc + lw * K_pad, *fw1 = F1_loc + lw * K_pad;        \
                double e = se[w * step], s = ss[w * step];                                  \
                __m512d t0 = _mm512_setzero_pd(), t1 = _mm512_setzero_pd();                 \
                __m512d vg0[NV], vg1[NV];                                                   \
                for (int j = 0; j < (NV); j++) {                                            \
                    vg0[j] = _mm512_mul_pd(_mm512_loadu_pd(fw0 + j * 8), vb0[j]);           \
                    vg1[j] = _mm512_mul_pd(_mm512_loadu_pd(fw1 + j * 8), vb1[j]);           \
                    vv0[j] = _mm512_mul_pd(_mm512_loadu_pd(p0 + j * 8), vb0[j]);            \
                    vv1[j] = _mm512_mul_pd(_mm512_loadu_pd(p1 + j * 8), vb1[j]);            \
                    t0 = _mm512_fmadd_pd(vq[j], vv0[j], t0);                                \
                    t1 = _mm512_fmadd_pd(vq[j], vv1[j], t1);                                \
                }                                                                           \
                __m512d vm0 = vg0[0], vm1 = vg1[0];                                         \
                for (int j = 1; j < (NV); j++) {                                            \
                    vm0 = _mm512_max_pd(vm0, vg0[j]);                                       \
                    vm1 = _mm512_max_pd(vm1, vg1[j]);                                       \
                }                                                                           \
                double best0 = _mm512_reduce_max_pd(vm0);                                   \
                double best1 = _mm512_reduce_max_pd(vm1);                                   \
                __m512d vbm0 = _mm512_set1_pd(best0), vbm1 = _mm512_set1_pd(best1);         \
                unsigned eq0 = 0, eq1 = 0;                                                  \
                for (int j = 0; j < (NV); j++) {                                            \
                    eq0 |= (unsigned)_mm512_cmp_pd_mask(vg0[j], vbm0, _CMP_EQ_OQ) << (j * 8); \
                    eq1 |= (unsigned)_mm512_cmp_pd_mask(vg1[j], vbm1, _CMP_EQ_OQ) << (j * 8); \
                }                                                                           \
                eq0 &= kmask; eq1 &= kmask;                                                 \
                D0[w] = (uint8_t)(eq0 ? __builtin_ctz(eq0) : 0);                            \
                D1[w] = (uint8_t)(eq1 ? __builtin_ctz(eq1) : 0);                            \
                if (P0 != NULL) { P0[w] = best0; P1[w] = best1; }                           \
                double tot0 = hapla_hsum512_pd(t0), tot1 = hapla_hsum512_pd(t1);            \
                int is0 = (lw > 0) ? (lw == nxt0) : (ri_c0_0 != 0.0);                       \
                double inv0 = (lw > 0) ? (is0 ? ri0_loc[r0--] : 1.0) : ri_c0_0;             \
                if (lw > 0 && is0) nxt0 = r0 >= 0 ? rw0_loc[r0] : -1;                       \
                int is1 = (lw > 0) ? (lw == nxt1) : (ri_c0_1 != 0.0);                       \
                double inv1 = (lw > 0) ? (is1 ? ri1_loc[r1--] : 1.0) : ri_c0_1;             \
                if (lw > 0 && is1) nxt1 = r1 >= 0 ? rw1_loc[r1] : -1;                       \
                if (is0) {                                                                  \
                    if (var_mode && !isfinite(tot0)) return -1;                             \
                    __m512d ve_sc = _mm512_set1_pd(e * inv0);                               \
                    __m512d vst = _mm512_set1_pd((s * tot0) * inv0);                        \
                    for (int j = 0; j < (NV); j++)                                          \
                        vb0[j] = _mm512_fmadd_pd(ve_sc, vv0[j], vst);                       \
                    if (var_mode) {                                                         \
                        double chk[(NV) * 8];                                               \
                        for (int j = 0; j < (NV); j++) _mm512_storeu_pd(chk + j * 8, vb0[j]); \
                        for (int64_t k = 0; k < K; k++) if (!(chk[k] <= 1e140)) return -1;  \
                    }                                                                       \
                } else {                                                                    \
                    __m512d ve = _mm512_set1_pd(e), vst = _mm512_set1_pd(s * tot0);         \
                    if (HAPLA_UNLIKELY(var_mode && s == 0.0)) {                             \
                        double ob[(NV) * 8], nb[(NV) * 8];                                  \
                        for (int j = 0; j < (NV); j++) {                                    \
                            _mm512_storeu_pd(ob + j * 8, vb0[j]);                           \
                            vb0[j] = _mm512_mul_pd(ve, vv0[j]);                             \
                            _mm512_storeu_pd(nb + j * 8, vb0[j]);                           \
                        }                                                                   \
                        for (int64_t k = 0; k < K; k++)                                     \
                            if (ob[k] > 0.0 && p0[k] > 0.0 && nb[k] < 1e-200) return -1;    \
                    } else {                                                                \
                        for (int j = 0; j < (NV); j++)                                      \
                            vb0[j] = _mm512_fmadd_pd(ve, vv0[j], vst);                      \
                    }                                                                       \
                }                                                                           \
                if (is1) {                                                                  \
                    if (var_mode && !isfinite(tot1)) return -1;                             \
                    __m512d ve_sc = _mm512_set1_pd(e * inv1);                               \
                    __m512d vst = _mm512_set1_pd((s * tot1) * inv1);                        \
                    for (int j = 0; j < (NV); j++)                                          \
                        vb1[j] = _mm512_fmadd_pd(ve_sc, vv1[j], vst);                       \
                    if (var_mode) {                                                         \
                        double chk[(NV) * 8];                                               \
                        for (int j = 0; j < (NV); j++) _mm512_storeu_pd(chk + j * 8, vb1[j]); \
                        for (int64_t k = 0; k < K; k++) if (!(chk[k] <= 1e140)) return -1;  \
                    }                                                                       \
                } else {                                                                    \
                    __m512d ve = _mm512_set1_pd(e), vst = _mm512_set1_pd(s * tot1);         \
                    if (HAPLA_UNLIKELY(var_mode && s == 0.0)) {                             \
                        double ob[(NV) * 8], nb[(NV) * 8];                                  \
                        for (int j = 0; j < (NV); j++) {                                    \
                            _mm512_storeu_pd(ob + j * 8, vb1[j]);                           \
                            vb1[j] = _mm512_mul_pd(ve, vv1[j]);                             \
                            _mm512_storeu_pd(nb + j * 8, vb1[j]);                           \
                        }                                                                   \
                        for (int64_t k = 0; k < K; k++)                                     \
                            if (ob[k] > 0.0 && p1[k] > 0.0 && nb[k] < 1e-200) return -1;    \
                    } else {                                                                \
                        for (int j = 0; j < (NV); j++)                                      \
                            vb1[j] = _mm512_fmadd_pd(ve, vv1[j], vst);                      \
                    }                                                                       \
                }                                                                           \
            }                                                                               \
            if (c0 == 0) {                                                                  \
                double g0_buf[(NV) * 8], g1_buf[(NV) * 8];                                  \
                for (int j = 0; j < (NV); j++) {                                            \
                    _mm512_storeu_pd(g0_buf + j * 8,                                        \
                        _mm512_mul_pd(_mm512_loadu_pd(F0_loc + j * 8), vb0[j]));            \
                    _mm512_storeu_pd(g1_buf + j * 8,                                        \
                        _mm512_mul_pd(_mm512_loadu_pd(F1_loc + j * 8), vb1[j]));            \
                }                                                                           \
                double best0 = g0_buf[0], best1 = g1_buf[0];                                \
                int64_t dst0 = 0, dst1 = 0;                                                 \
                for (int64_t k = 1; k < K; k++) {                                           \
                    if (g0_buf[k] > best0) { best0 = g0_buf[k]; dst0 = k; }                 \
                    if (g1_buf[k] > best1) { best1 = g1_buf[k]; dst1 = k; }                 \
                }                                                                           \
                D0[0] = (uint8_t)dst0; D1[0] = (uint8_t)dst1;                               \
                if (P0 != NULL) { P0[0] = best0; P1[0] = best1; }                           \
            } else {                                                                        \
                for (int j = 0; j < (NV); j++) {                                            \
                    _mm512_storeu_pd(b0_st + j * 8, vb0[j]);                                \
                    _mm512_storeu_pd(b1_st + j * 8, vb1[j]);                                \
                }                                                                           \
            }                                                                               \
            return 0;                                                                       \
        }                                                                                   \
        __m512d vca0[NV], vca1[NV];                                                         \
        for (int j = 0; j < (NV); j++) {                                                    \
            vca0[j] = _mm512_loadu_pd(ca0_st + j * 8);                                      \
            vca1[j] = _mm512_loadu_pd(ca1_st + j * 8);                                      \
        }                                                                                   \
        for (int64_t lw = L - 1; lw >= lw_min; lw--) {                                      \
            int64_t w = c0 + lw;                                                            \
            p0 = p0_loc[lw]; p1 = p1_loc[lw];                                               \
            const double *fw0 = F0_loc + lw * K_pad, *fw1 = F1_loc + lw * K_pad;            \
            double *go0 = G0 + lw * K_pad, *go1 = G1 + lw * K_pad;                          \
            double e = se[w * step], s = ss[w * step];                                      \
            int is0 = (lw > 0) ? (lw == nxt0) : (ri_c0_0 != 0.0);                           \
            double inv0 = (lw > 0) ? (is0 ? ri0_loc[r0--] : 1.0) : (is0 ? ri_c0_0 : 1.0);   \
            if (lw > 0 && is0) nxt0 = r0 >= 0 ? rw0_loc[r0] : -1;                           \
            int is1 = (lw > 0) ? (lw == nxt1) : (ri_c0_1 != 0.0);                           \
            double inv1 = (lw > 0) ? (is1 ? ri1_loc[r1--] : 1.0) : (is1 ? ri_c0_1 : 1.0);   \
            if (lw > 0 && is1) nxt1 = r1 >= 0 ? rw1_loc[r1] : -1;                           \
            double cp0p = (lw > 0) ? cp0_loc[lw - 1] : cp_prev0;                            \
            double cp1p = (lw > 0) ? cp1_loc[lw - 1] : cp_prev1;                            \
            __m512d vw0 = _mm512_set1_pd(is0 ? ((s * cp0p) * inv0) : (s * cp0p));           \
            __m512d vw1 = _mm512_set1_pd(is1 ? ((s * cp1p) * inv1) : (s * cp1p));           \
            __m512d t0 = _mm512_setzero_pd(), t1 = _mm512_setzero_pd();                     \
            for (int j = 0; j < (NV); j++) {                                                \
                _mm512_storeu_pd(go0 + j * 8,                                               \
                    _mm512_mul_pd(_mm512_loadu_pd(fw0 + j * 8), vb0[j]));                   \
                _mm512_storeu_pd(go1 + j * 8,                                               \
                    _mm512_mul_pd(_mm512_loadu_pd(fw1 + j * 8), vb1[j]));                   \
                vv0[j] = _mm512_mul_pd(_mm512_loadu_pd(p0 + j * 8), vb0[j]);                \
                vv1[j] = _mm512_mul_pd(_mm512_loadu_pd(p1 + j * 8), vb1[j]);                \
                __m512d qv0 = _mm512_mul_pd(vq[j], vv0[j]);                                 \
                __m512d qv1 = _mm512_mul_pd(vq[j], vv1[j]);                                 \
                t0 = _mm512_add_pd(t0, qv0);                                                \
                t1 = _mm512_add_pd(t1, qv1);                                                \
                vca0[j] = _mm512_fmadd_pd(vw0, qv0, vca0[j]);                               \
                vca1[j] = _mm512_fmadd_pd(vw1, qv1, vca1[j]);                               \
            }                                                                               \
            double tot0 = hapla_hsum512_pd(t0), tot1 = hapla_hsum512_pd(t1);                \
            if (is0) {                                                                      \
                if (var_mode && !isfinite(tot0)) return -1;                                 \
                __m512d ve_sc = _mm512_set1_pd(e * inv0);                                   \
                __m512d vst = _mm512_set1_pd((s * tot0) * inv0);                            \
                for (int j = 0; j < (NV); j++)                                              \
                    vb0[j] = _mm512_fmadd_pd(ve_sc, vv0[j], vst);                           \
                if (var_mode) {                                                             \
                    double chk[(NV) * 8];                                                   \
                    for (int j = 0; j < (NV); j++) _mm512_storeu_pd(chk + j * 8, vb0[j]);   \
                    for (int64_t k = 0; k < K; k++) if (!(chk[k] <= 1e140)) return -1;      \
                }                                                                           \
            } else {                                                                        \
                __m512d ve = _mm512_set1_pd(e), vst = _mm512_set1_pd(s * tot0);             \
                if (HAPLA_UNLIKELY(var_mode && s == 0.0)) {                                 \
                    double ob[(NV) * 8], nb[(NV) * 8];                                      \
                    for (int j = 0; j < (NV); j++) {                                        \
                        _mm512_storeu_pd(ob + j * 8, vb0[j]);                               \
                        vb0[j] = _mm512_mul_pd(ve, vv0[j]);                                 \
                        _mm512_storeu_pd(nb + j * 8, vb0[j]);                               \
                    }                                                                       \
                    for (int64_t k = 0; k < K; k++)                                         \
                        if (ob[k] > 0.0 && p0[k] > 0.0 && nb[k] < 1e-200) return -1;        \
                } else {                                                                    \
                    for (int j = 0; j < (NV); j++)                                          \
                        vb0[j] = _mm512_fmadd_pd(ve, vv0[j], vst);                          \
                }                                                                           \
            }                                                                               \
            if (is1) {                                                                      \
                if (var_mode && !isfinite(tot1)) return -1;                                 \
                __m512d ve_sc = _mm512_set1_pd(e * inv1);                                   \
                __m512d vst = _mm512_set1_pd((s * tot1) * inv1);                            \
                for (int j = 0; j < (NV); j++)                                              \
                    vb1[j] = _mm512_fmadd_pd(ve_sc, vv1[j], vst);                           \
                if (var_mode) {                                                             \
                    double chk[(NV) * 8];                                                   \
                    for (int j = 0; j < (NV); j++) _mm512_storeu_pd(chk + j * 8, vb1[j]);   \
                    for (int64_t k = 0; k < K; k++) if (!(chk[k] <= 1e140)) return -1;      \
                }                                                                           \
            } else {                                                                        \
                __m512d ve = _mm512_set1_pd(e), vst = _mm512_set1_pd(s * tot1);             \
                if (HAPLA_UNLIKELY(var_mode && s == 0.0)) {                                 \
                    double ob[(NV) * 8], nb[(NV) * 8];                                      \
                    for (int j = 0; j < (NV); j++) {                                        \
                        _mm512_storeu_pd(ob + j * 8, vb1[j]);                               \
                        vb1[j] = _mm512_mul_pd(ve, vv1[j]);                                 \
                        _mm512_storeu_pd(nb + j * 8, vb1[j]);                               \
                    }                                                                       \
                    for (int64_t k = 0; k < K; k++)                                         \
                        if (ob[k] > 0.0 && p1[k] > 0.0 && nb[k] < 1e-200) return -1;        \
                } else {                                                                    \
                    for (int j = 0; j < (NV); j++)                                          \
                        vb1[j] = _mm512_fmadd_pd(ve, vv1[j], vst);                          \
                }                                                                           \
            }                                                                               \
        }                                                                                   \
        if (c0 == 0) {                                                                      \
            double ca0_b[(NV) * 8], ca1_b[(NV) * 8], g0_b[(NV) * 8], g1_b[(NV) * 8];        \
            for (int j = 0; j < (NV); j++) {                                                \
                __m512d vg0 = _mm512_mul_pd(_mm512_loadu_pd(F0_loc + j * 8), vb0[j]);       \
                __m512d vg1 = _mm512_mul_pd(_mm512_loadu_pd(F1_loc + j * 8), vb1[j]);       \
                _mm512_storeu_pd(G0 + j * 8, vg0); _mm512_storeu_pd(G1 + j * 8, vg1);       \
                _mm512_storeu_pd(g0_b + j * 8, vg0); _mm512_storeu_pd(g1_b + j * 8, vg1);   \
                _mm512_storeu_pd(ca0_b + j * 8, vca0[j]);                                   \
                _mm512_storeu_pd(ca1_b + j * 8, vca1[j]);                                   \
            }                                                                               \
            for (int64_t k = 0; k < K; k++) {                                               \
                c0_out[k] += ca0_b[k] + g0_b[k];                                            \
                c1_out[k] += ca1_b[k] + g1_b[k];                                            \
            }                                                                               \
        } else {                                                                            \
            for (int j = 0; j < (NV); j++) {                                                \
                _mm512_storeu_pd(b0_st + j * 8, vb0[j]);                                    \
                _mm512_storeu_pd(b1_st + j * 8, vb1[j]);                                    \
                _mm512_storeu_pd(ca0_st + j * 8, vca0[j]);                                  \
                _mm512_storeu_pd(ca1_st + j * 8, vca1[j]);                                  \
            }                                                                               \
        }                                                                                   \
        return 0;                                                                           \
    }
    HAPLA_DEFINE_PAIR_BWD_AVX512(1)
    HAPLA_DEFINE_PAIR_BWD_AVX512(2)
    #endif

    #if HAPLA_NEON
    // ARM64 NEON register-blocked diploid-pair forward for NV=2 (K<=4) and NV=4 (K<=8)
    #define HAPLA_DEFINE_PAIR_FWD_NEON(NV)                                                  \
    static int hapla_fb_pair_fwd_neon_v##NV(                                                \
        int var_mode,                                                                       \
        const uint8_t *HAPLA_RESTRICT z0, const uint8_t *HAPLA_RESTRICT z1,                 \
        const double *HAPLA_RESTRICT scaled, const int64_t *HAPLA_RESTRICT c,               \
        const uint8_t *HAPLA_RESTRICT use, int64_t beg,                                     \
        const double *HAPLA_RESTRICT q, int64_t W, int64_t K,                               \
        const double *HAPLA_RESTRICT se, const double *HAPLA_RESTRICT ss,                   \
        double *HAPLA_RESTRICT F_ckpt0, double *HAPLA_RESTRICT F_ckpt1,                     \
        double *HAPLA_RESTRICT S_ckpt0, double *HAPLA_RESTRICT S_ckpt1,                     \
        double *HAPLA_RESTRICT CP_prev0, double *HAPLA_RESTRICT CP_prev1,                   \
        double *HAPLA_RESTRICT RI_ckpt0, double *HAPLA_RESTRICT RI_ckpt1,                   \
        double *HAPLA_RESTRICT B0_out, double *HAPLA_RESTRICT B1_out,                       \
        double *HAPLA_RESTRICT ll0_out, double *HAPLA_RESTRICT ll1_out                      \
    ) {                                                                                     \
        const int64_t K_pad = (NV) * 2, stride = K_pad + 2;                                 \
        double qb[(NV) * 2], ones[(NV) * 2 + 2];                                            \
        for (int64_t k = 0; k < K; k++) { qb[k] = q[k]; ones[k] = 1.0; }                    \
        for (int64_t k = K; k < K_pad; k++) { qb[k] = 0.0; ones[k] = 0.0; }                 \
        ones[K_pad] = 0.0; ones[K_pad + 1] = 0.0;                                           \
        float64x2_t vq[NV], vf0[NV], vf1[NV];                                               \
        for (int j = 0; j < (NV); j++) vq[j] = vld1q_f64(qb + j * 2);                       \
        const double *p0, *p1;                                                              \
        HAPLA_PAIR_RESOLVE(beg, p0, p1);                                                    \
        double sh0 = p0[K_pad], sh1 = p1[K_pad];                                            \
        float64x2_t acc0 = vdupq_n_f64(0.0), acc1 = vdupq_n_f64(0.0);                       \
        for (int j = 0; j < (NV); j++) {                                                    \
            vf0[j] = vmulq_f64(vld1q_f64(p0 + j * 2), vq[j]);                               \
            vf1[j] = vmulq_f64(vld1q_f64(p1 + j * 2), vq[j]);                               \
            acc0 = vaddq_f64(acc0, vf0[j]);                                                 \
            acc1 = vaddq_f64(acc1, vf1[j]);                                                 \
        }                                                                                   \
        double s0 = vaddvq_f64(acc0), s1 = vaddvq_f64(acc1);                                \
        if (!(s0 >= 1e-140) || !(s1 >= 1e-140)) return -1;                                  \
        double ll0 = 0.0, ll1 = 0.0;                                                        \
        if (!(s0 >= 1e-50)) {                                                               \
            double inv = 1.0 / s0; ll0 = log(s0); s0 = 1.0;                                 \
            float64x2_t vi = vdupq_n_f64(inv);                                              \
            for (int j = 0; j < (NV); j++) vf0[j] = vmulq_f64(vf0[j], vi);                  \
        }                                                                                   \
        if (!(s1 >= 1e-50)) {                                                               \
            double inv = 1.0 / s1; ll1 = log(s1); s1 = 1.0;                                 \
            float64x2_t vi = vdupq_n_f64(inv);                                              \
            for (int j = 0; j < (NV); j++) vf1[j] = vmulq_f64(vf1[j], vi);                  \
        }                                                                                   \
        if (F_ckpt0 != NULL) {                                                              \
            for (int j = 0; j < (NV); j++) {                                                \
                vst1q_f64(F_ckpt0 + j * 2, vf0[j]);                                         \
                vst1q_f64(F_ckpt1 + j * 2, vf1[j]);                                         \
            }                                                                               \
            S_ckpt0[0] = s0; S_ckpt1[0] = s1;                                               \
            CP_prev0[0] = 0.0; CP_prev1[0] = 0.0;                                           \
            RI_ckpt0[0] = 0.0; RI_ckpt1[0] = 0.0;                                           \
        }                                                                                   \
        int64_t step = var_mode ? 1 : 0;                                                    \
        int64_t next_ck = HAPLA_PAIR_CHUNK, blk = 1;                                        \
        for (int64_t w = 1; w < W; w++) {                                                   \
            double prev_s0 = s0, prev_s1 = s1;                                              \
            HAPLA_PAIR_RESOLVE(beg + w, p0, p1);                                            \
            sh0 += p0[K_pad]; sh1 += p1[K_pad];                                             \
            double e = se[w * step], s = ss[w * step];                                      \
            float64x2_t ve = vdupq_n_f64(e);                                                \
            float64x2_t vs0 = vdupq_n_f64(s * s0), vs1 = vdupq_n_f64(s * s1);               \
            acc0 = vdupq_n_f64(0.0); acc1 = vdupq_n_f64(0.0);                               \
            if (w + 4 < W && use[beg + w + 4]) {                                            \
                int64_t _ap = beg + w + 4, _cp = c[_ap], _kwp = c[_ap + 1] - _cp;           \
                uint8_t _z0p = z0[_ap], _z1p = z1[_ap];                                     \
                if (_z0p != 255 && (int64_t)_z0p < _kwp)                                    \
                    __builtin_prefetch(scaled + (_cp + (int64_t)_z0p) * stride, 0, 3);      \
                if (_z1p != 255 && (int64_t)_z1p < _kwp)                                    \
                    __builtin_prefetch(scaled + (_cp + (int64_t)_z1p) * stride, 0, 3);      \
            }                                                                               \
            if (HAPLA_UNLIKELY(s == 0.0)) {                                                 \
                if (p0[K_pad + 1] > 200.0 || p1[K_pad + 1] > 200.0) return -1;              \
                if (w == 1 || ss[(w - 1) * step] > 0.0) {                                   \
                    const double *pp0, *pp1;                                                \
                    HAPLA_PAIR_RESOLVE(beg + w - 1, pp0, pp1);                              \
                    if (pp0[K_pad + 1] > 200.0 || pp1[K_pad + 1] > 200.0) return -1;        \
                }                                                                           \
                double _f0[(NV) * 2], _f1[(NV) * 2];                                        \
                for (int j = 0; j < (NV); j++) {                                            \
                    vst1q_f64(_f0 + j * 2, vf0[j]);                                         \
                    vst1q_f64(_f1 + j * 2, vf1[j]);                                         \
                }                                                                           \
                for (int64_t k = 0; k < K; k++) {                                           \
                    double u0 = e * _f0[k], v0 = p0[k] * u0;                                \
                    double u1 = e * _f1[k], v1 = p1[k] * u1;                                \
                    if ((u0 > 0.0 && p0[k] > 0.0 && v0 < 1e-200)                            \
                        || (u1 > 0.0 && p1[k] > 0.0 && v1 < 1e-200)) return -1;             \
                    _f0[k] = v0; _f1[k] = v1;                                               \
                }                                                                           \
                for (int j = 0; j < (NV); j++) {                                            \
                    vf0[j] = vld1q_f64(_f0 + j * 2);                                        \
                    vf1[j] = vld1q_f64(_f1 + j * 2);                                        \
                    acc0 = vaddq_f64(acc0, vf0[j]);                                         \
                    acc1 = vaddq_f64(acc1, vf1[j]);                                         \
                }                                                                           \
            } else {                                                                        \
                for (int j = 0; j < (NV); j++) {                                            \
                    vf0[j] = vmulq_f64(vld1q_f64(p0 + j * 2),                               \
                        vfmaq_f64(vmulq_f64(ve, vf0[j]), vs0, vq[j]));                      \
                    vf1[j] = vmulq_f64(vld1q_f64(p1 + j * 2),                               \
                        vfmaq_f64(vmulq_f64(ve, vf1[j]), vs1, vq[j]));                      \
                    acc0 = vaddq_f64(acc0, vf0[j]);                                         \
                    acc1 = vaddq_f64(acc1, vf1[j]);                                         \
                }                                                                           \
            }                                                                               \
            s0 = vaddvq_f64(acc0); s1 = vaddvq_f64(acc1);                                   \
            double ri0_w = 0.0, ri1_w = 0.0;                                                \
            if (!(s0 >= 1e-50)) {                                                           \
                if (!(s0 >= 1e-140)) return -1;                                             \
                double inv = 1.0 / s0; ri0_w = inv; ll0 += log(s0); s0 = 1.0;               \
                float64x2_t vi = vdupq_n_f64(inv);                                          \
                for (int j = 0; j < (NV); j++) vf0[j] = vmulq_f64(vf0[j], vi);              \
            }                                                                               \
            if (!(s1 >= 1e-50)) {                                                           \
                if (!(s1 >= 1e-140)) return -1;                                             \
                double inv = 1.0 / s1; ri1_w = inv; ll1 += log(s1); s1 = 1.0;               \
                float64x2_t vi = vdupq_n_f64(inv);                                          \
                for (int j = 0; j < (NV); j++) vf1[j] = vmulq_f64(vf1[j], vi);              \
            }                                                                               \
            if (F_ckpt0 != NULL && w == next_ck) {                                          \
                double *fc0 = F_ckpt0 + blk * K_pad, *fc1 = F_ckpt1 + blk * K_pad;          \
                for (int j = 0; j < (NV); j++) {                                            \
                    vst1q_f64(fc0 + j * 2, vf0[j]);                                         \
                    vst1q_f64(fc1 + j * 2, vf1[j]);                                         \
                }                                                                           \
                S_ckpt0[blk] = s0; S_ckpt1[blk] = s1;                                       \
                CP_prev0[blk] = prev_s0; CP_prev1[blk] = prev_s1;                           \
                RI_ckpt0[blk] = ri0_w; RI_ckpt1[blk] = ri1_w;                               \
                blk++;                                                                      \
                next_ck += HAPLA_PAIR_CHUNK;                                                \
            }                                                                               \
        }                                                                                   \
        double r0 = sh0 + (ll0 + log(s0));                                                  \
        double r1 = sh1 + (ll1 + log(s1));                                                  \
        if (!isfinite(r0) || !isfinite(r1)) return -1;                                      \
        *ll0_out = r0; *ll1_out = r1;                                                       \
        if (B0_out != NULL) {                                                               \
            double ie0 = 1.0 / s0, ie1 = 1.0 / s1;                                          \
            for (int64_t k = 0; k < K; k++) { B0_out[k] = ie0; B1_out[k] = ie1; }           \
            for (int64_t k = K; k < K_pad; k++) { B0_out[k] = 0.0; B1_out[k] = 0.0; }       \
        }                                                                                   \
        return 0;                                                                           \
    }

    HAPLA_DEFINE_PAIR_FWD_NEON(2)
    HAPLA_DEFINE_PAIR_FWD_NEON(4)
    HAPLA_DEFINE_PAIR_FWD_NEON(6)

    static int hapla_fb_pair_fwd_neon_gen(
        int var_mode,
        const uint8_t *HAPLA_RESTRICT z0, const uint8_t *HAPLA_RESTRICT z1,
        const double *HAPLA_RESTRICT scaled, const int64_t *HAPLA_RESTRICT c,
        const uint8_t *HAPLA_RESTRICT use, int64_t beg,
        const double *HAPLA_RESTRICT q, int64_t W, int64_t K, int64_t K_pad,
        const double *HAPLA_RESTRICT se, const double *HAPLA_RESTRICT ss,
        double *HAPLA_RESTRICT F_ckpt0, double *HAPLA_RESTRICT F_ckpt1,
        double *HAPLA_RESTRICT S_ckpt0, double *HAPLA_RESTRICT S_ckpt1,
        double *HAPLA_RESTRICT CP_prev0, double *HAPLA_RESTRICT CP_prev1,
        double *HAPLA_RESTRICT RI_ckpt0, double *HAPLA_RESTRICT RI_ckpt1,
        double *HAPLA_RESTRICT B0_out, double *HAPLA_RESTRICT B1_out,
        double *HAPLA_RESTRICT ll0_out, double *HAPLA_RESTRICT ll1_out
    ) {
        double qb[260], f0[260], f1[260], ones[260];
        int64_t stride = K_pad + 2;
        for (int64_t k = 0; k < K; k++) { qb[k] = q[k]; ones[k] = 1.0; }
        for (int64_t k = K; k < K_pad; k++) { qb[k] = 0.0; ones[k] = 0.0; }
        ones[K_pad] = 0.0; ones[K_pad + 1] = 0.0;
        const double *p0, *p1;
        HAPLA_PAIR_RESOLVE(beg, p0, p1);
        double sh0 = p0[K_pad], sh1 = p1[K_pad];
        float64x2_t acc0 = vdupq_n_f64(0.0), acc1 = vdupq_n_f64(0.0);
        for (int64_t k = 0; k < K_pad; k += 2) {
            float64x2_t vq = vld1q_f64(qb + k);
            float64x2_t v0 = vmulq_f64(vld1q_f64(p0 + k), vq);
            float64x2_t v1 = vmulq_f64(vld1q_f64(p1 + k), vq);
            vst1q_f64(f0 + k, v0); vst1q_f64(f1 + k, v1);
            acc0 = vaddq_f64(acc0, v0); acc1 = vaddq_f64(acc1, v1);
        }
        double s0 = vaddvq_f64(acc0), s1 = vaddvq_f64(acc1);
        if (!(s0 >= 1e-140) || !(s1 >= 1e-140)) return -1;
        double ll0 = 0.0, ll1 = 0.0;
        if (!(s0 >= 1e-50)) {
            double inv = 1.0 / s0; ll0 = log(s0); s0 = 1.0;
            float64x2_t vi = vdupq_n_f64(inv);
            for (int64_t k = 0; k < K_pad; k += 2)
                vst1q_f64(f0 + k, vmulq_f64(vld1q_f64(f0 + k), vi));
        }
        if (!(s1 >= 1e-50)) {
            double inv = 1.0 / s1; ll1 = log(s1); s1 = 1.0;
            float64x2_t vi = vdupq_n_f64(inv);
            for (int64_t k = 0; k < K_pad; k += 2)
                vst1q_f64(f1 + k, vmulq_f64(vld1q_f64(f1 + k), vi));
        }
        if (F_ckpt0 != NULL) {
            memcpy(F_ckpt0, f0, (size_t)K_pad * sizeof(double));
            memcpy(F_ckpt1, f1, (size_t)K_pad * sizeof(double));
            S_ckpt0[0] = s0; S_ckpt1[0] = s1;
            CP_prev0[0] = 0.0; CP_prev1[0] = 0.0;
            RI_ckpt0[0] = 0.0; RI_ckpt1[0] = 0.0;
        }
        int64_t step = var_mode ? 1 : 0;
        int64_t next_ck = HAPLA_PAIR_CHUNK, blk = 1;
        for (int64_t w = 1; w < W; w++) {
            double prev_s0 = s0, prev_s1 = s1;
            HAPLA_PAIR_RESOLVE(beg + w, p0, p1);
            sh0 += p0[K_pad]; sh1 += p1[K_pad];
            double e = se[w * step], s = ss[w * step];
            float64x2_t ve = vdupq_n_f64(e);
            float64x2_t vs0 = vdupq_n_f64(s * s0), vs1 = vdupq_n_f64(s * s1);
            acc0 = vdupq_n_f64(0.0); acc1 = vdupq_n_f64(0.0);
            if (w + 4 < W && use[beg + w + 4]) {
                int64_t _ap = beg + w + 4, _cp = c[_ap], _kwp = c[_ap + 1] - _cp;
                uint8_t _z0p = z0[_ap], _z1p = z1[_ap];
                if (_z0p != 255 && (int64_t)_z0p < _kwp)
                    __builtin_prefetch(scaled + (_cp + (int64_t)_z0p) * stride, 0, 3);
                if (_z1p != 255 && (int64_t)_z1p < _kwp)
                    __builtin_prefetch(scaled + (_cp + (int64_t)_z1p) * stride, 0, 3);
            }
            if (HAPLA_UNLIKELY(s == 0.0)) {
                if (p0[K_pad + 1] > 200.0 || p1[K_pad + 1] > 200.0) return -1;
                if (w == 1 || ss[(w - 1) * step] > 0.0) {
                    const double *pp0, *pp1;
                    HAPLA_PAIR_RESOLVE(beg + w - 1, pp0, pp1);
                    if (pp0[K_pad + 1] > 200.0 || pp1[K_pad + 1] > 200.0) return -1;
                }
                for (int64_t k = 0; k < K; k++) {
                    double u0 = e * f0[k], v0 = p0[k] * u0;
                    double u1 = e * f1[k], v1 = p1[k] * u1;
                    if ((u0 > 0.0 && p0[k] > 0.0 && v0 < 1e-200)
                        || (u1 > 0.0 && p1[k] > 0.0 && v1 < 1e-200)) return -1;
                    f0[k] = v0; f1[k] = v1;
                }
                for (int64_t k = 0; k < K_pad; k += 2) {
                    acc0 = vaddq_f64(acc0, vld1q_f64(f0 + k));
                    acc1 = vaddq_f64(acc1, vld1q_f64(f1 + k));
                }
            } else {
                for (int64_t k = 0; k < K_pad; k += 2) {
                    float64x2_t vq = vld1q_f64(qb + k);
                    float64x2_t v0 = vmulq_f64(vld1q_f64(p0 + k),
                        vfmaq_f64(vmulq_f64(ve, vld1q_f64(f0 + k)), vs0, vq));
                    float64x2_t v1 = vmulq_f64(vld1q_f64(p1 + k),
                        vfmaq_f64(vmulq_f64(ve, vld1q_f64(f1 + k)), vs1, vq));
                    vst1q_f64(f0 + k, v0); vst1q_f64(f1 + k, v1);
                    acc0 = vaddq_f64(acc0, v0); acc1 = vaddq_f64(acc1, v1);
                }
            }
            s0 = vaddvq_f64(acc0); s1 = vaddvq_f64(acc1);
            double ri0_w = 0.0, ri1_w = 0.0;
            if (!(s0 >= 1e-50)) {
                if (!(s0 >= 1e-140)) return -1;
                double inv = 1.0 / s0; ri0_w = inv; ll0 += log(s0); s0 = 1.0;
                float64x2_t vi = vdupq_n_f64(inv);
                for (int64_t k = 0; k < K_pad; k += 2)
                    vst1q_f64(f0 + k, vmulq_f64(vld1q_f64(f0 + k), vi));
            }
            if (!(s1 >= 1e-50)) {
                if (!(s1 >= 1e-140)) return -1;
                double inv = 1.0 / s1; ri1_w = inv; ll1 += log(s1); s1 = 1.0;
                float64x2_t vi = vdupq_n_f64(inv);
                for (int64_t k = 0; k < K_pad; k += 2)
                    vst1q_f64(f1 + k, vmulq_f64(vld1q_f64(f1 + k), vi));
            }
            if (F_ckpt0 != NULL && w == next_ck) {
                memcpy(F_ckpt0 + blk * K_pad, f0, (size_t)K_pad * sizeof(double));
                memcpy(F_ckpt1 + blk * K_pad, f1, (size_t)K_pad * sizeof(double));
                S_ckpt0[blk] = s0; S_ckpt1[blk] = s1;
                CP_prev0[blk] = prev_s0; CP_prev1[blk] = prev_s1;
                RI_ckpt0[blk] = ri0_w; RI_ckpt1[blk] = ri1_w;
                blk++;
                next_ck += HAPLA_PAIR_CHUNK;
            }
        }
        double r0 = sh0 + (ll0 + log(s0));
        double r1 = sh1 + (ll1 + log(s1));
        if (!isfinite(r0) || !isfinite(r1)) return -1;
        *ll0_out = r0; *ll1_out = r1;
        if (B0_out != NULL) {
            double ie0 = 1.0 / s0, ie1 = 1.0 / s1;
            for (int64_t k = 0; k < K; k++) { B0_out[k] = ie0; B1_out[k] = ie1; }
            for (int64_t k = K; k < K_pad; k++) { B0_out[k] = 0.0; B1_out[k] = 0.0; }
        }
        return 0;
    }

    // ARM64 NEON register-blocked chunk backward for NV=2 (K<=4) and NV=4 (K<=8)
    #define HAPLA_DEFINE_PAIR_BWD_NEON(NV)                                                  \
    static int hapla_fb_pair_bwd_chunk_neon_v##NV(                                          \
        int var_mode,                                                                       \
        const uint8_t *HAPLA_RESTRICT z0, const uint8_t *HAPLA_RESTRICT z1,                 \
        const double *HAPLA_RESTRICT scaled, const int64_t *HAPLA_RESTRICT c,               \
        const uint8_t *HAPLA_RESTRICT use, int64_t beg,                                     \
        const double *HAPLA_RESTRICT q,                                                     \
        int64_t c0, int64_t c1, int64_t K,                                                  \
        const double *HAPLA_RESTRICT se, const double *HAPLA_RESTRICT ss,                   \
        const double *HAPLA_RESTRICT fc0, const double *HAPLA_RESTRICT fc1,                 \
        double sc0, double sc1, double cp_prev0, double cp_prev1,                           \
        double ri_c0_0, double ri_c0_1,                                                     \
        double *HAPLA_RESTRICT b0_st, double *HAPLA_RESTRICT b1_st,                         \
        double *HAPLA_RESTRICT ca0_st, double *HAPLA_RESTRICT ca1_st,                       \
        double *HAPLA_RESTRICT F0_loc, double *HAPLA_RESTRICT F1_loc,                       \
        double *HAPLA_RESTRICT G0, double *HAPLA_RESTRICT G1,                               \
        double *HAPLA_RESTRICT c0_out, double *HAPLA_RESTRICT c1_out,                       \
        uint8_t *HAPLA_RESTRICT D0, uint8_t *HAPLA_RESTRICT D1,                             \
        double *HAPLA_RESTRICT P0, double *HAPLA_RESTRICT P1                                \
    ) {                                                                                     \
        const int64_t K_pad = (NV) * 2, stride = K_pad + 2;                                 \
        int64_t L = c1 - c0, step = var_mode ? 1 : 0;                                       \
        double qb[(NV) * 2], ones[(NV) * 2 + 2];                                            \
        double cp0_loc[HAPLA_PAIR_CHUNK], cp1_loc[HAPLA_PAIR_CHUNK];                        \
        int32_t rw0_loc[HAPLA_PAIR_CHUNK], rw1_loc[HAPLA_PAIR_CHUNK];                       \
        double ri0_loc[HAPLA_PAIR_CHUNK], ri1_loc[HAPLA_PAIR_CHUNK];                        \
        const double *p0_loc[HAPLA_PAIR_CHUNK], *p1_loc[HAPLA_PAIR_CHUNK];                  \
        for (int64_t k = 0; k < K; k++) { qb[k] = q[k]; ones[k] = 1.0; }                    \
        for (int64_t k = K; k < K_pad; k++) { qb[k] = 0.0; ones[k] = 0.0; }                 \
        ones[K_pad] = 0.0; ones[K_pad + 1] = 0.0;                                           \
        float64x2_t vq[NV], vf0[NV], vf1[NV];                                               \
        for (int j = 0; j < (NV); j++) {                                                    \
            vq[j] = vld1q_f64(qb + j * 2);                                                  \
            vf0[j] = vld1q_f64(fc0 + j * 2);                                                \
            vf1[j] = vld1q_f64(fc1 + j * 2);                                                \
            vst1q_f64(F0_loc + j * 2, vf0[j]);                                              \
            vst1q_f64(F1_loc + j * 2, vf1[j]);                                              \
        }                                                                                   \
        const double *p0, *p1;                                                              \
        HAPLA_PAIR_RESOLVE(beg + c0, p0, p1);                                               \
        p0_loc[0] = p0; p1_loc[0] = p1;                                                     \
        double s0 = sc0, s1 = sc1;                                                          \
        cp0_loc[0] = s0; cp1_loc[0] = s1;                                                   \
        int32_t nr0 = 0, nr1 = 0;                                                           \
        for (int64_t lw = 1; lw < L; lw++) {                                                \
            int64_t w = c0 + lw;                                                            \
            HAPLA_PAIR_RESOLVE(beg + w, p0, p1);                                            \
            p0_loc[lw] = p0; p1_loc[lw] = p1;                                               \
            double e = se[w * step], s = ss[w * step];                                      \
            float64x2_t ve = vdupq_n_f64(e);                                                \
            float64x2_t vs0 = vdupq_n_f64(s * s0), vs1 = vdupq_n_f64(s * s1);               \
            float64x2_t acc0 = vdupq_n_f64(0.0), acc1 = vdupq_n_f64(0.0);                   \
            if (lw + 4 < L && use[beg + w + 4]) {                                           \
                int64_t _ap = beg + w + 4, _cp = c[_ap], _kwp = c[_ap + 1] - _cp;           \
                uint8_t _z0p = z0[_ap], _z1p = z1[_ap];                                     \
                if (_z0p != 255 && (int64_t)_z0p < _kwp)                                    \
                    __builtin_prefetch(scaled + (_cp + (int64_t)_z0p) * stride, 0, 3);      \
                if (_z1p != 255 && (int64_t)_z1p < _kwp)                                    \
                    __builtin_prefetch(scaled + (_cp + (int64_t)_z1p) * stride, 0, 3);      \
            }                                                                               \
            for (int j = 0; j < (NV); j++) {                                                \
                vf0[j] = vmulq_f64(vld1q_f64(p0 + j * 2),                                   \
                    vfmaq_f64(vmulq_f64(ve, vf0[j]), vs0, vq[j]));                          \
                vf1[j] = vmulq_f64(vld1q_f64(p1 + j * 2),                                   \
                    vfmaq_f64(vmulq_f64(ve, vf1[j]), vs1, vq[j]));                          \
                acc0 = vaddq_f64(acc0, vf0[j]);                                             \
                acc1 = vaddq_f64(acc1, vf1[j]);                                             \
            }                                                                               \
            s0 = vaddvq_f64(acc0); s1 = vaddvq_f64(acc1);                                   \
            if (!(s0 >= 1e-50)) {                                                           \
                double inv = 1.0 / s0;                                                      \
                ri0_loc[nr0] = inv; rw0_loc[nr0++] = (int32_t)lw;                           \
                s0 = 1.0;                                                                   \
                float64x2_t vi = vdupq_n_f64(inv);                                          \
                for (int j = 0; j < (NV); j++) vf0[j] = vmulq_f64(vf0[j], vi);              \
            }                                                                               \
            if (!(s1 >= 1e-50)) {                                                           \
                double inv = 1.0 / s1;                                                      \
                ri1_loc[nr1] = inv; rw1_loc[nr1++] = (int32_t)lw;                           \
                s1 = 1.0;                                                                   \
                float64x2_t vi = vdupq_n_f64(inv);                                          \
                for (int j = 0; j < (NV); j++) vf1[j] = vmulq_f64(vf1[j], vi);              \
            }                                                                               \
            double *fw0 = F0_loc + lw * K_pad, *fw1 = F1_loc + lw * K_pad;                  \
            for (int j = 0; j < (NV); j++) {                                                \
                vst1q_f64(fw0 + j * 2, vf0[j]);                                             \
                vst1q_f64(fw1 + j * 2, vf1[j]);                                             \
            }                                                                               \
            cp0_loc[lw] = s0; cp1_loc[lw] = s1;                                             \
        }                                                                                   \
        float64x2_t vb0[NV], vb1[NV], vv0[NV], vv1[NV];                                     \
        for (int j = 0; j < (NV); j++) {                                                    \
            vb0[j] = vld1q_f64(b0_st + j * 2);                                              \
            vb1[j] = vld1q_f64(b1_st + j * 2);                                              \
        }                                                                                   \
        int32_t r0 = nr0 - 1, r1 = nr1 - 1;                                                 \
        int32_t nxt0 = r0 >= 0 ? rw0_loc[r0] : -1;                                          \
        int32_t nxt1 = r1 >= 0 ? rw1_loc[r1] : -1;                                          \
        int64_t lw_min = (c0 == 0) ? 1 : 0;                                                 \
        if (D0 != NULL) {                                                                   \
            const unsigned kmask = (1U << K) - 1U;                                          \
            for (int64_t lw = L - 1; lw >= lw_min; lw--) {                                  \
                int64_t w = c0 + lw;                                                        \
                p0 = p0_loc[lw]; p1 = p1_loc[lw];                                           \
                const double *fw0 = F0_loc + lw * K_pad, *fw1 = F1_loc + lw * K_pad;        \
                double e = se[w * step], s = ss[w * step];                                  \
                float64x2_t t0 = vdupq_n_f64(0.0), t1 = vdupq_n_f64(0.0);                   \
                float64x2_t vg0[NV], vg1[NV];                                               \
                for (int j = 0; j < (NV); j++) {                                            \
                    vg0[j] = vmulq_f64(vld1q_f64(fw0 + j * 2), vb0[j]);                     \
                    vg1[j] = vmulq_f64(vld1q_f64(fw1 + j * 2), vb1[j]);                     \
                    vv0[j] = vmulq_f64(vld1q_f64(p0 + j * 2), vb0[j]);                      \
                    vv1[j] = vmulq_f64(vld1q_f64(p1 + j * 2), vb1[j]);                      \
                    t0 = vfmaq_f64(t0, vq[j], vv0[j]);                                      \
                    t1 = vfmaq_f64(t1, vq[j], vv1[j]);                                      \
                }                                                                           \
                float64x2_t vm0 = vg0[0], vm1 = vg1[0];                                     \
                for (int j = 1; j < (NV); j++) {                                            \
                    vm0 = vmaxq_f64(vm0, vg0[j]);                                           \
                    vm1 = vmaxq_f64(vm1, vg1[j]);                                           \
                }                                                                           \
                double best0 = vmaxvq_f64(vm0), best1 = vmaxvq_f64(vm1);                    \
                float64x2_t vbm0 = vdupq_n_f64(best0), vbm1 = vdupq_n_f64(best1);           \
                unsigned eq0 = 0, eq1 = 0;                                                  \
                for (int j = 0; j < (NV); j++) {                                            \
                    eq0 |= hapla_neon_mask2(vceqq_f64(vg0[j], vbm0)) << (j * 2);            \
                    eq1 |= hapla_neon_mask2(vceqq_f64(vg1[j], vbm1)) << (j * 2);            \
                }                                                                           \
                eq0 &= kmask; eq1 &= kmask;                                                 \
                D0[w] = (uint8_t)(eq0 ? __builtin_ctz(eq0) : 0);                            \
                D1[w] = (uint8_t)(eq1 ? __builtin_ctz(eq1) : 0);                            \
                if (P0 != NULL) { P0[w] = best0; P1[w] = best1; }                           \
                double tot0 = vaddvq_f64(t0), tot1 = vaddvq_f64(t1);                        \
                int is0 = (lw > 0) ? (lw == nxt0) : (ri_c0_0 != 0.0);                       \
                double inv0 = (lw > 0) ? (is0 ? ri0_loc[r0--] : 1.0) : ri_c0_0;             \
                if (lw > 0 && is0) nxt0 = r0 >= 0 ? rw0_loc[r0] : -1;                       \
                int is1 = (lw > 0) ? (lw == nxt1) : (ri_c0_1 != 0.0);                       \
                double inv1 = (lw > 0) ? (is1 ? ri1_loc[r1--] : 1.0) : ri_c0_1;             \
                if (lw > 0 && is1) nxt1 = r1 >= 0 ? rw1_loc[r1] : -1;                       \
                if (is0) {                                                                  \
                    if (var_mode && !isfinite(tot0)) return -1;                             \
                    float64x2_t ve_sc = vdupq_n_f64(e * inv0);                              \
                    float64x2_t vst = vdupq_n_f64((s * tot0) * inv0);                       \
                    for (int j = 0; j < (NV); j++) vb0[j] = vfmaq_f64(vst, ve_sc, vv0[j]);  \
                    if (var_mode) {                                                         \
                        double chk[(NV) * 2];                                               \
                        for (int j = 0; j < (NV); j++) vst1q_f64(chk + j * 2, vb0[j]);      \
                        for (int64_t k = 0; k < K; k++) if (!(chk[k] <= 1e140)) return -1;  \
                    }                                                                       \
                } else {                                                                    \
                    float64x2_t ve = vdupq_n_f64(e), vst = vdupq_n_f64(s * tot0);           \
                    if (HAPLA_UNLIKELY(var_mode && s == 0.0)) {                             \
                        double ob[(NV) * 2], nb[(NV) * 2];                                  \
                        for (int j = 0; j < (NV); j++) {                                    \
                            vst1q_f64(ob + j * 2, vb0[j]);                                  \
                            vb0[j] = vmulq_f64(ve, vv0[j]);                                 \
                            vst1q_f64(nb + j * 2, vb0[j]);                                  \
                        }                                                                   \
                        for (int64_t k = 0; k < K; k++)                                     \
                            if (ob[k] > 0.0 && p0[k] > 0.0 && nb[k] < 1e-200) return -1;    \
                    } else {                                                                \
                        for (int j = 0; j < (NV); j++) vb0[j] = vfmaq_f64(vst, ve, vv0[j]); \
                    }                                                                       \
                }                                                                           \
                if (is1) {                                                                  \
                    if (var_mode && !isfinite(tot1)) return -1;                             \
                    float64x2_t ve_sc = vdupq_n_f64(e * inv1);                              \
                    float64x2_t vst = vdupq_n_f64((s * tot1) * inv1);                       \
                    for (int j = 0; j < (NV); j++) vb1[j] = vfmaq_f64(vst, ve_sc, vv1[j]);  \
                    if (var_mode) {                                                         \
                        double chk[(NV) * 2];                                               \
                        for (int j = 0; j < (NV); j++) vst1q_f64(chk + j * 2, vb1[j]);      \
                        for (int64_t k = 0; k < K; k++) if (!(chk[k] <= 1e140)) return -1;  \
                    }                                                                       \
                } else {                                                                    \
                    float64x2_t ve = vdupq_n_f64(e), vst = vdupq_n_f64(s * tot1);           \
                    if (HAPLA_UNLIKELY(var_mode && s == 0.0)) {                             \
                        double ob[(NV) * 2], nb[(NV) * 2];                                  \
                        for (int j = 0; j < (NV); j++) {                                    \
                            vst1q_f64(ob + j * 2, vb1[j]);                                  \
                            vb1[j] = vmulq_f64(ve, vv1[j]);                                 \
                            vst1q_f64(nb + j * 2, vb1[j]);                                  \
                        }                                                                   \
                        for (int64_t k = 0; k < K; k++)                                     \
                            if (ob[k] > 0.0 && p1[k] > 0.0 && nb[k] < 1e-200) return -1;    \
                    } else {                                                                \
                        for (int j = 0; j < (NV); j++) vb1[j] = vfmaq_f64(vst, ve, vv1[j]); \
                    }                                                                       \
                }                                                                           \
            }                                                                               \
            if (c0 == 0) {                                                                  \
                double g0_buf[(NV) * 2], g1_buf[(NV) * 2];                                  \
                for (int j = 0; j < (NV); j++) {                                            \
                    vst1q_f64(g0_buf + j * 2, vmulq_f64(vld1q_f64(F0_loc + j * 2), vb0[j]));\
                    vst1q_f64(g1_buf + j * 2, vmulq_f64(vld1q_f64(F1_loc + j * 2), vb1[j]));\
                }                                                                           \
                double best0 = g0_buf[0], best1 = g1_buf[0];                                \
                int64_t dst0 = 0, dst1 = 0;                                                 \
                for (int64_t k = 1; k < K; k++) {                                           \
                    if (g0_buf[k] > best0) { best0 = g0_buf[k]; dst0 = k; }                 \
                    if (g1_buf[k] > best1) { best1 = g1_buf[k]; dst1 = k; }                 \
                }                                                                           \
                D0[0] = (uint8_t)dst0; D1[0] = (uint8_t)dst1;                               \
                if (P0 != NULL) { P0[0] = best0; P1[0] = best1; }                           \
            } else {                                                                        \
                for (int j = 0; j < (NV); j++) {                                            \
                    vst1q_f64(b0_st + j * 2, vb0[j]);                                       \
                    vst1q_f64(b1_st + j * 2, vb1[j]);                                       \
                }                                                                           \
            }                                                                               \
            return 0;                                                                       \
        }                                                                                   \
        float64x2_t vca0[NV], vca1[NV];                                                     \
        for (int j = 0; j < (NV); j++) {                                                    \
            vca0[j] = vld1q_f64(ca0_st + j * 2);                                            \
            vca1[j] = vld1q_f64(ca1_st + j * 2);                                            \
        }                                                                                   \
        for (int64_t lw = L - 1; lw >= lw_min; lw--) {                                      \
            int64_t w = c0 + lw;                                                            \
            p0 = p0_loc[lw]; p1 = p1_loc[lw];                                               \
            const double *fw0 = F0_loc + lw * K_pad, *fw1 = F1_loc + lw * K_pad;            \
            double *go0 = G0 + lw * K_pad, *go1 = G1 + lw * K_pad;                          \
            double e = se[w * step], s = ss[w * step];                                      \
            int is0 = (lw > 0) ? (lw == nxt0) : (ri_c0_0 != 0.0);                           \
            double inv0 = (lw > 0) ? (is0 ? ri0_loc[r0--] : 1.0) : (is0 ? ri_c0_0 : 1.0);   \
            if (lw > 0 && is0) nxt0 = r0 >= 0 ? rw0_loc[r0] : -1;                           \
            int is1 = (lw > 0) ? (lw == nxt1) : (ri_c0_1 != 0.0);                           \
            double inv1 = (lw > 0) ? (is1 ? ri1_loc[r1--] : 1.0) : (is1 ? ri_c0_1 : 1.0);   \
            if (lw > 0 && is1) nxt1 = r1 >= 0 ? rw1_loc[r1] : -1;                           \
            double cp0p = (lw > 0) ? cp0_loc[lw - 1] : cp_prev0;                            \
            double cp1p = (lw > 0) ? cp1_loc[lw - 1] : cp_prev1;                            \
            float64x2_t vw0 = vdupq_n_f64(is0 ? ((s * cp0p) * inv0) : (s * cp0p));          \
            float64x2_t vw1 = vdupq_n_f64(is1 ? ((s * cp1p) * inv1) : (s * cp1p));          \
            float64x2_t t0 = vdupq_n_f64(0.0), t1 = vdupq_n_f64(0.0);                       \
            for (int j = 0; j < (NV); j++) {                                                \
                vst1q_f64(go0 + j * 2, vmulq_f64(vld1q_f64(fw0 + j * 2), vb0[j]));          \
                vst1q_f64(go1 + j * 2, vmulq_f64(vld1q_f64(fw1 + j * 2), vb1[j]));          \
                vv0[j] = vmulq_f64(vld1q_f64(p0 + j * 2), vb0[j]);                          \
                vv1[j] = vmulq_f64(vld1q_f64(p1 + j * 2), vb1[j]);                          \
                float64x2_t qv0 = vmulq_f64(vq[j], vv0[j]);                                 \
                float64x2_t qv1 = vmulq_f64(vq[j], vv1[j]);                                 \
                t0 = vaddq_f64(t0, qv0);                                                    \
                t1 = vaddq_f64(t1, qv1);                                                    \
                vca0[j] = vfmaq_f64(vca0[j], vw0, qv0);                                     \
                vca1[j] = vfmaq_f64(vca1[j], vw1, qv1);                                     \
            }                                                                               \
            double tot0 = vaddvq_f64(t0), tot1 = vaddvq_f64(t1);                            \
            if (is0) {                                                                      \
                if (var_mode && !isfinite(tot0)) return -1;                                 \
                float64x2_t ve_sc = vdupq_n_f64(e * inv0);                                  \
                float64x2_t vst = vdupq_n_f64((s * tot0) * inv0);                           \
                for (int j = 0; j < (NV); j++) vb0[j] = vfmaq_f64(vst, ve_sc, vv0[j]);      \
                if (var_mode) {                                                             \
                    double chk[(NV) * 2];                                                   \
                    for (int j = 0; j < (NV); j++) vst1q_f64(chk + j * 2, vb0[j]);          \
                    for (int64_t k = 0; k < K; k++) if (!(chk[k] <= 1e140)) return -1;      \
                }                                                                           \
            } else {                                                                        \
                float64x2_t ve = vdupq_n_f64(e), vst = vdupq_n_f64(s * tot0);               \
                if (HAPLA_UNLIKELY(var_mode && s == 0.0)) {                                 \
                    double ob[(NV) * 2], nb[(NV) * 2];                                      \
                    for (int j = 0; j < (NV); j++) {                                        \
                        vst1q_f64(ob + j * 2, vb0[j]);                                      \
                        vb0[j] = vmulq_f64(ve, vv0[j]);                                     \
                        vst1q_f64(nb + j * 2, vb0[j]);                                      \
                    }                                                                       \
                    for (int64_t k = 0; k < K; k++)                                         \
                        if (ob[k] > 0.0 && p0[k] > 0.0 && nb[k] < 1e-200) return -1;        \
                } else {                                                                    \
                    for (int j = 0; j < (NV); j++) vb0[j] = vfmaq_f64(vst, ve, vv0[j]);     \
                }                                                                           \
            }                                                                               \
            if (is1) {                                                                      \
                if (var_mode && !isfinite(tot1)) return -1;                                 \
                float64x2_t ve_sc = vdupq_n_f64(e * inv1);                                  \
                float64x2_t vst = vdupq_n_f64((s * tot1) * inv1);                           \
                for (int j = 0; j < (NV); j++) vb1[j] = vfmaq_f64(vst, ve_sc, vv1[j]);      \
                if (var_mode) {                                                             \
                    double chk[(NV) * 2];                                                   \
                    for (int j = 0; j < (NV); j++) vst1q_f64(chk + j * 2, vb1[j]);          \
                    for (int64_t k = 0; k < K; k++) if (!(chk[k] <= 1e140)) return -1;      \
                }                                                                           \
            } else {                                                                        \
                float64x2_t ve = vdupq_n_f64(e), vst = vdupq_n_f64(s * tot1);               \
                if (HAPLA_UNLIKELY(var_mode && s == 0.0)) {                                 \
                    double ob[(NV) * 2], nb[(NV) * 2];                                      \
                    for (int j = 0; j < (NV); j++) {                                        \
                        vst1q_f64(ob + j * 2, vb1[j]);                                      \
                        vb1[j] = vmulq_f64(ve, vv1[j]);                                     \
                        vst1q_f64(nb + j * 2, vb1[j]);                                      \
                    }                                                                       \
                    for (int64_t k = 0; k < K; k++)                                         \
                        if (ob[k] > 0.0 && p1[k] > 0.0 && nb[k] < 1e-200) return -1;        \
                } else {                                                                    \
                    for (int j = 0; j < (NV); j++) vb1[j] = vfmaq_f64(vst, ve, vv1[j]);     \
                }                                                                           \
            }                                                                               \
        }                                                                                   \
        if (c0 == 0) {                                                                      \
            double ca0_b[(NV) * 2], ca1_b[(NV) * 2], g0_b[(NV) * 2], g1_b[(NV) * 2];        \
            for (int j = 0; j < (NV); j++) {                                                \
                float64x2_t vg0 = vmulq_f64(vld1q_f64(F0_loc + j * 2), vb0[j]);             \
                float64x2_t vg1 = vmulq_f64(vld1q_f64(F1_loc + j * 2), vb1[j]);             \
                vst1q_f64(G0 + j * 2, vg0); vst1q_f64(G1 + j * 2, vg1);                     \
                vst1q_f64(g0_b + j * 2, vg0); vst1q_f64(g1_b + j * 2, vg1);                 \
                vst1q_f64(ca0_b + j * 2, vca0[j]); vst1q_f64(ca1_b + j * 2, vca1[j]);       \
            }                                                                               \
            for (int64_t k = 0; k < K; k++) {                                               \
                c0_out[k] += ca0_b[k] + g0_b[k];                                            \
                c1_out[k] += ca1_b[k] + g1_b[k];                                            \
            }                                                                               \
        } else {                                                                            \
            for (int j = 0; j < (NV); j++) {                                                \
                vst1q_f64(b0_st + j * 2, vb0[j]); vst1q_f64(b1_st + j * 2, vb1[j]);         \
                vst1q_f64(ca0_st + j * 2, vca0[j]); vst1q_f64(ca1_st + j * 2, vca1[j]);     \
            }                                                                               \
        }                                                                                   \
        return 0;                                                                           \
    }

    HAPLA_DEFINE_PAIR_BWD_NEON(2)
    HAPLA_DEFINE_PAIR_BWD_NEON(4)

    static int hapla_fb_pair_bwd_chunk_neon_gen(
        int var_mode,
        const uint8_t *HAPLA_RESTRICT z0, const uint8_t *HAPLA_RESTRICT z1,
        const double *HAPLA_RESTRICT scaled, const int64_t *HAPLA_RESTRICT c,
        const uint8_t *HAPLA_RESTRICT use, int64_t beg,
        const double *HAPLA_RESTRICT q,
        int64_t c0, int64_t c1, int64_t K, int64_t K_pad,
        const double *HAPLA_RESTRICT se, const double *HAPLA_RESTRICT ss,
        const double *HAPLA_RESTRICT fc0, const double *HAPLA_RESTRICT fc1,
        double sc0, double sc1, double cp_prev0, double cp_prev1,
        double ri_c0_0, double ri_c0_1,
        double *HAPLA_RESTRICT b0, double *HAPLA_RESTRICT b1,
        double *HAPLA_RESTRICT ca0, double *HAPLA_RESTRICT ca1,
        double *HAPLA_RESTRICT F0_loc, double *HAPLA_RESTRICT F1_loc,
        double *HAPLA_RESTRICT G0, double *HAPLA_RESTRICT G1,
        double *HAPLA_RESTRICT c0_out, double *HAPLA_RESTRICT c1_out,
        uint8_t *HAPLA_RESTRICT D0, uint8_t *HAPLA_RESTRICT D1,
        double *HAPLA_RESTRICT P0, double *HAPLA_RESTRICT P1
    ) {
        int64_t L = c1 - c0, stride = K_pad + 2, step = var_mode ? 1 : 0;
        double qb[260], f0[260], f1[260], v0[260], v1[260], ones[260];
        double cp0_loc[HAPLA_PAIR_CHUNK], cp1_loc[HAPLA_PAIR_CHUNK];
        int32_t rw0_loc[HAPLA_PAIR_CHUNK], rw1_loc[HAPLA_PAIR_CHUNK];
        double ri0_loc[HAPLA_PAIR_CHUNK], ri1_loc[HAPLA_PAIR_CHUNK];
        const double *p0_loc[HAPLA_PAIR_CHUNK], *p1_loc[HAPLA_PAIR_CHUNK];
        for (int64_t k = 0; k < K; k++) { qb[k] = q[k]; ones[k] = 1.0; }
        for (int64_t k = K; k < K_pad; k++) { qb[k] = 0.0; ones[k] = 0.0; }
        ones[K_pad] = 0.0; ones[K_pad + 1] = 0.0;
        memcpy(f0, fc0, (size_t)K_pad * sizeof(double));
        memcpy(f1, fc1, (size_t)K_pad * sizeof(double));
        memcpy(F0_loc, f0, (size_t)K_pad * sizeof(double));
        memcpy(F1_loc, f1, (size_t)K_pad * sizeof(double));
        const double *p0, *p1;
        HAPLA_PAIR_RESOLVE(beg + c0, p0, p1);
        p0_loc[0] = p0; p1_loc[0] = p1;
        double s0 = sc0, s1 = sc1;
        cp0_loc[0] = s0; cp1_loc[0] = s1;
        int32_t nr0 = 0, nr1 = 0;
        for (int64_t lw = 1; lw < L; lw++) {
            int64_t w = c0 + lw;
            HAPLA_PAIR_RESOLVE(beg + w, p0, p1);
            p0_loc[lw] = p0; p1_loc[lw] = p1;
            double e = se[w * step], s = ss[w * step];
            float64x2_t ve = vdupq_n_f64(e);
            float64x2_t vs0 = vdupq_n_f64(s * s0), vs1 = vdupq_n_f64(s * s1);
            float64x2_t acc0 = vdupq_n_f64(0.0), acc1 = vdupq_n_f64(0.0);
            if (lw + 4 < L && use[beg + w + 4]) {
                int64_t _ap = beg + w + 4, _cp = c[_ap], _kwp = c[_ap + 1] - _cp;
                uint8_t _z0p = z0[_ap], _z1p = z1[_ap];
                if (_z0p != 255 && (int64_t)_z0p < _kwp)
                    __builtin_prefetch(scaled + (_cp + (int64_t)_z0p) * stride, 0, 3);
                if (_z1p != 255 && (int64_t)_z1p < _kwp)
                    __builtin_prefetch(scaled + (_cp + (int64_t)_z1p) * stride, 0, 3);
            }
            for (int64_t k = 0; k < K_pad; k += 2) {
                float64x2_t vq = vld1q_f64(qb + k);
                float64x2_t t0 = vmulq_f64(vld1q_f64(p0 + k),
                    vfmaq_f64(vmulq_f64(ve, vld1q_f64(f0 + k)), vs0, vq));
                float64x2_t t1 = vmulq_f64(vld1q_f64(p1 + k),
                    vfmaq_f64(vmulq_f64(ve, vld1q_f64(f1 + k)), vs1, vq));
                vst1q_f64(f0 + k, t0); vst1q_f64(f1 + k, t1);
                acc0 = vaddq_f64(acc0, t0); acc1 = vaddq_f64(acc1, t1);
            }
            s0 = vaddvq_f64(acc0); s1 = vaddvq_f64(acc1);
            if (!(s0 >= 1e-50)) {
                double inv = 1.0 / s0;
                ri0_loc[nr0] = inv; rw0_loc[nr0++] = (int32_t)lw;
                s0 = 1.0;
                float64x2_t vi = vdupq_n_f64(inv);
                for (int64_t k = 0; k < K_pad; k += 2)
                    vst1q_f64(f0 + k, vmulq_f64(vld1q_f64(f0 + k), vi));
            }
            if (!(s1 >= 1e-50)) {
                double inv = 1.0 / s1;
                ri1_loc[nr1] = inv; rw1_loc[nr1++] = (int32_t)lw;
                s1 = 1.0;
                float64x2_t vi = vdupq_n_f64(inv);
                for (int64_t k = 0; k < K_pad; k += 2)
                    vst1q_f64(f1 + k, vmulq_f64(vld1q_f64(f1 + k), vi));
            }
            memcpy(F0_loc + lw * K_pad, f0, (size_t)K_pad * sizeof(double));
            memcpy(F1_loc + lw * K_pad, f1, (size_t)K_pad * sizeof(double));
            cp0_loc[lw] = s0; cp1_loc[lw] = s1;
        }
        int32_t r0 = nr0 - 1, r1 = nr1 - 1;
        int32_t nxt0 = r0 >= 0 ? rw0_loc[r0] : -1;
        int32_t nxt1 = r1 >= 0 ? rw1_loc[r1] : -1;
        int64_t lw_min = (c0 == 0) ? 1 : 0;
        if (D0 != NULL) {
            double g0_buf[260], g1_buf[260];
            for (int64_t lw = L - 1; lw >= lw_min; lw--) {
                int64_t w = c0 + lw;
                p0 = p0_loc[lw]; p1 = p1_loc[lw];
                const double *fw0 = F0_loc + lw * K_pad, *fw1 = F1_loc + lw * K_pad;
                double e = se[w * step], s = ss[w * step];
                float64x2_t t0 = vdupq_n_f64(0.0), t1 = vdupq_n_f64(0.0);
                for (int64_t k = 0; k < K_pad; k += 2) {
                    float64x2_t vq = vld1q_f64(qb + k);
                    float64x2_t vb0 = vld1q_f64(b0 + k), vb1 = vld1q_f64(b1 + k);
                    vst1q_f64(g0_buf + k, vmulq_f64(vld1q_f64(fw0 + k), vb0));
                    vst1q_f64(g1_buf + k, vmulq_f64(vld1q_f64(fw1 + k), vb1));
                    float64x2_t vv0 = vmulq_f64(vld1q_f64(p0 + k), vb0);
                    float64x2_t vv1 = vmulq_f64(vld1q_f64(p1 + k), vb1);
                    vst1q_f64(v0 + k, vv0); vst1q_f64(v1 + k, vv1);
                    t0 = vfmaq_f64(t0, vq, vv0); t1 = vfmaq_f64(t1, vq, vv1);
                }
                double best0 = g0_buf[0], best1 = g1_buf[0];
                int64_t dst0 = 0, dst1 = 0;
                for (int64_t k = 1; k < K; k++) {
                    if (g0_buf[k] > best0) { best0 = g0_buf[k]; dst0 = k; }
                    if (g1_buf[k] > best1) { best1 = g1_buf[k]; dst1 = k; }
                }
                D0[w] = (uint8_t)dst0; D1[w] = (uint8_t)dst1;
                if (P0 != NULL) { P0[w] = best0; P1[w] = best1; }
                double tot0 = vaddvq_f64(t0), tot1 = vaddvq_f64(t1);
                int is0 = (lw > 0) ? (lw == nxt0) : (ri_c0_0 != 0.0);
                double inv0 = (lw > 0) ? (is0 ? ri0_loc[r0--] : 1.0) : ri_c0_0;
                if (lw > 0 && is0) nxt0 = r0 >= 0 ? rw0_loc[r0] : -1;
                int is1 = (lw > 0) ? (lw == nxt1) : (ri_c0_1 != 0.0);
                double inv1 = (lw > 0) ? (is1 ? ri1_loc[r1--] : 1.0) : ri_c0_1;
                if (lw > 0 && is1) nxt1 = r1 >= 0 ? rw1_loc[r1] : -1;
                if (is0) {
                    if (var_mode && !isfinite(tot0)) return -1;
                    float64x2_t ve_sc = vdupq_n_f64(e * inv0);
                    float64x2_t vst = vdupq_n_f64((s * tot0) * inv0);
                    for (int64_t k = 0; k < K_pad; k += 2)
                        vst1q_f64(b0 + k, vfmaq_f64(vst, ve_sc, vld1q_f64(v0 + k)));
                    if (var_mode) for (int64_t k = 0; k < K; k++) if (!(b0[k] <= 1e140)) return -1;
                } else {
                    if (HAPLA_UNLIKELY(var_mode && s == 0.0)) {
                        for (int64_t k = 0; k < K; k++) {
                            double bk = e * v0[k];
                            if (b0[k] > 0.0 && p0[k] > 0.0 && bk < 1e-200) return -1;
                            b0[k] = bk;
                        }
                    } else {
                        float64x2_t ve = vdupq_n_f64(e), vst = vdupq_n_f64(s * tot0);
                        for (int64_t k = 0; k < K_pad; k += 2)
                            vst1q_f64(b0 + k, vfmaq_f64(vst, ve, vld1q_f64(v0 + k)));
                    }
                }
                if (is1) {
                    if (var_mode && !isfinite(tot1)) return -1;
                    float64x2_t ve_sc = vdupq_n_f64(e * inv1);
                    float64x2_t vst = vdupq_n_f64((s * tot1) * inv1);
                    for (int64_t k = 0; k < K_pad; k += 2)
                        vst1q_f64(b1 + k, vfmaq_f64(vst, ve_sc, vld1q_f64(v1 + k)));
                    if (var_mode) for (int64_t k = 0; k < K; k++) if (!(b1[k] <= 1e140)) return -1;
                } else {
                    if (HAPLA_UNLIKELY(var_mode && s == 0.0)) {
                        for (int64_t k = 0; k < K; k++) {
                            double bk = e * v1[k];
                            if (b1[k] > 0.0 && p1[k] > 0.0 && bk < 1e-200) return -1;
                            b1[k] = bk;
                        }
                    } else {
                        float64x2_t ve = vdupq_n_f64(e), vst = vdupq_n_f64(s * tot1);
                        for (int64_t k = 0; k < K_pad; k += 2)
                            vst1q_f64(b1 + k, vfmaq_f64(vst, ve, vld1q_f64(v1 + k)));
                    }
                }
            }
            if (c0 == 0) {
                double best0 = F0_loc[0] * b0[0], best1 = F1_loc[0] * b1[0];
                int64_t dst0 = 0, dst1 = 0;
                for (int64_t k = 1; k < K; k++) {
                    double g0 = F0_loc[k] * b0[k]; if (g0 > best0) { best0 = g0; dst0 = k; }
                    double g1 = F1_loc[k] * b1[k]; if (g1 > best1) { best1 = g1; dst1 = k; }
                }
                D0[0] = (uint8_t)dst0; D1[0] = (uint8_t)dst1;
                if (P0 != NULL) { P0[0] = best0; P1[0] = best1; }
            }
            return 0;
        }
        for (int64_t lw = L - 1; lw >= lw_min; lw--) {
            int64_t w = c0 + lw;
            p0 = p0_loc[lw]; p1 = p1_loc[lw];
            const double *fw0 = F0_loc + lw * K_pad, *fw1 = F1_loc + lw * K_pad;
            double *go0 = G0 + lw * K_pad, *go1 = G1 + lw * K_pad;
            double e = se[w * step], s = ss[w * step];
            int is0 = (lw > 0) ? (lw == nxt0) : (ri_c0_0 != 0.0);
            double inv0 = (lw > 0) ? (is0 ? ri0_loc[r0--] : 1.0) : (is0 ? ri_c0_0 : 1.0);
            if (lw > 0 && is0) nxt0 = r0 >= 0 ? rw0_loc[r0] : -1;
            int is1 = (lw > 0) ? (lw == nxt1) : (ri_c0_1 != 0.0);
            double inv1 = (lw > 0) ? (is1 ? ri1_loc[r1--] : 1.0) : (is1 ? ri_c0_1 : 1.0);
            if (lw > 0 && is1) nxt1 = r1 >= 0 ? rw1_loc[r1] : -1;
            double cp0p = (lw > 0) ? cp0_loc[lw - 1] : cp_prev0;
            double cp1p = (lw > 0) ? cp1_loc[lw - 1] : cp_prev1;
            float64x2_t vw0 = vdupq_n_f64(is0 ? ((s * cp0p) * inv0) : (s * cp0p));
            float64x2_t vw1 = vdupq_n_f64(is1 ? ((s * cp1p) * inv1) : (s * cp1p));
            float64x2_t t0 = vdupq_n_f64(0.0), t1 = vdupq_n_f64(0.0);
            for (int64_t k = 0; k < K_pad; k += 2) {
                float64x2_t vq = vld1q_f64(qb + k);
                float64x2_t vb0 = vld1q_f64(b0 + k), vb1 = vld1q_f64(b1 + k);
                vst1q_f64(go0 + k, vmulq_f64(vld1q_f64(fw0 + k), vb0));
                vst1q_f64(go1 + k, vmulq_f64(vld1q_f64(fw1 + k), vb1));
                float64x2_t vv0 = vmulq_f64(vld1q_f64(p0 + k), vb0);
                float64x2_t vv1 = vmulq_f64(vld1q_f64(p1 + k), vb1);
                vst1q_f64(v0 + k, vv0); vst1q_f64(v1 + k, vv1);
                float64x2_t qv0 = vmulq_f64(vq, vv0), qv1 = vmulq_f64(vq, vv1);
                t0 = vaddq_f64(t0, qv0); t1 = vaddq_f64(t1, qv1);
                vst1q_f64(ca0 + k, vfmaq_f64(vld1q_f64(ca0 + k), vw0, qv0));
                vst1q_f64(ca1 + k, vfmaq_f64(vld1q_f64(ca1 + k), vw1, qv1));
            }
            double tot0 = vaddvq_f64(t0), tot1 = vaddvq_f64(t1);
            if (is0) {
                if (var_mode && !isfinite(tot0)) return -1;
                float64x2_t ve_sc = vdupq_n_f64(e * inv0);
                float64x2_t vst = vdupq_n_f64((s * tot0) * inv0);
                for (int64_t k = 0; k < K_pad; k += 2)
                    vst1q_f64(b0 + k, vfmaq_f64(vst, ve_sc, vld1q_f64(v0 + k)));
                if (var_mode) for (int64_t k = 0; k < K; k++) if (!(b0[k] <= 1e140)) return -1;
            } else {
                if (HAPLA_UNLIKELY(var_mode && s == 0.0)) {
                    for (int64_t k = 0; k < K; k++) {
                        double bk = e * v0[k];
                        if (b0[k] > 0.0 && p0[k] > 0.0 && bk < 1e-200) return -1;
                        b0[k] = bk;
                    }
                } else {
                    float64x2_t ve = vdupq_n_f64(e), vst = vdupq_n_f64(s * tot0);
                    for (int64_t k = 0; k < K_pad; k += 2)
                        vst1q_f64(b0 + k, vfmaq_f64(vst, ve, vld1q_f64(v0 + k)));
                }
            }
            if (is1) {
                if (var_mode && !isfinite(tot1)) return -1;
                float64x2_t ve_sc = vdupq_n_f64(e * inv1);
                float64x2_t vst = vdupq_n_f64((s * tot1) * inv1);
                for (int64_t k = 0; k < K_pad; k += 2)
                    vst1q_f64(b1 + k, vfmaq_f64(vst, ve_sc, vld1q_f64(v1 + k)));
                if (var_mode) for (int64_t k = 0; k < K; k++) if (!(b1[k] <= 1e140)) return -1;
            } else {
                if (HAPLA_UNLIKELY(var_mode && s == 0.0)) {
                    for (int64_t k = 0; k < K; k++) {
                        double bk = e * v1[k];
                        if (b1[k] > 0.0 && p1[k] > 0.0 && bk < 1e-200) return -1;
                        b1[k] = bk;
                    }
                } else {
                    float64x2_t ve = vdupq_n_f64(e), vst = vdupq_n_f64(s * tot1);
                    for (int64_t k = 0; k < K_pad; k += 2)
                        vst1q_f64(b1 + k, vfmaq_f64(vst, ve, vld1q_f64(v1 + k)));
                }
            }
        }
        if (c0 == 0) {
            for (int64_t k = 0; k < K; k++) {
                double g0 = F0_loc[k] * b0[k], g1 = F1_loc[k] * b1[k];
                G0[k] = g0; G1[k] = g1;
                c0_out[k] += ca0[k] + g0;
                c1_out[k] += ca1[k] + g1;
            }
        }
        return 0;
    }
    #endif

    static inline int hapla_fb_pair_fwd(
        int var_mode,
        const uint8_t *HAPLA_RESTRICT z0, const uint8_t *HAPLA_RESTRICT z1,
        const double *HAPLA_RESTRICT scaled, const int64_t *HAPLA_RESTRICT c,
        const uint8_t *HAPLA_RESTRICT use, int64_t beg,
        const double *HAPLA_RESTRICT q, int64_t W, int64_t K, int64_t K_pad,
        const double *HAPLA_RESTRICT se, const double *HAPLA_RESTRICT ss,
        double *HAPLA_RESTRICT F_ckpt0, double *HAPLA_RESTRICT F_ckpt1,
        double *HAPLA_RESTRICT S_ckpt0, double *HAPLA_RESTRICT S_ckpt1,
        double *HAPLA_RESTRICT CP_prev0, double *HAPLA_RESTRICT CP_prev1,
        double *HAPLA_RESTRICT RI_ckpt0, double *HAPLA_RESTRICT RI_ckpt1,
        double *HAPLA_RESTRICT B0_out, double *HAPLA_RESTRICT B1_out,
        double *HAPLA_RESTRICT ll0_out, double *HAPLA_RESTRICT ll1_out
    ) {
        #if HAPLA_AVX512
        if ((K_pad == 8 || K_pad == 16) && hapla_has_avx512()) {
            if (K_pad == 8) return hapla_fb_pair_fwd_avx512_v1(
                var_mode, z0, z1, scaled, c, use, beg, q, W, K, se, ss,
                F_ckpt0, F_ckpt1, S_ckpt0, S_ckpt1, CP_prev0, CP_prev1,
                RI_ckpt0, RI_ckpt1, B0_out, B1_out, ll0_out, ll1_out);
            return hapla_fb_pair_fwd_avx512_v2(
                var_mode, z0, z1, scaled, c, use, beg, q, W, K, se, ss,
                F_ckpt0, F_ckpt1, S_ckpt0, S_ckpt1, CP_prev0, CP_prev1,
                RI_ckpt0, RI_ckpt1, B0_out, B1_out, ll0_out, ll1_out);
        }
        #endif
        #if HAPLA_AVX2_FMA
        if (hapla_has_avx2_fma()) {
            if (K_pad == 4) return hapla_fb_pair_fwd_avx2_v1(
                var_mode, z0, z1, scaled, c, use, beg, q, W, K, se, ss,
                F_ckpt0, F_ckpt1, S_ckpt0, S_ckpt1, CP_prev0, CP_prev1,
                RI_ckpt0, RI_ckpt1, B0_out, B1_out, ll0_out, ll1_out);
            if (K_pad == 8) return hapla_fb_pair_fwd_avx2_v2(
                var_mode, z0, z1, scaled, c, use, beg, q, W, K, se, ss,
                F_ckpt0, F_ckpt1, S_ckpt0, S_ckpt1, CP_prev0, CP_prev1,
                RI_ckpt0, RI_ckpt1, B0_out, B1_out, ll0_out, ll1_out);
            if (K_pad == 12) return hapla_fb_pair_fwd_avx2_v3(
                var_mode, z0, z1, scaled, c, use, beg, q, W, K, se, ss,
                F_ckpt0, F_ckpt1, S_ckpt0, S_ckpt1, CP_prev0, CP_prev1,
                RI_ckpt0, RI_ckpt1, B0_out, B1_out, ll0_out, ll1_out);
            return hapla_fb_pair_fwd_avx2_gen(
                var_mode, z0, z1, scaled, c, use, beg, q, W, K, K_pad, se, ss,
                F_ckpt0, F_ckpt1, S_ckpt0, S_ckpt1, CP_prev0, CP_prev1,
                RI_ckpt0, RI_ckpt1, B0_out, B1_out, ll0_out, ll1_out);
        }
        #elif HAPLA_NEON
        if (K_pad == 4) return hapla_fb_pair_fwd_neon_v2(
            var_mode, z0, z1, scaled, c, use, beg, q, W, K, se, ss,
            F_ckpt0, F_ckpt1, S_ckpt0, S_ckpt1, CP_prev0, CP_prev1,
            RI_ckpt0, RI_ckpt1, B0_out, B1_out, ll0_out, ll1_out);
        if (K_pad == 8) return hapla_fb_pair_fwd_neon_v4(
            var_mode, z0, z1, scaled, c, use, beg, q, W, K, se, ss,
            F_ckpt0, F_ckpt1, S_ckpt0, S_ckpt1, CP_prev0, CP_prev1,
            RI_ckpt0, RI_ckpt1, B0_out, B1_out, ll0_out, ll1_out);
        if (K_pad == 12) return hapla_fb_pair_fwd_neon_v6(
            var_mode, z0, z1, scaled, c, use, beg, q, W, K, se, ss,
            F_ckpt0, F_ckpt1, S_ckpt0, S_ckpt1, CP_prev0, CP_prev1,
            RI_ckpt0, RI_ckpt1, B0_out, B1_out, ll0_out, ll1_out);
        return hapla_fb_pair_fwd_neon_gen(
            var_mode, z0, z1, scaled, c, use, beg, q, W, K, K_pad, se, ss,
            F_ckpt0, F_ckpt1, S_ckpt0, S_ckpt1, CP_prev0, CP_prev1,
            RI_ckpt0, RI_ckpt1, B0_out, B1_out, ll0_out, ll1_out);
        #endif
        return hapla_fb_pair_fwd_base(
            var_mode, z0, z1, scaled, c, use, beg, q, W, K, K_pad, se, ss,
            F_ckpt0, F_ckpt1, S_ckpt0, S_ckpt1, CP_prev0, CP_prev1,
            RI_ckpt0, RI_ckpt1, B0_out, B1_out, ll0_out, ll1_out);
    }

    static inline int hapla_fb_pair_bwd_chunk(
        int var_mode,
        const uint8_t *HAPLA_RESTRICT z0, const uint8_t *HAPLA_RESTRICT z1,
        const double *HAPLA_RESTRICT scaled, const int64_t *HAPLA_RESTRICT c,
        const uint8_t *HAPLA_RESTRICT use, int64_t beg,
        const double *HAPLA_RESTRICT q,
        int64_t c0, int64_t c1, int64_t K, int64_t K_pad,
        const double *HAPLA_RESTRICT se, const double *HAPLA_RESTRICT ss,
        const double *HAPLA_RESTRICT fc0, const double *HAPLA_RESTRICT fc1,
        double sc0, double sc1, double cp_prev0, double cp_prev1,
        double ri_c0_0, double ri_c0_1,
        double *HAPLA_RESTRICT b0, double *HAPLA_RESTRICT b1,
        double *HAPLA_RESTRICT ca0, double *HAPLA_RESTRICT ca1,
        double *HAPLA_RESTRICT F0_loc, double *HAPLA_RESTRICT F1_loc,
        double *HAPLA_RESTRICT G0, double *HAPLA_RESTRICT G1,
        double *HAPLA_RESTRICT c0_out, double *HAPLA_RESTRICT c1_out,
        uint8_t *HAPLA_RESTRICT D0, uint8_t *HAPLA_RESTRICT D1,
        double *HAPLA_RESTRICT P0, double *HAPLA_RESTRICT P1
    ) {
        #if HAPLA_AVX512
        if ((K_pad == 8 || K_pad == 16) && hapla_has_avx512()) {
            if (K_pad == 8) return hapla_fb_pair_bwd_chunk_avx512_v1(
                var_mode, z0, z1, scaled, c, use, beg, q, c0, c1, K, se, ss,
                fc0, fc1, sc0, sc1, cp_prev0, cp_prev1, ri_c0_0, ri_c0_1,
                b0, b1, ca0, ca1, F0_loc, F1_loc, G0, G1, c0_out, c1_out, D0, D1, P0, P1);
            return hapla_fb_pair_bwd_chunk_avx512_v2(
                var_mode, z0, z1, scaled, c, use, beg, q, c0, c1, K, se, ss,
                fc0, fc1, sc0, sc1, cp_prev0, cp_prev1, ri_c0_0, ri_c0_1,
                b0, b1, ca0, ca1, F0_loc, F1_loc, G0, G1, c0_out, c1_out, D0, D1, P0, P1);
        }
        #endif
        #if HAPLA_AVX2_FMA
        if (hapla_has_avx2_fma()) {
            if (K_pad == 4) return hapla_fb_pair_bwd_chunk_avx2_v1(
                var_mode, z0, z1, scaled, c, use, beg, q, c0, c1, K, se, ss,
                fc0, fc1, sc0, sc1, cp_prev0, cp_prev1, ri_c0_0, ri_c0_1,
                b0, b1, ca0, ca1, F0_loc, F1_loc, G0, G1, c0_out, c1_out, D0, D1, P0, P1);
            if (K_pad == 8) return hapla_fb_pair_bwd_chunk_avx2_v2(
                var_mode, z0, z1, scaled, c, use, beg, q, c0, c1, K, se, ss,
                fc0, fc1, sc0, sc1, cp_prev0, cp_prev1, ri_c0_0, ri_c0_1,
                b0, b1, ca0, ca1, F0_loc, F1_loc, G0, G1, c0_out, c1_out, D0, D1, P0, P1);
            if (K_pad == 12) return hapla_fb_pair_bwd_chunk_avx2_v3(
                var_mode, z0, z1, scaled, c, use, beg, q, c0, c1, K, se, ss,
                fc0, fc1, sc0, sc1, cp_prev0, cp_prev1, ri_c0_0, ri_c0_1,
                b0, b1, ca0, ca1, F0_loc, F1_loc, G0, G1, c0_out, c1_out, D0, D1, P0, P1);
            return hapla_fb_pair_bwd_chunk_avx2_gen(
                var_mode, z0, z1, scaled, c, use, beg, q, c0, c1, K, K_pad, se, ss,
                fc0, fc1, sc0, sc1, cp_prev0, cp_prev1, ri_c0_0, ri_c0_1,
                b0, b1, ca0, ca1, F0_loc, F1_loc, G0, G1, c0_out, c1_out, D0, D1, P0, P1);
        }
        #elif HAPLA_NEON
        if (K_pad == 4) return hapla_fb_pair_bwd_chunk_neon_v2(
            var_mode, z0, z1, scaled, c, use, beg, q, c0, c1, K, se, ss,
            fc0, fc1, sc0, sc1, cp_prev0, cp_prev1, ri_c0_0, ri_c0_1,
            b0, b1, ca0, ca1, F0_loc, F1_loc, G0, G1, c0_out, c1_out, D0, D1, P0, P1);
        if (K_pad == 8) return hapla_fb_pair_bwd_chunk_neon_v4(
            var_mode, z0, z1, scaled, c, use, beg, q, c0, c1, K, se, ss,
            fc0, fc1, sc0, sc1, cp_prev0, cp_prev1, ri_c0_0, ri_c0_1,
            b0, b1, ca0, ca1, F0_loc, F1_loc, G0, G1, c0_out, c1_out, D0, D1, P0, P1);
        return hapla_fb_pair_bwd_chunk_neon_gen(
            var_mode, z0, z1, scaled, c, use, beg, q, c0, c1, K, K_pad, se, ss,
            fc0, fc1, sc0, sc1, cp_prev0, cp_prev1, ri_c0_0, ri_c0_1,
            b0, b1, ca0, ca1, F0_loc, F1_loc, G0, G1, c0_out, c1_out, D0, D1, P0, P1);
        #endif
        return hapla_fb_pair_bwd_chunk_base(
            var_mode, z0, z1, scaled, c, use, beg, q, c0, c1, K, K_pad, se, ss,
            fc0, fc1, sc0, sc1, cp_prev0, cp_prev1, ri_c0_0, ri_c0_1,
            b0, b1, ca0, ca1, F0_loc, F1_loc, G0, G1, c0_out, c1_out, D0, D1, P0, P1);
    }

    // Complete checkpointed diploid-pair decode in L1/L2 without W-sized F scratch
    static inline int hapla_fb_pair_decode(
        int var_mode,
        const uint8_t *HAPLA_RESTRICT z0, const uint8_t *HAPLA_RESTRICT z1,
        const double *HAPLA_RESTRICT scaled, const int64_t *HAPLA_RESTRICT c,
        const uint8_t *HAPLA_RESTRICT use, int64_t beg,
        const double *HAPLA_RESTRICT q, int64_t W, int64_t K, int64_t K_pad,
        const double *HAPLA_RESTRICT se, const double *HAPLA_RESTRICT ss,
        double *HAPLA_RESTRICT F_ckpt0, double *HAPLA_RESTRICT F_ckpt1,
        double *HAPLA_RESTRICT S_ckpt0, double *HAPLA_RESTRICT S_ckpt1,
        double *HAPLA_RESTRICT CP_prev0, double *HAPLA_RESTRICT CP_prev1,
        double *HAPLA_RESTRICT RI_ckpt0, double *HAPLA_RESTRICT RI_ckpt1,
        double *HAPLA_RESTRICT F0_loc, double *HAPLA_RESTRICT F1_loc,
        uint8_t *HAPLA_RESTRICT D0, uint8_t *HAPLA_RESTRICT D1,
        double *HAPLA_RESTRICT P0, double *HAPLA_RESTRICT P1,
        double *HAPLA_RESTRICT ll0_out, double *HAPLA_RESTRICT ll1_out
    ) {
        double b0[260], b1[260], ll0 = 0.0, ll1 = 0.0;
        if (hapla_fb_pair_fwd(
            var_mode, z0, z1, scaled, c, use, beg, q, W, K, K_pad, se, ss,
            F_ckpt0, F_ckpt1, S_ckpt0, S_ckpt1, CP_prev0, CP_prev1,
            RI_ckpt0, RI_ckpt1, b0, b1, &ll0, &ll1
        ) < 0) return -1;
        int64_t n_chk = (W + HAPLA_PAIR_CHUNK - 1) / HAPLA_PAIR_CHUNK;
        for (int64_t blk = n_chk - 1; blk >= 0; blk--) {
            int64_t c0 = blk * HAPLA_PAIR_CHUNK;
            int64_t c1 = c0 + HAPLA_PAIR_CHUNK;
            if (c1 > W) c1 = W;
            if (hapla_fb_pair_bwd_chunk(
                var_mode, z0, z1, scaled, c, use, beg, q, c0, c1, K, K_pad, se, ss,
                F_ckpt0 + blk * K_pad, F_ckpt1 + blk * K_pad,
                S_ckpt0[blk], S_ckpt1[blk], CP_prev0[blk], CP_prev1[blk],
                RI_ckpt0[blk], RI_ckpt1[blk],
                b0, b1, NULL, NULL, F0_loc, F1_loc,
                NULL, NULL, NULL, NULL, D0, D1, P0, P1
            ) < 0) return -1;
        }
        *ll0_out += ll0;
        *ll1_out += ll1;
        return 0;
    }

    // Sequential-haplotype scatter from G_chunk/G_tile into countP over [w0, w1)
    #if HAPLA_AVX2_FMA
    HAPLA_TARGET_AVX2_FMA
    static void hapla_scatter_countP_avx2(
        const uint8_t *HAPLA_RESTRICT Z, int64_t Z_stride, int64_t h0, int64_t m,
        const uint8_t *HAPLA_RESTRICT use, const int64_t *HAPLA_RESTRICT c,
        const double *HAPLA_RESTRICT G_buf, int64_t G_wstride, int64_t K, int64_t G_kstride,
        int64_t g_w0, int64_t w0, int64_t w1, double *HAPLA_RESTRICT countP
    ) {
        int64_t g_rstride = G_wstride * G_kstride;
        #define HAPLA_SCAT_PREF(KVAL)                                                       \
            if (w + 4 < w1 && use[w + 4] && zr[w + 4] != 255)                               \
                _mm_prefetch((const char *)(countP + (c[w + 4] + (int64_t)zr[w + 4]) * (KVAL)), \
                    _MM_HINT_T0)
        #define HAPLA_SCAT_AVX2_CASE(KVAL, BODY)                                            \
            for (int64_t r = 0; r < m; r++) {                                               \
                const uint8_t *HAPLA_RESTRICT zr = Z + (h0 + r) * Z_stride;                 \
                const double *HAPLA_RESTRICT gr = G_buf + r * g_rstride;                    \
                for (int64_t w = w0; w < w1; w++) {                                         \
                    HAPLA_SCAT_PREF(KVAL);                                                  \
                    if (use[w]) {                                                           \
                        uint8_t zv = zr[w];                                                 \
                        if (zv != 255) {                                                    \
                            double *HAPLA_RESTRICT dst = countP + (c[w] + (int64_t)zv) * (KVAL); \
                            const double *HAPLA_RESTRICT src = gr + (w - g_w0) * G_kstride; \
                            BODY                                                            \
                        }                                                                   \
                    }                                                                       \
                }                                                                           \
            }
        switch (K) {
        case 2:
            HAPLA_SCAT_AVX2_CASE(2, {
                _mm_storeu_pd(dst, _mm_add_pd(_mm_loadu_pd(dst), _mm_loadu_pd(src)));
            })
            break;
        case 3:
            HAPLA_SCAT_AVX2_CASE(3, {
                _mm_storeu_pd(dst, _mm_add_pd(_mm_loadu_pd(dst), _mm_loadu_pd(src)));
                dst[2] += src[2];
            })
            break;
        case 4:
            HAPLA_SCAT_AVX2_CASE(4, {
                _mm256_storeu_pd(dst, _mm256_add_pd(_mm256_loadu_pd(dst), _mm256_loadu_pd(src)));
            })
            break;
        case 5:
            HAPLA_SCAT_AVX2_CASE(5, {
                _mm256_storeu_pd(dst, _mm256_add_pd(_mm256_loadu_pd(dst), _mm256_loadu_pd(src)));
                dst[4] += src[4];
            })
            break;
        case 6:
            HAPLA_SCAT_AVX2_CASE(6, {
                _mm256_storeu_pd(dst, _mm256_add_pd(_mm256_loadu_pd(dst), _mm256_loadu_pd(src)));
                _mm_storeu_pd(dst + 4, _mm_add_pd(_mm_loadu_pd(dst + 4), _mm_loadu_pd(src + 4)));
            })
            break;
        case 7:
            HAPLA_SCAT_AVX2_CASE(7, {
                _mm256_storeu_pd(dst, _mm256_add_pd(_mm256_loadu_pd(dst), _mm256_loadu_pd(src)));
                _mm_storeu_pd(dst + 4, _mm_add_pd(_mm_loadu_pd(dst + 4), _mm_loadu_pd(src + 4)));
                dst[6] += src[6];
            })
            break;
        case 8:
            HAPLA_SCAT_AVX2_CASE(8, {
                _mm256_storeu_pd(dst, _mm256_add_pd(_mm256_loadu_pd(dst), _mm256_loadu_pd(src)));
                _mm256_storeu_pd(dst + 4, _mm256_add_pd(
                    _mm256_loadu_pd(dst + 4), _mm256_loadu_pd(src + 4)));
            })
            break;
        case 12:
            HAPLA_SCAT_AVX2_CASE(12, {
                _mm256_storeu_pd(dst, _mm256_add_pd(_mm256_loadu_pd(dst), _mm256_loadu_pd(src)));
                _mm256_storeu_pd(dst + 4, _mm256_add_pd(
                    _mm256_loadu_pd(dst + 4), _mm256_loadu_pd(src + 4)));
                _mm256_storeu_pd(dst + 8, _mm256_add_pd(
                    _mm256_loadu_pd(dst + 8), _mm256_loadu_pd(src + 8)));
            })
            break;
        default:
            HAPLA_SCAT_AVX2_CASE(K, {
                int64_t k = 0;
                for (; k + 4 <= K; k += 4)
                    _mm256_storeu_pd(dst + k, _mm256_add_pd(
                        _mm256_loadu_pd(dst + k), _mm256_loadu_pd(src + k)));
                for (; k < K; k++) dst[k] += src[k];
            })
            break;
        }
        #undef HAPLA_SCAT_AVX2_CASE
        #undef HAPLA_SCAT_PREF
    }
    #elif HAPLA_NEON
    static void hapla_scatter_countP_neon(
        const uint8_t *HAPLA_RESTRICT Z, int64_t Z_stride, int64_t h0, int64_t m,
        const uint8_t *HAPLA_RESTRICT use, const int64_t *HAPLA_RESTRICT c,
        const double *HAPLA_RESTRICT G_buf, int64_t G_wstride, int64_t K, int64_t G_kstride,
        int64_t g_w0, int64_t w0, int64_t w1, double *HAPLA_RESTRICT countP
    ) {
        int64_t g_rstride = G_wstride * G_kstride;
        #define HAPLA_SCAT_PREF_N(KVAL)                                                     \
            if (w + 4 < w1 && use[w + 4] && zr[w + 4] != 255)                               \
                __builtin_prefetch(countP + (c[w + 4] + (int64_t)zr[w + 4]) * (KVAL), 1, 3)
        #define HAPLA_SCAT_NEON_CASE(KVAL, BODY)                                            \
            for (int64_t r = 0; r < m; r++) {                                               \
                const uint8_t *HAPLA_RESTRICT zr = Z + (h0 + r) * Z_stride;                 \
                const double *HAPLA_RESTRICT gr = G_buf + r * g_rstride;                    \
                for (int64_t w = w0; w < w1; w++) {                                         \
                    HAPLA_SCAT_PREF_N(KVAL);                                                \
                    if (use[w]) {                                                           \
                        uint8_t zv = zr[w];                                                 \
                        if (zv != 255) {                                                    \
                            double *HAPLA_RESTRICT dst = countP + (c[w] + (int64_t)zv) * (KVAL); \
                            const double *HAPLA_RESTRICT src = gr + (w - g_w0) * G_kstride; \
                            BODY                                                            \
                        }                                                                   \
                    }                                                                       \
                }                                                                           \
            }
        switch (K) {
        case 2:
            HAPLA_SCAT_NEON_CASE(2, {
                vst1q_f64(dst, vaddq_f64(vld1q_f64(dst), vld1q_f64(src)));
            })
            break;
        case 3:
            HAPLA_SCAT_NEON_CASE(3, {
                vst1q_f64(dst, vaddq_f64(vld1q_f64(dst), vld1q_f64(src)));
                dst[2] += src[2];
            })
            break;
        case 4:
            HAPLA_SCAT_NEON_CASE(4, {
                vst1q_f64(dst, vaddq_f64(vld1q_f64(dst), vld1q_f64(src)));
                vst1q_f64(dst + 2, vaddq_f64(vld1q_f64(dst + 2), vld1q_f64(src + 2)));
            })
            break;
        case 5:
            HAPLA_SCAT_NEON_CASE(5, {
                vst1q_f64(dst, vaddq_f64(vld1q_f64(dst), vld1q_f64(src)));
                vst1q_f64(dst + 2, vaddq_f64(vld1q_f64(dst + 2), vld1q_f64(src + 2)));
                dst[4] += src[4];
            })
            break;
        case 6:
            HAPLA_SCAT_NEON_CASE(6, {
                vst1q_f64(dst, vaddq_f64(vld1q_f64(dst), vld1q_f64(src)));
                vst1q_f64(dst + 2, vaddq_f64(vld1q_f64(dst + 2), vld1q_f64(src + 2)));
                vst1q_f64(dst + 4, vaddq_f64(vld1q_f64(dst + 4), vld1q_f64(src + 4)));
            })
            break;
        case 7:
            HAPLA_SCAT_NEON_CASE(7, {
                vst1q_f64(dst, vaddq_f64(vld1q_f64(dst), vld1q_f64(src)));
                vst1q_f64(dst + 2, vaddq_f64(vld1q_f64(dst + 2), vld1q_f64(src + 2)));
                vst1q_f64(dst + 4, vaddq_f64(vld1q_f64(dst + 4), vld1q_f64(src + 4)));
                dst[6] += src[6];
            })
            break;
        case 8:
            HAPLA_SCAT_NEON_CASE(8, {
                vst1q_f64(dst, vaddq_f64(vld1q_f64(dst), vld1q_f64(src)));
                vst1q_f64(dst + 2, vaddq_f64(vld1q_f64(dst + 2), vld1q_f64(src + 2)));
                vst1q_f64(dst + 4, vaddq_f64(vld1q_f64(dst + 4), vld1q_f64(src + 4)));
                vst1q_f64(dst + 6, vaddq_f64(vld1q_f64(dst + 6), vld1q_f64(src + 6)));
            })
            break;
        default:
            HAPLA_SCAT_NEON_CASE(K, {
                int64_t k = 0;
                for (; k + 2 <= K; k += 2)
                    vst1q_f64(dst + k, vaddq_f64(vld1q_f64(dst + k), vld1q_f64(src + k)));
                if (k < K) dst[k] += src[k];
            })
            break;
        }
        #undef HAPLA_SCAT_NEON_CASE
        #undef HAPLA_SCAT_PREF_N
    }
    #endif

    static inline void hapla_scatter_countP(
        const uint8_t *HAPLA_RESTRICT Z, int64_t Z_stride, int64_t h0, int64_t m,
        const uint8_t *HAPLA_RESTRICT use, const int64_t *HAPLA_RESTRICT c,
        const double *HAPLA_RESTRICT G_buf, int64_t G_wstride, int64_t K, int64_t G_kstride,
        int64_t g_w0, int64_t w0, int64_t w1, double *HAPLA_RESTRICT countP
    ) {
        #if HAPLA_AVX2_FMA
        if (hapla_has_avx2_fma()) {
            hapla_scatter_countP_avx2(
                Z, Z_stride, h0, m, use, c, G_buf, G_wstride, K, G_kstride, g_w0, w0, w1, countP
            );
            return;
        }
        #elif HAPLA_NEON
        if (K >= 2) {
            hapla_scatter_countP_neon(
                Z, Z_stride, h0, m, use, c, G_buf, G_wstride, K, G_kstride, g_w0, w0, w1, countP
            );
            return;
        }
        #endif
        int64_t g_rstride = G_wstride * G_kstride;
        for (int64_t r = 0; r < m; r++) {
            const uint8_t *HAPLA_RESTRICT zr = Z + (h0 + r) * Z_stride;
            const double *HAPLA_RESTRICT gr = G_buf + r * g_rstride;
            for (int64_t w = w0; w < w1; w++) {
                if (use[w]) {
                    uint8_t zv = zr[w];
                    if (zv != 255) {
                        double *HAPLA_RESTRICT dst = countP + (c[w] + (int64_t)zv) * K;
                        const double *HAPLA_RESTRICT src = gr + (w - g_w0) * G_kstride;
                        for (int64_t k = 0; k < K; k++) dst[k] += src[k];
                    }
                }
            }
        }
    }

    // Single OpenMP region driving all checkpointed chunk backward + countP scatter passes
    // Returns -1 on full completion, or failing chunk index blk >= 0 if a pair needs fallback
    static int64_t hapla_refine_pair_bwd_scatter(
        int var_mode,
        const uint8_t *HAPLA_RESTRICT Z, int64_t W_full,
        const double *HAPLA_RESTRICT scaled, const int64_t *HAPLA_RESTRICT c,
        const uint8_t *HAPLA_RESTRICT use, int64_t beg, int64_t W,
        const double *HAPLA_RESTRICT q, int64_t K, int64_t K_pad,
        const double *HAPLA_RESTRICT se, const double *HAPLA_RESTRICT ss,
        int64_t h0, int64_t m, int64_t blk_start, int64_t n_chk, int64_t W_CHUNK,
        int64_t G_wstride, int64_t nt,
        const double *HAPLA_RESTRICT F_ckpt, const double *HAPLA_RESTRICT S_ckpt,
        const double *HAPLA_RESTRICT CP_prev, const double *HAPLA_RESTRICT RI_ckpt,
        double *HAPLA_RESTRICT B_state, double *HAPLA_RESTRICT CA_state,
        double *HAPLA_RESTRICT F_loc, double *HAPLA_RESTRICT G_chunk,
        double *HAPLA_RESTRICT C_tile, const double *HAPLA_RESTRICT G_fb,
        uint8_t *HAPLA_RESTRICT pair_ok, const int64_t *HAPLA_RESTRICT fail_map,
        double *HAPLA_RESTRICT countP
    ) {
        int64_t m_pair = m >> 1;
        int64_t nt_eff = nt;
        if (nt_eff < 1) nt_eff = 1;
        volatile int chunk_fail = 0;
        int64_t failed_blk = -1;
        #ifdef _OPENMP
        #pragma omp parallel num_threads((int)nt_eff)
        #endif
        {
            #ifdef _OPENMP
            int64_t tid = (int64_t)omp_get_thread_num();
            int64_t nthr = (int64_t)omp_get_num_threads();
            #else
            int64_t tid = 0, nthr = 1;
            #endif
            double *f0_loc = F_loc + tid * (2 * W_CHUNK * K_pad);
            double *f1_loc = f0_loc + W_CHUNK * K_pad;
            int64_t s0 = (m_pair * tid) / nthr;
            int64_t s1 = (m_pair * (tid + 1)) / nthr;
            for (int64_t blk = blk_start; blk >= 0; blk--) {
                int64_t c0_w = blk * W_CHUNK;
                int64_t c1_w = c0_w + W_CHUNK;
                if (c1_w > W) c1_w = W;
                int64_t L_chk = c1_w - c0_w;
                int local_fail = 0;
                for (int64_t s_idx = s0; s_idx < s1; s_idx++) {
                    int64_t r = 2 * s_idx;
                    int64_t h_idx = h0 + r;
                    double *g0 = G_chunk + r * G_wstride * K_pad;
                    double *g1 = g0 + G_wstride * K_pad;
                    if (pair_ok[s_idx] == 1) {
                        if (hapla_fb_pair_bwd_chunk(
                            var_mode, Z + h_idx * W_full, Z + (h_idx + 1) * W_full,
                            scaled, c, use, beg, q + (h_idx >> 1) * K,
                            c0_w, c1_w, K, K_pad, se, ss,
                            F_ckpt + (r * n_chk + blk) * K_pad,
                            F_ckpt + ((r + 1) * n_chk + blk) * K_pad,
                            S_ckpt[r * n_chk + blk], S_ckpt[(r + 1) * n_chk + blk],
                            CP_prev[r * n_chk + blk], CP_prev[(r + 1) * n_chk + blk],
                            RI_ckpt[r * n_chk + blk], RI_ckpt[(r + 1) * n_chk + blk],
                            B_state + r * K_pad, B_state + (r + 1) * K_pad,
                            CA_state + r * K_pad, CA_state + (r + 1) * K_pad,
                            f0_loc, f1_loc, g0, g1,
                            C_tile + r * K, C_tile + (r + 1) * K,
                            NULL, NULL, NULL, NULL
                        ) < 0) {
                            pair_ok[s_idx] = 2;
                            local_fail = 1;
                        }
                    } else {
                        int64_t fi = 2 * fail_map[s_idx];
                        const double *fb0 = G_fb + (fi * W + c0_w) * K;
                        const double *fb1 = G_fb + ((fi + 1) * W + c0_w) * K;
                        for (int64_t lw = 0; lw < L_chk; lw++) {
                            memcpy(g0 + lw * K_pad, fb0 + lw * K, (size_t)K * sizeof(double));
                            memcpy(g1 + lw * K_pad, fb1 + lw * K, (size_t)K * sizeof(double));
                        }
                    }
                }
                if (local_fail) {
                    #ifdef _OPENMP
                    #pragma omp critical
                    #endif
                    chunk_fail = 1;
                }
                hapla_omp_barrier();
                if (chunk_fail) {
                    if (tid == 0) failed_blk = blk;
                    break;
                }
                int64_t lw0 = (L_chk * tid) / nthr;
                int64_t lw1 = (L_chk * (tid + 1)) / nthr;
                if (lw0 < lw1) {
                    hapla_scatter_countP(
                        Z, W_full, h0, m, use, c, G_chunk, G_wstride, K, K_pad,
                        beg + c0_w, beg + c0_w + lw0, beg + c0_w + lw1, countP
                    );
                }
                if (blk > 0) hapla_omp_barrier();
            }
        }
        return failed_blk;
    }

    // In-place iterative radix-2 Cooley-Tukey FFT using precomputed twiddle tables
    static inline void hapla_radix2_fft(
        double *HAPLA_RESTRICT re,
        double *HAPLA_RESTRICT im,
        int64_t n,
        int dir,
        const double *HAPLA_RESTRICT tw_re,
        const double *HAPLA_RESTRICT tw_im,
        int64_t tw_n
    ) {
        for (int64_t i = 1, j = 0; i < n; i++) {
            int64_t bit = n >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) {
                double tr = re[i]; re[i] = re[j]; re[j] = tr;
                double ti = im[i]; im[i] = im[j]; im[j] = ti;
            }
        }
        const double isign = (dir < 0) ? 1.0 : -1.0;
        for (int64_t len = 2; len <= n; len <<= 1) {
            int64_t half = len >> 1;
            int64_t step = tw_n / len;
            for (int64_t i = 0; i < n; i += len) {
                for (int64_t j = 0; j < half; j++) {
                    int64_t tidx = j * step;
                    double wr = tw_re[tidx];
                    double wi = isign * tw_im[tidx];
                    int64_t u = i + j;
                    int64_t v = u + half;
                    double vr = re[v] * wr - im[v] * wi;
                    double vi = re[v] * wi + im[v] * wr;
                    double ur = re[u], ui = im[u];
                    re[u] = ur + vr;
                    im[u] = ui + vi;
                    re[v] = ur - vr;
                    im[v] = ui - vi;
                }
            }
        }
    }

    // Unnormalized autocovariance of one zero-mean run at lags 0..L (direct AVX2/NEON or radix-2 FFT)
    #if HAPLA_AVX2_FMA
    HAPLA_TARGET_AVX2_FMA
    static void hapla_acov_direct_avx2(
        const double *HAPLA_RESTRICT x,
        int64_t n,
        int64_t L,
        double *HAPLA_RESTRICT out
    ) {
        int64_t lag = 0;
        for (; lag + 3 <= L; lag += 4) {
            int64_t m = n - (lag + 3);
            __m256d va0 = _mm256_setzero_pd(), va1 = _mm256_setzero_pd();
            __m256d va2 = _mm256_setzero_pd(), va3 = _mm256_setzero_pd();
            const double *p0 = x + lag;
            const double *p1 = p0 + 1;
            const double *p2 = p0 + 2;
            const double *p3 = p0 + 3;
            int64_t i = 0;
            for (; i + 4 <= m; i += 4) {
                __m256d vx = _mm256_loadu_pd(x + i);
                va0 = _mm256_fmadd_pd(vx, _mm256_loadu_pd(p0 + i), va0);
                va1 = _mm256_fmadd_pd(vx, _mm256_loadu_pd(p1 + i), va1);
                va2 = _mm256_fmadd_pd(vx, _mm256_loadu_pd(p2 + i), va2);
                va3 = _mm256_fmadd_pd(vx, _mm256_loadu_pd(p3 + i), va3);
            }
            double a0 = hapla_hsum256_pd(va0), a1 = hapla_hsum256_pd(va1);
            double a2 = hapla_hsum256_pd(va2), a3 = hapla_hsum256_pd(va3);
            for (; i < m; i++) {
                double xi = x[i];
                a0 += xi * p0[i]; a1 += xi * p1[i];
                a2 += xi * p2[i]; a3 += xi * p3[i];
            }
            for (int64_t j = m; j < n - lag; j++) a0 += x[j] * p0[j];
            for (int64_t j = m; j < n - (lag + 1); j++) a1 += x[j] * p1[j];
            for (int64_t j = m; j < n - (lag + 2); j++) a2 += x[j] * p2[j];
            out[lag] += a0;
            out[lag + 1] += a1;
            out[lag + 2] += a2;
            out[lag + 3] += a3;
        }
        for (; lag <= L; lag++) {
            int64_t m = n - lag;
            __m256d va = _mm256_setzero_pd();
            const double *xp = x + lag;
            int64_t i = 0;
            for (; i + 4 <= m; i += 4)
                va = _mm256_fmadd_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(xp + i), va);
            double acc = hapla_hsum256_pd(va);
            for (; i < m; i++) acc += x[i] * xp[i];
            out[lag] += acc;
        }
    }
    #elif HAPLA_NEON
    static void hapla_acov_direct_neon(
        const double *HAPLA_RESTRICT x,
        int64_t n,
        int64_t L,
        double *HAPLA_RESTRICT out
    ) {
        int64_t lag = 0;
        for (; lag + 3 <= L; lag += 4) {
            int64_t m = n - (lag + 3);
            float64x2_t va0 = vdupq_n_f64(0.0), va1 = vdupq_n_f64(0.0);
            float64x2_t va2 = vdupq_n_f64(0.0), va3 = vdupq_n_f64(0.0);
            const double *p0 = x + lag;
            int64_t i = 0;
            if (m >= 3) {
                float64x2_t w0 = vld1q_f64(p0);
                float64x2_t w1 = vld1q_f64(p0 + 2);
                for (; i + 3 <= m; i += 2) {
                    float64x2_t vx = vld1q_f64(x + i);
                    float64x2_t w2 = vld1q_f64(p0 + i + 4);
                    va0 = vfmaq_f64(va0, vx, w0);
                    va1 = vfmaq_f64(va1, vx, vextq_f64(w0, w1, 1));
                    va2 = vfmaq_f64(va2, vx, w1);
                    va3 = vfmaq_f64(va3, vx, vextq_f64(w1, w2, 1));
                    w0 = w1;
                    w1 = w2;
                }
            }
            double a0 = vaddvq_f64(va0), a1 = vaddvq_f64(va1);
            double a2 = vaddvq_f64(va2), a3 = vaddvq_f64(va3);
            for (; i < m; i++) {
                double xi = x[i];
                a0 += xi * p0[i]; a1 += xi * p0[i + 1];
                a2 += xi * p0[i + 2]; a3 += xi * p0[i + 3];
            }
            for (int64_t j = m; j < n - lag; j++) a0 += x[j] * p0[j];
            for (int64_t j = m; j < n - (lag + 1); j++) a1 += x[j] * p0[j + 1];
            for (int64_t j = m; j < n - (lag + 2); j++) a2 += x[j] * p0[j + 2];
            out[lag] += a0;
            out[lag + 1] += a1;
            out[lag + 2] += a2;
            out[lag + 3] += a3;
        }
        for (; lag <= L; lag++) {
            int64_t m = n - lag;
            float64x2_t va = vdupq_n_f64(0.0);
            const double *xp = x + lag;
            int64_t i = 0;
            for (; i + 2 <= m; i += 2)
                va = vfmaq_f64(va, vld1q_f64(x + i), vld1q_f64(xp + i));
            double acc = vaddvq_f64(va);
            if (i < m) acc += x[i] * xp[i];
            out[lag] += acc;
        }
    }
    #endif

    static inline void hapla_acov_accum(
        const double *HAPLA_RESTRICT x,
        int64_t n,
        int64_t L,
        double *HAPLA_RESTRICT fft_re,
        double *HAPLA_RESTRICT fft_im,
        const double *HAPLA_RESTRICT tw_re,
        const double *HAPLA_RESTRICT tw_im,
        int64_t tw_n,
        double *HAPLA_RESTRICT out
    ) {
        if (fft_re != NULL && L > 128) {
            int64_t m = 1;
            while (m < n + L) m <<= 1;
            int logm = 0;
            for (int64_t t = m; t > 1; t >>= 1) logm++;
            if ((n - L) * L > 16 * m * logm) {
                memcpy(fft_re, x, (size_t)n * sizeof(double));
                memset(fft_re + n, 0, (size_t)(m - n) * sizeof(double));
                memset(fft_im, 0, (size_t)m * sizeof(double));
                hapla_radix2_fft(fft_re, fft_im, m, -1, tw_re, tw_im, tw_n);
                for (int64_t i = 0; i < m; i++) {
                    fft_re[i] = fft_re[i] * fft_re[i] + fft_im[i] * fft_im[i];
                    fft_im[i] = 0.0;
                }
                hapla_radix2_fft(fft_re, fft_im, m, 1, tw_re, tw_im, tw_n);
                double inv_m = 1.0 / (double)m;
                for (int64_t lag = 0; lag <= L; lag++) out[lag] += fft_re[lag] * inv_m;
                return;
            }
        }
        #if HAPLA_AVX2_FMA
        if (n >= 16 && hapla_has_avx2_fma()) {
            hapla_acov_direct_avx2(x, n, L, out);
            return;
        }
        #elif HAPLA_NEON
        if (n >= 8) {
            hapla_acov_direct_neon(x, n, L, out);
            return;
        }
        #endif
        int64_t lag = 0;
        for (; lag + 3 <= L; lag += 4) {
            int64_t m = n - (lag + 3);
            double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
            const double *p0 = x + lag;
            const double *p1 = p0 + 1;
            const double *p2 = p0 + 2;
            const double *p3 = p0 + 3;
            for (int64_t i = 0; i < m; i++) {
                double xi = x[i];
                a0 += xi * p0[i];
                a1 += xi * p1[i];
                a2 += xi * p2[i];
                a3 += xi * p3[i];
            }
            for (int64_t i = m; i < n - lag; i++) a0 += x[i] * p0[i];
            for (int64_t i = m; i < n - (lag + 1); i++) a1 += x[i] * p1[i];
            for (int64_t i = m; i < n - (lag + 2); i++) a2 += x[i] * p2[i];
            out[lag] += a0;
            out[lag + 1] += a1;
            out[lag + 2] += a2;
            out[lag + 3] += a3;
        }
        for (; lag <= L; lag++) {
            int64_t m = n - lag;
            double acc = 0.0;
            const double *xp = x + lag;
            for (int64_t i = 0; i < m; i++) acc += x[i] * xp[i];
            out[lag] += acc;
        }
    }

    // Reciprocal phase-switch correction for one diploid pair (portable + AVX2/NEON run-skip)
    #if HAPLA_AVX2_FMA
    HAPLA_TARGET_AVX2_FMA
    static int64_t hapla_phase_correct_pair_avx2(
        uint8_t *HAPLA_RESTRICT d0, uint8_t *HAPLA_RESTRICT d1,
        double *HAPLA_RESTRICT l0, double *HAPLA_RESTRICT l1,
        int64_t beg, int64_t end, int64_t dist
    ) {
        uint8_t p0 = d0[beg], p1 = d1[beg], pend0 = 0, pend1 = 0;
        int64_t pending = -1, pos = beg, n_fix = 0;
        int phase = 0;
        int64_t w = beg + 1;
        while (w < end) {
            if (pending < 0 && w + 32 <= end) {
                __m256i vp0 = _mm256_set1_epi8((char)p0);
                __m256i vp1 = _mm256_set1_epi8((char)p1);
                while (w + 32 <= end) {
                    __m256i e0 = _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(d0 + w)), vp0);
                    __m256i e1 = _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(d1 + w)), vp1);
                    uint32_t m = (uint32_t)_mm256_movemask_epi8(_mm256_and_si256(e0, e1));
                    if (m == 0xFFFFFFFFU) {
                        if (phase) {
                            _mm256_storeu_si256((__m256i *)(d0 + w), vp1);
                            _mm256_storeu_si256((__m256i *)(d1 + w), vp0);
                            if (l0 != NULL) {
                                for (int k = 0; k < 32; k += 4) {
                                    __m256d a = _mm256_loadu_pd(l0 + w + k);
                                    __m256d b = _mm256_loadu_pd(l1 + w + k);
                                    _mm256_storeu_pd(l0 + w + k, b);
                                    _mm256_storeu_pd(l1 + w + k, a);
                                }
                            }
                        }
                        w += 32;
                    } else {
                        int adv = __builtin_ctz(~m);
                        if (phase && adv > 0) {
                            memset(d0 + w, p1, (size_t)adv);
                            memset(d1 + w, p0, (size_t)adv);
                            if (l0 != NULL) {
                                for (int k = 0; k < adv; k++) {
                                    double tmp = l0[w + k]; l0[w + k] = l1[w + k]; l1[w + k] = tmp;
                                }
                            }
                        }
                        w += adv;
                        break;
                    }
                }
                if (w >= end) break;
            }
            uint8_t x0 = d0[w], x1 = d1[w];
            int c0 = (p0 != x0), c1 = (p1 != x1), match = 0;
            if (c0 && c1) {
                match = (p0 == x1) && (p1 == x0);
                pending = -1;
            } else if (c0 != c1) {
                uint8_t old_v = c0 ? p0 : p1, new_v = c0 ? x0 : x1;
                if (pending == (c0 ? 1 : 0) && w - pos <= dist)
                    match = (pend0 == new_v) && (pend1 == old_v);
                if (match) {
                    pending = -1;
                } else {
                    pending = c0 ? 0 : 1;
                    pos = w;
                    pend0 = old_v;
                    pend1 = new_v;
                }
            } else if (pending >= 0 && w - pos > dist) {
                pending = -1;
            }
            if (match) { phase = !phase; n_fix++; }
            if (phase) {
                d0[w] = x1; d1[w] = x0;
                if (l0 != NULL) { double tmp = l0[w]; l0[w] = l1[w]; l1[w] = tmp; }
            }
            p0 = x0; p1 = x1;
            w++;
        }
        return n_fix;
    }
    #elif HAPLA_NEON
    static int64_t hapla_phase_correct_pair_neon(
        uint8_t *HAPLA_RESTRICT d0, uint8_t *HAPLA_RESTRICT d1,
        double *HAPLA_RESTRICT l0, double *HAPLA_RESTRICT l1,
        int64_t beg, int64_t end, int64_t dist
    ) {
        uint8_t p0 = d0[beg], p1 = d1[beg], pend0 = 0, pend1 = 0;
        int64_t pending = -1, pos = beg, n_fix = 0;
        int phase = 0;
        int64_t w = beg + 1;
        while (w < end) {
            if (pending < 0 && w + 16 <= end) {
                uint8x16_t vp0 = vdupq_n_u8(p0);
                uint8x16_t vp1 = vdupq_n_u8(p1);
                while (w + 16 <= end) {
                    uint8x16_t eq = vandq_u8(
                        vceqq_u8(vld1q_u8(d0 + w), vp0),
                        vceqq_u8(vld1q_u8(d1 + w), vp1));
                    uint8x8_t nib = vshrn_n_u16(vreinterpretq_u16_u8(eq), 4);
                    uint64_t m = vget_lane_u64(vreinterpret_u64_u8(nib), 0);
                    if (m == ~0ULL) {
                        if (phase) {
                            vst1q_u8(d0 + w, vp1);
                            vst1q_u8(d1 + w, vp0);
                            if (l0 != NULL) {
                                for (int k = 0; k < 16; k += 2) {
                                    float64x2_t a = vld1q_f64(l0 + w + k);
                                    float64x2_t b = vld1q_f64(l1 + w + k);
                                    vst1q_f64(l0 + w + k, b);
                                    vst1q_f64(l1 + w + k, a);
                                }
                            }
                        }
                        w += 16;
                    } else {
                        int adv = __builtin_ctzll(~m) >> 2;
                        if (phase && adv > 0) {
                            memset(d0 + w, p1, (size_t)adv);
                            memset(d1 + w, p0, (size_t)adv);
                            if (l0 != NULL) {
                                for (int k = 0; k < adv; k++) {
                                    double tmp = l0[w + k]; l0[w + k] = l1[w + k]; l1[w + k] = tmp;
                                }
                            }
                        }
                        w += adv;
                        break;
                    }
                }
                if (w >= end) break;
            }
            uint8_t x0 = d0[w], x1 = d1[w];
            int c0 = (p0 != x0), c1 = (p1 != x1), match = 0;
            if (c0 && c1) {
                match = (p0 == x1) && (p1 == x0);
                pending = -1;
            } else if (c0 != c1) {
                uint8_t old_v = c0 ? p0 : p1, new_v = c0 ? x0 : x1;
                if (pending == (c0 ? 1 : 0) && w - pos <= dist)
                    match = (pend0 == new_v) && (pend1 == old_v);
                if (match) {
                    pending = -1;
                } else {
                    pending = c0 ? 0 : 1;
                    pos = w;
                    pend0 = old_v;
                    pend1 = new_v;
                }
            } else if (pending >= 0 && w - pos > dist) {
                pending = -1;
            }
            if (match) { phase = !phase; n_fix++; }
            if (phase) {
                d0[w] = x1; d1[w] = x0;
                if (l0 != NULL) { double tmp = l0[w]; l0[w] = l1[w]; l1[w] = tmp; }
            }
            p0 = x0; p1 = x1;
            w++;
        }
        return n_fix;
    }
    #endif

    static inline int64_t hapla_phase_correct_pair(
        uint8_t *HAPLA_RESTRICT d0, uint8_t *HAPLA_RESTRICT d1,
        double *HAPLA_RESTRICT l0, double *HAPLA_RESTRICT l1,
        int64_t beg, int64_t end, int64_t dist
    ) {
        #if HAPLA_AVX2_FMA
        if (end - beg >= 64 && hapla_has_avx2_fma())
            return hapla_phase_correct_pair_avx2(d0, d1, l0, l1, beg, end, dist);
        #elif HAPLA_NEON
        if (end - beg >= 32)
            return hapla_phase_correct_pair_neon(d0, d1, l0, l1, beg, end, dist);
        #endif
        uint8_t p0 = d0[beg], p1 = d1[beg], pend0 = 0, pend1 = 0;
        int64_t pending = -1, pos = beg, n_fix = 0;
        int phase = 0;
        for (int64_t w = beg + 1; w < end; w++) {
            uint8_t x0 = d0[w], x1 = d1[w];
            int c0 = (p0 != x0), c1 = (p1 != x1), match = 0;
            if (c0 && c1) {
                match = (p0 == x1) && (p1 == x0);
                pending = -1;
            } else if (c0 != c1) {
                uint8_t old_v = c0 ? p0 : p1, new_v = c0 ? x0 : x1;
                if (pending == (c0 ? 1 : 0) && w - pos <= dist)
                    match = (pend0 == new_v) && (pend1 == old_v);
                if (match) {
                    pending = -1;
                } else {
                    pending = c0 ? 0 : 1;
                    pos = w;
                    pend0 = old_v;
                    pend1 = new_v;
                }
            } else if (pending >= 0 && w - pos > dist) {
                pending = -1;
            }
            if (match) { phase = !phase; n_fix++; }
            if (phase) {
                d0[w] = x1; d1[w] = x0;
                if (l0 != NULL) { double tmp = l0[w]; l0[w] = l1[w]; l1[w] = tmp; }
            }
            p0 = x0; p1 = x1;
        }
        return n_fix;
    }

    // Accumulate run autocovariances for one haplotype in [beg, beg + W)
    static inline int64_t hapla_tau_hap(
        const uint8_t *HAPLA_RESTRICT z,
        const uint8_t *HAPLA_RESTRICT d,
        const uint8_t *HAPLA_RESTRICT use,
        const int64_t *HAPLA_RESTRICT c,
        const double *HAPLA_RESTRICT table,
        int64_t beg,
        int64_t W,
        int64_t K,
        int64_t L,
        double *HAPLA_RESTRICT x_buf,
        double *HAPLA_RESTRICT fft_re,
        double *HAPLA_RESTRICT fft_im,
        const double *HAPLA_RESTRICT tw_re,
        const double *HAPLA_RESTRICT tw_im,
        int64_t tw_n,
        double *HAPLA_RESTRICT num_h,
        double *HAPLA_RESTRICT den_h
    ) {
        int64_t min_len = 3 * L;
        int64_t runs = 0;
        int64_t s = 0;
        double tot[256];
        while (s < W) {
            uint8_t a = d[beg + s];
            int64_t e = s + 1;
            while (e < W && d[beg + e] == a) e++;
            if (e - s >= min_len) {
                int64_t n_ok = 0;
                for (int64_t w = s; w < e; w++) {
                    int64_t aw = beg + w;
                    if (use[aw] && z[aw] != 255) n_ok++;
                }
                if (n_ok >= min_len) {
                    if ((int64_t)a >= K) return -1;
                    for (int64_t k = 0; k < K; k++) tot[k] = 0.0;
                    for (int64_t w = s; w < e; w++) {
                        int64_t aw = beg + w;
                        if (w + 4 < e && use[aw + 4] && z[aw + 4] != 255) {
                            int64_t cp = c[aw + 4], zp = (int64_t)z[aw + 4];
                            if (zp < c[aw + 5] - cp)
                                __builtin_prefetch(table + (cp + zp) * K, 0, 3);
                        }
                        if (use[aw] && z[aw] != 255) {
                            int64_t zv = (int64_t)z[aw];
                            if (zv >= c[aw + 1] - c[aw]) return -1;
                            const double *row = table + (c[aw] + zv) * K;
                            for (int64_t k = 0; k < K; k++) tot[k] += row[k];
                        }
                    }
                    int64_t b = (a == 0) ? 1 : 0;
                    double best = tot[b];
                    for (int64_t k = 0; k < K; k++) {
                        if (k != (int64_t)a && tot[k] > best) {
                            best = tot[k];
                            b = k;
                        }
                    }
                    double mean = 0.0;
                    double v_min = 0.0, v_max = 0.0;
                    int64_t t = 0;
                    for (int64_t w = s; w < e; w++) {
                        int64_t aw = beg + w;
                        if (w + 4 < e && use[aw + 4] && z[aw + 4] != 255) {
                            int64_t cp = c[aw + 4], zp = (int64_t)z[aw + 4];
                            if (zp < c[aw + 5] - cp)
                                __builtin_prefetch(table + (cp + zp) * K, 0, 3);
                        }
                        if (use[aw] && z[aw] != 255) {
                            const double *row = table + (c[aw] + (int64_t)z[aw]) * K;
                            double v = row[a] - row[b];
                            if (t == 0) {
                                v_min = v;
                                v_max = v;
                            } else {
                                if (v < v_min) v_min = v;
                                if (v > v_max) v_max = v;
                            }
                            x_buf[t++] = v;
                            mean += v;
                        }
                    }
                    if (v_max > v_min) {
                        mean /= (double)n_ok;
                        for (int64_t i = 0; i < n_ok; i++) x_buf[i] -= mean;
                        hapla_acov_accum(x_buf, n_ok, L, fft_re, fft_im, tw_re, tw_im, tw_n, num_h);
                    }
                    for (int64_t lag = 0; lag <= L; lag++) den_h[lag] += (double)(n_ok - lag);
                    runs++;
                }
            }
            s = e;
        }
        return runs;
    }
    """
    f64 hapla_small_s(f64 a) noexcept nogil
    void hapla_transpose_u8_tile(
        const u8* Z, i64 W, i64 N_cols, i64 w0, i64 w1, i64 h0, i64 h1,
        u8* out, i64 out_row0
    ) noexcept nogil
    f64 hapla_fb_prob_dispatch(
        const f64* S, f64 shift_sum, f64* scale, f64* F, const f64* q,
        f64* G_out, f64* count, u8* D_out, f64* P_out, const u8* act,
        i64 W, i64 K, f64 e, f64 s, const f64* step_e, const f64* step_s
    ) noexcept nogil
    int hapla_fb_lazy_dispatch(
        const f64* S, f64 shift_sum, f64* F, f64* c_post, i64* resc_w,
        f64* resc_inv, const f64* q, f64* G_out, f64* count, u8* D_out,
        f64* P_out, const u8* act, i64 W, i64 K, f64 e, f64 s,
        const f64* step_e, const f64* step_s, f64* ll_out
    ) noexcept nogil
    int hapla_fb_pair_fwd(
        int var_mode, const u8* z0, const u8* z1, const f64* scaled, const i64* c,
        const u8* use, i64 beg, const f64* q, i64 W, i64 K, i64 K_pad,
        const f64* se, const f64* ss,
        f64* F_ckpt0, f64* F_ckpt1, f64* S_ckpt0, f64* S_ckpt1,
        f64* CP_prev0, f64* CP_prev1, f64* RI_ckpt0, f64* RI_ckpt1,
        f64* B0_out, f64* B1_out, f64* ll0_out, f64* ll1_out
    ) noexcept nogil
    int hapla_fb_pair_bwd_chunk(
        int var_mode, const u8* z0, const u8* z1, const f64* scaled, const i64* c,
        const u8* use, i64 beg, const f64* q, i64 c0, i64 c1, i64 K, i64 K_pad,
        const f64* se, const f64* ss, const f64* fc0, const f64* fc1,
        f64 sc0, f64 sc1, f64 cp_prev0, f64 cp_prev1, f64 ri_c0_0, f64 ri_c0_1,
        f64* b0, f64* b1, f64* ca0, f64* ca1, f64* F0_loc, f64* F1_loc,
        f64* G0, f64* G1, f64* c0_out, f64* c1_out, u8* D0, u8* D1, f64* P0, f64* P1
    ) noexcept nogil
    int hapla_fb_pair_decode(
        int var_mode, const u8* z0, const u8* z1, const f64* scaled, const i64* c,
        const u8* use, i64 beg, const f64* q, i64 W, i64 K, i64 K_pad,
        const f64* se, const f64* ss,
        f64* F_ckpt0, f64* F_ckpt1, f64* S_ckpt0, f64* S_ckpt1,
        f64* CP_prev0, f64* CP_prev1, f64* RI_ckpt0, f64* RI_ckpt1,
        f64* F0_loc, f64* F1_loc, u8* D0, u8* D1, f64* P0, f64* P1,
        f64* ll0_out, f64* ll1_out
    ) noexcept nogil
    void hapla_scatter_countP(
        const u8* Z, i64 Z_stride, i64 h0, i64 m, const u8* use, const i64* c,
        const f64* G_buf, i64 G_wstride, i64 K, i64 G_kstride,
        i64 g_w0, i64 w0, i64 w1, f64* countP
    ) noexcept nogil
    i64 hapla_refine_pair_bwd_scatter(
        int var_mode, const u8* Z, i64 W_full, const f64* scaled, const i64* c,
        const u8* use, i64 beg, i64 W, const f64* q, i64 K, i64 K_pad,
        const f64* se, const f64* ss, i64 h0, i64 m, i64 blk_start, i64 n_chk,
        i64 W_CHUNK, i64 G_wstride, i64 nt,
        const f64* F_ckpt, const f64* S_ckpt, const f64* CP_prev, const f64* RI_ckpt,
        f64* B_state, f64* CA_state, f64* F_loc, f64* G_chunk, f64* C_tile,
        const f64* G_fb, u8* pair_ok, const i64* fail_map, f64* countP
    ) noexcept nogil
    int hapla_gather_scaled(
        const u8* z, const f64* scaled, const i64* c, const u8* use,
        i64 beg, i64 W, i64 K, i64 K_pad, f64* S, f64* shift_sum_out, f64* span_out
    ) noexcept nogil
    int hapla_viterbi_pair_dispatch(
        const u8* z0, const u8* z1, const f64* table, const i64* c, const u8* use,
        i64 beg, const f64* q, u8* D0, u8* D1, u8* prev0, u8* prev1,
        i64 W, i64 K, const f64* step_a, const f64* step_ls
    ) noexcept nogil
    int hapla_viterbi_dispatch(
        const f64* E, const u8* z, const f64* table, const i64* c,
        const u8* use, i64 beg, const f64* q, u8* D_out, u8* prev,
        i64 W, i64 K, f64 alpha, const f64* step_a, const f64* step_ls
    ) noexcept nogil
    int hapla_map_fwd_pair_dispatch(
        const u8* z0, const u8* z1, const f64* p, const i64* c, const u8* use,
        const f64* q, const f64* se, const f64* ss, i64 W, i64 K,
        f64* ll0_out, f64* ll1_out
    ) noexcept nogil
    int hapla_map_fwd_batch_dispatch(
        int B, const u8* z, const f64* p, const i64* c, const u8* use,
        const f64* q, const f64* se, const f64* ss, i64 step_stride, i64 W, i64 K,
        f64* ll_out
    ) noexcept nogil
    size_t hapla_fmt_u8_rows(
        const u8* D, i64 r0, i64 r1, i64 W, u8* buf
    ) noexcept nogil
    size_t hapla_fmt_u8_cols(
        const u8* row, i64 w0, i64 w1, i64 W, u8* buf
    ) noexcept nogil
    int hapla_fmt_f64_val(f64 x, u8* buf, size_t* pos) noexcept nogil
    int hapla_fmt_f64_rows(
        const f64* P, i64 r0, i64 r1, i64 W, u8* buf, size_t* out_len
    ) noexcept nogil
    int hapla_fmt_f64_cols(
        const f64* row, i64 w0, i64 w1, i64 W, u8* buf, size_t* out_len
    ) noexcept nogil
    i64 hapla_tau_hap(
        const u8* z, const u8* d, const u8* use, const i64* c, const f64* table,
        i64 beg, i64 W, i64 K, i64 L,
        f64* x_buf, f64* fft_re, f64* fft_im, const f64* tw_re, const f64* tw_im,
        i64 tw_n, f64* num_h, f64* den_h
    ) noexcept nogil
    i64 hapla_phase_correct_pair(
        u8* d0, u8* d1, f64* l0, f64* l1, i64 beg, i64 end, i64 dist
    ) noexcept nogil


hapla_simd_caps()


### Add log probabilities, including exact zeros
cdef inline f64 _add(f64 a, f64 b) noexcept nogil:
    if a == -INFINITY:
        return b
    if b == -INFINITY:
        return a
    if a < b:
        a, b = b, a
    return a + log1p(exp(b - a))


### Sum log probabilities after subtracting their maximum
cdef f64 _sum(const f64* x, Py_ssize_t K) noexcept nogil:
    cdef:
        Py_ssize_t k
        f64 m = x[0], s = 0
    for k in range(1, K):
        m = max(m, x[k])
    if m == -INFINITY:
        return m
    for k in range(K):
        s += exp(x[k] - m)
    return m + log(s)


### Transpose a batch of haplotypes Z[:, beg:end].T into preallocated output
def transposeBatch(const u8[:, ::1] Z, Py_ssize_t beg, Py_ssize_t end, u8[:, ::1] out):
    cdef:
        Py_ssize_t W = Z.shape[0], N = Z.shape[1], M = end - beg
        Py_ssize_t n_h, n_w, n_tiles, idx, hb, wb, h0, h1, w0, w1
    if not 0 <= beg < end <= N or out.shape[0] != M or out.shape[1] != W:
        raise ValueError("Invalid batch transpose dimensions")
    n_h = (M + 15) // 16
    n_w = (W + 511) // 512
    n_tiles = n_h * n_w
    for idx in prange(
        n_tiles, nogil=True, schedule="static", use_threads_if=M * W >= 65536 and n_tiles > 1
    ):
        hb = idx // n_w
        wb = idx - hb * n_w
        h0 = beg + hb * 16
        h1 = end if h0 + 16 > end else h0 + 16
        w0 = wb * 512
        w1 = W if w0 + 512 > W else w0 + 512
        hapla_transpose_u8_tile(&Z[0, 0], W, N, w0, w1, h0, h1, &out[0, 0], hb * 16)


cdef inline void _transposeSubsetTile(
    const u8* Z,
    Py_ssize_t N,
    const i64* cols,
    u8* out,
    Py_ssize_t W,
    Py_ssize_t beg,
    Py_ssize_t r0,
    Py_ssize_t r1,
    Py_ssize_t w0,
    Py_ssize_t w1,
) noexcept nogil:
    cdef:
        u8[16][32] tile
        Py_ssize_t w_cur = w0, nw, dw, dr
        const u8* src
    while w_cur < w1:
        nw = 32 if w_cur + 32 <= w1 else (w1 - w_cur)
        for dw in range(nw):
            src = Z + (beg + w_cur + dw) * N
            for dr in range(r1 - r0):
                tile[dr][dw] = src[cols[r0 + dr]]
        for dr in range(r1 - r0):
            for dw in range(nw):
                out[(r0 + dr) * W + w_cur + dw] = tile[dr][dw]
        w_cur += nw


### Transpose selected columns Z[beg:end, cols].T into preallocated output in parallel
def transposeSubset(
    const u8[:, ::1] Z,
    const i64[::1] cols,
    u8[:, ::1] out,
    Py_ssize_t beg = 0,
    Py_ssize_t end = -1,
):
    cdef:
        Py_ssize_t W_full = Z.shape[0], N = Z.shape[1], M = cols.shape[0], W
        Py_ssize_t n_h, n_w, n_tiles, idx, hb, wb, r0, r1, w0, w1, r
        int bad = 0
    if end == -1:
        end = W_full
    W = end - beg
    if not 0 <= beg <= end <= W_full or out.shape[0] != M or out.shape[1] != W:
        raise ValueError("Invalid subset transpose dimensions")
    if M == 0 or W == 0:
        return
    with nogil:
        for r in range(M):
            if cols[r] < 0 or cols[r] >= N:
                bad = 1
                break
    if bad:
        raise ValueError("Subset column index out of bounds")
    n_h = (M + 15) // 16
    n_w = (W + 511) // 512
    n_tiles = n_h * n_w
    for idx in prange(
        n_tiles, nogil=True, schedule="static", use_threads_if=M * W >= 65536 and n_tiles > 1
    ):
        hb = idx // n_w
        wb = idx - hb * n_w
        r0 = hb * 16
        r1 = M if r0 + 16 > M else r0 + 16
        w0 = wb * 512
        w1 = W if w0 + 512 > W else w0 + 512
        _transposeSubsetTile(&Z[0, 0], N, &cols[0], &out[0, 0], W, beg, r0, r1, w0, w1)


### Gather selected columns Z[:, cols] into contiguous (W, M) output in parallel
def gatherCols(const u8[:, ::1] Z, const i64[::1] cols, u8[:, ::1] out):
    cdef:
        Py_ssize_t W = Z.shape[0], N = Z.shape[1], M = cols.shape[0], w, j
        const u8* src
        u8* dst
        int bad = 0
    if out.shape[0] != W or out.shape[1] != M:
        raise ValueError("Invalid column gather dimensions")
    if W == 0 or M == 0:
        return
    with nogil:
        for j in range(M):
            if cols[j] < 0 or cols[j] >= N:
                bad = 1
                break
    if bad:
        raise ValueError("Subset column index out of bounds")
    for w in prange(W, nogil=True, schedule="static", use_threads_if=W * M >= 65536 and W > 1):
        src = &Z[w, 0]
        dst = &out[w, 0]
        for j in range(M):
            dst[j] = src[cols[j]]


### Validate zero-based nondecreasing cluster offset table
cdef bint _offsetsValid(const i64[::1] c) noexcept nogil:
    cdef Py_ssize_t W = c.shape[0] - 1, w
    if W < 1 or c[0] != 0:
        return False
    for w in range(W):
        if c[w + 1] < c[w]:
            return False
    return True


cdef inline int _normalizePWin(f64* P, Py_ssize_t a0, Py_ssize_t a1, Py_ssize_t K) noexcept nogil:
    cdef:
        f64[256] tot_a
        f64[256] inv_a
        u8[256] neg_a
        Py_ssize_t a, k, off
        f64 v
        int bad = 0
    for k in range(K):
        tot_a[k] = 0.0
        neg_a[k] = 0
    for a in range(a0, a1):
        off = a * K
        for k in range(K):
            v = P[off + k]
            if not isfinite(v) or v < 0.0:
                neg_a[k] = 1
            tot_a[k] += v
    for k in range(K):
        if neg_a[k] or not isfinite(tot_a[k]) or fabs(tot_a[k] - 1.0) > 1e-5:
            bad = 1
            inv_a[k] = 0.0
        else:
            inv_a[k] = 1.0 / tot_a[k]
    for a in range(a0, a1):
        off = a * K
        for k in range(K):
            if inv_a[k] != 0.0:
                P[off + k] *= inv_a[k]
    return bad


### Normalize file frequencies after checking each ancestral simplex
def normalizeP(f64[:, ::1] P, const i64[::1] c):
    cdef:
        Py_ssize_t W = c.shape[0] - 1, K = P.shape[1], w, k, a
        f64 total, inv
        int bad = 0, neg
    if not _offsetsValid(c) or c[W] != P.shape[0] or K < 1:
        raise ValueError("Invalid frequency dimensions")
    if K <= 256:
        for w in prange(W, nogil=True, schedule="static"):
            if c[w + 1] > c[w]:
                bad |= _normalizePWin(&P[0, 0], c[w], c[w + 1], K)
    else:
        for w in prange(W, nogil=True, schedule="static"):
            if c[w + 1] > c[w]:
                for k in range(K):
                    total = 0
                    neg = 0
                    for a in range(c[w], c[w + 1]):
                        if not isfinite(P[a, k]) or P[a, k] < 0:
                            neg = 1
                        total = total + P[a, k]
                    if neg or not isfinite(total) or fabs(total - 1) > 1e-5:
                        bad |= 1
                    else:
                        inv = 1.0 / total
                        for a in range(c[w], c[w + 1]):
                            P[a, k] *= inv
    if bad:
        raise ValueError("P must sum to one within each window and ancestry")


### Precompute each cluster's log emission once, including stable soft mixtures
cdef int _table(
    const f64* p,
    const f32* likes,
    f64* out,
    Py_ssize_t C,
    Py_ssize_t K,
) noexcept nogil:
    cdef:
        Py_ssize_t a, b, k
        f64[255] weights
        f64 m = 0, total = 0, value, largest, term, sub
    for a in range(C):
        if likes != NULL:
            m = -INFINITY
            for b in range(C):
                value = likes[a * C + b]
                if value != value or value == INFINITY:
                    return 1
                m = max(m, value)
            if m == -INFINITY:
                return 1
            total = 0
            for b in range(C):
                weights[b] = exp(likes[a * C + b] - m)
                total += weights[b]
        for k in range(K):
            if likes == NULL:
                value = p[a * K + k]
            else:
                value = 0
                for b in range(C):
                    value += weights[b] * p[b * K + k]
                value /= total
            if likes != NULL and value < 1e-200:
                largest = -INFINITY
                for b in range(C):
                    if p[b * K + k] > 0:
                        term = likes[a * C + b] - m + log(p[b * K + k])
                        largest = max(largest, term)
                sub = 0
                if largest != -INFINITY:
                    for b in range(C):
                        if p[b * K + k] > 0:
                            sub += exp(likes[a * C + b] - m + log(p[b * K + k]) - largest)
                out[a * K + k] = largest + log(sub) - log(total) if sub > 0 else -INFINITY
            else:
                out[a * K + k] = log(value) if value > 0 else -INFINITY
    return 0


### Build cluster emission tables in parallel across windows
def emissionTable(
    const f64[::1] P,
    const i64[::1] c,
    Py_ssize_t K,
    const f32[::1] likes = None,
    f64[::1] out = None,
    f64 ew = 1.0,
):
    cdef:
        Py_ssize_t W = c.shape[0] - 1, w, i, n0, n1
        int bad = 0
    if W < 1 or not 1 <= K <= 255 or c[0] != 0 or c[W] * K != P.shape[0]:
        raise ValueError("Invalid emission table dimensions")
    counts = np.diff(c)
    if np.any((counts < 0) | (counts > 255)):
        raise ValueError("Emission tables require 0..255 clusters per window")
    cdef i64[::1] x = None
    if likes is not None:
        x = np.r_[0, np.cumsum(counts * counts, dtype=np.int64)]
        if likes.shape[0] != x[W]:
            raise ValueError("Median likelihood payload does not match the windows")
    cdef f64[::1] table
    if out is not None:
        if out.shape[0] != P.shape[0]:
            raise ValueError("Invalid emission table output buffer dimensions")
        table = out
    else:
        table = np.empty(P.shape[0])
    for w in prange(W, nogil=True, schedule="static"):
        if c[w + 1] > c[w]:
            n0 = c[w] * K
            n1 = c[w + 1] * K
            if likes is None:
                bad |= _table(&P[n0], NULL, &table[n0], c[w + 1] - c[w], K)
            else:
                bad |= _table(&P[n0], &likes[x[w]], &table[n0], c[w + 1] - c[w], K)
            if ew != 1.0:
                for i in range(n0, n1):
                    table[i] *= ew
    if bad:
        raise ValueError("Each median likelihood row must have finite support and no NaN/+inf")
    return np.asarray(table)


### Scale an array in-place in parallel
def scaleValues(f64[::1] x, f64 factor):
    cdef Py_ssize_t n = x.shape[0], i
    if factor == 1.0 or n == 0:
        return
    for i in prange(n, nogil=True, schedule="static", use_threads_if=n >= 32768):
        x[i] *= factor


### Cache scaled rows with at least two eligible haplotypes per cluster on average
def scaleTable(
    const f64[::1] table,
    const i64[::1] c,
    Q,
    f64[:, ::1] out = None,
    const f64[::1] P = None,
):
    cdef Py_ssize_t K = Q.shape[1], W = c.shape[0] - 1, n
    if not 1 <= K <= 255 or not _offsetsValid(c) or table.shape[0] != c[W] * K:
        raise ValueError("Invalid scaled emission table dimensions")
    n = np.count_nonzero(np.all(Q > 0, axis=1))
    if not table.shape[0] or table.shape[0] >= W * K * n:
        return None
    if P is not None and P.shape[0] != table.shape[0]:
        raise ValueError("Invalid frequency buffer dimensions for scaleTable")
    cdef:
        Py_ssize_t M = table.shape[0] // K, K_pad = (K + 3) & ~3, a, k
        f64 m, lo, value, inv
        bint bad
        f64[:, ::1] buf
    if out is not None:
        if out.shape[0] != M or out.shape[1] != K_pad + 2:
            raise ValueError("Invalid scaled emission output buffer dimensions")
        buf = out
    else:
        buf = np.empty((M, K_pad + 2))
    if P is not None:
        for a in prange(M, nogil=True, schedule="static"):
            m, lo, bad = 0.0, INFINITY, False
            for k in range(K):
                value = P[a * K + k]
                if not isfinite(value) or value < 0.0:
                    bad = True
                else:
                    if value > m:
                        m = value
                    if value > 0.0 and value < lo:
                        lo = value
            if not bad and m > 0.0:
                if m >= 1e-300:
                    inv = 1.0 / m
                    for k in range(K):
                        buf[a, k] = P[a * K + k] * inv
                else:
                    for k in range(K):
                        buf[a, k] = P[a * K + k] / m
                for k in range(K, K_pad):
                    buf[a, k] = 0.0
                buf[a, K_pad] = log(m)
                buf[a, K_pad + 1] = log(m) - log(lo)
            else:
                for k in range(K_pad):
                    buf[a, k] = 0.0
                buf[a, K_pad] = INFINITY if bad else -INFINITY
                buf[a, K_pad + 1] = -INFINITY
        return np.asarray(buf)
    for a in prange(M, nogil=True, schedule="static"):
        m, lo, bad = -INFINITY, INFINITY, False
        for k in range(K):
            value = table[a * K + k]
            bad = bad or value != value or value == INFINITY
            m = max(m, value)
            if value != -INFINITY:
                lo = min(lo, value)
        for k in range(K):
            buf[a, k] = exp(table[a * K + k] - m) if not bad and m != -INFINITY else 0
        for k in range(K, K_pad):
            buf[a, k] = 0.0
        buf[a, K_pad] = INFINITY if bad else m
        buf[a, K_pad + 1] = m - lo
    return np.asarray(buf)


### Gather window emissions and leave missing or excluded assignments neutral
def emissions(
    const u8[:, ::1] Z,
    const f64[::1] table,
    const i64[::1] c,
    const u8[::1] use,
    Py_ssize_t K,
    Py_ssize_t beg,
    Py_ssize_t end,
):
    cdef:
        Py_ssize_t N = Z.shape[0], W = Z.shape[1], i, w, k, off, z
        int bad = 0
    if not 0 <= beg < end <= W or not 1 <= K <= 255:
        raise ValueError("Invalid HMM window bounds")
    if (
        c.shape[0] != W + 1
        or use.shape[0] != W
        or not _offsetsValid(c)
        or table.shape[0] != c[W] * K
    ):
        raise ValueError("Emission metadata dimensions differ")
    cdef f64[:, :, ::1] E = np.empty((N, end - beg, K))
    for i in prange(N, nogil=True, schedule="static"):
        for w in range(beg, end):
            z = Z[i, w]
            if use[w] and z != 255:
                if z >= c[w + 1] - c[w]:
                    bad |= 1
                    continue
                off = (c[w] + z) * K
                for k in range(K):
                    E[i, w - beg, k] = table[off + k]
            else:
                for k in range(K):
                    E[i, w - beg, k] = 0
    if bad:
        raise ValueError("Observed cluster assignment outside window range")
    return np.asarray(E)


### Check priors and transition rate once before entering unchecked recursions
def _checkQA(Q, Py_ssize_t n_rows, Py_ssize_t K, alpha):
    Q = np.asarray(Q, dtype=np.float64)
    if Q.shape != (n_rows, K) or not np.all(np.isfinite(Q)) or np.any(Q < 0):
        raise ValueError("Invalid HMM ancestry proportions")
    sums = Q.sum(axis=1)
    if not np.allclose(sums, 1, atol=1e-5, rtol=0):
        raise ValueError("HMM ancestry proportions must sum to one")
    arr = np.atleast_1d(np.asarray(alpha, dtype=np.float64))
    if arr.ndim != 1 or len(arr) != 1 or not isfinite(arr[0]) or arr[0] <= 0:
        raise ValueError("HMM alpha must be a single finite positive value")
    return np.ascontiguousarray(Q / sums[:, None]), float(arr[0])


### Check dense emissions, priors, and transition rate once before unchecked recursions
def _arguments(E, Q, alpha):
    if E.ndim != 3 or min(E.shape) < 1 or E.shape[2] > 255:
        raise ValueError("HMM emissions require positive dimensions and 1..255 ancestries")
    return _checkQA(Q, E.shape[0], E.shape[2], alpha)


### Precompute distance-scaled probability step tables (W,)
def _stepProb(dist, f64 alpha, Py_ssize_t W):
    if dist is None:
        return None, None, None, False, alpha
    d = np.ascontiguousarray(dist, dtype=np.float64)
    if d.shape != (W,) or not np.isfinite(d).all() or np.any(d < 0):
        raise ValueError("Genetic distances must be finite, nonnegative, and match the windows")
    with np.errstate(over="ignore"):
        a = d * alpha
        if not np.isfinite(a).all():
            raise ValueError("Time times genetic distance must be finite")
        step_e = np.ascontiguousarray(np.exp(-a))
        step_s = np.ascontiguousarray(-np.expm1(-a))
        a1 = a[1:]
        has_zero = bool(np.any(a1 == 0)) if W > 1 else False
        pos = a1[a1 > 0]
        amin = float(pos.min()) if len(pos) else 1.0
        return d, step_e, step_s, has_zero, amin


### Precompute distance-scaled log-transition tables (W,) for Viterbi
def _stepLog(dist, f64 alpha, Py_ssize_t W):
    if dist is None:
        return None, None
    d = np.asarray(dist, dtype=np.float64)
    if d.shape != (W,) or not np.isfinite(d).all() or np.any(d < 0):
        raise ValueError("Genetic distances must be finite, nonnegative, and match the windows")
    with np.errstate(over="ignore", divide="ignore"):
        step_a = np.ascontiguousarray(d * alpha)
        if not np.isfinite(step_a).all():
            raise ValueError("Time times genetic distance must be finite")
        step_ls = np.ascontiguousarray(np.log(-np.expm1(-step_a)))
        return step_a, step_ls


### Decide whether probability-space recursion needs logarithmic fallback
cdef inline int _needsLog(f64 lsq, f64 span, bint has_zero) noexcept nogil:
    if has_zero:
        return (lsq - span) < -300.0

    # When s_min * q_min >= exp(-210), worst-case S underflow error is < 1e-33 << eps
    return lsq < -210.0 and (lsq - span) < -300.0


### Collect active states with positive priors and their minimum probability
cdef inline Py_ssize_t _activeStates(
    const f64* q,
    Py_ssize_t K,
    u8* act,
    f64* q_act,
    f64* qm_out,
) noexcept nogil:
    cdef:
        Py_ssize_t k, Ka = 0
        f64 qm = 1.0
    for k in range(K):
        if q[k] > 0:
            act[Ka] = <u8>k
            q_act[Ka] = q[k]
            qm = min(qm, q[k])
            Ka += 1
    qm_out[0] = qm
    return Ka


### Validate one log-emission row and write shifted probabilities for active states
cdef inline int _scaleRow(
    const f64* row,
    f64* sw,
    const u8* act,
    Py_ssize_t K,
    Py_ssize_t Ka,
    f64* shift_sum,
    f64* span,
) noexcept nogil:
    cdef:
        Py_ssize_t k, j
        f64 m = -INFINITY, lo = INFINITY, value
    if Ka == K:
        for k in range(K):
            value = row[k]
            if value != value or value == INFINITY:
                return -1
            m = max(m, value)
            if value != -INFINITY:
                lo = min(lo, value)
        if m == -INFINITY:
            return -1
        shift_sum[0] += m
        span[0] = max(span[0], m - lo)
        for k in range(K):
            sw[k] = exp(row[k] - m)
    else:
        for k in range(K):
            value = row[k]
            if value != value or value == INFINITY:
                return -1
        for j in range(Ka):
            value = row[act[j]]
            m = max(m, value)
            if value != -INFINITY:
                lo = min(lo, value)
        if m == -INFINITY:
            return -1
        shift_sum[0] += m
        span[0] = max(span[0], m - lo)
        for j in range(Ka):
            sw[j] = exp(row[act[j]] - m)
    return 0


### Rescale dense emissions once per haplotype, compacting zero-prior states
cdef int _prepare(
    const f64* E,
    f64* S,
    f64* shift_sum_out,
    f64* lsq_out,
    const f64* q,
    u8* act,
    f64* q_act,
    Py_ssize_t* ka_out,
    Py_ssize_t W,
    Py_ssize_t K,
    f64 lamin,
    bint has_zero,
) noexcept nogil:
    cdef:
        Py_ssize_t w, k, j, Ka
        f64 value, span = 0, qm = 1, shift_sum = 0, lsq
        const f64* ew
    Ka = _activeStates(q, K, act, q_act, &qm)
    ka_out[0] = Ka
    if Ka == 0:
        return -1
    lsq = log(qm) + lamin
    lsq_out[0] = lsq
    if Ka == 1:
        j = act[0]
        for w in range(W):
            ew = E + w * K
            for k in range(K):
                value = ew[k]
                if value != value or value == INFINITY:
                    return -1
            value = ew[j]
            if value == -INFINITY:
                return -1
            shift_sum += value
        shift_sum_out[0] = shift_sum
        return 0
    for w in range(W):
        if _scaleRow(E + w * K, S + w * Ka, act, K, Ka, &shift_sum, &span) < 0:
            return -1
    shift_sum_out[0] = shift_sum
    return _needsLog(lsq, span, has_zero)


### Gather scaled values directly from scaleTable or log emission table without an E cube
cdef int _prepareFromTables(
    const f64* E,
    f64* S,
    f64* shift_sum_out,
    f64* lsq_out,
    const f64* q,
    u8* act,
    f64* q_act,
    Py_ssize_t* ka_out,
    const u8* z,
    const f64* scaled,
    const f64* table,
    const i64* c,
    const u8* use,
    Py_ssize_t beg,
    Py_ssize_t W,
    Py_ssize_t K,
    f64 lamin,
    bint has_zero,
) noexcept nogil:
    cdef:
        Py_ssize_t w, k, j, a, Ka
        f64 qm = 1, span = 0, value, shift_sum = 0, lsq
        const f64* row
        f64* sw
    Ka = _activeStates(q, K, act, q_act, &qm)
    ka_out[0] = Ka
    if Ka == 0:
        return -1
    lsq = log(qm) + lamin
    lsq_out[0] = lsq
    cdef Py_ssize_t K_pad = (K + 3) & ~3
    if Ka == K and scaled != NULL:
        if hapla_gather_scaled(z, scaled, c, use, beg, W, K, K_pad, S, &shift_sum, &span) < 0:
            return -1
        shift_sum_out[0] = shift_sum
        return _needsLog(lsq, span, has_zero)
    if E != NULL:
        return _prepare(E, S, shift_sum_out, lsq_out, q, act, q_act, ka_out, W, K, lamin, has_zero)
    if Ka == 1:
        j = act[0]
        for w in range(W):
            a = beg + w
            if use[a] and z[a] != 255:
                if z[a] >= c[a + 1] - c[a]:
                    return -1
                row = table + (c[a] + z[a]) * K
                for k in range(K):
                    value = row[k]
                    if value != value or value == INFINITY:
                        return -1
                value = row[j]
                if value == -INFINITY:
                    return -1
                shift_sum += value
        shift_sum_out[0] = shift_sum
        return 0
    for w in range(W):
        a = beg + w
        sw = S + w * Ka
        if use[a] and z[a] != 255:
            if z[a] >= c[a + 1] - c[a]:
                return -1
            if _scaleRow(
                table + (c[a] + z[a]) * K, sw, act, K, Ka, &shift_sum, &span
            ) < 0:
                return -1
        else:
            for j in range(Ka):
                sw[j] = 1.0
    shift_sum_out[0] = shift_sum
    return _needsLog(lsq, span, has_zero)


### Materialize one haplotype's log emissions into scratch for rare log fallback
cdef void _fillLogRow(
    const u8* z,
    const f64* table,
    const i64* c,
    const u8* use,
    Py_ssize_t beg,
    Py_ssize_t W,
    Py_ssize_t K,
    f64* out,
) noexcept nogil:
    cdef:
        Py_ssize_t w, k, a
        const f64* row
        f64* dst
    for w in range(W):
        a = beg + w
        dst = out + w * K
        if use[a] and z[a] != 255:
            row = table + (c[a] + z[a]) * K
            for k in range(K):
                dst[k] = row[k]
        else:
            for k in range(K):
                dst[k] = 0.0


### Logarithmic fallback for extreme emission spans or zero-distance coldspots, O(W K)
cdef f64 _fbLog(
    const f64* E,
    f64* shift,
    f64* F,
    f64* work,
    const f64* q,
    f64* G,
    f64* count,
    Py_ssize_t W,
    Py_ssize_t K,
    f64 alpha,
    const f64* dist,
) noexcept nogil:
    cdef:
        Py_ssize_t w, k
        f64 a_w = alpha, ls = log(-expm1(-alpha)), norm, total = 0, ll = 0, value
        f64* beta = work
        f64* v = work + K
        f64* lq = work + 2 * K
        f64* row
        f64* prev = F
    for k in range(K):
        lq[k] = log(q[k]) if q[k] > 0 else -INFINITY
    for w in range(W):
        row = F + ((w & 1) if G == NULL else w) * K
        if dist != NULL and w:
            a_w = alpha * dist[w]
            ls = log(-expm1(-a_w)) if a_w > 0.0 else -INFINITY
        for k in range(K):
            value = lq[k] if w == 0 else _add(-a_w + prev[k], ls + lq[k])
            row[k] = E[w * K + k] + value
        norm = _sum(row, K)
        if norm == -INFINITY:
            return norm
        ll += norm
        shift[w] = norm
        for k in range(K):
            row[k] -= norm
        prev = row
    if G == NULL:
        return ll
    for k in range(K):
        beta[k] = 0
    for w in range(W - 1, -1, -1):
        for k in range(K):
            v[k] = F[w * K + k] + beta[k]
        norm = _sum(v, K)
        for k in range(K):
            value = exp(v[k] - norm)
            G[w * K + k] = value
            if count != NULL and w == 0:
                count[k] += value
        if w:
            if dist != NULL:
                a_w = alpha * dist[w]
                ls = log(-expm1(-a_w)) if a_w > 0.0 else -INFINITY
            if count != NULL:
                # Reuse the forward scale and posterior normalizer for reset counts
                norm += shift[w]
                for k in range(K):
                    count[k] += exp(ls + lq[k] + E[w * K + k] + beta[k] - norm)
            for k in range(K):
                v[k] = lq[k] + E[w * K + k] + beta[k]
            total = _sum(v, K)
            for k in range(K):
                beta[k] = _add(-a_w + E[w * K + k] + beta[k], ls + total)
            norm = _sum(beta, K)
            for k in range(K):
                beta[k] -= norm
    return ll


### Exact closed-form evaluation when a haplotype has only one positive ancestry prior
cdef inline void _oneState(
    f64 shift_sum,
    Py_ssize_t k0,
    Py_ssize_t W,
    Py_ssize_t K,
    f64 exp_s,
    const f64* step_s,
    f64* G_out,
    f64* count_out,
    u8* D_out,
    f64* P_out,
    f64* ll_out,
) noexcept nogil:
    cdef:
        Py_ssize_t w
        f64 s_sum = 0.0
    if ll_out != NULL:
        ll_out[0] = shift_sum
    if D_out != NULL:
        memset(D_out, <int>k0, <size_t>W)
        if P_out != NULL:
            for w in range(W):
                P_out[w] = 1.0
    elif G_out != NULL:
        memset(G_out, 0, <size_t>(W * K) * sizeof(f64))
        for w in range(W):
            G_out[w * K + k0] = 1.0
    if count_out != NULL:
        if step_s != NULL:
            for w in range(1, W):
                s_sum += step_s[w]
            count_out[k0] += 1.0 + s_sum
        else:
            count_out[k0] += 1.0 + (W - 1) * exp_s


### Scatter compacted active-state posteriors/counts back to full K width
cdef inline void _scatterCompact(
    const f64* G_act,
    f64* G_full,
    const f64* c_act,
    f64* c_full,
    const u8* act,
    Py_ssize_t W,
    Py_ssize_t K,
    Py_ssize_t Ka,
) noexcept nogil:
    cdef Py_ssize_t w, j
    if G_full != NULL:
        memset(G_full, 0, <size_t>(W * K) * sizeof(f64))
        for w in range(W):
            for j in range(Ka):
                G_full[w * K + act[j]] = G_act[w * Ka + j]
    if c_full != NULL:
        for j in range(Ka):
            c_full[act[j]] += c_act[j]


### Decode per-window MAP states and optional posteriors from one gamma buffer
cdef inline void _argmaxDecode(
    const f64* g, u8* D_out, f64* P_out, Py_ssize_t W, Py_ssize_t K
) noexcept nogil:
    cdef:
        Py_ssize_t w, k, dst
        f64 best, value
    for w in range(W):
        dst = 0
        best = g[w * K]
        for k in range(1, K):
            value = g[w * K + k]
            if value > best:
                best = value
                dst = k
        D_out[w] = <u8>dst
        if P_out != NULL:
            P_out[w] = best


### Compute per-thread F scratch length covering both checkpointed AVX2 lazy FB and full fallback
cdef inline Py_ssize_t _lazyFSize(Py_ssize_t W, Py_ssize_t K) noexcept nogil:
    cdef:
        Py_ssize_t K_pad = (K + 3) & ~3
        Py_ssize_t w_loc = 512 if W > 512 else W
        Py_ssize_t n_chk = (W + 511) // 512 if W > 512 else 0
        Py_ssize_t ckpt = (w_loc + n_chk) * K_pad + n_chk
        Py_ssize_t full = W * K
    return ckpt if ckpt > full else full


### Run single-rate forward/backward for one haplotype in either probability or log space
cdef int _runHaplotype(
    const f64* E_row,
    const u8* z_row,
    const f64* scaled,
    const f64* table,
    const i64* c,
    const u8* use,
    Py_ssize_t beg,
    const f64* q_row,
    Py_ssize_t W,
    Py_ssize_t K,
    f64 rate,
    f64 exp_e,
    f64 exp_s,
    f64 lamin,
    bint has_zero,
    const f64* dist,
    const f64* step_e,
    const f64* step_s,
    f64* S_buf,
    f64* F_buf,
    f64* g_thr,
    f64* scale_buf,
    f64* c_post_buf,
    i64* resc_w_buf,
    f64* resc_inv_buf,
    f64* shift_buf,
    f64* tmp_buf,
    f64* G_out,
    f64* count_out,
    u8* D_out,
    f64* P_out,
    f64* ll_out,
) noexcept nogil:
    cdef:
        u8[256] act
        f64[256] q_act
        f64[256] c_act
        Py_ssize_t Ka = K
        int mode
        f64 shift_sum = 0.0, lsq = 0.0, value = 0.0
        const f64* E_log
        const f64* q_use
        const u8* act_use
        f64* g_dst
        f64* c_dst
        bint score_only = G_out == NULL and D_out == NULL
        bint compact, fallback = False
    mode = _prepareFromTables(
        E_row, S_buf, &shift_sum, &lsq, q_row, act, q_act, &Ka,
        z_row, scaled, table, c, use, beg, W, K, lamin, has_zero,
    )
    if mode < 0:
        return -1
    if Ka == 1:
        if not isfinite(shift_sum):
            return -1
        _oneState(
            shift_sum, act[0], W, K, exp_s, step_s,
            G_out, count_out, D_out, P_out, ll_out,
        )
        return 0
    if mode:
        E_log = E_row
        if E_log == NULL:
            _fillLogRow(z_row, table, c, use, beg, W, K, S_buf)
            E_log = S_buf
        value = _fbLog(
            E_log, shift_buf, F_buf, tmp_buf, q_row,
            NULL if score_only else (g_thr if D_out != NULL else G_out),
            count_out, W, K, rate, dist,
        )
        if not isfinite(value):
            return -1
        if ll_out != NULL:
            ll_out[0] = value
        if D_out != NULL:
            _argmaxDecode(g_thr, D_out, P_out, W, K)
        return 0
    compact = Ka < K
    if compact and count_out != NULL:
        memset(c_act, 0, <size_t>Ka * sizeof(f64))
    c_dst = &c_act[0] if (compact and count_out != NULL) else count_out
    g_dst = NULL if (score_only or D_out != NULL) else (g_thr if compact else G_out)
    if compact:
        q_use = &q_act[0]
        act_use = &act[0]
    else:
        q_use = q_row
        act_use = NULL

    # Use lazy-rescaled forward/backward whenever s_min * q_min >= exp(-160)
    if lsq >= -160.0:
        if (
            hapla_fb_lazy_dispatch(
                S_buf, shift_sum,
                NULL if score_only else F_buf,
                c_post_buf if (not score_only and c_dst != NULL) else NULL,
                NULL if score_only else resc_w_buf,
                NULL if score_only else resc_inv_buf,
                q_use, g_dst, c_dst, D_out, P_out, act_use,
                W, Ka, exp_e, exp_s, step_e, step_s, &value,
            ) < 0
            or not isfinite(value)
        ):
            if step_e != NULL:
                fallback = True
            else:
                return -1
    else:
        value = hapla_fb_prob_dispatch(
            S_buf, shift_sum,
            NULL if score_only else scale_buf,
            NULL if score_only else F_buf,
            q_use, g_dst, c_dst, D_out, P_out, act_use,
            W, Ka, exp_e, exp_s, step_e, step_s,
        )
        if not isfinite(value):
            if step_e != NULL:
                fallback = True
            else:
                return -1
    if not fallback:
        if ll_out != NULL:
            ll_out[0] = value
        if compact and not score_only and (G_out != NULL or count_out != NULL):
            _scatterCompact(
                g_thr, G_out, &c_act[0] if count_out != NULL else NULL,
                count_out, &act[0], W, K, Ka,
            )
        return 0

    # Restart cleanly in log space on distance-scaled underflow/overflow
    E_log = E_row
    if E_log == NULL:
        _fillLogRow(z_row, table, c, use, beg, W, K, S_buf)
        E_log = S_buf
    if count_out != NULL:
        memset(count_out, 0, <size_t>K * sizeof(f64))
    value = _fbLog(
        E_log, shift_buf, F_buf, tmp_buf, q_row,
        NULL if score_only else (g_thr if D_out != NULL else G_out),
        count_out, W, K, rate, dist,
    )
    if not isfinite(value):
        return -1
    if ll_out != NULL:
        ll_out[0] = value
    if D_out != NULL:
        _argmaxDecode(g_thr, D_out, P_out, W, K)
    return 0


### Share posterior inference while keeping decoding scratch bounded per thread
cdef _posterior(
    const f64[:, :, ::1] E,
    Q,
    alpha,
    bint resets,
    bint score,
    bint decode,
    bint confidence,
    dist,
    cache,
):
    if score and resets:
        raise ValueError("Reset counts require posterior decoding")
    Q, rate_val = _arguments(np.asarray(E), Q, alpha)
    d_arr, se_arr, ss_arr, has_zero_flag, amin_val = _stepProb(dist, rate_val, E.shape[1])
    cdef:
        const f64[:, ::1] q = Q
        f64 rate = rate_val
        Py_ssize_t N = E.shape[0], W = E.shape[1], K = E.shape[2]
        Py_ssize_t nt = min(N, omp.omp_get_max_threads()), i, t
        int bad = 0
        const f64[::1] dist_v = d_arr
        const f64[::1] step_e = se_arr
        const f64[::1] step_s = ss_arr
        const f64* dist_ptr = &dist_v[0] if d_arr is not None else NULL
        const f64* se_ptr = &step_e[0] if se_arr is not None else NULL
        const f64* ss_ptr = &step_s[0] if ss_arr is not None else NULL
        const f64[:, ::1] scaled = None
        const u8[:, ::1] Z = None
        const i64[::1] c = None
        const u8[::1] use = None
        Py_ssize_t beg = 0
    if cache is not None:
        scaled, Z, c, use, beg = cache
        if (
            Z.shape[0] != N or beg < 0 or Z.shape[1] < beg + W
            or c.shape[0] != Z.shape[1] + 1 or use.shape[0] != Z.shape[1]
            or not _offsetsValid(c)
            or scaled.shape[1] != ((K + 3) & ~3) + 2 or scaled.shape[0] != c[c.shape[0] - 1]
        ):
            raise ValueError("Invalid scaled emission cache dimensions")
    cdef:
        bint has_zero = has_zero_flag
        f64 amin = amin_val
        f64 lamin = log(-expm1(-amin))
        f64 exp_e = exp(-rate)
        f64 exp_s = -expm1(-rate)
        f64[:, :, ::1] G = (
            np.empty((0, 0, 0)) if (score or decode) else np.empty((N, W, K))
        )
        u8[:, ::1] D = np.empty((N, W), np.uint8) if decode else None
        f64[:, ::1] P = (np.empty((N, W)) if confidence else np.empty((0, 0))) if decode else None
        f64[:, ::1] C = np.zeros((N, K)) if resets else np.empty((0, 0))
        f64[::1] ll = np.empty(N)
        f64[:, ::1] F = np.empty((nt, W * K if score else _lazyFSize(W, K)))
        f64[:, ::1] S = np.empty((nt, W * K))
        f64[:, ::1] g_thr = None if score else np.empty((nt, W * K))
        f64[:, ::1] shift = np.empty((nt, W))
        f64[:, ::1] scale = None if score else np.empty((nt, W))
        f64[:, ::1] c_post = np.empty((nt, W)) if (resets and not score) else None
        i64[:, ::1] resc_w = np.empty((nt, W), np.int64) if not score else None
        f64[:, ::1] resc_inv = np.empty((nt, W)) if not score else None
        f64[:, ::1] tmp = np.empty((nt, 3 * K))
        const f64* scaled_ptr = &scaled[0, 0] if cache is not None and scaled.shape[0] else NULL
        const u8* z_base = &Z[0, 0] if cache is not None else NULL
        Py_ssize_t z_stride = Z.shape[1] if cache is not None else 0
        const i64* c_ptr = &c[0] if cache is not None else NULL
        const u8* use_ptr = &use[0] if cache is not None else NULL
    for i in prange(N, nogil=True, schedule="static", num_threads=nt):
        t = threadid()
        if _runHaplotype(
            &E[i, 0, 0],
            z_base + i * z_stride if z_base != NULL else NULL,
            scaled_ptr,
            NULL,
            c_ptr,
            use_ptr,
            beg,
            &q[i, 0],
            W, K, rate, exp_e, exp_s, lamin, has_zero,
            dist_ptr, se_ptr, ss_ptr,
            &S[t, 0],
            &F[t, 0],
            &g_thr[t, 0] if not score else NULL,
            &scale[t, 0] if not score else NULL,
            &c_post[t, 0] if (resets and not score) else NULL,
            &resc_w[t, 0] if not score else NULL,
            &resc_inv[t, 0] if not score else NULL,
            &shift[t, 0],
            &tmp[t, 0],
            &G[i, 0, 0] if (not score and not decode) else NULL,
            &C[i, 0] if resets else NULL,
            &D[i, 0] if decode else NULL,
            &P[i, 0] if (decode and confidence) else NULL,
            &ll[i],
        ) < 0:
            bad |= 1
    if bad:
        raise ValueError("Nonfinite emissions or no supported HMM path for an observed haplotype")
    if decode:
        return np.asarray(D), np.asarray(P), np.asarray(ll)
    return np.asarray(G), np.asarray(C), np.asarray(ll)


### Compute ancestry posteriors and optional reset counts for one transition rate
def posterior(
    const f64[:, :, ::1] E,
    Q,
    alpha,
    bint resets = False,
    bint score = False,
    dist=None,
    cache=None,
):
    return _posterior(E, Q, alpha, resets, score, False, False, dist, cache)


### Decode per-window MAP posteriors from bounded per-thread scratch
def posteriorDecode(
    const f64[:, :, ::1] E,
    Q,
    alpha,
    bint confidence = False,
    dist=None,
    cache=None,
):
    return _posterior(E, Q, alpha, False, False, True, confidence, dist, cache)


### Grow a flat scratch buffer in work only when needed and return a reshaped view
cdef _growBuf(dict work, str name, tuple shape, dtype=np.float64, bint zero=False):
    cdef Py_ssize_t need = 1, dim
    for dim in shape:
        need *= dim
    if need == 0:
        return np.empty(shape, dtype=dtype)
    if work is None:
        return np.zeros(shape, dtype=dtype) if zero else np.empty(shape, dtype=dtype)
    buf = work.get(name)
    if buf is None or buf.dtype != dtype or buf.size < need:
        buf = np.empty(need, dtype=dtype)
        work[name] = buf
    view = buf[:need].reshape(shape)
    if zero:
        view.fill(0)
    return view


cdef inline bint _pairEligible(const f64* q, Py_ssize_t K, f64 lamin) noexcept nogil:
    cdef Py_ssize_t k
    cdef f64 qm = 1.0
    for k in range(K):
        if q[k] <= 0.0:
            return False
        if q[k] < qm:
            qm = q[k]
    return (log(qm) + lamin) >= -160.0


### Fused zero-E tiled HMM E-step + sequential countP/countQ accumulation
def refineRegion(
    const u8[:, ::1] Z,
    const f64[::1] table,
    scaled_arr,
    Q_sub,
    const i64[::1] c,
    const u8[::1] use,
    Py_ssize_t beg,
    Py_ssize_t end,
    alpha,
    dist,
    bint finish,
    f64[::1] countP,
    f64[:, ::1] countQ_sub,
    f64[::1] ll_sub,
    dict work = None,
):
    cdef:
        Py_ssize_t N = Z.shape[0], W_full = Z.shape[1], W = end - beg
        Py_ssize_t n_samp = N // 2, K = Q_sub.shape[1]
    if (
        N < 2 or N % 2 or not 0 <= beg < end <= W_full or not 1 <= K <= 255
        or c.shape[0] != W_full + 1 or use.shape[0] != W_full or not _offsetsValid(c)
        or table.shape[0] != c[W_full] * K or ll_sub.shape[0] != N
    ):
        raise ValueError("Invalid HMM refinement region dimensions")
    if not finish and (
        countP is None or countQ_sub is None
        or countP.shape[0] != c[W_full] * K
        or countQ_sub.shape[0] != n_samp or countQ_sub.shape[1] != K
    ):
        raise ValueError("Invalid refinement count buffer dimensions")
    Q_norm, rate_val = _checkQA(Q_sub, n_samp, K, alpha)
    d_arr, se_arr, ss_arr, has_zero_flag, amin_val = _stepProb(dist, rate_val, W)
    cdef:
        const f64[:, ::1] q = Q_norm
        f64 rate = rate_val
        Py_ssize_t nt = min(N, omp.omp_get_max_threads())
        const f64[::1] dist_v = d_arr
        const f64[::1] step_e = se_arr
        const f64[::1] step_s = ss_arr
        const f64* dist_ptr = &dist_v[0] if d_arr is not None else NULL
        const f64* se_ptr = &step_e[0] if se_arr is not None else NULL
        const f64* ss_ptr = &step_s[0] if ss_arr is not None else NULL
        const f64[:, ::1] scaled = scaled_arr
    cdef Py_ssize_t K_pad = (K + 3) & ~3
    if scaled_arr is not None:
        if scaled.shape[1] != K_pad + 2 or scaled.shape[0] != c[W_full]:
            raise ValueError("Invalid scaled emission cache dimensions")
    cdef:
        bint has_zero = has_zero_flag
        f64 amin = amin_val
        f64 lamin = log(-expm1(-amin))
        f64 exp_e = exp(-rate)
        f64 exp_s = -expm1(-rate)
        Py_ssize_t tile_bytes, tile_cap, T_h, h0, m, r, t, k, wb, n_wblk, w0, w1
        Py_ssize_t W_CHUNK = min(W, 512), n_chk = (W + 511) // 512
        Py_ssize_t G_wstride = W_CHUNK + max(1, 8 // K_pad)
        Py_ssize_t blk, blk_cur, failed_blk, c0_w, c1_w, L_chk, n_sub, sb
        int bad = 0, rc
        const f64* scaled_ptr = (
            &scaled[0, 0] if scaled_arr is not None and scaled.shape[0] else NULL
        )
        const f64* table_ptr = &table[0] if table.shape[0] else NULL
        bint use_pair = K >= 2 and scaled_ptr != NULL
        int var_mode = 1 if se_ptr != NULL else 0
        const f64* pair_se = se_ptr if var_mode else &exp_e
        const f64* pair_ss = ss_ptr if var_mode else &exp_s
        Py_ssize_t h_idx, s_idx, m_pair, n_fail, old_fail, fi, lw
        f64 v0, v1
        f64* c_row

    cdef:
        f64[:, ::1] F
        f64[:, ::1] S
        f64[:, ::1] g_thr
        f64[:, ::1] scale
        f64[:, ::1] c_post
        i64[:, ::1] resc_w
        f64[:, ::1] resc_inv
        f64[:, ::1] shift
        f64[:, ::1] tmp
        f64[:, :, ::1] G_tile
        f64[:, ::1] C_tile
        f64[:, :, ::1] F_ckpt
        f64[:, ::1] S_ckpt
        f64[:, ::1] CP_prev
        f64[:, ::1] RI_ckpt
        f64[:, ::1] B_state
        f64[:, ::1] CA_state
        f64[::1] LL_tile
        u8[::1] pair_ok
        i64[::1] fail_map
        f64[:, ::1] F_loc
        f64[:, :, ::1] G_chunk
        f64[:, :, ::1] G_fb = None

    if finish:
        if use_pair:
            pair_ok_arr = _growBuf(work, "pair_ok", (n_samp,), np.uint8)
            pair_ok = pair_ok_arr
            for s_idx in prange(n_samp, nogil=True, schedule="static", num_threads=min(n_samp, nt)):
                h_idx = 2 * s_idx
                v0 = 0.0
                v1 = 0.0
                rc = -1
                if _pairEligible(&q[s_idx, 0], K, lamin):
                    rc = hapla_fb_pair_fwd(
                        var_mode, &Z[h_idx, 0], &Z[h_idx + 1, 0], scaled_ptr, &c[0], &use[0], beg,
                        &q[s_idx, 0], W, K, K_pad, pair_se, pair_ss,
                        NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                        &v0, &v1,
                    )
                if rc == 0:
                    ll_sub[h_idx] += v0
                    ll_sub[h_idx + 1] += v1
                    pair_ok[s_idx] = 1
                else:
                    pair_ok[s_idx] = 0
            n_fail = 0
            for s_idx in range(n_samp):
                if pair_ok[s_idx] == 0:
                    n_fail += 1
            if n_fail:
                F = _growBuf(work, "F", (nt, W * K))
                S = _growBuf(work, "S", (nt, W * K))
                shift = _growBuf(work, "shift", (nt, W))
                tmp = _growBuf(work, "tmp", (nt, 3 * K))
                for s_idx in prange(n_samp, nogil=True, schedule="static", num_threads=min(n_samp, nt)):
                    if pair_ok[s_idx] == 0:
                        t = threadid()
                        h_idx = 2 * s_idx
                        v0 = 0.0
                        v1 = 0.0
                        if (
                            _runHaplotype(
                                NULL, &Z[h_idx, 0], scaled_ptr, table_ptr, &c[0], &use[0], beg,
                                &q[s_idx, 0], W, K, rate, exp_e, exp_s, lamin, has_zero,
                                dist_ptr, se_ptr, ss_ptr,
                                &S[t, 0], &F[t, 0], NULL, NULL, NULL, NULL, NULL,
                                &shift[t, 0], &tmp[t, 0],
                                NULL, NULL, NULL, NULL, &v0,
                            ) < 0
                            or _runHaplotype(
                                NULL, &Z[h_idx + 1, 0], scaled_ptr, table_ptr, &c[0], &use[0], beg,
                                &q[s_idx, 0], W, K, rate, exp_e, exp_s, lamin, has_zero,
                                dist_ptr, se_ptr, ss_ptr,
                                &S[t, 0], &F[t, 0], NULL, NULL, NULL, NULL, NULL,
                                &shift[t, 0], &tmp[t, 0],
                                NULL, NULL, NULL, NULL, &v1,
                            ) < 0
                        ):
                            bad |= 1
                        else:
                            ll_sub[h_idx] += v0
                            ll_sub[h_idx + 1] += v1
        else:
            F = _growBuf(work, "F", (nt, W * K))
            S = _growBuf(work, "S", (nt, W * K))
            shift = _growBuf(work, "shift", (nt, W))
            tmp = _growBuf(work, "tmp", (nt, 3 * K))
            for h_idx in prange(N, nogil=True, schedule="static", num_threads=nt):
                t = threadid()
                v0 = 0.0
                if _runHaplotype(
                    NULL, &Z[h_idx, 0], scaled_ptr, table_ptr, &c[0], &use[0], beg,
                    &q[h_idx >> 1, 0], W, K, rate, exp_e, exp_s, lamin, has_zero,
                    dist_ptr, se_ptr, ss_ptr,
                    &S[t, 0], &F[t, 0], NULL, NULL, NULL, NULL, NULL,
                    &shift[t, 0], &tmp[t, 0],
                    NULL, NULL, NULL, NULL, &v0,
                ) < 0:
                    bad |= 1
                else:
                    ll_sub[h_idx] += v0
    elif use_pair:
        # Keep G_chunk inside L3 (~8 MiB) while streaming large haplotype tiles across countP
        tile_cap = max(2 * nt, (8 * 1024 * 1024) // max(1, W_CHUNK * K_pad * 8))
        tile_cap = (tile_cap // 2) * 2
        T_h = min(N, max(2, tile_cap))
        F_ckpt = _growBuf(work, "F_ckpt", (T_h, n_chk, K_pad))
        S_ckpt = _growBuf(work, "S_ckpt", (T_h, n_chk))
        CP_prev = _growBuf(work, "CP_prev", (T_h, n_chk))
        RI_ckpt = _growBuf(work, "RI_ckpt", (T_h, n_chk))
        B_state = _growBuf(work, "B_state", (T_h, K_pad))
        CA_state = _growBuf(work, "CA_state", (T_h, K_pad))
        LL_tile = _growBuf(work, "LL_tile", (T_h,))
        C_tile = _growBuf(work, "C_tile", (T_h, K))
        pair_ok = _growBuf(work, "pair_ok", (T_h // 2,), np.uint8)
        fail_map = _growBuf(work, "fail_map", (T_h // 2,), np.int64)
        F_loc = _growBuf(work, "F_loc", (nt, 2 * W_CHUNK * K_pad))
        G_chunk = _growBuf(work, "G_chunk", (T_h, G_wstride, K_pad))
        for h0 in range(0, N, T_h):
            m = min(T_h, N - h0)
            m_pair = m // 2
            for s_idx in prange(m_pair, nogil=True, schedule="static", num_threads=min(m_pair, nt)):
                r = 2 * s_idx
                h_idx = h0 + r
                memset(&C_tile[r, 0], 0, <size_t>(2 * K) * sizeof(f64))
                memset(&CA_state[r, 0], 0, <size_t>(2 * K_pad) * sizeof(f64))
                rc = -1
                if _pairEligible(&q[h_idx >> 1, 0], K, lamin):
                    rc = hapla_fb_pair_fwd(
                        var_mode, &Z[h_idx, 0], &Z[h_idx + 1, 0], scaled_ptr, &c[0], &use[0], beg,
                        &q[h_idx >> 1, 0], W, K, K_pad, pair_se, pair_ss,
                        &F_ckpt[r, 0, 0], &F_ckpt[r + 1, 0, 0],
                        &S_ckpt[r, 0], &S_ckpt[r + 1, 0],
                        &CP_prev[r, 0], &CP_prev[r + 1, 0],
                        &RI_ckpt[r, 0], &RI_ckpt[r + 1, 0],
                        &B_state[r, 0], &B_state[r + 1, 0],
                        &LL_tile[r], &LL_tile[r + 1],
                    )
                pair_ok[s_idx] = 1 if rc == 0 else 0
            n_fail = 0
            for s_idx in range(m_pair):
                if pair_ok[s_idx] == 0:
                    fail_map[s_idx] = n_fail
                    n_fail += 1
                else:
                    fail_map[s_idx] = -1
            if n_fail:
                F = _growBuf(work, "F", (nt, _lazyFSize(W, K)))
                S = _growBuf(work, "S", (nt, W * K))
                g_thr = _growBuf(work, "g", (nt, W * K))
                scale = _growBuf(work, "scale", (nt, W))
                c_post = _growBuf(work, "cpost", (nt, W))
                resc_w = _growBuf(work, "rescw", (nt, W), np.int64)
                resc_inv = _growBuf(work, "rescinv", (nt, W))
                shift = _growBuf(work, "shift", (nt, W))
                tmp = _growBuf(work, "tmp", (nt, 3 * K))
                G_fb = _growBuf(work, "G_fb", (2 * n_fail, W, K))
                for s_idx in prange(m_pair, nogil=True, schedule="static", num_threads=min(m_pair, nt)):
                    if pair_ok[s_idx] == 0:
                        t = threadid()
                        r = 2 * s_idx
                        h_idx = h0 + r
                        fi = 2 * fail_map[s_idx]
                        if (
                            _runHaplotype(
                                NULL, &Z[h_idx, 0], scaled_ptr, table_ptr, &c[0], &use[0], beg,
                                &q[h_idx >> 1, 0], W, K, rate, exp_e, exp_s, lamin, has_zero,
                                dist_ptr, se_ptr, ss_ptr,
                                &S[t, 0], &F[t, 0], &g_thr[t, 0], &scale[t, 0],
                                &c_post[t, 0], &resc_w[t, 0], &resc_inv[t, 0],
                                &shift[t, 0], &tmp[t, 0],
                                &G_fb[fi, 0, 0], &C_tile[r, 0], NULL, NULL, &LL_tile[r],
                            ) < 0
                            or _runHaplotype(
                                NULL, &Z[h_idx + 1, 0], scaled_ptr, table_ptr, &c[0], &use[0], beg,
                                &q[h_idx >> 1, 0], W, K, rate, exp_e, exp_s, lamin, has_zero,
                                dist_ptr, se_ptr, ss_ptr,
                                &S[t, 0], &F[t, 0], &g_thr[t, 0], &scale[t, 0],
                                &c_post[t, 0], &resc_w[t, 0], &resc_inv[t, 0],
                                &shift[t, 0], &tmp[t, 0],
                                &G_fb[fi + 1, 0, 0], &C_tile[r + 1, 0], NULL, NULL, &LL_tile[r + 1],
                            ) < 0
                        ):
                            bad |= 1
            if bad:
                break
            blk_cur = n_chk - 1
            while blk_cur >= 0:
                with nogil:
                    failed_blk = hapla_refine_pair_bwd_scatter(
                        var_mode, &Z[0, 0], W_full, scaled_ptr, &c[0], &use[0], beg, W,
                        &q[0, 0], K, K_pad, pair_se, pair_ss, h0, m, blk_cur, n_chk, W_CHUNK,
                        G_wstride, nt, &F_ckpt[0, 0, 0], &S_ckpt[0, 0], &CP_prev[0, 0],
                        &RI_ckpt[0, 0], &B_state[0, 0], &CA_state[0, 0], &F_loc[0, 0],
                        &G_chunk[0, 0, 0], &C_tile[0, 0],
                        &G_fb[0, 0, 0] if G_fb is not None and G_fb.shape[0] else NULL,
                        &pair_ok[0], &fail_map[0], &countP[0],
                    )
                if failed_blk < 0:
                    break
                blk = failed_blk
                c0_w = blk * W_CHUNK
                c1_w = W if c0_w + W_CHUNK > W else c0_w + W_CHUNK
                L_chk = c1_w - c0_w
                old_fail = n_fail
                for s_idx in range(m_pair):
                    if pair_ok[s_idx] == 2:
                        fail_map[s_idx] = n_fail
                        n_fail += 1
                G_fb_old = np.asarray(G_fb)[: 2 * old_fail] if old_fail else None
                F = _growBuf(work, "F", (nt, _lazyFSize(W, K)))
                S = _growBuf(work, "S", (nt, W * K))
                g_thr = _growBuf(work, "g", (nt, W * K))
                scale = _growBuf(work, "scale", (nt, W))
                c_post = _growBuf(work, "cpost", (nt, W))
                resc_w = _growBuf(work, "rescw", (nt, W), np.int64)
                resc_inv = _growBuf(work, "rescinv", (nt, W))
                shift = _growBuf(work, "shift", (nt, W))
                tmp = _growBuf(work, "tmp", (nt, 3 * K))
                G_fb = _growBuf(work, "G_fb", (2 * n_fail, W, K))
                if G_fb_old is not None:
                    np.asarray(G_fb)[: 2 * old_fail] = G_fb_old
                for s_idx in prange(
                    m_pair, nogil=True, schedule="static", num_threads=min(m_pair, nt)
                ):
                    if pair_ok[s_idx] == 2:
                        t = threadid()
                        r = 2 * s_idx
                        h_idx = h0 + r
                        fi = 2 * fail_map[s_idx]
                        memset(&C_tile[r, 0], 0, <size_t>(2 * K) * sizeof(f64))
                        if (
                            _runHaplotype(
                                NULL, &Z[h_idx, 0], scaled_ptr, table_ptr, &c[0], &use[0], beg,
                                &q[h_idx >> 1, 0], W, K, rate, exp_e, exp_s, lamin, has_zero,
                                dist_ptr, se_ptr, ss_ptr,
                                &S[t, 0], &F[t, 0], &g_thr[t, 0], &scale[t, 0],
                                &c_post[t, 0], &resc_w[t, 0], &resc_inv[t, 0],
                                &shift[t, 0], &tmp[t, 0],
                                &G_fb[fi, 0, 0], &C_tile[r, 0], NULL, NULL, &LL_tile[r],
                            ) < 0
                            or _runHaplotype(
                                NULL, &Z[h_idx + 1, 0], scaled_ptr, table_ptr, &c[0], &use[0],
                                beg, &q[h_idx >> 1, 0], W, K, rate, exp_e, exp_s, lamin,
                                has_zero, dist_ptr, se_ptr, ss_ptr,
                                &S[t, 0], &F[t, 0], &g_thr[t, 0], &scale[t, 0],
                                &c_post[t, 0], &resc_w[t, 0], &resc_inv[t, 0],
                                &shift[t, 0], &tmp[t, 0],
                                &G_fb[fi + 1, 0, 0], &C_tile[r + 1, 0], NULL, NULL,
                                &LL_tile[r + 1],
                            ) < 0
                        ):
                            bad |= 1
                        else:
                            for lw in range(L_chk):
                                for k in range(K):
                                    G_chunk[r, lw, k] = G_fb[fi, c0_w + lw, k]
                                    G_chunk[r + 1, lw, k] = G_fb[fi + 1, c0_w + lw, k]
                            pair_ok[s_idx] = 0
                if bad:
                    break
                n_sub = min(nt, L_chk)
                for sb in prange(n_sub, nogil=True, schedule="static", num_threads=n_sub):
                    w0 = beg + c0_w + (L_chk * sb) // n_sub
                    w1 = beg + c0_w + (L_chk * (sb + 1)) // n_sub
                    if w0 < w1:
                        hapla_scatter_countP(
                            &Z[0, 0], W_full, h0, m, &use[0], &c[0],
                            &G_chunk[0, 0, 0], G_wstride, K, K_pad, beg + c0_w, w0, w1, &countP[0],
                        )
                blk_cur = blk - 1
            if bad:
                break
            with nogil:
                for r in range(m):
                    ll_sub[h0 + r] += LL_tile[r]
                for r in range(0, m, 2):
                    s_idx = (h0 + r) >> 1
                    for k in range(K):
                        countQ_sub[s_idx, k] += C_tile[r, k] + C_tile[r + 1, k]
    else:
        # Keep G_tile near L3 cache (~24 MiB) while avoiding repeated passes over huge countP
        tile_bytes = max(24 * 1024 * 1024, min(128 * 1024 * 1024, 2 * (c[end] - c[beg]) * K * 8))
        tile_cap = max(2 * nt, tile_bytes // max(1, W * K * 8))
        tile_cap = (tile_cap // 2) * 2
        T_h = min(N, max(2, tile_cap))
        F = _growBuf(work, "F", (nt, _lazyFSize(W, K)))
        S = _growBuf(work, "S", (nt, W * K))
        g_thr = _growBuf(work, "g", (nt, W * K))
        scale = _growBuf(work, "scale", (nt, W))
        c_post = _growBuf(work, "cpost", (nt, W))
        resc_w = _growBuf(work, "rescw", (nt, W), np.int64)
        resc_inv = _growBuf(work, "rescinv", (nt, W))
        shift = _growBuf(work, "shift", (nt, W))
        tmp = _growBuf(work, "tmp", (nt, 3 * K))
        G_tile = _growBuf(work, "G_fb", (T_h, W, K))
        C_tile = _growBuf(work, "C_tile", (T_h, K))
        n_wblk = (W + 63) // 64
        for h0 in range(0, N, T_h):
            m = min(T_h, N - h0)
            for r in prange(m, nogil=True, schedule="static", num_threads=nt):
                t = threadid()
                c_row = &C_tile[r, 0]
                memset(c_row, 0, <size_t>K * sizeof(f64))
                v0 = 0.0
                if _runHaplotype(
                    NULL, &Z[h0 + r, 0], scaled_ptr, table_ptr, &c[0], &use[0], beg,
                    &q[(h0 + r) >> 1, 0], W, K, rate, exp_e, exp_s, lamin, has_zero,
                    dist_ptr, se_ptr, ss_ptr,
                    &S[t, 0], &F[t, 0], &g_thr[t, 0], &scale[t, 0],
                    &c_post[t, 0], &resc_w[t, 0], &resc_inv[t, 0],
                    &shift[t, 0], &tmp[t, 0],
                    &G_tile[r, 0, 0], c_row, NULL, NULL, &v0,
                ) < 0:
                    bad |= 1
                else:
                    ll_sub[h0 + r] += v0
            if bad:
                break
            with nogil:
                for r in range(0, m, 2):
                    s_idx = (h0 + r) >> 1
                    for k in range(K):
                        countQ_sub[s_idx, k] += C_tile[r, k] + C_tile[r + 1, k]
            for wb in prange(n_wblk, nogil=True, schedule="static", num_threads=nt):
                w0 = beg + wb * 64
                w1 = end if w0 + 64 > end else w0 + 64
                hapla_scatter_countP(
                    &Z[0, 0], W_full, h0, m, &use[0], &c[0],
                    &G_tile[0, 0, 0], W, K, K, beg, w0, w1, &countP[0],
                )
    if bad:
        raise ValueError("Nonfinite emissions or no supported HMM path for an observed haplotype")


### Fused zero-E decoding directly into D[:, beg:end] (and optional P[:, beg:end])
def decodeRegion(
    const u8[:, ::1] Z,
    const f64[::1] table,
    scaled_arr,
    Q_sub,
    const i64[::1] c,
    const u8[::1] use,
    Py_ssize_t beg,
    Py_ssize_t end,
    alpha,
    dist,
    bint use_viterbi,
    u8[:, ::1] D,
    f64[:, ::1] P_out,
    f64[::1] ll_sub,
    dict work = None,
):
    cdef:
        Py_ssize_t N = Z.shape[0], W_full = Z.shape[1], W = end - beg
        Py_ssize_t n_samp = N // 2, K = Q_sub.shape[1]
    if (
        N < 2 or N % 2 or not 0 <= beg < end <= W_full or not 1 <= K <= 255
        or c.shape[0] != W_full + 1 or use.shape[0] != W_full or not _offsetsValid(c)
        or table.shape[0] != c[W_full] * K
        or D.shape[0] != N or D.shape[1] != W_full
    ):
        raise ValueError("Invalid HMM decode region dimensions")
    if P_out is not None and (P_out.shape[0] != N or P_out.shape[1] != W_full):
        raise ValueError("Invalid decode posterior dimensions")
    if not use_viterbi and (ll_sub is None or ll_sub.shape[0] != N):
        raise ValueError("Invalid decode likelihood dimensions")
    Q_norm, rate_val = _checkQA(Q_sub, n_samp, K, alpha)
    cdef:
        const f64[:, ::1] q = Q_norm
        f64 rate = rate_val
        Py_ssize_t nt = min(N, omp.omp_get_max_threads()), i, t, s_idx, h_idx
        const f64* table_ptr = &table[0] if table.shape[0] else NULL
        int bad = 0, rc
        u8[:, ::1] I
        const f64[::1] step_a
        const f64[::1] step_ls
        const f64* sa_ptr = NULL
        const f64* sls_ptr = NULL

    if use_viterbi:
        sa_arr, sls_arr = _stepLog(dist, rate, W)
        if sa_arr is not None:
            step_a = sa_arr
            step_ls = sls_arr
            sa_ptr = &step_a[0]
            sls_ptr = &step_ls[0]
        if sa_ptr != NULL and 2 <= K <= 8:
            I = _growBuf(work, "I", (min(n_samp, nt), max(4 * W, W * K)), np.uint8)
            for s_idx in prange(
                n_samp, nogil=True, schedule="static", num_threads=min(n_samp, nt)
            ):
                t = threadid()
                h_idx = 2 * s_idx
                rc = hapla_viterbi_pair_dispatch(
                    &Z[h_idx, 0], &Z[h_idx + 1, 0], table_ptr, &c[0], &use[0], beg,
                    &q[s_idx, 0], &D[h_idx, beg], &D[h_idx + 1, beg],
                    &I[t, 0], &I[t, 2 * W], W, K, sa_ptr, sls_ptr,
                )
                if rc == -2:
                    if (
                        hapla_viterbi_dispatch(
                            NULL, &Z[h_idx, 0], table_ptr, &c[0], &use[0], beg,
                            &q[s_idx, 0], &D[h_idx, beg], &I[t, 0], W, K,
                            rate, sa_ptr, sls_ptr,
                        ) < 0
                        or hapla_viterbi_dispatch(
                            NULL, &Z[h_idx + 1, 0], table_ptr, &c[0], &use[0], beg,
                            &q[s_idx, 0], &D[h_idx + 1, beg], &I[t, 0], W, K,
                            rate, sa_ptr, sls_ptr,
                        ) < 0
                    ):
                        bad |= 1
                elif rc < 0:
                    bad |= 1
        else:
            I = _growBuf(work, "I", (nt, W * K), np.uint8)
            for i in prange(N, nogil=True, schedule="static", num_threads=nt):
                t = threadid()
                if hapla_viterbi_dispatch(
                    NULL, &Z[i, 0], table_ptr, &c[0], &use[0], beg,
                    &q[i >> 1, 0], &D[i, beg], &I[t, 0], W, K,
                    rate, sa_ptr, sls_ptr,
                ) < 0:
                    bad |= 1
        if bad:
            if work is not None:
                work.clear()
            raise ValueError("No supported HMM path for an observed haplotype")
        return

    cdef:
        const f64[:, ::1] scaled = scaled_arr
        Py_ssize_t K_pad = (K + 3) & ~3
    if scaled_arr is not None:
        if scaled.shape[1] != K_pad + 2 or scaled.shape[0] != c[W_full]:
            raise ValueError("Invalid scaled emission cache dimensions")
    d_arr, se_arr, ss_arr, has_zero_flag, amin_val = _stepProb(dist, rate, W)
    cdef:
        const f64[::1] dist_v = d_arr
        const f64[::1] step_e = se_arr
        const f64[::1] step_s = ss_arr
        const f64* dist_ptr = &dist_v[0] if d_arr is not None else NULL
        const f64* se_ptr = &step_e[0] if se_arr is not None else NULL
        const f64* ss_ptr = &step_s[0] if ss_arr is not None else NULL
        bint has_zero = has_zero_flag
        f64 amin = amin_val
        f64 lamin = log(-expm1(-amin))
        f64 exp_e = exp(-rate)
        f64 exp_s = -expm1(-rate)
        const f64* scaled_ptr = (
            &scaled[0, 0] if scaled_arr is not None and scaled.shape[0] else NULL
        )
        bint use_pair = K >= 2 and scaled_ptr != NULL
        int var_mode = 1 if se_ptr != NULL else 0
        const f64* pair_se = se_ptr if var_mode else &exp_e
        const f64* pair_ss = ss_ptr if var_mode else &exp_s
        Py_ssize_t nt_pair = min(n_samp, nt), W_CHUNK = min(W, 512)
        Py_ssize_t n_chk = (W + 511) // 512, n_fail
        f64 v0, v1
        f64[:, ::1] F
        f64[:, ::1] S
        f64[:, ::1] g_thr
        f64[:, ::1] scale
        i64[:, ::1] resc_w
        f64[:, ::1] resc_inv
        f64[:, ::1] shift
        f64[:, ::1] tmp
        f64[:, ::1] F_ck_d
        f64[:, ::1] S_ck_d
        f64[:, ::1] CP_ck_d
        f64[:, ::1] RI_ck_d
        f64[:, ::1] F_loc_d
        u8[::1] dec_ok
    if use_pair:
        F_ck_d = _growBuf(work, "F_ck_d", (nt_pair, 2 * n_chk * K_pad))
        S_ck_d = _growBuf(work, "S_ck_d", (nt_pair, 2 * n_chk))
        CP_ck_d = _growBuf(work, "CP_ck_d", (nt_pair, 2 * n_chk))
        RI_ck_d = _growBuf(work, "RI_ck_d", (nt_pair, 2 * n_chk))
        F_loc_d = _growBuf(work, "F_loc_d", (nt_pair, 2 * W_CHUNK * K_pad))
        dec_ok = _growBuf(work, "dec_ok", (n_samp,), np.uint8)
        for s_idx in prange(n_samp, nogil=True, schedule="static", num_threads=nt_pair):
            t = threadid()
            h_idx = 2 * s_idx
            rc = -1
            if _pairEligible(&q[s_idx, 0], K, lamin):
                rc = hapla_fb_pair_decode(
                    var_mode, &Z[h_idx, 0], &Z[h_idx + 1, 0], scaled_ptr, &c[0], &use[0], beg,
                    &q[s_idx, 0], W, K, K_pad, pair_se, pair_ss,
                    &F_ck_d[t, 0], &F_ck_d[t, n_chk * K_pad],
                    &S_ck_d[t, 0], &S_ck_d[t, n_chk],
                    &CP_ck_d[t, 0], &CP_ck_d[t, n_chk],
                    &RI_ck_d[t, 0], &RI_ck_d[t, n_chk],
                    &F_loc_d[t, 0], &F_loc_d[t, W_CHUNK * K_pad],
                    &D[h_idx, beg], &D[h_idx + 1, beg],
                    &P_out[h_idx, beg] if P_out is not None else NULL,
                    &P_out[h_idx + 1, beg] if P_out is not None else NULL,
                    &ll_sub[h_idx], &ll_sub[h_idx + 1],
                )
            dec_ok[s_idx] = 1 if rc == 0 else 0
        n_fail = 0
        for s_idx in range(n_samp):
            if dec_ok[s_idx] == 0:
                n_fail += 1
        if n_fail:
            F = _growBuf(work, "F", (nt, _lazyFSize(W, K)))
            S = _growBuf(work, "S", (nt, W * K))
            g_thr = _growBuf(work, "g", (nt, W * K))
            scale = _growBuf(work, "scale", (nt, W))
            resc_w = _growBuf(work, "rescw", (nt, W), np.int64)
            resc_inv = _growBuf(work, "rescinv", (nt, W))
            shift = _growBuf(work, "shift", (nt, W))
            tmp = _growBuf(work, "tmp", (nt, 3 * K))
            for s_idx in prange(n_samp, nogil=True, schedule="static", num_threads=nt_pair):
                if dec_ok[s_idx] == 0:
                    t = threadid()
                    h_idx = 2 * s_idx
                    v0 = 0.0
                    v1 = 0.0
                    if (
                        _runHaplotype(
                            NULL, &Z[h_idx, 0], scaled_ptr, table_ptr, &c[0], &use[0], beg,
                            &q[s_idx, 0], W, K, rate, exp_e, exp_s, lamin, has_zero,
                            dist_ptr, se_ptr, ss_ptr,
                            &S[t, 0], &F[t, 0], &g_thr[t, 0], &scale[t, 0], NULL,
                            &resc_w[t, 0], &resc_inv[t, 0], &shift[t, 0], &tmp[t, 0],
                            NULL, NULL, &D[h_idx, beg],
                            &P_out[h_idx, beg] if P_out is not None else NULL, &v0,
                        ) < 0
                        or _runHaplotype(
                            NULL, &Z[h_idx + 1, 0], scaled_ptr, table_ptr, &c[0], &use[0], beg,
                            &q[s_idx, 0], W, K, rate, exp_e, exp_s, lamin, has_zero,
                            dist_ptr, se_ptr, ss_ptr,
                            &S[t, 0], &F[t, 0], &g_thr[t, 0], &scale[t, 0], NULL,
                            &resc_w[t, 0], &resc_inv[t, 0], &shift[t, 0], &tmp[t, 0],
                            NULL, NULL, &D[h_idx + 1, beg],
                            &P_out[h_idx + 1, beg] if P_out is not None else NULL, &v1,
                        ) < 0
                    ):
                        bad |= 1
                    else:
                        ll_sub[h_idx] += v0
                        ll_sub[h_idx + 1] += v1
    else:
        F = _growBuf(work, "F", (nt, _lazyFSize(W, K)))
        S = _growBuf(work, "S", (nt, W * K))
        g_thr = _growBuf(work, "g", (nt, W * K))
        scale = _growBuf(work, "scale", (nt, W))
        resc_w = _growBuf(work, "rescw", (nt, W), np.int64)
        resc_inv = _growBuf(work, "rescinv", (nt, W))
        shift = _growBuf(work, "shift", (nt, W))
        tmp = _growBuf(work, "tmp", (nt, 3 * K))
        for i in prange(N, nogil=True, schedule="static", num_threads=nt):
            t = threadid()
            v0 = 0.0
            if _runHaplotype(
                NULL, &Z[i, 0], scaled_ptr, table_ptr, &c[0], &use[0], beg,
                &q[i >> 1, 0], W, K, rate, exp_e, exp_s, lamin, has_zero,
                dist_ptr, se_ptr, ss_ptr,
                &S[t, 0], &F[t, 0], &g_thr[t, 0], &scale[t, 0], NULL, &resc_w[t, 0],
                &resc_inv[t, 0], &shift[t, 0], &tmp[t, 0],
                NULL, NULL, &D[i, beg],
                &P_out[i, beg] if P_out is not None else NULL, &v0,
            ) < 0:
                bad |= 1
            else:
                ll_sub[i] += v0
    if bad:
        raise ValueError("Nonfinite emissions or no supported HMM path for an observed haplotype")


### Decode exact Viterbi paths for one transition rate
def viterbi(const f64[:, :, ::1] E, Q, alpha, dist=None):
    Q, rate_val = _arguments(np.asarray(E), Q, alpha)
    sa_arr, sls_arr = _stepLog(dist, rate_val, E.shape[1])
    cdef:
        const f64[:, ::1] q = Q
        f64 rate = rate_val
        Py_ssize_t N = E.shape[0], W = E.shape[1], K = E.shape[2]
        Py_ssize_t nt = min(N, omp.omp_get_max_threads()), i, t
        const f64[::1] step_a = sa_arr
        const f64[::1] step_ls = sls_arr
        const f64* sa_ptr = &step_a[0] if sa_arr is not None else NULL
        const f64* sls_ptr = &step_ls[0] if sls_arr is not None else NULL
        int bad = 0
        u8[:, ::1] D = np.empty((N, W), np.uint8)
        u8[:, ::1] I = np.empty((nt, W * K), np.uint8)
    for i in prange(N, nogil=True, schedule="static", num_threads=nt):
        t = threadid()
        if hapla_viterbi_dispatch(
            &E[i, 0, 0], NULL, NULL, NULL, NULL, 0,
            &q[i, 0], &D[i, 0], &I[t, 0], W, K,
            rate, sa_ptr, sls_ptr,
        ) < 0:
            bad |= 1
    if bad:
        raise ValueError("No supported HMM path for an observed haplotype")
    return np.asarray(D)


### Score labels in log space using precomputed log(P) and per-window step tables
cdef f64 _mapForwardLogPrecomp(
    const u8* z,
    const f64* log_p,
    const i64* c,
    const u8* use,
    const f64* q,
    const f64* step_a,
    const f64* step_ls,
    f64* work,
    Py_ssize_t W,
    Py_ssize_t K,
) noexcept nogil:
    cdef:
        Py_ssize_t w, k, a
        f64* f = work
        f64* v = work + K
        f64[255] lq
        f64 norm, value, ll = 0, aw = 0, ls = 0
    for k in range(K):
        lq[k] = log(q[k]) if q[k] > 0 else -INFINITY
        f[k] = lq[k]
    for w in range(W):
        a = z[w]
        if use[w] and a != 255:
            if a >= c[w + 1] - c[w]:
                return -INFINITY
            a = (c[w] + a) * K
        else:
            a = -1
        if w > 0:
            aw = step_a[w]
            ls = step_ls[w]
        for k in range(K):
            value = f[k] if w == 0 else _add(-aw + f[k], ls + lq[k])
            v[k] = value + (log_p[a + k] if a >= 0 else 0)
        norm = _sum(v, K)
        if norm == -INFINITY:
            return norm
        ll += norm
        for k in range(K):
            f[k] = v[k] - norm
    return ll


### Score labels directly in log space from raw distances and one time (underflow fallback)
cdef f64 _mapForwardLogDist(
    const u8* z,
    const f64* p,
    const i64* c,
    const u8* use,
    const f64* q,
    const f64* dist,
    f64 time,
    f64* work,
    Py_ssize_t W,
    Py_ssize_t K,
) noexcept nogil:
    cdef:
        Py_ssize_t w, k, a
        f64* f = work
        f64* v = work + K
        f64[255] lq
        f64 norm, value, ll = 0, aw = 0, s, ls = 0
    for k in range(K):
        lq[k] = log(q[k]) if q[k] > 0 else -INFINITY
        f[k] = lq[k]
    for w in range(W):
        a = z[w]
        if use[w] and a != 255:
            if a >= c[w + 1] - c[w]:
                return -INFINITY
            a = (c[w] + a) * K
        else:
            a = -1
        if w > 0:
            aw = dist[w] * time
            s = -expm1(-aw)
            ls = log(s) if s > 0.0 else -INFINITY
        for k in range(K):
            value = f[k] if w == 0 else _add(-aw + f[k], ls + lq[k])
            v[k] = value + (log(p[a + k]) if a >= 0 else 0)
        norm = _sum(v, K)
        if norm == -INFINITY:
            return norm
        ll += norm
        for k in range(K):
            f[k] = v[k] - norm
    return ll


### Validate P for dating once and report whether lazy probability scaling is underflow-safe
def checkMapP(const f64[::1] P):
    cdef:
        Py_ssize_t i, n = P.shape[0]
        f64 v
        bint safe = True
    with nogil:
        for i in range(n):
            v = P[i]
            if not isfinite(v) or v < 0.0:
                safe = False
                with gil:
                    raise ValueError("Date frequencies must be finite and nonnegative")
            if v > 0.0 and (v < 1e-30 or v > 1.0 + 1e-12):
                safe = False
    return safe


cdef inline bint _qSafe(const f64* q, Py_ssize_t K) noexcept nogil:
    cdef Py_ssize_t k
    for k in range(K):
        if not isfinite(q[k]) or q[k] < 0.0 or (q[k] > 0.0 and q[k] < 1e-30):
            return False
    return True


cdef inline bint _qEqual(const f64* q0, const f64* q1, Py_ssize_t K) noexcept nogil:
    cdef Py_ssize_t k
    for k in range(K):
        if q0[k] != q1[k]:
            return False
    return True


### Score one date with mapped labels using lazy diploid-pair lockstep and log-space fallback
def mapScore(
    const u8[:, ::1] Z,
    const f64[::1] P,
    const i64[::1] c,
    const u8[::1] use,
    Q,
    dist,
    f64 time,
):
    cdef Py_ssize_t N = Z.shape[0], W = Z.shape[1], K, nt, i, t, w
    if dist is None:
        raise ValueError("Dating requires genetic distances")
    Q = np.asarray(Q, dtype=np.float64)
    if Q.ndim != 2 or Q.shape[0] != N or N < 1:
        raise ValueError("Date proportions do not match haplotypes")
    K = Q.shape[1]
    Q, _ = _arguments(Q[:, None], Q, time)
    if W < 1 or c.shape[0] != W + 1 or use.shape[0] != W:
        raise ValueError("Invalid date window dimensions")
    if c[0] != 0 or c[W] * K != P.shape[0] or np.any(np.diff(c) < 0):
        raise ValueError("Invalid date frequency dimensions")
    cdef bint safe_p = checkMapP(P)
    d_arr = np.ascontiguousarray(dist, dtype=np.float64)
    if d_arr.shape != (W,) or not np.isfinite(d_arr).all() or np.any(d_arr < 0):
        raise ValueError("Genetic distances must be finite, nonnegative, and match the windows")
    cdef:
        const f64[::1] d = d_arr
        const f64[:, ::1] q = Q
        const f64* p = &P[0] if P.shape[0] else NULL
        f64[::1] se = np.empty(W)
        f64[::1] ss = np.empty(W)
        f64 aw, sv
        bint safe_s = True
        int bad = 0
    with nogil:
        se[0] = 1.0
        ss[0] = 0.0
        for w in range(1, W):
            aw = d[w] * time
            if not isfinite(aw):
                bad = 1
                break
            se[w] = exp(-aw)
            sv = -expm1(-aw)
            ss[w] = sv
            # Zero steps have inline live-state underflow guards; keep log space only for tiny positive steps
            if sv > 0.0 and sv < 1e-30:
                safe_s = False
    if bad:
        raise ValueError("Time times genetic distance must be finite")
    nt = min(N, omp.omp_get_max_threads())
    cdef:
        f64[:, ::1] work = np.empty((nt, 2 * K))
        f64[::1] ll = np.empty(N)
        bint use_pair = safe_p and safe_s and K >= 2 and N >= 2
        Py_ssize_t n_pairs = N // 2 if use_pair else 0
        f64 v0, v1, value
        int rc
    if use_pair:
        for i in prange(n_pairs, nogil=True, schedule="static", num_threads=nt):
            t = threadid()
            v0 = 0.0
            v1 = 0.0
            rc = -1
            if _qSafe(&q[2 * i, 0], K) and _qEqual(&q[2 * i, 0], &q[2 * i + 1, 0], K):
                rc = hapla_map_fwd_pair_dispatch(
                    &Z[2 * i, 0], &Z[2 * i + 1, 0], p, &c[0], &use[0],
                    &q[2 * i, 0], &se[0], &ss[0], W, K, &v0, &v1,
                )
            if rc == 0 and isfinite(v0) and isfinite(v1):
                ll[2 * i] = v0
                ll[2 * i + 1] = v1
            else:
                v0 = _mapForwardLogDist(
                    &Z[2 * i, 0], p, &c[0], &use[0], &q[2 * i, 0], &d[0], time, &work[t, 0], W, K
                )
                v1 = _mapForwardLogDist(
                    &Z[2 * i + 1, 0], p, &c[0], &use[0], &q[2 * i + 1, 0], &d[0], time,
                    &work[t, 0], W, K,
                )
                ll[2 * i] = v0
                ll[2 * i + 1] = v1
                if not isfinite(v0) or not isfinite(v1):
                    bad |= 1
        if N & 1:
            i = N - 1
            v0 = 0.0
            rc = -1
            if _qSafe(&q[i, 0], K):
                rc = hapla_map_fwd_batch_dispatch(
                    1, &Z[i, 0], p, &c[0], &use[0], &q[i, 0], &se[0], &ss[0], 1, W, K, &v0
                )
            if rc != 0 or not isfinite(v0):
                v0 = _mapForwardLogDist(
                    &Z[i, 0], p, &c[0], &use[0], &q[i, 0], &d[0], time, &work[0, 0], W, K
                )
            ll[i] = v0
            if not isfinite(v0):
                bad |= 1
    else:
        for i in prange(N, nogil=True, schedule="static", num_threads=nt):
            t = threadid()
            value = -INFINITY
            if safe_p and safe_s and _qSafe(&q[i, 0], K):
                if hapla_map_fwd_batch_dispatch(
                    1, &Z[i, 0], p, &c[0], &use[0], &q[i, 0], &se[0], &ss[0], 1, W, K, &value
                ) != 0:
                    value = -INFINITY
            if not isfinite(value):
                value = _mapForwardLogDist(
                    &Z[i, 0], p, &c[0], &use[0], &q[i, 0], &d[0], time, &work[t, 0], W, K
                )
            ll[i] = value
            if not isfinite(value):
                bad |= 1
    if bad:
        raise ValueError("No supported HMM path for dating")
    return np.asarray(ll)


### Score a batch of dates in lockstep, summing haplotypes deterministically in input order
def mapScoreBatch(
    const u8[:, ::1] Z,
    const f64[::1] P,
    const i64[::1] c,
    const u8[::1] use,
    const f64[:, ::1] Q_ind,
    const f64[::1] dist,
    times,
    int safe_p_flag = -1,
):
    cdef:
        Py_ssize_t N = Z.shape[0], W = Z.shape[1], K = Q_ind.shape[1]
        Py_ssize_t A, nt, i, t, w, j, a0, B, max_b, n_safe = 0, n_unsafe = 0, idx
        bint diploid = Q_ind.shape[0] * 2 == N
    if not diploid and Q_ind.shape[0] != N:
        raise ValueError("Date proportions do not match haplotypes")
    t_arr = np.ascontiguousarray(times, dtype=np.float64).ravel()
    A = t_arr.shape[0]
    if A < 1 or not np.isfinite(t_arr).all() or np.any(t_arr <= 0):
        raise ValueError("Date times must be finite and positive")
    if not 1 <= K <= 255:
        raise ValueError("Invalid ancestry count for dating")
    if W < 1 or N < 1 or c.shape[0] != W + 1 or use.shape[0] != W or dist.shape[0] != W:
        raise ValueError("Invalid date window dimensions")
    Q_norm, _ = _checkQA(np.asarray(Q_ind), Q_ind.shape[0], K, 1.0)
    cdef const f64[:, ::1] q_ind = Q_norm
    if not _offsetsValid(c) or c[W] * K != P.shape[0]:
        raise ValueError("Invalid date frequency dimensions")
    if not isfinite(dist[0]) or dist[0] < 0.0:
        raise ValueError("Genetic distances must be finite, nonnegative, and match the windows")
    cdef bint safe_p = checkMapP(P) if safe_p_flag < 0 else (safe_p_flag > 0)
    cdef:
        const f64[::1] ts = t_arr
        const f64* p = &P[0] if P.shape[0] else NULL
        f64 d_max = 0.0, d_min_pos = INFINITY, aw, sv, tj, pv
        int bad = 0
        i64[::1] safe_idx = np.empty(A, np.int64)
        i64[::1] unsafe_idx = np.empty(A, np.int64)
    with nogil:
        for w in range(1, W):
            if not isfinite(dist[w]) or dist[w] < 0.0:
                bad = 2
                break
            if dist[w] > d_max:
                d_max = dist[w]
            if dist[w] > 0.0 and dist[w] < d_min_pos:
                d_min_pos = dist[w]
        if bad == 0:
            for j in range(A):
                if not isfinite(d_max * ts[j]):
                    bad = 1
                    break
                if safe_p and (d_min_pos == INFINITY or -expm1(-d_min_pos * ts[j]) >= 1e-30):
                    safe_idx[n_safe] = j
                    n_safe += 1
                else:
                    unsafe_idx[n_unsafe] = j
                    n_unsafe += 1
    if bad == 2:
        raise ValueError("Genetic distances must be finite, nonnegative, and match the windows")
    if bad == 1:
        raise ValueError("Time times genetic distance must be finite")
    nt = min(N, omp.omp_get_max_threads())
    max_b = 16 if K <= 32 else (8 if K <= 64 else 4)
    cdef:
        f64[:, ::1] work = np.empty((nt, 2 * K))
        f64[:, ::1] ll_blk = np.empty((N, min(max(1, n_safe), max_b)))
        f64[::1] out = np.zeros(A)
        f64[::1] se_flat = np.empty(W * min(n_safe, max_b)) if n_safe > 0 else None
        f64[::1] ss_flat = np.empty(W * min(n_safe, max_b)) if n_safe > 0 else None
        f64[:, ::1] se_blk = None
        f64[:, ::1] ss_blk = None
        f64[::1] b_ts = np.empty(max_b)
        f64[::1] log_p = None
        const f64* log_p_ptr = NULL
        f64[::1] step_a = None
        f64[::1] step_ls = None
        f64 v0, v1, acc
        Py_ssize_t n_pairs = N // 2, q_idx, p_len = P.shape[0]
        int rc

    # Evaluate underflow-safe dates in SIMD lockstep blocks (16/8/4/3/2/1)
    a0 = 0
    while a0 < n_safe:
        if n_safe - a0 >= 16 and max_b >= 16:
            B = 16
        elif n_safe - a0 >= 8 and max_b >= 8:
            B = 8
        elif n_safe - a0 >= 4:
            B = 4
        elif n_safe - a0 == 3:
            B = 3
        elif n_safe - a0 == 2:
            B = 2
        else:
            B = 1
        se_blk = np.asarray(se_flat)[: W * B].reshape(W, B)
        ss_blk = np.asarray(ss_flat)[: W * B].reshape(W, B)
        for j in range(B):
            b_ts[j] = ts[safe_idx[a0 + j]]
            se_blk[0, j] = 1.0
            ss_blk[0, j] = 0.0
        for w in prange(1, W, nogil=True, schedule="static", use_threads_if=W * B >= 32768):
            for j in range(B):
                aw = dist[w] * b_ts[j]
                if aw <= 0.02:
                    sv = hapla_small_s(aw)
                    ss_blk[w, j] = sv
                    se_blk[w, j] = 1.0 - sv
                else:
                    se_blk[w, j] = exp(-aw)
                    ss_blk[w, j] = -expm1(-aw)
        if B == 1 and diploid and K >= 2:
            for i in prange(n_pairs, nogil=True, schedule="static", num_threads=nt):
                t = threadid()
                v0 = 0.0
                v1 = 0.0
                rc = -1
                if _qSafe(&q_ind[i, 0], K):
                    rc = hapla_map_fwd_pair_dispatch(
                        &Z[2 * i, 0], &Z[2 * i + 1, 0], p, &c[0], &use[0],
                        &q_ind[i, 0], &se_blk[0, 0], &ss_blk[0, 0], W, K, &v0, &v1,
                    )
                if rc == 0 and isfinite(v0) and isfinite(v1):
                    ll_blk[2 * i, 0] = v0
                    ll_blk[2 * i + 1, 0] = v1
                else:
                    v0 = _mapForwardLogDist(
                        &Z[2 * i, 0], p, &c[0], &use[0], &q_ind[i, 0], &dist[0], b_ts[0],
                        &work[t, 0], W, K,
                    )
                    v1 = _mapForwardLogDist(
                        &Z[2 * i + 1, 0], p, &c[0], &use[0], &q_ind[i, 0], &dist[0], b_ts[0],
                        &work[t, 0], W, K,
                    )
                    ll_blk[2 * i, 0] = v0
                    ll_blk[2 * i + 1, 0] = v1
                    if not isfinite(v0) or not isfinite(v1):
                        bad |= 1
        else:
            for i in prange(N, nogil=True, schedule="static", num_threads=nt):
                t = threadid()
                q_idx = (i >> 1) if diploid else i
                rc = -1
                if _qSafe(&q_ind[q_idx, 0], K):
                    rc = hapla_map_fwd_batch_dispatch(
                        <int>B, &Z[i, 0], p, &c[0], &use[0], &q_ind[q_idx, 0],
                        &se_blk[0, 0], &ss_blk[0, 0], B, W, K, &ll_blk[i, 0],
                    )
                if rc == 0:
                    for j in range(B):
                        if not isfinite(ll_blk[i, j]):
                            rc = -1
                            break
                if rc != 0:
                    for j in range(B):
                        v0 = _mapForwardLogDist(
                            &Z[i, 0], p, &c[0], &use[0], &q_ind[q_idx, 0], &dist[0], b_ts[j],
                            &work[t, 0], W, K,
                        )
                        ll_blk[i, j] = v0
                        if not isfinite(v0):
                            bad |= 1
        if bad:
            raise ValueError("No supported HMM path for dating")
        # Deterministic haplotype-order reduction independent of thread count
        with nogil:
            for j in range(B):
                acc = 0.0
                for i in range(N):
                    acc = acc + ll_blk[i, j]
                out[safe_idx[a0 + j]] = acc
        a0 += B

    # Evaluate unsafe dates in log space with precomputed log(P) and per-window step tables
    if n_unsafe > 0:
        log_p = np.empty(p_len)
        for i in prange(p_len, nogil=True, schedule="static", use_threads_if=p_len >= 16384):
            pv = P[i]
            log_p[i] = log(pv) if pv > 0.0 else -INFINITY
        log_p_ptr = &log_p[0] if p_len > 0 else NULL
        step_a = np.empty(W)
        step_ls = np.empty(W)
        for j in range(n_unsafe):
            idx = unsafe_idx[j]
            tj = ts[idx]
            step_a[0] = 0.0
            step_ls[0] = -INFINITY
            for w in prange(1, W, nogil=True, schedule="static", use_threads_if=W >= 16384):
                aw = dist[w] * tj
                step_a[w] = aw
                sv = -expm1(-aw)
                step_ls[w] = log(sv) if sv > 0.0 else -INFINITY
            for i in prange(N, nogil=True, schedule="static", num_threads=nt):
                t = threadid()
                q_idx = (i >> 1) if diploid else i
                v0 = _mapForwardLogPrecomp(
                    &Z[i, 0], log_p_ptr, &c[0], &use[0], &q_ind[q_idx, 0],
                    &step_a[0], &step_ls[0], &work[t, 0], W, K,
                )
                ll_blk[i, 0] = v0
                if not isfinite(v0):
                    bad |= 1
            if bad:
                raise ValueError("No supported HMM path for dating")
            with nogil:
                acc = 0.0
                for i in range(N):
                    acc = acc + ll_blk[i, 0]
                out[idx] = acc
    return np.asarray(out)


### Count observed assignments once for convergence scaling and empty samples
def observations(const u8[:, ::1] Z, const u8[::1] use):
    cdef:
        Py_ssize_t W = Z.shape[0], N = Z.shape[1] // 2, i, w, t
        Py_ssize_t nt = max(1, min(N, omp.omp_get_max_threads()))
    if Z.shape[1] % 2 or use.shape[0] != W:
        raise ValueError("Invalid observation dimensions")
    cdef i64[::1] obs = np.zeros(N, np.int64)
    for t in prange(nt, nogil=True, schedule="static", num_threads=nt):
        for w in range(W):
            if use[w]:
                for i in range(N * t // nt, N * (t + 1) // nt):
                    obs[i] += (Z[w, 2 * i] != 255) + (Z[w, 2 * i + 1] != 255)
    return np.asarray(obs)


### Precompute sum_{base > 0} base * log(base) deterministically across fixed blocks
def baseEntropy(const f64[::1] base):
    cdef:
        Py_ssize_t n = base.shape[0], a, b, nb, a0, a1
        f64 value = 0.0, b_val
        f64[::1] blk
    if n == 0:
        return 0.0
    if n >= 16384:
        nb = (n + 4095) // 4096
        blk = np.empty(nb, dtype=np.float64)
        for b in prange(nb, nogil=True, schedule="static"):
            a0 = b * 4096
            a1 = n if a0 + 4096 > n else a0 + 4096
            b_val = 0.0
            for a in range(a0, a1):
                if base[a] > 0:
                    b_val = b_val + base[a] * log(base[a])
            blk[b] = b_val
        with nogil:
            for b in range(nb):
                value += blk[b]
    else:
        with nogil:
            for a in range(n):
                if base[a] > 0:
                    value += base[a] * log(base[a])
    return value


### Log prior relative to its mode: -mass * KL(base || current)
def penalty(
    const f64[::1] base,
    const f64[::1] p,
    f64 mass,
    const f64[::1] logs = None,
    base_ent = None,
):
    cdef:
        Py_ssize_t n = base.shape[0], a, b, nb, a0, a1
        f64 value = 0.0, b_val, ent = 0.0
        bint has_ent = base_ent is not None
        const f64* log_ptr = NULL
    if (
        n != p.shape[0]
        or (logs is not None and logs.shape[0] != n)
        or not isfinite(mass)
        or mass < 0
    ):
        raise ValueError("Invalid prior dimensions or mass")
    if mass == 0 or n == 0:
        return 0.0
    if has_ent:
        ent = float(base_ent)
    log_ptr = &logs[0] if logs is not None else NULL
    cdef f64[::1] blk
    if n >= 16384:
        nb = (n + 4095) // 4096
        blk = np.empty(nb, dtype=np.float64)
        for b in prange(nb, nogil=True, schedule="static"):
            a0 = b * 4096
            a1 = n if a0 + 4096 > n else a0 + 4096
            b_val = 0.0
            for a in range(a0, a1):
                if base[a] > 0:
                    if p[a] <= 0:
                        b_val = -INFINITY
                        break
                    if has_ent:
                        b_val = b_val + base[a] * (log_ptr[a] if log_ptr != NULL else log(p[a]))
                    else:
                        b_val = b_val + base[a] * (
                            (log_ptr[a] if log_ptr != NULL else log(p[a])) - log(base[a])
                        )
            blk[b] = b_val
        with nogil:
            for b in range(nb):
                if blk[b] == -INFINITY:
                    value = -INFINITY
                    break
                value += blk[b]
    else:
        with nogil:
            for a in range(n):
                if base[a] > 0:
                    if p[a] <= 0:
                        value = -INFINITY
                        break
                    if has_ent:
                        value += base[a] * (log_ptr[a] if log_ptr != NULL else log(p[a]))
                    else:
                        value += base[a] * (
                            (log_ptr[a] if log_ptr != NULL else log(p[a])) - log(base[a])
                        )
    if has_ent and value != -INFINITY:
        value -= ent
    return mass * value


cdef inline void _refinePWin(
    const f64* base,
    const f64* counts,
    f64* P,
    Py_ssize_t a0,
    Py_ssize_t a1,
    Py_ssize_t K,
    f64 mass,
) noexcept nogil:
    cdef:
        f64[256] tot_a
        f64[256] inv_a
        u8[256] mode_a
        Py_ssize_t a, k, off
        f64 denom
    for k in range(K):
        tot_a[k] = 0.0
    for a in range(a0, a1):
        off = a * K
        for k in range(K):
            tot_a[k] += counts[off + k]
    for k in range(K):
        if tot_a[k] > 0.0:
            denom = tot_a[k] + mass
            if denom >= 1e-300:
                inv_a[k] = 1.0 / denom
                mode_a[k] = 1
            else:
                inv_a[k] = denom
                mode_a[k] = 2
        else:
            inv_a[k] = 0.0
            mode_a[k] = 0
    if mass > 0.0:
        for a in range(a0, a1):
            off = a * K
            for k in range(K):
                if mode_a[k] == 1:
                    P[off + k] = (counts[off + k] + mass * base[off + k]) * inv_a[k]
                elif mode_a[k] == 2:
                    P[off + k] = (counts[off + k] + mass * base[off + k]) / inv_a[k]
                else:
                    P[off + k] = base[off + k]
    else:
        for a in range(a0, a1):
            off = a * K
            for k in range(K):
                if mode_a[k] == 1:
                    P[off + k] = counts[off + k] * inv_a[k]
                elif mode_a[k] == 2:
                    P[off + k] = counts[off + k] / inv_a[k]
                else:
                    P[off + k] = base[off + k]


### Normalize emission counts with optional prior mass
def refineP(
    const f64[::1] base,
    const f64[::1] counts,
    const i64[::1] c,
    Py_ssize_t K,
    f64 mass,
    f64[::1] out = None,
):
    cdef:
        Py_ssize_t W = c.shape[0] - 1, w, k, a
        f64 total, denom, inv
        f64[::1] P
    if (
        not _offsetsValid(c)
        or K < 1
        or counts.shape[0] != base.shape[0]
        or base.shape[0] != c[W] * K
        or not isfinite(mass)
        or mass < 0
    ):
        raise ValueError("Invalid refinement counts or prior mass")
    if out is not None:
        if out.shape[0] != base.shape[0]:
            raise ValueError("Invalid refinement output buffer dimensions")
        P = out
    else:
        P = np.empty(base.shape[0])
    if K <= 256:
        for w in prange(W, nogil=True, schedule="static"):
            if c[w + 1] > c[w]:
                _refinePWin(&base[0], &counts[0], &P[0], c[w], c[w + 1], K, mass)
    else:
        for w in prange(W, nogil=True, schedule="static"):
            for k in range(K):
                total = 0
                for a in range(c[w], c[w + 1]):
                    total = total + counts[a * K + k]
                if total > 0:
                    denom = total + mass
                    if denom >= 1e-300:
                        inv = 1.0 / denom
                        if mass > 0:
                            for a in range(c[w], c[w + 1]):
                                P[a * K + k] = (counts[a * K + k] + mass * base[a * K + k]) * inv
                        else:
                            for a in range(c[w], c[w + 1]):
                                P[a * K + k] = counts[a * K + k] * inv
                    elif mass > 0:
                        for a in range(c[w], c[w + 1]):
                            P[a * K + k] = (counts[a * K + k] + mass * base[a * K + k]) / denom
                    else:
                        for a in range(c[w], c[w + 1]):
                            P[a * K + k] = counts[a * K + k] / denom
                else:
                    for a in range(c[w], c[w + 1]):
                        P[a * K + k] = base[a * K + k]
    return np.asarray(P)


### Correct reciprocal phase switches in pairs of haplotypes
def phaseCorrect(
    u8[:, ::1] D,
    Py_ssize_t dist,
    f64[:, ::1] L = None,
    Py_ssize_t beg = 0,
    Py_ssize_t end = -1,
):
    cdef:
        Py_ssize_t N = D.shape[0] // 2
        Py_ssize_t W = D.shape[1]
        Py_ssize_t i, j
        i64 n_fix = 0
    if end == -1:
        end = W
    if dist < 0:
        raise ValueError("Phase correction distance must be nonnegative")
    if D.shape[0] % 2 or W < 1 or not 0 <= beg < end <= W:
        raise ValueError("Phase correction requires paired haplotypes and nonempty windows")
    if L is not None and (L.shape[0] != D.shape[0] or L.shape[1] != W):
        raise ValueError("Phase confidence and path dimensions differ")
    cdef:
        f64* l_ptr = &L[0, 0] if (L is not None and N > 0) else NULL
    for i in prange(N, nogil=True, schedule="static"):
        j = 2 * i
        n_fix += hapla_phase_correct_pair(
            &D[j, 0], &D[j + 1, 0],
            l_ptr + j * W if l_ptr != NULL else NULL,
            l_ptr + (j + 1) * W if l_ptr != NULL else NULL,
            beg, end, dist,
        )
    return n_fix


### Format text output in parallel bounded buffers without Python objects per value
def writeRows(int fd, const u8[:, ::1] D = None, const f64[:, ::1] P = None, dict work = None):
    cdef:
        Py_ssize_t N, W, i, w, nt, rows_per_thr, stride, r0, active, t, rb, re
        Py_ssize_t max_val, row_cap, buf_bytes, w_chunk, w_base, wb, we
        size_t n = 0, size = 1024 * 1024
        int copy, error = 0, t_err
        FILE* out
    if (D is None) == (P is None):
        raise ValueError("Provide either paths or posterior confidence for output")
    N, W = (D.shape[0], D.shape[1]) if D is not None else (P.shape[0], P.shape[1])
    copy = dup(fd)
    if copy < 0:
        raise OSError("Cannot duplicate local ancestry output handle")
    out = fdopen(copy, "a")
    if out == NULL:
        close(copy)
        raise OSError("Cannot open local ancestry output stream")
    nt = omp.omp_get_max_threads() if N > 0 else 1
    max_val = 4 if D is not None else 20
    row_cap = W * max_val + 4
    cdef:
        u8[::1] stream_buf
        u8[:, ::1] tbufs
        Py_ssize_t[::1] tlens
        int[::1] terrs
        const u8* d_ptr = &D[0, 0] if (D is not None and N > 0 and W > 0) else NULL
        const f64* p_ptr = &P[0, 0] if (P is not None and N > 0 and W > 0) else NULL
        size_t out_len = 0
        unsigned int val
    try:
        if W > 0 and N * W >= 65536 and row_cap <= 4 * 1024 * 1024:
            nt = min(N, nt)
            rows_per_thr = max(1, min(128, (4 * 1024 * 1024) // row_cap))
            buf_bytes = rows_per_thr * row_cap + 32
            tbufs = _growBuf(work, "wbuf", (nt, buf_bytes), np.uint8)
            tlens = np.empty(nt, np.intp)
            terrs = np.zeros(nt, np.int32)
            stride = nt * rows_per_thr
            for r0 in range(0, N, stride):
                active = min(nt, (N - r0 + rows_per_thr - 1) // rows_per_thr)
                if active > 1:
                    for t in prange(active, nogil=True, schedule="static", num_threads=active):
                        rb = r0 + t * rows_per_thr
                        re = N if rb + rows_per_thr > N else rb + rows_per_thr
                        if d_ptr != NULL:
                            tlens[t] = <Py_ssize_t>hapla_fmt_u8_rows(d_ptr, rb, re, W, &tbufs[t, 0])
                            terrs[t] = 0
                        else:
                            out_len = 0
                            t_err = hapla_fmt_f64_rows(p_ptr, rb, re, W, &tbufs[t, 0], &out_len)
                            tlens[t] = <Py_ssize_t>out_len
                            terrs[t] = t_err
                else:
                    with nogil:
                        rb = r0
                        re = N if rb + rows_per_thr > N else rb + rows_per_thr
                        if d_ptr != NULL:
                            tlens[0] = <Py_ssize_t>hapla_fmt_u8_rows(d_ptr, rb, re, W, &tbufs[0, 0])
                            terrs[0] = 0
                        else:
                            out_len = 0
                            t_err = hapla_fmt_f64_rows(p_ptr, rb, re, W, &tbufs[0, 0], &out_len)
                            tlens[0] = <Py_ssize_t>out_len
                            terrs[0] = t_err
                with nogil:
                    for t in range(active):
                        if terrs[t]:
                            error = 1
                            break
                        if (
                            tlens[t]
                            and fwrite(&tbufs[t, 0], 1, <size_t>tlens[t], out) != <size_t>tlens[t]
                        ):
                            error = 1
                            break
                if error:
                    break
        elif W > 0 and N > 0 and row_cap > 4 * 1024 * 1024 and nt > 1:
            w_chunk = max(1, (4 * 1024 * 1024 - 64) // max_val)
            buf_bytes = w_chunk * max_val + 64
            tbufs = _growBuf(work, "wbuf", (nt, buf_bytes), np.uint8)
            tlens = np.empty(nt, np.intp)
            terrs = np.zeros(nt, np.int32)
            stride = nt * w_chunk
            for i in range(N):
                for w_base in range(0, W, stride):
                    active = min(nt, (W - w_base + w_chunk - 1) // w_chunk)
                    if active > 1:
                        for t in prange(active, nogil=True, schedule="static", num_threads=active):
                            wb = w_base + t * w_chunk
                            we = W if wb + w_chunk > W else wb + w_chunk
                            if d_ptr != NULL:
                                tlens[t] = <Py_ssize_t>hapla_fmt_u8_cols(
                                    d_ptr + i * W, wb, we, W, &tbufs[t, 0]
                                )
                                terrs[t] = 0
                            else:
                                out_len = 0
                                t_err = hapla_fmt_f64_cols(
                                    p_ptr + i * W, wb, we, W, &tbufs[t, 0], &out_len
                                )
                                tlens[t] = <Py_ssize_t>out_len
                                terrs[t] = t_err
                    else:
                        with nogil:
                            wb = w_base
                            we = W if wb + w_chunk > W else wb + w_chunk
                            if d_ptr != NULL:
                                tlens[0] = <Py_ssize_t>hapla_fmt_u8_cols(
                                    d_ptr + i * W, wb, we, W, &tbufs[0, 0]
                                )
                                terrs[0] = 0
                            else:
                                out_len = 0
                                t_err = hapla_fmt_f64_cols(
                                    p_ptr + i * W, wb, we, W, &tbufs[0, 0], &out_len
                                )
                                tlens[0] = <Py_ssize_t>out_len
                                terrs[0] = t_err
                    with nogil:
                        for t in range(active):
                            if terrs[t]:
                                error = 1
                                break
                            if (
                                tlens[t]
                                and fwrite(&tbufs[t, 0], 1, <size_t>tlens[t], out)
                                != <size_t>tlens[t]
                            ):
                                error = 1
                                break
                    if error:
                        break
                if error:
                    break
        else:
            stream_buf = _growBuf(work, "sbuf", (size,), np.uint8)
            with nogil:
                for i in range(N):
                    for w in range(W):
                        if n > size - 64:
                            if fwrite(&stream_buf[0], 1, n, out) != n:
                                error = 1
                                break
                            n = 0
                        if D is not None:
                            val = D[i, w]
                            if val < 10:
                                stream_buf[n] = <u8>(48 + val)
                                n += 1
                            elif val < 100:
                                stream_buf[n] = <u8>(48 + val // 10)
                                stream_buf[n + 1] = <u8>(48 + val % 10)
                                n += 2
                            else:
                                stream_buf[n] = <u8>(48 + val // 100)
                                stream_buf[n + 1] = <u8>(48 + (val // 10) % 10)
                                stream_buf[n + 2] = <u8>(48 + val % 10)
                                n += 3
                        else:
                            if hapla_fmt_f64_val(P[i, w], &stream_buf[0], &n) != 0:
                                error = 1
                                break
                        stream_buf[n] = 10 if w + 1 == W else 32
                        n += 1
                    if error:
                        break
                if n and not error and fwrite(&stream_buf[0], 1, n, out) != n:
                    error = 1
        with nogil:
            if fclose(out) != 0:
                error = 1
            out = NULL
    finally:
        if out != NULL:
            fclose(out)
    if error:
        raise OSError("Failed to write local ancestry output")


### Accumulate deterministic run autocovariances over one chromosome region in parallel
def tauRegion(
    const u8[:, ::1] Z,
    const f64[::1] table,
    const u8[:, ::1] D,
    const i64[::1] c,
    const u8[::1] use,
    Py_ssize_t beg,
    Py_ssize_t end,
    Py_ssize_t K,
    Py_ssize_t L,
    f64[::1] num,
    f64[::1] den,
    Py_ssize_t threads = 1,
):
    cdef:
        Py_ssize_t H = Z.shape[0], W_full = Z.shape[1], W = end - beg
        Py_ssize_t nt, h, lag, fft_len = 0, h0, h1, h_blk, s, e, min_len
        int bad = 0, any_run = 0
        i64 total_runs = 0, r
        u8 cur
    if K > 255:
        raise ValueError("Invalid ancestry count for autocovariance")
    if K < 2 or L < 1 or W < 3 * L or H < 1:
        return 0
    if (
        D.shape[0] != H or D.shape[1] != W_full
        or not 0 <= beg < end <= W_full
        or c.shape[0] != W_full + 1 or use.shape[0] != W_full or not _offsetsValid(c)
        or table.shape[0] != c[W_full] * K
        or num.shape[0] != L + 1 or den.shape[0] != L + 1
    ):
        raise ValueError("Invalid autocovariance region dimensions")
    cdef const f64* tbl_ptr = &table[0] if table.shape[0] else NULL
    nt = max(1, min(H, min(threads, omp.omp_get_max_threads())))
    min_len = 3 * L
    for h in prange(H, nogil=True, schedule="static", num_threads=nt):
        s = beg
        while s < end:
            cur = D[h, s]
            e = s + 1
            while e < end and D[h, e] == cur:
                e = e + 1
            if e - s >= min_len:
                any_run |= 1
                break
            s = e
    if not any_run:
        return 0
    if L > 128:
        fft_len = 1
        while fft_len < W + L:
            fft_len <<= 1
    h_blk = max(nt, min(H, max(<Py_ssize_t>1, (4 * 1024 * 1024) // (L + 1))))
    cdef:
        f64[::1] num_acc = np.zeros(L + 1, dtype=np.float64)
        f64[::1] den_acc = np.zeros(L + 1, dtype=np.float64)
        f64[:, ::1] num_h = np.empty((h_blk, L + 1), dtype=np.float64)
        f64[:, ::1] den_h = np.empty((h_blk, L + 1), dtype=np.float64)
        i64[::1] runs_h = np.empty(h_blk, dtype=np.int64)
        f64[:, ::1] x_buf = np.empty((nt, W), dtype=np.float64)
        f64[:, ::1] fft_re = np.empty((nt, fft_len), dtype=np.float64) if fft_len else None
        f64[:, ::1] fft_im = np.empty((nt, fft_len), dtype=np.float64) if fft_len else None
        f64[::1] tw_re = None
        f64[::1] tw_im = None
        f64* re_base = &fft_re[0, 0] if fft_len else NULL
        f64* im_base = &fft_im[0, 0] if fft_len else NULL
        const f64* tw_re_ptr = NULL
        const f64* tw_im_ptr = NULL
        Py_ssize_t t, cur_h
    if fft_len:
        ang = -2.0 * np.pi / fft_len * np.arange(fft_len // 2, dtype=np.float64)
        tw_re = np.ascontiguousarray(np.cos(ang), dtype=np.float64)
        tw_im = np.ascontiguousarray(np.sin(ang), dtype=np.float64)
        tw_re_ptr = &tw_re[0]
        tw_im_ptr = &tw_im[0]
    for h0 in range(0, H, h_blk):
        h1 = H if h0 + h_blk > H else h0 + h_blk
        cur_h = h1 - h0
        for h in prange(cur_h, nogil=True, schedule="dynamic", num_threads=nt):
            t = threadid()
            memset(&num_h[h, 0], 0, <size_t>(L + 1) * sizeof(f64))
            memset(&den_h[h, 0], 0, <size_t>(L + 1) * sizeof(f64))
            r = hapla_tau_hap(
                &Z[h0 + h, 0], &D[h0 + h, 0], &use[0], &c[0], tbl_ptr,
                beg, W, K, L,
                &x_buf[t, 0],
                re_base + t * fft_len if fft_len else NULL,
                im_base + t * fft_len if fft_len else NULL,
                tw_re_ptr, tw_im_ptr, fft_len,
                &num_h[h, 0], &den_h[h, 0],
            )
            if r < 0:
                bad |= 1
                runs_h[h] = 0
            else:
                runs_h[h] = r
        if bad:
            raise ValueError("Observed cluster assignment outside window range")
        # Sum haplotypes sequentially so the pooled estimate is independent of threads
        with nogil:
            for h in range(cur_h):
                if runs_h[h] > 0:
                    total_runs += runs_h[h]
                    for lag in range(L + 1):
                        num_acc[lag] += num_h[h, lag]
                        den_acc[lag] += den_h[h, lag]
    with nogil:
        for lag in range(L + 1):
            num[lag] += num_acc[lag]
            den[lag] += den_acc[lag]
    return int(total_runs)
