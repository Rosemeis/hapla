# cython: language_level=3
# cython: boundscheck=False, wraparound=False, initializedcheck=False
# cython: cdivision=True
"""Linear-time ancestry HMMs, bounded scratch, and independent haplotype fits."""

__author__ = "Jonas Meisner"

import numpy as np

cimport openmp as omp
from cython.parallel cimport prange, threadid
from libc.math cimport INFINITY, exp, expm1, fabs, isfinite, log, log1p
from libc.stdint cimport int64_t, uint8_t, uint32_t
from libc.stdio cimport FILE, fclose, fdopen, fwrite
from libc.string cimport memset
from posix.unistd cimport close, dup

ctypedef uint8_t u8
ctypedef uint32_t u32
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

    #if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 199901L
    #define HAPLA_RESTRICT restrict
    #elif defined(__GNUC__) || defined(_MSC_VER)
    #define HAPLA_RESTRICT __restrict
    #else
    #define HAPLA_RESTRICT
    #endif

    static const char HAPLA_DIGITS2[201] =
        "0001020304050607080910111213141516171819"
        "2021222324252627282930313233343536373839"
        "4041424344454647484950515253545556575859"
        "6061626364656667686970717273747576777879"
        "8081828384858687888990919293949596979899";

    // Cache-blocked 32x32 byte transpose for a vertical slice [h0, h1)
    static inline void hapla_transpose_u8_strip(
        const uint8_t *HAPLA_RESTRICT Z,
        int64_t W,
        int64_t N_cols,
        int64_t h0,
        int64_t h1,
        uint8_t *HAPLA_RESTRICT out,
        int64_t out_row0
    ) {
        uint8_t tile[32][32];
        int64_t nh = h1 - h0;
        for (int64_t w0 = 0; w0 < W; w0 += 32) {
            int64_t nw = W - w0;
            if (nw > 32) nw = 32;
            for (int64_t dw = 0; dw < nw; dw++) {
                const uint8_t *src = Z + (w0 + dw) * N_cols + h0;
                for (int64_t dh = 0; dh < nh; dh++) {
                    tile[dh][dw] = src[dh];
                }
            }
            for (int64_t dh = 0; dh < nh; dh++) {
                memcpy(out + (out_row0 + dh) * W + w0, tile[dh], (size_t)nw);
            }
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

    // Register-blocked constant-alpha probability-space forward/backward for small K
    #define HAPLA_DEFINE_FB_CONST(K)                                                        \
    static inline double hapla_fb_const_k##K(                                               \
        const double *HAPLA_RESTRICT S,                                                     \
        double shift_sum,                                                                   \
        double *HAPLA_RESTRICT scale,                                                       \
        double *HAPLA_RESTRICT F,                                                           \
        const double *HAPLA_RESTRICT q,                                                     \
        const double *G_in,                                                                 \
        double *G_out,                                                                      \
        double *HAPLA_RESTRICT count,                                                       \
        uint8_t *HAPLA_RESTRICT D_out,                                                      \
        double *HAPLA_RESTRICT P_out,                                                       \
        const uint8_t *HAPLA_RESTRICT act,                                                  \
        int64_t W,                                                                          \
        double e,                                                                           \
        double s,                                                                           \
        double weight,                                                                      \
        int first                                                                           \
    ) {                                                                                     \
        double ql[K], sq[K], f[K];                                                          \
        for (int k = 0; k < K; k++) {                                                       \
            ql[k] = q[k];                                                                   \
            sq[k] = s * ql[k];                                                              \
        }                                                                                   \
        double norm = 0.0;                                                                  \
        for (int k = 0; k < K; k++) {                                                       \
            f[k] = S[k] * ql[k];                                                            \
            norm += f[k];                                                                   \
        }                                                                                   \
        if (!(norm > 0.0)) return -INFINITY;                                                \
        double ll = 0.0;                                                                    \
        double prod = norm;                                                                 \
        if (prod < 1e-100) {                                                                \
            ll += log(prod);                                                                \
            prod = 1.0;                                                                     \
        }                                                                                   \
        double inv = 1.0 / norm;                                                            \
        for (int k = 0; k < K; k++) f[k] *= inv;                                            \
        if (G_out == NULL && D_out == NULL) {                                               \
            for (int64_t w = 1; w < W; w++) {                                               \
                const double *HAPLA_RESTRICT sw = S + w * K;                                \
                norm = 0.0;                                                                 \
                for (int k = 0; k < K; k++) {                                               \
                    f[k] = sw[k] * (e * f[k] + sq[k]);                                      \
                    norm += f[k];                                                           \
                }                                                                           \
                if (!(norm > 0.0)) return -INFINITY;                                        \
                prod *= norm;                                                               \
                if (prod < 1e-100) {                                                        \
                    ll += log(prod);                                                        \
                    prod = 1.0;                                                             \
                }                                                                           \
                inv = 1.0 / norm;                                                           \
                for (int k = 0; k < K; k++) f[k] *= inv;                                    \
            }                                                                               \
            return shift_sum + (ll + log(prod));                                            \
        }                                                                                   \
        scale[0] = inv;                                                                     \
        for (int k = 0; k < K; k++) F[k] = f[k];                                            \
        for (int64_t w = 1; w < W; w++) {                                                   \
            const double *HAPLA_RESTRICT sw = S + w * K;                                    \
            double *HAPLA_RESTRICT fw = F + w * K;                                          \
            norm = 0.0;                                                                     \
            for (int k = 0; k < K; k++) {                                                   \
                f[k] = sw[k] * (e * f[k] + sq[k]);                                          \
                norm += f[k];                                                               \
            }                                                                               \
            if (!(norm > 0.0)) return -INFINITY;                                            \
            prod *= norm;                                                                   \
            if (prod < 1e-100) {                                                            \
                ll += log(prod);                                                            \
                prod = 1.0;                                                                 \
            }                                                                               \
            inv = 1.0 / norm;                                                               \
            scale[w] = inv;                                                                 \
            for (int k = 0; k < K; k++) {                                                   \
                f[k] *= inv;                                                                \
                fw[k] = f[k];                                                               \
            }                                                                               \
        }                                                                                   \
        ll = shift_sum + (ll + log(prod));                                                  \
        double b[K], v[K], qv[K];                                                           \
        for (int k = 0; k < K; k++) b[k] = 1.0;                                             \
        if (D_out != NULL) {                                                                \
            if (first) {                                                                    \
                for (int64_t w = W - 1; w >= 1; w--) {                                      \
                    const double *HAPLA_RESTRICT fw = F + w * K;                            \
                    const double *HAPLA_RESTRICT sw = S + w * K;                            \
                    double best = weight * (fw[0] * b[0]);                                  \
                    int dst = 0;                                                            \
                    double v0 = sw[0] * b[0];                                               \
                    v[0] = v0;                                                              \
                    double total = ql[0] * v0;                                              \
                    for (int k = 1; k < K; k++) {                                           \
                        double val = weight * (fw[k] * b[k]);                               \
                        if (val > best) { best = val; dst = k; }                            \
                        double vk = sw[k] * b[k];                                           \
                        v[k] = vk;                                                          \
                        total += ql[k] * vk;                                                \
                    }                                                                       \
                    D_out[w] = act != NULL ? act[dst] : (uint8_t)dst;                       \
                    if (P_out != NULL) P_out[w] = best;                                     \
                    inv = scale[w];                                                         \
                    double e_inv = e * inv;                                                 \
                    double st_inv = (s * total) * inv;                                      \
                    for (int k = 0; k < K; k++) b[k] = e_inv * v[k] + st_inv;               \
                }                                                                           \
                double best = weight * (F[0] * b[0]);                                       \
                int dst = 0;                                                                \
                for (int k = 1; k < K; k++) {                                               \
                    double val = weight * (F[k] * b[k]);                                    \
                    if (val > best) { best = val; dst = k; }                                \
                }                                                                           \
                D_out[0] = act != NULL ? act[dst] : (uint8_t)dst;                           \
                if (P_out != NULL) P_out[0] = best;                                         \
            } else {                                                                        \
                for (int64_t w = W - 1; w >= 1; w--) {                                      \
                    const double *HAPLA_RESTRICT fw = F + w * K;                            \
                    const double *HAPLA_RESTRICT sw = S + w * K;                            \
                    const double *HAPLA_RESTRICT gi = G_in + w * K;                         \
                    double best = gi[0] + weight * (fw[0] * b[0]);                          \
                    int dst = 0;                                                            \
                    double v0 = sw[0] * b[0];                                               \
                    v[0] = v0;                                                              \
                    double total = ql[0] * v0;                                              \
                    for (int k = 1; k < K; k++) {                                           \
                        double val = gi[k] + weight * (fw[k] * b[k]);                       \
                        if (val > best) { best = val; dst = k; }                            \
                        double vk = sw[k] * b[k];                                           \
                        v[k] = vk;                                                          \
                        total += ql[k] * vk;                                                \
                    }                                                                       \
                    D_out[w] = act != NULL ? act[dst] : (uint8_t)dst;                       \
                    if (P_out != NULL) P_out[w] = best;                                     \
                    inv = scale[w];                                                         \
                    double e_inv = e * inv;                                                 \
                    double st_inv = (s * total) * inv;                                      \
                    for (int k = 0; k < K; k++) b[k] = e_inv * v[k] + st_inv;               \
                }                                                                           \
                double best = G_in[0] + weight * (F[0] * b[0]);                             \
                int dst = 0;                                                                \
                for (int k = 1; k < K; k++) {                                               \
                    double val = G_in[k] + weight * (F[k] * b[k]);                          \
                    if (val > best) { best = val; dst = k; }                                \
                }                                                                           \
                D_out[0] = act != NULL ? act[dst] : (uint8_t)dst;                           \
                if (P_out != NULL) P_out[0] = best;                                         \
            }                                                                               \
            return ll;                                                                      \
        }                                                                                   \
        if (count != NULL) {                                                                \
            double c_acc[K];                                                                \
            for (int k = 0; k < K; k++) c_acc[k] = 0.0;                                     \
            double ws = weight * s;                                                         \
            if (first) {                                                                    \
                for (int64_t w = W - 1; w >= 1; w--) {                                      \
                    const double *HAPLA_RESTRICT fw = F + w * K;                            \
                    const double *HAPLA_RESTRICT sw = S + w * K;                            \
                    double *HAPLA_RESTRICT go = G_out + w * K;                              \
                    double total = 0.0;                                                     \
                    for (int k = 0; k < K; k++) {                                           \
                        go[k] = weight * (fw[k] * b[k]);                                    \
                        double vk = sw[k] * b[k];                                           \
                        double qvk = ql[k] * vk;                                            \
                        v[k] = vk;                                                          \
                        qv[k] = qvk;                                                        \
                        total += qvk;                                                       \
                    }                                                                       \
                    inv = scale[w];                                                         \
                    double ws_inv = ws * inv;                                               \
                    double e_inv = e * inv;                                                 \
                    double st_inv = (s * total) * inv;                                      \
                    for (int k = 0; k < K; k++) {                                           \
                        c_acc[k] += ws_inv * qv[k];                                         \
                        b[k] = e_inv * v[k] + st_inv;                                       \
                    }                                                                       \
                }                                                                           \
                for (int k = 0; k < K; k++) {                                               \
                    double val = weight * (F[k] * b[k]);                                    \
                    G_out[k] = val;                                                         \
                    count[k] += c_acc[k] + val;                                             \
                }                                                                           \
            } else {                                                                        \
                for (int64_t w = W - 1; w >= 1; w--) {                                      \
                    const double *HAPLA_RESTRICT fw = F + w * K;                            \
                    const double *HAPLA_RESTRICT sw = S + w * K;                            \
                    const double *gi = G_in + w * K;                                        \
                    double *go = G_out + w * K;                                             \
                    double total = 0.0;                                                     \
                    for (int k = 0; k < K; k++) {                                           \
                        go[k] = gi[k] + weight * (fw[k] * b[k]);                            \
                        double vk = sw[k] * b[k];                                           \
                        double qvk = ql[k] * vk;                                            \
                        v[k] = vk;                                                          \
                        qv[k] = qvk;                                                        \
                        total += qvk;                                                       \
                    }                                                                       \
                    inv = scale[w];                                                         \
                    double ws_inv = ws * inv;                                               \
                    double e_inv = e * inv;                                                 \
                    double st_inv = (s * total) * inv;                                      \
                    for (int k = 0; k < K; k++) {                                           \
                        c_acc[k] += ws_inv * qv[k];                                         \
                        b[k] = e_inv * v[k] + st_inv;                                       \
                    }                                                                       \
                }                                                                           \
                for (int k = 0; k < K; k++) {                                               \
                    double val = weight * (F[k] * b[k]);                                    \
                    G_out[k] = G_in[k] + val;                                               \
                    count[k] += c_acc[k] + val;                                             \
                }                                                                           \
            }                                                                               \
        } else {                                                                            \
            if (first) {                                                                    \
                for (int64_t w = W - 1; w >= 1; w--) {                                      \
                    const double *HAPLA_RESTRICT fw = F + w * K;                            \
                    const double *HAPLA_RESTRICT sw = S + w * K;                            \
                    double *HAPLA_RESTRICT go = G_out + w * K;                              \
                    double total = 0.0;                                                     \
                    for (int k = 0; k < K; k++) {                                           \
                        go[k] = weight * (fw[k] * b[k]);                                    \
                        double vk = sw[k] * b[k];                                           \
                        v[k] = vk;                                                          \
                        total += ql[k] * vk;                                                \
                    }                                                                       \
                    inv = scale[w];                                                         \
                    double e_inv = e * inv;                                                 \
                    double st_inv = (s * total) * inv;                                      \
                    for (int k = 0; k < K; k++) b[k] = e_inv * v[k] + st_inv;               \
                }                                                                           \
                for (int k = 0; k < K; k++) G_out[k] = weight * (F[k] * b[k]);              \
            } else {                                                                        \
                for (int64_t w = W - 1; w >= 1; w--) {                                      \
                    const double *HAPLA_RESTRICT fw = F + w * K;                            \
                    const double *HAPLA_RESTRICT sw = S + w * K;                            \
                    const double *gi = G_in + w * K;                                        \
                    double *go = G_out + w * K;                                             \
                    double total = 0.0;                                                     \
                    for (int k = 0; k < K; k++) {                                           \
                        go[k] = gi[k] + weight * (fw[k] * b[k]);                            \
                        double vk = sw[k] * b[k];                                           \
                        v[k] = vk;                                                          \
                        total += ql[k] * vk;                                                \
                    }                                                                       \
                    inv = scale[w];                                                         \
                    double e_inv = e * inv;                                                 \
                    double st_inv = (s * total) * inv;                                      \
                    for (int k = 0; k < K; k++) b[k] = e_inv * v[k] + st_inv;               \
                }                                                                           \
                for (int k = 0; k < K; k++) G_out[k] = G_in[k] + weight * (F[k] * b[k]);    \
            }                                                                               \
        }                                                                                   \
        return ll;                                                                          \
    }

    HAPLA_DEFINE_FB_CONST(2)
    HAPLA_DEFINE_FB_CONST(3)
    HAPLA_DEFINE_FB_CONST(4)
    HAPLA_DEFINE_FB_CONST(5)
    HAPLA_DEFINE_FB_CONST(6)
    HAPLA_DEFINE_FB_CONST(7)
    HAPLA_DEFINE_FB_CONST(8)

    // Generic constant-alpha probability-space forward/backward for K > 8
    static inline double hapla_fb_const_gen(
        const double *HAPLA_RESTRICT S,
        double shift_sum,
        double *HAPLA_RESTRICT scale,
        double *HAPLA_RESTRICT F,
        const double *HAPLA_RESTRICT q,
        const double *G_in,
        double *G_out,
        double *HAPLA_RESTRICT count,
        uint8_t *HAPLA_RESTRICT D_out,
        double *HAPLA_RESTRICT P_out,
        const uint8_t *HAPLA_RESTRICT act,
        int64_t W,
        int64_t K,
        double e,
        double s,
        double weight,
        int first
    ) {
        double ql[256], sq[256], f[256];
        double norm = 0.0;
        for (int64_t k = 0; k < K; k++) {
            ql[k] = q[k];
            sq[k] = s * ql[k];
            f[k] = S[k] * ql[k];
            norm += f[k];
        }
        if (!(norm > 0.0)) return -INFINITY;
        double ll = 0.0;
        double prod = norm;
        if (prod < 1e-100) {
            ll += log(prod);
            prod = 1.0;
        }
        double inv = 1.0 / norm;
        for (int64_t k = 0; k < K; k++) f[k] *= inv;
        if (G_out == NULL && D_out == NULL) {
            for (int64_t w = 1; w < W; w++) {
                const double *HAPLA_RESTRICT sw = S + w * K;
                norm = 0.0;
                for (int64_t k = 0; k < K; k++) {
                    f[k] = sw[k] * (e * f[k] + sq[k]);
                    norm += f[k];
                }
                if (!(norm > 0.0)) return -INFINITY;
                prod *= norm;
                if (prod < 1e-100) {
                    ll += log(prod);
                    prod = 1.0;
                }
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
            norm = 0.0;
            for (int64_t k = 0; k < K; k++) {
                f[k] = sw[k] * (e * f[k] + sq[k]);
                norm += f[k];
            }
            if (!(norm > 0.0)) return -INFINITY;
            prod *= norm;
            if (prod < 1e-100) {
                ll += log(prod);
                prod = 1.0;
            }
            inv = 1.0 / norm;
            scale[w] = inv;
            for (int64_t k = 0; k < K; k++) {
                f[k] *= inv;
                fw[k] = f[k];
            }
        }
        ll = shift_sum + (ll + log(prod));
        double b[256], v[256], qv[256], c_acc[256];
        for (int64_t k = 0; k < K; k++) {
            b[k] = 1.0;
            c_acc[k] = 0.0;
        }
        if (D_out != NULL) {
            for (int64_t w = W - 1; w >= 1; w--) {
                const double *HAPLA_RESTRICT fw = F + w * K;
                const double *HAPLA_RESTRICT sw = S + w * K;
                const double *gi = first ? NULL : (G_in + w * K);
                double best = first ? (weight * (fw[0] * b[0])) : (gi[0] + weight * (fw[0] * b[0]));
                int64_t dst = 0;
                double v0 = sw[0] * b[0];
                v[0] = v0;
                double total = ql[0] * v0;
                for (int64_t k = 1; k < K; k++) {
                    double term = weight * (fw[k] * b[k]);
                    double val = first ? term : (gi[k] + term);
                    if (val > best) { best = val; dst = k; }
                    double vk = sw[k] * b[k];
                    v[k] = vk;
                    total += ql[k] * vk;
                }
                D_out[w] = act != NULL ? act[dst] : (uint8_t)dst;
                if (P_out != NULL) P_out[w] = best;
                inv = scale[w];
                double e_inv = e * inv;
                double st_inv = (s * total) * inv;
                for (int64_t k = 0; k < K; k++) b[k] = e_inv * v[k] + st_inv;
            }
            double best = first ? (weight * (F[0] * b[0])) : (G_in[0] + weight * (F[0] * b[0]));
            int64_t dst = 0;
            for (int64_t k = 1; k < K; k++) {
                double val = first ? (weight * (F[k] * b[k])) : (G_in[k] + weight * (F[k] * b[k]));
                if (val > best) { best = val; dst = k; }
            }
            D_out[0] = act != NULL ? act[dst] : (uint8_t)dst;
            if (P_out != NULL) P_out[0] = best;
            return ll;
        }
        double ws = weight * s;
        for (int64_t w = W - 1; w >= 1; w--) {
            const double *HAPLA_RESTRICT fw = F + w * K;
            const double *HAPLA_RESTRICT sw = S + w * K;
            double *go = G_out + w * K;
            double total = 0.0;
            if (first) {
                for (int64_t k = 0; k < K; k++) {
                    go[k] = weight * (fw[k] * b[k]);
                    double vk = sw[k] * b[k];
                    double qvk = ql[k] * vk;
                    v[k] = vk;
                    qv[k] = qvk;
                    total += qvk;
                }
            } else {
                const double *gi = G_in + w * K;
                for (int64_t k = 0; k < K; k++) {
                    go[k] = gi[k] + weight * (fw[k] * b[k]);
                    double vk = sw[k] * b[k];
                    double qvk = ql[k] * vk;
                    v[k] = vk;
                    qv[k] = qvk;
                    total += qvk;
                }
            }
            inv = scale[w];
            double e_inv = e * inv;
            double st_inv = (s * total) * inv;
            if (count != NULL) {
                double ws_inv = ws * inv;
                for (int64_t k = 0; k < K; k++) {
                    c_acc[k] += ws_inv * qv[k];
                    b[k] = e_inv * v[k] + st_inv;
                }
            } else {
                for (int64_t k = 0; k < K; k++) b[k] = e_inv * v[k] + st_inv;
            }
        }
        if (first) {
            for (int64_t k = 0; k < K; k++) {
                double val = weight * (F[k] * b[k]);
                G_out[k] = val;
                if (count != NULL) count[k] += c_acc[k] + val;
            }
        } else {
            for (int64_t k = 0; k < K; k++) {
                double val = weight * (F[k] * b[k]);
                G_out[k] = G_in[k] + val;
                if (count != NULL) count[k] += c_acc[k] + val;
            }
        }
        return ll;
    }

    // Variable-distance probability-space forward/backward with underflow guard
    static inline double hapla_fb_var(
        const double *HAPLA_RESTRICT S,
        double shift_sum,
        double *HAPLA_RESTRICT scale,
        double *HAPLA_RESTRICT F,
        const double *HAPLA_RESTRICT q,
        const double *G_in,
        double *G_out,
        double *HAPLA_RESTRICT count,
        uint8_t *HAPLA_RESTRICT D_out,
        double *HAPLA_RESTRICT P_out,
        const uint8_t *HAPLA_RESTRICT act,
        int64_t W,
        int64_t K,
        double weight,
        int first,
        const double *HAPLA_RESTRICT step_e,
        const double *HAPLA_RESTRICT step_s,
        int64_t step_stride
    ) {
        double ql[256], f[256];
        double norm = 0.0;
        for (int64_t k = 0; k < K; k++) {
            ql[k] = q[k];
            double u = ql[k];
            double fk = S[k] * u;
            if (u > 0.0 && S[k] > 0.0 && fk < 1e-200) return -INFINITY;
            f[k] = fk;
            norm += fk;
        }
        if (!(norm >= 1e-140)) return -INFINITY;
        double ll = 0.0;
        double prod = norm;
        if (prod < 1e-100 || prod > 1e100) {
            ll += log(prod);
            prod = 1.0;
        }
        double inv = 1.0 / norm;
        for (int64_t k = 0; k < K; k++) f[k] *= inv;
        if (G_out == NULL && D_out == NULL) {
            for (int64_t w = 1; w < W; w++) {
                const double *HAPLA_RESTRICT sw = S + w * K;
                double e = step_e[w * step_stride];
                double s = step_s[w * step_stride];
                norm = 0.0;
                for (int64_t k = 0; k < K; k++) {
                    double u = e * f[k] + s * ql[k];
                    double fk = sw[k] * u;
                    if (u > 0.0 && sw[k] > 0.0 && fk < 1e-200) return -INFINITY;
                    f[k] = fk;
                    norm += fk;
                }
                if (!(norm >= 1e-140)) return -INFINITY;
                prod *= norm;
                if (prod < 1e-100 || prod > 1e100) {
                    ll += log(prod);
                    prod = 1.0;
                }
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
            double e = step_e[w * step_stride];
            double s = step_s[w * step_stride];
            norm = 0.0;
            for (int64_t k = 0; k < K; k++) {
                double u = e * f[k] + s * ql[k];
                double fk = sw[k] * u;
                if (u > 0.0 && sw[k] > 0.0 && fk < 1e-200) return -INFINITY;
                f[k] = fk;
                norm += fk;
            }
            if (!(norm >= 1e-140)) return -INFINITY;
            prod *= norm;
            if (prod < 1e-100 || prod > 1e100) {
                ll += log(prod);
                prod = 1.0;
            }
            inv = 1.0 / norm;
            scale[w] = inv;
            for (int64_t k = 0; k < K; k++) {
                f[k] *= inv;
                fw[k] = f[k];
            }
        }
        ll = shift_sum + (ll + log(prod));
        double b[256], v[256], qv[256], c_acc[256];
        for (int64_t k = 0; k < K; k++) {
            b[k] = 1.0;
            c_acc[k] = 0.0;
        }
        if (D_out != NULL) {
            for (int64_t w = W - 1; w >= 1; w--) {
                const double *HAPLA_RESTRICT fw = F + w * K;
                const double *HAPLA_RESTRICT sw = S + w * K;
                const double *gi = first ? NULL : (G_in + w * K);
                double best = first ? (weight * (fw[0] * b[0])) : (gi[0] + weight * (fw[0] * b[0]));
                int64_t dst = 0;
                double v0 = sw[0] * b[0];
                v[0] = v0;
                double total = ql[0] * v0;
                for (int64_t k = 1; k < K; k++) {
                    double term = weight * (fw[k] * b[k]);
                    double val = first ? term : (gi[k] + term);
                    if (val > best) { best = val; dst = k; }
                    double vk = sw[k] * b[k];
                    v[k] = vk;
                    total += ql[k] * vk;
                }
                if (!isfinite(total)) return -INFINITY;
                D_out[w] = act != NULL ? act[dst] : (uint8_t)dst;
                if (P_out != NULL) P_out[w] = best;
                double e = step_e[w * step_stride];
                double s = step_s[w * step_stride];
                inv = scale[w];
                double e_inv = e * inv;
                double st_inv = (s * total) * inv;
                for (int64_t k = 0; k < K; k++) {
                    double bk = e_inv * v[k] + st_inv;
                    if (!(bk <= 1e140)) return -INFINITY;
                    b[k] = bk;
                }
            }
            double best = first ? (weight * (F[0] * b[0])) : (G_in[0] + weight * (F[0] * b[0]));
            int64_t dst = 0;
            for (int64_t k = 1; k < K; k++) {
                double val = first ? (weight * (F[k] * b[k])) : (G_in[k] + weight * (F[k] * b[k]));
                if (val > best) { best = val; dst = k; }
            }
            D_out[0] = act != NULL ? act[dst] : (uint8_t)dst;
            if (P_out != NULL) P_out[0] = best;
            return ll;
        }
        for (int64_t w = W - 1; w >= 1; w--) {
            const double *HAPLA_RESTRICT fw = F + w * K;
            const double *HAPLA_RESTRICT sw = S + w * K;
            double *go = G_out + w * K;
            double total = 0.0;
            if (first) {
                for (int64_t k = 0; k < K; k++) {
                    go[k] = weight * (fw[k] * b[k]);
                    double vk = sw[k] * b[k];
                    double qvk = ql[k] * vk;
                    v[k] = vk;
                    qv[k] = qvk;
                    total += qvk;
                }
            } else {
                const double *gi = G_in + w * K;
                for (int64_t k = 0; k < K; k++) {
                    go[k] = gi[k] + weight * (fw[k] * b[k]);
                    double vk = sw[k] * b[k];
                    double qvk = ql[k] * vk;
                    v[k] = vk;
                    qv[k] = qvk;
                    total += qvk;
                }
            }
            if (!isfinite(total)) return -INFINITY;
            double e = step_e[w * step_stride];
            double s = step_s[w * step_stride];
            inv = scale[w];
            double e_inv = e * inv;
            double st_inv = (s * total) * inv;
            if (count != NULL) {
                double ws_inv = (weight * s) * inv;
                for (int64_t k = 0; k < K; k++) {
                    c_acc[k] += ws_inv * qv[k];
                    double bk = e_inv * v[k] + st_inv;
                    if (!(bk <= 1e140)) return -INFINITY;
                    b[k] = bk;
                }
            } else {
                for (int64_t k = 0; k < K; k++) {
                    double bk = e_inv * v[k] + st_inv;
                    if (!(bk <= 1e140)) return -INFINITY;
                    b[k] = bk;
                }
            }
        }
        if (first) {
            for (int64_t k = 0; k < K; k++) {
                double val = weight * (F[k] * b[k]);
                G_out[k] = val;
                if (count != NULL) count[k] += c_acc[k] + val;
            }
        } else {
            for (int64_t k = 0; k < K; k++) {
                double val = weight * (F[k] * b[k]);
                G_out[k] = G_in[k] + val;
                if (count != NULL) count[k] += c_acc[k] + val;
            }
        }
        return ll;
    }

    static inline double hapla_fb_prob_dispatch(
        const double *HAPLA_RESTRICT S,
        double shift_sum,
        double *HAPLA_RESTRICT scale,
        double *HAPLA_RESTRICT F,
        const double *HAPLA_RESTRICT q,
        const double *G_in,
        double *G_out,
        double *HAPLA_RESTRICT count,
        uint8_t *HAPLA_RESTRICT D_out,
        double *HAPLA_RESTRICT P_out,
        const uint8_t *HAPLA_RESTRICT act,
        int64_t W,
        int64_t K,
        double e,
        double s,
        double weight,
        int first,
        const double *HAPLA_RESTRICT step_e,
        const double *HAPLA_RESTRICT step_s,
        int64_t step_stride
    ) {
        if (step_e != NULL) {
            return hapla_fb_var(
                S, shift_sum, scale, F, q, G_in, G_out, count, D_out, P_out, act, W, K, weight,
                first, step_e, step_s, step_stride
            );
        }
        switch (K) {
            case 2:
                return hapla_fb_const_k2(
                    S, shift_sum, scale, F, q, G_in, G_out, count, D_out, P_out, act,
                    W, e, s, weight, first);
            case 3:
                return hapla_fb_const_k3(
                    S, shift_sum, scale, F, q, G_in, G_out, count, D_out, P_out, act,
                    W, e, s, weight, first);
            case 4:
                return hapla_fb_const_k4(
                    S, shift_sum, scale, F, q, G_in, G_out, count, D_out, P_out, act,
                    W, e, s, weight, first);
            case 5:
                return hapla_fb_const_k5(
                    S, shift_sum, scale, F, q, G_in, G_out, count, D_out, P_out, act,
                    W, e, s, weight, first);
            case 6:
                return hapla_fb_const_k6(
                    S, shift_sum, scale, F, q, G_in, G_out, count, D_out, P_out, act,
                    W, e, s, weight, first);
            case 7:
                return hapla_fb_const_k7(
                    S, shift_sum, scale, F, q, G_in, G_out, count, D_out, P_out, act,
                    W, e, s, weight, first);
            case 8:
                return hapla_fb_const_k8(
                    S, shift_sum, scale, F, q, G_in, G_out, count, D_out, P_out, act,
                    W, e, s, weight, first);
            default:
                return hapla_fb_const_gen(
                    S, shift_sum, scale, F, q, G_in, G_out, count, D_out, P_out, act,
                    W, K, e, s, weight, first);
        }
    }

    // Constant-alpha standard Viterbi for small K with periodic recentering
    #define HAPLA_DEFINE_VITERBI_CONST(K)                                                   \
    static inline double hapla_viterbi_const_k##K(                                          \
        const double *HAPLA_RESTRICT E,                                                     \
        const uint8_t *HAPLA_RESTRICT z,                                                    \
        const double *HAPLA_RESTRICT table,                                                 \
        const int64_t *HAPLA_RESTRICT c,                                                    \
        const uint8_t *HAPLA_RESTRICT use,                                                  \
        int64_t beg,                                                                        \
        const double *HAPLA_RESTRICT q,                                                     \
        uint8_t *HAPLA_RESTRICT path,                                                       \
        uint8_t *HAPLA_RESTRICT prev,                                                       \
        int64_t W,                                                                          \
        double alpha                                                                        \
    ) {                                                                                     \
        double v[K], diag[K], off[K];                                                       \
        double ls = log(-expm1(-alpha));                                                    \
        const double *e0 = NULL;                                                            \
        if (E != NULL) {                                                                    \
            e0 = E;                                                                         \
        } else if (use[beg] && z[beg] != 255) {                                             \
            if (z[beg] >= c[beg + 1] - c[beg]) return -INFINITY;                            \
            e0 = table + (c[beg] + z[beg]) * K;                                             \
        }                                                                                   \
        double norm = -INFINITY;                                                            \
        for (int k = 0; k < K; k++) {                                                       \
            double lqk = q[k] > 0.0 ? log(q[k]) : -INFINITY;                                \
            off[k] = q[k] > 0.0 ? ls + lqk : -INFINITY;                                     \
            diag[k] = hapla_log_add(-alpha, off[k]);                                        \
            double ek = e0 != NULL ? e0[k] : 0.0;                                           \
            if (ek != ek || ek == INFINITY) return -INFINITY;                               \
            v[k] = ek + lqk;                                                                \
            if (v[k] > norm) norm = v[k];                                                   \
        }                                                                                   \
        if (norm == -INFINITY) return -INFINITY;                                            \
        if (norm < -1e4 || norm > 1e4) {                                                    \
            for (int k = 0; k < K; k++) v[k] -= norm;                                       \
        }                                                                                   \
        for (int64_t w = 1; w < W; w++) {                                                   \
            int first = 0;                                                                  \
            double best = v[0];                                                             \
            for (int k = 1; k < K; k++) {                                                   \
                if (v[k] > best) { best = v[k]; first = k; }                                \
            }                                                                               \
            const double *ew = NULL;                                                        \
            if (E != NULL) {                                                                \
                ew = E + w * K;                                                             \
            } else {                                                                        \
                int64_t a = beg + w;                                                        \
                if (use[a] && z[a] != 255) {                                                \
                    if (z[a] >= c[a + 1] - c[a]) return -INFINITY;                          \
                    ew = table + (c[a] + z[a]) * K;                                         \
                }                                                                           \
            }                                                                               \
            uint8_t *pw = prev + w * K;                                                     \
            norm = -INFINITY;                                                               \
            for (int k = 0; k < K; k++) {                                                   \
                double jump = best + off[k];                                                \
                double stay = v[k] + diag[k];                                               \
                int dst = k;                                                                \
                if (jump > stay || (jump == stay && first < k)) {                           \
                    stay = jump;                                                            \
                    dst = first;                                                            \
                }                                                                           \
                pw[k] = (uint8_t)dst;                                                       \
                double ek = ew != NULL ? ew[k] : 0.0;                                       \
                if (ek != ek || ek == INFINITY) return -INFINITY;                           \
                double uk = stay + ek;                                                      \
                v[k] = uk;                                                                  \
                if (uk > norm) norm = uk;                                                   \
            }                                                                               \
            if (norm == -INFINITY) return -INFINITY;                                        \
            if ((w & 63) == 0 || norm < -1e4 || norm > 1e4) {                               \
                for (int k = 0; k < K; k++) v[k] -= norm;                                   \
            }                                                                               \
        }                                                                                   \
        int dst = 0;                                                                        \
        double best = v[0];                                                                 \
        for (int k = 1; k < K; k++) {                                                       \
            if (v[k] > best) { best = v[k]; dst = k; }                                      \
        }                                                                                   \
        if (best == -INFINITY) return -INFINITY;                                            \
        path[W - 1] = (uint8_t)dst;                                                         \
        for (int64_t w = W - 2; w >= 0; w--) {                                              \
            dst = prev[(w + 1) * K + dst];                                                  \
            path[w] = (uint8_t)dst;                                                         \
        }                                                                                   \
        return best;                                                                        \
    }

    HAPLA_DEFINE_VITERBI_CONST(2)
    HAPLA_DEFINE_VITERBI_CONST(3)
    HAPLA_DEFINE_VITERBI_CONST(4)
    HAPLA_DEFINE_VITERBI_CONST(5)
    HAPLA_DEFINE_VITERBI_CONST(6)
    HAPLA_DEFINE_VITERBI_CONST(7)
    HAPLA_DEFINE_VITERBI_CONST(8)

    static inline double hapla_viterbi_const_gen(
        const double *HAPLA_RESTRICT E,
        const uint8_t *HAPLA_RESTRICT z,
        const double *HAPLA_RESTRICT table,
        const int64_t *HAPLA_RESTRICT c,
        const uint8_t *HAPLA_RESTRICT use,
        int64_t beg,
        const double *HAPLA_RESTRICT q,
        uint8_t *HAPLA_RESTRICT path,
        uint8_t *HAPLA_RESTRICT prev,
        int64_t W,
        int64_t K,
        double alpha
    ) {
        double v[256], diag[256], off[256];
        double ls = log(-expm1(-alpha));
        const double *e0 = NULL;
        if (E != NULL) {
            e0 = E;
        } else if (use[beg] && z[beg] != 255) {
            if (z[beg] >= c[beg + 1] - c[beg]) return -INFINITY;
            e0 = table + (c[beg] + z[beg]) * K;
        }
        double norm = -INFINITY;
        for (int64_t k = 0; k < K; k++) {
            double lqk = q[k] > 0.0 ? log(q[k]) : -INFINITY;
            off[k] = q[k] > 0.0 ? ls + lqk : -INFINITY;
            diag[k] = hapla_log_add(-alpha, off[k]);
            double ek = e0 != NULL ? e0[k] : 0.0;
            if (ek != ek || ek == INFINITY) return -INFINITY;
            v[k] = ek + lqk;
            if (v[k] > norm) norm = v[k];
        }
        if (norm == -INFINITY) return -INFINITY;
        if (norm < -1e4 || norm > 1e4) {
            for (int64_t k = 0; k < K; k++) v[k] -= norm;
        }
        for (int64_t w = 1; w < W; w++) {
            int64_t first = 0;
            double best = v[0];
            for (int64_t k = 1; k < K; k++) {
                if (v[k] > best) { best = v[k]; first = k; }
            }
            const double *ew = NULL;
            if (E != NULL) {
                ew = E + w * K;
            } else {
                int64_t a = beg + w;
                if (use[a] && z[a] != 255) {
                    if (z[a] >= c[a + 1] - c[a]) return -INFINITY;
                    ew = table + (c[a] + z[a]) * K;
                }
            }
            uint8_t *pw = prev + w * K;
            norm = -INFINITY;
            for (int64_t k = 0; k < K; k++) {
                double jump = best + off[k];
                double stay = v[k] + diag[k];
                int64_t dst = k;
                if (jump > stay || (jump == stay && first < k)) {
                    stay = jump;
                    dst = first;
                }
                pw[k] = (uint8_t)dst;
                double ek = ew != NULL ? ew[k] : 0.0;
                if (ek != ek || ek == INFINITY) return -INFINITY;
                double uk = stay + ek;
                v[k] = uk;
                if (uk > norm) norm = uk;
            }
            if (norm == -INFINITY) return -INFINITY;
            if ((w & 63) == 0 || norm < -1e4 || norm > 1e4) {
                for (int64_t k = 0; k < K; k++) v[k] -= norm;
            }
        }
        int64_t dst = 0;
        double best = v[0];
        for (int64_t k = 1; k < K; k++) {
            if (v[k] > best) { best = v[k]; dst = k; }
        }
        if (best == -INFINITY) return -INFINITY;
        path[W - 1] = (uint8_t)dst;
        for (int64_t w = W - 2; w >= 0; w--) {
            dst = prev[(w + 1) * K + dst];
            path[w] = (uint8_t)dst;
        }
        return best;
    }

    static inline double hapla_viterbi_const_dispatch(
        const double *HAPLA_RESTRICT E,
        const uint8_t *HAPLA_RESTRICT z,
        const double *HAPLA_RESTRICT table,
        const int64_t *HAPLA_RESTRICT c,
        const uint8_t *HAPLA_RESTRICT use,
        int64_t beg,
        const double *HAPLA_RESTRICT q,
        uint8_t *HAPLA_RESTRICT path,
        uint8_t *HAPLA_RESTRICT prev,
        int64_t W,
        int64_t K,
        double alpha
    ) {
        if (K == 1) {
            for (int64_t w = 0; w < W; w++) {
                double ek = 0.0;
                if (E != NULL) {
                    ek = E[w];
                } else {
                    int64_t a = beg + w;
                    if (use[a] && z[a] != 255) {
                        if (z[a] >= c[a + 1] - c[a]) return -INFINITY;
                        ek = table[c[a] + z[a]];
                    }
                }
                if (ek != ek || ek == INFINITY || ek == -INFINITY) return -INFINITY;
                path[w] = 0;
            }
            return 0.0;
        }
        switch (K) {
            case 2:
                return hapla_viterbi_const_k2(E, z, table, c, use, beg, q, path, prev, W, alpha);
            case 3:
                return hapla_viterbi_const_k3(E, z, table, c, use, beg, q, path, prev, W, alpha);
            case 4:
                return hapla_viterbi_const_k4(E, z, table, c, use, beg, q, path, prev, W, alpha);
            case 5:
                return hapla_viterbi_const_k5(E, z, table, c, use, beg, q, path, prev, W, alpha);
            case 6:
                return hapla_viterbi_const_k6(E, z, table, c, use, beg, q, path, prev, W, alpha);
            case 7:
                return hapla_viterbi_const_k7(E, z, table, c, use, beg, q, path, prev, W, alpha);
            case 8:
                return hapla_viterbi_const_k8(E, z, table, c, use, beg, q, path, prev, W, alpha);
            default:
                return hapla_viterbi_const_gen(
                    E, z, table, c, use, beg, q, path, prev, W, K, alpha);
        }
    }

    // Multi-rate lockstep Viterbi (constant alpha or variable distance steps)
    #define HAPLA_DEFINE_VITERBI_MULTI_BK(SFX, VAR, B, K)                                   \
    static inline int hapla_viterbi_##SFX##_b##B##_k##K(                                    \
        const double *HAPLA_RESTRICT E,                                                     \
        const uint8_t *HAPLA_RESTRICT z,                                                    \
        const double *HAPLA_RESTRICT table,                                                 \
        const int64_t *HAPLA_RESTRICT c,                                                    \
        const uint8_t *HAPLA_RESTRICT use,                                                  \
        int64_t beg,                                                                        \
        const double *HAPLA_RESTRICT q,                                                     \
        uint8_t *HAPLA_RESTRICT D_out,                                                      \
        uint8_t *HAPLA_RESTRICT votes8,                                                     \
        uint32_t *HAPLA_RESTRICT votes32,                                                   \
        uint8_t *HAPLA_RESTRICT prev,                                                       \
        int64_t W,                                                                          \
        const double *HAPLA_RESTRICT step_a,                                                \
        const double *HAPLA_RESTRICT step_ls,                                               \
        int64_t step_stride                                                                 \
    ) {                                                                                     \
        (void)step_ls;                                                                      \
        (void)step_stride;                                                                  \
        double v[K][B], diag0[K][B], off0[K][B], lq[K], omq[K], norm[B];                    \
        double ls0[B], neg_a0[B];                                                           \
        for (int j = 0; j < B; j++) {                                                       \
            neg_a0[j] = (VAR) ? 0.0 : -step_a[j];                                           \
            ls0[j] = (VAR) ? 0.0 : log(-expm1(neg_a0[j]));                                  \
            norm[j] = -INFINITY;                                                            \
        }                                                                                   \
        const double *e0 = NULL;                                                            \
        if (E != NULL) {                                                                    \
            e0 = E;                                                                         \
        } else if (use[beg] && z[beg] != 255) {                                             \
            if (z[beg] >= c[beg + 1] - c[beg]) return -1;                                   \
            e0 = table + (c[beg] + z[beg]) * K;                                             \
        }                                                                                   \
        for (int k = 0; k < K; k++) {                                                       \
            double lqk = q[k] > 0.0 ? log(q[k]) : -INFINITY;                                \
            lq[k] = lqk;                                                                    \
            omq[k] = 1.0 - q[k];                                                            \
            double ek = e0 != NULL ? e0[k] : 0.0;                                           \
            if (ek != ek || ek == INFINITY) return -1;                                      \
            double v0 = ek + lqk;                                                           \
            for (int j = 0; j < B; j++) {                                                   \
                if (!(VAR)) {                                                               \
                    double ok = q[k] > 0.0 ? ls0[j] + lqk : -INFINITY;                      \
                    off0[k][j] = ok;                                                        \
                    diag0[k][j] = hapla_log_add(neg_a0[j], ok);                             \
                } else {                                                                    \
                    off0[k][j] = 0.0;                                                       \
                    diag0[k][j] = 0.0;                                                      \
                }                                                                           \
                v[k][j] = v0;                                                               \
                if (v0 > norm[j]) norm[j] = v0;                                             \
            }                                                                               \
        }                                                                                   \
        for (int j = 0; j < B; j++) {                                                       \
            if (norm[j] == -INFINITY) return -1;                                            \
            if (norm[j] < -1e4 || norm[j] > 1e4) {                                          \
                double nj = norm[j];                                                        \
                for (int k = 0; k < K; k++) v[k][j] -= nj;                                  \
            }                                                                               \
        }                                                                                   \
        for (int64_t w = 1; w < W; w++) {                                                   \
            int first[B];                                                                   \
            double best[B];                                                                 \
            for (int j = 0; j < B; j++) {                                                   \
                first[j] = 0;                                                               \
                best[j] = v[0][j];                                                          \
                norm[j] = -INFINITY;                                                        \
            }                                                                               \
            for (int k = 1; k < K; k++) {                                                   \
                for (int j = 0; j < B; j++) {                                               \
                    if (v[k][j] > best[j]) { best[j] = v[k][j]; first[j] = k; }             \
                }                                                                           \
            }                                                                               \
            const double *HAPLA_RESTRICT aw = (VAR) ? (step_a + w * step_stride) : NULL;    \
            const double *HAPLA_RESTRICT lsw = (VAR) ? (step_ls + w * step_stride) : NULL;  \
            double sw[B];                                                                   \
            int fast_step = (VAR);                                                          \
            if (VAR) {                                                                      \
                for (int j = 0; j < B; j++) {                                               \
                    double aj = aw[j];                                                      \
                    if (aj <= 0.02) {                                                       \
                        sw[j] = hapla_small_s(aj);                                          \
                    } else {                                                                \
                        sw[j] = aj <= 0.5 ? -expm1(-aj) : -1.0;                             \
                        fast_step = 0;                                                      \
                    }                                                                       \
                }                                                                           \
            }                                                                               \
            const double *ew = NULL;                                                        \
            if (E != NULL) {                                                                \
                ew = E + w * K;                                                             \
            } else {                                                                        \
                int64_t a = beg + w;                                                        \
                if (use[a] && z[a] != 255) {                                                \
                    if (z[a] >= c[a + 1] - c[a]) return -1;                                 \
                    ew = table + (c[a] + z[a]) * K;                                         \
                }                                                                           \
            }                                                                               \
            uint8_t *pw = prev + w * K * B;                                                 \
            for (int k = 0; k < K; k++) {                                                   \
                double ek = ew != NULL ? ew[k] : 0.0;                                       \
                if (ek != ek || ek == INFINITY) return -1;                                  \
                double lqk = lq[k];                                                         \
                double rk = omq[k];                                                         \
                if (fast_step) {                                                            \
                    for (int j = 0; j < B; j++) {                                           \
                        double ok = lqk > -INFINITY ? lsw[j] + lqk : -INFINITY;             \
                        double dk = hapla_small_log1m(sw[j] * rk);                          \
                        double jump = best[j] + ok;                                         \
                        double stay = v[k][j] + dk;                                         \
                        int dst = k;                                                        \
                        if (jump > stay || (jump == stay && first[j] < k)) {                \
                            stay = jump;                                                    \
                            dst = first[j];                                                 \
                        }                                                                   \
                        pw[k * B + j] = (uint8_t)dst;                                       \
                        double uk = stay + ek;                                              \
                        v[k][j] = uk;                                                       \
                        if (uk > norm[j]) norm[j] = uk;                                     \
                    }                                                                       \
                } else {                                                                    \
                    for (int j = 0; j < B; j++) {                                           \
                        double ok = (VAR)                                                   \
                            ? (lqk > -INFINITY ? lsw[j] + lqk : -INFINITY)                  \
                            : off0[k][j];                                                   \
                        double dk = (VAR)                                                   \
                            ? (aw[j] <= 0.02                                                \
                                ? hapla_small_log1m(sw[j] * rk)                             \
                                : (sw[j] >= 0.0                                             \
                                    ? log1p(-sw[j] * rk)                                    \
                                    : hapla_log_add(-aw[j], ok)))                           \
                            : diag0[k][j];                                                  \
                        double jump = best[j] + ok;                                         \
                        double stay = v[k][j] + dk;                                         \
                        int dst = k;                                                        \
                        if (jump > stay || (jump == stay && first[j] < k)) {                \
                            stay = jump;                                                    \
                            dst = first[j];                                                 \
                        }                                                                   \
                        pw[k * B + j] = (uint8_t)dst;                                       \
                        double uk = stay + ek;                                              \
                        v[k][j] = uk;                                                       \
                        if (uk > norm[j]) norm[j] = uk;                                     \
                    }                                                                       \
                }                                                                           \
            }                                                                               \
            int recenter = (w & 63) == 0;                                                   \
            for (int j = 0; j < B; j++) {                                                   \
                if (norm[j] == -INFINITY) return -1;                                        \
                if (recenter || norm[j] < -1e4 || norm[j] > 1e4) {                          \
                    double nj = norm[j];                                                    \
                    for (int k = 0; k < K; k++) v[k][j] -= nj;                              \
                }                                                                           \
            }                                                                               \
        }                                                                                   \
        uint8_t cur[B];                                                                     \
        for (int j = 0; j < B; j++) {                                                       \
            int dst = 0;                                                                    \
            double best = v[0][j];                                                          \
            for (int k = 1; k < K; k++) {                                                   \
                if (v[k][j] > best) { best = v[k][j]; dst = k; }                            \
            }                                                                               \
            if (best == -INFINITY) return -1;                                               \
            cur[j] = (uint8_t)dst;                                                          \
        }                                                                                   \
        for (int64_t w = W - 1; w >= 0; w--) {                                              \
            if (D_out != NULL) {                                                            \
                int all_same = 1;                                                           \
                for (int j = 1; j < B; j++) all_same &= (cur[j] == cur[0]);                 \
                if (all_same) {                                                             \
                    D_out[w] = cur[0];                                                      \
                } else {                                                                    \
                    int best_cnt = 0;                                                       \
                    uint8_t best_st = 255;                                                  \
                    for (int j = 0; j < B; j++) {                                           \
                        uint8_t st = cur[j];                                                \
                        int cnt = 1;                                                        \
                        for (int m = j + 1; m < B; m++) cnt += (cur[m] == st);              \
                        if (cnt > best_cnt || (cnt == best_cnt && st < best_st)) {          \
                            best_cnt = cnt;                                                 \
                            best_st = st;                                                   \
                        }                                                                   \
                    }                                                                       \
                    D_out[w] = best_st;                                                     \
                }                                                                           \
            } else if (votes8 != NULL) {                                                    \
                uint8_t *vw = votes8 + w * K;                                               \
                for (int j = 0; j < B; j++) vw[cur[j]] += 1;                                \
            } else {                                                                        \
                uint32_t *vw = votes32 + w * K;                                             \
                for (int j = 0; j < B; j++) vw[cur[j]] += 1;                                \
            }                                                                               \
            if (w > 0) {                                                                    \
                const uint8_t *pw = prev + w * K * B;                                       \
                for (int j = 0; j < B; j++) cur[j] = pw[(int)cur[j] * B + j];               \
            }                                                                               \
        }                                                                                   \
        return 0;                                                                           \
    }

    #define HAPLA_DEFINE_VITERBI_MULTI_GEN(SFX, VAR, B)                                     \
    static inline int hapla_viterbi_##SFX##_b##B##_gen(                                     \
        const double *HAPLA_RESTRICT E,                                                     \
        const uint8_t *HAPLA_RESTRICT z,                                                    \
        const double *HAPLA_RESTRICT table,                                                 \
        const int64_t *HAPLA_RESTRICT c,                                                    \
        const uint8_t *HAPLA_RESTRICT use,                                                  \
        int64_t beg,                                                                        \
        const double *HAPLA_RESTRICT q,                                                     \
        uint8_t *HAPLA_RESTRICT D_out,                                                      \
        uint8_t *HAPLA_RESTRICT votes8,                                                     \
        uint32_t *HAPLA_RESTRICT votes32,                                                   \
        uint8_t *HAPLA_RESTRICT prev,                                                       \
        int64_t W,                                                                          \
        int64_t K,                                                                          \
        const double *HAPLA_RESTRICT step_a,                                                \
        const double *HAPLA_RESTRICT step_ls,                                               \
        int64_t step_stride                                                                 \
    ) {                                                                                     \
        (void)step_ls;                                                                      \
        (void)step_stride;                                                                  \
        double v[256][B], diag0[256][B], off0[256][B], lq[256], omq[256], norm[B];          \
        double ls0[B], neg_a0[B];                                                           \
        for (int j = 0; j < B; j++) {                                                       \
            neg_a0[j] = (VAR) ? 0.0 : -step_a[j];                                           \
            ls0[j] = (VAR) ? 0.0 : log(-expm1(neg_a0[j]));                                  \
            norm[j] = -INFINITY;                                                            \
        }                                                                                   \
        const double *e0 = NULL;                                                            \
        if (E != NULL) {                                                                    \
            e0 = E;                                                                         \
        } else if (use[beg] && z[beg] != 255) {                                             \
            if (z[beg] >= c[beg + 1] - c[beg]) return -1;                                   \
            e0 = table + (c[beg] + z[beg]) * K;                                             \
        }                                                                                   \
        for (int64_t k = 0; k < K; k++) {                                                   \
            double lqk = q[k] > 0.0 ? log(q[k]) : -INFINITY;                                \
            lq[k] = lqk;                                                                    \
            omq[k] = 1.0 - q[k];                                                            \
            double ek = e0 != NULL ? e0[k] : 0.0;                                           \
            if (ek != ek || ek == INFINITY) return -1;                                      \
            double v0 = ek + lqk;                                                           \
            for (int j = 0; j < B; j++) {                                                   \
                if (!(VAR)) {                                                               \
                    double ok = q[k] > 0.0 ? ls0[j] + lqk : -INFINITY;                      \
                    off0[k][j] = ok;                                                        \
                    diag0[k][j] = hapla_log_add(neg_a0[j], ok);                             \
                } else {                                                                    \
                    off0[k][j] = 0.0;                                                       \
                    diag0[k][j] = 0.0;                                                      \
                }                                                                           \
                v[k][j] = v0;                                                               \
                if (v0 > norm[j]) norm[j] = v0;                                             \
            }                                                                               \
        }                                                                                   \
        for (int j = 0; j < B; j++) {                                                       \
            if (norm[j] == -INFINITY) return -1;                                            \
            if (norm[j] < -1e4 || norm[j] > 1e4) {                                          \
                double nj = norm[j];                                                        \
                for (int64_t k = 0; k < K; k++) v[k][j] -= nj;                              \
            }                                                                               \
        }                                                                                   \
        for (int64_t w = 1; w < W; w++) {                                                   \
            int64_t first[B];                                                               \
            double best[B];                                                                 \
            for (int j = 0; j < B; j++) {                                                   \
                first[j] = 0;                                                               \
                best[j] = v[0][j];                                                          \
                norm[j] = -INFINITY;                                                        \
            }                                                                               \
            for (int64_t k = 1; k < K; k++) {                                               \
                for (int j = 0; j < B; j++) {                                               \
                    if (v[k][j] > best[j]) { best[j] = v[k][j]; first[j] = k; }             \
                }                                                                           \
            }                                                                               \
            const double *HAPLA_RESTRICT aw = (VAR) ? (step_a + w * step_stride) : NULL;    \
            const double *HAPLA_RESTRICT lsw = (VAR) ? (step_ls + w * step_stride) : NULL;  \
            double sw[B];                                                                   \
            int fast_step = (VAR);                                                          \
            if (VAR) {                                                                      \
                for (int j = 0; j < B; j++) {                                               \
                    double aj = aw[j];                                                      \
                    if (aj <= 0.02) {                                                       \
                        sw[j] = hapla_small_s(aj);                                          \
                    } else {                                                                \
                        sw[j] = aj <= 0.5 ? -expm1(-aj) : -1.0;                             \
                        fast_step = 0;                                                      \
                    }                                                                       \
                }                                                                           \
            }                                                                               \
            const double *ew = NULL;                                                        \
            if (E != NULL) {                                                                \
                ew = E + w * K;                                                             \
            } else {                                                                        \
                int64_t a = beg + w;                                                        \
                if (use[a] && z[a] != 255) {                                                \
                    if (z[a] >= c[a + 1] - c[a]) return -1;                                 \
                    ew = table + (c[a] + z[a]) * K;                                         \
                }                                                                           \
            }                                                                               \
            uint8_t *pw = prev + w * K * B;                                                 \
            for (int64_t k = 0; k < K; k++) {                                               \
                double ek = ew != NULL ? ew[k] : 0.0;                                       \
                if (ek != ek || ek == INFINITY) return -1;                                  \
                double lqk = lq[k];                                                         \
                double rk = omq[k];                                                         \
                if (fast_step) {                                                            \
                    for (int j = 0; j < B; j++) {                                           \
                        double ok = lqk > -INFINITY ? lsw[j] + lqk : -INFINITY;             \
                        double dk = hapla_small_log1m(sw[j] * rk);                          \
                        double jump = best[j] + ok;                                         \
                        double stay = v[k][j] + dk;                                         \
                        int64_t dst = k;                                                    \
                        if (jump > stay || (jump == stay && first[j] < k)) {                \
                            stay = jump;                                                    \
                            dst = first[j];                                                 \
                        }                                                                   \
                        pw[k * B + j] = (uint8_t)dst;                                       \
                        double uk = stay + ek;                                              \
                        v[k][j] = uk;                                                       \
                        if (uk > norm[j]) norm[j] = uk;                                     \
                    }                                                                       \
                } else {                                                                    \
                    for (int j = 0; j < B; j++) {                                           \
                        double ok = (VAR)                                                   \
                            ? (lqk > -INFINITY ? lsw[j] + lqk : -INFINITY)                  \
                            : off0[k][j];                                                   \
                        double dk = (VAR)                                                   \
                            ? (aw[j] <= 0.02                                                \
                                ? hapla_small_log1m(sw[j] * rk)                             \
                                : (sw[j] >= 0.0                                             \
                                    ? log1p(-sw[j] * rk)                                    \
                                    : hapla_log_add(-aw[j], ok)))                           \
                            : diag0[k][j];                                                  \
                        double jump = best[j] + ok;                                         \
                        double stay = v[k][j] + dk;                                         \
                        int64_t dst = k;                                                    \
                        if (jump > stay || (jump == stay && first[j] < k)) {                \
                            stay = jump;                                                    \
                            dst = first[j];                                                 \
                        }                                                                   \
                        pw[k * B + j] = (uint8_t)dst;                                       \
                        double uk = stay + ek;                                              \
                        v[k][j] = uk;                                                       \
                        if (uk > norm[j]) norm[j] = uk;                                     \
                    }                                                                       \
                }                                                                           \
            }                                                                               \
            int recenter = (w & 63) == 0;                                                   \
            for (int j = 0; j < B; j++) {                                                   \
                if (norm[j] == -INFINITY) return -1;                                        \
                if (recenter || norm[j] < -1e4 || norm[j] > 1e4) {                          \
                    double nj = norm[j];                                                    \
                    for (int64_t k = 0; k < K; k++) v[k][j] -= nj;                          \
                }                                                                           \
            }                                                                               \
        }                                                                                   \
        uint8_t cur[B];                                                                     \
        for (int j = 0; j < B; j++) {                                                       \
            int64_t dst = 0;                                                                \
            double best = v[0][j];                                                          \
            for (int64_t k = 1; k < K; k++) {                                               \
                if (v[k][j] > best) { best = v[k][j]; dst = k; }                            \
            }                                                                               \
            if (best == -INFINITY) return -1;                                               \
            cur[j] = (uint8_t)dst;                                                          \
        }                                                                                   \
        for (int64_t w = W - 1; w >= 0; w--) {                                              \
            if (D_out != NULL) {                                                            \
                int all_same = 1;                                                           \
                for (int j = 1; j < B; j++) all_same &= (cur[j] == cur[0]);                 \
                if (all_same) {                                                             \
                    D_out[w] = cur[0];                                                      \
                } else {                                                                    \
                    int best_cnt = 0;                                                       \
                    uint8_t best_st = 255;                                                  \
                    for (int j = 0; j < B; j++) {                                           \
                        uint8_t st = cur[j];                                                \
                        int cnt = 1;                                                        \
                        for (int m = j + 1; m < B; m++) cnt += (cur[m] == st);              \
                        if (cnt > best_cnt || (cnt == best_cnt && st < best_st)) {          \
                            best_cnt = cnt;                                                 \
                            best_st = st;                                                   \
                        }                                                                   \
                    }                                                                       \
                    D_out[w] = best_st;                                                     \
                }                                                                           \
            } else if (votes8 != NULL) {                                                    \
                uint8_t *vw = votes8 + w * K;                                               \
                for (int j = 0; j < B; j++) vw[cur[j]] += 1;                                \
            } else {                                                                        \
                uint32_t *vw = votes32 + w * K;                                             \
                for (int j = 0; j < B; j++) vw[cur[j]] += 1;                                \
            }                                                                               \
            if (w > 0) {                                                                    \
                const uint8_t *pw = prev + w * K * B;                                       \
                for (int j = 0; j < B; j++) cur[j] = pw[(int64_t)cur[j] * B + j];           \
            }                                                                               \
        }                                                                                   \
        return 0;                                                                           \
    }

    #define HAPLA_DEFINE_VITERBI_MULTI_FOR_B(SFX, VAR, B)                                   \
        HAPLA_DEFINE_VITERBI_MULTI_BK(SFX, VAR, B, 2)                                       \
        HAPLA_DEFINE_VITERBI_MULTI_BK(SFX, VAR, B, 3)                                       \
        HAPLA_DEFINE_VITERBI_MULTI_BK(SFX, VAR, B, 4)                                       \
        HAPLA_DEFINE_VITERBI_MULTI_BK(SFX, VAR, B, 5)                                       \
        HAPLA_DEFINE_VITERBI_MULTI_BK(SFX, VAR, B, 6)                                       \
        HAPLA_DEFINE_VITERBI_MULTI_BK(SFX, VAR, B, 7)                                       \
        HAPLA_DEFINE_VITERBI_MULTI_BK(SFX, VAR, B, 8)                                       \
        HAPLA_DEFINE_VITERBI_MULTI_GEN(SFX, VAR, B)                                         \
        static inline int hapla_viterbi_##SFX##_b##B##_dispatch(                            \
            const double *HAPLA_RESTRICT E, const uint8_t *HAPLA_RESTRICT z,                \
            const double *HAPLA_RESTRICT table, const int64_t *HAPLA_RESTRICT c,            \
            const uint8_t *HAPLA_RESTRICT use, int64_t beg, const double *HAPLA_RESTRICT q, \
            uint8_t *HAPLA_RESTRICT D_out, uint8_t *HAPLA_RESTRICT votes8,                  \
            uint32_t *HAPLA_RESTRICT votes32, uint8_t *HAPLA_RESTRICT prev,                 \
            int64_t W, int64_t K, const double *HAPLA_RESTRICT step_a,                      \
            const double *HAPLA_RESTRICT step_ls, int64_t step_stride                       \
        ) {                                                                                 \
            switch (K) {                                                                    \
                case 2:                                                                     \
                    return hapla_viterbi_##SFX##_b##B##_k2(                                 \
                        E, z, table, c, use, beg, q, D_out, votes8, votes32, prev, W,       \
                        step_a, step_ls, step_stride);                                      \
                case 3:                                                                     \
                    return hapla_viterbi_##SFX##_b##B##_k3(                                 \
                        E, z, table, c, use, beg, q, D_out, votes8, votes32, prev, W,       \
                        step_a, step_ls, step_stride);                                      \
                case 4:                                                                     \
                    return hapla_viterbi_##SFX##_b##B##_k4(                                 \
                        E, z, table, c, use, beg, q, D_out, votes8, votes32, prev, W,       \
                        step_a, step_ls, step_stride);                                      \
                case 5:                                                                     \
                    return hapla_viterbi_##SFX##_b##B##_k5(                                 \
                        E, z, table, c, use, beg, q, D_out, votes8, votes32, prev, W,       \
                        step_a, step_ls, step_stride);                                      \
                case 6:                                                                     \
                    return hapla_viterbi_##SFX##_b##B##_k6(                                 \
                        E, z, table, c, use, beg, q, D_out, votes8, votes32, prev, W,       \
                        step_a, step_ls, step_stride);                                      \
                case 7:                                                                     \
                    return hapla_viterbi_##SFX##_b##B##_k7(                                 \
                        E, z, table, c, use, beg, q, D_out, votes8, votes32, prev, W,       \
                        step_a, step_ls, step_stride);                                      \
                case 8:                                                                     \
                    return hapla_viterbi_##SFX##_b##B##_k8(                                 \
                        E, z, table, c, use, beg, q, D_out, votes8, votes32, prev, W,       \
                        step_a, step_ls, step_stride);                                      \
                default:                                                                    \
                    return hapla_viterbi_##SFX##_b##B##_gen(                                \
                        E, z, table, c, use, beg, q, D_out, votes8, votes32, prev, W, K,    \
                        step_a, step_ls, step_stride);                                      \
            }                                                                               \
        }

    HAPLA_DEFINE_VITERBI_MULTI_FOR_B(const, 0, 2)
    HAPLA_DEFINE_VITERBI_MULTI_FOR_B(const, 0, 4)
    HAPLA_DEFINE_VITERBI_MULTI_FOR_B(const, 0, 5)
    HAPLA_DEFINE_VITERBI_MULTI_FOR_B(var, 1, 2)
    HAPLA_DEFINE_VITERBI_MULTI_FOR_B(var, 1, 4)
    HAPLA_DEFINE_VITERBI_MULTI_FOR_B(var, 1, 5)

    static inline int hapla_viterbi_multi_dispatch(
        int B, const double *HAPLA_RESTRICT E, const uint8_t *HAPLA_RESTRICT z,
        const double *HAPLA_RESTRICT table, const int64_t *HAPLA_RESTRICT c,
        const uint8_t *HAPLA_RESTRICT use, int64_t beg, const double *HAPLA_RESTRICT q,
        uint8_t *HAPLA_RESTRICT D_out, uint8_t *HAPLA_RESTRICT votes8,
        uint32_t *HAPLA_RESTRICT votes32, uint8_t *HAPLA_RESTRICT prev,
        int64_t W, int64_t K, const double *HAPLA_RESTRICT step_a,
        const double *HAPLA_RESTRICT step_ls, int64_t step_stride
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
                if (D_out != NULL) D_out[w] = 0;
                else if (votes8 != NULL) votes8[w] += (uint8_t)B;
                else votes32[w] += (uint32_t)B;
            }
            return 0;
        }
        if (step_stride > 0) {
            switch (B) {
                case 5:
                    return hapla_viterbi_var_b5_dispatch(
                        E, z, table, c, use, beg, q, D_out, votes8, votes32, prev, W, K,
                        step_a, step_ls, step_stride);
                case 4:
                    return hapla_viterbi_var_b4_dispatch(
                        E, z, table, c, use, beg, q, D_out, votes8, votes32, prev, W, K,
                        step_a, step_ls, step_stride);
                default:
                    return hapla_viterbi_var_b2_dispatch(
                        E, z, table, c, use, beg, q, D_out, votes8, votes32, prev, W, K,
                        step_a, step_ls, step_stride);
            }
        }
        switch (B) {
            case 5:
                return hapla_viterbi_const_b5_dispatch(
                    E, z, table, c, use, beg, q, D_out, votes8, votes32, prev, W, K,
                    step_a, NULL, 0);
            case 4:
                return hapla_viterbi_const_b4_dispatch(
                    E, z, table, c, use, beg, q, D_out, votes8, votes32, prev, W, K,
                    step_a, NULL, 0);
            default:
                return hapla_viterbi_const_b2_dispatch(
                    E, z, table, c, use, beg, q, D_out, votes8, votes32, prev, W, K,
                    step_a, NULL, 0);
        }
    }

    // Probability-space dating forward pass (one division per window)
    #define HAPLA_DEFINE_MAP_FWD(K)                                                         \
    static inline double hapla_map_fwd_k##K(                                                \
        const uint8_t *HAPLA_RESTRICT z,                                                    \
        const double *HAPLA_RESTRICT p,                                                     \
        const int64_t *HAPLA_RESTRICT c,                                                    \
        const uint8_t *HAPLA_RESTRICT use,                                                  \
        const double *HAPLA_RESTRICT q,                                                     \
        const double *HAPLA_RESTRICT step,                                                  \
        int64_t W                                                                           \
    ) {                                                                                     \
        double ql[K], f[K];                                                                 \
        for (int k = 0; k < K; k++) ql[k] = q[k];                                           \
        int64_t a = z[0];                                                                   \
        const double *pw = NULL;                                                            \
        if (use[0] && a != 255) {                                                           \
            if (a >= c[1] - c[0]) return -INFINITY;                                         \
            pw = p + (c[0] + a) * K;                                                        \
        }                                                                                   \
        double norm = 0.0;                                                                  \
        for (int k = 0; k < K; k++) {                                                       \
            double u = ql[k];                                                               \
            double pk = pw != NULL ? pw[k] : 1.0;                                           \
            double fk = u * pk;                                                             \
            if (u > 0.0 && pk > 0.0 && fk < 1e-200) return -INFINITY;                       \
            f[k] = fk;                                                                      \
            norm += fk;                                                                     \
        }                                                                                   \
        if (!(norm > 0.0)) return -INFINITY;                                                \
        double ll = 0.0, prod = norm;                                                       \
        if (prod < 1e-100 || prod > 1e100) { ll += log(prod); prod = 1.0; }                 \
        double inv = 1.0 / norm;                                                            \
        for (int k = 0; k < K; k++) f[k] *= inv;                                            \
        for (int64_t w = 1; w < W; w++) {                                                   \
            a = z[w];                                                                       \
            pw = NULL;                                                                      \
            if (use[w] && a != 255) {                                                       \
                if (a >= c[w + 1] - c[w]) return -INFINITY;                                 \
                pw = p + (c[w] + a) * K;                                                    \
            }                                                                               \
            double e = step[4 * w + 1];                                                     \
            double s = step[4 * w + 2];                                                     \
            norm = 0.0;                                                                     \
            for (int k = 0; k < K; k++) {                                                   \
                double u = e * f[k] + s * ql[k];                                            \
                double pk = pw != NULL ? pw[k] : 1.0;                                       \
                double fk = u * pk;                                                         \
                if (                                                                        \
                    (u > 0.0 || (e > 0.0 && f[k] > 0.0) || (s > 0.0 && ql[k] > 0.0))        \
                    && pk > 0.0 && fk < 1e-200                                              \
                ) return -INFINITY;                                                         \
                f[k] = fk;                                                                  \
                norm += fk;                                                                 \
            }                                                                               \
            if (!(norm > 0.0)) return -INFINITY;                                            \
            prod *= norm;                                                                   \
            if (prod < 1e-100 || prod > 1e100) { ll += log(prod); prod = 1.0; }             \
            inv = 1.0 / norm;                                                               \
            for (int k = 0; k < K; k++) f[k] *= inv;                                        \
        }                                                                                   \
        return ll + log(prod);                                                              \
    }

    HAPLA_DEFINE_MAP_FWD(2)
    HAPLA_DEFINE_MAP_FWD(3)
    HAPLA_DEFINE_MAP_FWD(4)
    HAPLA_DEFINE_MAP_FWD(5)
    HAPLA_DEFINE_MAP_FWD(6)
    HAPLA_DEFINE_MAP_FWD(7)
    HAPLA_DEFINE_MAP_FWD(8)

    static inline double hapla_map_fwd_prob(
        const uint8_t *HAPLA_RESTRICT z,
        const double *HAPLA_RESTRICT p,
        const int64_t *HAPLA_RESTRICT c,
        const uint8_t *HAPLA_RESTRICT use,
        const double *HAPLA_RESTRICT q,
        const double *HAPLA_RESTRICT step,
        int64_t W,
        int64_t K
    ) {
        switch (K) {
            case 2: return hapla_map_fwd_k2(z, p, c, use, q, step, W);
            case 3: return hapla_map_fwd_k3(z, p, c, use, q, step, W);
            case 4: return hapla_map_fwd_k4(z, p, c, use, q, step, W);
            case 5: return hapla_map_fwd_k5(z, p, c, use, q, step, W);
            case 6: return hapla_map_fwd_k6(z, p, c, use, q, step, W);
            case 7: return hapla_map_fwd_k7(z, p, c, use, q, step, W);
            case 8: return hapla_map_fwd_k8(z, p, c, use, q, step, W);
            default: {
                double ql[256], f[256];
                for (int64_t k = 0; k < K; k++) ql[k] = q[k];
                int64_t a = z[0];
                const double *pw = NULL;
                if (use[0] && a != 255) {
                    if (a >= c[1] - c[0]) return -INFINITY;
                    pw = p + (c[0] + a) * K;
                }
                double norm = 0.0;
                for (int64_t k = 0; k < K; k++) {
                    double u = ql[k];
                    double pk = pw != NULL ? pw[k] : 1.0;
                    double fk = u * pk;
                    if (u > 0.0 && pk > 0.0 && fk < 1e-200) return -INFINITY;
                    f[k] = fk;
                    norm += fk;
                }
                if (!(norm > 0.0)) return -INFINITY;
                double ll = 0.0, prod = norm;
                if (prod < 1e-100 || prod > 1e100) { ll += log(prod); prod = 1.0; }
                double inv = 1.0 / norm;
                for (int64_t k = 0; k < K; k++) f[k] *= inv;
                for (int64_t w = 1; w < W; w++) {
                    a = z[w];
                    pw = NULL;
                    if (use[w] && a != 255) {
                        if (a >= c[w + 1] - c[w]) return -INFINITY;
                        pw = p + (c[w] + a) * K;
                    }
                    double e = step[4 * w + 1];
                    double s = step[4 * w + 2];
                    norm = 0.0;
                    for (int64_t k = 0; k < K; k++) {
                        double u = e * f[k] + s * ql[k];
                        double pk = pw != NULL ? pw[k] : 1.0;
                        double fk = u * pk;
                        if (
                            (u > 0.0 || (e > 0.0 && f[k] > 0.0) || (s > 0.0 && ql[k] > 0.0))
                            && pk > 0.0 && fk < 1e-200
                        ) return -INFINITY;
                        f[k] = fk;
                        norm += fk;
                    }
                    if (!(norm > 0.0)) return -INFINITY;
                    prod *= norm;
                    if (prod < 1e-100 || prod > 1e100) { ll += log(prod); prod = 1.0; }
                    inv = 1.0 / norm;
                    for (int64_t k = 0; k < K; k++) f[k] *= inv;
                }
                return ll + log(prod);
            }
        }
    }

    // Division-free formatting for uint8 paths and float64 posteriors
    static inline size_t hapla_fmt_u8_rows(
        const uint8_t *HAPLA_RESTRICT D,
        int64_t r0,
        int64_t r1,
        int64_t W,
        uint8_t *HAPLA_RESTRICT buf
    ) {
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

    // Lazy-rescaled multi-rate forward/backward (constant alpha or variable distance steps)
    #define HAPLA_DEFINE_FB_LAZY_BK(SFX, VAR, B, K)                                         \
    static inline int hapla_fb_lazy_##SFX##_b##B##_k##K(                                    \
        const double *HAPLA_RESTRICT S,                                                     \
        double shift_sum,                                                                   \
        double *HAPLA_RESTRICT F,                                                           \
        double *HAPLA_RESTRICT c_post,                                                      \
        int64_t *HAPLA_RESTRICT resc_w,                                                     \
        double *HAPLA_RESTRICT resc_inv,                                                    \
        const double *HAPLA_RESTRICT q,                                                     \
        const double *G_in,                                                                 \
        double *G_out,                                                                      \
        double *HAPLA_RESTRICT count,                                                       \
        uint8_t *HAPLA_RESTRICT D_out,                                                      \
        double *HAPLA_RESTRICT P_out,                                                       \
        const uint8_t *HAPLA_RESTRICT act,                                                  \
        int64_t W,                                                                          \
        const double *HAPLA_RESTRICT e_arr,                                                 \
        const double *HAPLA_RESTRICT s_arr,                                                 \
        int64_t step_stride,                                                                \
        double weight,                                                                      \
        int first,                                                                          \
        double *HAPLA_RESTRICT ll_out                                                       \
    ) {                                                                                     \
        (void)step_stride;                                                                  \
        double ql[K], ev0[B], sv0[B], wsv0[B], f[K][B], sum_f[B], ll[B];                    \
        for (int k = 0; k < K; k++) ql[k] = q[k];                                           \
        for (int j = 0; j < B; j++) {                                                       \
            ev0[j] = (VAR) ? 0.0 : e_arr[j];                                                \
            sv0[j] = (VAR) ? 0.0 : s_arr[j];                                                \
            wsv0[j] = weight * sv0[j];                                                      \
            ll[j] = 0.0;                                                                    \
        }                                                                                   \
        double sum0 = 0.0;                                                                  \
        for (int k = 0; k < K; k++) {                                                       \
            double fk0 = S[k] * ql[k];                                                      \
            sum0 += fk0;                                                                    \
            for (int j = 0; j < B; j++) f[k][j] = fk0;                                      \
        }                                                                                   \
        if (!(sum0 >= 1e-140)) return -1;                                                   \
        if (!(sum0 >= 1e-50)) {                                                             \
            double inv0 = 1.0 / sum0;                                                       \
            double l0 = log(sum0);                                                          \
            for (int j = 0; j < B; j++) { ll[j] = l0; sum_f[j] = 1.0; }                     \
            for (int k = 0; k < K; k++) {                                                   \
                double fk0 = f[k][0] * inv0;                                                \
                for (int j = 0; j < B; j++) f[k][j] = fk0;                                  \
            }                                                                               \
        } else {                                                                            \
            for (int j = 0; j < B; j++) sum_f[j] = sum0;                                    \
        }                                                                                   \
        int64_t n_resc = 0;                                                                 \
        if (G_out == NULL && D_out == NULL) {                                               \
            for (int64_t w = 1; w < W; w++) {                                               \
                const double *HAPLA_RESTRICT sw = S + w * K;                                \
                const double *HAPLA_RESTRICT ev = (VAR) ? (e_arr + w * step_stride) : ev0;  \
                const double *HAPLA_RESTRICT sv = (VAR) ? (s_arr + w * step_stride) : sv0;  \
                double s_sum[B];                                                            \
                int zero_step = 0;                                                          \
                for (int j = 0; j < B; j++) {                                               \
                    s_sum[j] = sv[j] * sum_f[j];                                            \
                    sum_f[j] = 0.0;                                                         \
                    if (VAR) zero_step |= (sv[j] == 0.0);                                   \
                }                                                                           \
                if (VAR && zero_step) {                                                     \
                    for (int k = 0; k < K; k++) {                                           \
                        double swk = sw[k];                                                 \
                        double qk = ql[k];                                                  \
                        for (int j = 0; j < B; j++) {                                       \
                            double u = ev[j] * f[k][j] + s_sum[j] * qk;                     \
                            double fk = swk * u;                                            \
                            if (u > 0.0 && swk > 0.0 && fk < 1e-200) return -1;             \
                            f[k][j] = fk;                                                   \
                            sum_f[j] += fk;                                                 \
                        }                                                                   \
                    }                                                                       \
                } else {                                                                    \
                    for (int k = 0; k < K; k++) {                                           \
                        double swk = sw[k];                                                 \
                        double qk = ql[k];                                                  \
                        for (int j = 0; j < B; j++) {                                       \
                            double fk = swk * (ev[j] * f[k][j] + s_sum[j] * qk);            \
                            f[k][j] = fk;                                                   \
                            sum_f[j] += fk;                                                 \
                        }                                                                   \
                    }                                                                       \
                }                                                                           \
                double min_s = sum_f[0];                                                    \
                for (int j = 1; j < B; j++) {                                               \
                    if (!(sum_f[j] >= min_s)) min_s = sum_f[j];                             \
                }                                                                           \
                if (!(min_s >= 1e-50)) {                                                    \
                    double inv[B];                                                          \
                    for (int j = 0; j < B; j++) {                                           \
                        if (!(sum_f[j] >= 1e-140)) return -1;                               \
                        inv[j] = 1.0 / sum_f[j];                                            \
                        ll[j] += log(sum_f[j]);                                             \
                        sum_f[j] = 1.0;                                                     \
                    }                                                                       \
                    for (int k = 0; k < K; k++) {                                           \
                        for (int j = 0; j < B; j++) f[k][j] *= inv[j];                      \
                    }                                                                       \
                }                                                                           \
            }                                                                               \
            for (int j = 0; j < B; j++) ll_out[j] = shift_sum + (ll[j] + log(sum_f[j]));    \
            return 0;                                                                       \
        }                                                                                   \
        for (int k = 0; k < K; k++) {                                                       \
            for (int j = 0; j < B; j++) F[k * B + j] = f[k][j];                             \
        }                                                                                   \
        if (count != NULL) {                                                                \
            for (int j = 0; j < B; j++) c_post[j] = sum_f[j];                               \
        }                                                                                   \
        for (int64_t w = 1; w < W; w++) {                                                   \
            const double *HAPLA_RESTRICT sw = S + w * K;                                    \
            double *HAPLA_RESTRICT fw = F + w * K * B;                                      \
            const double *HAPLA_RESTRICT ev = (VAR) ? (e_arr + w * step_stride) : ev0;      \
            const double *HAPLA_RESTRICT sv = (VAR) ? (s_arr + w * step_stride) : sv0;      \
            double s_sum[B];                                                                \
            int zero_step = 0;                                                              \
            for (int j = 0; j < B; j++) {                                                   \
                s_sum[j] = sv[j] * sum_f[j];                                                \
                sum_f[j] = 0.0;                                                             \
                if (VAR) zero_step |= (sv[j] == 0.0);                                       \
            }                                                                               \
            if (VAR && zero_step) {                                                         \
                for (int k = 0; k < K; k++) {                                               \
                    double swk = sw[k];                                                     \
                    double qk = ql[k];                                                      \
                    for (int j = 0; j < B; j++) {                                           \
                        double u = ev[j] * f[k][j] + s_sum[j] * qk;                         \
                        double fk = swk * u;                                                \
                        if (u > 0.0 && swk > 0.0 && fk < 1e-200) return -1;                 \
                        f[k][j] = fk;                                                       \
                        sum_f[j] += fk;                                                     \
                    }                                                                       \
                }                                                                           \
            } else {                                                                        \
                for (int k = 0; k < K; k++) {                                               \
                    double swk = sw[k];                                                     \
                    double qk = ql[k];                                                      \
                    for (int j = 0; j < B; j++) {                                           \
                        double fk = swk * (ev[j] * f[k][j] + s_sum[j] * qk);                \
                        f[k][j] = fk;                                                       \
                        sum_f[j] += fk;                                                     \
                    }                                                                       \
                }                                                                           \
            }                                                                               \
            double min_s = sum_f[0];                                                        \
            for (int j = 1; j < B; j++) {                                                   \
                if (!(sum_f[j] >= min_s)) min_s = sum_f[j];                                 \
            }                                                                               \
            if (!(min_s >= 1e-50)) {                                                        \
                double inv[B];                                                              \
                double *ri = resc_inv + n_resc * B;                                         \
                for (int j = 0; j < B; j++) {                                               \
                    if (!(sum_f[j] >= 1e-140)) return -1;                                   \
                    inv[j] = 1.0 / sum_f[j];                                                \
                    ri[j] = inv[j];                                                         \
                    ll[j] += log(sum_f[j]);                                                 \
                    sum_f[j] = 1.0;                                                         \
                }                                                                           \
                resc_w[n_resc++] = w;                                                       \
                for (int k = 0; k < K; k++) {                                               \
                    for (int j = 0; j < B; j++) f[k][j] *= inv[j];                          \
                }                                                                           \
            }                                                                               \
            for (int k = 0; k < K; k++) {                                                   \
                for (int j = 0; j < B; j++) fw[k * B + j] = f[k][j];                        \
            }                                                                               \
            if (count != NULL) {                                                            \
                double *cp = c_post + w * B;                                                \
                for (int j = 0; j < B; j++) cp[j] = sum_f[j];                               \
            }                                                                               \
        }                                                                                   \
        for (int j = 0; j < B; j++) ll_out[j] = shift_sum + (ll[j] + log(sum_f[j]));        \
        double b[K][B], v[K][B];                                                            \
        for (int j = 0; j < B; j++) {                                                       \
            double inv_e = 1.0 / sum_f[j];                                                  \
            for (int k = 0; k < K; k++) b[k][j] = inv_e;                                    \
        }                                                                                   \
        int64_t next_resc = n_resc - 1;                                                     \
        int64_t next_rw = next_resc >= 0 ? resc_w[next_resc] : -1;                          \
        if (D_out != NULL) {                                                                \
            double row_val[K];                                                              \
            for (int64_t w = W - 1; w >= 1; w--) {                                          \
                const double *HAPLA_RESTRICT fw = F + w * K * B;                            \
                const double *HAPLA_RESTRICT sw = S + w * K;                                \
                const double *gi = first ? NULL : (G_in + w * K);                           \
                const double *HAPLA_RESTRICT ev = (VAR) ? (e_arr + w * step_stride) : ev0;  \
                const double *HAPLA_RESTRICT sv = (VAR) ? (s_arr + w * step_stride) : sv0;  \
                double total[B];                                                            \
                for (int j = 0; j < B; j++) total[j] = 0.0;                                 \
                for (int k = 0; k < K; k++) {                                               \
                    double gsum = 0.0;                                                      \
                    double swk = sw[k];                                                     \
                    double qk = ql[k];                                                      \
                    for (int j = 0; j < B; j++) {                                           \
                        double bkj = b[k][j];                                               \
                        gsum += fw[k * B + j] * bkj;                                        \
                        double vkj = swk * bkj;                                             \
                        v[k][j] = vkj;                                                      \
                        total[j] += qk * vkj;                                               \
                    }                                                                       \
                    row_val[k] = first ? (weight * gsum) : (gi[k] + weight * gsum);         \
                }                                                                           \
                double best = row_val[0];                                                   \
                int dst = 0;                                                                \
                for (int k = 1; k < K; k++) {                                               \
                    if (row_val[k] > best) { best = row_val[k]; dst = k; }                  \
                }                                                                           \
                D_out[w] = act != NULL ? act[dst] : (uint8_t)dst;                           \
                if (P_out != NULL) P_out[w] = best;                                         \
                if (w == next_rw) {                                                         \
                    const double *ri = resc_inv + next_resc * B;                            \
                    double e_sc[B], st_sc[B];                                               \
                    for (int j = 0; j < B; j++) {                                           \
                        if (VAR && !isfinite(total[j])) return -1;                          \
                        e_sc[j] = ev[j] * ri[j];                                            \
                        st_sc[j] = (sv[j] * total[j]) * ri[j];                              \
                    }                                                                       \
                    for (int k = 0; k < K; k++) {                                           \
                        for (int j = 0; j < B; j++) {                                       \
                            double bkj = e_sc[j] * v[k][j] + st_sc[j];                      \
                            if (VAR && !(bkj <= 1e140)) return -1;                          \
                            b[k][j] = bkj;                                                  \
                        }                                                                   \
                    }                                                                       \
                    next_resc--;                                                            \
                    next_rw = next_resc >= 0 ? resc_w[next_resc] : -1;                      \
                } else {                                                                    \
                    double st[B];                                                           \
                    for (int j = 0; j < B; j++) st[j] = sv[j] * total[j];                   \
                    for (int k = 0; k < K; k++) {                                           \
                        for (int j = 0; j < B; j++) b[k][j] = ev[j] * v[k][j] + st[j];      \
                    }                                                                       \
                }                                                                           \
            }                                                                               \
            for (int k = 0; k < K; k++) {                                                   \
                double gsum = 0.0;                                                          \
                for (int j = 0; j < B; j++) gsum += F[k * B + j] * b[k][j];                 \
                row_val[k] = first ? (weight * gsum) : (G_in[k] + weight * gsum);           \
            }                                                                               \
            double best = row_val[0];                                                       \
            int dst = 0;                                                                    \
            for (int k = 1; k < K; k++) {                                                   \
                if (row_val[k] > best) { best = row_val[k]; dst = k; }                      \
            }                                                                               \
            D_out[0] = act != NULL ? act[dst] : (uint8_t)dst;                               \
            if (P_out != NULL) P_out[0] = best;                                             \
            return 0;                                                                       \
        }                                                                                   \
        if (count != NULL) {                                                                \
            double c_acc[K][B];                                                             \
            for (int k = 0; k < K; k++) {                                                   \
                for (int j = 0; j < B; j++) c_acc[k][j] = 0.0;                              \
            }                                                                               \
            for (int64_t w = W - 1; w >= 1; w--) {                                          \
                const double *HAPLA_RESTRICT fw = F + w * K * B;                            \
                const double *HAPLA_RESTRICT sw = S + w * K;                                \
                const double *gi = first ? NULL : (G_in + w * K);                           \
                double *go = G_out + w * K;                                                 \
                const double *cp = c_post + (w - 1) * B;                                    \
                const double *HAPLA_RESTRICT ev = (VAR) ? (e_arr + w * step_stride) : ev0;  \
                const double *HAPLA_RESTRICT sv = (VAR) ? (s_arr + w * step_stride) : sv0;  \
                double total[B], ws_c[B];                                                   \
                int is_rw = (w == next_rw);                                                 \
                const double *ri = is_rw ? (resc_inv + next_resc * B) : NULL;               \
                for (int j = 0; j < B; j++) {                                               \
                    total[j] = 0.0;                                                         \
                    double wsvj = (VAR) ? (weight * sv[j]) : wsv0[j];                       \
                    ws_c[j] = is_rw ? ((wsvj * cp[j]) * ri[j]) : (wsvj * cp[j]);            \
                }                                                                           \
                for (int k = 0; k < K; k++) {                                               \
                    double gsum = 0.0;                                                      \
                    double swk = sw[k];                                                     \
                    double qk = ql[k];                                                      \
                    for (int j = 0; j < B; j++) {                                           \
                        double bkj = b[k][j];                                               \
                        gsum += fw[k * B + j] * bkj;                                        \
                        double vkj = swk * bkj;                                             \
                        v[k][j] = vkj;                                                      \
                        total[j] += qk * vkj;                                               \
                        c_acc[k][j] += (ws_c[j] * qk) * vkj;                                \
                    }                                                                       \
                    go[k] = first ? (weight * gsum) : (gi[k] + weight * gsum);              \
                }                                                                           \
                if (is_rw) {                                                                \
                    double e_sc[B], st_sc[B];                                               \
                    for (int j = 0; j < B; j++) {                                           \
                        if (VAR && !isfinite(total[j])) return -1;                          \
                        e_sc[j] = ev[j] * ri[j];                                            \
                        st_sc[j] = (sv[j] * total[j]) * ri[j];                              \
                    }                                                                       \
                    for (int k = 0; k < K; k++) {                                           \
                        for (int j = 0; j < B; j++) {                                       \
                            double bkj = e_sc[j] * v[k][j] + st_sc[j];                      \
                            if (VAR && !(bkj <= 1e140)) return -1;                          \
                            b[k][j] = bkj;                                                  \
                        }                                                                   \
                    }                                                                       \
                    next_resc--;                                                            \
                    next_rw = next_resc >= 0 ? resc_w[next_resc] : -1;                      \
                } else {                                                                    \
                    double st[B];                                                           \
                    for (int j = 0; j < B; j++) st[j] = sv[j] * total[j];                   \
                    for (int k = 0; k < K; k++) {                                           \
                        for (int j = 0; j < B; j++) b[k][j] = ev[j] * v[k][j] + st[j];      \
                    }                                                                       \
                }                                                                           \
            }                                                                               \
            for (int k = 0; k < K; k++) {                                                   \
                double gsum = 0.0, csum = 0.0;                                              \
                for (int j = 0; j < B; j++) {                                               \
                    gsum += F[k * B + j] * b[k][j];                                         \
                    csum += c_acc[k][j];                                                    \
                }                                                                           \
                double val = weight * gsum;                                                 \
                G_out[k] = first ? val : (G_in[k] + weight * gsum);                         \
                count[k] += csum + val;                                                     \
            }                                                                               \
        } else {                                                                            \
            for (int64_t w = W - 1; w >= 1; w--) {                                          \
                const double *HAPLA_RESTRICT fw = F + w * K * B;                            \
                const double *HAPLA_RESTRICT sw = S + w * K;                                \
                const double *gi = first ? NULL : (G_in + w * K);                           \
                double *go = G_out + w * K;                                                 \
                const double *HAPLA_RESTRICT ev = (VAR) ? (e_arr + w * step_stride) : ev0;  \
                const double *HAPLA_RESTRICT sv = (VAR) ? (s_arr + w * step_stride) : sv0;  \
                double total[B];                                                            \
                for (int j = 0; j < B; j++) total[j] = 0.0;                                 \
                for (int k = 0; k < K; k++) {                                               \
                    double gsum = 0.0;                                                      \
                    double swk = sw[k];                                                     \
                    double qk = ql[k];                                                      \
                    for (int j = 0; j < B; j++) {                                           \
                        double bkj = b[k][j];                                               \
                        gsum += fw[k * B + j] * bkj;                                        \
                        double vkj = swk * bkj;                                             \
                        v[k][j] = vkj;                                                      \
                        total[j] += qk * vkj;                                               \
                    }                                                                       \
                    go[k] = first ? (weight * gsum) : (gi[k] + weight * gsum);              \
                }                                                                           \
                if (w == next_rw) {                                                         \
                    const double *ri = resc_inv + next_resc * B;                            \
                    double e_sc[B], st_sc[B];                                               \
                    for (int j = 0; j < B; j++) {                                           \
                        if (VAR && !isfinite(total[j])) return -1;                          \
                        e_sc[j] = ev[j] * ri[j];                                            \
                        st_sc[j] = (sv[j] * total[j]) * ri[j];                              \
                    }                                                                       \
                    for (int k = 0; k < K; k++) {                                           \
                        for (int j = 0; j < B; j++) {                                       \
                            double bkj = e_sc[j] * v[k][j] + st_sc[j];                      \
                            if (VAR && !(bkj <= 1e140)) return -1;                          \
                            b[k][j] = bkj;                                                  \
                        }                                                                   \
                    }                                                                       \
                    next_resc--;                                                            \
                    next_rw = next_resc >= 0 ? resc_w[next_resc] : -1;                      \
                } else {                                                                    \
                    double st[B];                                                           \
                    for (int j = 0; j < B; j++) st[j] = sv[j] * total[j];                   \
                    for (int k = 0; k < K; k++) {                                           \
                        for (int j = 0; j < B; j++) b[k][j] = ev[j] * v[k][j] + st[j];      \
                    }                                                                       \
                }                                                                           \
            }                                                                               \
            for (int k = 0; k < K; k++) {                                                   \
                double gsum = 0.0;                                                          \
                for (int j = 0; j < B; j++) gsum += F[k * B + j] * b[k][j];                 \
                G_out[k] = first ? (weight * gsum) : (G_in[k] + weight * gsum);             \
            }                                                                               \
        }                                                                                   \
        return 0;                                                                           \
    }

    #define HAPLA_DEFINE_FB_LAZY_GEN(SFX, VAR, B)                                           \
    static inline int hapla_fb_lazy_##SFX##_b##B##_gen(                                     \
        const double *HAPLA_RESTRICT S,                                                     \
        double shift_sum,                                                                   \
        double *HAPLA_RESTRICT F,                                                           \
        double *HAPLA_RESTRICT c_post,                                                      \
        int64_t *HAPLA_RESTRICT resc_w,                                                     \
        double *HAPLA_RESTRICT resc_inv,                                                    \
        const double *HAPLA_RESTRICT q,                                                     \
        const double *G_in,                                                                 \
        double *G_out,                                                                      \
        double *HAPLA_RESTRICT count,                                                       \
        uint8_t *HAPLA_RESTRICT D_out,                                                      \
        double *HAPLA_RESTRICT P_out,                                                       \
        const uint8_t *HAPLA_RESTRICT act,                                                  \
        int64_t W,                                                                          \
        int64_t K,                                                                          \
        const double *HAPLA_RESTRICT e_arr,                                                 \
        const double *HAPLA_RESTRICT s_arr,                                                 \
        int64_t step_stride,                                                                \
        double weight,                                                                      \
        int first,                                                                          \
        double *HAPLA_RESTRICT ll_out                                                       \
    ) {                                                                                     \
        (void)step_stride;                                                                  \
        double ql[256], ev0[B], sv0[B], wsv0[B], f[256][B], sum_f[B], ll[B];                \
        for (int64_t k = 0; k < K; k++) ql[k] = q[k];                                       \
        for (int j = 0; j < B; j++) {                                                       \
            ev0[j] = (VAR) ? 0.0 : e_arr[j];                                                \
            sv0[j] = (VAR) ? 0.0 : s_arr[j];                                                \
            wsv0[j] = weight * sv0[j];                                                      \
            ll[j] = 0.0;                                                                    \
        }                                                                                   \
        double sum0 = 0.0;                                                                  \
        for (int64_t k = 0; k < K; k++) {                                                   \
            double fk0 = S[k] * ql[k];                                                      \
            sum0 += fk0;                                                                    \
            for (int j = 0; j < B; j++) f[k][j] = fk0;                                      \
        }                                                                                   \
        if (!(sum0 >= 1e-140)) return -1;                                                   \
        if (!(sum0 >= 1e-50)) {                                                             \
            double inv0 = 1.0 / sum0;                                                       \
            double l0 = log(sum0);                                                          \
            for (int j = 0; j < B; j++) { ll[j] = l0; sum_f[j] = 1.0; }                     \
            for (int64_t k = 0; k < K; k++) {                                               \
                double fk0 = f[k][0] * inv0;                                                \
                for (int j = 0; j < B; j++) f[k][j] = fk0;                                  \
            }                                                                               \
        } else {                                                                            \
            for (int j = 0; j < B; j++) sum_f[j] = sum0;                                    \
        }                                                                                   \
        int64_t n_resc = 0;                                                                 \
        if (G_out == NULL && D_out == NULL) {                                               \
            for (int64_t w = 1; w < W; w++) {                                               \
                const double *HAPLA_RESTRICT sw = S + w * K;                                \
                const double *HAPLA_RESTRICT ev = (VAR) ? (e_arr + w * step_stride) : ev0;  \
                const double *HAPLA_RESTRICT sv = (VAR) ? (s_arr + w * step_stride) : sv0;  \
                double s_sum[B];                                                            \
                int zero_step = 0;                                                          \
                for (int j = 0; j < B; j++) {                                               \
                    s_sum[j] = sv[j] * sum_f[j];                                            \
                    sum_f[j] = 0.0;                                                         \
                    if (VAR) zero_step |= (sv[j] == 0.0);                                   \
                }                                                                           \
                if (VAR && zero_step) {                                                     \
                    for (int64_t k = 0; k < K; k++) {                                       \
                        double swk = sw[k];                                                 \
                        double qk = ql[k];                                                  \
                        for (int j = 0; j < B; j++) {                                       \
                            double u = ev[j] * f[k][j] + s_sum[j] * qk;                     \
                            double fk = swk * u;                                            \
                            if (u > 0.0 && swk > 0.0 && fk < 1e-200) return -1;             \
                            f[k][j] = fk;                                                   \
                            sum_f[j] += fk;                                                 \
                        }                                                                   \
                    }                                                                       \
                } else {                                                                    \
                    for (int64_t k = 0; k < K; k++) {                                       \
                        double swk = sw[k];                                                 \
                        double qk = ql[k];                                                  \
                        for (int j = 0; j < B; j++) {                                       \
                            double fk = swk * (ev[j] * f[k][j] + s_sum[j] * qk);            \
                            f[k][j] = fk;                                                   \
                            sum_f[j] += fk;                                                 \
                        }                                                                   \
                    }                                                                       \
                }                                                                           \
                double min_s = sum_f[0];                                                    \
                for (int j = 1; j < B; j++) {                                               \
                    if (!(sum_f[j] >= min_s)) min_s = sum_f[j];                             \
                }                                                                           \
                if (!(min_s >= 1e-50)) {                                                    \
                    double inv[B];                                                          \
                    for (int j = 0; j < B; j++) {                                           \
                        if (!(sum_f[j] >= 1e-140)) return -1;                               \
                        inv[j] = 1.0 / sum_f[j];                                            \
                        ll[j] += log(sum_f[j]);                                             \
                        sum_f[j] = 1.0;                                                     \
                    }                                                                       \
                    for (int64_t k = 0; k < K; k++) {                                       \
                        for (int j = 0; j < B; j++) f[k][j] *= inv[j];                      \
                    }                                                                       \
                }                                                                           \
            }                                                                               \
            for (int j = 0; j < B; j++) ll_out[j] = shift_sum + (ll[j] + log(sum_f[j]));    \
            return 0;                                                                       \
        }                                                                                   \
        for (int64_t k = 0; k < K; k++) {                                                   \
            for (int j = 0; j < B; j++) F[k * B + j] = f[k][j];                             \
        }                                                                                   \
        if (count != NULL) {                                                                \
            for (int j = 0; j < B; j++) c_post[j] = sum_f[j];                               \
        }                                                                                   \
        for (int64_t w = 1; w < W; w++) {                                                   \
            const double *HAPLA_RESTRICT sw = S + w * K;                                    \
            double *HAPLA_RESTRICT fw = F + w * K * B;                                      \
            const double *HAPLA_RESTRICT ev = (VAR) ? (e_arr + w * step_stride) : ev0;      \
            const double *HAPLA_RESTRICT sv = (VAR) ? (s_arr + w * step_stride) : sv0;      \
            double s_sum[B];                                                                \
            int zero_step = 0;                                                              \
            for (int j = 0; j < B; j++) {                                                   \
                s_sum[j] = sv[j] * sum_f[j];                                                \
                sum_f[j] = 0.0;                                                             \
                if (VAR) zero_step |= (sv[j] == 0.0);                                       \
            }                                                                               \
            if (VAR && zero_step) {                                                         \
                for (int64_t k = 0; k < K; k++) {                                           \
                    double swk = sw[k];                                                     \
                    double qk = ql[k];                                                      \
                    for (int j = 0; j < B; j++) {                                           \
                        double u = ev[j] * f[k][j] + s_sum[j] * qk;                         \
                        double fk = swk * u;                                                \
                        if (u > 0.0 && swk > 0.0 && fk < 1e-200) return -1;                 \
                        f[k][j] = fk;                                                       \
                        sum_f[j] += fk;                                                     \
                    }                                                                       \
                }                                                                           \
            } else {                                                                        \
                for (int64_t k = 0; k < K; k++) {                                           \
                    double swk = sw[k];                                                     \
                    double qk = ql[k];                                                      \
                    for (int j = 0; j < B; j++) {                                           \
                        double fk = swk * (ev[j] * f[k][j] + s_sum[j] * qk);                \
                        f[k][j] = fk;                                                       \
                        sum_f[j] += fk;                                                     \
                    }                                                                       \
                }                                                                           \
            }                                                                               \
            double min_s = sum_f[0];                                                        \
            for (int j = 1; j < B; j++) {                                                   \
                if (!(sum_f[j] >= min_s)) min_s = sum_f[j];                                 \
            }                                                                               \
            if (!(min_s >= 1e-50)) {                                                        \
                double inv[B];                                                              \
                double *ri = resc_inv + n_resc * B;                                         \
                for (int j = 0; j < B; j++) {                                               \
                    if (!(sum_f[j] >= 1e-140)) return -1;                                   \
                    inv[j] = 1.0 / sum_f[j];                                                \
                    ri[j] = inv[j];                                                         \
                    ll[j] += log(sum_f[j]);                                                 \
                    sum_f[j] = 1.0;                                                         \
                }                                                                           \
                resc_w[n_resc++] = w;                                                       \
                for (int64_t k = 0; k < K; k++) {                                           \
                    for (int j = 0; j < B; j++) f[k][j] *= inv[j];                          \
                }                                                                           \
            }                                                                               \
            for (int64_t k = 0; k < K; k++) {                                               \
                for (int j = 0; j < B; j++) fw[k * B + j] = f[k][j];                        \
            }                                                                               \
            if (count != NULL) {                                                            \
                double *cp = c_post + w * B;                                                \
                for (int j = 0; j < B; j++) cp[j] = sum_f[j];                               \
            }                                                                               \
        }                                                                                   \
        for (int j = 0; j < B; j++) ll_out[j] = shift_sum + (ll[j] + log(sum_f[j]));        \
        double b[256][B], v[256][B];                                                        \
        for (int j = 0; j < B; j++) {                                                       \
            double inv_e = 1.0 / sum_f[j];                                                  \
            for (int64_t k = 0; k < K; k++) b[k][j] = inv_e;                                \
        }                                                                                   \
        int64_t next_resc = n_resc - 1;                                                     \
        int64_t next_rw = next_resc >= 0 ? resc_w[next_resc] : -1;                          \
        if (D_out != NULL) {                                                                \
            double row_val[256];                                                            \
            for (int64_t w = W - 1; w >= 1; w--) {                                          \
                const double *HAPLA_RESTRICT fw = F + w * K * B;                            \
                const double *HAPLA_RESTRICT sw = S + w * K;                                \
                const double *gi = first ? NULL : (G_in + w * K);                           \
                const double *HAPLA_RESTRICT ev = (VAR) ? (e_arr + w * step_stride) : ev0;  \
                const double *HAPLA_RESTRICT sv = (VAR) ? (s_arr + w * step_stride) : sv0;  \
                double total[B];                                                            \
                for (int j = 0; j < B; j++) total[j] = 0.0;                                 \
                for (int64_t k = 0; k < K; k++) {                                           \
                    double gsum = 0.0;                                                      \
                    double swk = sw[k];                                                     \
                    double qk = ql[k];                                                      \
                    for (int j = 0; j < B; j++) {                                           \
                        double bkj = b[k][j];                                               \
                        gsum += fw[k * B + j] * bkj;                                        \
                        double vkj = swk * bkj;                                             \
                        v[k][j] = vkj;                                                      \
                        total[j] += qk * vkj;                                               \
                    }                                                                       \
                    row_val[k] = first ? (weight * gsum) : (gi[k] + weight * gsum);         \
                }                                                                           \
                double best = row_val[0];                                                   \
                int64_t dst = 0;                                                            \
                for (int64_t k = 1; k < K; k++) {                                           \
                    if (row_val[k] > best) { best = row_val[k]; dst = k; }                  \
                }                                                                           \
                D_out[w] = act != NULL ? act[dst] : (uint8_t)dst;                           \
                if (P_out != NULL) P_out[w] = best;                                         \
                if (w == next_rw) {                                                         \
                    const double *ri = resc_inv + next_resc * B;                            \
                    double e_sc[B], st_sc[B];                                               \
                    for (int j = 0; j < B; j++) {                                           \
                        if (VAR && !isfinite(total[j])) return -1;                          \
                        e_sc[j] = ev[j] * ri[j];                                            \
                        st_sc[j] = (sv[j] * total[j]) * ri[j];                              \
                    }                                                                       \
                    for (int64_t k = 0; k < K; k++) {                                       \
                        for (int j = 0; j < B; j++) {                                       \
                            double bkj = e_sc[j] * v[k][j] + st_sc[j];                      \
                            if (VAR && !(bkj <= 1e140)) return -1;                          \
                            b[k][j] = bkj;                                                  \
                        }                                                                   \
                    }                                                                       \
                    next_resc--;                                                            \
                    next_rw = next_resc >= 0 ? resc_w[next_resc] : -1;                      \
                } else {                                                                    \
                    double st[B];                                                           \
                    for (int j = 0; j < B; j++) st[j] = sv[j] * total[j];                   \
                    for (int64_t k = 0; k < K; k++) {                                       \
                        for (int j = 0; j < B; j++) b[k][j] = ev[j] * v[k][j] + st[j];      \
                    }                                                                       \
                }                                                                           \
            }                                                                               \
            for (int64_t k = 0; k < K; k++) {                                               \
                double gsum = 0.0;                                                          \
                for (int j = 0; j < B; j++) gsum += F[k * B + j] * b[k][j];                 \
                row_val[k] = first ? (weight * gsum) : (G_in[k] + weight * gsum);           \
            }                                                                               \
            double best = row_val[0];                                                       \
            int64_t dst = 0;                                                                \
            for (int64_t k = 1; k < K; k++) {                                               \
                if (row_val[k] > best) { best = row_val[k]; dst = k; }                      \
            }                                                                               \
            D_out[0] = act != NULL ? act[dst] : (uint8_t)dst;                               \
            if (P_out != NULL) P_out[0] = best;                                             \
            return 0;                                                                       \
        }                                                                                   \
        if (count != NULL) {                                                                \
            double c_acc[256][B];                                                           \
            for (int64_t k = 0; k < K; k++) {                                               \
                for (int j = 0; j < B; j++) c_acc[k][j] = 0.0;                              \
            }                                                                               \
            for (int64_t w = W - 1; w >= 1; w--) {                                          \
                const double *HAPLA_RESTRICT fw = F + w * K * B;                            \
                const double *HAPLA_RESTRICT sw = S + w * K;                                \
                const double *gi = first ? NULL : (G_in + w * K);                           \
                double *go = G_out + w * K;                                                 \
                const double *cp = c_post + (w - 1) * B;                                    \
                const double *HAPLA_RESTRICT ev = (VAR) ? (e_arr + w * step_stride) : ev0;  \
                const double *HAPLA_RESTRICT sv = (VAR) ? (s_arr + w * step_stride) : sv0;  \
                double total[B], ws_c[B];                                                   \
                int is_rw = (w == next_rw);                                                 \
                const double *ri = is_rw ? (resc_inv + next_resc * B) : NULL;               \
                for (int j = 0; j < B; j++) {                                               \
                    total[j] = 0.0;                                                         \
                    double wsvj = (VAR) ? (weight * sv[j]) : wsv0[j];                       \
                    ws_c[j] = is_rw ? ((wsvj * cp[j]) * ri[j]) : (wsvj * cp[j]);            \
                }                                                                           \
                for (int64_t k = 0; k < K; k++) {                                           \
                    double gsum = 0.0;                                                      \
                    double swk = sw[k];                                                     \
                    double qk = ql[k];                                                      \
                    for (int j = 0; j < B; j++) {                                           \
                        double bkj = b[k][j];                                               \
                        gsum += fw[k * B + j] * bkj;                                        \
                        double vkj = swk * bkj;                                             \
                        v[k][j] = vkj;                                                      \
                        total[j] += qk * vkj;                                               \
                        c_acc[k][j] += (ws_c[j] * qk) * vkj;                                \
                    }                                                                       \
                    go[k] = first ? (weight * gsum) : (gi[k] + weight * gsum);              \
                }                                                                           \
                if (is_rw) {                                                                \
                    double e_sc[B], st_sc[B];                                               \
                    for (int j = 0; j < B; j++) {                                           \
                        if (VAR && !isfinite(total[j])) return -1;                          \
                        e_sc[j] = ev[j] * ri[j];                                            \
                        st_sc[j] = (sv[j] * total[j]) * ri[j];                              \
                    }                                                                       \
                    for (int64_t k = 0; k < K; k++) {                                       \
                        for (int j = 0; j < B; j++) {                                       \
                            double bkj = e_sc[j] * v[k][j] + st_sc[j];                      \
                            if (VAR && !(bkj <= 1e140)) return -1;                          \
                            b[k][j] = bkj;                                                  \
                        }                                                                   \
                    }                                                                       \
                    next_resc--;                                                            \
                    next_rw = next_resc >= 0 ? resc_w[next_resc] : -1;                      \
                } else {                                                                    \
                    double st[B];                                                           \
                    for (int j = 0; j < B; j++) st[j] = sv[j] * total[j];                   \
                    for (int64_t k = 0; k < K; k++) {                                       \
                        for (int j = 0; j < B; j++) b[k][j] = ev[j] * v[k][j] + st[j];      \
                    }                                                                       \
                }                                                                           \
            }                                                                               \
            for (int64_t k = 0; k < K; k++) {                                               \
                double gsum = 0.0, csum = 0.0;                                              \
                for (int j = 0; j < B; j++) {                                               \
                    gsum += F[k * B + j] * b[k][j];                                         \
                    csum += c_acc[k][j];                                                    \
                }                                                                           \
                double val = weight * gsum;                                                 \
                G_out[k] = first ? val : (G_in[k] + weight * gsum);                         \
                count[k] += csum + val;                                                     \
            }                                                                               \
            return 0;                                                                       \
        }                                                                                   \
        for (int64_t w = W - 1; w >= 1; w--) {                                              \
            const double *HAPLA_RESTRICT fw = F + w * K * B;                                \
            const double *HAPLA_RESTRICT sw = S + w * K;                                    \
            const double *gi = first ? NULL : (G_in + w * K);                               \
            double *go = G_out + w * K;                                                     \
            const double *HAPLA_RESTRICT ev = (VAR) ? (e_arr + w * step_stride) : ev0;      \
            const double *HAPLA_RESTRICT sv = (VAR) ? (s_arr + w * step_stride) : sv0;      \
            double total[B];                                                                \
            for (int j = 0; j < B; j++) total[j] = 0.0;                                     \
            for (int64_t k = 0; k < K; k++) {                                               \
                double gsum = 0.0;                                                          \
                double swk = sw[k];                                                         \
                double qk = ql[k];                                                          \
                for (int j = 0; j < B; j++) {                                               \
                    double bkj = b[k][j];                                                   \
                    gsum += fw[k * B + j] * bkj;                                            \
                    double vkj = swk * bkj;                                                 \
                    v[k][j] = vkj;                                                          \
                    total[j] += qk * vkj;                                                   \
                }                                                                           \
                go[k] = first ? (weight * gsum) : (gi[k] + weight * gsum);                  \
            }                                                                               \
            if (w == next_rw) {                                                             \
                const double *ri = resc_inv + next_resc * B;                                \
                double e_sc[B], st_sc[B];                                                   \
                for (int j = 0; j < B; j++) {                                               \
                    if (VAR && !isfinite(total[j])) return -1;                              \
                    e_sc[j] = ev[j] * ri[j];                                                \
                    st_sc[j] = (sv[j] * total[j]) * ri[j];                                  \
                }                                                                           \
                for (int64_t k = 0; k < K; k++) {                                           \
                    for (int j = 0; j < B; j++) {                                           \
                        double bkj = e_sc[j] * v[k][j] + st_sc[j];                          \
                        if (VAR && !(bkj <= 1e140)) return -1;                              \
                        b[k][j] = bkj;                                                      \
                    }                                                                       \
                }                                                                           \
                next_resc--;                                                                \
                next_rw = next_resc >= 0 ? resc_w[next_resc] : -1;                          \
            } else {                                                                        \
                double st[B];                                                               \
                for (int j = 0; j < B; j++) st[j] = sv[j] * total[j];                       \
                for (int64_t k = 0; k < K; k++) {                                           \
                    for (int j = 0; j < B; j++) b[k][j] = ev[j] * v[k][j] + st[j];          \
                }                                                                           \
            }                                                                               \
        }                                                                                   \
        for (int64_t k = 0; k < K; k++) {                                                   \
            double gsum = 0.0;                                                              \
            for (int j = 0; j < B; j++) gsum += F[k * B + j] * b[k][j];                     \
            G_out[k] = first ? (weight * gsum) : (G_in[k] + weight * gsum);                 \
        }                                                                                   \
        return 0;                                                                           \
    }

    #define HAPLA_DEFINE_FB_LAZY_FOR_B(SFX, VAR, B)                                         \
        HAPLA_DEFINE_FB_LAZY_BK(SFX, VAR, B, 2)                                             \
        HAPLA_DEFINE_FB_LAZY_BK(SFX, VAR, B, 3)                                             \
        HAPLA_DEFINE_FB_LAZY_BK(SFX, VAR, B, 4)                                             \
        HAPLA_DEFINE_FB_LAZY_BK(SFX, VAR, B, 5)                                             \
        HAPLA_DEFINE_FB_LAZY_BK(SFX, VAR, B, 6)                                             \
        HAPLA_DEFINE_FB_LAZY_BK(SFX, VAR, B, 7)                                             \
        HAPLA_DEFINE_FB_LAZY_BK(SFX, VAR, B, 8)                                             \
        HAPLA_DEFINE_FB_LAZY_GEN(SFX, VAR, B)                                               \
        static inline int hapla_fb_lazy_##SFX##_b##B##_dispatch(                            \
            const double *HAPLA_RESTRICT S, double shift_sum, double *HAPLA_RESTRICT F,     \
            double *HAPLA_RESTRICT c_post, int64_t *HAPLA_RESTRICT resc_w,                  \
            double *HAPLA_RESTRICT resc_inv, const double *HAPLA_RESTRICT q,                \
            const double *G_in, double *G_out, double *HAPLA_RESTRICT count,                \
            uint8_t *HAPLA_RESTRICT D_out, double *HAPLA_RESTRICT P_out,                    \
            const uint8_t *HAPLA_RESTRICT act, int64_t W, int64_t K,                        \
            const double *HAPLA_RESTRICT e_arr, const double *HAPLA_RESTRICT s_arr,         \
            int64_t step_stride, double weight, int first, double *HAPLA_RESTRICT ll_out    \
        ) {                                                                                 \
            switch (K) {                                                                    \
                case 2:                                                                     \
                    return hapla_fb_lazy_##SFX##_b##B##_k2(                                 \
                        S, shift_sum, F, c_post, resc_w, resc_inv, q, G_in, G_out, count,   \
                        D_out, P_out, act, W, e_arr, s_arr, step_stride, weight, first,     \
                        ll_out);                                                            \
                case 3:                                                                     \
                    return hapla_fb_lazy_##SFX##_b##B##_k3(                                 \
                        S, shift_sum, F, c_post, resc_w, resc_inv, q, G_in, G_out, count,   \
                        D_out, P_out, act, W, e_arr, s_arr, step_stride, weight, first,     \
                        ll_out);                                                            \
                case 4:                                                                     \
                    return hapla_fb_lazy_##SFX##_b##B##_k4(                                 \
                        S, shift_sum, F, c_post, resc_w, resc_inv, q, G_in, G_out, count,   \
                        D_out, P_out, act, W, e_arr, s_arr, step_stride, weight, first,     \
                        ll_out);                                                            \
                case 5:                                                                     \
                    return hapla_fb_lazy_##SFX##_b##B##_k5(                                 \
                        S, shift_sum, F, c_post, resc_w, resc_inv, q, G_in, G_out, count,   \
                        D_out, P_out, act, W, e_arr, s_arr, step_stride, weight, first,     \
                        ll_out);                                                            \
                case 6:                                                                     \
                    return hapla_fb_lazy_##SFX##_b##B##_k6(                                 \
                        S, shift_sum, F, c_post, resc_w, resc_inv, q, G_in, G_out, count,   \
                        D_out, P_out, act, W, e_arr, s_arr, step_stride, weight, first,     \
                        ll_out);                                                            \
                case 7:                                                                     \
                    return hapla_fb_lazy_##SFX##_b##B##_k7(                                 \
                        S, shift_sum, F, c_post, resc_w, resc_inv, q, G_in, G_out, count,   \
                        D_out, P_out, act, W, e_arr, s_arr, step_stride, weight, first,     \
                        ll_out);                                                            \
                case 8:                                                                     \
                    return hapla_fb_lazy_##SFX##_b##B##_k8(                                 \
                        S, shift_sum, F, c_post, resc_w, resc_inv, q, G_in, G_out, count,   \
                        D_out, P_out, act, W, e_arr, s_arr, step_stride, weight, first,     \
                        ll_out);                                                            \
                default:                                                                    \
                    return hapla_fb_lazy_##SFX##_b##B##_gen(                                \
                        S, shift_sum, F, c_post, resc_w, resc_inv, q, G_in, G_out, count,   \
                        D_out, P_out, act, W, K, e_arr, s_arr, step_stride, weight, first,  \
                        ll_out);                                                            \
            }                                                                               \
        }

    HAPLA_DEFINE_FB_LAZY_FOR_B(const, 0, 1)
    HAPLA_DEFINE_FB_LAZY_FOR_B(const, 0, 2)
    HAPLA_DEFINE_FB_LAZY_FOR_B(const, 0, 4)
    HAPLA_DEFINE_FB_LAZY_FOR_B(const, 0, 5)
    HAPLA_DEFINE_FB_LAZY_FOR_B(var, 1, 1)
    HAPLA_DEFINE_FB_LAZY_FOR_B(var, 1, 2)
    HAPLA_DEFINE_FB_LAZY_FOR_B(var, 1, 4)
    HAPLA_DEFINE_FB_LAZY_FOR_B(var, 1, 5)

    static inline int hapla_fb_lazy_dispatch(
        int B,
        const double *HAPLA_RESTRICT S,
        double shift_sum,
        double *HAPLA_RESTRICT F,
        double *HAPLA_RESTRICT c_post,
        int64_t *HAPLA_RESTRICT resc_w,
        double *HAPLA_RESTRICT resc_inv,
        const double *HAPLA_RESTRICT q,
        const double *G_in,
        double *G_out,
        double *HAPLA_RESTRICT count,
        uint8_t *HAPLA_RESTRICT D_out,
        double *HAPLA_RESTRICT P_out,
        const uint8_t *HAPLA_RESTRICT act,
        int64_t W,
        int64_t K,
        const double *HAPLA_RESTRICT e_arr,
        const double *HAPLA_RESTRICT s_arr,
        int64_t step_stride,
        double weight,
        int first,
        double *HAPLA_RESTRICT ll_out
    ) {
        if (step_stride > 0) {
            switch (B) {
                case 5:
                    return hapla_fb_lazy_var_b5_dispatch(
                        S, shift_sum, F, c_post, resc_w, resc_inv, q, G_in, G_out, count,
                        D_out, P_out, act, W, K, e_arr, s_arr, step_stride, weight, first, ll_out);
                case 4:
                    return hapla_fb_lazy_var_b4_dispatch(
                        S, shift_sum, F, c_post, resc_w, resc_inv, q, G_in, G_out, count,
                        D_out, P_out, act, W, K, e_arr, s_arr, step_stride, weight, first, ll_out);
                case 2:
                    return hapla_fb_lazy_var_b2_dispatch(
                        S, shift_sum, F, c_post, resc_w, resc_inv, q, G_in, G_out, count,
                        D_out, P_out, act, W, K, e_arr, s_arr, step_stride, weight, first, ll_out);
                default:
                    return hapla_fb_lazy_var_b1_dispatch(
                        S, shift_sum, F, c_post, resc_w, resc_inv, q, G_in, G_out, count,
                        D_out, P_out, act, W, K, e_arr, s_arr, step_stride, weight, first, ll_out);
            }
        }
        switch (B) {
            case 5:
                return hapla_fb_lazy_const_b5_dispatch(
                    S, shift_sum, F, c_post, resc_w, resc_inv, q, G_in, G_out, count,
                    D_out, P_out, act, W, K, e_arr, s_arr, 0, weight, first, ll_out);
            case 4:
                return hapla_fb_lazy_const_b4_dispatch(
                    S, shift_sum, F, c_post, resc_w, resc_inv, q, G_in, G_out, count,
                    D_out, P_out, act, W, K, e_arr, s_arr, 0, weight, first, ll_out);
            case 2:
                return hapla_fb_lazy_const_b2_dispatch(
                    S, shift_sum, F, c_post, resc_w, resc_inv, q, G_in, G_out, count,
                    D_out, P_out, act, W, K, e_arr, s_arr, 0, weight, first, ll_out);
            default:
                return hapla_fb_lazy_const_b1_dispatch(
                    S, shift_sum, F, c_post, resc_w, resc_inv, q, G_in, G_out, count,
                    D_out, P_out, act, W, K, e_arr, s_arr, 0, weight, first, ll_out);
        }
    }

    static inline int hapla_fmt_f64_rows(
        const double *HAPLA_RESTRICT P,
        int64_t r0,
        int64_t r1,
        int64_t W,
        uint8_t *HAPLA_RESTRICT buf,
        size_t *out_len
    ) {
        size_t n = 0;
        for (int64_t i = r0; i < r1; i++) {
            const double *HAPLA_RESTRICT row = P + i * W;
            for (int64_t w = 0; w < W; w++) {
                if (hapla_fmt_f64_val(row[w], buf, &n) != 0) return 1;
                buf[n++] = (w + 1 == W) ? 10 : 32;
            }
        }
        *out_len = n;
        return 0;
    }
    """
    void hapla_transpose_u8_strip(
        const u8* Z, i64 W, i64 N_cols, i64 h0, i64 h1, u8* out, i64 out_row0
    ) noexcept nogil
    f64 hapla_fb_prob_dispatch(
        const f64* S, f64 shift_sum, f64* scale, f64* F, const f64* q,
        const f64* G_in, f64* G_out, f64* count, u8* D_out, f64* P_out,
        const u8* act, i64 W, i64 K, f64 e, f64 s, f64 weight, int first,
        const f64* step_e, const f64* step_s, i64 step_stride
    ) noexcept nogil
    int hapla_fb_lazy_dispatch(
        int B, const f64* S, f64 shift_sum, f64* F, f64* c_post, i64* resc_w,
        f64* resc_inv, const f64* q, const f64* G_in, f64* G_out, f64* count,
        u8* D_out, f64* P_out, const u8* act, i64 W, i64 K, const f64* e_arr,
        const f64* s_arr, i64 step_stride, f64 weight, int first, f64* ll_out
    ) noexcept nogil
    f64 hapla_viterbi_const_dispatch(
        const f64* E, const u8* z, const f64* table, const i64* c, const u8* use,
        i64 beg, const f64* q, u8* path, u8* prev, i64 W, i64 K, f64 alpha
    ) noexcept nogil
    int hapla_viterbi_multi_dispatch(
        int B, const f64* E, const u8* z, const f64* table, const i64* c,
        const u8* use, i64 beg, const f64* q, u8* D_out, u8* votes8,
        u32* votes32, u8* prev, i64 W, i64 K, const f64* step_a,
        const f64* step_ls, i64 step_stride
    ) noexcept nogil
    f64 hapla_map_fwd_prob(
        const u8* z, const f64* p, const i64* c, const u8* use, const f64* q,
        const f64* step, i64 W, i64 K
    ) noexcept nogil
    size_t hapla_fmt_u8_rows(
        const u8* D, i64 r0, i64 r1, i64 W, u8* buf
    ) noexcept nogil
    int hapla_fmt_f64_val(f64 x, u8* buf, size_t* pos) noexcept nogil
    int hapla_fmt_f64_rows(
        const f64* P, i64 r0, i64 r1, i64 W, u8* buf, size_t* out_len
    ) noexcept nogil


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
        Py_ssize_t n_blocks, b, h0, h1
    if not 0 <= beg < end <= N or out.shape[0] != M or out.shape[1] != W:
        raise ValueError("Invalid batch transpose dimensions")
    n_blocks = (M + 31) // 32
    for b in prange(
        n_blocks, nogil=True, schedule="static", use_threads_if=M * W >= 65536 and n_blocks > 1
    ):
        h0 = beg + b * 32
        h1 = end if h0 + 32 > end else h0 + 32
        hapla_transpose_u8_strip(&Z[0, 0], W, N, h0, h1, &out[0, 0], b * 32)


### Validate zero-based nondecreasing cluster offset table
cdef bint _offsetsValid(const i64[::1] c) noexcept nogil:
    cdef Py_ssize_t W = c.shape[0] - 1, w
    if W < 1 or c[0] != 0:
        return False
    for w in range(W):
        if c[w + 1] < c[w]:
            return False
    return True


### Normalize file frequencies after checking each ancestral simplex
def normalizeP(f64[:, ::1] P, const i64[::1] c):
    cdef:
        Py_ssize_t W = c.shape[0] - 1, K = P.shape[1], w, k, a
        f64 total, inv
        int bad = 0, neg
    if not _offsetsValid(c) or c[W] != P.shape[0] or K < 1:
        raise ValueError("Invalid frequency dimensions")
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
def emissionTable(const f64[::1] P, const i64[::1] c, Py_ssize_t K, const f32[::1] likes = None):
    cdef:
        Py_ssize_t W = c.shape[0] - 1, w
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
    cdef f64[::1] table = np.empty(P.shape[0])
    for w in prange(W, nogil=True, schedule="static"):
        if c[w + 1] > c[w]:
            if likes is None:
                bad |= _table(&P[c[w] * K], NULL, &table[c[w] * K], c[w + 1] - c[w], K)
            else:
                bad |= _table(&P[c[w] * K], &likes[x[w]], &table[c[w] * K], c[w + 1] - c[w], K)
    if bad:
        raise ValueError("Each median likelihood row must have finite support and no NaN/+inf")
    return np.asarray(table)


### Cache scaled rows with at least two eligible haplotypes per cluster on average
def scaleTable(const f64[::1] table, const i64[::1] c, Q):
    cdef Py_ssize_t K = Q.shape[1], W = c.shape[0] - 1, n
    if not 1 <= K <= 255 or not _offsetsValid(c) or table.shape[0] != c[W] * K:
        raise ValueError("Invalid scaled emission table dimensions")
    n = np.count_nonzero(np.all(Q > 0, axis=1))
    if not table.shape[0] or table.shape[0] >= W * K * n:
        return None
    cdef:
        Py_ssize_t M = table.shape[0] // K, a, k
        f64 m, lo, value
        bint bad
        f64[:, ::1] out = np.empty((M, K + 2))
    for a in prange(M, nogil=True, schedule="static"):
        m, lo, bad = -INFINITY, INFINITY, False
        for k in range(K):
            value = table[a * K + k]
            bad = bad or value != value or value == INFINITY
            m = max(m, value)
            if value != -INFINITY:
                lo = min(lo, value)
        out[a, K] = INFINITY if bad else m
        out[a, K + 1] = m - lo
        for k in range(K):
            out[a, k] = exp(table[a * K + k] - m) if not bad and m != -INFINITY else 0
    return np.asarray(out)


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


### Check priors and alpha once before entering unchecked recursions
def _checkQA(Q, Py_ssize_t n_rows, Py_ssize_t K, alpha):
    Q = np.asarray(Q, dtype=np.float64)
    if Q.shape != (n_rows, K) or not np.all(np.isfinite(Q)) or np.any(Q < 0):
        raise ValueError("Invalid HMM ancestry proportions")
    sums = Q.sum(axis=1)
    if not np.allclose(sums, 1, atol=1e-5, rtol=0):
        raise ValueError("HMM ancestry proportions must sum to one")
    alpha = np.atleast_1d(np.asarray(alpha, dtype=np.float64))
    if alpha.ndim != 1 or not len(alpha) or not np.all(np.isfinite(alpha)) or np.any(alpha <= 0):
        raise ValueError("HMM alpha values must be finite and positive")
    return np.ascontiguousarray(Q / sums[:, None]), np.ascontiguousarray(alpha)


### Check dense emissions, priors, and alpha once before unchecked recursions
def _arguments(E, Q, alpha):
    if E.ndim != 3 or min(E.shape) < 1 or E.shape[2] > 255:
        raise ValueError("HMM emissions require positive dimensions and 1..255 ancestries")
    return _checkQA(Q, E.shape[0], E.shape[2], alpha)


### Precompute one genetic transition per window, including exact zero distances
def _steps(dist, alpha, W):
    if dist is None:
        return None
    d = np.asarray(dist, dtype=np.float64)
    if len(alpha) != 1:
        raise ValueError("Genetic distances require one time")
    if d.shape != (W,) or not np.isfinite(d).all() or np.any(d < 0):
        raise ValueError("Genetic distances must be finite, nonnegative, and match the windows")
    with np.errstate(over="ignore", divide="ignore"):
        a = alpha[0] * d
        if not np.isfinite(a).all():
            raise ValueError("Time times genetic distance must be finite")
        s = -np.expm1(-a)
        return np.column_stack((a, np.exp(-a), s, np.log(s)))


### Precompute multi-rate distance-scaled probability step tables (W, A)
def _stepProb(dist, alpha, W):
    if dist is None:
        return None, None, None, False, float(alpha.min())
    d = np.ascontiguousarray(dist, dtype=np.float64)
    if d.shape != (W,) or not np.isfinite(d).all() or np.any(d < 0):
        raise ValueError("Genetic distances must be finite, nonnegative, and match the windows")
    with np.errstate(over="ignore"):
        a = d[:, None] * alpha[None, :]
        if not np.isfinite(a).all():
            raise ValueError("Time times genetic distance must be finite")
        step_e = np.ascontiguousarray(np.exp(-a))
        step_s = np.ascontiguousarray(-np.expm1(-a))
        a1 = a[1:]
        has_zero = bool(np.any(a1 == 0)) if W > 1 else False
        pos = a1[a1 > 0]
        amin = float(pos.min()) if len(pos) else 1.0
        return d, step_e, step_s, has_zero, amin


### Precompute multi-rate distance-scaled log-transition tables (W, A) for Viterbi
def _stepLog(dist, alpha, W):
    if dist is None:
        return None, None
    d = np.asarray(dist, dtype=np.float64)
    if d.shape != (W,) or not np.isfinite(d).all() or np.any(d < 0):
        raise ValueError("Genetic distances must be finite, nonnegative, and match the windows")
    with np.errstate(over="ignore", divide="ignore"):
        step_a = np.ascontiguousarray(d[:, None] * alpha[None, :])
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
        f64 qm = 1, span = 0, m, value, shift_sum = 0, lsq
        const f64* row
        f64* sw
    Ka = _activeStates(q, K, act, q_act, &qm)
    ka_out[0] = Ka
    if Ka == 0:
        return -1
    lsq = log(qm) + lamin
    lsq_out[0] = lsq
    if Ka == K and scaled != NULL:
        for w in range(W):
            a = beg + w
            sw = S + w * K
            if use[a] and z[a] != 255:
                if z[a] >= c[a + 1] - c[a]:
                    return -1
                row = scaled + (c[a] + z[a]) * (K + 2)
                m = row[K]
                if not isfinite(m):
                    return -1
                shift_sum += m
                span = max(span, row[K + 1])
                for k in range(K):
                    sw[k] = row[k]
            else:
                for k in range(K):
                    sw[k] = 1.0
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
    f64 weight,
    bint first,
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
            G[w * K + k] = weight * value if first else G[w * K + k] + weight * value
            if count != NULL and w == 0:
                count[k] += weight * value
        if w:
            if dist != NULL:
                a_w = alpha * dist[w]
                ls = log(-expm1(-a_w)) if a_w > 0.0 else -INFINITY
            if count != NULL:
                # Reuse the forward scale and posterior normalizer for reset counts
                norm += shift[w]
                for k in range(K):
                    count[k] += weight * exp(ls + lq[k] + E[w * K + k] + beta[k] - norm)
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
    Py_ssize_t A,
    const f64* exp_s,
    const f64* step_s,
    f64* G_out,
    f64* count_out,
    u8* D_out,
    f64* P_out,
    f64* ll_out,
    f64* mean_ll_out,
) noexcept nogil:
    cdef:
        Py_ssize_t a, w
        f64 s_sum = 0.0
    if ll_out != NULL:
        for a in range(A):
            ll_out[a] = shift_sum
    if mean_ll_out != NULL:
        mean_ll_out[0] += shift_sum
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
                for a in range(A):
                    s_sum += step_s[w * A + a]
            count_out[k0] += 1.0 + s_sum / A
        else:
            for a in range(A):
                s_sum += exp_s[a]
            count_out[k0] += 1.0 + (W - 1) * (s_sum / A)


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


### Determine the multi-rate lockstep width independently of thread or batch budgets
cdef inline Py_ssize_t _alphaWidth(Py_ssize_t A, Py_ssize_t W, Py_ssize_t K) noexcept nogil:
    if W * K > 262144:
        return 1
    if A == 5:
        return 5
    if A >= 4:
        return 4
    if A >= 2:
        return 2
    return 1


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


### Choose lockstep multi-alpha block width from remaining rates and budget
cdef inline Py_ssize_t _pickBlockWidth(Py_ssize_t b_max, Py_ssize_t rem) noexcept nogil:
    if b_max >= 5 and rem == 5:
        return 5
    if b_max >= 4 and rem >= 4:
        return 4
    if b_max >= 2 and rem >= 2:
        return 2
    return 1


### Route posterior input and output pointers for one alpha block
cdef inline void _routeTargets(
    bint score_only,
    bint compact,
    bint first_blk,
    bint last_blk,
    u8* D_out,
    f64* P_out,
    f64* G_out,
    f64* g_thr,
    f64** g_in,
    f64** g_dst,
    u8** d_dst,
    f64** p_dst,
) noexcept nogil:
    d_dst[0] = NULL
    p_dst[0] = NULL
    if score_only:
        g_in[0] = NULL
        g_dst[0] = NULL
    elif D_out != NULL:
        g_in[0] = NULL if first_blk else g_thr
        if last_blk:
            g_dst[0] = NULL
            d_dst[0] = D_out
            p_dst[0] = P_out
        else:
            g_dst[0] = g_thr
    elif compact:
        g_in[0] = NULL if first_blk else g_thr
        g_dst[0] = g_thr
    elif (first_blk and last_blk) or g_thr == NULL:
        g_in[0] = NULL if first_blk else G_out
        g_dst[0] = G_out
    elif last_blk:
        g_in[0] = g_thr
        g_dst[0] = G_out
    else:
        g_in[0] = NULL if first_blk else g_thr
        g_dst[0] = g_thr


### Tally one Viterbi path into uint8 or uint32 vote counters
cdef inline void _tallyVotes(
    const u8* path, u8* votes8, u32* votes32, bint small_votes, Py_ssize_t W, Py_ssize_t K
) noexcept nogil:
    cdef Py_ssize_t w
    if small_votes:
        for w in range(W):
            votes8[w * K + path[w]] += 1
    else:
        for w in range(W):
            votes32[w * K + path[w]] += 1


### Select majority-vote Viterbi states and zero the vote scratch row
cdef inline void _resolveVotes(
    u8* dst_row, u8* votes8, u32* votes32, bint small_votes, Py_ssize_t W, Py_ssize_t K
) noexcept nogil:
    cdef Py_ssize_t w, k, dst
    if small_votes:
        for w in range(W):
            dst = 0
            for k in range(1, K):
                if votes8[w * K + k] > votes8[w * K + dst]:
                    dst = k
            dst_row[w] = <u8>dst
            for k in range(K):
                votes8[w * K + k] = 0
    else:
        for w in range(W):
            dst = 0
            for k in range(1, K):
                if votes32[w * K + k] > votes32[w * K + dst]:
                    dst = k
            dst_row[w] = <u8>dst
            for k in range(K):
                votes32[w * K + k] = 0


### Run the full alpha ensemble for one haplotype in either probability or log space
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
    Py_ssize_t A,
    const f64* rates,
    const f64* exp_e,
    const f64* exp_s,
    f64 lamin,
    bint has_zero,
    const f64* dist,
    const f64* step_e,
    const f64* step_s,
    Py_ssize_t b_max,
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
    f64* mean_ll_out,
) noexcept nogil:
    cdef:
        u8[256] act
        f64[256] q_act
        f64[256] c_act
        f64[8] ll_blk
        Py_ssize_t Ka = K, a, j, B
        int mode
        f64 shift_sum = 0.0, lsq = 0.0, value, weight = 1.0 / A, ll_sum = 0.0
        const f64* E_log
        const f64* q_use
        const u8* act_use
        f64* g_in = NULL
        f64* g_dst = NULL
        f64* c_dst
        u8* d_dst = NULL
        f64* p_dst = NULL
        bint score_only = G_out == NULL and D_out == NULL
        bint compact, last_blk, fallback = False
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
            shift_sum, act[0], W, K, A, exp_s, step_s,
            G_out, count_out, D_out, P_out, ll_out, mean_ll_out,
        )
        return 0
    if mode:
        E_log = E_row
        if E_log == NULL:
            _fillLogRow(z_row, table, c, use, beg, W, K, S_buf)
            E_log = S_buf
        for a in range(A):
            value = _fbLog(
                E_log, shift_buf, F_buf, tmp_buf, q_row,
                NULL if score_only else (g_thr if D_out != NULL else G_out),
                count_out, W, K, rates[a], weight, a == 0, dist,
            )
            if ll_out != NULL:
                ll_out[a] = value
            ll_sum += value
            if not isfinite(value):
                return -1
        if mean_ll_out != NULL:
            mean_ll_out[0] += ll_sum / A
        if D_out != NULL:
            _argmaxDecode(g_thr, D_out, P_out, W, K)
        return 0
    compact = Ka < K
    if compact and count_out != NULL:
        memset(c_act, 0, <size_t>Ka * sizeof(f64))
    c_dst = &c_act[0] if (compact and count_out != NULL) else count_out
    if compact:
        q_use = &q_act[0]
        act_use = &act[0]
    else:
        q_use = q_row
        act_use = NULL

    # Use lazy-rescaled multi-rate lockstep whenever s_min * q_min >= exp(-160)
    if lsq >= -160.0:
        a = 0
        while a < A:
            B = _pickBlockWidth(b_max, A - a)
            last_blk = (a + B) == A
            _routeTargets(
                score_only, compact, a == 0, last_blk, D_out, P_out, G_out, g_thr,
                &g_in, &g_dst, &d_dst, &p_dst,
            )
            if hapla_fb_lazy_dispatch(
                <int>B, S_buf, shift_sum,
                NULL if score_only else F_buf,
                c_post_buf if (not score_only and c_dst != NULL) else NULL,
                NULL if score_only else resc_w_buf,
                NULL if score_only else resc_inv_buf,
                q_use, g_in, g_dst, c_dst, d_dst, p_dst, act_use,
                W, Ka,
                (step_e + a) if step_e != NULL else &exp_e[a],
                (step_s + a) if step_s != NULL else &exp_s[a],
                A if step_e != NULL else 0,
                weight, a == 0, &ll_blk[0],
            ) < 0:
                if step_e != NULL:
                    fallback = True
                    break
                return -1
            for j in range(B):
                value = ll_blk[j]
                if not isfinite(value):
                    if step_e != NULL:
                        fallback = True
                        break
                    return -1
                if ll_out != NULL:
                    ll_out[a + j] = value
                ll_sum += value
            if fallback:
                break
            a += B
        if not fallback:
            if mean_ll_out != NULL:
                mean_ll_out[0] += ll_sum / A
            if compact and not score_only:
                _scatterCompact(
                    g_thr, G_out, &c_act[0] if count_out != NULL else NULL,
                    count_out, &act[0], W, K, Ka,
                )
            return 0
    else:
        for a in range(A):
            _routeTargets(
                score_only, compact, a == 0, a == A - 1, D_out, P_out, G_out, g_thr,
                &g_in, &g_dst, &d_dst, &p_dst,
            )
            value = hapla_fb_prob_dispatch(
                S_buf, shift_sum,
                NULL if score_only else scale_buf,
                NULL if score_only else F_buf,
                q_use, g_in, g_dst, c_dst, d_dst, p_dst, act_use,
                W, Ka, exp_e[a], exp_s[a], weight, a == 0,
                (step_e + a) if step_e != NULL else NULL,
                (step_s + a) if step_s != NULL else NULL,
                A if step_e != NULL else 0,
            )
            if not isfinite(value):
                if step_e != NULL:
                    fallback = True
                    break
                return -1
            if ll_out != NULL:
                ll_out[a] = value
            ll_sum += value
        if not fallback:
            if mean_ll_out != NULL:
                mean_ll_out[0] += ll_sum / A
            if compact and not score_only:
                _scatterCompact(
                    g_thr, G_out, &c_act[0] if count_out != NULL else NULL,
                    count_out, &act[0], W, K, Ka,
                )
            return 0

    # Restart cleanly in log space across all rates on distance-scaled underflow/overflow
    E_log = E_row
    if E_log == NULL:
        _fillLogRow(z_row, table, c, use, beg, W, K, S_buf)
        E_log = S_buf
    if count_out != NULL:
        memset(count_out, 0, <size_t>K * sizeof(f64))
    ll_sum = 0.0
    for j in range(A):
        value = _fbLog(
            E_log, shift_buf, F_buf, tmp_buf, q_row,
            NULL if score_only else (g_thr if D_out != NULL else G_out),
            count_out, W, K, rates[j], weight, j == 0, dist,
        )
        if not isfinite(value):
            return -1
        if ll_out != NULL:
            ll_out[j] = value
        ll_sum += value
    if mean_ll_out != NULL:
        mean_ll_out[0] += ll_sum / A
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
    Q, alpha = _arguments(np.asarray(E), Q, alpha)
    d_arr, se_arr, ss_arr, has_zero_flag, amin_val = _stepProb(dist, alpha, E.shape[1])
    cdef:
        const f64[:, ::1] q = Q
        const f64[::1] rates = alpha
        Py_ssize_t N = E.shape[0], W = E.shape[1], K = E.shape[2], A = len(alpha)
        Py_ssize_t nt = min(N, omp.omp_get_max_threads()), i, t
        int bad = 0
        const f64[::1] dist_v = d_arr
        const f64[:, ::1] step_e = se_arr
        const f64[:, ::1] step_s = ss_arr
        const f64* dist_ptr = &dist_v[0] if d_arr is not None else NULL
        const f64* se_ptr = &step_e[0, 0] if se_arr is not None else NULL
        const f64* ss_ptr = &step_s[0, 0] if ss_arr is not None else NULL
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
            or scaled.shape[1] != K + 2 or scaled.shape[0] != c[c.shape[0] - 1]
        ):
            raise ValueError("Invalid scaled emission cache dimensions")
    cdef:
        bint has_zero = has_zero_flag
        f64 amin = amin_val
        f64 lamin = log(-expm1(-amin))
        Py_ssize_t b_max = _alphaWidth(A, W, K)
        Py_ssize_t f_mult = 1 if score else b_max
        f64[::1] exp_e = np.ascontiguousarray(np.exp(-alpha))
        f64[::1] exp_s = np.ascontiguousarray(-np.expm1(-alpha))
        f64[:, :, ::1] G = (
            np.empty((0, 0, 0)) if (score or decode) else np.empty((N, W, K))
        )
        u8[:, ::1] D = np.empty((N, W), np.uint8) if decode else None
        f64[:, ::1] P = (np.empty((N, W)) if confidence else np.empty((0, 0))) if decode else None
        f64[:, ::1] C = np.zeros((N, K)) if resets else np.empty((0, 0))
        f64[:, ::1] ll = np.empty((N, A))
        f64[:, ::1] F = np.empty((nt, W * K * f_mult))
        f64[:, ::1] S = np.empty((nt, W * K))
        f64[:, ::1] g_thr = None if score else np.empty((nt, W * K))
        f64[:, ::1] shift = np.empty((nt, W))
        f64[:, ::1] scale = None if score else np.empty((nt, W))
        f64[:, ::1] c_post = np.empty((nt, W * b_max)) if (resets and not score) else None
        i64[:, ::1] resc_w = np.empty((nt, W), np.int64) if not score else None
        f64[:, ::1] resc_inv = np.empty((nt, W * b_max)) if not score else None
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
            W, K, A,
            &rates[0], &exp_e[0], &exp_s[0], lamin, has_zero,
            dist_ptr, se_ptr, ss_ptr, b_max,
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
            &ll[i, 0],
            NULL,
        ) < 0:
            bad |= 1
    if bad:
        raise ValueError("Nonfinite emissions or no supported HMM path for an observed haplotype")
    if decode:
        return np.asarray(D), np.asarray(P), np.asarray(ll)
    return np.asarray(G), np.asarray(C), np.asarray(ll)


### Average ancestry posteriors and reset counts across alpha values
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


### Decode the mean posterior from bounded per-thread scratch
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
    Q_norm, alpha = _checkQA(Q_sub, n_samp, K, alpha)
    d_arr, se_arr, ss_arr, has_zero_flag, amin_val = _stepProb(dist, alpha, W)
    cdef:
        const f64[:, ::1] q = Q_norm
        const f64[::1] rates = alpha
        Py_ssize_t A = len(alpha)
        Py_ssize_t nt = min(N, omp.omp_get_max_threads())
        const f64[::1] dist_v = d_arr
        const f64[:, ::1] step_e = se_arr
        const f64[:, ::1] step_s = ss_arr
        const f64* dist_ptr = &dist_v[0] if d_arr is not None else NULL
        const f64* se_ptr = &step_e[0, 0] if se_arr is not None else NULL
        const f64* ss_ptr = &step_s[0, 0] if ss_arr is not None else NULL
        const f64[:, ::1] scaled = scaled_arr
    if scaled_arr is not None:
        if scaled.shape[1] != K + 2 or scaled.shape[0] != c[W_full]:
            raise ValueError("Invalid scaled emission cache dimensions")
    cdef:
        bint has_zero = has_zero_flag
        f64 amin = amin_val
        f64 lamin = log(-expm1(-amin))
        Py_ssize_t b_max = _alphaWidth(A, W, K)
        Py_ssize_t f_mult = 1 if finish else b_max
        f64[::1] exp_e = np.ascontiguousarray(np.exp(-alpha))
        f64[::1] exp_s = np.ascontiguousarray(-np.expm1(-alpha))
        Py_ssize_t tile_cap, T_h, h0, m, r, t, w, k, zval, off, wb, n_wblk, w0, w1
        int bad = 0
        const f64* scaled_ptr = (
            &scaled[0, 0] if scaled_arr is not None and scaled.shape[0] else NULL
        )
        const f64* table_ptr = &table[0] if table.shape[0] else NULL

    # Use full budgeted batch (up to 128 MiB) to minimize repeated countP RMW passes
    tile_cap = max(2 * nt, (128 * 1024 * 1024) // max(1, W * K * 8))
    tile_cap = (tile_cap // 2) * 2
    T_h = min(N, max(2, tile_cap))

    # Reuse grow-only thread and tile scratch buffers across regions, files, and iterations
    F_arr = _growBuf(work, "F", (nt, W * K * f_mult))
    S_arr = _growBuf(work, "S", (nt, W * K))
    g_arr = np.empty((0, 0)) if finish else _growBuf(work, "g", (nt, W * K))
    scale_arr = np.empty((0, 0)) if finish else _growBuf(work, "scale", (nt, W))
    cpost_arr = np.empty((0, 0)) if finish else _growBuf(work, "cpost", (nt, W * b_max))
    rescw_arr = (
        np.empty((0, 0), np.int64) if finish else _growBuf(work, "rescw", (nt, W), np.int64)
    )
    rescinv_arr = np.empty((0, 0)) if finish else _growBuf(work, "rescinv", (nt, W * b_max))
    shift_arr = _growBuf(work, "shift", (nt, W))
    tmp_arr = _growBuf(work, "tmp", (nt, 3 * K))
    G_tile_arr = np.empty((0, 0, 0)) if finish else _growBuf(work, "G_tile", (T_h, W, K))
    C_tile_arr = np.empty((0, 0)) if finish else _growBuf(work, "C_tile", (T_h, K))
    cdef:
        f64[:, ::1] F = F_arr
        f64[:, ::1] S = S_arr
        f64[:, ::1] g_thr = g_arr
        f64[:, ::1] scale = scale_arr
        f64[:, ::1] c_post = cpost_arr
        i64[:, ::1] resc_w = rescw_arr
        f64[:, ::1] resc_inv = rescinv_arr
        f64[:, ::1] shift = shift_arr
        f64[:, ::1] tmp = tmp_arr
        f64[:, :, ::1] G_tile = G_tile_arr
        f64[:, ::1] C_tile = C_tile_arr
        Py_ssize_t h_idx, s_idx
        f64* c_row
    if finish:
        for h_idx in prange(N, nogil=True, schedule="static", num_threads=nt):
            t = threadid()
            if _runHaplotype(
                NULL, &Z[h_idx, 0], scaled_ptr, table_ptr, &c[0], &use[0], beg,
                &q[h_idx >> 1, 0], W, K, A,
                &rates[0], &exp_e[0], &exp_s[0], lamin, has_zero,
                dist_ptr, se_ptr, ss_ptr, b_max,
                &S[t, 0], &F[t, 0], NULL, NULL, NULL, NULL, NULL,
                &shift[t, 0], &tmp[t, 0],
                NULL, NULL, NULL, NULL, NULL, &ll_sub[h_idx],
            ) < 0:
                bad |= 1
    else:
        n_wblk = (W + 63) // 64
        for h0 in range(0, N, T_h):
            m = min(T_h, N - h0)
            for r in prange(m, nogil=True, schedule="static", num_threads=nt):
                t = threadid()
                c_row = &C_tile[r, 0]
                memset(c_row, 0, <size_t>K * sizeof(f64))
                if _runHaplotype(
                    NULL, &Z[h0 + r, 0], scaled_ptr, table_ptr, &c[0], &use[0], beg,
                    &q[(h0 + r) >> 1, 0], W, K, A,
                    &rates[0], &exp_e[0], &exp_s[0], lamin, has_zero,
                    dist_ptr, se_ptr, ss_ptr, b_max,
                    &S[t, 0], &F[t, 0], &g_thr[t, 0], &scale[t, 0],
                    &c_post[t, 0], &resc_w[t, 0], &resc_inv[t, 0],
                    &shift[t, 0], &tmp[t, 0],
                    &G_tile[r, 0, 0], c_row, NULL, NULL, NULL, &ll_sub[h0 + r],
                ) < 0:
                    bad |= 1
            if bad:
                break
            with nogil:
                for r in range(0, m, 2):
                    s_idx = (h0 + r) >> 1
                    for k in range(K):
                        countQ_sub[s_idx, k] += C_tile[r, k] + C_tile[r + 1, k]

            # Tile windows in 64-window chunks so Z and G_tile stream contiguously
            for wb in prange(n_wblk, nogil=True, schedule="static"):
                w0 = beg + wb * 64
                w1 = end if w0 + 64 > end else w0 + 64
                for r in range(m):
                    for w in range(w0, w1):
                        if use[w]:
                            zval = Z[h0 + r, w]
                            if zval != 255:
                                off = (c[w] + zval) * K
                                for k in range(K):
                                    countP[off + k] += G_tile[r, w - beg, k]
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
    Q_norm, alpha = _checkQA(Q_sub, n_samp, K, alpha)
    cdef:
        const f64[:, ::1] q = Q_norm
        const f64[::1] rates = alpha
        Py_ssize_t A = len(alpha)
        Py_ssize_t nt = min(N, omp.omp_get_max_threads()), i, a, t
        const f64* table_ptr = &table[0] if table.shape[0] else NULL
        int bad = 0
        f64 value
        u8[:, ::1] I
        u8[:, ::1] path
        u8[:, ::1] votes8
        u32[:, ::1] votes32
        f64[:, ::1] tmp_v
        Py_ssize_t b_vit, B
        bint small_votes = A > 1 and A <= 255
        bint direct_vit
        const f64[:, ::1] step_a
        const f64[:, ::1] step_ls
        const f64* sa_ptr = NULL
        const f64* sls_ptr = NULL
        Py_ssize_t v_stride = 0

    if use_viterbi:
        sa_arr, sls_arr = _stepLog(dist, alpha, W)
        if sa_arr is not None:
            step_a = sa_arr
            step_ls = sls_arr
            sa_ptr = &step_a[0, 0]
            sls_ptr = &step_ls[0, 0]
            v_stride = A
        b_vit = _alphaWidth(A, W, K)
        direct_vit = b_vit == A and A > 1
        I_arr = _growBuf(work, "I", (nt, W * K * b_vit), np.uint8)
        path_arr = _growBuf(work, "path", (nt, W), np.uint8)
        v8_arr = (
            _growBuf(work, "v8", (nt, W * K), np.uint8, zero=True)
            if (A > 1 and A <= 255 and not direct_vit)
            else np.empty((nt, 0), np.uint8)
        )
        v32_arr = (
            _growBuf(work, "v32", (nt, W * K), np.uint32, zero=True)
            if A > 255
            else np.empty((nt, 0), np.uint32)
        )
        tmp_arr = _growBuf(work, "tmp", (nt, 5 * K))
        I = I_arr
        path = path_arr
        votes8 = v8_arr
        votes32 = v32_arr
        tmp_v = tmp_arr
        for i in prange(N, nogil=True, schedule="static", num_threads=nt):
            t = threadid()
            if direct_vit:
                if hapla_viterbi_multi_dispatch(
                    <int>A, NULL, &Z[i, 0], table_ptr, &c[0], &use[0], beg,
                    &q[i >> 1, 0], &D[i, beg], NULL, NULL, &I[t, 0], W, K,
                    sa_ptr if v_stride else &rates[0], sls_ptr, v_stride,
                ) < 0:
                    bad |= 1
            elif b_vit > 1:
                a = 0
                while a < A:
                    B = _pickBlockWidth(b_vit, A - a)
                    if B > 1:
                        if hapla_viterbi_multi_dispatch(
                            <int>B, NULL, &Z[i, 0], table_ptr, &c[0], &use[0], beg,
                            &q[i >> 1, 0], NULL,
                            &votes8[t, 0] if small_votes else NULL,
                            &votes32[t, 0] if not small_votes else NULL,
                            &I[t, 0], W, K,
                            (sa_ptr + a) if v_stride else &rates[a],
                            (sls_ptr + a) if v_stride else NULL,
                            v_stride,
                        ) < 0:
                            bad |= 1
                            break
                    else:
                        if v_stride:
                            value = _viterbiTableVar(
                                &Z[i, 0], table_ptr, &c[0], &use[0], beg,
                                &q[i >> 1, 0], &path[t, 0], &I[t, 0], &tmp_v[t, 0], W, K,
                                sa_ptr + a, sls_ptr + a, v_stride,
                            )
                        else:
                            value = hapla_viterbi_const_dispatch(
                                NULL, &Z[i, 0], table_ptr, &c[0], &use[0], beg,
                                &q[i >> 1, 0], &path[t, 0], &I[t, 0], W, K, rates[a],
                            )
                        if not isfinite(value):
                            bad |= 1
                            break
                        _tallyVotes(
                            &path[t, 0],
                            &votes8[t, 0] if small_votes else NULL,
                            &votes32[t, 0] if not small_votes else NULL,
                            small_votes, W, K,
                        )
                    a = a + B
                _resolveVotes(
                    &D[i, beg],
                    &votes8[t, 0] if small_votes else NULL,
                    &votes32[t, 0] if not small_votes else NULL,
                    small_votes, W, K,
                )
            else:
                for a in range(A):
                    if v_stride == 0:
                        value = hapla_viterbi_const_dispatch(
                            NULL, &Z[i, 0], table_ptr, &c[0], &use[0], beg,
                            &q[i >> 1, 0],
                            &D[i, beg] if A == 1 else &path[t, 0],
                            &I[t, 0], W, K, rates[a],
                        )
                    else:
                        value = _viterbiTableVar(
                            &Z[i, 0], table_ptr, &c[0], &use[0], beg,
                            &q[i >> 1, 0],
                            &D[i, beg] if A == 1 else &path[t, 0],
                            &I[t, 0], &tmp_v[t, 0], W, K,
                            sa_ptr + a, sls_ptr + a, v_stride,
                        )
                    if not isfinite(value):
                        bad |= 1
                        continue
                    if A > 1:
                        _tallyVotes(
                            &path[t, 0],
                            &votes8[t, 0] if small_votes else NULL,
                            &votes32[t, 0] if not small_votes else NULL,
                            small_votes, W, K,
                        )
                if A > 1:
                    _resolveVotes(
                        &D[i, beg],
                        &votes8[t, 0] if small_votes else NULL,
                        &votes32[t, 0] if not small_votes else NULL,
                        small_votes, W, K,
                    )
        if bad:
            if work is not None:
                work.clear()
            raise ValueError("No supported HMM path for an observed haplotype")
        return

    cdef const f64[:, ::1] scaled = scaled_arr
    if scaled_arr is not None:
        if scaled.shape[1] != K + 2 or scaled.shape[0] != c[W_full]:
            raise ValueError("Invalid scaled emission cache dimensions")
    d_arr, se_arr, ss_arr, has_zero_flag, amin_val = _stepProb(dist, alpha, W)
    cdef:
        const f64[::1] dist_v = d_arr
        const f64[:, ::1] step_e = se_arr
        const f64[:, ::1] step_s = ss_arr
        const f64* dist_ptr = &dist_v[0] if d_arr is not None else NULL
        const f64* se_ptr = &step_e[0, 0] if se_arr is not None else NULL
        const f64* ss_ptr = &step_s[0, 0] if ss_arr is not None else NULL
        bint has_zero = has_zero_flag
        f64 amin = amin_val
        f64 lamin = log(-expm1(-amin))
        Py_ssize_t b_max = _alphaWidth(A, W, K)
        f64[::1] exp_e = np.ascontiguousarray(np.exp(-alpha))
        f64[::1] exp_s = np.ascontiguousarray(-np.expm1(-alpha))
        const f64* scaled_ptr = (
            &scaled[0, 0] if scaled_arr is not None and scaled.shape[0] else NULL
        )
    F_arr = _growBuf(work, "F", (nt, W * K * b_max))
    S_arr = _growBuf(work, "S", (nt, W * K))
    g_arr = _growBuf(work, "g", (nt, W * K))
    scale_arr = _growBuf(work, "scale", (nt, W))
    rescw_arr = _growBuf(work, "rescw", (nt, W), np.int64)
    rescinv_arr = _growBuf(work, "rescinv", (nt, W * b_max))
    shift_arr = _growBuf(work, "shift", (nt, W))
    tmp_arr = _growBuf(work, "tmp", (nt, 3 * K))
    cdef:
        f64[:, ::1] F = F_arr
        f64[:, ::1] S = S_arr
        f64[:, ::1] g_thr = g_arr
        f64[:, ::1] scale = scale_arr
        i64[:, ::1] resc_w = rescw_arr
        f64[:, ::1] resc_inv = rescinv_arr
        f64[:, ::1] shift = shift_arr
        f64[:, ::1] tmp = tmp_arr
    for i in prange(N, nogil=True, schedule="static", num_threads=nt):
        t = threadid()
        if _runHaplotype(
            NULL, &Z[i, 0], scaled_ptr, table_ptr, &c[0], &use[0], beg,
            &q[i >> 1, 0], W, K, A,
            &rates[0], &exp_e[0], &exp_s[0], lamin, has_zero,
            dist_ptr, se_ptr, ss_ptr, b_max,
            &S[t, 0], &F[t, 0], &g_thr[t, 0], &scale[t, 0], NULL, &resc_w[t, 0], &resc_inv[t, 0],
            &shift[t, 0], &tmp[t, 0],
            NULL, NULL, &D[i, beg],
            &P_out[i, beg] if P_out is not None else NULL,
            NULL, &ll_sub[i],
        ) < 0:
            bad |= 1
    if bad:
        raise ValueError("Nonfinite emissions or no supported HMM path for an observed haplotype")


### Variable-step Viterbi reading directly from cluster log-emission table
cdef f64 _viterbiTableVar(
    const u8* z,
    const f64* table,
    const i64* c,
    const u8* use,
    Py_ssize_t beg,
    const f64* q,
    u8* path,
    u8* prev,
    f64* work,
    Py_ssize_t W,
    Py_ssize_t K,
    const f64* step_a,
    const f64* step_ls,
    Py_ssize_t step_stride,
) noexcept nogil:
    cdef:
        Py_ssize_t w, k, a, first, dst
        f64 alpha, ls, best, stay, jump, norm, ek, score = 0
        f64* v = work
        f64* u = work + K
        f64* diag = work + 2 * K
        f64* off = work + 3 * K
        f64* lq = work + 4 * K
        const f64* row
    if use[beg] and z[beg] != 255:
        if z[beg] >= c[beg + 1] - c[beg]:
            return -INFINITY
        row = table + (c[beg] + z[beg]) * K
    else:
        row = NULL
    for k in range(K):
        lq[k] = log(q[k]) if q[k] > 0 else -INFINITY
        ek = row[k] if row != NULL else 0.0
        if ek != ek or ek == INFINITY:
            return -INFINITY
        v[k] = ek + lq[k]
    for w in range(1, W):
        alpha = step_a[w * step_stride]
        ls = step_ls[w * step_stride]
        for k in range(K):
            off[k] = ls + lq[k]
            diag[k] = _add(-alpha, off[k])
        first, best = 0, v[0]
        for k in range(1, K):
            if v[k] > best:
                first, best = k, v[k]
        a = beg + w
        if use[a] and z[a] != 255:
            if z[a] >= c[a + 1] - c[a]:
                return -INFINITY
            row = table + (c[a] + z[a]) * K
        else:
            row = NULL
        norm = -INFINITY
        for k in range(K):
            jump = best + off[k]
            stay = v[k] + diag[k]
            dst = k
            if jump > stay or (jump == stay and first < k):
                stay, dst = jump, first
            prev[w * K + k] = <u8>dst
            ek = row[k] if row != NULL else 0.0
            if ek != ek or ek == INFINITY:
                return -INFINITY
            u[k] = stay + ek
            norm = max(norm, u[k])
        if norm == -INFINITY:
            return norm
        score += norm
        for k in range(K):
            v[k] = u[k] - norm
    dst, best = 0, v[0]
    for k in range(1, K):
        if v[k] > best:
            dst, best = k, v[k]
    if best == -INFINITY:
        return best
    path[W - 1] = <u8>dst
    for w in range(W - 2, -1, -1):
        path[w] = prev[(w + 1) * K + path[w + 1]]
    return score + best


### Viterbi needs only the best predecessor and one traceback byte per state
cdef f64 _viterbi(
    const f64* E,
    const f64* q,
    u8* path,
    u8* prev,
    f64* work,
    Py_ssize_t W,
    Py_ssize_t K,
    f64 alpha,
    const f64* step_a,
    const f64* step_ls,
    Py_ssize_t step_stride,
) noexcept nogil:
    cdef:
        Py_ssize_t w, k, first, dst
        f64 ls, best, stay, jump, norm, score = 0
        f64* v = work
        f64* u = work + K
        f64* diag = work + 2 * K
        f64* off = work + 3 * K
        f64* lq = work + 4 * K
    if step_a == NULL:
        return hapla_viterbi_const_dispatch(
            E, NULL, NULL, NULL, NULL, 0, q, path, prev, W, K, alpha
        )
    for k in range(K):
        lq[k] = log(q[k]) if q[k] > 0 else -INFINITY
        if E[k] != E[k] or E[k] == INFINITY:
            return -INFINITY
        v[k] = E[k] + lq[k]
    for w in range(1, W):
        alpha = step_a[w * step_stride]
        ls = step_ls[w * step_stride]
        for k in range(K):
            off[k] = ls + lq[k]
            diag[k] = _add(-alpha, off[k])
        first, best = 0, v[0]
        for k in range(1, K):
            if v[k] > best:
                first, best = k, v[k]
        norm = -INFINITY
        for k in range(K):
            jump = best + off[k]
            stay = v[k] + diag[k]
            dst = k
            if jump > stay or (jump == stay and first < k):
                stay, dst = jump, first
            prev[w * K + k] = <u8>dst
            if E[w * K + k] != E[w * K + k] or E[w * K + k] == INFINITY:
                return -INFINITY
            u[k] = stay + E[w * K + k]
            norm = max(norm, u[k])
        if norm == -INFINITY:
            return norm
        score += norm
        for k in range(K):
            v[k] = u[k] - norm
    dst, best = 0, v[0]
    for k in range(1, K):
        if v[k] > best:
            dst, best = k, v[k]
    if best == -INFINITY:
        return best
    path[W - 1] = <u8>dst
    for w in range(W - 2, -1, -1):
        path[w] = prev[(w + 1) * K + path[w + 1]]
    return score + best


### Decode exact paths per alpha and use plurality for an ensemble
def viterbi(const f64[:, :, ::1] E, Q, alpha, dist=None):
    Q, alpha = _arguments(np.asarray(E), Q, alpha)
    sa_arr, sls_arr = _stepLog(dist, alpha, E.shape[1])
    cdef:
        const f64[:, ::1] q = Q
        const f64[::1] rates = alpha
        Py_ssize_t N = E.shape[0], W = E.shape[1], K = E.shape[2], A = len(alpha)
        Py_ssize_t nt = min(N, omp.omp_get_max_threads()), i, a, t
        const f64[:, ::1] step_a = sa_arr
        const f64[:, ::1] step_ls = sls_arr
        const f64* sa_ptr = &step_a[0, 0] if sa_arr is not None else NULL
        const f64* sls_ptr = &step_ls[0, 0] if sls_arr is not None else NULL
        Py_ssize_t v_stride = A if sa_arr is not None else 0
        int bad = 0
        bint small_votes = A > 1 and A <= 255
        f64 value
        u8[:, ::1] D = np.empty((N, W), np.uint8)
        u8[:, ::1] I = np.empty((nt, W * K), np.uint8)
        u8[:, ::1] path = np.empty((nt, W), np.uint8)
        u8[:, ::1] votes8 = (
            np.zeros((nt, W * K), np.uint8) if small_votes else np.empty((nt, 0), np.uint8)
        )
        u32[:, ::1] votes32 = (
            np.zeros((nt, W * K), np.uint32) if A > 255 else np.empty((nt, 0), np.uint32)
        )
        f64[:, ::1] tmp = np.empty((nt, 5 * K))
    for i in prange(N, nogil=True, schedule="static", num_threads=nt):
        t = threadid()
        for a in range(A):
            value = _viterbi(
                &E[i, 0, 0],
                &q[i, 0],
                &D[i, 0] if A == 1 else &path[t, 0],
                &I[t, 0],
                &tmp[t, 0],
                W,
                K,
                rates[a],
                (sa_ptr + a) if v_stride else NULL,
                (sls_ptr + a) if v_stride else NULL,
                v_stride,
            )
            if not isfinite(value):
                bad |= 1
                continue
            if A > 1:
                _tallyVotes(
                    &path[t, 0],
                    &votes8[t, 0] if small_votes else NULL,
                    &votes32[t, 0] if not small_votes else NULL,
                    small_votes, W, K,
                )
        if A > 1:
            _resolveVotes(
                &D[i, 0],
                &votes8[t, 0] if small_votes else NULL,
                &votes32[t, 0] if not small_votes else NULL,
                small_votes, W, K,
            )
    if bad:
        raise ValueError("No supported HMM path for an observed haplotype")
    return np.asarray(D)


### Score labels directly in log space for underflow fallback
cdef f64 _mapForwardLog(
    const u8* z,
    const f64* p,
    const i64* c,
    const u8* use,
    const f64* q,
    const f64* step,
    f64* work,
    Py_ssize_t W,
    Py_ssize_t K,
) noexcept nogil:
    cdef:
        Py_ssize_t w, k, a
        f64* f = work
        f64* v = work + K
        f64[255] lq
        f64 norm, value, ll = 0, e, s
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
        e, s = step[4 * w], step[4 * w + 3]
        for k in range(K):
            value = f[k] if w == 0 else _add(-e + f[k], s + lq[k])
            v[k] = value + (log(p[a + k]) if a >= 0 else 0)
        norm = _sum(v, K)
        if norm == -INFINITY:
            return norm
        ll += norm
        for k in range(K):
            f[k] = v[k] - norm
    return ll


### Score one date with mapped labels and two state vectors per worker
def mapScore(
    const u8[:, ::1] Z,
    const f64[::1] P,
    const i64[::1] c,
    const u8[::1] use,
    Q,
    dist,
    f64 time,
):
    cdef Py_ssize_t N = Z.shape[0], W = Z.shape[1], K, nt, i, t
    if dist is None:
        raise ValueError("Dating requires genetic distances")
    Q = np.asarray(Q, dtype=np.float64)
    if Q.ndim != 2 or Q.shape[0] != N or N < 1:
        raise ValueError("Date proportions do not match haplotypes")
    K = Q.shape[1]
    Q, alpha = _arguments(Q[:, None], Q, time)
    if W < 1 or c.shape[0] != W + 1 or use.shape[0] != W:
        raise ValueError("Invalid date window dimensions")
    if c[0] != 0 or c[W] * K != P.shape[0] or np.any(np.diff(c) < 0):
        raise ValueError("Invalid date frequency dimensions")
    if not np.isfinite(P).all() or np.any(np.asarray(P) < 0):
        raise ValueError("Date frequencies must be finite and nonnegative")
    nt = min(N, omp.omp_get_max_threads())
    cdef:
        const f64[:, ::1] q = Q
        f64[:, ::1] step = _steps(dist, alpha, W)
        const f64* p = &P[0] if P.shape[0] else NULL
        f64[:, ::1] work = np.empty((nt, 2 * K))
        f64[::1] ll = np.empty(N)
        int bad = 0
        f64 value
    for i in prange(N, nogil=True, schedule="static", num_threads=nt):
        t = threadid()
        value = hapla_map_fwd_prob(
            &Z[i, 0], p, &c[0], &use[0], &q[i, 0], &step[0, 0], W, K
        )
        if not isfinite(value):
            value = _mapForwardLog(
                &Z[i, 0], p, &c[0], &use[0], &q[i, 0], &step[0, 0], &work[t, 0], W, K
            )
        ll[i] = value
        if not isfinite(value):
            bad |= 1
    if bad:
        raise ValueError("No supported HMM path for dating")
    return np.asarray(ll)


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


### Log prior relative to its mode: -mass * KL(base || current)
def penalty(const f64[::1] base, const f64[::1] p, f64 mass, const f64[::1] logs = None):
    cdef:
        Py_ssize_t a
        f64 value = 0
    if (
        base.shape[0] != p.shape[0]
        or (logs is not None and logs.shape[0] != p.shape[0])
        or not isfinite(mass)
        or mass < 0
    ):
        raise ValueError("Invalid prior dimensions or mass")
    if mass == 0:
        return 0.0
    with nogil:
        for a in range(base.shape[0]):
            if base[a] > 0:
                if p[a] <= 0:
                    value = -INFINITY
                    break
                value += base[a] * ((logs[a] if logs is not None else log(p[a])) - log(base[a]))
    return mass * value


### Normalize emission counts with optional prior mass
def refineP(const f64[::1] base, const f64[::1] counts, const i64[::1] c, Py_ssize_t K, f64 mass):
    cdef:
        Py_ssize_t W = c.shape[0] - 1, w, k, a
        f64 total, denom, inv
        f64[::1] P = np.empty(base.shape[0])
    if (
        not _offsetsValid(c)
        or K < 1
        or counts.shape[0] != base.shape[0]
        or base.shape[0] != c[W] * K
        or not isfinite(mass)
        or mass < 0
    ):
        raise ValueError("Invalid refinement counts or prior mass")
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
        Py_ssize_t pending, pos
        Py_ssize_t i, j, w
        i64 n_fix = 0
        u8 p0, p1, x0, x1, old, new, pend0, pend1
        f64 tmp
        bint change0, change1, match, phase
    if end == -1:
        end = W
    if dist < 0:
        raise ValueError("Phase correction distance must be nonnegative")
    if D.shape[0] % 2 or W < 1 or not 0 <= beg < end <= W:
        raise ValueError("Phase correction requires paired haplotypes and nonempty windows")
    if L is not None and (L.shape[0] != D.shape[0] or L.shape[1] != W):
        raise ValueError("Phase confidence and path dimensions differ")
    for i in prange(N, nogil=True, schedule="static"):
        j = 2 * i
        p0 = D[j, beg]
        p1 = D[j + 1, beg]
        pending = -1
        pend0, pend1 = 0, 0
        pos = beg
        phase = False
        for w in range(beg + 1, end):
            x0 = D[j, w]
            x1 = D[j + 1, w]
            change0 = p0 != x0
            change1 = p1 != x1
            match = False

            if change0 and change1:
                match = (p0 == x1) and (p1 == x0)
                pending = -1
            elif change0 != change1:
                if change0:
                    old = p0
                    new = x0
                    if (pending == 1) and (w - pos <= dist):
                        match = (pend0 == new) and (pend1 == old)
                else:
                    old = p1
                    new = x1
                    if (pending == 0) and (w - pos <= dist):
                        match = (pend0 == new) and (pend1 == old)

                if match:
                    pending = -1
                else:
                    pending = 0 if change0 else 1
                    pos = w
                    pend0 = old
                    pend1 = new
            elif (pending >= 0) and (w - pos > dist):
                pending = -1

            if match:
                phase = not phase
                n_fix += 1
            if phase:
                D[j, w] = x1
                D[j + 1, w] = x0
                if L is not None:
                    tmp = L[j, w]
                    L[j, w] = L[j + 1, w]
                    L[j + 1, w] = tmp
            p0 = x0
            p1 = x1
    return n_fix


### Format text output in parallel bounded buffers without Python objects per value
def writeRows(int fd, const u8[:, ::1] D = None, const f64[:, ::1] P = None):
    cdef:
        Py_ssize_t N, W, i, w, nt, rows_per_thr, stride, r0, active, t, rb, re
        Py_ssize_t max_val, row_cap, buf_bytes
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
    nt = min(N, omp.omp_get_max_threads()) if N > 0 else 1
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
        if nt > 1 and W > 0 and N * W >= 65536 and row_cap <= 2 * 1024 * 1024:
            rows_per_thr = max(1, min(128, (2 * 1024 * 1024) // row_cap))
            buf_bytes = rows_per_thr * row_cap + 32
            tbufs = np.empty((nt, buf_bytes), np.uint8)
            tlens = np.empty(nt, np.intp)
            terrs = np.zeros(nt, np.int32)
            stride = nt * rows_per_thr
            for r0 in range(0, N, stride):
                active = min(nt, (N - r0 + rows_per_thr - 1) // rows_per_thr)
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
        else:
            stream_buf = np.empty(size, np.uint8)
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
