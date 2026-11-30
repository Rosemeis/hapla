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
from libc.stdlib cimport free, malloc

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
    #include <string.h>

    #ifdef _OPENMP
    #define HAPLA_OMP_SIMD(...) _Pragma(#__VA_ARGS__)
    #else
    #define HAPLA_OMP_SIMD(...)
    #endif

    // Exact mantissa/exponent product batching for fast log-likelihood accumulation
    typedef struct {
        double prod;
        int64_t ex;
        int cnt;
        int bad;
    } hapla_log_acc;

    static inline void hapla_log_init(hapla_log_acc *a) {
        a->prod = 1.0;
        a->ex = 0;
        a->cnt = 0;
        a->bad = 0;
    }

    static inline void hapla_log_renorm(hapla_log_acc *a) {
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
                a->cnt = 0;
                return;
            }
            a->prod = 1.0;
            a->cnt = 0;
            return;
        }
        a->ex += (int64_t)exp - 1023;
        bits = (bits & UINT64_C(0x000fffffffffffff)) | UINT64_C(0x3ff0000000000000);
        memcpy(&a->prod, &bits, sizeof(bits));
        a->cnt = 0;
    }

    static inline double hapla_log_finish(hapla_log_acc *a) {
        if (a->bad == 2) return NAN;
        if (a->bad == 1) return -INFINITY;
        if (a->cnt > 0) {
            hapla_log_renorm(a);
            if (a->bad == 2) return NAN;
            if (a->bad == 1) return -INFINITY;
        }
        return log(a->prod) + (double)a->ex * 0.693147180559945309417232121458176568;
    }

    static inline void hapla_log_mul1(hapla_log_acc *a, double h) {
        if (h >= 1e-100) {
            a->prod *= h;
            if (++a->cnt >= 16 || a->prod < 1e-200) hapla_log_renorm(a);
        } else {
            hapla_log_renorm(a);
            a->prod *= h;
            hapla_log_renorm(a);
        }
    }

    static inline void hapla_log_mul2(hapla_log_acc *a, double h0, double h1) {
        const double h01 = h0 * h1;
        if (h01 >= 1e-100) {
            a->prod *= h01;
            if ((a->cnt += 2) >= 16 || a->prod < 1e-200) hapla_log_renorm(a);
        } else {
            hapla_log_renorm(a);
            a->prod *= h0;
            hapla_log_renorm(a);
            a->prod *= h1;
            hapla_log_renorm(a);
        }
    }

    static inline void hapla_inv2(double h0, double h1, double *r0, double *r1) {
        const double h01 = h0 * h1;
        if (h01 >= 1e-200) {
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
            act[j] = 1;
            sum += x[j * stride] - lo;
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

    // Small dense linear algebra: partial-pivoting LU, right-looking Cholesky, and inverse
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

    static inline int hapla_chol_upper(int n, double *A, int ld) {
        for (int j = 0; j < n; ++j) {
            double *uj = A + (ptrdiff_t)j * ld;
            if (!(uj[j] > 0.0)) return 0;
            const double l = sqrt(uj[j]);
            const double il = 1.0 / l;
            uj[j] = l;
            for (int k = j + 1; k < n; ++k) uj[k] *= il;
            for (int i = j + 1; i < n; ++i) {
                double *ai = A + (ptrdiff_t)i * ld;
                const double u = uj[i];
                HAPLA_OMP_SIMD(omp simd)
                for (int k = i; k < n; ++k) ai[k] -= u * uj[k];
            }
        }
        return 1;
    }

    static inline void hapla_chol_solve(int n, const double *U, int ld, double *b) {
        for (int i = 0; i < n; ++i) {
            const double *ui = U + (ptrdiff_t)i * ld;
            const double y = (b[i] /= ui[i]);
            HAPLA_OMP_SIMD(omp simd)
            for (int k = i + 1; k < n; ++k) b[k] -= ui[k] * y;
        }
        for (int i = n - 1; i >= 0; --i) {
            const double *ui = U + (ptrdiff_t)i * ld;
            double acc = 0.0;
            HAPLA_OMP_SIMD(omp simd reduction(+:acc))
            for (int k = i + 1; k < n; ++k) acc += ui[k] * b[k];
            b[i] = (b[i] - acc) / ui[i];
        }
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
        for (int k = 0; k < K; ++k) {
            const float vk = (float)v[k];
            for (int l = k; l < K; ++l) out[t++] = vk * (float)v[l];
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
            for (int k = 0; k < K; ++k) {
                const double vk = v[k] * inv;
                for (int l = k; l < K; ++l) out[t++] = vk * (v[l] * inv);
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
            for (int k = 0; k < K; ++k) {
                const float vk = (float)(v[k] * inv);
                for (int l = k; l < K; ++l) out[t++] = vk * (float)(v[l] * inv);
            }
        } else {
            for (int k = 0; k < K; ++k) {
                const float vk = (float)(v[k] / sc);
                for (int l = k; l < K; ++l) out[t++] = vk * (float)(v[l] / sc);
            }
        }
        return sc;
    }

    static inline void hapla_axpy1_f64(
            double *__restrict dst, const double *__restrict src, double a, int n) {
        HAPLA_OMP_SIMD(omp simd)
        for (int t = 0; t < n; ++t) dst[t] += a * src[t];
    }

    static inline void hapla_axpy2_f64(
            double *__restrict d0, double *__restrict d1,
            const double *__restrict src, double a0, double a1, int n) {
        HAPLA_OMP_SIMD(omp simd)
        for (int t = 0; t < n; ++t) {
            const double s = src[t];
            d0[t] += a0 * s;
            d1[t] += a1 * s;
        }
    }

    static inline void hapla_axpy1_f32(
            float *__restrict dst, const float *__restrict src, float a, int n) {
        HAPLA_OMP_SIMD(omp simd)
        for (int t = 0; t < n; ++t) dst[t] += a * src[t];
    }

    static inline void hapla_axpy2_f32(
            float *__restrict d0, float *__restrict d1,
            const float *__restrict src, float a0, float a1, int n) {
        HAPLA_OMP_SIMD(omp simd)
        for (int t = 0; t < n; ++t) {
            const float s = src[t];
            d0[t] += a0 * s;
            d1[t] += a1 * s;
        }
    }

    static inline void hapla_axpy2_q_f32(
            float *__restrict dst, const float *__restrict s0,
            const float *__restrict s1, float a0, float a1, int n) {
        HAPLA_OMP_SIMD(omp simd)
        for (int t = 0; t < n; ++t) dst[t] += a0 * s0[t] + a1 * s1[t];
    }

    static inline void hapla_axpy2_q_f64(
            double *__restrict dst, const double *__restrict s0,
            const double *__restrict s1, double a0, double a1, int n) {
        HAPLA_OMP_SIMD(omp simd)
        for (int t = 0; t < n; ++t) dst[t] += a0 * s0[t] + a1 * s1[t];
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

    // Exact K-variable box QP: min 0.5 d'Hd - g'd s.t. lo <= d <= hi (H SPD KxK, already ridged)
    static inline void hapla_qp_box2(
            int K, const double *H, const double *g, const double *lo, const double *hi,
            double mtol, double *d, int *state, int *fr, double *A, double *b, double *r) {
        for (int i = 0; i < K; ++i) state[i] = 0;
        // Primal-dual active set first
        for (int it = 0; it < 10; ++it) {
            int nf = 0;
            for (int i = 0; i < K; ++i) {
                if (state[i] == 0) fr[nf++] = i;
                else d[i] = state[i] < 0 ? lo[i] : hi[i];
            }
            if (nf > 0) {
                for (int a = 0; a < nf; ++a) {
                    const int ia = fr[a];
                    double s = g[ia];
                    for (int i = 0; i < K; ++i)
                        if (state[i] != 0) s -= H[ia * K + i] * d[i];
                    b[a] = s;
                    for (int c = a; c < nf; ++c) A[a * nf + c] = H[ia * K + fr[c]];
                }
                if (!hapla_chol_upper(nf, A, nf)) goto fallback_box;
                hapla_chol_solve(nf, A, nf, b);
                for (int a = 0; a < nf; ++a) d[fr[a]] = b[a];
            }
            int kkt = 1;
            for (int i = 0; i < K; ++i) {
                int ns = 0;
                if (state[i] == 0) {
                    if (d[i] < lo[i] - 1e-13) ns = -1;
                    else if (d[i] > hi[i] + 1e-13) ns = 1;
                    if (ns != 0) kkt = 0;
                } else {
                    double mu = -g[i];
                    for (int k = 0; k < K; ++k) mu += H[i * K + k] * d[k];
                    const double viol = state[i] < 0 ? -mu : mu;
                    ns = viol > mtol ? 0 : state[i];
                    if (ns == 0) kkt = 0;
                }
                if (ns != state[i]) {
                    state[i] = ns;
                }
            }
            if (kkt) return;
        }
    fallback_box:
        for (int i = 0; i < K; ++i) {
            state[i] = 0;
            d[i] = 0.0;
            if (lo[i] >= 0.0) { state[i] = -1; d[i] = lo[i]; }
            else if (hi[i] <= 0.0) { state[i] = 1; d[i] = hi[i]; }
        }
        for (int iter = 0; iter < 10 * K + 20; ++iter) {
            int nf = 0;
            for (int i = 0; i < K; ++i) if (state[i] == 0) fr[nf++] = i;
            if (nf > 0) {
                for (int a = 0; a < nf; ++a) {
                    const int ia = fr[a];
                    double s = g[ia];
                    for (int i = 0; i < K; ++i)
                        if (state[i] != 0) s -= H[ia * K + i] * d[i];
                    b[a] = s;
                    for (int c = a; c < nf; ++c) A[a * nf + c] = H[ia * K + fr[c]];
                }
                if (hapla_chol_upper(nf, A, nf)) {
                    hapla_chol_solve(nf, A, nf, b);
                } else {
                    for (int a = 0; a < nf; ++a) {
                        const int ia = fr[a];
                        double s = g[ia];
                        for (int i = 0; i < K; ++i)
                            if (state[i] != 0) s -= H[ia * K + i] * d[i];
                        b[a] = s;
                        for (int c = 0; c < nf; ++c) A[a * nf + c] = H[ia * K + fr[c]];
                    }
                    if (!hapla_solve_lu(nf, A, b)) break;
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
                double s = -g[i];
                for (int k = 0; k < K; ++k) s += H[i * K + k] * d[k];
                r[i] = s;
            }
            int rel = -1;
            double worst = mtol;
            for (int i = 0; i < K; ++i) {
                if (state[i] == 0) continue;
                const double viol = state[i] < 0 ? -r[i] : r[i];
                if (viol > worst) { worst = viol; rel = i; }
            }
            if (rel < 0) break;
            state[rel] = 0;
        }
    }

    // Exact K-variable lower-bounded QP: min 0.5 d'Hd - g'd s.t. d >= lo (H SPD KxK)
    // Warm-starts from state[k] (0 free, 1 active at lo[k]) and updates the active set
    static inline void hapla_qp_lb(
            int K, const double *H, const double *g, const double *lo,
            double *d, uint8_t *state, int *fc, int *ac, double *A, double *b, double *r) {
        double gmax = 0.0, tr = 0.0;
        for (int k = 0; k < K; ++k) {
            const double ag = fabs(g[k]);
            if (ag > gmax) gmax = ag;
            tr += H[k * K + k];
        }
        const double mtol = 1e-11 * (gmax + tr / (double)K + 1.0);
        // Warm-started PDAS (converges in 1-2 steps on >99.9% of clusters)
        for (int it = 0; it < 10; ++it) {
            int nf = 0, na = 0;
            for (int k = 0; k < K; ++k) {
                if (state[k] == 0) fc[nf++] = k;
                else { ac[na++] = k; d[k] = lo[k]; }
            }
            if (nf == 1) {
                const int i0 = fc[0];
                double s = g[i0];
                for (int j = 0; j < na; ++j) s -= H[i0 * K + ac[j]] * lo[ac[j]];
                d[i0] = s / H[i0 * K + i0];
            } else if (nf == 2) {
                const int i0 = fc[0], i1 = fc[1];
                double s0 = g[i0], s1 = g[i1];
                for (int j = 0; j < na; ++j) {
                    const int aj = ac[j];
                    const double lj = lo[aj];
                    s0 -= H[i0 * K + aj] * lj;
                    s1 -= H[i1 * K + aj] * lj;
                }
                const double h00 = H[i0 * K + i0], h01 = H[i0 * K + i1], h11 = H[i1 * K + i1];
                const double det = h00 * h11 - h01 * h01;
                if (!(det > 0.0)) goto fallback_lb;
                const double idet = 1.0 / det;
                d[i0] = (h11 * s0 - h01 * s1) * idet;
                d[i1] = (h00 * s1 - h01 * s0) * idet;
            } else if (nf > 2) {
                for (int a = 0; a < nf; ++a) {
                    const int ia = fc[a];
                    double s = g[ia];
                    for (int j = 0; j < na; ++j) s -= H[ia * K + ac[j]] * lo[ac[j]];
                    b[a] = s;
                    for (int c = a; c < nf; ++c) A[a * nf + c] = H[ia * K + fc[c]];
                }
                if (!hapla_chol_upper(nf, A, nf)) goto fallback_lb;
                hapla_chol_solve(nf, A, nf, b);
                for (int a = 0; a < nf; ++a) d[fc[a]] = b[a];
            }
            int kkt = 1;
            for (int k = 0; k < K; ++k) {
                uint8_t ns = state[k];
                if (state[k] == 0) {
                    if (d[k] < lo[k] - 1e-13) { ns = 1; kkt = 0; }
                } else {
                    double rk = -g[k];
                    for (int l = 0; l < K; ++l) rk += H[k * K + l] * d[l];
                    if (rk < -mtol) { ns = 0; kkt = 0; }
                }
                if (ns != state[k]) {
                    state[k] = ns;
                }
            }
            if (kkt) return;
        }
    fallback_lb:
        // Primal active-set fallback from feasible d = max(lo, 0)
        for (int k = 0; k < K; ++k) {
            d[k] = lo[k] > 0.0 ? lo[k] : 0.0;
            state[k] = (d[k] <= lo[k] + 1e-15) ? 1 : 0;
        }
        for (int iter = 0; iter < 10 * K + 20; ++iter) {
            int nf = 0, na = 0;
            for (int k = 0; k < K; ++k) {
                if (state[k] == 0) fc[nf++] = k;
                else ac[na++] = k;
            }
            if (nf > 0) {
                for (int a = 0; a < nf; ++a) {
                    const int ia = fc[a];
                    double s = g[ia];
                    for (int j = 0; j < na; ++j) s -= H[ia * K + ac[j]] * d[ac[j]];
                    b[a] = s;
                    for (int c = a; c < nf; ++c) A[a * nf + c] = H[ia * K + fc[c]];
                }
                if (hapla_chol_upper(nf, A, nf)) {
                    hapla_chol_solve(nf, A, nf, b);
                } else {
                    for (int a = 0; a < nf; ++a) {
                        const int ia = fc[a];
                        double s = g[ia];
                        for (int j = 0; j < na; ++j) s -= H[ia * K + ac[j]] * d[ac[j]];
                        b[a] = s;
                        for (int c = 0; c < nf; ++c) A[a * nf + c] = H[ia * K + fc[c]];
                    }
                    if (!hapla_solve_lu(nf, A, b)) break;
                }
                double t = 1.0;
                int blk = -1;
                for (int a = 0; a < nf; ++a) {
                    const int k = fc[a];
                    const double p = b[a] - d[k];
                    if (p < 0.0 && d[k] + p < lo[k]) {
                        const double ti = fmax(0.0, (lo[k] - d[k]) / p);
                        if (ti < t) { t = ti; blk = k; }
                    }
                }
                for (int a = 0; a < nf; ++a) d[fc[a]] += t * (b[a] - d[fc[a]]);
                if (blk >= 0) {
                    state[blk] = 1;
                    d[blk] = lo[blk];
                    continue;
                }
            }
            for (int k = 0; k < K; ++k) {
                double s = -g[k];
                for (int l = 0; l < K; ++l) s += H[k * K + l] * d[l];
                r[k] = s;
            }
            int rel = -1;
            double worst = mtol;
            for (int k = 0; k < K; ++k) {
                if (state[k] != 0 && -r[k] > worst) { worst = -r[k]; rel = k; }
            }
            if (rel < 0) break;
            state[rel] = 0;
        }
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
        return (ptrdiff_t)C_max * K + 2 * C_max + K + m + 4;
    }

    static inline ptrdiff_t hapla_q_ws_doubles(int K) {
        return (ptrdiff_t)K * K + (ptrdiff_t)(K + 1) * (K + 1) + 6 * K + 2;
    }

    static inline ptrdiff_t hapla_q_ws_ints(int K) {
        return 2 * (ptrdiff_t)K + 2;
    }

    // Update one cluster's cached (u0, M_packed) and incremental Schur sum S
    static inline void hapla_update_cluster_cache(
            int c, int K, int kp, const int *row_off,
            const double *H_c, const double *g_c, const double *lo_c, const uint8_t *st,
            uint8_t *valid, double *M_cache, double *u0_cache,
            double *S, int *fc, int *ac, double *A, double *R, double *rhs) {
        double *Mc = M_cache + (ptrdiff_t)c * kp;
        double *u0 = u0_cache + (ptrdiff_t)c * K;
        if (valid[c]) {
            int t = 0;
            for (int i = 0; i < K; ++i) {
                S[i * K + i] -= Mc[t++];
                for (int j = i + 1; j < K; ++j) {
                    const double v = Mc[t++];
                    S[i * K + j] -= v;
                    S[j * K + i] -= v;
                }
            }
        }
        memset(Mc, 0, (size_t)kp * sizeof(double));
        int nf = 0, na = 0;
        for (int k = 0; k < K; ++k) {
            if (st[k] == 0) { fc[nf++] = k; u0[k] = lo_c[k]; }
            else { ac[na++] = k; u0[k] = lo_c[k]; }
        }
        int ok = 1;
        if (nf == 1) {
            const int i0 = fc[0];
            double s = g_c[i0];
            for (int j = 0; j < na; ++j) {
                const int aj = ac[j];
                const int r0 = i0 < aj ? i0 : aj, c0 = i0 < aj ? aj : i0;
                s -= H_c[row_off[r0] + c0] * lo_c[aj];
            }
            const double inv = 1.0 / H_c[row_off[i0] + i0];
            u0[i0] = s * inv;
            Mc[row_off[i0] + i0] = inv;
            S[i0 * K + i0] += inv;
        } else if (nf == 2) {
            const int i0 = fc[0], i1 = fc[1];
            double s0 = g_c[i0], s1 = g_c[i1];
            for (int j = 0; j < na; ++j) {
                const int aj = ac[j];
                const double lj = lo_c[aj];
                const int r0 = i0 < aj ? i0 : aj, c0 = i0 < aj ? aj : i0;
                const int r1 = i1 < aj ? i1 : aj, c1 = i1 < aj ? aj : i1;
                s0 -= H_c[row_off[r0] + c0] * lj;
                s1 -= H_c[row_off[r1] + c1] * lj;
            }
            double h00 = H_c[row_off[i0] + i0];
            const double h01 = H_c[row_off[i0] + i1];
            double h11 = H_c[row_off[i1] + i1];
            double det = h00 * h11 - h01 * h01;
            if (!(det > 1e-30 * h00 * h11)) {
                const double bump = 1e-6 * (h00 + h11) + 1e-12;
                h00 += bump;
                h11 += bump;
                det = h00 * h11 - h01 * h01;
            }
            const double idet = 1.0 / det;
            const double m00 = h11 * idet, m01 = -h01 * idet, m11 = h00 * idet;
            u0[i0] = m00 * s0 + m01 * s1;
            u0[i1] = m01 * s0 + m11 * s1;
            Mc[row_off[i0] + i0] = m00;
            Mc[row_off[i0] + i1] = m01;
            Mc[row_off[i1] + i1] = m11;
            S[i0 * K + i0] += m00;
            S[i0 * K + i1] += m01;
            S[i1 * K + i0] += m01;
            S[i1 * K + i1] += m11;
        } else if (nf > 2) {
            double dmax = 0.0;
            for (int a = 0; a < nf; ++a) {
                const int ia = fc[a];
                double s = g_c[ia];
                for (int j = 0; j < na; ++j) {
                    const int aj = ac[j];
                    const int r0 = ia < aj ? ia : aj, c0 = ia < aj ? aj : ia;
                    s -= H_c[row_off[r0] + c0] * lo_c[aj];
                }
                rhs[a] = s;
                const double da = H_c[row_off[ia] + ia];
                if (da > dmax) dmax = da;
                for (int col = a; col < nf; ++col) {
                    const int ic = fc[col];
                    A[a * nf + col] = H_c[row_off[ia] + ic];
                }
            }
            int ok_chol = hapla_chol_upper(nf, A, nf);
            if (!ok_chol) {
                double bump = 1e-6 * dmax + 1e-12;
                for (int tries = 0; tries < 5 && !ok_chol; ++tries) {
                    for (int a = 0; a < nf; ++a) {
                        const int ia = fc[a];
                        for (int col = a; col < nf; ++col) {
                            const int ic = fc[col];
                            A[a * nf + col] = H_c[row_off[ia] + ic];
                        }
                        A[a * nf + a] += bump;
                    }
                    ok_chol = hapla_chol_upper(nf, A, nf);
                    bump *= 100.0;
                }
            }
            if (ok_chol) {
                hapla_chol_solve(nf, A, nf, rhs);
                for (int a = 0; a < nf; ++a) u0[fc[a]] = rhs[a];
                for (int i = 0; i < nf; ++i) {
                    R[i * nf + i] = 1.0 / A[i * nf + i];
                    for (int j = i + 1; j < nf; ++j) {
                        double s = 0.0;
                        for (int m = i; m < j; ++m) s += R[i * nf + m] * A[m * nf + j];
                        R[i * nf + j] = -s / A[j * nf + j];
                    }
                }
                for (int i = 0; i < nf; ++i) {
                    const int fi = fc[i];
                    const double *ri = R + (ptrdiff_t)i * nf;
                    for (int j = i; j < nf; ++j) {
                        const int fj = fc[j];
                        const double *rj = R + (ptrdiff_t)j * nf;
                        double s = 0.0;
                        for (int m = j; m < nf; ++m) s += ri[m] * rj[m];
                        Mc[row_off[fi] + fj] = s;
                        S[fi * K + fj] += s;
                        if (j > i) S[fj * K + fi] += s;
                    }
                }
            } else {
                ok = 0;
            }
        }
        valid[c] = (uint8_t)ok;
    }

    // Evaluate dual objective Psi(nu), residual sum_c d_c(nu), and update cluster cache if commit
    static inline double hapla_eval_dual_P(
            int C, int K, int kp, const int *row_off,
            const double *H_w, const double *g_w, const double *lo,
            const uint8_t *active_c, double ridge, const double *nu,
            int commit, uint8_t *state, uint8_t *valid,
            double *M_cache, double *u0_cache, double *d_all,
            double *S, double *res, int *n_miss_out,
            int *fc, int *ac, double *Hmat, double *A, double *R,
            double *gc, double *dc, double *rc, double *rhs, uint8_t *st_tmp) {
        double val = 0.0;
        int n_miss = 0;
        for (int k = 0; k < K; ++k) res[k] = 0.0;
        for (int c = 0; c < C; ++c) {
            const double *lo_c = lo + (ptrdiff_t)c * K;
            double *d_out = d_all + (ptrdiff_t)c * K;
            if (!active_c[c]) {
                if (commit && !valid[c]) {
                    double *u0 = u0_cache + (ptrdiff_t)c * K;
                    memset(M_cache + (ptrdiff_t)c * kp, 0, (size_t)kp * sizeof(double));
                    for (int k = 0; k < K; ++k) {
                        u0[k] = lo_c[k];
                        state[c * K + k] = 1;
                    }
                    valid[c] = 1;
                }
                for (int k = 0; k < K; ++k) {
                    const double lk = lo_c[k];
                    d_out[k] = lk;
                    res[k] += lk;
                    val += 0.5 * ridge * lk * lk + nu[k] * lk;
                }
                continue;
            }
            const double *Hc = H_w + (ptrdiff_t)c * kp;
            const double *g_c = g_w + (ptrdiff_t)c * K;
            uint8_t *st = state + (ptrdiff_t)c * K;
            double gmax = 0.0, tr = 0.0;
            for (int k = 0; k < K; ++k) {
                gc[k] = g_c[k] - nu[k];
                const double ag = fabs(gc[k]);
                if (ag > gmax) gmax = ag;
                tr += Hc[row_off[k] + k];
            }
            if (valid[c]) {
                const double *Mc = M_cache + (ptrdiff_t)c * kp;
                const double *u0 = u0_cache + (ptrdiff_t)c * K;
                int nf = 0, na = 0;
                for (int k = 0; k < K; ++k) {
                    if (st[k] == 0) fc[nf++] = k;
                    else { ac[na++] = k; dc[k] = lo_c[k]; }
                }
                int ok = 1;
                for (int a = 0; a < nf; ++a) {
                    const int i = fc[a];
                    double s = u0[i];
                    for (int col = 0; col < nf; ++col) {
                        const int j = fc[col];
                        const int r0 = i < j ? i : j, c0 = i < j ? j : i;
                        s -= Mc[row_off[r0] + c0] * nu[j];
                    }
                    dc[i] = s;
                    if (s < lo_c[i] - 1e-13) { ok = 0; break; }
                }
                if (ok && na > 0) {
                    const double mtol = 1e-11 * (gmax + tr / (double)K + 1.0);
                    for (int a = 0; a < na; ++a) {
                        const int i = ac[a];
                        double s = -gc[i];
                        for (int j = 0; j < K; ++j) {
                            const int r0 = i < j ? i : j, c0 = i < j ? j : i;
                            s += Hc[row_off[r0] + c0] * dc[j];
                        }
                        rc[i] = s;
                        if (s < -mtol) { ok = 0; break; }
                    }
                }
                if (ok) {
                    double vc = 0.0;
                    for (int a = 0; a < na; ++a) {
                        const int i = ac[a];
                        vc += lo_c[i] * rc[i];
                    }
                    for (int k = 0; k < K; ++k) {
                        d_out[k] = dc[k];
                        res[k] += dc[k];
                        vc -= gc[k] * dc[k];
                    }
                    val += 0.5 * vc;
                    continue;
                }
            }
            ++n_miss;
            hapla_unpack_sym(Hc, Hmat, K);
            for (int k = 0; k < K; ++k) st_tmp[k] = st[k];
            hapla_qp_lb(K, Hmat, gc, lo_c, dc, st_tmp, fc, ac, A, rhs, rc);
            if (commit) {
                for (int k = 0; k < K; ++k) st[k] = st_tmp[k];
                hapla_update_cluster_cache(
                    c, K, kp, row_off, Hc, g_c, lo_c, st, valid, M_cache, u0_cache,
                    S, fc, ac, A, R, rhs
                );
            }
            double vc = 0.0;
            for (int k = 0; k < K; ++k) {
                double hk = 0.0;
                for (int l = 0; l < K; ++l) hk += Hmat[k * K + l] * dc[l];
                vc += dc[k] * (0.5 * hk - gc[k]);
                d_out[k] = dc[k];
                res[k] += dc[k];
            }
            val += vc;
        }
        *n_miss_out = n_miss;
        return val;
    }

    // Exact coupled C*K categorical window QP via Dual Semismooth Newton + GS fallback
    static inline void hapla_solve_P_window(
            int C, int K, const double *P_w, double *out,
            double *H_w, double *g_w, const int *obs_c, int f32h,
            double *ws, int *ws_i, uint8_t *ws_u8) {
        const double PRO_LO = 1e-5;
        if (C <= 0) return;
        if (C == 1) {
            for (int k = 0; k < K; ++k) out[k] = 1.0;
            return;
        }
        const ptrdiff_t kp = (ptrdiff_t)K * (K + 1) / 2;
        int *row_off = ws_i + C;
        int *fc = row_off + K;
        int *ac = fc + K;
        int *qp_st = ac + K;

        row_off[0] = 0;
        for (int r = 1; r < K; ++r) row_off[r] = row_off[r - 1] + (K - r);

        uint8_t *state = ws_u8;
        uint8_t *st_tmp = state + (ptrdiff_t)C * K;
        uint8_t *valid = st_tmp + K;
        uint8_t *active_c = valid + C;
        uint8_t *proj_act = active_c + C;

        // Identify observed clusters in this window
        int n_active = 0, last_active = -1;
        for (int c = 0; c < C; ++c) {
            const int act = obs_c[c] > 0;
            active_c[c] = (uint8_t)act;
            if (act) { ++n_active; last_active = c; }
        }
        if (n_active == 0) {
            if (out != P_w) memcpy(out, P_w, (size_t)C * (size_t)K * sizeof(double));
            return;
        }
        if (n_active == 1) {
            const double hi = 1.0 - (double)(C - 1) * PRO_LO;
            for (int c = 0; c < C; ++c) {
                const double v = (c == last_active) ? hi : PRO_LO;
                for (int k = 0; k < K; ++k) out[c * K + k] = v;
            }
            return;
        }

        // Partition remaining double scratch after (g_w, H_w)
        double *M_cache = ws + (ptrdiff_t)C * (K + kp);
        double *u0_cache = M_cache + (ptrdiff_t)C * kp;
        double *d_all = u0_cache + (ptrdiff_t)C * K;
        double *lo = d_all + (ptrdiff_t)C * K;
        double *S = lo + (ptrdiff_t)C * K;
        double *S_reg = S + (ptrdiff_t)K * K;
        double *Hmat = S_reg + (ptrdiff_t)K * K;
        double *A = Hmat + (ptrdiff_t)K * K;
        double *R = A + (ptrdiff_t)(K + 1) * (K + 1);
        double *nu = R + (ptrdiff_t)K * K;
        double *nu_try = nu + K;
        double *dnu = nu_try + K;
        double *res = dnu + K;
        double *res_try = res + K;
        double *gc = res_try + K;
        double *dc = gc + K;
        double *rc = dc + K;
        double *rhs = rc + K;
        double *hi0 = rhs + K + 1;
        double *gs_a = hi0 + K;
        double *gs_g = gs_a + C;
        double *gs_lo = gs_g + C;
        double *gs_d = gs_lo + C;

        // Window-scale curvature ridge
        double tr_sum = 0.0, dmax = 0.0;
        for (int c = 0; c < C; ++c) {
            if (!active_c[c]) continue;
            const double *Hc = H_w + (ptrdiff_t)c * kp;
            for (int k = 0; k < K; ++k) {
                const double dkk = Hc[row_off[k] + k];
                tr_sum += dkk;
                if (dkk > dmax) dmax = dkk;
            }
        }
        const double tau = tr_sum / (double)(n_active * K);
        const double ridge = (f32h ? 1e-5 * dmax : 1e-8 * tau) + 1e-12;

        // Fast exact path for biallelic windows (C == 2): single K-variable box QP
        if (C == 2) {
            for (int t = 0; t < kp; ++t) H_w[t] += H_w[kp + t];
            hapla_unpack_sym(H_w, Hmat, K);
            double gmax = 0.0;
            for (int k = 0; k < K; ++k) {
                Hmat[k * K + k] += 2.0 * ridge;
                gc[k] = g_w[k] - g_w[K + k];
                if (fabs(gc[k]) > gmax) gmax = fabs(gc[k]);
                lo[k] = PRO_LO - P_w[k];
                hi0[k] = (1.0 - PRO_LO) - P_w[k];
            }
            const double mtol = 1e-11 * (gmax + tau) + 1e-12;
            hapla_qp_box2(K, Hmat, gc, lo, hi0, mtol, dc, qp_st, fc, A, rhs, rc);
            for (int k = 0; k < K; ++k) {
                double p0 = P_w[k] + dc[k];
                if (p0 < PRO_LO) p0 = PRO_LO;
                if (p0 > 1.0 - PRO_LO) p0 = 1.0 - PRO_LO;
                out[k] = p0;
                out[K + k] = 1.0 - p0;
            }
            return;
        }

        // Add ridge to every active cluster block and initialize lower bounds & warm state
        for (int c = 0; c < C; ++c) {
            valid[c] = 0;
            if (active_c[c]) {
                double *Hc = H_w + (ptrdiff_t)c * kp;
                for (int k = 0; k < K; ++k) Hc[row_off[k] + k] += ridge;
            }
            for (int k = 0; k < K; ++k) {
                const double pv = P_w[c * K + k];
                lo[c * K + k] = PRO_LO - pv;
                state[c * K + k] = (!active_c[c] || pv <= PRO_LO + 1e-12) ? 1 : 0;
            }
        }
        // Exact stationary-point multiplier initialization: nu_k = sum_c P_{c,k} g_{c,k}
        for (int k = 0; k < K; ++k) {
            double s = 0.0;
            for (int c = 0; c < C; ++c) s += P_w[c * K + k] * g_w[c * K + k];
            nu[k] = s;
        }
        memset(S, 0, (size_t)K * (size_t)K * sizeof(double));

        int n_miss = 0;
        double val = hapla_eval_dual_P(
            C, K, kp, row_off, H_w, g_w, lo, active_c, ridge, nu, 1,
            state, valid, M_cache, u0_cache, d_all, S, res, &n_miss,
            fc, ac, Hmat, A, R, gc, dc, rc, rhs, st_tmp
        );
        double res_max = 0.0;
        for (int k = 0; k < K; ++k) {
            const double ar = fabs(res[k]);
            if (!isfinite(ar)) { res_max = INFINITY; break; }
            if (ar > res_max) res_max = ar;
        }
        if (!isfinite(val)) res_max = INFINITY;

        // Dual Semismooth Newton loop (typically 1-4 iterations)
        for (int it = 0; it < 25; ++it) {
            if (!isfinite(res_max) || res_max <= 1e-11) break;
            double s_scale = 1e-12;
            for (int k = 0; k < K; ++k) {
                if (S[k * K + k] > s_scale) s_scale = S[k * K + k];
            }
            for (int i = 0; i < K; ++i) {
                for (int j = i; j < K; ++j) {
                    const double v = 0.5 * (S[i * K + j] + S[j * K + i]);
                    S_reg[i * K + j] = v;
                    S_reg[j * K + i] = v;
                }
                const double reg = (S[i * K + i] < 1e-14 * s_scale ? 1e-6 : 1e-13) * s_scale;
                S_reg[i * K + i] += reg;
                dnu[i] = res[i];
            }
            if (hapla_chol_upper(K, S_reg, K)) {
                hapla_chol_solve(K, S_reg, K, dnu);
            } else {
                for (int i = 0; i < K; ++i) {
                    for (int j = 0; j < K; ++j) S_reg[i * K + j] = S[i * K + j];
                    const double reg = (S[i * K + i] < 1e-14 * s_scale ? 1e-6 : 1e-13) * s_scale;
                    S_reg[i * K + i] += reg;
                    dnu[i] = res[i];
                }
                if (!hapla_solve_lu(K, S_reg, dnu)) break;
            }
            double slope = 0.0;
            for (int k = 0; k < K; ++k) slope += res[k] * dnu[k];
            if (!(slope > 0.0) || !isfinite(slope)) break;

            // Try full Newton step alpha = 1.0 with cache commit first
            for (int k = 0; k < K; ++k) nu_try[k] = nu[k] + dnu[k];
            int miss1 = 0;
            double val_try = hapla_eval_dual_P(
                C, K, kp, row_off, H_w, g_w, lo, active_c, ridge, nu_try, 1,
                state, valid, M_cache, u0_cache, d_all, S, res_try, &miss1,
                fc, ac, Hmat, A, R, gc, dc, rc, rhs, st_tmp
            );
            double rmax_try = 0.0;
            for (int k = 0; k < K; ++k) {
                const double ar = fabs(res_try[k]);
                if (!isfinite(ar)) { rmax_try = INFINITY; break; }
                if (ar > rmax_try) rmax_try = ar;
            }
            if (isfinite(val_try) && isfinite(rmax_try)
                    && (val_try >= val + 1e-4 * slope - 1e-13 * fabs(val)
                        || rmax_try < 0.5 * res_max)) {
                for (int k = 0; k < K; ++k) { nu[k] = nu_try[k]; res[k] = res_try[k]; }
                val = val_try;
                res_max = rmax_try;
                if (miss1 == 0 && res_max <= 1e-10) break;
                continue;
            }
            // Armijo backtracking on concave dual Psi(nu)
            double alpha = 0.5;
            int accepted = 0;
            while (alpha >= 1e-6) {
                for (int k = 0; k < K; ++k) nu_try[k] = nu[k] + alpha * dnu[k];
                int miss_t = 0;
                val_try = hapla_eval_dual_P(
                    C, K, kp, row_off, H_w, g_w, lo, active_c, ridge, nu_try, 0,
                    state, valid, M_cache, u0_cache, d_all, S, res_try, &miss_t,
                    fc, ac, Hmat, A, R, gc, dc, rc, rhs, st_tmp
                );
                rmax_try = 0.0;
                for (int k = 0; k < K; ++k) {
                    const double ar = fabs(res_try[k]);
                    if (!isfinite(ar)) { rmax_try = INFINITY; break; }
                    if (ar > rmax_try) rmax_try = ar;
                }
                if (isfinite(val_try) && isfinite(rmax_try)
                        && (val_try >= val + 1e-4 * alpha * slope - 1e-13 * fabs(val)
                            || rmax_try < 0.5 * res_max)) {
                    for (int k = 0; k < K; ++k) nu[k] = nu_try[k];
                    val = hapla_eval_dual_P(
                        C, K, kp, row_off, H_w, g_w, lo, active_c, ridge, nu, 1,
                        state, valid, M_cache, u0_cache, d_all, S, res, &miss_t,
                        fc, ac, Hmat, A, R, gc, dc, rc, rhs, st_tmp
                    );
                    res_max = 0.0;
                    for (int k = 0; k < K; ++k) {
                        const double ar = fabs(res[k]);
                        if (!isfinite(ar)) { res_max = INFINITY; break; }
                        if (ar > res_max) res_max = ar;
                    }
                    if (!isfinite(val)) res_max = INFINITY;
                    accepted = 1;
                    break;
                }
                alpha *= 0.5;
            }
            if (!accepted) {
                int miss_r = 0;
                hapla_eval_dual_P(
                    C, K, kp, row_off, H_w, g_w, lo, active_c, ridge, nu, 0,
                    state, valid, M_cache, u0_cache, d_all, S, res_try, &miss_r,
                    fc, ac, Hmat, A, R, gc, dc, rc, rhs, st_tmp
                );
                break;
            }
        }

        // Bulletproof Gauss-Seidel diagonal-simplex fallback if Dual Newton did not converge
        int finite_ok = isfinite(res_max) && res_max <= 1e-7;
        if (finite_ok) {
            for (int j = 0; j < C * K; ++j) {
                if (!isfinite(d_all[j])) { finite_ok = 0; break; }
            }
        }
        if (!finite_ok) {
            memset(d_all, 0, (size_t)C * (size_t)K * sizeof(double));
            for (int sweep = 0; sweep < 100; ++sweep) {
                double max_chg = 0.0;
                for (int k = 0; k < K; ++k) {
                    for (int c = 0; c < C; ++c) {
                        gs_lo[c] = lo[c * K + k];
                        if (!active_c[c]) {
                            gs_a[c] = 1.0;
                            gs_g[c] = 0.0;
                            continue;
                        }
                        const double *Hc = H_w + (ptrdiff_t)c * kp;
                        const double *dc_row = d_all + (ptrdiff_t)c * K;
                        const double hkk = Hc[row_off[k] + k];
                        double rhs_ck = g_w[c * K + k];
                        for (int l = 0; l < K; ++l) {
                            if (l == k) continue;
                            const int r0 = k < l ? k : l, c0 = k < l ? l : k;
                            rhs_ck -= Hc[row_off[r0] + c0] * dc_row[l];
                        }
                        gs_a[c] = hkk;
                        gs_g[c] = rhs_ck;
                    }
                    hapla_solve_diag_simplex(C, gs_a, gs_g, gs_lo, active_c, gs_d, proj_act);
                    for (int c = 0; c < C; ++c) {
                        const double chg = fabs(gs_d[c] - d_all[c * K + k]);
                        if (chg > max_chg) max_chg = chg;
                        d_all[c * K + k] = gs_d[c];
                    }
                }
                if (max_chg < 1e-11) break;
            }
        }

        // Apply step and enforce exact floor-shifted simplex feasibility per ancestry column
        for (int j = 0; j < C * K; ++j) out[j] = P_w[j] + d_all[j];
        for (int k = 0; k < K; ++k) hapla_project_simplex(out + k, C, K, PRO_LO, proj_act);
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
        if (!(tr > 0.0)) {
            if (out != q) memcpy(out, q, (size_t)K * sizeof(double));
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
                if (hapla_chol_upper(nf, A, nf)) {
                    hapla_chol_solve(nf, A, nf, b);
                    for (int a = 0; a < nf; ++a) v[a] = 1.0;
                    hapla_chol_solve(nf, A, nf, v);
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
                double s = -g[i] + ridge * d[i];
                for (int k = 0; k < K; ++k) s += H[i * K + k] * d[k];
                r[i] = s;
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

    // Specialized compile-time inner loops for SQP P accumulation (K = 2..8 + generic)
    #define HAPLA_DEFINE_ACC_P(SFX, KVAL, KPVAL)                                     \
    static inline double hapla_acc_P_##SFX(                                          \
            const uint8_t *__restrict z, const double *__restrict p,                 \
            const double *__restrict Q, const double *__restrict q_out,              \
            double *__restrict g_w, double *__restrict H_w, int *__restrict obs_c,   \
            ptrdiff_t N, int K, int kp, int missing) {                               \
        const int KK = (KVAL) > 0 ? (KVAL) : K;                                      \
        const int KP = (KPVAL) > 0 ? (KPVAL) : kp;                                   \
        hapla_log_acc acc;                                                           \
        hapla_log_init(&acc);                                                        \
        if (!missing) {                                                              \
            for (ptrdiff_t i = 0; i < N; ++i) {                                      \
                const uint8_t c0 = z[2 * i], c1 = z[2 * i + 1];                      \
                const double *qi = Q + i * KK;                                       \
                const double *qo = q_out + i * KP;                                   \
                if (c0 == c1) {                                                      \
                    const double *p0 = p + (ptrdiff_t)c0 * KK;                       \
                    double h = 0.0;                                                  \
                    for (int k = 0; k < KK; ++k) h += p0[k] * qi[k];                 \
                    hapla_log_mul2(&acc, h, h);                                      \
                    const double r = 1.0 / h;                                        \
                    const double a = 2.0 * r, b = fmin(a * r, 1e200);                \
                    obs_c[c0] += 2;                                                  \
                    hapla_axpy1_f64(g_w + (ptrdiff_t)c0 * KK, qi, a, KK);            \
                    hapla_axpy1_f64(H_w + (ptrdiff_t)c0 * KP, qo, b, KP);            \
                } else {                                                             \
                    const double *p0 = p + (ptrdiff_t)c0 * KK;                       \
                    const double *p1 = p + (ptrdiff_t)c1 * KK;                       \
                    double h0 = 0.0, h1 = 0.0;                                       \
                    for (int k = 0; k < KK; ++k) {                                   \
                        h0 += p0[k] * qi[k];                                         \
                        h1 += p1[k] * qi[k];                                         \
                    }                                                                \
                    hapla_log_mul2(&acc, h0, h1);                                    \
                    double r0, r1;                                                   \
                    hapla_inv2(h0, h1, &r0, &r1);                                    \
                    const double b0 = fmin(r0 * r0, 1e200);                          \
                    const double b1 = fmin(r1 * r1, 1e200);                          \
                    obs_c[c0] += 1;                                                  \
                    obs_c[c1] += 1;                                                  \
                    hapla_axpy2_f64(                                                 \
                        g_w + (ptrdiff_t)c0 * KK, g_w + (ptrdiff_t)c1 * KK,          \
                        qi, r0, r1, KK);                                             \
                    hapla_axpy2_f64(                                                 \
                        H_w + (ptrdiff_t)c0 * KP, H_w + (ptrdiff_t)c1 * KP,          \
                        qo, b0, b1, KP);                                             \
                }                                                                    \
            }                                                                        \
        } else {                                                                     \
            for (ptrdiff_t i = 0; i < N; ++i) {                                      \
                const uint8_t c0 = z[2 * i], c1 = z[2 * i + 1];                      \
                const double *qi = Q + i * KK;                                       \
                const double *qo = q_out + i * KP;                                   \
                if (c0 != 255 && c1 != 255) {                                        \
                    if (c0 == c1) {                                                  \
                        const double *p0 = p + (ptrdiff_t)c0 * KK;                   \
                        double h = 0.0;                                              \
                        for (int k = 0; k < KK; ++k) h += p0[k] * qi[k];             \
                        hapla_log_mul2(&acc, h, h);                                  \
                        const double r = 1.0 / h;                                    \
                        const double a = 2.0 * r, b = fmin(a * r, 1e200);            \
                        obs_c[c0] += 2;                                              \
                        hapla_axpy1_f64(g_w + (ptrdiff_t)c0 * KK, qi, a, KK);        \
                        hapla_axpy1_f64(H_w + (ptrdiff_t)c0 * KP, qo, b, KP);        \
                    } else {                                                         \
                        const double *p0 = p + (ptrdiff_t)c0 * KK;                   \
                        const double *p1 = p + (ptrdiff_t)c1 * KK;                   \
                        double h0 = 0.0, h1 = 0.0;                                   \
                        for (int k = 0; k < KK; ++k) {                               \
                            h0 += p0[k] * qi[k];                                     \
                            h1 += p1[k] * qi[k];                                     \
                        }                                                            \
                        hapla_log_mul2(&acc, h0, h1);                                \
                        double r0, r1;                                               \
                        hapla_inv2(h0, h1, &r0, &r1);                                \
                        const double b0 = fmin(r0 * r0, 1e200);                      \
                        const double b1 = fmin(r1 * r1, 1e200);                      \
                        obs_c[c0] += 1;                                              \
                        obs_c[c1] += 1;                                              \
                        hapla_axpy2_f64(                                             \
                            g_w + (ptrdiff_t)c0 * KK, g_w + (ptrdiff_t)c1 * KK,      \
                            qi, r0, r1, KK);                                         \
                        hapla_axpy2_f64(                                             \
                            H_w + (ptrdiff_t)c0 * KP, H_w + (ptrdiff_t)c1 * KP,      \
                            qo, b0, b1, KP);                                         \
                    }                                                                \
                } else if (c0 != 255 || c1 != 255) {                                 \
                    const uint8_t cc = (c0 != 255) ? c0 : c1;                        \
                    const double *pc = p + (ptrdiff_t)cc * KK;                       \
                    double h = 0.0;                                                  \
                    for (int k = 0; k < KK; ++k) h += pc[k] * qi[k];                 \
                    hapla_log_mul1(&acc, h);                                         \
                    const double r = 1.0 / h, b = fmin(r * r, 1e200);                \
                    obs_c[cc] += 1;                                                  \
                    hapla_axpy1_f64(g_w + (ptrdiff_t)cc * KK, qi, r, KK);            \
                    hapla_axpy1_f64(H_w + (ptrdiff_t)cc * KP, qo, b, KP);            \
                }                                                                    \
            }                                                                        \
        }                                                                            \
        return hapla_log_finish(&acc);                                               \
    }

    HAPLA_DEFINE_ACC_P(2, 2, 3)
    HAPLA_DEFINE_ACC_P(3, 3, 6)
    HAPLA_DEFINE_ACC_P(4, 4, 10)
    HAPLA_DEFINE_ACC_P(5, 5, 15)
    HAPLA_DEFINE_ACC_P(6, 6, 21)
    HAPLA_DEFINE_ACC_P(7, 7, 28)
    HAPLA_DEFINE_ACC_P(gen, 0, 0)
    #undef HAPLA_DEFINE_ACC_P

    static inline double hapla_acc_P(
            const uint8_t *z, const double *p, const double *Q, const double *q_out,
            double *g_w, double *H_w, int *obs_c, ptrdiff_t N, int K, int kp, int missing) {
        switch (K) {
            case 2: return hapla_acc_P_2(z, p, Q, q_out, g_w, H_w, obs_c, N, 2, 3, missing);
            case 3: return hapla_acc_P_3(z, p, Q, q_out, g_w, H_w, obs_c, N, 3, 6, missing);
            case 4: return hapla_acc_P_4(z, p, Q, q_out, g_w, H_w, obs_c, N, 4, 10, missing);
            case 5: return hapla_acc_P_5(z, p, Q, q_out, g_w, H_w, obs_c, N, 5, 15, missing);
            case 6: return hapla_acc_P_6(z, p, Q, q_out, g_w, H_w, obs_c, N, 6, 21, missing);
            case 7: return hapla_acc_P_7(z, p, Q, q_out, g_w, H_w, obs_c, N, 7, 28, missing);
            default: return hapla_acc_P_gen(z, p, Q, q_out, g_w, H_w, obs_c, N, K, kp, missing);
        }
    }

    // Float32 Hessian accumulation for K >= 8 (specialized K=8,10,12,16 + generic)
    #define HAPLA_DEFINE_ACC_P_F32(SFX, KVAL, KPVAL)                                 \
    static inline double hapla_acc_P_f32_##SFX(                                      \
            const uint8_t *__restrict z, const double *__restrict p,                 \
            const double *__restrict Q, const float *__restrict q_out,               \
            double *__restrict g_w, double *__restrict H_w, float *__restrict H_f,   \
            int *__restrict obs_c, ptrdiff_t N, int C, int K, int kp, int missing) { \
        const int KK = (KVAL) > 0 ? (KVAL) : K;                                      \
        const int KP = (KPVAL) > 0 ? (KPVAL) : kp;                                   \
        const ptrdiff_t ck = (ptrdiff_t)C * KP;                                      \
        hapla_log_acc acc;                                                           \
        hapla_log_init(&acc);                                                        \
        for (ptrdiff_t i0 = 0; i0 < N; i0 += 1024) {                                 \
            const ptrdiff_t i1 = i0 + 1024 < N ? i0 + 1024 : N;                      \
            memset(H_f, 0, (size_t)ck * sizeof(float));                              \
            if (!missing) {                                                          \
                for (ptrdiff_t i = i0; i < i1; ++i) {                                \
                    const uint8_t c0 = z[2 * i], c1 = z[2 * i + 1];                  \
                    const double *qi = Q + i * KK;                                   \
                    const float *qo = q_out + i * KP;                                \
                    if (c0 == c1) {                                                  \
                        const double *p0 = p + (ptrdiff_t)c0 * KK;                   \
                        double h = 0.0;                                              \
                        HAPLA_OMP_SIMD(omp simd reduction(+:h))                      \
                        for (int k = 0; k < KK; ++k) h += p0[k] * qi[k];             \
                        hapla_log_mul2(&acc, h, h);                                  \
                        const double r = 1.0 / h, a = 2.0 * r;                       \
                        const float b = (float)fmin(a * r, 1e28);                    \
                        obs_c[c0] += 2;                                              \
                        hapla_axpy1_f64(g_w + (ptrdiff_t)c0 * KK, qi, a, KK);        \
                        hapla_axpy1_f32(H_f + (ptrdiff_t)c0 * KP, qo, b, KP);        \
                    } else {                                                         \
                        const double *p0 = p + (ptrdiff_t)c0 * KK;                   \
                        const double *p1 = p + (ptrdiff_t)c1 * KK;                   \
                        double h0 = 0.0, h1 = 0.0;                                   \
                        HAPLA_OMP_SIMD(omp simd reduction(+:h0,h1))                  \
                        for (int k = 0; k < KK; ++k) {                               \
                            h0 += p0[k] * qi[k];                                     \
                            h1 += p1[k] * qi[k];                                     \
                        }                                                            \
                        hapla_log_mul2(&acc, h0, h1);                                \
                        double r0, r1;                                               \
                        hapla_inv2(h0, h1, &r0, &r1);                                \
                        const float b0 = (float)fmin(r0 * r0, 1e28);                 \
                        const float b1 = (float)fmin(r1 * r1, 1e28);                 \
                        obs_c[c0] += 1;                                              \
                        obs_c[c1] += 1;                                              \
                        hapla_axpy2_f64(                                             \
                            g_w + (ptrdiff_t)c0 * KK, g_w + (ptrdiff_t)c1 * KK,      \
                            qi, r0, r1, KK);                                         \
                        hapla_axpy2_f32(                                             \
                            H_f + (ptrdiff_t)c0 * KP, H_f + (ptrdiff_t)c1 * KP,      \
                            qo, b0, b1, KP);                                         \
                    }                                                                \
                }                                                                    \
            } else {                                                                 \
                for (ptrdiff_t i = i0; i < i1; ++i) {                                \
                    const uint8_t c0 = z[2 * i], c1 = z[2 * i + 1];                  \
                    const double *qi = Q + i * KK;                                   \
                    const float *qo = q_out + i * KP;                                \
                    if (c0 != 255 && c1 != 255) {                                    \
                        if (c0 == c1) {                                              \
                            const double *p0 = p + (ptrdiff_t)c0 * KK;               \
                            double h = 0.0;                                          \
                            HAPLA_OMP_SIMD(omp simd reduction(+:h))                  \
                            for (int k = 0; k < KK; ++k) h += p0[k] * qi[k];         \
                            hapla_log_mul2(&acc, h, h);                              \
                            const double r = 1.0 / h, a = 2.0 * r;                   \
                            const float b = (float)fmin(a * r, 1e28);                \
                            obs_c[c0] += 2;                                          \
                            hapla_axpy1_f64(g_w + (ptrdiff_t)c0 * KK, qi, a, KK);    \
                            hapla_axpy1_f32(H_f + (ptrdiff_t)c0 * KP, qo, b, KP);    \
                        } else {                                                     \
                            const double *p0 = p + (ptrdiff_t)c0 * KK;               \
                            const double *p1 = p + (ptrdiff_t)c1 * KK;               \
                            double h0 = 0.0, h1 = 0.0;                               \
                            HAPLA_OMP_SIMD(omp simd reduction(+:h0,h1))              \
                            for (int k = 0; k < KK; ++k) {                           \
                                h0 += p0[k] * qi[k];                                 \
                                h1 += p1[k] * qi[k];                                 \
                            }                                                        \
                            hapla_log_mul2(&acc, h0, h1);                            \
                            double r0, r1;                                           \
                            hapla_inv2(h0, h1, &r0, &r1);                            \
                            const float b0 = (float)fmin(r0 * r0, 1e28);             \
                            const float b1 = (float)fmin(r1 * r1, 1e28);             \
                            obs_c[c0] += 1;                                          \
                            obs_c[c1] += 1;                                          \
                            hapla_axpy2_f64(                                         \
                                g_w + (ptrdiff_t)c0 * KK, g_w + (ptrdiff_t)c1 * KK,  \
                                qi, r0, r1, KK);                                     \
                            hapla_axpy2_f32(                                         \
                                H_f + (ptrdiff_t)c0 * KP, H_f + (ptrdiff_t)c1 * KP,  \
                                qo, b0, b1, KP);                                     \
                        }                                                            \
                    } else if (c0 != 255 || c1 != 255) {                             \
                        const uint8_t cc = (c0 != 255) ? c0 : c1;                    \
                        const double *pc = p + (ptrdiff_t)cc * KK;                   \
                        double h = 0.0;                                              \
                        HAPLA_OMP_SIMD(omp simd reduction(+:h))                      \
                        for (int k = 0; k < KK; ++k) h += pc[k] * qi[k];             \
                        hapla_log_mul1(&acc, h);                                     \
                        const double r = 1.0 / h;                                    \
                        const float b = (float)fmin(r * r, 1e28);                    \
                        obs_c[cc] += 1;                                              \
                        hapla_axpy1_f64(g_w + (ptrdiff_t)cc * KK, qi, r, KK);        \
                        hapla_axpy1_f32(H_f + (ptrdiff_t)cc * KP, qo, b, KP);        \
                    }                                                                \
                }                                                                    \
            }                                                                        \
            HAPLA_OMP_SIMD(omp simd)                                                 \
            for (ptrdiff_t t = 0; t < ck; ++t) H_w[t] += (double)H_f[t];             \
        }                                                                            \
        return hapla_log_finish(&acc);                                               \
    }

    HAPLA_DEFINE_ACC_P_F32(8, 8, 36)
    HAPLA_DEFINE_ACC_P_F32(10, 10, 55)
    HAPLA_DEFINE_ACC_P_F32(12, 12, 78)
    HAPLA_DEFINE_ACC_P_F32(16, 16, 136)
    HAPLA_DEFINE_ACC_P_F32(gen, 0, 0)
    #undef HAPLA_DEFINE_ACC_P_F32

    static inline double hapla_acc_P_f32(
            const uint8_t *z, const double *p, const double *Q, const float *q_out,
            double *g_w, double *H_w, float *H_f, int *obs_c,
            ptrdiff_t N, int C, int K, int kp, int missing) {
        switch (K) {
            case 8:
                return hapla_acc_P_f32_8(
                    z, p, Q, q_out, g_w, H_w, H_f, obs_c, N, C, 8, 36, missing);
            case 10:
                return hapla_acc_P_f32_10(
                    z, p, Q, q_out, g_w, H_w, H_f, obs_c, N, C, 10, 55, missing);
            case 12:
                return hapla_acc_P_f32_12(
                    z, p, Q, q_out, g_w, H_w, H_f, obs_c, N, C, 12, 78, missing);
            case 16:
                return hapla_acc_P_f32_16(
                    z, p, Q, q_out, g_w, H_w, H_f, obs_c, N, C, 16, 136, missing);
            default:
                return hapla_acc_P_f32_gen(
                    z, p, Q, q_out, g_w, H_w, H_f, obs_c, N, C, K, kp, missing);
        }
    }

    // Subnormal-safe single-cluster Q gradient/Hessian fallback when h < 1e-300
    static inline void hapla_acc_Q_slow_f64(
            double *__restrict gi, double *__restrict hi,
            const double *__restrict p0, const double *__restrict po0,
            double sc0, double h, double mult, int KK, int KP) {
        if (!(h > 0.0)) return;
        for (int k = 0; k < KK; ++k) {
            if (p0[k] != 0.0) gi[k] += mult * (p0[k] / h);
        }
        const double rs = sc0 / h;
        const double b = fmin(mult * rs * rs, 1e200);
        hapla_axpy1_f64(hi, po0, b, KP);
    }

    static inline void hapla_acc_Q_slow_f32(
            double *__restrict gi, float *__restrict hi,
            const double *__restrict p0, const float *__restrict po0,
            double sc0, double h, double mult, int KK, int KP) {
        if (!(h > 0.0)) return;
        for (int k = 0; k < KK; ++k) {
            if (p0[k] != 0.0) gi[k] += mult * (p0[k] / h);
        }
        const double rs = sc0 / h;
        const float b = (float)fmin(mult * rs * rs, 1e28);
        hapla_axpy1_f32(hi, po0, b, KP);
    }

    // Specialized compile-time inner loops for SQP Q accumulation over one window & sample block
    #define HAPLA_DEFINE_ACC_Q(SFX, KVAL, KPVAL)                                     \
    static inline void hapla_acc_Q_##SFX(                                            \
            const uint8_t *__restrict z, const double *__restrict p,                 \
            const double *__restrict p_out, const double *__restrict p_sc,           \
            const double *__restrict Q, double *__restrict gq,                       \
            double *__restrict hq, const uint8_t *__restrict y,                      \
            double *__restrict s_ll, hapla_log_acc *__restrict acc_blk,              \
            ptrdiff_t i0, ptrdiff_t i1, int K, int kp, int missing,                  \
            double wt, int score) {                                                  \
        const int KK = (KVAL) > 0 ? (KVAL) : K;                                      \
        const int KP = (KPVAL) > 0 ? (KPVAL) : kp;                                   \
        if (!missing && y == NULL && !score) {                                       \
            for (ptrdiff_t i = i0; i < i1; ++i) {                                    \
                const uint8_t c0 = z[2 * i], c1 = z[2 * i + 1];                      \
                const double *qi = Q + i * KK;                                       \
                double *gi = gq + i * KK;                                            \
                double *hi = hq + i * KP;                                            \
                if (c0 == c1) {                                                      \
                    const double *p0 = p + (ptrdiff_t)c0 * KK;                       \
                    const double *po0 = p_out + (ptrdiff_t)c0 * KP;                  \
                    double h = 0.0;                                                  \
                    for (int k = 0; k < KK; ++k) h += p0[k] * qi[k];                 \
                    if (h >= 1e-300) {                                               \
                        const double r = 1.0 / h, rs = p_sc[c0] * r;                 \
                        const double a = 2.0 * wt * r;                               \
                        const double b = fmin(2.0 * wt * rs * rs, 1e200);            \
                        hapla_axpy1_f64(gi, p0, a, KK);                              \
                        hapla_axpy1_f64(hi, po0, b, KP);                             \
                    } else {                                                         \
                        hapla_acc_Q_slow_f64(                                        \
                            gi, hi, p0, po0, p_sc[c0], h, 2.0 * wt, KK, KP);         \
                    }                                                                \
                } else {                                                             \
                    const double *p0 = p + (ptrdiff_t)c0 * KK;                       \
                    const double *p1 = p + (ptrdiff_t)c1 * KK;                       \
                    const double *po0 = p_out + (ptrdiff_t)c0 * KP;                  \
                    const double *po1 = p_out + (ptrdiff_t)c1 * KP;                  \
                    double h0 = 0.0, h1 = 0.0;                                       \
                    for (int k = 0; k < KK; ++k) {                                   \
                        h0 += p0[k] * qi[k];                                         \
                        h1 += p1[k] * qi[k];                                         \
                    }                                                                \
                    if (h0 >= 1e-300 && h1 >= 1e-300) {                              \
                        double r0, r1;                                               \
                        hapla_inv2(h0, h1, &r0, &r1);                                \
                        const double a0 = wt * r0, a1 = wt * r1;                     \
                        const double rs0 = p_sc[c0] * r0, rs1 = p_sc[c1] * r1;       \
                        const double b0 = fmin(wt * rs0 * rs0, 1e200);               \
                        const double b1 = fmin(wt * rs1 * rs1, 1e200);               \
                        hapla_axpy2_q_f64(gi, p0, p1, a0, a1, KK);                   \
                        hapla_axpy2_q_f64(hi, po0, po1, b0, b1, KP);                 \
                    } else {                                                         \
                        hapla_acc_Q_slow_f64(gi, hi, p0, po0, p_sc[c0], h0, wt, KK, KP); \
                        hapla_acc_Q_slow_f64(gi, hi, p1, po1, p_sc[c1], h1, wt, KK, KP); \
                    }                                                                \
                }                                                                    \
            }                                                                        \
            return;                                                                  \
        }                                                                            \
        for (ptrdiff_t i = i0; i < i1; ++i) {                                        \
            const int fixed = (y != NULL && y[i] > 0);                               \
            if (fixed && !score) continue;                                           \
            const uint8_t c0 = z[2 * i], c1 = z[2 * i + 1];                          \
            const int o0 = (!missing || c0 != 255);                                  \
            const int o1 = (!missing || c1 != 255);                                  \
            if (!o0 && !o1) continue;                                                \
            const double *qi = Q + i * KK;                                           \
            double *gi = gq + i * KK;                                                \
            double *hi = hq + i * KP;                                                \
            if (o0 && o1) {                                                          \
                if (c0 == c1) {                                                      \
                    const double *p0 = p + (ptrdiff_t)c0 * KK;                       \
                    double h = 0.0;                                                  \
                    for (int k = 0; k < KK; ++k) h += p0[k] * qi[k];                 \
                    if (score) {                                                     \
                        if (acc_blk != NULL) {                                       \
                            hapla_log_mul2(acc_blk + (i - i0), h, h);                \
                        } else {                                                     \
                            s_ll[i] += 2.0 * wt * log(h);                            \
                        }                                                            \
                    }                                                                \
                    if (!fixed) {                                                    \
                        const double *po0 = p_out + (ptrdiff_t)c0 * KP;              \
                        if (h >= 1e-300) {                                           \
                            const double r = 1.0 / h, rs = p_sc[c0] * r;             \
                            const double a = 2.0 * wt * r;                           \
                            const double b = fmin(2.0 * wt * rs * rs, 1e200);        \
                            hapla_axpy1_f64(gi, p0, a, KK);                          \
                            hapla_axpy1_f64(hi, po0, b, KP);                         \
                        } else {                                                     \
                            hapla_acc_Q_slow_f64(                                    \
                                gi, hi, p0, po0, p_sc[c0], h, 2.0 * wt, KK, KP);     \
                        }                                                            \
                    }                                                                \
                } else {                                                             \
                    const double *p0 = p + (ptrdiff_t)c0 * KK;                       \
                    const double *p1 = p + (ptrdiff_t)c1 * KK;                       \
                    double h0 = 0.0, h1 = 0.0;                                       \
                    for (int k = 0; k < KK; ++k) {                                   \
                        h0 += p0[k] * qi[k];                                         \
                        h1 += p1[k] * qi[k];                                         \
                    }                                                                \
                    if (score) {                                                     \
                        if (acc_blk != NULL) {                                       \
                            hapla_log_mul2(acc_blk + (i - i0), h0, h1);              \
                        } else {                                                     \
                            const double h01 = h0 * h1;                              \
                            s_ll[i] += wt * (h01 >= 1e-200 ? log(h01) : log(h0) + log(h1)); \
                        }                                                            \
                    }                                                                \
                    if (!fixed) {                                                    \
                        const double *po0 = p_out + (ptrdiff_t)c0 * KP;              \
                        const double *po1 = p_out + (ptrdiff_t)c1 * KP;              \
                        if (h0 >= 1e-300 && h1 >= 1e-300) {                          \
                            double r0, r1;                                           \
                            hapla_inv2(h0, h1, &r0, &r1);                            \
                            const double a0 = wt * r0, a1 = wt * r1;                 \
                            const double rs0 = p_sc[c0] * r0, rs1 = p_sc[c1] * r1;   \
                            const double b0 = fmin(wt * rs0 * rs0, 1e200);           \
                            const double b1 = fmin(wt * rs1 * rs1, 1e200);           \
                            hapla_axpy2_q_f64(gi, p0, p1, a0, a1, KK);               \
                            hapla_axpy2_q_f64(hi, po0, po1, b0, b1, KP);             \
                        } else {                                                     \
                            hapla_acc_Q_slow_f64(                                    \
                                gi, hi, p0, po0, p_sc[c0], h0, wt, KK, KP);          \
                            hapla_acc_Q_slow_f64(                                    \
                                gi, hi, p1, po1, p_sc[c1], h1, wt, KK, KP);          \
                        }                                                            \
                    }                                                                \
                }                                                                    \
            } else {                                                                 \
                const uint8_t c = o0 ? c0 : c1;                                      \
                const double *pc = p + (ptrdiff_t)c * KK;                            \
                double h = 0.0;                                                      \
                for (int k = 0; k < KK; ++k) h += pc[k] * qi[k];                     \
                if (score) {                                                         \
                    if (acc_blk != NULL) {                                           \
                        hapla_log_mul1(acc_blk + (i - i0), h);                       \
                    } else {                                                         \
                        s_ll[i] += wt * log(h);                                      \
                    }                                                                \
                }                                                                    \
                if (!fixed) {                                                        \
                    const double *poc = p_out + (ptrdiff_t)c * KP;                   \
                    if (h >= 1e-300) {                                               \
                        const double r = 1.0 / h, rs = p_sc[c] * r;                  \
                        const double a = wt * r;                                     \
                        const double b = fmin(wt * rs * rs, 1e200);                  \
                        hapla_axpy1_f64(gi, pc, a, KK);                              \
                        hapla_axpy1_f64(hi, poc, b, KP);                             \
                    } else {                                                         \
                        hapla_acc_Q_slow_f64(gi, hi, pc, poc, p_sc[c], h, wt, KK, KP); \
                    }                                                                \
                }                                                                    \
            }                                                                        \
        }                                                                            \
    }

    HAPLA_DEFINE_ACC_Q(2, 2, 3)
    HAPLA_DEFINE_ACC_Q(3, 3, 6)
    HAPLA_DEFINE_ACC_Q(4, 4, 10)
    HAPLA_DEFINE_ACC_Q(5, 5, 15)
    HAPLA_DEFINE_ACC_Q(6, 6, 21)
    HAPLA_DEFINE_ACC_Q(7, 7, 28)
    HAPLA_DEFINE_ACC_Q(gen, 0, 0)
    #undef HAPLA_DEFINE_ACC_Q

    static inline void hapla_acc_Q(
            const uint8_t *z, const double *p, const double *p_out, const double *p_sc,
            const double *Q, double *gq, double *hq, const uint8_t *y, double *s_ll,
            hapla_log_acc *acc_blk, ptrdiff_t i0, ptrdiff_t i1, int K, int kp,
            int missing, double wt, int score) {
        switch (K) {
            case 2:
                hapla_acc_Q_2(
                    z, p, p_out, p_sc, Q, gq, hq, y, s_ll, acc_blk,
                    i0, i1, 2, 3, missing, wt, score);
                break;
            case 3:
                hapla_acc_Q_3(
                    z, p, p_out, p_sc, Q, gq, hq, y, s_ll, acc_blk,
                    i0, i1, 3, 6, missing, wt, score);
                break;
            case 4:
                hapla_acc_Q_4(
                    z, p, p_out, p_sc, Q, gq, hq, y, s_ll, acc_blk,
                    i0, i1, 4, 10, missing, wt, score);
                break;
            case 5:
                hapla_acc_Q_5(
                    z, p, p_out, p_sc, Q, gq, hq, y, s_ll, acc_blk,
                    i0, i1, 5, 15, missing, wt, score);
                break;
            case 6:
                hapla_acc_Q_6(
                    z, p, p_out, p_sc, Q, gq, hq, y, s_ll, acc_blk,
                    i0, i1, 6, 21, missing, wt, score);
                break;
            case 7:
                hapla_acc_Q_7(
                    z, p, p_out, p_sc, Q, gq, hq, y, s_ll, acc_blk,
                    i0, i1, 7, 28, missing, wt, score);
                break;
            default:
                hapla_acc_Q_gen(
                    z, p, p_out, p_sc, Q, gq, hq, y, s_ll, acc_blk,
                    i0, i1, K, kp, missing, wt, score);
                break;
        }
    }

    // Float32 L1-resident block Hessian accumulation for SQP Q (K >= 8; specialized K=8,10,12,16)
    #define HAPLA_DEFINE_ACC_Q_F32(SFX, KVAL, KPVAL)                                 \
    static inline void hapla_acc_Q_f32_##SFX(                                        \
            const uint8_t *__restrict z, const double *__restrict p,                 \
            const float *__restrict p_out, const double *__restrict p_sc,            \
            const double *__restrict Q, double *__restrict gq,                       \
            float *__restrict hq_blk, const uint8_t *__restrict y,                   \
            double *__restrict s_ll, hapla_log_acc *__restrict acc_blk,              \
            ptrdiff_t i0, ptrdiff_t i1, int K, int kp, int missing,                  \
            double wt, int score) {                                                  \
        const int KK = (KVAL) > 0 ? (KVAL) : K;                                      \
        const int KP = (KPVAL) > 0 ? (KPVAL) : kp;                                   \
        if (!missing && y == NULL && !score) {                                       \
            for (ptrdiff_t i = i0; i < i1; ++i) {                                    \
                const uint8_t c0 = z[2 * i], c1 = z[2 * i + 1];                      \
                const double *qi = Q + i * KK;                                       \
                double *gi = gq + i * KK;                                            \
                float *hi = hq_blk + (i - i0) * KP;                                  \
                if (c0 == c1) {                                                      \
                    const double *p0 = p + (ptrdiff_t)c0 * KK;                       \
                    const float *po0 = p_out + (ptrdiff_t)c0 * KP;                   \
                    double h = 0.0;                                                  \
                    HAPLA_OMP_SIMD(omp simd reduction(+:h))                          \
                    for (int k = 0; k < KK; ++k) h += p0[k] * qi[k];                 \
                    if (h >= 1e-300) {                                               \
                        const double r = 1.0 / h, rs = p_sc[c0] * r;                 \
                        const double a = 2.0 * wt * r;                               \
                        const float b = (float)fmin(2.0 * wt * rs * rs, 1e28);       \
                        hapla_axpy1_f64(gi, p0, a, KK);                              \
                        hapla_axpy1_f32(hi, po0, b, KP);                             \
                    } else {                                                         \
                        hapla_acc_Q_slow_f32(                                        \
                            gi, hi, p0, po0, p_sc[c0], h, 2.0 * wt, KK, KP);         \
                    }                                                                \
                } else {                                                             \
                    const double *p0 = p + (ptrdiff_t)c0 * KK;                       \
                    const double *p1 = p + (ptrdiff_t)c1 * KK;                       \
                    const float *po0 = p_out + (ptrdiff_t)c0 * KP;                   \
                    const float *po1 = p_out + (ptrdiff_t)c1 * KP;                   \
                    double h0 = 0.0, h1 = 0.0;                                       \
                    HAPLA_OMP_SIMD(omp simd reduction(+:h0,h1))                      \
                    for (int k = 0; k < KK; ++k) {                                   \
                        h0 += p0[k] * qi[k];                                         \
                        h1 += p1[k] * qi[k];                                         \
                    }                                                                \
                    if (h0 >= 1e-300 && h1 >= 1e-300) {                              \
                        double r0, r1;                                               \
                        hapla_inv2(h0, h1, &r0, &r1);                                \
                        const double a0 = wt * r0, a1 = wt * r1;                     \
                        const double rs0 = p_sc[c0] * r0, rs1 = p_sc[c1] * r1;       \
                        const float b0 = (float)fmin(wt * rs0 * rs0, 1e28);          \
                        const float b1 = (float)fmin(wt * rs1 * rs1, 1e28);          \
                        hapla_axpy2_q_f64(gi, p0, p1, a0, a1, KK);                   \
                        hapla_axpy2_q_f32(hi, po0, po1, b0, b1, KP);                 \
                    } else {                                                         \
                        hapla_acc_Q_slow_f32(gi, hi, p0, po0, p_sc[c0], h0, wt, KK, KP); \
                        hapla_acc_Q_slow_f32(gi, hi, p1, po1, p_sc[c1], h1, wt, KK, KP); \
                    }                                                                \
                }                                                                    \
            }                                                                        \
            return;                                                                  \
        }                                                                            \
        for (ptrdiff_t i = i0; i < i1; ++i) {                                        \
            const int fixed = (y != NULL && y[i] > 0);                               \
            if (fixed && !score) continue;                                           \
            const uint8_t c0 = z[2 * i], c1 = z[2 * i + 1];                          \
            const int o0 = (!missing || c0 != 255);                                  \
            const int o1 = (!missing || c1 != 255);                                  \
            if (!o0 && !o1) continue;                                                \
            const double *qi = Q + i * KK;                                           \
            double *gi = gq + i * KK;                                                \
            float *hi = hq_blk + (i - i0) * KP;                                      \
            if (o0 && o1) {                                                          \
                if (c0 == c1) {                                                      \
                    const double *p0 = p + (ptrdiff_t)c0 * KK;                       \
                    double h = 0.0;                                                  \
                    HAPLA_OMP_SIMD(omp simd reduction(+:h))                          \
                    for (int k = 0; k < KK; ++k) h += p0[k] * qi[k];                 \
                    if (score) {                                                     \
                        if (acc_blk != NULL) {                                       \
                            hapla_log_mul2(acc_blk + (i - i0), h, h);                \
                        } else {                                                     \
                            s_ll[i] += 2.0 * wt * log(h);                            \
                        }                                                            \
                    }                                                                \
                    if (!fixed) {                                                    \
                        const float *po0 = p_out + (ptrdiff_t)c0 * KP;               \
                        if (h >= 1e-300) {                                           \
                            const double r = 1.0 / h, rs = p_sc[c0] * r;             \
                            const double a = 2.0 * wt * r;                           \
                            const float b = (float)fmin(2.0 * wt * rs * rs, 1e28);   \
                            hapla_axpy1_f64(gi, p0, a, KK);                          \
                            hapla_axpy1_f32(hi, po0, b, KP);                         \
                        } else {                                                     \
                            hapla_acc_Q_slow_f32(                                    \
                                gi, hi, p0, po0, p_sc[c0], h, 2.0 * wt, KK, KP);     \
                        }                                                            \
                    }                                                                \
                } else {                                                             \
                    const double *p0 = p + (ptrdiff_t)c0 * KK;                       \
                    const double *p1 = p + (ptrdiff_t)c1 * KK;                       \
                    double h0 = 0.0, h1 = 0.0;                                       \
                    HAPLA_OMP_SIMD(omp simd reduction(+:h0,h1))                      \
                    for (int k = 0; k < KK; ++k) {                                   \
                        h0 += p0[k] * qi[k];                                         \
                        h1 += p1[k] * qi[k];                                         \
                    }                                                                \
                    if (score) {                                                     \
                        if (acc_blk != NULL) {                                       \
                            hapla_log_mul2(acc_blk + (i - i0), h0, h1);              \
                        } else {                                                     \
                            const double h01 = h0 * h1;                              \
                            s_ll[i] += wt * (h01 >= 1e-200 ? log(h01) : log(h0) + log(h1)); \
                        }                                                            \
                    }                                                                \
                    if (!fixed) {                                                    \
                        const float *po0 = p_out + (ptrdiff_t)c0 * KP;               \
                        const float *po1 = p_out + (ptrdiff_t)c1 * KP;               \
                        if (h0 >= 1e-300 && h1 >= 1e-300) {                          \
                            double r0, r1;                                           \
                            hapla_inv2(h0, h1, &r0, &r1);                            \
                            const double a0 = wt * r0, a1 = wt * r1;                 \
                            const double rs0 = p_sc[c0] * r0, rs1 = p_sc[c1] * r1;   \
                            const float b0 = (float)fmin(wt * rs0 * rs0, 1e28);      \
                            const float b1 = (float)fmin(wt * rs1 * rs1, 1e28);      \
                            hapla_axpy2_q_f64(gi, p0, p1, a0, a1, KK);               \
                            hapla_axpy2_q_f32(hi, po0, po1, b0, b1, KP);             \
                        } else {                                                     \
                            hapla_acc_Q_slow_f32(                                    \
                                gi, hi, p0, po0, p_sc[c0], h0, wt, KK, KP);          \
                            hapla_acc_Q_slow_f32(                                    \
                                gi, hi, p1, po1, p_sc[c1], h1, wt, KK, KP);          \
                        }                                                            \
                    }                                                                \
                }                                                                    \
            } else {                                                                 \
                const uint8_t c = o0 ? c0 : c1;                                      \
                const double *pc = p + (ptrdiff_t)c * KK;                            \
                double h = 0.0;                                                      \
                HAPLA_OMP_SIMD(omp simd reduction(+:h))                              \
                for (int k = 0; k < KK; ++k) h += pc[k] * qi[k];                     \
                if (score) {                                                         \
                    if (acc_blk != NULL) {                                           \
                        hapla_log_mul1(acc_blk + (i - i0), h);                       \
                    } else {                                                         \
                        s_ll[i] += wt * log(h);                                      \
                    }                                                                \
                }                                                                    \
                if (!fixed) {                                                        \
                    const float *poc = p_out + (ptrdiff_t)c * KP;                    \
                    if (h >= 1e-300) {                                               \
                        const double r = 1.0 / h, rs = p_sc[c] * r;                  \
                        const double a = wt * r;                                     \
                        const float b = (float)fmin(wt * rs * rs, 1e28);             \
                        hapla_axpy1_f64(gi, pc, a, KK);                              \
                        hapla_axpy1_f32(hi, poc, b, KP);                             \
                    } else {                                                         \
                        hapla_acc_Q_slow_f32(gi, hi, pc, poc, p_sc[c], h, wt, KK, KP); \
                    }                                                                \
                }                                                                    \
            }                                                                        \
        }                                                                            \
    }

    HAPLA_DEFINE_ACC_Q_F32(8, 8, 36)
    HAPLA_DEFINE_ACC_Q_F32(10, 10, 55)
    HAPLA_DEFINE_ACC_Q_F32(12, 12, 78)
    HAPLA_DEFINE_ACC_Q_F32(16, 16, 136)
    HAPLA_DEFINE_ACC_Q_F32(gen, 0, 0)
    #undef HAPLA_DEFINE_ACC_Q_F32

    static inline void hapla_acc_Q_f32(
            const uint8_t *z, const double *p, const float *p_out, const double *p_sc,
            const double *Q, double *gq, float *hq_blk, const uint8_t *y, double *s_ll,
            hapla_log_acc *acc_blk, ptrdiff_t i0, ptrdiff_t i1, int K, int kp,
            int missing, double wt, int score) {
        switch (K) {
            case 8:
                hapla_acc_Q_f32_8(
                    z, p, p_out, p_sc, Q, gq, hq_blk, y, s_ll, acc_blk,
                    i0, i1, 8, 36, missing, wt, score);
                break;
            case 10:
                hapla_acc_Q_f32_10(
                    z, p, p_out, p_sc, Q, gq, hq_blk, y, s_ll, acc_blk,
                    i0, i1, 10, 55, missing, wt, score);
                break;
            case 12:
                hapla_acc_Q_f32_12(
                    z, p, p_out, p_sc, Q, gq, hq_blk, y, s_ll, acc_blk,
                    i0, i1, 12, 78, missing, wt, score);
                break;
            case 16:
                hapla_acc_Q_f32_16(
                    z, p, p_out, p_sc, Q, gq, hq_blk, y, s_ll, acc_blk,
                    i0, i1, 16, 136, missing, wt, score);
                break;
            default:
                hapla_acc_Q_f32_gen(
                    z, p, p_out, p_sc, Q, gq, hq_blk, y, s_ll, acc_blk,
                    i0, i1, K, kp, missing, wt, score);
                break;
        }
    }
    """
    ctypedef struct hapla_log_acc:
        f64 prod
        int64_t ex
        int cnt
        int bad
    void hapla_log_init(hapla_log_acc*) noexcept nogil
    void hapla_log_mul1(hapla_log_acc*, f64) noexcept nogil
    void hapla_log_mul2(hapla_log_acc*, f64, f64) noexcept nogil
    f64 hapla_log_finish(hapla_log_acc*) noexcept nogil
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
        Py_ssize_t, int, int, int
    ) noexcept nogil
    f64 hapla_acc_P_f32(
        const u8*, const f64*, const f64*, const f32*, f64*, f64*, f32*, int*,
        Py_ssize_t, int, int, int, int
    ) noexcept nogil
    void hapla_solve_P_window(
        int, int, const f64*, f64*, f64*, f64*, const int*, int, f64*, int*, u8*
    ) noexcept nogil
    void hapla_acc_Q(
        const u8*, const f64*, const f64*, const f64*, const f64*, f64*, f64*, const u8*, f64*,
        hapla_log_acc*, Py_ssize_t, Py_ssize_t, int, int, int, f64, int
    ) noexcept nogil
    void hapla_acc_Q_f32(
        const u8*, const f64*, const f32*, const f64*, const f64*, f64*, f32*, const u8*, f64*,
        hapla_log_acc*, Py_ssize_t, Py_ssize_t, int, int, int, f64, int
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


### Estimate individual allele frequency
cdef inline f64 _prob(const f64* p, const f64* q, Py_ssize_t K) noexcept nogil:
    cdef:
        Py_ssize_t k
        f64 h = 0.0
    for k in range(K):
        h += p[k] * q[k]
    return h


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


### Select K=2..16 at compile time without allocating the tag types
ctypedef struct k2:
    f64[2] values

ctypedef struct k3:
    f64[3] values

ctypedef struct k4:
    f64[4] values

ctypedef struct k5:
    f64[5] values

ctypedef struct k6:
    f64[6] values

ctypedef struct k7:
    f64[7] values

ctypedef struct k8:
    f64[8] values

ctypedef struct k9:
    f64[9] values

ctypedef struct k10:
    f64[10] values

ctypedef struct k11:
    f64[11] values

ctypedef struct k12:
    f64[12] values

ctypedef struct k13:
    f64[13] values

ctypedef struct k14:
    f64[14] values

ctypedef struct k15:
    f64[15] values

ctypedef struct k16:
    f64[16] values

ctypedef fused width:
    k2
    k3
    k4
    k5
    k6
    k7
    k8
    k9
    k10
    k11
    k12
    k13
    k14
    k15
    k16
    f64


### Accumulate a diploid sample and reuse the denominator for matching labels
cdef inline void _pair(
    width* mode,
    const f64* p,
    const f64* q,
    f64* pt,
    f64* qt,
    Py_ssize_t r,
    Py_ssize_t s,
    Py_ssize_t K,
    bint first,
    bint second,
    f64 weight,
) noexcept nogil:
    cdef:
        Py_ssize_t k
        f64 h0 = 0.0, h1 = 0.0, a = 0.0, b = 0.0
    if width is not f64:
        K = sizeof(width) // sizeof(f64)
    if first and second and r == s:
        h0 = _prob(&p[r], q, K)
        if h0 >= 1e-300:
            a = 2.0 / h0
            if pt != NULL:
                for k in range(K):
                    pt[r + k] += q[k] * a
                    qt[k] += weight * p[r + k] * a
            else:
                for k in range(K):
                    qt[k] += weight * p[r + k] * a
        elif h0 > 0.0:
            if pt != NULL:
                for k in range(K):
                    if q[k] != 0.0:
                        pt[r + k] += 2.0 * (q[k] / h0)
                    if p[r + k] != 0.0:
                        qt[k] += (2.0 * weight) * (p[r + k] / h0)
            else:
                for k in range(K):
                    if p[r + k] != 0.0:
                        qt[k] += (2.0 * weight) * (p[r + k] / h0)
        return
    if first:
        h0 = _prob(&p[r], q, K)
        if h0 >= 1e-300:
            a = 1.0 / h0
            if pt != NULL:
                for k in range(K):
                    pt[r + k] += q[k] * a
                    qt[k] += weight * p[r + k] * a
            else:
                for k in range(K):
                    qt[k] += weight * p[r + k] * a
        elif h0 > 0.0:
            if pt != NULL:
                for k in range(K):
                    if q[k] != 0.0:
                        pt[r + k] += q[k] / h0
                    if p[r + k] != 0.0:
                        qt[k] += weight * (p[r + k] / h0)
            else:
                for k in range(K):
                    if p[r + k] != 0.0:
                        qt[k] += weight * (p[r + k] / h0)
    if second:
        h1 = _prob(&p[s], q, K)
        if h1 >= 1e-300:
            b = 1.0 / h1
            if pt != NULL:
                for k in range(K):
                    pt[s + k] += q[k] * b
                    qt[k] += weight * p[s + k] * b
            else:
                for k in range(K):
                    qt[k] += weight * p[s + k] * b
        elif h1 > 0.0:
            if pt != NULL:
                for k in range(K):
                    if q[k] != 0.0:
                        pt[s + k] += q[k] / h1
                    if p[s + k] != 0.0:
                        qt[k] += weight * (p[s + k] / h1)
            else:
                for k in range(K):
                    if p[s + k] != 0.0:
                        qt[k] += weight * (p[s + k] / h1)


### Fit one window with reusable counts and no heap allocation
cdef inline void _emWindow(
    width* mode,
    const u8* z,
    bint missing,
    const f64* p,
    f64* out,
    const f64* q,
    f64* pt,
    f64* qt,
    Py_ssize_t N,
    Py_ssize_t C,
    Py_ssize_t K,
    bint first,
    bint last,
    f64 weight,
) noexcept nogil:
    cdef Py_ssize_t i, k, c
    if width is not f64:
        K = sizeof(width) // sizeof(f64)
    if out != NULL and first:
        for c in range(C * K):
            pt[c] = 0.0

    # Keep the original shared pair helper for K=5/6
    if not missing:
        for i in range(N):
            if width is k5 or width is k6:
                _pair[f64](
                    NULL, p, &q[i * K], pt if out != NULL else NULL, &qt[i * K], z[2 * i] * K,
                    z[2 * i + 1] * K, K, True, True, weight,
                )
            else:
                _pair[width](
                    mode, p, &q[i * K], pt if out != NULL else NULL, &qt[i * K], z[2 * i] * K,
                    z[2 * i + 1] * K, K, True, True, weight,
                )
    else:
        for i in range(N):
            if width is k5 or width is k6:
                _pair[f64](
                    NULL, p, &q[i * K], pt if out != NULL else NULL, &qt[i * K], z[2 * i] * K,
                    z[2 * i + 1] * K, K, z[2 * i] != 255, z[2 * i + 1] != 255, weight,
                )
            else:
                _pair[width](
                    mode, p, &q[i * K], pt if out != NULL else NULL, &qt[i * K], z[2 * i] * K,
                    z[2 * i + 1] * K, K, z[2 * i] != 255, z[2 * i + 1] != 255, weight,
                )
    if out != NULL and last:
        for c in range(C * K):
            out[c] = p[c] * pt[c]
        for k in range(K):
            _simplex(&out[k], C, K)


### Dispatch other widths separately to preserve K=5/6 compiler inlining
cdef void _emDispatch(
    const u8* z, bint missing, const f64* p, f64* out, const f64* q,
    f64* pt, f64* qt, Py_ssize_t N, Py_ssize_t C,
    Py_ssize_t K, bint first, bint last, f64 weight,
) noexcept nogil:
    if K == 2:
        _emWindow[k2](NULL, z, missing, p, out, q, pt, qt, N, C, 2, first, last, weight)
    elif K == 3:
        _emWindow[k3](NULL, z, missing, p, out, q, pt, qt, N, C, 3, first, last, weight)
    elif K == 4:
        _emWindow[k4](NULL, z, missing, p, out, q, pt, qt, N, C, 4, first, last, weight)
    elif K == 7:
        _emWindow[k7](NULL, z, missing, p, out, q, pt, qt, N, C, 7, first, last, weight)
    elif K == 8:
        _emWindow[k8](NULL, z, missing, p, out, q, pt, qt, N, C, 8, first, last, weight)
    elif K == 9:
        _emWindow[k9](NULL, z, missing, p, out, q, pt, qt, N, C, 9, first, last, weight)
    elif K == 10:
        _emWindow[k10](NULL, z, missing, p, out, q, pt, qt, N, C, 10, first, last, weight)
    elif K == 11:
        _emWindow[k11](NULL, z, missing, p, out, q, pt, qt, N, C, 11, first, last, weight)
    elif K == 12:
        _emWindow[k12](NULL, z, missing, p, out, q, pt, qt, N, C, 12, first, last, weight)
    elif K == 13:
        _emWindow[k13](NULL, z, missing, p, out, q, pt, qt, N, C, 13, first, last, weight)
    elif K == 14:
        _emWindow[k14](NULL, z, missing, p, out, q, pt, qt, N, C, 14, first, last, weight)
    elif K == 15:
        _emWindow[k15](NULL, z, missing, p, out, q, pt, qt, N, C, 15, first, last, weight)
    elif K == 16:
        _emWindow[k16](NULL, z, missing, p, out, q, pt, qt, N, C, 16, first, last, weight)
    else:
        _emWindow[f64](NULL, z, missing, p, out, q, pt, qt, N, C, K, first, last, weight)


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
        Py_ssize_t W = Z.shape[0] if rows is None else rows.shape[0]
        Py_ssize_t N = Q.shape[0], K = Q.shape[1], B = min(W, qt.shape[0])
        Py_ssize_t tile = qt.shape[1], j, beg, end, b, t, w, i, k, l
        bint missing
        f64* out
        f64* work
    if tile < 1 or qt.shape[2] != K or (W and B < 1):
        raise ValueError("Invalid EM workspace dimensions")
    if weights is not None and weights.shape[0] != Z.shape[0]:
        raise ValueError("Window weights do not match assignments")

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
                    if k_vec[w] == 0 or (obs is not None and obs[w] == 0):
                        if P_new is not None:
                            for k in range(k_vec[w] * K):
                                P_new[l + k] = P[l + k]
                        continue
                    missing = obs is not None and obs[w] != 2 * N
                    out = NULL if P_new is None else &P_new[l]

                    # Keep P counts in the output until the last sample tile
                    work = out if tile < N else &pt[b, 0]
                    if K == 5:
                        _emWindow[k5](
                            NULL, &Z[w, 2 * beg], missing, &P[l], out, &Q[beg, 0],
                            work, &qt[b, 0, 0], end - beg, k_vec[w], 5, beg == 0, end == N,
                            1.0 if weights is None else weights[w],
                        )
                    elif K == 6:
                        _emWindow[k6](
                            NULL, &Z[w, 2 * beg], missing, &P[l], out, &Q[beg, 0],
                            work, &qt[b, 0, 0], end - beg, k_vec[w], 6, beg == 0, end == N,
                            1.0 if weights is None else weights[w],
                        )
                    else:
                        _emDispatch(
                            &Z[w, 2 * beg], missing, &P[l], out, &Q[beg, 0],
                            work, &qt[b, 0, 0], end - beg, k_vec[w], K, beg == 0, end == N,
                            1.0 if weights is None else weights[w],
                        )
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
        Py_ssize_t N = Z.shape[1] // 2, W = Z.shape[0] if rows is None else rows.shape[0]
        Py_ssize_t b, t, w, i
        f64[::1] out = np.zeros(N)
    if weights.shape[0] != Z.shape[0]:
        raise ValueError("Window weights do not match assignments")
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
        Py_ssize_t N = Z.shape[1] // 2, W = Z.shape[0] if rows is None else rows.shape[0]
        Py_ssize_t b, t, w, i, end
        u32[::1] out = np.zeros(N, np.uint32)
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
cpdef void validateLabels(const u8[:, ::1] Z, const u32[::1] k_vec):
    cdef:
        Py_ssize_t w, i
        int bad = 0
    if Z.shape[0] != k_vec.shape[0] or Z.shape[1] == 0 or Z.shape[1] % 2:
        raise ValueError("Invalid assignment dimensions")
    for w in range(k_vec.shape[0]):
        if not 0 <= k_vec[w] <= 255:
            raise ValueError("Admixture requires 0..255 clusters per window")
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


### Score one window in a fixed order, reusing homozygous probabilities
cdef f64 _likelihood(
    width* mode,
    const u8* z,
    const f64* p,
    const f64* q,
    Py_ssize_t N,
    Py_ssize_t K,
    bint missing,
) noexcept nogil:
    cdef:
        Py_ssize_t i, r, s
        f64 h0, h1
        hapla_log_acc acc
    if width is not f64:
        K = sizeof(width) // sizeof(f64)
    hapla_log_init(&acc)
    if not missing:
        for i in range(N):
            r, s = z[2 * i] * K, z[2 * i + 1] * K
            if r == s:
                h0 = _prob(&p[r], &q[i * K], K)
                hapla_log_mul2(&acc, h0, h0)
            else:
                h0 = _prob(&p[r], &q[i * K], K)
                h1 = _prob(&p[s], &q[i * K], K)
                hapla_log_mul2(&acc, h0, h1)
    else:
        for i in range(N):
            r, s = z[2 * i] * K, z[2 * i + 1] * K
            if z[2 * i] != 255:
                h0 = _prob(&p[r], &q[i * K], K)
                if r == s:
                    hapla_log_mul2(&acc, h0, h0)
                elif z[2 * i + 1] != 255:
                    hapla_log_mul2(&acc, h0, _prob(&p[s], &q[i * K], K))
                else:
                    hapla_log_mul1(&acc, h0)
            elif z[2 * i + 1] != 255:
                hapla_log_mul1(&acc, _prob(&p[s], &q[i * K], K))
    return hapla_log_finish(&acc)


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
        Py_ssize_t w, W = Z.shape[0], N = Q.shape[0], K = Q.shape[1]
        f64 wt, total = 0.0
    if W == 0 or N == 0:
        return 0.0
    for w in prange(W, schedule="static"):
        if c_vec[w + 1] == c_vec[w] or (obs is not None and obs[w] == 0):
            work[w] = 0.0
        elif weights is not None and weights[w] == 0.0:
            work[w] = 0.0
        elif K == 2:
            work[w] = _likelihood[k2](
                NULL, &Z[w, 0], &P[c_vec[w]], &Q[0, 0], N, 2,
                obs is not None and obs[w] != 2 * N,
            )
        elif K == 3:
            work[w] = _likelihood[k3](
                NULL, &Z[w, 0], &P[c_vec[w]], &Q[0, 0], N, 3,
                obs is not None and obs[w] != 2 * N,
            )
        elif K == 4:
            work[w] = _likelihood[k4](
                NULL, &Z[w, 0], &P[c_vec[w]], &Q[0, 0], N, 4,
                obs is not None and obs[w] != 2 * N,
            )
        elif K == 5:
            work[w] = _likelihood[k5](
                NULL, &Z[w, 0], &P[c_vec[w]], &Q[0, 0], N, 5,
                obs is not None and obs[w] != 2 * N,
            )
        elif K == 6:
            work[w] = _likelihood[k6](
                NULL, &Z[w, 0], &P[c_vec[w]], &Q[0, 0], N, 6,
                obs is not None and obs[w] != 2 * N,
            )
        elif K == 7:
            work[w] = _likelihood[k7](
                NULL, &Z[w, 0], &P[c_vec[w]], &Q[0, 0], N, 7,
                obs is not None and obs[w] != 2 * N,
            )
        elif K == 8:
            work[w] = _likelihood[k8](
                NULL, &Z[w, 0], &P[c_vec[w]], &Q[0, 0], N, 8,
                obs is not None and obs[w] != 2 * N,
            )
        elif K == 9:
            work[w] = _likelihood[k9](
                NULL, &Z[w, 0], &P[c_vec[w]], &Q[0, 0], N, 9,
                obs is not None and obs[w] != 2 * N,
            )
        elif K == 10:
            work[w] = _likelihood[k10](
                NULL, &Z[w, 0], &P[c_vec[w]], &Q[0, 0], N, 10,
                obs is not None and obs[w] != 2 * N,
            )
        elif K == 11:
            work[w] = _likelihood[k11](
                NULL, &Z[w, 0], &P[c_vec[w]], &Q[0, 0], N, 11,
                obs is not None and obs[w] != 2 * N,
            )
        elif K == 12:
            work[w] = _likelihood[k12](
                NULL, &Z[w, 0], &P[c_vec[w]], &Q[0, 0], N, 12,
                obs is not None and obs[w] != 2 * N,
            )
        elif K == 13:
            work[w] = _likelihood[k13](
                NULL, &Z[w, 0], &P[c_vec[w]], &Q[0, 0], N, 13,
                obs is not None and obs[w] != 2 * N,
            )
        elif K == 14:
            work[w] = _likelihood[k14](
                NULL, &Z[w, 0], &P[c_vec[w]], &Q[0, 0], N, 14,
                obs is not None and obs[w] != 2 * N,
            )
        elif K == 15:
            work[w] = _likelihood[k15](
                NULL, &Z[w, 0], &P[c_vec[w]], &Q[0, 0], N, 15,
                obs is not None and obs[w] != 2 * N,
            )
        elif K == 16:
            work[w] = _likelihood[k16](
                NULL, &Z[w, 0], &P[c_vec[w]], &Q[0, 0], N, 16,
                obs is not None and obs[w] != 2 * N,
            )
        else:
            work[w] = _likelihood[f64](
                NULL, &Z[w, 0], &P[c_vec[w]], &Q[0, 0], N, K,
                obs is not None and obs[w] != 2 * N,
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
        const f32* a = &A[0, 0]
        const f32* b = &B[0, 0]
        f64 r = 0.0, c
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
        Py_ssize_t w, kp = K * (K + 1) // 2
        Py_ssize_t q_cap, p_cap, pd_len, pi_len, pu_len, qd_len, qi_len
        bint f32h = f32_hess and K >= 8
        Py_ssize_t elem = 4 if f32h else 8
    if not 1 <= K <= 46340:
        raise ValueError("SQP requires 1 <= K <= 46340")
    for w in range(k_vec.shape[0]):
        if <int>k_vec[w] > c_max:
            c_max = <int>k_vec[w]
    pd_len = hapla_p_ws_doubles(c_max, <int>K)
    pi_len = hapla_p_ws_ints(c_max, <int>K)
    pu_len = hapla_p_ws_u8(c_max, <int>K)
    qd_len = hapla_q_ws_doubles(<int>K)
    qi_len = hapla_q_ws_ints(<int>K)

    # Cap shared outer-product buffers to 64 MiB for Q and 4 MiB per window slab for P
    q_cap = N if (N * kp * elem <= (64 << 20) or N <= 64) else nt * 64
    p_cap = max(<Py_ssize_t>c_max, (4 << 20) // max(1, elem * kp))
    return (
        None if (fixed or f32h) else np.empty((q_cap, kp), dtype=np.float64),
        None if f32h else np.empty((p_cap, kp), dtype=np.float64),
        np.empty((q_cap, kp), dtype=np.float32) if (not fixed and f32h) else None,
        np.empty((p_cap, kp), dtype=np.float32) if f32h else None,
        np.empty((nt, c_max * kp), dtype=np.float32) if (not fixed and f32h) else None,
        np.empty((nt, 64 * kp), dtype=np.float32) if f32h else None,
        np.empty((N, K), dtype=np.float64),
        np.empty((N, kp), dtype=np.float64),
        None if fixed else np.empty((nt, pd_len), dtype=np.float64),
        None if fixed else np.empty((nt, pi_len), dtype=np.int32),
        None if fixed else np.empty((nt, pu_len), dtype=np.uint8),
        np.empty((nt, qd_len), dtype=np.float64),
        np.empty((nt, qi_len), dtype=np.int32),
        np.empty((nt, K), dtype=np.uint8),
        np.empty(N, dtype=np.float64),
    )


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
):
    cdef:
        Py_ssize_t W_all = Z.shape[0]
        Py_ssize_t W = W_all if rows is None else rows.shape[0]
        Py_ssize_t N = Q.shape[0], K = Q.shape[1], kp = K * (K + 1) // 2
        bint use_f32 = q_out_f is not None and h_f is not None
        Py_ssize_t q_cap
        int nt = min(ws_d.shape[0], max(1, omp.omp_get_max_threads()))
        Py_ssize_t i, j, w, off, C, i0, ni, tid
        bint has_rows = rows is not None
        bint has_obs = obs is not None
        bint has_weights = weights is not None
        bint has_like = like is not None
        bint miss, precomp
        f64 wt, ll_w, total = 0.0
        const u8* z_ptr = &Z[0, 0] if W_all > 0 and N > 0 else NULL
        const f64* p_ptr = &P[0] if P.shape[0] > 0 else NULL
        f64* pout_ptr = &P_out[0] if P_out.shape[0] > 0 else NULL
        const f64* q_ptr = &Q[0, 0] if N > 0 else NULL
        f64* qo_ptr = NULL
        f32* qof_ptr = NULL
        f32* hf_ptr = NULL
        f64* g_w
        f64* H_w
        int* obs_c
        f64* thr_d
        int* thr_i
        u8* thr_u8
    if not 1 <= K <= 46340:
        raise ValueError("SQP requires 1 <= K <= 46340")
    if W_all != k_vec.shape[0] or c_vec.shape[0] != W_all + 1 or Z.shape[1] != 2 * N:
        raise ValueError("Invalid SQP P dimensions")
    if has_weights and weights.shape[0] != W_all:
        raise ValueError("Invalid window weight dimensions")
    if has_like and like.shape[0] < W:
        raise ValueError("Invalid likelihood buffer dimensions")
    if not use_f32 and q_out is None:
        raise ValueError("Missing float64 Q outer-product buffer")
    if W == 0 or N == 0:
        return 0.0
    if use_f32:
        q_cap = q_out_f.shape[0]
        qof_ptr = &q_out_f[0, 0]
        nt = min(nt, <int>h_f.shape[0])
    else:
        q_cap = q_out.shape[0]
        qo_ptr = &q_out[0, 0]
    precomp = q_cap >= N and (N * kp * (4 if use_f32 else 8) <= (64 << 20) or N <= 64)
    if not precomp:
        if q_cap < 64:
            raise ValueError("SQP Q outer-product buffer too small for tiled path")
        nt = min(nt, <int>(q_cap // 64))
    if precomp:
        if use_f32:
            for i in prange(N, nogil=True, schedule="static", num_threads=nt):
                hapla_pack_outer_f32(q_ptr + i * K, qof_ptr + i * kp, <int>K)
        else:
            for i in prange(N, nogil=True, schedule="static", num_threads=nt):
                hapla_pack_outer(q_ptr + i * K, qo_ptr + i * kp, <int>K)
    for j in prange(W, nogil=True, schedule="guided", num_threads=nt):
        w = rows[j] if has_rows else j
        C = k_vec[w]
        off = c_vec[w]
        wt = weights[w] if has_weights else 1.0
        if C == 0 or wt <= 0.0 or (has_obs and obs[w] == 0):
            if pout_ptr != p_ptr:
                for i in range(C * K):
                    pout_ptr[off + i] = p_ptr[off + i]
            if has_like:
                like[j] = 0.0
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
        miss = has_obs and obs[w] != <u32>(2 * N)
        if precomp:
            if use_f32:
                hf_ptr = &h_f[tid, 0]
                ll_w = hapla_acc_P_f32(
                    z_ptr + w * (2 * N), p_ptr + off, q_ptr, qof_ptr,
                    g_w, H_w, hf_ptr, obs_c, N, <int>C, <int>K, <int>kp, <int>miss,
                )
            else:
                ll_w = hapla_acc_P(
                    z_ptr + w * (2 * N), p_ptr + off, q_ptr, qo_ptr,
                    g_w, H_w, obs_c, N, <int>K, <int>kp, <int>miss,
                )
        else:
            ll_w = 0.0
            i0 = 0
            while i0 < N:
                ni = min(64, N - i0)
                if use_f32:
                    hf_ptr = &h_f[tid, 0]
                    for i in range(ni):
                        hapla_pack_outer_f32(
                            q_ptr + (i0 + i) * K,
                            qof_ptr + (tid * 64 + i) * kp,
                            <int>K,
                        )
                    ll_w = ll_w + hapla_acc_P_f32(
                        z_ptr + w * (2 * N) + 2 * i0, p_ptr + off, q_ptr + i0 * K,
                        qof_ptr + (tid * 64) * kp,
                        g_w, H_w, hf_ptr, obs_c, ni, <int>C, <int>K, <int>kp, <int>miss,
                    )
                else:
                    for i in range(ni):
                        hapla_pack_outer(
                            q_ptr + (i0 + i) * K,
                            qo_ptr + (tid * 64 + i) * kp,
                            <int>K,
                        )
                    ll_w = ll_w + hapla_acc_P(
                        z_ptr + w * (2 * N) + 2 * i0, p_ptr + off, q_ptr + i0 * K,
                        qo_ptr + (tid * 64) * kp,
                        g_w, H_w, obs_c, ni, <int>K, <int>kp, <int>miss,
                    )
                i0 = i0 + ni
        if has_like:
            like[j] = ll_w
        hapla_solve_P_window(
            <int>C, <int>K, p_ptr + off, pout_ptr + off,
            H_w, g_w, obs_c, <int>use_f32, thr_d, thr_i, thr_u8,
        )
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
) noexcept nogil:
    cdef:
        Py_ssize_t j, w, c, i, t, ni = i1 - i0
        bint miss
        bint fast_ll = score and wt_ptr == NULL
        f64 wt
        hapla_log_acc[64] acc_blk
        hapla_log_acc* acc_ptr = &acc_blk[0] if fast_ll else NULL
    if fast_ll:
        for i in range(ni):
            hapla_log_init(&acc_blk[i])
    if use_f32:
        for t in range(ni * kp):
            hqb_ptr[t] = 0.0
    for j in range(n_sl):
        w = rows_ptr[s0 + j] if rows_ptr != NULL else (s0 + j)
        c = k_ptr[w]
        if c == 0 or (obs_ptr != NULL and obs_ptr[w] == 0):
            continue
        wt = wt_ptr[w] if wt_ptr != NULL else 1.0
        if wt <= 0.0:
            continue
        miss = obs_ptr != NULL and obs_ptr[w] != <u32>(2 * N)
        if use_f32:
            hapla_acc_Q_f32(
                z_ptr + w * (2 * N), p_ptr + c_ptr[w],
                pof_ptr + slab_off[j] * kp, psc_ptr + slab_off[j], q_ptr,
                gq_ptr, hqb_ptr, y_ptr, ll_ptr, acc_ptr,
                i0, i1, K, kp, <int>miss, wt, <int>score,
            )
        else:
            hapla_acc_Q(
                z_ptr + w * (2 * N), p_ptr + c_ptr[w],
                po_ptr + slab_off[j] * kp, psc_ptr + slab_off[j], q_ptr,
                gq_ptr, hq_ptr, y_ptr, ll_ptr, acc_ptr,
                i0, i1, K, kp, <int>miss, wt, <int>score,
            )
    if use_f32:
        for i in range(ni):
            for t in range(kp):
                hq_ptr[(i0 + i) * kp + t] += <f64>hqb_ptr[i * kp + t]
    if fast_ll:
        for i in range(ni):
            ll_ptr[i0 + i] += hapla_log_finish(&acc_blk[i])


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
):
    cdef:
        Py_ssize_t W_all = Z.shape[0]
        Py_ssize_t W = W_all if rows is None else rows.shape[0]
        Py_ssize_t N = Q.shape[0], K = Q.shape[1], kp = K * (K + 1) // 2
        bint use_f32 = p_out_f is not None and hq_blk is not None
        Py_ssize_t p_cap
        int nt = min(ws_d.shape[0], max(1, omp.omp_get_max_threads()))
        Py_ssize_t bi = 64 if N >= 512 else (16 if N >= 128 else 1)
        Py_ssize_t n_blk = (N + bi - 1) // bi
        Py_ssize_t s0, s1, n_sl, j, w, c, off, used, blk, i0, i1, i, k, tid
        bint has_rows = rows is not None
        bint has_obs = obs is not None
        bint has_y = y is not None
        bint has_weights = weights is not None
        f64 total = 0.0
        const u8* z_ptr = &Z[0, 0] if W_all > 0 and N > 0 else NULL
        const f64* p_ptr = &P[0] if P.shape[0] > 0 else NULL
        const f64* q_ptr = &Q[0, 0] if N > 0 else NULL
        f64* qout_ptr = &Q_out[0, 0] if N > 0 else NULL
        f64* po_ptr = NULL
        f32* pof_ptr = NULL
        f64* gq_ptr = &gq[0, 0] if N > 0 else NULL
        f64* hq_ptr = &hq[0, 0] if N > 0 else NULL
        const u8* y_ptr = &y[0] if has_y and N > 0 else NULL
        f64* ll_ptr = &s_ll[0] if score and N > 0 else NULL
        const u32* k_ptr = &k_vec[0] if W_all > 0 else NULL
        const u32* c_ptr = &c_vec[0]
        const u32* rows_ptr = &rows[0] if has_rows and W > 0 else NULL
        const u32* obs_ptr = &obs[0] if has_obs and W_all > 0 else NULL
        const f64* wt_ptr = &weights[0] if has_weights and W_all > 0 else NULL
        Py_ssize_t* slab_off = NULL
        f64* p_scale = NULL
    if not 1 <= K <= 46340:
        raise ValueError("SQP requires 1 <= K <= 46340")
    if W_all != k_vec.shape[0] or c_vec.shape[0] != W_all + 1 or Z.shape[1] != 2 * N:
        raise ValueError("Invalid SQP Q dimensions")
    if has_weights and weights.shape[0] != W_all:
        raise ValueError("Invalid window weight dimensions")
    if not use_f32 and p_out is None:
        raise ValueError("Missing float64 P outer-product buffer")
    if N == 0:
        return 0.0
    if W == 0:
        for i in range(N):
            for k in range(K):
                Q_out[i, k] = Q[i, k]
        return 0.0
    if use_f32:
        p_cap = p_out_f.shape[0]
        pof_ptr = &p_out_f[0, 0]
        nt = min(nt, <int>hq_blk.shape[0])
    else:
        p_cap = p_out.shape[0]
        po_ptr = &p_out[0, 0]
    slab_off = <Py_ssize_t*>malloc(<size_t>(W + 1) * sizeof(Py_ssize_t))
    p_scale = <f64*>malloc(<size_t>max(1, p_cap) * sizeof(f64))
    if slab_off == NULL or p_scale == NULL:
        free(slab_off)
        free(p_scale)
        raise MemoryError("Unable to allocate SQP slab buffers")
    try:
        with nogil, parallel(num_threads=nt):
            for i in prange(N, schedule="static"):
                for k in range(K):
                    gq_ptr[i * K + k] = 0.0
                for k in range(kp):
                    hq_ptr[i * kp + k] = 0.0
                if score:
                    ll_ptr[i] = 0.0

        # Stream windows in cache-sized slabs so each sample accumulates in window order
        s0 = 0
        while s0 < W:
            used = 0
            s1 = s0
            while s1 < W:
                w = rows[s1] if has_rows else s1
                c = k_vec[w]
                if c > p_cap:
                    raise ValueError("SQP P outer-product buffer smaller than window clusters")
                if used > 0 and used + c > p_cap:
                    break
                slab_off[s1 - s0] = used
                used += c
                s1 += 1
            n_sl = s1 - s0

            # Precompute scaled P outer products once for all clusters in this slab
            for j in prange(n_sl, nogil=True, schedule="guided", num_threads=nt):
                w = rows[s0 + j] if has_rows else (s0 + j)
                c = k_vec[w]
                if c == 0 or (has_obs and obs[w] == 0) or (has_weights and weights[w] <= 0.0):
                    continue
                off = c_vec[w]
                if use_f32:
                    for k in range(c):
                        p_scale[slab_off[j] + k] = hapla_pack_outer_scaled_f32(
                            p_ptr + off + k * K,
                            pof_ptr + (slab_off[j] + k) * kp,
                            <int>K,
                        )
                else:
                    for k in range(c):
                        p_scale[slab_off[j] + k] = hapla_pack_outer_scaled(
                            p_ptr + off + k * K,
                            po_ptr + (slab_off[j] + k) * kp,
                            <int>K,
                        )

            # Accumulate per sample block in sequential window order
            for blk in prange(n_blk, nogil=True, schedule="guided", num_threads=nt):
                i0 = blk * bi
                i1 = min(N, i0 + bi)
                tid = omp.omp_get_thread_num()
                _sqpQSlabBlock(
                    z_ptr, p_ptr, po_ptr, pof_ptr, p_scale, q_ptr, gq_ptr, hq_ptr,
                    &hq_blk[tid, 0] if use_f32 else NULL, y_ptr, ll_ptr,
                    k_ptr, c_ptr, rows_ptr, obs_ptr, wt_ptr, slab_off,
                    s0, n_sl, i0, i1, N, <int>K, <int>kp, use_f32, score,
                )
            s0 = s1

        # Solve each sample's K-variable simplex QP in parallel
        with nogil, parallel(num_threads=nt):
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
        free(slab_off)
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
        if n_p > 0:
            for j in prange(n_p, schedule="static"):
                UP[slot, j] = <f32>(P1[j] - P0[j])
                VP[slot, j] = <f32>(P2[j] - P1[j])
    if n_q > 0:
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
        const f32* up = &UP[0, 0] if UP is not None and UP.shape[1] > 0 else NULL
        const f32* vp = &VP[0, 0] if VP is not None and VP.shape[1] > 0 else NULL
        const f32* uq = &UQ[0, 0] if n_q > 0 else NULL
        const f32* vq = &VQ[0, 0] if n_q > 0 else NULL
    if n <= 0 or n > 3:
        return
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
        u8[256] act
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
    for k in range(K):
        hapla_project_simplex(&pout[off + k], C, K, PRO_MIN, &act[0])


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
    if W == 0 or n_p == 0 or n == 0:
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
    if N == 0 or K == 0 or n == 0:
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
