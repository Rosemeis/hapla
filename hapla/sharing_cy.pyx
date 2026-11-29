# cython: language_level=3
# cython: boundscheck=False, wraparound=False, initializedcheck=False
# cython: cdivision=True
"""Streaming categorical PBWT matching, painting, and sparse sharing products."""

__author__ = "Jonas Meisner"

import numpy as np

cimport openmp as omp
from cython.parallel cimport prange, threadid
from libc.math cimport sqrt
from libc.stdint cimport int32_t, int64_t, uint8_t, uint32_t
from libc.stdio cimport FILE, fclose, fopen, fwrite
from libc.stdlib cimport free, malloc
from libc.string cimport memcpy, memmove, memset

ctypedef uint8_t u8
ctypedef uint32_t u32
ctypedef int32_t i32
ctypedef int64_t i64
ctypedef float f32
ctypedef double f64

cdef extern from *:
    r"""
    #include <stdint.h>
    #include <stddef.h>
    #include <stdio.h>
    #include <stdlib.h>
    #include <string.h>
    #include <math.h>
    #if defined(__ARM_NEON) || defined(__aarch64__)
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

    #define HAPLA_MATCH_BUF 8192

    static int hapla_select_top(
        const uint32_t * HAPLA_RESTRICT tree,
        int64_t node,
        int64_t l,
        int64_t r,
        int64_t beg,
        int64_t end,
        uint32_t * HAPLA_RESTRICT dst,
        int n,
        int cap
    ) {
        if (r <= beg || end <= l || (n == cap && tree[node] >= dst[n - 1])) {
            return n;
        }
        if (r - l == 1) {
            uint32_t v = tree[node];
            int i = n < cap ? n : cap - 1;
            if (n < cap) n++;
            while (i > 0 && dst[i - 1] > v) {
                dst[i] = dst[i - 1];
                i--;
            }
            dst[i] = v;
            return n;
        }
        int64_t mid = (l + r) >> 1;
        if (tree[2 * node] <= tree[2 * node + 1]) {
            n = hapla_select_top(tree, 2 * node, l, mid, beg, end, dst, n, cap);
            return hapla_select_top(tree, 2 * node + 1, mid, r, beg, end, dst, n, cap);
        }
        n = hapla_select_top(tree, 2 * node + 1, mid, r, beg, end, dst, n, cap);
        return hapla_select_top(tree, 2 * node, l, mid, beg, end, dst, n, cap);
    }

    static int hapla_pbwt_matches(
        const uint8_t * HAPLA_RESTRICT Z,
        int64_t W,
        int64_t H,
        const uint8_t * HAPLA_RESTRICT cut,
        const uint8_t * HAPLA_RESTRICT info,
        const uint32_t * HAPLA_RESTRICT rank32,
        const uint32_t * HAPLA_RESTRICT inv,
        int cap,
        int bins,
        FILE **files,
        int64_t * HAPLA_RESTRICT count,
        int64_t *out_total,
        int64_t *out_tied
    ) {
        int64_t base = 1;
        while (base < H) base <<= 1;
        int keep = cap + 2;
        if (keep > (int)H) keep = (int)H;
        int64_t chunk = (H / 2 + bins - 1) / bins;

        uint32_t *a = (uint32_t *)malloc((size_t)H * sizeof(uint32_t));
        uint32_t *nxt = (uint32_t *)malloc((size_t)H * sizeof(uint32_t));
        int32_t *d = (int32_t *)calloc((size_t)(H + 1), sizeof(int32_t));
        int32_t *nd = (int32_t *)calloc((size_t)(H + 1), sizeof(int32_t));
        uint32_t *lo = (uint32_t *)malloc((size_t)(H + 1) * sizeof(uint32_t));
        uint32_t *hi = (uint32_t *)malloc((size_t)(H + 1) * sizeof(uint32_t));
        int32_t *prev = (int32_t *)malloc((size_t)H * sizeof(int32_t));
        int32_t *after = (int32_t *)malloc((size_t)H * sizeof(int32_t));
        uint32_t *si = (uint32_t *)malloc((size_t)(H + 1) * sizeof(uint32_t));
        int32_t *sv = (int32_t *)malloc((size_t)(H + 1) * sizeof(int32_t));
        uint32_t *tree = (uint32_t *)malloc((size_t)(2 * base) * sizeof(uint32_t));
        uint32_t *pick = (uint32_t *)malloc((size_t)(keep + 2) * sizeof(uint32_t));
        uint32_t *pick_h = (uint32_t *)malloc((size_t)(keep + 2) * sizeof(uint32_t));
        uint8_t *zord = (uint8_t *)malloc((size_t)H);
        uint32_t *buf = (uint32_t *)malloc((size_t)bins * HAPLA_MATCH_BUF * 4 * sizeof(uint32_t));
        int64_t used[32];

        if (!a || !nxt || !d || !nd || !lo || !hi || !prev || !after || !si || !sv ||
            !tree || !pick || !pick_h || !zord || !buf) {
            free(a); free(nxt); free(d); free(nd); free(lo); free(hi);
            free(prev); free(after); free(si); free(sv); free(tree);
            free(pick); free(pick_h); free(zord); free(buf);
            return -2;
        }
        memcpy(a, inv, (size_t)H * sizeof(uint32_t));
        for (int64_t i = 0; i < 2 * base; ++i) tree[i] = (uint32_t)H;
        memset(used, 0, sizeof(used));

        int32_t last[256], cnt[256], off[256], pdiv[256];
        int64_t total = 0, tied = 0;
        int error = 0;

        for (int64_t w = 0; w <= W; ++w) {
            int stop = (w == W) ? 1 : (cut[w] != 0 || info[w] == 0);
            const uint8_t *Zw = (w < W) ? (Z + w * H) : NULL;
            d[0] = (int32_t)(w + 1);
            d[H] = (int32_t)(w + 1);

            // Single-pass fused lo/hi monotone stack with value stack
            int64_t top = 0;
            sv[0] = (int32_t)(w + 2);
            si[0] = 0;
            lo[0] = 0;
            for (int64_t i = 1; i < H; ++i) {
                int32_t di = d[i];
                while (sv[top] < di) {
                    hi[si[top]] = (uint32_t)i;
                    top--;
                }
                lo[i] = (sv[top] > di) ? si[top] : lo[si[top]];
                top++;
                sv[top] = di;
                si[top] = (uint32_t)i;
            }
            while (top > 0) {
                hi[si[top]] = (uint32_t)H;
                top--;
            }

            // Cache zord[i] = Zw[a[i]] and build prev/after + cnt in one gather pass
            int max_z = 0;
            int has_zord = 0;
            if (!stop) {
                has_zord = 1;
                memset(cnt, 0, sizeof(cnt));
                for (int z = 0; z < 256; ++z) last[z] = -1;
                uint8_t rz = Zw[a[0]];
                zord[0] = rz;
                prev[0] = -1;
                last[rz] = 0;
                int32_t run = 1;
                for (int64_t i = 1; i < H; ++i) {
                    uint8_t z = Zw[a[i]];
                    zord[i] = z;
                    if (z == rz) {
                        prev[i] = (int32_t)(i - 1);
                        run++;
                    } else {
                        cnt[rz] += run;
                        last[rz] = (int32_t)(i - 1);
                        prev[i] = last[z];
                        rz = z;
                        run = 1;
                    }
                }
                cnt[rz] += run;
                for (int z = 0; z < 256; ++z) {
                    if (cnt[z] && z != 255) max_z = z + 1;
                    last[z] = (int32_t)H;
                }
                rz = zord[H - 1];
                after[H - 1] = (int32_t)H;
                for (int64_t i = H - 2; i >= 0; --i) {
                    uint8_t z = zord[i];
                    if (z == rz) {
                        after[i] = (int32_t)(i + 1);
                    } else {
                        last[rz] = (int32_t)(i + 1);
                        after[i] = last[z];
                        rz = z;
                    }
                }
            }

            int tree_built = 0;
            int64_t cl = -1, cr = -1;
            int m = 0;
            for (int64_t i = 0; i < H; ++i) {
                uint32_t h = a[i];
                uint32_t hs = h >> 1;
                int32_t di = d[i];
                int32_t dn = d[i + 1];

                // Immediate-neighbor extension shortcut
                if (!stop) {
                    uint8_t zi = zord[i];
                    if (zi != 255) {
                        if (di <= dn && di < (int32_t)w && i > 0 &&
                            zord[i - 1] == zi && (a[i - 1] >> 1) != hs) {
                            continue;
                        }
                        if (dn <= di && dn < (int32_t)w && i + 1 < H &&
                            zord[i + 1] == zi && (a[i + 1] >> 1) != hs) {
                            continue;
                        }
                    }
                }

                int32_t left = di, right = dn;
                int64_t edge = i;
                if (i > 0 && (a[i - 1] >> 1) == hs) {
                    int32_t dl = d[i - 1];
                    if (dl > left) {
                        edge = i - 1;
                        left = dl;
                    }
                }
                int64_t j = i + 1;
                if (j < H && (a[j] >> 1) == hs) {
                    int32_t dr = d[j + 1];
                    if (dr > right) {
                        j = j + 1;
                        right = dr;
                    }
                }
                if (right < left) {
                    edge = j;
                    left = right;
                }
                int32_t b = left;
                if (b >= (int32_t)w) continue;
                int64_t l = lo[edge], r = hi[edge];
                if (!stop && zord[i] != 255) {
                    int32_t jj = prev[i];
                    if (jj >= 0 && (a[jj] >> 1) == hs) jj = prev[jj];
                    if (jj >= l) continue;
                    jj = after[i];
                    if (jj < H && (a[jj] >> 1) == hs) jj = after[jj];
                    if (jj < r) continue;
                }

                // Single-donor interval needs no rank sorting
                int64_t span = r - l;
                int64_t slot = (int64_t)hs / chunk;
                int64_t pos = used[slot];
                uint32_t *bp = buf + (slot * HAPLA_MATCH_BUF + pos) * 4;

                if (span == 2) {
                    uint32_t v = (a[l] == h) ? a[l + 1] : a[l];
                    if ((v >> 1) != hs) {
                        bp[0] = h;
                        bp[1] = v;
                        bp[2] = (uint32_t)b;
                        bp[3] = (uint32_t)w;
                        pos++;
                        if (pos == HAPLA_MATCH_BUF) {
                            uint32_t *src = buf + slot * HAPLA_MATCH_BUF * 4;
                            if (fwrite(src, 16, HAPLA_MATCH_BUF, files[slot]) != HAPLA_MATCH_BUF) {
                                error = 1;
                                break;
                            }
                            pos = 0;
                        }
                        used[slot] = pos;
                        count[h] += 1;
                        total += 1;
                    }
                    continue;
                }

                if (l != cl || r != cr) {
                    cl = l;
                    cr = r;
                    m = 0;
                    if (span <= (keep < 32 ? keep : 32)) {
                        for (int64_t jj = l; jj < r; ++jj) {
                            uint32_t hj = a[jj];
                            uint32_t rv = rank32[hj];
                            int t = m;
                            while (t > 0 && pick[t - 1] > rv) {
                                pick[t] = pick[t - 1];
                                pick_h[t] = pick_h[t - 1];
                                t--;
                            }
                            pick[t] = rv;
                            pick_h[t] = hj;
                            m++;
                        }
                    } else {
                        if (!tree_built) {
                            for (int64_t k = 0; k < H; ++k) tree[base + k] = rank32[a[k]];
                            for (int64_t k = base - 1; k > 0; --k) {
                                uint32_t lv = tree[2 * k], rv = tree[2 * k + 1];
                                tree[k] = lv < rv ? lv : rv;
                            }
                            tree_built = 1;
                        }
                        m = hapla_select_top(tree, 1, 0, base, l, r, pick, 0, keep);
                        for (int t = 0; t < m; ++t) pick_h[t] = inv[pick[t]];
                    }
                }
                int64_t sz = span - 1;
                if (sz > cap + 1) {
                    tied++;
                } else if (sz == cap + 1) {
                    int has_mate = 0;
                    uint32_t mate = h ^ 1;
                    for (int64_t jj = l; jj < r; ++jj) {
                        if (a[jj] == mate) {
                            has_mate = 1;
                            break;
                        }
                    }
                    if (!has_mate) tied++;
                }

                int n = 0;
                for (int t = 0; t < m; ++t) {
                    uint32_t v = pick_h[t];
                    if ((v >> 1) == hs) continue;
                    bp[0] = h;
                    bp[1] = v;
                    bp[2] = (uint32_t)b;
                    bp[3] = (uint32_t)w;
                    bp += 4;
                    pos++;
                    n++;
                    if (pos == HAPLA_MATCH_BUF) {
                        uint32_t *src = buf + slot * HAPLA_MATCH_BUF * 4;
                        if (fwrite(src, 16, HAPLA_MATCH_BUF, files[slot]) != HAPLA_MATCH_BUF) {
                            error = 1;
                            break;
                        }
                        pos = 0;
                        bp = src;
                    }
                    if (n == cap) break;
                }
                used[slot] = pos;
                count[h] += n;
                total += n;
                if (error) break;
            }
            if (error || w == W) break;

            // Constant or uninformative windows keep a unchanged and set d = w + 1
            if (!info[w]) {
                int32_t w1 = (int32_t)(w + 1);
                for (int64_t i = 0; i < H; ++i) d[i] = w1;
                continue;
            }

            if (stop) {
                int32_t ww = (int32_t)w;
                for (int64_t i = 0; i <= H; ++i) d[i] = ww;
            }
            if (!has_zord) {
                memset(cnt, 0, sizeof(cnt));
                for (int64_t i = 0; i < H; ++i) {
                    uint8_t z = Zw[a[i]];
                    zord[i] = z;
                    cnt[z]++;
                }
                max_z = 0;
                for (int z = 0; z < 255; ++z) {
                    if (cnt[z]) max_z = z + 1;
                }
            }
            int32_t pos = 0;
            for (int z = 0; z < 256; ++z) {
                off[z] = pos;
                pos += cnt[z];
            }

            // PBWT update: run-length SIMD pdiv across all active clusters (<= 255)
            {
                int Kvec = (max_z + 3) & ~3;
                int32_t w1 = (int32_t)(w + 1);
                #if defined(__AVX2__)
                int K8 = (max_z + 7) & ~7;
                for (int z = 0; z < K8; ++z) pdiv[z] = w1;
                #else
                for (int z = 0; z < Kvec; ++z) pdiv[z] = w1;
                #endif
                int64_t i = 0;
                while (i < H) {
                    uint8_t z = zord[i];
                    int32_t d0 = d[i];
                    int32_t rmax = d0;
                    int32_t j = off[z];
                    if (z != 255) {
                        int32_t v0 = pdiv[z];
                        if (d0 > v0) v0 = d0;
                        nxt[j] = a[i];
                        nd[j] = v0;
                        j++;
                        i++;
                        while (i < H && zord[i] == z) {
                            int32_t di = d[i];
                            if (di > rmax) rmax = di;
                            nxt[j] = a[i];
                            nd[j] = di;
                            j++;
                            i++;
                        }
                        off[z] = j;
                    } else {
                        nxt[j] = a[i];
                        nd[j] = w1;
                        j++;
                        i++;
                        while (i < H && zord[i] == 255) {
                            int32_t di = d[i];
                            if (di > rmax) rmax = di;
                            nxt[j] = a[i];
                            nd[j] = w1;
                            j++;
                            i++;
                        }
                        off[255] = j;
                    }
                    #if defined(__ARM_NEON) || defined(__aarch64__)
                    int32x4_t vd = vdupq_n_s32(rmax);
                    for (int zz = 0; zz < Kvec; zz += 4) {
                        vst1q_s32(pdiv + zz, vmaxq_s32(vld1q_s32(pdiv + zz), vd));
                    }
                    #elif defined(__AVX2__)
                    __m256i vd = _mm256_set1_epi32(rmax);
                    for (int zz = 0; zz < K8; zz += 8) {
                        _mm256_storeu_si256((__m256i *)(pdiv + zz),
                            _mm256_max_epi32(_mm256_loadu_si256((const __m256i *)(pdiv + zz)), vd));
                    }
                    #else
                    for (int zz = 0; zz < max_z; ++zz) {
                        if (rmax > pdiv[zz]) pdiv[zz] = rmax;
                    }
                    #endif
                    if (z != 255) pdiv[z] = 0;
                }
            }
            // Swap prefix and divergence buffers in O(1)
            uint32_t *ta = a; a = nxt; nxt = ta;
            int32_t *td = d; d = nd; nd = td;
        }

        for (int slot = 0; slot < bins; ++slot) {
            if (used[slot] && !error) {
                uint32_t *src = buf + (size_t)slot * HAPLA_MATCH_BUF * 4;
                if (fwrite(src, 16, (size_t)used[slot], files[slot]) != (size_t)used[slot]) {
                    error = 1;
                }
            }
        }

        free(a); free(nxt); free(d); free(nd); free(lo); free(hi);
        free(prev); free(after); free(si); free(sv); free(tree);
        free(pick); free(pick_h); free(zord); free(buf);
        *out_total = total;
        *out_tied = tied;
        return error;
    }

    static inline double hapla_paint_hap(
        const uint32_t * HAPLA_RESTRICT seg,
        const double * HAPLA_RESTRICT x,
        const double * HAPLA_RESTRICT left,
        const double * HAPLA_RESTRICT right,
        int64_t W,
        int64_t beg,
        int64_t end,
        double * HAPLA_RESTRICT den,
        double * HAPLA_RESTRICT val
    ) {
        if (beg >= end) return 0.0;
        memset(den, 0, (size_t)W * sizeof(double));
        int64_t e = beg;
        while (e < end) {
            uint32_t b = seg[3 * e + 1];
            uint32_t r = seg[3 * e + 2];
            int64_t mult = 1;
            while (e + mult < end && seg[3 * (e + mult) + 1] == b && seg[3 * (e + mult) + 2] == r) {
                mult++;
            }
            double a = left[b];
            double z = right[r - 1];
            double dm = (double)mult;
            if (mult == 1) {
                for (uint32_t w = b; w < r; ++w) {
                    den[w] += (x[w] - a) * (z - x[w]);
                }
            } else {
                for (uint32_t w = b; w < r; ++w) {
                    den[w] += dm * ((x[w] - a) * (z - x[w]));
                }
            }
            e += mult;
        }
        double total = 0.0;
        for (int64_t w = 0; w < W; ++w) {
            if (den[w] > 0.0) {
                double span = right[w] - left[w];
                total += span;
                den[w] = span / den[w];
            }
        }
        for (e = beg; e < end; ++e) {
            uint32_t b = seg[3 * e + 1];
            uint32_t r = seg[3 * e + 2];
            if (e > beg && b == seg[3 * (e - 1) + 1] && r == seg[3 * (e - 1) + 2]) {
                val[e] = val[e - 1];
                continue;
            }
            double a = left[b];
            double z = right[r - 1];
            double v = 0.0;
            for (uint32_t w = b; w < r; ++w) {
                v += (x[w] - a) * (z - x[w]) * den[w];
            }
            val[e] = v;
        }
        return total;
    }

    static inline void hapla_sparse_product_row(
        const uint32_t * HAPLA_RESTRICT col,
        const double * HAPLA_RESTRICT val,
        int64_t beg,
        int64_t end,
        const double * HAPLA_RESTRICT Q,
        double * HAPLA_RESTRICT oi,
        int64_t L
    ) {
        int64_t e = beg;
        for (; e + 3 < end; e += 4) {
            double v0 = val[e], v1 = val[e + 1], v2 = val[e + 2], v3 = val[e + 3];
            const double * HAPLA_RESTRICT q0 = Q + (int64_t)col[e] * L;
            const double * HAPLA_RESTRICT q1 = Q + (int64_t)col[e + 1] * L;
            const double * HAPLA_RESTRICT q2 = Q + (int64_t)col[e + 2] * L;
            const double * HAPLA_RESTRICT q3 = Q + (int64_t)col[e + 3] * L;
            for (int64_t l = 0; l < L; ++l) {
                oi[l] += v0 * q0[l] + v1 * q1[l] + v2 * q2[l] + v3 * q3[l];
            }
        }
        for (; e < end; ++e) {
            double v = val[e];
            const double * HAPLA_RESTRICT qj = Q + (int64_t)col[e] * L;
            for (int64_t l = 0; l < L; ++l) {
                oi[l] += v * qj[l];
            }
        }
    }

    static inline void hapla_centroids_row(
        const uint32_t * HAPLA_RESTRICT col,
        const double * HAPLA_RESTRICT val,
        int64_t beg,
        int64_t end,
        const int32_t * HAPLA_RESTRICT Z,
        const double * HAPLA_RESTRICT inv,
        double neg_mean,
        double * HAPLA_RESTRICT oi,
        int64_t K
    ) {
        for (int64_t g = 0; g < K; ++g) oi[g] = 0.0;
        for (int64_t e = beg; e < end; ++e) {
            oi[Z[col[e]]] += val[e];
        }
        for (int64_t g = 0; g < K; ++g) {
            oi[g] = oi[g] * inv[g] + neg_mean;
        }
    }
    """
    int hapla_pbwt_matches(
        const u8* Z, i64 W, i64 H, const u8* cut, const u8* info,
        const u32* rank32, const u32* inv, int cap, int bins, FILE** files,
        i64* count, i64* out_total, i64* out_tied,
    ) noexcept nogil
    f64 hapla_paint_hap(
        const u32* seg, const f64* x, const f64* left, const f64* right,
        i64 W, i64 beg, i64 end, f64* den, f64* val,
    ) noexcept nogil
    void hapla_sparse_product_row(
        const u32* col, const f64* val, i64 beg, i64 end,
        const f64* Q, f64* oi, i64 L,
    ) noexcept nogil
    void hapla_centroids_row(
        const u32* col, const f64* val, i64 beg, i64 end,
        const i32* Z, const f64* inv, f64 neg_mean, f64* oi, i64 K,
    ) noexcept nogil


### Report current OpenMP thread limit for reusable worker scratch sizing
def maxThreads():
    return omp.omp_get_max_threads()


### Exclude identical diploid pairs, allowing chromosome-wide phase swaps
cpdef bint variable(const u8[:, ::1] Z, const u8[::1] info = None):
    cdef:
        i64 w, i, N = Z.shape[1] // 2
        u8 a, b, x, y
        u8[::1] same
        const u8* info_p = NULL
    if Z.shape[1] % 2:
        raise ValueError("Invalid sharing haplotype dimensions")
    if info is not None and info.shape[0] != Z.shape[0]:
        raise ValueError("Invalid sharing window mask dimensions")
    if Z.shape[0] == 0 or N < 1:
        return False
    same = np.full(N, 3, np.uint8)
    if info is not None:
        info_p = &info[0]
    with nogil:
        for w in range(Z.shape[0]):
            if info_p != NULL and not info_p[w]:
                continue
            a, b = Z[w, 0], Z[w, 1]
            if a == 255 or b == 255:
                return True
            for i in range(1, N):
                x, y = Z[w, 2 * i], Z[w, 2 * i + 1]
                if x == 255 or y == 255:
                    return True
                same[i] &= (a == x and b == y) | ((a == y and b == x) << 1)
                if same[i] == 0:
                    return True
    return False


### Stream set-maximal matches with O(H) scratch
def matches(
    const u8[:, ::1] Z,
    const u8[::1] cut,
    const u8[::1] info,
    const i64[::1] rank,
    i64 cap,
    bytes path,
    int bins = 1,
):
    cdef:
        i64 W = Z.shape[0], H = Z.shape[1], i, j, total = 0, tied = 0
        int cap_i, error = 0
        (FILE*)[32] files
    if W < 1 or H < 4 or H % 2 or max(W, H) >= 2**31 - 2 or cap < 1:
        raise ValueError("Sharing requires positive windows, matches, and at least two samples")
    if cut.shape[0] != W or info.shape[0] != W or rank.shape[0] != H:
        raise ValueError("Invalid sharing index dimensions")
    if bins < 1 or bins > 32:
        raise ValueError("Sharing cache requires 1..32 partitions")
    if not np.array_equal(np.sort(rank), np.arange(H)):
        raise ValueError("Sharing priorities must be a permutation")
    cdef:
        u32[::1] rank32 = np.asarray(rank, dtype=np.uint32)
        u32[::1] inv = np.argsort(rank).astype(np.uint32)
        i64[::1] count = np.zeros(H, np.int64)
    cap_i = <int>min(cap, H - 2)
    paths = [path if bins == 1 else path + b"." + str(i).encode() for i in range(bins)]
    for i in range(bins):
        files[i] = fopen(paths[i], "wb")
        if files[i] == NULL:
            for j in range(i):
                fclose(files[j])
            raise OSError("Cannot create sharing match cache")
    with nogil:
        error = hapla_pbwt_matches(
            &Z[0, 0], W, H, &cut[0], &info[0], &rank32[0], &inv[0],
            cap_i, bins, &files[0], &count[0], &total, &tied,
        )
        for i in range(bins):
            if fclose(files[i]) != 0:
                error = 1
    if error == -2:
        raise MemoryError("Cannot allocate sharing match workspace")
    if error:
        raise OSError("Cannot write sharing match cache")
    return np.asarray(count), total, tied


### Group matches by haplotype without sorting
def group(const u32[:, ::1] src, i64[::1] pos, u32[:, ::1] dst):
    cdef:
        i64 e, n = src.shape[0], i, p
        const u32* sp = &src[0, 0] if n > 0 else NULL
        u32* dp = &dst[0, 0] if dst.shape[0] > 0 else NULL
        i64* pp = &pos[0]
    if n == 0:
        return
    with nogil:
        for e in range(n):
            i = sp[4 * e]
            p = pp[i]
            dp[3 * p] = sp[4 * e + 1]
            dp[3 * p + 1] = sp[4 * e + 2]
            dp[3 * p + 2] = sp[4 * e + 3]
            pp[i] = p + 1


### Paint haplotypes with one window buffer per worker
def paint(
    const u32[:, ::1] seg,
    const i64[::1] ptr,
    const f64[::1] x,
    const f64[::1] left,
    const f64[::1] right,
    f64[::1] val,
    f64[:, ::1] work = None,
):
    cdef:
        i64 H = ptr.shape[0] - 1, W = x.shape[0], h, t
        int nt = max(1, min(<int>H, omp.omp_get_max_threads()))
        f64[:, ::1] wbuf = (
            work if (work is not None and work.shape[0] >= nt and work.shape[1] >= W)
            else np.empty((nt, W))
        )
        f64[::1] total = np.empty(H)
        const u32* seg_p = &seg[0, 0] if seg.shape[0] > 0 else NULL
        f64* val_p = &val[0] if val.shape[0] > 0 else NULL
    for h in prange(H, nogil=True, schedule="dynamic", num_threads=nt):
        t = threadid()
        total[h] = hapla_paint_hap(
            seg_p, &x[0], &left[0], &right[0], W, ptr[h], ptr[h + 1], &wbuf[t, 0], val_p
        )
    return np.asarray(total).reshape(-1, 2).sum(axis=1)


### Sum matching segments per sample in parallel with bit-exact ordering
def compact(
    const u32[:, ::1] seg,
    const i64[::1] ptr,
    const f64[::1] val,
    i64[::1] rows,
    u32[::1] col,
    f64[::1] out,
    f64[::1] sums,
    i64[::1] seen,
    i64[::1] hit,
    i64 first,
    scratch = None,
):
    cdef:
        i64 M = rows.shape[0] - 1, N = sums.shape[0], total_seg = seg.shape[0]
        i64 i, j, e, n, used = 0, b, tid
        int nt = omp.omp_get_max_threads()
        i64[::1] cnts
        u32[::1] tcol
        f64[::1] tval
        f64[:, ::1] tsums
        i64[:, ::1] tseen
        i64[:, ::1] thit

    rows[0] = 0
    if M == 0:
        return 0

    nt = min(nt, <int>M)
    if N > 0:
        nt = min(nt, max(1, <int>((32 * 1024 * 1024) // (24 * N))))
    if scratch is not None:
        nt = min(nt, <int>scratch[0].shape[0])
    if nt <= 1 or M < 8 or total_seg < 4096:
        with nogil:
            for i in range(M):
                n = 0
                for e in range(ptr[2 * i], ptr[2 * i + 2]):
                    j = seg[e, 0] // 2
                    if val[e] <= 0:
                        continue
                    if seen[j] != first + i:
                        seen[j], sums[j] = first + i, 0.0
                        hit[n] = j
                        n += 1
                    sums[j] += val[e]
                for e in range(n):
                    j = hit[e]
                    col[used], out[used] = j, sums[j]
                    used += 1
                rows[i + 1] = used
        return used

    if scratch is not None:
        tsums, tseen, thit, tcol_arr, tval_arr, cnts_arr = scratch
        if len(tcol_arr) < total_seg:
            tcol_arr = np.empty(total_seg, dtype=np.uint32)
            tval_arr = np.empty(total_seg, dtype=np.float64)
            scratch[3] = tcol_arr
            scratch[4] = tval_arr
        if len(cnts_arr) < M:
            cnts_arr = np.empty(M, dtype=np.int64)
            scratch[5] = cnts_arr
        tcol = tcol_arr
        tval = tval_arr
        cnts = cnts_arr
    else:
        cnts = np.empty(M, dtype=np.int64)
        tcol = np.empty(total_seg, dtype=np.uint32)
        tval = np.empty(total_seg, dtype=np.float64)
        tsums = np.empty((nt, N), dtype=np.float64)
        tseen = np.full((nt, N), -1, dtype=np.int64)
        thit = np.empty((nt, N), dtype=np.int64)

    for i in prange(M, nogil=True, schedule="dynamic", num_threads=nt):
        tid = threadid()
        b = ptr[2 * i]
        n = 0
        for e in range(b, ptr[2 * i + 2]):
            j = seg[e, 0] // 2
            if val[e] <= 0:
                continue
            if tseen[tid, j] != first + i:
                tseen[tid, j] = first + i
                tsums[tid, j] = 0.0
                thit[tid, n] = j
                n = n + 1
            tsums[tid, j] += val[e]
        for e in range(n):
            j = thit[tid, e]
            tcol[b + e] = <u32>j
            tval[b + e] = tsums[tid, j]
        cnts[i] = n

    with nogil:
        for i in range(M):
            used += cnts[i]
            rows[i + 1] = used

    for i in prange(M, nogil=True, schedule="static", num_threads=nt):
        n = cnts[i]
        if n > 0:
            b = ptr[2 * i]
            memcpy(&col[rows[i]], &tcol[b], <size_t>n * sizeof(u32))
            memcpy(&out[rows[i]], &tval[b], <size_t>n * sizeof(f64))
    return used


### Combine chromosome rows and normalize, with optional square roots
def combine(
    data,
    const f64[::1] cov,
    i64 first,
    i64[::1] rows,
    u32[::1] dst,
    f64[::1] out,
    f64[::1] sums,
    u32[::1] hit,
    bint root,
    scratch = None,
):
    cdef:
        i64 M = rows.shape[0] - 1, N = sums.shape[0], C = len(data)
        i64 i, j, e, n, used = 0, d_idx, beg, end, total_ub = 0, tid
        f64 v, inv_cov
        int nt = omp.omp_get_max_threads()
        const i64[::1] ptr
        const u32[::1] col
        const f64[::1] val
        const i64** ptrs = NULL
        const u32** cols = NULL
        const f64** vals = NULL
        i64[::1] cnts
        i64[::1] uboff
        u32[::1] tcol
        f64[::1] tval
        f64[:, ::1] tsums
        u32[:, ::1] thit

    rows[0] = 0
    if M == 0 or C == 0:
        for i in range(M):
            rows[i + 1] = 0
        return 0

    # Single-chromosome columns are already unique per row
    if C == 1:
        ptr, col, val = data[0]
        with nogil:
            beg = ptr[first]
            for i in range(M):
                rows[i + 1] = ptr[first + i + 1] - beg
            used = rows[M]
        if used > 0:
            with nogil:
                memcpy(&dst[0], &col[beg], <size_t>used * sizeof(u32))
            for i in prange(
                M, nogil=True, schedule="static", use_threads_if=used >= 16384
            ):
                inv_cov = cov[first + i]
                if root:
                    for e in range(rows[i], rows[i + 1]):
                        out[e] = sqrt(val[beg + e] / inv_cov)
                else:
                    for e in range(rows[i], rows[i + 1]):
                        out[e] = val[beg + e] / inv_cov
        return used

    # Multi-chromosome path: extract raw C pointers once and merge in parallel
    ptrs = <const i64**>malloc(<size_t>C * sizeof(i64*))
    cols = <const u32**>malloc(<size_t>C * sizeof(u32*))
    vals = <const f64**>malloc(<size_t>C * sizeof(f64*))
    if ptrs == NULL or cols == NULL or vals == NULL:
        free(ptrs)
        free(cols)
        free(vals)
        raise MemoryError("Cannot allocate combine pointer table")

    try:
        for d_idx in range(C):
            ptr, col, val = data[d_idx]
            ptrs[d_idx] = &ptr[0]
            cols[d_idx] = &col[0] if col.shape[0] > 0 else NULL
            vals[d_idx] = &val[0] if val.shape[0] > 0 else NULL

        nt = min(nt, <int>M)
        if N > 0:
            nt = min(nt, max(1, <int>((32 * 1024 * 1024) // (12 * N))))
        if scratch is not None:
            nt = min(nt, <int>scratch[0].shape[0])
        if nt <= 1 or M < 4:
            with nogil:
                for i in range(M):
                    n = 0
                    for d_idx in range(C):
                        beg = ptrs[d_idx][first + i]
                        end = ptrs[d_idx][first + i + 1]
                        for e in range(beg, end):
                            j = cols[d_idx][e]
                            if sums[j] == 0.0:
                                hit[n] = <u32>j
                                n += 1
                            sums[j] += vals[d_idx][e]
                    inv_cov = cov[first + i]
                    for e in range(n):
                        j = hit[e]
                        v = sums[j] / inv_cov
                        dst[used] = <u32>j
                        out[used] = sqrt(v) if root else v
                        sums[j] = 0.0
                        used += 1
                    rows[i + 1] = used
            return used

        uboff = np.empty(M + 1, dtype=np.int64)
        with nogil:
            uboff[0] = 0
            for i in range(M):
                n = 0
                for d_idx in range(C):
                    n += ptrs[d_idx][first + i + 1] - ptrs[d_idx][first + i]
                if n > N:
                    n = N
                total_ub += n
                uboff[i + 1] = total_ub

        if total_ub == 0:
            for i in range(M):
                rows[i + 1] = 0
            return 0

        if scratch is not None:
            tsums, thit, tcol_arr, tval_arr, cnts_arr = scratch
            if len(tcol_arr) < total_ub:
                tcol_arr = np.empty(total_ub, dtype=np.uint32)
                tval_arr = np.empty(total_ub, dtype=np.float64)
                scratch[2] = tcol_arr
                scratch[3] = tval_arr
            if len(cnts_arr) < M:
                cnts_arr = np.empty(M, dtype=np.int64)
                scratch[4] = cnts_arr
            tcol = tcol_arr
            tval = tval_arr
            cnts = cnts_arr
        else:
            cnts = np.empty(M, dtype=np.int64)
            tcol = np.empty(total_ub, dtype=np.uint32)
            tval = np.empty(total_ub, dtype=np.float64)
            tsums = np.zeros((nt, N), dtype=np.float64)
            thit = np.empty((nt, N), dtype=np.uint32)

        for i in prange(M, nogil=True, schedule="dynamic", num_threads=nt):
            tid = threadid()
            n = 0
            for d_idx in range(C):
                beg = ptrs[d_idx][first + i]
                end = ptrs[d_idx][first + i + 1]
                for e in range(beg, end):
                    j = cols[d_idx][e]
                    if tsums[tid, j] == 0.0:
                        thit[tid, n] = <u32>j
                        n = n + 1
                    tsums[tid, j] += vals[d_idx][e]
            beg = uboff[i]
            inv_cov = cov[first + i]
            for e in range(n):
                j = thit[tid, e]
                v = tsums[tid, j] / inv_cov
                tcol[beg + e] = <u32>j
                tval[beg + e] = sqrt(v) if root else v
                tsums[tid, j] = 0.0
            cnts[i] = n

        with nogil:
            for i in range(M):
                used += cnts[i]
                rows[i + 1] = used

        for i in prange(M, nogil=True, schedule="static", num_threads=nt):
            n = cnts[i]
            if n > 0:
                beg = uboff[i]
                memcpy(&dst[rows[i]], &tcol[beg], <size_t>n * sizeof(u32))
                memcpy(&out[rows[i]], &tval[beg], <size_t>n * sizeof(f64))
        return used
    finally:
        free(ptrs)
        free(cols)
        free(vals)


### Cache the transpose in parallel while preserving ascending row order per column
def transpose(
    const i64[::1] ptr,
    const u32[::1] col,
    const f64[::1] val,
    i64[::1] rows,
    u32[::1] dst,
    f64[::1] out,
):
    cdef:
        i64 N = ptr.shape[0] - 1, nnz = col.shape[0], i, j, e, p, t, r0, r1, acc
        int nt = omp.omp_get_max_threads()
        i64[::1] pos
        i64[:, ::1] tcnt
        i64[::1] rbeg

    rows[0] = 0
    if N == 0 or nnz == 0:
        for i in range(N):
            rows[i + 1] = 0
        return

    if nt > 1 and nnz >= 65536 and N >= 16:
        nt = min(nt, <int>N, max(1, <int>((32 * 1024 * 1024) // (8 * N))))
    else:
        nt = 1

    if nt <= 1:
        pos = np.zeros(N, np.int64)
        with nogil:
            for e in range(nnz):
                pos[col[e]] += 1
            for i in range(N):
                rows[i + 1] = rows[i] + pos[i]
                pos[i] = rows[i]
            for i in range(N):
                for e in range(ptr[i], ptr[i + 1]):
                    j = col[e]
                    p = pos[j]
                    dst[p], out[p] = <u32>i, val[e]
                    pos[j] = p + 1
        return

    rbeg = np.empty(nt + 1, dtype=np.int64)
    for t in range(nt + 1):
        rbeg[t] = (t * N) // nt
    tcnt = np.zeros((nt, N), dtype=np.int64)

    for t in prange(nt, nogil=True, schedule="static", num_threads=nt):
        r0 = rbeg[t]
        r1 = rbeg[t + 1]
        for e in range(ptr[r0], ptr[r1]):
            tcnt[t, col[e]] += 1

    with nogil:
        acc = 0
        for j in range(N):
            rows[j] = acc
            for t in range(nt):
                p = tcnt[t, j]
                tcnt[t, j] = acc
                acc += p
        rows[N] = acc

    for t in prange(nt, nogil=True, schedule="static", num_threads=nt):
        r0 = rbeg[t]
        r1 = rbeg[t + 1]
        for i in range(r0, r1):
            for e in range(ptr[i], ptr[i + 1]):
                j = col[e]
                p = tcnt[t, j]
                dst[p] = <u32>i
                out[p] = val[e]
                tcnt[t, j] = p + 1


### Apply sparse sharing to a narrow sketch with 8-column register blocking
def product(
    const i64[::1] ptr,
    const u32[::1] col,
    const f64[::1] val,
    const f64[:, ::1] Q,
    f64[:, ::1] out,
):
    cdef:
        i64 i, N = ptr.shape[0] - 1, L = Q.shape[1]
        const u32* col_p = &col[0] if col.shape[0] > 0 else NULL
        const f64* val_p = &val[0] if val.shape[0] > 0 else NULL
    if N == 0 or L == 0 or col.shape[0] == 0:
        return
    for i in prange(N, nogil=True, schedule="guided"):
        hapla_sparse_product_row(col_p, val_p, ptr[i], ptr[i + 1], &Q[0, 0], &out[i, 0], L)


### Measure column means and centered variation from the combined profiles
def moments(const i64[::1] ptr, const u32[::1] col, const f64[::1] val):
    cdef:
        i64 N = ptr.shape[0] - 1, i, j, e
        f64 diff, s, ss = 0.0
        f64[::1] mean = np.zeros(N)
        i64[::1] cnt = np.zeros(N, dtype=np.int64)
    with nogil:
        for i in range(N):
            for e in range(ptr[i], ptr[i + 1]):
                j = col[e]
                mean[j] += val[e]
                cnt[j] += 1
        for j in range(N):
            mean[j] /= N
        for i in range(N):
            s = 0.0
            for e in range(ptr[i], ptr[i + 1]):
                diff = val[e] - mean[col[e]]
                s += diff * diff
            ss += s
        for j in range(N):
            ss += <f64>(N - cnt[j]) * mean[j] * mean[j]
    return np.asarray(mean), ss


### Expand cached profiles with unique columns and center the current row tile
def rows(
    const i64[::1] ptr, const u32[::1] col, const f64[::1] val, i64 beg,
    const f64[::1] mean, f64[:, ::1] out,
    const f64[::1] neg = None, bint parallel = True,
):
    cdef:
        i64 M = out.shape[0], N = out.shape[1], i, j, e
        f64[::1] nbuf
        const f64* neg_p
    if M == 0 or N == 0:
        return
    if neg is not None and neg.shape[0] >= N:
        neg_p = &neg[0]
    else:
        nbuf = np.empty(N, dtype=np.float64)
        with nogil:
            for j in range(N):
                nbuf[j] = 0.0 - mean[j]
        neg_p = &nbuf[0]
    for i in prange(
        M, nogil=True, schedule="static", use_threads_if=parallel and M >= 64 and M * N >= 65536
    ):
        memcpy(&out[i, 0], neg_p, <size_t>N * sizeof(f64))
        for e in range(ptr[beg + i], ptr[beg + i + 1]):
            out[i, col[e]] += val[e]


### Compact the lower triangle of a contiguous row tile in place
def pack(f32[:, ::1] X, i64 beg):
    cdef i64 i, n, off = 0
    with nogil:
        for i in range(X.shape[0]):
            n = beg + i + 1
            memmove(&X[0, 0] + off, &X[i, 0], n * sizeof(f32))
            off += n
    return off


### Form centered group profiles directly from the cached transpose
def centroids(
    const i64[::1] ptr,
    const u32[::1] col,
    const f64[::1] val,
    const i32[::1] Z,
    const f64[::1] inv,
    const f64[::1] mean,
    f64[:, ::1] out,
):
    cdef:
        i64 i, N = ptr.shape[0] - 1, K = out.shape[1]
        const u32* col_p = &col[0] if col.shape[0] > 0 else NULL
        const f64* val_p = &val[0] if val.shape[0] > 0 else NULL
    if N == 0 or K == 0:
        return
    for i in prange(N, nogil=True, schedule="guided"):
        hapla_centroids_row(
            col_p, val_p, ptr[i], ptr[i + 1], &Z[0], &inv[0], -mean[i], &out[i, 0], K
        )
