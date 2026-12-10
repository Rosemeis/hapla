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
from libc.stdio cimport FILE, fclose, fopen
from libc.stdlib cimport free, malloc
from libc.string cimport memcpy, memmove

from hapla._simd cimport hapla_has_avx2, hapla_has_avx2_fma, hapla_has_avx512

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
    #include <omp.h>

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

    static inline void hapla_build_tree_base(
        uint32_t * HAPLA_RESTRICT tree,
        const uint32_t * HAPLA_RESTRICT a,
        const uint32_t * HAPLA_RESTRICT rank32,
        int64_t H,
        int64_t base
    ) {
        for (int64_t k = 0; k < H; ++k) tree[base + k] = rank32[a[k]];
        for (int64_t k = base - 1; k > 0; --k) {
            uint32_t lv = tree[2 * k], rv = tree[2 * k + 1];
            tree[k] = lv < rv ? lv : rv;
        }
    }

    #if HAPLA_AVX2
    HAPLA_TARGET_AVX2
    static void hapla_build_tree_avx2(
        uint32_t * HAPLA_RESTRICT tree,
        const uint32_t * HAPLA_RESTRICT a,
        const uint32_t * HAPLA_RESTRICT rank32,
        int64_t H,
        int64_t base
    ) {
        for (int64_t k = 0; k < H; ++k) tree[base + k] = rank32[a[k]];
        for (int64_t len = base >> 1; len >= 8; len >>= 1) {
            uint32_t * HAPLA_RESTRICT dst = tree + len;
            const uint32_t * HAPLA_RESTRICT src = tree + (len << 1);
            for (int64_t k = 0; k < len; k += 8) {
                __m256i v0 = _mm256_loadu_si256((const __m256i *)(src + 2 * k));
                __m256i v1 = _mm256_loadu_si256((const __m256i *)(src + 2 * k + 8));
                __m256i s0 = _mm256_shuffle_epi32(v0, _MM_SHUFFLE(3, 1, 2, 0));
                __m256i s1 = _mm256_shuffle_epi32(v1, _MM_SHUFFLE(3, 1, 2, 0));
                __m256i ev = _mm256_unpacklo_epi64(s0, s1);
                __m256i od = _mm256_unpackhi_epi64(s0, s1);
                __m256i mn = _mm256_min_epu32(ev, od);
                _mm256_storeu_si256(
                    (__m256i *)(dst + k), _mm256_permute4x64_epi64(mn, _MM_SHUFFLE(3, 1, 2, 0))
                );
            }
        }
        int64_t rem = (base < 16) ? (base - 1) : 7;
        for (int64_t k = rem; k > 0; --k) {
            uint32_t lv = tree[2 * k], rv = tree[2 * k + 1];
            tree[k] = lv < rv ? lv : rv;
        }
    }

    HAPLA_TARGET_AVX2
    static void hapla_pbwt_update_avx2(
        const uint32_t * HAPLA_RESTRICT a,
        const int32_t * HAPLA_RESTRICT d,
        const uint8_t * HAPLA_RESTRICT zord,
        int32_t * HAPLA_RESTRICT off,
        int max_z,
        int64_t H,
        int32_t w1,
        uint32_t * HAPLA_RESTRICT nxt,
        int32_t * HAPLA_RESTRICT nd
    ) {
        HAPLA_ALIGN(32) int32_t pdiv[256];
        int K8 = (max_z + 7) & ~7;
        __m256i vw1 = _mm256_set1_epi32(w1);
        for (int z = 0; z < K8; z += 8) {
            _mm256_store_si256((__m256i *)(pdiv + z), vw1);
        }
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
            __m256i vd = _mm256_set1_epi32(rmax);
            for (int zz = 0; zz < K8; zz += 8) {
                __m256i cur = _mm256_load_si256((const __m256i *)(pdiv + zz));
                _mm256_store_si256((__m256i *)(pdiv + zz), _mm256_max_epi32(cur, vd));
            }
            if (z != 255) pdiv[z] = 0;
        }
    }
    #endif

    static inline void hapla_pbwt_update(
        const uint32_t * HAPLA_RESTRICT a,
        const int32_t * HAPLA_RESTRICT d,
        const uint8_t * HAPLA_RESTRICT zord,
        int32_t * HAPLA_RESTRICT off,
        int max_z,
        int64_t H,
        int32_t w1,
        uint32_t * HAPLA_RESTRICT nxt,
        int32_t * HAPLA_RESTRICT nd,
        int use_avx2
    ) {
        #if HAPLA_AVX2
        if (use_avx2) {
            hapla_pbwt_update_avx2(a, d, zord, off, max_z, H, w1, nxt, nd);
            return;
        }
        #else
        (void)use_avx2;
        #endif
        int32_t pdiv[256];
        int Kvec = (max_z + 3) & ~3;
        for (int z = 0; z < Kvec; ++z) pdiv[z] = w1;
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
            #if HAPLA_NEON
            int32x4_t vd = vdupq_n_s32(rmax);
            for (int zz = 0; zz < Kvec; zz += 4) {
                vst1q_s32(pdiv + zz, vmaxq_s32(vld1q_s32(pdiv + zz), vd));
            }
            #else
            for (int zz = 0; zz < max_z; ++zz) {
                if (rmax > pdiv[zz]) pdiv[zz] = rmax;
            }
            #endif
            if (z != 255) pdiv[z] = 0;
        }
    }

    typedef struct {
        uint32_t *lo;
        uint32_t *hi;
        uint32_t *si;
        uint32_t *sl;
        int32_t *sv;
        int32_t *prev;
        int32_t *after;
        uint32_t *tree;
        uint32_t *pick;
        uint32_t *pick_h;
    } hapla_win_ws;

    typedef struct {
        uint32_t *data[32];
        size_t used[32];
        size_t cap[32];
        FILE **files;
    } hapla_match_sink;

    static void hapla_win_ws_free(hapla_win_ws *ws) {
        free(ws->lo); free(ws->hi); free(ws->si); free(ws->sl); free(ws->sv);
        free(ws->prev); free(ws->after); free(ws->tree); free(ws->pick); free(ws->pick_h);
    }

    static int hapla_win_ws_init(hapla_win_ws *ws, int64_t H, int64_t base, int keep) {
        memset(ws, 0, sizeof(*ws));
        ws->lo = (uint32_t *)malloc((size_t)(H + 1) * sizeof(uint32_t));
        ws->hi = (uint32_t *)malloc((size_t)(H + 1) * sizeof(uint32_t));
        ws->si = (uint32_t *)malloc((size_t)(H + 1) * sizeof(uint32_t));
        ws->sl = (uint32_t *)malloc((size_t)(H + 1) * sizeof(uint32_t));
        ws->sv = (int32_t *)malloc((size_t)(H + 1) * sizeof(int32_t));
        ws->prev = (int32_t *)malloc((size_t)H * sizeof(int32_t));
        ws->after = (int32_t *)malloc((size_t)H * sizeof(int32_t));
        ws->tree = (uint32_t *)malloc((size_t)(2 * base) * sizeof(uint32_t));
        ws->pick = (uint32_t *)malloc((size_t)(keep + 2) * sizeof(uint32_t));
        ws->pick_h = (uint32_t *)malloc((size_t)(keep + 2) * sizeof(uint32_t));
        if (!ws->lo || !ws->hi || !ws->si || !ws->sl || !ws->sv ||
            !ws->prev || !ws->after || !ws->tree || !ws->pick || !ws->pick_h) {
            hapla_win_ws_free(ws);
            return -2;
        }
        for (int64_t i = 0; i < 2 * base; ++i) ws->tree[i] = (uint32_t)H;
        return 0;
    }

    static void hapla_sink_free(hapla_match_sink *sk, int bins) {
        for (int s = 0; s < bins; ++s) free(sk->data[s]);
    }

    static int hapla_sink_init(hapla_match_sink *sk, int bins, size_t init_cap, FILE **files) {
        memset(sk, 0, sizeof(*sk));
        sk->files = files;
        for (int s = 0; s < bins; ++s) {
            sk->data[s] = (uint32_t *)malloc(init_cap * 4 * sizeof(uint32_t));
            if (!sk->data[s]) {
                hapla_sink_free(sk, s);
                return -2;
            }
            sk->cap[s] = init_cap;
            sk->used[s] = 0;
        }
        return 0;
    }

    static inline int hapla_sink_ensure(hapla_match_sink *sk, int slot, size_t need) {
        size_t pos = sk->used[slot];
        if (__builtin_expect(pos + need <= sk->cap[slot], 1)) return 0;
        if (sk->files != NULL) {
            if (pos > 0) {
                if (fwrite(sk->data[slot], 16, pos, sk->files[slot]) != pos) return 1;
                sk->used[slot] = 0;
            }
            if (need <= sk->cap[slot]) return 0;
        }
        size_t ncap = sk->cap[slot] ? sk->cap[slot] * 2 : 1024;
        while (ncap < sk->used[slot] + need) ncap *= 2;
        uint32_t *nb = (uint32_t *)realloc(sk->data[slot], ncap * 4 * sizeof(uint32_t));
        if (!nb) return -2;
        sk->data[slot] = nb;
        sk->cap[slot] = ncap;
        return 0;
    }

    typedef struct {
        uint32_t *a;
        int32_t *d;
        uint8_t *z;
        uint8_t *stop;
    } hapla_pbwt_snap;

    static void hapla_snap_free(hapla_pbwt_snap *sn) {
        free(sn->a); free(sn->d); free(sn->z); free(sn->stop);
    }

    static int hapla_snap_init(hapla_pbwt_snap *sn, int64_t bw, int64_t H) {
        memset(sn, 0, sizeof(*sn));
        sn->a = (uint32_t *)malloc((size_t)(bw + 1) * (size_t)H * sizeof(uint32_t));
        sn->d = (int32_t *)calloc((size_t)(bw + 1) * (size_t)(H + 1), sizeof(int32_t));
        sn->z = (uint8_t *)malloc((size_t)bw * (size_t)H);
        sn->stop = (uint8_t *)malloc((size_t)bw);
        if (!sn->a || !sn->d || !sn->z || !sn->stop) {
            hapla_snap_free(sn);
            return -2;
        }
        return 0;
    }

    static void hapla_phase_a_batch(
        const uint8_t * HAPLA_RESTRICT Z,
        int64_t W,
        int64_t H,
        const uint8_t * HAPLA_RESTRICT cut,
        const uint8_t * HAPLA_RESTRICT info,
        int64_t w0,
        int64_t cur_B,
        int use_avx2,
        hapla_pbwt_snap *sn,
        int32_t * HAPLA_RESTRICT dtmp
    ) {
        int32_t cnt[256], off[256];
        for (int64_t b = 0; b < cur_B; ++b) {
            int64_t w = w0 + b;
            int stop = (w == W) ? 1 : (cut[w] != 0 || info[w] == 0);
            sn->stop[b] = (uint8_t)stop;
            uint32_t * HAPLA_RESTRICT ab = sn->a + b * H;
            int32_t * HAPLA_RESTRICT db = sn->d + b * (H + 1);
            db[0] = (int32_t)(w + 1);
            db[H] = (int32_t)(w + 1);
            if (w == W) break;
            uint32_t * HAPLA_RESTRICT an = sn->a + (b + 1) * H;
            int32_t * HAPLA_RESTRICT dn = sn->d + (b + 1) * (H + 1);
            if (!info[w]) {
                memcpy(an, ab, (size_t)H * sizeof(uint32_t));
                int32_t w1 = (int32_t)(w + 1);
                for (int64_t i = 0; i < H; ++i) dn[i] = w1;
                continue;
            }
            const int32_t *din = db;
            if (stop) {
                int32_t ww = (int32_t)w;
                for (int64_t i = 0; i <= H; ++i) dtmp[i] = ww;
                din = dtmp;
            }
            const uint8_t * HAPLA_RESTRICT Zw = Z + w * H;
            uint8_t * HAPLA_RESTRICT zb = sn->z + b * H;
            memset(cnt, 0, sizeof(cnt));
            uint8_t rz = Zw[ab[0]];
            zb[0] = rz;
            int32_t run = 1;
            for (int64_t i = 1; i < H; ++i) {
                uint8_t z = Zw[ab[i]];
                zb[i] = z;
                if (z == rz) {
                    run++;
                } else {
                    cnt[rz] += run;
                    rz = z;
                    run = 1;
                }
            }
            cnt[rz] += run;
            int max_z = 0;
            int32_t pos = 0;
            for (int z = 0; z < 256; ++z) {
                if (cnt[z] && z != 255) max_z = z + 1;
                off[z] = pos;
                pos += cnt[z];
            }
            hapla_pbwt_update(ab, din, zb, off, max_z, H, (int32_t)(w + 1), an, dn, use_avx2);
        }
    }

    static int hapla_extract_window(
        int64_t w,
        int stop,
        int has_prev,
        int64_t H,
        int cap,
        int keep,
        int bins,
        int64_t chunk,
        int64_t base,
        int use_avx2,
        const uint32_t * HAPLA_RESTRICT a,
        const int32_t * HAPLA_RESTRICT d,
        const uint8_t * HAPLA_RESTRICT zord,
        const uint32_t * HAPLA_RESTRICT rank32,
        const uint32_t * HAPLA_RESTRICT inv,
        hapla_win_ws *ws,
        hapla_match_sink *sink,
        int64_t * HAPLA_RESTRICT count,
        int64_t *io_total,
        int64_t *io_tied
    ) {
        (void)bins;
        uint32_t * HAPLA_RESTRICT lo = ws->lo;
        uint32_t * HAPLA_RESTRICT hi = ws->hi;
        uint32_t * HAPLA_RESTRICT si = ws->si;
        uint32_t * HAPLA_RESTRICT sl = ws->sl;
        int32_t * HAPLA_RESTRICT sv = ws->sv;
        int32_t * HAPLA_RESTRICT prev = ws->prev;
        int32_t * HAPLA_RESTRICT after = ws->after;
        uint32_t * HAPLA_RESTRICT tree = ws->tree;
        uint32_t * HAPLA_RESTRICT pick = ws->pick;
        uint32_t * HAPLA_RESTRICT pick_h = ws->pick_h;

        // Single-pass fused lo/hi monotone stack
        int64_t top = 0;
        sv[0] = (int32_t)(w + 2);
        si[0] = 0;
        sl[0] = 0;
        lo[0] = 0;
        for (int64_t i = 1; i < H; ++i) {
            int32_t di = d[i];
            while (sv[top] < di) {
                hi[si[top]] = (uint32_t)i;
                top--;
            }
            uint32_t li = (sv[top] > di) ? si[top] : sl[top];
            lo[i] = li;
            top++;
            sv[top] = di;
            si[top] = (uint32_t)i;
            sl[top] = li;
        }
        while (top > 0) {
            hi[si[top]] = (uint32_t)H;
            top--;
        }

        // Sequential L1 prev/after construction from pre-gathered zord
        if (!stop) {
            int32_t last[256];
            if (!has_prev) {
                memset(last, -1, sizeof(last));
                uint8_t rz = zord[0];
                prev[0] = -1;
                last[rz] = 0;
                for (int64_t i = 1; i < H; ++i) {
                    uint8_t z = zord[i];
                    if (z == rz) {
                        prev[i] = (int32_t)(i - 1);
                    } else {
                        last[rz] = (int32_t)(i - 1);
                        prev[i] = last[z];
                        rz = z;
                    }
                }
            }
            for (int z = 0; z < 256; ++z) last[z] = (int32_t)H;
            uint8_t rz = zord[H - 1];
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

        int tree_built = 0, lazy_scans = 0;
        int64_t cl = -1, cr = -1;
        int m = 0;
        int64_t total = *io_total, tied = *io_tied;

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

            int64_t span = r - l;
            int slot = (int)((int64_t)hs / chunk);

            // Single-donor interval needs no rank sorting
            if (span == 2) {
                uint32_t v = (a[l] == h) ? a[l + 1] : a[l];
                if ((v >> 1) != hs) {
                    int err = hapla_sink_ensure(sink, slot, 1);
                    if (err) return err;
                    size_t pos = sink->used[slot];
                    uint32_t *bp = sink->data[slot] + pos * 4;
                    bp[0] = h;
                    bp[1] = v;
                    bp[2] = (uint32_t)b;
                    bp[3] = (uint32_t)w;
                    sink->used[slot] = pos + 1;
                    count[h] += 1;
                    total += 1;
                }
                continue;
            }

            if (l != cl || r != cr) {
                cl = l;
                cr = r;
                m = 0;
                if (span <= keep) {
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
                } else if (!tree_built && span <= 256 && keep <= 64 && lazy_scans < 6) {
                    for (int64_t jj = l; jj < l + keep; ++jj) {
                        uint32_t rv = rank32[a[jj]];
                        int t = m;
                        while (t > 0 && pick[t - 1] > rv) {
                            pick[t] = pick[t - 1];
                            t--;
                        }
                        pick[t] = rv;
                        m++;
                    }
                    uint32_t thresh = pick[keep - 1];
                    for (int64_t jj = l + keep; jj < r; ++jj) {
                        uint32_t rv = rank32[a[jj]];
                        if (rv < thresh) {
                            int t = keep - 1;
                            while (t > 0 && pick[t - 1] > rv) {
                                pick[t] = pick[t - 1];
                                t--;
                            }
                            pick[t] = rv;
                            thresh = pick[keep - 1];
                        }
                    }
                    for (int t = 0; t < m; ++t) pick_h[t] = inv[pick[t]];
                    lazy_scans++;
                } else {
                    if (!tree_built) {
                        #if HAPLA_AVX2
                        if (use_avx2) hapla_build_tree_avx2(tree, a, rank32, H, base);
                        else hapla_build_tree_base(tree, a, rank32, H, base);
                        #else
                        hapla_build_tree_base(tree, a, rank32, H, base);
                        #endif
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

            int max_n = (m < cap) ? m : cap;
            int err = hapla_sink_ensure(sink, slot, (size_t)max_n);
            if (err) return err;
            size_t pos = sink->used[slot];
            uint32_t *bp = sink->data[slot] + pos * 4;
            int n = 0;
            for (int t = 0; t < m; ++t) {
                uint32_t v = pick_h[t];
                if ((v >> 1) == hs) continue;
                bp[0] = h;
                bp[1] = v;
                bp[2] = (uint32_t)b;
                bp[3] = (uint32_t)w;
                bp += 4;
                n++;
                if (n == cap) break;
            }
            sink->used[slot] = pos + (size_t)n;
            count[h] += n;
            total += n;
        }
        *io_total = total;
        *io_tied = tied;
        return 0;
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
        int threads,
        FILE **files,
        int64_t * HAPLA_RESTRICT count,
        int64_t *out_total,
        int64_t *out_tied
    ) {
        int use_avx2 = hapla_has_avx2();
        int64_t base = 1;
        while (base < H) base <<= 1;
        int keep = cap + 2;
        if (keep > (int)H) keep = (int)H;
        int64_t chunk = (H / 2 + bins - 1) / bins;

        int nt = threads > 1 ? threads : 1;
        #ifdef _OPENMP
        int tlim = omp_get_thread_limit();
        if (tlim > 0 && nt > tlim) nt = tlim;
        #endif
        if (nt > (int)(W + 1)) nt = (int)(W + 1);
        if (nt < 1) nt = 1;

        int64_t total = 0, tied = 0;
        int error = 0;

        if (nt == 1) {
            uint32_t *a = (uint32_t *)malloc((size_t)H * sizeof(uint32_t));
            uint32_t *nxt = (uint32_t *)malloc((size_t)H * sizeof(uint32_t));
            int32_t *d = (int32_t *)calloc((size_t)(H + 1), sizeof(int32_t));
            int32_t *nd = (int32_t *)calloc((size_t)(H + 1), sizeof(int32_t));
            uint8_t *zord = (uint8_t *)malloc((size_t)H);
            hapla_win_ws ws;
            hapla_match_sink sink;
            size_t bcap = (cap > HAPLA_MATCH_BUF) ? (size_t)cap : (size_t)HAPLA_MATCH_BUF;
            if (!a || !nxt || !d || !nd || !zord || hapla_win_ws_init(&ws, H, base, keep) != 0) {
                free(a); free(nxt); free(d); free(nd); free(zord);
                return -2;
            }
            if (hapla_sink_init(&sink, bins, bcap, files) != 0) {
                hapla_win_ws_free(&ws);
                free(a); free(nxt); free(d); free(nd); free(zord);
                return -2;
            }
            memcpy(a, inv, (size_t)H * sizeof(uint32_t));
            int32_t cnt[256], off[256], last[256];
            for (int64_t w = 0; w <= W; ++w) {
                int stop = (w == W) ? 1 : (cut[w] != 0 || info[w] == 0);
                const uint8_t *Zw = (w < W) ? (Z + w * H) : NULL;
                d[0] = (int32_t)(w + 1);
                d[H] = (int32_t)(w + 1);

                int max_z = 0, has_zord = 0;
                if (!stop) {
                    has_zord = 1;
                    memset(cnt, 0, sizeof(cnt));
                    memset(last, -1, sizeof(last));
                    uint8_t rz = Zw[a[0]];
                    zord[0] = rz;
                    ws.prev[0] = -1;
                    last[rz] = 0;
                    int32_t run = 1;
                    for (int64_t i = 1; i < H; ++i) {
                        uint8_t z = Zw[a[i]];
                        zord[i] = z;
                        if (z == rz) {
                            ws.prev[i] = (int32_t)(i - 1);
                            run++;
                        } else {
                            cnt[rz] += run;
                            last[rz] = (int32_t)(i - 1);
                            ws.prev[i] = last[z];
                            rz = z;
                            run = 1;
                        }
                    }
                    cnt[rz] += run;
                    for (int z = 0; z < 255; ++z) {
                        if (cnt[z]) max_z = z + 1;
                    }
                }

                error = hapla_extract_window(
                    w, stop, has_zord, H, cap, keep, bins, chunk, base, use_avx2,
                    a, d, zord, rank32, inv, &ws, &sink, count, &total, &tied
                );
                if (error || w == W) break;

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
                    uint8_t rz = Zw[a[0]];
                    zord[0] = rz;
                    int32_t run = 1;
                    for (int64_t i = 1; i < H; ++i) {
                        uint8_t z = Zw[a[i]];
                        zord[i] = z;
                        if (z == rz) { run++; }
                        else { cnt[rz] += run; rz = z; run = 1; }
                    }
                    cnt[rz] += run;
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
                hapla_pbwt_update(a, d, zord, off, max_z, H, (int32_t)(w + 1), nxt, nd, use_avx2);
                uint32_t *ta = a; a = nxt; nxt = ta;
                int32_t *td = d; d = nd; nd = td;
            }
            for (int slot = 0; slot < bins; ++slot) {
                if (sink.used[slot] && !error) {
                    if (fwrite(sink.data[slot], 16, sink.used[slot], files[slot]) != sink.used[slot]) {
                        error = 1;
                    }
                }
            }
            hapla_sink_free(&sink, bins);
            hapla_win_ws_free(&ws);
            free(a); free(nxt); free(d); free(nd); free(zord);
        } else if (nt < 4) {
            // Zero-copy batch-parallel extraction for 2-3 threads
            int64_t bw = (16 * 1024 * 1024) / (9 * H + 4);
            if (bw > 64) bw = 64;
            if (bw < nt) bw = nt;
            if (bw > W + 1) bw = W + 1;

            hapla_pbwt_snap sn;
            int32_t *dtmp = (int32_t *)malloc((size_t)(H + 1) * sizeof(int32_t));
            hapla_win_ws *wss = (hapla_win_ws *)calloc((size_t)nt, sizeof(hapla_win_ws));
            hapla_match_sink *sinks = (hapla_match_sink *)calloc((size_t)nt, sizeof(hapla_match_sink));
            int64_t *tcount = (int64_t *)calloc((size_t)nt * (size_t)H, sizeof(int64_t));
            int64_t *ttotal = (int64_t *)calloc((size_t)nt, sizeof(int64_t));
            int64_t *ttied = (int64_t *)calloc((size_t)nt, sizeof(int64_t));
            int sn_ok = 0, ws_ok = 0, sk_ok = 0;

            if (!dtmp || !wss || !sinks || !tcount || !ttotal || !ttied ||
                hapla_snap_init(&sn, bw, H) != 0) {
                error = -2;
            } else {
                sn_ok = 1;
                memcpy(sn.a, inv, (size_t)H * sizeof(uint32_t));
                for (int t = 0; t < nt; ++t) {
                    if (hapla_win_ws_init(&wss[t], H, base, keep) != 0) { error = -2; break; }
                    ws_ok++;
                    if (hapla_sink_init(&sinks[t], bins, 1024, NULL) != 0) { error = -2; break; }
                    sk_ok++;
                }
            }

            for (int64_t w0 = 0; !error && w0 <= W; w0 += bw) {
                int64_t cur_B = (w0 + bw <= W + 1) ? bw : (W + 1 - w0);
                hapla_phase_a_batch(Z, W, H, cut, info, w0, cur_B, use_avx2, &sn, dtmp);

                int b_err = 0;
                #pragma omp parallel num_threads(nt)
                {
                    int tid = omp_get_thread_num();
                    int team = omp_get_num_threads();
                    int64_t b0 = ((int64_t)tid * cur_B) / team;
                    int64_t b1 = ((int64_t)(tid + 1) * cur_B) / team;
                    int terr = 0;
                    for (int64_t b = b0; b < b1; ++b) {
                        terr = hapla_extract_window(
                            w0 + b, (int)sn.stop[b], 0, H, cap, keep, bins, chunk, base, use_avx2,
                            sn.a + b * H, sn.d + b * (H + 1), sn.z + b * H,
                            rank32, inv, &wss[tid], &sinks[tid],
                            tcount + (size_t)tid * (size_t)H, &ttotal[tid], &ttied[tid]
                        );
                        if (terr) break;
                    }
                    if (terr) {
                        #pragma omp critical
                        { if (!b_err || terr == -2) b_err = terr; }
                    }
                    #pragma omp barrier
                    if (!b_err) {
                        #pragma omp for schedule(dynamic, 1)
                        for (int slot = 0; slot < bins; ++slot) {
                            int serr = 0;
                            for (int t = 0; t < nt; ++t) {
                                size_t u = sinks[t].used[slot];
                                if (u > 0) {
                                    if (!serr && fwrite(sinks[t].data[slot], 16, u, files[slot]) != u) {
                                        serr = 1;
                                    }
                                    sinks[t].used[slot] = 0;
                                }
                            }
                            if (serr) {
                                #pragma omp critical
                                { if (!b_err) b_err = 1; }
                            }
                        }
                    }
                }
                if (b_err) error = b_err;
                else if (w0 + cur_B <= W) {
                    memcpy(sn.a, sn.a + cur_B * H, (size_t)H * sizeof(uint32_t));
                    memcpy(sn.d, sn.d + cur_B * (H + 1), (size_t)(H + 1) * sizeof(int32_t));
                }
            }

            if (!error) {
                for (int t = 0; t < nt; ++t) {
                    const int64_t *tc = tcount + (size_t)t * (size_t)H;
                    for (int64_t h = 0; h < H; ++h) count[h] += tc[h];
                    total += ttotal[t];
                    tied += ttied[t];
                }
            }
            for (int t = 0; t < sk_ok; ++t) hapla_sink_free(&sinks[t], bins);
            for (int t = 0; t < ws_ok; ++t) hapla_win_ws_free(&wss[t]);
            if (sn_ok) hapla_snap_free(&sn);
            free(dtmp); free(wss); free(sinks); free(tcount); free(ttotal); free(ttied);
        } else {
            // Double-buffered zero-copy pipeline (nt >= 4): Thread 0 advances PBWT batch k while
            // Threads 1..nt-1 extract batch k-1 concurrently, then all threads flush bins in order.
            int n_work = nt - 1;
            int64_t bw = (8 * 1024 * 1024) / (9 * H + 4);
            if (bw > 64) bw = 64;
            if (bw < n_work) bw = n_work;
            if (bw > W + 1) bw = W + 1;

            hapla_pbwt_snap snap[2];
            int32_t *dtmp = (int32_t *)malloc((size_t)(H + 1) * sizeof(int32_t));
            hapla_win_ws *wss = (hapla_win_ws *)calloc((size_t)n_work, sizeof(hapla_win_ws));
            hapla_match_sink *sinks = (hapla_match_sink *)calloc((size_t)n_work, sizeof(hapla_match_sink));
            int64_t *tcount = (int64_t *)calloc((size_t)n_work * (size_t)H, sizeof(int64_t));
            int64_t *ttotal = (int64_t *)calloc((size_t)n_work, sizeof(int64_t));
            int64_t *ttied = (int64_t *)calloc((size_t)n_work, sizeof(int64_t));
            int sn_ok = 0, ws_ok = 0, sk_ok = 0;

            if (!dtmp || !wss || !sinks || !tcount || !ttotal || !ttied ||
                hapla_snap_init(&snap[0], bw, H) != 0) {
                error = -2;
            } else {
                sn_ok = 1;
                if (hapla_snap_init(&snap[1], bw, H) != 0) {
                    error = -2;
                } else {
                    sn_ok = 2;
                    memcpy(snap[0].a, inv, (size_t)H * sizeof(uint32_t));
                    for (int t = 0; t < n_work; ++t) {
                        if (hapla_win_ws_init(&wss[t], H, base, keep) != 0) { error = -2; break; }
                        ws_ok++;
                        if (hapla_sink_init(&sinks[t], bins, 1024, NULL) != 0) { error = -2; break; }
                        sk_ok++;
                    }
                }
            }

            if (!error) {
                int64_t n_batches = (W + 1 + bw - 1) / bw;
                #pragma omp parallel num_threads(nt)
                {
                    int tid = omp_get_thread_num();
                    int team = omp_get_num_threads();
                    int active_work = (team > 1) ? (team - 1) : 1;
                    for (int64_t step = 0; step <= n_batches; ++step) {
                        if (tid == 0) {
                            if (step < n_batches) {
                                int cur = (int)(step & 1);
                                int64_t w0 = step * bw;
                                int64_t cur_B = (w0 + bw <= W + 1) ? bw : (W + 1 - w0);
                                if (step > 0) {
                                    int prev_b = cur ^ 1;
                                    int64_t prev_B = bw;
                                    memcpy(snap[cur].a, snap[prev_b].a + prev_B * H,
                                           (size_t)H * sizeof(uint32_t));
                                    memcpy(snap[cur].d, snap[prev_b].d + prev_B * (H + 1),
                                           (size_t)(H + 1) * sizeof(int32_t));
                                }
                                hapla_phase_a_batch(
                                    Z, W, H, cut, info, w0, cur_B, use_avx2, &snap[cur], dtmp
                                );
                            }
                            if (team == 1 && step > 0) {
                                int prev_b = (int)((step - 1) & 1);
                                int64_t w0 = (step - 1) * bw;
                                int64_t cur_B = (w0 + bw <= W + 1) ? bw : (W + 1 - w0);
                                int terr = 0;
                                for (int64_t b = 0; b < cur_B; ++b) {
                                    terr = hapla_extract_window(
                                        w0 + b, (int)snap[prev_b].stop[b], 0,
                                        H, cap, keep, bins, chunk, base, use_avx2,
                                        snap[prev_b].a + b * H,
                                        snap[prev_b].d + b * (H + 1),
                                        snap[prev_b].z + b * H,
                                        rank32, inv, &wss[0], &sinks[0],
                                        tcount, &ttotal[0], &ttied[0]
                                    );
                                    if (terr) break;
                                }
                                if (terr) {
                                    if (!error || terr == -2) error = terr;
                                }
                            }
                        } else if (step > 0) {
                            int prev_b = (int)((step - 1) & 1);
                            int64_t w0 = (step - 1) * bw;
                            int64_t cur_B = (w0 + bw <= W + 1) ? bw : (W + 1 - w0);
                            int wid = tid - 1;
                            int64_t b0 = ((int64_t)wid * cur_B) / active_work;
                            int64_t b1 = ((int64_t)(wid + 1) * cur_B) / active_work;
                            int terr = 0;
                            for (int64_t b = b0; b < b1; ++b) {
                                terr = hapla_extract_window(
                                    w0 + b, (int)snap[prev_b].stop[b], 0,
                                    H, cap, keep, bins, chunk, base, use_avx2,
                                    snap[prev_b].a + b * H,
                                    snap[prev_b].d + b * (H + 1),
                                    snap[prev_b].z + b * H,
                                    rank32, inv, &wss[wid], &sinks[wid],
                                    tcount + (size_t)wid * (size_t)H, &ttotal[wid], &ttied[wid]
                                );
                                if (terr) break;
                            }
                            if (terr) {
                                #pragma omp critical
                                { if (!error || terr == -2) error = terr; }
                            }
                        }
                        #pragma omp barrier
                        if (error) break;
                        if (step > 0) {
                            #pragma omp for schedule(dynamic, 1)
                            for (int slot = 0; slot < bins; ++slot) {
                                int serr = 0;
                                for (int wid = 0; wid < active_work; ++wid) {
                                    size_t u = sinks[wid].used[slot];
                                    if (u > 0) {
                                        if (!serr && fwrite(sinks[wid].data[slot], 16, u, files[slot]) != u) {
                                            serr = 1;
                                        }
                                        sinks[wid].used[slot] = 0;
                                    }
                                }
                                if (serr) {
                                    #pragma omp critical
                                    { if (!error) error = 1; }
                                }
                            }
                            if (error) break;
                        }
                    }
                }
            }

            if (!error) {
                for (int wid = 0; wid < n_work; ++wid) {
                    const int64_t *tc = tcount + (size_t)wid * (size_t)H;
                    for (int64_t h = 0; h < H; ++h) count[h] += tc[h];
                    total += ttotal[wid];
                    tied += ttied[wid];
                }
            }
            for (int t = 0; t < sk_ok; ++t) hapla_sink_free(&sinks[t], bins);
            for (int t = 0; t < ws_ok; ++t) hapla_win_ws_free(&wss[t]);
            for (int s = 0; s < sn_ok; ++s) hapla_snap_free(&snap[s]);
            free(dtmp); free(wss); free(sinks); free(tcount); free(ttotal); free(ttied);
        }

        *out_total = total;
        *out_tied = tied;
        return error;
    }

    #if HAPLA_AVX2_FMA
    HAPLA_TARGET_AVX2_FMA
    static double hapla_paint_hap_avx2(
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
        if (beg >= end || W <= 0) return 0.0;
        memset(den, 0, (size_t)W * sizeof(double));
        int64_t e = beg;
        while (e < end) {
            uint32_t b = seg[3 * e + 1];
            uint32_t r = seg[3 * e + 2];
            int64_t mult = 1;
            while (e + mult < end && seg[3 * (e + mult) + 1] == b && seg[3 * (e + mult) + 2] == r) {
                mult++;
            }
            if (b >= r || r > (uint32_t)W) { e += mult; continue; }
            double a = left[b];
            double z = right[r - 1];
            __m256d va = _mm256_set1_pd(a);
            __m256d vz = _mm256_set1_pd(z);
            uint32_t w = b;
            if (mult == 1) {
                for (; w + 4 <= r; w += 4) {
                    __m256d vx = _mm256_loadu_pd(x + w);
                    _mm256_storeu_pd(
                        den + w,
                        _mm256_fmadd_pd(
                            _mm256_sub_pd(vx, va), _mm256_sub_pd(vz, vx), _mm256_loadu_pd(den + w)
                        )
                    );
                }
                for (; w < r; ++w) den[w] += (x[w] - a) * (z - x[w]);
            } else {
                double dm = (double)mult;
                __m256d vdm = _mm256_set1_pd(dm);
                for (; w + 4 <= r; w += 4) {
                    __m256d vx = _mm256_loadu_pd(x + w);
                    __m256d p = _mm256_mul_pd(_mm256_sub_pd(vx, va), _mm256_sub_pd(vz, vx));
                    _mm256_storeu_pd(den + w, _mm256_fmadd_pd(vdm, p, _mm256_loadu_pd(den + w)));
                }
                for (; w < r; ++w) den[w] += dm * ((x[w] - a) * (z - x[w]));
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
            if (b >= r || r > (uint32_t)W) {
                val[e] = 0.0;
                continue;
            }
            if (e > beg && b == seg[3 * (e - 1) + 1] && r == seg[3 * (e - 1) + 2]) {
                val[e] = val[e - 1];
                continue;
            }
            double a = left[b];
            double z = right[r - 1];
            __m256d va = _mm256_set1_pd(a);
            __m256d vz = _mm256_set1_pd(z);
            __m256d vs = _mm256_setzero_pd();
            uint32_t w = b;
            for (; w + 4 <= r; w += 4) {
                __m256d vx = _mm256_loadu_pd(x + w);
                __m256d p = _mm256_mul_pd(_mm256_sub_pd(vx, va), _mm256_sub_pd(vz, vx));
                vs = _mm256_fmadd_pd(p, _mm256_loadu_pd(den + w), vs);
            }
            __m128d slo = _mm256_castpd256_pd128(vs);
            __m128d shi = _mm256_extractf128_pd(vs, 1);
            __m128d s2 = _mm_add_pd(slo, shi);
            double v = _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
            for (; w < r; ++w) v += (x[w] - a) * (z - x[w]) * den[w];
            val[e] = v;
        }
        return total;
    }

    HAPLA_TARGET_AVX2_FMA
    static void hapla_sparse_product_row_avx2(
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
            double s0 = val[e], s1 = val[e + 1], s2 = val[e + 2], s3 = val[e + 3];
            __m256d v0 = _mm256_set1_pd(s0), v1 = _mm256_set1_pd(s1);
            __m256d v2 = _mm256_set1_pd(s2), v3 = _mm256_set1_pd(s3);
            const double * HAPLA_RESTRICT q0 = Q + (int64_t)col[e] * L;
            const double * HAPLA_RESTRICT q1 = Q + (int64_t)col[e + 1] * L;
            const double * HAPLA_RESTRICT q2 = Q + (int64_t)col[e + 2] * L;
            const double * HAPLA_RESTRICT q3 = Q + (int64_t)col[e + 3] * L;
            int64_t l = 0;
            for (; l + 4 <= L; l += 4) {
                __m256d acc = _mm256_loadu_pd(oi + l);
                acc = _mm256_fmadd_pd(v0, _mm256_loadu_pd(q0 + l), acc);
                acc = _mm256_fmadd_pd(v1, _mm256_loadu_pd(q1 + l), acc);
                acc = _mm256_fmadd_pd(v2, _mm256_loadu_pd(q2 + l), acc);
                acc = _mm256_fmadd_pd(v3, _mm256_loadu_pd(q3 + l), acc);
                _mm256_storeu_pd(oi + l, acc);
            }
            for (; l < L; ++l) {
                oi[l] += s0 * q0[l] + s1 * q1[l] + s2 * q2[l] + s3 * q3[l];
            }
        }
        for (; e < end; ++e) {
            double sv = val[e];
            __m256d vv = _mm256_set1_pd(sv);
            const double * HAPLA_RESTRICT qj = Q + (int64_t)col[e] * L;
            int64_t l = 0;
            for (; l + 4 <= L; l += 4) {
                _mm256_storeu_pd(
                    oi + l, _mm256_fmadd_pd(vv, _mm256_loadu_pd(qj + l), _mm256_loadu_pd(oi + l))
                );
            }
            for (; l < L; ++l) oi[l] += sv * qj[l];
        }
    }
    #endif

    static inline double hapla_paint_hap(
        const uint32_t * HAPLA_RESTRICT seg,
        const double * HAPLA_RESTRICT x,
        const double * HAPLA_RESTRICT left,
        const double * HAPLA_RESTRICT right,
        int64_t W,
        int64_t beg,
        int64_t end,
        double * HAPLA_RESTRICT den,
        double * HAPLA_RESTRICT val,
        int use_avx2
    ) {
        #if HAPLA_AVX2_FMA
        if (use_avx2) {
            return hapla_paint_hap_avx2(seg, x, left, right, W, beg, end, den, val);
        }
        #else
        (void)use_avx2;
        #endif
        if (beg >= end || W <= 0) return 0.0;
        memset(den, 0, (size_t)W * sizeof(double));
        int64_t e = beg;
        while (e < end) {
            uint32_t b = seg[3 * e + 1];
            uint32_t r = seg[3 * e + 2];
            int64_t mult = 1;
            while (e + mult < end && seg[3 * (e + mult) + 1] == b && seg[3 * (e + mult) + 2] == r) {
                mult++;
            }
            if (b >= r || r > (uint32_t)W) { e += mult; continue; }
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
            if (b >= r || r > (uint32_t)W) {
                val[e] = 0.0;
                continue;
            }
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
        int64_t L,
        int use_avx2
    ) {
        #if HAPLA_AVX2_FMA
        if (use_avx2) {
            hapla_sparse_product_row_avx2(col, val, beg, end, Q, oi, L);
            return;
        }
        #else
        (void)use_avx2;
        #endif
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

    static void hapla_pbwt_matches_batch(
        int64_t n_jobs,
        const uint8_t *const *Z_ptrs,
        const int64_t *W_arr,
        int64_t H,
        const uint8_t *const *cut_ptrs,
        const uint8_t *const *info_ptrs,
        const uint32_t *rank32,
        const uint32_t *inv,
        int cap,
        int bins,
        int threads,
        const char *const *fpaths,
        int64_t *const *cnt_ptrs,
        int64_t *totals,
        int64_t *tieds,
        int *errs
    ) {
        int nt = threads > 1 ? threads : 1;
        #ifdef _OPENMP
        int tlim = omp_get_thread_limit();
        if (tlim > 0 && nt > tlim) nt = tlim;
        #endif
        if ((int64_t)nt > n_jobs) nt = (int)n_jobs;
        if (nt < 1) nt = 1;
        #pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
        for (int64_t j = 0; j < n_jobs; ++j) {
            FILE *files[32];
            const char *const *jp = fpaths + j * (int64_t)bins;
            int opened = 0;
            int err = 0;
            for (int b = 0; b < bins; ++b) {
                files[b] = fopen(jp[b], "wb");
                if (files[b] == NULL) {
                    err = 1;
                    break;
                }
                opened++;
            }
            if (!err) {
                err = hapla_pbwt_matches(
                    Z_ptrs[j], W_arr[j], H, cut_ptrs[j], info_ptrs[j],
                    rank32, inv, cap, bins, 1, files, cnt_ptrs[j], &totals[j], &tieds[j]
                );
            }
            for (int b = 0; b < opened; ++b) {
                if (fclose(files[b]) != 0 && !err) {
                    err = 1;
                }
            }
            errs[j] = err;
        }
    }

    #if HAPLA_AVX512
    HAPLA_TARGET_AVX512_INL
    static inline HAPLA_ALWAYS_INLINE double hapla_hsum512_pd(__m512d v) {
        __m256d s = _mm256_add_pd(_mm512_castpd512_pd256(v), _mm512_extractf64x4_pd(v, 1));
        __m128d t = _mm_add_pd(_mm256_castpd256_pd128(s), _mm256_extractf128_pd(s, 1));
        return _mm_cvtsd_f64(_mm_add_sd(t, _mm_unpackhi_pd(t, t)));
    }

    HAPLA_TARGET_AVX512
    static void hapla_gram_tile_avx512(
        const double * HAPLA_RESTRICT A,
        const double * HAPLA_RESTRICT B,
        float * HAPLA_RESTRICT out,
        int64_t i0,
        int64_t ni,
        int64_t j0,
        int64_t nj,
        int64_t N,
        int64_t ld,
        int64_t col_off,
        int64_t diag_off,
        double scale
    ) {
        double acc[32][24];
        for (int64_t r = 0; r < ni; ++r) {
            for (int64_t c = 0; c < nj; ++c) acc[r][c] = 0.0;
        }
        int64_t n8 = N & ~((int64_t)7);
        for (int64_t k0 = 0; k0 < n8; k0 += 512) {
            int64_t k1 = (k0 + 512 < n8) ? (k0 + 512) : n8;
            int64_t r = 0;
            for (; r + 4 <= ni; r += 4) {
                int64_t rlim = nj;
                if (diag_off >= 0) {
                    int64_t mc = diag_off + (i0 + r + 3) - col_off - j0 + 1;
                    if (mc <= 0) continue;
                    if (mc < rlim) rlim = mc;
                }
                const double * HAPLA_RESTRICT pa0 = A + (i0 + r + 0) * N;
                const double * HAPLA_RESTRICT pa1 = A + (i0 + r + 1) * N;
                const double * HAPLA_RESTRICT pa2 = A + (i0 + r + 2) * N;
                const double * HAPLA_RESTRICT pa3 = A + (i0 + r + 3) * N;
                int64_t c = 0;
                for (; c + 6 <= rlim; c += 6) {
                    const double * HAPLA_RESTRICT pb0 = B + (j0 + c + 0) * N;
                    const double * HAPLA_RESTRICT pb1 = B + (j0 + c + 1) * N;
                    const double * HAPLA_RESTRICT pb2 = B + (j0 + c + 2) * N;
                    const double * HAPLA_RESTRICT pb3 = B + (j0 + c + 3) * N;
                    const double * HAPLA_RESTRICT pb4 = B + (j0 + c + 4) * N;
                    const double * HAPLA_RESTRICT pb5 = B + (j0 + c + 5) * N;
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
                    for (int64_t k = k0; k < k1; k += 8) {
                        __m512d b0 = _mm512_loadu_pd(pb0 + k);
                        __m512d b1 = _mm512_loadu_pd(pb1 + k);
                        __m512d b2 = _mm512_loadu_pd(pb2 + k);
                        __m512d b3 = _mm512_loadu_pd(pb3 + k);
                        __m512d b4 = _mm512_loadu_pd(pb4 + k);
                        __m512d b5 = _mm512_loadu_pd(pb5 + k);
                        __m512d a = _mm512_loadu_pd(pa0 + k);
                        s00 = _mm512_fmadd_pd(a, b0, s00); s01 = _mm512_fmadd_pd(a, b1, s01);
                        s02 = _mm512_fmadd_pd(a, b2, s02); s03 = _mm512_fmadd_pd(a, b3, s03);
                        s04 = _mm512_fmadd_pd(a, b4, s04); s05 = _mm512_fmadd_pd(a, b5, s05);
                        a = _mm512_loadu_pd(pa1 + k);
                        s10 = _mm512_fmadd_pd(a, b0, s10); s11 = _mm512_fmadd_pd(a, b1, s11);
                        s12 = _mm512_fmadd_pd(a, b2, s12); s13 = _mm512_fmadd_pd(a, b3, s13);
                        s14 = _mm512_fmadd_pd(a, b4, s14); s15 = _mm512_fmadd_pd(a, b5, s15);
                        a = _mm512_loadu_pd(pa2 + k);
                        s20 = _mm512_fmadd_pd(a, b0, s20); s21 = _mm512_fmadd_pd(a, b1, s21);
                        s22 = _mm512_fmadd_pd(a, b2, s22); s23 = _mm512_fmadd_pd(a, b3, s23);
                        s24 = _mm512_fmadd_pd(a, b4, s24); s25 = _mm512_fmadd_pd(a, b5, s25);
                        a = _mm512_loadu_pd(pa3 + k);
                        s30 = _mm512_fmadd_pd(a, b0, s30); s31 = _mm512_fmadd_pd(a, b1, s31);
                        s32 = _mm512_fmadd_pd(a, b2, s32); s33 = _mm512_fmadd_pd(a, b3, s33);
                        s34 = _mm512_fmadd_pd(a, b4, s34); s35 = _mm512_fmadd_pd(a, b5, s35);
                    }
                    acc[r + 0][c + 0] += hapla_hsum512_pd(s00);
                    acc[r + 0][c + 1] += hapla_hsum512_pd(s01);
                    acc[r + 0][c + 2] += hapla_hsum512_pd(s02);
                    acc[r + 0][c + 3] += hapla_hsum512_pd(s03);
                    acc[r + 0][c + 4] += hapla_hsum512_pd(s04);
                    acc[r + 0][c + 5] += hapla_hsum512_pd(s05);
                    acc[r + 1][c + 0] += hapla_hsum512_pd(s10);
                    acc[r + 1][c + 1] += hapla_hsum512_pd(s11);
                    acc[r + 1][c + 2] += hapla_hsum512_pd(s12);
                    acc[r + 1][c + 3] += hapla_hsum512_pd(s13);
                    acc[r + 1][c + 4] += hapla_hsum512_pd(s14);
                    acc[r + 1][c + 5] += hapla_hsum512_pd(s15);
                    acc[r + 2][c + 0] += hapla_hsum512_pd(s20);
                    acc[r + 2][c + 1] += hapla_hsum512_pd(s21);
                    acc[r + 2][c + 2] += hapla_hsum512_pd(s22);
                    acc[r + 2][c + 3] += hapla_hsum512_pd(s23);
                    acc[r + 2][c + 4] += hapla_hsum512_pd(s24);
                    acc[r + 2][c + 5] += hapla_hsum512_pd(s25);
                    acc[r + 3][c + 0] += hapla_hsum512_pd(s30);
                    acc[r + 3][c + 1] += hapla_hsum512_pd(s31);
                    acc[r + 3][c + 2] += hapla_hsum512_pd(s32);
                    acc[r + 3][c + 3] += hapla_hsum512_pd(s33);
                    acc[r + 3][c + 4] += hapla_hsum512_pd(s34);
                    acc[r + 3][c + 5] += hapla_hsum512_pd(s35);
                }
                for (; c < rlim; ++c) {
                    const double * HAPLA_RESTRICT pb0 = B + (j0 + c) * N;
                    __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
                    __m512d s2 = _mm512_setzero_pd(), s3 = _mm512_setzero_pd();
                    for (int64_t k = k0; k < k1; k += 8) {
                        __m512d b0 = _mm512_loadu_pd(pb0 + k);
                        s0 = _mm512_fmadd_pd(_mm512_loadu_pd(pa0 + k), b0, s0);
                        s1 = _mm512_fmadd_pd(_mm512_loadu_pd(pa1 + k), b0, s1);
                        s2 = _mm512_fmadd_pd(_mm512_loadu_pd(pa2 + k), b0, s2);
                        s3 = _mm512_fmadd_pd(_mm512_loadu_pd(pa3 + k), b0, s3);
                    }
                    acc[r + 0][c] += hapla_hsum512_pd(s0);
                    acc[r + 1][c] += hapla_hsum512_pd(s1);
                    acc[r + 2][c] += hapla_hsum512_pd(s2);
                    acc[r + 3][c] += hapla_hsum512_pd(s3);
                }
            }
            for (; r < ni; ++r) {
                int64_t rlim = nj;
                if (diag_off >= 0) {
                    int64_t mc = diag_off + (i0 + r) - col_off - j0 + 1;
                    if (mc <= 0) continue;
                    if (mc < rlim) rlim = mc;
                }
                const double * HAPLA_RESTRICT pa = A + (i0 + r) * N;
                for (int64_t c = 0; c < rlim; ++c) {
                    const double * HAPLA_RESTRICT pb = B + (j0 + c) * N;
                    __m512d s = _mm512_setzero_pd();
                    for (int64_t k = k0; k < k1; k += 8) {
                        s = _mm512_fmadd_pd(_mm512_loadu_pd(pa + k), _mm512_loadu_pd(pb + k), s);
                    }
                    acc[r][c] += hapla_hsum512_pd(s);
                }
            }
        }
        for (int64_t r = 0; r < ni; ++r) {
            int64_t row = i0 + r;
            float * HAPLA_RESTRICT dst = out + row * ld + col_off + j0;
            int64_t clim = nj;
            if (diag_off >= 0) {
                int64_t max_c = diag_off + row - col_off - j0 + 1;
                if (max_c < clim) clim = max_c;
            }
            if (clim <= 0) continue;
            const double * HAPLA_RESTRICT pa = (n8 < N) ? (A + row * N) : NULL;
            for (int64_t c = 0; c < clim; ++c) {
                double d = acc[r][c];
                if (pa != NULL) {
                    const double * HAPLA_RESTRICT pb = B + (j0 + c) * N;
                    for (int64_t k = n8; k < N; ++k) d += pa[k] * pb[k];
                }
                dst[c] = (float)(d * scale);
            }
        }
    }
    #endif

    #if HAPLA_AVX2_FMA
    HAPLA_TARGET_AVX2_FMA_INL
    static inline HAPLA_ALWAYS_INLINE double hapla_hsum256_pd(__m256d v) {
        __m128d t = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
        return _mm_cvtsd_f64(_mm_add_sd(t, _mm_unpackhi_pd(t, t)));
    }

    HAPLA_TARGET_AVX2_FMA
    static void hapla_gram_tile_avx2(
        const double * HAPLA_RESTRICT A,
        const double * HAPLA_RESTRICT B,
        float * HAPLA_RESTRICT out,
        int64_t i0,
        int64_t ni,
        int64_t j0,
        int64_t nj,
        int64_t N,
        int64_t ld,
        int64_t col_off,
        int64_t diag_off,
        double scale
    ) {
        double acc[32][24];
        for (int64_t r = 0; r < ni; ++r) {
            for (int64_t c = 0; c < nj; ++c) acc[r][c] = 0.0;
        }
        int64_t n4 = N & ~((int64_t)3);
        for (int64_t k0 = 0; k0 < n4; k0 += 512) {
            int64_t k1 = (k0 + 512 < n4) ? (k0 + 512) : n4;
            int64_t r = 0;
            for (; r + 4 <= ni; r += 4) {
                int64_t rlim = nj;
                if (diag_off >= 0) {
                    int64_t mc = diag_off + (i0 + r + 3) - col_off - j0 + 1;
                    if (mc <= 0) continue;
                    if (mc < rlim) rlim = mc;
                }
                const double * HAPLA_RESTRICT pa0 = A + (i0 + r + 0) * N;
                const double * HAPLA_RESTRICT pa1 = A + (i0 + r + 1) * N;
                const double * HAPLA_RESTRICT pa2 = A + (i0 + r + 2) * N;
                const double * HAPLA_RESTRICT pa3 = A + (i0 + r + 3) * N;
                int64_t c = 0;
                for (; c + 3 <= rlim; c += 3) {
                    const double * HAPLA_RESTRICT pb0 = B + (j0 + c + 0) * N;
                    const double * HAPLA_RESTRICT pb1 = B + (j0 + c + 1) * N;
                    const double * HAPLA_RESTRICT pb2 = B + (j0 + c + 2) * N;
                    __m256d s00 = _mm256_setzero_pd(), s01 = _mm256_setzero_pd(), s02 = _mm256_setzero_pd();
                    __m256d s10 = _mm256_setzero_pd(), s11 = _mm256_setzero_pd(), s12 = _mm256_setzero_pd();
                    __m256d s20 = _mm256_setzero_pd(), s21 = _mm256_setzero_pd(), s22 = _mm256_setzero_pd();
                    __m256d s30 = _mm256_setzero_pd(), s31 = _mm256_setzero_pd(), s32 = _mm256_setzero_pd();
                    for (int64_t k = k0; k < k1; k += 4) {
                        __m256d b0 = _mm256_loadu_pd(pb0 + k);
                        __m256d b1 = _mm256_loadu_pd(pb1 + k);
                        __m256d b2 = _mm256_loadu_pd(pb2 + k);
                        __m256d a = _mm256_loadu_pd(pa0 + k);
                        s00 = _mm256_fmadd_pd(a, b0, s00);
                        s01 = _mm256_fmadd_pd(a, b1, s01);
                        s02 = _mm256_fmadd_pd(a, b2, s02);
                        a = _mm256_loadu_pd(pa1 + k);
                        s10 = _mm256_fmadd_pd(a, b0, s10);
                        s11 = _mm256_fmadd_pd(a, b1, s11);
                        s12 = _mm256_fmadd_pd(a, b2, s12);
                        a = _mm256_loadu_pd(pa2 + k);
                        s20 = _mm256_fmadd_pd(a, b0, s20);
                        s21 = _mm256_fmadd_pd(a, b1, s21);
                        s22 = _mm256_fmadd_pd(a, b2, s22);
                        a = _mm256_loadu_pd(pa3 + k);
                        s30 = _mm256_fmadd_pd(a, b0, s30);
                        s31 = _mm256_fmadd_pd(a, b1, s31);
                        s32 = _mm256_fmadd_pd(a, b2, s32);
                    }
                    acc[r + 0][c + 0] += hapla_hsum256_pd(s00);
                    acc[r + 0][c + 1] += hapla_hsum256_pd(s01);
                    acc[r + 0][c + 2] += hapla_hsum256_pd(s02);
                    acc[r + 1][c + 0] += hapla_hsum256_pd(s10);
                    acc[r + 1][c + 1] += hapla_hsum256_pd(s11);
                    acc[r + 1][c + 2] += hapla_hsum256_pd(s12);
                    acc[r + 2][c + 0] += hapla_hsum256_pd(s20);
                    acc[r + 2][c + 1] += hapla_hsum256_pd(s21);
                    acc[r + 2][c + 2] += hapla_hsum256_pd(s22);
                    acc[r + 3][c + 0] += hapla_hsum256_pd(s30);
                    acc[r + 3][c + 1] += hapla_hsum256_pd(s31);
                    acc[r + 3][c + 2] += hapla_hsum256_pd(s32);
                }
                for (; c < rlim; ++c) {
                    const double * HAPLA_RESTRICT pb0 = B + (j0 + c) * N;
                    __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
                    __m256d s2 = _mm256_setzero_pd(), s3 = _mm256_setzero_pd();
                    for (int64_t k = k0; k < k1; k += 4) {
                        __m256d b0 = _mm256_loadu_pd(pb0 + k);
                        s0 = _mm256_fmadd_pd(_mm256_loadu_pd(pa0 + k), b0, s0);
                        s1 = _mm256_fmadd_pd(_mm256_loadu_pd(pa1 + k), b0, s1);
                        s2 = _mm256_fmadd_pd(_mm256_loadu_pd(pa2 + k), b0, s2);
                        s3 = _mm256_fmadd_pd(_mm256_loadu_pd(pa3 + k), b0, s3);
                    }
                    acc[r + 0][c] += hapla_hsum256_pd(s0);
                    acc[r + 1][c] += hapla_hsum256_pd(s1);
                    acc[r + 2][c] += hapla_hsum256_pd(s2);
                    acc[r + 3][c] += hapla_hsum256_pd(s3);
                }
            }
            for (; r < ni; ++r) {
                int64_t rlim = nj;
                if (diag_off >= 0) {
                    int64_t mc = diag_off + (i0 + r) - col_off - j0 + 1;
                    if (mc <= 0) continue;
                    if (mc < rlim) rlim = mc;
                }
                const double * HAPLA_RESTRICT pa = A + (i0 + r) * N;
                for (int64_t c = 0; c < rlim; ++c) {
                    const double * HAPLA_RESTRICT pb = B + (j0 + c) * N;
                    __m256d s = _mm256_setzero_pd();
                    for (int64_t k = k0; k < k1; k += 4) {
                        s = _mm256_fmadd_pd(_mm256_loadu_pd(pa + k), _mm256_loadu_pd(pb + k), s);
                    }
                    acc[r][c] += hapla_hsum256_pd(s);
                }
            }
        }
        for (int64_t r = 0; r < ni; ++r) {
            int64_t row = i0 + r;
            float * HAPLA_RESTRICT dst = out + row * ld + col_off + j0;
            int64_t clim = nj;
            if (diag_off >= 0) {
                int64_t max_c = diag_off + row - col_off - j0 + 1;
                if (max_c < clim) clim = max_c;
            }
            if (clim <= 0) continue;
            const double * HAPLA_RESTRICT pa = (n4 < N) ? (A + row * N) : NULL;
            for (int64_t c = 0; c < clim; ++c) {
                double d = acc[r][c];
                if (pa != NULL) {
                    const double * HAPLA_RESTRICT pb = B + (j0 + c) * N;
                    for (int64_t k = n4; k < N; ++k) d += pa[k] * pb[k];
                }
                dst[c] = (float)(d * scale);
            }
        }
    }
    #endif

    static inline void hapla_gram_tile(
        const double * HAPLA_RESTRICT A,
        const double * HAPLA_RESTRICT B,
        float * HAPLA_RESTRICT out,
        int64_t i0,
        int64_t ni,
        int64_t j0,
        int64_t nj,
        int64_t N,
        int64_t ld,
        int64_t col_off,
        int64_t diag_off,
        double scale,
        int simd_lvl
    ) {
        if (N == 0) {
            for (int64_t r = 0; r < ni; ++r) {
                int64_t row = i0 + r;
                float * HAPLA_RESTRICT dst = out + row * ld + col_off + j0;
                int64_t clim = nj;
                if (diag_off >= 0) {
                    int64_t max_c = diag_off + row - col_off - j0 + 1;
                    if (max_c < clim) clim = max_c;
                }
                for (int64_t c = 0; c < clim; ++c) dst[c] = 0.0f;
            }
            return;
        }
        #if HAPLA_AVX512
        if (simd_lvl >= 2 && N >= 8) {
            hapla_gram_tile_avx512(A, B, out, i0, ni, j0, nj, N, ld, col_off, diag_off, scale);
            return;
        }
        #endif
        #if HAPLA_AVX2_FMA
        if (simd_lvl >= 1) {
            hapla_gram_tile_avx2(A, B, out, i0, ni, j0, nj, N, ld, col_off, diag_off, scale);
            return;
        }
        #else
        (void)simd_lvl;
        #endif
        #if HAPLA_NEON
        double acc[32][24];
        for (int64_t r = 0; r < ni; ++r) {
            for (int64_t c = 0; c < nj; ++c) acc[r][c] = 0.0;
        }
        int64_t n2 = N & ~((int64_t)1);
        for (int64_t k0 = 0; k0 < n2; k0 += 512) {
            int64_t k1 = (k0 + 512 < n2) ? (k0 + 512) : n2;
            int64_t r = 0;
            for (; r + 4 <= ni; r += 4) {
                int64_t rlim = nj;
                if (diag_off >= 0) {
                    int64_t mc = diag_off + (i0 + r + 3) - col_off - j0 + 1;
                    if (mc <= 0) continue;
                    if (mc < rlim) rlim = mc;
                }
                const double * HAPLA_RESTRICT pa0 = A + (i0 + r + 0) * N;
                const double * HAPLA_RESTRICT pa1 = A + (i0 + r + 1) * N;
                const double * HAPLA_RESTRICT pa2 = A + (i0 + r + 2) * N;
                const double * HAPLA_RESTRICT pa3 = A + (i0 + r + 3) * N;
                int64_t c = 0;
                for (; c + 4 <= rlim; c += 4) {
                    const double * HAPLA_RESTRICT pb0 = B + (j0 + c + 0) * N;
                    const double * HAPLA_RESTRICT pb1 = B + (j0 + c + 1) * N;
                    const double * HAPLA_RESTRICT pb2 = B + (j0 + c + 2) * N;
                    const double * HAPLA_RESTRICT pb3 = B + (j0 + c + 3) * N;
                    float64x2_t z = vdupq_n_f64(0.0);
                    float64x2_t s00 = z, s01 = z, s02 = z, s03 = z;
                    float64x2_t s10 = z, s11 = z, s12 = z, s13 = z;
                    float64x2_t s20 = z, s21 = z, s22 = z, s23 = z;
                    float64x2_t s30 = z, s31 = z, s32 = z, s33 = z;
                    for (int64_t k = k0; k < k1; k += 2) {
                        float64x2_t b0 = vld1q_f64(pb0 + k);
                        float64x2_t b1 = vld1q_f64(pb1 + k);
                        float64x2_t b2 = vld1q_f64(pb2 + k);
                        float64x2_t b3 = vld1q_f64(pb3 + k);
                        float64x2_t a = vld1q_f64(pa0 + k);
                        s00 = vfmaq_f64(s00, a, b0); s01 = vfmaq_f64(s01, a, b1);
                        s02 = vfmaq_f64(s02, a, b2); s03 = vfmaq_f64(s03, a, b3);
                        a = vld1q_f64(pa1 + k);
                        s10 = vfmaq_f64(s10, a, b0); s11 = vfmaq_f64(s11, a, b1);
                        s12 = vfmaq_f64(s12, a, b2); s13 = vfmaq_f64(s13, a, b3);
                        a = vld1q_f64(pa2 + k);
                        s20 = vfmaq_f64(s20, a, b0); s21 = vfmaq_f64(s21, a, b1);
                        s22 = vfmaq_f64(s22, a, b2); s23 = vfmaq_f64(s23, a, b3);
                        a = vld1q_f64(pa3 + k);
                        s30 = vfmaq_f64(s30, a, b0); s31 = vfmaq_f64(s31, a, b1);
                        s32 = vfmaq_f64(s32, a, b2); s33 = vfmaq_f64(s33, a, b3);
                    }
                    acc[r + 0][c + 0] += vaddvq_f64(s00); acc[r + 0][c + 1] += vaddvq_f64(s01);
                    acc[r + 0][c + 2] += vaddvq_f64(s02); acc[r + 0][c + 3] += vaddvq_f64(s03);
                    acc[r + 1][c + 0] += vaddvq_f64(s10); acc[r + 1][c + 1] += vaddvq_f64(s11);
                    acc[r + 1][c + 2] += vaddvq_f64(s12); acc[r + 1][c + 3] += vaddvq_f64(s13);
                    acc[r + 2][c + 0] += vaddvq_f64(s20); acc[r + 2][c + 1] += vaddvq_f64(s21);
                    acc[r + 2][c + 2] += vaddvq_f64(s22); acc[r + 2][c + 3] += vaddvq_f64(s23);
                    acc[r + 3][c + 0] += vaddvq_f64(s30); acc[r + 3][c + 1] += vaddvq_f64(s31);
                    acc[r + 3][c + 2] += vaddvq_f64(s32); acc[r + 3][c + 3] += vaddvq_f64(s33);
                }
                for (; c < rlim; ++c) {
                    const double * HAPLA_RESTRICT pb0 = B + (j0 + c) * N;
                    float64x2_t z = vdupq_n_f64(0.0);
                    float64x2_t s0 = z, s1 = z, s2 = z, s3 = z;
                    for (int64_t k = k0; k < k1; k += 2) {
                        float64x2_t b0 = vld1q_f64(pb0 + k);
                        s0 = vfmaq_f64(s0, vld1q_f64(pa0 + k), b0);
                        s1 = vfmaq_f64(s1, vld1q_f64(pa1 + k), b0);
                        s2 = vfmaq_f64(s2, vld1q_f64(pa2 + k), b0);
                        s3 = vfmaq_f64(s3, vld1q_f64(pa3 + k), b0);
                    }
                    acc[r + 0][c] += vaddvq_f64(s0); acc[r + 1][c] += vaddvq_f64(s1);
                    acc[r + 2][c] += vaddvq_f64(s2); acc[r + 3][c] += vaddvq_f64(s3);
                }
            }
            for (; r < ni; ++r) {
                int64_t rlim = nj;
                if (diag_off >= 0) {
                    int64_t mc = diag_off + (i0 + r) - col_off - j0 + 1;
                    if (mc <= 0) continue;
                    if (mc < rlim) rlim = mc;
                }
                const double * HAPLA_RESTRICT pa = A + (i0 + r) * N;
                for (int64_t c = 0; c < rlim; ++c) {
                    const double * HAPLA_RESTRICT pb = B + (j0 + c) * N;
                    float64x2_t s = vdupq_n_f64(0.0);
                    for (int64_t k = k0; k < k1; k += 2) {
                        s = vfmaq_f64(s, vld1q_f64(pa + k), vld1q_f64(pb + k));
                    }
                    acc[r][c] += vaddvq_f64(s);
                }
            }
        }
        for (int64_t r = 0; r < ni; ++r) {
            int64_t row = i0 + r;
            float * HAPLA_RESTRICT dst = out + row * ld + col_off + j0;
            int64_t clim = nj;
            if (diag_off >= 0) {
                int64_t max_c = diag_off + row - col_off - j0 + 1;
                if (max_c < clim) clim = max_c;
            }
            if (clim <= 0) continue;
            const double * HAPLA_RESTRICT pa = (N & 1) ? (A + row * N) : NULL;
            for (int64_t c = 0; c < clim; ++c) {
                double d = acc[r][c];
                if (pa != NULL) d += pa[N - 1] * B[(j0 + c) * N + (N - 1)];
                dst[c] = (float)(d * scale);
            }
        }
        #else
        double acc[32][24];
        for (int64_t r = 0; r < ni; ++r) {
            for (int64_t c = 0; c < nj; ++c) acc[r][c] = 0.0;
        }
        for (int64_t k0 = 0; k0 < N; k0 += 512) {
            int64_t k1 = (k0 + 512 < N) ? (k0 + 512) : N;
            int64_t r = 0;
            for (; r + 4 <= ni; r += 4) {
                int64_t rlim = nj;
                if (diag_off >= 0) {
                    int64_t mc = diag_off + (i0 + r + 3) - col_off - j0 + 1;
                    if (mc <= 0) continue;
                    if (mc < rlim) rlim = mc;
                }
                const double * HAPLA_RESTRICT pa0 = A + (i0 + r + 0) * N;
                const double * HAPLA_RESTRICT pa1 = A + (i0 + r + 1) * N;
                const double * HAPLA_RESTRICT pa2 = A + (i0 + r + 2) * N;
                const double * HAPLA_RESTRICT pa3 = A + (i0 + r + 3) * N;
                int64_t c = 0;
                for (; c + 4 <= rlim; c += 4) {
                    const double * HAPLA_RESTRICT pb0 = B + (j0 + c + 0) * N;
                    const double * HAPLA_RESTRICT pb1 = B + (j0 + c + 1) * N;
                    const double * HAPLA_RESTRICT pb2 = B + (j0 + c + 2) * N;
                    const double * HAPLA_RESTRICT pb3 = B + (j0 + c + 3) * N;
                    double s00 = acc[r + 0][c + 0], s01 = acc[r + 0][c + 1];
                    double s02 = acc[r + 0][c + 2], s03 = acc[r + 0][c + 3];
                    double s10 = acc[r + 1][c + 0], s11 = acc[r + 1][c + 1];
                    double s12 = acc[r + 1][c + 2], s13 = acc[r + 1][c + 3];
                    double s20 = acc[r + 2][c + 0], s21 = acc[r + 2][c + 1];
                    double s22 = acc[r + 2][c + 2], s23 = acc[r + 2][c + 3];
                    double s30 = acc[r + 3][c + 0], s31 = acc[r + 3][c + 1];
                    double s32 = acc[r + 3][c + 2], s33 = acc[r + 3][c + 3];
                    for (int64_t k = k0; k < k1; ++k) {
                        double a0 = pa0[k], a1 = pa1[k], a2 = pa2[k], a3 = pa3[k];
                        double b0 = pb0[k], b1 = pb1[k], b2 = pb2[k], b3 = pb3[k];
                        s00 += a0 * b0; s01 += a0 * b1; s02 += a0 * b2; s03 += a0 * b3;
                        s10 += a1 * b0; s11 += a1 * b1; s12 += a1 * b2; s13 += a1 * b3;
                        s20 += a2 * b0; s21 += a2 * b1; s22 += a2 * b2; s23 += a2 * b3;
                        s30 += a3 * b0; s31 += a3 * b1; s32 += a3 * b2; s33 += a3 * b3;
                    }
                    acc[r + 0][c + 0] = s00; acc[r + 0][c + 1] = s01;
                    acc[r + 0][c + 2] = s02; acc[r + 0][c + 3] = s03;
                    acc[r + 1][c + 0] = s10; acc[r + 1][c + 1] = s11;
                    acc[r + 1][c + 2] = s12; acc[r + 1][c + 3] = s13;
                    acc[r + 2][c + 0] = s20; acc[r + 2][c + 1] = s21;
                    acc[r + 2][c + 2] = s22; acc[r + 2][c + 3] = s23;
                    acc[r + 3][c + 0] = s30; acc[r + 3][c + 1] = s31;
                    acc[r + 3][c + 2] = s32; acc[r + 3][c + 3] = s33;
                }
                for (; c < rlim; ++c) {
                    const double * HAPLA_RESTRICT pb0 = B + (j0 + c) * N;
                    double s0 = acc[r + 0][c], s1 = acc[r + 1][c];
                    double s2 = acc[r + 2][c], s3 = acc[r + 3][c];
                    for (int64_t k = k0; k < k1; ++k) {
                        double b0 = pb0[k];
                        s0 += pa0[k] * b0; s1 += pa1[k] * b0;
                        s2 += pa2[k] * b0; s3 += pa3[k] * b0;
                    }
                    acc[r + 0][c] = s0; acc[r + 1][c] = s1;
                    acc[r + 2][c] = s2; acc[r + 3][c] = s3;
                }
            }
            for (; r < ni; ++r) {
                int64_t rlim = nj;
                if (diag_off >= 0) {
                    int64_t mc = diag_off + (i0 + r) - col_off - j0 + 1;
                    if (mc <= 0) continue;
                    if (mc < rlim) rlim = mc;
                }
                const double * HAPLA_RESTRICT pa = A + (i0 + r) * N;
                for (int64_t c = 0; c < rlim; ++c) {
                    const double * HAPLA_RESTRICT pb = B + (j0 + c) * N;
                    double s = acc[r][c];
                    for (int64_t k = k0; k < k1; ++k) s += pa[k] * pb[k];
                    acc[r][c] = s;
                }
            }
        }
        for (int64_t r = 0; r < ni; ++r) {
            int64_t row = i0 + r;
            float * HAPLA_RESTRICT dst = out + row * ld + col_off + j0;
            int64_t clim = nj;
            if (diag_off >= 0) {
                int64_t max_c = diag_off + row - col_off - j0 + 1;
                if (max_c < clim) clim = max_c;
            }
            for (int64_t c = 0; c < clim; ++c) {
                dst[c] = (float)(acc[r][c] * scale);
            }
        }
        #endif
    }

    static void hapla_gram_block_f32(
        const double * HAPLA_RESTRICT A,
        const double * HAPLA_RESTRICT B,
        float * HAPLA_RESTRICT out,
        int64_t M,
        int64_t P,
        int64_t N,
        int64_t ld,
        int64_t col_off,
        int64_t diag_off,
        double scale,
        int threads,
        int simd_lvl
    ) {
        if (M <= 0 || P <= 0) return;
        if (diag_off >= 0 && diag_off >= col_off + P - 1) diag_off = -1;
        int64_t n_bi = (M + 31) / 32;
        int64_t n_bj = (P + 23) / 24;
        int64_t n_tiles = n_bi * n_bj;
        int nt = threads;
        #ifdef _OPENMP
        int max_t = omp_get_max_threads();
        if (nt <= 0 || nt > max_t) nt = max_t;
        int tlim = omp_get_thread_limit();
        if (tlim > 0 && nt > tlim) nt = tlim;
        #endif
        if (nt < 1) nt = 1;
        int use_par = (nt > 1 && n_tiles > 1 && (double)M * (double)P * (double)(N > 0 ? N : 1) >= 65536.0);
        if (use_par) {
            #pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
            for (int64_t t = 0; t < n_tiles; ++t) {
                int64_t bj = t / n_bi;
                int64_t bi = t - bj * n_bi;
                int64_t i0 = bi * 32;
                int64_t ni = (M - i0 < 32) ? (M - i0) : 32;
                int64_t j0 = bj * 24;
                int64_t nj = (P - j0 < 24) ? (P - j0) : 24;
                if (diag_off >= 0) {
                    int64_t max_c = diag_off + i0 + ni - 1 - col_off - j0 + 1;
                    if (max_c <= 0) continue;
                    if (max_c < nj) nj = max_c;
                }
                hapla_gram_tile(
                    A, B, out, i0, ni, j0, nj, N, ld, col_off, diag_off, scale, simd_lvl
                );
            }
        } else {
            for (int64_t t = 0; t < n_tiles; ++t) {
                int64_t bj = t / n_bi;
                int64_t bi = t - bj * n_bi;
                int64_t i0 = bi * 32;
                int64_t ni = (M - i0 < 32) ? (M - i0) : 32;
                int64_t j0 = bj * 24;
                int64_t nj = (P - j0 < 24) ? (P - j0) : 24;
                if (diag_off >= 0) {
                    int64_t max_c = diag_off + i0 + ni - 1 - col_off - j0 + 1;
                    if (max_c <= 0) continue;
                    if (max_c < nj) nj = max_c;
                }
                hapla_gram_tile(
                    A, B, out, i0, ni, j0, nj, N, ld, col_off, diag_off, scale, simd_lvl
                );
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
        const u32* rank32, const u32* inv, int cap, int bins, int threads, FILE** files,
        i64* count, i64* out_total, i64* out_tied,
    ) noexcept nogil
    void hapla_pbwt_matches_batch(
        i64 n_jobs, const u8* const* Z_ptrs, const i64* W_arr, i64 H,
        const u8* const* cut_ptrs, const u8* const* info_ptrs,
        const u32* rank32, const u32* inv, int cap, int bins, int threads,
        const char* const* fpaths, i64* const* cnt_ptrs,
        i64* totals, i64* tieds, int* errs,
    ) noexcept nogil
    void hapla_gram_block_f32(
        const f64* A, const f64* B, f32* out,
        i64 M, i64 P, i64 N, i64 ld, i64 col_off, i64 diag_off,
        f64 scale, int threads, int simd_lvl,
    ) noexcept nogil
    f64 hapla_paint_hap(
        const u32* seg, const f64* x, const f64* left, const f64* right,
        i64 W, i64 beg, i64 end, f64* den, f64* val, int use_avx2,
    ) noexcept nogil
    void hapla_sparse_product_row(
        const u32* col, const f64* val, i64 beg, i64 end,
        const f64* Q, f64* oi, i64 L, int use_avx2,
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


### Stream set-maximal matches with bounded scratch and optional window parallelism
def matches(
    const u8[:, ::1] Z,
    const u8[::1] cut,
    const u8[::1] info,
    const i64[::1] rank,
    i64 cap,
    bytes path,
    int bins = 1,
    int threads = 1,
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
            cap_i, bins, threads, &files[0], &count[0], &total, &tied,
        )
        for i in range(bins):
            if fclose(files[i]) != 0 and not error:
                error = 1
    if error == -2:
        raise MemoryError("Cannot allocate sharing match workspace")
    if error:
        raise OSError("Cannot write sharing match cache")
    return np.asarray(count), total, tied


### Stream set-maximal matches across chromosomes inside one OpenMP team
def matchesBatch(
    jobs,
    const i64[::1] rank,
    i64 cap,
    int bins = 1,
    int threads = 1,
):
    cdef:
        i64 n_jobs = len(jobs), H = rank.shape[0], j, b, W
        int cap_i, err = 0
        const u8[:, ::1] Z_v
        const u8[::1] cut_v, info_v
        i64[::1] cnt_v
        bytes path_b, bin_b
        const u8** z_ptrs = NULL
        const u8** cut_ptrs = NULL
        const u8** info_ptrs = NULL
        i64* w_arr = NULL
        const char** fpaths = NULL
        i64** cnt_ptrs = NULL
        i64* totals = NULL
        i64* tieds = NULL
        int* errs = NULL
    if n_jobs == 0:
        return []
    if H < 4 or H % 2 or H >= 2**31 - 2 or cap < 1:
        raise ValueError("Sharing requires positive windows, matches, and at least two samples")
    if bins < 1 or bins > 32:
        raise ValueError("Sharing cache requires 1..32 partitions")
    if not np.array_equal(np.sort(rank), np.arange(H)):
        raise ValueError("Sharing priorities must be a permutation")
    cdef:
        u32[::1] rank32 = np.asarray(rank, dtype=np.uint32)
        u32[::1] inv = np.argsort(rank).astype(np.uint32)
    cap_i = <int>min(cap, H - 2)
    keep_views = []
    bin_paths = []
    counts = [np.zeros(H, np.int64) for _ in range(n_jobs)]
    z_ptrs = <const u8**>malloc(<size_t>n_jobs * sizeof(u8*))
    cut_ptrs = <const u8**>malloc(<size_t>n_jobs * sizeof(u8*))
    info_ptrs = <const u8**>malloc(<size_t>n_jobs * sizeof(u8*))
    w_arr = <i64*>malloc(<size_t>n_jobs * sizeof(i64))
    fpaths = <const char**>malloc(<size_t>(n_jobs * bins) * sizeof(char*))
    cnt_ptrs = <i64**>malloc(<size_t>n_jobs * sizeof(i64*))
    totals = <i64*>malloc(<size_t>n_jobs * sizeof(i64))
    tieds = <i64*>malloc(<size_t>n_jobs * sizeof(i64))
    errs = <int*>malloc(<size_t>n_jobs * sizeof(int))
    if (
        z_ptrs == NULL or cut_ptrs == NULL or info_ptrs == NULL or w_arr == NULL
        or fpaths == NULL or cnt_ptrs == NULL or totals == NULL or tieds == NULL or errs == NULL
    ):
        free(z_ptrs); free(cut_ptrs); free(info_ptrs); free(w_arr)
        free(fpaths); free(cnt_ptrs); free(totals); free(tieds); free(errs)
        raise MemoryError("Cannot allocate sharing batch table")
    try:
        for j in range(n_jobs):
            Z_obj, cut_obj, info_obj, path_b = jobs[j]
            Z_v = Z_obj
            cut_v = cut_obj
            info_v = info_obj
            W = Z_v.shape[0]
            if W < 1 or Z_v.shape[1] != H or W >= 2**31 - 2:
                raise ValueError(
                    "Sharing requires positive windows, matches, and at least two samples"
                )
            if cut_v.shape[0] != W or info_v.shape[0] != W:
                raise ValueError("Invalid sharing index dimensions")
            keep_views.append((Z_v, cut_v, info_v))
            z_ptrs[j] = &Z_v[0, 0]
            cut_ptrs[j] = &cut_v[0]
            info_ptrs[j] = &info_v[0]
            w_arr[j] = W
            cnt_v = counts[j]
            cnt_ptrs[j] = &cnt_v[0]
            totals[j] = 0
            tieds[j] = 0
            errs[j] = 0
            for b in range(bins):
                bin_b = path_b if bins == 1 else path_b + b"." + str(b).encode()
                bin_paths.append(bin_b)
                fpaths[j * bins + b] = bin_b
        if len(set(bin_paths)) != len(bin_paths):
            raise ValueError("Sharing batch cache paths must be unique")
        with nogil:
            hapla_pbwt_matches_batch(
                n_jobs, z_ptrs, w_arr, H, cut_ptrs, info_ptrs, &rank32[0], &inv[0],
                cap_i, bins, threads, fpaths, cnt_ptrs, totals, tieds, errs,
            )
        for j in range(n_jobs):
            if errs[j] == -2:
                err = -2
                break
            if errs[j] and not err:
                err = errs[j]
        if err == -2:
            raise MemoryError("Cannot allocate sharing match workspace")
        if err:
            raise OSError("Cannot write sharing match cache")
        return [(counts[j], totals[j], tieds[j]) for j in range(n_jobs)]
    finally:
        free(z_ptrs); free(cut_ptrs); free(info_ptrs); free(w_arr)
        free(fpaths); free(cnt_ptrs); free(totals); free(tieds); free(errs)


### Group matches by haplotype without sorting
def group(const u32[:, ::1] src, i64[::1] pos, u32[:, ::1] dst):
    cdef:
        i64 e, n = src.shape[0], i, p
        const u32* sp = NULL
        u32* dp = NULL
        i64* pp = NULL
    if src.shape[1] != 4 or dst.shape[1] != 3:
        raise ValueError("Invalid sharing group buffer dimensions")
    if n == 0:
        return
    if dst.shape[0] == 0 or pos.shape[0] == 0:
        raise ValueError("Invalid sharing group buffer dimensions")
    sp = &src[0, 0]
    dp = &dst[0, 0]
    pp = &pos[0]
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
        int nt
        int use_avx2 = hapla_has_avx2_fma()
        f64[:, ::1] wbuf
        f64[::1] total
        const u32* seg_p = NULL
        f64* val_p = NULL
    if (
        ptr.shape[0] < 1 or H % 2 or left.shape[0] != W or right.shape[0] != W
        or (seg.shape[0] > 0 and seg.shape[1] != 3) or val.shape[0] < seg.shape[0]
    ):
        raise ValueError("Invalid sharing paint buffer dimensions")
    if H == 0:
        return np.empty(0, dtype=np.float64)
    if W == 0:
        return np.zeros(H // 2, dtype=np.float64)
    nt = <int>max(<i64>1, min(H, <i64>omp.omp_get_max_threads()))
    wbuf = (
        work if (work is not None and work.shape[0] >= nt and work.shape[1] >= W)
        else np.empty((nt, W))
    )
    total = np.empty(H)
    seg_p = &seg[0, 0] if seg.shape[0] > 0 else NULL
    val_p = &val[0] if val.shape[0] > 0 else NULL
    for h in prange(H, nogil=True, schedule="dynamic", num_threads=nt):
        t = threadid()
        total[h] = hapla_paint_hap(
            seg_p, &x[0], &left[0], &right[0], W, ptr[h], ptr[h + 1], &wbuf[t, 0], val_p, use_avx2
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

    if rows.shape[0] < 1 or first < 0 or (M > 0 and ptr.shape[0] < 2 * M + 1):
        raise ValueError("Invalid sharing compact buffer dimensions")
    rows[0] = 0
    if M == 0:
        return 0

    nt = <int>min(<i64>nt, M)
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
        bint has_nonpos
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

    if (
        rows.shape[0] < 1
        or first < 0
        or (M > 0 and (first > cov.shape[0] or M > cov.shape[0] - first))
    ):
        raise ValueError("Invalid sharing combine buffer dimensions")
    rows[0] = 0
    if M == 0 or C == 0:
        for i in range(M):
            rows[i + 1] = 0
        return 0

    # Single-chromosome columns are already unique per row
    if C == 1:
        ptr, col, val = data[0]
        if ptr.shape[0] < 1 or first > ptr.shape[0] - 1 or M > ptr.shape[0] - 1 - first:
            raise ValueError("Invalid sharing combine pointer length")
        with nogil:
            beg = ptr[first]
            for i in range(M):
                rows[i + 1] = ptr[first + i + 1] - beg
            used = rows[M]
        if used > 0:
            has_nonpos = False
            with nogil:
                for e in range(used):
                    if not (val[beg + e] > 0.0):
                        has_nonpos = True
                        break
            if not has_nonpos:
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
            else:
                used = 0
                with nogil:
                    for i in range(M):
                        inv_cov = cov[first + i]
                        for e in range(ptr[first + i], ptr[first + i + 1]):
                            v = val[e]
                            if not (v > 0.0):
                                continue
                            v /= inv_cov
                            dst[used] = col[e]
                            out[used] = sqrt(v) if root else v
                            used += 1
                        rows[i + 1] = used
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

    keep_views = []
    try:
        for d_idx in range(C):
            ptr, col, val = data[d_idx]
            if ptr.shape[0] < 1 or first > ptr.shape[0] - 1 or M > ptr.shape[0] - 1 - first:
                raise ValueError("Invalid sharing combine pointer length")
            keep_views.append((ptr, col, val))
            ptrs[d_idx] = &ptr[0]
            cols[d_idx] = &col[0] if col.shape[0] > 0 else NULL
            vals[d_idx] = &val[0] if val.shape[0] > 0 else NULL

        nt = <int>min(<i64>nt, M)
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
                            v = vals[d_idx][e]
                            if not (v > 0.0):
                                continue
                            j = cols[d_idx][e]
                            if sums[j] == 0.0:
                                hit[n] = <u32>j
                                n += 1
                            sums[j] += v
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
                    v = vals[d_idx][e]
                    if not (v > 0.0):
                        continue
                    j = cols[d_idx][e]
                    if tsums[tid, j] == 0.0:
                        thit[tid, n] = <u32>j
                        n = n + 1
                    tsums[tid, j] += v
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


### Apply sparse sharing to a narrow sketch with 4-entry row unrolling
def product(
    const i64[::1] ptr,
    const u32[::1] col,
    const f64[::1] val,
    const f64[:, ::1] Q,
    f64[:, ::1] out,
):
    cdef:
        i64 i, N = ptr.shape[0] - 1, L = Q.shape[1]
        int use_avx2 = hapla_has_avx2_fma()
        const u32* col_p = &col[0] if col.shape[0] > 0 else NULL
        const f64* val_p = &val[0] if val.shape[0] > 0 else NULL
    if N == 0 or L == 0 or col.shape[0] == 0:
        return
    for i in prange(N, nogil=True, schedule="guided"):
        hapla_sparse_product_row(
            col_p, val_p, ptr[i], ptr[i + 1], &Q[0, 0], &out[i, 0], L, use_avx2
        )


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
        M, nogil=True, schedule="static", use_threads_if=parallel and M >= 4 and M * N >= 65536
    ):
        memcpy(&out[i, 0], neg_p, <size_t>N * sizeof(f64))
        for e in range(ptr[beg + i], ptr[beg + i + 1]):
            out[i, col[e]] += val[e]


### Compact the lower triangle of a contiguous row tile in place
def pack(f32[:, ::1] X, i64 beg):
    cdef i64 i, n, off = 0, rows_n = X.shape[0], cols_n = X.shape[1]
    if beg < 0 or (rows_n > 0 and (beg > cols_n or rows_n > cols_n - beg)):
        raise ValueError("Invalid sharing pack dimensions")
    if rows_n == 0:
        return 0
    with nogil:
        for i in range(rows_n):
            n = beg + i + 1
            memmove(&X[0, 0] + off, &X[i, 0], <size_t>n * sizeof(f32))
            off += n
    return off


### Compute a scaled float32 Gram block inside the existing OpenMP team
def gramBlock(
    const f64[:, ::1] A,
    const f64[:, ::1] B,
    f32[:, ::1] out,
    f64 scale,
    i64 col_off = 0,
    i64 diag_off = -1,
    int threads = 0,
):
    cdef:
        i64 M = A.shape[0], N = A.shape[1], P = B.shape[0], ld = out.shape[1]
        int simd_lvl = 2 if hapla_has_avx512() else (1 if hapla_has_avx2_fma() else 0)
    if B.shape[1] != N or out.shape[0] != M or col_off < 0 or col_off > ld or P > ld - col_off:
        raise ValueError("Invalid sharing Gram block dimensions")
    if M == 0 or P == 0:
        return
    with nogil:
        hapla_gram_block_f32(
            &A[0, 0] if N > 0 else NULL,
            &B[0, 0] if N > 0 else NULL,
            &out[0, 0],
            M, P, N, ld, col_off, diag_off, scale, threads, simd_lvl,
        )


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
