# cython: language_level=3
# cython: boundscheck=False, wraparound=False, initializedcheck=False
# cython: cdivision=True
"""Streaming categorical PBWT matching, painting, and sparse sharing products."""

__author__ = "Jonas Meisner"

import numpy as np

from cython.parallel cimport prange, threadid
from libc.math cimport sqrt
from libc.stdint cimport int32_t, int64_t, uint8_t, uint32_t
from libc.stdio cimport FILE, fclose, fopen
from libc.stdlib cimport free, malloc
from libc.string cimport memcpy, memmove, memset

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
    #ifdef _OPENMP
    #include <omp.h>
    #endif

    #define HAPLA_MATCH_BUF 8192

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
        #if HAPLA_NEON
        for (int64_t len = base >> 1; len >= 4; len >>= 1) {
            uint32_t * HAPLA_RESTRICT dst = tree + len;
            const uint32_t * HAPLA_RESTRICT src = tree + (len << 1);
            for (int64_t k = 0; k < len; k += 4) {
                uint32x4x2_t p = vld2q_u32(src + 2 * k);
                vst1q_u32(dst + k, vminq_u32(p.val[0], p.val[1]));
            }
        }
        int64_t rem = (base < 8) ? (base - 1) : 3;
        for (int64_t k = rem; k > 0; --k) {
            uint32_t lv = tree[2 * k], rv = tree[2 * k + 1];
            tree[k] = lv < rv ? lv : rv;
        }
        #else
        for (int64_t k = base - 1; k > 0; --k) {
            uint32_t lv = tree[2 * k], rv = tree[2 * k + 1];
            tree[k] = lv < rv ? lv : rv;
        }
        #endif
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

    #if HAPLA_AVX512
    HAPLA_TARGET_AVX512
    static void hapla_pbwt_update_avx512(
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
        HAPLA_ALIGN(64) int32_t pdiv[256];
        int K16 = (max_z + 15) & ~15;
        __m512i vw1 = _mm512_set1_epi32(w1);
        for (int z = 0; z < K16; z += 16) {
            _mm512_store_si512((void *)(pdiv + z), vw1);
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
            __m512i vd = _mm512_set1_epi32(rmax);
            for (int zz = 0; zz < K16; zz += 16) {
                __m512i cur = _mm512_load_si512((const void *)(pdiv + zz));
                _mm512_store_si512((void *)(pdiv + zz), _mm512_max_epi32(cur, vd));
            }
            if (z != 255) pdiv[z] = 0;
        }
    }
    #endif

    // O(H) monotone-stack RMQ update for high-cardinality windows (independent of max_z)
    static void hapla_pbwt_update_rmq(
        const uint32_t * HAPLA_RESTRICT a,
        const int32_t * HAPLA_RESTRICT d,
        const uint8_t * HAPLA_RESTRICT zord,
        int32_t * HAPLA_RESTRICT off,
        int64_t H,
        int32_t w1,
        uint32_t * HAPLA_RESTRICT nxt,
        int32_t * HAPLA_RESTRICT nd,
        int32_t * HAPLA_RESTRICT st_pos,
        int32_t * HAPLA_RESTRICT st_val
    ) {
        int32_t last[256];
        memset(last, -1, sizeof(last));
        int64_t top = 0;
        int64_t i = 0;
        while (i < H) {
            uint8_t z = zord[i];
            int32_t d0 = d[i];
            int32_t rmax = d0;
            int32_t j = off[z];
            if (z != 255) {
                int32_t v0 = w1;
                int32_t p = last[z];
                if (p >= 0) {
                    v0 = d0;
                    if (top > 0 && st_pos[top - 1] > p) {
                        int32_t mv;
                        if (st_pos[0] > p) {
                            mv = st_val[0];
                        } else {
                            int64_t lo = 0, hi = top - 1;
                            while (lo < hi) {
                                int64_t mid = (lo + hi) >> 1;
                                if (st_pos[mid] > p) hi = mid;
                                else lo = mid + 1;
                            }
                            mv = st_val[lo];
                        }
                        if (mv > v0) v0 = mv;
                    }
                }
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
                last[z] = (int32_t)(i - 1);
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
            while (top > 0 && st_val[top - 1] <= rmax) top--;
            st_pos[top] = (int32_t)(i - 1);
            st_val[top] = rmax;
            top++;
        }
    }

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
        int32_t * HAPLA_RESTRICT st_pos,
        int32_t * HAPLA_RESTRICT st_val,
        int simd_lvl
    ) {
        #if HAPLA_NEON
        if (st_pos != NULL && max_z > 32) {
        #else
        if (st_pos != NULL && max_z > (simd_lvl >= 1 ? 32 : 16)) {
        #endif
            hapla_pbwt_update_rmq(a, d, zord, off, H, w1, nxt, nd, st_pos, st_val);
            return;
        }
        #if HAPLA_AVX512
        if (simd_lvl >= 2) {
            hapla_pbwt_update_avx512(a, d, zord, off, max_z, H, w1, nxt, nd);
            return;
        }
        #endif
        #if HAPLA_AVX2
        if (simd_lvl >= 1) {
            hapla_pbwt_update_avx2(a, d, zord, off, max_z, H, w1, nxt, nd);
            return;
        }
        #else
        (void)simd_lvl;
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
        int simd_lvl,
        hapla_pbwt_snap *sn,
        int32_t * HAPLA_RESTRICT dtmp,
        int32_t * HAPLA_RESTRICT st_pos,
        int32_t * HAPLA_RESTRICT st_val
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
            hapla_pbwt_update(
                ab, din, zb, off, max_z, H, (int32_t)(w + 1), an, dn, st_pos, st_val, simd_lvl
            );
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
                        (void)use_avx2;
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
        int simd_lvl = hapla_has_avx512() ? 2 : (use_avx2 ? 1 : 0);
        int64_t base = 1;
        while (base < H) base <<= 1;
        int keep = cap + 2;
        if (keep > (int)H) keep = (int)H;
        int64_t chunk = (H / 2 + bins - 1) / bins;

        int nt = hapla_clamp_threads(threads > 1 ? threads : 1);
        if (nt > (int)(W + 1)) nt = (int)(W + 1);
        if (nt < 1) nt = 1;

        int64_t total = 0, tied = 0;
        int error = 0;
        int32_t *st_pos = (int32_t *)malloc((size_t)H * sizeof(int32_t));
        int32_t *st_val = (int32_t *)malloc((size_t)H * sizeof(int32_t));
        if (!st_pos || !st_val) {
            free(st_pos); free(st_val);
            return -2;
        }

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
                free(st_pos); free(st_val);
                return -2;
            }
            if (hapla_sink_init(&sink, bins, bcap, files) != 0) {
                hapla_win_ws_free(&ws);
                free(a); free(nxt); free(d); free(nd); free(zord);
                free(st_pos); free(st_val);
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
                hapla_pbwt_update(
                    a, d, zord, off, max_z, H, (int32_t)(w + 1), nxt, nd, st_pos, st_val, simd_lvl
                );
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
                hapla_phase_a_batch(
                    Z, W, H, cut, info, w0, cur_B, simd_lvl, &sn, dtmp, st_pos, st_val
                );

                int b_err = 0;
                #pragma omp parallel num_threads(nt)
                {
                    int tid = 0, team = 1;
                    #ifdef _OPENMP
                    tid = omp_get_thread_num();
                    team = omp_get_num_threads();
                    #endif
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
            if (bw > n_work) bw = (bw / n_work) * n_work;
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
                    int tid = 0, team = 1;
                    #ifdef _OPENMP
                    tid = omp_get_thread_num();
                    team = omp_get_num_threads();
                    #endif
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
                                    Z, W, H, cut, info, w0, cur_B, simd_lvl, &snap[cur], dtmp,
                                    st_pos, st_val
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

        free(st_pos);
        free(st_val);
        *out_total = total;
        *out_tied = tied;
        return error;
    }

    #if HAPLA_AVX512
    HAPLA_TARGET_AVX512_INL
    static inline HAPLA_ALWAYS_INLINE double hapla_hsum512_pd(__m512d v) {
        __m256d s = _mm256_add_pd(_mm512_castpd512_pd256(v), _mm512_extractf64x4_pd(v, 1));
        __m128d t = _mm_add_pd(_mm256_castpd256_pd128(s), _mm256_extractf128_pd(s, 1));
        return _mm_cvtsd_f64(_mm_add_sd(t, _mm_unpackhi_pd(t, t)));
    }

    HAPLA_TARGET_AVX512_INL
    static inline void hapla_paint_add_avx512(
        const double * HAPLA_RESTRICT x, double * HAPLA_RESTRICT den,
        uint32_t b, uint32_t r, double a, double z, double dm, int mult1
    ) {
        __m512d va = _mm512_set1_pd(a), vz = _mm512_set1_pd(z);
        uint32_t w = b;
        if (mult1) {
            for (; w + 8 <= r; w += 8) {
                __m512d vx = _mm512_loadu_pd(x + w);
                _mm512_storeu_pd(
                    den + w,
                    _mm512_fmadd_pd(_mm512_sub_pd(vx, va), _mm512_sub_pd(vz, vx), _mm512_loadu_pd(den + w))
                );
            }
            if (w < r) {
                __mmask8 tm = (__mmask8)((1u << (unsigned)(r - w)) - 1u);
                __m512d vx = _mm512_maskz_loadu_pd(tm, x + w);
                _mm512_mask_storeu_pd(
                    den + w, tm,
                    _mm512_fmadd_pd(
                        _mm512_sub_pd(vx, va), _mm512_sub_pd(vz, vx), _mm512_maskz_loadu_pd(tm, den + w)
                    )
                );
            }
        } else {
            __m512d vdm = _mm512_set1_pd(dm);
            for (; w + 8 <= r; w += 8) {
                __m512d vx = _mm512_loadu_pd(x + w);
                __m512d p = _mm512_mul_pd(_mm512_sub_pd(vx, va), _mm512_sub_pd(vz, vx));
                _mm512_storeu_pd(den + w, _mm512_fmadd_pd(vdm, p, _mm512_loadu_pd(den + w)));
            }
            if (w < r) {
                __mmask8 tm = (__mmask8)((1u << (unsigned)(r - w)) - 1u);
                __m512d vx = _mm512_maskz_loadu_pd(tm, x + w);
                __m512d p = _mm512_mul_pd(_mm512_sub_pd(vx, va), _mm512_sub_pd(vz, vx));
                _mm512_mask_storeu_pd(
                    den + w, tm, _mm512_fmadd_pd(vdm, p, _mm512_maskz_loadu_pd(tm, den + w))
                );
            }
        }
    }

    HAPLA_TARGET_AVX512_INL
    static inline double hapla_paint_dot_avx512(
        const double * HAPLA_RESTRICT x, const double * HAPLA_RESTRICT den,
        uint32_t b, uint32_t r, double a, double z
    ) {
        __m512d va = _mm512_set1_pd(a), vz = _mm512_set1_pd(z), vs = _mm512_setzero_pd();
        uint32_t w = b;
        for (; w + 8 <= r; w += 8) {
            __m512d vx = _mm512_loadu_pd(x + w);
            __m512d p = _mm512_mul_pd(_mm512_sub_pd(vx, va), _mm512_sub_pd(vz, vx));
            vs = _mm512_fmadd_pd(p, _mm512_loadu_pd(den + w), vs);
        }
        if (w < r) {
            __mmask8 tm = (__mmask8)((1u << (unsigned)(r - w)) - 1u);
            __m512d vx = _mm512_maskz_loadu_pd(tm, x + w);
            __m512d p = _mm512_mul_pd(_mm512_sub_pd(vx, va), _mm512_sub_pd(vz, vx));
            vs = _mm512_mask3_fmadd_pd(p, _mm512_maskz_loadu_pd(tm, den + w), vs, tm);
        }
        return hapla_hsum512_pd(vs);
    }

    HAPLA_TARGET_AVX512_INL
    static inline void hapla_paint_exp_avx512(
        const double * HAPLA_RESTRICT x, double * HAPLA_RESTRICT den,
        uint32_t w0, uint32_t w1, double x0, double c0, double c1, double c2
    ) {
        __m512d vx0 = _mm512_set1_pd(x0), vc0 = _mm512_set1_pd(c0);
        __m512d vc1 = _mm512_set1_pd(c1), vc2 = _mm512_set1_pd(c2);
        for (uint32_t w = w0; w < w1; w += 8) {
            __m512d t = _mm512_sub_pd(_mm512_loadu_pd(x + w), vx0);
            __m512d poly = _mm512_fnmadd_pd(vc2, _mm512_mul_pd(t, t), _mm512_fmadd_pd(vc1, t, vc0));
            _mm512_storeu_pd(den + w, _mm512_add_pd(_mm512_loadu_pd(den + w), poly));
        }
    }

    HAPLA_TARGET_AVX512_INL
    static inline void hapla_paint_mom_avx512(
        const double * HAPLA_RESTRICT x, const double * HAPLA_RESTRICT den,
        uint32_t w0, uint32_t w1, double x0, double *out_m
    ) {
        __m512d vx0 = _mm512_set1_pd(x0);
        __m512d vm0 = _mm512_setzero_pd(), vm1 = _mm512_setzero_pd(), vm2 = _mm512_setzero_pd();
        for (uint32_t w = w0; w < w1; w += 8) {
            __m512d t = _mm512_sub_pd(_mm512_loadu_pd(x + w), vx0);
            __m512d dw = _mm512_loadu_pd(den + w);
            __m512d tw = _mm512_mul_pd(t, dw);
            vm0 = _mm512_add_pd(vm0, dw);
            vm1 = _mm512_add_pd(vm1, tw);
            vm2 = _mm512_fmadd_pd(t, tw, vm2);
        }
        out_m[0] = hapla_hsum512_pd(vm0);
        out_m[1] = hapla_hsum512_pd(vm1);
        out_m[2] = hapla_hsum512_pd(vm2);
    }
    #endif

    #if HAPLA_AVX2_FMA
    HAPLA_TARGET_AVX2_FMA_INL
    static inline HAPLA_ALWAYS_INLINE double hapla_hsum256_pd(__m256d v) {
        __m128d t = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
        return _mm_cvtsd_f64(_mm_add_sd(t, _mm_unpackhi_pd(t, t)));
    }

    HAPLA_TARGET_AVX2_FMA_INL
    static inline void hapla_paint_add_avx2(
        const double * HAPLA_RESTRICT x, double * HAPLA_RESTRICT den,
        uint32_t b, uint32_t r, double a, double z, double dm, int mult1
    ) {
        __m256d va = _mm256_set1_pd(a), vz = _mm256_set1_pd(z);
        uint32_t w = b;
        if (mult1) {
            for (; w + 4 <= r; w += 4) {
                __m256d vx = _mm256_loadu_pd(x + w);
                _mm256_storeu_pd(
                    den + w,
                    _mm256_fmadd_pd(_mm256_sub_pd(vx, va), _mm256_sub_pd(vz, vx), _mm256_loadu_pd(den + w))
                );
            }
            for (; w < r; ++w) den[w] += (x[w] - a) * (z - x[w]);
        } else {
            __m256d vdm = _mm256_set1_pd(dm);
            for (; w + 4 <= r; w += 4) {
                __m256d vx = _mm256_loadu_pd(x + w);
                __m256d p = _mm256_mul_pd(_mm256_sub_pd(vx, va), _mm256_sub_pd(vz, vx));
                _mm256_storeu_pd(den + w, _mm256_fmadd_pd(vdm, p, _mm256_loadu_pd(den + w)));
            }
            for (; w < r; ++w) den[w] += dm * ((x[w] - a) * (z - x[w]));
        }
    }

    HAPLA_TARGET_AVX2_FMA_INL
    static inline double hapla_paint_dot_avx2(
        const double * HAPLA_RESTRICT x, const double * HAPLA_RESTRICT den,
        uint32_t b, uint32_t r, double a, double z
    ) {
        __m256d va = _mm256_set1_pd(a), vz = _mm256_set1_pd(z), vs = _mm256_setzero_pd();
        uint32_t w = b;
        for (; w + 4 <= r; w += 4) {
            __m256d vx = _mm256_loadu_pd(x + w);
            __m256d p = _mm256_mul_pd(_mm256_sub_pd(vx, va), _mm256_sub_pd(vz, vx));
            vs = _mm256_fmadd_pd(p, _mm256_loadu_pd(den + w), vs);
        }
        double v = hapla_hsum256_pd(vs);
        for (; w < r; ++w) v += (x[w] - a) * (z - x[w]) * den[w];
        return v;
    }

    HAPLA_TARGET_AVX2_FMA_INL
    static inline void hapla_paint_exp_avx2(
        const double * HAPLA_RESTRICT x, double * HAPLA_RESTRICT den,
        uint32_t w0, uint32_t w1, double x0, double c0, double c1, double c2
    ) {
        __m256d vx0 = _mm256_set1_pd(x0), vc0 = _mm256_set1_pd(c0);
        __m256d vc1 = _mm256_set1_pd(c1), vc2 = _mm256_set1_pd(c2);
        for (uint32_t w = w0; w < w1; w += 4) {
            __m256d t = _mm256_sub_pd(_mm256_loadu_pd(x + w), vx0);
            __m256d poly = _mm256_fnmadd_pd(vc2, _mm256_mul_pd(t, t), _mm256_fmadd_pd(vc1, t, vc0));
            _mm256_storeu_pd(den + w, _mm256_add_pd(_mm256_loadu_pd(den + w), poly));
        }
    }

    HAPLA_TARGET_AVX2_FMA_INL
    static inline void hapla_paint_mom_avx2(
        const double * HAPLA_RESTRICT x, const double * HAPLA_RESTRICT den,
        uint32_t w0, uint32_t w1, double x0, double *out_m
    ) {
        __m256d vx0 = _mm256_set1_pd(x0);
        __m256d vm0 = _mm256_setzero_pd(), vm1 = _mm256_setzero_pd(), vm2 = _mm256_setzero_pd();
        for (uint32_t w = w0; w < w1; w += 4) {
            __m256d t = _mm256_sub_pd(_mm256_loadu_pd(x + w), vx0);
            __m256d dw = _mm256_loadu_pd(den + w);
            __m256d tw = _mm256_mul_pd(t, dw);
            vm0 = _mm256_add_pd(vm0, dw);
            vm1 = _mm256_add_pd(vm1, tw);
            vm2 = _mm256_fmadd_pd(t, tw, vm2);
        }
        out_m[0] = hapla_hsum256_pd(vm0);
        out_m[1] = hapla_hsum256_pd(vm1);
        out_m[2] = hapla_hsum256_pd(vm2);
    }
    #endif

    #if HAPLA_NEON
    static inline void hapla_paint_add_neon(
        const double * HAPLA_RESTRICT x, double * HAPLA_RESTRICT den,
        uint32_t b, uint32_t r, double a, double z, double dm, int mult1
    ) {
        float64x2_t va = vdupq_n_f64(a), vz = vdupq_n_f64(z);
        uint32_t w = b;
        if (mult1) {
            for (; w + 4 <= r; w += 4) {
                float64x2_t vx0 = vld1q_f64(x + w), vx1 = vld1q_f64(x + w + 2);
                vst1q_f64(
                    den + w,
                    vfmaq_f64(vld1q_f64(den + w), vsubq_f64(vx0, va), vsubq_f64(vz, vx0))
                );
                vst1q_f64(
                    den + w + 2,
                    vfmaq_f64(vld1q_f64(den + w + 2), vsubq_f64(vx1, va), vsubq_f64(vz, vx1))
                );
            }
            for (; w + 2 <= r; w += 2) {
                float64x2_t vx = vld1q_f64(x + w);
                vst1q_f64(den + w, vfmaq_f64(vld1q_f64(den + w), vsubq_f64(vx, va), vsubq_f64(vz, vx)));
            }
            for (; w < r; ++w) den[w] += (x[w] - a) * (z - x[w]);
        } else {
            float64x2_t vdm = vdupq_n_f64(dm);
            for (; w + 4 <= r; w += 4) {
                float64x2_t vx0 = vld1q_f64(x + w), vx1 = vld1q_f64(x + w + 2);
                float64x2_t p0 = vmulq_f64(vsubq_f64(vx0, va), vsubq_f64(vz, vx0));
                float64x2_t p1 = vmulq_f64(vsubq_f64(vx1, va), vsubq_f64(vz, vx1));
                vst1q_f64(den + w, vfmaq_f64(vld1q_f64(den + w), vdm, p0));
                vst1q_f64(den + w + 2, vfmaq_f64(vld1q_f64(den + w + 2), vdm, p1));
            }
            for (; w + 2 <= r; w += 2) {
                float64x2_t vx = vld1q_f64(x + w);
                float64x2_t p = vmulq_f64(vsubq_f64(vx, va), vsubq_f64(vz, vx));
                vst1q_f64(den + w, vfmaq_f64(vld1q_f64(den + w), vdm, p));
            }
            for (; w < r; ++w) den[w] += dm * ((x[w] - a) * (z - x[w]));
        }
    }

    static inline double hapla_paint_dot_neon(
        const double * HAPLA_RESTRICT x, const double * HAPLA_RESTRICT den,
        uint32_t b, uint32_t r, double a, double z
    ) {
        float64x2_t va = vdupq_n_f64(a), vz = vdupq_n_f64(z);
        float64x2_t vs0 = vdupq_n_f64(0.0), vs1 = vdupq_n_f64(0.0);
        uint32_t w = b;
        for (; w + 4 <= r; w += 4) {
            float64x2_t vx0 = vld1q_f64(x + w), vx1 = vld1q_f64(x + w + 2);
            vs0 = vfmaq_f64(vs0, vmulq_f64(vsubq_f64(vx0, va), vsubq_f64(vz, vx0)), vld1q_f64(den + w));
            vs1 = vfmaq_f64(vs1, vmulq_f64(vsubq_f64(vx1, va), vsubq_f64(vz, vx1)), vld1q_f64(den + w + 2));
        }
        for (; w + 2 <= r; w += 2) {
            float64x2_t vx = vld1q_f64(x + w);
            vs0 = vfmaq_f64(vs0, vmulq_f64(vsubq_f64(vx, va), vsubq_f64(vz, vx)), vld1q_f64(den + w));
        }
        double v = vaddvq_f64(vaddq_f64(vs0, vs1));
        for (; w < r; ++w) v += (x[w] - a) * (z - x[w]) * den[w];
        return v;
    }

    static inline void hapla_paint_exp_neon(
        const double * HAPLA_RESTRICT x, double * HAPLA_RESTRICT den,
        uint32_t w0, uint32_t w1, double x0, double c0, double c1, double c2
    ) {
        float64x2_t vx0 = vdupq_n_f64(x0), vc0 = vdupq_n_f64(c0);
        float64x2_t vc1 = vdupq_n_f64(c1), vc2 = vdupq_n_f64(c2);
        for (uint32_t w = w0; w < w1; w += 2) {
            float64x2_t t = vsubq_f64(vld1q_f64(x + w), vx0);
            float64x2_t poly = vfmsq_f64(vfmaq_f64(vc0, vc1, t), vc2, vmulq_f64(t, t));
            vst1q_f64(den + w, vaddq_f64(vld1q_f64(den + w), poly));
        }
    }

    static inline void hapla_paint_mom_neon(
        const double * HAPLA_RESTRICT x, const double * HAPLA_RESTRICT den,
        uint32_t w0, uint32_t w1, double x0, double *out_m
    ) {
        float64x2_t vx0 = vdupq_n_f64(x0);
        float64x2_t vm0 = vdupq_n_f64(0.0), vm1 = vdupq_n_f64(0.0), vm2 = vdupq_n_f64(0.0);
        for (uint32_t w = w0; w < w1; w += 2) {
            float64x2_t t = vsubq_f64(vld1q_f64(x + w), vx0);
            float64x2_t dw = vld1q_f64(den + w);
            float64x2_t tw = vmulq_f64(t, dw);
            vm0 = vaddq_f64(vm0, dw);
            vm1 = vaddq_f64(vm1, tw);
            vm2 = vfmaq_f64(vm2, t, tw);
        }
        out_m[0] = vaddvq_f64(vm0);
        out_m[1] = vaddvq_f64(vm1);
        out_m[2] = vaddvq_f64(vm2);
    }
    #endif

    #if !HAPLA_NEON
    static inline void hapla_paint_add_base(
        const double * HAPLA_RESTRICT x, double * HAPLA_RESTRICT den,
        uint32_t b, uint32_t r, double a, double z, double dm, int mult1
    ) {
        if (mult1) {
            for (uint32_t w = b; w < r; ++w) den[w] += (x[w] - a) * (z - x[w]);
        } else {
            for (uint32_t w = b; w < r; ++w) den[w] += dm * ((x[w] - a) * (z - x[w]));
        }
    }

    static inline double hapla_paint_dot_base(
        const double * HAPLA_RESTRICT x, const double * HAPLA_RESTRICT den,
        uint32_t b, uint32_t r, double a, double z
    ) {
        double v = 0.0;
        for (uint32_t w = b; w < r; ++w) v += (x[w] - a) * (z - x[w]) * den[w];
        return v;
    }

    static inline void hapla_paint_exp_base(
        const double * HAPLA_RESTRICT x, double * HAPLA_RESTRICT den,
        uint32_t w0, uint32_t w1, double x0, double c0, double c1, double c2
    ) {
        for (uint32_t w = w0; w < w1; ++w) {
            double t = x[w] - x0;
            den[w] += c0 + c1 * t - c2 * (t * t);
        }
    }

    static inline void hapla_paint_mom_base(
        const double * HAPLA_RESTRICT x, const double * HAPLA_RESTRICT den,
        uint32_t w0, uint32_t w1, double x0, double *out_m
    ) {
        double m0 = 0.0, m1 = 0.0, m2 = 0.0;
        for (uint32_t w = w0; w < w1; ++w) {
            double t = x[w] - x0;
            double dw = den[w];
            double tw = t * dw;
            m0 += dw;
            m1 += tw;
            m2 += t * tw;
        }
        out_m[0] = m0;
        out_m[1] = m1;
        out_m[2] = m2;
    }
    #endif

    // 2-level block-centered (16/128) polynomial painting body (interior blocks have kappa <= 12)
    #define HAPLA_PAINT_BLK1_ADD(W0, ADD_FN) do {                                   \
        uint32_t bw0_ = (W0);                                                       \
        double xl_ = x[bw0_], xr_ = x[bw0_ + 15];                                   \
        double x0_ = 0.5 * (xl_ + xr_), h_ = 0.5 * (xr_ - xl_);                     \
        double u_ = x0_ - a, v_ = z - x0_;                                          \
        if (u_ >= 2.0 * h_ && v_ >= 2.0 * h_ && u_ > 0.0 && v_ > 0.0) {             \
            int64_t bi_ = (int64_t)(bw0_ >> 4);                                     \
            if (!used1) {                                                           \
                memset(blk1, 0, (size_t)(3 * nb1) * sizeof(double));                \
                used1 = 1;                                                          \
            }                                                                       \
            if (bi_ < lo1) lo1 = bi_;                                               \
            if (bi_ > hi1) hi1 = bi_;                                               \
            double *bp_ = blk1 + 3 * bi_;                                           \
            bp_[0] += dm * (u_ * v_);                                               \
            bp_[1] += dm * (v_ - u_);                                               \
            bp_[2] += dm;                                                           \
        } else {                                                                    \
            ADD_FN(x, den, bw0_, bw0_ + 16, a, z, dm, mult1);                       \
        }                                                                           \
    } while (0)

    #define HAPLA_PAINT_BLK1_DOT(W0, DOT_FN) do {                                   \
        uint32_t bw0_ = (W0);                                                       \
        double xl_ = x[bw0_], xr_ = x[bw0_ + 15];                                   \
        double x0_ = 0.5 * (xl_ + xr_), h_ = 0.5 * (xr_ - xl_);                     \
        double u_ = x0_ - a, v_ = z - x0_;                                          \
        if (u_ >= 2.0 * h_ && v_ >= 2.0 * h_ && u_ > 0.0 && v_ > 0.0) {             \
            const double *bp_ = blk1 + 3 * (int64_t)(bw0_ >> 4);                    \
            v_acc += (u_ * v_) * bp_[0] + (v_ - u_) * bp_[1] - bp_[2];              \
        } else {                                                                    \
            v_acc += DOT_FN(x, den, bw0_, bw0_ + 16, a, z);                         \
        }                                                                           \
    } while (0)

    #define HAPLA_PAINT_HAP_BODY(ADD_FN, DOT_FN, EXP_FN, MOM_FN)                    \
        if (beg >= end || W <= 0) return 0.0;                                       \
        memset(den, 0, (size_t)W * sizeof(double));                                 \
        const int64_t nb1 = W >> 4;                                                 \
        const int64_t nb2 = W >> 7;                                                 \
        const int use_blk = (W >= 64 && end - beg >= 8 && work_len >= W + 3 * nb1 + 3 * nb2); \
        double * HAPLA_RESTRICT blk1 = den + W;                                     \
        double * HAPLA_RESTRICT blk2 = blk1 + 3 * nb1;                              \
        int used1 = 0, used2 = 0;                                                   \
        int64_t lo1 = nb1, hi1 = -1, lo2 = nb2, hi2 = -1;                           \
        int64_t e = beg;                                                            \
        while (e < end) {                                                           \
            uint32_t b = seg[3 * e + 1];                                            \
            uint32_t r = seg[3 * e + 2];                                            \
            int64_t mult = 1;                                                       \
            while (e + mult < end && seg[3 * (e + mult) + 1] == b && seg[3 * (e + mult) + 2] == r) { \
                mult++;                                                             \
            }                                                                       \
            if (b >= r || r > (uint32_t)W) { e += mult; continue; }                 \
            double a = left[b], z = right[r - 1];                                   \
            double dm = (double)mult;                                               \
            int mult1 = (mult == 1);                                                \
            if (use_blk && r - b >= 32u) {                                          \
                uint32_t wa1 = (b + 15u) & ~15u;                                    \
                uint32_t we1 = r & ~15u;                                            \
                if (b < wa1) ADD_FN(x, den, b, wa1, a, z, dm, mult1);               \
                if (we1 > wa1 && we1 - wa1 >= 128u) {                               \
                    uint32_t wa2 = (wa1 + 127u) & ~127u;                            \
                    uint32_t we2 = we1 & ~127u;                                     \
                    for (uint32_t w = wa1; w < wa2; w += 16u) HAPLA_PAINT_BLK1_ADD(w, ADD_FN); \
                    for (uint32_t w = wa2; w < we2; w += 128u) {                    \
                        double xl_ = x[w], xr_ = x[w + 127];                        \
                        double x0_ = 0.5 * (xl_ + xr_), h_ = 0.5 * (xr_ - xl_);     \
                        double u_ = x0_ - a, v_ = z - x0_;                          \
                        if (u_ >= 2.0 * h_ && v_ >= 2.0 * h_ && u_ > 0.0 && v_ > 0.0) { \
                            int64_t bi_ = (int64_t)(w >> 7);                        \
                            if (!used2) {                                           \
                                memset(blk2, 0, (size_t)(3 * nb2) * sizeof(double)); \
                                used2 = 1;                                          \
                            }                                                       \
                            if (bi_ < lo2) lo2 = bi_;                               \
                            if (bi_ > hi2) hi2 = bi_;                               \
                            double *bp_ = blk2 + 3 * bi_;                           \
                            bp_[0] += dm * (u_ * v_);                               \
                            bp_[1] += dm * (v_ - u_);                               \
                            bp_[2] += dm;                                           \
                        } else {                                                    \
                            for (uint32_t sw = w; sw < w + 128u; sw += 16u)         \
                                HAPLA_PAINT_BLK1_ADD(sw, ADD_FN);                   \
                        }                                                           \
                    }                                                               \
                    for (uint32_t w = we2; w < we1; w += 16u) HAPLA_PAINT_BLK1_ADD(w, ADD_FN); \
                } else {                                                            \
                    for (uint32_t w = wa1; w < we1; w += 16u) HAPLA_PAINT_BLK1_ADD(w, ADD_FN); \
                }                                                                   \
                if (we1 < r) ADD_FN(x, den, we1, r, a, z, dm, mult1);               \
            } else {                                                                \
                ADD_FN(x, den, b, r, a, z, dm, mult1);                              \
            }                                                                       \
            e += mult;                                                              \
        }                                                                           \
        if (used2) {                                                                \
            for (int64_t bi = lo2; bi <= hi2; ++bi) {                               \
                const double *bp = blk2 + 3 * bi;                                   \
                if (bp[2] > 0.0) {                                                  \
                    uint32_t w0 = (uint32_t)(bi << 7);                              \
                    double x0 = 0.5 * (x[w0] + x[w0 + 127]);                        \
                    EXP_FN(x, den, w0, w0 + 128u, x0, bp[0], bp[1], bp[2]);         \
                }                                                                   \
            }                                                                       \
        }                                                                           \
        if (used1) {                                                                \
            for (int64_t bi = lo1; bi <= hi1; ++bi) {                               \
                const double *bp = blk1 + 3 * bi;                                   \
                if (bp[2] > 0.0) {                                                  \
                    uint32_t w0 = (uint32_t)(bi << 4);                              \
                    double x0 = 0.5 * (x[w0] + x[w0 + 15]);                         \
                    EXP_FN(x, den, w0, w0 + 16u, x0, bp[0], bp[1], bp[2]);          \
                }                                                                   \
            }                                                                       \
        }                                                                           \
        double total = 0.0;                                                         \
        for (int64_t w = 0; w < W; ++w) {                                           \
            if (den[w] > 0.0) {                                                     \
                double span = right[w] - left[w];                                   \
                total += span;                                                      \
                den[w] = span / den[w];                                             \
            }                                                                       \
        }                                                                           \
        if (used1) {                                                                \
            for (int64_t bi = lo1; bi <= hi1; ++bi) {                               \
                double *bp = blk1 + 3 * bi;                                         \
                if (bp[2] > 0.0) {                                                  \
                    uint32_t w0 = (uint32_t)(bi << 4);                              \
                    double x0 = 0.5 * (x[w0] + x[w0 + 15]);                         \
                    MOM_FN(x, den, w0, w0 + 16u, x0, bp);                           \
                }                                                                   \
            }                                                                       \
        }                                                                           \
        if (used2) {                                                                \
            for (int64_t bi = lo2; bi <= hi2; ++bi) {                               \
                double *bp = blk2 + 3 * bi;                                         \
                if (bp[2] > 0.0) {                                                  \
                    uint32_t w0 = (uint32_t)(bi << 7);                              \
                    double x0 = 0.5 * (x[w0] + x[w0 + 127]);                        \
                    MOM_FN(x, den, w0, w0 + 128u, x0, bp);                          \
                }                                                                   \
            }                                                                       \
        }                                                                           \
        for (e = beg; e < end; ++e) {                                               \
            uint32_t b = seg[3 * e + 1];                                            \
            uint32_t r = seg[3 * e + 2];                                            \
            if (b >= r || r > (uint32_t)W) {                                        \
                val[e] = 0.0;                                                       \
                continue;                                                           \
            }                                                                       \
            if (e > beg && b == seg[3 * (e - 1) + 1] && r == seg[3 * (e - 1) + 2]) { \
                val[e] = val[e - 1];                                                \
                continue;                                                           \
            }                                                                       \
            double a = left[b], z = right[r - 1];                                   \
            double v_acc = 0.0;                                                     \
            if (use_blk && r - b >= 32u) {                                          \
                uint32_t wa1 = (b + 15u) & ~15u;                                    \
                uint32_t we1 = r & ~15u;                                            \
                if (b < wa1) v_acc += DOT_FN(x, den, b, wa1, a, z);                 \
                if (we1 > wa1 && we1 - wa1 >= 128u) {                               \
                    uint32_t wa2 = (wa1 + 127u) & ~127u;                            \
                    uint32_t we2 = we1 & ~127u;                                     \
                    for (uint32_t w = wa1; w < wa2; w += 16u) HAPLA_PAINT_BLK1_DOT(w, DOT_FN); \
                    for (uint32_t w = wa2; w < we2; w += 128u) {                    \
                        double xl_ = x[w], xr_ = x[w + 127];                        \
                        double x0_ = 0.5 * (xl_ + xr_), h_ = 0.5 * (xr_ - xl_);     \
                        double u_ = x0_ - a, v_ = z - x0_;                          \
                        if (u_ >= 2.0 * h_ && v_ >= 2.0 * h_ && u_ > 0.0 && v_ > 0.0) { \
                            const double *bp_ = blk2 + 3 * (int64_t)(w >> 7);       \
                            v_acc += (u_ * v_) * bp_[0] + (v_ - u_) * bp_[1] - bp_[2]; \
                        } else {                                                    \
                            for (uint32_t sw = w; sw < w + 128u; sw += 16u)         \
                                HAPLA_PAINT_BLK1_DOT(sw, DOT_FN);                   \
                        }                                                           \
                    }                                                               \
                    for (uint32_t w = we2; w < we1; w += 16u) HAPLA_PAINT_BLK1_DOT(w, DOT_FN); \
                } else {                                                            \
                    for (uint32_t w = wa1; w < we1; w += 16u) HAPLA_PAINT_BLK1_DOT(w, DOT_FN); \
                }                                                                   \
                if (we1 < r) v_acc += DOT_FN(x, den, we1, r, a, z);                 \
            } else {                                                                \
                v_acc = DOT_FN(x, den, b, r, a, z);                                 \
            }                                                                       \
            val[e] = v_acc;                                                         \
        }                                                                           \
        return total;

    #if HAPLA_AVX512
    HAPLA_TARGET_AVX512
    static double hapla_paint_hap_avx512(
        const uint32_t * HAPLA_RESTRICT seg, const double * HAPLA_RESTRICT x,
        const double * HAPLA_RESTRICT left, const double * HAPLA_RESTRICT right,
        int64_t W, int64_t beg, int64_t end, double * HAPLA_RESTRICT den,
        int64_t work_len, double * HAPLA_RESTRICT val
    ) {
        HAPLA_PAINT_HAP_BODY(
            hapla_paint_add_avx512, hapla_paint_dot_avx512,
            hapla_paint_exp_avx512, hapla_paint_mom_avx512
        )
    }

    HAPLA_TARGET_AVX512
    static void hapla_sparse_product_row_avx512(
        const uint32_t * HAPLA_RESTRICT col, const double * HAPLA_RESTRICT val,
        int64_t beg, int64_t end, const double * HAPLA_RESTRICT Q,
        double * HAPLA_RESTRICT oi, int64_t L
    ) {
        if (beg >= end) {
            memset(oi, 0, (size_t)L * sizeof(double));
            return;
        }
        for (int64_t l0 = 0; l0 < L; l0 += 32) {
            int64_t n = (L - l0 > 32) ? 32 : (L - l0);
            if (n <= 8) {
                __mmask8 m0 = (__mmask8)((1u << (unsigned)n) - 1u);
                __m512d a0 = _mm512_setzero_pd();
                for (int64_t e = beg; e < end; ++e) {
                    if (e + 4 < end) __builtin_prefetch(Q + (int64_t)col[e + 4] * L + l0, 0, 1);
                    __m512d v = _mm512_set1_pd(val[e]);
                    const double *qj = Q + (int64_t)col[e] * L + l0;
                    a0 = _mm512_fmadd_pd(v, _mm512_maskz_loadu_pd(m0, qj), a0);
                }
                _mm512_mask_storeu_pd(oi + l0, m0, a0);
            } else if (n <= 16) {
                __mmask8 m1 = (__mmask8)((1u << (unsigned)(n - 8)) - 1u);
                __m512d a0 = _mm512_setzero_pd(), a1 = _mm512_setzero_pd();
                for (int64_t e = beg; e < end; ++e) {
                    if (e + 4 < end) __builtin_prefetch(Q + (int64_t)col[e + 4] * L + l0, 0, 1);
                    __m512d v = _mm512_set1_pd(val[e]);
                    const double *qj = Q + (int64_t)col[e] * L + l0;
                    a0 = _mm512_fmadd_pd(v, _mm512_loadu_pd(qj + 0), a0);
                    a1 = _mm512_fmadd_pd(v, _mm512_maskz_loadu_pd(m1, qj + 8), a1);
                }
                _mm512_storeu_pd(oi + l0 + 0, a0);
                _mm512_mask_storeu_pd(oi + l0 + 8, m1, a1);
            } else if (n <= 24) {
                __mmask8 m2 = (__mmask8)((1u << (unsigned)(n - 16)) - 1u);
                __m512d a0 = _mm512_setzero_pd(), a1 = _mm512_setzero_pd(), a2 = _mm512_setzero_pd();
                for (int64_t e = beg; e < end; ++e) {
                    if (e + 4 < end) __builtin_prefetch(Q + (int64_t)col[e + 4] * L + l0, 0, 1);
                    __m512d v = _mm512_set1_pd(val[e]);
                    const double *qj = Q + (int64_t)col[e] * L + l0;
                    a0 = _mm512_fmadd_pd(v, _mm512_loadu_pd(qj + 0), a0);
                    a1 = _mm512_fmadd_pd(v, _mm512_loadu_pd(qj + 8), a1);
                    a2 = _mm512_fmadd_pd(v, _mm512_maskz_loadu_pd(m2, qj + 16), a2);
                }
                _mm512_storeu_pd(oi + l0 + 0, a0);
                _mm512_storeu_pd(oi + l0 + 8, a1);
                _mm512_mask_storeu_pd(oi + l0 + 16, m2, a2);
            } else {
                __mmask8 m3 = (__mmask8)((1u << (unsigned)(n - 24)) - 1u);
                __m512d a0 = _mm512_setzero_pd(), a1 = _mm512_setzero_pd();
                __m512d a2 = _mm512_setzero_pd(), a3 = _mm512_setzero_pd();
                for (int64_t e = beg; e < end; ++e) {
                    if (e + 4 < end) __builtin_prefetch(Q + (int64_t)col[e + 4] * L + l0, 0, 1);
                    __m512d v = _mm512_set1_pd(val[e]);
                    const double *qj = Q + (int64_t)col[e] * L + l0;
                    a0 = _mm512_fmadd_pd(v, _mm512_loadu_pd(qj + 0), a0);
                    a1 = _mm512_fmadd_pd(v, _mm512_loadu_pd(qj + 8), a1);
                    a2 = _mm512_fmadd_pd(v, _mm512_loadu_pd(qj + 16), a2);
                    a3 = _mm512_fmadd_pd(v, _mm512_maskz_loadu_pd(m3, qj + 24), a3);
                }
                _mm512_storeu_pd(oi + l0 + 0, a0);
                _mm512_storeu_pd(oi + l0 + 8, a1);
                _mm512_storeu_pd(oi + l0 + 16, a2);
                _mm512_mask_storeu_pd(oi + l0 + 24, m3, a3);
            }
        }
    }
    #endif

    #if HAPLA_AVX2_FMA
    HAPLA_TARGET_AVX2_FMA
    static double hapla_paint_hap_avx2(
        const uint32_t * HAPLA_RESTRICT seg, const double * HAPLA_RESTRICT x,
        const double * HAPLA_RESTRICT left, const double * HAPLA_RESTRICT right,
        int64_t W, int64_t beg, int64_t end, double * HAPLA_RESTRICT den,
        int64_t work_len, double * HAPLA_RESTRICT val
    ) {
        HAPLA_PAINT_HAP_BODY(
            hapla_paint_add_avx2, hapla_paint_dot_avx2,
            hapla_paint_exp_avx2, hapla_paint_mom_avx2
        )
    }

    #define HAPLA_SP_AVX2_CASE(NV, BODY_FMA, BODY_ST)                                         \
        do {                                                                                   \
            __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();                        \
            __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();                        \
            __m256d a4 = _mm256_setzero_pd(), a5 = _mm256_setzero_pd();                        \
            __m256d a6 = _mm256_setzero_pd(), a7 = _mm256_setzero_pd();                        \
            (void)a1; (void)a2; (void)a3; (void)a4; (void)a5; (void)a6; (void)a7;              \
            int64_t ol = n - 4;                                                                \
            (void)ol;                                                                          \
            for (int64_t e = beg; e < end; ++e) {                                              \
                if (e + 4 < end) __builtin_prefetch(Q + (int64_t)col[e + 4] * L + l0, 0, 1);   \
                __m256d v = _mm256_set1_pd(val[e]);                                            \
                const double *qj = Q + (int64_t)col[e] * L + l0;                               \
                BODY_FMA                                                                       \
            }                                                                                  \
            BODY_ST                                                                            \
        } while (0)

    HAPLA_TARGET_AVX2_FMA
    static void hapla_sparse_product_row_avx2(
        const uint32_t * HAPLA_RESTRICT col, const double * HAPLA_RESTRICT val,
        int64_t beg, int64_t end, const double * HAPLA_RESTRICT Q,
        double * HAPLA_RESTRICT oi, int64_t L
    ) {
        if (beg >= end) {
            memset(oi, 0, (size_t)L * sizeof(double));
            return;
        }
        int64_t l0 = 0;
        for (; l0 + 4 <= L; l0 += 32) {
            int64_t n = (L - l0 > 32) ? 32 : (L - l0);
            int nv = (int)((n + 3) >> 2);
            switch (nv) {
                case 8:
                    HAPLA_SP_AVX2_CASE(
                        8,
                        a0 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj +  0), a0);
                        a1 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj +  4), a1);
                        a2 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj +  8), a2);
                        a3 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj + 12), a3);
                        a4 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj + 16), a4);
                        a5 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj + 20), a5);
                        a6 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj + 24), a6);
                        a7 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj + ol), a7);,
                        _mm256_storeu_pd(oi + l0 +  0, a0); _mm256_storeu_pd(oi + l0 +  4, a1);
                        _mm256_storeu_pd(oi + l0 +  8, a2); _mm256_storeu_pd(oi + l0 + 12, a3);
                        _mm256_storeu_pd(oi + l0 + 16, a4); _mm256_storeu_pd(oi + l0 + 20, a5);
                        _mm256_storeu_pd(oi + l0 + 24, a6); _mm256_storeu_pd(oi + l0 + ol, a7);
                    );
                    break;
                case 7:
                    HAPLA_SP_AVX2_CASE(
                        7,
                        a0 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj +  0), a0);
                        a1 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj +  4), a1);
                        a2 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj +  8), a2);
                        a3 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj + 12), a3);
                        a4 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj + 16), a4);
                        a5 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj + 20), a5);
                        a6 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj + ol), a6);,
                        _mm256_storeu_pd(oi + l0 +  0, a0); _mm256_storeu_pd(oi + l0 +  4, a1);
                        _mm256_storeu_pd(oi + l0 +  8, a2); _mm256_storeu_pd(oi + l0 + 12, a3);
                        _mm256_storeu_pd(oi + l0 + 16, a4); _mm256_storeu_pd(oi + l0 + 20, a5);
                        _mm256_storeu_pd(oi + l0 + ol, a6);
                    );
                    break;
                case 6:
                    HAPLA_SP_AVX2_CASE(
                        6,
                        a0 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj +  0), a0);
                        a1 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj +  4), a1);
                        a2 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj +  8), a2);
                        a3 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj + 12), a3);
                        a4 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj + 16), a4);
                        a5 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj + ol), a5);,
                        _mm256_storeu_pd(oi + l0 +  0, a0); _mm256_storeu_pd(oi + l0 +  4, a1);
                        _mm256_storeu_pd(oi + l0 +  8, a2); _mm256_storeu_pd(oi + l0 + 12, a3);
                        _mm256_storeu_pd(oi + l0 + 16, a4); _mm256_storeu_pd(oi + l0 + ol, a5);
                    );
                    break;
                case 5:
                    HAPLA_SP_AVX2_CASE(
                        5,
                        a0 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj +  0), a0);
                        a1 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj +  4), a1);
                        a2 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj +  8), a2);
                        a3 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj + 12), a3);
                        a4 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj + ol), a4);,
                        _mm256_storeu_pd(oi + l0 +  0, a0); _mm256_storeu_pd(oi + l0 +  4, a1);
                        _mm256_storeu_pd(oi + l0 +  8, a2); _mm256_storeu_pd(oi + l0 + 12, a3);
                        _mm256_storeu_pd(oi + l0 + ol, a4);
                    );
                    break;
                case 4:
                    HAPLA_SP_AVX2_CASE(
                        4,
                        a0 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj +  0), a0);
                        a1 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj +  4), a1);
                        a2 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj +  8), a2);
                        a3 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj + ol), a3);,
                        _mm256_storeu_pd(oi + l0 +  0, a0); _mm256_storeu_pd(oi + l0 +  4, a1);
                        _mm256_storeu_pd(oi + l0 +  8, a2); _mm256_storeu_pd(oi + l0 + ol, a3);
                    );
                    break;
                case 3:
                    HAPLA_SP_AVX2_CASE(
                        3,
                        a0 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj + 0), a0);
                        a1 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj + 4), a1);
                        a2 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj + ol), a2);,
                        _mm256_storeu_pd(oi + l0 + 0, a0); _mm256_storeu_pd(oi + l0 + 4, a1);
                        _mm256_storeu_pd(oi + l0 + ol, a2);
                    );
                    break;
                case 2:
                    HAPLA_SP_AVX2_CASE(
                        2,
                        a0 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj + 0), a0);
                        a1 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj + ol), a1);,
                        _mm256_storeu_pd(oi + l0 + 0, a0); _mm256_storeu_pd(oi + l0 + ol, a1);
                    );
                    break;
                default:
                    HAPLA_SP_AVX2_CASE(
                        1,
                        a0 = _mm256_fmadd_pd(v, _mm256_loadu_pd(qj + 0), a0);,
                        _mm256_storeu_pd(oi + l0 + 0, a0);
                    );
                    break;
            }
        }
        #undef HAPLA_SP_AVX2_CASE
        if (l0 + 2 <= L) {
            __m128d a0 = _mm_setzero_pd();
            for (int64_t e = beg; e < end; ++e) {
                __m128d v = _mm_set1_pd(val[e]);
                const double *qj = Q + (int64_t)col[e] * L + l0;
                a0 = _mm_fmadd_pd(v, _mm_loadu_pd(qj), a0);
            }
            _mm_storeu_pd(oi + l0, a0);
            l0 += 2;
        }
        if (l0 < L) {
            double s = 0.0;
            for (int64_t e = beg; e < end; ++e) s += val[e] * Q[(int64_t)col[e] * L + l0];
            oi[l0] = s;
        }
    }
    #endif

    #if HAPLA_NEON
    static double hapla_paint_hap_neon(
        const uint32_t * HAPLA_RESTRICT seg, const double * HAPLA_RESTRICT x,
        const double * HAPLA_RESTRICT left, const double * HAPLA_RESTRICT right,
        int64_t W, int64_t beg, int64_t end, double * HAPLA_RESTRICT den,
        int64_t work_len, double * HAPLA_RESTRICT val
    ) {
        HAPLA_PAINT_HAP_BODY(
            hapla_paint_add_neon, hapla_paint_dot_neon,
            hapla_paint_exp_neon, hapla_paint_mom_neon
        )
    }

    #define HAPLA_SP_NEON_LOOP(NV)                                                             \
        do {                                                                                   \
            float64x2_t z = vdupq_n_f64(0.0);                                                  \
            float64x2_t a[NV];                                                                 \
            for (int k = 0; k < (NV); ++k) a[k] = z;                                           \
            int64_t ol = n - 2;                                                                \
            for (int64_t e = beg; e < end; ++e) {                                              \
                if (e + 4 < end) __builtin_prefetch(Q + (int64_t)col[e + 4] * L + l0, 0, 1);   \
                float64x2_t v = vdupq_n_f64(val[e]);                                           \
                const double *qj = Q + (int64_t)col[e] * L + l0;                               \
                for (int k = 0; k < (NV) - 1; ++k) a[k] = vfmaq_f64(a[k], v, vld1q_f64(qj + 2 * k)); \
                a[(NV) - 1] = vfmaq_f64(a[(NV) - 1], v, vld1q_f64(qj + ol));                   \
            }                                                                                  \
            for (int k = 0; k < (NV) - 1; ++k) vst1q_f64(oi + l0 + 2 * k, a[k]);               \
            vst1q_f64(oi + l0 + ol, a[(NV) - 1]);                                              \
        } while (0)

    static void hapla_sparse_product_row_neon(
        const uint32_t * HAPLA_RESTRICT col, const double * HAPLA_RESTRICT val,
        int64_t beg, int64_t end, const double * HAPLA_RESTRICT Q,
        double * HAPLA_RESTRICT oi, int64_t L
    ) {
        if (beg >= end) {
            memset(oi, 0, (size_t)L * sizeof(double));
            return;
        }
        int64_t l0 = 0;
        for (; l0 + 2 <= L; l0 += 30) {
            int64_t n = (L - l0 > 30) ? 30 : (L - l0);
            int nv = (int)((n + 1) >> 1);
            switch (nv) {
                case 15: HAPLA_SP_NEON_LOOP(15); break;
                case 14: HAPLA_SP_NEON_LOOP(14); break;
                case 13: HAPLA_SP_NEON_LOOP(13); break;
                case 12: HAPLA_SP_NEON_LOOP(12); break;
                case 11: HAPLA_SP_NEON_LOOP(11); break;
                case 10: HAPLA_SP_NEON_LOOP(10); break;
                case  9: HAPLA_SP_NEON_LOOP( 9); break;
                case  8: HAPLA_SP_NEON_LOOP( 8); break;
                case  7: HAPLA_SP_NEON_LOOP( 7); break;
                case  6: HAPLA_SP_NEON_LOOP( 6); break;
                case  5: HAPLA_SP_NEON_LOOP( 5); break;
                case  4: HAPLA_SP_NEON_LOOP( 4); break;
                case  3: HAPLA_SP_NEON_LOOP( 3); break;
                case  2: HAPLA_SP_NEON_LOOP( 2); break;
                default: HAPLA_SP_NEON_LOOP( 1); break;
            }
        }
        #undef HAPLA_SP_NEON_LOOP
        if (l0 < L) {
            double s = 0.0;
            for (int64_t e = beg; e < end; ++e) s += val[e] * Q[(int64_t)col[e] * L + l0];
            oi[l0] = s;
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
        int64_t work_len,
        double * HAPLA_RESTRICT val,
        int simd_lvl
    ) {
        (void)simd_lvl;
        #if HAPLA_AVX512
        if (simd_lvl >= 2) {
            return hapla_paint_hap_avx512(seg, x, left, right, W, beg, end, den, work_len, val);
        }
        #endif
        #if HAPLA_AVX2_FMA
        if (simd_lvl >= 1) {
            return hapla_paint_hap_avx2(seg, x, left, right, W, beg, end, den, work_len, val);
        }
        #endif
        #if HAPLA_NEON
        return hapla_paint_hap_neon(seg, x, left, right, W, beg, end, den, work_len, val);
        #else
        HAPLA_PAINT_HAP_BODY(
            hapla_paint_add_base, hapla_paint_dot_base,
            hapla_paint_exp_base, hapla_paint_mom_base
        )
        #endif
    }

    #undef HAPLA_PAINT_BLK1_ADD
    #undef HAPLA_PAINT_BLK1_DOT
    #undef HAPLA_PAINT_HAP_BODY

    static inline void hapla_sparse_product_row(
        const uint32_t * HAPLA_RESTRICT col,
        const double * HAPLA_RESTRICT val,
        int64_t beg,
        int64_t end,
        const double * HAPLA_RESTRICT Q,
        double * HAPLA_RESTRICT oi,
        int64_t L,
        int simd_lvl
    ) {
        (void)simd_lvl;
        #if HAPLA_AVX512
        if (simd_lvl >= 2) {
            hapla_sparse_product_row_avx512(col, val, beg, end, Q, oi, L);
            return;
        }
        #endif
        #if HAPLA_AVX2_FMA
        if (simd_lvl >= 1) {
            hapla_sparse_product_row_avx2(col, val, beg, end, Q, oi, L);
            return;
        }
        #endif
        #if HAPLA_NEON
        hapla_sparse_product_row_neon(col, val, beg, end, Q, oi, L);
        return;
        #else
        if (beg >= end) {
            memset(oi, 0, (size_t)L * sizeof(double));
            return;
        }
        int64_t l0 = 0;
        for (; l0 + 8 <= L; l0 += 8) {
            double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
            double a4 = 0.0, a5 = 0.0, a6 = 0.0, a7 = 0.0;
            for (int64_t e = beg; e < end; ++e) {
                double v = val[e];
                const double *qj = Q + (int64_t)col[e] * L + l0;
                a0 += v * qj[0]; a1 += v * qj[1]; a2 += v * qj[2]; a3 += v * qj[3];
                a4 += v * qj[4]; a5 += v * qj[5]; a6 += v * qj[6]; a7 += v * qj[7];
            }
            oi[l0 + 0] = a0; oi[l0 + 1] = a1; oi[l0 + 2] = a2; oi[l0 + 3] = a3;
            oi[l0 + 4] = a4; oi[l0 + 5] = a5; oi[l0 + 6] = a6; oi[l0 + 7] = a7;
        }
        for (; l0 < L; ++l0) {
            double s = 0.0;
            for (int64_t e = beg; e < end; ++e) s += val[e] * Q[(int64_t)col[e] * L + l0];
            oi[l0] = s;
        }
        #endif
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
        int nt = hapla_clamp_threads(threads > 1 ? threads : 1);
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
        int64_t ldA,
        int64_t ldB,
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
                const double * HAPLA_RESTRICT pa0 = A + (i0 + r + 0) * ldA;
                const double * HAPLA_RESTRICT pa1 = A + (i0 + r + 1) * ldA;
                const double * HAPLA_RESTRICT pa2 = A + (i0 + r + 2) * ldA;
                const double * HAPLA_RESTRICT pa3 = A + (i0 + r + 3) * ldA;
                int64_t c = 0;
                for (; c + 6 <= rlim; c += 6) {
                    const double * HAPLA_RESTRICT pb0 = B + (j0 + c + 0) * ldB;
                    const double * HAPLA_RESTRICT pb1 = B + (j0 + c + 1) * ldB;
                    const double * HAPLA_RESTRICT pb2 = B + (j0 + c + 2) * ldB;
                    const double * HAPLA_RESTRICT pb3 = B + (j0 + c + 3) * ldB;
                    const double * HAPLA_RESTRICT pb4 = B + (j0 + c + 4) * ldB;
                    const double * HAPLA_RESTRICT pb5 = B + (j0 + c + 5) * ldB;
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
                    const double * HAPLA_RESTRICT pb0 = B + (j0 + c) * ldB;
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
                const double * HAPLA_RESTRICT pa = A + (i0 + r) * ldA;
                for (int64_t c = 0; c < rlim; ++c) {
                    const double * HAPLA_RESTRICT pb = B + (j0 + c) * ldB;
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
            const double * HAPLA_RESTRICT pa = (n8 < N) ? (A + row * ldA) : NULL;
            for (int64_t c = 0; c < clim; ++c) {
                double d = acc[r][c];
                if (pa != NULL) {
                    const double * HAPLA_RESTRICT pb = B + (j0 + c) * ldB;
                    for (int64_t k = n8; k < N; ++k) d += pa[k] * pb[k];
                }
                dst[c] = (float)(d * scale);
            }
        }
    }
    #endif

    #if HAPLA_AVX2_FMA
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
        int64_t ldA,
        int64_t ldB,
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
                const double * HAPLA_RESTRICT pa0 = A + (i0 + r + 0) * ldA;
                const double * HAPLA_RESTRICT pa1 = A + (i0 + r + 1) * ldA;
                const double * HAPLA_RESTRICT pa2 = A + (i0 + r + 2) * ldA;
                const double * HAPLA_RESTRICT pa3 = A + (i0 + r + 3) * ldA;
                int64_t c = 0;
                for (; c + 3 <= rlim; c += 3) {
                    const double * HAPLA_RESTRICT pb0 = B + (j0 + c + 0) * ldB;
                    const double * HAPLA_RESTRICT pb1 = B + (j0 + c + 1) * ldB;
                    const double * HAPLA_RESTRICT pb2 = B + (j0 + c + 2) * ldB;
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
                    const double * HAPLA_RESTRICT pb0 = B + (j0 + c) * ldB;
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
                const double * HAPLA_RESTRICT pa = A + (i0 + r) * ldA;
                for (int64_t c = 0; c < rlim; ++c) {
                    const double * HAPLA_RESTRICT pb = B + (j0 + c) * ldB;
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
            const double * HAPLA_RESTRICT pa = (n4 < N) ? (A + row * ldA) : NULL;
            for (int64_t c = 0; c < clim; ++c) {
                double d = acc[r][c];
                if (pa != NULL) {
                    const double * HAPLA_RESTRICT pb = B + (j0 + c) * ldB;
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
        int64_t ldA,
        int64_t ldB,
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
            hapla_gram_tile_avx512(A, B, out, i0, ni, j0, nj, N, ldA, ldB, ld, col_off, diag_off, scale);
            return;
        }
        #endif
        #if HAPLA_AVX2_FMA
        if (simd_lvl >= 1) {
            hapla_gram_tile_avx2(A, B, out, i0, ni, j0, nj, N, ldA, ldB, ld, col_off, diag_off, scale);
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
                const double * HAPLA_RESTRICT pa0 = A + (i0 + r + 0) * ldA;
                const double * HAPLA_RESTRICT pa1 = A + (i0 + r + 1) * ldA;
                const double * HAPLA_RESTRICT pa2 = A + (i0 + r + 2) * ldA;
                const double * HAPLA_RESTRICT pa3 = A + (i0 + r + 3) * ldA;
                int64_t c = 0;
                for (; c + 4 <= rlim; c += 4) {
                    const double * HAPLA_RESTRICT pb0 = B + (j0 + c + 0) * ldB;
                    const double * HAPLA_RESTRICT pb1 = B + (j0 + c + 1) * ldB;
                    const double * HAPLA_RESTRICT pb2 = B + (j0 + c + 2) * ldB;
                    const double * HAPLA_RESTRICT pb3 = B + (j0 + c + 3) * ldB;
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
                    const double * HAPLA_RESTRICT pb0 = B + (j0 + c) * ldB;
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
                const double * HAPLA_RESTRICT pa = A + (i0 + r) * ldA;
                for (int64_t c = 0; c < rlim; ++c) {
                    const double * HAPLA_RESTRICT pb = B + (j0 + c) * ldB;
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
            const double * HAPLA_RESTRICT pa = (N & 1) ? (A + row * ldA) : NULL;
            for (int64_t c = 0; c < clim; ++c) {
                double d = acc[r][c];
                if (pa != NULL) d += pa[N - 1] * B[(j0 + c) * ldB + (N - 1)];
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
                const double * HAPLA_RESTRICT pa0 = A + (i0 + r + 0) * ldA;
                const double * HAPLA_RESTRICT pa1 = A + (i0 + r + 1) * ldA;
                const double * HAPLA_RESTRICT pa2 = A + (i0 + r + 2) * ldA;
                const double * HAPLA_RESTRICT pa3 = A + (i0 + r + 3) * ldA;
                int64_t c = 0;
                for (; c + 4 <= rlim; c += 4) {
                    const double * HAPLA_RESTRICT pb0 = B + (j0 + c + 0) * ldB;
                    const double * HAPLA_RESTRICT pb1 = B + (j0 + c + 1) * ldB;
                    const double * HAPLA_RESTRICT pb2 = B + (j0 + c + 2) * ldB;
                    const double * HAPLA_RESTRICT pb3 = B + (j0 + c + 3) * ldB;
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
                    const double * HAPLA_RESTRICT pb0 = B + (j0 + c) * ldB;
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
                const double * HAPLA_RESTRICT pa = A + (i0 + r) * ldA;
                for (int64_t c = 0; c < rlim; ++c) {
                    const double * HAPLA_RESTRICT pb = B + (j0 + c) * ldB;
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
        int64_t ldA,
        int64_t ldB,
        int64_t ld,
        int64_t col_off,
        int64_t diag_off,
        double scale,
        int threads,
        int simd_lvl
    ) {
        if (M <= 0 || P <= 0) return;
        if (diag_off >= 0 && diag_off >= col_off + P - 1) diag_off = -1;
        int nt = threads;
        #ifdef _OPENMP
        int max_t = omp_get_max_threads();
        if (nt <= 0 || nt > max_t) nt = max_t;
        int tlim = omp_get_thread_limit();
        if (tlim > 0 && nt > tlim) nt = tlim;
        #endif
        if (nt < 1) nt = 1;
        int64_t bi_sz = 32, bj_sz = 24;
        int64_t n_bi = (M + bi_sz - 1) / bi_sz;
        int64_t n_bj = (P + bj_sz - 1) / bj_sz;
        if (nt > 1 && n_bi * n_bj < 2 * (int64_t)nt) {
            bi_sz = 16; bj_sz = 12;
            n_bi = (M + bi_sz - 1) / bi_sz;
            n_bj = (P + bj_sz - 1) / bj_sz;
        }
        if (nt > 1 && n_bi * n_bj < 2 * (int64_t)nt) {
            bi_sz = 8; bj_sz = 6;
            n_bi = (M + bi_sz - 1) / bi_sz;
            n_bj = (P + bj_sz - 1) / bj_sz;
        }
        if (nt > 1 && n_bi * n_bj < 2 * (int64_t)nt) {
            bi_sz = 4; bj_sz = 6;
            n_bi = (M + bi_sz - 1) / bi_sz;
            n_bj = (P + bj_sz - 1) / bj_sz;
        }
        int64_t n_tiles = n_bi * n_bj;
        int use_par = (nt > 1 && n_tiles > 1 && (double)M * (double)P * (double)(N > 0 ? N : 1) >= 65536.0);
        if (use_par) {
            #pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
            for (int64_t t = 0; t < n_tiles; ++t) {
                int64_t bj = t / n_bi;
                int64_t bi = t - bj * n_bi;
                int64_t i0 = bi * bi_sz;
                int64_t ni = (M - i0 < bi_sz) ? (M - i0) : bi_sz;
                int64_t j0 = bj * bj_sz;
                int64_t nj = (P - j0 < bj_sz) ? (P - j0) : bj_sz;
                if (diag_off >= 0) {
                    int64_t max_c = diag_off + i0 + ni - 1 - col_off - j0 + 1;
                    if (max_c <= 0) continue;
                    if (max_c < nj) nj = max_c;
                }
                hapla_gram_tile(
                    A, B, out, i0, ni, j0, nj, N, ldA, ldB, ld, col_off, diag_off, scale, simd_lvl
                );
            }
        } else {
            for (int64_t t = 0; t < n_tiles; ++t) {
                int64_t bj = t / n_bi;
                int64_t bi = t - bj * n_bi;
                int64_t i0 = bi * bi_sz;
                int64_t ni = (M - i0 < bi_sz) ? (M - i0) : bi_sz;
                int64_t j0 = bj * bj_sz;
                int64_t nj = (P - j0 < bj_sz) ? (P - j0) : bj_sz;
                if (diag_off >= 0) {
                    int64_t max_c = diag_off + i0 + ni - 1 - col_off - j0 + 1;
                    if (max_c <= 0) continue;
                    if (max_c < nj) nj = max_c;
                }
                hapla_gram_tile(
                    A, B, out, i0, ni, j0, nj, N, ldA, ldB, ld, col_off, diag_off, scale, simd_lvl
                );
            }
        }
    }

    // Row-parallel Gustavson sparse-sparse lower triangle: scale * (Y Y' - r 1' - 1 r' + c 1 1')
    static int hapla_sparse_gram_block_f32(
        const int64_t * HAPLA_RESTRICT ptr,
        const uint32_t * HAPLA_RESTRICT col,
        const double * HAPLA_RESTRICT val,
        const int64_t * HAPLA_RESTRICT tptr,
        const uint32_t * HAPLA_RESTRICT tcol,
        const double * HAPLA_RESTRICT tval,
        const double * HAPLA_RESTRICT r_vec,
        double c_val,
        double scale,
        int64_t beg,
        int64_t end,
        float * HAPLA_RESTRICT out_packed,
        int threads,
        double *acc_buf,
        int64_t acc_stride,
        int acc_nt
    ) {
        int64_t m = end - beg;
        if (m <= 0) return 0;
        int nt = threads;
        #ifdef _OPENMP
        int max_t = omp_get_max_threads();
        if (nt <= 0 || nt > max_t) nt = max_t;
        int tlim = omp_get_thread_limit();
        if (tlim > 0 && nt > tlim) nt = tlim;
        #endif
        if (nt < 1) nt = 1;
        if ((int64_t)nt > m) nt = (int)m;
        int use_ext = (acc_buf != NULL && acc_nt >= nt && acc_stride >= 1);
        int64_t j_blk = end;
        if (use_ext) {
            if (j_blk > acc_stride) j_blk = acc_stride;
        } else {
            int64_t cap_per_t = (int64_t)((64ULL * 1024ULL * 1024ULL) / ((size_t)nt * sizeof(double)));
            if (cap_per_t < 4096) cap_per_t = 4096;
            if (j_blk > cap_per_t) j_blk = cap_per_t;
        }
        int err = 0;
        #pragma omp parallel num_threads(nt)
        {
            double *acc = NULL;
            if (use_ext) {
                int tid = 0;
                #ifdef _OPENMP
                tid = omp_get_thread_num();
                #endif
                acc = acc_buf + (size_t)tid * (size_t)acc_stride;
            } else {
                acc = (double *)calloc((size_t)j_blk, sizeof(double));
                if (acc == NULL) {
                    #pragma omp atomic write
                    err = -2;
                }
                #pragma omp barrier
            }
            if (!err) {
                if (j_blk >= end) {
                    #pragma omp for schedule(dynamic, 4)
                    for (int64_t r = 0; r < m; ++r) {
                        int64_t i = beg + r;
                        int64_t pb = ptr[i], pe = ptr[i + 1];
                        for (int64_t e = pb; e < pe; ++e) {
                            uint32_t k = col[e];
                            double vik = val[e];
                            int64_t tb = tptr[k], te = tptr[k + 1];
                            for (int64_t f = tb; f < te; ++f) {
                                uint32_t j = tcol[f];
                                if ((int64_t)j > i) break;
                                acc[j] += vik * tval[f];
                            }
                        }
                        double base_i = c_val - r_vec[i];
                        int64_t off = r * (beg + 1) + (r * (r - 1)) / 2;
                        float * HAPLA_RESTRICT dst = out_packed + off;
                        for (int64_t j = 0; j <= i; ++j) {
                            double d = acc[j] + (base_i - r_vec[j]);
                            acc[j] = 0.0;
                            dst[j] = (float)(d * scale);
                        }
                    }
                } else {
                    #pragma omp for schedule(dynamic, 4)
                    for (int64_t r = 0; r < m; ++r) {
                        int64_t i = beg + r;
                        int64_t pb = ptr[i], pe = ptr[i + 1];
                        double base_i = c_val - r_vec[i];
                        int64_t off = r * (beg + 1) + (r * (r - 1)) / 2;
                        float * HAPLA_RESTRICT dst = out_packed + off;
                        for (int64_t j0 = 0; j0 <= i; j0 += j_blk) {
                            int64_t j1 = (j0 + j_blk <= i + 1) ? (j0 + j_blk) : (i + 1);
                            uint32_t u0 = (uint32_t)j0, u1 = (uint32_t)j1;
                            for (int64_t e = pb; e < pe; ++e) {
                                uint32_t k = col[e];
                                double vik = val[e];
                                int64_t lo = tptr[k], hi = tptr[k + 1];
                                if (lo >= hi || tcol[hi - 1] < u0 || tcol[lo] >= u1) continue;
                                if (j0 > 0) {
                                    int64_t a = lo, b = hi;
                                    while (a < b) {
                                        int64_t mid = (a + b) >> 1;
                                        if (tcol[mid] < u0) a = mid + 1;
                                        else b = mid;
                                    }
                                    lo = a;
                                }
                                for (int64_t f = lo; f < hi; ++f) {
                                    uint32_t j = tcol[f];
                                    if (j >= u1) break;
                                    acc[j - u0] += vik * tval[f];
                                }
                            }
                            for (int64_t j = j0; j < j1; ++j) {
                                double d = acc[j - j0] + (base_i - r_vec[j]);
                                acc[j - j0] = 0.0;
                                dst[j] = (float)(d * scale);
                            }
                        }
                    }
                }
            }
            if (!use_ext) free(acc);
        }
        return err;
    }

    // L1/L2 open-addressing hash compaction preserving exact first-seen insertion order
    static int64_t hapla_compact_row_hash(
        const uint32_t * HAPLA_RESTRICT seg,
        const double * HAPLA_RESTRICT val,
        int64_t beg,
        int64_t end,
        uint32_t * HAPLA_RESTRICT dst_col,
        double * HAPLA_RESTRICT dst_val
    ) {
        int64_t deg = end - beg;
        if (deg <= 0) return 0;
        size_t cap = 16;
        while (cap < (size_t)(2 * deg)) cap <<= 1;
        uint32_t sk[2048];
        double sv[2048];
        uint32_t sh[1024];
        uint32_t *keys = sk;
        double *vals = sv;
        uint32_t *hit = sh;
        if (cap > 2048) {
            keys = (uint32_t *)malloc(cap * sizeof(uint32_t));
            vals = (double *)malloc(cap * sizeof(double));
            hit = (uint32_t *)malloc((size_t)deg * sizeof(uint32_t));
            if (!keys || !vals || !hit) {
                free(keys); free(vals); free(hit);
                return -2;
            }
        }
        memset(keys, 0xFF, cap * sizeof(uint32_t));
        uint32_t mask = (uint32_t)(cap - 1);
        int64_t n = 0;
        for (int64_t e = beg; e < end; ++e) {
            double v = val[e];
            if (!(v > 0.0)) continue;
            uint32_t j = seg[3 * e] >> 1;
            uint32_t slot = (j * 2654435761u) & mask;
            while (keys[slot] != UINT32_MAX && keys[slot] != j) {
                slot = (slot + 1u) & mask;
            }
            if (keys[slot] == UINT32_MAX) {
                keys[slot] = j;
                vals[slot] = v;
                hit[n++] = slot;
            } else {
                vals[slot] += v;
            }
        }
        for (int64_t e = 0; e < n; ++e) {
            uint32_t slot = hit[e];
            dst_col[e] = keys[slot];
            dst_val[e] = vals[slot];
        }
        if (cap > 2048) {
            free(keys); free(vals); free(hit);
        }
        return n;
    }

    static int64_t hapla_combine_row_hash(
        int64_t C,
        const int64_t *const *ptrs,
        const uint32_t *const *cols,
        const double *const *vals_in,
        int64_t row_idx,
        int64_t deg_ub,
        double inv_cov,
        int root,
        uint32_t * HAPLA_RESTRICT dst_col,
        double * HAPLA_RESTRICT dst_val
    ) {
        if (deg_ub <= 0) return 0;
        size_t cap = 16;
        while (cap < (size_t)(2 * deg_ub)) cap <<= 1;
        uint32_t sk[2048];
        double sv[2048];
        uint32_t sh[1024];
        uint32_t *keys = sk;
        double *vals = sv;
        uint32_t *hit = sh;
        if (cap > 2048) {
            keys = (uint32_t *)malloc(cap * sizeof(uint32_t));
            vals = (double *)malloc(cap * sizeof(double));
            hit = (uint32_t *)malloc((size_t)deg_ub * sizeof(uint32_t));
            if (!keys || !vals || !hit) {
                free(keys); free(vals); free(hit);
                return -2;
            }
        }
        memset(keys, 0xFF, cap * sizeof(uint32_t));
        uint32_t mask = (uint32_t)(cap - 1);
        int64_t n = 0;
        for (int64_t d = 0; d < C; ++d) {
            int64_t b = ptrs[d][row_idx], e_end = ptrs[d][row_idx + 1];
            const uint32_t *dc = cols[d];
            const double *dv = vals_in[d];
            for (int64_t e = b; e < e_end; ++e) {
                double v = dv[e];
                if (!(v > 0.0)) continue;
                uint32_t j = dc[e];
                uint32_t slot = (j * 2654435761u) & mask;
                while (keys[slot] != UINT32_MAX && keys[slot] != j) {
                    slot = (slot + 1u) & mask;
                }
                if (keys[slot] == UINT32_MAX) {
                    keys[slot] = j;
                    vals[slot] = v;
                    hit[n++] = slot;
                } else {
                    vals[slot] += v;
                }
            }
        }
        for (int64_t e = 0; e < n; ++e) {
            uint32_t slot = hit[e];
            double v = vals[slot] / inv_cov;
            dst_col[e] = keys[slot];
            dst_val[e] = root ? sqrt(v) : v;
        }
        if (cap > 2048) {
            free(keys); free(vals); free(hit);
        }
        return n;
    }

    // O(H) permutation check + rank32/inv construction without sorting
    static int hapla_validate_rank(
        const int64_t * HAPLA_RESTRICT rank,
        int64_t H,
        uint32_t * HAPLA_RESTRICT rank32,
        uint32_t * HAPLA_RESTRICT inv
    ) {
        memset(inv, 0xFF, (size_t)H * sizeof(uint32_t));
        for (int64_t h = 0; h < H; ++h) {
            int64_t r = rank[h];
            if (r < 0 || r >= H || inv[r] != UINT32_MAX) return 1;
            rank32[h] = (uint32_t)r;
            inv[r] = (uint32_t)h;
        }
        return 0;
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

    static inline void hapla_centroids_row_sub(
        const uint32_t * HAPLA_RESTRICT col,
        const double * HAPLA_RESTRICT val,
        int64_t beg,
        int64_t end,
        const int32_t * HAPLA_RESTRICT Z,
        const int32_t * HAPLA_RESTRICT gmap,
        const double * HAPLA_RESTRICT inv,
        double neg_mean,
        double * HAPLA_RESTRICT oi,
        int64_t Kd
    ) {
        for (int64_t g = 0; g < Kd; ++g) oi[g] = 0.0;
        for (int64_t e = beg; e < end; ++e) {
            int32_t s = gmap[Z[col[e]]];
            if (s >= 0) oi[s] += val[e];
        }
        for (int64_t g = 0; g < Kd; ++g) {
            oi[g] = oi[g] * inv[g] + neg_mean;
        }
    }
    """
    int hapla_clamp_threads(int threads) noexcept nogil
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
        i64 M, i64 P, i64 N, i64 ldA, i64 ldB, i64 ld, i64 col_off, i64 diag_off,
        f64 scale, int threads, int simd_lvl,
    ) noexcept nogil
    int hapla_sparse_gram_block_f32(
        const i64* ptr, const u32* col, const f64* val,
        const i64* tptr, const u32* tcol, const f64* tval,
        const f64* r_vec, f64 c_val, f64 scale, i64 beg, i64 end,
        f32* out_packed, int threads, f64* acc_buf, i64 acc_stride, int acc_nt,
    ) noexcept nogil
    i64 hapla_compact_row_hash(
        const u32* seg, const f64* val, i64 beg, i64 end, u32* dst_col, f64* dst_val,
    ) noexcept nogil
    i64 hapla_combine_row_hash(
        i64 C, const i64* const* ptrs, const u32* const* cols, const f64* const* vals_in,
        i64 row_idx, i64 deg_ub, f64 inv_cov, int root, u32* dst_col, f64* dst_val,
    ) noexcept nogil
    int hapla_validate_rank(const i64* rank, i64 H, u32* rank32, u32* inv) noexcept nogil
    f64 hapla_paint_hap(
        const u32* seg, const f64* x, const f64* left, const f64* right,
        i64 W, i64 beg, i64 end, f64* den, i64 work_len, f64* val, int simd_lvl,
    ) noexcept nogil
    void hapla_sparse_product_row(
        const u32* col, const f64* val, i64 beg, i64 end,
        const f64* Q, f64* oi, i64 L, int simd_lvl,
    ) noexcept nogil
    void hapla_centroids_row(
        const u32* col, const f64* val, i64 beg, i64 end,
        const i32* Z, const f64* inv, f64 neg_mean, f64* oi, i64 K,
    ) noexcept nogil
    void hapla_centroids_row_sub(
        const u32* col, const f64* val, i64 beg, i64 end,
        const i32* Z, const i32* gmap, const f64* inv, f64 neg_mean, f64* oi, i64 Kd,
    ) noexcept nogil


### Report current OpenMP thread limit for reusable worker scratch sizing
def maxThreads():
    return hapla_clamp_threads(0)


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
    cdef:
        u32[::1] rank32 = np.empty(H, dtype=np.uint32)
        u32[::1] inv = np.empty(H, dtype=np.uint32)
        i64[::1] count = np.zeros(H, np.int64)
    with nogil:
        error = hapla_validate_rank(&rank[0], H, &rank32[0], &inv[0])
    if error:
        raise ValueError("Sharing priorities must be a permutation")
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
    cdef:
        u32[::1] rank32 = np.empty(H, dtype=np.uint32)
        u32[::1] inv = np.empty(H, dtype=np.uint32)
    with nogil:
        err = hapla_validate_rank(&rank[0], H, &rank32[0], &inv[0])
    if err:
        raise ValueError("Sharing priorities must be a permutation")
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
    int threads = 0,
):
    cdef:
        i64 H = ptr.shape[0] - 1, W = x.shape[0], h, t, work_len, need
        int nt
        int simd_lvl = 2 if hapla_has_avx512() else (1 if hapla_has_avx2_fma() else 0)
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
    nt = <int>max(<i64>1, min(H, <i64>hapla_clamp_threads(threads)))
    need = W + 3 * (W // 16) + 3 * (W // 128)
    wbuf = (
        work if (work is not None and work.shape[0] >= nt and work.shape[1] >= W)
        else np.empty((nt, need))
    )
    work_len = wbuf.shape[1]
    total = np.empty(H)
    seg_p = &seg[0, 0] if seg.shape[0] > 0 else NULL
    val_p = &val[0] if val.shape[0] > 0 else NULL
    for h in prange(H, nogil=True, schedule="dynamic", num_threads=nt):
        t = threadid()
        total[h] = hapla_paint_hap(
            seg_p, &x[0], &left[0], &right[0], W, ptr[h], ptr[h + 1],
            &wbuf[t, 0], work_len, val_p, simd_lvl,
        )
    return np.asarray(total).reshape(-1, 2).sum(axis=1)


### Grow the shared sparse row buffers only when a batch exceeds their capacity
cdef tuple rowBuffers(object scratch, i64 M, i64 size):
    if scratch is None:
        return np.empty(size, np.uint32), np.empty(size), np.empty(M, np.int64)
    if len(scratch[2]) < size:
        scratch[2] = np.empty(size, np.uint32)
        scratch[3] = np.empty(size)
    if len(scratch[4]) < M:
        scratch[4] = np.empty(M, np.int64)
    return scratch[2], scratch[3], scratch[4]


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
    int threads = 0,
):
    cdef:
        i64 M = rows.shape[0] - 1, N = sums.shape[0], total_seg = seg.shape[0]
        i64 i, j, e, n, used = 0, b, tid, deg
        int nt = hapla_clamp_threads(threads), hash_err = 0
        bint use_hash = False
        i64[::1] cnts
        u32[::1] tcol
        f64[::1] tval
        f64[:, ::1] tsums
        u32[:, ::1] thit

    if rows.shape[0] < 1 or first < 0 or (M > 0 and ptr.shape[0] < 2 * M + 1):
        raise ValueError("Invalid sharing compact buffer dimensions")
    rows[0] = 0
    if M == 0:
        return 0

    nt = <int>min(<i64>nt, M)
    if scratch is not None:
        nt = min(nt, <int>scratch[0].shape[0])
        if N > 65536 and scratch[0].shape[1] == 0:
            use_hash = True
    elif N > 65536 and total_seg <= M * (N // 16):
        use_hash = True
    if not use_hash and N > 0:
        nt = min(nt, max(1, <int>((32 * 1024 * 1024) // (12 * N))))
    if nt <= 1 or M < 8 or total_seg < 4096:
        with nogil:
            for i in range(M):
                n = 0
                for e in range(ptr[2 * i], ptr[2 * i + 2]):
                    j = seg[e, 0] // 2
                    if not (val[e] > 0.0):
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

    tcol, tval, cnts = rowBuffers(scratch, M, total_seg)
    if use_hash:
        for i in prange(M, nogil=True, schedule="dynamic", num_threads=nt):
            b = ptr[2 * i]
            n = hapla_compact_row_hash(&seg[0, 0], &val[0], b, ptr[2 * i + 2], &tcol[b], &tval[b])
            if n < 0:
                hash_err |= 1
            else:
                cnts[i] = n
    else:
        if scratch is None:
            tsums = np.zeros((nt, N))
            thit = np.empty((nt, N), np.uint32)
        else:
            tsums, thit = scratch[0], scratch[1]
        for i in prange(M, nogil=True, schedule="dynamic", num_threads=nt):
            tid = threadid()
            b = ptr[2 * i]
            deg = ptr[2 * i + 2] - b
            if N > 65536 and deg <= N // 16:
                n = hapla_compact_row_hash(&seg[0, 0], &val[0], b, b + deg, &tcol[b], &tval[b])
                if n < 0:
                    hash_err |= 1
                else:
                    cnts[i] = n
            else:
                n = 0
                for e in range(b, b + deg):
                    j = seg[e, 0] // 2
                    if not (val[e] > 0.0):
                        continue
                    if tsums[tid, j] == 0.0:
                        thit[tid, n] = <u32>j
                        n = n + 1
                    tsums[tid, j] += val[e]
                for e in range(n):
                    j = thit[tid, e]
                    tcol[b + e] = <u32>j
                    tval[b + e] = tsums[tid, j]
                    tsums[tid, j] = 0.0
                cnts[i] = n
    if hash_err:
        raise MemoryError("Cannot allocate sharing compact hash buffer")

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
    int threads = 0,
):
    cdef:
        i64 M = rows.shape[0] - 1, N = sums.shape[0], C = len(data)
        i64 i, j, e, n, used = 0, d_idx, beg, end, total_ub = 0, tid, deg, b_row
        f64 v, inv_cov
        int nt = hapla_clamp_threads(threads), hash_err = 0, root_i = 1 if root else 0
        bint has_nonpos, use_hash = False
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
        f64[:, ::1] tsums = None
        u32[:, ::1] thit = None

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
                    M, nogil=True, schedule="static",
                    use_threads_if=nt > 1 and used >= 16384, num_threads=nt,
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
        if scratch is not None:
            nt = min(nt, <int>scratch[0].shape[0])
            if N > 65536 and scratch[0].shape[1] == 0:
                use_hash = True
        elif N > 65536:
            use_hash = True
        if not use_hash and N > 0:
            nt = min(nt, max(1, <int>((32 * 1024 * 1024) // (12 * N))))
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

        tcol, tval, cnts = rowBuffers(scratch, M, total_ub)

        if use_hash:
            for i in prange(M, nogil=True, schedule="dynamic", num_threads=nt):
                beg = uboff[i]
                deg = uboff[i + 1] - beg
                n = hapla_combine_row_hash(
                    C, ptrs, cols, vals, first + i, deg, cov[first + i], root_i,
                    &tcol[beg], &tval[beg],
                )
                if n < 0:
                    hash_err |= 1
                else:
                    cnts[i] = n
        else:
            if scratch is None:
                tsums = np.zeros((nt, N))
                thit = np.empty((nt, N), np.uint32)
            else:
                tsums, thit = scratch[0], scratch[1]
            for i in prange(M, nogil=True, schedule="dynamic", num_threads=nt):
                tid = threadid()
                beg = uboff[i]
                deg = uboff[i + 1] - beg
                if N > 65536 and deg <= N // 16:
                    n = hapla_combine_row_hash(
                        C, ptrs, cols, vals, first + i, deg, cov[first + i], root_i,
                        &tcol[beg], &tval[beg],
                    )
                    if n < 0:
                        hash_err |= 1
                    else:
                        cnts[i] = n
                else:
                    n = 0
                    for d_idx in range(C):
                        b_row = ptrs[d_idx][first + i]
                        end = ptrs[d_idx][first + i + 1]
                        for e in range(b_row, end):
                            v = vals[d_idx][e]
                            if not (v > 0.0):
                                continue
                            j = cols[d_idx][e]
                            if tsums[tid, j] == 0.0:
                                thit[tid, n] = <u32>j
                                n = n + 1
                            tsums[tid, j] += v
                    inv_cov = cov[first + i]
                    for e in range(n):
                        j = thit[tid, e]
                        v = tsums[tid, j] / inv_cov
                        tcol[beg + e] = <u32>j
                        tval[beg + e] = sqrt(v) if root else v
                        tsums[tid, j] = 0.0
                    cnts[i] = n
        if hash_err:
            raise MemoryError("Cannot allocate sharing combine hash buffer")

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
    int threads = 0,
):
    cdef:
        i64 N = ptr.shape[0] - 1, nnz = col.shape[0], i, j, e, p, t, b, r0, r1, acc
        i64 lo, hi, mid, target, c0, c1, off
        int nt = hapla_clamp_threads(threads)
        i64[::1] pos
        i64[:, ::1] tcnt
        i64[::1] rbeg
        i64[::1] cbeg
        i64[::1] btot

    if (
        N < 0
        or rows.shape[0] != N + 1
        or val.shape[0] != nnz
        or dst.shape[0] != nnz
        or out.shape[0] != nnz
    ):
        raise ValueError("Invalid sharing transpose dimensions")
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
    with nogil:
        rbeg[0] = 0
        rbeg[nt] = N
        for t in range(1, nt):
            target = (t * nnz) // nt
            lo = rbeg[t - 1]
            hi = N
            while lo < hi:
                mid = (lo + hi) >> 1
                if ptr[mid] < target:
                    lo = mid + 1
                else:
                    hi = mid
            rbeg[t] = lo
    tcnt = np.zeros((nt, N), dtype=np.int64)

    for t in prange(nt, nogil=True, schedule="static", num_threads=nt):
        r0 = rbeg[t]
        r1 = rbeg[t + 1]
        for e in range(ptr[r0], ptr[r1]):
            tcnt[t, col[e]] += 1

    if N >= 1024:
        cbeg = np.empty(nt + 1, dtype=np.int64)
        btot = np.empty(nt, dtype=np.int64)
        for b in range(nt + 1):
            cbeg[b] = (b * N) // nt
        for b in prange(nt, nogil=True, schedule="static", num_threads=nt):
            c0 = cbeg[b]
            c1 = cbeg[b + 1]
            acc = 0
            for j in range(c0, c1):
                rows[j] = acc
                for t in range(nt):
                    p = tcnt[t, j]
                    tcnt[t, j] = acc
                    acc = acc + p
            btot[b] = acc
        with nogil:
            acc = 0
            for b in range(nt):
                p = btot[b]
                btot[b] = acc
                acc += p
            rows[N] = acc
        for b in prange(nt, nogil=True, schedule="static", num_threads=nt):
            off = btot[b]
            if off != 0:
                c0 = cbeg[b]
                c1 = cbeg[b + 1]
                for j in range(c0, c1):
                    rows[j] += off
                    for t in range(nt):
                        tcnt[t, j] += off
    else:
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


### Apply sparse sharing to a narrow sketch with register-blocked l0-outer SIMD
def product(
    const i64[::1] ptr,
    const u32[::1] col,
    const f64[::1] val,
    const f64[:, ::1] Q,
    f64[:, ::1] out,
):
    cdef:
        i64 i, N = ptr.shape[0] - 1, L = Q.shape[1]
        int simd_lvl = 2 if hapla_has_avx512() else (1 if hapla_has_avx2_fma() else 0)
        const u32* col_p = &col[0] if col.shape[0] > 0 else NULL
        const f64* val_p = &val[0] if val.shape[0] > 0 else NULL
    if (
        N < 0
        or val.shape[0] != col.shape[0]
        or Q.shape[0] != N
        or out.shape[0] != N
        or out.shape[1] != L
    ):
        raise ValueError("Invalid sharing product dimensions")
    if N == 0 or L == 0:
        return
    if col.shape[0] == 0:
        with nogil:
            memset(&out[0, 0], 0, <size_t>(N * L) * sizeof(f64))
        return
    for i in prange(N, nogil=True, schedule="guided"):
        hapla_sparse_product_row(
            col_p, val_p, ptr[i], ptr[i + 1], &Q[0, 0], &out[i, 0], L, simd_lvl
        )


### Measure column means and centered variation from the combined profiles
def moments(
    const i64[::1] ptr,
    const u32[::1] col,
    const f64[::1] val,
    bint transposed = False,
):
    cdef:
        i64 N = ptr.shape[0] - 1, nnz = col.shape[0], i, j, e, b, r0, r1
        f64 diff, s, ss = 0.0, mj
        f64[::1] mean
        i64[::1] cnt
        f64[::1] part_ss
        f64[:, ::1] pmean
        i64[:, ::1] pcnt
        i64[::1] rbeg
        int nblk = 16
    if N < 0 or val.shape[0] != nnz:
        raise ValueError("Invalid sharing moments dimensions")
    mean = np.zeros(N)
    if N == 0:
        return np.asarray(mean), 0.0
    if transposed:
        # Single-pass column-parallel on Y' (ascending row order matches serial Pass 1 exactly)
        part_ss = np.empty(N, dtype=np.float64)
        for j in prange(N, nogil=True, schedule="guided", use_threads_if=nnz >= 65536):
            s = 0.0
            for e in range(ptr[j], ptr[j + 1]):
                s = s + val[e]
            mj = s / N
            mean[j] = mj
            s = 0.0
            for e in range(ptr[j], ptr[j + 1]):
                diff = val[e] - mj
                s = s + diff * diff
            part_ss[j] = s + <f64>(N - (ptr[j + 1] - ptr[j])) * mj * mj
        with nogil:
            for j in range(N):
                ss += part_ss[j]
        return np.asarray(mean), ss
    if nnz < 65536:
        cnt = np.zeros(N, dtype=np.int64)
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
    # Fixed-partition parallel reduction on Y (thread-count invariant)
    cnt = np.zeros(N, dtype=np.int64)
    if N >= 16 and <i64>nblk * 16 * N <= 32 * 1024 * 1024:
        rbeg = np.empty(nblk + 1, dtype=np.int64)
        for b in range(nblk + 1):
            rbeg[b] = (b * N) // nblk
        pmean = np.zeros((nblk, N), dtype=np.float64)
        pcnt = np.zeros((nblk, N), dtype=np.int64)
        for b in prange(nblk, nogil=True, schedule="static"):
            r0 = rbeg[b]
            r1 = rbeg[b + 1]
            for e in range(ptr[r0], ptr[r1]):
                j = col[e]
                pmean[b, j] += val[e]
                pcnt[b, j] += 1
        for j in prange(N, nogil=True, schedule="static"):
            s = 0.0
            r0 = 0
            for b in range(nblk):
                s = s + pmean[b, j]
                r0 = r0 + pcnt[b, j]
            mean[j] = s / N
            cnt[j] = r0
    else:
        with nogil:
            for i in range(N):
                for e in range(ptr[i], ptr[i + 1]):
                    j = col[e]
                    mean[j] += val[e]
                    cnt[j] += 1
            for j in range(N):
                mean[j] /= N
    part_ss = np.empty(N, dtype=np.float64)
    for i in prange(N, nogil=True, schedule="guided"):
        s = 0.0
        for e in range(ptr[i], ptr[i + 1]):
            diff = val[e] - mean[col[e]]
            s = s + diff * diff
        part_ss[i] = s
    with nogil:
        for i in range(N):
            ss += part_ss[i]
        for j in range(N):
            ss += <f64>(N - cnt[j]) * mean[j] * mean[j]
    return np.asarray(mean), ss


### Expand cached profiles with unique columns and center the current row tile
def rows(
    const i64[::1] ptr, const u32[::1] col, const f64[::1] val, i64 beg,
    const f64[::1] mean, f64[:, ::1] out,
    const f64[::1] neg = None, bint parallel = True, int threads = 0,
):
    cdef:
        i64 M = out.shape[0], N = mean.shape[0], i, j, e
        int nt = hapla_clamp_threads(threads)
        f64[::1] nbuf
        const f64* neg_p
    if (
        out.shape[1] < N
        or beg < 0
        or ptr.shape[0] < 1
        or beg > ptr.shape[0] - 1
        or M > ptr.shape[0] - 1 - beg
        or val.shape[0] != col.shape[0]
    ):
        raise ValueError("Invalid sharing row buffer dimensions")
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
    if parallel and nt > 1 and M >= 4 and M * N >= 65536:
        for i in prange(M, nogil=True, schedule="static", num_threads=nt):
            memcpy(&out[i, 0], neg_p, <size_t>N * sizeof(f64))
            for e in range(ptr[beg + i], ptr[beg + i + 1]):
                out[i, col[e]] += val[e]
    else:
        with nogil:
            for i in range(M):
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
    i64 K = -1,
):
    cdef:
        i64 M = A.shape[0], ldA = A.shape[1], P = B.shape[0], ldB = B.shape[1], ld = out.shape[1]
        i64 N = ldA if K < 0 else K
        int simd_lvl = 2 if hapla_has_avx512() else (1 if hapla_has_avx2_fma() else 0)
    if (
        N < 0 or ldA < N or ldB < N or (K < 0 and ldB != ldA)
        or out.shape[0] != M or col_off < 0 or col_off > ld or P > ld - col_off
    ):
        raise ValueError("Invalid sharing Gram block dimensions")
    if M == 0 or P == 0:
        return
    with nogil:
        hapla_gram_block_f32(
            &A[0, 0] if N > 0 else NULL,
            &B[0, 0] if N > 0 else NULL,
            &out[0, 0],
            M, P, N, ldA, ldB, ld, col_off, diag_off, scale, threads, simd_lvl,
        )


### Compute a packed lower-triangle float32 Gram strip directly from sparse Y and Y'
def sparseGramBlock(
    const i64[::1] ptr,
    const u32[::1] col,
    const f64[::1] val,
    const i64[::1] tptr,
    const u32[::1] tcol,
    const f64[::1] tval,
    const f64[::1] r_vec,
    f64 c_val,
    f64 scale,
    i64 beg,
    i64 end,
    f32[::1] out,
    int threads = 0,
    f64[:, ::1] acc = None,
):
    cdef:
        i64 N = ptr.shape[0] - 1, m = end - beg, need
        i64 acc_stride = 0
        int err = 0, acc_nt = 0
        const u32* col_p = &col[0] if col.shape[0] > 0 else NULL
        const f64* val_p = &val[0] if val.shape[0] > 0 else NULL
        const u32* tcol_p = &tcol[0] if tcol.shape[0] > 0 else NULL
        const f64* tval_p = &tval[0] if tval.shape[0] > 0 else NULL
        f64* acc_p = NULL
    if (
        beg < 0
        or end < beg
        or end > N
        or tptr.shape[0] != N + 1
        or r_vec.shape[0] != N
        or val.shape[0] != col.shape[0]
        or tval.shape[0] != tcol.shape[0]
    ):
        raise ValueError("Invalid sparse Gram block dimensions")
    if m == 0:
        return 0
    need = m * (beg + end + 1) // 2
    if out.shape[0] < need:
        raise ValueError("Sparse Gram output buffer is too small")
    if acc is not None and acc.shape[0] > 0 and acc.shape[1] > 0:
        acc_p = &acc[0, 0]
        acc_nt = <int>acc.shape[0]
        acc_stride = acc.shape[1]
    with nogil:
        err = hapla_sparse_gram_block_f32(
            &ptr[0], col_p, val_p, &tptr[0], tcol_p, tval_p,
            &r_vec[0], c_val, scale, beg, end, &out[0], threads,
            acc_p, acc_stride, acc_nt,
        )
    if err == -2:
        raise MemoryError("Cannot allocate sparse Gram accumulator")
    return need


### Compute r_i = (Y mean)_i in parallel for sparse-sparse HSM GRM centering
def rowDots(
    const i64[::1] ptr,
    const u32[::1] col,
    const f64[::1] val,
    const f64[::1] mean,
    int threads = 0,
):
    cdef:
        i64 N = ptr.shape[0] - 1, i, e
        int nt
        f64 s
        f64[::1] out
        const u32* col_p = &col[0] if col.shape[0] > 0 else NULL
        const f64* val_p = &val[0] if val.shape[0] > 0 else NULL
    if N < 0 or val.shape[0] != col.shape[0] or mean.shape[0] != N:
        raise ValueError("Invalid sharing row-dot dimensions")
    out = np.empty(N, dtype=np.float64)
    if N == 0:
        return np.asarray(out)
    nt = <int>max(<i64>1, min(N, <i64>hapla_clamp_threads(threads)))
    if nt > 1:
        for i in prange(N, nogil=True, schedule="guided", num_threads=nt):
            s = 0.0
            for e in range(ptr[i], ptr[i + 1]):
                s = s + val_p[e] * mean[col_p[e]]
            out[i] = s
    else:
        with nogil:
            for i in range(N):
                s = 0.0
                for e in range(ptr[i], ptr[i + 1]):
                    s = s + val_p[e] * mean[col_p[e]]
                out[i] = s
    return np.asarray(out)


### Form centered group profiles directly from the cached transpose
def centroids(
    const i64[::1] ptr,
    const u32[::1] col,
    const f64[::1] val,
    const i32[::1] Z,
    const f64[::1] inv,
    const f64[::1] mean,
    f64[:, ::1] out,
    const i32[::1] gmap = None,
):
    cdef:
        i64 i, N = ptr.shape[0] - 1, K = out.shape[1]
        const u32* col_p = &col[0] if col.shape[0] > 0 else NULL
        const f64* val_p = &val[0] if val.shape[0] > 0 else NULL
        const i32* gmap_p = &gmap[0] if (gmap is not None and gmap.shape[0] > 0) else NULL
    if (
        N < 0
        or val.shape[0] != col.shape[0]
        or Z.shape[0] != N
        or mean.shape[0] != N
        or out.shape[0] != N
        or inv.shape[0] < K
        or (gmap is not None and gmap.shape[0] == 0 and K > 0)
    ):
        raise ValueError("Invalid sharing centroid dimensions")
    if N == 0 or K == 0:
        return
    if gmap_p == NULL:
        for i in prange(N, nogil=True, schedule="guided"):
            hapla_centroids_row(
                col_p, val_p, ptr[i], ptr[i + 1], &Z[0], &inv[0], -mean[i], &out[i, 0], K
            )
    else:
        for i in prange(N, nogil=True, schedule="guided"):
            hapla_centroids_row_sub(
                col_p, val_p, ptr[i], ptr[i + 1], &Z[0], gmap_p, &inv[0], -mean[i], &out[i, 0], K
            )
